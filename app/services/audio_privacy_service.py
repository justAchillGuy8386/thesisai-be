import os
import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import SessionLocal
from app.models.answer import Answer
from app.models.presentation_run import PresentationRun

logger = logging.getLogger(__name__)

_ACTIVE_PROCESSING_STATUSES = ("queued", "transcribing", "evaluating")

# Rows older than the audio_recorded_at column fall back to the creation time.
_ANSWER_RECORDED_AT = func.coalesce(Answer.audio_recorded_at, Answer.created_at)

# A recording is written to disk just before its row is saved; leave fresh files alone.
ORPHAN_MIN_AGE_SECONDS = 3600


class AudioInUseError(RuntimeError):
    """The recording is waiting for or in the middle of processing and must not be deleted yet."""

    def __init__(self) -> None:
        super().__init__(
            "Bản ghi âm đang được xử lý nên chưa xoá được. Vui lòng thử lại khi xử lý xong."
        )


def _safe_unlink_audio_file(audio_path: Optional[str]) -> None:
    """Unlink a local audio file safely and remove its parent folder if empty."""
    if not audio_path or not os.path.exists(audio_path):
        return
    file_path = Path(audio_path)
    file_path.unlink(missing_ok=True)
    parent_dir = file_path.parent
    if parent_dir.exists() and not any(parent_dir.iterdir()):
        try:
            parent_dir.rmdir()
        except OSError:
            pass


class AudioPrivacyService:
    """
    Dịch vụ quản lý vòng đời tệp âm thanh theo chuẩn Privacy-by-Design:
    - Tự động tiêu hủy các tệp ghi âm giọng nói vượt quá thời gian lưu giữ (AUDIO_RETENTION_HOURS - 24 giờ).
    - Hỗ trợ tiêu hủy tức thì (on-demand) theo yêu cầu của sinh viên.
    - Bảo toàn 100% nội dung transcript văn bản và kết quả đánh giá LLM để sinh viên tra cứu vĩnh viễn.
    """

    def __init__(self) -> None:
        # Serialize periodic sweeps and manual admin purges to avoid concurrent overlap.
        self._purge_lock = threading.Lock()

    def purge_expired_audio_recordings(
        self,
        db: Session,
        retention_hours: Optional[int] = None,
    ) -> int:
        """
        Quét và xóa triệt để các tệp ghi âm đã hết hạn trên máy chủ cục bộ (Mode A & Mode B).
        Trước khi xóa từng tệp vật lý, xác nhận lại điều kiện DB (đúng đường dẫn đã chọn,
        còn quá hạn và không ở trạng thái đang xử lý) bằng lệnh UPDATE có điều kiện để tránh
        xóa nhầm bản vừa thu lại trong lúc quét.
        """
        with self._purge_lock:
            return self._purge_expired_locked(db=db, retention_hours=retention_hours)

    def _purge_expired_locked(
        self,
        db: Session,
        retention_hours: Optional[int] = None,
    ) -> int:
        hours = retention_hours if retention_hours is not None else settings.AUDIO_RETENTION_HOURS
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)

        answer_candidates = (
            db.query(Answer.id, Answer.audio_path)
            .filter(
                Answer.audio_status == "active",
                Answer.audio_path.isnot(None),
                _ANSWER_RECORDED_AT <= cutoff_time,
                Answer.processing_status.notin_(_ACTIVE_PROCESSING_STATUSES),
            )
            .all()
        )

        purged_answers = 0
        for ans_id, candidate_path in answer_candidates:
            try:
                claimed = (
                    db.query(Answer)
                    .filter(
                        Answer.id == ans_id,
                        Answer.audio_status == "active",
                        Answer.audio_path == candidate_path,
                        _ANSWER_RECORDED_AT <= cutoff_time,
                        Answer.processing_status.notin_(_ACTIVE_PROCESSING_STATUSES),
                    )
                    .update(
                        {
                            Answer.audio_path: None,
                            Answer.audio_status: "purged",
                            Answer.audio_purged_at: datetime.utcnow(),
                        },
                        synchronize_session=False,
                    )
                )
                if claimed != 1:
                    db.rollback()
                    continue
                db.commit()
                _safe_unlink_audio_file(candidate_path)
                purged_answers += 1
            except Exception as e:
                db.rollback()
                logger.error(f"Lỗi khi tiêu hủy file âm thanh của Answer #{ans_id}: {e}")

        # Mode B (PresentationRun): check updated_at so re-recordings in older sessions
        # keep their full retention window, and never purge runs actively being processed.
        run_candidates = (
            db.query(
                PresentationRun.id,
                PresentationRun.session_id,
                PresentationRun.audio_path,
                PresentationRun.updated_at,
            )
            .filter(
                PresentationRun.audio_status == "active",
                PresentationRun.audio_path.isnot(None),
                PresentationRun.updated_at <= cutoff_time,
                PresentationRun.processing_status.notin_(_ACTIVE_PROCESSING_STATUSES),
            )
            .all()
        )

        purged_runs = 0
        for run_id, session_id, candidate_path, original_updated_at in run_candidates:
            try:
                claimed = (
                    db.query(PresentationRun)
                    .filter(
                        PresentationRun.id == run_id,
                        PresentationRun.audio_status == "active",
                        PresentationRun.audio_path == candidate_path,
                        PresentationRun.updated_at <= cutoff_time,
                        PresentationRun.processing_status.notin_(_ACTIVE_PROCESSING_STATUSES),
                    )
                    .update(
                        {
                            PresentationRun.audio_path: None,
                            PresentationRun.audio_status: "purged",
                            PresentationRun.updated_at: original_updated_at,
                        },
                        synchronize_session=False,
                    )
                )
                if claimed != 1:
                    db.rollback()
                    continue
                db.commit()
                _safe_unlink_audio_file(candidate_path)
                purged_runs += 1
                logger.info(
                    f"Privacy-by-Design: Đã tiêu hủy tệp ghi âm thuyết trình Mode B hết hạn của phiên #{session_id}."
                )
            except Exception as e:
                db.rollback()
                logger.error(f"Lỗi khi tiêu hủy file âm thanh Mode B của PresentationRun #{run_id}: {e}")

        purged_count = purged_answers + purged_runs
        if purged_count > 0:
            logger.info(
                f"Chính sách Privacy-by-Design: Đã tiêu hủy thành công {purged_count} tệp ghi âm hết hạn "
                f"(Mode A: {purged_answers}, Mode B: {purged_runs}, > {hours}h)."
            )

        return purged_count

    def purge_orphan_audio_files(
        self,
        db: Session,
        min_age_seconds: float = ORPHAN_MIN_AGE_SECONDS,
    ) -> int:
        """
        Delete recordings on disk that no Answer or PresentationRun refers to, such as files left
        behind by re-recording. Only looks inside `audio_recordings/session_*`.
        """
        root = Path(settings.STORAGE_DIR) / "audio_recordings"
        if not root.is_dir():
            return 0

        cutoff = time.time() - min_age_seconds
        # List the files BEFORE reading the references, so a recording saved in between is kept.
        candidates = [
            p for p in root.glob("session_*/*") if p.is_file() and p.stat().st_mtime <= cutoff
        ]
        if not candidates:
            return 0
        # File names contain a random id, so comparing names is enough even if STORAGE_DIR moved.
        referenced = {
            Path(path).name
            for model in (Answer, PresentationRun)
            for (path,) in db.query(model.audio_path).filter(model.audio_path.isnot(None))
        }
        removed = 0
        for file_path in candidates:
            if file_path.name in referenced:
                continue
            try:
                _safe_unlink_audio_file(str(file_path))
                removed += 1
            except OSError as e:
                logger.error(f"Không xoá được tệp ghi âm mồ côi {file_path.name}: {e}")
        if removed:
            logger.info(f"Privacy-by-Design: Đã xoá {removed} tệp ghi âm không còn được tham chiếu.")
        return removed

    def purge_single_answer_audio(self, db: Session, answer: Answer) -> bool:
        """
        Tiêu hủy ngay lập tức tệp âm thanh của một câu trả lời cụ thể.
        """
        if answer.audio_status == "purged":
            return True
        if answer.processing_status in _ACTIVE_PROCESSING_STATUSES:
            raise AudioInUseError()

        try:
            if answer.audio_path and os.path.exists(answer.audio_path):
                file_path = Path(answer.audio_path)
                file_path.unlink(missing_ok=True)
                parent_dir = file_path.parent
                if parent_dir.exists() and not any(parent_dir.iterdir()):
                    parent_dir.rmdir()

            answer.audio_path = None
            answer.audio_status = "purged"
            answer.audio_purged_at = datetime.utcnow()
            db.commit()
            db.refresh(answer)
            logger.info(f"Privacy-by-Design: Đã tiêu hủy tệp âm thanh của Answer #{answer.id} theo yêu cầu.")
            return True
        except Exception as e:
            logger.error(f"Lỗi khi tiêu hủy file âm thanh Answer #{answer.id}: {e}")
            db.rollback()
            return False

    def purge_session_audio(
        self,
        db: Session,
        answers: List[Answer],
    ) -> Tuple[int, int]:
        """
        Tiêu hủy hàng loạt toàn bộ tệp âm thanh còn lưu trữ ('active') của một phiên luyện tập,
        bảo lưu 100% transcript và kết quả đánh giá.
        Trả về tuple (purged_count, already_purged_count).
        """
        purged_count = 0
        already_purged_count = 0

        if any(
            a.audio_status != "purged" and a.processing_status in _ACTIVE_PROCESSING_STATUSES
            for a in answers
        ):
            raise AudioInUseError()

        for ans in answers:
            if ans.audio_status == "purged":
                already_purged_count += 1
                continue

            try:
                if ans.audio_path and os.path.exists(ans.audio_path):
                    file_path = Path(ans.audio_path)
                    file_path.unlink(missing_ok=True)
                    parent_dir = file_path.parent
                    if parent_dir.exists() and not any(parent_dir.iterdir()):
                        parent_dir.rmdir()

                ans.audio_path = None
                ans.audio_status = "purged"
                ans.audio_purged_at = datetime.utcnow()
                purged_count += 1
            except Exception as e:
                logger.error(f"Lỗi khi tiêu hủy file âm thanh của Answer #{ans.id}: {e}")

        if purged_count > 0:
            db.commit()
            logger.info(
                f"Privacy-by-Design: Đã tiêu hủy hàng loạt {purged_count} tệp ghi âm của phiên luyện tập."
            )

        return purged_count, already_purged_count

    def purge_presentation_run_audio(
        self,
        db: Session,
        presentation_run,
    ) -> Tuple[int, int]:
        """
        Tiêu hủy tệp âm thanh toàn buổi của Mode B (PresentationRun),
        bảo toàn timing_metrics, transcript và nhận xét đánh giá.
        """
        if presentation_run is None or presentation_run.audio_status == "none":
            return 0, 0
        if presentation_run.audio_status == "purged":
            return 0, 1
        if presentation_run.processing_status in _ACTIVE_PROCESSING_STATUSES:
            raise AudioInUseError()

        try:
            if presentation_run.audio_path and os.path.exists(presentation_run.audio_path):
                file_path = Path(presentation_run.audio_path)
                file_path.unlink(missing_ok=True)
                parent_dir = file_path.parent
                if parent_dir.exists() and not any(parent_dir.iterdir()):
                    parent_dir.rmdir()

            presentation_run.audio_path = None
            presentation_run.audio_status = "purged"
            db.commit()
            db.refresh(presentation_run)
            logger.info(
                f"Privacy-by-Design: Đã tiêu hủy tệp ghi âm thuyết trình Mode B của phiên #{presentation_run.session_id}."
            )
            return 1, 0
        except Exception as e:
            logger.error(f"Lỗi khi tiêu hủy file âm thanh Mode B: {e}")
            db.rollback()
            return 0, 0


audio_privacy_service = AudioPrivacyService()


def run_scheduled_audio_purge_once(retention_hours: Optional[int] = None) -> int:
    """
    Execute a single expired-audio cleanup sweep with its own DB session.
    Designed to run inside `asyncio.to_thread` from FastAPI lifespan.
    """
    db = SessionLocal()
    try:
        purged = audio_privacy_service.purge_expired_audio_recordings(
            db=db,
            retention_hours=retention_hours,
        )
        audio_privacy_service.purge_orphan_audio_files(db)
        return purged
    except Exception as exc:
        db.rollback()
        logger.error("Periodic expired-audio purge failed: %s", exc, exc_info=True)
        raise
    finally:
        db.close()

