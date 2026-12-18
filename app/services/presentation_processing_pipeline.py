"""
Background Processing Pipeline for Mode B (Full Slide Presentation).

Key design guarantees (16 GB RAM local-first):
1. Shares `AI_WORKER_LOCK` with Mode A (`AnswerProcessingPipeline`) so strictly
   1 heavy local AI task (Whisper STT / Ollama) runs at a time.
2. Runs faster-whisper ONCE over the entire continuous recording, aligns each
   returned segment to the slide visit with maximum overlap (final visit ending at
   true Whisper audio duration), and persists transcript + slide_transcripts BEFORE
   any downstream evaluation step.
3. On STT failure: preserves audio (`audio_status='active'`) so retry re-runs STT
   without re-recording.
4. On downstream failure after STT: preserves saved transcript so retry skips STT
   completely and resumes only from the failed downstream stage.
5. Tracks every stage truthfully in `processing_jobs` with `answer_id=None` and `session_id`.
"""
from datetime import datetime
import logging
import os
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.models.job import ProcessingJob
from app.models.presentation_run import PresentationRun
from app.models.slide_event import PresentationSlideEvent
from app.repositories.knowledge_profile_repo import knowledge_profile_repo
from app.repositories.project_repo import project_repo
from app.repositories.session_repo import session_repo
from app.services.ai_worker_lock import AI_WORKER_LOCK
from app.services.audio_analysis_service import audio_analysis_service
from app.services.presentation_evaluation_service import presentation_evaluation_service
from app.services.presentation_timing_service import align_transcript_to_slides
from app.services.stt_service import stt_service

logger = logging.getLogger(__name__)

INTERRUPTED_PRESENTATION_STATUSES = ("queued", "transcribing", "evaluating")
PRESENTATION_JOB_TYPES = (
    "presentation_stt",
    "presentation_audio_metrics",
    "presentation_evaluation",
)
INCOMPLETE_JOB_STATUSES = ("queued", "running", "retrying")
INTERRUPTED_RECOVERY_MESSAGE = (
    "Buổi thuyết trình bị gián đoạn khi máy chủ khởi động lại. "
    "Bạn có thể bấm Chạy lại để tiếp tục."
)
INTERRUPTED_RERECORD_MESSAGE = (
    "Buổi thuyết trình bị gián đoạn khi máy chủ khởi động lại và không còn "
    "tệp âm thanh hoặc bản gỡ băng để tiếp tục. Vui lòng thu âm lại."
)


def recover_interrupted_presentation_runs(
    db_session: Optional[Session] = None,
) -> Dict[str, int]:
    """
    Single-process startup recovery for Mode B (Full Slide Presentation).

    When the single backend process terminates unexpectedly while a Mode B run is in
    queued/transcribing/evaluating, the in-memory BackgroundTasks worker is gone while
    the DB status stays active (blocking retry/re-submit with HTTP 409 forever).

    Called ONCE during FastAPI lifespan startup before serving requests:
    - Marks interrupted PresentationRuns as 'failed' while preserving their original
      updated_at timestamp (so restarts never extend audio retention) and all saved
      audio, transcript, timing, speech metrics, slide events, and evaluation data.
    - Marks matching incomplete Mode B ProcessingJobs (answer_id IS NULL, presentation_*
      types, status in queued/running/retrying) as 'failed' with error_code='worker_interrupted'
      in the same transaction, leaving completed jobs and all Mode A jobs untouched.
    - Idempotent: calling again on the same data updates 0 runs and 0 jobs.
    """
    is_internal_session = db_session is None
    db = db_session or SessionLocal()

    try:
        interrupted_runs = (
            db.query(PresentationRun)
            .filter(
                PresentationRun.processing_status.in_(INTERRUPTED_PRESENTATION_STATUSES)
            )
            .all()
        )
        if not interrupted_runs:
            logger.info("Mode B startup recovery: 0 interrupted presentation runs found.")
            return {"recovered_runs": 0, "failed_jobs": 0}

        recovered_session_ids: List[int] = []
        for run in interrupted_runs:
            has_saved_transcript = (
                run.transcript is not None
                and run.transcript_segments is not None
                and run.slide_transcripts is not None
            )
            has_active_audio = (
                run.audio_status == "active"
                and bool(run.audio_path)
                and os.path.exists(run.audio_path)
            )
            recovery_msg = (
                INTERRUPTED_RECOVERY_MESSAGE
                if (has_saved_transcript or has_active_audio)
                else INTERRUPTED_RERECORD_MESSAGE
            )
            updated_rows = (
                db.query(PresentationRun)
                .filter(
                    PresentationRun.id == run.id,
                    PresentationRun.processing_status.in_(
                        INTERRUPTED_PRESENTATION_STATUSES
                    ),
                )
                .update(
                    {
                        PresentationRun.processing_status: "failed",
                        PresentationRun.error_message: recovery_msg,
                        # Preserve original updated_at so restart never extends retention clock
                        PresentationRun.updated_at: run.updated_at,
                    },
                    synchronize_session=False,
                )
            )
            if updated_rows == 1:
                recovered_session_ids.append(run.session_id)

        failed_jobs = 0
        if recovered_session_ids:
            failed_jobs = int(
                db.query(ProcessingJob)
                .filter(
                    ProcessingJob.session_id.in_(recovered_session_ids),
                    ProcessingJob.answer_id.is_(None),
                    ProcessingJob.job_type.in_(PRESENTATION_JOB_TYPES),
                    ProcessingJob.status.in_(INCOMPLETE_JOB_STATUSES),
                )
                .update(
                    {
                        ProcessingJob.status: "failed",
                        ProcessingJob.error_code: "worker_interrupted",
                        ProcessingJob.updated_at: datetime.utcnow(),
                    },
                    synchronize_session=False,
                )
            )

        db.commit()
        logger.info(
            "Mode B startup recovery: recovered %d interrupted run(s) and marked %d incomplete job(s) failed.",
            len(recovered_session_ids),
            failed_jobs,
        )
        return {
            "recovered_runs": len(recovered_session_ids),
            "failed_jobs": failed_jobs,
        }
    except Exception as exc:
        db.rollback()
        logger.error("Mode B startup recovery failed: %s", exc, exc_info=True)
        raise
    finally:
        if is_internal_session:
            db.close()


class PresentationProcessingPipeline:
    """Sequential background worker for Mode B continuous slide presentation runs."""

    def __init__(self):
        self._worker_lock = AI_WORKER_LOCK

    def _start_job(
        self,
        db: Session,
        session_id: int,
        job_type: str,
    ) -> Optional[ProcessingJob]:
        try:
            prev_attempts = (
                db.query(ProcessingJob)
                .filter(
                    ProcessingJob.session_id == session_id,
                    ProcessingJob.answer_id.is_(None),
                    ProcessingJob.job_type == job_type,
                )
                .count()
            )
            job = ProcessingJob(
                session_id=session_id,
                answer_id=None,
                job_type=job_type,
                status="running",
                attempt_count=prev_attempts + 1,
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            return job
        except Exception as exc:
            logger.warning("Could not create ProcessingJob (%s) for session #%s: %s", job_type, session_id, exc)
            db.rollback()
            return None

    def _finish_job(
        self,
        db: Session,
        job: Optional[ProcessingJob],
        status: str,
        error_code: Optional[str] = None,
    ) -> None:
        if job is None:
            return
        try:
            job.status = status
            if error_code:
                job.error_code = error_code[:100]
            db.commit()
        except Exception as exc:
            logger.warning("Could not update ProcessingJob #%s: %s", job.id, exc)
            db.rollback()

    def _build_presentation_stt_prompt(
        self,
        db: Session,
        project_id: int,
        run: PresentationRun,
    ) -> Optional[str]:
        """Build concise (<500 chars) thesis & slide-title Whisper prompt for accurate Vietnamese terms."""
        try:
            project = project_repo.get_by_id(db, project_id)
            parts: List[str] = []
            if project:
                title = (project.title or "").strip()
                major = (project.topic or "").strip()
                if title and major:
                    parts.append(f"Thuyết trình bảo vệ đồ án '{title}' (chuyên ngành {major}).")
                elif title:
                    parts.append(f"Thuyết trình bảo vệ đồ án '{title}'.")

                profile = knowledge_profile_repo.get_by_project_id(db, project.id)
                if profile and isinstance(profile.profile_json, dict):
                    methods = profile.profile_json.get("methodology_and_tech") or []
                    if methods:
                        parts.append(
                            "Thuật ngữ: " + "; ".join(str(m).strip() for m in methods[:3])[:160] + "."
                        )

            slide_titles = [
                str(s.get("title")).strip()
                for s in (run.slides_manifest or [])
                if s.get("title")
            ][:6]
            if slide_titles:
                parts.append("Nội dung slide: " + ", ".join(slide_titles)[:180] + ".")

            prompt = " ".join(parts).strip()
            return prompt[:500] if prompt else None
        except Exception as exc:
            logger.warning("Failed to build presentation STT prompt: %s", exc)
            return None

    def _run_evaluation_stage(self, db: Session, session_id: int, run: PresentationRun) -> None:
        """
        Phase 12.4 evidence-based slide & holistic LLM evaluation.
        Runs strictly after transcript persistence so any Ollama outage never forces re-running Whisper.
        """
        session_obj = session_repo.get_by_id(db, session_id)
        project_id = session_obj.project_id if session_obj else 0
        eval_result = presentation_evaluation_service.evaluate_presentation(
            db=db,
            session_id=session_id,
            project_id=project_id,
            run=run,
        )
        run.evaluation_json = eval_result
        db.commit()
        db.refresh(run)

    def process_presentation(
        self,
        session_id: int,
        db_session: Optional[Session] = None,
        force_retranscribe: bool = False,
    ) -> None:
        """
        Acquire the shared process-wide AI lock (Mode A + Mode B), then execute
        single-pass Whisper STT -> slide alignment -> speech metrics -> evaluation hook.
        """
        logger.info("Presentation Session #%s waiting for shared AI worker slot...", session_id)
        with self._worker_lock:
            logger.info("Acquired shared AI worker slot for Presentation Session #%s.", session_id)
            self._run_steps(
                session_id=session_id,
                db_session=db_session,
                force_retranscribe=force_retranscribe,
            )

    def _run_steps(
        self,
        session_id: int,
        db_session: Optional[Session] = None,
        force_retranscribe: bool = False,
    ) -> None:
        is_internal_session = db_session is None
        db = db_session or SessionLocal()
        run: Optional[PresentationRun] = None
        active_job: Optional[ProcessingJob] = None

        try:
            session_obj = session_repo.get_by_id(db, session_id)
            if not session_obj or session_obj.presentation_run is None:
                logger.error("Presentation Session #%s or PresentationRun not found.", session_id)
                return

            run = session_obj.presentation_run
            events_rows = (
                db.query(PresentationSlideEvent)
                .filter(PresentationSlideEvent.session_id == session_id)
                .order_by(PresentationSlideEvent.elapsed_ms.asc(), PresentationSlideEvent.id.asc())
                .all()
            )
            events_dicts = [
                {
                    "slide_index": ev.slide_index,
                    "elapsed_ms": ev.elapsed_ms,
                    "event_type": ev.event_type,
                }
                for ev in events_rows
            ]

            has_saved_transcript = (
                run.transcript is not None
                and run.transcript_segments is not None
                and run.slide_transcripts is not None
            )

            # --- Stage 1: Single-pass Whisper STT + Slide Alignment (skip if already saved!) ---
            if force_retranscribe or not has_saved_transcript:
                if run.audio_status != "active" or not run.audio_path or not os.path.exists(run.audio_path):
                    raise FileNotFoundError(
                        "Không tìm thấy tệp âm thanh thuyết trình trên máy chủ để gỡ băng."
                    )

                run.processing_status = "transcribing"
                run.error_message = None
                db.commit()

                active_job = self._start_job(db, session_id, "presentation_stt")
                stt_prompt = self._build_presentation_stt_prompt(db, session_obj.project_id, run)
                stt_result = stt_service.transcribe_audio(
                    audio_path=run.audio_path,
                    language="vi",
                    initial_prompt=stt_prompt,
                )

                full_transcript = (stt_result.get("full_text") or "").strip()
                segments = stt_result.get("segments") or []
                actual_duration = stt_result.get("duration") or run.duration_seconds or 0.0

                timing_metrics, slide_transcripts = align_transcript_to_slides(
                    segments=segments,
                    events=events_dicts,
                    total_slides=run.total_slides,
                    actual_duration_seconds=actual_duration,
                )

                # Persist transcript & aligned slide transcripts IMMEDIATELY before any evaluation!
                run.transcript = full_transcript
                run.transcript_segments = segments
                run.duration_seconds = timing_metrics["total_duration_seconds"]
                run.timing_metrics = timing_metrics
                run.slide_transcripts = slide_transcripts
                db.commit()
                db.refresh(run)

                self._finish_job(db, active_job, status="succeeded")
                active_job = None
                logger.info(
                    "Presentation Session #%s STT complete (%d words, %.1fs, %d slides aligned).",
                    session_id,
                    len(full_transcript.split()),
                    run.duration_seconds or 0.0,
                    len(slide_transcripts),
                )

            # --- Stage 2: Objective acoustic speech metrics (non-fatal if audio already purged) ---
            if (
                run.speech_metrics is None
                and run.audio_status == "active"
                and run.audio_path
                and os.path.exists(run.audio_path)
            ):
                active_job = self._start_job(db, session_id, "presentation_audio_metrics")
                try:
                    metrics = audio_analysis_service.analyze_speech(
                        audio_path=run.audio_path,
                        transcript=run.transcript or "",
                    )
                    run.speech_metrics = metrics
                    db.commit()
                    self._finish_job(db, active_job, status="succeeded")
                except Exception as metric_err:
                    logger.warning(
                        "Non-fatal audio metrics warning for Presentation Session #%s: %s",
                        session_id,
                        metric_err,
                    )
                    self._finish_job(db, active_job, status="failed", error_code=type(metric_err).__name__)
                finally:
                    active_job = None

            # --- Stage 3: Evaluation stage hook (Phase 12.4) ---
            run.processing_status = "evaluating"
            run.evaluation_json = None
            db.commit()
            active_job = self._start_job(db, session_id, "presentation_evaluation")
            self._run_evaluation_stage(db=db, session_id=session_id, run=run)
            self._finish_job(db, active_job, status="succeeded")
            active_job = None

            # --- Complete ---
            run.processing_status = "completed"
            run.error_message = None
            if session_obj.status == "in_progress":
                session_obj.status = "completed"
                session_obj.ended_at = datetime.utcnow()
            db.commit()
            logger.info("Presentation Session #%s background processing completed.", session_id)

        except Exception as exc:
            logger.error(
                "Error in PresentationProcessingPipeline for Session #%s: %s",
                session_id,
                exc,
                exc_info=True,
            )
            self._finish_job(db, active_job, status="failed", error_code=type(exc).__name__)
            if run is not None:
                try:
                    run.processing_status = "failed"
                    run.error_message = str(exc)
                    db.commit()
                except Exception as db_err:
                    logger.error("Failed to persist PresentationRun error status: %s", db_err)
                    db.rollback()
        finally:
            if is_internal_session:
                db.close()


presentation_processing_pipeline = PresentationProcessingPipeline()

