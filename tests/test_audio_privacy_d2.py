"""
Unit & Integration Tests for D2: Expired Mode B (PresentationRun) Audio Privacy Purge.

Acceptance criteria verified:
1. Expired Mode B PresentationRun audio (> retention_hours) is deleted from disk,
   audio_path is cleared to None, audio_status becomes 'purged', while transcript,
   slide_transcripts, timing_metrics, speech_metrics, and evaluation_json remain intact.
2. Fresh Mode B runs and re-recorded runs in older sessions (old created_at, recent updated_at)
   are NOT purged.
3. Actively processing Mode B runs (queued, transcribing, evaluating) are NEVER purged,
   even if updated_at appears older than the cutoff.
4. Calling purge_expired_audio_recordings twice in a row is safe and idempotent.
5. POST /api/privacy/purge-expired-audios purges expired audio across BOTH Mode A and Mode B,
   while preserving newly re-recorded audio in an older Mode B session.
"""
import datetime
import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.config import settings
from app.core.security import create_access_token, hash_password
from app.models.answer import Answer
from app.models.presentation_run import PresentationRun
from app.models.project import ThesisProject
from app.models.question import Question
from app.models.session import PracticeSession
from app.models.user import User
from app.services.audio_privacy_service import audio_privacy_service
from app.services.presentation_processing_pipeline import presentation_processing_pipeline


def _seed_student_and_project(db, email: str = "d2_student@student.edu.vn"):
    student = User(
        email=email,
        name="Sinh Viên Kiểm Thử D2",
        role="student",
        password_hash=hash_password("password123"),
        is_active=True,
    )
    db.add(student)
    db.commit()
    db.refresh(student)

    project = ThesisProject(
        student_id=student.id,
        title="Đồ án Kiểm thử Vòng đời Audio Mode B",
        topic="Kỹ thuật phần mềm",
        status="IN_PROGRESS",
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return student, project


def _create_mode_b_run(
    db,
    project_id: int,
    audio_path: Path,
    *,
    processing_status: str = "completed",
    audio_status: str = "active",
    created_at: datetime.datetime,
    updated_at: datetime.datetime,
    with_report_data: bool = True,
):
    session_obj = PracticeSession(
        project_id=project_id,
        mode="full_presentation",
        status="completed" if processing_status == "completed" else "in_progress",
        started_at=created_at,
    )
    db.add(session_obj)
    db.commit()
    db.refresh(session_obj)

    run = PresentationRun(
        session_id=session_obj.id,
        document_filename="BaoVe_ModeB.pptx",
        document_version=1,
        total_slides=2,
        slides_manifest=[
            {"slide_index": 1, "title": "Mở đầu", "has_text": True, "text_preview": "Giới thiệu", "image_rel_path": "s1.png"},
            {"slide_index": 2, "title": "Kiến trúc", "has_text": True, "text_preview": "FastAPI", "image_rel_path": "s2.png"},
        ],
        audio_path=str(audio_path),
        audio_mime_type="audio/webm",
        audio_status=audio_status,
        duration_seconds=45.0,
        processing_status=processing_status,
        transcript="Kính thưa hội đồng, em xin trình bày kiến trúc hệ thống." if with_report_data else None,
        transcript_segments=[{"start": 0.0, "end": 12.0, "text": "Kính thưa hội đồng"}] if with_report_data else None,
        slide_transcripts=[{"slide_index": 1, "text": "Kính thưa hội đồng"}] if with_report_data else None,
        timing_metrics={"total_duration_seconds": 45.0, "total_visits": 2, "skipped_slides": []} if with_report_data else None,
        speech_metrics={"speaking_rate_wpm": 132.0, "fluency_score": 8.4} if with_report_data else None,
        evaluation_json={"overall_score": 8.2, "holistic": {"structure_feedback": "Mạch lạc"}} if with_report_data else None,
        created_at=created_at,
        updated_at=updated_at,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return session_obj, run


def test_d2_purges_expired_mode_b_audio_and_preserves_report_data(db_session):
    _, project = _seed_student_and_project(db_session, email="d2_expired@student.edu.vn")
    now = datetime.datetime.utcnow()

    with tempfile.TemporaryDirectory(prefix="thesisai_d2_expired_") as tmp_dir:
        audio_dir = Path(tmp_dir) / "session_expired"
        audio_dir.mkdir(parents=True, exist_ok=True)
        expired_file = audio_dir / "presentation_expired.webm"
        expired_file.write_bytes(b"EXPIRED_MODE_B_AUDIO_BYTES" * 10)
        assert expired_file.is_file()

        _, run = _create_mode_b_run(
            db_session,
            project.id,
            expired_file,
            processing_status="completed",
            created_at=now - datetime.timedelta(hours=30),
            updated_at=now - datetime.timedelta(hours=25),
            with_report_data=True,
        )

        # 1st purge: deletes physical file & updates audio_status, preserving all report artifacts
        purged_1 = audio_privacy_service.purge_expired_audio_recordings(db_session, retention_hours=24)
        assert purged_1 == 1
        assert not expired_file.exists(), "Expired Mode B audio file must be deleted from disk"
        assert not audio_dir.exists(), "Empty parent folder should be cleaned up"

        db_session.refresh(run)
        assert run.audio_path is None
        assert run.audio_status == "purged"
        assert run.transcript == "Kính thưa hội đồng, em xin trình bày kiến trúc hệ thống."
        assert run.transcript_segments == [{"start": 0.0, "end": 12.0, "text": "Kính thưa hội đồng"}]
        assert run.slide_transcripts == [{"slide_index": 1, "text": "Kính thưa hội đồng"}]
        assert run.timing_metrics == {"total_duration_seconds": 45.0, "total_visits": 2, "skipped_slides": []}
        assert run.speech_metrics == {"speaking_rate_wpm": 132.0, "fluency_score": 8.4}
        assert run.evaluation_json == {"overall_score": 8.2, "holistic": {"structure_feedback": "Mạch lạc"}}

        # 2nd purge: idempotent and safe
        purged_2 = audio_privacy_service.purge_expired_audio_recordings(db_session, retention_hours=24)
        assert purged_2 == 0


def test_d2_skips_fresh_rerecorded_and_in_flight_mode_b_runs(db_session):
    _, project = _seed_student_and_project(db_session, email="d2_guards@student.edu.vn")
    now = datetime.datetime.utcnow()

    with tempfile.TemporaryDirectory(prefix="thesisai_d2_guards_") as tmp_dir:
        tmp_path = Path(tmp_dir)

        def _make_audio(name: str) -> Path:
            p = tmp_path / name
            p.write_bytes(b"MODE_B_AUDIO_" + name.encode("utf-8") * 20)
            return p

        # 1. Fresh completed run (1h old) -> MUST KEEP
        fresh_file = _make_audio("fresh.webm")
        _, fresh_run = _create_mode_b_run(
            db_session,
            project.id,
            fresh_file,
            processing_status="completed",
            created_at=now - datetime.timedelta(hours=1),
            updated_at=now - datetime.timedelta(hours=1),
        )

        # 2. Re-recorded in an OLD session (created 48h ago, re-recorded 2h ago) -> MUST KEEP
        rerecord_file = _make_audio("rerecorded_in_old_session.webm")
        _, rerecord_run = _create_mode_b_run(
            db_session,
            project.id,
            rerecord_file,
            processing_status="completed",
            created_at=now - datetime.timedelta(hours=48),
            updated_at=now - datetime.timedelta(hours=2),
        )

        # 3. Actively processing runs (queued / transcribing / evaluating), even if old -> MUST KEEP
        in_flight_entries = []
        for active_status in ("queued", "transcribing", "evaluating"):
            f = _make_audio(f"inflight_{active_status}.webm")
            _, r = _create_mode_b_run(
                db_session,
                project.id,
                f,
                processing_status=active_status,
                created_at=now - datetime.timedelta(hours=36),
                updated_at=now - datetime.timedelta(hours=30),
                with_report_data=False,
            )
            in_flight_entries.append((f, r))

        # 4. Expired failed run (30h old) -> SHOULD PURGE
        failed_expired_file = _make_audio("failed_expired.webm")
        _, failed_run = _create_mode_b_run(
            db_session,
            project.id,
            failed_expired_file,
            processing_status="failed",
            created_at=now - datetime.timedelta(hours=30),
            updated_at=now - datetime.timedelta(hours=30),
            with_report_data=False,
        )

        purged_count = audio_privacy_service.purge_expired_audio_recordings(db_session, retention_hours=24)
        assert purged_count == 1, f"Expected only the 1 expired failed run to be purged, got {purged_count}"

        # Expired failed run purged
        assert not failed_expired_file.exists()
        db_session.refresh(failed_run)
        assert failed_run.audio_status == "purged"
        assert failed_run.audio_path is None

        # Fresh & re-recorded runs untouched
        for path_obj, run_obj in [(fresh_file, fresh_run), (rerecord_file, rerecord_run)]:
            assert path_obj.is_file()
            db_session.refresh(run_obj)
            assert run_obj.audio_status == "active"
            assert run_obj.audio_path == str(path_obj)

        # In-flight runs untouched
        for path_obj, run_obj in in_flight_entries:
            assert path_obj.is_file()
            db_session.refresh(run_obj)
            assert run_obj.audio_status == "active"
            assert run_obj.audio_path == str(path_obj)


def test_d2_maintenance_endpoint_purges_both_modes_and_rerecord_resets_clock(
    db_session, test_session_factory, api_client
):
    student, project = _seed_student_and_project(db_session, email="d2_endpoint@student.edu.vn")
    now = datetime.datetime.utcnow()
    token = create_access_token({"sub": str(student.id), "email": student.email, "role": student.role})
    headers = {"Authorization": f"Bearer {token}"}

    orig_storage = settings.STORAGE_DIR
    orig_process = presentation_processing_pipeline.process_presentation

    def _stub_complete_run(session_id: int, *args, **kwargs):
        # Mark re-recorded run completed in its own session without calling Whisper/Ollama
        bg_db = test_session_factory()
        try:
            run_obj = (
                bg_db.query(PresentationRun)
                .filter(PresentationRun.session_id == session_id)
                .first()
            )
            if run_obj:
                run_obj.processing_status = "completed"
                bg_db.commit()
        finally:
            bg_db.close()

    presentation_processing_pipeline.process_presentation = _stub_complete_run

    try:
        with tempfile.TemporaryDirectory(prefix="thesisai_d2_api_") as tmp_dir:
            settings.STORAGE_DIR = tmp_dir
            tmp_path = Path(tmp_dir)

            # 1. Expired Mode A Answer (> 24h)
            mode_a_session = PracticeSession(
                project_id=project.id,
                mode="question_answer",
                status="completed",
                started_at=now - datetime.timedelta(hours=30),
            )
            db_session.add(mode_a_session)
            db_session.commit()
            db_session.refresh(mode_a_session)

            question = Question(
                session_id=mode_a_session.id,
                order_index=1,
                question_text="Kiến trúc hệ thống gồm những tầng nào?",
                difficulty="easy",
                topic_competency="Kiến trúc",
                expected_answer_outline="- API\n- Service\n- Repository",
                source_chunk_ids=[],
                recommended_seconds=90,
            )
            db_session.add(question)
            db_session.commit()
            db_session.refresh(question)

            expired_mode_a_file = tmp_path / "mode_a_expired.webm"
            expired_mode_a_file.write_bytes(b"EXPIRED_MODE_A" * 20)
            expired_answer = Answer(
                question_id=question.id,
                audio_path=str(expired_mode_a_file),
                audio_mime_type="audio/webm",
                duration_seconds=10.0,
                transcript="Gồm ba tầng chính.",
                processing_status="completed",
                audio_status="active",
                created_at=now - datetime.timedelta(hours=26),
                updated_at=now - datetime.timedelta(hours=26),
            )
            db_session.add(expired_answer)
            db_session.commit()
            db_session.refresh(expired_answer)

            # 2. Expired Mode B PresentationRun (> 24h)
            expired_mode_b_file = tmp_path / "mode_b_expired.webm"
            expired_mode_b_file.write_bytes(b"EXPIRED_MODE_B" * 20)
            _, expired_mode_b_run = _create_mode_b_run(
                db_session,
                project.id,
                expired_mode_b_file,
                processing_status="completed",
                created_at=now - datetime.timedelta(hours=30),
                updated_at=now - datetime.timedelta(hours=26),
            )

            # 3. Old Mode B session (48h old) that student re-records RIGHT NOW via API
            old_replaced_file = tmp_path / "mode_b_old_replaced.webm"
            old_replaced_file.write_bytes(b"OLD_RECORDING" * 20)
            old_session, old_run = _create_mode_b_run(
                db_session,
                project.id,
                old_replaced_file,
                processing_status="completed",
                created_at=now - datetime.timedelta(hours=48),
                updated_at=now - datetime.timedelta(hours=48),
            )

            events_json = json.dumps([
                {"slide_index": 1, "elapsed_ms": 0, "event_type": "start"},
                {"slide_index": 2, "elapsed_ms": 15000, "event_type": "next"},
            ])
            res_rerecord = api_client.post(
                f"/api/practice/sessions/{old_session.id}/presentation/submit",
                headers=headers,
                files={"file": ("new_take.webm", io.BytesIO(b"\x1a\x45\xdf\xa3" + b"N" * 512), "audio/webm")},
                data={"events_json": events_json, "duration_seconds": "30.0"},
            )
            assert res_rerecord.status_code == 200, res_rerecord.text

            db_session.refresh(old_run)
            assert old_run.audio_status == "active"
            assert old_run.audio_path and os.path.exists(old_run.audio_path)
            assert not old_replaced_file.exists(), "Re-recording should clean up replaced file"

            # Trigger maintenance endpoint -> must purge exactly 2 (1 Mode A + 1 expired Mode B)
            res_purge = api_client.post("/api/privacy/purge-expired-audios", headers=headers)
            assert res_purge.status_code == 200, res_purge.text
            assert res_purge.json()["purged_count"] == 2

            assert not expired_mode_a_file.exists()
            assert not expired_mode_b_file.exists()
            db_session.refresh(expired_answer)
            db_session.refresh(expired_mode_b_run)
            db_session.refresh(old_run)
            assert expired_answer.audio_status == "purged"
            assert expired_answer.transcript == "Gồm ba tầng chính."
            assert expired_mode_b_run.audio_status == "purged"
            assert expired_mode_b_run.evaluation_json is not None
            # Re-recorded file in the 48h-old session must survive because updated_at was refreshed
            assert old_run.audio_status == "active"
            assert old_run.audio_path and os.path.exists(old_run.audio_path)

            # Calling maintenance endpoint again is idempotent
            res_purge_2 = api_client.post("/api/privacy/purge-expired-audios", headers=headers)
            assert res_purge_2.status_code == 200
            assert res_purge_2.json()["purged_count"] == 0
    finally:
        settings.STORAGE_DIR = orig_storage
        presentation_processing_pipeline.process_presentation = orig_process
