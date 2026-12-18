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
import asyncio
import datetime
import io
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from app.core.config import settings
from app.core.security import create_access_token, hash_password
from app.main import _periodic_audio_purge_loop, app
from app.models.answer import Answer
from app.models.presentation_run import PresentationRun
from app.models.project import ThesisProject
from app.models.question import Question
from app.models.session import PracticeSession
from app.models.slide_event import PresentationSlideEvent
from app.models.user import User
from app.services.audio_analysis_service import audio_analysis_service
from app.services.audio_privacy_service import (
    audio_privacy_service,
    run_scheduled_audio_purge_once,
)
from app.services.embedding_service import embedding_service
from app.services.presentation_evaluation_service import presentation_evaluation_service
from app.services.presentation_processing_pipeline import presentation_processing_pipeline
from app.services.presentation_timing_service import align_transcript_to_slides
from app.services.stt_service import stt_service
from tests.conftest import bind_test_database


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
    lecturer = User(
        email="d2_lecturer@lecturer.edu.vn",
        name="Giảng Viên Kiểm Thử P1a",
        role="lecturer",
        password_hash=hash_password("password123"),
        is_active=True,
    )
    admin = User(
        email="d2_admin@admin.edu.vn",
        name="Quản Trị Viên Kiểm Thử P1a",
        role="admin",
        password_hash=hash_password("password123"),
        is_active=True,
    )
    db_session.add_all([lecturer, admin])
    db_session.commit()
    db_session.refresh(lecturer)
    db_session.refresh(admin)

    now = datetime.datetime.utcnow()
    student_headers = {
        "Authorization": f"Bearer {create_access_token({'sub': str(student.id), 'email': student.email, 'role': student.role})}"
    }
    lecturer_headers = {
        "Authorization": f"Bearer {create_access_token({'sub': str(lecturer.id), 'email': lecturer.email, 'role': lecturer.role})}"
    }
    admin_headers = {
        "Authorization": f"Bearer {create_access_token({'sub': str(admin.id), 'email': admin.email, 'role': admin.role})}"
    }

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
                headers=student_headers,
                files={"file": ("new_take.webm", io.BytesIO(b"\x1a\x45\xdf\xa3" + b"N" * 512), "audio/webm")},
                data={"events_json": events_json, "duration_seconds": "30.0"},
            )
            assert res_rerecord.status_code == 200, res_rerecord.text

            db_session.refresh(old_run)
            assert old_run.audio_status == "active"
            assert old_run.audio_path and os.path.exists(old_run.audio_path)
            assert not old_replaced_file.exists(), "Re-recording should clean up replaced file"

            # P1a RBAC checks: unauthenticated -> 401, student -> 403, lecturer -> 403
            # Files and DB rows MUST stay completely untouched when access is denied.
            res_unauth = api_client.post("/api/privacy/purge-expired-audios")
            assert res_unauth.status_code == 401

            res_student_denied = api_client.post(
                "/api/privacy/purge-expired-audios", headers=student_headers
            )
            assert res_student_denied.status_code == 403

            res_lecturer_denied = api_client.post(
                "/api/privacy/purge-expired-audios", headers=lecturer_headers
            )
            assert res_lecturer_denied.status_code == 403

            assert expired_mode_a_file.is_file()
            assert expired_mode_b_file.is_file()
            db_session.refresh(expired_answer)
            db_session.refresh(expired_mode_b_run)
            assert expired_answer.audio_status == "active"
            assert expired_mode_b_run.audio_status == "active"

            # Trigger maintenance endpoint as admin -> must purge exactly 2 (1 Mode A + 1 expired Mode B)
            res_purge = api_client.post("/api/privacy/purge-expired-audios", headers=admin_headers)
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

            # Student can STILL manually purge their own session audio (owner permission preserved!)
            res_owner_purge = api_client.post(
                f"/api/practice/sessions/{old_session.id}/purge-all-audio",
                headers=student_headers,
            )
            assert res_owner_purge.status_code == 200, res_owner_purge.text
            assert res_owner_purge.json()["purged_count"] == 1
            db_session.refresh(old_run)
            assert old_run.audio_status == "purged"

            # Calling maintenance endpoint again as admin is idempotent
            res_purge_2 = api_client.post("/api/privacy/purge-expired-audios", headers=admin_headers)
            assert res_purge_2.status_code == 200
            assert res_purge_2.json()["purged_count"] == 0
    finally:
        settings.STORAGE_DIR = orig_storage
        presentation_processing_pipeline.process_presentation = orig_process


def test_p1_rerecord_during_purge_recheck_protects_new_audio(db_session):
    """
    P1b safety guard: if a student re-records an expired Mode B run right after candidate
    selection (path changes / status becomes queued / updated_at refreshed), the conditional
    UPDATE claim returns 0 and the newly uploaded file is NEVER deleted.
    """
    _, project = _seed_student_and_project(db_session, email="p1_race_guard@student.edu.vn")
    now = datetime.datetime.utcnow()

    with tempfile.TemporaryDirectory(prefix="thesisai_p1_race_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        old_file = tmp_path / "old_take.webm"
        new_file = tmp_path / "new_take.webm"
        old_file.write_bytes(b"OLD_TAKE" * 20)
        new_file.write_bytes(b"NEW_TAKE" * 20)

        _, run = _create_mode_b_run(
            db_session,
            project.id,
            old_file,
            processing_status="completed",
            created_at=now - datetime.timedelta(hours=48),
            updated_at=now - datetime.timedelta(hours=30),
        )

        # Simulate re-recording updating the DB row to new_file + queued right before purge claim
        run.audio_path = str(new_file)
        run.processing_status = "queued"
        run.updated_at = now
        db_session.commit()

        purged = audio_privacy_service.purge_expired_audio_recordings(db_session, retention_hours=24)
        assert purged == 0
        assert new_file.is_file(), "Newly re-recorded file must never be deleted"
        db_session.refresh(run)
        assert run.audio_status == "active"
        assert run.audio_path == str(new_file)


def test_p0_p1_intersection_48h_interrupted_runs_recovered_then_purged_on_lifespan(
    test_session_factory,
):
    """
    Verify P0 -> P1 startup order on 48h-old interrupted Mode B runs:
    - Run A ('evaluating', 48h old, full saved transcript + expired audio file):
      P0 recovers to 'failed' preserving updated_at=48h ago; P1 purges the expired audio
      while keeping transcript/timing/metrics intact; retry returns 200 with 0 Whisper calls.
    - Run B ('transcribing', 48h old, NO transcript + expired audio file):
      P0 recovers to 'failed' preserving updated_at=48h ago; P1 purges the expired audio;
      retry returns 400 (needs re-record) and new submit returns 200.
    """
    import re

    orig_storage = settings.STORAGE_DIR
    orig_transcribe = stt_service.transcribe_audio
    orig_analyze = audio_analysis_service.analyze_speech
    orig_embed = embedding_service.embed_batch
    orig_ollama = presentation_evaluation_service._post_ollama_chat

    whisper_calls = {"count": 0}

    def _mock_whisper(audio_path, language="vi", initial_prompt=None):
        whisper_calls["count"] += 1
        return {
            "full_text": "Em trình bày lại mục tiêu và kiến trúc của hệ thống bảo vệ đồ án.",
            "duration": 36.0,
            "segments": [
                {"start": 1.0, "end": 16.0, "text": "Em trình bày lại mục tiêu của hệ thống bảo vệ đồ án."},
                {"start": 18.0, "end": 35.0, "text": "Tiếp theo là kiến trúc backend sử dụng FastAPI và PostgreSQL."},
            ],
        }

    def _mock_ollama(system_prompt, user_prompt, schema, num_predict):
        if "slides" in (schema.get("properties") or {}):
            indices = sorted({int(m) for m in re.findall(r"Slide\s+(\d+)", user_prompt)}) or [1, 2]
            return json.dumps(
                {
                    "slides": [
                        {
                            "slide_index": idx,
                            "alignment_status": "aligned",
                            "comment": f"Nội dung Slide {idx} trình bày rõ ràng.",
                            "thesis_comparison": "Khớp tài liệu đồ án.",
                            "suggestion": "Bổ sung số liệu minh họa.",
                        }
                        for idx in indices
                    ]
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "overall_score": 8.0,
                "structure_feedback": "Bố cục rõ ràng.",
                "transition_feedback": "Chuyển ý tự nhiên.",
                "results_explanation_feedback": "Giải thích kết quả đầy đủ.",
                "overall_summary": "Bài thuyết trình tốt.",
                "improvements": ["Bổ sung thêm biểu đồ so sánh."],
            },
            ensure_ascii=False,
        )

    stt_service.transcribe_audio = _mock_whisper
    audio_analysis_service.analyze_speech = lambda audio_path, transcript: {
        "speaking_rate_wpm": 130.0,
        "hesitation_pauses_count": 0,
        "fluency_score": 8.5,
    }
    embedding_service.embed_batch = lambda texts, batch_size=16: [
        embedding_service._fallback_embedding(t) for t in texts
    ]
    presentation_evaluation_service._post_ollama_chat = _mock_ollama

    try:
        with tempfile.TemporaryDirectory(prefix="thesisai_p0_p1_join_") as tmp_dir:
            settings.STORAGE_DIR = tmp_dir
            tmp_path = Path(tmp_dir)
            old_48h = (datetime.datetime.utcnow() - datetime.timedelta(hours=48)).replace(microsecond=0)

            audio_with_transcript = tmp_path / "old_eval_audio.webm"
            audio_with_transcript.write_bytes(b"\x1a\x45\xdf\xa3" + b"E" * 1024)
            audio_without_transcript = tmp_path / "old_stt_audio.webm"
            audio_without_transcript.write_bytes(b"\x1a\x45\xdf\xa3" + b"S" * 1024)

            saved_segments = [
                {"start": 1.0, "end": 16.0, "text": "Giới thiệu mục tiêu nghiên cứu của đồ án tốt nghiệp."},
                {"start": 18.0, "end": 35.0, "text": "Thiết kế kiến trúc backend FastAPI kết hợp PostgreSQL."},
            ]
            saved_timing, saved_slide_transcripts = align_transcript_to_slides(
                segments=saved_segments,
                events=[
                    {"slide_index": 1, "elapsed_ms": 0, "event_type": "start"},
                    {"slide_index": 2, "elapsed_ms": 17000, "event_type": "next"},
                ],
                total_slides=2,
                actual_duration_seconds=36.0,
            )

            db = test_session_factory()
            try:
                student, project = _seed_student_and_project(db, email="p0_p1_join@student.edu.vn")
                headers = {
                    "Authorization": f"Bearer {create_access_token({'sub': str(student.id), 'email': student.email, 'role': student.role})}"
                }

                s_with_tr, r_with_tr = _create_mode_b_run(
                    db,
                    project.id,
                    audio_with_transcript,
                    processing_status="evaluating",
                    created_at=old_48h,
                    updated_at=old_48h,
                    with_report_data=False,
                )
                r_with_tr.transcript = "Giới thiệu mục tiêu nghiên cứu. Thiết kế kiến trúc backend FastAPI."
                r_with_tr.transcript_segments = saved_segments
                r_with_tr.slide_transcripts = saved_slide_transcripts
                r_with_tr.timing_metrics = saved_timing
                r_with_tr.speech_metrics = {"speaking_rate_wpm": 126.0, "fluency_score": 8.2}
                db.add_all([
                    PresentationSlideEvent(session_id=s_with_tr.id, slide_index=1, event_type="start", elapsed_ms=0),
                    PresentationSlideEvent(session_id=s_with_tr.id, slide_index=2, event_type="next", elapsed_ms=17000),
                ])

                s_no_tr, r_no_tr = _create_mode_b_run(
                    db,
                    project.id,
                    audio_without_transcript,
                    processing_status="transcribing",
                    created_at=old_48h,
                    updated_at=old_48h,
                    with_report_data=False,
                )
                db.add_all([
                    PresentationSlideEvent(session_id=s_no_tr.id, slide_index=1, event_type="start", elapsed_ms=0),
                    PresentationSlideEvent(session_id=s_no_tr.id, slide_index=2, event_type="next", elapsed_ms=17000),
                ])
                db.commit()
                # Reset updated_at to old_48h after seeding report fields (bypassing ORM onupdate)
                db.query(PresentationRun).filter(
                    PresentationRun.id.in_([r_with_tr.id, r_no_tr.id])
                ).update({PresentationRun.updated_at: old_48h}, synchronize_session=False)
                db.commit()

                s_with_tr_id, r_with_tr_id = s_with_tr.id, r_with_tr.id
                s_no_tr_id, r_no_tr_id = s_no_tr.id, r_no_tr.id
            finally:
                db.close()

            # Start real lifespan with BOTH P0 recovery AND P1 startup audio purge enabled
            with bind_test_database(
                test_session_factory,
                enable_startup_recovery=True,
                enable_periodic_purge=True,
            ):
                with TestClient(app) as client:
                    vdb = test_session_factory()
                    try:
                        run_a = vdb.get(PresentationRun, r_with_tr_id)
                        run_b = vdb.get(PresentationRun, r_no_tr_id)

                        # Both recovered to failed AND expired 48h audio files purged immediately
                        assert run_a.processing_status == "failed"
                        assert run_a.audio_status == "purged"
                        assert run_a.audio_path is None
                        assert not audio_with_transcript.exists()
                        assert run_a.transcript is not None
                        assert run_a.slide_transcripts == saved_slide_transcripts

                        assert run_b.processing_status == "failed"
                        assert run_b.audio_status == "purged"
                        assert run_b.audio_path is None
                        assert not audio_without_transcript.exists()
                    finally:
                        vdb.close()

                    # Run A still has full transcript -> retry succeeds with 0 Whisper calls!
                    res_a = client.post(
                        f"/api/practice/sessions/{s_with_tr_id}/presentation/retry",
                        headers=headers,
                    )
                    assert res_a.status_code == 200, res_a.text
                    assert whisper_calls["count"] == 0

                    # Run B has neither audio nor transcript -> retry returns 400, re-submit returns 200
                    res_b_retry = client.post(
                        f"/api/practice/sessions/{s_no_tr_id}/presentation/retry",
                        headers=headers,
                    )
                    assert res_b_retry.status_code == 400
                    assert "thu âm lại" in res_b_retry.json()["detail"].lower()

                    events_json = json.dumps([
                        {"slide_index": 1, "elapsed_ms": 0, "event_type": "start"},
                        {"slide_index": 2, "elapsed_ms": 17000, "event_type": "next"},
                    ])
                    res_b_submit = client.post(
                        f"/api/practice/sessions/{s_no_tr_id}/presentation/submit",
                        headers=headers,
                        files={"file": ("new_take.webm", io.BytesIO(b"\x1a\x45\xdf\xa3" + b"R" * 512), "audio/webm")},
                        data={"events_json": events_json, "duration_seconds": "36.0"},
                    )
                    assert res_b_submit.status_code == 200, res_b_submit.text
                    assert whisper_calls["count"] == 1
    finally:
        settings.STORAGE_DIR = orig_storage
        stt_service.transcribe_audio = orig_transcribe
        audio_analysis_service.analyze_speech = orig_analyze
        embedding_service.embed_batch = orig_embed
        presentation_evaluation_service._post_ollama_chat = orig_ollama


def test_p1_periodic_scheduler_two_sweeps_error_recovery_concurrent_admin_and_shutdown(
    test_session_factory, api_client
):
    """
    Verify P1b scheduler without waiting 60 minutes:
    1. Trigger 2 consecutive sweeps via asyncio.Event:
       - Sweep 1 fails with a simulated error -> logged, scheduler survives.
       - Sweep 2 succeeds and purges expired audio file on disk + DB.
    2. Concurrent scheduled sweep + manual admin endpoint share `_purge_lock` safely.
    3. Clean shutdown: setting `stop_event` while a sweep is running waits for it to finish.
    """
    db = test_session_factory()
    try:
        _, project = _seed_student_and_project(db, email="p1_sched@student.edu.vn")
        admin = User(
            email="p1_sched_admin@admin.edu.vn",
            name="Admin Scheduler Test",
            role="admin",
            password_hash=hash_password("password123"),
            is_active=True,
        )
        db.add(admin)
        db.commit()
        db.refresh(admin)
        admin_headers = {
            "Authorization": f"Bearer {create_access_token({'sub': str(admin.id), 'email': admin.email, 'role': admin.role})}"
        }
        project_id = project.id
    finally:
        db.close()

    now = datetime.datetime.utcnow()

    with tempfile.TemporaryDirectory(prefix="thesisai_p1_sched_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        f1 = tmp_path / "sched_expired_1.webm"
        f2 = tmp_path / "sched_expired_2.webm"
        f1.write_bytes(b"SCHED_AUDIO_1" * 20)
        f2.write_bytes(b"SCHED_AUDIO_2" * 20)

        seed_db = test_session_factory()
        try:
            _, run1 = _create_mode_b_run(
                seed_db,
                project_id,
                f1,
                processing_status="completed",
                created_at=now - datetime.timedelta(hours=30),
                updated_at=now - datetime.timedelta(hours=26),
            )
            _, run2 = _create_mode_b_run(
                seed_db,
                project_id,
                f2,
                processing_status="completed",
                created_at=now - datetime.timedelta(hours=30),
                updated_at=now - datetime.timedelta(hours=26),
            )
            run1_id, run2_id = run1.id, run2.id
        finally:
            seed_db.close()

        sweep_events = []
        sweep3_started = threading.Event()
        allow_sweep3_finish = threading.Event()
        sweep3_finished = threading.Event()

        def _controlled_purge() -> int:
            call_num = len(sweep_events) + 1
            if call_num == 1:
                sweep_events.append("fail_1")
                raise RuntimeError("Simulated transient DB failure on sweep 1")
            if call_num == 2:
                purged = run_scheduled_audio_purge_once(retention_hours=24)
                sweep_events.append(f"ok_2:{purged}")
                return purged
            sweep_events.append("start_3")
            sweep3_started.set()
            allow_sweep3_finish.wait(timeout=5.0)
            purged = run_scheduled_audio_purge_once(retention_hours=24)
            sweep_events.append(f"done_3:{purged}")
            sweep3_finished.set()
            return purged

        async def _drive_scheduler():
            stop_event = asyncio.Event()
            trigger_event = asyncio.Event()
            task = asyncio.create_task(
                _periodic_audio_purge_loop(
                    stop_event=stop_event,
                    interval_seconds=3600.0,
                    purge_fn=_controlled_purge,
                    trigger_event=trigger_event,
                )
            )
            try:
                # Sweep 1: fails -> loop must survive!
                await asyncio.sleep(0.02)
                trigger_event.set()
                for _ in range(50):
                    if len(sweep_events) >= 1:
                        break
                    await asyncio.sleep(0.02)
                assert sweep_events == ["fail_1"]
                assert not task.done(), "Scheduler loop must stay alive after a sweep error"

                # Sweep 2: succeeds and runs concurrently with manual admin endpoint
                admin_result = {}

                def _call_admin_endpoint():
                    r = api_client.post("/api/privacy/purge-expired-audios", headers=admin_headers)
                    admin_result["status"] = r.status_code
                    admin_result["purged_count"] = r.json()["purged_count"]

                admin_thread = threading.Thread(target=_call_admin_endpoint)
                admin_thread.start()
                trigger_event.set()
                for _ in range(100):
                    if len(sweep_events) >= 2:
                        break
                    await asyncio.sleep(0.02)
                admin_thread.join(timeout=5.0)

                assert admin_result["status"] == 200
                sched_purged = int(sweep_events[1].split(":")[1])
                assert sched_purged + admin_result["purged_count"] == 2, (
                    f"Expected exactly 2 total purges across scheduled ({sched_purged}) "
                    f"and admin ({admin_result['purged_count']})"
                )

                # Sweep 3 + clean shutdown while in-flight
                trigger_event.set()
                for _ in range(50):
                    if sweep3_started.is_set():
                        break
                    await asyncio.sleep(0.02)
                assert sweep3_started.is_set()

                # Signal shutdown while sweep 3 is still running -> task must wait for it
                stop_event.set()
                await asyncio.sleep(0.05)
                assert not task.done(), "Shutdown must wait for in-flight sweep to complete"
                allow_sweep3_finish.set()
                await asyncio.wait_for(task, timeout=5.0)
                assert sweep3_finished.is_set()
            finally:
                allow_sweep3_finish.set()
                stop_event.set()
                if not task.done():
                    await asyncio.wait_for(task, timeout=5.0)

        asyncio.run(_drive_scheduler())

        assert not f1.exists() and not f2.exists()
        vdb = test_session_factory()
        try:
            assert vdb.get(PresentationRun, run1_id).audio_status == "purged"
            assert vdb.get(PresentationRun, run2_id).audio_status == "purged"
        finally:
            vdb.close()
