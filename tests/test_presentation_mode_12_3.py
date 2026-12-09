"""
Integration & Acceptance Tests for Phase 12.3:
Single-Pass Whisper STT, Max-Overlap Slide Transcript Alignment, Shared AI Worker Lock,
and Failure Recovery (preserving audio on STT error & preserving transcript on Eval error).
"""
import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.core.security import create_access_token, hash_password
from app.db.session import Base, get_db
from app.main import app
from app.models.job import ProcessingJob
from app.models.presentation_run import PresentationRun
from app.models.project import ThesisProject
from app.models.session import PracticeSession
from app.models.user import User
from app.services.ai_worker_lock import AI_WORKER_LOCK
from app.services.answer_processing_pipeline import answer_processing_pipeline
from app.services.audio_analysis_service import audio_analysis_service
from app.services.presentation_processing_pipeline import presentation_processing_pipeline
from app.services.presentation_timing_service import align_transcript_to_slides
from app.services.stt_service import stt_service

TEST_DATABASE_URL = "sqlite:///:memory:"
test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
Base.metadata.create_all(bind=test_engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


def test_align_transcript_to_slides_max_overlap_and_revisit():
    events = [
        {"slide_index": 1, "elapsed_ms": 0},
        {"slide_index": 2, "elapsed_ms": 20000},
        {"slide_index": 1, "elapsed_ms": 50000},
    ]
    segments = [
        {"start": 1.0, "end": 12.0, "text": "Kính chào hội đồng, em xin giới thiệu đề tài."},
        # Spans 18-24s: 2s in Visit 1 (slide 1) vs 4s in Visit 2 (slide 2) -> MUST assign to Visit 2!
        {"start": 18.0, "end": 24.0, "text": "Tiếp theo là kiến trúc ba tầng của hệ thống."},
        {"start": 28.0, "end": 46.0, "text": "Backend dùng FastAPI kết hợp PostgreSQL và pgvector."},
        # Revisit to slide 1 (50s -> actual audio end 62.5s)
        {"start": 51.0, "end": 61.5, "text": "Quay lại slide mở đầu để tóm tắt mục tiêu đã đạt được."},
    ]

    timing, slide_transcripts = align_transcript_to_slides(
        segments=segments,
        events=events,
        total_slides=3,
        actual_duration_seconds=62.5,
    )

    # Final visit ends at actual Whisper audio duration (62.5s)
    assert timing["total_duration_seconds"] == 62.5
    assert timing["visits"][2]["end_ms"] == 62500

    by_slide = {item["slide_index"]: item for item in slide_transcripts}
    # Slide 1: 2 separate visits preserved with distinct transcripts
    assert by_slide[1]["visit_count"] == 2
    assert by_slide[1]["total_duration_seconds"] == 32.5
    assert len(by_slide[1]["visits"]) == 2
    assert "Kính chào hội đồng" in by_slide[1]["visits"][0]["text"]
    assert "Quay lại slide mở đầu" in by_slide[1]["visits"][1]["text"]
    assert "kiến trúc ba tầng" not in by_slide[1]["full_text"]

    # Slide 2: received boundary segment 18-24s by max overlap (4s > 2s)
    assert by_slide[2]["visit_count"] == 1
    assert "kiến trúc ba tầng" in by_slide[2]["full_text"]
    assert "FastAPI" in by_slide[2]["full_text"]

    # Slide 3: skipped
    assert by_slide[3]["skipped"] is True
    assert by_slide[3]["word_count"] == 0
    assert by_slide[3]["full_text"] == ""
    print("PASS: test_align_transcript_to_slides_max_overlap_and_revisit")


def test_shared_ai_worker_lock_between_mode_a_and_mode_b():
    assert answer_processing_pipeline._worker_lock is AI_WORKER_LOCK
    assert presentation_processing_pipeline._worker_lock is AI_WORKER_LOCK
    assert answer_processing_pipeline._worker_lock is presentation_processing_pipeline._worker_lock
    print("PASS: test_shared_ai_worker_lock_between_mode_a_and_mode_b")


def test_stt_failure_and_eval_failure_recovery_pipeline():
    db = TestingSessionLocal()
    orig_storage = settings.STORAGE_DIR
    orig_transcribe = stt_service.transcribe_audio
    orig_analyze = audio_analysis_service.analyze_speech
    orig_eval_stage = presentation_processing_pipeline._run_evaluation_stage
    orig_session_local = None

    # Point pipeline's internal SessionLocal to our in-memory SQLite test DB
    import app.services.presentation_processing_pipeline as ppp_mod
    orig_session_local = ppp_mod.SessionLocal
    ppp_mod.SessionLocal = TestingSessionLocal

    try:
        with tempfile.TemporaryDirectory(prefix="thesisai_12_3_test_") as tmp_dir:
            settings.STORAGE_DIR = tmp_dir

            owner = User(
                email="stt_owner@student.edu.vn",
                name="Sinh Viên STT",
                role="student",
                password_hash=hash_password("password123"),
                is_active=True,
            )
            db.add(owner)
            db.commit()
            db.refresh(owner)

            project = ThesisProject(
                student_id=owner.id,
                title="Đồ án Kiểm thử 12.3",
                topic="Khoa học máy tính",
                status="IN_PROGRESS",
            )
            db.add(project)
            db.commit()
            db.refresh(project)

            session_obj = PracticeSession(
                project_id=project.id,
                mode="full_presentation",
                status="in_progress",
                knowledge_profile_version=1,
            )
            db.add(session_obj)
            db.commit()
            db.refresh(session_obj)

            run = PresentationRun(
                session_id=session_obj.id,
                document_filename="Demo_12_3.pptx",
                document_version=1,
                total_slides=2,
                slides_manifest=[
                    {"slide_index": 1, "title": "Mở đầu", "has_text": True, "image_rel_path": "s1.png"},
                    {"slide_index": 2, "title": "Kiến trúc", "has_text": True, "image_rel_path": "s2.png"},
                ],
                audio_status="none",
                processing_status="ready_to_record",
            )
            db.add(run)
            db.commit()

            headers = {"Authorization": f"Bearer {create_access_token({'sub': str(owner.id), 'role': 'student'})}"}
            fake_webm = b"\x1a\x45\xdf\xa3" + b"A" * 2048
            events_payload = json.dumps(
                [
                    {"slide_index": 1, "elapsed_ms": 0},
                    {"slide_index": 2, "elapsed_ms": 15000},
                ]
            )

            audio_analysis_service.analyze_speech = lambda audio_path, transcript: {
                "speaking_rate_wpm": 132.0,
                "hesitation_pauses_count": 1,
                "fluency_score": 8.4,
            }

            # Case 1: STT fails on initial submit -> audio MUST be preserved for retry!
            stt_calls = {"count": 0}

            def _stt_fail_first(audio_path, language="vi", initial_prompt=None):
                stt_calls["count"] += 1
                raise RuntimeError("Simulated Whisper STT failure")

            stt_service.transcribe_audio = _stt_fail_first

            res_sub = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/submit",
                headers=headers,
                files={"file": ("pres.webm", io.BytesIO(fake_webm), "audio/webm")},
                data={"events_json": events_payload, "duration_seconds": "30"},
            )
            assert res_sub.status_code == 200

            db.expire_all()
            run_after_fail = db.query(PresentationRun).filter(PresentationRun.session_id == session_obj.id).first()
            assert run_after_fail.processing_status == "failed"
            assert run_after_fail.audio_status == "active"
            assert run_after_fail.audio_path and os.path.exists(run_after_fail.audio_path)
            assert run_after_fail.transcript is None
            assert stt_calls["count"] == 1

            stt_jobs_failed = (
                db.query(ProcessingJob)
                .filter(
                    ProcessingJob.session_id == session_obj.id,
                    ProcessingJob.answer_id.is_(None),
                    ProcessingJob.job_type == "presentation_stt",
                )
                .all()
            )
            assert len(stt_jobs_failed) == 1 and stt_jobs_failed[0].status == "failed"
            print("PASS: STT failure preserved audio and logged ProcessingJob(answer_id=None, failed).")

            # Case 2: Retry -> STT succeeds & saves transcript, then Eval fails -> transcript MUST stay saved!
            def _stt_ok(audio_path, language="vi", initial_prompt=None):
                stt_calls["count"] += 1
                return {
                    "full_text": "Xin chào hội đồng. Đây là kiến trúc hệ thống.",
                    "duration": 31.4,
                    "segments": [
                        {"start": 1.0, "end": 12.0, "text": "Xin chào hội đồng."},
                        {"start": 16.0, "end": 29.0, "text": "Đây là kiến trúc hệ thống."},
                    ],
                }

            def _eval_fail_once(db, session_id, run):
                raise RuntimeError("Simulated Ollama unavailable during evaluation")

            stt_service.transcribe_audio = _stt_ok
            presentation_processing_pipeline._run_evaluation_stage = _eval_fail_once

            res_retry1 = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/retry",
                headers=headers,
            )
            assert res_retry1.status_code == 200
            assert res_retry1.json()["reused_saved_transcript"] is False
            assert stt_calls["count"] == 2

            db.expire_all()
            run_after_eval_fail = db.query(PresentationRun).filter(PresentationRun.session_id == session_obj.id).first()
            assert run_after_eval_fail.processing_status == "failed"
            assert run_after_eval_fail.transcript == "Xin chào hội đồng. Đây là kiến trúc hệ thống."
            assert run_after_eval_fail.slide_transcripts is not None
            assert run_after_eval_fail.duration_seconds == 31.4
            print("PASS: Eval failure after STT preserved saved transcript & aligned slide_transcripts.")

            # Case 3: Second retry -> MUST reuse saved transcript and SKIP Whisper completely (count stays 2!)
            presentation_processing_pipeline._run_evaluation_stage = lambda db, session_id, run: None

            res_retry2 = client.post(
                f"/api/practice/sessions/{session_obj.id}/presentation/retry",
                headers=headers,
            )
            assert res_retry2.status_code == 200
            assert res_retry2.json()["reused_saved_transcript"] is True
            assert stt_calls["count"] == 2, f"Expected Whisper to be skipped on retry, got {stt_calls['count']} calls!"

            # Confirm GET detail returns completed status + aligned slide_transcripts
            res_detail = client.get(f"/api/practice/sessions/{session_obj.id}", headers=headers)
            assert res_detail.status_code == 200
            pres = res_detail.json()["presentation"]
            assert pres["processing_status"] == "completed"
            assert pres["duration_seconds"] == 31.4
            assert len(pres["slide_transcripts"]) == 2
            assert "Xin chào hội đồng" in pres["slide_transcripts"][0]["full_text"]
            assert "kiến trúc hệ thống" in pres["slide_transcripts"][1]["full_text"]
            print("PASS: Second retry skipped Whisper and completed using preserved transcript!")
    finally:
        settings.STORAGE_DIR = orig_storage
        stt_service.transcribe_audio = orig_transcribe
        audio_analysis_service.analyze_speech = orig_analyze
        presentation_processing_pipeline._run_evaluation_stage = orig_eval_stage
        ppp_mod.SessionLocal = orig_session_local
        db.close()


if __name__ == "__main__":
    test_align_transcript_to_slides_max_overlap_and_revisit()
    test_shared_ai_worker_lock_between_mode_a_and_mode_b()
    test_stt_failure_and_eval_failure_recovery_pipeline()
    print("\nALL PHASE 12.3 ACCEPTANCE TESTS PASSED!")

