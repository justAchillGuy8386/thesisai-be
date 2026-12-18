"""
Acceptance & Integration Tests for P0: Mode B Startup Recovery After Sudden Backend Restart.

Verifies every P0 acceptance criterion:
1. Interrupted Mode B runs in 'queued', 'transcribing', and 'evaluating' (both fresh and
   48h-old rows) are recovered to 'failed' on FastAPI lifespan startup without touching
   updated_at, and are no longer stuck behind HTTP 409.
2. All 3 post-recovery user data branches:
   - Full saved transcript (transcript + transcript_segments + slide_transcripts):
     retry returns 200 and finishes evaluation with 0 Whisper calls.
   - Missing transcript + valid active audio file on disk:
     retry returns 200, runs Whisper once, and finishes evaluation.
   - Missing both transcript and audio file:
     error_message advises re-recording, retry returns 400 with explanation,
     and re-submitting a new recording returns 200.
3. Non-interrupted states ('ready_to_record', 'completed', 'failed'), all Mode A runs/jobs,
   and completed Mode B jobs remain untouched; running recovery twice is idempotent (0 changes);
   saved audio, transcripts, timing/speech metrics, slide events, and evaluation_json are preserved.
4. Real process hard-kill (subprocess.Popen + kill()) mid-processing against a persistent
   file-backed SQLite database, followed by app lifespan restart and concurrent retry check
   confirming strictly one new task is accepted (200) while a competing retry gets 409.
"""
import contextlib
from datetime import datetime, timedelta
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.core.security import create_access_token, hash_password
from app.db.session import Base
from app.main import app
from app.models.answer import Answer
from app.models.job import ProcessingJob
from app.models.presentation_run import PresentationRun
from app.models.project import ThesisProject
from app.models.question import Question
from app.models.session import PracticeSession
from app.models.slide_event import PresentationSlideEvent
from app.models.user import User
from app.services.audio_analysis_service import audio_analysis_service
from app.services.embedding_service import embedding_service
from app.services.presentation_evaluation_service import presentation_evaluation_service
from app.services.presentation_processing_pipeline import (
    INTERRUPTED_RECOVERY_MESSAGE,
    INTERRUPTED_RERECORD_MESSAGE,
    presentation_processing_pipeline,
    recover_interrupted_presentation_runs,
)
from app.services.presentation_timing_service import align_transcript_to_slides
from app.services.stt_service import stt_service
from tests.conftest import bind_test_database


def _mock_slide_batch_for_prompt(user_prompt: str):
    import re
    indices = sorted({int(m) for m in re.findall(r"Slide\s+(\d+)", user_prompt)}) or [1, 2]
    return {
        "slides": [
            {
                "slide_index": idx,
                "alignment_status": "aligned",
                "comment": f"Trình bày rõ nội dung trọng tâm của Slide {idx} và bám sát đồ án.",
                "thesis_comparison": "Khớp với nội dung tài liệu đồ án đã lập chỉ mục.",
                "suggestion": "Có thể bổ sung ví dụ và số liệu định lượng minh họa.",
            }
            for idx in indices
        ]
    }


def _make_valid_holistic_json(score: float = 8.1):
    return {
        "overall_score": score,
        "structure_feedback": "Bố cục bài trình bày rõ ràng theo trình tự mở đầu và kiến trúc.",
        "transition_feedback": "Chuyển ý tự nhiên giữa hai slide.",
        "results_explanation_feedback": "Giải thích đúng chức năng chính của hệ thống.",
        "overall_summary": "Bài thuyết trình mạch lạc và bám sát nội dung đồ án.",
        "improvements": [
            "Bổ sung ví dụ đo độ trễ thực tế.",
            "Nhấn mạnh hơn phần đánh đổi kỹ thuật.",
        ],
    }


def _seed_student_project(db, email: str):
    student = User(
        email=email,
        name="Sinh Viên Phục Hồi P0",
        role="student",
        password_hash=hash_password("password123"),
        is_active=True,
    )
    db.add(student)
    db.commit()
    db.refresh(student)

    project = ThesisProject(
        student_id=student.id,
        title="Đồ án Kiểm thử Phục hồi Mode B",
        topic="Kỹ thuật phần mềm",
        status="IN_PROGRESS",
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    token = create_access_token({"sub": str(student.id), "email": student.email, "role": student.role})
    headers = {"Authorization": f"Bearer {token}"}
    return student, project, headers


def _seed_mode_b_session(
    db,
    project_id: int,
    *,
    processing_status: str,
    audio_path: str | None = None,
    audio_status: str = "active",
    transcript: str | None = None,
    transcript_segments=None,
    slide_transcripts=None,
    timing_metrics=None,
    speech_metrics=None,
    evaluation_json=None,
    error_message: str | None = None,
    updated_at: datetime | None = None,
):
    created_ts = updated_at or datetime.utcnow()
    session_obj = PracticeSession(
        project_id=project_id,
        mode="full_presentation",
        status="completed" if processing_status == "completed" else "in_progress",
        started_at=created_ts,
    )
    db.add(session_obj)
    db.commit()
    db.refresh(session_obj)

    run = PresentationRun(
        session_id=session_obj.id,
        document_filename="P0_Recovery_Deck.pptx",
        document_version=1,
        total_slides=2,
        slides_manifest=[
            {"slide_index": 1, "title": "Mở đầu", "has_text": True, "text_preview": "Mục tiêu", "image_rel_path": "s1.png"},
            {"slide_index": 2, "title": "Kiến trúc", "has_text": True, "text_preview": "FastAPI", "image_rel_path": "s2.png"},
        ],
        audio_path=audio_path,
        audio_mime_type="audio/webm" if audio_path else None,
        audio_status=audio_status,
        duration_seconds=40.0 if audio_path or transcript else None,
        processing_status=processing_status,
        transcript=transcript,
        transcript_segments=transcript_segments,
        slide_transcripts=slide_transcripts,
        timing_metrics=timing_metrics,
        speech_metrics=speech_metrics,
        evaluation_json=evaluation_json,
        error_message=error_message,
        created_at=created_ts,
        updated_at=created_ts,
    )
    db.add(run)
    db.add_all(
        [
            PresentationSlideEvent(session_id=session_obj.id, slide_index=1, event_type="start", elapsed_ms=0),
            PresentationSlideEvent(session_id=session_obj.id, slide_index=2, event_type="next", elapsed_ms=20000),
        ]
    )
    db.commit()
    db.refresh(run)
    return session_obj, run


def test_p0_lifespan_recovers_all_interrupted_states_and_three_retry_branches(test_session_factory):
    """
    Verify:
    - Fresh & 48h-old runs in queued, transcribing, evaluating are recovered via FastAPI lifespan.
    - Original updated_at timestamps are preserved (never extended by restart).
    - Branch 1 (full transcript): retry -> 200, completes with 0 Whisper calls.
    - Branch 2 (missing transcript + valid audio): retry -> 200, calls Whisper once, completes.
    - Branch 3 (neither transcript nor audio): error_message tells user to re-record,
      retry -> 400 with explanation, re-submit -> 200.
    - Running recovery a second time is idempotent (0 runs, 0 jobs).
    """
    orig_storage = settings.STORAGE_DIR
    orig_transcribe = stt_service.transcribe_audio
    orig_analyze = audio_analysis_service.analyze_speech
    orig_embed = embedding_service.embed_batch
    orig_ollama = presentation_evaluation_service._post_ollama_chat

    whisper_calls = {"count": 0}

    def _mock_whisper(audio_path, language="vi", initial_prompt=None):
        whisper_calls["count"] += 1
        return {
            "full_text": "Em trình bày mục tiêu đề tài. Tiếp theo là kiến trúc FastAPI và PostgreSQL.",
            "duration": 40.0,
            "segments": [
                {"start": 1.0, "end": 18.0, "text": "Em trình bày mục tiêu đề tài."},
                {"start": 21.0, "end": 39.0, "text": "Tiếp theo là kiến trúc FastAPI và PostgreSQL."},
            ],
        }

    def _mock_ollama(system_prompt, user_prompt, schema, num_predict):
        if "slides" in (schema.get("properties") or {}):
            return json.dumps(_mock_slide_batch_for_prompt(user_prompt), ensure_ascii=False)
        return json.dumps(_make_valid_holistic_json(score=8.2), ensure_ascii=False)

    stt_service.transcribe_audio = _mock_whisper
    audio_analysis_service.analyze_speech = lambda audio_path, transcript: {
        "speaking_rate_wpm": 130.0,
        "hesitation_pauses_count": 1,
        "fluency_score": 8.4,
    }
    embedding_service.embed_batch = lambda texts, batch_size=16: [
        embedding_service._fallback_embedding(t) for t in texts
    ]
    presentation_evaluation_service._post_ollama_chat = _mock_ollama

    try:
        with tempfile.TemporaryDirectory(prefix="thesisai_p0_branches_") as tmp_dir:
            settings.STORAGE_DIR = tmp_dir
            tmp_path = Path(tmp_dir)

            audio_queued = tmp_path / "audio_queued.webm"
            audio_queued.write_bytes(b"\x1a\x45\xdf\xa3" + b"Q" * 1024)
            audio_transcribing = tmp_path / "audio_transcribing.webm"
            audio_transcribing.write_bytes(b"\x1a\x45\xdf\xa3" + b"T" * 1024)

            old_48h = (datetime.utcnow() - timedelta(hours=48)).replace(microsecond=0)
            fresh_ts = (datetime.utcnow() - timedelta(minutes=2)).replace(microsecond=0)

            db = test_session_factory()
            try:
                _, project, headers = _seed_student_project(db, "p0_branches@student.edu.vn")

                # 1. Queued (48h old, NO ProcessingJob created yet, valid audio -> Branch 2)
                s_queued, r_queued = _seed_mode_b_session(
                    db,
                    project.id,
                    processing_status="queued",
                    audio_path=str(audio_queued),
                    audio_status="active",
                    timing_metrics={"total_duration_seconds": 40.0, "total_visits": 2, "skipped_slides": []},
                    updated_at=old_48h,
                )

                # 2. Transcribing (fresh, missing audio file & no transcript -> Branch 3)
                missing_audio_path = str(tmp_path / "deleted_audio.webm")
                s_trans, r_trans = _seed_mode_b_session(
                    db,
                    project.id,
                    processing_status="transcribing",
                    audio_path=missing_audio_path,
                    audio_status="active",
                    updated_at=fresh_ts,
                )
                j_trans = ProcessingJob(
                    session_id=s_trans.id,
                    answer_id=None,
                    job_type="presentation_stt",
                    status="running",
                    attempt_count=1,
                )
                db.add(j_trans)

                # 3. Evaluating (48h old, full transcript saved, audio purged -> Branch 1)
                saved_segments = [
                    {"start": 1.0, "end": 18.0, "text": "Giới thiệu mục tiêu đề tài."},
                    {"start": 21.0, "end": 39.0, "text": "Trình bày kiến trúc hệ thống."},
                ]
                saved_timing, saved_slide_transcripts = align_transcript_to_slides(
                    segments=saved_segments,
                    events=[
                        {"slide_index": 1, "elapsed_ms": 0, "event_type": "start"},
                        {"slide_index": 2, "elapsed_ms": 20000, "event_type": "next"},
                    ],
                    total_slides=2,
                    actual_duration_seconds=40.0,
                )
                saved_speech = {"speaking_rate_wpm": 125.0, "fluency_score": 8.0}
                s_eval, r_eval = _seed_mode_b_session(
                    db,
                    project.id,
                    processing_status="evaluating",
                    audio_path=None,
                    audio_status="purged",
                    transcript="Giới thiệu mục tiêu đề tài. Trình bày kiến trúc hệ thống.",
                    transcript_segments=saved_segments,
                    slide_transcripts=saved_slide_transcripts,
                    timing_metrics=saved_timing,
                    speech_metrics=saved_speech,
                    updated_at=old_48h,
                )
                j_eval_stt_done = ProcessingJob(
                    session_id=s_eval.id,
                    answer_id=None,
                    job_type="presentation_stt",
                    status="succeeded",
                    attempt_count=1,
                )
                j_eval_running = ProcessingJob(
                    session_id=s_eval.id,
                    answer_id=None,
                    job_type="presentation_evaluation",
                    status="running",
                    attempt_count=1,
                )
                db.add_all([j_eval_stt_done, j_eval_running])
                db.commit()
                db.refresh(j_trans)
                db.refresh(j_eval_stt_done)
                db.refresh(j_eval_running)

                s_queued_id, r_queued_id = s_queued.id, r_queued.id
                s_trans_id, r_trans_id = s_trans.id, r_trans.id
                s_eval_id, r_eval_id = s_eval.id, r_eval.id
                j_trans_id = j_trans.id
                j_eval_stt_done_id = j_eval_stt_done.id
                j_eval_running_id = j_eval_running.id
            finally:
                db.close()

            # Simulate backend restart: enter real FastAPI lifespan bound to this test DB
            with bind_test_database(test_session_factory, enable_startup_recovery=True):
                with TestClient(app) as client:
                    verify_db = test_session_factory()
                    try:
                        rq = verify_db.get(PresentationRun, r_queued_id)
                        rt = verify_db.get(PresentationRun, r_trans_id)
                        re_ = verify_db.get(PresentationRun, r_eval_id)

                        # All 3 interrupted runs recovered to 'failed' with original updated_at preserved
                        assert rq.processing_status == "failed"
                        assert rq.error_message == INTERRUPTED_RECOVERY_MESSAGE
                        assert rq.updated_at == old_48h, f"Expected preserved {old_48h}, got {rq.updated_at}"
                        assert rq.audio_path == str(audio_queued) and audio_queued.is_file()

                        assert rt.processing_status == "failed"
                        assert rt.error_message == INTERRUPTED_RERECORD_MESSAGE
                        assert rt.updated_at == fresh_ts

                        assert re_.processing_status == "failed"
                        assert re_.error_message == INTERRUPTED_RECOVERY_MESSAGE
                        assert re_.updated_at == old_48h
                        # Saved transcript/metrics/events untouched
                        assert re_.transcript == "Giới thiệu mục tiêu đề tài. Trình bày kiến trúc hệ thống."
                        assert re_.transcript_segments == saved_segments
                        assert re_.slide_transcripts == saved_slide_transcripts
                        assert re_.timing_metrics == saved_timing
                        assert re_.speech_metrics == saved_speech
                        assert (
                            verify_db.query(PresentationSlideEvent)
                            .filter(PresentationSlideEvent.session_id == s_eval_id)
                            .count()
                            == 2
                        )

                        # Incomplete Mode B jobs failed with worker_interrupted; succeeded job untouched
                        assert verify_db.get(ProcessingJob, j_trans_id).status == "failed"
                        assert verify_db.get(ProcessingJob, j_trans_id).error_code == "worker_interrupted"
                        assert verify_db.get(ProcessingJob, j_eval_running_id).status == "failed"
                        assert verify_db.get(ProcessingJob, j_eval_running_id).error_code == "worker_interrupted"
                        assert verify_db.get(ProcessingJob, j_eval_stt_done_id).status == "succeeded"
                        assert verify_db.get(ProcessingJob, j_eval_stt_done_id).error_code is None

                        # Idempotency check: second recovery run changes 0 rows
                        second = recover_interrupted_presentation_runs(db_session=verify_db)
                        assert second == {"recovered_runs": 0, "failed_jobs": 0}
                    finally:
                        verify_db.close()

                    # Branch 1 (evaluating with saved transcript): retry -> 200, 0 Whisper calls!
                    res_retry_eval = client.post(
                        f"/api/practice/sessions/{s_eval_id}/presentation/retry",
                        headers=headers,
                    )
                    assert res_retry_eval.status_code == 200, res_retry_eval.text
                    assert whisper_calls["count"] == 0, "Retry with saved transcript must NOT invoke Whisper!"

                    # Branch 2 (queued with valid audio, no transcript): retry -> 200, 1 Whisper call!
                    res_retry_queued = client.post(
                        f"/api/practice/sessions/{s_queued_id}/presentation/retry",
                        headers=headers,
                    )
                    assert res_retry_queued.status_code == 200, res_retry_queued.text
                    assert whisper_calls["count"] == 1, "Retry with audio-only must run Whisper once!"

                    # Branch 3 (transcribing with missing audio & no transcript):
                    # retry -> 400 with explanation, while new submit -> 200!
                    res_retry_missing = client.post(
                        f"/api/practice/sessions/{s_trans_id}/presentation/retry",
                        headers=headers,
                    )
                    assert res_retry_missing.status_code == 400, res_retry_missing.text
                    assert "thu âm lại" in res_retry_missing.json()["detail"].lower()

                    events_payload = json.dumps([
                        {"slide_index": 1, "elapsed_ms": 0, "event_type": "start"},
                        {"slide_index": 2, "elapsed_ms": 15000, "event_type": "next"},
                    ])
                    res_resubmit_missing = client.post(
                        f"/api/practice/sessions/{s_trans_id}/presentation/submit",
                        headers=headers,
                        files={"file": ("fresh_take.webm", io.BytesIO(b"\x1a\x45\xdf\xa3" + b"N" * 1024), "audio/webm")},
                        data={"events_json": events_payload, "duration_seconds": "35"},
                    )
                    assert res_resubmit_missing.status_code == 200, res_resubmit_missing.text
                    assert whisper_calls["count"] == 2

                    # Verify all 3 runs reached completed cleanly after user actions
                    check_db = test_session_factory()
                    try:
                        for rid in (r_eval_id, r_queued_id, r_trans_id):
                            final_run = check_db.get(PresentationRun, rid)
                            assert final_run.processing_status == "completed", (
                                f"Run #{rid} ended in '{final_run.processing_status}': {final_run.error_message}"
                            )
                            assert final_run.evaluation_json is not None
                    finally:
                        check_db.close()
    finally:
        settings.STORAGE_DIR = orig_storage
        stt_service.transcribe_audio = orig_transcribe
        audio_analysis_service.analyze_speech = orig_analyze
        embedding_service.embed_batch = orig_embed
        presentation_evaluation_service._post_ollama_chat = orig_ollama


def test_p0_recovery_preserves_other_states_mode_a_and_completed_jobs(db_session):
    """
    Verify startup recovery leaves ready_to_record, completed, failed Mode B runs,
    all Mode A sessions/answers/jobs, and completed Mode B jobs 100% untouched.
    """
    _, project, _ = _seed_student_project(db_session, "p0_scope@student.edu.vn")
    t_old = (datetime.utcnow() - timedelta(hours=10)).replace(microsecond=0)

    # Non-interrupted Mode B runs
    s_ready, r_ready = _seed_mode_b_session(
        db_session, project.id, processing_status="ready_to_record", audio_status="none", updated_at=t_old
    )
    s_done, r_done = _seed_mode_b_session(
        db_session,
        project.id,
        processing_status="completed",
        audio_status="purged",
        transcript="Bài hoàn tất.",
        evaluation_json={"overall_score": 8.5},
        updated_at=t_old,
    )
    s_failed, r_failed = _seed_mode_b_session(
        db_session,
        project.id,
        processing_status="failed",
        audio_status="none",
        error_message="Lỗi cũ do Whisper timeout.",
        updated_at=t_old,
    )
    j_done = ProcessingJob(
        session_id=s_done.id,
        answer_id=None,
        job_type="presentation_evaluation",
        status="succeeded",
        attempt_count=1,
    )
    # Even a stray running job on an already-completed run must NOT be touched since that run wasn't recovered
    j_unrelated_mode_b = ProcessingJob(
        session_id=s_ready.id,
        answer_id=None,
        job_type="presentation_stt",
        status="succeeded",
        attempt_count=1,
    )

    # Mode A session + active Answer + running Mode A ProcessingJob -> MUST NOT BE TOUCHED
    s_mode_a = PracticeSession(
        project_id=project.id,
        mode="question_answer",
        status="in_progress",
        started_at=t_old,
    )
    db_session.add(s_mode_a)
    db_session.commit()
    db_session.refresh(s_mode_a)

    q_a = Question(
        session_id=s_mode_a.id,
        order_index=1,
        question_text="Câu hỏi Mode A?",
        difficulty="easy",
        topic_competency="Kiến trúc",
        expected_answer_outline="- Ý 1",
        source_chunk_ids=[],
        recommended_seconds=90,
    )
    db_session.add(q_a)
    db_session.commit()
    db_session.refresh(q_a)

    ans_a = Answer(
        question_id=q_a.id,
        processing_status="transcribing",
        audio_status="active",
        audio_path="/tmp/mode_a.webm",
    )
    db_session.add(ans_a)
    db_session.commit()
    db_session.refresh(ans_a)

    job_mode_a = ProcessingJob(
        session_id=s_mode_a.id,
        answer_id=ans_a.id,
        job_type="stt",
        status="running",
        attempt_count=1,
    )
    db_session.add_all([j_done, j_unrelated_mode_b, job_mode_a])
    db_session.commit()

    res1 = recover_interrupted_presentation_runs(db_session=db_session)
    assert res1 == {"recovered_runs": 0, "failed_jobs": 0}
    res2 = recover_interrupted_presentation_runs(db_session=db_session)
    assert res2 == {"recovered_runs": 0, "failed_jobs": 0}

    db_session.expire_all()
    assert db_session.get(PresentationRun, r_ready.id).processing_status == "ready_to_record"
    assert db_session.get(PresentationRun, r_done.id).processing_status == "completed"
    assert db_session.get(PresentationRun, r_done.id).evaluation_json == {"overall_score": 8.5}
    assert db_session.get(PresentationRun, r_failed.id).processing_status == "failed"
    assert db_session.get(PresentationRun, r_failed.id).error_message == "Lỗi cũ do Whisper timeout."
    assert db_session.get(Answer, ans_a.id).processing_status == "transcribing"
    assert db_session.get(ProcessingJob, job_mode_a.id).status == "running"
    assert db_session.get(ProcessingJob, j_done.id).status == "succeeded"


def test_p0_real_process_kill_restart_and_single_retry_accepted():
    """
    Real crash simulation on a persistent file-backed SQLite database:
    1. Spawn a real child Python process that transitions a Mode B run to 'transcribing'
       and creates a 'running' presentation_stt job, then blocks.
    2. Hard-kill the child process (proc.kill()) mid-processing.
    3. Restart FastAPI lifespan on the same persistent DB -> run & job recovered to 'failed'.
    4. Send two concurrent retry requests -> strictly one 200 and one 409; only one task accepted.
    """
    orig_process = presentation_processing_pipeline.process_presentation

    try:
        with contextlib.ExitStack() as stack:
            tmp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="thesisai_p0_kill_"))
            tmp_path = Path(tmp_dir)
            db_file = tmp_path / "p0_persistent.db"
            audio_file = tmp_path / "crashed_take.webm"
            audio_file.write_bytes(b"\x1a\x45\xdf\xa3" + b"K" * 1024)

            engine = create_engine(
                f"sqlite:///{db_file.as_posix()}",
                connect_args={"check_same_thread": False, "timeout": 30},
                poolclass=NullPool,
            )
            stack.callback(engine.dispose)
            Base.metadata.create_all(bind=engine)
            PersistentSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

            db = PersistentSessionLocal()
            try:
                _, project, headers = _seed_student_project(db, "p0_kill@student.edu.vn")
                session_obj, run_obj = _seed_mode_b_session(
                    db,
                    project.id,
                    processing_status="queued",
                    audio_path=str(audio_file),
                    audio_status="active",
                )
                session_id = session_obj.id
                run_id = run_obj.id
            finally:
                db.close()

            # Spawn a real child worker process and hard-kill it mid-transcription
            child_code = f"""
import sys, time
sys.path.insert(0, r"{os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))}")
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool
from app.models.presentation_run import PresentationRun
from app.models.job import ProcessingJob

eng = create_engine("sqlite:///{db_file.as_posix()}", connect_args={{"check_same_thread": False, "timeout": 30}}, poolclass=NullPool)
SL = sessionmaker(autocommit=False, autoflush=False, bind=eng)
db = SL()
run = db.get(PresentationRun, {run_id})
run.processing_status = "transcribing"
job = ProcessingJob(session_id={session_id}, answer_id=None, job_type="presentation_stt", status="running", attempt_count=1)
db.add(job)
db.commit()
db.close()
eng.dispose()
print("READY_TO_KILL", flush=True)
time.sleep(60)
"""
            proc = subprocess.Popen(
                [sys.executable, "-c", child_code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                ready_line = proc.stdout.readline().strip() if proc.stdout else ""
                assert ready_line == "READY_TO_KILL", f"Child failed to reach transcribing: {ready_line}"
                # Simulate sudden backend crash mid-processing
                proc.kill()
                proc.wait(timeout=5)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)

            # Confirm crash left DB stuck in 'transcribing' + 'running' job
            check_db = PersistentSessionLocal()
            try:
                stuck_run = check_db.get(PresentationRun, run_id)
                assert stuck_run.processing_status == "transcribing"
                stuck_jobs = (
                    check_db.query(ProcessingJob)
                    .filter(ProcessingJob.session_id == session_id)
                    .all()
                )
                assert len(stuck_jobs) == 1 and stuck_jobs[0].status == "running"
            finally:
                check_db.close()

            # Restart backend via FastAPI lifespan (recovery runs ONCE on startup)
            accepted_tasks = {"count": 0}
            count_lock = threading.Lock()

            def _counting_worker(sid, db_session=None, force_retranscribe=False):
                with count_lock:
                    accepted_tasks["count"] += 1

            presentation_processing_pipeline.process_presentation = _counting_worker

            stack.enter_context(bind_test_database(PersistentSessionLocal, enable_startup_recovery=True))
            with TestClient(app):
                # Now verify recovered state
                post_db = PersistentSessionLocal()
                try:
                    rec_run = post_db.get(PresentationRun, run_id)
                    assert rec_run.processing_status == "failed"
                    rec_job = (
                        post_db.query(ProcessingJob)
                        .filter(ProcessingJob.session_id == session_id)
                        .first()
                    )
                    assert rec_job.status == "failed"
                    assert rec_job.error_code == "worker_interrupted"
                finally:
                    post_db.close()

                # Disable startup recovery for extra concurrent TestClients inside the same process
                with bind_test_database(PersistentSessionLocal, enable_startup_recovery=False):
                    barrier = threading.Barrier(2)
                    statuses = []

                    def _send_retry():
                        with TestClient(app) as thread_client:
                            barrier.wait(timeout=5.0)
                            resp = thread_client.post(
                                f"/api/practice/sessions/{session_id}/presentation/retry",
                                headers=headers,
                            )
                            statuses.append(resp.status_code)

                    t1 = threading.Thread(target=_send_retry)
                    t2 = threading.Thread(target=_send_retry)
                    t1.start()
                    t2.start()
                    t1.join(timeout=5.0)
                    t2.join(timeout=5.0)

                    assert sorted(statuses) == [200, 409], f"Expected [200, 409], got {statuses}"
                    assert accepted_tasks["count"] == 1
    finally:
        presentation_processing_pipeline.process_presentation = orig_process
