"""Background worker, question generation jobs, restart recovery and the life of recordings."""
from datetime import datetime, timedelta
import os
import threading
import time

import pytest

from app.core.config import settings
from app.models.answer import Answer
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.job import ProcessingJob
from app.models.knowledge_profile import ProjectKnowledgeProfile
from app.models.project import ThesisProject
from app.models.question_generation_job import QuestionGenerationJob
from app.models.session import PracticeSession
from app.schemas.question import GeneratedQuestionItem, GeneratedQuestionSet, QuestionDifficulty
from app.services import answer_processing_pipeline as pipeline_module
from app.services.ai_worker_lock import AI_WORKER_LOCK, AIBusyError, ai_slot
from app.services.audio_privacy_service import audio_privacy_service
from app.services.background_worker import BackgroundWorker, background_worker
from app.services.question_generator import QuestionGenerationError, question_generator_service
from app.services.startup_recovery import recover_interrupted_work
from tests.test_access_control import make_answered_question, make_user

AUDIO = {"file": ("r.webm", b"\x1aE\xdf\xa3" + b"x" * 500, "audio/webm")}
METRICS = {"speaking_rate_wpm": 130, "fluency_score": 8.0}


@pytest.fixture
def student(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path))
    return make_user(db_session, "student")


@pytest.fixture
def queued_jobs(monkeypatch):
    """Collect background jobs instead of running them."""
    jobs = []
    monkeypatch.setattr(background_worker, "submit", lambda fn, *args: jobs.append((fn, args)))
    return jobs


# ---------------------------------------------------------------- worker and lock


def test_worker_runs_jobs_one_at_a_time_in_order_and_survives_errors():
    worker = BackgroundWorker()
    seen, running, overlaps, done = [], [], [], threading.Event()

    def job(n):
        if running:
            overlaps.append(n)
        running.append(n)
        time.sleep(0.01)
        running.clear()
        seen.append(n)
        if n == 1:
            raise RuntimeError("one job fails")
        if n == 4:
            done.set()

    for n in range(5):
        worker.submit(job, n)
    assert done.wait(5)
    assert seen == [0, 1, 2, 3, 4]
    assert overlaps == []


def test_ai_slot_is_reentrant_and_times_out_for_another_thread():
    result = []

    def other():
        try:
            with ai_slot(timeout=0.05):
                result.append("entered")
        except AIBusyError:
            result.append("busy")

    with ai_slot():
        with ai_slot(timeout=0.05):
            thread = threading.Thread(target=other)
            thread.start()
            thread.join()
    assert result == ["busy"]


def test_reevaluate_reports_busy_ai_instead_of_hanging(db_session, api_client, student, tmp_path, monkeypatch):
    user, headers = student
    session, question, _ = make_answered_question(db_session, user, tmp_path / "a.webm")
    monkeypatch.setattr("app.api.routes.answers.INTERACTIVE_WAIT_SECONDS", 0.05)
    release, held = threading.Event(), threading.Event()

    def hold():
        with AI_WORKER_LOCK:
            held.set()
            release.wait(10)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(5)
    try:
        resp = api_client.post(
            f"/api/sessions/{session.id}/questions/{question.id}/evaluation/reevaluate", headers=headers
        )
    finally:
        release.set()
        thread.join()
    assert resp.status_code == 503


# ---------------------------------------------------------------- question generation


def question_set(project_id):
    tiers = (
        [QuestionDifficulty.EASY] * 4 + [QuestionDifficulty.MEDIUM] * 4 + [QuestionDifficulty.HARD] * 4
    )
    items = [
        GeneratedQuestionItem(
            order_index=i, question_text=f"Câu hỏi số {i} về hệ thống?", difficulty=d,
            topic_competency="Chung", expected_answer_outline="- Ý một\n- Ý hai", source_chunk_ids=[],
        )
        for i, d in enumerate(tiers, start=1)
    ]
    return GeneratedQuestionSet(
        project_id=project_id, questions=items, total_questions=12, easy_count=4, medium_count=4, hard_count=4
    )


@pytest.fixture
def indexed_project(db_session, student):
    project = ThesisProject(student_id=student[0].id, title="Đề tài", topic="CNTT", status="IN_PROGRESS")
    db_session.add(project)
    db_session.flush()
    doc = Document(
        project_id=project.id, original_filename="a.pdf", mime_type="x", storage_path="x",
        file_size=1, content_hash="h", processing_status="ready",
    )
    db_session.add(doc)
    db_session.flush()
    db_session.add(DocumentChunk(document_id=doc.id, project_id=project.id, chunk_index=0, text="Nội dung"))
    db_session.commit()
    return project


def test_generation_returns_at_once_then_creates_one_session(
    db_session, api_client, student, indexed_project, queued_jobs, monkeypatch
):
    monkeypatch.setattr(
        question_generator_service, "generate_questions_for_project",
        lambda project_id, **_: question_set(project_id),
    )
    url = f"/api/projects/{indexed_project.id}/practice/question-generation"
    assert api_client.get(url, headers=student[1]).json() is None

    first = api_client.post(url, json={}, headers=student[1])
    second = api_client.post(url, json={}, headers=student[1])
    assert first.status_code == second.status_code == 202
    assert first.json()["status"] == "queued"
    assert second.json()["id"] == first.json()["id"]
    assert len(queued_jobs) == 1
    assert db_session.query(PracticeSession).count() == 0

    fn, args = queued_jobs[0]
    fn(*args)
    done = api_client.get(url, headers=student[1]).json()
    assert done["status"] == "succeeded"
    detail = api_client.get(f"/api/practice/sessions/{done['session_id']}", headers=student[1]).json()
    assert len(detail["questions"]) == 12
    assert db_session.query(PracticeSession).count() == 1


def test_failed_generation_keeps_the_reason_and_can_be_started_again(
    db_session, api_client, student, indexed_project, monkeypatch
):
    def fail(**_):
        raise QuestionGenerationError("Thiếu 2 câu Khó", verified=10, can_resume=True)

    monkeypatch.setattr(question_generator_service, "generate_questions_for_project", fail)
    url = f"/api/projects/{indexed_project.id}/practice/question-generation"
    api_client.post(url, json={}, headers=student[1])
    failed = api_client.get(url, headers=student[1]).json()
    assert failed["status"] == "failed"
    assert failed["error"]["can_resume"] is True and failed["error"]["message"] == "Thiếu 2 câu Khó"
    assert db_session.query(PracticeSession).count() == 0
    assert api_client.post(url, json={}, headers=student[1]).json()["id"] != failed["id"]


def test_generation_is_private_to_the_project_owner(db_session, api_client, indexed_project):
    _, headers = make_user(db_session, "stranger")
    url = f"/api/projects/{indexed_project.id}/practice/question-generation"
    assert api_client.post(url, json={}, headers=headers).status_code == 403
    assert api_client.get(url, headers=headers).status_code == 403


# ---------------------------------------------------------------- restart recovery


def test_restart_marks_unfinished_work_as_failed(db_session, student, indexed_project, tmp_path):
    session, _, answer = make_answered_question(db_session, student[0], tmp_path / "a.webm")
    answer.processing_status = "transcribing"
    doc = db_session.query(Document).one()
    doc.processing_status = "indexing"
    db_session.add_all([
        ProcessingJob(session_id=session.id, answer_id=answer.id, job_type="stt", status="running"),
        ProjectKnowledgeProfile(project_id=indexed_project.id, profile_json={}, status="generating"),
        QuestionGenerationJob(project_id=indexed_project.id, status="running"),
    ])
    db_session.commit()

    result = recover_interrupted_work(db_session)
    assert set(result.values()) == {1}
    db_session.expire_all()
    assert answer.processing_status == "failed" and "khởi động lại" in answer.error_fields["error"]
    assert doc.processing_status == "failed"
    assert db_session.query(ProjectKnowledgeProfile).one().status == "failed"
    assert db_session.query(QuestionGenerationJob).one().error_detail["code"] == "worker_interrupted"
    assert set(recover_interrupted_work(db_session).values()) == {0}


# ---------------------------------------------------------------- retry


def test_retry_with_saved_transcript_only_scores_again(
    db_session, api_client, student, tmp_path, monkeypatch
):
    session, question, answer = make_answered_question(db_session, student[0], tmp_path / "a.webm")
    answer.processing_status = "failed"
    answer.error_fields = {"error": "x", "speech_metrics": METRICS}
    db_session.commit()

    def no_stt(**_):
        raise AssertionError("must reuse the transcript")

    class Record:
        overall_score = content_score = delivery_score = 7.0

    monkeypatch.setattr(pipeline_module.stt_service, "transcribe_audio", no_stt)
    monkeypatch.setattr(pipeline_module.evaluation_service, "evaluate_answer", lambda **_: Record())
    url = f"/api/sessions/{session.id}/questions/{question.id}/answer/retry"
    assert api_client.post(url, headers=student[1]).status_code == 202
    db_session.expire_all()
    assert answer.processing_status == "completed"
    assert answer.error_fields == {"speech_metrics": METRICS}
    assert api_client.post(url, headers=student[1]).status_code == 409


def test_retry_scores_an_old_transcript_without_metrics_when_the_audio_is_gone(
    db_session, api_client, student, tmp_path, monkeypatch
):
    session, question, answer = make_answered_question(db_session, student[0], tmp_path / "a.webm")
    answer.processing_status, answer.error_fields = "failed", {"error": "x"}
    answer.audio_status, answer.audio_path = "purged", None
    db_session.commit()
    seen = []

    class Record:
        overall_score = content_score = 7.0
        delivery_score = None

    monkeypatch.setattr(
        pipeline_module.evaluation_service, "evaluate_answer", lambda **kw: seen.append(kw) or Record()
    )
    url = f"/api/sessions/{session.id}/questions/{question.id}/answer/retry"
    assert api_client.post(url, headers=student[1]).status_code == 202
    db_session.expire_all()
    assert answer.processing_status == "completed" and len(seen) == 1


def test_retry_without_audio_or_transcript_asks_for_a_new_recording(db_session, api_client, student, tmp_path):
    session, question, answer = make_answered_question(db_session, student[0], tmp_path / "a.webm")
    answer.processing_status, answer.transcript = "failed", None
    answer.audio_status, answer.audio_path = "purged", None
    db_session.commit()
    resp = api_client.post(f"/api/sessions/{session.id}/questions/{question.id}/answer/retry", headers=student[1])
    assert resp.status_code == 400


def test_unexpected_errors_do_not_show_server_paths(db_session, student, tmp_path, monkeypatch):
    _, _, answer = make_answered_question(db_session, student[0], tmp_path / "a.webm")
    answer.processing_status = "queued"
    db_session.commit()

    def broken(**_):
        raise FileNotFoundError(r"D:\secret\a.webm")

    monkeypatch.setattr(pipeline_module.stt_service, "transcribe_audio", broken)
    pipeline_module.answer_processing_pipeline.process_answer(answer.id, db_session=db_session)
    assert answer.processing_status == "failed"
    assert "secret" not in answer.error_fields["error"]


# ---------------------------------------------------------------- recordings


def test_rerecording_deletes_the_old_file_and_restarts_retention(
    db_session, api_client, student, tmp_path, queued_jobs
):
    old_file = tmp_path / "old.webm"
    session, question, answer = make_answered_question(db_session, student[0], old_file)
    answer.created_at = answer.audio_recorded_at = datetime.utcnow() - timedelta(hours=30)
    db_session.commit()

    url = f"/api/sessions/{session.id}/questions/{question.id}/answer"
    assert api_client.post(url, files=AUDIO, headers=student[1]).status_code == 200
    assert not old_file.exists()
    db_session.expire_all()
    new_path = answer.audio_path
    assert os.path.exists(new_path)

    answer.processing_status = "completed"
    db_session.commit()
    assert audio_privacy_service.purge_expired_audio_recordings(db_session, retention_hours=24) == 0
    answer.audio_recorded_at = datetime.utcnow() - timedelta(hours=25)
    db_session.commit()
    assert audio_privacy_service.purge_expired_audio_recordings(db_session, retention_hours=24) == 1
    assert not os.path.exists(new_path)


def test_recording_is_refused_while_processing_too_large_or_after_the_session(
    db_session, api_client, student, tmp_path, queued_jobs, monkeypatch
):
    session, question, answer = make_answered_question(db_session, student[0], tmp_path / "a.webm")
    url = f"/api/sessions/{session.id}/questions/{question.id}/answer"

    answer.processing_status = "evaluating"
    db_session.commit()
    assert api_client.post(url, files=AUDIO, headers=student[1]).status_code == 409

    answer.processing_status = "completed"
    db_session.commit()
    monkeypatch.setattr(settings, "MAX_AUDIO_SIZE_MB", 1)
    big = {"file": ("r.webm", b"x" * (1024 * 1024 + 1), "audio/webm")}
    assert api_client.post(url, files=big, headers=student[1]).status_code == 413

    session.status = "completed"
    db_session.commit()
    assert api_client.post(url, files=AUDIO, headers=student[1]).status_code == 409

    # Nothing was stored or queued, and the previous recording is intact.
    assert (tmp_path / "a.webm").exists()
    assert [p for p in (tmp_path / "audio_recordings").rglob("*") if p.is_file()] == []
    assert queued_jobs == []


def test_audio_waiting_for_processing_cannot_be_purged(db_session, api_client, student, tmp_path):
    session, question, answer = make_answered_question(db_session, student[0], tmp_path / "a.webm")
    answer.processing_status = "queued"
    db_session.commit()
    base = f"/api/sessions/{session.id}/questions/{question.id}"
    assert api_client.post(f"{base}/purge-audio", headers=student[1]).status_code == 409
    assert api_client.post(
        f"/api/practice/sessions/{session.id}/purge-all-audio", headers=student[1]
    ).status_code == 409
    assert (tmp_path / "a.webm").exists()


def test_orphan_sweep_only_removes_old_unreferenced_recordings(db_session, student, tmp_path):
    folder = tmp_path / "audio_recordings" / "session_1"
    folder.mkdir(parents=True)
    outside = tmp_path / "other.webm"
    outside.write_bytes(b"x")
    files = {name: folder / f"{name}.webm" for name in ("used", "orphan", "fresh")}
    for path in files.values():
        path.write_bytes(b"x")
    make_answered_question(db_session, student[0], files["used"])
    two_hours_ago = time.time() - 7200
    for path in (files["used"], files["orphan"], outside):
        os.utime(path, (two_hours_ago, two_hours_ago))

    assert audio_privacy_service.purge_orphan_audio_files(db_session) == 1
    assert files["used"].exists() and files["fresh"].exists() and outside.exists()
    assert not files["orphan"].exists()
