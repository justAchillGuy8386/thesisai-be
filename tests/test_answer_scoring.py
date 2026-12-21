"""Scoring honesty: scores follow the transcript, and no score is invented when grading fails."""
import json

import httpx
import pytest

from app.core.security import create_access_token, hash_password
from app.models.answer import Answer
from app.models.project import ThesisProject
from app.models.question import Question
from app.models.session import PracticeSession
from app.models.user import User
from app.repositories.evaluation_repo import evaluation_repo
from app.services.answer_processing_pipeline import answer_processing_pipeline
from app.services.answer_rubric import build_system_prompt, split_outline
from app.services.evaluation_service import EvaluationUnavailableError, evaluation_service
from tests.llm_stub import findings, stub_llm

QUESTION = "Vì sao đề tài chọn PostgreSQL làm cơ sở dữ liệu?"
OUTLINE = "- Hỗ trợ giao dịch ACID\n- Có pgvector để tìm kiếm ngữ nghĩa\n- Đánh đổi: khó mở rộng ngang"
GOOD = (
    "Em chọn PostgreSQL vì nó hỗ trợ giao dịch ACID, có thêm pgvector nên tìm kiếm ngữ nghĩa ngay trong "
    "cơ sở dữ liệu, đổi lại việc mở rộng ngang khó hơn MongoDB."
)
ALL_COVERED = (
    {"status": "covered", "quote": "hỗ trợ giao dịch ACID"},
    {"status": "covered", "quote": "có thêm pgvector nên tìm kiếm ngữ nghĩa"},
    {"status": "covered", "quote": "mở rộng ngang khó hơn MongoDB"},
)
METRICS = {"speaking_rate_wpm": 125.0, "fluency_score": 9.0}


def make_answer(db, transcript=GOOD, metrics=METRICS, status="completed", outline=OUTLINE):
    user = User(email="s@test.com", password_hash=hash_password("x"), name="SV", role="student")
    db.add(user)
    db.flush()
    project = ThesisProject(student_id=user.id, title="Đề tài", topic="CNTT", status="active")
    db.add(project)
    db.flush()
    session = PracticeSession(project_id=project.id, mode="question_answer", status="in_progress")
    db.add(session)
    db.flush()
    question = Question(
        session_id=session.id, order_index=1, question_text=QUESTION, difficulty="medium",
        topic_competency="CSDL", expected_answer_outline=outline, source_chunk_ids=[],
        recommended_seconds=120,
    )
    db.add(question)
    db.flush()
    answer = Answer(
        question_id=question.id, transcript=transcript, processing_status=status, audio_status="active",
        audio_path="unused.webm", audio_mime_type="audio/webm",
        error_fields={"speech_metrics": metrics} if metrics is not None else None,
    )
    db.add(answer)
    db.commit()
    token = create_access_token({"sub": str(user.id)})
    url = f"/api/sessions/{session.id}/questions/{question.id}/evaluation/reevaluate"
    return answer, url, {"Authorization": f"Bearer {token}"}


def grade(db, reply, **kwargs):
    answer, _, _ = make_answer(db, **kwargs)
    with stub_llm(reply):
        return evaluation_service.evaluate_answer(db, answer.id)


def test_prompt_contains_no_sample_scores_and_requests_structured_output(db_session):
    answer, _, _ = make_answer(db_session)
    with stub_llm(findings(*ALL_COVERED)) as requests:
        evaluation_service.evaluate_answer(db_session, answer.id)
    request = requests[0]
    assert "technical_accuracy" not in json.dumps(request["messages"])
    assert not any(ch.isdigit() for ch in build_system_prompt("CNTT").replace("2-4 câu", ""))
    assert request["format"]["type"] == "object"
    assert request["options"]["num_ctx"] >= 8192


def test_complete_answer_scores_high(db_session):
    ev = grade(db_session, findings(*ALL_COVERED, reasoning="strong"))
    assert ev.criterion_scores_json["completeness"] == 10.0
    assert ev.criterion_scores_json["technical_accuracy"] == 10.0
    assert ev.content_score >= 9.5
    assert ev.evidence_json["points"][0]["quote"] == "hỗ trợ giao dịch ACID"


def test_partial_answer_scores_between(db_session):
    one_of_three = findings(ALL_COVERED[0], {"status": "missing", "quote": ""}, {"status": "missing", "quote": ""})
    ev = grade(db_session, one_of_three)
    assert ev.criterion_scores_json["completeness"] == pytest.approx(3.3)
    assert ev.content_score < 7.5


def test_wrong_answer_scores_low(db_session):
    transcript = "PostgreSQL không hỗ trợ giao dịch và không thể lưu vector nên em phải chọn nó"
    reply = findings(
        {"status": "wrong", "quote": "không hỗ trợ giao dịch"},
        {"status": "wrong", "quote": "không thể lưu vector"},
        {"status": "missing", "quote": ""},
        reasoning="weak",
        errors=[{"quote": "không hỗ trợ giao dịch", "explanation": "PostgreSQL tuân thủ ACID"}],
    )
    ev = grade(db_session, reply, transcript=transcript)
    assert ev.content_score <= 1.0
    assert ev.evidence_json["errors"]


def test_invented_quotes_earn_nothing(db_session):
    """The model claims full coverage, but the student never said any of it."""
    ev = grade(
        db_session,
        findings(*ALL_COVERED, reasoning="strong", strengths=["Rất tốt"]),
        transcript="Dạ em xin phép chưa chuẩn bị kỹ phần này ạ",
    )
    assert ev.content_score == 0.0
    assert ev.feedback_json["strengths"] == []


def test_reading_the_question_aloud_scores_zero(db_session):
    quote = {"status": "covered", "quote": "đề tài chọn PostgreSQL làm cơ sở dữ liệu"}
    ev = grade(db_session, findings(quote, quote, quote), transcript=QUESTION)
    assert ev.content_score == 0.0


@pytest.mark.parametrize("kind", ["repeats_question", "off_topic", "refuses"])
def test_non_answers_score_zero(db_session, kind):
    ev = grade(db_session, findings(*ALL_COVERED, response_type=kind))
    assert ev.content_score == 0.0


@pytest.mark.parametrize("metrics", [None, {"error": "Format not recognised.", "fluency_score": 5.0, "speaking_rate_wpm": 0.0}])
def test_unmeasured_delivery_is_left_out_of_the_overall_score(db_session, metrics):
    ev = grade(db_session, findings(*ALL_COVERED), metrics=metrics)
    assert ev.delivery_score is None
    assert ev.overall_score == ev.content_score


def test_invalid_output_is_retried_once(db_session):
    answer, _, _ = make_answer(db_session)
    with stub_llm("{not json", findings(*ALL_COVERED)) as requests:
        ev = evaluation_service.evaluate_answer(db_session, answer.id)
    assert len(requests) == 2
    assert ev.content_score > 0


@pytest.mark.parametrize("reply", [httpx.ConnectError("down"), httpx.ReadTimeout("slow"), "{not json", '{"points": []}'])
def test_failed_grading_stores_no_score(db_session, reply):
    answer, _, _ = make_answer(db_session)
    with stub_llm(reply), pytest.raises(EvaluationUnavailableError):
        evaluation_service.evaluate_answer(db_session, answer.id)
    assert evaluation_repo.get_by_answer_id(db_session, answer.id) is None


def test_pipeline_marks_failed_then_reevaluate_recovers(db_session, api_client, monkeypatch):
    answer, url, headers = make_answer(db_session, transcript=None, metrics=None, status="queued")
    module = "app.services.answer_processing_pipeline"
    monkeypatch.setattr(f"{module}.stt_service.transcribe_audio", lambda **_k: {"full_text": GOOD, "segments": []})
    monkeypatch.setattr(f"{module}.audio_analysis_service.analyze_speech", lambda **_k: METRICS)

    with stub_llm(httpx.ConnectError("http://10.0.0.5:11434 refused")):
        answer_processing_pipeline.process_answer(answer.id, db_session=db_session)
    db_session.refresh(answer)
    assert answer.processing_status == "failed"
    assert answer.transcript == GOOD
    assert "10.0.0.5" not in answer.error_fields["error"]

    with stub_llm(httpx.ConnectError("still down")):
        assert api_client.post(url, headers=headers).status_code == 503

    with stub_llm(findings(*ALL_COVERED)):
        resp = api_client.post(url, headers=headers)
    assert resp.status_code == 200
    db_session.refresh(answer)
    assert answer.processing_status == "completed"
    assert "error" not in answer.error_fields


def test_failed_reevaluation_keeps_the_previous_score(db_session, api_client):
    answer, url, headers = make_answer(db_session)
    with stub_llm(findings(*ALL_COVERED)):
        before = evaluation_service.evaluate_answer(db_session, answer.id).overall_score
    with stub_llm(httpx.ReadTimeout("slow")):
        assert api_client.post(url, headers=headers).status_code == 503
    db_session.expire_all()
    assert evaluation_repo.get_by_answer_id(db_session, answer.id).overall_score == before
    assert answer.processing_status == "completed"


def test_answer_without_transcript_cannot_be_regraded(db_session, api_client):
    _, url, headers = make_answer(db_session, transcript=None, status="failed")
    assert api_client.post(url, headers=headers).status_code == 400


def test_old_fallback_scores_are_left_out_of_reports(db_session, api_client):
    answer, url, headers = make_answer(db_session)
    evaluation_repo.create_or_update(
        db=db_session, answer_id=answer.id, overall_score=7.5, content_score=7.5, delivery_score=7.5,
        model_metadata_json={"is_fallback": True},
    )
    session_id = url.split("/")[3]
    report = api_client.get(f"/api/practice/sessions/{session_id}/report", headers=headers).json()
    assert report["avg_overall_score"] is None
    assert report["questions"][0]["overall_score"] is None
    assert report["questions"][0]["model_metadata"]["is_fallback"] is True
    progress = api_client.get(f"/api/practice/sessions/{session_id}/progress", headers=headers).json()
    assert progress["questions"][0]["overall_score"] is None


def test_split_outline():
    assert split_outline(OUTLINE)[0] == "Hỗ trợ giao dịch ACID"
    assert len(split_outline(OUTLINE)) == 3
    assert split_outline("Dùng ACID. Có pgvector.") == ["Dùng ACID.", "Có pgvector."]
    assert split_outline("  ") == []
