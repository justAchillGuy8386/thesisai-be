"""A question_id must belong to the session_id in the URL; SECRET_KEY must be private."""
import pytest
from pydantic import ValidationError

from app.core.config import MIN_SECRET_KEY_LENGTH, PUBLISHED_SECRET_KEYS, Settings
from app.core.security import create_access_token
from app.models.answer import Answer
from app.models.project import ThesisProject
from app.models.question import Question
from app.models.session import PracticeSession
from app.models.user import User
from app.repositories.evaluation_repo import evaluation_repo


def make_user(db, name, role="student"):
    user = User(email=f"{name}@test.com", password_hash="unused", name=name, role=role)
    db.add(user)
    db.commit()
    return user, {"Authorization": f"Bearer {create_access_token({'sub': str(user.id)})}"}


def make_answered_question(db, student, audio_path, supervisor=None):
    project = ThesisProject(
        student_id=student.id, supervisor_id=supervisor.id if supervisor else None,
        title=f"Đề tài {student.name}", topic="CNTT", status="active",
    )
    db.add(project)
    db.flush()
    session = PracticeSession(project_id=project.id, mode="question_answer", status="in_progress")
    db.add(session)
    db.flush()
    question = Question(
        session_id=session.id, order_index=1, question_text="Câu hỏi?", difficulty="easy",
        topic_competency="Chung", expected_answer_outline="- Ý một", source_chunk_ids=[], recommended_seconds=60,
    )
    db.add(question)
    db.flush()
    audio_path.write_bytes(b"audio")
    answer = Answer(
        question_id=question.id, transcript=f"Bí mật của {student.name}", processing_status="completed",
        audio_status="active", audio_path=str(audio_path), audio_mime_type="audio/webm",
    )
    db.add(answer)
    db.commit()
    evaluation_repo.create_or_update(db=db, answer_id=answer.id, overall_score=8, content_score=8)
    return session, question, answer


ROUTES = [("GET", "/answer"), ("GET", "/evaluation"), ("POST", "/evaluation/reevaluate"), ("POST", "/purge-audio")]


@pytest.mark.parametrize("method,suffix", ROUTES)
def test_own_session_with_another_students_question_is_rejected(db_session, api_client, tmp_path, method, suffix):
    attacker, headers = make_user(db_session, "attacker")
    victim, _ = make_user(db_session, "victim")
    own_session, _, _ = make_answered_question(db_session, attacker, tmp_path / "a.webm")
    _, victim_question, victim_answer = make_answered_question(db_session, victim, tmp_path / "v.webm")

    resp = api_client.request(
        method, f"/api/sessions/{own_session.id}/questions/{victim_question.id}{suffix}", headers=headers
    )

    assert resp.status_code == 404
    assert "Bí mật" not in resp.text
    assert (tmp_path / "v.webm").exists()
    db_session.refresh(victim_answer)
    assert victim_answer.audio_status == "active"


@pytest.mark.parametrize("method,suffix", ROUTES)
def test_another_students_session_is_forbidden(db_session, api_client, tmp_path, method, suffix):
    _, headers = make_user(db_session, "attacker")
    victim, _ = make_user(db_session, "victim")
    session, question, _ = make_answered_question(db_session, victim, tmp_path / "v.webm")
    resp = api_client.request(
        method, f"/api/sessions/{session.id}/questions/{question.id}{suffix}", headers=headers
    )
    assert resp.status_code == 403


def test_owner_and_supervisor_keep_access(db_session, api_client, tmp_path):
    student, student_headers = make_user(db_session, "owner")
    lecturer, lecturer_headers = make_user(db_session, "lecturer", role="lecturer")
    session, question, _ = make_answered_question(db_session, student, tmp_path / "o.webm", supervisor=lecturer)
    base = f"/api/sessions/{session.id}/questions/{question.id}"
    for headers in (student_headers, lecturer_headers):
        assert api_client.get(f"{base}/answer", headers=headers).status_code == 200
        assert api_client.get(f"{base}/evaluation", headers=headers).status_code == 200
    assert api_client.post(f"{base}/purge-audio", headers=lecturer_headers).status_code == 403
    assert api_client.post(f"{base}/purge-audio", headers=student_headers).status_code == 200


def test_audio_of_unlinked_answer_is_not_served(db_session, api_client, tmp_path):
    """No question/session/project to check against means no access, not free access."""
    _, headers = make_user(db_session, "someone")
    audio = tmp_path / "orphan.webm"
    audio.write_bytes(b"audio")
    answer = Answer(
        question_id=999999, processing_status="completed", audio_status="active",
        audio_path=str(audio), audio_mime_type="audio/webm",
    )
    db_session.add(answer)
    db_session.commit()
    assert api_client.get(f"/api/answers/{answer.id}/audio", headers=headers).status_code in (403, 404)


@pytest.mark.parametrize("bad_key", ["", "   ", "x" * (MIN_SECRET_KEY_LENGTH - 1), *PUBLISHED_SECRET_KEYS])
def test_missing_short_or_published_secret_key_stops_startup(bad_key):
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None, SECRET_KEY=bad_key)
    assert "SECRET_KEY" in str(exc.value)
    if bad_key.strip():
        assert bad_key not in str(exc.value)


def test_private_secret_key_is_accepted():
    assert Settings(_env_file=None, SECRET_KEY="k" * MIN_SECRET_KEY_LENGTH).SECRET_KEY
