"""Registration rules, login limits, public endpoints and checks on generated questions."""
import subprocess
import sys

import pytest

from app.core.config import settings
from app.core.login_limiter import MAX_FAILURES, WINDOW_SECONDS, login_limiter
from app.schemas.question import QuestionDifficulty
from app.services.evaluation_service import evaluation_service
from app.services.question_generator import QuestionGeneratorService
from app.services.rag_retriever import RetrievedChunk, rag_retriever
from tests.test_access_control import make_user


@pytest.fixture(autouse=True)
def _fresh_limiter():
    login_limiter._failures.clear()
    yield
    login_limiter._failures.clear()


def register(client, **overrides):
    payload = {"name": "Người dùng", "email": "a@example.com", "password": "mat-khau-1", **overrides}
    return client.post("/api/auth/register", json=payload)


@pytest.mark.parametrize("password,status", [
    ("1234567", 422), ("12345678", 201), ("x" * 72, 201), ("x" * 73, 422), ("ậ" * 25, 422),
])
def test_password_length(api_client, password, status):
    assert register(api_client, password=password).status_code == status


def test_lecturer_needs_the_invite_code(api_client, monkeypatch):
    assert register(api_client, role="lecturer").status_code == 403
    monkeypatch.setattr(settings, "LECTURER_INVITE_CODE", "ma-giang-vien")
    assert register(api_client, role="lecturer", invite_code="sai").status_code == 403
    created = register(api_client, role="lecturer", invite_code="ma-giang-vien")
    assert created.status_code == 201 and created.json()["role"] == "lecturer"


def test_login_is_blocked_after_too_many_failures(api_client, monkeypatch):
    register(api_client)

    def login(password, email="a@example.com"):
        return api_client.post("/api/auth/login", json={"email": email, "password": password})

    for _ in range(MAX_FAILURES):
        assert login("sai").status_code == 401
    blocked = login("mat-khau-1")
    assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) > 0
    assert login("sai", email="b@example.com").status_code == 401

    now = login_limiter._failures["a@example.com"][-1]
    monkeypatch.setattr("app.core.login_limiter.time.monotonic", lambda: now + WINDOW_SECONDS + 1)
    assert login("mat-khau-1").status_code == 200


def test_public_health_reveals_nothing(db_session, api_client):
    body = api_client.get("/api/health").text
    assert "storage" not in body and "11434" not in body and settings.LLM_MODEL not in body
    _, student = make_user(db_session, "student")
    _, admin = make_user(db_session, "admin", role="admin")
    assert api_client.get("/api/health/details").status_code in (401, 403)
    assert api_client.get("/api/health/details", headers=student).status_code == 403
    assert api_client.get("/api/health/details", headers=admin).status_code == 200


def test_api_docs_are_only_served_in_debug():
    code = (
        "from app.main import app; from fastapi.testclient import TestClient; "
        "c = TestClient(app); print(c.get('/api/docs').status_code, c.get('/api/openapi.json').status_code)"
    )
    for debug, expected in (("false", "404 404"), ("true", "200 200")):
        import os
        env = {**os.environ, "DEBUG": debug}
        out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], env=env, capture_output=True, text=True)
        assert out.stdout.strip() == expected, out.stderr[-500:]


# ---------------------------------------------------------------- generated questions

CATEGORY_TABLE = "Bảng danh_muc | Mã danh mục | Tên danh mục | Slug dùng cho đường dẫn"


def test_answer_about_another_table_is_rejected():
    supported = QuestionGeneratorService._is_answer_supported
    outline = "- Mã danh mục\n- Tên danh mục\n- Slug"
    easy, hard = QuestionDifficulty.EASY, QuestionDifficulty.HARD
    assert not supported("Em hãy mô tả bảng mon_an?", outline, CATEGORY_TABLE, easy)
    assert not supported("Vì sao bảng mon_an thiết kế như vậy?", outline, CATEGORY_TABLE, hard)
    assert supported("Em hãy mô tả bảng danh_muc?", outline, CATEGORY_TABLE, easy)
    assert not supported("Em hãy mô tả bảng?", "- Giá bán lẻ\n- Hình ảnh món", CATEGORY_TABLE, easy)


@pytest.mark.parametrize("text,ok", [
    ("Vì sao sinh viên cần nắm vững quy trình phân tích thiết kế?", False),
    ("Thưa hội đồng, em xin hỏi về kiến trúc hệ thống?", False),
    ("Vì sao em chọn mô hình MVC cho hệ thống quản lý sinh viên?", True),
])
def test_questions_with_the_wrong_role_are_rejected(text, ok):
    assert QuestionGeneratorService._passes_hygiene(text, "- Ý thứ nhất đủ dài\n- Ý thứ hai đủ dài") is ok


def test_recall_question_is_not_hard():
    normalize = QuestionGeneratorService._normalize_difficulty
    assert normalize("hard", "Yêu cầu về hiệu năng bao gồm những gì?") == QuestionDifficulty.EASY
    assert normalize("hard", "Nếu tải tăng gấp 10 lần thì điểm nghẽn là gì?") == QuestionDifficulty.HARD


def test_scoring_adds_passages_close_to_what_was_said(db_session, monkeypatch):
    found = [
        RetrievedChunk(i, 1, None, "Chương 2", f"đoạn {i}", 0.7) for i in (1, 2, 3, 4)
    ]
    monkeypatch.setattr(rag_retriever, "retrieve", lambda *_a, **_k: found)
    evidence = evaluation_service._retrieve_spoken_evidence(db_session, 1, "lời nói", {1})
    assert len(evidence) == 2
    assert "đoạn 2" in evidence[0] and "Chương 2" in evidence[0]
