"""
Shared pytest fixtures and test database isolation helpers for ThesisAI backend (T1).

Guarantees:
1. All SQLAlchemy ORM models are registered on Base.metadata before Base.metadata.create_all().
2. Every test runs against a fresh, isolated in-memory SQLite database (StaticPool).
3. FastAPI dependency_overrides[get_db] and every background-task SessionLocal reference
   are bound strictly to the active test database and restored unconditionally in teardown,
   even if a test fails.
4. Zero import-time global mutation across test modules, so `pytest tests` passes cleanly
   from a clean checkout regardless of file collection order.
"""
import contextlib
import http.server
import os
import threading
import secrets
import sys
from typing import Callable, Generator, Iterable, Tuple

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

# Settings refuses to load without a private SECRET_KEY; tests use a throwaway one per run
# (exported through os.environ so it is shared with subprocesses started by the startup-recovery tests).
os.environ.setdefault("SECRET_KEY", secrets.token_urlsafe(48))
# No Ollama in tests: use hash vectors, whose similarities are lower than those of bge-m3.
os.environ["ALLOW_FAKE_EMBEDDINGS"] = "true"
os.environ["RAG_MIN_SIMILARITY"] = "0.2"


class _OllamaDown(http.server.BaseHTTPRequestHandler):
    """Refuses every call at once, so tests never use (or wait for) a real Ollama."""

    def _refuse(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(503)
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_GET = do_POST = _refuse

    def log_message(self, *_args):
        pass


_ollama_down = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OllamaDown)
threading.Thread(target=_ollama_down.serve_forever, daemon=True).start()
os.environ["OLLAMA_BASE_URL"] = f"http://127.0.0.1:{_ollama_down.server_port}"

# Register ALL ORM models on Base.metadata before any create_all() call.
import app.models  # noqa: F401, E402
from app import main as main_module  # noqa: E402
from app.api.routes import knowledge_profiles as knowledge_profiles_route  # noqa: E402
from app.db import session as db_session_module  # noqa: E402
from app.db.session import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import answer_processing_pipeline as answer_pipeline_module  # noqa: E402
from app.services import audio_privacy_service as audio_privacy_module  # noqa: E402
from app.services import presentation_processing_pipeline as pres_pipeline_module  # noqa: E402
from app.services.background_worker import background_worker  # noqa: E402

# Run background jobs before the TestClient call returns, as BackgroundTasks does.
background_worker.inline = True

_SESSION_LOCAL_TARGETS = (
    db_session_module,
    knowledge_profiles_route,
    answer_pipeline_module,
    audio_privacy_module,
    pres_pipeline_module,
)
_REAL_STARTUP_RECOVERY = main_module._run_startup_recovery
_REAL_PERIODIC_PURGE_ENABLED = main_module._is_periodic_purge_enabled


def create_isolated_test_db() -> Tuple[Engine, sessionmaker]:
    """Create a fresh in-memory SQLite engine containing the complete ORM schema."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, session_factory


@contextlib.contextmanager
def bind_test_database(
    session_factory: sessionmaker,
    *,
    enable_startup_recovery: bool = False,
    enable_periodic_purge: bool = False,
) -> Generator[sessionmaker, None, None]:
    """
    Bind FastAPI's get_db dependency and every background-task SessionLocal reference
    to `session_factory`, always restoring original state even when an exception occurs.

    By default, disables `app.main._run_startup_recovery` and lifespan periodic audio purge
    during normal business tests so opening extra `TestClient(app)` instances (e.g. concurrent
    B2 worker threads) never runs startup maintenance against an actively processing test run.
    Startup/scheduler tests opt in explicitly via `enable_startup_recovery=True` /
    `enable_periodic_purge=True`.
    """
    orig_overrides = dict(app.dependency_overrides)
    orig_session_locals = {mod: getattr(mod, "SessionLocal") for mod in _SESSION_LOCAL_TARGETS}
    orig_startup_recovery = main_module._run_startup_recovery
    orig_periodic_purge_enabled = main_module._is_periodic_purge_enabled

    def _override_get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    for mod in _SESSION_LOCAL_TARGETS:
        setattr(mod, "SessionLocal", session_factory)
    main_module._run_startup_recovery = (
        _REAL_STARTUP_RECOVERY if enable_startup_recovery else (lambda: None)
    )
    main_module._is_periodic_purge_enabled = (
        _REAL_PERIODIC_PURGE_ENABLED if enable_periodic_purge else (lambda: False)
    )

    try:
        yield session_factory
    finally:
        main_module._run_startup_recovery = orig_startup_recovery
        main_module._is_periodic_purge_enabled = orig_periodic_purge_enabled
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        for mod, orig_factory in orig_session_locals.items():
            setattr(mod, "SessionLocal", orig_factory)


@contextlib.contextmanager
def bind_module_test_environment(module) -> Generator[sessionmaker, None, None]:
    """
    Create a fresh isolated test DB, wire FastAPI + background-task SessionLocal,
    and bind module-level `test_engine`, `TestingSessionLocal`, and `client` if defined.
    Restores every attribute and disposes the engine on exit.
    """
    engine, session_factory = create_isolated_test_db()
    orig_module_attrs = {}
    for attr_name in ("test_engine", "TestingSessionLocal", "client"):
        if hasattr(module, attr_name):
            orig_module_attrs[attr_name] = getattr(module, attr_name)

    if "test_engine" in orig_module_attrs:
        setattr(module, "test_engine", engine)
    if "TestingSessionLocal" in orig_module_attrs:
        setattr(module, "TestingSessionLocal", session_factory)

    with bind_test_database(session_factory):
        test_client = None
        if "client" in orig_module_attrs:
            test_client = TestClient(app)
            setattr(module, "client", test_client)
        try:
            yield session_factory
        finally:
            if test_client is not None:
                test_client.close()
            for attr_name, orig_val in orig_module_attrs.items():
                setattr(module, attr_name, orig_val)
            engine.dispose()


def run_standalone_tests(module, test_funcs: Iterable[Callable[[], None]]) -> None:
    """Helper for direct `python tests/test_xxx.py` execution with full per-test isolation."""
    for test_fn in test_funcs:
        with bind_module_test_environment(module):
            test_fn()


@pytest.fixture(autouse=True)
def _isolate_test_db_per_test(request) -> Generator[sessionmaker, None, None]:
    """
    Autouse fixture ensuring every test function runs with its own complete SQLite DB,
    scoped FastAPI `get_db` override, and synchronized background-task `SessionLocal`.
    """
    with bind_module_test_environment(request.module) as session_factory:
        yield session_factory


@pytest.fixture
def test_session_factory(_isolate_test_db_per_test: sessionmaker) -> sessionmaker:
    """Return the active isolated SQLAlchemy sessionmaker for the current test."""
    return _isolate_test_db_per_test


@pytest.fixture
def db_session(test_session_factory: sessionmaker) -> Generator[Session, None, None]:
    """Provide a scoped SQLAlchemy Session backed by the current test's isolated DB."""
    db = test_session_factory()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def api_client(_isolate_test_db_per_test: sessionmaker) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient already bound to the current test's isolated DB."""
    with TestClient(app) as client:
        yield client

