"""
Process-wide lock around every heavy local AI task (Whisper, Ollama chat, embeddings) so two of
them never run together and exceed the 16 GB RAM budget.

The lock is reentrant: a pipeline that already holds it may call another service that takes it.
It lives in memory, so the backend must run as ONE process (uvicorn without `--workers`).
"""
from contextlib import contextmanager
import threading
from typing import Iterator, Optional

AI_WORKER_LOCK = threading.RLock()

# How long an interactive request (RAG question, re-scoring) waits before giving up.
INTERACTIVE_WAIT_SECONDS = 25.0

AI_BUSY_MESSAGE = (
    "Máy chủ AI đang bận xử lý một tác vụ khác. Vui lòng thử lại sau ít phút."
)


class AIBusyError(RuntimeError):
    """The AI slot stayed occupied for longer than the caller was willing to wait."""

    def __init__(self, message: str = AI_BUSY_MESSAGE):
        super().__init__(message)


@contextmanager
def ai_slot(timeout: Optional[float] = None) -> Iterator[None]:
    """Hold the AI slot. With `timeout`, raise AIBusyError instead of waiting for longer."""
    acquired = AI_WORKER_LOCK.acquire(timeout=-1 if timeout is None else timeout)
    if not acquired:
        raise AIBusyError()
    try:
        yield
    finally:
        AI_WORKER_LOCK.release()
