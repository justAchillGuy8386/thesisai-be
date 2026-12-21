"""
Single background worker for all long AI jobs.

FastAPI's BackgroundTasks runs every job in its shared thread pool, so each waiting job held one
request thread (and usually a database connection). Here waiting jobs are only entries in a queue:
one thread runs them in order, and each job opens its own database session when its turn comes.

The queue is in memory. Whatever a restart loses is marked as failed and retryable by
`app.services.startup_recovery`.
"""
import logging
import queue
import threading
from typing import Any, Callable, Optional, Tuple

logger = logging.getLogger(__name__)

_Job = Tuple[Callable[..., Any], Tuple[Any, ...]]


class BackgroundWorker:
    def __init__(self) -> None:
        # Tests set this to run jobs immediately in the calling thread.
        self.inline = False
        self._queue: "queue.Queue[_Job]" = queue.Queue()
        self._start_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def submit(self, fn: Callable[..., Any], *args: Any) -> None:
        if self.inline:
            fn(*args)
            return
        self._queue.put((fn, args))
        self._ensure_started()

    def pending(self) -> int:
        """Number of jobs still waiting for their turn."""
        return self._queue.qsize()

    def _ensure_started(self) -> None:
        with self._start_lock:
            if self._thread is None or not self._thread.is_alive():
                # Daemon: stopping the server must not wait minutes for a transcription.
                self._thread = threading.Thread(target=self._run, name="ai-worker", daemon=True)
                self._thread.start()

    def _run(self) -> None:
        while True:
            fn, args = self._queue.get()
            try:
                fn(*args)
            except Exception:
                logger.exception("Background job %s%r failed", getattr(fn, "__name__", fn), args)
            finally:
                self._queue.task_done()


background_worker = BackgroundWorker()
