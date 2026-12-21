"""Limits password guessing. Kept in memory because the backend runs as a single process."""
from collections import deque
import threading
import time
from typing import Deque, Dict

MAX_FAILURES = 10
WINDOW_SECONDS = 300.0
MAX_TRACKED_EMAILS = 10_000


class LoginLimiter:
    """
    Blocks an email for a while after too many wrong passwords.

    Counted per email, not per address: behind the tunnel every request comes from the same proxy,
    and a forwarded address is chosen by the caller.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._failures: Dict[str, Deque[float]] = {}

    def _recent(self, email: str, now: float) -> Deque[float]:
        entries = self._failures.get(email, deque())
        while entries and now - entries[0] >= WINDOW_SECONDS:
            entries.popleft()
        if not entries:
            self._failures.pop(email, None)
        return entries

    def seconds_until_allowed(self, email: str) -> float:
        now = time.monotonic()
        with self._lock:
            entries = self._recent(email, now)
            if len(entries) < MAX_FAILURES:
                return 0.0
            return WINDOW_SECONDS - (now - entries[0])

    def record_failure(self, email: str) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._failures) >= MAX_TRACKED_EMAILS:
                for tracked in list(self._failures):
                    self._recent(tracked, now)
            entries = self._recent(email, now)
            entries.append(now)
            self._failures[email] = entries

    def reset(self, email: str) -> None:
        with self._lock:
            self._failures.pop(email, None)


login_limiter = LoginLimiter()
