"""In-memory rate limiting.

Two layers, both sliding windows:

* **Per session** (``session_allow``): timestamps kept in the visitor's Streamlit
  ``session_state``. Stops one browser tab from hammering the paid AI API or the
  search service. A visitor can reset it by opening a new session (reloading the
  page), so it is a courtesy limit, not a security boundary.
* **Global** (``RateLimiter``): one counter per server process, shared by every
  session. This is the actual cap on how fast the app can spend the Groq quota or
  call the search service, whatever the number of sessions.

Limitations (documented in the README): state is lost on restart, is not shared
between processes or replicas, and there is no per-IP identity (Streamlit does
not expose a trustworthy client IP). A limit of 0 disables that limit.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, MutableMapping

WINDOW_SECONDS = 60.0


class RateLimiter:
    """Thread-safe sliding-window limiter: at most ``limit`` events per ``window``."""

    def __init__(self, limit: int, window: float = WINDOW_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.limit = limit
        self.window = window
        self._clock = clock
        self._events: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, limit: int | None = None) -> float:
        """Record an event if allowed. Returns 0.0 when allowed, else seconds to wait."""
        limit = self.limit if limit is None else limit
        if limit <= 0:
            return 0.0
        with self._lock:
            now = self._clock()
            while self._events and now - self._events[0] >= self.window:
                self._events.popleft()
            if len(self._events) >= limit:
                return max(0.1, self.window - (now - self._events[0]))
            self._events.append(now)
            return 0.0

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


def session_allow(state: MutableMapping, action: str, limit: int,
                  window: float = WINDOW_SECONDS, now: float | None = None) -> float:
    """Per-session sliding window stored in ``state`` (Streamlit session_state).

    Returns 0.0 and records the event when allowed, otherwise seconds to wait.
    """
    if limit <= 0:
        return 0.0
    now = time.time() if now is None else now
    key = f"_rate_{action}"
    stamps = state.get(key)
    if not isinstance(stamps, list):
        stamps = []
    stamps = [t for t in stamps if isinstance(t, (int, float)) and 0 <= now - t < window]
    if len(stamps) >= limit:
        state[key] = stamps
        return max(0.1, window - (now - min(stamps)))
    stamps.append(now)
    state[key] = stamps
    return 0.0


def wait_message(seconds: float, what: str) -> str:
    wait = max(1, int(seconds + 0.999))
    return (f"You've reached the limit for {what} for now. Please wait about {wait} "
            f"second{'s' if wait != 1 else ''} and try again.")
