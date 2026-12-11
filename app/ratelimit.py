"""Protects the LLM provider's quota from bursts of /ask requests.

Every /ask call spends tokens from one shared LLM quota (Groq free tier: 8k tokens/minute), so the
limits are global rather than per client:
- a sliding-window limit on questions per minute, rejected right away with a retry time;
- a concurrency limit, so agent runs queue instead of hitting the provider in parallel.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Callable


class SlidingWindowLimiter:
    def __init__(self, max_calls: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.max_calls = max_calls
        self.window_s = window_s
        self._clock = clock
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def try_acquire(self) -> int:
        """Record a call and return 0, or return the whole seconds to wait if the limit is reached."""
        with self._lock:
            now = self._clock()
            while self._calls and now - self._calls[0] >= self.window_s:
                self._calls.popleft()
            if len(self._calls) >= self.max_calls:
                return max(1, math.ceil(self.window_s - (now - self._calls[0])))
            self._calls.append(now)
            return 0
