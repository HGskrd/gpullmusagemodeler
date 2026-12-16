"""Domain identity."""

from __future__ import annotations

import threading

_uid_counter = 0
_uid_lock = threading.Lock()


def _next_uid() -> int:
    global _uid_counter
    with _uid_lock:
        _uid_counter += 1
        return _uid_counter
