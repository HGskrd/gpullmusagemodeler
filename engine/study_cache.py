"""Bounded caches of numeric study inputs and outcomes. Never store live planner state."""

from collections import OrderedDict
from threading import Lock


class StudyMemo:
    def __init__(self, limit: int):
        self._limit = limit
        self._items: OrderedDict = OrderedDict()
        self._lock = Lock()

    def get(self, key, default=None):
        with self._lock:
            if key not in self._items:
                return default
            self._items.move_to_end(key)
            return self._items[key]

    def put(self, key, value):
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            if len(self._items) > self._limit:
                self._items.popitem(last=False)
        return value


class StudyResources:
    """Shared across reports in one application. Inputs to the caches exclude names."""

    def __init__(self):
        self.points = StudyMemo(16384)
        self.projects = StudyMemo(1024)
        self.tariffs = StudyMemo(4096)
