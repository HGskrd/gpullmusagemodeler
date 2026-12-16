"""Thread-safe entry-bounded LRU for detached values."""

from collections import OrderedDict
from threading import Lock


class BoundedCache:
    def __init__(self, limit: int):
        self._limit = max(1, int(limit))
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
