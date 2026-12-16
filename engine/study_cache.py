"""Bounded caches of numeric study inputs and outcomes. Never store live planner state."""

from infrastructure.lru import BoundedCache as StudyMemo


class StudyResources:
    """Shared across reports in one application. Inputs to the caches exclude names."""

    def __init__(self):
        self.points = StudyMemo(16384)
        self.projects = StudyMemo(1024)
        self.tariffs = StudyMemo(4096)
