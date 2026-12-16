"""Domain revisions."""

from __future__ import annotations

from functools import wraps
from typing import Callable, Concatenate, ParamSpec, TypeVar

from domain.configuration import PlannerState

_MutationArgs = ParamSpec("_MutationArgs")
_MutationResult = TypeVar("_MutationResult")


def bumps_revision(
    function: Callable[Concatenate[PlannerState, _MutationArgs], _MutationResult],
) -> Callable[Concatenate[PlannerState, _MutationArgs], _MutationResult]:
    """Ensure mutators of nested dataclasses and lists invalidate state caches."""

    @wraps(function)
    def wrapped(
        state: PlannerState, *args: _MutationArgs.args, **kwargs: _MutationArgs.kwargs
    ) -> _MutationResult:
        before = state.revision
        result = function(state, *args, **kwargs)
        if state.revision == before:
            state.touch()
        return result

    # Marker read by test_revision_cache so a new mutator that forgets this
    # decorator fails the suite instead of silently serving stale cached JSON.
    wrapped.__bumps_revision__ = True  # type: ignore[attr-defined]
    return wrapped
