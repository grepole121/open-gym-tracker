"""Extensible exercise registry and optional refined window counters."""

from gym_tracker.exercises.counters import (
    WINDOW_COUNTERS,
    WindowCountResult,
    resolve_window_counter,
)
from gym_tracker.exercises.registry import ExerciseRegistry

__all__ = [
    "WINDOW_COUNTERS",
    "ExerciseRegistry",
    "WindowCountResult",
    "resolve_window_counter",
]
