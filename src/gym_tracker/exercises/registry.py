"""Exercise registry backed by ``config/exercises.yaml`` + gitignored ``config/local.yaml``."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from gym_tracker.config import (
    load_exercises,
    local_overlay_path,
    patch_local_exercise,
    sanitize_config_error,
)
from gym_tracker.models import ExerciseSpec

log = logging.getLogger(__name__)


class ExerciseRegistry:
    """Auto-reloading container for exercises with atomic local.yaml calibration patches."""

    def __init__(self, exercises_path: Path, *, local_path: Path | None = None) -> None:
        self.path = Path(exercises_path)
        self._local_path = (
            Path(local_path) if local_path is not None else local_overlay_path(self.path)
        )
        self._lock = threading.RLock()
        self._mtimes: tuple[tuple[int, int], tuple[int, int]] = ((0, 0), (0, 0))
        self._last_stat_check: float = 0.0
        self._version = 0
        self._specs: dict[str, ExerciseSpec] = {}
        self.last_error: str | None = None
        self._refresh_if_changed(force=True)

    @property
    def version(self) -> int:
        with self._lock:
            self._refresh_if_changed()
            return self._version

    @staticmethod
    def _file_sig(p: Path) -> tuple[int, int]:
        try:
            st = p.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return (0, 0)

    def _current_mtimes(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return (self._file_sig(self.path), self._file_sig(self._local_path))

    def _refresh_if_changed(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_stat_check) < 0.5:
            return
        self._last_stat_check = now
        mt = self._current_mtimes()
        if not force and mt == self._mtimes:
            return
        try:
            specs = load_exercises(self.path, local_path=self._local_path)
        except Exception as exc:  # noqa: BLE001
            if not self._specs:
                raise
            safe_msg = sanitize_config_error(exc)
            log.warning("Config reload failed (kept last valid exercises): %s", safe_msg)
            self.last_error = f"Config reload error (kept last valid exercises): {safe_msg}"
            self._mtimes = mt
            return
        self._specs = specs
        self.last_error = None
        self._mtimes = mt
        self._version += 1

    def list(self) -> list[ExerciseSpec]:
        with self._lock:
            self._refresh_if_changed()
            return list(self._specs.values())

    def get(self, exercise_id: str) -> ExerciseSpec:
        with self._lock:
            self._refresh_if_changed()
            if exercise_id not in self._specs:
                raise KeyError(
                    f"Unknown exercise {exercise_id!r}. Available: {sorted(self._specs)}"
                )
            return self._specs[exercise_id]

    def patch_local(self, exercise_id: str, updates: dict[str, Any]) -> ExerciseSpec:
        with self._lock:
            updated = patch_local_exercise(
                self.path, exercise_id, updates, local_path=self._local_path
            )
            self._refresh_if_changed(force=True)
            return updated
