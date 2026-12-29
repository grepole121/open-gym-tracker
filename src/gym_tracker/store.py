"""Minimal transactional SQLite workout & set log (no rigid plans, race-safe updates)."""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_UNSET = object()

_SCHEMA = """
PRAGMA user_version = 1;

CREATE TABLE IF NOT EXISTS workouts (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    started_at REAL NOT NULL,
    finished_at REAL
);

CREATE TABLE IF NOT EXISTS workout_sets (
    id TEXT PRIMARY KEY,
    workout_id TEXT NOT NULL REFERENCES workouts(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    exercise_id TEXT NOT NULL,
    target_reps INTEGER,
    target_weight REAL,
    rest_s INTEGER NOT NULL DEFAULT 90,
    actual_reps INTEGER,
    actual_weight REAL,
    camera_reps INTEGER,
    source TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    logged_at REAL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_workout_sets_workout_seq ON workout_sets(workout_id, seq);
"""


def _assemble_workout(w_row: dict[str, Any], sets: list[dict[str, Any]]) -> dict[str, Any]:
    is_active = w_row["status"] == "active"
    active_set = next((s for s in sets if s["status"] == "pending"), None) if is_active else None
    logged_sets = [s for s in sets if s["status"] == "logged"]
    last_logged = (
        max(logged_sets, key=lambda s: (float(s["logged_at"] or 0.0), int(s["seq"])))
        if logged_sets
        else None
    )
    rest_deadline = None
    if (
        is_active
        and active_set is not None
        and last_logged
        and last_logged["logged_at"]
        and int(last_logged["rest_s"]) > 0
    ):
        rest_deadline = float(last_logged["logged_at"]) + int(last_logged["rest_s"])
    return {
        **w_row,
        "sets": sets,
        "active_set": active_set,
        "last_logged_set": last_logged,
        "rest_deadline_unix": rest_deadline,
    }


class WorkoutStore:
    """Thread-safe local SQLite store for active sessions and workout history."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def start_workout(self, *, name: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        """Atomically start a new workout (rolls back cleanly if any item fails validation)."""
        expanded: list[tuple[str, int | None, float | None, int]] = []
        for item in items:
            count = int(item.get("sets", 1))
            if count < 1 or count > 50:
                raise ValueError(f"sets must be between 1 and 50, got {count}")
            ex_id = str(item["exercise_id"])
            t_reps = int(item["target_reps"]) if item.get("target_reps") is not None else None
            t_wt = float(item["target_weight"]) if item.get("target_weight") is not None else None
            rest_s = int(item.get("rest_s", 90))
            for _ in range(count):
                expanded.append((ex_id, t_reps, t_wt, rest_s))
        if not expanded:
            raise ValueError("Workout must contain at least one set")

        now = time.time()
        wid = f"w-{uuid.uuid4().hex[:10]}"
        with self._tx() as conn:
            conn.execute(
                "UPDATE workouts SET status = 'finished', finished_at = COALESCE(finished_at, ?) WHERE status = 'active'",
                (now,),
            )
            conn.execute(
                "INSERT INTO workouts (id, name, status, started_at) VALUES (?, ?, 'active', ?)",
                (wid, name or "Workout", now),
            )
            for seq, (ex_id, t_reps, t_wt, rest_s) in enumerate(expanded, 1):
                sid = f"s-{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO workout_sets
                        (id, workout_id, seq, exercise_id, target_reps, target_weight, rest_s, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
                    """,
                    (sid, wid, seq, ex_id, t_reps, t_wt, rest_s),
                )
        return self.get_workout(wid)  # type: ignore[return-value]

    def get_active_workout(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM workouts WHERE status = 'active' ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            return self.get_workout(row["id"]) if row else None

    def get_workout(self, workout_id: str) -> dict[str, Any] | None:
        with self._lock:
            w = self._conn.execute("SELECT * FROM workouts WHERE id = ?", (workout_id,)).fetchone()
            if not w:
                return None
            sets = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM workout_sets WHERE workout_id = ? ORDER BY seq ASC",
                    (workout_id,),
                ).fetchall()
            ]
            return _assemble_workout(dict(w), sets)

    def add_set(
        self,
        workout_id: str,
        *,
        exercise_id: str,
        target_reps: int | None = None,
        target_weight: float | None = None,
        rest_s: int = 90,
    ) -> dict[str, Any]:
        with self._tx() as conn:
            w = conn.execute("SELECT status FROM workouts WHERE id = ?", (workout_id,)).fetchone()
            if not w:
                raise KeyError(f"Unknown workout_id {workout_id!r}")
            if w["status"] != "active":
                raise ValueError(f"Workout {workout_id!r} is already finished")
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS m FROM workout_sets WHERE workout_id = ?",
                (workout_id,),
            ).fetchone()
            seq = int(row["m"]) + 1
            sid = f"s-{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO workout_sets
                    (id, workout_id, seq, exercise_id, target_reps, target_weight, rest_s, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
                """,
                (sid, workout_id, seq, exercise_id, target_reps, target_weight, int(rest_s)),
            )
        return self.get_workout(workout_id)  # type: ignore[return-value]

    def log_set(
        self,
        set_id: str,
        *,
        reps: int,
        weight: float | None | object = _UNSET,
        source: str = "manual",
        notes: str | None = None,
        only_if_pending: bool = False,
    ) -> dict[str, Any] | None:
        """Log or correct a set. Preserves ``camera_reps`` provenance when a user edits a camera set."""
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT s.*, w.status AS workout_status
                FROM workout_sets s
                JOIN workouts w ON w.id = s.workout_id
                WHERE s.id = ?
                """,
                (set_id,),
            ).fetchone()
            if not row:
                raise KeyError(f"Unknown set_id {set_id!r}")
            if only_if_pending and (
                row["status"] != "pending" or row["workout_status"] != "active"
            ):
                return None

            if weight is _UNSET:
                eff_weight = (
                    row["actual_weight"] if row["status"] == "logged" else row["target_weight"]
                )
            else:
                eff_weight = weight

            is_auto = source != "manual"
            camera_reps = int(reps) if is_auto else row["camera_reps"]
            eff_source = (
                "camera_edited" if (not is_auto and row["camera_reps"] is not None) else source
            )
            now = row["logged_at"] if row["status"] == "logged" else time.time()
            cur = conn.execute(
                """
                UPDATE workout_sets
                SET actual_reps = ?,
                    actual_weight = ?,
                    camera_reps = ?,
                    source = ?,
                    status = 'logged',
                    logged_at = ?,
                    notes = COALESCE(?, notes)
                WHERE id = ?
                  AND (
                    ? = 0
                    OR (
                      status = 'pending'
                      AND EXISTS (
                        SELECT 1 FROM workouts w
                        WHERE w.id = workout_sets.workout_id AND w.status = 'active'
                      )
                    )
                  )
                """,
                (
                    int(reps),
                    eff_weight,
                    camera_reps,
                    eff_source,
                    now,
                    notes,
                    set_id,
                    1 if only_if_pending else 0,
                ),
            )
            if only_if_pending and cur.rowcount == 0:
                return None
            wid = row["workout_id"]
        return self.get_workout(wid)

    def update_pending_target(
        self,
        set_id: str,
        *,
        target_reps: int | None | object = _UNSET,
        target_weight: float | None | object = _UNSET,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Edit a pending set's target reps/weight on an active workout."""
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT s.*, w.status AS workout_status
                FROM workout_sets s JOIN workouts w ON w.id = s.workout_id
                WHERE s.id = ?
                """,
                (set_id,),
            ).fetchone()
            if not row:
                raise KeyError(f"Unknown set_id {set_id!r}")
            if row["workout_status"] != "active":
                raise ValueError(f"Workout {row['workout_id']!r} is already finished")
            new_reps = row["target_reps"] if target_reps is _UNSET else target_reps
            new_weight = row["target_weight"] if target_weight is _UNSET else target_weight
            cur = conn.execute(
                """
                UPDATE workout_sets
                SET target_reps = ?, target_weight = ?, notes = COALESCE(?, notes)
                WHERE id = ? AND status = 'pending'
                  AND EXISTS (SELECT 1 FROM workouts w WHERE w.id = workout_sets.workout_id AND w.status = 'active')
                """,
                (new_reps, new_weight, notes, set_id),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Set {set_id!r} is no longer pending")
            wid = row["workout_id"]
        return self.get_workout(wid)  # type: ignore[return-value]

    def skip_set(self, set_id: str) -> dict[str, Any]:
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT s.workout_id, w.status AS workout_status
                FROM workout_sets s JOIN workouts w ON w.id = s.workout_id
                WHERE s.id = ?
                """,
                (set_id,),
            ).fetchone()
            if not row:
                raise KeyError(f"Unknown set_id {set_id!r}")
            if row["workout_status"] != "active":
                raise ValueError(f"Workout {row['workout_id']!r} is already finished")
            cur = conn.execute(
                """
                UPDATE workout_sets SET status = 'skipped'
                WHERE id = ? AND status = 'pending'
                  AND EXISTS (SELECT 1 FROM workouts w WHERE w.id = workout_sets.workout_id AND w.status = 'active')
                """,
                (set_id,),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Set {set_id!r} is no longer pending")
            wid = row["workout_id"]
        return self.get_workout(wid)  # type: ignore[return-value]

    def finish_workout(self, workout_id: str) -> dict[str, Any]:
        with self._tx() as conn:
            w = conn.execute("SELECT 1 FROM workouts WHERE id = ?", (workout_id,)).fetchone()
            if not w:
                raise KeyError(f"Unknown workout_id {workout_id!r}")
            conn.execute(
                "UPDATE workouts SET status = 'finished', finished_at = COALESCE(finished_at, ?) WHERE id = ?",
                (time.time(), workout_id),
            )
        return self.get_workout(workout_id)  # type: ignore[return-value]

    def list_history(self, *, limit: int = 25) -> list[dict[str, Any]]:
        """Return recent workouts with full sets in 2 SQL queries (no N+1)."""
        with self._lock:
            w_rows = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM workouts ORDER BY started_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            ]
            if not w_rows:
                return []
            ids = [w["id"] for w in w_rows]
            placeholders = ",".join("?" for _ in ids)
            set_rows = self._conn.execute(
                f"SELECT * FROM workout_sets WHERE workout_id IN ({placeholders}) ORDER BY seq ASC",
                ids,
            ).fetchall()
            by_wid: dict[str, list[dict[str, Any]]] = {wid: [] for wid in ids}
            for sr in set_rows:
                by_wid[sr["workout_id"]].append(dict(sr))
            return [_assemble_workout(w, by_wid[w["id"]]) for w in w_rows]
