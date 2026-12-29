"""Count-independent set boundary & rep detector driven cleanly by ``ExerciseSpec``.

Handles three modes transparently for any exercise:
  1. **Pose-only** (default when ``spec.bar_roi is None``): normalized posture gate, turn
     arming, midpoint-return rep counting (+ optional lockout credit & refined window counters).
  2. **Racked barbell mode** (``spec.bar_roi`` set + ``spec.bar_mode == "racked"``): works on
     ANY racked/resting barbell lift (+1 downward or -1 upward).
  3. **Free barbell mode** (``spec.bar_roi`` set + ``spec.bar_mode == "free"``): works on ANY
     free-moving barbell lift. Signal source is locked per open window so bar dropouts never
     mix bar Y with pose signal to cause phantom reps.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from gym_tracker.bar_tracker import FreeBarTracker, RackedBarTracker
from gym_tracker.exercises.counters import invoke_window_counter, resolve_window_counter
from gym_tracker.features import (
    DEFAULT_MIN_JOINT_SCORE,
    check_posture,
    diagnose_posture,
    extract_pose_features,
    missing_required_joints,
    partial_departure_features,
)
from gym_tracker.models import CompletedWindow, ExerciseSpec, PoseSample

log = logging.getLogger(__name__)
_MAX_WINDOW_HISTORY = 6000


def physical_duration_reject_reason(
    spec: ExerciseSpec, *, start_s: float, end_s: float, reps: int
) -> str | None:
    p = spec.detector
    dur = end_s - start_s
    if dur <= 1e-6:
        return "duration_non_positive"
    if reps < p.min_set_reps:
        return f"below_min_set_reps({reps}<{p.min_set_reps})"
    if reps >= p.min_reps_for_duration_floor and dur < p.min_set_duration_s:
        return f"duration_too_short({dur:.2f}s<{p.min_set_duration_s:.2f}s)"
    if reps > 0 and (dur / reps) < p.min_seconds_per_rep:
        return f"pace_too_fast({dur / reps:.2f}s/rep<{p.min_seconds_per_rep:.2f}s/rep)"
    return None


@dataclass
class _ExitDwell:
    """Shared exit-confirmation timer for pose and racked-bar modes."""

    since_s: float | None = None
    all_empty: bool = False

    def reset(self) -> None:
        self.since_s = None
        self.all_empty = False

    def step(
        self, t: float, *, empty: bool, exit_dwell_s: float, empty_dwell_s: float
    ) -> tuple[bool, float, str]:
        if self.since_s is None:
            self.since_s = t
            self.all_empty = empty
        elif not empty:
            self.all_empty = False
        dwell = empty_dwell_s if self.all_empty else exit_dwell_s
        if (t - self.since_s) >= dwell:
            reason = "left_camera_view" if self.all_empty else "left_exercise_position"
            return True, self.since_s, reason
        return False, self.since_s, "confirming_departure"


@dataclass
class _PoseWindowState:
    """Mutable state for a single open pose / free-bar tracking window."""

    baseline: dict[str, float] | None = None
    signal_source: str | None = None  # locked per open window: "pose" | "bar_free"
    start_s: float | None = None
    direction: int = 0
    extreme: float = 0.0
    extreme_time_s: float = 0.0
    extreme_wrist_y: float | None = None
    turns: int = 0
    turn_extremes: list[dict[str, Any]] = field(default_factory=list)
    arming_turn_times: list[float] = field(default_factory=list)
    y_min: float = 0.0
    y_max: float = 0.0
    signal_min: float = 0.0
    signal_max: float = 0.0
    motion_seen_s: float | None = None
    motion_started_s: float | None = None
    pre_motion_dwell_s: float = 0.0
    last_motion_s: float | None = None
    departure_scale: float = 0.0
    live_high_water: int = 0
    bar_dropout_since_s: float | None = None
    collapsed_since_s: float | None = None
    knee_dip_since_s: float | None = None
    pose_dip_since_s: float | None = None
    samples: list[PoseSample] = field(default_factory=list)
    xs: list[float] = field(default_factory=list)


@dataclass
class BoundaryTracker:
    """Stateful single-set boundary and rep tracker for one ``ExerciseSpec``."""

    spec: ExerciseSpec
    min_joint_score: float = DEFAULT_MIN_JOINT_SCORE
    state: str = "waiting"
    reason: str = "awaiting_movement"
    armed: bool = False
    provisional_reps: int | None = None
    posture_ok: bool = False
    tracking_mode: str = "pose"
    bar_y: float | None = None
    missing_joints: list[str] = field(default_factory=list)
    posture_fails: list[str] = field(default_factory=list)
    last_counter_error: str | None = None

    _cursor_s: float | None = None
    _pose_cursor_s: float | None = None
    _win: _PoseWindowState = field(default_factory=_PoseWindowState)
    _exit: _ExitDwell = field(default_factory=_ExitDwell)
    _racked_xs: list[float] = field(default_factory=list)
    _posture_votes: list[tuple[int, int, int]] = field(default_factory=list)
    _racked_bar: RackedBarTracker | None = None
    _free_bar: FreeBarTracker | None = None

    def __post_init__(self) -> None:
        if self.spec.bar_roi is not None:
            if self.spec.bar_mode == "racked":
                self._racked_bar = RackedBarTracker(
                    working_direction=self.spec.working_direction,
                    min_rep_travel=self.spec.bar_min_rep_travel,
                    min_rep_dwell_s=self.spec.bar_min_rep_dwell_s,
                    racked_s=self.spec.bar_racked_s,
                )
            else:
                self._free_bar = FreeBarTracker()

    def status(self) -> dict[str, Any]:
        return {
            "exercise_id": self.spec.id,
            "state": self.state,
            "reason": self.reason,
            "armed": self.armed,
            "reps": self.provisional_reps if (self.armed or self.provisional_reps) else None,
            "posture_ok": self.posture_ok,
            "tracking_mode": self.tracking_mode,
            "bar_y": round(self.bar_y, 4) if self.bar_y is not None else None,
            "missing_joints": list(self.missing_joints),
            "posture_fails": list(self.posture_fails),
        }

    def update(
        self,
        sample: PoseSample | None,
        *,
        time_s: float | None = None,
        bar_evidence: dict[str, Any] | None = None,
        precomputed_features: dict[str, float] | None = None,
    ) -> CompletedWindow | None:
        """Advance state by one frame.

        Pass ``sample=None`` (with explicit ``time_s``) when pose inference was skipped on a
        high-FPS bar-tracking frame: bar trackers advance normally without treating skipped
        pose inference as an empty room.
        """
        t = float(
            time_s if time_s is not None else (sample.time_s if sample is not None else math.nan)
        )
        if not math.isfinite(t):
            return None
        if self._cursor_s is not None and t <= self._cursor_s:
            return None

        gap_s = (t - self._cursor_s) if self._cursor_s is not None else 0.0
        prev_t = self._cursor_s
        self._cursor_s = t
        pose_gap_s = (
            (t - self._pose_cursor_s)
            if (sample is not None and self._pose_cursor_s is not None)
            else 0.0
        )
        prev_pose_t = self._pose_cursor_s
        if sample is not None:
            self._pose_cursor_s = t

        # Long camera outage: pose stalls only count as outages in pose mode (not bar_racked/bar_free).
        in_racked = self._racked_bar is not None and self._racked_bar.is_open()
        use_pose_gap = self._win.signal_source == "pose" and not in_racked
        outage_gap = max(gap_s, pose_gap_s if use_pose_gap else 0.0)
        if prev_t is not None and outage_gap > self.spec.detector.outage_close_gap_s:
            end_ref = (
                prev_pose_t
                if (use_pose_gap and pose_gap_s > gap_s and prev_pose_t is not None)
                else prev_t
            )
            if in_racked and self._racked_bar is not None:
                reps = self._racked_bar.reps if self.armed else 0
                rep_times = tuple(self._racked_bar.rep_times_s)
                start_s = (
                    self._racked_bar.start_s if self._racked_bar.start_s is not None else end_ref
                )
                xs = list(self._racked_xs)
                self._racked_bar.reset_outage()
                self._clear_racked_outer()
                if reps > 0:
                    return self._finalize_window(
                        start_s=start_s,
                        end_s=end_ref,
                        confirmed_at_s=t,
                        reps=reps,
                        reason="camera_outage",
                        count_method="bar_racked",
                        window_xs=xs,
                        rep_times_s=rep_times,
                    )
                return None
            if self._racked_bar is not None:
                self._racked_bar.reset_outage()
            if self._free_bar is not None:
                self._free_bar.reset()
            if self.armed:
                win = self._close_pose_window(
                    t,
                    end_s=self._win.last_motion_s
                    if self._win.last_motion_s is not None
                    else end_ref,
                    reason="camera_outage",
                )
                self._clear_pose_motion()
                return win
            self._clear_pose_motion()
        elif (
            prev_t is not None
            and max(gap_s, pose_gap_s if use_pose_gap else 0.0) > self.spec.detector.max_frame_gap_s
            and not self.armed
        ):
            if self._racked_bar is not None and not self._racked_bar.is_open():
                self._racked_bar.still_ref = None
                self._racked_bar.still_since_s = None
            self._clear_pose_motion()

        features: dict[str, float] | None = None
        present = False
        in_posture = False
        if sample is not None:
            features = (
                precomputed_features
                if precomputed_features is not None
                else extract_pose_features(sample, self.spec, min_score=self.min_joint_score)
            )
            present = features is not None
            if present and features is not None:
                self.missing_joints = []
                self.posture_fails = diagnose_posture(features, self.spec.posture)
                in_posture = not self.posture_fails
            else:
                self.missing_joints = missing_required_joints(
                    sample, spec=self.spec, min_score=self.min_joint_score
                )
                self.posture_fails = []
            self.posture_ok = in_posture

        # Mode 1: Generic racked barbell tracking.
        if (
            self._racked_bar is not None
            and (bar_evidence is not None or self._racked_bar.is_open())
            and not (self.armed and not self._racked_bar.is_open())
        ):
            handled, out = self._update_racked_bar(
                t, sample, bar_evidence or {}, features, in_posture
            )
            if handled:
                return out

        # Mode 2: Free barbell tracking (any barbell lift with bar_roi + bar_mode='free').
        bar_signal_y: float | None = None
        if self._free_bar is not None and bar_evidence is not None:
            bar_signal_y = self._free_bar.update(t, bar_evidence)
            self.bar_y = bar_signal_y

        # On skipped-pose frames: advance free-bar signal ONLY when active and NOT departing.
        if sample is None:
            if (
                bar_signal_y is not None
                and self._win.baseline is not None
                and self._win.signal_source == "bar_free"
                and self._exit.since_s is None
            ):
                self._advance_signal(t, bar_signal_y, wrist_y=None)
            return None

        self.tracking_mode = (
            "bar_free"
            if (
                self._win.signal_source == "bar_free"
                or (self._win.baseline is None and bar_signal_y is not None)
            )
            else "pose"
        )
        return self._update_pose(
            t, sample, features, present, in_posture, bar_signal_y=bar_signal_y
        )

    def _vote_posture(self, t: float, ok: bool) -> None:
        bucket = math.floor(t / 0.5)
        oldest = bucket - 6
        self._posture_votes = [b for b in self._posture_votes if b[0] > oldest]
        if not self._posture_votes or self._posture_votes[-1][0] != bucket:
            self._posture_votes.append((bucket, 1 if ok else 0, 0 if ok else 1))
        else:
            idx, good, bad = self._posture_votes[-1]
            self._posture_votes[-1] = (idx, good + (1 if ok else 0), bad + (0 if ok else 1))

    def _mostly_in_posture(self, t: float) -> bool:
        bucket = math.floor(t / 0.5)
        recent = [b for b in self._posture_votes if b[0] > bucket - 6]
        if not recent:
            # Require at least one detected posture vote before arming when pose samples arrived;
            # keep True if pose has never been supplied (pure bar-only synthetic tests).
            return self._pose_cursor_s is None or self.armed
        return sum(b[2] for b in recent) <= sum(b[1] for b in recent)

    def _clear_racked_outer(self) -> None:
        self.armed = False
        self.provisional_reps = None
        self.state = "waiting"
        self.reason = "awaiting_bar_unrack"
        self._exit.reset()
        self._posture_votes.clear()
        self._racked_xs.clear()

    def _update_racked_bar(
        self,
        t: float,
        sample: PoseSample | None,
        bar_evidence: dict[str, Any],
        features: dict[str, float] | None,
        in_posture: bool,
    ) -> tuple[bool, CompletedWindow | None]:
        bar = self._racked_bar
        assert bar is not None
        if bar.is_open() and sample is not None:
            if features is not None:
                self._vote_posture(t, in_posture)
            elif not sample.detected:
                self._vote_posture(t, False)
        event = bar.update(t, bar_evidence, can_arm=self._mostly_in_posture(t))
        self.bar_y = bar.last_y
        kind = (event or {}).get("event")

        if (
            kind not in {"racked", "discarded"}
            and not bar.is_open()
            and (bar.rest is None or not bar.is_seen(t))
        ):
            return False, None

        self.tracking_mode = "bar_racked"
        if not bar.is_open() and self._win.baseline is not None:
            self._clear_pose_motion()

        if kind in {"racked", "discarded"}:
            xs = list(self._racked_xs)
            self._clear_racked_outer()
            if kind == "racked" and event is not None:
                return True, self._finalize_window(
                    start_s=float(event["start_s"]),
                    end_s=float(event["end_s"]),
                    confirmed_at_s=t,
                    reps=int(event["reps"]),
                    reason="bar_racked",
                    count_method="bar_racked",
                    window_xs=xs,
                    rep_times_s=tuple(event.get("rep_times_s") or ()),
                )
            return True, None

        if not bar.is_open():
            self.state = "waiting"
            self.reason = "awaiting_bar_unrack"
            self.provisional_reps = None
            return True, None

        if features is not None and len(self._racked_xs) < _MAX_WINDOW_HISTORY:
            self._racked_xs.append(features["x"])
        if bar.armed_s is not None:
            self.armed = True

        # Departure fallback on real pose frames.
        if self.armed and sample is not None:
            empty = not sample.detected
            exited = empty or (features is not None and not in_posture)
            if exited:
                done, end_s, reason = self._exit.step(
                    t,
                    empty=empty,
                    exit_dwell_s=self.spec.detector.exit_dwell_s,
                    empty_dwell_s=self.spec.detector.empty_dwell_s,
                )
                if done:
                    reps = bar.reps
                    rep_times = tuple(bar.rep_times_s)
                    start_s = bar.start_s if bar.start_s is not None else t
                    xs = list(self._racked_xs)
                    bar.close_window()
                    self._clear_racked_outer()
                    if reps > 0:
                        return True, self._finalize_window(
                            start_s=start_s,
                            end_s=end_s,
                            confirmed_at_s=t,
                            reps=reps,
                            reason=reason,
                            count_method="bar_racked",
                            window_xs=xs,
                            rep_times_s=rep_times,
                        )
                    return True, None
                self.state = "paused"
                self.reason = "confirming_departure"
                self.provisional_reps = bar.reps
                return True, None
            self._exit.reset()

        holding = (
            bar.last_motion_s is not None
            and (t - bar.last_motion_s) > self.spec.detector.pause_label_s
        )
        self.state = "paused" if holding else "moving"
        self.reason = "holding_exercise_position" if holding else "exercise_movement"
        self.provisional_reps = bar.reps if self.armed else None
        return True, None

    def _update_pose(
        self,
        t: float,
        sample: PoseSample,
        features: dict[str, float] | None,
        present: bool,
        in_posture: bool,
        *,
        bar_signal_y: float | None = None,
    ) -> CompletedWindow | None:
        p = self.spec.detector
        posture = self.spec.posture
        w = self._win

        if self.armed:
            seen, seen_ok = features, in_posture
            if not present and self.spec.partial_departure:
                seen, seen_ok = partial_departure_features(
                    sample, self.spec, min_score=self.min_joint_score
                )
            moved_away = seen is not None and self._moved_away(seen)
            empty = not sample.detected
            occluded = (not empty) and (seen is None)
            # Treat sustained partial occlusion (e.g. standing up off a floor laptop after push-ups)
            # as departure using empty_dwell_s (3.0s, safely longer than 1.5s cropped-squat dips).
            exited = empty or occluded or (seen is not None and (not seen_ok or moved_away))
            if exited:
                done, end_s, reason = self._exit.step(
                    t,
                    empty=empty or occluded,
                    exit_dwell_s=p.exit_dwell_s,
                    empty_dwell_s=p.empty_dwell_s,
                )
                self.state = "uncertain" if occluded else "paused"
                self.reason = "pose_occluded" if occluded else "confirming_departure"
                if done:
                    win = self._close_pose_window(t, end_s=end_s, reason=reason)
                    self._clear_pose_motion()
                    return win
                return None
            self._exit.reset()
        elif not in_posture:
            if (
                posture.collapsed_span_fraction > 0.0
                and present
                and features is not None
                and w.baseline is not None
                and features["span"] < posture.collapsed_span_fraction * w.baseline["span"]
            ):
                if w.collapsed_since_s is None:
                    w.collapsed_since_s = t
                if (t - w.collapsed_since_s) < posture.collapsed_skip_max_s:
                    return None
            if (
                posture.knee_dip_max_s > 0.0
                and present
                and features is not None
                and w.baseline is not None
                and check_posture({k: v for k, v in features.items() if k != "knee_angle"}, posture)
            ):
                if w.knee_dip_since_s is None:
                    w.knee_dip_since_s = t
                if (t - w.knee_dip_since_s) < posture.knee_dip_max_s:
                    return None
            if self.spec.pose_dip_max_s > 0.0 and not present and w.baseline is not None:
                if w.pose_dip_since_s is None:
                    w.pose_dip_since_s = t
                if (t - w.pose_dip_since_s) < self.spec.pose_dip_max_s:
                    return None
            self._clear_pose_motion()
            return None

        w.collapsed_since_s = None
        w.knee_dip_since_s = None
        w.pose_dip_since_s = None
        if not present or features is None:
            return None

        # Before arming: reset stale idle baseline (even after 1-2 small bounces) or horizontal drift.
        if not self.armed and w.baseline is not None:
            drifted = (
                abs(features["x_iso"] - w.baseline["x_iso"])
                > p.departure_reach_scale * w.baseline["scale"]
            )
            idle_ref = w.last_motion_s if w.last_motion_s is not None else w.start_s
            idle_too_long = idle_ref is not None and (t - idle_ref) > p.pre_arm_idle_reset_s
            source_changed = False
            if w.signal_source == "bar_free" and bar_signal_y is None:
                if w.bar_dropout_since_s is None:
                    w.bar_dropout_since_s = t
                if (t - w.bar_dropout_since_s) >= max(self.spec.pose_dip_max_s, 1.0):
                    source_changed = True
            else:
                w.bar_dropout_since_s = None
                if w.signal_source == "pose" and bar_signal_y is not None and w.turns == 0:
                    source_changed = True
            if drifted or idle_too_long or source_changed:
                self._clear_pose_motion()
                w = self._win

        # Lock signal source at window open so bar dropouts mid-set never mix bar Y with pose.
        if w.baseline is None:
            w.signal_source = "bar_free" if bar_signal_y is not None else "pose"
            init_signal = bar_signal_y if w.signal_source == "bar_free" else features["signal"]
            assert init_signal is not None
            w.baseline = dict(features)
            w.baseline["signal"] = init_signal
            w.start_s = t
            w.extreme = init_signal
            w.extreme_time_s = t
            w.extreme_wrist_y = features.get("wrist_y")
            w.y_min = features["y"]
            w.y_max = features["y"]
            w.signal_min = init_signal
            w.signal_max = init_signal
            w.last_motion_s = t
            w.departure_scale = features["scale"]

        if (
            self.spec.window_counter
            and w.signal_source == "pose"
            and len(w.samples) < _MAX_WINDOW_HISTORY
        ):
            w.samples.append(sample)
        if len(w.xs) < _MAX_WINDOW_HISTORY:
            w.xs.append(features["x"])

        w.departure_scale = max(w.departure_scale, features["scale"])
        if not self.armed:
            w.y_min = min(w.y_min, features["y"])
            w.y_max = max(w.y_max, features["y"])

        if w.signal_source == "bar_free":
            if bar_signal_y is not None:
                self._advance_signal(t, bar_signal_y, wrist_y=features.get("wrist_y"))
        else:
            self._advance_signal(t, features["signal"], wrist_y=features.get("wrist_y"))
        return None

    def _advance_signal(self, t: float, signal_value: float, *, wrist_y: float | None) -> None:
        w = self._win
        assert w.baseline is not None
        p = self.spec.detector
        scale = w.baseline["scale"]
        threshold = p.turn_threshold_scale * scale
        delta = signal_value - w.extreme
        if (
            abs(signal_value - w.baseline["signal"]) > p.motion_start_scale * scale
            and w.motion_seen_s is None
        ):
            w.motion_seen_s = t
        w.signal_min = min(w.signal_min, signal_value)
        w.signal_max = max(w.signal_max, signal_value)

        start_ref = w.start_s if w.start_s is not None else t
        if w.direction == 0 and abs(delta) >= threshold:
            w.direction = 1 if delta > 0.0 else -1
            w.extreme = signal_value
            w.extreme_time_s = t
            w.extreme_wrist_y = wrist_y
            w.last_motion_s = t
            w.motion_started_s = w.motion_seen_s if w.motion_seen_s is not None else t
            w.pre_motion_dwell_s = w.motion_started_s - start_ref
        elif w.direction != 0 and delta * w.direction >= 0.0:
            if abs(delta) > p.motion_keepalive_scale * scale:
                w.last_motion_s = t
            w.extreme = signal_value
            w.extreme_time_s = t
            w.extreme_wrist_y = wrist_y
        elif w.direction != 0 and abs(delta) >= threshold:
            turn: dict[str, Any] = {
                "direction": w.direction,
                "extreme": w.extreme,
                "time_s": w.extreme_time_s,
            }
            if self.spec.count_at_lockout and w.extreme_wrist_y is not None:
                turn["wrist_y"] = w.extreme_wrist_y
            w.turn_extremes.append(turn)
            w.direction = -w.direction
            w.extreme = signal_value
            w.extreme_time_s = t
            w.extreme_wrist_y = wrist_y
            w.turns += 1
            w.last_motion_s = t
            if not self.armed:
                w.arming_turn_times.append(t)
                del w.arming_turn_times[: -max(1, p.arming_turn_count)]

        arm_count = max(1, p.arming_turn_count)
        if (
            w.turns >= arm_count
            and (t - start_ref) >= p.min_arming_elapsed_s
            and len(w.arming_turn_times) >= arm_count
            and (
                arm_count == 1
                or (w.arming_turn_times[-1] - w.arming_turn_times[0]) >= p.min_arming_span_s
            )
        ):
            self.armed = True
        if (
            w.pre_motion_dwell_s >= p.single_cycle_dwell_s
            and w.turns >= 1
            and w.motion_started_s is not None
            and (t - w.motion_started_s) >= 1.0
            and (w.signal_max - w.signal_min) >= p.single_cycle_min_span_scale * scale
            and abs(signal_value - w.baseline["signal"]) <= p.single_cycle_return_scale * scale
        ):
            self.armed = True

        est = len(self._rep_times())
        if self.armed:
            w.live_high_water = max(w.live_high_water, est)
            self.provisional_reps = w.live_high_water
        elif w.live_high_water >= 1 or (
            est >= 1
            and w.motion_started_s is not None
            and (t - w.motion_started_s) >= p.min_seconds_per_rep
            and (w.signal_max - w.signal_min) >= p.single_cycle_min_span_scale * scale
        ):
            w.live_high_water = max(w.live_high_water, est)
            self.provisional_reps = w.live_high_water
        else:
            self.provisional_reps = None

        holding = w.last_motion_s is not None and (t - w.last_motion_s) > p.pause_label_s
        self.state = "paused" if holding else "moving"
        self.reason = "holding_exercise_position" if holding else "exercise_movement"

    def _moved_away(self, seen: dict[str, float]) -> bool:
        w = self._win
        if w.baseline is None:
            return False
        reach = self.spec.detector.departure_reach_scale * w.departure_scale
        return (
            abs(seen["x_iso"] - w.baseline["x_iso"]) > reach
            or seen["y"] < w.y_min - reach
            or seen["y"] > w.y_max + reach
        )

    def _rep_times(self) -> list[float]:
        w = self._win
        working = self.spec.working_direction
        turns = w.turn_extremes
        if not turns:
            return []
        extremes = [t["extreme"] for t in turns]
        w_idx = [i for i, t in enumerate(turns) if t["direction"] == working]
        if not w_idx:
            return []
        low, high = (
            (w.signal_min, w.signal_max) if len(w_idx) <= 1 else (min(extremes), max(extremes))
        )
        midpoint = 0.5 * (low + high)
        following = extremes[1:] + [w.extreme]
        started_on_working_side = (
            w.baseline is not None and (w.baseline["signal"] - midpoint) * working > 0.0
        )
        rep_times: list[float] = []
        for i, (turn, nxt) in enumerate(zip(turns, following, strict=True)):
            if i == 0 and started_on_working_side:
                continue
            if (
                turn["direction"] == working
                and (turn["extreme"] - midpoint) * working > 0.0
                and (nxt - midpoint) * working < 0.0
            ):
                rep_times.append(round(float(turn["time_s"]), 3))
        if self.spec.count_at_lockout and working == -1:
            lock_t = self._lockout_credit_time(turns, low, midpoint)
            if lock_t is not None:
                rep_times.append(round(lock_t, 3))
        return rep_times

    def _lockout_credit_time(
        self, turns: list[dict[str, Any]], low: float, midpoint: float
    ) -> float | None:
        w = self._win
        if w.baseline is None:
            return None
        base_sy = w.baseline.get("shoulder_y")
        base_scale = w.baseline.get("scale", 0.0)
        if base_sy is None or base_scale <= 0.0:
            return None
        lock_thresh = midpoint + self.spec.lockout_fraction * (low - midpoint)

        def elevated(wy: float | None) -> bool:
            return wy is not None and (wy - base_sy) / base_scale <= -self.spec.lockout_wrist_rise

        if w.direction == 1 and (w.extreme - midpoint) > 0.0:
            return None
        if w.direction == -1 and w.extreme <= lock_thresh and elevated(w.extreme_wrist_y):
            return float(w.extreme_time_s)
        for turn in reversed(turns):
            if turn["direction"] == 1 and (turn["extreme"] - midpoint) > 0.0:
                break
            if (
                turn["direction"] == -1
                and turn["extreme"] <= lock_thresh
                and elevated(turn.get("wrist_y"))
            ):
                return float(turn["time_s"])
        return None

    def _close_pose_window(
        self, confirmed_at_s: float, *, end_s: float, reason: str
    ) -> CompletedWindow:
        w = self._win
        start_s = w.start_s if w.start_s is not None else end_s
        rep_times = self._rep_times()
        reps = len(rep_times)
        method = w.signal_source or "pose"
        notes = ""

        if self.spec.window_counter and method == "pose":
            try:
                counter_fn = resolve_window_counter(self.spec.window_counter)
                res = invoke_window_counter(
                    counter_fn,
                    w.samples,
                    start_s,
                    end_s,
                    min_joint_score=self.min_joint_score,
                )
                reps = int(res.reps)
                method = str(res.method)
                notes = str(res.notes)
                if res.rep_times_s:
                    rep_times = list(res.rep_times_s)
                elif reps == 0:
                    rep_times = []
                self.last_counter_error = None
            except Exception as exc:  # noqa: BLE001
                log.exception(
                    "window_counter %r failed; falling back to scalar count",
                    self.spec.window_counter,
                )
                self.last_counter_error = (
                    f"window_counter {self.spec.window_counter!r} failed: {exc}"
                )
                notes = f"fallback_pose(counter_error={type(exc).__name__})"

        return self._finalize_window(
            start_s=start_s,
            end_s=end_s,
            confirmed_at_s=confirmed_at_s,
            reps=reps,
            reason=reason,
            count_method=method,
            notes=notes,
            window_xs=list(w.xs),
            rep_times_s=tuple(rep_times),
        )

    def _finalize_window(
        self,
        *,
        start_s: float,
        end_s: float,
        confirmed_at_s: float,
        reps: int,
        reason: str,
        count_method: str,
        window_xs: list[float],
        notes: str = "",
        rep_times_s: tuple[float, ...] = (),
    ) -> CompletedWindow:
        med_x: float | None = None
        if window_xs:
            xs = sorted(window_xs)
            med_x = round(xs[len(xs) // 2], 4)

        rejected = physical_duration_reject_reason(
            self.spec, start_s=start_s, end_s=end_s, reps=reps
        )
        if rejected is None and self.spec.lift_zone_x is not None:
            if med_x is not None and len(window_xs) >= 3:
                lo, hi = self.spec.lift_zone_x
                if not (lo <= med_x <= hi):
                    rejected = f"outside_lift_zone_x({med_x:.3f} not in [{lo:.3f},{hi:.3f}])"
            elif count_method != "bar_racked":
                # In bar_racked mode, bar_roi already pins the rack location even when plates hide pose.
                rejected = f"insufficient_zone_samples({len(window_xs)}<3)"

        return CompletedWindow(
            exercise_id=self.spec.id,
            start_s=round(start_s, 3),
            end_s=round(end_s, 3),
            confirmed_at_s=round(confirmed_at_s, 3),
            reps=int(reps),
            reason=reason,
            count_method=count_method,
            median_x=med_x,
            rejected_reason=rejected,
            notes=notes,
            rep_times_s=tuple(round(float(rt), 3) for rt in rep_times_s),
        )

    def flush(self, end_s: float) -> CompletedWindow | None:
        """Close an armed window at end-of-clip during offline calibration replay."""
        if not self.armed:
            return None
        bar = self._racked_bar
        if bar is not None and bar.is_open():
            start_s = bar.start_s if bar.start_s is not None else end_s
            reps = bar.reps
            rep_times = tuple(bar.rep_times_s)
            xs = list(self._racked_xs)
            bar.close_window()
            self._clear_racked_outer()
            if reps <= 0:
                return None
            return self._finalize_window(
                start_s=start_s,
                end_s=end_s,
                confirmed_at_s=end_s,
                reps=reps,
                reason="clip_ended",
                count_method="bar_racked",
                window_xs=xs,
                rep_times_s=rep_times,
            )
        win = self._close_pose_window(end_s, end_s=end_s, reason="clip_ended")
        self._clear_pose_motion()
        return win

    def _clear_pose_motion(self) -> None:
        self._win = _PoseWindowState()
        self._exit.reset()
        self.armed = False
        self.provisional_reps = None
        self.state = "waiting"
        self.reason = "awaiting_movement"
