"""Core data structures shared across pose, bar tracking, detection, storage, and API."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

COCO_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

SignalName = Literal["shoulder_y", "wrist_rel_y", "shoulder_minus_wrist_y", "shoulder_minus_hip_y"]
PostureMode = Literal["gates", "lying", "bent_over", "any"]
BarMode = Literal["racked", "free"]
BarPolarity = Literal["auto", "bright", "dark"]
PartialDeparture = Literal["torso"] | None

VALID_SIGNALS = frozenset(
    {"shoulder_y", "wrist_rel_y", "shoulder_minus_wrist_y", "shoulder_minus_hip_y"}
)
VALID_POSTURE_MODES = frozenset({"gates", "lying", "bent_over", "any"})
VALID_BAR_MODES = frozenset({"racked", "free"})
VALID_BAR_POLARITIES = frozenset({"auto", "bright", "dark"})
VALID_PARTIAL_DEPARTURES = frozenset({None, "torso"})

_STRICT = ConfigDict(extra="forbid", strict=True)
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
OptFiniteFloat = Annotated[float | None, Field(default=None, allow_inf_nan=False)]
NonNegFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
PosFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]


def validate_bar_roi(raw: Any) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("bar_roi must be [x0, y0, x1, y1] or null")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw):
        raise ValueError(f"bar_roi coordinates must be numbers, got {raw!r}")
    x0, y0, x1, y1 = (round(float(v), 4) for v in raw)
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in (x0, y0, x1, y1)):
        raise ValueError(f"bar_roi coordinates must be finite and in [0, 1], got {raw!r}")
    if (x1 - x0) < 0.10 - 1e-6 or (y1 - y0) < 0.05 - 1e-6:
        raise ValueError(f"bar_roi must have x1-x0 >= 0.10 and y1-y0 >= 0.05, got {raw!r}")
    return (x0, y0, x1, y1)


def validate_lift_zone_x(raw: Any) -> tuple[float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("lift_zone_x must be [min_x, max_x] or null")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw):
        raise ValueError(f"lift_zone_x coordinates must be numbers, got {raw!r}")
    lo, hi = round(float(raw[0]), 4), round(float(raw[1]), 4)
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo < hi <= 1.0):
        raise ValueError(f"lift_zone_x must satisfy 0 <= min_x < max_x <= 1, got {[lo, hi]}")
    return (lo, hi)


@dataclass(frozen=True, slots=True)
class PoseSample:
    """One normalized COCO-17 pose reading (x, y in [0, 1], y downward, plus frame aspect w/h)."""

    time_s: float
    keypoints: tuple[tuple[float, float], ...]
    scores: tuple[float, ...]
    frame_index: int = 0
    detected: bool = True
    aspect_ratio: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "time_s": round(float(self.time_s), 4),
            "frame_index": int(self.frame_index),
            "detected": bool(self.detected),
            "keypoints": [[round(float(x), 5), round(float(y), 5)] for x, y in self.keypoints],
            "scores": [round(float(s), 4) for s in self.scores],
        }
        if abs(self.aspect_ratio - 1.0) > 1e-4:
            d["aspect_ratio"] = round(float(self.aspect_ratio), 4)
        return d

    @classmethod
    def empty(cls, *, time_s: float, frame_index: int = 0, aspect_ratio: float = 1.0) -> PoseSample:
        return cls(
            time_s=float(time_s),
            keypoints=tuple((0.0, 0.0) for _ in range(17)),
            scores=tuple(0.0 for _ in range(17)),
            frame_index=int(frame_index),
            detected=False,
            aspect_ratio=float(aspect_ratio)
            if math.isfinite(aspect_ratio) and aspect_ratio > 0
            else 1.0,
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PoseSample:
        aspect = float(raw.get("aspect_ratio", 1.0))
        if not math.isfinite(aspect) or aspect <= 0.0:
            aspect = 1.0
        kps = raw.get("keypoints") or []
        scs = raw.get("scores") or []
        if len(kps) != 17 or len(scs) != 17:
            return cls.empty(
                time_s=float(raw.get("time_s", 0.0)),
                frame_index=int(raw.get("frame_index", 0)),
                aspect_ratio=aspect,
            )
        return cls(
            time_s=float(raw["time_s"]),
            keypoints=tuple((float(p[0]), float(p[1])) for p in kps),
            scores=tuple(float(s) for s in scs),
            frame_index=int(raw.get("frame_index", 0)),
            detected=bool(raw.get("detected", True)),
            aspect_ratio=aspect,
        )


@pydantic_dataclass(frozen=True, config=_STRICT)
class PostureSpec:
    """Declarative posture gate parameters (normalized to aspect-corrected body scale)."""

    mode: PostureMode = "gates"
    min_trunk: OptFiniteFloat = None
    max_trunk: OptFiniteFloat = None
    min_wrist_rel: OptFiniteFloat = None
    max_wrist_rel: OptFiniteFloat = None
    max_lower_wrist_rel: OptFiniteFloat = None
    max_wrist_asym: OptFiniteFloat = None
    min_torso_width_ratio: OptFiniteFloat = None
    max_torso_width_ratio: OptFiniteFloat = None
    max_torso_span_ratio: OptFiniteFloat = None
    min_torso_vertical_fraction: OptFiniteFloat = None
    max_torso_vertical_fraction: OptFiniteFloat = None
    min_knee_angle: Annotated[
        float | None, Field(default=None, gt=0.0, lt=180.0, allow_inf_nan=False)
    ] = None
    knee_dip_max_s: NonNegFloat = 0.0
    collapsed_span_fraction: NonNegFloat = 0.0
    collapsed_skip_max_s: NonNegFloat = 0.0

    @model_validator(mode="after")
    def _check_bounds(self) -> PostureSpec:
        for lo_name, hi_name in (
            ("min_trunk", "max_trunk"),
            ("min_wrist_rel", "max_wrist_rel"),
            ("min_torso_width_ratio", "max_torso_width_ratio"),
            ("min_torso_vertical_fraction", "max_torso_vertical_fraction"),
        ):
            lo, hi = getattr(self, lo_name), getattr(self, hi_name)
            if lo is not None and hi is not None and lo >= hi:
                raise ValueError(f"posture.{lo_name} ({lo}) must be < posture.{hi_name} ({hi})")
        return self


@pydantic_dataclass(frozen=True, config=_STRICT)
class DetectorParams:
    """Tunable boundary & rep-counting parameters for an exercise."""

    turn_threshold_scale: PosFloat = 0.18
    arming_turn_count: Annotated[int, Field(ge=1)] = 3
    min_arming_span_s: NonNegFloat = 1.0
    min_arming_elapsed_s: NonNegFloat = 1.5
    single_cycle_dwell_s: NonNegFloat = 0.8
    single_cycle_min_span_scale: PosFloat = 0.35
    single_cycle_return_scale: PosFloat = 0.15
    motion_start_scale: PosFloat = 0.04
    motion_keepalive_scale: PosFloat = 0.015
    exit_dwell_s: PosFloat = 2.0
    empty_dwell_s: PosFloat = 3.0
    pause_label_s: PosFloat = 10.0
    departure_reach_scale: PosFloat = 0.65
    min_set_reps: Annotated[int, Field(ge=1)] = 2
    min_set_duration_s: NonNegFloat = 2.5
    min_seconds_per_rep: NonNegFloat = 0.70
    min_reps_for_duration_floor: Annotated[int, Field(ge=1)] = 3
    max_frame_gap_s: PosFloat = 1.5
    outage_close_gap_s: PosFloat = 6.0
    pre_arm_idle_reset_s: PosFloat = 8.0

    @model_validator(mode="after")
    def _check_gaps(self) -> DetectorParams:
        if self.outage_close_gap_s < self.max_frame_gap_s:
            raise ValueError(
                f"detector.outage_close_gap_s ({self.outage_close_gap_s}) "
                f"must be >= max_frame_gap_s ({self.max_frame_gap_s})"
            )
        return self


@pydantic_dataclass(frozen=True, config=_STRICT)
class ExerciseSpec:
    """Complete, validated definition of one exercise and its detection config."""

    id: str
    label: str
    category: str = "barbell"
    signal: SignalName = "shoulder_y"
    working_direction: Literal[-1, 1] = 1
    posture: PostureSpec = field(default_factory=PostureSpec)
    detector: DetectorParams = field(default_factory=DetectorParams)
    window_counter: str | None = None
    count_at_lockout: bool = False
    lockout_fraction: FiniteFloat = 0.72
    lockout_wrist_rise: FiniteFloat = 0.55
    partial_departure: PartialDeparture = None
    pose_dip_max_s: NonNegFloat = 0.0
    camera_counted: bool = True
    bar_roi: tuple[float, float, float, float] | None = None
    bar_mode: BarMode = "racked"
    bar_polarity: BarPolarity = "auto"
    bar_min_rep_travel: PosFloat = 0.06
    bar_min_rep_dwell_s: NonNegFloat = 0.20
    bar_racked_s: NonNegFloat = 1.0
    lift_zone_x: tuple[float, float] | None = None
    default_rest_s: Annotated[int, Field(ge=0)] = 90

    @field_validator("bar_roi", mode="before")
    @classmethod
    def _v_bar_roi(cls, v: Any) -> tuple[float, float, float, float] | None:
        return validate_bar_roi(v)

    @field_validator("lift_zone_x", mode="before")
    @classmethod
    def _v_lift_zone_x(cls, v: Any) -> tuple[float, float] | None:
        return validate_lift_zone_x(v)

    @model_validator(mode="after")
    def _check_consistency(self) -> ExerciseSpec:
        if self.count_at_lockout and self.working_direction != -1:
            raise ValueError(
                f"{self.id}: count_at_lockout=true is only supported when working_direction == -1"
            )
        if self.window_counter is not None and not self.window_counter.strip():
            raise ValueError(f"{self.id}.window_counter must be a non-empty string or null")
        return self

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.bar_roi is not None:
            d["bar_roi"] = list(self.bar_roi)
        if self.lift_zone_x is not None:
            d["lift_zone_x"] = list(self.lift_zone_x)
        return d


@dataclass(frozen=True, slots=True)
class CompletedWindow:
    """One finished camera-detected set window."""

    exercise_id: str
    start_s: float
    end_s: float
    confirmed_at_s: float
    reps: int
    reason: str
    count_method: str = "pose"
    median_x: float | None = None
    rejected_reason: str | None = None
    notes: str = ""
    rep_times_s: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["rep_times_s"] = [round(float(t), 3) for t in self.rep_times_s]
        return d
