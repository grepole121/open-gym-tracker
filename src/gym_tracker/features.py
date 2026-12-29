"""Aspect-ratio-corrected COCO-17 feature extraction and declarative posture evaluation."""

from __future__ import annotations

import math

from gym_tracker.models import ExerciseSpec, PoseSample, PostureSpec

DEFAULT_MIN_JOINT_SCORE = 0.35


def joint_visible(
    sample: PoseSample, index: int, *, min_score: float = DEFAULT_MIN_JOINT_SCORE
) -> bool:
    if not sample.detected or index >= len(sample.keypoints) or index >= len(sample.scores):
        return False
    sc = sample.scores[index]
    x, y = sample.keypoints[index]
    return (
        math.isfinite(sc)
        and min_score <= sc <= 1.0
        and math.isfinite(x)
        and math.isfinite(y)
        and -0.2 <= x <= 1.2
        and -0.2 <= y <= 1.2
    )


def _scaled_pt(sample: PoseSample, index: int) -> tuple[float, float]:
    """Return point in isotropic pixel-equivalent units (x scaled by frame aspect w/h)."""
    x, y = sample.keypoints[index]
    return (x * sample.aspect_ratio, y)


def joint_angle_deg(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float | None:
    u = (a[0] - b[0], a[1] - b[1])
    v = (c[0] - b[0], c[1] - b[1])
    norm = math.hypot(*u) * math.hypot(*v)
    if not math.isfinite(norm) or norm <= 1e-9:
        return None
    cos_val = max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / norm))
    return math.degrees(math.acos(cos_val))


def min_knee_angle(
    sample: PoseSample, *, min_score: float = DEFAULT_MIN_JOINT_SCORE
) -> float | None:
    angles: list[float] = []
    for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
        if all(joint_visible(sample, i, min_score=min_score) for i in (hip, knee, ankle)):
            ang = joint_angle_deg(
                _scaled_pt(sample, hip), _scaled_pt(sample, knee), _scaled_pt(sample, ankle)
            )
            if ang is not None:
                angles.append(ang)
    return min(angles) if angles else None


def elbow_angles(
    sample: PoseSample, *, min_score: float = 0.25
) -> tuple[float | None, float | None]:
    out: list[float | None] = []
    for sh, el, wr in ((5, 7, 9), (6, 8, 10)):
        if all(joint_visible(sample, i, min_score=min_score) for i in (sh, el, wr)):
            out.append(
                joint_angle_deg(
                    _scaled_pt(sample, sh), _scaled_pt(sample, el), _scaled_pt(sample, wr)
                )
            )
        else:
            out.append(None)
    return out[0], out[1]


def _spec_requires_wrist(spec: ExerciseSpec | None) -> bool:
    """Return True when the exercise's signal, window counter, or posture gates need wrists."""
    if spec is None:
        return True
    if spec.signal in ("wrist_rel_y", "shoulder_minus_wrist_y"):
        return True
    if spec.window_counter in ("elbow_curl", "row_cycle"):
        return True
    p = spec.posture
    return any(
        val is not None
        for val in (p.min_wrist_rel, p.max_wrist_rel, p.max_lower_wrist_rel, p.max_wrist_asym)
    )


def missing_required_joints(
    sample: PoseSample,
    *,
    spec: ExerciseSpec | None = None,
    min_score: float = DEFAULT_MIN_JOINT_SCORE,
) -> list[str]:
    """Return human-readable names of required core/wrist joints missing from ``sample``."""
    if not sample.detected:
        return ["person_not_detected"]
    has_left_side = joint_visible(sample, 5, min_score=min_score) and joint_visible(
        sample, 11, min_score=min_score
    )
    has_right_side = joint_visible(sample, 6, min_score=min_score) and joint_visible(
        sample, 12, min_score=min_score
    )
    missing: list[str] = []
    if not (has_left_side or has_right_side):
        if not (
            joint_visible(sample, 5, min_score=min_score)
            or joint_visible(sample, 6, min_score=min_score)
        ):
            missing.append("shoulders")
        if not (
            joint_visible(sample, 11, min_score=min_score)
            or joint_visible(sample, 12, min_score=min_score)
        ):
            missing.append("hips")
        if not missing:
            missing.append("matched_shoulder_and_hip")
    if _spec_requires_wrist(spec) and not any(
        joint_visible(sample, i, min_score=min_score) for i in (9, 10)
    ):
        missing.append("wrists")
    return missing


def extract_pose_features(
    sample: PoseSample,
    spec: ExerciseSpec,
    *,
    min_score: float = DEFAULT_MIN_JOINT_SCORE,
) -> dict[str, float] | None:
    """Compute aspect-corrected, body-scale-normalized features from one COCO-17 sample.

    Uses full bilateral shoulders + hips when visible, falling back cleanly to a single
    matched side (shoulder + hip) in pure side-on views where the far side is occluded.
    """
    if not sample.detected:
        return None
    left_ok = joint_visible(sample, 5, min_score=min_score) and joint_visible(
        sample, 11, min_score=min_score
    )
    right_ok = joint_visible(sample, 6, min_score=min_score) and joint_visible(
        sample, 12, min_score=min_score
    )
    if not (left_ok or right_ok):
        return None

    seen_wrists = [i for i in (9, 10) if joint_visible(sample, i, min_score=min_score)]
    if not seen_wrists and _spec_requires_wrist(spec):
        return None

    if left_ok and right_ok:
        p5, p6 = _scaled_pt(sample, 5), _scaled_pt(sample, 6)
        p11, p12 = _scaled_pt(sample, 11), _scaled_pt(sample, 12)
        shoulder = (0.5 * (p5[0] + p6[0]), 0.5 * (p5[1] + p6[1]))
        hip = (0.5 * (p11[0] + p12[0]), 0.5 * (p11[1] + p12[1]))
        width = math.dist(p5, p6)
        span = max(width, math.dist(p11, p12))
        raw_x = 0.25 * (
            sample.keypoints[5][0]
            + sample.keypoints[6][0]
            + sample.keypoints[11][0]
            + sample.keypoints[12][0]
        )
    else:
        si, hi = (5, 11) if left_ok else (6, 12)
        shoulder = _scaled_pt(sample, si)
        hip = _scaled_pt(sample, hi)
        width = 0.0
        span = 0.0
        raw_x = 0.5 * (sample.keypoints[si][0] + sample.keypoints[hi][0])

    wrist: tuple[float, float] | None = None
    w9y = w10y = 0.0
    if len(seen_wrists) == 2:
        p9, p10 = _scaled_pt(sample, 9), _scaled_pt(sample, 10)
        wrist = (0.5 * (p9[0] + p10[0]), 0.5 * (p9[1] + p10[1]))
        w9y, w10y = sample.keypoints[9][1], sample.keypoints[10][1]
    elif len(seen_wrists) == 1:
        wi = seen_wrists[0]
        wrist = _scaled_pt(sample, wi)
        w9y = w10y = sample.keypoints[wi][1]

    torso = math.dist(shoulder, hip)
    scale = max(width, torso)
    if scale < 0.035:
        return None

    if spec.signal == "shoulder_y":
        signal = shoulder[1]
    elif spec.signal == "wrist_rel_y":
        assert wrist is not None
        signal = wrist[1] - shoulder[1]
    elif spec.signal == "shoulder_minus_wrist_y":
        assert wrist is not None
        signal = shoulder[1] - wrist[1]
    elif spec.signal == "shoulder_minus_hip_y":
        signal = shoulder[1] - hip[1]
    else:
        raise ValueError(f"Unsupported signal {spec.signal!r}")

    feats: dict[str, float] = {
        "scale": scale,
        "x": raw_x,
        "x_iso": 0.5 * (shoulder[0] + hip[0]),
        "y": 0.5 * (shoulder[1] + hip[1]),
        "trunk": (hip[1] - shoulder[1]) / scale,
        "signal": signal,
        "shoulder_y": shoulder[1],
        "span": span if span > 0.0 else scale,
        "torso_width_ratio": torso / max(width, 0.025),
        "torso_span_ratio": torso / max(span, 0.025),
        "torso_vertical_fraction": abs(hip[1] - shoulder[1]) / max(torso, 0.025),
    }
    if wrist is not None:
        feats["wrist_rel"] = (wrist[1] - shoulder[1]) / scale
        feats["wrist_y"] = wrist[1]
        feats["wrist_asym"] = abs(w9y - w10y) / scale
        feats["lower_wrist_rel"] = (max(w9y, w10y) - shoulder[1]) / scale
    if spec.posture.min_knee_angle is not None:
        ka = min_knee_angle(sample, min_score=min_score)
        if ka is not None:
            feats["knee_angle"] = ka
    return feats


def partial_departure_features(
    sample: PoseSample,
    spec: ExerciseSpec,
    *,
    min_score: float = DEFAULT_MIN_JOINT_SCORE,
) -> tuple[dict[str, float] | None, bool]:
    """Allow departure detection when torso exits posture even if wrists dropped out of frame."""
    if not sample.detected or spec.partial_departure != "torso":
        return None, False
    sh = [i for i in (5, 6) if joint_visible(sample, i, min_score=min_score)]
    hp = [i for i in (11, 12) if joint_visible(sample, i, min_score=min_score)]
    if sh and hp:
        s_pts = [_scaled_pt(sample, i) for i in sh]
        h_pts = [_scaled_pt(sample, i) for i in hp]
        sx = sum(p[0] for p in s_pts) / len(s_pts)
        sy = sum(p[1] for p in s_pts) / len(s_pts)
        hx = sum(p[0] for p in h_pts) / len(h_pts)
        hy = sum(p[1] for p in h_pts) / len(h_pts)
        return {"x_iso": 0.5 * (sx + hx), "y": 0.5 * (sy + hy)}, True
    return None, False


_GATE_CHECKS: tuple[tuple[str, str, str], ...] = (
    ("min_trunk", "trunk", "min"),
    ("max_trunk", "trunk", "max"),
    ("min_wrist_rel", "wrist_rel", "min"),
    ("max_wrist_rel", "wrist_rel", "max"),
    ("max_lower_wrist_rel", "lower_wrist_rel", "max"),
    ("max_wrist_asym", "wrist_asym", "max_strict"),
)
_TORSO_CHECKS: tuple[tuple[str, str, str], ...] = (
    ("min_torso_width_ratio", "torso_width_ratio", "min"),
    ("max_torso_width_ratio", "torso_width_ratio", "max"),
    ("min_torso_vertical_fraction", "torso_vertical_fraction", "min"),
    ("max_torso_vertical_fraction", "torso_vertical_fraction", "max"),
)


def _eval_bounds(
    features: dict[str, float], posture: PostureSpec, checks: tuple[tuple[str, str, str], ...]
) -> list[str]:
    fails: list[str] = []
    for attr, feat_key, op in checks:
        lim = getattr(posture, attr)
        if lim is None:
            continue
        val = features.get(feat_key)
        if (
            val is None
            or (op == "min" and val <= lim)
            or (op == "max" and val >= lim)
            or (op == "max_strict" and val > lim)
        ):
            fails.append(attr)
    return fails


def diagnose_posture(features: dict[str, float], posture: PostureSpec) -> list[str]:
    """Return list of failed posture gate names (empty means posture matches)."""
    mode = posture.mode
    if mode == "any":
        return []

    fails: list[str] = []
    if mode == "lying":
        span_lim = (
            posture.max_torso_span_ratio if posture.max_torso_span_ratio is not None else 1.15
        )
        vert_lim = (
            posture.max_torso_vertical_fraction
            if posture.max_torso_vertical_fraction is not None
            else 0.55
        )
        if not (
            features["torso_span_ratio"] < span_lim
            or features["torso_vertical_fraction"] < vert_lim
        ):
            fails.append("not_lying")
    elif mode == "bent_over":
        tw_lim = (
            posture.max_torso_width_ratio if posture.max_torso_width_ratio is not None else 1.80
        )
        vert_lim = (
            posture.max_torso_vertical_fraction
            if posture.max_torso_vertical_fraction is not None
            else 0.65
        )
        if not (
            features["torso_width_ratio"] < tw_lim or features["torso_vertical_fraction"] < vert_lim
        ):
            fails.append("not_leaning")
    else:
        fails.extend(_eval_bounds(features, posture, _TORSO_CHECKS))

    fails.extend(_eval_bounds(features, posture, _GATE_CHECKS))
    if posture.min_knee_angle is not None:
        ka = features.get("knee_angle")
        if ka is not None and ka < posture.min_knee_angle:
            fails.append("min_knee_angle")
    return fails


def check_posture(features: dict[str, float], posture: PostureSpec) -> bool:
    return not diagnose_posture(features, posture)
