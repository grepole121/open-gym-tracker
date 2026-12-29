"""Tests for the generic, exercise-agnostic horizontal barbell ridge tracker."""

from __future__ import annotations

import math

import numpy as np

from gym_tracker.bar_tracker import (
    FreeBarTracker,
    RackedBarTracker,
    extract_bar_chains,
    measure_bar_ridges,
)
from gym_tracker.models import validate_bar_roi


def _bar_frame(
    y_norm: float, *, h: int = 360, w: int = 640, bg: int = 28, bar: int = 225
) -> np.ndarray:
    img = np.full((h, w, 3), bg, dtype=np.uint8)
    yc = round(y_norm * h)
    x0, x1 = int(0.15 * w), int(0.85 * w)
    img[max(0, yc - 1) : min(h, yc + 2), x0:x1] = bar
    return img


def test_measure_bar_ridges_bright_dark_and_auto_polarity() -> None:
    roi = (0.10, 0.15, 0.90, 0.85)
    ev_b = measure_bar_ridges(_bar_frame(0.42, bg=25, bar=230), roi=roi, polarity="auto")
    assert ev_b is not None and abs(extract_bar_chains(ev_b)[0].y_median - 0.42) < 0.01

    dark_img = _bar_frame(0.55, bg=220, bar=25)
    ch_auto = extract_bar_chains(measure_bar_ridges(dark_img, roi=roi, polarity="auto"))
    ch_dark = extract_bar_chains(measure_bar_ridges(dark_img, roi=roi, polarity="dark"))
    ch_bright = extract_bar_chains(measure_bar_ridges(dark_img, roi=roi, polarity="bright"))
    assert ch_auto and abs(ch_auto[0].y_median - 0.55) < 0.005
    assert ch_dark and abs(ch_dark[0].y_median - 0.55) < 0.005
    assert ch_dark[0].strength > 1.5 * ch_bright[0].strength


def test_racked_bar_tracker_downward_and_upward_with_floor_reset() -> None:
    roi = (0.10, 0.15, 0.90, 0.85)

    # Downward (+1): bench / squat — emits rep_times_s cleanly on re-rack
    tr = RackedBarTracker(
        working_direction=1, min_rep_travel=0.06, min_rep_dwell_s=0.20, racked_s=1.0
    )
    t, dt, evs = 0.0, 1.0 / 15.0, []
    for _ in range(30):
        tr.update(t, measure_bar_ridges(_bar_frame(0.35), roi=roi), can_arm=True)
        t += dt
    for _ in range(5):
        tr.update(t, measure_bar_ridges(_bar_frame(0.37), roi=roi), can_arm=True)
        t += dt
    for _ in range(5):
        for k in range(24):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 24.0))
            tr.update(t, measure_bar_ridges(_bar_frame(0.37 + 0.16 * phase), roi=roi), can_arm=True)
            t += dt
    for _ in range(24):
        out = tr.update(t, measure_bar_ridges(_bar_frame(0.35), roi=roi), can_arm=True)
        if out:
            evs.append(out)
        t += dt
    racked_evs = [e for e in evs if e["event"] == "racked"]
    assert [e["reps"] for e in racked_evs] == [5]
    assert len(racked_evs[0]["rep_times_s"]) == 5

    # Upward (-1) with 1.2s dead-stop floor pauses (requires racked_s=2.5 so reps aren't split)
    tr_dl = RackedBarTracker(
        working_direction=-1, min_rep_travel=0.06, min_rep_dwell_s=0.20, racked_s=2.5
    )
    t, evs_dl = 0.0, []
    for _ in range(30):
        tr_dl.update(t, measure_bar_ridges(_bar_frame(0.72), roi=roi), can_arm=True)
        t += dt
    for rep in range(3):
        for k in range(24):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 24.0))
            out = tr_dl.update(
                t, measure_bar_ridges(_bar_frame(0.72 - 0.22 * phase), roi=roi), can_arm=True
            )
            if out:
                evs_dl.append(out)
            t += dt
        if rep < 2:
            for _ in range(18):
                out = tr_dl.update(t, measure_bar_ridges(_bar_frame(0.72), roi=roi), can_arm=True)
                if out:
                    evs_dl.append(out)
                t += dt
    for _ in range(45):
        out = tr_dl.update(t, measure_bar_ridges(_bar_frame(0.72), roi=roi), can_arm=True)
        if out:
            evs_dl.append(out)
        t += dt
    assert [e["reps"] for e in evs_dl if e["event"] == "racked"] == [3]


def test_free_bar_dropout_prediction_does_not_compound() -> None:
    roi = (0.10, 0.10, 0.90, 0.90)
    tr = FreeBarTracker(acquire_frames=1, max_predict_s=0.067, max_dropout_s=0.40)
    tr.update(0.0, measure_bar_ridges(_bar_frame(0.40), roi=roi))
    tr.vel_y = 1.0
    preds = [tr.update(0.033 * i, None) for i in range(1, 5)]
    assert all(p is not None and p <= 0.468 for p in preds)


def test_bar_roi_bounds_low_fps_rep_and_rest_strip_stability() -> None:
    """10%-wide ROI works, float boundary tolerance works, low-FPS rep counts, and rest stays bounded."""
    assert validate_bar_roi([0.0, 0.0, 0.10, 0.05]) == (0.0, 0.0, 0.1, 0.05)

    img = _bar_frame(0.45, w=640, h=360)
    assert measure_bar_ridges(img, roi=(0.20, 0.20, 0.30, 0.70)) is not None
    assert measure_bar_ridges(img, roi=(0.20, 0.70, 0.30, 0.20)) is None

    # Low-FPS (~5 Hz) fast rep whose dwell >= 0.20s completes right as the bar returns
    roi = (0.10, 0.10, 0.90, 0.90)
    tr = RackedBarTracker(
        working_direction=1, min_rep_travel=0.06, min_rep_dwell_s=0.20, racked_s=0.6
    )
    t = 0.0
    for _ in range(10):
        tr.update(t, measure_bar_ridges(_bar_frame(0.35), roi=roi), can_arm=True)
        t += 0.2
    for _ in range(2):
        tr.update(t, measure_bar_ridges(_bar_frame(0.37), roi=roi), can_arm=True)
        t += 0.2
    tr.update(t, measure_bar_ridges(_bar_frame(0.55), roi=roi), can_arm=True)
    t += 0.20
    ev = tr.update(t, measure_bar_ridges(_bar_frame(0.37), roi=roi), can_arm=True)
    assert ev is not None and ev["event"] == "rep" and ev["reps"] == 1

    # Stationary rest model updates via EMA instead of unboundedly growing strip list
    tr2 = RackedBarTracker(working_direction=1)
    for i in range(60):
        tr2.update(i * 0.1, measure_bar_ridges(_bar_frame(0.35), roi=roi))
    assert tr2.rest is not None and len(tr2.rest) <= 48
