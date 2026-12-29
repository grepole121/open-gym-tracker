"""Regression tests for BoundaryTracker, aspect geometry, bodyweight/barbell lifts, and calibration."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from gym_tracker.bar_tracker import measure_bar_ridges
from gym_tracker.calibrate import (
    ensure_trace,
    extract_clip,
    load_trace,
    parse_expected_reps,
    render_annotated_clip,
    replay_trace,
    trace_validity,
    verify_calibration_dir,
)
from gym_tracker.config import load_exercises, parse_exercise_spec
from gym_tracker.detector import BoundaryTracker
from gym_tracker.features import elbow_angles
from gym_tracker.models import PoseSample
from gym_tracker.video import (
    iter_clip_mjpeg_frames,
    render_clip_frame_jpeg,
    transcode_browser_mp4,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXERCISES_YAML = REPO_ROOT / "config" / "exercises.yaml"


def _make_pose(
    t: float,
    *,
    cx: float = 0.50,
    sh_y: float = 0.30,
    sh_w: float = 0.16,
    hip_y: float = 0.56,
    hip_w: float = 0.12,
    wr_y: float = 0.32,
    wr_dx: float = 0.14,
    el_y: float | None = None,
    el_dx: float | None = None,
    knee_y: float = 0.74,
    ankle_y: float = 0.90,
    frame_index: int = 0,
    aspect_ratio: float = 1.0,
) -> PoseSample:
    ey = el_y if el_y is not None else 0.5 * (sh_y + wr_y) + 0.03
    edx = el_dx if el_dx is not None else wr_dx + 0.02
    kps = (
        (cx, sh_y - 0.10),
        (cx - 0.01, sh_y - 0.11),
        (cx + 0.01, sh_y - 0.11),
        (cx - 0.03, sh_y - 0.10),
        (cx + 0.03, sh_y - 0.10),
        (cx - sh_w / 2, sh_y),
        (cx + sh_w / 2, sh_y),
        (cx - edx, ey),
        (cx + edx, ey),
        (cx - wr_dx, wr_y),
        (cx + wr_dx, wr_y),
        (cx - hip_w / 2, hip_y),
        (cx + hip_w / 2, hip_y),
        (cx - hip_w / 2, knee_y),
        (cx + hip_w / 2, knee_y),
        (cx - hip_w / 2, ankle_y),
        (cx + hip_w / 2, ankle_y),
    )
    return PoseSample(
        time_s=t,
        keypoints=kps,
        scores=tuple(0.95 for _ in range(17)),
        frame_index=frame_index,
        aspect_ratio=aspect_ratio,
    )


def _squat_trace(
    reps: int,
    *,
    cx: float = 0.50,
    fps: float = 10.0,
    wr_offset: float = 0.0,
    drop_amp: float = 0.18,
):
    dt = 1.0 / fps
    t, idx, out = 0.0, 0, []
    for _ in range(int(1.2 * fps)):
        out.append(
            (
                t,
                _make_pose(t, cx=cx, sh_y=0.28, hip_y=0.54, wr_y=0.28 + wr_offset, frame_index=idx),
                None,
            )
        )
        t += dt
        idx += 1
    for _ in range(reps):
        for k in range(int(2.0 * fps)):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / (2.0 * fps)))
            drop = drop_amp * phase
            out.append(
                (
                    t,
                    _make_pose(
                        t,
                        cx=cx,
                        sh_y=0.28 + drop,
                        hip_y=0.54 + drop,
                        wr_y=0.28 + drop + wr_offset,
                        frame_index=idx,
                    ),
                    None,
                )
            )
            t += dt
            idx += 1
    for _ in range(int(3.5 * fps)):
        out.append((t, PoseSample.empty(time_s=t, frame_index=idx), None))
        t += dt
        idx += 1
    return out


def test_aspect_ratio_preserves_90_degree_joint_angle_at_16_9() -> None:
    aspect = 1280.0 / 720.0
    kps = [(0.5, 0.5)] * 17
    kps[5] = (0.4, 0.30)
    kps[7] = (0.4, 0.50)
    kps[9] = (0.4 + 0.20 / aspect, 0.50)
    s = PoseSample(
        time_s=0.0, keypoints=tuple(kps), scores=tuple(0.95 for _ in range(17)), aspect_ratio=aspect
    )
    la, _ = elbow_angles(s)
    assert la is not None and abs(la - 90.0) < 0.1


def test_bodyweight_squat_and_push_up_including_side_view_and_negatives() -> None:
    """Bodyweight squat (chest/sides/cropped hips) and push-up (side/3-4/2 sets, rejects squats)."""
    specs = load_exercises(EXERCISES_YAML)
    assert "bodyweight_squat" in specs and "push_up" in specs and len(specs) == 11

    # 1. Bodyweight squat with hands at chest (wrist_rel ~0.65) and hands at sides
    rep_chest = replay_trace(
        _squat_trace(4, wr_offset=0.17), specs["bodyweight_squat"], expected_reps=[4]
    )
    assert rep_chest["exact_match"] is True
    assert len(rep_chest["accepted_sets"][0]["rep_times_s"]) == 4

    rep_sides = replay_trace(
        _squat_trace(4, wr_offset=0.28), specs["bodyweight_squat"], expected_reps=[4]
    )
    assert rep_sides["exact_match"] is True

    # 2. Pure side-on push-up (only left side visible, right shoulder/hip occluded) + 2 sets
    dt, t, pu_trace = 0.1, 0.0, []

    def _side_pushup(ts: float, sh_y: float) -> PoseSample:
        # Horizontal body: left shoulder at x=0.35, left hip at x=0.60, wrist on floor y=0.72
        kps = [(0.5, 0.5)] * 17
        kps[5] = (0.35, sh_y)
        kps[6] = (0.35, sh_y)
        kps[7] = (0.37, 0.5 * (sh_y + 0.72))
        kps[8] = (0.37, 0.5 * (sh_y + 0.72))
        kps[9] = (0.35, 0.72)
        kps[10] = (0.35, 0.72)
        kps[11] = (0.60, sh_y + 0.06)
        kps[12] = (0.60, sh_y + 0.06)
        kps[13] = (0.76, 0.66)
        kps[14] = (0.76, 0.66)
        kps[15] = (0.88, 0.72)
        kps[16] = (0.88, 0.72)
        # Right side occluded to exercise per-side matched shoulder+hip fallback
        scores = [0.95] * 17
        scores[6] = scores[8] = scores[10] = scores[12] = 0.05
        return PoseSample(time_s=ts, keypoints=tuple(kps), scores=tuple(scores), aspect_ratio=1.77)

    for s_idx, n_reps in enumerate((4, 3)):
        for _ in range(10):
            pu_trace.append((t, _side_pushup(t, 0.44), None))
            t += dt
        for _ in range(n_reps):
            for k in range(20):
                phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 20.0))
                pu_trace.append((t, _side_pushup(t, 0.44 + 0.22 * phase), None))
                t += dt
        # Stand upright between sets (trunk > 0.80 exits push-up posture cleanly)
        for _ in range(30 if s_idx == 0 else 35):
            pu_trace.append((t, _make_pose(t, sh_y=0.25, hip_y=0.52, wr_y=0.50), None))
            t += dt

    rep_pu = replay_trace(pu_trace, specs["push_up"], expected_reps=[4, 3])
    assert rep_pu["exact_match"] is True
    assert len(rep_pu["accepted_sets"][0]["rep_times_s"]) == 4

    # 3. Upright squats must NEVER false-trigger push-up counter
    rep_neg = replay_trace(_squat_trace(5, wr_offset=0.20), specs["push_up"], expected_reps=[])
    assert rep_neg["actual_reps"] == []


def test_overhead_press_start_at_lockout_does_not_overcount() -> None:
    """Starting an OHP clip near top lockout counts exact reps without a phantom extra first rep."""
    specs = load_exercises(EXERCISES_YAML)
    dt, t, trace = 0.1, 0.0, []
    # Already holding bar overhead (wr_y=0.14 above sh_y=0.36) for 1s, then 2 full presses
    for _ in range(10):
        trace.append((t, _make_pose(t, sh_y=0.36, hip_y=0.64, wr_y=0.14), None))
        t += dt
    for _ in range(2):
        for k in range(24):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 24.0))
            wr_y = 0.14 + 0.22 * phase  # lowers to shoulder (0.36) then locks back overhead (0.14)
            trace.append((t, _make_pose(t, sh_y=0.36, hip_y=0.64, wr_y=wr_y), None))
            t += dt
    for _ in range(35):
        trace.append((t, PoseSample.empty(time_s=t), None))
        t += dt
    rep = replay_trace(trace, specs["overhead_press"], expected_reps=[2])
    assert rep["exact_match"] is True


def test_pose_occluded_empty_frames_still_close_set_via_empty_dwell() -> None:
    """With pose_dip_max_s=1.5, leaving the camera completely still closes the set via empty_dwell_s."""
    specs = load_exercises(EXERCISES_YAML)
    tr = BoundaryTracker(specs["bodyweight_squat"])
    dt, t = 0.1, 0.0
    for _ in range(10):
        tr.update(_make_pose(t, sh_y=0.28, hip_y=0.54, wr_y=0.42))
        t += dt
    for _ in range(3):
        for k in range(20):
            drop = 0.20 * 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 20.0))
            tr.update(_make_pose(t, sh_y=0.28 + drop, hip_y=0.54 + drop, wr_y=0.42 + drop))
            t += dt
    assert tr.armed
    closed = None
    for _ in range(45):
        w = tr.update(PoseSample.empty(time_s=t))
        if w:
            closed = w
            break
        t += dt
    assert closed is not None and closed.reps == 3 and closed.reason == "left_camera_view"


def test_stationary_bar_flicker_does_not_create_phantom_reps() -> None:
    specs = load_exercises(EXERCISES_YAML)
    roi = (0.10, 0.10, 0.90, 0.80)
    ohp_free = replace(specs["overhead_press"], bar_roi=roi, bar_mode="free")
    tracker = BoundaryTracker(ohp_free)

    img = np.full((360, 640, 3), 24, dtype=np.uint8)
    img[140:143, 100:540] = 230
    static_ev = measure_bar_ridges(img, roi=roi)

    t, completed = 0.0, []
    for i in range(120):
        ev = static_ev if (i // 6) % 2 == 0 else None
        w = tracker.update(
            _make_pose(t, sh_y=0.35, hip_y=0.60, wr_y=0.35, frame_index=i), bar_evidence=ev
        )
        if w:
            completed.append(w)
        t += 0.1
    assert completed == [] and not tracker.armed


def test_interleaved_30hz_bar_and_10hz_pose_free_mode_counts_cleanly() -> None:
    specs = load_exercises(EXERCISES_YAML)
    roi = (0.10, 0.05, 0.90, 0.65)
    rdl_free = replace(specs["romanian_deadlift"], bar_roi=roi, bar_mode="free")
    tracker = BoundaryTracker(rdl_free)

    def mk_bar(y_norm: float) -> dict:
        img = np.full((360, 640, 3), 24, dtype=np.uint8)
        yc = round(y_norm * 360)
        img[yc - 1 : yc + 2, 100:540] = 230
        return measure_bar_ridges(img, roi=roi)  # type: ignore[return-value]

    t, dt, completed = 0.0, 1.0 / 30.0, []
    for f in range(30):
        smp = _make_pose(t, sh_y=0.28, hip_y=0.54, wr_y=0.58) if f % 3 == 0 else None
        tracker.update(smp, time_s=t, bar_evidence=mk_bar(0.35))
        t += dt
    for _ in range(3):
        for k in range(60):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 60.0))
            smp = (
                _make_pose(t, sh_y=0.28 + 0.15 * phase, hip_y=0.54, wr_y=0.58 + 0.10 * phase)
                if k % 3 == 0
                else None
            )
            tracker.update(smp, time_s=t, bar_evidence=mk_bar(0.35 + 0.22 * phase))
            t += dt
    for f in range(90):
        if f % 3 == 0:
            smp = (
                PoseSample.empty(time_s=t)
                if (f // 3) % 2 == 0
                else _make_pose(t, cx=0.90, sh_y=0.28, hip_y=0.54, wr_y=0.20)
            )
        else:
            smp = None
        w = tracker.update(smp, time_s=t, bar_evidence=None)
        if w:
            completed.append(w)
        t += dt

    assert len(completed) == 1
    assert completed[0].reps == 3
    assert completed[0].count_method == "bar_free"


def test_long_camera_outage_does_not_merge_two_sets() -> None:
    specs = load_exercises(EXERCISES_YAML)
    tracker = BoundaryTracker(specs["barbell_squat"])
    dt, t, wins = 0.1, 0.0, []
    for _ in range(12):
        tracker.update(_make_pose(t, sh_y=0.28, hip_y=0.54, wr_y=0.28))
        t += dt
    for _ in range(2):
        for k in range(20):
            drop = 0.18 * 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 20.0))
            tracker.update(_make_pose(t, sh_y=0.28 + drop, hip_y=0.54 + drop, wr_y=0.28 + drop))
            t += dt
    t += 8.0
    w = tracker.update(_make_pose(t, sh_y=0.28, hip_y=0.54, wr_y=0.28))
    if w:
        wins.append(w)
    assert len(wins) == 1 and wins[0].reason == "camera_outage" and wins[0].reps == 2


def test_squat_curl_wide_torso_row_and_lift_zone() -> None:
    specs = load_exercises(EXERCISES_YAML)
    dt = 0.1

    rep_sq = replay_trace(_squat_trace(5, cx=0.45), specs["barbell_squat"], expected_reps=[5])
    assert rep_sq["exact_match"] is True
    zoned = replace(specs["barbell_squat"], lift_zone_x=(0.35, 0.55))
    assert replay_trace(_squat_trace(5, cx=0.82), zoned, expected_reps=[])["actual_reps"] == []

    # Barbell row (exercises row_cycle counter)
    t, row_trace = 0.0, []
    for _ in range(10):
        row_trace.append(
            (t, _make_pose(t, sh_y=0.44, hip_y=0.52, wr_y=0.68, knee_y=0.72, ankle_y=0.92), None)
        )
        t += dt
    for _ in range(4):
        for k in range(20):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 20.0))
            row_trace.append(
                (
                    t,
                    _make_pose(
                        t,
                        sh_y=0.44,
                        hip_y=0.52,
                        wr_y=0.68 - 0.16 * phase,
                        knee_y=0.72,
                        ankle_y=0.92,
                    ),
                    None,
                )
            )
            t += dt
    for _ in range(35):
        row_trace.append((t, PoseSample.empty(time_s=t), None))
        t += dt
    rep_row = replay_trace(row_trace, specs["barbell_row"], expected_reps=[4])
    assert (
        rep_row["exact_match"] is True
        and rep_row["accepted_sets"][0]["count_method"] == "row_cycle"
    )

    # Barbell curl with taller/narrower torso ratio (torso_width_ratio = 0.30/0.20 = 1.50 > old 1.30 cap)
    t, curl_trace = 0.0, []
    for _ in range(10):
        curl_trace.append(
            (
                t,
                _make_pose(
                    t,
                    sh_y=0.22,
                    sh_w=0.20,
                    hip_y=0.52,
                    el_y=0.38,
                    el_dx=0.10,
                    wr_y=0.52,
                    wr_dx=0.10,
                ),
                None,
            )
        )
        t += dt
    for _ in range(4):
        for k in range(20):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 20.0))
            ang = math.radians(170.0 - 125.0 * phase)
            wr_y = 0.38 - 0.14 * math.cos(ang)
            wr_dx = 0.10 + 0.14 * math.sin(ang) * 0.4
            curl_trace.append(
                (
                    t,
                    _make_pose(
                        t,
                        sh_y=0.22,
                        sh_w=0.20,
                        hip_y=0.52,
                        el_y=0.38,
                        el_dx=0.10,
                        wr_y=wr_y,
                        wr_dx=wr_dx,
                    ),
                    None,
                )
            )
            t += dt
    for _ in range(35):
        curl_trace.append((t, PoseSample.empty(time_s=t), None))
        t += dt
    rep_curl = replay_trace(curl_trace, specs["barbell_curl"], expected_reps=[4])
    assert (
        rep_curl["exact_match"] is True
        and rep_curl["accepted_sets"][0]["count_method"] == "elbow_curl"
        and len(rep_curl["accepted_sets"][0]["rep_times_s"]) == 4
    )


def test_strict_validation_trace_staleness_and_codec_free_clip_player(
    tmp_path: Path, make_isolated_config: Callable[..., Path]
) -> None:
    with pytest.raises(ValueError):
        parse_exercise_spec("bad", {"signal": "typo_signal"})
    with pytest.raises(ValueError):
        parse_exercise_spec("bad", {"posture": {"min_truk": 0.5}})
    with pytest.raises(ValueError):
        parse_exercise_spec("bad", {"bar_roi": [0.5, 0.5, 0.52, 0.52]})
    with pytest.raises(ValueError):
        parse_expected_reps("-1")
    with pytest.raises(ValueError):
        parse_expected_reps("501")
    assert parse_expected_reps("8, 8") == [8, 8]
    assert parse_expected_reps(None) == []
    with pytest.raises(ValueError):
        parse_expected_reps("")

    assert verify_calibration_dir(tmp_path / "missing", EXERCISES_YAML)["all_ok"] is False
    empty_dir = tmp_path / "empty_cal"
    empty_dir.mkdir()
    assert verify_calibration_dir(empty_dir, EXERCISES_YAML)["all_ok"] is False

    cfg_dir = make_isolated_config(tmp_path, pose_backend="mock")
    mp4 = empty_dir / "barbell_squat" / "clip.mp4"
    mp4.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(25):
        writer.write(np.full((120, 160, 3), (i * 8 % 255, 40, 90), dtype=np.uint8))
    writer.release()

    trace_path = extract_clip(
        mp4, config_dir=cfg_dir, exercise_id="barbell_squat", pose_hz=10.0, force=True
    )
    samples = load_trace(trace_path)
    assert len(samples) == 25

    from gym_tracker.config import load_gym_config

    spec = load_exercises(EXERCISES_YAML)["barbell_squat"]
    gym_cfg = load_gym_config(cfg_dir)
    # Trace staleness checks pose backend + source fingerprint
    assert trace_validity(mp4, trace_path, spec, gym_cfg=gym_cfg) == "valid"
    assert (
        trace_validity(
            mp4, trace_path, spec, gym_cfg={"pose": {"backend": "rtmpose", "preset": "balanced"}}
        )
        == "reextract"
    )

    # Codec-free single-frame JPEG & MJPEG clip playback work on raw mp4v with zero ffmpeg!
    jpg_ov = render_clip_frame_jpeg(mp4, t_s=0.5, spec=spec, trace=samples, overlay=True)
    jpg_raw = render_clip_frame_jpeg(mp4, t_s=0.5, spec=spec, trace=samples, overlay=False)
    assert jpg_ov[:2] == b"\xff\xd8" and jpg_raw[:2] == b"\xff\xd8" and jpg_ov != jpg_raw

    mjpeg_chunks = list(
        iter_clip_mjpeg_frames(mp4, start_s=0.0, speed=2.0, spec=spec, trace=samples, overlay=True)
    )
    assert len(mjpeg_chunks) >= 5 and all(c[:2] == b"\xff\xd8" for c in mjpeg_chunks)

    # ensure_trace reuses cached trace when valid
    tp2 = ensure_trace(mp4, spec, config_dir=cfg_dir)
    assert tp2 == trace_path

    overlay = mp4.with_suffix(".overlay.mp4")
    info = render_annotated_clip(mp4, trace_path, spec, overlay)
    assert overlay.is_file() and info["frames"] == 25


def test_single_wrist_occlusion_and_tight_eof_flush_resilience() -> None:
    specs = load_exercises(EXERCISES_YAML)
    dt, t, trace = 0.1, 0.0, []
    for _ in range(8):
        s = _make_pose(t, sh_y=0.28, hip_y=0.54, wr_y=0.28)
        scores = list(s.scores)
        scores[10] = 0.05
        trace.append((t, replace(s, scores=tuple(scores)), None))
        t += dt
    for rep in range(4):
        for k in range(20):
            if rep == 1 and 8 <= k <= 10:
                trace.append((t, PoseSample.empty(time_s=t), None))
            else:
                drop = 0.18 * 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 20.0))
                s = _make_pose(t, sh_y=0.28 + drop, hip_y=0.54 + drop, wr_y=0.28 + drop)
                scores = list(s.scores)
                scores[10] = 0.05
                trace.append((t, replace(s, scores=tuple(scores)), None))
            t += dt
    rep_sq = replay_trace(trace, specs["barbell_squat"], expected_reps=[4])
    assert rep_sq["exact_match"] is True
    assert rep_sq["accepted_sets"][0]["reason"] == "clip_ended"


def test_racked_bar_eof_flush_closes_open_set() -> None:
    specs = load_exercises(EXERCISES_YAML)
    roi = (0.10, 0.15, 0.90, 0.85)
    bench = replace(specs["bench_press"], bar_roi=roi, bar_mode="racked", lift_zone_x=(0.35, 0.65))

    def mk_bar(y_norm: float) -> dict:
        img = np.full((360, 640, 3), 24, dtype=np.uint8)
        yc = round(y_norm * 360)
        img[yc - 1 : yc + 2, 100:540] = 230
        return measure_bar_ridges(img, roi=roi)  # type: ignore[return-value]

    t, dt, trace = 0.0, 1.0 / 15.0, []
    for _ in range(30):
        trace.append((t, _make_pose(t, cx=0.50, sh_y=0.45, hip_y=0.50, wr_y=0.35), mk_bar(0.35)))
        t += dt
    for _ in range(5):
        trace.append((t, _make_pose(t, cx=0.50, sh_y=0.45, hip_y=0.50, wr_y=0.37), mk_bar(0.37)))
        t += dt
    for _ in range(3):
        for k in range(24):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 24.0))
            by = 0.37 + 0.16 * phase
            trace.append((t, _make_pose(t, cx=0.50, sh_y=0.45, hip_y=0.50, wr_y=by), mk_bar(by)))
            t += dt
    rep = replay_trace(trace, bench, expected_reps=[3])
    assert rep["exact_match"] is True
    assert rep["accepted_sets"][0]["reason"] == "clip_ended"
    assert rep["accepted_sets"][0]["count_method"] == "bar_racked"
    assert rep["accepted_sets"][0]["median_x"] is not None


def test_live_provisional_reps_counts_rep_1_smoothly_without_double_tick() -> None:
    specs = load_exercises(EXERCISES_YAML)
    tracker = BoundaryTracker(specs["barbell_squat"])
    dt, t = 0.1, 0.0
    rep_times: dict[int, float] = {}
    for _ in range(2):
        tracker.update(_make_pose(t, sh_y=0.28, hip_y=0.54, wr_y=0.28))
        t += dt
    for _ in range(4):
        for k in range(30):
            drop = 0.18 * 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 30.0))
            tracker.update(_make_pose(t, sh_y=0.28 + drop, hip_y=0.54 + drop, wr_y=0.28 + drop))
            r = tracker.status()["reps"]
            if r is not None and r >= 1 and r not in rep_times:
                rep_times[r] = round(t, 2)
            t += dt
    assert sorted(rep_times) == [1, 2, 3, 4]
    assert (rep_times[2] - rep_times[1]) >= 2.0
    assert (rep_times[3] - rep_times[2]) >= 2.0
    assert (rep_times[4] - rep_times[3]) >= 2.0


def test_racked_missing_bar_evidence_and_free_bar_exit_dwell() -> None:
    specs = load_exercises(EXERCISES_YAML)
    roi = (0.10, 0.15, 0.90, 0.85)

    bench_racked = replace(specs["bench_press"], bar_roi=roi, bar_mode="racked")
    tr = BoundaryTracker(bench_racked)

    def mk_bar(y_norm: float) -> dict:
        img = np.full((360, 640, 3), 24, dtype=np.uint8)
        yc = round(y_norm * 360)
        img[yc - 1 : yc + 2, 100:540] = 230
        return measure_bar_ridges(img, roi=roi)  # type: ignore[return-value]

    t, dt = 0.0, 0.1
    for _ in range(20):
        tr.update(_make_pose(t, sh_y=0.45, hip_y=0.50, wr_y=0.35), bar_evidence=mk_bar(0.35))
        t += dt
    for _ in range(3):
        tr.update(_make_pose(t, sh_y=0.45, hip_y=0.50, wr_y=0.37), bar_evidence=mk_bar(0.37))
        t += dt
    for _ in range(5):
        tr.update(_make_pose(t, sh_y=0.45, hip_y=0.50, wr_y=0.42), bar_evidence=mk_bar(0.55))
        t += dt
    assert tr.armed
    tr.update(_make_pose(t, sh_y=0.45, hip_y=0.50, wr_y=0.37), bar_evidence=None)

    ohp_free = replace(specs["overhead_press"], bar_roi=roi, bar_mode="free")
    tr_free = BoundaryTracker(ohp_free)
    t = 0.0
    for _ in range(3):
        for k in range(20):
            phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 20.0))
            by = 0.42 - 0.20 * phase
            tr_free.update(_make_pose(t, sh_y=0.45, hip_y=0.72, wr_y=by), bar_evidence=mk_bar(by))
            t += 0.1
    assert tr_free.armed
    reps_before_exit = tr_free.status()["reps"]
    tr_free.update(PoseSample.empty(time_s=t), bar_evidence=mk_bar(0.42))
    t += 0.1
    for k in range(15):
        by = 0.42 - 0.22 * (k % 2)
        tr_free.update(None, time_s=t, bar_evidence=mk_bar(by))
        t += 0.05
    assert tr_free.reason == "confirming_departure"
    assert tr_free.status()["reps"] == reps_before_exit

    with pytest.raises((TypeError, ValueError)):
        parse_exercise_spec(
            "bad_bool", {"label": "X", "signal": "shoulder_y", "camera_counted": "false"}
        )
    with pytest.raises((TypeError, ValueError)):
        parse_exercise_spec(
            "bad_turn",
            {"label": "X", "signal": "shoulder_y", "detector": {"arming_turn_count": 2.5}},
        )
    with pytest.raises(ValueError):
        parse_exercise_spec(
            "bad_ctr", {"label": "X", "signal": "shoulder_y", "window_counter": "nope"}
        )


def test_hands_down_and_wrist_occluded_squats_count_cleanly() -> None:
    specs = load_exercises(EXERCISES_YAML)
    squat = specs["barbell_squat"]
    dt = 0.1

    def build_squat_trace(*, wr_offset: float, hide_wrists: bool = False):
        t = 0.0
        trace = []
        for _ in range(10):
            smp = _make_pose(t, sh_y=0.28, hip_y=0.54, wr_y=0.28 + wr_offset)
            if hide_wrists:
                scores = list(smp.scores)
                scores[9] = scores[10] = 0.0
                smp = replace(smp, scores=tuple(scores))
            trace.append((t, smp, None))
            t += dt
        for _ in range(4):
            for k in range(20):
                drop = 0.22 * 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 20.0))
                smp = _make_pose(
                    t, sh_y=0.28 + drop, hip_y=0.54 + drop, wr_y=0.28 + drop + wr_offset
                )
                if hide_wrists:
                    scores = list(smp.scores)
                    scores[9] = scores[10] = 0.0
                    smp = replace(smp, scores=tuple(scores))
                trace.append((t, smp, None))
                t += dt
        for _ in range(36):
            trace.append((t, PoseSample.empty(time_s=t), None))
            t += dt
        return trace

    rep_low = replay_trace(build_squat_trace(wr_offset=0.28), squat, expected_reps=[4])
    assert rep_low["exact_match"] is True
    assert rep_low["posture_gate_failures"] == {}

    rep_occ = replay_trace(
        build_squat_trace(wr_offset=0.0, hide_wrists=True), squat, expected_reps=[4]
    )
    assert rep_occ["exact_match"] is True


def test_transcode_browser_mp4_vp9_fallback_and_missing_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gym_tracker import video as vid

    raw = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (161, 121))
    for i in range(15):
        writer.write(np.full((121, 161, 3), (i * 10 % 255, 60, 120), dtype=np.uint8))
    writer.release()

    monkeypatch.setattr(vid, "find_ffmpeg", lambda: None)
    ok_none, enc_none, warn_none = transcode_browser_mp4(raw, tmp_path / "no_ff.mp4")
    assert ok_none is False and enc_none is None and warn_none and "ffmpeg not found" in warn_none

    monkeypatch.undo()
    real_ff = vid.find_ffmpeg()
    if real_ff:
        enc, _err = vid.probe_browser_encoder(real_ff)
        if enc is not None:
            out = tmp_path / "web_out.mp4"
            ok_web, enc_web, warn_web = transcode_browser_mp4(
                raw, out, vf="setpts=N/(10.0*TB)", output_fps=10.0
            )
            assert ok_web is True
            assert enc_web == enc[0]
            assert warn_web is None
            assert out.is_file() and out.stat().st_size > 0
            cap = cv2.VideoCapture(str(out))
            assert cap.isOpened()
            ok_f, frame = cap.read()
            cap.release()
            assert ok_f and frame.shape[:2] == (120, 160)
