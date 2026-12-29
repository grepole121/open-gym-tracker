"""Agent-friendly offline calibration: extract once, replay in milliseconds, verify against truth."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2

from gym_tracker.bar_tracker import extract_bar_chains, measure_bar_ridges
from gym_tracker.config import load_exercises, load_gym_config, resolve_min_joint_score
from gym_tracker.detector import BoundaryTracker
from gym_tracker.features import (
    DEFAULT_MIN_JOINT_SCORE,
    diagnose_posture,
    extract_pose_features,
    missing_required_joints,
)
from gym_tracker.models import ExerciseSpec, PoseSample
from gym_tracker.pose import create_pose_estimator
from gym_tracker.video import (
    MAX_CALIBRATION_FRAMES,
    _build_hud,
    draw_overlay,
    find_ffmpeg,
    iter_video_frames,
    normalize_video_rotation,
    open_browser_writer,
    probe_browser_encoder,
    transcode_browser_mp4,
    video_fingerprint,
)

__all__ = [
    "MAX_CALIBRATION_FRAMES",
    "TraceFrame",
    "ensure_trace",
    "extract_clip",
    "find_ffmpeg",
    "load_trace",
    "normalize_video_rotation",
    "parse_expected_reps",
    "pose_config_signature",
    "probe_browser_encoder",
    "read_trace_meta",
    "read_truth",
    "refresh_bar_evidence",
    "render_annotated_clip",
    "replay_trace",
    "sanitize_clip_stem",
    "trace_needs_bar_refresh",
    "trace_validity",
    "transcode_browser_mp4",
    "verify_calibration_dir",
    "video_fingerprint",
    "write_truth",
]

TraceFrame = tuple[float, PoseSample | None, dict[str, Any] | None]
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_-]+")


def sanitize_clip_stem(name: str) -> str:
    """Produce a safe filename stem (strips dots so user files can never collide with internal suffixes)."""
    stem = Path(name).stem
    for suffix in (".overlay", ".raw", ".poses"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
    cleaned = _SAFE_STEM_RE.sub("_", stem).strip("._-")
    return cleaned[:48] or "clip"


def parse_expected_reps(raw: str | list[int] | None) -> list[int]:
    """Parse and strictly validate expected rep counts (0..500) across CLI and all HTTP endpoints."""
    if raw is None:
        return []
    if isinstance(raw, list):
        vals = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"Expected integer rep count, got {item!r}")
            if not (0 <= item <= 500):
                raise ValueError(f"Expected rep count must be between 0 and 500, got {item}")
            vals.append(item)
        return vals
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError("Expected reps cannot be empty (pass e.g. '8' or '8,8,6')")
    vals = []
    for p in parts:
        try:
            v = int(p)
        except ValueError as exc:
            raise ValueError(
                f"Invalid rep count {p!r}; use comma-separated integers like '8,8,6'"
            ) from exc
        if not (0 <= v <= 500):
            raise ValueError(f"Expected rep count must be between 0 and 500, got {v}")
        vals.append(v)
    return vals


def read_truth(truth_path: Path) -> dict[str, Any] | None:
    if not truth_path.is_file():
        return None
    try:
        raw = json.loads(truth_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def write_truth(truth_path: Path, exercise_id: str, expected_reps: list[int]) -> None:
    vals = parse_expected_reps(expected_reps)
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{truth_path.name}.", suffix=".tmp", dir=str(truth_path.parent)
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(
            json.dumps({"exercise_id": exercise_id, "expected_reps": vals}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, truth_path)
    finally:
        tmp.unlink(missing_ok=True)


def pose_config_signature(gym_cfg: dict[str, Any]) -> dict[str, Any]:
    """Stable identity of the pose backend so changing models invalidates cached traces."""
    p = gym_cfg.get("pose") or {}
    return {
        "backend": str(p.get("backend") or "rtmpose"),
        "preset": p.get("preset"),
        "runtime": p.get("runtime"),
        "pose_onnx": Path(p["pose_onnx"]).name if p.get("pose_onnx") else None,
        "detector_onnx": Path(p["detector_onnx"]).name if p.get("detector_onnx") else None,
        "layout": p.get("layout"),
    }


def read_trace_meta(trace_path: Path) -> dict[str, Any]:
    """Read the leading ``_meta`` header from a ``.poses.jsonl`` trace if present."""
    if not trace_path.is_file():
        return {}
    try:
        with trace_path.open("r", encoding="utf-8") as fh:
            first = fh.readline().strip()
        meta = json.loads(first) if first else {}
        return meta if isinstance(meta, dict) and meta.get("_meta") else {}
    except (OSError, json.JSONDecodeError):
        return {}


def trace_needs_bar_refresh(trace_path: Path, spec: ExerciseSpec) -> bool:
    """Return True if ``spec.bar_roi`` or ``bar_polarity`` differs from the cached trace."""
    if spec.bar_roi is None:
        return False
    meta = read_trace_meta(trace_path)
    saved_roi = meta.get("bar_roi")
    want_roi = [round(float(x), 4) for x in spec.bar_roi]
    if not isinstance(saved_roi, list) or len(saved_roi) != 4:
        return True
    if any(abs(float(a) - b) > 1e-3 for a, b in zip(saved_roi, want_roi, strict=True)):
        return True
    saved_pol = meta.get("bar_polarity")
    if saved_pol is None or str(saved_pol) != str(spec.bar_polarity):
        return True
    return False


def trace_validity(
    video_path: Path,
    trace_path: Path,
    spec: ExerciseSpec,
    *,
    gym_cfg: dict[str, Any] | None = None,
    expected_rotate: int | None = None,
) -> str:
    """Return ``'valid'``, ``'refresh_bar'``, or ``'reextract'`` for a cached clip trace."""
    if not trace_path.is_file():
        return "reextract"
    meta = read_trace_meta(trace_path)
    if not meta:
        return "reextract"
    if video_path.is_file():
        saved_fp = meta.get("video_fingerprint")
        if saved_fp != video_fingerprint(video_path):
            return "reextract"
    if expected_rotate is not None and int(meta.get("rotate") or 0) != (int(expected_rotate) % 360):
        return "reextract"
    if gym_cfg is not None:
        want_sig = pose_config_signature(gym_cfg)
        saved_sig = meta.get("pose_config")
        if isinstance(saved_sig, dict) and saved_sig != want_sig:
            return "reextract"
        # Backwards compatibility with older traces storing pose_backend only:
        pb = meta.get("pose_backend")
        if saved_sig is None and isinstance(pb, dict):
            if pb.get("backend") != want_sig["backend"]:
                return "reextract"
            if want_sig["preset"] and pb.get("preset") and pb.get("preset") != want_sig["preset"]:
                return "reextract"
    if trace_needs_bar_refresh(trace_path, spec):
        return "refresh_bar"
    return "valid"


def refresh_bar_evidence(
    video_path: Path,
    trace_path: Path,
    *,
    bar_roi: tuple[float, float, float, float] | None,
    bar_polarity: str = "auto",
    rotate: int | None = None,
) -> Path:
    """Fast (~1 s) pass recomputing ONLY barbell ridges into an existing ``.poses.jsonl`` trace."""
    if not trace_path.is_file():
        raise FileNotFoundError(f"Missing pose trace to refresh: {trace_path}")
    meta = read_trace_meta(trace_path)
    eff_rot = int(rotate) if rotate is not None else int(meta.get("rotate") or 0)

    pose_by_frame: dict[int, dict[str, Any]] = {}
    with trace_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(raw, dict) or raw.get("_meta"):
                continue
            if raw.get("pose_skipped") is False or (
                "pose_skipped" not in raw and ("keypoints" in raw or "detected" in raw)
            ):
                pose_by_frame[int(raw.get("frame_index", len(pose_by_frame)))] = raw

    meta = dict(meta)
    meta.update(
        {
            "_meta": True,
            "video": video_path.name,
            "video_fingerprint": video_fingerprint(video_path),
            "rotate": eff_rot,
            "bar_roi": [round(float(x), 4) for x in bar_roi] if bar_roi else None,
            "bar_polarity": str(bar_polarity),
        }
    )

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{trace_path.stem}.", suffix=".tmp", dir=str(trace_path.parent)
    )
    os.close(fd)
    tmp_out = Path(tmp_name)
    written = 0
    try:
        with tmp_out.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta) + "\n")
            for frame_i, t_cur, _fps, frame in iter_video_frames(video_path, rotate=eff_rot):
                cached = pose_by_frame.get(frame_i)
                if cached is not None:
                    rec = dict(cached)
                    rec["time_s"] = round(t_cur, 4)
                    rec["pose_skipped"] = False
                elif bar_roi is not None:
                    rec = {"time_s": round(t_cur, 4), "frame_index": frame_i, "pose_skipped": True}
                else:
                    continue
                if bar_roi is not None:
                    rec["bar_evidence"] = measure_bar_ridges(
                        frame, roi=bar_roi, polarity=bar_polarity
                    )
                else:
                    rec.pop("bar_evidence", None)
                fh.write(json.dumps(rec) + "\n")
                written += 1
        if written == 0:
            raise ValueError(f"Video contained 0 readable frames: {video_path.name}")
        os.replace(tmp_out, trace_path)
    finally:
        tmp_out.unlink(missing_ok=True)
    return trace_path


def extract_clip(
    video_path: Path,
    *,
    config_dir: Path = Path("config"),
    exercise_id: str | None = None,
    bar_roi: tuple[float, float, float, float] | None = None,
    bar_polarity: str | None = None,
    rotate: int = 0,
    pose_hz: float | None = None,
    output_path: Path | None = None,
    force: bool = False,
    estimator: Any | None = None,
    gym_cfg: dict[str, Any] | None = None,
) -> Path:
    """Run pose estimation (and optional barbell ridge measurement) once and cache ``.poses.jsonl``."""
    out_file = output_path or video_path.with_suffix(".poses.jsonl")
    if out_file.expanduser().resolve() == video_path.expanduser().resolve():
        raise ValueError(f"Output trace path cannot overwrite input video: {out_file}")
    if out_file.is_file() and not force:
        return out_file

    from gym_tracker.config import resolve_app_paths

    paths = resolve_app_paths(config_dir)
    cfg = gym_cfg if gym_cfg is not None else load_gym_config(config_dir)
    exercises = load_exercises(paths.exercises_yaml, local_path=paths.local_yaml)
    spec = exercises.get(exercise_id) if exercise_id else None
    eff_roi = bar_roi if bar_roi is not None else (spec.bar_roi if spec else None)
    eff_pol = bar_polarity if bar_polarity is not None else (spec.bar_polarity if spec else "auto")
    eff_hz = float(pose_hz if pose_hz is not None else cfg["camera"]["pose_hz"])
    eff_rot = int(rotate) if rotate is not None else int(cfg["camera"]["rotate"])

    owns_estimator = estimator is None
    est = (
        estimator
        if estimator is not None
        else create_pose_estimator(
            cfg["pose"],
            models_dir=cfg["storage"]["models_dir"],
            plugin_dir=paths.base_dir,
        )
    )
    est.reset()
    min_pose_dt = 1.0 / max(0.5, eff_hz)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_file.stem}.", suffix=".tmp", dir=str(out_file.parent)
    )
    os.close(fd)
    tmp_out = Path(tmp_name)

    frame_count = 0
    next_pose_t = 0.0
    try:
        with tmp_out.open("w", encoding="utf-8") as fh:
            meta_written = False
            for frame_i, t_cur, fps, frame in iter_video_frames(video_path, rotate=eff_rot):
                if not meta_written:
                    meta = {
                        "_meta": True,
                        "video": video_path.name,
                        "video_fingerprint": video_fingerprint(video_path),
                        "fps": round(fps, 3),
                        "rotate": eff_rot % 360,
                        "pose_hz": eff_hz,
                        "pose_config": pose_config_signature(cfg),
                        "pose_backend": est.info(),
                        "bar_roi": [round(float(x), 4) for x in eff_roi] if eff_roi else None,
                        "bar_polarity": str(eff_pol),
                    }
                    fh.write(json.dumps(meta) + "\n")
                    meta_written = True
                run_pose = frame_i == 0 or t_cur + 1e-6 >= next_pose_t
                if run_pose:
                    sample = est.detect(frame, time_s=t_cur, frame_index=frame_i)
                    rec = sample.to_dict()
                    rec["pose_skipped"] = False
                    while next_pose_t <= t_cur + 1e-6:
                        next_pose_t += min_pose_dt
                elif eff_roi is not None:
                    rec = {"time_s": round(t_cur, 4), "frame_index": frame_i, "pose_skipped": True}
                else:
                    frame_count += 1
                    continue
                if eff_roi is not None:
                    rec["bar_evidence"] = measure_bar_ridges(frame, roi=eff_roi, polarity=eff_pol)
                fh.write(json.dumps(rec) + "\n")
                frame_count += 1
        if frame_count == 0:
            raise ValueError(f"Video contained 0 readable frames: {video_path.name}")
        os.replace(tmp_out, out_file)
    finally:
        if owns_estimator:
            est.close()
        tmp_out.unlink(missing_ok=True)
    return out_file


def ensure_trace(
    video_path: Path,
    spec: ExerciseSpec,
    *,
    config_dir: Path = Path("config"),
    gym_cfg: dict[str, Any] | None = None,
    rotate: int | None = None,
    pose_hz: float | None = None,
    force: bool = False,
    bar_only: bool = False,
) -> Path:
    """Guarantee an up-to-date ``.poses.jsonl`` trace for ``video_path`` and ``spec``."""
    cfg = gym_cfg if gym_cfg is not None else load_gym_config(config_dir)
    tpath = video_path.with_suffix(".poses.jsonl")
    eff_hz = float(pose_hz if pose_hz is not None else cfg["camera"]["pose_hz"])
    if bar_only and tpath.is_file():
        return refresh_bar_evidence(
            video_path,
            tpath,
            bar_roi=spec.bar_roi,
            bar_polarity=spec.bar_polarity,
            rotate=rotate,
        )
    status = (
        "reextract"
        if force
        else trace_validity(video_path, tpath, spec, gym_cfg=cfg, expected_rotate=rotate)
    )
    if status == "valid":
        return tpath
    if status == "refresh_bar":
        return refresh_bar_evidence(
            video_path,
            tpath,
            bar_roi=spec.bar_roi,
            bar_polarity=spec.bar_polarity,
            rotate=rotate,
        )
    eff_rot = int(rotate) if rotate is not None else int(read_trace_meta(tpath).get("rotate") or 0)
    return extract_clip(
        video_path,
        config_dir=config_dir,
        exercise_id=spec.id,
        bar_roi=spec.bar_roi,
        bar_polarity=spec.bar_polarity,
        rotate=eff_rot,
        pose_hz=eff_hz,
        output_path=tpath,
        force=True,
        gym_cfg=cfg,
    )


def load_trace(jsonl_path: Path) -> list[TraceFrame]:
    """Read ``.poses.jsonl`` into ``(time_s, sample_or_None, bar_evidence)`` tuples."""
    if jsonl_path.suffix.lower() != ".jsonl":
        raise ValueError(f"Expected a .jsonl pose trace, got {jsonl_path.name}")
    items: list[TraceFrame] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(raw, dict) or raw.get("_meta"):
                continue
            try:
                t = float(raw["time_s"])
                if not math.isfinite(t):
                    continue
                sample = None if raw.get("pose_skipped") else PoseSample.from_dict(raw)
            except (KeyError, ValueError, TypeError, IndexError):
                continue
            items.append((t, sample, raw.get("bar_evidence")))
    return items


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    return {
        "min": round(s[0], 3),
        "p10": round(s[int(0.10 * (n - 1))], 3),
        "median": round(s[n // 2], 3),
        "p90": round(s[int(0.90 * (n - 1))], 3),
        "max": round(s[-1], 3),
    }


def _downsample_wave(
    points: list[tuple[float, float]], duration_s: float, bins: int = 160
) -> list[float]:
    """Normalize (time_s, raw_signal) into ``bins`` height samples in [0, 1]."""
    if not points or duration_s <= 0.0:
        return []
    vals = [v for _, v in points]
    svals = sorted(vals)
    lo = svals[int(0.05 * (len(svals) - 1))]
    hi = svals[int(0.98 * (len(svals) - 1))]
    span = max(hi - lo, 1e-4)
    out = [0.0] * bins
    counts = [0] * bins
    for t, v in points:
        idx = min(bins - 1, max(0, int((t / duration_s) * (bins - 1))))
        out[idx] += max(0.0, min(1.0, (v - lo) / span))
        counts[idx] += 1
    last = 0.0
    for i in range(bins):
        if counts[i]:
            last = round(out[i] / counts[i], 3)
            out[i] = last
        else:
            out[i] = last
    return out


def replay_trace(
    trace: list[TraceFrame],
    spec: ExerciseSpec,
    *,
    expected_reps: list[int] | None = None,
    min_joint_score: float = DEFAULT_MIN_JOINT_SCORE,
    flush_eof: bool = True,
) -> dict[str, Any]:
    """Run ``BoundaryTracker`` deterministically over a trace and return full diagnostics."""
    tracker = BoundaryTracker(spec, min_joint_score=min_joint_score)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    gate_failures: Counter[str] = Counter()
    missing_joints: Counter[str] = Counter()
    feature_series: dict[str, list[float]] = {
        "trunk": [],
        "wrist_rel": [],
        "lower_wrist_rel": [],
        "wrist_asym": [],
        "signal": [],
        "torso_width_ratio": [],
        "torso_span_ratio": [],
        "torso_vertical_fraction": [],
        "knee_angle": [],
        "x": [],
    }
    pose_wave_points: list[tuple[float, float]] = []
    bar_wave_points: list[tuple[float, float]] = []
    pose_frames = 0
    detected_frames = 0
    posture_ok_frames = 0
    small_scale_frames = 0
    bar_detected_frames = 0
    bar_ys: list[float] = []

    for t, sample, bar_ev in trace:
        feats: dict[str, float] | None = None
        if sample is not None:
            pose_frames += 1
            if sample.detected:
                detected_frames += 1
                feats = extract_pose_features(sample, spec, min_score=min_joint_score)
                if feats is not None:
                    for key, bucket in feature_series.items():
                        if key in feats:
                            bucket.append(feats[key])
                    fails = diagnose_posture(feats, spec.posture)
                    if not fails:
                        posture_ok_frames += 1
                    else:
                        for f in fails:
                            gate_failures[f] += 1
                    if "signal" in feats:
                        pose_wave_points.append((t, feats["signal"] * spec.working_direction))
                else:
                    mjs = missing_required_joints(sample, spec=spec, min_score=min_joint_score)
                    if mjs:
                        for mj in mjs:
                            missing_joints[mj] += 1
                    else:
                        small_scale_frames += 1
        win = tracker.update(sample, time_s=t, bar_evidence=bar_ev, precomputed_features=feats)
        if spec.bar_roi is not None and tracker.bar_y is not None:
            bar_detected_frames += 1
            bar_ys.append(tracker.bar_y)
            bar_wave_points.append((t, tracker.bar_y * spec.working_direction))
        if win is not None:
            (accepted if win.rejected_reason is None else rejected).append(win.to_dict())

    duration_s = round(trace[-1][0], 2) if trace else 0.0
    eof_closed = False
    if flush_eof and tracker.armed:
        eof_win = tracker.flush(duration_s)
        if eof_win is not None:
            eof_closed = eof_win.rejected_reason is None
            (accepted if eof_win.rejected_reason is None else rejected).append(eof_win.to_dict())

    wave_points = (
        bar_wave_points if (spec.bar_roi is not None and bar_wave_points) else pose_wave_points
    )
    rep_times_s: list[float] = []
    for w in accepted:
        for rt in w.get("rep_times_s") or ():
            rep_times_s.append(round(float(rt), 2))
    rep_times_s.sort()

    trailing_open = tracker.status() if tracker.armed else None
    accepted_xs = [w["median_x"] for w in accepted if w.get("median_x") is not None]
    suggested_zone = (
        [round(max(0.0, min(accepted_xs) - 0.10), 3), round(min(1.0, max(accepted_xs) + 0.10), 3)]
        if accepted_xs
        else None
    )
    actual_reps = [int(w["reps"]) for w in accepted]
    matched = (actual_reps == list(expected_reps)) if expected_reps is not None else None

    out: dict[str, Any] = {
        "exercise_id": spec.id,
        "frames_total": len(trace),
        "frames_pose_run": pose_frames,
        "frames_pose_detected": detected_frames,
        "frames_posture_ok": posture_ok_frames,
        "small_scale_frames": small_scale_frames,
        "accepted_sets": accepted,
        "rejected_windows": rejected,
        "eof_closed": eof_closed,
        "trailing_armed_state": trailing_open,
        "actual_reps": actual_reps,
        "expected_reps": expected_reps,
        "exact_match": matched,
        "suggested_lift_zone_x": suggested_zone,
        "posture_gate_failures": dict(gate_failures.most_common()),
        "missing_joints": dict(missing_joints.most_common()),
        "feature_quantiles": {k: _quantiles(v) for k, v in feature_series.items() if v},
        "timeline": {
            "duration_s": duration_s,
            "wave": _downsample_wave(wave_points, duration_s),
            "rep_times_s": rep_times_s,
        },
    }
    if spec.bar_roi is not None:
        bar_diag: dict[str, Any] = {
            "frames_bar_detected": bar_detected_frames,
            "bar_mode": spec.bar_mode,
            "bar_polarity": spec.bar_polarity,
            "max_bar_travel": round(max(bar_ys) - min(bar_ys), 4) if len(bar_ys) >= 2 else 0.0,
        }
        if tracker._racked_bar is not None:
            bar_diag["bar_rest_learned"] = tracker._racked_bar.rest is not None
        out["bar_diagnostics"] = bar_diag
    return out


def render_annotated_clip(
    video_path: Path,
    trace_path: Path,
    spec: ExerciseSpec,
    output_mp4: Path,
    *,
    rotate: int | None = None,
    min_joint_score: float = DEFAULT_MIN_JOINT_SCORE,
) -> dict[str, Any]:
    """Export a shareable annotated MP4 showing skeleton, barbell line, and live rep HUD."""
    if output_mp4.resolve() == video_path.resolve():
        raise ValueError(f"Output overlay path cannot overwrite input video: {output_mp4}")
    eff_rot = (
        int(rotate) if rotate is not None else int(read_trace_meta(trace_path).get("rotate") or 0)
    )
    trace = load_trace(trace_path)
    trace_idx = 0
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    rfd, raw_name = tempfile.mkstemp(
        prefix=f".{output_mp4.stem}.", suffix=".raw.mp4", dir=str(output_mp4.parent)
    )
    os.close(rfd)
    raw_mp4 = Path(raw_name)
    writer: cv2.VideoWriter | None = None
    cv_codec = "mp4v"
    out_w = 0
    out_h = 0

    tracker = BoundaryTracker(spec, min_joint_score=min_joint_score)
    last_sample: PoseSample | None = None
    last_bar_ev: dict[str, Any] | None = None
    logged_sets: list[dict[str, Any]] = []
    frame_count = 0
    last_t = 0.0

    try:
        for _fi, t_cur, fps, frame in iter_video_frames(video_path, rotate=eff_rot):
            last_t = t_cur
            if writer is None:
                fh_px, fw_px = frame.shape[:2]
                scale = min(1.0, 720.0 / float(max(fw_px, fh_px)))
                out_w = max(2, round(fw_px * scale) // 2 * 2)
                out_h = max(2, round(fh_px * scale) // 2 * 2)
                writer, cv_codec = open_browser_writer(
                    raw_mp4, fps, (out_w, out_h), fast=bool(find_ffmpeg())
                )

            while trace_idx < len(trace) and trace[trace_idx][0] <= t_cur + (0.5 / fps):
                tt, smp, bev = trace[trace_idx]
                trace_idx += 1
                if smp is not None:
                    last_sample = smp
                if bev is not None:
                    last_bar_ev = bev
                win = tracker.update(smp, time_s=tt, bar_evidence=bev)
                if win is not None and win.rejected_reason is None:
                    logged_sets.append(win.to_dict())

            vis = (
                cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                if (frame.shape[1], frame.shape[0]) != (out_w, out_h)
                else frame
            )
            bar_y_val = tracker.bar_y
            if bar_y_val is None and last_bar_ev is not None:
                chains = extract_bar_chains(last_bar_ev, max_chains=1)
                bar_y_val = chains[0].y_median if chains else None
            vis = draw_overlay(
                vis,
                last_sample,
                bar_roi=spec.bar_roi,
                bar_y=bar_y_val,
                min_joint_score=min_joint_score,
                hud=_build_hud(spec, tracker, logged_sets, t_cur, out_w),
            )
            writer.write(vis)
            frame_count += 1
        while trace_idx < len(trace):
            tt, smp, bev = trace[trace_idx]
            trace_idx += 1
            win = tracker.update(smp, time_s=tt, bar_evidence=bev)
            if win is not None and win.rejected_reason is None:
                logged_sets.append(win.to_dict())
        if tracker.armed:
            end_ts = trace[-1][0] if trace else last_t
            eof_win = tracker.flush(end_ts)
            if eof_win is not None and eof_win.rejected_reason is None:
                logged_sets.append(eof_win.to_dict())
    finally:
        if writer is not None:
            writer.release()

    if frame_count == 0:
        raw_mp4.unlink(missing_ok=True)
        raise ValueError(f"Video contained 0 readable frames: {video_path.name}")

    browser_playable = cv_codec == "vp09"
    encoder_used: str | None = cv_codec if browser_playable else None
    warning: str | None = None
    try:
        ok_enc, ff_enc, ff_warn = transcode_browser_mp4(raw_mp4, output_mp4, crf=24, timeout=180)
        if ok_enc:
            browser_playable = True
            encoder_used = ff_enc
        else:
            os.replace(raw_mp4, output_mp4)
            if not browser_playable:
                warning = ff_warn or "Saved raw mp4v which may not play in all browsers."
    finally:
        raw_mp4.unlink(missing_ok=True)

    res: dict[str, Any] = {
        "output": str(output_mp4),
        "frames": frame_count,
        "logged_sets": logged_sets,
        "browser_playable": browser_playable,
    }
    if encoder_used:
        res["encoder"] = encoder_used
    if warning:
        res["warning"] = warning
    return res


def verify_calibration_dir(
    calibration_dir: Path,
    exercises_path: Path,
    *,
    gym_cfg: dict[str, Any] | None = None,
    local_path: Path | None = None,
) -> dict[str, Any]:
    """Replay every ``*.truth.json`` fixture under ``calibration_dir``; fails if 0 fixtures exist."""
    if not calibration_dir.is_dir():
        return {
            "ok": False,
            "all_ok": False,
            "reason": "no_calibration_dir",
            "checked": 0,
            "passed": 0,
            "results": [],
        }

    specs = load_exercises(exercises_path, local_path=local_path)
    results: list[dict[str, Any]] = []
    for truth_file in sorted(calibration_dir.rglob("*.truth.json")):
        truth = read_truth(truth_file)
        if truth is None:
            results.append(
                {
                    "clip": str(truth_file.relative_to(calibration_dir)),
                    "exact_match": False,
                    "error": "invalid_truth_json",
                }
            )
            continue
        ex_id = truth.get("exercise_id") or truth_file.parent.name
        if ex_id not in specs:
            results.append(
                {
                    "clip": str(truth_file.relative_to(calibration_dir)),
                    "exercise_id": ex_id,
                    "exact_match": False,
                    "error": f"unknown exercise_id {ex_id!r}",
                }
            )
            continue
        stem = truth_file.name.removesuffix(".truth.json")
        trace_path = truth_file.parent / f"{stem}.poses.jsonl"
        video_path = truth_file.parent / f"{stem}.mp4"
        if not video_path.is_file():
            # Also locate case-insensitive / alternative container sibling if present.
            for cand in sorted(truth_file.parent.iterdir()):
                if (
                    cand.is_file()
                    and cand.stem == stem
                    and cand.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv")
                ):
                    video_path = cand
                    break
        if not trace_path.is_file():
            results.append(
                {
                    "clip": str(truth_file.relative_to(calibration_dir)),
                    "exercise_id": ex_id,
                    "exact_match": False,
                    "error": f"missing trace {trace_path.name} (run calibrate extract first)",
                }
            )
            continue
        spec = specs[ex_id]
        validity = trace_validity(video_path, trace_path, spec, gym_cfg=gym_cfg)
        if validity != "valid":
            results.append(
                {
                    "clip": str(truth_file.relative_to(calibration_dir)),
                    "exercise_id": ex_id,
                    "exact_match": False,
                    "error": f"trace stale ({validity}) — run calibrate extract --force",
                }
            )
            continue
        meta = read_trace_meta(trace_path)
        mjs = resolve_min_joint_score(gym_cfg, meta)
        expected = [int(r) for r in truth.get("expected_reps", [])]
        rep = replay_trace(
            load_trace(trace_path), spec, expected_reps=expected, min_joint_score=mjs
        )
        results.append(
            {
                "clip": str(truth_file.relative_to(calibration_dir)),
                "exercise_id": ex_id,
                "expected_reps": expected,
                "actual_reps": rep["actual_reps"],
                "exact_match": bool(rep["exact_match"]),
                "eof_closed": rep["eof_closed"],
                "posture_gate_failures": rep["posture_gate_failures"],
                "rejected_windows": rep["rejected_windows"],
            }
        )

    passed = sum(1 for r in results if r["exact_match"])
    all_ok = bool(results) and passed == len(results)
    return {
        "ok": all_ok,
        "all_ok": all_ok,
        "reason": "no_truth_fixtures" if not results else None,
        "checked": len(results),
        "passed": passed,
        "results": results,
    }
