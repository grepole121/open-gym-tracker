"""Unified video I/O, rotation, BGR overlay drawing, OpenCV/ffmpeg encoding, and live clip frames."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from gym_tracker.bar_tracker import extract_bar_chains
from gym_tracker.camera import rotate_frame, safe_fps
from gym_tracker.detector import BoundaryTracker
from gym_tracker.features import DEFAULT_MIN_JOINT_SCORE
from gym_tracker.models import COCO_SKELETON_EDGES, ExerciseSpec, PoseSample

MAX_CALIBRATION_FRAMES = 108_000  # ~60 min @ 30 fps safety cap

_FFMPEG_LOCK = threading.Lock()
_FFMPEG_WORKING_ENC: dict[str, tuple[str, tuple[str, ...]] | None] = {}
_FFMPEG_PROBE_ERR: dict[str, str] = {}

# Priority order for CLI/rotation browser-playable MP4 encoding when ffmpeg is installed.
_BROWSER_MP4_ENCODERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("libx264", ("-c:v", "libx264", "-preset", "veryfast", "-crf", "{crf}", "-pix_fmt", "yuv420p")),
    ("libopenh264", ("-c:v", "libopenh264", "-b:v", "2500k", "-pix_fmt", "yuv420p")),
    ("h264_videotoolbox", ("-c:v", "h264_videotoolbox", "-b:v", "2500k", "-pix_fmt", "yuv420p")),
    ("h264_mf", ("-c:v", "h264_mf", "-b:v", "2500k", "-pix_fmt", "yuv420p")),
    (
        "libvpx-vp9",
        (
            "-c:v",
            "libvpx-vp9",
            "-crf",
            "32",
            "-b:v",
            "0",
            "-deadline",
            "good",
            "-cpu-used",
            "4",
            "-row-mt",
            "1",
            "-pix_fmt",
            "yuv420p",
        ),
    ),
    ("libsvtav1", ("-c:v", "libsvtav1", "-preset", "10", "-crf", "34", "-pix_fmt", "yuv420p")),
)


def video_fingerprint(video_path: Path) -> str:
    """Fast content fingerprint (size + head/tail 64 KiB SHA-256) to detect replaced videos."""
    st = video_path.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode("ascii"))
    with video_path.open("rb") as fh:
        h.update(fh.read(65536))
        if st.st_size > 65536:
            fh.seek(max(0, st.st_size - 65536))
            h.update(fh.read(65536))
    return h.hexdigest()[:16]


def find_ffmpeg() -> str | None:
    """Locate an executable ffmpeg binary via GYM_TRACKER_FFMPEG, PATH, or common install paths."""
    env_bin = os.environ.get("GYM_TRACKER_FFMPEG", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        return str(p) if (p.is_file() and os.access(p, os.X_OK)) else None
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
        Path("/opt/homebrew/bin/ffmpeg"),
        Path("/usr/local/bin/ffmpeg"),
        Path("/usr/bin/ffmpeg"),
        Path.home() / ".local" / "bin" / "ffmpeg",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def probe_browser_encoder(ffmpeg_bin: str) -> tuple[tuple[str, tuple[str, ...]] | None, str | None]:
    """Probe a tiny synthetic 2-frame encode once per binary so broken stubs (noopenh264) fail fast."""
    with _FFMPEG_LOCK:
        if ffmpeg_bin in _FFMPEG_WORKING_ENC:
            return _FFMPEG_WORKING_ENC[ffmpeg_bin], _FFMPEG_PROBE_ERR.get(ffmpeg_bin)

    errors: list[str] = []
    chosen: tuple[str, tuple[str, ...]] | None = None
    with tempfile.TemporaryDirectory(prefix="ogt-ffprobe-") as td:
        out_p = Path(td) / "probe.mp4"
        for name, args in _BROWSER_MP4_ENCODERS:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=0.1:r=20",
                *(a.format(crf=24) for a in args),
                "-an",
                "-movflags",
                "+faststart",
                str(out_p),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
                if proc.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 0:
                    chosen = (name, args)
                    break
                lines = (
                    (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()
                )
                errors.append(
                    f"{name}: {(lines[-1] if lines else f'exit {proc.returncode}')[:100]}"
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                errors.append(f"{name}: {exc}")
            finally:
                out_p.unlink(missing_ok=True)

    err_summary = "; ".join(errors[:3]) if chosen is None else None
    with _FFMPEG_LOCK:
        _FFMPEG_WORKING_ENC[ffmpeg_bin] = chosen
        if err_summary:
            _FFMPEG_PROBE_ERR[ffmpeg_bin] = err_summary
    return chosen, err_summary


def open_browser_writer(
    path: Path, fps: float, size: tuple[int, int], *, fast: bool = False
) -> tuple[cv2.VideoWriter, str]:
    """Open an OpenCV MP4 VideoWriter (``mp4v`` for real-time capture, ``vp09`` for zero-ffmpeg export)."""
    w, h = max(2, int(size[0]) // 2 * 2), max(2, int(size[1]) // 2 * 2)
    codecs = ("mp4v", "vp09") if fast else ("vp09", "mp4v")
    for fourcc_name in codecs:
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*fourcc_name), float(fps), (w, h)
        )
        if writer.isOpened():
            return writer, fourcc_name
        writer.release()
    raise RuntimeError(f"Could not open OpenCV VideoWriter for {path}")


def transcode_browser_mp4(
    src: Path,
    dst: Path,
    *,
    vf: str | None = None,
    output_fps: float | None = None,
    crf: int = 24,
    timeout: int = 180,
) -> tuple[bool, str | None, str | None]:
    """Atomically transcode ``src`` into a browser-playable MP4 at ``dst`` using a probed encoder."""
    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        return (False, None, "ffmpeg not found in PATH.")

    enc, probe_err = probe_browser_encoder(ffmpeg_bin)
    if enc is None:
        return (
            False,
            None,
            f"ffmpeg ({ffmpeg_bin}) has no working browser MP4 encoder ({probe_err}).",
        )

    enc_name, enc_args = enc
    even_scale = "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    full_vf = f"{vf},{even_scale}" if vf else even_scale
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}.", suffix=".web.mp4", dir=str(dst.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    cmd = [ffmpeg_bin, "-y", "-v", "error", "-i", str(src), "-vf", full_vf]
    if output_fps is not None and output_fps > 0:
        cmd.extend(["-r", f"{float(output_fps):.3f}"])
    cmd.extend(a.format(crf=int(crf)) for a in enc_args)
    cmd.extend(["-an", "-movflags", "+faststart", str(tmp)])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if proc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
            os.replace(tmp, dst)
            return (True, enc_name, None)
        lines = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()
        msg = lines[-1][:140] if lines else f"exit {proc.returncode}"
        return (False, None, f"ffmpeg ({enc_name}) failed: {msg}")
    except (subprocess.TimeoutExpired, OSError) as exc:
        return (False, None, f"ffmpeg ({enc_name}) error: {exc}")
    finally:
        tmp.unlink(missing_ok=True)


def normalize_video_rotation(video_path: Path, rotate_deg: int) -> None:
    """Physically rotate an MP4 in place so playback, ROI drawing, and replay align 1:1."""
    deg = int(rotate_deg) % 360
    if deg == 0:
        return
    if deg not in (90, 180, 270):
        raise ValueError(f"rotate_deg must be 0, 90, 180, or 270, got {rotate_deg}")

    vf = {90: "transpose=1", 180: "transpose=1,transpose=1", 270: "transpose=2"}[deg]
    ok_ff, _enc, _warn = transcode_browser_mp4(video_path, video_path, vf=vf, crf=22, timeout=180)
    if ok_ff:
        return

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{video_path.stem}.", suffix=".rot.mp4", dir=str(video_path.parent)
    )
    os.close(fd)
    tmp = Path(tmp_name)
    writer: cv2.VideoWriter | None = None
    written = 0
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not open video for rotation: {video_path}")
    fps = safe_fps(cap.get(cv2.CAP_PROP_FPS), 30.0)
    try:
        while written < MAX_CALIBRATION_FRAMES:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            rot = rotate_frame(frame, deg)
            if writer is None:
                oh, ow = rot.shape[:2]
                out_w, out_h = max(2, ow // 2 * 2), max(2, oh // 2 * 2)
                writer, _ = open_browser_writer(tmp, fps, (out_w, out_h))
            if (rot.shape[1], rot.shape[0]) != (out_w, out_h):
                rot = cv2.resize(rot, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(rot)
            written += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if written == 0:
        tmp.unlink(missing_ok=True)
        raise ValueError("Video contained 0 readable frames")
    os.replace(tmp, video_path)


def iter_video_frames(
    video_path: Path,
    *,
    rotate: int = 0,
    max_frames: int = MAX_CALIBRATION_FRAMES,
) -> Iterator[tuple[int, float, float, np.ndarray]]:
    """Yield ``(frame_index, time_s, fps, bgr_frame)`` with consistent VFR timestamp rebasing.

    Raises ``ValueError`` if the video exceeds ``max_frames`` rather than silently truncating.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    fps = safe_fps(cap.get(cv2.CAP_PROP_FPS), 30.0)
    deg = int(rotate) % 360
    frame_i = 0
    first_pts: float | None = None
    last_t = -1.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_i >= max_frames:
                raise ValueError(
                    f"Video exceeds safety limit of {max_frames} frames (~60 min at 30 fps)"
                )
            if deg:
                frame = rotate_frame(frame, deg)
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            raw_t = pos_ms / 1000.0 if pos_ms > 0.0 else (frame_i / fps)
            if first_pts is None:
                first_pts = raw_t if (frame_i == 0 and raw_t > 0.5) else 0.0
            t_pos = max(0.0, raw_t - first_pts)
            t_cur = t_pos if t_pos > last_t else (last_t + 1.0 / fps if last_t >= 0.0 else 0.0)
            last_t = t_cur
            yield frame_i, t_cur, fps, frame
            frame_i += 1
    finally:
        cap.release()


def draw_overlay(
    bgr: np.ndarray,
    sample: PoseSample | None,
    *,
    bar_roi: tuple[float, float, float, float] | None = None,
    bar_y: float | None = None,
    min_joint_score: float = DEFAULT_MIN_JOINT_SCORE,
    hud: tuple[str, str, str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Single BGR-correct annotator shared by Live Camera, Clip Player, and CLI render."""
    vis = bgr.copy()
    h, w = int(vis.shape[0]), int(vis.shape[1])

    if bar_roi is not None:
        x0, y0, x1, y1 = (
            int(bar_roi[0] * w),
            int(bar_roi[1] * h),
            int(bar_roi[2] * w),
            int(bar_roi[3] * h),
        )
        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 200, 70), 2)
        if bar_y is not None and math.isfinite(bar_y):
            by = int(max(0.0, min(1.0, bar_y)) * h)
            cv2.line(vis, (x0, by), (x1, by), (80, 255, 160), 3)

    if sample is not None and sample.detected:
        pts: list[tuple[int, int] | None] = []
        for idx, (x, y) in enumerate(sample.keypoints):
            sc = sample.scores[idx] if idx < len(sample.scores) else 0.0
            if (
                math.isfinite(sc)
                and sc >= min_joint_score
                and math.isfinite(x)
                and math.isfinite(y)
            ):
                pts.append((int(x * w), int(y * h)))
            else:
                pts.append(None)
        for a, b in COCO_SKELETON_EDGES:
            pa, pb = pts[a], pts[b]
            if pa is not None and pb is not None:
                cv2.line(vis, pa, pb, (183, 231, 110), 2, cv2.LINE_AA)
        for pt in pts:
            if pt is not None:
                cv2.circle(vis, pt, 3, (21, 204, 250), -1, cv2.LINE_AA)

    if hud is not None:
        line1, line2, rep_txt, color = hud
        cv2.rectangle(vis, (0, 0), (w, 56), (13, 17, 23), -1)
        cv2.putText(
            vis, line1, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (230, 238, 246), 1, cv2.LINE_AA
        )
        cv2.putText(
            vis, line2, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 170, 190), 1, cv2.LINE_AA
        )
        (tw, _th), _ = cv2.getTextSize(rep_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        rx = max(w - tw - 16, 14)
        cv2.rectangle(vis, (rx - 10, 6), (w, 50), (13, 17, 23), -1)
        cv2.putText(vis, rep_txt, (rx, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

    return vis


def _build_hud(
    spec: ExerciseSpec,
    tracker: BoundaryTracker,
    logged_sets: list[dict[str, Any]],
    t_cur: float,
    out_w: int,
) -> tuple[str, str, str, tuple[int, int, int]]:
    st = tracker.status()
    if st["armed"] or st["reps"]:
        rep_txt = f"REPS: {st['reps']}"
        color = (160, 240, 110)
    elif logged_sets:
        rep_txt = f"SAVED: {logged_sets[-1]['reps']}"
        color = (94, 234, 212)
    else:
        rep_txt = "REPS: 0" if st["state"] == "moving" else "REPS: --"
        color = (150, 160, 175)
    line1 = f"{spec.label} | {st['tracking_mode']}"
    if out_w < 540:
        line2 = f"t={t_cur:4.1f}s | {st['state']} | {'OK' if st['posture_ok'] else 'wait'}"
    else:
        line2 = f"t={t_cur:5.1f}s  |  {st['state']} ({st['reason']})  |  posture={'OK' if st['posture_ok'] else 'wait'}"
    return line1, line2, rep_txt, color


def _fit_frame(bgr: np.ndarray, max_width: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w <= max_width:
        return bgr
    scale = float(max_width) / float(w)
    nw = max(2, round(w * scale) // 2 * 2)
    nh = max(2, round(h * scale) // 2 * 2)
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def render_clip_frame_jpeg(
    video_path: Path,
    *,
    t_s: float = 0.0,
    overlay: bool = False,
    trace: list[tuple[float, PoseSample | None, dict[str, Any] | None]] | None = None,
    spec: ExerciseSpec | None = None,
    rotate: int = 0,
    min_joint_score: float = DEFAULT_MIN_JOINT_SCORE,
    max_width: int = 960,
    jpeg_quality: int = 84,
) -> bytes:
    """Decode one exact frame at ``t_s`` as JPEG with optional live pose/barbell/rep overlay.

    Works on every codec OpenCV can decode (HEVC/MOV, VP9, H.264, raw mp4v) with zero ffmpeg.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    fps = safe_fps(cap.get(cv2.CAP_PROP_FPS), 30.0)
    deg = int(rotate) % 360
    frame: np.ndarray | None = None
    try:
        target_ms = max(0.0, float(t_s) * 1000.0)
        if target_ms > 0.0:
            cap.set(cv2.CAP_PROP_POS_MSEC, target_ms)
        ok, frame = cap.read()
        if not ok or frame is None:
            # Clamp cleanly to last readable frame when t_s >= duration.
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if n_frames > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n_frames - 1))
                ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Video contained 0 readable frames: {video_path.name}")
        if deg:
            frame = rotate_frame(frame, deg)
    finally:
        cap.release()

    vis = _fit_frame(frame, max_width)
    if overlay and spec is not None and trace:
        tracker = BoundaryTracker(spec, min_joint_score=min_joint_score)
        last_sample: PoseSample | None = None
        last_bar_ev: dict[str, Any] | None = None
        logged_sets: list[dict[str, Any]] = []
        cutoff = float(t_s) + (0.5 / fps)
        for tt, smp, bev in trace:
            if tt > cutoff:
                break
            if smp is not None:
                last_sample = smp
            if bev is not None:
                last_bar_ev = bev
            win = tracker.update(smp, time_s=tt, bar_evidence=bev)
            if win is not None and win.rejected_reason is None:
                logged_sets.append(win.to_dict())
        bar_y = tracker.bar_y
        if bar_y is None and last_bar_ev is not None:
            chains = extract_bar_chains(last_bar_ev, max_chains=1)
            bar_y = chains[0].y_median if chains else None
        vis = draw_overlay(
            vis,
            last_sample,
            bar_roi=spec.bar_roi,
            bar_y=bar_y,
            min_joint_score=min_joint_score,
            hud=_build_hud(spec, tracker, logged_sets, max(0.0, float(t_s)), int(vis.shape[1])),
        )
    ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok_enc:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def iter_clip_mjpeg_frames(
    video_path: Path,
    *,
    start_s: float = 0.0,
    speed: float = 1.0,
    overlay: bool = False,
    trace: list[tuple[float, PoseSample | None, dict[str, Any] | None]] | None = None,
    spec: ExerciseSpec | None = None,
    rotate: int = 0,
    min_joint_score: float = DEFAULT_MIN_JOINT_SCORE,
    max_width: int = 960,
    jpeg_quality: int = 80,
    stop_event: threading.Event | None = None,
) -> Iterator[bytes]:
    """Stream real-time paced JPEG frames from ``start_s`` with optional instant pose/bar overlay."""
    spd = max(0.25, min(2.0, float(speed)))
    t0_clip = max(0.0, float(start_s))
    tracker = BoundaryTracker(spec, min_joint_score=min_joint_score) if (overlay and spec) else None
    trace_list = trace or []
    trace_idx = 0
    last_sample: PoseSample | None = None
    last_bar_ev: dict[str, Any] | None = None
    logged_sets: list[dict[str, Any]] = []

    # Fast-forward detector state to start_s (~1-3 ms in pure Python) so HUD reps match immediately.
    if tracker is not None:
        while trace_idx < len(trace_list) and trace_list[trace_idx][0] < t0_clip:
            tt, smp, bev = trace_list[trace_idx]
            trace_idx += 1
            if smp is not None:
                last_sample = smp
            if bev is not None:
                last_bar_ev = bev
            win = tracker.update(smp, time_s=tt, bar_evidence=bev)
            if win is not None and win.rejected_reason is None:
                logged_sets.append(win.to_dict())

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    fps = safe_fps(cap.get(cv2.CAP_PROP_FPS), 30.0)
    deg = int(rotate) % 360
    # Cap stream rate to 24 fps to keep LAN bandwidth modest while feeling silky smooth.
    min_emit_dt = 1.0 / min(fps, 24.0)
    last_emitted_clip_t = -1e9
    wall_start: float | None = None
    first_frame_clip_t: float | None = None
    first_pts: float | None = None
    last_t = -1.0
    frame_i = 0

    try:
        if t0_clip > 0.0:
            cap.set(cv2.CAP_PROP_POS_MSEC, t0_clip * 1000.0)
        while frame_i < MAX_CALIBRATION_FRAMES:
            if stop_event is not None and stop_event.is_set():
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            raw_t = pos_ms / 1000.0 if pos_ms > 0.0 else (t0_clip + frame_i / fps)
            if first_pts is None:
                first_pts = raw_t if (t0_clip == 0.0 and frame_i == 0 and raw_t > 0.5) else 0.0
            t_pos = max(0.0, raw_t - first_pts)
            t_cur = t_pos if t_pos > last_t else (last_t + 1.0 / fps if last_t >= 0.0 else t_pos)
            last_t = t_cur
            frame_i += 1

            if tracker is not None:
                while trace_idx < len(trace_list) and trace_list[trace_idx][0] <= t_cur + (
                    0.5 / fps
                ):
                    tt, smp, bev = trace_list[trace_idx]
                    trace_idx += 1
                    if smp is not None:
                        last_sample = smp
                    if bev is not None:
                        last_bar_ev = bev
                    win = tracker.update(smp, time_s=tt, bar_evidence=bev)
                    if win is not None and win.rejected_reason is None:
                        logged_sets.append(win.to_dict())

            if t_cur < t0_clip - (0.5 / fps):
                continue
            if (t_cur - last_emitted_clip_t) < min_emit_dt * 0.85:
                continue

            if first_frame_clip_t is None:
                first_frame_clip_t = t_cur
                wall_start = time.monotonic()
            else:
                assert wall_start is not None
                target_wall = wall_start + (t_cur - first_frame_clip_t) / spd
                delay = target_wall - time.monotonic()
                if delay > 0.002:
                    if stop_event is not None:
                        if stop_event.wait(min(delay, 0.5)):
                            break
                    else:
                        time.sleep(min(delay, 0.5))

            if deg:
                frame = rotate_frame(frame, deg)
            vis = _fit_frame(frame, max_width)
            if tracker is not None and spec is not None:
                bar_y = tracker.bar_y
                if bar_y is None and last_bar_ev is not None:
                    chains = extract_bar_chains(last_bar_ev, max_chains=1)
                    bar_y = chains[0].y_median if chains else None
                vis = draw_overlay(
                    vis,
                    last_sample,
                    bar_roi=spec.bar_roi,
                    bar_y=bar_y,
                    min_joint_score=min_joint_score,
                    hud=_build_hud(spec, tracker, logged_sets, t_cur, int(vis.shape[1])),
                )
            ok_enc, buf = cv2.imencode(
                ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
            )
            if ok_enc:
                last_emitted_clip_t = t_cur
                yield buf.tobytes()
    finally:
        cap.release()
