"""Box-propagated YOLOX + RTMPose (SimCC) CPU pose backend (Apache-2.0 models).

Reads color-order and normalization constants from each archive's ``pipeline.json`` when
present (converting pose crops BGR -> RGB per MMPose's ``to_rgb: true`` while keeping the
YOLOX detector in BGR).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from gym_tracker.models import PoseSample
from gym_tracker.pose.base import PoseEstimator
from gym_tracker.pose.runtime import (
    OnnxRunner,
    download_file_atomic,
    download_lock_for,
    ensure_runtime_available,
    sanitize_keypoints,
)

log = logging.getLogger(__name__)

_RTMPOSE_PRESET_ALIASES: dict[str, str] = {
    "lite": "lightweight",
    "full": "balanced",
    "heavy": "performance",
}


DEFAULT_MEAN_RGB = np.array([123.675, 116.28, 103.53], dtype=np.float32)
DEFAULT_STD_RGB = np.array([58.395, 57.12, 57.375], dtype=np.float32)


@dataclass(frozen=True)
class RTMPosePreset:
    name: str
    det_url: str
    det_filename: str
    det_size: tuple[int, int]
    pose_url: str
    pose_filename: str
    pose_size: tuple[int, int]


RTMPOSE_PRESETS: dict[str, RTMPosePreset] = {
    "lightweight": RTMPosePreset(
        name="lightweight",
        det_url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
        det_filename="yolox-tiny-humanart.onnx",
        det_size=(416, 416),
        pose_url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        pose_filename="rtmpose-s-body7-256x192.onnx",
        pose_size=(192, 256),
    ),
    "balanced": RTMPosePreset(
        name="balanced",
        det_url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
        det_filename="yolox-tiny-humanart.onnx",
        det_size=(416, 416),
        pose_url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        pose_filename="rtmpose-m-body7-256x192.onnx",
        pose_size=(192, 256),
    ),
    "performance": RTMPosePreset(
        name="performance",
        det_url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
        det_filename="yolox-m-humanart.onnx",
        det_size=(640, 640),
        pose_url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip",
        pose_filename="rtmpose-x-body7-384x288.onnx",
        pose_size=(288, 384),
    ),
}


def ensure_onnx_from_zip(url: str, target_path: Path) -> Path:
    """Download an OpenMMLab ONNX SDK zip and extract its ``.onnx`` + ``pipeline.json`` atomically."""
    with download_lock_for(target_path):
        if target_path.is_file():
            return target_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        zfd, zip_name = tempfile.mkstemp(
            prefix=f".{target_path.name}.", suffix=".zip.part", dir=str(target_path.parent)
        )
        os.close(zfd)
        ofd, onnx_name = tempfile.mkstemp(
            prefix=f".{target_path.name}.", suffix=".onnx.part", dir=str(target_path.parent)
        )
        os.close(ofd)
        zip_tmp = Path(zip_name)
        onnx_tmp = Path(onnx_name)
        pipe_tmp: Path | None = None
        try:
            download_file_atomic(url, zip_tmp)
            with zipfile.ZipFile(zip_tmp) as zf:
                onnx_members = [m for m in zf.namelist() if m.endswith(".onnx") and ".." not in m]
                if not onnx_members:
                    raise RuntimeError(f"Archive {url} contained no .onnx file")
                member = next(
                    (m for m in onnx_members if m.endswith("end2end.onnx")), onnx_members[0]
                )
                with zf.open(member) as src, onnx_tmp.open("wb") as dst:
                    while chunk := src.read(1 << 16):
                        dst.write(chunk)
                pipe_members = [
                    m for m in zf.namelist() if m.endswith("pipeline.json") and ".." not in m
                ]
                if pipe_members:
                    pfd, pipe_name = tempfile.mkstemp(
                        prefix=f".{target_path.name}.",
                        suffix=".pipeline.part",
                        dir=str(target_path.parent),
                    )
                    os.close(pfd)
                    pipe_tmp = Path(pipe_name)
                    pipe_tmp.write_bytes(zf.read(pipe_members[0]))
                    os.replace(pipe_tmp, target_path.with_suffix(".pipeline.json"))
                    pipe_tmp = None
            os.replace(onnx_tmp, target_path)
        finally:
            zip_tmp.unlink(missing_ok=True)
            onnx_tmp.unlink(missing_ok=True)
            if pipe_tmp is not None:
                pipe_tmp.unlink(missing_ok=True)
    return target_path


def _read_pose_preprocess(pose_path: Path) -> tuple[np.ndarray, np.ndarray, bool]:
    """Read mean, std, and to_rgb from extracted ``pipeline.json`` (defaults match MMPose RTMPose)."""
    pipe_path = pose_path.with_suffix(".pipeline.json")
    if not pipe_path.is_file():
        return DEFAULT_MEAN_RGB, DEFAULT_STD_RGB, True
    try:
        raw = json.loads(pipe_path.read_text(encoding="utf-8"))
        for task in raw.get("pipeline", {}).get("tasks", []):
            for tf in task.get("transforms", []):
                if tf.get("type") == "Normalize":
                    mean = np.array(tf.get("mean", DEFAULT_MEAN_RGB), dtype=np.float32)
                    std = np.array(tf.get("std", DEFAULT_STD_RGB), dtype=np.float32)
                    return mean, std, bool(tf.get("to_rgb", True))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return DEFAULT_MEAN_RGB, DEFAULT_STD_RGB, True


def _third_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a - b
    return b + np.array([-d[1], d[0]], dtype=np.float32)


def warp_affine_top_down(
    bgr: np.ndarray,
    bbox_xyxy: np.ndarray,
    *,
    out_w: int,
    out_h: int,
    pad: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw = max(x2 - x1, 1.0) * pad
    bh = max(y2 - y1, 1.0) * pad
    aspect = float(out_w) / float(out_h)
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    center = np.array([cx, cy], dtype=np.float32)
    scale = np.array([bw, bh], dtype=np.float32)
    src = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + np.array([0.0, -0.5 * bh], dtype=np.float32)
    src[2] = _third_point(src[0], src[1])
    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0] = np.array([0.5 * out_w, 0.5 * out_h], dtype=np.float32)
    dst[1] = np.array([0.5 * out_w, 0.0], dtype=np.float32)
    dst[2] = _third_point(dst[0], dst[1])
    warp = cv2.getAffineTransform(src, dst)
    crop = cv2.warpAffine(bgr, warp, (int(out_w), int(out_h)), flags=cv2.INTER_LINEAR)
    return crop, center, scale


def _subpixel_simcc(logits: np.ndarray, argmax_idx: np.ndarray) -> np.ndarray:
    _, n_bins = logits.shape
    refined = argmax_idx.astype(np.float32)
    if n_bins < 3:
        return refined
    interior = (argmax_idx > 0) & (argmax_idx < n_bins - 1)
    if not interior.any():
        return refined
    rows = np.flatnonzero(interior)
    idx = argmax_idx[rows]
    left = logits[rows, idx - 1].astype(np.float64)
    mid = logits[rows, idx].astype(np.float64)
    right = logits[rows, idx + 1].astype(np.float64)
    pos = (
        np.isfinite(left)
        & np.isfinite(mid)
        & np.isfinite(right)
        & (left > 0.0)
        & (mid > 0.0)
        & (right > 0.0)
        & (mid >= left)
        & (mid >= right)
    )
    if not pos.any():
        return refined
    ll, lm, lr = np.log(left[pos]), np.log(mid[pos]), np.log(right[pos])
    denom = ll - 2.0 * lm + lr
    valid = np.isfinite(denom) & (denom < -1e-9)
    if valid.any():
        delta = np.clip(0.5 * (ll[valid] - lr[valid]) / denom[valid], -0.5, 0.5)
        refined[rows[pos][valid]] += delta.astype(np.float32)
    return refined


def decode_simcc(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    *,
    out_w: int,
    out_h: int,
    split_ratio: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    sx = np.asarray(simcc_x)
    sy = np.asarray(simcc_y)
    if sx.ndim == 3:
        sx = sx[0]
    if sy.ndim == 3:
        sy = sy[0]
    k = sx.shape[0]
    ix = np.argmax(sx, axis=-1)
    iy = np.argmax(sy, axis=-1)
    vx = sx[np.arange(k), ix]
    vy = sy[np.arange(k), iy]
    scores = 0.5 * (vx + vy)
    invalid = (vx <= 0.0) | (vy <= 0.0) | ~np.isfinite(scores)
    fx = _subpixel_simcc(sx, ix)
    fy = _subpixel_simcc(sy, iy)
    pts = np.stack([fx / split_ratio, fy / split_ratio], axis=-1)
    pts[:, 0] = (
        pts[:, 0] / float(out_w) * float(scale[0]) + float(center[0]) - 0.5 * float(scale[0])
    )
    pts[:, 1] = (
        pts[:, 1] / float(out_h) * float(scale[1]) + float(center[1]) - 0.5 * float(scale[1])
    )
    scores = np.where(invalid, 0.0, np.clip(scores, 0.0, 1.0)).astype(np.float32)
    return pts, scores


def select_person_box(
    out0: np.ndarray,
    out1: np.ndarray,
    *,
    ratio: float,
    frame_w: int,
    frame_h: int,
    min_conf: float,
    prev_box: np.ndarray | None = None,
) -> np.ndarray | None:
    a0, a1 = np.asarray(out0), np.asarray(out1)
    if a0.ndim in (2, 3) and a0.shape[-1] == 5 and a1.ndim in (1, 2):
        dets, labels = (a0[0] if a0.ndim == 3 else a0), (a1[0] if a1.ndim == 2 else a1)
        mask = (labels == 0) & np.isfinite(dets[:, :5]).all(axis=1) & (dets[:, 4] >= min_conf)
        if not mask.any():
            return None
        boxes, scores = dets[mask, :4], dets[mask, 4]
    elif a1.ndim in (2, 3) and a1.shape[-1] == 5 and a0.ndim in (1, 2):
        return select_person_box(
            a1,
            a0,
            ratio=ratio,
            frame_w=frame_w,
            frame_h=frame_h,
            min_conf=min_conf,
            prev_box=prev_box,
        )
    elif a0.ndim in (2, 3) and a0.shape[-1] == 4 and a1.ndim in (1, 2, 3):
        b = a0[0] if a0.ndim == 3 else a0
        s_raw = a1[0] if a1.ndim == 3 else a1
        s = s_raw[:, 0] if s_raw.ndim == 2 else s_raw.reshape(-1)
        if b.shape[0] != s.shape[0]:
            return None
        mask = np.isfinite(s) & (s >= min_conf) & np.isfinite(b).all(axis=1)
        if not mask.any():
            return None
        boxes, scores = b[mask], s[mask]
    else:
        return None

    inv = 1.0 / max(float(ratio), 1e-6)
    scaled = boxes.astype(np.float32) * inv
    x1 = np.clip(scaled[:, 0], 0.0, float(frame_w))
    y1 = np.clip(scaled[:, 1], 0.0, float(frame_h))
    x2 = np.clip(scaled[:, 2], 0.0, float(frame_w))
    y2 = np.clip(scaled[:, 3], 0.0, float(frame_h))
    valid = (x2 > x1 + 2.0) & (y2 > y1 + 2.0)
    if not valid.any():
        return None
    x1, y1, x2, y2, sc = x1[valid], y1[valid], x2[valid], y2[valid], scores[valid]

    if prev_box is not None:
        px1, py1, px2, py2 = (float(v) for v in prev_box)
        inter = np.maximum(0.0, np.minimum(x2, px2) - np.maximum(x1, px1)) * np.maximum(
            0.0, np.minimum(y2, py2) - np.maximum(y1, py1)
        )
        denom = (x2 - x1) * (y2 - y1) + max(0.0, px2 - px1) * max(0.0, py2 - py1) - inter
        ious = np.where(denom > 1e-6, inter / np.maximum(denom, 1e-6), 0.0)
        overlap = ious >= 0.15
        if overlap.any():
            idx = np.flatnonzero(overlap)
            # Prefer high-IoU continuity over a brief higher-confidence passerby.
            combined = 0.7 * ious[idx] + 0.3 * sc[idx]
            best = int(idx[int(np.argmax(combined))])
            return np.array([x1[best], y1[best], x2[best], y2[best]], dtype=np.float32)

    best = int(np.argmax(sc))
    return np.array([x1[best], y1[best], x2[best], y2[best]], dtype=np.float32)


def propagate_track_box(
    pts_px: np.ndarray,
    scores: np.ndarray,
    *,
    frame_w: int,
    frame_h: int,
    prev_box: np.ndarray | None = None,
    min_score: float = 0.30,
    min_points: int = 5,
    pad: float = 0.20,
) -> np.ndarray | None:
    good = (
        np.isfinite(scores)
        & (scores >= min_score)
        & np.isfinite(pts_px[:, 0])
        & np.isfinite(pts_px[:, 1])
    )
    if int(good.sum()) < min_points:
        return None
    gx, gy = pts_px[good, 0], pts_px[good, 1]
    x1, x2 = float(gx.min()), float(gx.max())
    y1, y2 = float(gy.min()), float(gy.max())
    margin = pad * max(x2 - x1, y2 - y1, 1.0)
    bx1, by1, bx2, by2 = x1 - margin, y1 - margin, x2 + margin, y2 + margin
    if prev_box is not None:
        min_w = max(48.0, 0.75 * float(prev_box[2] - prev_box[0]))
        min_h = max(48.0, 0.75 * float(prev_box[3] - prev_box[1]))
        cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        bw, bh = max(bx2 - bx1, min_w), max(by2 - by1, min_h)
        bx1, bx2 = cx - 0.5 * bw, cx + 0.5 * bw
        by1, by2 = cy - 0.5 * bh, cy + 0.5 * bh
    bx1, by1 = max(0.0, bx1), max(0.0, by1)
    bx2, by2 = min(float(frame_w), bx2), min(float(frame_h), by2)
    if bx2 <= bx1 + 2.0 or by2 <= by1 + 2.0:
        return None
    return np.array([bx1, by1, bx2, by2], dtype=np.float32)


class RTMPoseEstimator(PoseEstimator):
    """Box-propagated YOLOX + RTMPose estimator (default Apache-2.0 CPU stack)."""

    default_min_joint_score: float = 0.35

    def __init__(
        self,
        *,
        preset: str = "balanced",
        runtime: str = "onnxruntime",
        cpu_threads: int = 4,
        confidence: float = 0.35,
        redetect_frames: int = 15,
        models_dir: str | Path = "models",
        detector_onnx: str | Path | None = None,
        pose_onnx: str | Path | None = None,
        det_size: tuple[int, int] | None = None,
        pose_size: tuple[int, int] | None = None,
        openvino_precision: str = "fp16",
        auto_download: bool = True,
    ) -> None:
        raw_preset = str(preset).lower()
        resolved_preset = _RTMPOSE_PRESET_ALIASES.get(raw_preset, raw_preset)
        spec = RTMPOSE_PRESETS.get(resolved_preset)
        if spec is None and (not detector_onnx or not pose_onnx):
            raise ValueError(
                f"Unknown rtmpose preset {preset!r}; choose from {sorted(RTMPOSE_PRESETS)}"
            )

        # Fail fast if runtime isn't installed before downloading ~50 MB of models.
        ensure_runtime_available(runtime)

        mdir = Path(models_dir)
        det_path = Path(detector_onnx).expanduser() if detector_onnx else mdir / spec.det_filename
        pose_path = Path(pose_onnx).expanduser() if pose_onnx else mdir / spec.pose_filename
        if auto_download and spec is not None:
            # Never download a preset ONNX on top of an explicitly configured custom path.
            if not detector_onnx and not det_path.is_file():
                ensure_onnx_from_zip(spec.det_url, det_path)
            if not pose_onnx and not pose_path.is_file():
                ensure_onnx_from_zip(spec.pose_url, pose_path)
        if not det_path.is_file() or not pose_path.is_file():
            raise FileNotFoundError(
                f"Missing RTMPose ONNX model(s): detector={det_path}, pose={pose_path}."
            )

        self._preset = resolved_preset
        self._runtime = runtime
        self._conf = float(confidence)
        self._redetect_frames = max(1, int(redetect_frames))
        self._det_w, self._det_h = det_size or (spec.det_size if spec else (416, 416))
        self._pose_w, self._pose_h = pose_size or (spec.pose_size if spec else (192, 256))
        self._pose_mean, self._pose_std, self._pose_to_rgb = _read_pose_preprocess(pose_path)

        self._det = OnnxRunner(
            det_path,
            runtime=runtime,
            cpu_threads=cpu_threads,
            input_shape=(1, 3, self._det_h, self._det_w),
            openvino_precision=openvino_precision,
        )
        self._pose = OnnxRunner(
            pose_path,
            runtime=runtime,
            cpu_threads=cpu_threads,
            input_shape=(1, 3, self._pose_h, self._pose_w),
            openvino_precision=openvino_precision,
        )
        self._track_box: np.ndarray | None = None
        self._track_size: tuple[int, int] | None = None
        self._since_det = 0
        self._last_time_s: float | None = None

    def reset(self) -> None:
        self._track_box = None
        self._track_size = None
        self._since_det = 0
        self._last_time_s = None

    def _run_detector(self, bgr: np.ndarray, prev_box: np.ndarray | None) -> np.ndarray | None:
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        ratio = min(self._det_h / float(h), self._det_w / float(w))
        nw, nh = min(self._det_w, max(1, int(w * ratio))), min(self._det_h, max(1, int(h * ratio)))
        padded = np.full((self._det_h, self._det_w, 3), 114, dtype=np.uint8)
        padded[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        inp = np.ascontiguousarray(padded.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        outs = self._det.run(inp)
        if len(outs) < 2:
            return None
        return select_person_box(
            outs[0],
            outs[1],
            ratio=ratio,
            frame_w=w,
            frame_h=h,
            min_conf=self._conf,
            prev_box=prev_box,
        )

    def _run_pose(self, bgr: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        crop, center, scale = warp_affine_top_down(bgr, box, out_w=self._pose_w, out_h=self._pose_h)
        if self._pose_to_rgb:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        inp = np.ascontiguousarray(
            ((crop.astype(np.float32) - self._pose_mean) / self._pose_std).transpose(2, 0, 1)[
                None, ...
            ],
            dtype=np.float32,
        )
        outs = self._pose.run(inp)
        sx, sy = outs[0], outs[1]
        names = [n.lower() for n in self._pose.output_names[:2]]
        if len(names) == 2 and "simcc_y" in names[0] and "simcc_x" in names[1]:
            sx, sy = sy, sx
        elif (
            self._pose_w != self._pose_h
            and sx.shape[-1] == self._pose_h * 2
            and sy.shape[-1] == self._pose_w * 2
        ):
            sx, sy = sy, sx
        return decode_simcc(sx, sy, center, scale, out_w=self._pose_w, out_h=self._pose_h)

    def detect(self, bgr_frame: np.ndarray, *, time_s: float, frame_index: int = 0) -> PoseSample:
        h, w = int(bgr_frame.shape[0]), int(bgr_frame.shape[1])
        aspect = float(w) / float(h) if h > 0 else 1.0
        ts = float(time_s)
        if self._track_size != (w, h) or (
            self._last_time_s is not None
            and (ts < self._last_time_s or ts - self._last_time_s > 1.5)
        ):
            self.reset()
        self._track_size = (w, h)
        self._last_time_s = ts

        need_det = self._track_box is None or self._since_det >= self._redetect_frames
        if need_det:
            box = self._run_detector(bgr_frame, self._track_box)
            self._since_det = 0
            if box is None:
                self._track_box = None
                return PoseSample.empty(time_s=ts, frame_index=frame_index, aspect_ratio=aspect)
        else:
            box = self._track_box
            self._since_det += 1

        pts_px, scores = self._run_pose(bgr_frame, box)
        self._track_box = propagate_track_box(pts_px, scores, frame_w=w, frame_h=h, prev_box=box)
        if int((scores >= 0.30).sum()) < 3:
            return PoseSample.empty(time_s=ts, frame_index=frame_index, aspect_ratio=aspect)

        kps, scs = sanitize_keypoints(
            pts_px[:17, 0] / float(w), pts_px[:17, 1] / float(h), scores[:17]
        )
        return PoseSample(
            time_s=ts,
            keypoints=kps,
            scores=scs,
            frame_index=frame_index,
            detected=True,
            aspect_ratio=aspect,
        )

    def info(self) -> dict[str, Any]:
        return {
            "backend": "rtmpose",
            "preset": self._preset,
            "runtime": self._runtime,
            "to_rgb": self._pose_to_rgb,
            "min_joint_score": self.default_min_joint_score,
        }
