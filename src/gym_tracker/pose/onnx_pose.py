"""Generic single-stage COCO-17 ONNX pose estimator (YOLO-pose and RTMO exports).

Supports:
  - Single-tensor YOLO-pose: ``(1, 56, N)``, ``(1, N, 56)``, or ``(1, N, 57)``
  - Two-tensor RTMO: ``dets (1, N, 5)`` + ``keypoints (1, N, 17, 3)``
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from gym_tracker.models import PoseSample
from gym_tracker.pose.base import PoseEstimator
from gym_tracker.pose.runtime import OnnxRunner, sanitize_keypoints


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(aa + ab - inter, 1e-6)


def _select_best_index(
    confs: np.ndarray,
    boxes_xyxy: np.ndarray | None,
    *,
    min_conf: float,
    prev_box: np.ndarray | None,
) -> int | None:
    valid = np.nonzero(np.isfinite(confs) & (confs >= min_conf))[0]
    if valid.size == 0:
        return None
    if prev_box is not None and boxes_xyxy is not None:
        best_i: int | None = None
        best_score = -1.0
        for idx in valid:
            box = boxes_xyxy[int(idx)]
            if not np.all(np.isfinite(box)):
                continue
            iou = _box_iou_xyxy(box, prev_box)
            if iou >= 0.15:
                # Favor persistent tracked lifter over a brief higher-confidence passerby.
                score = 0.7 * iou + 0.3 * float(confs[int(idx)])
                if score > best_score:
                    best_score = score
                    best_i = int(idx)
        if best_i is not None:
            return best_i
    best_pos = int(np.argmax(confs[valid]))
    return int(valid[best_pos])


_sanitize_kps = sanitize_keypoints


def _decode_with_box(
    outputs: list[np.ndarray] | np.ndarray,
    *,
    ratio: float,
    pad_x: float,
    pad_y: float,
    frame_w: int,
    frame_h: int,
    min_conf: float,
    prev_box: np.ndarray | None = None,
) -> tuple[tuple[tuple[float, float], ...], tuple[float, ...], np.ndarray | None] | None:
    outs = outputs if isinstance(outputs, list) else [outputs]
    if not outs:
        return None
    inv = 1.0 / max(float(ratio), 1e-6)

    # RTMO two-tensor layout: dets (1, N, 5) + keypoints (1, N, 17, 3) in either order.
    if len(outs) >= 2:
        a0, a1 = np.asarray(outs[0], dtype=np.float32), np.asarray(outs[1], dtype=np.float32)
        d0 = a0[0] if a0.ndim == 3 else a0
        d1 = a1[0] if a1.ndim == 4 else a1
        dets: np.ndarray | None = None
        kps_all: np.ndarray | None = None
        if d0.ndim == 2 and d0.shape[-1] == 5 and d1.ndim == 3 and d1.shape[-2:] == (17, 3):
            dets, kps_all = d0, d1
        else:
            r0 = a1[0] if a1.ndim == 3 else a1
            r1 = a0[0] if a0.ndim == 4 else a0
            if r0.ndim == 2 and r0.shape[-1] == 5 and r1.ndim == 3 and r1.shape[-2:] == (17, 3):
                dets, kps_all = r0, r1
        if dets is not None and kps_all is not None:
            if dets.shape[0] == 0:
                return None
            boxes = dets[:, :4].copy()
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) * inv
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) * inv
            best_i = _select_best_index(dets[:, 4], boxes, min_conf=min_conf, prev_box=prev_box)
            if best_i is None:
                return None
            kp_flat = kps_all[best_i]
            xs = (kp_flat[:, 0] - pad_x) * inv / float(frame_w)
            ys = (kp_flat[:, 1] - pad_y) * inv / float(frame_h)
            kps, scs = _sanitize_kps(xs, ys, kp_flat[:, 2])
            return kps, scs, boxes[best_i]

    arr = np.asarray(outs[0], dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise RuntimeError(f"Unsupported single-stage pose output shape: {arr.shape}")
    if arr.shape[0] in (56, 57) and arr.shape[1] not in (56, 57):
        arr = arr.T
    if arr.shape[1] not in (56, 57):
        raise RuntimeError(
            f"Unsupported single-stage pose layout {arr.shape}; expected (*, 56/57) or RTMO (dets, keypoints)"
        )
    if arr.shape[0] == 0:
        return None

    kp_start = 5 if arr.shape[1] == 56 else 6
    confs = arr[:, 4]
    cx, cy, bw, bh = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    if arr.shape[1] == 56:
        boxes = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)
    else:
        boxes = arr[:, :4].copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) * inv
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) * inv
    best_i = _select_best_index(confs, boxes, min_conf=min_conf, prev_box=prev_box)
    if best_i is None:
        return None
    kp_flat = arr[best_i, kp_start : kp_start + 51].reshape(17, 3)
    xs = (kp_flat[:, 0] - pad_x) * inv / float(frame_w)
    ys = (kp_flat[:, 1] - pad_y) * inv / float(frame_h)
    kps, scs = _sanitize_kps(xs, ys, kp_flat[:, 2])
    return kps, scs, boxes[best_i]


def decode_single_stage_pose(
    outputs: list[np.ndarray] | np.ndarray,
    *,
    ratio: float,
    pad_x: float,
    pad_y: float,
    frame_w: int,
    frame_h: int,
    min_conf: float,
) -> tuple[tuple[tuple[float, float], ...], tuple[float, ...]] | None:
    """Decode the highest-confidence COCO-17 person from YOLO-pose or RTMO outputs."""
    res = _decode_with_box(
        outputs,
        ratio=ratio,
        pad_x=pad_x,
        pad_y=pad_y,
        frame_w=frame_w,
        frame_h=frame_h,
        min_conf=min_conf,
    )
    return (res[0], res[1]) if res is not None else None


class OnnxSingleStagePoseEstimator(PoseEstimator):
    """Bring-your-own single-stage COCO-17 ONNX model (YOLO-pose or RTMO)."""

    default_min_joint_score: float = 0.35

    def __init__(
        self,
        *,
        pose_onnx: str | Path | None = None,
        runtime: str = "onnxruntime",
        cpu_threads: int = 4,
        confidence: float = 0.35,
        layout: str = "yolo",
        input_size: tuple[int, int] = (640, 640),
        rgb: bool | None = None,
        normalize_01: bool | None = None,
        center_pad: bool | None = None,
        openvino_precision: str = "fp16",
    ) -> None:
        if not pose_onnx:
            raise ValueError(
                "onnx_pose backend requires pose_onnx: path/to/model.onnx in config/gym.yaml"
            )
        layout_norm = str(layout).lower()
        if layout_norm not in ("yolo", "rtmo"):
            raise ValueError(f"onnx_pose layout must be 'yolo' or 'rtmo', got {layout!r}")
        path = Path(pose_onnx).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"ONNX pose model not found: {path}")
        self._path = path
        self._runtime = runtime
        self._layout = layout_norm
        self._conf = float(confidence)
        self._in_w, self._in_h = int(input_size[0]), int(input_size[1])
        is_rtmo = layout_norm == "rtmo"
        self._rgb = (not is_rtmo) if rgb is None else bool(rgb)
        self._norm = (not is_rtmo) if normalize_01 is None else bool(normalize_01)
        self._center_pad = (not is_rtmo) if center_pad is None else bool(center_pad)
        self._prev_box: np.ndarray | None = None
        self._track_size: tuple[int, int] | None = None
        self._last_time_s: float | None = None
        self._runner = OnnxRunner(
            path,
            runtime=runtime,
            cpu_threads=cpu_threads,
            input_shape=(1, 3, self._in_h, self._in_w),
            openvino_precision=openvino_precision,
        )

    def reset(self) -> None:
        self._prev_box = None
        self._track_size = None
        self._last_time_s = None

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
        ratio = min(self._in_w / float(w), self._in_h / float(h))
        nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
        pad_x = (self._in_w - nw) // 2 if self._center_pad else 0
        pad_y = (self._in_h - nh) // 2 if self._center_pad else 0
        canvas = np.full((self._in_h, self._in_w, 3), 114, dtype=np.uint8)
        resized = cv2.resize(bgr_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if self._rgb:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        inp = canvas.astype(np.float32)
        if self._norm:
            inp /= 255.0
        inp = np.ascontiguousarray(inp.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        outs = self._runner.run(inp)
        decoded = _decode_with_box(
            outs,
            ratio=ratio,
            pad_x=float(pad_x),
            pad_y=float(pad_y),
            frame_w=w,
            frame_h=h,
            min_conf=self._conf,
            prev_box=self._prev_box,
        )
        if decoded is None:
            self._prev_box = None
            return PoseSample.empty(time_s=time_s, frame_index=frame_index, aspect_ratio=aspect)
        self._prev_box = decoded[2]
        return PoseSample(
            time_s=float(time_s),
            keypoints=decoded[0],
            scores=decoded[1],
            frame_index=frame_index,
            detected=True,
            aspect_ratio=aspect,
        )

    def info(self) -> dict[str, Any]:
        return {
            "backend": "onnx_pose",
            "layout": self._layout,
            "model": self._path.name,
            "runtime": self._runtime,
            "min_joint_score": self.default_min_joint_score,
        }
