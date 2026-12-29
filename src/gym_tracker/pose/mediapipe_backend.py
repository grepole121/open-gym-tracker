"""Optional MediaPipe Pose Landmarker backend (Apache-2.0) for weak CPUs / laptops."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from gym_tracker.models import PoseSample
from gym_tracker.pose.base import PoseEstimator
from gym_tracker.pose.runtime import download_file_atomic, download_lock_for, sanitize_keypoints

_MP_TO_COCO17: tuple[int, ...] = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)

_TASK_URLS: dict[str, str] = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

_PRESET_ALIASES: dict[str, str] = {
    "lightweight": "lite",
    "balanced": "full",
    "performance": "heavy",
}


def _ensure_task_model(preset: str, models_dir: Path) -> Path:
    resolved = _PRESET_ALIASES.get(str(preset).lower(), str(preset).lower())
    url = _TASK_URLS.get(resolved)
    if url is None:
        raise ValueError(f"Unknown mediapipe preset {preset!r}; choose from {sorted(_TASK_URLS)}")
    target = models_dir / f"pose_landmarker_{resolved}.task"
    with download_lock_for(target):
        if target.is_file():
            return target
        return download_file_atomic(url, target)


class MediaPipePoseEstimator(PoseEstimator):
    """Lightweight single-person CPU pose estimator backed by MediaPipe."""

    default_min_joint_score: float = 0.50

    def __init__(
        self,
        *,
        preset: str = "full",
        confidence: float = 0.35,
        models_dir: str | Path = "models",
        auto_download: bool = True,
    ) -> None:
        try:
            mp = import_module("mediapipe")
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                'mediapipe is not installed. Run: pip install "open-gym-tracker[mediapipe]" '
                '(or pip install -e ".[mediapipe]" from a source checkout)'
            ) from exc
        self._mp = mp
        raw_preset = str(preset).lower()
        self._preset = _PRESET_ALIASES.get(raw_preset, raw_preset)
        self._conf = float(confidence)
        self._model_path: Path | None = None
        self._landmarker: Any = None
        self._legacy: Any = None
        self._last_ts_ms = -1

        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
            model_path = Path(models_dir) / f"pose_landmarker_{self._preset}.task"
            if auto_download:
                model_path = _ensure_task_model(self._preset, Path(models_dir))
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing MediaPipe task model: {model_path}")
            self._model_path = model_path
            self._init_tasks_landmarker()
        elif hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            self._init_legacy()
        else:
            raise RuntimeError(
                "Installed mediapipe package exposes neither tasks.vision nor solutions.pose"
            )

    def _init_tasks_landmarker(self) -> None:
        assert self._model_path is not None
        mp = self._mp
        base_opts = mp.tasks.BaseOptions(model_asset_path=str(self._model_path))
        opts = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self._conf,
            min_pose_presence_confidence=self._conf,
            min_tracking_confidence=self._conf,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(opts)
        self._last_ts_ms = -1

    def _init_legacy(self) -> None:
        complexity = {"lite": 0, "full": 1, "heavy": 2}.get(self._preset, 1)
        self._legacy = self._mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=complexity,
            smooth_landmarks=True,
            min_detection_confidence=self._conf,
            min_tracking_confidence=self._conf,
        )

    def detect(self, bgr_frame: np.ndarray, *, time_s: float, frame_index: int = 0) -> PoseSample:
        h, w = int(bgr_frame.shape[0]), int(bgr_frame.shape[1])
        aspect = float(w) / float(h) if h > 0 else 1.0
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        if self._landmarker is not None:
            raw_ms = round(float(time_s) * 1000.0)
            if self._last_ts_ms >= 0 and raw_ms < self._last_ts_ms:
                # Reset MediaPipe's temporal tracker on backwards timestamp jumps (e.g. looping MP4).
                self.reset()
            ts_ms = max(self._last_ts_ms + 1, raw_ms)
            self._last_ts_ms = ts_ms
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect_for_video(img, ts_ms)
            if not res.pose_landmarks:
                return PoseSample.empty(time_s=time_s, frame_index=frame_index, aspect_ratio=aspect)
            lms = res.pose_landmarks[0]
        else:
            res = self._legacy.process(rgb)
            if res.pose_landmarks is None:
                return PoseSample.empty(time_s=time_s, frame_index=frame_index, aspect_ratio=aspect)
            lms = res.pose_landmarks.landmark

        xs = [lms[i].x for i in _MP_TO_COCO17]
        ys = [lms[i].y for i in _MP_TO_COCO17]
        vs = [float(getattr(lms[i], "visibility", 0.0) or 0.0) for i in _MP_TO_COCO17]
        kps, scs = sanitize_keypoints(xs, ys, vs)
        return PoseSample(
            time_s=float(time_s),
            keypoints=kps,
            scores=scs,
            frame_index=frame_index,
            detected=True,
            aspect_ratio=aspect,
        )

    def reset(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._init_tasks_landmarker()
        elif self._legacy is not None:
            try:
                self._legacy.close()
            except Exception:
                pass
            self._init_legacy()
        else:
            self._last_ts_ms = -1

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            finally:
                self._landmarker = None
        if self._legacy is not None:
            try:
                self._legacy.close()
            finally:
                self._legacy = None

    def info(self) -> dict[str, Any]:
        return {
            "backend": "mediapipe",
            "preset": self._preset,
            "min_joint_score": self.default_min_joint_score,
        }
