"""Pluggable pose estimator interface so users can swap models for any hardware."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from gym_tracker.models import PoseSample


class PoseEstimator(ABC):
    """Uniform COCO-17 pose estimator contract.

    To add a custom backend (TensorRT, CoreML, Hailo, RKNN, ViTPose, etc.):
    1. Subclass ``PoseEstimator`` and implement ``detect(...)`` returning a ``PoseSample``
       with 17 normalized ``(x, y)`` coordinates in ``[0, 1]`` (``y`` downward), ``scores``,
       and ``aspect_ratio = frame_w / frame_h``.
    2. Set ``pose.backend: "your_module:YourEstimator"`` in ``config/gym.yaml``.
    """

    default_min_joint_score: float = 0.35

    @abstractmethod
    def detect(
        self,
        bgr_frame: np.ndarray,
        *,
        time_s: float,
        frame_index: int = 0,
    ) -> PoseSample:
        """Run pose estimation on one BGR frame and return a normalized COCO-17 sample."""

    def reset(self) -> None:  # noqa: B027
        """Clear any temporal tracking state between clips or sessions."""

    def info(self) -> dict[str, Any]:
        """Return diagnostic metadata surfaced in ``/api/state`` and calibration traces."""
        return {"backend": type(self).__name__, "min_joint_score": self.default_min_joint_score}

    def close(self) -> None:  # noqa: B027
        """Release any background threads or runtime resources."""


class MockPoseEstimator(PoseEstimator):
    """Zero-ML synthetic pose estimator for UI testing and headless development."""

    def __init__(self, *, cadence_hz: float = 0.5) -> None:
        self._cadence_hz = float(cadence_hz)

    def detect(self, bgr_frame: np.ndarray, *, time_s: float, frame_index: int = 0) -> PoseSample:
        h, w = int(bgr_frame.shape[0]), int(bgr_frame.shape[1])
        aspect = float(w) / float(h) if h > 0 else 1.0
        phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * self._cadence_hz * float(time_s)))
        drop = 0.14 * phase
        sh_y = 0.30 + drop
        hip_y = 0.56 + drop
        knee_y = 0.74 + 0.04 * phase
        ankle_y = 0.90
        wrist_y = sh_y + 0.02
        kps = (
            (0.50, sh_y - 0.10),
            (0.49, sh_y - 0.11),
            (0.51, sh_y - 0.11),
            (0.47, sh_y - 0.10),
            (0.53, sh_y - 0.10),
            (0.42, sh_y),
            (0.58, sh_y),
            (0.36, sh_y + 0.06),
            (0.64, sh_y + 0.06),
            (0.35, wrist_y),
            (0.65, wrist_y),
            (0.44, hip_y),
            (0.56, hip_y),
            (0.43, knee_y),
            (0.57, knee_y),
            (0.43, ankle_y),
            (0.57, ankle_y),
        )
        return PoseSample(
            time_s=float(time_s),
            keypoints=kps,
            scores=tuple(0.95 for _ in range(17)),
            frame_index=int(frame_index),
            detected=True,
            aspect_ratio=aspect,
        )

    def info(self) -> dict[str, Any]:
        return {
            "backend": "mock",
            "cadence_hz": self._cadence_hz,
            "min_joint_score": self.default_min_joint_score,
        }
