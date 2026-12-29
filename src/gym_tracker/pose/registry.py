"""Factory for pluggable pose backends (built-ins + ``module:Class`` user plugins)."""

from __future__ import annotations

import inspect
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from gym_tracker.pose.base import MockPoseEstimator, PoseEstimator
from gym_tracker.pose.mediapipe_backend import MediaPipePoseEstimator
from gym_tracker.pose.onnx_pose import OnnxSingleStagePoseEstimator
from gym_tracker.pose.rtmpose import RTMPoseEstimator

BUILTIN_BACKENDS: dict[str, type[PoseEstimator]] = {
    "rtmpose": RTMPoseEstimator,
    "mediapipe": MediaPipePoseEstimator,
    "onnx_pose": OnnxSingleStagePoseEstimator,
    "mock": MockPoseEstimator,
}


def _accepted_kwargs(cls: type[PoseEstimator], kwargs: dict[str, Any]) -> dict[str, Any]:
    if cls.__init__ is object.__init__:
        return {}
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    allowed = {
        name
        for name, p in sig.parameters.items()
        if name != "self"
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {k: v for k, v in kwargs.items() if k in allowed}


def _ensure_plugin_import_paths(extra_dir: Path | None = None) -> None:
    for candidate in (extra_dir, Path.cwd()):
        if candidate is not None and candidate.is_dir():
            s = str(candidate.resolve())
            if s not in sys.path:
                sys.path.append(s)


def create_pose_estimator(
    pose_cfg: dict[str, Any],
    *,
    models_dir: str | Path = "models",
    plugin_dir: Path | None = None,
) -> PoseEstimator:
    """Instantiate a configured pose estimator by short name or ``module.path:ClassName``."""
    if isinstance(pose_cfg.get("pose"), dict) and "backend" not in pose_cfg:
        if models_dir == "models" and isinstance(pose_cfg.get("storage"), dict):
            models_dir = pose_cfg["storage"].get("models_dir", models_dir)
        pose_cfg = pose_cfg["pose"]
    backend = str(pose_cfg.get("backend") or "rtmpose").strip()
    kwargs = {
        k: v
        for k, v in pose_cfg.items()
        if k not in {"backend", "min_joint_score"} and v is not None
    }
    kwargs.setdefault("models_dir", str(models_dir))

    if backend in BUILTIN_BACKENDS:
        cls = BUILTIN_BACKENDS[backend]
        return cls(**_accepted_kwargs(cls, kwargs))

    if ":" in backend:
        _ensure_plugin_import_paths(plugin_dir)
        mod_name, cls_name = backend.split(":", 1)
        mod = import_module(mod_name)
        cls = getattr(mod, cls_name)
        if not (isinstance(cls, type) and issubclass(cls, PoseEstimator)):
            raise TypeError(f"{backend!r} must be a PoseEstimator subclass")
        return cls(**_accepted_kwargs(cls, kwargs))

    raise ValueError(
        f"Unknown pose backend {backend!r}. Built-ins: {sorted(BUILTIN_BACKENDS)}, "
        "or pass 'your_module:YourPoseEstimator'."
    )
