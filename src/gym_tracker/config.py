"""Configuration loading, strict Pydantic validation, deterministic root resolution, and atomic saves."""

from __future__ import annotations

import os
import re
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from gym_tracker.models import (
    VALID_BAR_MODES,
    VALID_BAR_POLARITIES,
    DetectorParams,
    ExerciseSpec,
    PostureSpec,
    validate_bar_roi,
    validate_lift_zone_x,
)

DEFAULT_CONFIG_DIR = Path("config")
BUNDLED_DEFAULTS_DIR = Path(__file__).resolve().parent / "defaults"
_YAML_LOCK = threading.RLock()
_URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s@]+@")


def sanitize_config_error(exc: Exception) -> str:
    """Format YAML/Pydantic config errors cleanly without leaking credentials or raw secrets."""
    if isinstance(exc, yaml.YAMLError):
        mark = getattr(exc, "problem_mark", None)
        if mark is not None:
            return f"Invalid YAML syntax in config (line {mark.line + 1}, col {mark.column + 1})"
        return "Invalid YAML syntax in config file"
    if isinstance(exc, ValidationError):
        parts: list[str] = []
        for err in exc.errors()[:5]:
            loc = ".".join(str(p) for p in err.get("loc") or ())
            msg = _URL_CRED_RE.sub(r"\1", str(err.get("msg") or "invalid value"))
            if "auth_token" in loc.lower():
                msg = "invalid auth_token value"
            parts.append(f"{loc}: {msg}" if loc else msg)
        return "Invalid config: " + "; ".join(parts)
    msg = _URL_CRED_RE.sub(r"\1", str(exc)).splitlines()[0][:240]
    if "auth_token" in msg.lower():
        return "Invalid server.auth_token setting in config"
    return msg


_LOCAL_TOP_KEYS = frozenset(
    {"exercises", "server", "storage", "camera", "units", "pose", "routines"}
)
_BUILTIN_BACKENDS = frozenset({"rtmpose", "mediapipe", "onnx_pose", "mock"})
_BUILTIN_POSE_KEYS = frozenset(
    {
        "backend",
        "preset",
        "runtime",
        "cpu_threads",
        "confidence",
        "min_joint_score",
        "redetect_frames",
        "detector_onnx",
        "pose_onnx",
        "det_size",
        "pose_size",
        "input_size",
        "layout",
        "rgb",
        "normalize_01",
        "center_pad",
        "openvino_precision",
        "auto_download",
    }
)


class _StrictBase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ServerConfig(_StrictBase):
    host: str = "127.0.0.1"
    port: Annotated[int, Field(ge=1, le=65535)] = 8080
    auth_token: str | None = None
    allowed_hosts: list[str] = Field(default_factory=list)


class StorageConfig(_StrictBase):
    db_path: str = "data/gym.sqlite3"
    calibration_dir: str = "calibration"
    models_dir: str = "models"


class CameraConfig(_StrictBase):
    source: int | str = 0
    width: Annotated[int, Field(ge=16)] = 1280
    height: Annotated[int, Field(ge=16)] = 720
    fps: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 30.0
    rotate: Literal[0, 90, 180, 270] = 0
    pose_hz: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 10.0

    @field_validator("source", mode="before")
    @classmethod
    def _coerce_digit_source(cls, v: Any) -> int | str:
        if isinstance(v, bool):
            raise ValueError("camera.source cannot be a boolean")
        if isinstance(v, str) and v.strip().isdigit():
            return int(v.strip())
        return v


class UnitsConfig(_StrictBase):
    weight: Literal["kg", "lb"] = "kg"
    weight_step: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 2.5


class RoutineItemConfig(_StrictBase):
    exercise_id: str
    sets: Annotated[int, Field(ge=1, le=30)] = 3
    target_reps: Annotated[int, Field(ge=0, le=500)] = 8
    target_weight: Annotated[
        float | None, Field(default=None, ge=0.0, le=2000.0, allow_inf_nan=False)
    ] = None
    rest_s: Annotated[int | None, Field(default=None, ge=0, le=3600)] = None


class RoutineConfig(_StrictBase):
    name: str
    items: list[RoutineItemConfig] = Field(min_length=1)


class GymConfigModel(_StrictBase):
    server: ServerConfig = Field(default_factory=ServerConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    units: UnitsConfig = Field(default_factory=UnitsConfig)
    pose: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AppPaths:
    """Single deterministic root resolution shared by config, DB, models, clips, and local.yaml."""

    base_dir: Path
    config_dir: Path
    gym_yaml: Path
    exercises_yaml: Path
    local_yaml: Path
    using_bundled_defaults: bool


def _default_user_home() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "open-gym-tracker"
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg) if xdg else Path.home() / ".local" / "share") / "open-gym-tracker"


def _is_default_config_arg(config_dir: Path) -> bool:
    return not config_dir.is_absolute() and config_dir == DEFAULT_CONFIG_DIR


def resolve_app_paths(config_dir: Path | str = DEFAULT_CONFIG_DIR) -> AppPaths:
    """Deterministically resolve the app root and local.yaml so saving overrides never shifts roots.

    Precedence:
    1. Explicit ``--config-dir <dir>`` (anything other than default relative ``config``):
       root is ``config_dir.resolve().parent``, local overrides in ``config_dir/local.yaml``.
    2. Repo checkout mode (default ``./config/gym.yaml`` or ``./config/exercises.yaml`` exists):
       root is CWD, local overrides in ``./config/local.yaml``.
    3. Installed package / wheel mode (no tracked YAML in CWD):
       root is ``$GYM_TRACKER_HOME`` if set, else per-user data dir (``~/.local/share/open-gym-tracker``).
       Creating ``<root>/config/local.yaml`` never hijacks root on restart.
    """
    config_dir = Path(config_dir)
    if not _is_default_config_arg(config_dir):
        cfg_abs = config_dir.expanduser().resolve()
        gym_p = cfg_abs / "gym.yaml"
        ex_p = cfg_abs / "exercises.yaml"
        return AppPaths(
            base_dir=cfg_abs.parent,
            config_dir=cfg_abs,
            gym_yaml=gym_p if gym_p.is_file() else (BUNDLED_DEFAULTS_DIR / "gym.yaml"),
            exercises_yaml=ex_p if ex_p.is_file() else (BUNDLED_DEFAULTS_DIR / "exercises.yaml"),
            local_yaml=cfg_abs / "local.yaml",
            using_bundled_defaults=not (gym_p.is_file() or ex_p.is_file()),
        )

    cwd_cfg = (Path.cwd() / DEFAULT_CONFIG_DIR).resolve()
    if (cwd_cfg / "gym.yaml").is_file() or (cwd_cfg / "exercises.yaml").is_file():
        return AppPaths(
            base_dir=cwd_cfg.parent,
            config_dir=cwd_cfg,
            gym_yaml=(
                cwd_cfg / "gym.yaml"
                if (cwd_cfg / "gym.yaml").is_file()
                else (BUNDLED_DEFAULTS_DIR / "gym.yaml")
            ),
            exercises_yaml=(
                cwd_cfg / "exercises.yaml"
                if (cwd_cfg / "exercises.yaml").is_file()
                else (BUNDLED_DEFAULTS_DIR / "exercises.yaml")
            ),
            local_yaml=cwd_cfg / "local.yaml",
            using_bundled_defaults=False,
        )

    env_home = os.environ.get("GYM_TRACKER_HOME", "").strip()
    root = Path(env_home).expanduser().resolve() if env_home else _default_user_home().resolve()
    cfg_abs = root / "config"
    return AppPaths(
        base_dir=root,
        config_dir=cfg_abs,
        gym_yaml=(
            cfg_abs / "gym.yaml"
            if (cfg_abs / "gym.yaml").is_file()
            else (BUNDLED_DEFAULTS_DIR / "gym.yaml")
        ),
        exercises_yaml=(
            cfg_abs / "exercises.yaml"
            if (cfg_abs / "exercises.yaml").is_file()
            else (BUNDLED_DEFAULTS_DIR / "exercises.yaml")
        ),
        local_yaml=cfg_abs / "local.yaml",
        using_bundled_defaults=not (
            (cfg_abs / "gym.yaml").is_file() or (cfg_abs / "exercises.yaml").is_file()
        ),
    )


def local_overlay_path(exercises_path: Path) -> Path:
    """Return the resolved ``local.yaml`` companion path for an ``exercises.yaml`` reference."""
    if not exercises_path.is_absolute() and exercises_path.parent == DEFAULT_CONFIG_DIR:
        return resolve_app_paths(DEFAULT_CONFIG_DIR).local_yaml
    return exercises_path.expanduser().resolve().parent / "local.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: {sanitize_config_error(exc)}") from None
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping, got {type(raw).__name__}")
    return raw


def save_yaml_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_rel(path_str: str, base_dir: Path) -> str:
    p = Path(path_str).expanduser()
    return str(p if p.is_absolute() else (base_dir / p))


def _validate_pose_dict(raw: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "backend": "rtmpose",
        "preset": "balanced",
        "runtime": "onnxruntime",
        "cpu_threads": 4,
        "confidence": 0.35,
        "min_joint_score": None,
        "redetect_frames": 15,
        "openvino_precision": "fp16",
        "auto_download": True,
    }
    pose = _deep_merge(defaults, raw)
    backend = str(pose.get("backend") or "rtmpose").strip()
    pose["backend"] = backend
    if backend in _BUILTIN_BACKENDS:
        bad = sorted(set(pose) - _BUILTIN_POSE_KEYS)
        if bad:
            raise ValueError(
                f"Unknown key(s) in pose config for {backend!r}: {bad}. "
                f"Allowed: {sorted(_BUILTIN_POSE_KEYS)}"
            )
    for name in ("confidence", "min_joint_score"):
        val = pose.get(name)
        if val is not None:
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not (0.0 <= float(val) <= 1.0)
            ):
                raise ValueError(f"pose.{name} must be a number in [0, 1], got {val!r}")
            pose[name] = float(val)
    for name in ("cpu_threads", "redetect_frames"):
        val = pose.get(name)
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"pose.{name} must be an integer >= 1, got {val!r}")
    for name in ("auto_download", "rgb", "normalize_01", "center_pad"):
        if name in pose and pose[name] is not None and not isinstance(pose[name], bool):
            raise ValueError(f"pose.{name} must be a boolean, got {pose[name]!r}")
    if pose.get("openvino_precision") not in ("fp16", "fp32", "f16", "f32"):
        raise ValueError(
            f"pose.openvino_precision must be 'fp16' or 'fp32', got {pose.get('openvino_precision')!r}"
        )
    for name in ("det_size", "pose_size", "input_size"):
        sz = pose.get(name)
        if sz is not None:
            if (
                not isinstance(sz, (list, tuple))
                or len(sz) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 32 for x in sz)
            ):
                raise ValueError(f"pose.{name} must be [width, height] integers >= 32, got {sz!r}")
    for k in ("detector_onnx", "pose_onnx"):
        if pose.get(k):
            pose[k] = _resolve_rel(str(pose[k]), base_dir)
    return pose


def load_gym_config(config_dir: Path = DEFAULT_CONFIG_DIR) -> dict[str, Any]:
    paths = resolve_app_paths(config_dir)
    raw = load_yaml(paths.gym_yaml)
    local_raw = load_yaml(paths.local_yaml)
    if local_raw:
        bad_top = sorted(set(local_raw) - _LOCAL_TOP_KEYS)
        if bad_top:
            raise ValueError(
                f"{paths.local_yaml}: unknown top-level key(s) {bad_top}. "
                f"Allowed: {sorted(_LOCAL_TOP_KEYS)}"
            )
        for sec in ("server", "storage", "camera", "units", "pose"):
            ov = local_raw.get(sec)
            if ov is not None:
                if not isinstance(ov, dict):
                    raise ValueError(f"{paths.local_yaml}: {sec!r} must be a mapping")
                raw[sec] = _deep_merge(dict(raw.get(sec) or {}), ov)

    try:
        validated = GymConfigModel.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(sanitize_config_error(exc)) from None
    server = validated.server.model_dump()
    storage = validated.storage.model_dump()
    camera = validated.camera.model_dump()
    units = validated.units.model_dump()
    pose = _validate_pose_dict(validated.pose, paths.base_dir)

    env_token = os.environ.get("GYM_TRACKER_TOKEN")
    if env_token is not None and env_token.strip():
        server["auth_token"] = env_token.strip()
    elif server["auth_token"] is not None:
        server["auth_token"] = str(server["auth_token"]).strip() or None

    env_cam = os.environ.get("GYM_TRACKER_CAMERA")
    if env_cam is not None and env_cam.strip():
        cam_val = env_cam.strip()
        camera["source"] = int(cam_val) if cam_val.isdigit() else cam_val
    if (
        isinstance(camera["source"], str)
        and camera["source"].lower() != "none"
        and "://" not in camera["source"]
    ):
        p = Path(camera["source"]).expanduser()
        if not p.is_absolute() and (paths.base_dir / p).is_file():
            camera["source"] = str(paths.base_dir / p)
        else:
            camera["source"] = str(p)

    for k in ("db_path", "calibration_dir", "models_dir"):
        storage[k] = _resolve_rel(storage[k], paths.base_dir)

    return {
        "base_dir": str(paths.base_dir),
        "config_dir": str(paths.config_dir),
        "local_yaml": str(paths.local_yaml),
        "server": server,
        "storage": storage,
        "camera": camera,
        "units": units,
        "pose": pose,
    }


def parse_exercise_spec(
    exercise_id: str, raw: dict[str, Any], *, base_dir: Path | None = None
) -> ExerciseSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"Exercise {exercise_id!r} must be a mapping")
    payload = dict(raw)
    payload["id"] = str(exercise_id)
    payload.setdefault("label", str(exercise_id).replace("_", " ").title())
    if payload.get("posture") is None:
        payload.pop("posture", None)
    elif isinstance(payload["posture"], dict):
        payload["posture"] = PostureSpec(**payload["posture"])
    if payload.get("detector") is None:
        payload.pop("detector", None)
    elif isinstance(payload["detector"], dict):
        payload["detector"] = DetectorParams(**payload["detector"])
    spec = ExerciseSpec(**payload)
    if spec.window_counter is not None:
        from gym_tracker.exercises.counters import resolve_window_counter

        resolve_window_counter(spec.window_counter, base_dir=base_dir)
    return spec


def resolve_min_joint_score(
    gym_cfg: dict[str, Any] | None = None,
    trace_meta: dict[str, Any] | None = None,
) -> float:
    """Resolve effective joint confidence threshold consistently across live, replay, and verify."""
    if gym_cfg:
        cfg_val = (gym_cfg.get("pose") or {}).get("min_joint_score")
        if cfg_val is not None:
            return float(cfg_val)
    if trace_meta:
        pb = trace_meta.get("pose_backend")
        if isinstance(pb, dict) and pb.get("min_joint_score") is not None:
            return float(pb["min_joint_score"])
    backend = str((gym_cfg or {}).get("pose", {}).get("backend") or "")
    return 0.50 if backend == "mediapipe" else 0.35


def load_exercises(
    exercises_path: Path | str, *, local_path: Path | None = None
) -> dict[str, ExerciseSpec]:
    exercises_path = Path(exercises_path)
    if local_path is not None:
        effective_base = (
            exercises_path
            if exercises_path.is_file()
            else (BUNDLED_DEFAULTS_DIR / "exercises.yaml")
        )
        resolved_local = Path(local_path)
    elif not exercises_path.is_absolute() and exercises_path.parent == DEFAULT_CONFIG_DIR:
        paths = resolve_app_paths(DEFAULT_CONFIG_DIR)
        effective_base = paths.exercises_yaml
        resolved_local = paths.local_yaml
    else:
        effective_base = (
            exercises_path
            if exercises_path.is_file()
            else (BUNDLED_DEFAULTS_DIR / "exercises.yaml")
        )
        resolved_local = local_overlay_path(exercises_path)

    base_raw = load_yaml(effective_base)
    base_entries = base_raw["exercises"] if "exercises" in base_raw else base_raw
    if not isinstance(base_entries, dict) or not base_entries:
        raise ValueError(f"{effective_base} defines no exercises")

    local_raw = load_yaml(resolved_local)
    if local_raw:
        bad_top = sorted(set(local_raw) - _LOCAL_TOP_KEYS)
        if bad_top:
            raise ValueError(
                f"{resolved_local} must wrap overrides under top-level keys {sorted(_LOCAL_TOP_KEYS)}; "
                f"unexpected: {bad_top}"
            )
    local_entries = local_raw.get("exercises")
    if local_entries is None:
        local_entries = {}
    elif not isinstance(local_entries, dict):
        raise ValueError(f"{resolved_local}: 'exercises' must be a mapping")

    merged: dict[str, dict[str, Any]] = {}
    for ex_id, cfg in base_entries.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"{effective_base}: exercise {ex_id!r} must be a mapping")
        merged[str(ex_id)] = dict(cfg)

    for ex_id, ov in local_entries.items():
        sid = str(ex_id)
        if not isinstance(ov, dict):
            raise ValueError(f"{resolved_local}: exercise {sid!r} override must be a mapping")
        for nested in ("posture", "detector"):
            if nested in ov and ov[nested] is None:
                raise ValueError(
                    f"{resolved_local}: {sid}.{nested} cannot be null (would wipe base settings)"
                )
        if sid in merged:
            merged[sid] = _deep_merge(merged[sid], ov)
        else:
            if not (ov.get("label") and ov.get("signal")):
                raise ValueError(
                    f"{resolved_local}: unknown exercise {sid!r}. Known exercises: {sorted(merged)}. "
                    "To define a new local exercise, include both 'label' and 'signal'."
                )
            merged[sid] = dict(ov)

    return {
        ex_id: parse_exercise_spec(ex_id, cfg, base_dir=resolved_local.parent.parent)
        for ex_id, cfg in merged.items()
    }


def load_routines(
    config_dir: Path = DEFAULT_CONFIG_DIR, *, valid_exercises: set[str] | None = None
) -> list[dict[str, Any]]:
    """Load optional declarative workout presets from gitignored ``local.yaml`` (empty by default)."""
    paths = resolve_app_paths(config_dir)
    raw = load_yaml(paths.local_yaml).get("routines")
    if not raw:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{paths.local_yaml}: 'routines' must be a list")
    out: list[dict[str, Any]] = []
    for entry in raw:
        r = RoutineConfig.model_validate(entry)
        if valid_exercises is not None:
            for item in r.items:
                if item.exercise_id not in valid_exercises:
                    raise ValueError(
                        f"{paths.local_yaml}: routine {r.name!r} references unknown exercise {item.exercise_id!r}"
                    )
        out.append(r.model_dump())
    return out


def patch_local_exercise(
    exercises_path: Path | str,
    exercise_id: str,
    updates: dict[str, Any],
    *,
    local_path: Path | None = None,
) -> ExerciseSpec:
    """Validate and atomically persist UI calibration overrides into gitignored ``local.yaml``."""
    exercises_path = Path(exercises_path)
    with _YAML_LOCK:
        current = load_exercises(exercises_path, local_path=local_path)
        if exercise_id not in current:
            raise KeyError(f"Unknown exercise_id {exercise_id!r}")

        if local_path is not None:
            effective_base = (
                exercises_path
                if exercises_path.is_file()
                else (BUNDLED_DEFAULTS_DIR / "exercises.yaml")
            )
            overlay_file = Path(local_path)
        elif not exercises_path.is_absolute() and exercises_path.parent == DEFAULT_CONFIG_DIR:
            paths = resolve_app_paths(DEFAULT_CONFIG_DIR)
            effective_base = paths.exercises_yaml
            overlay_file = paths.local_yaml
        else:
            effective_base = (
                exercises_path
                if exercises_path.is_file()
                else (BUNDLED_DEFAULTS_DIR / "exercises.yaml")
            )
            overlay_file = local_overlay_path(exercises_path)

        base_raw = load_yaml(effective_base)
        base_entries = (
            base_raw.get("exercises") if isinstance(base_raw.get("exercises"), dict) else base_raw
        )
        local_raw = load_yaml(overlay_file)
        if not isinstance(local_raw.get("exercises"), dict):
            local_raw["exercises"] = {}
        local_entries = local_raw["exercises"]
        cur_local = dict(local_entries.get(exercise_id) or {})

        clean_updates: dict[str, Any] = {}
        for k, v in updates.items():
            if k == "bar_roi":
                roi = validate_bar_roi(v)
                clean_updates[k] = list(roi) if roi is not None else None
            elif k == "lift_zone_x":
                zone = validate_lift_zone_x(v)
                clean_updates[k] = list(zone) if zone is not None else None
            elif k == "bar_mode":
                if v not in VALID_BAR_MODES:
                    raise ValueError(f"Invalid bar_mode {v!r}; allowed: {sorted(VALID_BAR_MODES)}")
                clean_updates[k] = str(v)
            elif k == "bar_polarity":
                if v not in VALID_BAR_POLARITIES:
                    raise ValueError(
                        f"Invalid bar_polarity {v!r}; allowed: {sorted(VALID_BAR_POLARITIES)}"
                    )
                clean_updates[k] = str(v)
            else:
                raise ValueError(f"Unsupported runtime patch field {k!r}")

        candidate_local = _deep_merge(cur_local, clean_updates)
        candidate_merged = _deep_merge(dict(base_entries.get(exercise_id) or {}), candidate_local)
        spec = parse_exercise_spec(
            exercise_id, candidate_merged, base_dir=overlay_file.parent.parent
        )

        local_entries[exercise_id] = candidate_local
        save_yaml_atomic(overlay_file, local_raw)
        return spec
