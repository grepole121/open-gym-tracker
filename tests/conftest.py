"""Shared pytest fixtures isolating tests from local shell env, repo local.yaml, and user DBs."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from gym_tracker.config import BUNDLED_DEFAULTS_DIR


@pytest.fixture(autouse=True)
def _clear_tracker_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "GYM_TRACKER_TOKEN",
        "GYM_TRACKER_CAMERA",
        "GYM_TRACKER_HOME",
        "GYM_TRACKER_FFMPEG",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def make_isolated_config() -> Callable[..., Path]:
    """Create a completely isolated config dir from bundled defaults (never copies user local.yaml)."""

    def _factory(
        tmp_path: Path,
        *,
        pose_backend: str = "mock",
        auth_token: str | None = None,
        allowed_hosts: list[str] | None = None,
        extra_local: dict[str, Any] | None = None,
        name: str = "config",
    ) -> Path:
        cfg_dir = tmp_path / name
        cfg_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("gym.yaml", "exercises.yaml"):
            shutil.copy2(BUNDLED_DEFAULTS_DIR / fname, cfg_dir / fname)

        gym_raw = yaml.safe_load((cfg_dir / "gym.yaml").read_text(encoding="utf-8"))
        gym_raw["storage"]["db_path"] = str(tmp_path / f"{name}.sqlite3")
        gym_raw["storage"]["calibration_dir"] = str(tmp_path / f"{name}_cal")
        gym_raw["storage"]["models_dir"] = str(tmp_path / f"{name}_models")
        gym_raw["pose"]["backend"] = pose_backend
        gym_raw["server"]["auth_token"] = auth_token
        if allowed_hosts is not None:
            gym_raw["server"]["allowed_hosts"] = list(allowed_hosts)
        (cfg_dir / "gym.yaml").write_text(
            yaml.safe_dump(gym_raw, sort_keys=False), encoding="utf-8"
        )
        if extra_local is not None:
            (cfg_dir / "local.yaml").write_text(
                yaml.safe_dump(extra_local, sort_keys=False), encoding="utf-8"
            )
        return cfg_dir

    return _factory
