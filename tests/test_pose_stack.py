"""Tests for the pluggable pose stack (built-ins, custom plugins, SimCC, YOLO/RTMO, downloads)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gym_tracker.models import PoseSample
from gym_tracker.pose import MockPoseEstimator, PoseEstimator, create_pose_estimator
from gym_tracker.pose.onnx_pose import decode_single_stage_pose
from gym_tracker.pose.rtmpose import (
    _read_pose_preprocess,
    decode_simcc,
    propagate_track_box,
    select_person_box,
)
from gym_tracker.pose.runtime import download_file_atomic, sanitize_keypoints


class _MinimalCustomEstimator(PoseEstimator):
    """Subclass with NO __init__ kwargs — verifies factory filters unknown config keys."""

    def detect(self, bgr_frame: np.ndarray, *, time_s: float, frame_index: int = 0) -> PoseSample:
        return PoseSample.empty(time_s=time_s, frame_index=frame_index)


def test_create_mock_and_minimal_custom_plugin() -> None:
    mock = create_pose_estimator({"backend": "mock", "cadence_hz": 0.4})
    assert isinstance(mock, MockPoseEstimator)
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    s = mock.detect(frame, time_s=0.5, frame_index=1)
    assert s.detected and len(s.keypoints) == 17 and abs(s.aspect_ratio - (320.0 / 180.0)) < 1e-4

    plugin = create_pose_estimator(
        {
            "backend": f"{__name__}:_MinimalCustomEstimator",
            "preset": "balanced",
            "cpu_threads": 4,
            "auto_download": True,
        }
    )
    assert isinstance(plugin, _MinimalCustomEstimator)

    with pytest.raises(ValueError):
        create_pose_estimator({"backend": "nonexistent_backend"})


def test_read_pose_preprocess_pipeline_json(tmp_path: Path) -> None:
    onnx = tmp_path / "pose.onnx"
    onnx.write_bytes(b"")
    mean, _std, to_rgb = _read_pose_preprocess(onnx)
    assert to_rgb is True and np.allclose(mean, [123.675, 116.28, 103.53])

    pipe = tmp_path / "pose.pipeline.json"
    pipe.write_text(
        json.dumps(
            {
                "pipeline": {
                    "tasks": [
                        {
                            "transforms": [
                                {
                                    "type": "Normalize",
                                    "mean": [10, 20, 30],
                                    "std": [1, 2, 3],
                                    "to_rgb": False,
                                }
                            ]
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    mean2, std2, to_rgb2 = _read_pose_preprocess(onnx)
    assert to_rgb2 is False and np.allclose(mean2, [10, 20, 30]) and np.allclose(std2, [1, 2, 3])


def test_decode_simcc_subpixel_refinement() -> None:
    sx = np.full((1, 17, 384), 1e-4, dtype=np.float32)
    sy = np.full((1, 17, 512), 1e-4, dtype=np.float32)
    xs = np.arange(384, dtype=np.float32)
    ys = np.arange(512, dtype=np.float32)
    sx[0, :] = np.exp(-0.5 * ((xs - 200.5) / 2.0) ** 2)
    sy[0, :] = np.exp(-0.5 * ((ys - 256.0) / 2.0) ** 2)

    pts, scores = decode_simcc(
        sx,
        sy,
        center=np.array([100.0, 200.0], dtype=np.float32),
        scale=np.array([192.0, 256.0], dtype=np.float32),
        out_w=192,
        out_h=256,
    )
    assert float(scores.min()) > 0.9
    assert abs(float(pts[0, 0]) - 104.25) < 0.1 and abs(float(pts[0, 1]) - 200.0) < 0.1


def test_select_person_box_propagate_and_shape_guard() -> None:
    dets = np.array(
        [[[20.0, 30.0, 180.0, 350.0, 0.92], [5.0, 5.0, 50.0, 50.0, 0.99]]], dtype=np.float32
    )
    labels = np.array([[0, 1]], dtype=np.int64)
    box = select_person_box(dets, labels, ratio=0.5, frame_w=800, frame_h=800, min_conf=0.35)
    assert box is not None and np.allclose(box, [40.0, 60.0, 360.0, 700.0])

    # Malformed 1D/empty detector outputs must return None instead of IndexError
    assert (
        select_person_box(
            np.zeros((1, 0, 5), dtype=np.float32),
            np.zeros((1, 0), dtype=np.int64),
            ratio=1.0,
            frame_w=640,
            frame_h=480,
            min_conf=0.35,
        )
        is None
    )

    pts = np.column_stack([np.linspace(100, 200, 17), np.linspace(80, 300, 17)]).astype(np.float32)
    next_box = propagate_track_box(
        pts, np.full(17, 0.9, dtype=np.float32), frame_w=640, frame_h=480, prev_box=box
    )
    assert next_box is not None and next_box[2] > next_box[0]


def test_decode_single_stage_pose_yolo_and_rtmo_and_reject_invalid() -> None:
    raw = np.zeros((1, 56, 3), dtype=np.float32)
    raw[0, 4, 1] = 0.88
    for k in range(17):
        raw[0, 5 + 3 * k, 1] = 320.0
        raw[0, 5 + 3 * k + 1, 1] = 240.0
        raw[0, 5 + 3 * k + 2, 1] = 0.91
    dec = decode_single_stage_pose(
        [raw], ratio=1.0, pad_x=0.0, pad_y=0.0, frame_w=640, frame_h=480, min_conf=0.35
    )
    assert dec is not None and abs(dec[0][0][0] - 0.5) < 1e-4

    dets = np.array([[[10, 10, 200, 400, 0.91]]], dtype=np.float32)
    kps = np.zeros((1, 1, 17, 3), dtype=np.float32)
    kps[0, 0, :, 0] = 160.0
    kps[0, 0, :, 1] = 120.0
    kps[0, 0, :, 2] = 0.85
    dec_rtmo = decode_single_stage_pose(
        [dets, kps], ratio=0.5, pad_x=0.0, pad_y=0.0, frame_w=640, frame_h=480, min_conf=0.35
    )
    assert dec_rtmo is not None and abs(dec_rtmo[0][0][0] - 0.5) < 1e-4

    dets_nan = np.array([[[0, 0, 10, 10, np.nan], [10, 10, 200, 400, 0.89]]], dtype=np.float32)
    kps_nan = np.zeros((1, 2, 17, 3), dtype=np.float32)
    kps_nan[0, 1, :, 0] = 160.0
    kps_nan[0, 1, :, 1] = 120.0
    kps_nan[0, 1, :, 2] = 0.85
    kps_nan[0, 1, 0, 0] = np.nan
    dec_rev = decode_single_stage_pose(
        [kps_nan, dets_nan],
        ratio=0.5,
        pad_x=0.0,
        pad_y=0.0,
        frame_w=640,
        frame_h=480,
        min_conf=0.35,
    )
    assert dec_rev is not None and dec_rev[1][0] == 0.0 and dec_rev[1][5] > 0.8

    with pytest.raises(RuntimeError):
        decode_single_stage_pose(
            [np.zeros((1, 12, 12), dtype=np.float32)],
            ratio=1.0,
            pad_x=0.0,
            pad_y=0.0,
            frame_w=640,
            frame_h=480,
            min_conf=0.35,
        )


def test_sanitize_keypoints_and_download_cleanup_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xs = [float("nan"), 0.25] + [0.5] * 15
    ys = [0.5, 0.75] + [0.5] * 15
    scs = [0.9, 1.5] + [0.8] * 15
    out_pts, out_scs = sanitize_keypoints(xs, ys, scs)
    assert out_pts[0] == (0.0, 0.0) and out_scs[0] == 0.0
    assert out_pts[1] == (0.25, 0.75) and out_scs[1] == 1.0

    # Failed download leaves zero stray temp files behind and rejects non-HTTP(S) schemes
    dest = tmp_path / "weights.onnx"
    with pytest.raises(ValueError):
        download_file_atomic("file:///etc/passwd", dest)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("network dropped")

    monkeypatch.setattr("urllib.request.urlopen", _boom)
    with pytest.raises(OSError):
        download_file_atomic("https://example.com/model.onnx", dest)
    assert not dest.exists() and list(tmp_path.iterdir()) == []
