"""Shared ONNX inference runner, FD-safe atomic model downloader, and keypoint helpers."""

from __future__ import annotations

import logging
import math
import os
import tempfile
import threading
import urllib.request
from importlib import import_module
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)
_DL_LOCK = threading.Lock()
_DL_LOCKS: dict[str, threading.Lock] = {}


def download_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _DL_LOCK:
        lock = _DL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _DL_LOCKS[key] = lock
        return lock


def download_file_atomic(url: str, target_path: Path, *, timeout: float = 120.0) -> Path:
    """Atomically download ``url`` to ``target_path`` with zero FD leaks and truncation checks."""
    if not str(url).startswith(("https://", "http://")):
        raise ValueError(f"Unsupported download URL scheme: {url!r}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.", suffix=".part", dir=str(target_path.parent)
    )
    os.close(fd)
    tmp = Path(tmp_name)
    log.info("Downloading %s -> %s", url, target_path)
    req = urllib.request.Request(url, headers={"User-Agent": "open-gym-tracker/0.1"})
    try:
        written = 0
        expected: int | None = None
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            clen = resp.headers.get("Content-Length") if resp.headers else None
            if clen and clen.isdigit():
                expected = int(clen)
            while chunk := resp.read(1 << 16):
                out.write(chunk)
                written += len(chunk)
        if written == 0 or (expected is not None and written != expected):
            raise RuntimeError(
                f"Incomplete download for {target_path.name}: "
                f"got {written} bytes (expected {expected})"
            )
        os.replace(tmp, target_path)
    finally:
        tmp.unlink(missing_ok=True)
    return target_path


def sanitize_keypoints(
    xs: Any, ys: Any, sc: Any
) -> tuple[tuple[tuple[float, float], ...], tuple[float, ...]]:
    """Return finite normalized keypoints and clamped ``[0, 1]`` scores."""
    kps: list[tuple[float, float]] = []
    scs: list[float] = []
    for x, y, s in zip(xs, ys, sc, strict=True):
        fx, fy, fs = float(x), float(y), float(s)
        if math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fs):
            kps.append((fx, fy))
            scs.append(max(0.0, min(1.0, fs)))
        else:
            kps.append((0.0, 0.0))
            scs.append(0.0)
    return tuple(kps), tuple(scs)


def ensure_runtime_available(runtime: str) -> None:
    """Verify the selected ONNX inference runtime is installed before downloading models."""
    if runtime == "onnxruntime":
        try:
            import_module("onnxruntime")
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "onnxruntime is not installed. Run: pip install onnxruntime"
            ) from exc
    elif runtime == "openvino":
        try:
            import_module("openvino")
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                'openvino is not installed. Run: pip install "open-gym-tracker[openvino]" '
                '(or pip install -e ".[openvino]" from a source checkout)'
            ) from exc
    elif runtime == "opencv":
        return
    else:
        raise ValueError(
            f"Unsupported runtime {runtime!r}; use 'onnxruntime', 'openvino', or 'opencv'"
        )


class OnnxRunner:
    """Thin wrapper unifying ONNX Runtime, OpenVINO, and OpenCV DNN inference."""

    def __init__(
        self,
        model_path: Path,
        *,
        runtime: str,
        cpu_threads: int,
        input_shape: tuple[int, int, int, int] | None = None,
        openvino_precision: str = "fp16",
    ) -> None:
        self.runtime = runtime
        self._ort_sess: Any = None
        self._ort_input_name: str = ""
        self._ov_comp: Any = None
        self._ov_req: Any = None
        self._cv_net: Any = None
        self._cv_outs: list[str] = []
        self.output_names: list[str] = []

        if runtime == "onnxruntime":
            ensure_runtime_available(runtime)
            ort = import_module("onnxruntime")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, int(cpu_threads))
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self._ort_sess = ort.InferenceSession(
                str(model_path), opts, providers=["CPUExecutionProvider"]
            )
            self._ort_input_name = self._ort_sess.get_inputs()[0].name
            self.output_names = [o.name for o in self._ort_sess.get_outputs()]
        elif runtime == "openvino":
            ensure_runtime_available(runtime)
            ov = import_module("openvino")
            core = ov.Core()
            model = core.read_model(str(model_path))
            if input_shape is not None:
                try:
                    model.reshape({model.inputs[0].any_name: list(input_shape)})
                except RuntimeError:
                    pass
            prec = "f16" if str(openvino_precision).lower() in ("fp16", "f16") else "f32"
            cfg = {
                "INFERENCE_NUM_THREADS": max(1, int(cpu_threads)),
                "PERFORMANCE_HINT": "LATENCY",
                "NUM_STREAMS": "1",
                "INFERENCE_PRECISION_HINT": prec,
            }
            self._ov_comp = core.compile_model(model, "CPU", cfg)
            self._ov_req = self._ov_comp.create_infer_request()
            self.output_names = [o.any_name for o in self._ov_comp.outputs]
        elif runtime == "opencv":
            self._cv_net = cv2.dnn.readNetFromONNX(str(model_path))
            self._cv_outs = list(self._cv_net.getUnconnectedOutLayersNames())
            self.output_names = list(self._cv_outs)
        else:
            raise ValueError(
                f"Unsupported runtime {runtime!r}; use 'onnxruntime', 'openvino', or 'opencv'"
            )

    def run(self, inp: np.ndarray) -> list[np.ndarray]:
        if self._ort_sess is not None:
            return [np.asarray(o) for o in self._ort_sess.run(None, {self._ort_input_name: inp})]
        if self._ov_req is not None and self._ov_comp is not None:
            res = self._ov_req.infer({0: inp})
            return [np.asarray(res[o]).copy() for o in self._ov_comp.outputs]
        self._cv_net.setInput(inp)
        outs = self._cv_net.forward(self._cv_outs)
        return [np.asarray(o) for o in (outs if isinstance(outs, (list, tuple)) else [outs])]
