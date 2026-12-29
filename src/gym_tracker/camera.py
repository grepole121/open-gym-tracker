"""Latest-frame-only threaded OpenCV camera reader (USB webcam, RTSP/HTTP, or MP4 file)."""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

log = logging.getLogger(__name__)


def safe_fps(raw: Any, fallback: float = 30.0) -> float:
    """Return a finite FPS clamped to [1.0, 240.0], guarding against 0, NaN, and 1000+ VFR rates."""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(val) or val < 1.0 or val > 240.0:
        return fallback
    return val


@dataclass(frozen=True, slots=True)
class CameraFrame:
    bgr: np.ndarray
    time_s: float
    frame_index: int


def rotate_frame(frame: np.ndarray, rotate_deg: int) -> np.ndarray:
    deg = int(rotate_deg) % 360
    if deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def redact_source(source: int | str) -> int | str:
    """Strip credentials and query params from RTSP/HTTP URLs before logging or API output."""
    if not isinstance(source, str) or "://" not in source:
        return source
    try:
        parts = urlsplit(source)
        if parts.username or parts.password or parts.query:
            host = parts.hostname or ""
            if ":" in host:
                host = f"[{host}]"
            netloc = f"{host}:{parts.port}" if parts.port is not None else host
            return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except ValueError:
        return "<redacted-url>"
    return source


def _camera_open_hint(source: int | str) -> str:
    redacted = redact_source(source)
    if isinstance(source, str) and "://" in source:
        return f"Could not open stream {redacted!r} (check URL, credentials, and network)."
    if isinstance(source, str) and not source.startswith("/dev/video"):
        return f"Could not open video file {redacted!r}."
    if sys.platform == "darwin":
        return (
            f"Could not open camera {redacted!r}. On macOS, grant Camera access to your terminal "
            "in System Settings -> Privacy & Security -> Camera, or try --camera 1."
        )
    if sys.platform == "win32":
        return (
            f"Could not open camera {redacted!r}. On Windows, enable Camera access for desktop apps "
            "in Settings -> Privacy & security -> Camera, or try --camera 1."
        )
    return (
        f"Could not open camera {redacted!r}. On Linux, check 'video' group permissions, close "
        "other apps using the webcam, or run 'gym-tracker doctor' to list working camera indices."
    )


class CameraStream:
    """Background grabber keeping only the newest frame so inference never builds up lag."""

    def __init__(
        self,
        source: int | str,
        *,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        rotate: int = 0,
        loop_file: bool = True,
    ) -> None:
        if isinstance(source, str) and source.lower() != "none" and "://" not in source:
            source = str(Path(source).expanduser())
        self.source = source
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.rotate = int(rotate)
        self.loop_file = bool(loop_file)

        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: CameraFrame | None = None
        self._status: str = "disabled" if str(source).lower() == "none" else "stopped"
        self._error: str | None = None
        self._frame_index = 0
        self._gen = 0
        self._t0 = time.monotonic()

    @property
    def is_file(self) -> bool:
        return (
            isinstance(self.source, str)
            and "://" not in self.source
            and Path(self.source).is_file()
        )

    @property
    def is_device(self) -> bool:
        return isinstance(self.source, int) or (
            isinstance(self.source, str) and self.source.startswith("/dev/video")
        )

    def start(self) -> None:
        with self._lifecycle_lock:
            if str(self.source).lower() == "none":
                with self._lock:
                    self._status = "disabled"
                    self._latest = None
                    self._error = None
                return
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            with self._lock:
                self._gen += 1
                gen = self._gen
            self._thread = threading.Thread(
                target=self._run, args=(gen,), name="camera-stream", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            with self._cond:
                self._gen += 1
                stop_gen = self._gen
                self._stop.set()
                self._cond.notify_all()
            th = self._thread
            self._thread = None
            if th is not None:
                th.join(timeout=3.0)
            with self._lock:
                if self._gen == stop_gen:
                    self._status = "disabled" if str(self.source).lower() == "none" else "stopped"
                    self._latest = None

    def latest(self) -> CameraFrame | None:
        with self._lock:
            return self._latest

    def wait_next(self, after_index: int, timeout: float = 0.5) -> CameraFrame | None:
        with self._cond:
            self._cond.wait_for(
                lambda: (
                    self._stop.is_set()
                    or (self._latest is not None and self._latest.frame_index > after_index)
                ),
                timeout=timeout,
            )
            if self._stop.is_set():
                return None
            if self._latest is not None and self._latest.frame_index > after_index:
                return self._latest
            return None

    def status(self) -> dict[str, Any]:
        with self._lock:
            latest = self._latest
            return {
                "source": redact_source(self.source),
                "status": self._status,
                "error": self._error,
                "frame_index": latest.frame_index if latest else 0,
                "shape": list(latest.bgr.shape[:2]) if latest else None,
            }

    def _open_capture(self, *, use_mjpg: bool = True) -> cv2.VideoCapture:
        if isinstance(self.source, str) and "://" in self.source:
            params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                5000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                5000,
            ]
            try:
                cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, params)
            except TypeError:
                cap = cv2.VideoCapture(self.source)
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        elif self.is_device and sys.platform == "win32":
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.source)
        else:
            cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.is_device and cap.isOpened():
            if use_mjpg:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        return cap

    def _run(self, gen: int) -> None:
        prefer_mjpg = True
        while not self._stop.is_set() and self._gen == gen:
            cap: cv2.VideoCapture | None = None
            try:
                cap = self._open_capture(use_mjpg=prefer_mjpg)
                if not cap.isOpened():
                    with self._lock:
                        if self._gen == gen:
                            self._status = "error"
                            self._latest = None
                            self._error = _camera_open_hint(self.source)
                    self._stop.wait(2.0)
                    continue

                is_file = self.is_file
                file_fps = safe_fps(cap.get(cv2.CAP_PROP_FPS), fallback=safe_fps(self.fps, 30.0))
                frame_period = 1.0 / file_fps

                # Require a valid first frame before declaring "live" (catches MJPG/IPU6 failures).
                ok, first = cap.read()
                if (not ok or first is None) and self.is_device and prefer_mjpg:
                    prefer_mjpg = False
                    cap.release()
                    cap = self._open_capture(use_mjpg=False)
                    if cap.isOpened():
                        ok, first = cap.read()
                if not ok or first is None:
                    with self._lock:
                        if self._gen == gen:
                            self._status = "error"
                            self._latest = None
                            self._error = _camera_open_hint(self.source)
                    self._stop.wait(2.0)
                    continue

                with self._lock:
                    if self._gen != gen:
                        break
                    self._status = "live"
                    self._error = None

                pending: np.ndarray | None = first
                rewound_empty = False
                consecutive_misses = 0

                while not self._stop.is_set() and self._gen == gen:
                    t_loop = time.monotonic()
                    if pending is not None:
                        ok, frame = True, pending
                        pending = None
                    else:
                        ok, frame = cap.read()
                    t_ready = time.monotonic()
                    if self._gen != gen:
                        break
                    if not ok or frame is None:
                        if is_file and self.loop_file and not rewound_empty:
                            rewound_empty = True
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        consecutive_misses += 1
                        # Tolerate transient webcam frame drops before reconnecting (stops UI flicker).
                        if consecutive_misses < 5:
                            self._stop.wait(0.05)
                            continue
                        with self._lock:
                            if self._gen == gen:
                                self._status = "reconnecting"
                        break
                    consecutive_misses = 0
                    rewound_empty = False
                    if self.rotate:
                        frame = rotate_frame(frame, self.rotate)
                    with self._cond:
                        if self._gen != gen:
                            break
                        self._frame_index += 1
                        self._latest = CameraFrame(
                            bgr=frame,
                            time_s=t_ready - self._t0,
                            frame_index=self._frame_index,
                        )
                        self._cond.notify_all()
                    if is_file:
                        sleep_s = frame_period - (time.monotonic() - t_loop)
                        if sleep_s > 0.0:
                            self._stop.wait(sleep_s)
            except Exception as exc:  # noqa: BLE001
                log.exception("Camera stream error")
                with self._lock:
                    if self._gen == gen:
                        self._status = "error"
                        self._latest = None
                        self._error = f"Camera read error: {exc}"
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
            if not self._stop.is_set() and self._gen == gen:
                self._stop.wait(1.0)
