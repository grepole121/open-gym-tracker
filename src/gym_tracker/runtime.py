"""Non-blocking vision runtime: Live Free-Count + workout auto-logging, single JPEG producer, clean recorder."""

from __future__ import annotations

import logging
import os
import queue
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from gym_tracker.bar_tracker import measure_bar_ridges
from gym_tracker.calibrate import ensure_trace, write_truth
from gym_tracker.camera import CameraFrame, CameraStream
from gym_tracker.config import load_gym_config, resolve_app_paths, resolve_min_joint_score
from gym_tracker.detector import BoundaryTracker
from gym_tracker.exercises import ExerciseRegistry
from gym_tracker.models import ExerciseSpec, PoseSample
from gym_tracker.pose import PoseEstimator, create_pose_estimator
from gym_tracker.store import WorkoutStore
from gym_tracker.video import draw_overlay, open_browser_writer, transcode_browser_mp4

log = logging.getLogger(__name__)
MAX_RECORD_SECONDS = 600.0  # 10 min safety cap so a forgotten recording cannot fill disk


class ClipRecorder:
    """Video-only background camera recorder (decoupled from pose inference for 100% sync).

    Records staged frames via OpenCV (``vp09`` -> ``mp4v``) with automatic resize protection if
    the camera resolution changes mid-recording, then publishes atomically into ``calibration/<ex>/``.
    """

    def __init__(
        self,
        *,
        calibration_dir: Path,
        exercise_id: str,
        width: int,
        height: int,
        fps: float,
    ) -> None:
        self.calibration_dir = calibration_dir
        self.exercise_id = exercise_id
        self.width = max(2, int(width) // 2 * 2)
        self.height = max(2, int(height) // 2 * 2)
        self.configured_fps = float(max(2.0, min(60.0, fps)))
        self.started_at = time.time()

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        short = uuid.uuid4().hex[:6]
        self.dest_dir = calibration_dir / exercise_id
        self.dest_dir.mkdir(parents=True, exist_ok=True)
        self.final_video_path = self.dest_dir / f"{stamp}-{short}.mp4"
        self.final_truth_path = self.final_video_path.with_suffix(".truth.json")

        # Stage outside published clip listing so unfinished files never appear in /api/calibration/clips.
        self._stage_dir = Path(tempfile.mkdtemp(prefix=".rec-", dir=str(self.dest_dir)))
        self._stage_video = self._stage_dir / "recording.mp4"
        self._writer, self._codec = open_browser_writer(
            self._stage_video, self.configured_fps, (self.width, self.height), fast=True
        )
        self._q: queue.Queue[tuple[np.ndarray, float] | None] = queue.Queue(maxsize=90)
        self._stop_req = threading.Event()
        self._failed: str | None = None
        self._t0: float | None = None
        self._t_last: float = 0.0
        self.frames = 0
        self.dropped = 0
        self._thread = threading.Thread(target=self._drain, name="clip-recorder", daemon=True)
        self._thread.start()

    def enqueue(self, frame: np.ndarray, t_frame: float) -> None:
        if self._stop_req.is_set() or self._failed is not None:
            return
        try:
            self._q.put_nowait((frame.copy(), t_frame))
        except queue.Full:
            self.dropped += 1

    def _drain(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                frame, t_frame = item
                if (frame.shape[1], frame.shape[0]) != (self.width, self.height):
                    frame = cv2.resize(
                        frame, (self.width, self.height), interpolation=cv2.INTER_AREA
                    )
                if self._t0 is None:
                    self._t0 = t_frame
                self._t_last = max(self._t_last, t_frame - self._t0)
                self._writer.write(frame)
                self.frames += 1
        except Exception as exc:  # noqa: BLE001
            self._failed = str(exc)
            log.exception("Clip recorder drain failed")
        finally:
            try:
                self._writer.release()
            except Exception:
                pass

    def _send_sentinel(self) -> None:
        for _ in range(3):
            try:
                self._q.put(None, timeout=0.5)
                return
            except queue.Full:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    pass

    def finish(self, expected_reps: list[int] | None = None) -> dict[str, Any]:
        self._stop_req.set()
        if self._thread.is_alive():
            self._send_sentinel()
            self._thread.join(timeout=30.0)
        still_alive = self._thread.is_alive()

        try:
            if self.frames == 0 or self._failed is not None or still_alive:
                reason = self._failed or (
                    "Recorder flush timed out" if still_alive else "Recorded 0 video frames"
                )
                raise RuntimeError(reason)

            # Re-time to exact wall-clock capture rate ((frames - 1) / duration) when ffmpeg is available.
            # Built-in Clip Player decodes mp4v directly via OpenCV so missing ffmpeg is non-fatal.
            encoder_used: str | None = self._codec
            browser_playable = True
            if self.frames >= 2 and self._t_last > 0.2:
                measured_fps = max(2.0, min(60.0, (self.frames - 1) / self._t_last))
                ok_enc, ff_enc, _ff_warn = transcode_browser_mp4(
                    self._stage_video,
                    self._stage_video,
                    vf=f"setpts=N/({measured_fps:.3f}*TB)",
                    output_fps=measured_fps,
                    crf=24,
                    timeout=120,
                )
                if ok_enc and ff_enc:
                    encoder_used = ff_enc

            os.replace(self._stage_video, self.final_video_path)
            if expected_reps is not None:
                write_truth(self.final_truth_path, self.exercise_id, expected_reps)

            rel_clip = self.final_video_path.relative_to(self.calibration_dir).as_posix()
            out: dict[str, Any] = {
                "clip": rel_clip,
                "exercise_id": self.exercise_id,
                "video": str(self.final_video_path),
                "truth": str(self.final_truth_path) if expected_reps is not None else None,
                "frames": self.frames,
                "dropped": self.dropped,
                "browser_playable": browser_playable,
            }
            if encoder_used:
                out["encoder"] = encoder_used
            return out
        finally:
            try:
                for p in self._stage_dir.iterdir():
                    p.unlink(missing_ok=True)
                self._stage_dir.rmdir()
            except OSError:
                pass


class TrackingRuntime:
    """Owns camera, background pose loader, Live Free-Count + workout detector, and single JPEG producer."""

    def __init__(self, config_dir: Path, overrides: dict[str, Any] | None = None) -> None:
        self.config_dir = config_dir
        self.paths = resolve_app_paths(config_dir)
        self.cfg = load_gym_config(config_dir)
        if overrides:
            if overrides.get("camera_source") is not None:
                self.cfg["camera"]["source"] = overrides["camera_source"]
            if overrides.get("pose_backend") is not None:
                self.cfg["pose"]["backend"] = overrides["pose_backend"]
            if overrides.get("host") is not None:
                self.cfg["server"]["host"] = overrides["host"]
            if overrides.get("port") is not None:
                self.cfg["server"]["port"] = int(overrides["port"])

        self.registry = ExerciseRegistry(
            self.paths.exercises_yaml, local_path=self.paths.local_yaml
        )
        self.store = WorkoutStore(self.cfg["storage"]["db_path"])
        self.calibration_dir = Path(self.cfg["storage"]["calibration_dir"])
        self.calibration_dir.mkdir(parents=True, exist_ok=True)

        self.camera = CameraStream(
            self.cfg["camera"]["source"],
            width=int(self.cfg["camera"]["width"]),
            height=int(self.cfg["camera"]["height"]),
            fps=float(self.cfg["camera"]["fps"]),
            rotate=int(self.cfg["camera"]["rotate"]),
        )
        self.estimator: PoseEstimator | None = None
        self.pose_error: str | None = None
        self._pose_loading = False
        self._pose_fatal = False
        self._pose_last_try = 0.0
        self._pose_loader_thread: threading.Thread | None = None

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        # Free-Count mode: lets first-time users count live reps immediately without starting a workout.
        all_specs = self.registry.list()
        default_free = (
            "bodyweight_squat"
            if any(s.id == "bodyweight_squat" for s in all_specs)
            else (all_specs[0].id if all_specs else None)
        )
        self._free_exercise_id: str | None = default_free
        self._free_last_set: dict[str, Any] | None = None

        self._tracker: BoundaryTracker | None = None
        self._tracker_key: tuple[str, str, int] | None = None
        self._tracker_spec: ExerciseSpec | None = None
        self._tracker_warning: str | None = None
        self._last_sample: PoseSample | None = None
        self._last_pose_time = 0.0
        self._last_event: dict[str, Any] | None = None
        self._workout_cache: dict[str, Any] | None = self.store.get_active_workout()

        self._recorder: ClipRecorder | None = None
        self._recording_finalizing = False
        self._preview_viewers = 0
        self._cached_jpeg: bytes | None = None
        self._cached_jpeg_idx = -1
        self._snapshot: dict[str, Any] = {}
        self._publish_snapshot()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self.camera.start()
        if str(self.cfg["camera"]["source"]).lower() != "none":
            self._kick_pose_loader()
        self._thread = threading.Thread(target=self._vision_loop, name="vision-loop", daemon=True)
        self._thread.start()
        self._publish_snapshot()

    def stop(self) -> None:
        self._stop.set()
        self.camera.stop()
        with self._lock:
            rec = self._recorder
            self._recorder = None
        if rec is not None:
            try:
                rec.finish()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._pose_loader_thread is not None:
            self._pose_loader_thread.join(timeout=2.0)
            self._pose_loader_thread = None
        if self.estimator is not None:
            try:
                self.estimator.close()
            except Exception:
                pass
            self.estimator = None
        self.store.close()

    def _kick_pose_loader(self) -> None:
        """Load or download pose model in a background thread so bar tracking & server stay responsive."""
        with self._lock:
            if (
                self.estimator is not None
                or self._pose_loading
                or self._pose_fatal
                or (time.monotonic() - self._pose_last_try) < 15.0
            ):
                return
            self._pose_loading = True
            self._pose_last_try = time.monotonic()

        def _load() -> None:
            try:
                est = create_pose_estimator(
                    self.cfg["pose"],
                    models_dir=self.cfg["storage"]["models_dir"],
                    plugin_dir=self.paths.base_dir,
                )
                with self._lock:
                    self.estimator = est
                    self.pose_error = None
            except ModuleNotFoundError as exc:
                # Missing Python package won't heal on retry; stop spamming logs every 15s.
                with self._lock:
                    self.pose_error = str(exc)
                    self._pose_fatal = True
                log.error("Pose backend dependency missing: %s", exc)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self.pose_error = str(exc)
                log.warning("Pose backend init failed: %s", exc)
            finally:
                with self._lock:
                    self._pose_loading = False
                self._publish_snapshot()

        self._pose_loader_thread = threading.Thread(target=_load, name="pose-loader", daemon=True)
        self._pose_loader_thread.start()
        self._publish_snapshot()

    def set_free_exercise(self, exercise_id: str) -> str:
        spec = self.registry.get(exercise_id)
        with self._lock:
            self._free_exercise_id = spec.id
            self._free_last_set = None
            if self._workout_cache is None or self._workout_cache.get("active_set") is None:
                self._tracker = None
                self._tracker_key = None
        self._publish_snapshot()
        return spec.id

    def refresh_workout_cache(self) -> dict[str, Any] | None:
        active = self.store.get_active_workout()
        with self._lock:
            self._workout_cache = active
            self._sync_tracker_locked(active)
        self._publish_snapshot()
        return active

    def _sync_tracker_locked(self, active: dict[str, Any] | None) -> None:
        """Align active BoundaryTracker to either active workout set or Live Free-Count exercise."""
        ver = self.registry.version
        active_set = active.get("active_set") if active else None
        if active_set is not None:
            ex_id = str(active_set["exercise_id"])
            ctx_id = f"set:{active_set['id']}"
        elif self._free_exercise_id:
            ex_id = self._free_exercise_id
            ctx_id = f"free:{ex_id}"
        else:
            self._tracker = None
            self._tracker_key = None
            self._tracker_spec = None
            return

        # Freeze exercise spec while a set is actively armed so calibration edits never wipe reps mid-set.
        if (
            self._tracker is not None
            and self._tracker.armed
            and self._tracker_key is not None
            and self._tracker_key[0] == ctx_id
            and self._tracker_key[1] == ex_id
        ):
            return

        key = (ctx_id, ex_id, ver)
        if key == self._tracker_key and self._tracker is not None:
            return
        try:
            spec = self.registry.get(ex_id)
        except KeyError:
            self._tracker = None
            self._tracker_key = None
            self._tracker_spec = None
            return

        cfg_mjs = self.cfg["pose"].get("min_joint_score")
        eff_mjs = (
            float(cfg_mjs)
            if cfg_mjs is not None
            else (
                float(self.estimator.default_min_joint_score)
                if self.estimator is not None
                else resolve_min_joint_score(self.cfg)
            )
        )
        self._tracker = (
            BoundaryTracker(spec, min_joint_score=eff_mjs) if spec.camera_counted else None
        )
        self._tracker_key = key
        self._tracker_spec = spec
        self._tracker_warning = None

    def start_recording(self, exercise_id: str) -> dict[str, Any]:
        spec = self.registry.get(exercise_id)
        latest = self.camera.latest()
        if latest is None:
            raise RuntimeError("No live camera frame available to record")
        with self._lock:
            if self._recorder is not None or self._recording_finalizing:
                raise RuntimeError("A calibration recording is already in progress")
            h, w = latest.bgr.shape[:2]
            fps = float(self.cfg["camera"]["fps"])
        # Construct VideoWriter outside self._lock so SSE/HTTP never stalls on filesystem I/O.
        rec = ClipRecorder(
            calibration_dir=self.calibration_dir,
            exercise_id=spec.id,
            width=w,
            height=h,
            fps=fps,
        )
        with self._lock:
            if self._recorder is not None or self._recording_finalizing:
                try:
                    rec.finish()
                except Exception:
                    pass
                raise RuntimeError("A calibration recording is already in progress")
            self._recorder = rec
        self._publish_snapshot()
        return {"recording": True, "exercise_id": spec.id}

    def stop_recording(self, expected_reps: list[int] | None = None) -> dict[str, Any]:
        with self._lock:
            rec = self._recorder
            if rec is None:
                raise RuntimeError("No calibration recording is active")
            self._recorder = None
            self._recording_finalizing = True
        self._publish_snapshot()
        try:
            res = rec.finish(expected_reps=expected_reps)
            # Extract canonical trace from the finalized video so video & trace timestamps match 1:1.
            spec = self.registry.get(res["exercise_id"])
            try:
                tpath = ensure_trace(
                    Path(res["video"]),
                    spec,
                    config_dir=self.config_dir,
                    gym_cfg=self.cfg,
                    force=True,
                )
                res["trace"] = str(tpath)
            except Exception as exc:  # noqa: BLE001
                log.warning("Post-recording trace extraction skipped: %s", exc)
                res["warning"] = (
                    f"{res['warning']} · Trace extraction deferred: {exc}"
                    if res.get("warning")
                    else f"Clip saved, but pose extraction failed: {exc}"
                )
            return res
        finally:
            with self._lock:
                self._recording_finalizing = False
            self._publish_snapshot()

    def get_preview_jpeg(self) -> tuple[int, bytes | None]:
        """Single demand-driven preview JPEG producer (eliminates duplicate encoding & out-of-order frames)."""
        frame: CameraFrame | None = self.camera.latest()
        if frame is None:
            return -1, None
        with self._lock:
            if self._cached_jpeg is not None and self._cached_jpeg_idx == frame.frame_index:
                return frame.frame_index, self._cached_jpeg
            sample = self._last_sample
            spec = self._tracker_spec
            bar_y = self._tracker.bar_y if self._tracker else None
            mjs = (
                self._tracker.min_joint_score
                if self._tracker
                else resolve_min_joint_score(self.cfg)
            )
        vis = draw_overlay(
            frame.bgr,
            sample,
            bar_roi=spec.bar_roi if spec else None,
            bar_y=bar_y,
            min_joint_score=mjs,
        )
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return -1, None
        data = buf.tobytes()
        with self._lock:
            if frame.frame_index >= self._cached_jpeg_idx:
                self._cached_jpeg = data
                self._cached_jpeg_idx = frame.frame_index
        return frame.frame_index, data

    def _publish_snapshot(self) -> None:
        """Build and swap an immutable state snapshot so SSE reads never contend on locks or SQLite."""
        ex_version = self.registry.version
        cfg_err = self.registry.last_error
        cam_status = self.camera.status()
        has_camera = str(self.cfg["camera"]["source"]).lower() != "none"
        now = time.time()
        with self._lock:
            rec = self._recorder
            last_ev = self._last_event
            if last_ev is not None and (now - float(last_ev.get("at", 0.0))) > 20.0:
                self._last_event = None
                last_ev = None
            pose_info = (
                self.estimator.info()
                if self.estimator is not None
                else {
                    "backend": self.cfg["pose"]["backend"],
                    "preset": self.cfg["pose"].get("preset"),
                    "state": "loading"
                    if self._pose_loading
                    else ("error" if self.pose_error else ("idle" if not has_camera else "ready")),
                    "error": self.pose_error,
                }
            )
            payload: dict[str, Any] = {
                "server_time_unix": round(now, 3),
                "auth_enabled": bool(self.cfg["server"].get("auth_token")),
                "exercises_version": ex_version,
                "config_error": cfg_err,
                "camera": cam_status,
                "pose": pose_info,
                "units": self.cfg["units"],
                "calibration_dir": str(self.calibration_dir),
                "workout": self._workout_cache,
                "free_exercise_id": self._free_exercise_id,
                "free_last_set": self._free_last_set,
                "detector": self._tracker.status() if self._tracker else None,
                "tracker_warning": self._tracker_warning,
                "last_event": last_ev,
                "recording": {
                    "active": rec is not None,
                    "finalizing": self._recording_finalizing,
                    "exercise_id": rec.exercise_id if rec else None,
                    "frames": rec.frames if rec else 0,
                    "elapsed_s": round(now - rec.started_at, 1) if rec else 0.0,
                },
            }
            self._snapshot = payload

    def snapshot_state(self, *, include_exercises: bool = False) -> dict[str, Any]:
        """Lock-free lightweight state read for SSE and /api/state."""
        self._publish_snapshot()
        payload = dict(self._snapshot)
        if include_exercises:
            payload["exercises"] = [s.to_dict() for s in self.registry.list()]
        return payload

    def _vision_loop(self) -> None:
        pose_dt = 1.0 / max(0.5, float(self.cfg["camera"]["pose_hz"]))
        last_idx = 0
        while not self._stop.is_set():
            if str(self.cfg["camera"]["source"]).lower() == "none":
                self._stop.wait(0.5)
                continue

            frame = self.camera.wait_next(last_idx, timeout=0.4)
            if frame is None:
                continue
            last_idx = frame.frame_index

            with self._lock:
                rec = self._recorder
                active = self._workout_cache
                self._sync_tracker_locked(active)
                tracker = self._tracker
                spec = self._tracker_spec
                estimator = self.estimator
                active_set = active.get("active_set") if active else None

            # Record raw camera frames independently of pose inference (zero inference coupling!).
            if rec is not None:
                if (time.time() - rec.started_at) >= MAX_RECORD_SECONDS:
                    log.warning(
                        "Auto-stopping calibration recording after %ds cap", int(MAX_RECORD_SECONDS)
                    )
                    threading.Thread(
                        target=self._auto_stop_recording, name="rec-autostop", daemon=True
                    ).start()
                else:
                    rec.enqueue(frame.bgr, frame.time_s)

            # Kick background pose loader if needed (never blocks vision loop!).
            if estimator is None and not self._pose_fatal:
                self._kick_pose_loader()

            need_pose = tracker is not None or self._preview_viewers > 0
            sample: PoseSample | None = None
            ran_pose = False
            if (
                need_pose
                and estimator is not None
                and (frame.time_s - self._last_pose_time) >= pose_dt * 0.9
            ):
                try:
                    sample = estimator.detect(
                        frame.bgr, time_s=frame.time_s, frame_index=frame.frame_index
                    )
                    ran_pose = True
                    self._last_pose_time = frame.time_s
                    with self._lock:
                        self._last_sample = sample
                except Exception as exc:  # noqa: BLE001
                    log.exception("Pose detection error")
                    with self._lock:
                        self.pose_error = f"Pose error: {exc}"

            bar_ev: dict[str, Any] | None = None
            if spec is not None and spec.bar_roi is not None:
                bar_ev = measure_bar_ridges(frame.bgr, roi=spec.bar_roi, polarity=spec.bar_polarity)

            completed = None
            if tracker is not None and (ran_pose or bar_ev is not None):
                completed = tracker.update(
                    sample if ran_pose else None,
                    time_s=frame.time_s,
                    bar_evidence=bar_ev,
                )
                if tracker.last_counter_error:
                    with self._lock:
                        self._tracker_warning = tracker.last_counter_error

            # Persist auto-logged set OUTSIDE self._lock so SQLite commit never blocks SSE/preview.
            if completed is not None and completed.rejected_reason is None:
                if active_set is not None:
                    updated = self.store.log_set(
                        active_set["id"],
                        reps=completed.reps,
                        source=f"camera:{completed.count_method}",
                        only_if_pending=True,
                    )
                    if updated is not None:
                        with self._lock:
                            self._workout_cache = updated
                            self._last_event = {
                                "type": "set_logged",
                                "at": time.time(),
                                "exercise_id": completed.exercise_id,
                                "reps": completed.reps,
                                "method": completed.count_method,
                                "reason": completed.reason,
                            }
                            self._sync_tracker_locked(updated)
                else:
                    # Live Free-Count mode: show completed set cleanly without needing an active workout!
                    with self._lock:
                        self._free_last_set = {
                            "exercise_id": completed.exercise_id,
                            "reps": completed.reps,
                            "method": completed.count_method,
                            "reason": completed.reason,
                            "at": time.time(),
                        }
                        self._last_event = {
                            "type": "free_set",
                            "at": time.time(),
                            "exercise_id": completed.exercise_id,
                            "reps": completed.reps,
                            "method": completed.count_method,
                            "reason": completed.reason,
                        }
            elif completed is not None and completed.rejected_reason is not None:
                with self._lock:
                    self._last_event = {
                        "type": "window_rejected",
                        "at": time.time(),
                        "exercise_id": completed.exercise_id,
                        "reps": completed.reps,
                        "rejected_reason": completed.rejected_reason,
                    }

    def _auto_stop_recording(self) -> None:
        try:
            res = self.stop_recording()
            with self._lock:
                self._last_event = {
                    "type": "recording_saved",
                    "at": time.time(),
                    "clip": res.get("clip"),
                    "frames": res.get("frames"),
                    "reason": "max_duration_reached",
                }
        except Exception as exc:  # noqa: BLE001
            log.warning("Auto-stop recording failed: %s", exc)
