"""Thin FastAPI application assembling live tracking, workout log, auth, and instant clip inspection."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from gym_tracker.calibrate import (
    ensure_trace,
    load_trace,
    normalize_video_rotation,
    parse_expected_reps,
    read_trace_meta,
    read_truth,
    render_annotated_clip,
    replay_trace,
    sanitize_clip_stem,
    write_truth,
)
from gym_tracker.config import load_routines, resolve_min_joint_score
from gym_tracker.runtime import TrackingRuntime
from gym_tracker.security import (
    AUTH_COOKIE_NAME,
    AuthManager,
    apply_security_headers,
    authorize_request,
    mount_relative_path,
)
from gym_tracker.store import _UNSET
from gym_tracker.video import iter_clip_mjpeg_frames, render_clip_frame_jpeg

__all__ = ["AUTH_COOKIE_NAME", "TrackingRuntime", "create_app"]

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MiB cap for uploaded calibration clips
_VIDEO_EXTS = frozenset({".mp4", ".mov", ".webm", ".mkv"})


class WorkoutItemBody(BaseModel):
    exercise_id: str
    sets: int = Field(default=3, ge=1, le=30)
    target_reps: int | None = Field(default=8, ge=0, le=500)
    target_weight: float | None = Field(default=None, ge=0.0, le=2000.0)
    rest_s: int | None = Field(default=None, ge=0, le=3600)


class StartWorkoutBody(BaseModel):
    name: str = Field(default="Workout", max_length=120)
    items: list[WorkoutItemBody] = Field(min_length=1)


class AddSetBody(BaseModel):
    exercise_id: str
    target_reps: int | None = Field(default=8, ge=0, le=500)
    target_weight: float | None = Field(default=None, ge=0.0, le=2000.0)
    rest_s: int | None = Field(default=None, ge=0, le=3600)


class LogSetBody(BaseModel):
    reps: int = Field(ge=0, le=500)
    weight: float | None = Field(default=None, ge=0.0, le=2000.0)
    notes: str | None = Field(default=None, max_length=500)


class UpdatePendingSetBody(BaseModel):
    target_reps: int | None = Field(default=None, ge=0, le=500)
    target_weight: float | None = Field(default=None, ge=0.0, le=2000.0)
    notes: str | None = Field(default=None, max_length=500)


class PatchExerciseBody(BaseModel):
    bar_roi: list[float] | None = None
    bar_mode: str | None = None
    bar_polarity: str | None = None
    lift_zone_x: list[float] | None = None


class FreeExerciseBody(BaseModel):
    exercise_id: str


class StartRecordBody(BaseModel):
    exercise_id: str


class StopRecordBody(BaseModel):
    expected_reps: list[int] | None = None


class ReplayRequestBody(BaseModel):
    clip: str
    exercise_id: str


class RenderRequestBody(BaseModel):
    clip: str
    exercise_id: str


class TruthRequestBody(BaseModel):
    clip: str
    exercise_id: str
    expected_reps: list[int] = Field(min_length=1)


class LoginBody(BaseModel):
    token: str = Field(min_length=1, max_length=512)


def _safe_clip_path(calibration_dir: Path, rel_path: str) -> Path:
    if not rel_path or "\x00" in rel_path:
        raise HTTPException(status_code=400, detail="Invalid clip path")
    root = calibration_dir.resolve()
    try:
        candidate = (root / rel_path).resolve()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid clip path") from exc
    if root not in candidate.parents:
        raise HTTPException(status_code=400, detail="Invalid clip path")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Clip not found: {rel_path}")
    return candidate


def _is_source_video(path: Path) -> bool:
    low = path.name.lower()
    if path.name.startswith("."):
        return False
    return (
        path.suffix.lower() in _VIDEO_EXTS
        and not low.endswith(".overlay.mp4")
        and not low.endswith(".raw.mp4")
    )


def create_app(
    config_dir: Path = Path("config"),
    *,
    overrides: dict[str, Any] | None = None,
    allow_any_host: bool = False,
    trust_proxy_headers: bool = False,
) -> FastAPI:
    runtime = TrackingRuntime(config_dir=config_dir, overrides=overrides)
    auth = AuthManager(
        runtime.cfg["server"].get("auth_token"), trust_proxy_headers=trust_proxy_headers
    )
    extra_hosts = frozenset(
        str(h).strip().lower() for h in (runtime.cfg["server"].get("allowed_hosts") or []) if h
    )
    allow_lan = bool(
        allow_any_host
        or auth.token
        or trust_proxy_headers
        or str(runtime.cfg["server"]["host"]) not in ("127.0.0.1", "localhost", "::1")
    )
    cal_sem = asyncio.Semaphore(1)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime.start()
        try:
            yield
        finally:
            runtime.stop()

    app = FastAPI(
        title="Open Gym Tracker",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.runtime = runtime

    @app.middleware("http")
    async def security_middleware(request: Request, call_next):
        denied = authorize_request(
            request,
            auth=auth,
            allow_lan_hosts=allow_lan,
            extra_hosts=extra_hosts,
            allow_testserver=False,
        )
        path = mount_relative_path(request)
        if denied is not None:
            return apply_security_headers(denied, path=path)
        response = await call_next(request)
        return apply_security_headers(response, path=path)

    # --- Static Web UI (zero external CDNs, 3 clean local files) ---

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            (WEB_DIR / "index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/style.css")
    def style_css() -> Response:
        return Response(
            content=(WEB_DIR / "style.css").read_text(encoding="utf-8"),
            media_type="text/css; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/app.js")
    def app_js() -> Response:
        return Response(
            content=(WEB_DIR / "app.js").read_text(encoding="utf-8"),
            media_type="application/javascript; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    # --- Auth ---

    @app.get("/api/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        if not auth.token:
            return {"auth_enabled": False, "authenticated": True}
        hdr = request.headers.get("authorization") or ""
        ok = (hdr.lower().startswith("bearer ") and auth.check_token(hdr[7:].strip())) or (
            auth.valid_cookie(request.cookies.get(AUTH_COOKIE_NAME))
        )
        return {"auth_enabled": True, "authenticated": ok}

    @app.post("/api/auth/login")
    def auth_login(body: LoginBody, request: Request, response: Response) -> dict[str, Any]:
        if not auth.token:
            return {"authenticated": True, "auth_enabled": False}
        client_ip = request.client.host if request.client else "unknown"
        if auth.is_rate_limited(client_ip):
            raise HTTPException(
                status_code=429,
                detail="Too many failed login attempts. Wait 60 seconds and try again.",
            )
        if not auth.check_token(body.token.strip()):
            auth.record_failure(client_ip)
            raise HTTPException(status_code=401, detail="Invalid access token")
        auth.clear_failures(client_ip)
        response.set_cookie(value=auth.issue_cookie(), **auth.cookie_kwargs(request))
        return {"authenticated": True, "auth_enabled": True}

    @app.post("/api/auth/logout")
    def auth_logout(request: Request, response: Response) -> dict[str, Any]:
        auth.revoke_cookie(request.cookies.get(AUTH_COOKIE_NAME))
        ck = auth.cookie_kwargs(request)
        response.delete_cookie(
            key=ck["key"],
            path=ck["path"],
            httponly=ck["httponly"],
            samesite=ck["samesite"],
            secure=ck["secure"],
        )
        return {"authenticated": False, "auth_enabled": bool(auth.token)}

    # --- Live State, Free-Count & MJPEG Preview ---

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return await asyncio.to_thread(runtime.snapshot_state, include_exercises=True)

    @app.post("/api/live/exercise")
    def set_live_exercise(body: FreeExerciseBody) -> dict[str, Any]:
        try:
            ex_id = runtime.set_free_exercise(body.exercise_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"free_exercise_id": ex_id}

    @app.get("/api/events")
    async def stream_events(request: Request) -> StreamingResponse:
        session_cookie: str | None = getattr(request.state, "session_cookie", None)

        async def gen():
            while not runtime._stop.is_set():
                if await request.is_disconnected():
                    break
                if (
                    auth.token
                    and session_cookie is not None
                    and not auth.valid_cookie(session_cookie)
                ):
                    break
                payload = await asyncio.to_thread(runtime.snapshot_state, include_exercises=False)
                yield f"data: {json.dumps(payload)}\n\n"
                await asyncio.sleep(0.25 if (payload["workout"] or payload["detector"]) else 1.0)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store, private"},
        )

    @app.get("/api/snapshot.jpg")
    async def snapshot_jpg() -> Response:
        _, data = await asyncio.to_thread(runtime.get_preview_jpeg)
        if data is None:
            raise HTTPException(status_code=503, detail="No camera frame available")
        return Response(
            content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store, private"}
        )

    @app.get("/api/preview.mjpeg")
    async def preview_mjpeg(request: Request) -> StreamingResponse:
        session_cookie: str | None = getattr(request.state, "session_cookie", None)

        async def gen():
            with runtime._lock:
                runtime._preview_viewers += 1
            last_sent = -1
            try:
                while not runtime._stop.is_set():
                    if await request.is_disconnected():
                        break
                    if (
                        auth.token
                        and session_cookie is not None
                        and not auth.valid_cookie(session_cookie)
                    ):
                        break
                    idx, data = await asyncio.to_thread(runtime.get_preview_jpeg)
                    if data is not None and idx != last_sent:
                        last_sent = idx
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(data)).encode("ascii")
                            + b"\r\n\r\n"
                            + data
                            + b"\r\n"
                        )
                    await asyncio.sleep(0.04)
            finally:
                with runtime._lock:
                    runtime._preview_viewers = max(0, runtime._preview_viewers - 1)

        return StreamingResponse(
            gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, private"},
        )

    # --- Exercises & Optional Local Routines ---

    @app.get("/api/exercises")
    def list_exercises() -> list[dict[str, Any]]:
        return [s.to_dict() for s in runtime.registry.list()]

    @app.get("/api/routines")
    def get_routines() -> list[dict[str, Any]]:
        valid = {s.id for s in runtime.registry.list()}
        try:
            return load_routines(runtime.config_dir, valid_exercises=valid)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/exercises/{exercise_id}")
    def patch_exercise(exercise_id: str, body: PatchExerciseBody) -> dict[str, Any]:
        updates = body.model_dump(exclude_unset=True)
        try:
            spec = runtime.registry.patch_local(exercise_id, updates)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return spec.to_dict()

    # --- Workouts ---

    @app.post("/api/workouts/start")
    def start_workout(body: StartWorkoutBody) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for item in body.items:
            try:
                spec = runtime.registry.get(item.exercise_id)
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            items.append(
                {
                    "exercise_id": spec.id,
                    "sets": item.sets,
                    "target_reps": item.target_reps,
                    "target_weight": item.target_weight,
                    "rest_s": item.rest_s if item.rest_s is not None else spec.default_rest_s,
                }
            )
        try:
            workout = runtime.store.start_workout(name=body.name, items=items)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        runtime.refresh_workout_cache()
        return workout

    @app.post("/api/workouts/{workout_id}/sets")
    def add_set(workout_id: str, body: AddSetBody) -> dict[str, Any]:
        try:
            spec = runtime.registry.get(body.exercise_id)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            workout = runtime.store.add_set(
                workout_id,
                exercise_id=spec.id,
                target_reps=body.target_reps,
                target_weight=body.target_weight,
                rest_s=body.rest_s if body.rest_s is not None else spec.default_rest_s,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        runtime.refresh_workout_cache()
        return workout

    @app.post("/api/sets/{set_id}/log")
    def log_set(set_id: str, body: LogSetBody) -> dict[str, Any]:
        fields = body.model_fields_set
        weight_arg: Any = body.weight if "weight" in fields else _UNSET
        notes_arg = body.notes if "notes" in fields else None
        try:
            workout = runtime.store.log_set(
                set_id, reps=body.reps, weight=weight_arg, source="manual", notes=notes_arg
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        assert workout is not None
        runtime.refresh_workout_cache()
        return workout

    @app.patch("/api/sets/{set_id}")
    def update_pending_set(set_id: str, body: UpdatePendingSetBody) -> dict[str, Any]:
        fields = body.model_fields_set
        if not fields:
            raise HTTPException(status_code=400, detail="No fields provided")
        try:
            workout = runtime.store.update_pending_target(
                set_id,
                target_reps=body.target_reps if "target_reps" in fields else _UNSET,
                target_weight=body.target_weight if "target_weight" in fields else _UNSET,
                notes=body.notes if "notes" in fields else None,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        runtime.refresh_workout_cache()
        return workout

    @app.post("/api/sets/{set_id}/skip")
    def skip_set(set_id: str) -> dict[str, Any]:
        try:
            workout = runtime.store.skip_set(set_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        runtime.refresh_workout_cache()
        return workout

    @app.post("/api/workouts/{workout_id}/finish")
    def finish_workout(workout_id: str) -> dict[str, Any]:
        try:
            workout = runtime.store.finish_workout(workout_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        runtime.refresh_workout_cache()
        return workout

    @app.get("/api/history")
    def get_history(limit: int = Query(default=20, ge=1, le=200)) -> list[dict[str, Any]]:
        return runtime.store.list_history(limit=limit)

    # --- Calibration, Recording & Universal Codec-Free Clip Player ---

    @app.post("/api/calibration/record/start")
    def cal_start(body: StartRecordBody) -> dict[str, Any]:
        try:
            return runtime.start_recording(body.exercise_id)
        except (KeyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/calibration/record/stop")
    async def cal_stop(body: StopRecordBody) -> dict[str, Any]:
        expected: list[int] | None = None
        if body.expected_reps is not None:
            try:
                expected = parse_expected_reps(body.expected_reps)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        async with cal_sem:
            try:
                return await asyncio.to_thread(runtime.stop_recording, expected)
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/calibration/clips")
    def list_calibration_clips() -> list[dict[str, Any]]:
        cal = runtime.calibration_dir
        if not cal.is_dir():
            return []
        raw_items: list[tuple[float, dict[str, Any]]] = []
        for vid in cal.rglob("*"):
            if not vid.is_file() or not _is_source_video(vid):
                continue
            rel_path = vid.relative_to(cal)
            if any(part.startswith(".") for part in rel_path.parts):
                continue
            rel = rel_path.as_posix()
            trace = vid.with_suffix(".poses.jsonl")
            truth_data = read_truth(vid.with_suffix(".truth.json"))
            expected = truth_data.get("expected_reps") if truth_data else None
            ex_id = (truth_data.get("exercise_id") if truth_data else None) or (
                rel_path.parts[0] if len(rel_path.parts) > 1 else None
            )
            try:
                mtime = vid.stat().st_mtime
                size_mb = round(vid.stat().st_size / (1024 * 1024), 2)
            except OSError:
                continue
            raw_items.append(
                (
                    mtime,
                    {
                        "clip": rel,
                        "name": vid.name,
                        "exercise_id": ex_id,
                        "has_trace": trace.is_file(),
                        "expected_reps": expected,
                        "size_mb": size_mb,
                        "video_url": f"./api/calibration/video/{quote(rel, safe='/')}",
                    },
                )
            )
        # Newest clips first so freshly recorded/uploaded clips appear right at the top.
        raw_items.sort(key=lambda item: (-item[0], item[1]["clip"]))
        return [item for _, item in raw_items]

    @app.get("/api/calibration/video/{clip_path:path}")
    def get_calibration_video(clip_path: str) -> FileResponse:
        path = _safe_clip_path(runtime.calibration_dir, clip_path)
        if path.suffix.lower() not in _VIDEO_EXTS:
            raise HTTPException(status_code=400, detail="Not a supported video file")
        media = "video/webm" if path.suffix.lower() == ".webm" else "video/mp4"
        return FileResponse(path, media_type=media)

    @app.get("/api/calibration/frame.jpg")
    async def get_calibration_frame(
        clip: str = Query(..., min_length=1),
        t: float = Query(default=0.0, ge=0.0),
        overlay: bool = Query(default=False),
        exercise_id: str | None = Query(default=None),
    ) -> Response:
        """Serve one exact decoded JPEG frame with optional instant pose/barbell/rep overlay."""
        video_path = _safe_clip_path(runtime.calibration_dir, clip)
        spec = None
        trace = None
        rot = 0
        mjs = resolve_min_joint_score(runtime.cfg)
        tpath = video_path.with_suffix(".poses.jsonl")
        if tpath.is_file():
            meta = read_trace_meta(tpath)
            rot = int(meta.get("rotate") or 0)
            mjs = resolve_min_joint_score(runtime.cfg, meta)
        if overlay and exercise_id and tpath.is_file():
            try:
                spec = runtime.registry.get(exercise_id)
                trace = await asyncio.to_thread(load_trace, tpath)
            except (KeyError, ValueError):
                spec = None
        try:
            jpg = await asyncio.to_thread(
                render_clip_frame_jpeg,
                video_path,
                t_s=t,
                overlay=overlay,
                trace=trace,
                spec=spec,
                rotate=rot,
                min_joint_score=mjs,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store, private"}
        )

    @app.get("/api/calibration/stream.mjpeg")
    async def stream_calibration_clip(
        request: Request,
        clip: str = Query(..., min_length=1),
        start: float = Query(default=0.0, ge=0.0),
        speed: float = Query(default=1.0, ge=0.25, le=2.0),
        overlay: bool = Query(default=False),
        exercise_id: str | None = Query(default=None),
    ) -> StreamingResponse:
        """Codec-free real-time paced MJPEG clip playback with instant overlay toggle."""
        session_cookie: str | None = getattr(request.state, "session_cookie", None)
        video_path = _safe_clip_path(runtime.calibration_dir, clip)
        spec = None
        trace = None
        rot = 0
        mjs = resolve_min_joint_score(runtime.cfg)
        tpath = video_path.with_suffix(".poses.jsonl")
        if tpath.is_file():
            meta = read_trace_meta(tpath)
            rot = int(meta.get("rotate") or 0)
            mjs = resolve_min_joint_score(runtime.cfg, meta)
        if overlay and exercise_id and tpath.is_file():
            try:
                spec = runtime.registry.get(exercise_id)
                trace = await asyncio.to_thread(load_trace, tpath)
            except (KeyError, ValueError):
                spec = None

        stop_ev = threading.Event()
        it = iter_clip_mjpeg_frames(
            video_path,
            start_s=start,
            speed=speed,
            overlay=overlay,
            trace=trace,
            spec=spec,
            rotate=rot,
            min_joint_score=mjs,
            stop_event=stop_ev,
        )

        async def gen():
            try:
                while not runtime._stop.is_set() and not stop_ev.is_set():
                    if await request.is_disconnected():
                        break
                    if (
                        auth.token
                        and session_cookie is not None
                        and not auth.valid_cookie(session_cookie)
                    ):
                        break
                    chunk = await asyncio.to_thread(next, it, None)
                    if chunk is None:
                        break
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(chunk)).encode("ascii")
                        + b"\r\n\r\n"
                        + chunk
                        + b"\r\n"
                    )
            finally:
                stop_ev.set()
                try:
                    it.close()
                except ValueError:
                    # Worker thread is still exiting via stop_ev; it closes cap in its own finally.
                    pass

        return StreamingResponse(
            gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, private"},
        )

    @app.post("/api/calibration/truth")
    def save_calibration_truth(body: TruthRequestBody) -> dict[str, Any]:
        video_path = _safe_clip_path(runtime.calibration_dir, body.clip)
        try:
            spec = runtime.registry.get(body.exercise_id)
            vals = parse_expected_reps(body.expected_reps)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        write_truth(video_path.with_suffix(".truth.json"), spec.id, vals)
        return {"clip": body.clip, "exercise_id": spec.id, "expected_reps": vals}

    @app.post("/api/calibration/import")
    async def import_calibration_video(
        request: Request,
        exercise_id: str = Query(...),
        filename: str = Query(default="clip.mp4"),
        expected_reps: str | None = Query(default=None),
        rotate: int = Query(default=0),
    ) -> dict[str, Any]:
        if rotate not in (0, 90, 180, 270):
            raise HTTPException(status_code=400, detail="rotate must be 0, 90, 180, or 270")
        try:
            spec = runtime.registry.get(exercise_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        parsed_expected: list[int] | None = None
        if expected_reps is not None and expected_reps.strip():
            try:
                parsed_expected = parse_expected_reps(expected_reps)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        raw_cl = request.headers.get("content-length")
        if raw_cl is not None:
            try:
                cl_int = int(raw_cl)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid Content-Length") from exc
            if cl_int > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Video exceeds 512 MiB upload limit")

        ext = Path(filename).suffix.lower()
        if ext not in _VIDEO_EXTS:
            ext = ".mp4"
        safe_stem = sanitize_clip_stem(filename)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dest_dir = runtime.calibration_dir / spec.id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_video = dest_dir / f"{stamp}-{uuid.uuid4().hex[:4]}_{safe_stem}{ext}"

        stage_dir = Path(tempfile.mkdtemp(prefix=".imp-", dir=str(dest_dir)))
        staged_video = stage_dir / dest_video.name
        written = 0
        try:
            with staged_video.open("wb") as fh:
                async for chunk in request.stream():
                    written += len(chunk)
                    if written > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Video exceeds 512 MiB limit")
                    await asyncio.to_thread(fh.write, chunk)
            if written == 0:
                raise HTTPException(status_code=400, detail="Empty upload")

            async with cal_sem:
                if rotate:
                    await asyncio.to_thread(normalize_video_rotation, staged_video, rotate)
                staged_trace = await asyncio.to_thread(
                    ensure_trace,
                    staged_video,
                    spec,
                    config_dir=runtime.config_dir,
                    gym_cfg=runtime.cfg,
                    rotate=0,
                    force=True,
                )
                os.replace(staged_video, dest_video)
                dest_trace = dest_video.with_suffix(".poses.jsonl")
                os.replace(staged_trace, dest_trace)
                if parsed_expected is not None:
                    write_truth(dest_video.with_suffix(".truth.json"), spec.id, parsed_expected)
                meta = read_trace_meta(dest_trace)
                mjs = resolve_min_joint_score(runtime.cfg, meta)
                trace = await asyncio.to_thread(load_trace, dest_trace)
                report = replay_trace(
                    trace, spec, expected_reps=parsed_expected, min_joint_score=mjs
                )
        except HTTPException:
            raise
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            try:
                for p in stage_dir.iterdir():
                    p.unlink(missing_ok=True)
                stage_dir.rmdir()
            except OSError:
                pass

        rel = dest_video.relative_to(runtime.calibration_dir).as_posix()
        return {
            "clip": rel,
            "video_url": f"./api/calibration/video/{quote(rel, safe='/')}",
            "report": report,
        }

    @app.post("/api/calibration/replay")
    async def run_calibration_replay(body: ReplayRequestBody) -> dict[str, Any]:
        video_path = _safe_clip_path(runtime.calibration_dir, body.clip)
        try:
            spec = runtime.registry.get(body.exercise_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async with cal_sem:
            try:
                tpath = await asyncio.to_thread(
                    ensure_trace,
                    video_path,
                    spec,
                    config_dir=runtime.config_dir,
                    gym_cfg=runtime.cfg,
                )
                meta = read_trace_meta(tpath)
                truth = read_truth(video_path.with_suffix(".truth.json"))
                expected = truth.get("expected_reps") if truth else None
                mjs = resolve_min_joint_score(runtime.cfg, meta)
                trace = await asyncio.to_thread(load_trace, tpath)
                return replay_trace(trace, spec, expected_reps=expected, min_joint_score=mjs)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/calibration/render")
    async def render_calibration_overlay(body: RenderRequestBody) -> dict[str, Any]:
        """Export an annotated MP4 file on demand (kept for sharing/CLI parity)."""
        video_path = _safe_clip_path(runtime.calibration_dir, body.clip)
        try:
            spec = runtime.registry.get(body.exercise_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        out_mp4 = video_path.with_suffix(".overlay.mp4")

        async with cal_sem:
            try:
                tpath = await asyncio.to_thread(
                    ensure_trace,
                    video_path,
                    spec,
                    config_dir=runtime.config_dir,
                    gym_cfg=runtime.cfg,
                )
                meta = read_trace_meta(tpath)
                mjs = resolve_min_joint_score(runtime.cfg, meta)
                info = await asyncio.to_thread(
                    render_annotated_clip, video_path, tpath, spec, out_mp4, min_joint_score=mjs
                )
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        rel_out = out_mp4.relative_to(runtime.calibration_dir).as_posix()
        return {**info, "overlay_url": f"./api/calibration/video/{quote(rel_out, safe='/')}"}

    return app
