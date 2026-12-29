"""Tests for WorkoutStore, FastAPI security/routes, Free-Count, routines, clip player, and packaging."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from gym_tracker.calibrate import read_trace_meta
from gym_tracker.camera import redact_source
from gym_tracker.config import (
    BUNDLED_DEFAULTS_DIR,
    DEFAULT_CONFIG_DIR,
    load_exercises,
    load_gym_config,
    load_routines,
    patch_local_exercise,
    resolve_app_paths,
)
from gym_tracker.runtime import ClipRecorder, TrackingRuntime
from gym_tracker.server import AUTH_COOKIE_NAME, create_app
from gym_tracker.store import WorkoutStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _asgi_request_full(
    app: Any,
    method: str,
    path: str,
    body: dict[str, Any] | bytes | None = None,
    *,
    headers_extra: list[tuple[bytes, bytes]] | None = None,
    host: str = "127.0.0.1",
    root_path: str = "",
) -> tuple[int, bytes, list[tuple[bytes, bytes]]]:
    host_hdr = (b"host", host.encode("utf-8"))
    if isinstance(body, bytes):
        raw_body = body
        headers = [host_hdr, (b"content-length", str(len(raw_body)).encode())]
    elif body is not None:
        raw_body = json.dumps(body).encode("utf-8")
        headers = [
            host_hdr,
            (b"content-type", b"application/json"),
            (b"content-length", str(len(raw_body)).encode()),
        ]
    else:
        raw_body = b""
        headers = [host_hdr]
    if headers_extra:
        headers.extend(headers_extra)

    qs = b""
    if "?" in path:
        path, qs_str = path.split("?", 1)
        qs = qs_str.encode("utf-8")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "root_path": root_path,
        "path": f"{root_path}{path}" if root_path else path,
        "raw_path": (f"{root_path}{path}" if root_path else path).encode("utf-8"),
        "query_string": qs,
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 80),
    }

    sent = False
    status_code = 500
    resp_headers: list[tuple[bytes, bytes]] = []
    chunks: list[bytes] = []

    async def _run() -> None:
        done = asyncio.Event()

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(msg: dict[str, Any]) -> None:
            nonlocal status_code
            if msg["type"] == "http.response.start":
                status_code = int(msg["status"])
                resp_headers.extend(msg.get("headers") or [])
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    done.set()

        await app(scope, receive, send)

    asyncio.run(_run())
    return status_code, b"".join(chunks), resp_headers


def _req(
    app: Any,
    method: str,
    path: str,
    body: dict[str, Any] | bytes | None = None,
    *,
    headers_extra: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, bytes]:
    code, raw, _ = _asgi_request_full(app, method, path, body, headers_extra=headers_extra)
    return code, raw


def test_redact_rtsp_credentials() -> None:
    assert (
        redact_source("rtsp://admin:s3cr3t@10.0.0.5:554/stream1") == "rtsp://10.0.0.5:554/stream1"
    )
    assert redact_source(0) == 0


def test_store_atomic_rollback_provenance_and_finished_guards() -> None:
    store = WorkoutStore(":memory:")
    w = store.start_workout(
        name="Session",
        items=[
            {
                "exercise_id": "barbell_squat",
                "sets": 2,
                "target_reps": 5,
                "target_weight": 80.0,
                "rest_s": 120,
            }
        ],
    )
    with pytest.raises(ValueError):
        store.start_workout(name="Bad", items=[{"exercise_id": "barbell_squat", "sets": 999}])
    assert store.get_active_workout()["id"] == w["id"]

    s1, s2 = w["sets"][0]["id"], w["sets"][1]["id"]
    w = store.update_pending_target(s1, target_reps=6, target_weight=85.0)
    assert w["sets"][0]["status"] == "pending" and w["sets"][0]["target_reps"] == 6

    w = store.log_set(s1, reps=6, source="bar_racked", only_if_pending=True)
    assert w is not None and w["sets"][0]["camera_reps"] == 6
    assert store.log_set(s1, reps=9, source="bar_racked", only_if_pending=True) is None

    w = store.log_set(s1, reps=5, weight=None, source="manual")
    assert w["sets"][0]["actual_reps"] == 5 and w["sets"][0]["camera_reps"] == 6
    assert w["sets"][0]["source"] == "camera_edited" and w["sets"][0]["actual_weight"] is None

    # Finished workout has active_set=None and refuses pending target edit / skip on remaining sets
    w_fin = store.finish_workout(w["id"])
    assert w_fin["status"] == "finished" and w_fin["active_set"] is None
    with pytest.raises(ValueError):
        store.update_pending_target(s2, target_reps=10)
    with pytest.raises(ValueError):
        store.skip_set(s2)

    # list_history returns finished workouts with their sets in 2 queries
    hist = store.list_history(limit=10)
    assert len(hist) == 1 and hist[0]["id"] == w["id"] and len(hist[0]["sets"]) == 2

    with pytest.raises(KeyError):
        store.add_set("w-missing", exercise_id="barbell_squat")
    store.close()


def test_server_security_local_yaml_clip_player_and_import(
    tmp_path: Path, make_isolated_config: Callable[..., Path]
) -> None:
    cfg_dir = make_isolated_config(tmp_path, pose_backend="mock", auth_token="topsecret")
    orig_ex_text = (cfg_dir / "exercises.yaml").read_text(encoding="utf-8")
    app = create_app(config_dir=cfg_dir, overrides={"camera_source": "none"})
    auth = [(b"authorization", b"Bearer topsecret")]
    same_origin = [(b"origin", b"http://127.0.0.1")]

    try:
        assert _req(app, "GET", "/api/state")[0] == 401
        assert _req(app, "GET", "/api/state?token=topsecret")[0] == 401
        assert (
            _req(app, "POST", "/api/auth/login", {"token": "wrong"}, headers_extra=same_origin)[0]
            == 401
        )

        # Static web assets served cleanly
        assert _req(app, "GET", "/style.css")[0] == 200
        assert _req(app, "GET", "/app.js")[0] == 200

        code, _, login_headers = _asgi_request_full(
            app, "POST", "/api/auth/login", {"token": "topsecret"}, headers_extra=same_origin
        )
        assert code == 200
        set_cookie = next(v.decode() for k, v in login_headers if k.lower() == b"set-cookie")
        assert f"{AUTH_COOKIE_NAME}=" in set_cookie and "httponly" in set_cookie.lower()
        cookie_pair = set_cookie.split(";", 1)[0].encode()
        cookie_hdr = [(b"cookie", cookie_pair)]
        cookie_write = cookie_hdr + same_origin

        code, raw = _req(app, "GET", "/api/state", headers_extra=cookie_hdr)
        st = json.loads(raw)
        assert code == 200 and len(st["exercises"]) == 11
        assert any(ex["id"] == "bodyweight_squat" for ex in st["exercises"])
        assert any(ex["id"] == "push_up" for ex in st["exercises"])

        # Cookie-authenticated writes require Origin/Referer
        assert (
            _req(
                app,
                "POST",
                "/api/workouts/start",
                {"name": "NoOrigin", "items": [{"exercise_id": "barbell_squat", "sets": 1}]},
                headers_extra=cookie_hdr,
            )[0]
            == 403
        )
        assert _req(app, "GET", "/api/state", headers_extra=auth)[0] == 200

        # CSRF Origin mismatch blocked
        assert (
            _req(
                app,
                "POST",
                "/api/workouts/start",
                {"name": "X", "items": [{"exercise_id": "barbell_squat", "sets": 1}]},
                headers_extra=auth + [(b"origin", b"http://evil.example")],
            )[0]
            == 403
        )

        # PATCH saves to gitignored config/local.yaml and preserves comments in exercises.yaml
        code, raw = _req(
            app,
            "PATCH",
            "/api/exercises/overhead_press",
            {"bar_roi": [0.1, 0.05, 0.9, 0.45], "bar_mode": "free", "bar_polarity": "dark"},
            headers_extra=auth,
        )
        assert code == 200 and json.loads(raw)["bar_polarity"] == "dark"
        assert (cfg_dir / "exercises.yaml").read_text(encoding="utf-8") == orig_ex_text
        assert (cfg_dir / "local.yaml").is_file()

        assert (
            _req(
                app,
                "PATCH",
                "/api/exercises/overhead_press",
                {"bar_roi": [0.5, 0.5, 0.51, 0.51]},
                headers_extra=auth,
            )[0]
            == 400
        )

        # Import landscape 320x240 MP4 with rotate=90 -> physically normalized upright
        mp4 = tmp_path / "upload.mp4"
        writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        for _ in range(25):
            writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
        writer.release()
        code, raw = _req(
            app,
            "POST",
            "/api/calibration/import?exercise_id=barbell_squat&filename=my_squats.mp4&expected_reps=2&rotate=90",
            mp4.read_bytes(),
            headers_extra=cookie_write,
        )
        assert code == 200
        assert json.loads(raw)["report"]["frames_total"] == 25

        code, raw = _req(app, "GET", "/api/calibration/clips", headers_extra=cookie_hdr)
        assert code == 200 and len(json.loads(raw)) == 1
        clip_rel = json.loads(raw)[0]["clip"]

        # Codec-free instant frame.jpg (overlay=1 & overlay=0) and stream.mjpeg endpoints
        c_f1, jpg_on = _req(
            app,
            "GET",
            f"/api/calibration/frame.jpg?clip={clip_rel}&exercise_id=barbell_squat&t=0.5&overlay=1",
            headers_extra=cookie_hdr,
        )
        c_f0, jpg_off = _req(
            app,
            "GET",
            f"/api/calibration/frame.jpg?clip={clip_rel}&exercise_id=barbell_squat&t=0.5&overlay=0",
            headers_extra=cookie_hdr,
        )
        assert c_f1 == 200 and jpg_on[:2] == b"\xff\xd8"
        assert c_f0 == 200 and jpg_off[:2] == b"\xff\xd8"
        assert jpg_on != jpg_off

        c_st, mjpeg_raw = _req(
            app,
            "GET",
            f"/api/calibration/stream.mjpeg?clip={clip_rel}&exercise_id=barbell_squat&start=0&speed=2&overlay=1",
            headers_extra=cookie_hdr,
        )
        assert c_st == 200 and b"image/jpeg" in mjpeg_raw

        # Render standalone overlay stays upright portrait
        code, raw = _req(
            app,
            "POST",
            "/api/calibration/render",
            {"clip": clip_rel, "exercise_id": "barbell_squat"},
            headers_extra=cookie_write,
        )
        assert code == 200
        overlay_rel = (
            json.loads(raw)["overlay_url"].lstrip(".").removeprefix("/api/calibration/video/")
        )
        cap = cv2.VideoCapture(str(tmp_path / "config_cal" / overlay_rel))
        ov_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ov_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        assert ov_w < ov_h, f"Expected portrait overlay after rotate=90, got {ov_w}x{ov_h}"

        code, _ = _req(
            app,
            "POST",
            "/api/calibration/replay",
            {"clip": clip_rel, "exercise_id": "barbell_squat", "reextract_bar": True},
            headers_extra=cookie_write,
        )
        assert code == 200
        trace_file = (tmp_path / "config_cal" / clip_rel).with_suffix(".poses.jsonl")
        assert read_trace_meta(trace_file).get("rotate") == 0

        assert _req(app, "POST", "/api/auth/logout", headers_extra=cookie_write)[0] == 200
        assert _req(app, "GET", "/api/state", headers_extra=cookie_hdr)[0] == 401
    finally:
        app.state.runtime.stop()


def test_bundled_defaults_parity_and_gym_tracker_home_stability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bundled defaults stay unconditionally synced with config/ and GYM_TRACKER_HOME never shifts root."""
    for fname in ("gym.yaml", "exercises.yaml"):
        assert (BUNDLED_DEFAULTS_DIR / fname).read_text(encoding="utf-8") == (
            REPO_ROOT / "config" / fname
        ).read_text(encoding="utf-8")

    # Empty dir with GYM_TRACKER_HOME: saving local.yaml must resolve to the SAME root on restart
    home_dir = tmp_path / "ogt_home"
    work_dir = tmp_path / "ro_cwd"
    work_dir.mkdir()
    monkeypatch.setenv("GYM_TRACKER_HOME", str(home_dir))
    monkeypatch.chdir(work_dir)

    p1 = resolve_app_paths(DEFAULT_CONFIG_DIR)
    assert p1.base_dir == home_dir.resolve()
    assert p1.local_yaml == home_dir.resolve() / "config" / "local.yaml"

    # Patch local.yaml (even when exercises: null) and re-resolve -> root stays home_dir!
    p1.local_yaml.parent.mkdir(parents=True, exist_ok=True)
    p1.local_yaml.write_text("exercises: null\n", encoding="utf-8")
    patched = patch_local_exercise(
        DEFAULT_CONFIG_DIR / "exercises.yaml", "bench_press", {"bar_mode": "free"}
    )
    assert patched.bar_mode == "free" and p1.local_yaml.is_file()

    p2 = resolve_app_paths(DEFAULT_CONFIG_DIR)
    assert p2.base_dir == p1.base_dir and p2.local_yaml == p1.local_yaml
    assert load_gym_config(DEFAULT_CONFIG_DIR)["pose"]["backend"] == "rtmpose"
    specs = load_exercises(DEFAULT_CONFIG_DIR / "exercises.yaml")
    assert len(specs) == 11 and specs["bench_press"].bar_mode == "free"


def test_live_free_count_routines_and_clip_recorder_resize(
    tmp_path: Path, make_isolated_config: Callable[..., Path]
) -> None:
    """Live camera counts reps in Free-Count mode before any workout; routines load from local.yaml."""
    cfg_dir = make_isolated_config(
        tmp_path,
        pose_backend="mock",
        extra_local={
            "routines": [
                {
                    "name": "Day A — Lower",
                    "items": [
                        {
                            "exercise_id": "bodyweight_squat",
                            "sets": 3,
                            "target_reps": 10,
                            "rest_s": 60,
                        },
                        {"exercise_id": "push_up", "sets": 3, "target_reps": 12, "rest_s": 60},
                    ],
                }
            ]
        },
    )
    routines = load_routines(cfg_dir)
    assert len(routines) == 1 and routines[0]["name"] == "Day A — Lower"

    mp4 = tmp_path / "cam.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    for _ in range(30):
        writer.write(np.full((240, 320, 3), 30, dtype=np.uint8))
    writer.release()

    app = create_app(config_dir=cfg_dir, overrides={"camera_source": str(mp4)})
    rt: TrackingRuntime = app.state.runtime
    rt.start()
    try:
        # Without any workout started, detector is ALREADY active in Free-Count mode (bodyweight_squat)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = rt.snapshot_state()
            if st["camera"]["frame_index"] >= 5 and st["detector"] is not None:
                break
            time.sleep(0.05)
        st = rt.snapshot_state()
        assert st["workout"] is None
        assert st["free_exercise_id"] == "bodyweight_squat"
        assert st["detector"]["exercise_id"] == "bodyweight_squat"

        # Switch live Free-Count exercise via API
        c_sw, raw_sw = _req(
            app,
            "POST",
            "/api/live/exercise",
            {"exercise_id": "push_up"},
            headers_extra=[(b"origin", b"http://127.0.0.1")],
        )
        assert c_sw == 200 and json.loads(raw_sw)["free_exercise_id"] == "push_up"

        # Routines endpoint returns configured local.yaml presets
        c_rt, raw_rt = _req(app, "GET", "/api/routines")
        assert c_rt == 200 and json.loads(raw_rt)[0]["name"] == "Day A — Lower"

        # Preview JPEG is produced on demand cleanly
        _, jpeg = rt.get_preview_jpeg()
        assert jpeg is not None and jpeg[:2] == b"\xff\xd8"
    finally:
        rt.stop()

    # ClipRecorder stages outside clip listing and survives mid-recording resolution change
    rec_cal = tmp_path / "rec_cal"
    rec = ClipRecorder(
        calibration_dir=rec_cal, exercise_id="bodyweight_squat", width=320, height=240, fps=15.0
    )
    for i in range(6):
        shape = (240, 320, 3) if i < 3 else (480, 640, 3)
        rec.enqueue(np.full(shape, 50 + i * 10, dtype=np.uint8), i * (1.0 / 15.0))
    # Before finish, final clip does NOT exist yet (staged in hidden .rec-* dir)
    assert not rec.final_video_path.exists()
    out_meta = rec.finish()
    assert out_meta["frames"] == 6 and Path(out_meta["video"]).is_file()


def test_unauthenticated_host_guard_blocks_dns_rebinding_even_with_lan_opt_in(
    tmp_path: Path, make_isolated_config: Callable[..., Path]
) -> None:
    """Loopback-only by default; --allow-unauthenticated allows RFC-1918/.local/allowed_hosts, NEVER public hosts."""
    cfg_dir = make_isolated_config(tmp_path, pose_backend="mock", allowed_hosts=["gym.home"])

    app_local = create_app(config_dir=cfg_dir, overrides={"camera_source": "none"})
    try:
        assert (
            _asgi_request_full(app_local, "GET", "/api/state", host="192.168.1.50:8080")[0] == 403
        )
        assert _asgi_request_full(app_local, "GET", "/api/state", host="evil.com")[0] == 403
        assert _asgi_request_full(app_local, "GET", "/api/state", host="127.0.0.1:8080")[0] == 200
        assert _asgi_request_full(app_local, "GET", "/api/state", host="gym.home:8080")[0] == 200
    finally:
        app_local.state.runtime.stop()

    app_lan = create_app(
        config_dir=cfg_dir, overrides={"camera_source": "none"}, allow_any_host=True
    )
    try:
        assert _asgi_request_full(app_lan, "GET", "/api/state", host="192.168.1.50:8080")[0] == 200
        assert _asgi_request_full(app_lan, "GET", "/api/state", host="gym.local:8080")[0] == 200
        assert _asgi_request_full(app_lan, "GET", "/api/state", host="gym.home")[0] == 200
        # Public / DNS-rebinding hosts remain strictly blocked even under --allow-unauthenticated!
        assert _asgi_request_full(app_lan, "GET", "/api/state", host="evil.com")[0] == 403
        assert _asgi_request_full(app_lan, "GET", "/api/state", host="198.51.100.10:8080")[0] == 403
    finally:
        app_lan.state.runtime.stop()


def test_web_ui_has_no_external_cdn_requests() -> None:
    """100% local UI across HTML, CSS, and JS must never fetch external CDN assets."""
    web_dir = REPO_ROOT / "src" / "gym_tracker" / "web"
    for fname in ("index.html", "style.css", "app.js"):
        text = (web_dir / fname).read_text(encoding="utf-8")
        assert "https://" not in text, f"Unexpected https:// in {fname}"
        assert "fonts.googleapis.com" not in text


def test_pose_initialization_does_not_block_server_start(
    tmp_path: Path, make_isolated_config: Callable[..., Path], monkeypatch: Any
) -> None:
    cfg_dir = make_isolated_config(tmp_path, pose_backend="rtmpose")
    release_init = __import__("threading").Event()

    def slow_create(*_args: Any, **_kwargs: Any) -> Any:
        from gym_tracker.pose.base import MockPoseEstimator

        release_init.wait(timeout=2.0)
        return MockPoseEstimator()

    monkeypatch.setattr("gym_tracker.runtime.create_pose_estimator", slow_create)
    mp4 = tmp_path / "cam.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120))
    for _ in range(5):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    rt = TrackingRuntime(config_dir=cfg_dir, overrides={"camera_source": str(mp4)})
    t0 = time.monotonic()
    rt.start()
    elapsed = time.monotonic() - t0
    try:
        assert elapsed < 0.5
        assert rt.snapshot_state()["pose"]["state"] == "loading"
        release_init.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and rt.estimator is None:
            time.sleep(0.02)
        assert rt.estimator is not None
        assert rt.snapshot_state()["pose"]["backend"] == "mock"
    finally:
        release_init.set()
        rt.stop()


def test_zero_rest_set_does_not_create_expired_rest_deadline(tmp_path: Path) -> None:
    store = WorkoutStore(tmp_path / "rest0.sqlite3")
    try:
        w = store.start_workout(
            name="Zero Rest",
            items=[
                {"exercise_id": "bench_press", "sets": 1, "target_reps": 5, "rest_s": 0},
                {"exercise_id": "chin_up", "sets": 1, "target_reps": 5, "rest_s": 90},
            ],
        )
        w2 = store.log_set(w["sets"][0]["id"], reps=5, weight=80.0)
        assert w2["rest_deadline_unix"] is None
        assert w2["active_set"]["exercise_id"] == "chin_up"
    finally:
        store.close()


def test_editing_finished_workout_preserves_live_active_workout(
    tmp_path: Path, make_isolated_config: Callable[..., Path]
) -> None:
    cfg_dir = make_isolated_config(tmp_path, pose_backend="mock")
    app = create_app(config_dir=cfg_dir, overrides={"camera_source": "none"})
    try:
        c1, raw1, _ = _asgi_request_full(
            app,
            "POST",
            "/api/workouts/start",
            {"name": "Old", "items": [{"exercise_id": "barbell_squat", "sets": 1}]},
        )
        assert c1 == 200
        w1 = json.loads(raw1)
        old_set_id = w1["sets"][0]["id"]
        assert _asgi_request_full(app, "POST", f"/api/workouts/{w1['id']}/finish")[0] == 200

        c2, raw2, _ = _asgi_request_full(
            app,
            "POST",
            "/api/workouts/start",
            {"name": "Live", "items": [{"exercise_id": "bench_press", "sets": 2}]},
        )
        assert c2 == 200
        w2 = json.loads(raw2)

        assert (
            _asgi_request_full(
                app, "POST", f"/api/sets/{old_set_id}/log", {"reps": 7, "weight": 95.0}
            )[0]
            == 200
        )
        st = app.state.runtime.snapshot_state()
        assert st["workout"] is not None and st["workout"]["id"] == w2["id"]
    finally:
        app.state.runtime.stop()


def test_logout_terminates_active_camera_and_sse_streams(
    tmp_path: Path, make_isolated_config: Callable[..., Path], monkeypatch: Any
) -> None:
    cfg_dir = make_isolated_config(tmp_path, pose_backend="mock")
    monkeypatch.setenv("GYM_TRACKER_TOKEN", "stream-secret")

    mp4 = tmp_path / "cam.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for _ in range(15):
        writer.write(np.full((120, 160, 3), 50, dtype=np.uint8))
    writer.release()

    app = create_app(config_dir=cfg_dir, overrides={"camera_source": str(mp4)})
    app.state.runtime.start()
    try:
        code, _, hdrs = _asgi_request_full(
            app, "POST", "/api/auth/login", {"token": "stream-secret"}
        )
        assert code == 200
        cookie_hdr = next(v.decode() for k, v in hdrs if k.lower() == b"set-cookie")
        cookie_pair = cookie_hdr.split(";", 1)[0]

        async def _verify_stream_closes(stream_path: str) -> None:
            got_first = asyncio.Event()
            stream_done = asyncio.Event()
            chunks: list[bytes] = []

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": stream_path,
                "raw_path": stream_path.encode(),
                "query_string": b"",
                "headers": [
                    (b"host", b"127.0.0.1"),
                    (b"cookie", cookie_pair.encode("utf-8")),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 80),
            }

            async def receive() -> dict[str, Any]:
                await stream_done.wait()
                return {"type": "http.disconnect"}

            async def send(msg: dict[str, Any]) -> None:
                if msg["type"] == "http.response.body":
                    body = msg.get("body", b"")
                    if body:
                        chunks.append(body)
                        got_first.set()
                    if not msg.get("more_body", False):
                        stream_done.set()

            task = asyncio.create_task(app(scope, receive, send))
            await asyncio.wait_for(got_first.wait(), timeout=2.0)
            logout_scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/auth/logout",
                "raw_path": b"/api/auth/logout",
                "query_string": b"",
                "headers": [
                    (b"host", b"127.0.0.1"),
                    (b"origin", b"http://127.0.0.1"),
                    (b"cookie", cookie_pair.encode("utf-8")),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 80),
            }

            async def _recv_empty() -> dict[str, Any]:
                return {"type": "http.request", "body": b"", "more_body": False}

            async def _send_noop(_msg: dict[str, Any]) -> None:
                pass

            await app(logout_scope, _recv_empty, _send_noop)
            await asyncio.wait_for(task, timeout=2.0)
            assert len(chunks) >= 1

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and app.state.runtime.get_preview_jpeg()[1] is None:
            time.sleep(0.05)

        asyncio.run(_verify_stream_closes("/api/preview.mjpeg"))

        code2, _, hdrs2 = _asgi_request_full(
            app, "POST", "/api/auth/login", {"token": "stream-secret"}
        )
        assert code2 == 200
        cookie_pair = next(v.decode() for k, v in hdrs2 if k.lower() == b"set-cookie").split(
            ";", 1
        )[0]
        asyncio.run(_verify_stream_closes("/api/events"))
    finally:
        app.state.runtime.stop()


def test_mounted_prefix_auth_proxy_headers_docs_disabled_and_throttling(
    tmp_path: Path, make_isolated_config: Callable[..., Path], monkeypatch: Any
) -> None:
    cfg_dir = make_isolated_config(tmp_path, pose_backend="mock")

    app_local = create_app(config_dir=cfg_dir, overrides={"camera_source": "none"})
    try:
        assert _asgi_request_full(app_local, "GET", "/api/state", host="testserver")[0] == 403
        assert _asgi_request_full(app_local, "GET", "/api/state", host="")[0] == 403
        assert _asgi_request_full(app_local, "GET", "/docs")[0] == 404
        assert _asgi_request_full(app_local, "GET", "/redoc")[0] == 404
        assert _asgi_request_full(app_local, "GET", "/openapi.json")[0] == 404
        assert (
            _asgi_request_full(
                app_local,
                "POST",
                "/api/workouts/start",
                None,
                headers_extra=[
                    (b"content-type", b"application/json"),
                    (b"content-length", b"not-a-number"),
                ],
            )[0]
            == 400
        )
    finally:
        app_local.state.runtime.stop()

    monkeypatch.setenv("GYM_TRACKER_TOKEN", "mount-secret-token")
    app_auth = create_app(
        config_dir=cfg_dir, overrides={"camera_source": "none"}, trust_proxy_headers=True
    )
    try:
        assert _asgi_request_full(app_auth, "GET", "/api/state", root_path="/gym")[0] == 401
        c_ok, _, hdrs = _asgi_request_full(
            app_auth,
            "POST",
            "/api/auth/login",
            {"token": "mount-secret-token"},
            host="gym.example.com",
            root_path="/gym",
            headers_extra=[
                (b"x-forwarded-proto", b"https"),
                (b"origin", b"https://gym.example.com"),
            ],
        )
        assert c_ok == 200
        set_cookie = next(v.decode() for k, v in hdrs if k.lower() == b"set-cookie")
        assert "secure" in set_cookie.lower()
        cookie_pair = set_cookie.split(";", 1)[0].encode()
        assert (
            _asgi_request_full(
                app_auth,
                "POST",
                "/api/auth/logout",
                host="gym.example.com",
                headers_extra=[(b"cookie", cookie_pair)],
            )[0]
            == 403
        )
        for _ in range(10):
            assert (
                _asgi_request_full(
                    app_auth,
                    "POST",
                    "/api/auth/login",
                    {"token": "wrong"},
                    headers_extra=[(b"origin", b"http://127.0.0.1")],
                )[0]
                == 401
            )
        assert (
            _asgi_request_full(
                app_auth,
                "POST",
                "/api/auth/login",
                {"token": "wrong"},
                headers_extra=[(b"origin", b"http://127.0.0.1")],
            )[0]
            == 429
        )
    finally:
        app_auth.state.runtime.stop()


def test_store_hardening_finished_workout_auto_log_and_weight_null_preservation(
    tmp_path: Path,
) -> None:
    store = WorkoutStore(tmp_path / "hard.sqlite3")
    try:
        w = store.start_workout(
            name="W1",
            items=[
                {"exercise_id": "bench_press", "sets": 2, "target_reps": 5, "target_weight": 80.0}
            ],
        )
        s1, s2 = w["sets"][0]["id"], w["sets"][1]["id"]
        store.log_set(s2, reps=5, weight=80.0)
        time.sleep(0.02)
        w_after = store.log_set(s1, reps=5, weight=None)
        assert w_after is not None and w_after["last_logged_set"]["id"] == s1
        assert w_after["sets"][0]["actual_weight"] is None
        w_corr = store.log_set(s1, reps=6)
        assert w_corr is not None and w_corr["sets"][0]["actual_weight"] is None

        w2 = store.start_workout(
            name="W2",
            items=[{"exercise_id": "barbell_squat", "sets": 1, "target_reps": 5}],
        )
        pend_id = w2["sets"][0]["id"]
        store.finish_workout(w2["id"])
        assert store.log_set(pend_id, reps=5, source="pose", only_if_pending=True) is None
    finally:
        store.close()


def test_upload_overlay_stem_and_corrupt_video_rejection(
    tmp_path: Path, make_isolated_config: Callable[..., Path]
) -> None:
    cfg_dir = make_isolated_config(tmp_path, pose_backend="mock")
    app = create_app(config_dir=cfg_dir, overrides={"camera_source": "none"})
    try:
        c_bad, _, _ = _asgi_request_full(
            app,
            "POST",
            "/api/calibration/import?exercise_id=barbell_squat&filename=corrupt.mp4",
            b"not-a-valid-mp4" * 200,
            headers_extra=[(b"origin", b"http://127.0.0.1")],
        )
        assert c_bad == 422
        assert json.loads(_asgi_request_full(app, "GET", "/api/calibration/clips")[1]) == []

        mp4 = tmp_path / "squat.overlay.mp4"
        writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
        for _ in range(10):
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
        writer.release()
        c_ok, raw_ok, _ = _asgi_request_full(
            app,
            "POST",
            "/api/calibration/import?exercise_id=barbell_squat&filename=squat.overlay.mp4",
            mp4.read_bytes(),
            headers_extra=[(b"origin", b"http://127.0.0.1")],
        )
        assert c_ok == 200
        clip_rel = json.loads(raw_ok)["clip"]
        assert not clip_rel.endswith(".overlay.mp4")
        clips = json.loads(_asgi_request_full(app, "GET", "/api/calibration/clips")[1])
        assert len(clips) == 1

        assert (
            _asgi_request_full(
                app,
                "POST",
                "/api/calibration/replay",
                {"clip": "barbell_squat/foo.overlay.mp4", "exercise_id": "barbell_squat"},
                headers_extra=[(b"origin", b"http://127.0.0.1")],
            )[0]
            == 404
        )
        assert (
            _asgi_request_full(
                app,
                "POST",
                "/api/calibration/replay",
                {"clip": "barbell_squat/bad\x00.mp4", "exercise_id": "barbell_squat"},
                headers_extra=[(b"origin", b"http://127.0.0.1")],
            )[0]
            == 400
        )
    finally:
        app.state.runtime.stop()


def test_offline_pose_config_dot_local_clips_restart_cookies_and_cli_flags(
    tmp_path: Path, make_isolated_config: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression coverage for pose cfg unwrapping, ~/.local/ clips, YAML redaction, auth & CLI."""
    from gym_tracker import cli
    from gym_tracker.pose import rtmpose as rtmpose_mod
    from gym_tracker.security import AuthManager

    # 1. Offline mock config must NEVER attempt RTMPose downloads (verifies pose subsection passed)
    monkeypatch.setattr(
        rtmpose_mod,
        "ensure_onnx_from_zip",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected RTMPose download")),
    )
    cfg_dir = make_isolated_config(tmp_path, pose_backend="mock", auth_token="secret-tok")
    app = create_app(config_dir=cfg_dir, overrides={"camera_source": "none"})
    try:
        # Non-ASCII login token returns 401 (never 500 TypeError)
        c_uni, _, _ = _asgi_request_full(
            app,
            "POST",
            "/api/auth/login",
            {"token": "pässwörd"},
            headers_extra=[(b"origin", b"http://127.0.0.1")],
        )
        assert c_uni == 401
    finally:
        app.state.runtime.stop()

    # 2. Cookies issued before restart cannot validate on a fresh AuthManager with same token
    a1 = AuthManager("same-token")
    a2 = AuthManager("same-token")
    cookie = a1.issue_cookie()
    assert a1.valid_cookie(cookie) is True
    assert a2.valid_cookie(cookie) is False

    # 3. Installed-package mode under ~/.local/share/ writes local.yaml to home (NOT defaults/)
    #    AND saved clips inside a hidden ancestor directory (.local/) appear in /api/calibration/clips!
    xdg_dir = tmp_path / ".local" / "share"
    work_dir = tmp_path / "empty_run"
    work_dir.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_dir))
    monkeypatch.chdir(work_dir)
    app_pkg = create_app(config_dir=DEFAULT_CONFIG_DIR, overrides={"camera_source": "none"})
    try:
        patched = app_pkg.state.runtime.registry.patch_local("bench_press", {"bar_mode": "free"})
        assert patched.bar_mode == "free"
        assert not (BUNDLED_DEFAULTS_DIR / "local.yaml").exists()
        assert (xdg_dir / "open-gym-tracker" / "config" / "local.yaml").is_file()

        clip_path = xdg_dir / "open-gym-tracker" / "calibration" / "barbell_squat" / "test_clip.mp4"
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
        for _ in range(5):
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
        writer.release()

        c_clips, raw_clips = _req(app_pkg, "GET", "/api/calibration/clips")
        assert c_clips == 200
        assert [c["clip"] for c in json.loads(raw_clips)] == ["barbell_squat/test_clip.mp4"]

        # 4. Malformed local.yaml with RTSP password never exposes credentials in config_error!
        local_yaml = xdg_dir / "open-gym-tracker" / "config" / "local.yaml"
        local_yaml.write_text(
            "camera:\n  source: rtsp://admin:SuperSecretPass@10.0.0.9/stream\n  bad: [\n",
            encoding="utf-8",
        )
        app_pkg.state.runtime.registry._last_stat_check = 0.0
        _ = app_pkg.state.runtime.registry.version
        err = app_pkg.state.runtime.registry.last_error or ""
        assert "Invalid YAML" in err and "SuperSecretPass" not in err
    finally:
        app_pkg.state.runtime.stop()

    # 5. CLI accepts --config-dir BEFORE or AFTER subcommand
    assert cli.main(["--config-dir", str(cfg_dir), "exercises"]) == 0
    assert cli.main(["exercises", "--config-dir", str(cfg_dir)]) == 0


def test_config_validation_redacts_secrets_and_extract_refuses_overwrite(
    tmp_path: Path, make_isolated_config: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Malformed camera/server config never prints passwords, and extract --out never clobbers source video."""
    from gym_tracker import cli
    from gym_tracker.calibrate import extract_clip

    bad_cfg = make_isolated_config(
        tmp_path,
        name="bad_cam_cfg",
        extra_local={
            "camera": {
                "source": "rtsp://admin:SuperSecretCamPwd@10.0.0.9/live",
                "rotate": 45,  # invalid rotation triggers Pydantic ValidationError
            },
            "server": {"auth_token": "SuperSecretAuthTok"},
        },
    )
    with pytest.raises(ValueError) as exc_info:
        load_gym_config(bad_cfg)
    assert "SuperSecretCamPwd" not in str(exc_info.value)
    assert "SuperSecretAuthTok" not in str(exc_info.value)

    rc = cli.main(["doctor", "--config-dir", str(bad_cfg)])
    err_out = capsys.readouterr().err
    assert rc == 2
    assert "SuperSecretCamPwd" not in err_out
    assert "SuperSecretAuthTok" not in err_out

    # extract_clip with output_path == video_path and force=True must refuse without touching video bytes
    good_cfg = make_isolated_config(tmp_path, name="good_ext_cfg")
    mp4 = tmp_path / "source.mp4"
    mp4.write_bytes(b"original-video-bytes")
    with pytest.raises(ValueError, match="overwrite input video"):
        extract_clip(mp4, config_dir=good_cfg, output_path=mp4, force=True)
    assert mp4.read_bytes() == b"original-video-bytes"
