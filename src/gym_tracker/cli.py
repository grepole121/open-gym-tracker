"""Command-line entrypoint for ``gym-tracker`` (lazy-imports FastAPI so calibrate is instant)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from importlib import import_module
from pathlib import Path
from typing import Any

import cv2

import gym_tracker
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
    trace_needs_bar_refresh,
    verify_calibration_dir,
    write_truth,
)
from gym_tracker.config import (
    DEFAULT_CONFIG_DIR,
    load_exercises,
    load_gym_config,
    resolve_app_paths,
    resolve_min_joint_score,
)
from gym_tracker.models import validate_bar_roi
from gym_tracker.video import find_ffmpeg, probe_browser_encoder

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _parse_roi(raw: str | None) -> tuple[float, float, float, float] | None:
    if not raw:
        return None
    try:
        return validate_bar_roi([float(p.strip()) for p in raw.split(",")])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_expected(raw: str) -> list[int]:
    try:
        return parse_expected_reps(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _cmd_exercises(config_dir: Path) -> int:
    paths = resolve_app_paths(config_dir)
    for s in load_exercises(paths.exercises_yaml, local_path=paths.local_yaml).values():
        bar = f"bar({s.bar_mode})={list(s.bar_roi)}" if s.bar_roi else "pose"
        zone = f"zone_x={list(s.lift_zone_x)}" if s.lift_zone_x else "zone_x=any"
        print(f"{s.id:20s}  {s.category:10s}  {bar:34s}  {zone}")
    return 0


def _cmd_doctor(config_dir: Path) -> int:
    paths = resolve_app_paths(config_dir)
    cfg = load_gym_config(config_dir)
    pkg_file = Path(gym_tracker.__file__).resolve()
    cwd_src = (Path.cwd() / "src" / "gym_tracker").resolve()
    editable_warn = cwd_src.is_dir() and cwd_src not in pkg_file.parents

    print(f"Open Gym Tracker v0.1.0  (Python {sys.version.split()[0]}, {sys.platform})")
    print(f"  Package path : {pkg_file}")
    if editable_warn:
        print(
            "  WARNING      : Running installed wheel while ./src/gym_tracker exists "
            "(run `pip install -e .` if you plan to edit code)."
        )
    print(f"  App root     : {paths.base_dir}")
    print(
        f"  Local config : {paths.local_yaml} ({'exists' if paths.local_yaml.is_file() else 'not created yet'})"
    )
    print(f"  Database     : {cfg['storage']['db_path']}")
    print(f"  Calibration  : {cfg['storage']['calibration_dir']}")
    print(f"  Models dir   : {cfg['storage']['models_dir']}")
    print(
        f"  Pose config  : backend={cfg['pose']['backend']} preset={cfg['pose'].get('preset')} runtime={cfg['pose'].get('runtime')}"
    )

    for mod_name in ("onnxruntime", "openvino", "mediapipe"):
        try:
            m = import_module(mod_name)
            print(f"  Runtime      : {mod_name} {getattr(m, '__version__', 'installed')}")
        except ModuleNotFoundError:
            if mod_name == "onnxruntime":
                print("  Runtime      : onnxruntime MISSING (run: pip install onnxruntime)")

    ff = find_ffmpeg()
    if ff:
        enc, err = probe_browser_encoder(ff)
        print(f"  ffmpeg       : {ff} (encoder: {enc[0] if enc else f'none — {err}'})")
    else:
        print("  ffmpeg       : not found (web clip player works without ffmpeg via OpenCV)")

    found_cams: list[str] = []
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    found_cams.append(f"{idx} ({w}x{h})")
        finally:
            cap.release()
    print(
        f"  Cameras      : {', '.join(found_cams) if found_cams else 'none detected on indices 0..3'}"
    )
    return 0


def _cmd_serve(args: argparse.Namespace, config_dir: Path) -> int:
    import uvicorn

    from gym_tracker.server import create_app

    cfg = load_gym_config(config_dir)
    paths = resolve_app_paths(config_dir)
    host = args.host or cfg["server"]["host"]
    port = args.port if args.port is not None else int(cfg["server"]["port"])
    if not (1 <= port <= 65535):
        print(f"Error: --port must be between 1 and 65535, got {port}", file=sys.stderr)
        return 2
    if host not in _LOOPBACK_HOSTS and not cfg["server"].get("auth_token"):
        if not args.allow_unauthenticated:
            print(
                f"Refusing to bind {host}:{port} without authentication. "
                "Set GYM_TRACKER_TOKEN=<secret> (recommended) or pass --allow-unauthenticated.",
                file=sys.stderr,
            )
            return 2

    overrides: dict[str, Any] = {}
    if args.camera is not None:
        overrides["camera_source"] = int(args.camera) if args.camera.isdigit() else args.camera
    if args.pose_backend is not None:
        overrides["pose_backend"] = args.pose_backend

    url_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"Open Gym Tracker -> http://{url_host}:{port}  (root: {paths.base_dir})")
    app = create_app(
        config_dir=config_dir,
        overrides=overrides,
        allow_any_host=bool(args.allow_unauthenticated),
        trust_proxy_headers=bool(args.proxy_headers),
    )
    uvicorn.run(
        app,
        host=host,
        port=port,
        timeout_graceful_shutdown=2,
        proxy_headers=bool(args.proxy_headers),
        forwarded_allow_ips="127.0.0.1,::1" if args.proxy_headers else None,
    )
    return 0


def _print_replay_summary(report: dict[str, Any], expected: list[int] | None) -> None:
    print(
        f"Exercise: {report['exercise_id']} | frames={report['frames_total']} "
        f"(pose={report['frames_pose_detected']}, posture_ok={report['frames_posture_ok']})"
    )
    print(
        f"Detected reps: {report['actual_reps']}"
        + (f" (expected {expected}, match={report['exact_match']})" if expected is not None else "")
    )
    for i, w in enumerate(report["accepted_sets"], 1):
        extra = f"  notes={w['notes']}" if w.get("notes") else ""
        print(
            f"  Set {i}: {w['start_s']:.1f}s-{w['end_s']:.1f}s  "
            f"reps={w['reps']}  method={w['count_method']}  median_x={w['median_x']}{extra}"
        )
    for w in report["rejected_windows"]:
        extra = f" ({w['notes']})" if w.get("notes") else ""
        print(
            f"  [rejected] {w['start_s']:.1f}s-{w['end_s']:.1f}s  "
            f"reps={w['reps']}  reason={w['rejected_reason']}{extra}"
        )
    if report.get("bar_diagnostics"):
        print(f"Bar diagnostics: {report['bar_diagnostics']}")
    if report["suggested_lift_zone_x"]:
        print(f"Suggested lift_zone_x: {report['suggested_lift_zone_x']}")
    if report["posture_gate_failures"]:
        print(f"Top posture gate failures: {report['posture_gate_failures']}")
    if report["missing_joints"]:
        print(f"Missing joints: {report['missing_joints']}")


def _cmd_calibrate(args: argparse.Namespace, config_dir: Path) -> int:
    paths = resolve_app_paths(config_dir)
    cfg = load_gym_config(config_dir)
    specs = load_exercises(paths.exercises_yaml, local_path=paths.local_yaml)

    if args.cal_cmd == "import":
        src_video = args.video.expanduser()
        if not src_video.is_file():
            print(f"Error: video file not found: {src_video}", file=sys.stderr)
            return 2
        if args.exercise not in specs:
            print(
                f"Unknown exercise {args.exercise!r}. Available: {sorted(specs)}", file=sys.stderr
            )
            return 2
        spec = specs[args.exercise]
        ext = (
            src_video.suffix.lower()
            if src_video.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv")
            else ".mp4"
        )
        dest_name = f"{sanitize_clip_stem(src_video.name)}{ext}"
        cal_dir = Path(cfg["storage"]["calibration_dir"]) / args.exercise
        dest_video = cal_dir / dest_name
        dest_trace = dest_video.with_suffix(".poses.jsonl")
        dest_truth = dest_video.with_suffix(".truth.json")
        same_file = dest_video.exists() and src_video.resolve() == dest_video.resolve()
        if (
            (dest_video.exists() or dest_trace.exists() or dest_truth.exists())
            and not same_file
            and not args.force
        ):
            print(
                f"Error: clip or sidecar for stem '{dest_video.stem}' already exists in {cal_dir} "
                "(pass --force to overwrite or rename the file).",
                file=sys.stderr,
            )
            return 2
        cal_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix=".import-", dir=str(cal_dir)) as stage_raw:
            stage_dir = Path(stage_raw)
            staged_video = stage_dir / dest_name
            shutil.copy2(src_video, staged_video)
            if args.rotate:
                normalize_video_rotation(staged_video, args.rotate)
            from gym_tracker.calibrate import extract_clip

            staged_trace = extract_clip(
                staged_video,
                config_dir=config_dir,
                exercise_id=args.exercise,
                bar_roi=args.bar_roi,
                rotate=0,
                output_path=stage_dir / dest_trace.name,
                force=True,
                gym_cfg=cfg,
            )
            os.replace(staged_video, dest_video)
            os.replace(staged_trace, dest_trace)
            dest_video.with_suffix(".overlay.mp4").unlink(missing_ok=True)
            if args.expected is not None:
                write_truth(dest_truth, args.exercise, args.expected)
        if args.bar_roi is not None:
            print(
                "Note: --bar-roi was used for extraction only; save bar_roi in config/local.yaml "
                "(or via the UI) so replay/verify uses it.",
                file=sys.stderr,
            )
        print(f"Imported & extracted: {dest_trace}")
        mjs = resolve_min_joint_score(cfg, read_trace_meta(dest_trace))
        rep = replay_trace(
            load_trace(dest_trace), spec, expected_reps=args.expected, min_joint_score=mjs
        )
        _print_replay_summary(rep, args.expected)
        return 0

    if args.cal_cmd == "extract":
        src_video = args.video.expanduser()
        if not src_video.is_file():
            print(f"Error: video file not found: {src_video}", file=sys.stderr)
            return 2
        if args.bar_only:
            if not args.exercise or args.exercise not in specs:
                print("Error: --bar-only requires --exercise <id>", file=sys.stderr)
                return 2
            out = ensure_trace(
                src_video,
                specs[args.exercise],
                config_dir=config_dir,
                gym_cfg=cfg,
                rotate=args.rotate,
                bar_only=True,
            )
        else:
            from gym_tracker.calibrate import extract_clip

            out = extract_clip(
                src_video,
                config_dir=config_dir,
                exercise_id=args.exercise,
                pose_hz=args.pose_hz,
                bar_roi=args.bar_roi,
                rotate=args.rotate if args.rotate is not None else 0,
                output_path=args.out,
                force=args.force,
                gym_cfg=cfg,
            )
        print(f"Wrote pose trace: {out}")
        return 0

    if args.cal_cmd == "replay":
        trace_path = args.trace.expanduser()
        if trace_path.suffix.lower() != ".jsonl":
            candidate = trace_path.with_suffix(".poses.jsonl")
            if not candidate.is_file():
                print(
                    f"No extracted trace at {candidate}. Run: "
                    f"gym-tracker calibrate extract {trace_path} --exercise {args.exercise}",
                    file=sys.stderr,
                )
                return 2
            trace_path = candidate
        elif not trace_path.is_file():
            print(f"Error: trace file not found: {trace_path}", file=sys.stderr)
            return 2
        if args.exercise not in specs:
            print(
                f"Unknown exercise {args.exercise!r}. Available: {sorted(specs)}", file=sys.stderr
            )
            return 2
        spec = specs[args.exercise]
        meta = read_trace_meta(trace_path)
        if trace_needs_bar_refresh(trace_path, spec):
            video_sib: Path | None = None
            meta_vid = meta.get("video")
            if isinstance(meta_vid, str) and meta_vid:
                cand = trace_path.parent / Path(meta_vid).name
                if cand.is_file():
                    video_sib = cand
            if video_sib is None:
                stem = trace_path.name.removesuffix(".poses.jsonl")
                for ext in (".mp4", ".mov", ".webm", ".mkv"):
                    cand = trace_path.with_name(f"{stem}{ext}")
                    if cand.is_file():
                        video_sib = cand
                        break
            if video_sib is not None and args.refresh_bar:
                ensure_trace(video_sib, spec, config_dir=config_dir, gym_cfg=cfg, bar_only=True)
                meta = read_trace_meta(trace_path)
            else:
                print(
                    "Warning: trace bar_roi/bar_polarity differs from current config; "
                    "pass --refresh-bar or run `calibrate extract --bar-only`.",
                    file=sys.stderr,
                )
        expected = args.expected
        if expected is None and trace_path.name.endswith(".poses.jsonl"):
            truth = read_truth(
                trace_path.with_name(trace_path.name.replace(".poses.jsonl", ".truth.json"))
            )
            if truth is not None:
                expected = truth.get("expected_reps")
        mjs = resolve_min_joint_score(cfg, meta)
        report = replay_trace(
            load_trace(trace_path), spec, expected_reps=expected, min_joint_score=mjs
        )
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            _print_replay_summary(report, expected)
        return 0 if report["exact_match"] in (None, True) else 1

    if args.cal_cmd == "render":
        src_video = args.video.expanduser()
        if not src_video.is_file():
            print(f"Error: video file not found: {src_video}", file=sys.stderr)
            return 2
        out_video = args.out.expanduser()
        if out_video.resolve() == src_video.resolve():
            print(f"Error: --out cannot overwrite input video: {out_video}", file=sys.stderr)
            return 2
        if args.exercise not in specs:
            print(f"Unknown exercise {args.exercise!r}", file=sys.stderr)
            return 2
        spec = specs[args.exercise]
        trace_path = (
            args.trace.expanduser()
            if args.trace
            else ensure_trace(
                src_video, spec, config_dir=config_dir, gym_cfg=cfg, rotate=args.rotate
            )
        )
        if not trace_path.is_file():
            print(f"Error: trace file not found: {trace_path}", file=sys.stderr)
            return 2
        mjs = resolve_min_joint_score(cfg, read_trace_meta(trace_path))
        info = render_annotated_clip(
            src_video, trace_path, spec, out_video, rotate=args.rotate, min_joint_score=mjs
        )
        print(json.dumps(info))
        return 0

    if args.cal_cmd == "verify":
        cal_dir = args.dir.expanduser() if args.dir else Path(cfg["storage"]["calibration_dir"])
        summary = verify_calibration_dir(
            cal_dir, paths.exercises_yaml, gym_cfg=cfg, local_path=paths.local_yaml
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary["all_ok"] else 1

    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config-dir",
        type=Path,
        default=argparse.SUPPRESS,
        help="Config directory (defaults to ./config or $GYM_TRACKER_HOME/config)",
    )
    parser = argparse.ArgumentParser(
        prog="gym-tracker", description="Open Gym Tracker CLI", parents=[common]
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser(
        "serve", parents=[common], help="Run the live camera server and web UI"
    )
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument(
        "--camera", default=None, help="Camera index, RTSP URL, MP4 path, or 'none'"
    )
    p_serve.add_argument(
        "--pose-backend", default=None, help="Pose backend (rtmpose, mediapipe, onnx_pose, mock)"
    )
    p_serve.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Bind non-loopback without token (LAN Host guard still active)",
    )
    p_serve.add_argument(
        "--proxy-headers",
        action="store_true",
        help="Trust X-Forwarded-Proto/For from a local reverse proxy",
    )

    sub.add_parser(
        "exercises", parents=[common], help="List configured exercises and calibration status"
    )
    sub.add_parser(
        "doctor", parents=[common], help="Check resolved paths, pose runtime, ffmpeg, and cameras"
    )

    p_cal = sub.add_parser(
        "calibrate", parents=[common], help="Import videos, extract poses, replay & verify"
    )
    cal_sub = p_cal.add_subparsers(dest="cal_cmd", required=True)

    p_imp = cal_sub.add_parser(
        "import",
        parents=[common],
        help="Import video, extract pose trace, save truth, and print replay",
    )
    p_imp.add_argument("video", type=Path)
    p_imp.add_argument("--exercise", required=True)
    p_imp.add_argument(
        "--expected", type=_parse_expected, default=None, help="True reps, e.g. '8,8'"
    )
    p_imp.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=None)
    p_imp.add_argument("--bar-roi", type=_parse_roi, default=None)
    p_imp.add_argument("--force", action="store_true", help="Overwrite existing imported clip")

    p_ext = cal_sub.add_parser(
        "extract", parents=[common], help="Extract pose (+ optional bar ridge) JSONL from video"
    )
    p_ext.add_argument("video", type=Path)
    p_ext.add_argument("--exercise", default=None)
    p_ext.add_argument("--pose-hz", type=float, default=None)
    p_ext.add_argument("--bar-roi", type=_parse_roi, default=None)
    p_ext.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=None)
    p_ext.add_argument("--out", type=Path, default=None)
    p_ext.add_argument(
        "--bar-only", action="store_true", help="Fast ~1s refresh of barbell ridges only"
    )
    p_ext.add_argument("--force", action="store_true")

    p_rep = cal_sub.add_parser(
        "replay", parents=[common], help="Replay a .poses.jsonl trace through the live detector"
    )
    p_rep.add_argument("trace", type=Path)
    p_rep.add_argument("--exercise", required=True)
    p_rep.add_argument("--expected", type=_parse_expected, default=None)
    p_rep.add_argument(
        "--refresh-bar", action="store_true", help="Auto-refresh bar ridges if config changed"
    )
    p_rep.add_argument("--json", action="store_true", dest="as_json")

    p_ren = cal_sub.add_parser(
        "render", parents=[common], help="Export an annotated overlay MP4 of a clip"
    )
    p_ren.add_argument("video", type=Path)
    p_ren.add_argument("--exercise", required=True)
    p_ren.add_argument("--trace", type=Path, default=None)
    p_ren.add_argument("--out", type=Path, required=True)
    p_ren.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=None)

    p_ver = cal_sub.add_parser(
        "verify", parents=[common], help="Verify all *.truth.json clips in calibration/"
    )
    p_ver.add_argument("dir", type=Path, nargs="?", default=None)

    args = parser.parse_args(argv)
    raw_cfg_dir = getattr(args, "config_dir", None)
    if raw_cfg_dir is not None:
        config_dir = raw_cfg_dir.expanduser()
        if not config_dir.is_dir():
            print(f"Error: --config-dir does not exist: {config_dir}", file=sys.stderr)
            return 2
    else:
        config_dir = DEFAULT_CONFIG_DIR

    try:
        if args.cmd == "exercises":
            return _cmd_exercises(config_dir)
        if args.cmd == "doctor":
            return _cmd_doctor(config_dir)
        if args.cmd == "serve":
            return _cmd_serve(args, config_dir)
        if args.cmd == "calibrate":
            return _cmd_calibrate(args, config_dir)
    except (ValueError, FileNotFoundError, ModuleNotFoundError, RuntimeError, OSError) as exc:
        from gym_tracker.config import sanitize_config_error

        print(f"Error: {sanitize_config_error(exc)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
