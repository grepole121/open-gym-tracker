# Open Gym Tracker

A minimal, lean, extensible open-source camera rep tracker designed as a clean starter template.

- **No pre-configured workout programs, no dumbbells** — ships with 11 generic barbell and bodyweight exercises (`bodyweight_squat`, `push_up`, `barbell_squat`, `front_squat`, `bench_press`, `overhead_press`, `romanian_deadlift`, `barbell_row`, `barbell_curl`, `chin_up`, `pull_up`) plus an empty session builder, live Free-Count mode, and SQLite log.
- **Counts reps immediately on Live Camera** — open the page, pick an exercise (defaults to Bodyweight Squat), and start lifting in Free-Count mode before even building a workout; switch to **Start Workout** whenever you want structured sets, weights, and rest timers.
- **Swappable pose stack** — switch between lightweight, balanced, or high-accuracy Apache-2.0 models (or drop in your own `PoseEstimator` plugin) in one line of `config/gym.yaml`.
- **Exercise-agnostic barbell ridge tracker** — optional zero-ML horizontal bar tracking (~1 ms/frame on 720p video, bright or dark bars) works on *any* barbell exercise (`racked` or `free` mode; paired with pose for set boundaries in `free` mode).
- **Zero-ffmpeg browser clip playback & instant Pose Overlay** — record live sets or upload `.mp4`/`.mov`/`.webm`/`.mkv` clips right in the web UI, toggle **Pose Overlay: On / Off** directly inside the video player, scrub frame-by-frame with clickable rep jumps, and let your coding agent tune `config/local.yaml` or plug in your own routine.
- **Strictly local UI** — zero external fonts, CDN scripts, or cloud calls (FastAPI Swagger/ReDoc CDN routes are disabled).

| Live camera rep counting & plate loader | Optional barbell ridge tracking & waveform replay |
| --- | --- |
| ![Live camera rep counting scoreboard](docs/live-scoreboard.png) | ![Barbell ridge tracker and waveform scrubber](docs/barbell-calibration.png) |

<sub>Sample lift frames shown in screenshots: <a href="https://commons.wikimedia.org/wiki/File:Half_rack_resistance_exercise_workout.webm">FitnessScape</a> (<a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>) via Wikimedia Commons, adapted (title card removed).</sub>

## Quickstart

Requires **Python 3.11–3.14**.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# Default CPU pose stack (Apache-2.0 YOLOX + RTMPose on ONNX Runtime — bundled by default)
pip install -e .

# Optional faster ARM/Intel CPU runtime (set pose.runtime: openvino in config/gym.yaml):
# pip install -e ".[openvino]"
# Optional lightweight MediaPipe Pose Landmarker (set pose.backend: mediapipe):
# pip install -e ".[mediapipe]"

# Verify Python, camera, pose runtime, and writable storage before starting:
gym-tracker doctor

# Start on loopback (http://127.0.0.1:8080; add --camera none if no webcam is attached)
gym-tracker serve
```

> **Note:** On first run, the default pose backend downloads the Apache-2.0 YOLOX + RTMPose ONNX weights (~70 MB total) in the background — the UI opens immediately and begins counting as soon as the model is ready.
> On macOS, grant Terminal/Python camera permission in **System Settings → Privacy & Security → Camera**. On Linux, ensure your user is in the `video` group (`sudo usermod -aG video $USER`).

### Exposing on Your LAN

Non-loopback binds (`--host 0.0.0.0`) require an auth token by default so your camera feed isn't exposed unauthenticated:

```bash
# Linux / macOS: print the token once so you can paste it into the browser login screen
TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
echo "Login token: $TOKEN"
GYM_TRACKER_TOKEN="$TOKEN" gym-tracker serve --host 0.0.0.0 --port 8080

# Windows PowerShell:
# $env:GYM_TRACKER_TOKEN = python -c "import secrets; print(secrets.token_urlsafe(24))"
# echo "Login token: $env:GYM_TRACKER_TOKEN"
# gym-tracker serve --host 0.0.0.0 --port 8080
```

Put an HTTPS reverse proxy (Caddy/Nginx) in front for LAN/WAN TLS and add `--proxy-headers` so `Secure` cookies and `Origin` checks match. If you access via a custom hostname (e.g. `gym.local`), add it to `server.allowed_hosts` in `config/local.yaml`.

To test the UI immediately without a webcam (and import local videos to test calibration):

```bash
gym-tracker serve --camera none
```

## Swapping Pose Models for Your Hardware

Edit `pose:` in [`config/gym.yaml`](config/gym.yaml) (or override in gitignored `config/local.yaml`):

| Hardware | Config | Notes |
| --- | --- | --- |
| Weak CPU / Pi 4 / older laptop | `backend: rtmpose`, `preset: lightweight` (or `backend: mediapipe`, `preset: full`) | Apache-2.0; auto-downloads |
| Raspberry Pi 5 / modern laptop (default) | `backend: rtmpose`, `preset: balanced` (`runtime: openvino` for best CPU speed) | Apache-2.0; auto-downloads |
| Desktop CPU / high accuracy | `backend: rtmpose`, `preset: performance` | Apache-2.0; auto-downloads |
| Single-stage ONNX (YOLO-pose or RTMO) | `backend: onnx_pose`, `pose_onnx: models/your-model.onnx`, `layout: yolo` (or `rtmo`) | Supports `(1,56,N)`, `(1,N,57)`, and RTMO `(dets, keypoints)` |
| Custom accelerator (TensorRT, Hailo, CoreML) | `backend: "your_pkg.mod:YourEstimator"` | Subclass `PoseEstimator` and implement `detect()` |

> **Tip:** `gym-tracker` decodes and plays back uploaded/recorded clips directly in the browser with instant **Pose Overlay: On / Off** without requiring `ffmpeg`. Install `ffmpeg` (optional) only if you want to export standalone H.264/VP9 `.overlay.mp4` video files for sharing.

## Testing With Your Own Videos & Calibrating With an Agent

1. Open the web UI (`http://127.0.0.1:8080`). On **Live Camera**, click **Record Clip** (or upload an `.mp4`/`.mov`/`.webm` under **Saved Clips & Upload**) to capture 1–2 real sets.
2. Recorded clips open automatically in the Clip Inspector. Toggle **Pose Overlay: On / Off** right in the video bar, scrub the waveform or jump straight to each counted rep (`1..N`), set your true rep count, or click **Draw Barbell Area** (for barbell lifts) to save a barbell ROI to gitignored `config/local.yaml`.
3. Or use the CLI and hand the results to your coding agent (see [`AGENTS.md`](AGENTS.md)):

```bash
gym-tracker calibrate import my_squats.mp4 --exercise bodyweight_squat --expected 8,8
gym-tracker calibrate replay calibration/bodyweight_squat/my_squats.poses.jsonl --exercise bodyweight_squat --json
gym-tracker calibrate verify
```

### Starter Prompt for Your Coding Agent

The repo ships with [`AGENTS.md`](AGENTS.md) and an agent skill at [`.agents/skills/setup-gym-tracker/SKILL.md`](.agents/skills/setup-gym-tracker/SKILL.md) (works with OpenCode, Claude Code, Codex, etc.). Open the repo in your agent and paste something like:

> Use the `setup-gym-tracker` skill and `AGENTS.md` to set up my workout routine and calibrate rep detection for my room.
> My routine: Day A = Barbell Squat 3x8 @ 100kg, Romanian Deadlift 3x8 @ 80kg; Day B = Bench Press 3x8 @ 80kg, Chin-Up 3x5 bodyweight. Add Day A and Day B under `routines:` in `config/local.yaml`.
> Then calibrate on these lift clips: `~/Videos/squat.mp4` (8 reps barbell squat) and `~/Videos/bench.mp4` (8 reps bench press). Tune `config/local.yaml` if needed, run `gym-tracker calibrate verify`, `pytest -q`, and `ruff check src tests`, and tell me the results.

## Running Tests

```bash
pip install -e ".[dev]"
pytest -q && ruff check src tests && ruff format --check src tests
```

## License

MIT — see [`LICENSE`](LICENSE). Default ONNX presets download official Apache-2.0 OpenMMLab RTMPose and Megvii YOLOX exports.
