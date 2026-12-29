# Agent Playbook (`open-gym-tracker`)

Minimal, strict, declarative codebase built so a coding agent can customize routines, add
exercises, swap pose models, and calibrate camera detection cleanly against real clips.

## Code Map

- `config/gym.yaml` — server bind/auth/allowed hosts, camera, units, and swappable `pose:` backend.
- `config/exercises.yaml` — 11 generic base exercise definitions (strictly Pydantic-validated on load).
- `config/local.yaml` *(gitignored)* — per-room overrides (`exercises:`, `camera:`, `pose:`, `server:`, `units:`, and optional `routines:`) merged over defaults and auto-reloaded on change (note: saving UI barbell/zone edits rewrites this file via YAML serialization, so hand-written comments in `local.yaml` are not preserved).
- `src/gym_tracker/config.py` & `models.py` — strict Pydantic schemas, deterministic root resolution (`resolve_app_paths`), and atomic `local.yaml` persistence.
- `src/gym_tracker/pose/` — pluggable `PoseEstimator` backends (`rtmpose`, `mediapipe`, `onnx_pose`, `mock`, or `"pkg.mod:Class"`).
- `src/gym_tracker/bar_tracker.py` — exercise-agnostic horizontal barbell ridge tracker (`racked` & `free`, bright/dark/auto polarity).
- `src/gym_tracker/features.py` — aspect-ratio-corrected COCO-17 feature extraction + table-driven `diagnose_posture()`.
- `src/gym_tracker/detector.py` — `BoundaryTracker` state machine (pose, racked bar, and free bar modes, emitting exact `rep_times_s`).
- `src/gym_tracker/exercises/` — auto-reloading `ExerciseRegistry` + refined window counters (`elbow_curl`, `row_cycle`, or `"pkg.mod:fn"`).
- `src/gym_tracker/video.py` & `calibrate.py` — shared video reader/writer, BGR overlay renderer, codec-free frame/MJPEG clip playback, and offline `extract`/`replay`/`render`/`verify`.
- `src/gym_tracker/runtime.py`, `camera.py`, `store.py`, `security.py`, `server.py` — live tracking & Free-Count runtime, resilient camera worker, transactional SQLite store, signed-cookie & Host/CSRF middleware, and thin FastAPI routes.
- `src/gym_tracker/web/` — zero-build, zero-CDN web UI (`index.html`, `style.css`, `app.js`).

## Workflow 1: Plug In the User's Workout Routine / Progression

There are intentionally **no pre-configured programs** in core code.

- **Simplest (zero code edits, works even on non-editable installs):** add a `routines:` list to gitignored `config/local.yaml`! The web UI automatically renders one-click routine pills above **Build Session** via `GET /api/routines`:
  ```yaml
  routines:
    - name: "Day A — Lower"
      items:
        - { exercise_id: barbell_squat, sets: 3, target_reps: 8, target_weight: 100, rest_s: 120 }
        - { exercise_id: romanian_deadlift, sets: 3, target_reps: 8, target_weight: 80, rest_s: 120 }
    - name: "Day B — Upper"
      items:
        - { exercise_id: bench_press, sets: 3, target_reps: 8, target_weight: 80, rest_s: 120 }
        - { exercise_id: chin_up, sets: 3, target_reps: 5, rest_s: 90 }
  ```
- **Dynamic progression (optional, requires editable install `pip install -e ".[dev]"`):** add a small pure module (e.g. `src/gym_tracker/routine.py`) reading `WorkoutStore.list_history()` — each workout dict has `id`, `name`, `started_at`, `finished_at`, `status`, and `sets` (`exercise_id`, `target_reps`, `target_weight`, `actual_reps`, `actual_weight`, `status`) — and return routine payloads for `GET /api/routines` or `POST /api/workouts/start` (or call `window.loadSessionIntoBuilder({ name, items })` in `src/gym_tracker/web/app.js`). Keep `store.py` and `detector.py` unchanged.

## Workflow 2: Add a New Exercise

1. Add an entry under `exercises:` in `config/exercises.yaml` (and mirror any changes to `config/exercises.yaml` or `config/gym.yaml` into `src/gym_tracker/defaults/` — `pytest` enforces byte-for-byte parity unconditionally):
   - `signal`: `shoulder_y`, `wrist_rel_y`, `shoulder_minus_wrist_y`, or `shoulder_minus_hip_y`.
   - `working_direction`: `+1` (signal increases at working end) or `-1` (decreases).
   - `posture.mode`: `gates` (pure threshold bounds), `lying`, `bent_over`, or `any`.
   - Optional barbell ridge tracking for any barbell lift: `bar_roi: [x0, y0, x1, y1]`, `bar_mode: racked | free`, `bar_polarity: auto | bright | dark`, `bar_racked_s: 1.0` (racked mode only; increase to ~2.5 s for floor-reset deadlifts).
   - Unknown keys raise `ValueError` immediately at load time so typos never silently fail.
2. Only if scalar turn counting isn't accurate enough, write a pure function `(samples, start_s, end_s) -> WindowCountResult` and point `window_counter: "your_pkg.mod:your_fn"` at it.

## Workflow 3: Calibrate on the User's Real Videos

Always ground threshold edits in recorded clips under `calibration/<exercise_id>/`:

1. Import or record clips (via web UI **Live Camera → Record Clip**, **Saved Clips & Upload**, or CLI):
   ```bash
   gym-tracker calibrate import clip.mp4 --exercise bodyweight_squat --expected 8,8 --rotate 0
   ```
   *(The CLI prints an immediate replay summary right after import.)*
2. Run millisecond offline replay with full diagnostics:
   ```bash
   gym-tracker calibrate replay calibration/bodyweight_squat/clip.poses.jsonl --exercise bodyweight_squat --json
   ```
3. Read `posture_gate_failures`, `feature_quantiles`, `bar_diagnostics`, `rejected_windows`, `small_scale_frames`, and `suggested_lift_zone_x`:
   - Leave comfortable margin between lifting quantiles and walk-up/walk-away frames. Individual inherited posture gates (like `max_wrist_rel`) can be adjusted or disabled with `null` in `config/local.yaml`.
   - Put room-specific overrides (`bar_roi`, `lift_zone_x`) in gitignored `config/local.yaml` wrapped under top-level `exercises:`:
     ```yaml
     exercises:
       barbell_squat:
         lift_zone_x: [0.38, 0.62]
         bar_roi: [0.10, 0.12, 0.90, 0.72]
         bar_mode: racked
     ```
   - After editing `bar_roi` or `bar_polarity` in `config/local.yaml`, refresh bar ridges fast without re-running pose inference via `gym-tracker calibrate replay <trace> --exercise <id> --refresh-bar --json` (or `gym-tracker calibrate extract <clip> --exercise <id> --bar-only`).
4. Run the full verification check:
   ```bash
   gym-tracker calibrate verify
   pytest -q && ruff check src tests && ruff format --check src tests
   ```

## Workflow 4: Swap Pose Models

Change `pose:` in `config/gym.yaml` (or `config/local.yaml`):
- Weak CPU: `backend: rtmpose`, `preset: lightweight` (or `backend: mediapipe`, `preset: full`).
- Pi 5 / laptop: `backend: rtmpose`, `preset: balanced` (`runtime: openvino` or `onnxruntime`).
- Strong CPU / high accuracy: `backend: rtmpose`, `preset: performance`, or `backend: onnx_pose` with a YOLO-pose / RTMO `.onnx`.
- Custom accelerator: subclass `PoseEstimator` (implement `detect()`) and set `pose.backend: "your_mod:YourClass"`.

## Guardrails

- Never commit personal videos, traces, `.truth.json`, `.sqlite3`, secrets, or `config/local.yaml` (all gitignored). Keep private `auth_token` / RTSP credentials in `GYM_TRACKER_TOKEN` / `GYM_TRACKER_CAMERA` or `config/local.yaml`, never in tracked `config/gym.yaml`.
- Note: single-rep sets never auto-log by default (`min_set_reps: 2`), and live sets close once the lifter leaves exercise posture/view or re-racks.
- Run `pytest -q && ruff check src tests && ruff format --check src tests` after every change.
