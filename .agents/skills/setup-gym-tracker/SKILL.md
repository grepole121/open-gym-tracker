---
name: setup-gym-tracker
description: >
  Guide a user through customizing Open Gym Tracker: plugging in their workout routine,
  adding custom exercises, swapping pose models for their hardware, and calibrating rep
  detection (pose or barbell tracking) against their own recorded lift videos.
---

# Setup & Calibration Skill (`open-gym-tracker`)

Use this skill whenever a user asks you to customize their workout plan, add new exercises,
pick a pose model for their hardware, or calibrate rep counting on uploaded/recorded videos.

## Rules Before Making Changes

1. **Run `gym-tracker doctor` and read `AGENTS.md` + `config/exercises.yaml` first.** Never guess
   YAML keys — every config file is strictly validated with Pydantic and unknown keys raise
   `ValueError` immediately.
2. **Never commit personal files.** Videos, `.poses.jsonl`, `.truth.json`, `.overlay.mp4`,
   `data/*.sqlite3`, and `config/local.yaml` are gitignored. Put room-specific calibration
   (`bar_roi`, `bar_mode`, `bar_polarity`, `lift_zone_x`), personal `routines:`, and private
   camera/pose overrides in `config/local.yaml`. Put reusable exercise definitions in
   `config/exercises.yaml` (mirrored to `src/gym_tracker/defaults/exercises.yaml`).
3. **Never touch `store.py` or `detector.py`** just to add a workout plan or exercise.

## Exact Valid YAML Keys (Quick Reference)

- Top-level keys in `config/local.yaml`: `exercises`, `routines`, `camera`, `pose`, `server`, `storage`, `units`.
- `exercises.<id>` keys: `label`, `category`, `signal` (`shoulder_y` | `wrist_rel_y` | `shoulder_minus_wrist_y` | `shoulder_minus_hip_y`), `working_direction` (`1` | `-1`), `posture`, `detector`, `window_counter`, `count_at_lockout`, `lockout_fraction`, `lockout_wrist_rise`, `partial_departure` (`torso` | `null`), `pose_dip_max_s`, `camera_counted`, `bar_roi` (`[x0, y0, x1, y1]` | `null`), `bar_mode` (`racked` | `free`), `bar_polarity` (`auto` | `bright` | `dark`), `bar_min_rep_travel`, `bar_min_rep_dwell_s`, `bar_racked_s`, `lift_zone_x` (`[min_x, max_x]` | `null`), `default_rest_s`.
- `posture` keys: `mode` (`gates` | `lying` | `bent_over` | `any`), `min_trunk`, `max_trunk`, `min_wrist_rel`, `max_wrist_rel`, `max_lower_wrist_rel`, `max_wrist_asym`, `min_torso_width_ratio`, `max_torso_width_ratio`, `max_torso_span_ratio`, `min_torso_vertical_fraction`, `max_torso_vertical_fraction`, `min_knee_angle`, `knee_dip_max_s`, `collapsed_span_fraction`, `collapsed_skip_max_s`.
- `detector` keys: `turn_threshold_scale`, `arming_turn_count`, `min_arming_span_s`, `min_arming_elapsed_s`, `single_cycle_dwell_s`, `single_cycle_min_span_scale`, `single_cycle_return_scale`, `motion_start_scale`, `motion_keepalive_scale`, `exit_dwell_s`, `empty_dwell_s`, `pause_label_s`, `departure_reach_scale`, `min_set_reps`, `min_set_duration_s`, `min_seconds_per_rep`, `min_reps_for_duration_floor`, `max_frame_gap_s`, `outage_close_gap_s`, `pre_arm_idle_reset_s`.

## Step 1: Plug In the User's Workout Plan (Optional)

Core `open-gym-tracker` intentionally ships with an empty session builder and no pre-baked
programs.

- **Recommended (declarative, zero code changes):** add `routines:` directly to gitignored
  `config/local.yaml`! The web UI reads `GET /api/routines` and shows one-click preset buttons
  above **Build Session**:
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
- **Dynamic progression (only if the user asks for auto-progression from history; requires editable
  install `pip install -e ".[dev]"`):** create `src/gym_tracker/routine.py` reading
  `WorkoutStore.list_history()` (each workout contains `id`, `name`, `started_at`, `finished_at`,
  `status`, `sets: [{exercise_id, target_reps, target_weight, actual_reps, actual_weight, status}]`)
  and return routine objects from `/api/routines` (or call `window.loadSessionIntoBuilder({ name, items })`
  in `src/gym_tracker/web/app.js`).
- Verify every `exercise_id` exists in `config/exercises.yaml` (built-ins: `bodyweight_squat`,
  `push_up`, `barbell_squat`, `front_squat`, `bench_press`, `overhead_press`, `romanian_deadlift`,
  `barbell_row`, `barbell_curl`, `chin_up`, `pull_up`).

## Step 2: Add Missing Exercises (If Needed)

Add new exercises under `exercises:` in `config/exercises.yaml` (or locally in `config/local.yaml`
with at least `label` and `signal`). If editing tracked `config/exercises.yaml` or `config/gym.yaml`,
mirror the change into `src/gym_tracker/defaults/` so wheel installs and `pytest` stay in sync:

- Pick `signal` from: `shoulder_y`, `wrist_rel_y`, `shoulder_minus_wrist_y`, `shoulder_minus_hip_y`.
- Set `working_direction`: `+1` when the signal increases at the working turn (squat, push-up, RDL,
  flat bench touching chest in image coordinates where `y` increases downward), or `-1` when it
  decreases (chin-up, pull-up, row, curl, overhead press counting upward lockout).
- Set `posture.mode`: `gates`, `lying`, `bent_over`, or `any`.
- Only add a custom `window_counter: "your_pkg.mod:fn"` if scalar turn counting isn't accurate on real clips.

## Step 3: Calibrate Against the User's Real Lift Videos

Always verify detection directly against the user's videos — never tune thresholds blind:

1. **Import & extract each video:**
   ```bash
   gym-tracker calibrate import /path/to/clip.mp4 \
     --exercise bodyweight_squat \
     --expected 8 \
     --rotate 0
   ```
   *(Set `--rotate 90|180|270` if the phone video is sideways. `import` prints an immediate
   replay summary right after extraction.)*
2. **Replay with JSON diagnostics:**
   ```bash
   gym-tracker calibrate replay calibration/bodyweight_squat/clip.poses.jsonl \
     --exercise bodyweight_squat \
     --json
   ```
3. **Read the diagnostics and tune conservatively:**
   - Check `exact_match`, `actual_reps` vs `expected_reps`, `rejected_windows`,
     `posture_gate_failures`, `feature_quantiles`, `bar_diagnostics`, and `small_scale_frames`.
   - Leave margin between lifting `p10`/`p90` quantiles and walk-up/walk-away frames.
   - Common `posture_gate_failures` fixes (under `exercises.<id>.posture` in `config/local.yaml`;
     set any inherited gate to `null` to disable it):
     - `max_wrist_rel`: hands were lower than the threshold -> raise above `feature_quantiles.wrist_rel.p90` or set `max_wrist_rel: null`.
     - `min_trunk`: torso leaned further forward than allowed -> lower below `feature_quantiles.trunk.p10`.
     - `not_lying` / `not_leaning`: camera angle made torso appear taller -> raise `max_torso_span_ratio` or `max_torso_vertical_fraction` above `p90`.
   - Always wrap `config/local.yaml` overrides under top-level `exercises:`:
     ```yaml
     exercises:
       barbell_squat:
         lift_zone_x: [0.38, 0.62]
     ```
   - Note: `gym-tracker calibrate verify` returns exit code 1 when 0 `*.truth.json` fixtures exist
     (only run it after importing at least one clip with `--expected`).
4. **Optional — Enable Barbell Ridge Tracking on any barbell lift:**
   - Add `bar_roi: [x0, y0, x1, y1]`, `bar_mode: racked` (squat/bench/OHP in a rack) or `free`
     (rows/RDL/curls or un-racked bench clips), and `bar_polarity: auto | bright | dark` under
     that exercise in `config/local.yaml`:
     ```yaml
     exercises:
       bench_press:
         bar_mode: free
         bar_polarity: dark
         bar_roi: [0.12, 0.28, 0.88, 0.56]
     ```
   - Refresh bar ridges cleanly without re-running pose inference (~1 s):
     ```bash
     gym-tracker calibrate replay calibration/bench_press/clip.poses.jsonl \
       --exercise bench_press --refresh-bar --json
     ```
5. **Visual inspection:**
   - In the web UI, open the clip and toggle **Pose Overlay: On** directly inside the video bar
     (works without `ffmpeg`).
   - Optionally export a standalone `.overlay.mp4` file:
     ```bash
     gym-tracker calibrate render calibration/bench_press/clip.mp4 \
       --exercise bench_press \
       --out calibration/bench_press/clip.overlay.mp4
     ```

## Step 4: Verify Everything Before Finishing

Run all checks and report exact results (never guess):

```bash
gym-tracker calibrate verify
pytest -q
ruff check src tests && ruff format --check src tests
```
