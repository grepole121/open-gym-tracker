"""Optional refined per-window rep counters (curl, row + dynamic user plugins)."""

from __future__ import annotations

import inspect
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from gym_tracker.features import (
    DEFAULT_MIN_JOINT_SCORE,
    _scaled_pt,
    elbow_angles,
    joint_visible,
)
from gym_tracker.models import PoseSample


@dataclass(frozen=True)
class WindowCountResult:
    method: str
    reps: int
    notes: str = ""
    rep_times_s: tuple[float, ...] = ()


WindowCounterFn = Callable[[list[PoseSample], float, float], WindowCountResult]


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    idx = max(0.0, min(1.0, q)) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _cadence_hz(times: list[float], max_gap_s: float = 1.0) -> float:
    deltas = [
        times[i] - times[i - 1]
        for i in range(1, len(times))
        if 0.0 < (times[i] - times[i - 1]) <= max_gap_s
    ]
    if not deltas:
        return 0.0
    deltas.sort()
    return 1.0 / max(deltas[len(deltas) // 2], 1e-4)


def _count_cycles(
    method: str,
    series: list[tuple[float, float, float, bool]],
    *,
    min_travel: float,
    min_rep_gap_s: float,
    max_gap_s: float = 1.0,
) -> WindowCountResult:
    """Shared hysteresis phase counter over ``(time_s, low_val, high_val, valid)`` tuples."""
    valid_rows = [r for r in series if r[3]]
    if len(valid_rows) < 5:
        return WindowCountResult(method, 0, f"too few samples ({len(valid_rows)})")

    mids = [0.5 * (r[1] + r[2]) for r in valid_rows]
    lo, hi = _percentile(mids, 0.10), _percentile(mids, 0.90)
    travel = hi - lo
    if travel < min_travel:
        return WindowCountResult(method, 0, f"travel {travel:.2f} < {min_travel:.2f}")

    flex_t = lo + 0.30 * travel
    ext_t = lo + 0.70 * travel
    classified: list[tuple[str, float]] = []
    prev_t: float | None = None
    for t, low_v, high_v, ok in series:
        if prev_t is not None and (t - prev_t) > max_gap_s:
            classified.append(("gap", t))
        prev_t = t
        if not ok:
            classified.append(("gap", t))
        elif low_v <= flex_t:
            classified.append(("flexed", t))
        elif high_v >= ext_t:
            classified.append(("extended", t))
        else:
            classified.append(("middle", t))

    low_rate = _cadence_hz([r[0] for r in valid_rows], max_gap_s=max_gap_s) < 12.0
    min_samples, min_dur = (1, 0.0) if low_rate else (2, 0.04)

    stable: list[tuple[str, float]] = []
    run: list[tuple[str, float]] = []
    emitted: str | None = None
    for phase, t in classified:
        if phase in {"middle", "gap"}:
            if phase == "gap":
                stable.append((phase, t))
            run = []
            emitted = None
            continue
        if run and run[-1][0] != phase:
            run = []
            emitted = None
        run.append((phase, t))
        if emitted != phase and len(run) >= min_samples and (run[-1][1] - run[0][1]) >= min_dur:
            stable.append(run[len(run) // 2])
            emitted = phase

    state = "need_ext"
    peak_t: float | None = None
    rep_times: list[float] = []
    for phase, t in stable:
        if phase == "gap":
            state = "need_ext"
            peak_t = None
        elif state == "need_ext":
            if phase == "extended":
                state = "need_flex"
        elif state == "need_flex":
            if phase == "flexed":
                state = "need_ret"
                peak_t = t
        elif phase == "extended":
            if peak_t is not None and (not rep_times or (peak_t - rep_times[-1]) >= min_rep_gap_s):
                rep_times.append(round(peak_t, 3))
            state = "need_flex"
            peak_t = None

    return WindowCountResult(method, len(rep_times), f"travel={travel:.2f}", tuple(rep_times))


def _in_window(samples: list[PoseSample], start_s: float, end_s: float) -> list[PoseSample]:
    return sorted(
        [s for s in samples if s.detected and start_s <= s.time_s <= end_s], key=lambda s: s.time_s
    )


def count_elbow_curl(
    samples: list[PoseSample],
    start_s: float,
    end_s: float,
    *,
    min_joint_score: float = 0.25,
) -> WindowCountResult:
    """Count complete extension-flexion-extension elbow cycles (bilateral with single-arm fallback)."""
    # Keep elbow/wrist sensitivity at most 0.25 because curled joints drop confidence briefly.
    eff_score = min(float(min_joint_score), 0.25)
    bilateral: list[tuple[float, float, float, bool]] = []
    unilateral: list[tuple[float, float, float, bool]] = []
    bi_valid = 0
    uni_valid = 0
    for s in _in_window(samples, start_s, end_s):
        la, ra = elbow_angles(s, min_score=eff_score)
        if la is not None and ra is not None:
            bilateral.append((s.time_s, max(la, ra), min(la, ra), True))
            unilateral.append((s.time_s, 0.5 * (la + ra), 0.5 * (la + ra), True))
            bi_valid += 1
            uni_valid += 1
        elif la is not None or ra is not None:
            ang = la if la is not None else ra
            assert ang is not None
            bilateral.append((s.time_s, 0.0, 0.0, False))
            unilateral.append((s.time_s, ang, ang, True))
            uni_valid += 1
        else:
            bilateral.append((s.time_s, 0.0, 0.0, False))
            unilateral.append((s.time_s, 0.0, 0.0, False))
    if bi_valid >= max(5, uni_valid // 2):
        return _count_cycles("elbow_curl", bilateral, min_travel=45.0, min_rep_gap_s=0.70)
    return _count_cycles("elbow_curl", unilateral, min_travel=45.0, min_rep_gap_s=0.70)


def count_row_cycle(
    samples: list[PoseSample],
    start_s: float,
    end_s: float,
    *,
    min_joint_score: float = DEFAULT_MIN_JOINT_SCORE,
) -> WindowCountResult:
    """Count complete extended-pulled-extended wrist-pull cycles (supports 1 or 2 visible wrists)."""
    series: list[tuple[float, float, float, bool]] = []
    for s in _in_window(samples, start_s, end_s):
        left_ok = joint_visible(s, 5, min_score=min_joint_score) and joint_visible(
            s, 11, min_score=min_joint_score
        )
        right_ok = joint_visible(s, 6, min_score=min_joint_score) and joint_visible(
            s, 12, min_score=min_joint_score
        )
        wrists = [i for i in (9, 10) if joint_visible(s, i, min_score=min_joint_score)]
        if not (left_ok or right_ok) or not wrists:
            series.append((s.time_s, 0.0, 0.0, False))
            continue
        if left_ok and right_ok:
            p5, p6 = _scaled_pt(s, 5), _scaled_pt(s, 6)
            p11, p12 = _scaled_pt(s, 11), _scaled_pt(s, 12)
            sh = (0.5 * (p5[0] + p6[0]), 0.5 * (p5[1] + p6[1]))
            hp = (0.5 * (p11[0] + p12[0]), 0.5 * (p11[1] + p12[1]))
            scale = max(math.dist(p5, p6), math.dist(sh, hp))
        else:
            si, hi = (5, 11) if left_ok else (6, 12)
            sh, hp = _scaled_pt(s, si), _scaled_pt(s, hi)
            scale = math.dist(sh, hp)
        if scale < 0.035:
            series.append((s.time_s, 0.0, 0.0, False))
            continue
        wr_y = sum(s.keypoints[i][1] for i in wrists) / float(len(wrists))
        val = (wr_y - sh[1]) / scale
        series.append((s.time_s, val, val, True))
    return _count_cycles("row_cycle", series, min_travel=0.30, min_rep_gap_s=0.55)


WINDOW_COUNTERS: dict[str, WindowCounterFn] = {
    "elbow_curl": count_elbow_curl,
    "row_cycle": count_row_cycle,
}


def invoke_window_counter(
    counter_fn: WindowCounterFn,
    samples: list[PoseSample],
    start_s: float,
    end_s: float,
    *,
    min_joint_score: float = DEFAULT_MIN_JOINT_SCORE,
) -> WindowCountResult:
    """Invoke a built-in or user ``WindowCounterFn``, passing ``min_joint_score`` if accepted."""
    try:
        sig = inspect.signature(counter_fn)
        accepts_mjs = "min_joint_score" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_mjs = False
    if accepts_mjs:
        return counter_fn(samples, start_s, end_s, min_joint_score=min_joint_score)  # type: ignore[call-arg]
    return counter_fn(samples, start_s, end_s)


def resolve_window_counter(name: str, *, base_dir: Path | None = None) -> WindowCounterFn:
    """Resolve built-in counter name or dynamic ``pkg.mod:fn`` plugin."""
    if name in WINDOW_COUNTERS:
        return WINDOW_COUNTERS[name]
    if ":" in name:
        for search_dir in (base_dir, Path.cwd()):
            if search_dir is not None:
                p_str = str(search_dir.resolve())
                if p_str not in sys.path:
                    sys.path.append(p_str)
        mod_name, fn_name = name.split(":", 1)
        fn = getattr(import_module(mod_name), fn_name)
        if not callable(fn):
            raise TypeError(f"Window counter {name!r} is not callable")
        return fn
    raise ValueError(
        f"Unknown window_counter {name!r}; allowed: {sorted(WINDOW_COUNTERS)} or 'pkg.mod:fn'"
    )
