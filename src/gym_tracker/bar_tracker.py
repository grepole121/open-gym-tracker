"""Exercise-agnostic zero-ML horizontal barbell ridge tracker (~1.3 ms/frame at 720p).

Works on ANY barbell exercise (bench, squat, front squat, OHP, RDL/deadlift, row, curl)
whenever ``bar_roi: [x0, y0, x1, y1]`` is set on the exercise. Supports bright, dark, or
auto-polarity bars (chrome bars against dark walls OR black bars against light walls).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

STRIP_PX_REF = 20
RIDGE_HALF_PX_REF = 5
PEAKS_PER_STRIP = 2
MIN_PEAK_STRENGTH = 12.0
LINE_MIN_STRENGTH = 15.0
LINE_MAX_STEP = 0.0055
LINE_MAX_SKIP = 3
LINE_MIN_STRIPS = 6


def measure_bar_ridges(
    frame: np.ndarray,
    *,
    roi: tuple[float, float, float, float],
    polarity: str = "auto",
    strip_px: int | None = None,
    ridge_half_px: int | None = None,
) -> dict[str, Any] | None:
    """Extract horizontal ridge peaks inside ``roi`` (grayscale + strip-average first for ~8x speedup)."""
    arr = np.asarray(frame)
    if arr.ndim not in (2, 3) or arr.shape[0] < 40 or arr.shape[1] < 40:
        return None
    if not all(math.isfinite(float(v)) for v in roi):
        return None
    if roi[2] <= roi[0] or roi[3] <= roi[1]:
        return None
    h, w = int(arr.shape[0]), int(arr.shape[1])
    x0 = max(0, min(w - 1, int(roi[0] * w)))
    x1 = max(x0 + 1, min(w, int(roi[2] * w)))
    half = (
        ridge_half_px if ridge_half_px is not None else max(2, round(RIDGE_HALF_PX_REF * h / 900.0))
    )
    if half * 2 + 3 > h:
        return None
    y0 = max(half, min(h - half - 1, int(roi[1] * h)))
    y1 = min(h - half, int(roi[3] * h))
    if y1 - y0 < 3:
        return None
    if strip_px is not None:
        eff_strip = max(1, int(strip_px))
    else:
        eff_strip = max(4, round(STRIP_PX_REF * w / 1200.0))
        if (x1 - x0) // eff_strip < LINE_MIN_STRIPS and (x1 - x0) >= LINE_MIN_STRIPS * 4:
            eff_strip = max(4, (x1 - x0) // LINE_MIN_STRIPS)
    strips = (x1 - x0) // eff_strip
    if strips < LINE_MIN_STRIPS:
        return None

    crop = arr[y0 - half : y1 + half, x0 : x0 + strips * eff_strip]
    if crop.shape[0] < 2 * half + 3:
        return None
    gray_u8 = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # Strip-average first: shrinks the ridge filter input by eff_strip (~10-20x fewer ops).
    strip_means = gray_u8.reshape(gray_u8.shape[0], strips, eff_strip).mean(
        axis=2, dtype=np.float32
    )
    ridge = strip_means[half:-half] - 0.5 * (strip_means[: -2 * half] + strip_means[2 * half :])

    if polarity == "bright":
        profile = np.maximum(ridge, 0.0)
    elif polarity == "dark":
        profile = np.maximum(-ridge, 0.0)
    else:
        profile = np.abs(ridge)

    rows = profile.shape[0]
    smooth = profile.copy()
    if rows >= 3:
        smooth[1:-1] = (profile[:-2] + 2.0 * profile[1:-1] + profile[2:]) * 0.25

    cols = np.arange(strips)
    row_idx = np.arange(rows)[:, None]
    remaining = smooth
    peaks: list[list[float]] = []
    for _ in range(PEAKS_PER_STRIP):
        best = remaining.argmax(axis=0)
        strength = remaining[best, cols]
        for s in np.nonzero(strength >= MIN_PEAK_STRENGTH)[0]:
            k = int(best[s])
            offset = 0.0
            if 0 < k < rows - 1:
                a, c, b = smooth[k - 1, s], smooth[k, s], smooth[k + 1, s]
                curv = a - 2.0 * c + b
                if curv < 0.0:
                    offset = float(min(0.5, max(-0.5, 0.5 * (a - b) / curv)))
            peaks.append(
                [int(s), round((y0 + k + offset) / float(h), 4), round(float(strength[s]), 1)]
            )
        remaining = np.where(np.abs(row_idx - best[None, :]) <= 3 * half, -1.0, remaining)
    peaks.sort(key=lambda p: (p[0], -p[2]))
    return {
        "roi": [round(float(v), 4) for v in roi],
        "strips": int(strips),
        "frame": [w, h],
        "peaks": peaks,
    }


@dataclass(frozen=True)
class BarChain:
    strips: dict[int, float]
    y_median: float
    strength: float
    span: int

    @property
    def count(self) -> int:
        return len(self.strips)


def extract_bar_chains(
    evidence: dict[str, Any] | None,
    *,
    min_strips: int = LINE_MIN_STRIPS,
    max_chains: int = 4,
    max_step: float = LINE_MAX_STEP,
) -> list[BarChain]:
    """Extract disjoint smooth horizontal chains via DP (longest/strongest first)."""
    if not isinstance(evidence, dict):
        return []
    nodes: list[tuple[int, float, float]] = []
    for peak in evidence.get("peaks") or ():
        try:
            s, y, st = int(peak[0]), float(peak[1]), float(peak[2])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(y) and math.isfinite(st) and st >= LINE_MIN_STRENGTH and 0.0 <= y <= 1.0:
            nodes.append((s, y, st))
    nodes.sort()
    if len(nodes) < min_strips:
        return []

    used: set[int] = set()
    chains: list[BarChain] = []
    for _ in range(max_chains):
        active = [i for i in range(len(nodes)) if i not in used]
        if len(active) < min_strips:
            break
        dp: list[tuple[int, float, int]] = []
        for pos, idx in enumerate(active):
            s, y, st = nodes[idx]
            best = (1, st, -1)
            for p_pos in range(pos - 1, -1, -1):
                p_idx = active[p_pos]
                gap = s - nodes[p_idx][0]
                if gap > LINE_MAX_SKIP:
                    break
                if gap >= 1 and abs(y - nodes[p_idx][1]) <= max_step * gap:
                    cand = (dp[p_pos][0] + 1, dp[p_pos][1] + st, p_pos)
                    if cand[:2] > best[:2]:
                        best = cand
            dp.append(best)
        best_pos = max(range(len(active)), key=lambda p: dp[p][:2])
        if dp[best_pos][0] < min_strips:
            break
        picked: list[tuple[int, float, float]] = []
        cur = best_pos
        while cur >= 0:
            idx = active[cur]
            used.add(idx)
            picked.append(nodes[idx])
            cur = dp[cur][2]
        picked.sort(key=lambda n: n[0])
        ys = sorted(n[1] for n in picked)
        chains.append(
            BarChain(
                strips={n[0]: n[1] for n in picked},
                y_median=float(ys[len(ys) // 2]),
                strength=float(sum(n[2] for n in picked) / len(picked)),
                span=int(picked[-1][0] - picked[0][0] + 1),
            )
        )
    return chains


def _compare_profiles(
    line: dict[int, float], ref: dict[int, float] | None, tol: float
) -> tuple[int, float]:
    if not line or not ref:
        return 0, 0.0
    shared = [s for s in line if s in ref]
    if not shared:
        return 0, 0.0
    close = sum(abs(line[s] - ref[s]) <= tol for s in shared)
    return len(shared), close / len(shared)


def _racked_peaks_fraction(
    evidence: dict[str, Any] | None, ref: dict[int, float] | None, tol: float
) -> float:
    if not ref or not isinstance(evidence, dict):
        return 0.0
    matched: set[int] = set()
    for peak in evidence.get("peaks") or ():
        try:
            s, y, st = int(peak[0]), float(peak[1]), float(peak[2])
        except (TypeError, ValueError, IndexError):
            continue
        if st >= LINE_MIN_STRENGTH and s in ref and abs(y - ref[s]) <= tol:
            matched.add(s)
    return len(matched) / float(len(ref))


@dataclass
class RackedBarTracker:
    """Generic racked/resting barbell rep counter for either direction (+1 down, -1 up)."""

    working_direction: int = 1
    min_rep_travel: float = 0.06
    min_rep_dwell_s: float = 0.20
    racked_s: float = 1.0
    still_tol: float = 0.0022
    still_s: float = 1.5
    match_tol: float = 0.0035
    racked_tol: float = 0.0022
    racked_fraction: float = 0.75
    out_fraction: float = 0.50
    out_s: float = 0.10
    relocate_s: float = 8.0
    stale_s: float = 3.0

    mode: str = "racked"
    rest: dict[int, float] | None = None
    still_ref: dict[int, float] | None = None
    still_since_s: float | None = None
    seen_s: float | None = None
    mismatch_since_s: float | None = None
    start_s: float | None = None
    armed_s: float | None = None
    reps: int = 0
    rep_times_s: list[float] = field(default_factory=list)
    in_rep: bool = False
    rep_since_s: float | None = None
    rep_confirmed: bool = False
    rep_peak_travel: float = 0.0
    rep_peak_time_s: float | None = None
    max_travel: float = 0.0
    racked_since_s: float | None = None
    last_motion_s: float | None = None
    last_travel: float | None = None
    last_y: float | None = None

    def is_seen(self, t: float) -> bool:
        return self.seen_s is not None and (t - self.seen_s) <= self.stale_s

    def is_open(self) -> bool:
        return self.mode == "out"

    def close_window(self) -> None:
        self.mode = "racked"
        self.mismatch_since_s = None
        self.start_s = None
        self.armed_s = None
        self.reps = 0
        self.rep_times_s = []
        self.in_rep = False
        self.rep_since_s = None
        self.rep_confirmed = False
        self.rep_peak_travel = 0.0
        self.rep_peak_time_s = None
        self.max_travel = 0.0
        self.racked_since_s = None
        self.last_motion_s = None
        self.last_travel = None

    def reset_outage(self) -> None:
        """Reset transient acquisition, dwell, and open-rep state across camera discontinuities."""
        self.close_window()
        self.still_ref = None
        self.still_since_s = None
        self.seen_s = None
        self.last_y = None

    def _select_chain(self, chains: list[BarChain]) -> BarChain | None:
        if not chains:
            return None
        if len(chains) == 1:
            return chains[0]
        if self.mode == "racked" and self.rest:
            # Prefer a chain matching the learned rest bar so a stronger rack beam doesn't hide it.
            best_rest = max(
                chains,
                key=lambda ch: (
                    _compare_profiles(ch.strips, self.rest, self.match_tol)[1],
                    ch.count,
                    ch.strength,
                ),
            )
            shared, frac = _compare_profiles(best_rest.strips, self.rest, self.match_tol)
            if shared >= LINE_MIN_STRIPS and frac >= self.out_fraction:
                return best_rest
        if self.mode == "out" and self.last_y is not None:
            # While unracked, prefer a chain close to the moving bar (avoid snapping to static rails).
            return min(
                chains,
                key=lambda ch: (abs(ch.y_median - self.last_y) - 0.002 * min(ch.count, 20),),
            )
        return chains[0]

    def update(
        self, t: float, evidence: dict[str, Any] | None, *, can_arm: bool = True
    ) -> dict[str, Any] | None:
        chains = extract_bar_chains(evidence, max_chains=4)
        chosen = self._select_chain(chains)
        line = chosen.strips if chosen is not None else {}
        if chosen is not None:
            self.last_y = chosen.y_median
            self.seen_s = t
            shared, frac = _compare_profiles(line, self.still_ref, self.still_tol)
            if self.still_ref and shared >= LINE_MIN_STRIPS and frac >= self.racked_fraction:
                for k, v in line.items():
                    self.still_ref.setdefault(k, v)
            else:
                self.still_ref = dict(line)
                self.still_since_s = t
        elif self.seen_s is not None and (t - self.seen_s) > 0.5:
            # Empty gap invalidates continuous stillness / relocation dwell.
            self.still_ref = None
            self.still_since_s = None

        still_for = (t - self.still_since_s) if (line and self.still_since_s is not None) else 0.0
        shared, matching = _compare_profiles(line, self.rest, self.match_tol)
        known = shared >= LINE_MIN_STRIPS
        rest_peaks_frac = _racked_peaks_fraction(evidence, self.rest, self.match_tol)
        still_on_rest = (
            bool(self.rest)
            and len(self.rest) >= LINE_MIN_STRIPS
            and rest_peaks_frac >= self.out_fraction
        )

        if self.mode == "racked":
            unracked = bool(self.rest and known and matching < self.out_fraction)
            if not unracked or still_on_rest:
                self.mismatch_since_s = None
                if line and still_for >= self.still_s and not unracked:
                    # Replace rest profile cleanly when static so old shifted strips never accumulate.
                    self.rest = dict(self.still_ref or line)
                return None
            if self.mismatch_since_s is None:
                self.mismatch_since_s = t
            if (t - self.mismatch_since_s) >= self.out_s:
                start_s = self.mismatch_since_s
                self.close_window()
                self.mode = "out"
                self.start_s = start_s
                self.last_motion_s = t
                return {"event": "unracked", "start_s": self.start_s}
            return None

        event: dict[str, Any] | None = None
        travel: float | None = None
        if line and self.rest:
            deltas = sorted(
                (line[s] - self.rest[s]) * self.working_direction for s in line if s in self.rest
            )
            if len(deltas) >= 4:
                travel = float(deltas[len(deltas) // 2])

        spurious = still_on_rest and not (known and matching > 0.5)
        if still_on_rest and self.in_rep and not self.rep_confirmed:
            self.in_rep = False
            self.rep_since_s = None
            self.rep_peak_travel = 0.0

        if travel is not None and not spurious:
            if self.last_travel is None or abs(travel - self.last_travel) > 0.005:
                self.last_motion_s = t
                self.last_travel = travel
            go_thresh = (
                max(self.min_rep_travel, 0.65 * self.max_travel)
                if self.reps
                else self.min_rep_travel
            )
            ret_thresh = max(0.5 * self.min_rep_travel, 0.45 * self.max_travel)

            if not self.in_rep and travel >= go_thresh and (can_arm or self.armed_s is not None):
                self.in_rep = True
                self.rep_since_s = t
                self.rep_peak_travel = travel
                self.rep_peak_time_s = t
                self.rep_confirmed = self.min_rep_dwell_s <= 0.0
                if self.rep_confirmed and self.armed_s is None:
                    self.armed_s = t
                    event = {"event": "armed"}
            elif self.in_rep:
                held = (
                    (t - self.rep_since_s) if self.rep_since_s is not None else self.min_rep_dwell_s
                )
                dwell_ok = (held + 1e-6) >= self.min_rep_dwell_s
                if travel <= ret_thresh:
                    peak = max(self.rep_peak_travel, travel)
                    peak_t = self.rep_peak_time_s if self.rep_peak_time_s is not None else t
                    was_confirmed = self.rep_confirmed
                    rep_start = self.rep_since_s
                    self.in_rep = False
                    self.rep_since_s = None
                    self.rep_confirmed = False
                    self.rep_peak_travel = 0.0
                    self.rep_peak_time_s = None
                    # Also confirm fast/low-FPS reps whose dwell completes right as they return.
                    qualifies = (
                        dwell_ok
                        and peak >= go_thresh
                        and (was_confirmed or can_arm or self.armed_s is not None)
                    )
                    if qualifies:
                        self.max_travel = max(self.max_travel, peak)
                        if self.armed_s is None and can_arm:
                            self.armed_s = rep_start if rep_start is not None else t
                        if self.armed_s is not None:
                            self.reps += 1
                            self.rep_times_s.append(round(peak_t, 3))
                            event = {"event": "rep", "reps": self.reps, "time_s": peak_t}
                elif not self.rep_confirmed and travel < go_thresh:
                    # On fast / low-FPS reps, dwell may complete right as the bar exits the peak zone.
                    if dwell_ok and (can_arm or self.armed_s is not None):
                        self.rep_confirmed = True
                        self.max_travel = max(self.max_travel, self.rep_peak_travel)
                        if self.armed_s is None and can_arm:
                            self.armed_s = self.rep_since_s if self.rep_since_s is not None else t
                            event = {"event": "armed"}
                    else:
                        self.in_rep = False
                        self.rep_since_s = None
                        self.rep_peak_travel = 0.0
                        self.rep_peak_time_s = None
                else:
                    if travel >= self.rep_peak_travel:
                        self.rep_peak_travel = travel
                        self.rep_peak_time_s = t
                    if (
                        not self.rep_confirmed
                        and dwell_ok
                        and (can_arm or self.armed_s is not None)
                    ):
                        self.rep_confirmed = True
                        self.max_travel = max(self.max_travel, self.rep_peak_travel)
                        if self.armed_s is None and can_arm:
                            self.armed_s = self.rep_since_s if self.rep_since_s is not None else t
                            event = {"event": "armed"}

        r_shared, r_frac = _compare_profiles(line, self.rest, self.racked_tol)
        r_peaks = _racked_peaks_fraction(evidence, self.rest, self.racked_tol)
        is_racked = (r_shared >= LINE_MIN_STRIPS and r_frac >= self.racked_fraction) or (
            bool(self.rest)
            and len(self.rest) >= LINE_MIN_STRIPS
            and r_peaks >= self.racked_fraction
        )
        if is_racked:
            if self.racked_since_s is None:
                self.racked_since_s = t
            if (t - self.racked_since_s) >= self.racked_s:
                out = {
                    "event": "racked" if self.reps > 0 else "discarded",
                    "reason": "bar_racked",
                    "start_s": self.start_s,
                    "end_s": self.racked_since_s,
                    "confirmed_at_s": t,
                    "reps": self.reps,
                    "rep_times_s": tuple(self.rep_times_s),
                }
                self.close_window()
                return out
        else:
            self.racked_since_s = None
            if (
                self.reps == 0
                and self.armed_s is None
                and line
                and not still_on_rest
                and still_for >= self.relocate_s
            ):
                new_rest = dict(self.still_ref or {})
                self.close_window()
                self.rest = new_rest
                return {"event": "discarded", "reason": "bar_relocated"}
        return event


@dataclass
class FreeBarTracker:
    """Alpha-beta competing-chain barbell tracker for free-moving barbell lifts."""

    acquire_frames: int = 3
    min_strips: int = LINE_MIN_STRIPS
    max_chains: int = 6
    base_jump_tol: float = 0.04
    max_vel_y: float = 1.4
    max_dropout_s: float = 0.40
    max_predict_s: float = 0.067

    tracking: bool = False
    y: float | None = None
    last_measured_y: float | None = None
    vel_y: float = 0.0
    strips: dict[int, float] = field(default_factory=dict)
    last_t: float | None = None
    last_meas_t: float | None = None
    acq_count: int = 0
    acq_y: float | None = None

    def reset(self) -> None:
        self.tracking = False
        self.y = None
        self.last_measured_y = None
        self.vel_y = 0.0
        self.strips = {}
        self.last_t = None
        self.last_meas_t = None
        self.acq_count = 0
        self.acq_y = None

    def update(self, t: float, evidence: dict[str, Any] | None) -> float | None:
        """Return smooth normalized barbell ``y`` in ``[0, 1]``, or None when lost."""
        if self.last_t is not None and t < self.last_t:
            self.reset()
        chains = extract_bar_chains(
            evidence, min_strips=self.min_strips, max_chains=self.max_chains
        )
        self.last_t = t

        if self.tracking and self.last_measured_y is not None and self.last_meas_t is not None:
            dt = max(0.0, t - self.last_meas_t)
            if dt > self.max_dropout_s:
                self.reset()
            else:
                # Predict cleanly from last_measured_y (never compound onto previous prediction).
                y_pred = max(
                    0.0, min(1.0, self.last_measured_y + self.vel_y * min(dt, self.max_predict_s))
                )
                max_jump = self.base_jump_tol + self.max_vel_y * dt
                best: BarChain | None = None
                best_score = -1e9
                for ch in chains:
                    dy = abs(ch.y_median - y_pred)
                    if dy > max_jump:
                        continue
                    _, shared = _compare_profiles(
                        ch.strips, self.strips, max(0.015, 0.5 * max_jump)
                    )
                    score = (
                        3.0 * (1.0 - dy / max(max_jump, 1e-6))
                        + 1.2 * shared
                        + 0.5 * min(1.0, ch.count / 20.0)
                    )
                    if score > best_score:
                        best_score = score
                        best = ch
                if best is not None:
                    res = best.y_median - y_pred
                    moving = abs(res) > 0.004 or abs(self.vel_y) > 0.04
                    alpha, beta = (0.65, 0.25) if moving else (0.28, 0.05)
                    y_new = max(0.0, min(1.0, y_pred + alpha * res))
                    if dt >= 1e-4:
                        self.vel_y = max(
                            -self.max_vel_y,
                            min(self.max_vel_y, self.vel_y + (beta / max(dt, 1 / 60.0)) * res),
                        )
                    self.y = y_new
                    self.last_measured_y = y_new
                    self.strips = dict(best.strips)
                    self.last_meas_t = t
                    return self.y
                self.y = y_pred
                return self.y

        if not chains:
            self.acq_count = 0
            self.acq_y = None
            return None
        seed = max(chains, key=lambda c: (c.count, c.span, c.strength))
        if self.acq_y is not None and abs(seed.y_median - self.acq_y) <= self.base_jump_tol * 2.0:
            self.acq_count += 1
        else:
            self.acq_count = 1
        self.acq_y = seed.y_median
        if self.acq_count >= self.acquire_frames:
            self.tracking = True
            self.y = seed.y_median
            self.last_measured_y = seed.y_median
            self.vel_y = 0.0
            self.strips = dict(seed.strips)
            self.last_meas_t = t
            self.acq_count = 0
            return self.y
        return None
