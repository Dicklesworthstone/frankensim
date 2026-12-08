#!/usr/bin/env python3
"""Deterministic physical brass player-gesture generator (`frankensim-gesture-schedule-v1`).

Converts single-note expressive profiles or declarative multi-note brass phrase
specifications into continuous physical control tracks:
  - `blow` (`blowing-pressure`, unit `pressure-pa`, finite `>= 0`)
  - `lip`  (`pre-stress`, unit `multiplier`, finite `> 0`)

NO PITCH IS EVER PRESCRIBED. Every note specifies physical embouchure pre-stress,
blowing pressure [Pa], and bore configuration (`head_key`). Any resulting attack
brightness lag, harmonic lock-in, pitch sag, or shimmer emerges purely from the
coupled lip-valve and gas-bore physics (`crates/fs-couple/src/brass_loop.rs` and
`brass_loop/nonlinear.rs`).

Also emits structured sidecar metadata for downstream multi-path / mute / room
pipelines: inter-phrase breath windows, valve-transition markers, and optional
moving hand/plunger openness `open in [0, 1]`.

Provenance: authored-estimate player phrasing laws (informed by qualitative
articulation patterns from `benwaffle/instrument-sim` `brass.js:51-224` adapted
strictly onto physical pressure and lip pre-stress inputs; nothing is fitted to
UIowa MIS recordings).

Bead: `frankensim-brass-realism` child `.1`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GESTURE_SCHEMA = "frankensim-gesture-schedule-v1"
MAX_BRASS_EVENTS = 16_384
VALID_FLAGS = frozenset("svcdghbt")
EXPRESSIVE_PROFILES = ("steady", "tongued", "vibrato", "lyrical")
PROVENANCE_NOTE = (
    "authored-estimate physical player control curve; zero pitch prescription; "
    "not fitted to UIowa MIS recordings"
)


class GestureError(ValueError):
    """Fail-closed validation error for physical brass phrase inputs."""


def _require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GestureError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise GestureError(f"{name} must be finite, got {value!r}")
    return out


def _require_nonneg(value: Any, name: str) -> float:
    out = _require_finite(value, name)
    if out < 0.0:
        raise GestureError(f"{name} must be >= 0, got {out}")
    return out


def _require_pos(value: Any, name: str) -> float:
    out = _require_finite(value, name)
    if out <= 0.0:
        raise GestureError(f"{name} must be > 0, got {out}")
    return out


def _clamp01(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x


def _fmt_f64(x: float) -> str:
    """Format finite float in canonical Rust `{:e}` / `fs-scenario` shortest IEEE-754 form."""
    if not math.isfinite(x):
        raise GestureError(f"cannot serialize non-finite value {x!r}")
    if x == 0.0:
        return "0e0"
    neg = x < 0.0
    s = repr(abs(float(x)))
    if "e" in s or "E" in s:
        mant, exp_s = s.lower().split("e", 1)
        exp = int(exp_s)
    else:
        if "." in s:
            int_p, frac_p = s.split(".", 1)
        else:
            int_p, frac_p = s, ""
        digits = (int_p + frac_p).lstrip("0")
        if int_p != "0":
            exp = len(int_p) - 1
        else:
            exp = -(len(frac_p) - len(frac_p.lstrip("0")) + 1)
        mant = digits[0] if len(digits) == 1 else f"{digits[0]}.{digits[1:]}"
    if "." in mant:
        mant = mant.rstrip("0").rstrip(".")
    out = f"{mant}e{exp}"
    return f"-{out}" if neg else out


class SeededRng:
    """Deterministic Mulberry32 PRNG (identical output across Python builds/OS)."""

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise GestureError(f"seed must be an integer, got {seed!r}")
        self._state = seed & 0xFFFFFFFF

    def uniform(self) -> float:
        self._state = (self._state + 0x6D2B79F5) & 0xFFFFFFFF
        x = self._state
        x = ((x ^ (x >> 15)) * (1 | x)) & 0xFFFFFFFF
        x = (x + (((x ^ (x >> 7)) * (61 | x)) & 0xFFFFFFFF)) ^ x
        x &= 0xFFFFFFFF
        return ((x ^ (x >> 14)) & 0xFFFFFFFF) / 4294967296.0

    def between(self, low: float, high: float) -> float:
        return low + (high - low) * self.uniform()

    def normal(self) -> float:
        u1 = max(1.0 - self.uniform(), 1e-15)
        u2 = self.uniform()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _two_pole_smooth(samples: list[float], tau_s: float, rate_hz: float, init: float) -> list[float]:
    """Causal cascaded two-pole low-pass smoother anchored at `init`."""
    n = len(samples)
    if n == 0 or tau_s <= 0.0:
        return list(samples)
    alpha = math.exp(-1.0 / (tau_s * rate_hz))
    one_m = 1.0 - alpha
    out = list(samples)
    for _ in range(2):
        y = init
        for i in range(n):
            y = one_m * out[i] + alpha * y
            out[i] = y
    return out


def _band_limited_noise(total: int, control_rate_hz: float, knot_rate_hz: float, rng: SeededRng) -> list[float]:
    """Linearly interpolated Gaussian noise knots (~unit variance at knots)."""
    if total == 0:
        return []
    if knot_rate_hz <= 0.0:
        return [0.0] * total
    duration_s = total / control_rate_hz
    count = int(math.ceil(duration_s * knot_rate_hz)) + 2
    knots = [rng.normal() for _ in range(count)]
    scale = knot_rate_hz / control_rate_hz
    out = [0.0] * total
    for i in range(total):
        pos = i * scale
        j = int(pos)
        frac = pos - j
        out[i] = knots[j] * (1.0 - frac) + knots[j + 1] * frac
    return out


@dataclass(frozen=True)
class PhraseNote:
    """One note in physical control coordinates (no pitch/Hz/MIDI input)."""

    beat: float
    length_beats: float
    head_key: str
    pre_stress: float
    sustain_pa: float
    attack_pa: float | None = None
    flags: str = ""
    plunger_open: float | None = None
    label: str = ""

    def validate(self, idx: int) -> None:
        _require_nonneg(self.beat, f"notes[{idx}].beat")
        _require_pos(self.length_beats, f"notes[{idx}].length_beats")
        if not self.head_key or not isinstance(self.head_key, str) or self.head_key in ("-", "UNKNOWN"):
            raise GestureError(f"notes[{idx}].head_key is invalid: {self.head_key!r}")
        _require_pos(self.pre_stress, f"notes[{idx}].pre_stress")
        _require_nonneg(self.sustain_pa, f"notes[{idx}].sustain_pa")
        if self.attack_pa is not None:
            _require_nonneg(self.attack_pa, f"notes[{idx}].attack_pa")
        if not isinstance(self.flags, str):
            raise GestureError(f"notes[{idx}].flags must be a string")
        bad = sorted(set(self.flags) - VALID_FLAGS)
        if bad:
            raise GestureError(
                f"notes[{idx}].flags contains unknown flag(s) {''.join(bad)!r}; "
                f"allowed: {''.join(sorted(VALID_FLAGS))}"
            )
        if self.plunger_open is not None:
            po = _require_finite(self.plunger_open, f"notes[{idx}].plunger_open")
            if not (0.0 <= po <= 1.0):
                raise GestureError(f"notes[{idx}].plunger_open must be in [0, 1], got {po}")


@dataclass(frozen=True)
class PhraseConfig:
    """Explicit physical player phrasing parameters (SI units where dimensioned)."""

    bpm: float = 60.0
    lead_in_s: float = 0.0
    tail_s: float = 0.12
    ritard_from_beats: float = 1e9
    ritard_quad: float = 0.0
    control_rate_hz: int = 700
    level_smoothing_s: float = 0.018
    rearticulation_gap_s: float = 0.045
    breath_gap_s: float = 0.25
    inhale_gap_s: float = 0.20
    max_inhale_s: float = 0.50
    slur_time_s: float = 0.018
    slur_width_s: float = 0.030
    slur_dip: float = 0.12
    legato_blend_s: float = 0.25
    tongue_tau_s: float = 0.028
    tongue_pre_stress_droop: float = 0.012
    tongue_pre_stress_tau_s: float = 0.018
    scoop_pre_stress_depth: float = 0.045
    scoop_duration_s: float = 0.11
    bend_pre_stress_depth: float = 0.035
    breathy_pressure_scale: float = 0.78
    breathy_pre_stress_scale: float = 0.992
    arch_swell_min_s: float = 0.50
    arch_swell_floor: float = 0.78
    phrase_end_taper_s: float = 0.09
    vibrato_min_note_s: float = 0.42
    vibrato_delay_s: float = 0.22
    vibrato_bloom_frac: float = 0.55
    vibrato_rate_hz: float = 4.9
    vibrato_rate_wander_hz: float = 0.35
    vibrato_pre_stress_depth: float = 0.012
    vibrato_subtle_scale: float = 0.20
    vibrato_pressure_depth: float = 0.022
    jitter_pressure: float = 0.025
    jitter_pre_stress_fast: float = 0.0018
    jitter_pre_stress_slow: float = 0.0014
    fatigue_min_phrase_s: float = 2.0
    fatigue_pressure_drop: float = 0.12
    fatigue_pre_stress_drop: float = 0.003
    timing_jitter_min_s: float = 0.0
    timing_jitter_max_s: float = 0.0
    min_pre_stress: float = 1e-3
    decimate_rel_tol: float = 2e-3
    max_events_per_track: int = 2048

    def validate(self) -> None:
        _require_pos(self.bpm, "bpm")
        _require_nonneg(self.lead_in_s, "lead_in_s")
        _require_nonneg(self.tail_s, "tail_s")
        _require_nonneg(self.ritard_from_beats, "ritard_from_beats")
        _require_nonneg(self.ritard_quad, "ritard_quad")
        if isinstance(self.control_rate_hz, bool) or not isinstance(self.control_rate_hz, int) or self.control_rate_hz < 50:
            raise GestureError(f"control_rate_hz must be an integer >= 50, got {self.control_rate_hz!r}")
        _require_nonneg(self.level_smoothing_s, "level_smoothing_s")
        _require_nonneg(self.rearticulation_gap_s, "rearticulation_gap_s")
        _require_pos(self.breath_gap_s, "breath_gap_s")
        _require_nonneg(self.inhale_gap_s, "inhale_gap_s")
        _require_pos(self.max_inhale_s, "max_inhale_s")
        _require_nonneg(self.slur_time_s, "slur_time_s")
        _require_pos(self.slur_width_s, "slur_width_s")
        sd = _require_finite(self.slur_dip, "slur_dip")
        if not (0.0 <= sd < 1.0):
            raise GestureError(f"slur_dip must be in [0, 1), got {sd}")
        _require_nonneg(self.legato_blend_s, "legato_blend_s")
        _require_pos(self.tongue_tau_s, "tongue_tau_s")
        _require_nonneg(self.tongue_pre_stress_droop, "tongue_pre_stress_droop")
        _require_pos(self.tongue_pre_stress_tau_s, "tongue_pre_stress_tau_s")
        _require_nonneg(self.scoop_pre_stress_depth, "scoop_pre_stress_depth")
        _require_pos(self.scoop_duration_s, "scoop_duration_s")
        _require_nonneg(self.bend_pre_stress_depth, "bend_pre_stress_depth")
        _require_pos(self.breathy_pressure_scale, "breathy_pressure_scale")
        _require_pos(self.breathy_pre_stress_scale, "breathy_pre_stress_scale")
        _require_nonneg(self.arch_swell_min_s, "arch_swell_min_s")
        asf = _require_finite(self.arch_swell_floor, "arch_swell_floor")
        if not (0.0 < asf <= 1.0):
            raise GestureError(f"arch_swell_floor must be in (0, 1], got {asf}")
        _require_nonneg(self.phrase_end_taper_s, "phrase_end_taper_s")
        _require_nonneg(self.vibrato_min_note_s, "vibrato_min_note_s")
        _require_nonneg(self.vibrato_delay_s, "vibrato_delay_s")
        _require_pos(self.vibrato_bloom_frac, "vibrato_bloom_frac")
        _require_nonneg(self.vibrato_rate_hz, "vibrato_rate_hz")
        _require_nonneg(self.vibrato_rate_wander_hz, "vibrato_rate_wander_hz")
        _require_nonneg(self.vibrato_pre_stress_depth, "vibrato_pre_stress_depth")
        _require_nonneg(self.vibrato_subtle_scale, "vibrato_subtle_scale")
        _require_nonneg(self.vibrato_pressure_depth, "vibrato_pressure_depth")
        _require_nonneg(self.jitter_pressure, "jitter_pressure")
        _require_nonneg(self.jitter_pre_stress_fast, "jitter_pre_stress_fast")
        _require_nonneg(self.jitter_pre_stress_slow, "jitter_pre_stress_slow")
        _require_pos(self.fatigue_min_phrase_s, "fatigue_min_phrase_s")
        fpd = _require_finite(self.fatigue_pressure_drop, "fatigue_pressure_drop")
        if not (0.0 <= fpd < 0.9):
            raise GestureError(f"fatigue_pressure_drop must be in [0, 0.9), got {fpd}")
        fps = _require_finite(self.fatigue_pre_stress_drop, "fatigue_pre_stress_drop")
        if not (0.0 <= fps < 0.5):
            raise GestureError(f"fatigue_pre_stress_drop must be in [0, 0.5), got {fps}")
        tmin = _require_finite(self.timing_jitter_min_s, "timing_jitter_min_s")
        tmax = _require_finite(self.timing_jitter_max_s, "timing_jitter_max_s")
        if tmin > tmax:
            raise GestureError(f"timing_jitter_min_s ({tmin}) > timing_jitter_max_s ({tmax})")
        _require_pos(self.min_pre_stress, "min_pre_stress")
        _require_nonneg(self.decimate_rel_tol, "decimate_rel_tol")
        if (
            isinstance(self.max_events_per_track, bool)
            or not isinstance(self.max_events_per_track, int)
            or not (2 <= self.max_events_per_track <= MAX_BRASS_EVENTS)
        ):
            raise GestureError(
                f"max_events_per_track must be in 2..={MAX_BRASS_EVENTS}, got {self.max_events_per_track!r}"
            )


@dataclass
class CompiledGesture:
    """Result of compiling a physical brass phrase into `frankensim-gesture-schedule-v1`."""

    control_rate_hz: int
    duration_s: float
    blow_initial_pa: float
    blow_events: list[tuple[float, float, float]]  # (start_s, ramp_s, target_pa)
    lip_initial_mult: float
    lip_events: list[tuple[float, float, float]]  # (start_s, ramp_s, target_mult)
    schedule_text: str
    sidecar: dict[str, Any] = field(default_factory=dict)


def _douglas_peucker_indices(values: list[float], tol: float, max_points: int) -> list[int]:
    """Iterative Ramer-Douglas-Peucker index selection on uniformly sampled `values`."""
    n = len(values)
    if n <= 2:
        return list(range(n))
    keep = [False] * n
    keep[0] = True
    keep[n - 1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        v_lo = values[lo]
        slope = (values[hi] - v_lo) / (hi - lo)
        best_idx = -1
        best_err = tol
        for i in range(lo + 1, hi):
            err = abs(values[i] - (v_lo + slope * (i - lo)))
            if err > best_err:
                best_err = err
                best_idx = i
        if best_idx >= 0:
            keep[best_idx] = True
            stack.append((lo, best_idx))
            stack.append((best_idx, hi))
    indices = [i for i, flag in enumerate(keep) if flag]
    if len(indices) <= max_points:
        return indices
    # Deterministically escalate tolerance via binary search until within max_points.
    span = max(values) - min(values)
    lo_tol = max(tol, 1e-12)
    hi_tol = max(span * 2.0, lo_tol * 2.0)
    best = [0, n - 1]
    for _ in range(32):
        mid = 0.5 * (lo_tol + hi_tol)
        cand = _douglas_peucker_indices(values, mid, n + 1)
        if len(cand) <= max_points:
            best = cand
            hi_tol = mid
        else:
            lo_tol = mid
    return best


def _knots_to_events(
    values: list[float],
    rate_hz: int,
    rel_tol: float,
    max_events: int,
) -> tuple[float, list[tuple[float, float, float]], float]:
    """Convert dense sampled curve to non-overlapping C0 piecewise-linear events."""
    if not values:
        return 0.0, [], 0.0
    v_min = min(values)
    v_max = max(values)
    scale = max(abs(v_min), abs(v_max), 1.0)
    if v_max - v_min <= 1e-15 * scale:
        return values[0], [], 0.0
    tol = rel_tol * max(v_max - v_min, 1e-12 * scale)
    indices = _douglas_peucker_indices(values, tol, max_events + 1)
    # Measure exact worst pointwise reconstruction error.
    max_err = 0.0
    for a, b in zip(indices, indices[1:]):
        va = values[a]
        slope = (values[b] - va) / (b - a)
        for i in range(a + 1, b):
            err = abs(values[i] - (va + slope * (i - a)))
            if err > max_err:
                max_err = err
    initial = values[indices[0]]
    events: list[tuple[float, float, float]] = []
    prev_t = indices[0] / rate_hz
    prev_v = initial
    for idx in indices[1:]:
        t = idx / rate_hz
        v = values[idx]
        ramp = t - prev_t
        if ramp <= 0.0:
            continue
        while prev_t + ramp > t and ramp > 0.0:
            ramp = math.nextafter(ramp, 0.0)
        if v == prev_v:
            prev_t = t
            continue
        events.append((prev_t, ramp, v))
        prev_t = t
        prev_v = v
    return initial, events, max_err


def format_gesture_schedule(
    control_rate_hz: int,
    blow_initial_pa: float,
    blow_events: list[tuple[float, float, float]],
    lip_initial_mult: float,
    lip_events: list[tuple[float, float, float]],
) -> str:
    """Serialize validated `blow` and `lip` tracks as `frankensim-gesture-schedule-v1`."""
    _require_nonneg(blow_initial_pa, "blow_initial_pa")
    _require_pos(lip_initial_mult, "lip_initial_mult")
    if len(blow_events) > MAX_BRASS_EVENTS or len(lip_events) > MAX_BRASS_EVENTS:
        raise GestureError(f"event count exceeds MAX_BRASS_EVENTS={MAX_BRASS_EVENTS}")
    lines = [
        GESTURE_SCHEMA,
        f"control_rate_hz\t{control_rate_hz}",
        "tracks\t2",
        "track\tblow\tblowing-pressure",
        f"initial\tpressure-pa\t{_fmt_f64(blow_initial_pa)}",
        f"events\t{len(blow_events)}",
    ]
    prev_start = -1.0
    prev_end = -1.0
    for idx, (start_s, ramp_s, val_pa) in enumerate(blow_events):
        _require_nonneg(start_s, f"blow_events[{idx}].start_s")
        _require_nonneg(ramp_s, f"blow_events[{idx}].ramp_s")
        _require_nonneg(val_pa, f"blow_events[{idx}].value")
        if prev_start >= 0.0 and start_s <= prev_start:
            raise GestureError(
                f"blow_events[{idx}] start {start_s!r} must strictly exceed prior start {prev_start!r}"
            )
        if prev_end >= 0.0 and start_s < prev_end:
            raise GestureError(
                f"blow_events[{idx}] start {start_s!r} precedes prior end {prev_end!r}"
            )
        prev_start = start_s
        prev_end = start_s + ramp_s
        lines.append(
            f"event\t{_fmt_f64(start_s)}\t{_fmt_f64(ramp_s)}\tpressure-pa\t{_fmt_f64(val_pa)}"
        )
    lines.extend(
        [
            "track\tlip\tpre-stress",
            f"initial\tmultiplier\t{_fmt_f64(lip_initial_mult)}",
            f"events\t{len(lip_events)}",
        ]
    )
    prev_start = -1.0
    prev_end = -1.0
    for idx, (start_s, ramp_s, val_mult) in enumerate(lip_events):
        _require_nonneg(start_s, f"lip_events[{idx}].start_s")
        _require_nonneg(ramp_s, f"lip_events[{idx}].ramp_s")
        _require_pos(val_mult, f"lip_events[{idx}].value")
        if prev_start >= 0.0 and start_s <= prev_start:
            raise GestureError(
                f"lip_events[{idx}] start {start_s!r} must strictly exceed prior start {prev_start!r}"
            )
        if prev_end >= 0.0 and start_s < prev_end:
            raise GestureError(
                f"lip_events[{idx}] start {start_s!r} precedes prior end {prev_end!r}"
            )
        prev_start = start_s
        prev_end = start_s + ramp_s
        lines.append(
            f"event\t{_fmt_f64(start_s)}\t{_fmt_f64(ramp_s)}\tmultiplier\t{_fmt_f64(val_mult)}"
        )
    return "\n".join(lines) + "\n"


def compile_phrase(
    notes: list[PhraseNote],
    config: PhraseConfig | None = None,
    *,
    seed: int = 3,
    fixed_duration_s: float | None = None,
) -> CompiledGesture:
    """Compile ordered `PhraseNote`s into continuous physical brass gesture tracks."""
    if not notes:
        raise GestureError("phrase requires at least one note")
    cfg = config if config is not None else PhraseConfig()
    cfg.validate()
    for i, note in enumerate(notes):
        note.validate(i)
    for i in range(len(notes) - 1):
        if notes[i + 1].beat < notes[i].beat:
            raise GestureError(
                f"notes must be sorted by beat: notes[{i}].beat={notes[i].beat} > "
                f"notes[{i + 1}].beat={notes[i + 1].beat}"
            )
        if notes[i + 1].beat + 1e-12 < notes[i].beat + notes[i].length_beats:
            raise GestureError(
                f"overlapping notes at index {i} and {i + 1} "
                f"(end={notes[i].beat + notes[i].length_beats}, next={notes[i + 1].beat})"
            )

    rng = SeededRng(seed)
    beat_s = 60.0 / cfg.bpm

    def clock(beats: float) -> float:
        late = max(0.0, beats - cfg.ritard_from_beats)
        return cfg.lead_in_s + beat_s * (beats + cfg.ritard_quad * late * late)

    # 1. Flatten notes onto absolute physical seconds.
    timed: list[dict[str, Any]] = []
    for note in notes:
        jitter_s = (
            rng.between(cfg.timing_jitter_min_s, cfg.timing_jitter_max_s)
            if cfg.timing_jitter_max_s > cfg.timing_jitter_min_s
            else cfg.timing_jitter_min_s
        )
        start_s = max(0.0, clock(note.beat) + jitter_s)
        if timed:
            start_s = max(start_s, timed[-1]["start"] + 2e-4)
        dur_s = clock(note.beat + note.length_beats) - clock(note.beat)
        timed.append(
            {
                "note": note,
                "start": start_s,
                "end": start_s + dur_s,
                "tired": 0.0,
                "phrase_end": False,
            }
        )

    for i in range(len(timed) - 1):
        cur, nxt = timed[i], timed[i + 1]
        if "s" in nxt["note"].flags:
            cur["end"] = max(cur["start"] + 1e-4, nxt["start"])
        else:
            cur["end"] = max(
                cur["start"] + 1e-4,
                min(cur["end"], nxt["start"] - cfg.rearticulation_gap_s),
            )

    # 2. Segment phrases and record inter-phrase breath windows.
    breaths: list[dict[str, float]] = []
    if timed[0]["start"] > cfg.inhale_gap_s + 0.05:
        b_len = min(timed[0]["start"] - cfg.inhale_gap_s, cfg.max_inhale_s)
        b_end = timed[0]["start"] - cfg.inhale_gap_s
        b_start = max(0.0, b_end - b_len)
        breaths.append({"start_s": b_start, "end_s": b_end, "length_s": b_end - b_start})

    phrases: list[list[dict[str, Any]]] = [[timed[0]]]
    for i in range(len(timed) - 1):
        gap = timed[i + 1]["start"] - timed[i]["end"]
        if gap >= cfg.breath_gap_s:
            b_end = timed[i + 1]["start"] - cfg.inhale_gap_s
            b_len = max(0.06, min(gap - 0.04 - cfg.inhale_gap_s, cfg.max_inhale_s))
            if b_end > timed[i]["end"]:
                b_start = max(timed[i]["end"], b_end - b_len)
                breaths.append(
                    {
                        "start_s": b_start,
                        "end_s": b_end,
                        "length_s": b_end - b_start,
                    }
                )
            phrases.append([])
        phrases[-1].append(timed[i + 1])

    for phrase in phrases:
        p_begin = phrase[0]["start"]
        p_end = phrase[-1]["end"]
        span = p_end - p_begin
        for idx, item in enumerate(phrase):
            item["tired"] = (item["start"] - p_begin) / span if span > cfg.fatigue_min_phrase_s else 0.0
            item["phrase_end"] = idx == len(phrase) - 1

    duration_s = (
        _require_pos(fixed_duration_s, "fixed_duration_s")
        if fixed_duration_s is not None
        else timed[-1]["end"] + cfg.tail_s
    )
    rate = cfg.control_rate_hz
    total = max(2, int(round(duration_s * rate)) + 1)

    def frame(sec: float) -> int:
        return min(max(int(math.floor(sec * rate)), 0), total)

    base_lip = timed[0]["note"].pre_stress
    p_target = [0.0] * total
    lip_target = [base_lip] * total
    lip_rel_bend = [0.0] * total
    vib_depth = [0.0] * total
    slur_env = [0.0] * total
    plunger_target = [1.0] * total
    valve_transitions: list[dict[str, Any]] = []

    pitch_lead = 5.0 * cfg.slur_time_s
    slur_scale = cfg.slur_width_s / 0.016

    for i, item in enumerate(timed):
        note: PhraseNote = item["note"]
        flags = note.flags
        slurred = "s" in flags and i > 0
        a = frame(item["start"])
        b = frame(item["end"])
        dur = max(item["end"] - item["start"], 1.0 / rate)
        lip_start = a if slurred else frame(item["start"] - pitch_lead)
        for j in range(lip_start, total):
            lip_target[j] = note.pre_stress

        sustain_pa = note.sustain_pa * (cfg.breathy_pressure_scale if "h" in flags else 1.0)
        lip_breathy = cfg.breathy_pre_stress_scale - 1.0 if "h" in flags else 0.0
        fatigue_p = 1.0 - cfg.fatigue_pressure_drop * item["tired"]
        fatigue_lip = -cfg.fatigue_pre_stress_drop * item["tired"]

        for j in range(a, b):
            t_local = j / rate - item["start"]
            prog = _clamp01(t_local / dur)
            shape = 1.0
            if "c" in flags:
                shape = 0.45 + 0.55 * (prog ** 1.3)
            elif dur > cfg.arch_swell_min_s and cfg.arch_swell_floor < 1.0:
                shape = cfg.arch_swell_floor + (1.0 - cfg.arch_swell_floor) * math.sin(
                    math.pi * (prog ** 1.5)
                )
            if "d" in flags:
                shape *= 1.0 - 0.65 * (prog ** 1.5)
            if item["phrase_end"] and cfg.phrase_end_taper_s > 0.0:
                rem = dur - t_local
                if rem < cfg.phrase_end_taper_s:
                    shape *= _clamp01(rem / cfg.phrase_end_taper_s) ** 0.7
            # Continuous intra-note fatigue increment across long single notes too.
            intra_tired = (
                t_local / dur if len(timed) == 1 and dur > cfg.fatigue_min_phrase_s else 0.0
            )
            p_target[j] = sustain_pa * shape * fatigue_p * (1.0 - cfg.fatigue_pressure_drop * intra_tired)
            bend = fatigue_lip - cfg.fatigue_pre_stress_drop * intra_tired + lip_breathy
            if "g" in flags and t_local < cfg.scoop_duration_s:
                bend -= cfg.scoop_pre_stress_depth * (_clamp01(1.0 - t_local / cfg.scoop_duration_s) ** 1.5)
            if "b" in flags:
                u = _clamp01((prog - 0.06) / 0.40)
                if 0.0 < u < 1.0:
                    bend -= cfg.bend_pre_stress_depth * (math.sin(math.pi * u) ** 2)
            lip_rel_bend[j] = bend

            if dur > cfg.vibrato_min_note_s and cfg.vibrato_pre_stress_depth > 0.0:
                depth = 1.0 if "v" in flags else cfg.vibrato_subtle_scale
                bloom_s = max(0.25, cfg.vibrato_bloom_frac * dur)
                env_in = _clamp01((t_local - cfg.vibrato_delay_s) / bloom_s)
                env_out = _clamp01((dur - t_local) / 0.08)
                vib_depth[j] = depth * env_in * env_out

            if note.plunger_open is not None:
                plunger_target[j] = note.plunger_open
            else:
                plunger_target[j] = (
                    _clamp01(t_local / min(0.45 * dur, 0.70)) ** 2 if dur > 0.8 else 0.15
                )

        if i > 0 and note.head_key != timed[i - 1]["note"].head_key:
            ratio = note.pre_stress / timed[i - 1]["note"].pre_stress
            valve_transitions.append(
                {
                    "time_s": round(item["start"], 6),
                    "from_head": timed[i - 1]["note"].head_key,
                    "to_head": note.head_key,
                    "slurred": slurred,
                    "small_embouchure_step": abs(math.log2(ratio)) <= 4.0 / 12.0,
                }
            )

        if slurred:
            s_lo = frame(item["start"] - 0.03 * slur_scale)
            s_hi = frame(item["start"] + 0.05 * slur_scale)
            for j in range(s_lo, s_hi):
                dt = j / rate - item["start"]
                val = math.exp(-((dt / cfg.slur_width_s) ** 2))
                if val > slur_env[j]:
                    slur_env[j] = val
            # Legato cubic-Hermite blend from prior note's ending pressure.
            blend_n = min(int(round(cfg.legato_blend_s * rate)), max(0, (b - a) // 2))
            if blend_n > 0 and a > 0:
                prev_p = p_target[a - 1]
                for k in range(blend_n):
                    x = k / (blend_n - 1) if blend_n > 1 else 1.0
                    w = x * x * (3.0 - 2.0 * x)
                    p_target[a + k] = prev_p * (1.0 - w) + p_target[a + k] * w
        else:
            # Tongued attack: explicit attack_pa excess (or default +25% when flagged 't').
            atk_pa = note.attack_pa
            if atk_pa is None and "t" in flags:
                atk_pa = sustain_pa * 1.25
            excess = max(0.0, (atk_pa - sustain_pa) if atk_pa is not None else 0.0)
            hold_s = 1.8 * cfg.level_smoothing_s
            t_hi = min(b, frame(item["start"] + hold_s + max(6.0 * cfg.tongue_tau_s, 0.25)))
            for j in range(a, t_hi):
                tail = j / rate - item["start"]
                if tail >= 0.0:
                    if excess > 0.0:
                        if tail <= hold_s:
                            p_target[j] += excess
                        else:
                            p_target[j] += excess * math.exp(-(tail - hold_s) / cfg.tongue_tau_s)
                    if cfg.tongue_pre_stress_droop > 0.0:
                        lip_rel_bend[j] -= cfg.tongue_pre_stress_droop * math.exp(
                            -tail / cfg.tongue_pre_stress_tau_s
                        )

    # 3. Apply causal smoothing and deterministic physiological micro-variation.
    p_smooth = _two_pole_smooth(p_target, cfg.level_smoothing_s, float(rate), 0.0)
    lip_smooth = _two_pole_smooth(lip_target, cfg.slur_time_s, float(rate), base_lip)
    vib_smooth = _two_pole_smooth(vib_depth, 0.02, float(rate), 0.0)
    plunger_smooth = _two_pole_smooth(plunger_target, 0.03, float(rate), plunger_target[0])

    breath_noise = _band_limited_noise(total, float(rate), 5.0, rng)
    rate_wander = _band_limited_noise(total, float(rate), 0.7, rng)
    fast_lip_noise = _band_limited_noise(total, float(rate), 9.0, rng)
    slow_lip_noise = _band_limited_noise(total, float(rate), 2.0, rng)

    blow_curve = [0.0] * total
    lip_curve = [base_lip] * total
    vib_phase = 0.0
    for i in range(total):
        inst_rate = max(0.5, cfg.vibrato_rate_hz + cfg.vibrato_rate_wander_hz * rate_wander[i])
        vib_phase += inst_rate / rate
        sin_vib = math.sin(2.0 * math.pi * vib_phase)
        v_env = vib_smooth[i]

        p_base = p_smooth[i] * (1.0 - cfg.slur_dip * slur_env[i])
        p_mod = 1.0 + cfg.jitter_pressure * breath_noise[i] + cfg.vibrato_pressure_depth * v_env * sin_vib
        blow_curve[i] = max(0.0, p_base * p_mod) if p_base > 0.0 else 0.0

        lip_jitter = (
            cfg.jitter_pre_stress_fast * fast_lip_noise[i]
            + cfg.jitter_pre_stress_slow * slow_lip_noise[i]
        )
        lip_mod = 1.0 + lip_rel_bend[i] + cfg.vibrato_pre_stress_depth * v_env * sin_vib + lip_jitter
        lip_curve[i] = max(cfg.min_pre_stress, lip_smooth[i] * lip_mod)

    # 4. Piecewise-linear decimation strictly below `max_events_per_track`.
    blow_init, blow_events, blow_err = _knots_to_events(
        blow_curve, rate, cfg.decimate_rel_tol, cfg.max_events_per_track
    )
    lip_init, lip_events, lip_err = _knots_to_events(
        lip_curve, rate, cfg.decimate_rel_tol, cfg.max_events_per_track
    )
    _, plunger_ev, _ = _knots_to_events(plunger_smooth, rate, 5e-3, 512)
    plunger_knots = [[0.0, round(plunger_smooth[0], 5)]] + [
        [round(s + r, 5), round(v, 5)] for (s, r, v) in plunger_ev
    ]

    schedule_text = format_gesture_schedule(rate, blow_init, blow_events, lip_init, lip_events)
    sidecar = {
        "schema": "frankensim.brass-phrase-sidecar.v1",
        "provenance": PROVENANCE_NOTE,
        "seed": seed,
        "control_rate_hz": rate,
        "duration_s": round(duration_s, 6),
        "note_count": len(timed),
        "phrase_count": len(phrases),
        "breaths": breaths,
        "valve_transitions": valve_transitions,
        "plunger_open_knots": plunger_knots,
        "stats": {
            "blow_event_count": len(blow_events),
            "lip_event_count": len(lip_events),
            "peak_blowing_pressure_pa": max(blow_curve),
            "min_pre_stress": min(lip_curve),
            "max_pre_stress": max(lip_curve),
            "blow_max_decimation_err_pa": blow_err,
            "lip_max_decimation_err_mult": lip_err,
        },
    }
    return CompiledGesture(
        control_rate_hz=rate,
        duration_s=duration_s,
        blow_initial_pa=blow_init,
        blow_events=blow_events,
        lip_initial_mult=lip_init,
        lip_events=lip_events,
        schedule_text=schedule_text,
        sidecar=sidecar,
    )


def compile_single_note_profile(
    *,
    profile: str,
    head_key: str,
    pre_stress: float,
    attack_pa: float,
    sustain_pa: float,
    attack_rise_s: float,
    duration_s: float,
    control_rate_hz: int,
    seed: int = 3,
    max_events_per_track: int = 1024,
) -> CompiledGesture:
    """Build an expressive physical single-note `GestureSchedule` for a named profile."""
    if profile not in EXPRESSIVE_PROFILES:
        raise GestureError(
            f"unknown expressive profile {profile!r}; choose from {', '.join(EXPRESSIVE_PROFILES)}"
        )
    if profile == "steady":
        raise GestureError("steady profile is handled verbatim by lower_lip_performance")

    _require_pos(pre_stress, "pre_stress")
    _require_nonneg(attack_pa, "attack_pa")
    _require_nonneg(sustain_pa, "sustain_pa")
    _require_nonneg(attack_rise_s, "attack_rise_s")
    _require_pos(duration_s, "duration_s")

    tail_s = min(0.08, 0.1 * duration_s)
    note_s = max(0.5 * duration_s, duration_s - tail_s)
    smooth_s = max(0.008, min(attack_rise_s * 0.5, 0.055))

    if profile == "tongued":
        cfg = PhraseConfig(
            bpm=60.0,
            tail_s=tail_s,
            control_rate_hz=control_rate_hz,
            level_smoothing_s=smooth_s,
            arch_swell_floor=1.0,
            vibrato_pre_stress_depth=0.0,
            vibrato_pressure_depth=0.0,
            jitter_pressure=0.02,
            jitter_pre_stress_fast=0.0012,
            jitter_pre_stress_slow=0.0009,
            fatigue_pressure_drop=0.0,
            fatigue_pre_stress_drop=0.0,
            max_events_per_track=max_events_per_track,
        )
        flags = "t"
    elif profile == "vibrato":
        cfg = PhraseConfig(
            bpm=60.0,
            tail_s=tail_s,
            control_rate_hz=control_rate_hz,
            level_smoothing_s=smooth_s,
            arch_swell_floor=0.90,
            vibrato_pre_stress_depth=0.012,
            vibrato_pressure_depth=0.022,
            fatigue_pressure_drop=0.04,
            max_events_per_track=max_events_per_track,
        )
        flags = "tv"
    else:  # lyrical
        cfg = PhraseConfig(
            bpm=60.0,
            tail_s=tail_s,
            control_rate_hz=control_rate_hz,
            level_smoothing_s=max(smooth_s, 0.040),
            arch_swell_floor=0.72,
            tongue_pre_stress_droop=0.006,
            vibrato_pre_stress_depth=0.014,
            vibrato_pressure_depth=0.028,
            fatigue_pressure_drop=0.10,
            phrase_end_taper_s=min(0.18, 0.25 * note_s),
            max_events_per_track=max_events_per_track,
        )
        flags = "v"

    note = PhraseNote(
        beat=0.0,
        length_beats=note_s,  # bpm=60 -> 1 beat = 1 s
        head_key=head_key,
        pre_stress=pre_stress,
        sustain_pa=sustain_pa,
        attack_pa=attack_pa if profile != "lyrical" else sustain_pa * 1.08,
        flags=flags,
    )
    return compile_phrase([note], cfg, seed=seed, fixed_duration_s=duration_s)


def load_phrase_json(path: Path) -> tuple[list[PhraseNote], PhraseConfig, int]:
    """Load a declarative brass phrase JSON file strictly."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GestureError(f"failed to read phrase JSON {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise GestureError("phrase JSON root must be an object")
    schema = raw.get("schema")
    if schema != "frankensim.brass-phrase.v1":
        raise GestureError(
            f"phrase JSON schema must be 'frankensim.brass-phrase.v1', got {schema!r}"
        )
    seed = raw.get("seed", 3)
    cfg_raw = raw.get("config", {})
    if not isinstance(cfg_raw, dict):
        raise GestureError("phrase JSON 'config' must be an object")
    allowed_cfg = set(PhraseConfig.__dataclass_fields__.keys())
    unknown_cfg = sorted(set(cfg_raw.keys()) - allowed_cfg)
    if unknown_cfg:
        raise GestureError(f"unknown phrase config keys: {', '.join(unknown_cfg)}")
    cfg = PhraseConfig(**cfg_raw)

    notes_raw = raw.get("notes")
    if not isinstance(notes_raw, list) or not notes_raw:
        raise GestureError("phrase JSON 'notes' must be a non-empty list")
    notes: list[PhraseNote] = []
    allowed_note = set(PhraseNote.__dataclass_fields__.keys())
    for i, entry in enumerate(notes_raw):
        if isinstance(entry, dict):
            bad_keys = sorted(set(entry.keys()) - allowed_note)
            if bad_keys:
                raise GestureError(f"notes[{i}] has unknown keys: {', '.join(bad_keys)}")
            try:
                notes.append(PhraseNote(**entry))
            except TypeError as exc:
                raise GestureError(f"notes[{i}] missing required field: {exc}") from exc
        elif isinstance(entry, list) and len(entry) in (5, 6):
            flags = entry[5] if len(entry) == 6 else ""
            notes.append(
                PhraseNote(
                    beat=entry[0],
                    length_beats=entry[1],
                    head_key=entry[2],
                    pre_stress=entry[3],
                    sustain_pa=entry[4],
                    flags=flags,
                )
            )
        else:
            raise GestureError(f"notes[{i}] must be an object or 5/6-element array")
    return notes, cfg, seed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phrase_json", type=Path, help="Input frankensim.brass-phrase.v1 JSON")
    ap.add_argument("--out-schedule", type=Path, required=True, help="Output gesture schedule path")
    ap.add_argument("--out-sidecar", type=Path, default=None, help="Optional sidecar JSON path")
    ap.add_argument("--seed", type=int, default=None, help="Override deterministic seed")
    args = ap.parse_args(argv)
    try:
        notes, cfg, default_seed = load_phrase_json(args.phrase_json)
        compiled = compile_phrase(notes, cfg, seed=default_seed if args.seed is None else args.seed)
    except GestureError as exc:
        sys.exit(f"REFUSED: {exc}")
    args.out_schedule.parent.mkdir(parents=True, exist_ok=True)
    args.out_schedule.write_text(compiled.schedule_text, encoding="utf-8", newline="\n")
    if args.out_sidecar is not None:
        args.out_sidecar.parent.mkdir(parents=True, exist_ok=True)
        args.out_sidecar.write_text(
            json.dumps(compiled.sidecar, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(
        f"wrote {len(compiled.blow_events)} blow + {len(compiled.lip_events)} lip events "
        f"({compiled.duration_s:.3f}s) to {args.out_schedule}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
