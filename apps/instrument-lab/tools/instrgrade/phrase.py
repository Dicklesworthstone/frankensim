#!/usr/bin/env python3
"""M7.1-W4: Multi-note phrase segmentation, DTW alignment, and transition grading (Q5).

NumPy analysis reusing descriptors.py and instrgrade.py. Original Iowa AIFF
recordings use the same FFmpeg channel and resampling rules as convert_refs.py.

The acoustic verdict compares the waveforms. Only a declared continuous run can
also pass the phrase comparison. The declaration comes from the producer, and
does not independently establish solver continuity or full Q5 qualification.

All refusal conditions raise typed `GraderRefusalError` subclasses rather than silently
falling back or substituting unverified references:
  - `ReferenceBlocked`: family/phrase reference is marked `BLOCKED (...)`.
  - `ReferenceNotFrozen`: reference lacks a committed `sha256` or `segment_times_s`, or
    the reference audio bytes on disk do not match the frozen `sha256`.
  - `SegmentationMismatch`: detected note count violates the phrase specification beyond
    the declared grace-note allowance.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from descriptors import (  # noqa: E402
    GraderRefusalError,
    SR,
    erb_matrix_distance_db,
    erb_spectrogram_db,
    estimate_noise_floor_db,
)
from convert_refs import decode_aiff  # noqa: E402
from instrgrade import GRADER_VERSION, cents, decode_wav, highpass, hz_of, load as load_wav, midi_of  # noqa: E402

PHRASE_GRADER_VERSION = f"{GRADER_VERSION}+phrase-3"
PHRASE_INDEX = _HERE.parents[3] / "data/instruments/phrases/index.json"
REFERENCE_MANIFEST = PHRASE_INDEX.parents[1] / "references.json"
DEFAULT_FMIN_HZ = 35.0
DEFAULT_FMAX_HZ = 2400.0
DEFAULT_HOP_S = 0.004
DEFAULT_MIN_NOTE_DUR_S = 0.028
DEFAULT_PITCH_SPLIT_CENTS = 55.0
DEFAULT_GRACE_MAX_DUR_S = 0.12
DEFAULT_CLARITY_MIN = 0.55
DEFAULT_KEY_MAX_RATIO = 0.88


class SegmentationMismatch(GraderRefusalError):
    """Raised when detected notes cannot be aligned to the phrase spec within allowance."""


class ReferenceNotFrozen(GraderRefusalError):
    """Raised when a reference lacks frozen sha256/segment_times_s or fails hash check."""


class ReferenceBlocked(GraderRefusalError):
    """Raised when grading against a family/phrase whose reference is marked BLOCKED."""


@dataclass
class NoteEvent:
    index: int
    onset_s: float
    offset_s: float
    sustain_start_s: float
    sustain_end_s: float
    mean_f0_hz: float
    rms_db: float
    note_name: str | None = None

    @property
    def duration_s(self) -> float:
        return max(0.0, self.offset_s - self.onset_s)

    def to_dict(self) -> dict[str, Any]:
        return dict(
            index=int(self.index),
            onset_s=float(self.onset_s),
            offset_s=float(self.offset_s),
            sustain_start_s=float(self.sustain_start_s),
            sustain_end_s=float(self.sustain_end_s),
            duration_s=float(self.duration_s),
            mean_f0_hz=float(self.mean_f0_hz),
            rms_db=float(self.rms_db),
            note_name=self.note_name,
        )


@dataclass
class NoteResult:
    spec_note: str
    sim_index: int
    ref_index: int
    onset_s: float
    ref_onset_s: float
    offset_s: float
    ref_offset_s: float
    mean_f0_hz: float
    ref_mean_f0_hz: float
    pitch_err_cents: float
    rms_db: float
    ref_rms_db: float
    level_err_db: float
    attack_erb_db: float
    sustain_erb_db: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TransitionResult:
    from_note: str
    to_note: str
    articulation: str
    onset_interval_ms: float
    ref_onset_interval_ms: float
    onset_interval_err_ms: float
    # Linear-equivalent transition duration `(t_90 - t_10) / 0.8` [ms].
    transition_ms: float
    transition_10_90_ms: float
    ref_transition_ms: float
    ref_transition_10_90_ms: float
    transition_err_ms: float
    glide_cents_rms: float
    level_dip_db: float
    ref_level_dip_db: float
    level_dip_err_db: float
    next_attack_erb_db: float
    overlap_ms: float
    ref_overlap_ms: float
    overlap_err_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PhraseResult:
    phrase_id: str
    notes: list[NoteResult]
    transitions: list[TransitionResult]
    alignment: dict[str, Any]
    ruler: dict[str, Any] | None
    render_route: str
    acoustic_verdict: str
    grader_version: str = PHRASE_GRADER_VERSION

    @property
    def verdict(self) -> str:
        return self.acoustic_verdict if self.render_route == "native" else "indeterminate"

    def to_dict(self) -> dict[str, Any]:
        return dict(
            phrase_id=self.phrase_id,
            grader_version=self.grader_version,
            render_route=self.render_route,
            acoustic_verdict=self.acoustic_verdict,
            verdict=self.verdict,
            alignment=self.alignment,
            ruler=self.ruler,
            notes=[n.to_dict() for n in self.notes],
            transitions=[t.to_dict() for t in self.transitions],
        )


def _next_pow2(n: int) -> int:
    return 1 << max(1, (n - 1).bit_length())


def _median_filter_3_nan(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    n = len(arr)
    for i in range(1, n - 1):
        vals = arr[i - 1 : i + 2]
        finite = vals[np.isfinite(vals)]
        if len(finite) == 3:
            out[i] = float(np.median(finite))
    return out


def _short_time_rms_db(x: np.ndarray, sr: int, win_s: float, hop_s: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    win = max(4, int(round(win_s * sr)))
    hop = max(1, int(round(hop_s * sr)))
    if len(x) < win:
        rms = math.sqrt(float(np.mean(x * x))) if len(x) else 0.0
        return np.array([0.5 * len(x) / sr], dtype=np.float64), np.array([20.0 * math.log10(max(rms, 1e-15))], dtype=np.float64)
    csum = np.empty(len(x) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(x * x, out=csum[1:])
    starts = np.arange(0, len(x) - win + 1, hop, dtype=np.int64)
    mean_sq = (csum[starts + win] - csum[starts]) / float(win)
    t_s = (starts + 0.5 * win) / float(sr)
    rms_db = 10.0 * np.log10(np.maximum(mean_sq, 1e-30))
    return t_s, rms_db


def _narrowband_energy_db(
    x: np.ndarray,
    sr: int,
    freq_hz: float,
    t_start: float,
    t_end: float,
    *,
    win_s: float = 0.016,
    hop_s: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """Track instantaneous energy at fundamental + 2nd harmonic via windowed complex DFT."""
    win_n = max(16, int(round(win_s * sr)))
    hop_n = max(1, int(round(hop_s * sr)))
    a = max(0, int(round(t_start * sr)) - win_n // 2)
    b = min(len(x), int(round(t_end * sr)) + win_n // 2)
    if b - a < win_n:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    starts = np.arange(a, b - win_n + 1, hop_n, dtype=np.int64)
    idx = starts[:, None] + np.arange(win_n, dtype=np.int64)[None, :]
    frames = x[idx]
    hann = np.hanning(win_n)
    hann_sum = float(np.sum(hann)) + 1e-30
    wframes = frames * (hann[None, :] / hann_sum)
    t_local = np.arange(win_n, dtype=np.float64) / float(sr)
    e = np.zeros(len(starts), dtype=np.float64)
    for k in (1, 2):
        fk = k * freq_hz
        if fk >= 0.45 * sr:
            continue
        basis = np.exp(-2j * math.pi * fk * t_local)
        proj = wframes @ basis
        e += (proj.real * proj.real + proj.imag * proj.imag)
    t_s = (starts + 0.5 * win_n) / float(sr)
    return t_s, 10.0 * np.log10(np.maximum(e, 1e-30))


def track_f0_phrase(
    x: np.ndarray,
    sr: int = SR,
    *,
    fmin_hz: float = DEFAULT_FMIN_HZ,
    fmax_hz: float = DEFAULT_FMAX_HZ,
    hop_s: float = DEFAULT_HOP_S,
    win_s: float = 0.036,
    clarity_min: float = DEFAULT_CLARITY_MIN,
    key_max_ratio: float = DEFAULT_KEY_MAX_RATIO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized McLeod NSDF pitch tracker returning `(t_s, f0_hz, clarity, rms_db)`."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty
    if not np.all(np.isfinite(x)):
        raise GraderRefusalError("IRPPHRASE_NONFINITE_AUDIO: audio contains NaN or Inf")
    if fmin_hz <= 0.0 or fmax_hz <= fmin_hz or fmax_hz >= 0.49 * sr:
        raise GraderRefusalError(f"IRPPHRASE_INVALID_PITCH_BAND: [{fmin_hz}, {fmax_hz}] Hz at sr={sr}")

    min_win_s = max(win_s, 2.2 / fmin_hz)
    win_n = min(len(x), max(32, int(round(min_win_s * sr))))
    hop_n = max(1, int(round(hop_s * sr)))
    if len(x) < win_n:
        starts = np.array([0], dtype=np.int64)
        frames = np.pad(x, (0, win_n - len(x)))[None, :]
    else:
        starts = np.arange(0, len(x) - win_n + 1, hop_n, dtype=np.int64)
        idx = starts[:, None] + np.arange(win_n, dtype=np.int64)[None, :]
        frames = x[idx]

    rms_sq = np.mean(frames * frames, axis=1)
    rms_db = 10.0 * np.log10(np.maximum(rms_sq, 1e-30))
    t_s = (starts + 0.5 * win_n) / float(sr)

    lag_min = max(2, int(math.floor(sr / fmax_hz)))
    lag_max = min(win_n - 3, int(math.ceil(sr / fmin_hz)))
    n_frames = len(starts)
    f0_hz = np.full(n_frames, np.nan, dtype=np.float64)
    clarity = np.zeros(n_frames, dtype=np.float64)
    if lag_max <= lag_min:
        return t_s, f0_hz, clarity, rms_db

    # Zero-mean frames and batch-compute unbiased NSDF in one FFT call.
    centered = frames - np.mean(frames, axis=1, keepdims=True)
    nfft = _next_pow2(2 * win_n)
    spec = np.fft.rfft(centered, n=nfft, axis=1)
    acf = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)[:, : lag_max + 2]

    sq = centered * centered
    csum = np.cumsum(sq, axis=1)
    total = csum[:, -1:]
    lags = np.arange(1, lag_max + 2, dtype=np.int64)
    denom = csum[:, win_n - 1 - lags] + (total - csum[:, lags - 1])
    nsdf_all = np.zeros_like(acf)
    nsdf_all[:, 0] = 1.0
    nsdf_all[:, 1:] = 2.0 * acf[:, 1:] / np.maximum(denom, 1e-30)

    peak_db = float(np.max(rms_db))
    gate_db = max(peak_db - 48.0, -96.0)

    for i in range(n_frames):
        if rms_db[i] < gate_db:
            continue
        ns = nsdf_all[i]
        # Skip the lag-0 main lobe by finding the first non-positive crossing.
        neg = np.where(ns[1 : lag_max + 1] <= 0.0)[0]
        if len(neg) == 0:
            continue
        start_lag = max(lag_min, int(neg[0]) + 1)
        if start_lag >= lag_max:
            continue
        seg = ns[start_lag - 1 : lag_max + 2]
        is_pk = (seg[1:-1] >= seg[:-2]) & (seg[1:-1] > seg[2:]) & (seg[1:-1] > 0.0)
        pk_rel = np.where(is_pk)[0]
        if len(pk_rel) == 0:
            continue
        pks = pk_rel + start_lag
        vals = ns[pks]
        vmax = float(np.max(vals))
        clarity[i] = vmax
        if vmax < clarity_min:
            continue
        first_good = int(pks[int(np.where(vals >= key_max_ratio * vmax)[0][0])])
        # A strong second harmonic can pass the relative peak test even
        # when successive half-periods differ. 1 - NSDF is the normalized
        # squared mismatch. Require a twofold reduction at the full period
        # before overriding the earlier peak, allowing for lag rounding.
        octave = pks[np.abs(pks - 2 * first_good) <= 2]
        if len(octave):
            # A pitch with period N + 1/2 has an exact integer peak at
            # 2N + 1. Include the local half-sample uncertainty
            # (curvature times 0.5² / 2) in the error budget before
            # testing for a twofold improvement.
            left, peak, right = ns[first_good - 1:first_good + 2]
            rounding = (2 * peak - left - right) / 8
            if 2 * (1 - ns[octave[0]] + rounding) < 1 - peak:
                first_good = int(octave[0])
        y0 = float(ns[first_good - 1])
        y1 = float(ns[first_good])
        y2 = float(ns[first_good + 1])
        d = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / d if abs(d) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))
        lag = float(first_good) + delta
        if lag > 0.0:
            f = float(sr) / lag
            if fmin_hz <= f <= fmax_hz:
                f0_hz[i] = f

    return t_s, f0_hz, clarity, rms_db


def _interp_crossing(t: np.ndarray, y: np.ndarray, idx_lo: int, idx_hi: int, target: float) -> float:
    y0, y1 = float(y[idx_lo]), float(y[idx_hi])
    t0, t1 = float(t[idx_lo]), float(t[idx_hi])
    if abs(y1 - y0) <= 1e-12:
        return 0.5 * (t0 + t1)
    frac = max(0.0, min(1.0, (target - y0) / (y1 - y0)))
    return t0 + frac * (t1 - t0)


def _refine_detached_edges(
    x: np.ndarray,
    sr: int,
    approx_start: float,
    approx_end: float,
    sustain_db: float,
    f0_hz: float,
    *,
    drop_db: float = 12.0,
) -> tuple[float, float]:
    pad = 0.030
    a = max(0, int(round((approx_start - pad) * sr)))
    b = min(len(x), int(round((approx_end + pad) * sr)))
    seg = x[a:b]
    if len(seg) < 16:
        return approx_start, approx_end
    # A sub-cycle RMS dip in a low, harmonic tone can look like a release
    # on every period. Cover at least one measured cycle before thresholding.
    tf, rf = _short_time_rms_db(seg, sr, win_s=max(0.006, 1.0 / f0_hz), hop_s=0.001)
    tf = tf + a / float(sr)
    thr = sustain_db - drop_db
    # Seed inside [approx_start, approx_end] and walk outward so a short silent gap
    # never lets the search jump into an adjacent note.
    inner = np.where((tf >= approx_start) & (tf <= approx_end))[0]
    if len(inner) == 0:
        return approx_start, approx_end
    seed = int(inner[len(inner) // 2])
    if float(rf[seed]) < thr:
        above_inner = inner[rf[inner] >= thr]
        if len(above_inner) == 0:
            return approx_start, approx_end
        seed = int(above_inner[len(above_inner) // 2])

    i0 = seed
    while i0 > 0 and float(rf[i0 - 1]) >= thr:
        i0 -= 1
    i1 = seed
    while i1 + 1 < len(tf) and float(rf[i1 + 1]) >= thr:
        i1 += 1
    t_on = _interp_crossing(tf, rf, i0 - 1, i0, thr) if i0 > 0 else float(tf[i0])
    t_off = _interp_crossing(tf, rf, i1, i1 + 1, thr) if i1 + 1 < len(tf) else float(tf[i1])
    return t_on, max(t_on, t_off)


def _split_envelope_valleys(rms_db: np.ndarray, i_start: int, i_end: int, hop_s: float) -> list[tuple[int, int]]:
    """Split a contiguous active region at deep interior level valleys (>= 10 dB dip)."""
    min_frames = max(3, int(round(0.025 / hop_s)))
    if i_end - i_start < 2 * min_frames:
        return [(i_start, i_end)]
    sub = rms_db[i_start:i_end]
    # Find deepest valley separated from both ends by min_frames.
    win = max(2, int(round(0.025 / hop_s)))
    splits: list[int] = []
    for k in range(min_frames, len(sub) - min_frames):
        v = float(sub[k])
        if v <= float(np.min(sub[max(0, k - win) : min(len(sub), k + win + 1)])):
            left_pk = float(np.max(sub[max(0, k - 4 * win) : k]))
            right_pk = float(np.max(sub[k + 1 : min(len(sub), k + 4 * win + 1)]))
            if min(left_pk, right_pk) - v >= 10.0:
                if not splits or k - splits[-1] >= min_frames:
                    splits.append(k)
                elif v < float(sub[splits[-1]]):
                    splits[-1] = k
    if not splits:
        return [(i_start, i_end)]
    bounds = [i_start] + [i_start + s for s in splits] + [i_end]
    return [(bounds[j], bounds[j + 1]) for j in range(len(bounds) - 1) if bounds[j + 1] - bounds[j] >= min_frames]


def _extract_pitch_plateaus(
    t_s: np.ndarray,
    f0_hz: np.ndarray,
    rms_db: np.ndarray,
    i_start: int,
    i_end: int,
    hop_s: float,
    *,
    min_note_dur_s: float,
    pitch_split_cents: float,
) -> list[tuple[int, int, float]]:
    """Return list of `(start_frame, end_frame, median_cents_from_a4)` plateaus inside a region."""
    sub_f0 = f0_hz[i_start:i_end]
    n = len(sub_f0)
    with np.errstate(divide="ignore", invalid="ignore"):
        c_raw = np.where(np.isfinite(sub_f0) & (sub_f0 > 0.0), 1200.0 * np.log2(sub_f0 / 440.0), np.nan)
    c = _median_filter_3_nan(c_raw)

    # Identify pitch-stable frames (excludes fast glides and unvoiced bursts).
    slope_half = max(1, int(round(0.008 / hop_s)))
    stable = np.zeros(n, dtype=bool)
    for i in range(n):
        if not math.isfinite(float(c[i])):
            continue
        lo = max(0, i - slope_half)
        hi = min(n - 1, i + slope_half)
        if math.isfinite(float(c[lo])) and math.isfinite(float(c[hi])) and hi > lo:
            rate_c_per_s = abs(float(c[hi] - c[lo])) / ((hi - lo) * hop_s)
            stable[i] = rate_c_per_s <= 600.0
        else:
            stable[i] = True

    min_run = max(3, int(round(min_note_dur_s / hop_s)))
    cluster_tol = max(30.0, 0.75 * pitch_split_cents)

    raw_runs: list[tuple[int, int, float]] = []
    cur_start: int | None = None
    cur_vals: list[float] = []
    cur_last = -1

    def flush_run() -> None:
        nonlocal cur_start, cur_vals, cur_last
        if cur_start is not None and (cur_last - cur_start + 1) >= min_run and len(cur_vals) >= max(2, min_run // 2):
            raw_runs.append((i_start + cur_start, i_start + cur_last + 1, float(np.median(cur_vals))))
        cur_start = None
        cur_vals = []
        cur_last = -1

    max_gap_frames = max(2, int(round(0.016 / hop_s)))
    for i in range(n):
        if not stable[i]:
            if cur_start is not None and (i - cur_last) > max_gap_frames:
                flush_run()
            continue
        val = float(c[i])
        if cur_start is None:
            cur_start = i
            cur_vals = [val]
            cur_last = i
        else:
            med = float(np.median(cur_vals))
            if abs(val - med) <= cluster_tol:
                cur_vals.append(val)
                cur_last = i
            else:
                flush_run()
                cur_start = i
                cur_vals = [val]
                cur_last = i
    flush_run()

    if not raw_runs:
        finite = c[np.isfinite(c)]
        if len(finite) == 0:
            return []
        return [(i_start, i_end, float(np.median(finite)))]

    # Merge adjacent plateaus whose pitch difference is below pitch_split_cents
    # (for example across a brief vibrato peak or attack glitch).
    merged: list[tuple[int, int, float]] = [raw_runs[0]]
    for st, en, med in raw_runs[1:]:
        p_st, p_en, p_med = merged[-1]
        if abs(med - p_med) < pitch_split_cents:
            seg_c = c[p_st - i_start : en - i_start]
            fin = seg_c[np.isfinite(seg_c)]
            merged[-1] = (p_st, en, float(np.median(fin)) if len(fin) else 0.5 * (p_med + med))
        else:
            merged.append((st, en, med))
    return merged


def _sustain_rms_db(x: np.ndarray, sr: int, t0: float, t1: float) -> float:
    dur = max(0.0, t1 - t0)
    lo = t0 + 0.25 * dur
    hi = t1 - 0.25 * dur
    if hi <= lo + 0.008:
        lo, hi = t0, t1
    a = max(0, int(round(lo * sr)))
    b = min(len(x), int(round(hi * sr)))
    if b <= a:
        return -120.0
    seg = x[a:b]
    return float(10.0 * math.log10(max(float(np.mean(seg * seg)), 1e-30)))


def segment_phrase_notes(
    x: np.ndarray,
    sr: int = SR,
    *,
    fmin_hz: float = DEFAULT_FMIN_HZ,
    fmax_hz: float = DEFAULT_FMAX_HZ,
    noise_floor_db: float | None = None,
    min_note_dur_s: float = DEFAULT_MIN_NOTE_DUR_S,
    pitch_split_cents: float = DEFAULT_PITCH_SPLIT_CENTS,
) -> list[NoteEvent]:
    """Segment a monophonic instrument phrase into `NoteEvent`s (handles detached and legato)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) < int(0.03 * sr):
        return []
    # Sub-pitch room rumble can open the level gate repeatedly while
    # the same note decays. Filter only the segmentation copy. highpass
    # uses the grader's fixed SR, so preserve the normalized band edges.
    original = x
    if 0 < fmin_hz < fmax_hz < 0.49 * sr:
        corner = fmin_hz * SR / sr
        x = highpass(x, f0=corner / 2, f1=corner)
    hop_s = DEFAULT_HOP_S
    t_s, f0_hz, _clarity, rms_db = track_f0_phrase(
        x, sr=sr, fmin_hz=fmin_hz, fmax_hz=fmax_hz, hop_s=hop_s, win_s=0.032
    )
    if len(rms_db) == 0:
        return []
    peak_db = float(np.max(rms_db))
    if peak_db <= -85.0:
        return []

    nf_db = float(noise_floor_db) if noise_floor_db is not None else estimate_noise_floor_db(x, sr=sr)
    # On a continuous flat-amplitude legato phrase with zero silence, percentile(5) sits at the
    # sustain level; only anchor to noise floor when it sits clearly below the phrase peak.
    if nf_db < peak_db - 20.0:
        active_thr = max(nf_db + 10.0, peak_db - 36.0)
    else:
        active_thr = peak_db - 22.0

    active = rms_db >= active_thr
    # Bridge single-frame dips (< 8 ms).
    bridge = max(1, int(round(0.008 / hop_s)))
    idx_on = np.where(active)[0]
    if len(idx_on) == 0:
        return []
    regions: list[tuple[int, int]] = []
    r_st = int(idx_on[0])
    r_prev = r_st
    for k in idx_on[1:]:
        ki = int(k)
        if ki - r_prev - 1 > bridge:
            regions.append((r_st, r_prev + 1))
            r_st = ki
        r_prev = ki
    regions.append((r_st, r_prev + 1))

    min_frames = max(3, int(round(min_note_dur_s / hop_s)))
    # Split regions at deep envelope valleys, then extract pitch plateaus inside each sub-region.
    sub_regions: list[tuple[int, int]] = []
    for a, b in regions:
        if b - a < min_frames:
            continue
        sub_regions.extend(_split_envelope_valleys(rms_db, a, b, hop_s))

    events: list[NoteEvent] = []
    for sub_a, sub_b in sub_regions:
        plateaus = _extract_pitch_plateaus(
            t_s,
            f0_hz,
            rms_db,
            sub_a,
            sub_b,
            hop_s,
            min_note_dur_s=min_note_dur_s,
            pitch_split_cents=pitch_split_cents,
        )
        if not plateaus:
            continue
        k_count = len(plateaus)
        local_events: list[NoteEvent] = []
        for idx_p, (p_st, p_en, med_c) in enumerate(plateaus):
            f_med = 440.0 * (2.0 ** (med_c / 1200.0))
            sus_st = float(t_s[p_st])
            sus_en = float(t_s[min(len(t_s) - 1, p_en - 1)])
            s_db = _sustain_rms_db(x, sr, sus_st, sus_en)
            t_on, t_off = sus_st, sus_en
            if idx_p == 0:
                t_on, _ = _refine_detached_edges(x, sr, float(t_s[sub_a]), sus_en, s_db, f_med)
            if idx_p == k_count - 1:
                _, t_off = _refine_detached_edges(x, sr, sus_st, float(t_s[min(len(t_s) - 1, sub_b - 1)]), s_db, f_med)
            local_events.append(
                NoteEvent(
                    index=0,
                    onset_s=t_on,
                    offset_s=max(t_on, t_off),
                    sustain_start_s=sus_st,
                    sustain_end_s=max(sus_st, sus_en),
                    mean_f0_hz=f_med,
                    rms_db=_sustain_rms_db(original, sr, sus_st, sus_en),
                )
            )
        # Refine interior legato boundaries between adjacent plateaus using fine pitch midpoint
        # and narrowband harmonic overlap so legato crossfades report positive overlap_ms.
        for j in range(k_count - 1):
            ea = local_events[j]
            eb = local_events[j + 1]
            t_mid = _measure_legato_midpoint_s(x, sr, ea, eb)
            t_a_off, t_b_on = _measure_harmonic_overlap_edges(x, sr, ea, eb, t_mid)
            ea.offset_s = max(ea.sustain_end_s, t_a_off)
            eb.onset_s = t_mid
            # If narrowband shows distinct earlier entry of tone B (crossfade), keep onset at
            # tone-B entry only if it agrees closely with t_mid; otherwise record overlap via offset.
            if t_a_off > t_b_on:
                eb.onset_s = t_mid
                ea.offset_s = t_mid + (t_a_off - t_b_on)
            elif eb.onset_s > eb.sustain_start_s:
                eb.onset_s = eb.sustain_start_s
        events.extend(local_events)

    for idx_e, ev in enumerate(events):
        ev.index = idx_e
    return events


def _measure_legato_midpoint_s(x: np.ndarray, sr: int, ea: NoteEvent, eb: NoteEvent) -> float:
    lo = max(0.0, ea.sustain_end_s - 0.030)
    hi = min(len(x) / float(sr), eb.sustain_start_s + 0.030)
    if hi <= lo + 0.008:
        return 0.5 * (ea.sustain_end_s + eb.sustain_start_s)
    f_lo = max(DEFAULT_FMIN_HZ, 0.7 * min(ea.mean_f0_hz, eb.mean_f0_hz))
    f_hi = min(0.45 * sr, 1.45 * max(ea.mean_f0_hz, eb.mean_f0_hz))
    win_s = max(0.014, min(0.032, 2.5 / f_lo))
    a_idx = max(0, int(round((lo - win_s) * sr)))
    b_idx = min(len(x), int(round((hi + win_s) * sr)))
    tf, f0, _cl, _db = track_f0_phrase(
        x[a_idx:b_idx], sr=sr, fmin_hz=f_lo, fmax_hz=f_hi, hop_s=0.002, win_s=win_s, clarity_min=0.40
    )
    tf = tf + a_idx / float(sr)
    mask = (tf >= lo) & (tf <= hi) & np.isfinite(f0) & (f0 > 0.0)
    if int(np.sum(mask)) < 2:
        return 0.5 * (ea.sustain_end_s + eb.sustain_start_s)
    tm = tf[mask]
    cm = 1200.0 * np.log2(f0[mask] / ea.mean_f0_hz)
    delta = cents(eb.mean_f0_hz, ea.mean_f0_hz)
    if abs(delta) < 10.0:
        return 0.5 * (ea.sustain_end_s + eb.sustain_start_s)
    u = cm / delta
    cross = np.where(u >= 0.5)[0]
    if len(cross) == 0:
        return 0.5 * (ea.sustain_end_s + eb.sustain_start_s)
    k = int(cross[0])
    return _interp_crossing(tm, u, k - 1, k, 0.5) if k > 0 else float(tm[k])


def _measure_harmonic_overlap_edges(
    x: np.ndarray, sr: int, ea: NoteEvent, eb: NoteEvent, t_mid: float
) -> tuple[float, float]:
    """Return `(t_a_off, t_b_on)` from narrowband energy at `f_a` and `f_b` around a legato boundary."""
    lo = max(0.0, ea.sustain_start_s)
    hi = min(len(x) / float(sr), eb.sustain_end_s)
    if hi <= lo + 0.032:
        return t_mid + 0.005, t_mid
    ta, ea_db = _narrowband_energy_db(x, sr, ea.mean_f0_hz, lo, hi, win_s=0.016, hop_s=0.002)
    tb, eb_db = _narrowband_energy_db(x, sr, eb.mean_f0_hz, lo, hi, win_s=0.016, hop_s=0.002)
    if len(ta) < 3 or len(tb) < 3:
        return t_mid + 0.005, t_mid
    ref_a_mask = (ta >= ea.sustain_start_s) & (ta <= ea.sustain_end_s)
    ref_b_mask = (tb >= eb.sustain_start_s) & (tb <= eb.sustain_end_s)
    if not np.any(ref_a_mask) or not np.any(ref_b_mask):
        return t_mid + 0.005, t_mid
    ref_a = float(np.median(ea_db[ref_a_mask]))
    ref_b = float(np.median(eb_db[ref_b_mask]))
    win_mask = (ta >= ea.sustain_end_s - 0.040) & (ta <= eb.sustain_start_s + 0.040)
    if not np.any(win_mask):
        return t_mid + 0.005, t_mid
    w_idx = np.where(win_mask)[0]
    thr_a = ref_a - 12.0
    thr_b = ref_b - 12.0
    above_a = w_idx[ea_db[w_idx] >= thr_a]
    above_b = w_idx[eb_db[w_idx] >= thr_b]
    if len(above_a) == 0 or len(above_b) == 0:
        return t_mid + 0.005, t_mid
    ia = int(above_a[-1])
    ib = int(above_b[0])
    t_a_off = _interp_crossing(ta, ea_db, ia, ia + 1, thr_a) if ia + 1 < len(ta) else float(ta[ia])
    t_b_on = _interp_crossing(tb, eb_db, ib - 1, ib, thr_b) if ib > 0 else float(tb[ib])
    return t_a_off, t_b_on


def _spec_target_f0s(phrase_spec: Mapping[str, Any]) -> tuple[list[str], list[float]]:
    raw_notes = phrase_spec.get("notes")
    if not isinstance(raw_notes, Sequence) or isinstance(raw_notes, (str, bytes)) or len(raw_notes) == 0:
        raise SegmentationMismatch("IRPPHRASE_EMPTY_SPEC: phrase_spec.notes must be a non-empty list")
    names: list[str] = []
    f0s: list[float] = []
    for item in raw_notes:
        if isinstance(item, str):
            names.append(item)
            f0s.append(hz_of(midi_of(item)))
        elif isinstance(item, Mapping):
            name = str(item.get("note", ""))
            if "f0_hz" in item and item["f0_hz"] is not None:
                f = float(item["f0_hz"])
                if not math.isfinite(f) or f <= 0.0:
                    raise SegmentationMismatch(f"IRPPHRASE_INVALID_SPEC_F0: {item!r}")
                names.append(name or f"{f:.1f}Hz")
                f0s.append(f)
            else:
                names.append(name)
                f0s.append(hz_of(midi_of(name)))
        else:
            raise SegmentationMismatch(f"IRPPHRASE_INVALID_SPEC_NOTE: {item!r}")
    return names, f0s


def dtw_align_to_targets(
    detected: Sequence[NoteEvent],
    target_f0s: Sequence[float],
    *,
    max_extra_notes: int = 0,
    grace_max_dur_s: float = DEFAULT_GRACE_MAX_DUR_S,
    label: str = "sim",
    pitch_shift_offset_cents: float = 0.0,
) -> tuple[list[int], list[dict[str, Any]], float]:
    """Order-preserving DTW aligning each target note to a unique detected note.

    Allows skipping up to `max_extra_notes` short inserted notes (`duration_s <= grace_max_dur_s`),
    explicitly returning them in `extra_notes` so grace notes are reported and never silently
    merged into a neighbour's sustain. Any shortage or excess beyond the spec raises
    `SegmentationMismatch`.
    """
    m = len(detected)
    n = len(target_f0s)
    if max_extra_notes < 0:
        raise SegmentationMismatch(
            f"IRPPHRASE_SEGMENTATION_MISMATCH: max_extra_notes must be >= 0, got {max_extra_notes}"
        )
    if m < n:
        raise SegmentationMismatch(
            f"IRPPHRASE_SEGMENTATION_MISMATCH: {label} detected {m} notes, expected {n}"
        )
    extra = m - n
    if extra > max_extra_notes:
        raise SegmentationMismatch(
            f"IRPPHRASE_SEGMENTATION_MISMATCH: {label} detected {m} notes for {n}-note spec "
            f"(extra={extra} > max_extra_notes={max_extra_notes})"
        )

    inf = 1e18
    # dp[i][j] = min cost aligning first i detected notes to first j target notes (0 <= i-j <= extra).
    dp = np.full((m + 1, n + 1), inf, dtype=np.float64)
    back = np.full((m + 1, n + 1), -1, dtype=np.int8)  # 0 = match (i-1, j-1), 1 = skip detected i-1
    dp[0, 0] = 0.0
    skip_penalty = 25.0

    for i in range(1, m + 1):
        ev = detected[i - 1]
        for j in range(max(0, i - extra), min(i, n) + 1):
            # Option 0: match detected[i-1] with target[j-1].
            if j >= 1 and dp[i - 1, j - 1] < inf:
                p_err = abs(cents(ev.mean_f0_hz, target_f0s[j - 1]) - pitch_shift_offset_cents)
                cost = dp[i - 1, j - 1] + min(p_err, 1200.0)
                if cost < dp[i, j]:
                    dp[i, j] = cost
                    back[i, j] = 0
            # Option 1: align out detected[i-1] as an inserted grace note (only if short enough).
            if (i - 1) >= j and dp[i - 1, j] < inf and ev.duration_s <= grace_max_dur_s:
                cost = dp[i - 1, j] + skip_penalty + 100.0 * ev.duration_s
                if cost < dp[i, j]:
                    dp[i, j] = cost
                    back[i, j] = 1

    if dp[m, n] >= inf * 0.5:
        raise SegmentationMismatch(
            f"IRPPHRASE_SEGMENTATION_MISMATCH: {label} has {extra} extra note(s) longer than "
            f"grace_max_dur_s={grace_max_dur_s:.3f}s; cannot align out without distorting spec"
        )

    matched: list[int] = []
    skipped: list[int] = []
    i, j = m, n
    while i > 0:
        move = int(back[i, j])
        if move == 0:
            matched.append(i - 1)
            i -= 1
            j -= 1
        elif move == 1:
            skipped.append(i - 1)
            i -= 1
        else:
            raise SegmentationMismatch(f"IRPPHRASE_SEGMENTATION_MISMATCH: DTW backtrack failed for {label}")
    matched.reverse()
    skipped.reverse()

    extras = [
        dict(
            detected_index=int(idx),
            onset_s=float(detected[idx].onset_s),
            offset_s=float(detected[idx].offset_s),
            duration_s=float(detected[idx].duration_s),
            mean_f0_hz=float(detected[idx].mean_f0_hz),
        )
        for idx in skipped
    ]
    return matched, extras, float(dp[m, n])


def _extract_transition_pitch_curve(
    x: np.ndarray,
    sr: int,
    ea: NoteEvent,
    eb: NoteEvent,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Return `(t_mid_s, t10_90_ms, linear_equiv_ms, t_rel_s, cents_rel_to_a)` across A -> B."""
    delta_c = cents(eb.mean_f0_hz, ea.mean_f0_hz)
    gap_mid = 0.5 * (ea.sustain_end_s + eb.sustain_start_s)
    if abs(delta_c) < 20.0:
        return gap_mid, 0.0, 0.0, np.array([0.0]), np.array([0.0])

    lo = max(0.0, ea.sustain_end_s - 0.045)
    hi = min(len(x) / float(sr), eb.sustain_start_s + 0.045)
    f_lo = max(DEFAULT_FMIN_HZ, 0.7 * min(ea.mean_f0_hz, eb.mean_f0_hz))
    f_hi = min(0.45 * sr, 1.45 * max(ea.mean_f0_hz, eb.mean_f0_hz))
    win_s = max(0.012, min(0.028, 2.4 / f_lo))
    a_idx = max(0, int(round((lo - win_s) * sr)))
    b_idx = min(len(x), int(round((hi + win_s) * sr)))
    tf, f0, _cl, _db = track_f0_phrase(
        x[a_idx:b_idx], sr=sr, fmin_hz=f_lo, fmax_hz=f_hi, hop_s=0.002, win_s=win_s, clarity_min=0.45
    )
    tf = tf + a_idx / float(sr)
    mask = (tf >= lo) & (tf <= hi) & np.isfinite(f0) & (f0 > 0.0)
    if int(np.sum(mask)) < 3:
        return gap_mid, 0.0, 0.0, np.array([0.0]), np.array([0.0])

    tm = tf[mask]
    cm = 1200.0 * np.log2(f0[mask] / ea.mean_f0_hz)
    u = cm / delta_c  # 0 at note A, 1 at note B

    hi_idx_arr = np.where(u >= 0.90)[0]
    if len(hi_idx_arr) == 0:
        return gap_mid, 0.0, 0.0, tm - gap_mid, cm
    i90 = int(hi_idx_arr[0])
    lo_candidates = np.where(u[: i90 + 1] <= 0.10)[0]
    if len(lo_candidates) == 0:
        return gap_mid, 0.0, 0.0, tm - gap_mid, cm
    i10 = int(lo_candidates[-1])

    t10 = _interp_crossing(tm, u, i10, min(len(tm) - 1, i10 + 1), 0.10)
    t90 = _interp_crossing(tm, u, max(0, i90 - 1), i90, 0.90)
    t10_90_ms = max(0.0, (t90 - t10) * 1000.0)
    # For a step discontinuity smoothed by a finite window, subtract zero if very brief;
    # for a linear ramp of full duration L, 10%->90% covers exactly 0.8 * L.
    linear_equiv_ms = t10_90_ms / 0.8

    mid_candidates = np.where(u[i10 : i90 + 1] >= 0.50)[0]
    if len(mid_candidates) > 0:
        im = i10 + int(mid_candidates[0])
        t_mid = _interp_crossing(tm, u, max(0, im - 1), im, 0.50)
    else:
        t_mid = 0.5 * (t10 + t90)
    return t_mid, t10_90_ms, linear_equiv_ms, tm - t_mid, cm


def _glide_rms_cents(
    t_sim: np.ndarray,
    c_sim: np.ndarray,
    dur_sim_ms: float,
    t_ref: np.ndarray,
    c_ref: np.ndarray,
    dur_ref_ms: float,
    delta_sim_c: float,
    delta_ref_c: float,
) -> float:
    if len(t_sim) < 2 or len(t_ref) < 2:
        return 0.0
    half_span = max(0.030, 0.65 * max(dur_sim_ms, dur_ref_ms) * 0.001)
    grid = np.linspace(-half_span, half_span, 64, dtype=np.float64)
    ys = np.interp(grid, t_sim, c_sim, left=0.0, right=delta_sim_c)
    yr = np.interp(grid, t_ref, c_ref, left=0.0, right=delta_ref_c)
    return float(np.sqrt(np.mean((ys - yr) ** 2)))


def _measure_level_dip_db(x: np.ndarray, sr: int, ea: NoteEvent, eb: NoteEvent) -> float:
    lo = max(0.0, min(ea.sustain_end_s, eb.onset_s) - 0.005)
    hi = min(len(x) / float(sr), max(eb.sustain_start_s, ea.offset_s) + 0.005)
    a = max(0, int(round(lo * sr)))
    b = min(len(x), int(round(hi * sr)))
    if b - a < 16:
        return 0.0
    _t, rdb = _short_time_rms_db(x[a:b], sr, win_s=0.010, hop_s=0.002)
    ref_db = min(ea.rms_db, eb.rms_db)
    dip = ref_db - float(np.min(rdb))
    return float(max(0.0, dip))


def _note_erb_profiles(x: np.ndarray, sr: int, ev: NoteEvent) -> tuple[np.ndarray, np.ndarray]:
    dur = max(0.02, ev.sustain_end_s - ev.sustain_start_s)
    s0 = ev.sustain_start_s + 0.15 * dur
    s1 = ev.sustain_end_s - 0.15 * dur
    if s1 <= s0 + 0.02:
        s0, s1 = ev.sustain_start_s, ev.sustain_end_s
    sa = max(0, int(round(s0 * sr)))
    sb = min(len(x), int(round(s1 * sr)))
    sus_slice = x[sa:sb] if sb > sa else x[max(0, int(ev.onset_s * sr)) : max(1, int(ev.offset_s * sr))]
    ref_power = max(float(np.mean(sus_slice * sus_slice)) if len(sus_slice) else 1e-24, 1e-24)

    att_start = max(0.0, ev.onset_s - 0.005)
    att_end = min(len(x) / float(sr), max(att_start + 0.015, min(ev.onset_s + 0.055, ev.offset_s)))
    att = erb_spectrogram_db(x, att_start, att_end, ref_power=ref_power, nfft=1024, hop=120, sr=sr, n_frames_out=20)
    sus = erb_spectrogram_db(x, s0, max(s0 + 0.02, s1), ref_power=ref_power, nfft=2048, hop=480, sr=sr, n_frames_out=20)
    return att, sus


def _verified_reference(ref_entry: Any, ref_wav_path: Path | None) -> tuple[Path, bytes]:
    """Check the original recording before any channel selection or resampling."""
    if isinstance(ref_entry, str):
        if ref_entry.strip().upper().startswith("BLOCKED"):
            raise ReferenceBlocked(f"IRPPHRASE_REFERENCE_BLOCKED: {ref_entry}")
        raise ReferenceNotFrozen(f"IRPPHRASE_REFERENCE_NOT_FROZEN: expected mapping, got {ref_entry!r}")
    if not isinstance(ref_entry, Mapping):
        raise ReferenceNotFrozen("IRPPHRASE_REFERENCE_NOT_FROZEN: missing reference metadata mapping")

    status = str(ref_entry.get("status", "")).strip().upper()
    if status.startswith("BLOCKED"):
        reason = ref_entry.get("reason") or ref_entry.get("status")
        raise ReferenceBlocked(f"IRPPHRASE_REFERENCE_BLOCKED: {reason}")
    if status.startswith("UNFROZEN"):
        raise ReferenceNotFrozen(f"IRPPHRASE_REFERENCE_NOT_FROZEN: {ref_entry.get('status')}")

    sha = ref_entry.get("sha256")
    if not isinstance(sha, str) or len(sha.strip()) != 64:
        raise ReferenceNotFrozen("IRPPHRASE_REFERENCE_NOT_FROZEN: reference requires a 64-hex frozen sha256")
    try:
        int(sha.strip(), 16)
    except ValueError as exc:
        raise ReferenceNotFrozen(f"IRPPHRASE_REFERENCE_NOT_FROZEN: invalid sha256 hex {sha!r}") from exc

    seg_times = ref_entry.get("segment_times_s")
    if not isinstance(seg_times, Sequence) or isinstance(seg_times, (str, bytes)) or len(seg_times) == 0:
        raise ReferenceNotFrozen(
            "IRPPHRASE_REFERENCE_NOT_FROZEN: reference requires committed segment_times_s before grading"
        )
    last_start = -1.0
    for pair in seg_times:
        if (
            not isinstance(pair, Sequence)
            or len(pair) != 2
            or not all(type(t) in (float, int) and math.isfinite(t) for t in pair)
            or not (0 <= pair[0] < pair[1] and pair[0] > last_start)
        ):
            raise ReferenceNotFrozen(f"IRPPHRASE_REFERENCE_NOT_FROZEN: invalid segment interval {pair!r}")
        last_start = pair[0]

    wav = ref_wav_path
    if wav is None:
        raw_path = ref_entry.get("wav_path") or ref_entry.get("path")
        if not raw_path:
            raise ReferenceNotFrozen("IRPPHRASE_REFERENCE_NOT_FROZEN: reference missing wav_path")
        wav = Path(str(raw_path))
    if not wav.is_file():
        raise ReferenceNotFrozen(f"IRPPHRASE_REFERENCE_NOT_FROZEN: reference audio not found at {wav}")
    data = wav.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha.lower() != sha.strip().lower():
        raise ReferenceNotFrozen(
            f"IRPPHRASE_REFERENCE_NOT_FROZEN: sha256 mismatch for {wav}: expected {sha.lower()}, got {actual_sha}"
        )
    return wav, data


def validate_reference_entry(ref_entry: Any, *, ref_wav_path: Path | None = None) -> Path:
    return _verified_reference(ref_entry, ref_wav_path)[0]


def read_reference(entry, path: Path | None) -> np.ndarray:
    path, data = _verified_reference(entry, path)
    if data[:4] == b"RIFF":
        return decode_wav(data, path)[0]
    # Iowa pins the AIFF, so a separately converted WAV cannot match its hash.
    source = next((r for r in json.loads(REFERENCE_MANIFEST.read_text())["files"]
                   if r["id"] == entry.get("reference_id") and r["sha256"] == entry["sha256"]), None)
    if not source or not source.get("gradable") or source["licence"] != entry.get("licence"):
        raise ReferenceNotFrozen(f"IRPPHRASE_REFERENCE_NOT_FROZEN: unverified source for {path}")
    try:
        return np.frombuffer(decode_aiff(source, data), dtype="<f4").astype(np.float64)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ReferenceNotFrozen(f"IRPPHRASE_REFERENCE_DECODE: {path}: {exc}") from exc


def _events_from_segments(x: np.ndarray, sr: int, segment_times_s: Sequence[Sequence[float]], f0_hints: Sequence[float]) -> list[NoteEvent]:
    events: list[NoteEvent] = []
    dur_total = len(x) / float(sr)
    for idx, pair in enumerate(segment_times_s):
        t0, t1 = map(float, pair)
        if not (0 <= t0 < t1 <= dur_total):
            raise ReferenceNotFrozen(f"IRPPHRASE_REFERENCE_NOT_FROZEN: {pair} outside {dur_total:g} s recording")
        hint = f0_hints[idx] if idx < len(f0_hints) else 220.0
        f_lo = max(DEFAULT_FMIN_HZ, 0.5 * hint)
        f_hi = min(0.45 * sr, 2.0 * hint)
        a = max(0, int(round(t0 * sr)))
        b = min(len(x), int(round(t1 * sr)))
        _tf, f0, _cl, _db = track_f0_phrase(x[a:b], sr=sr, fmin_hz=f_lo, fmax_hz=f_hi, hop_s=0.004, win_s=0.032)
        fin = f0[np.isfinite(f0) & (f0 > 0.0)]
        if not len(fin):
            raise SegmentationMismatch(f"IRPPHRASE_NO_PITCH: reference segment {idx} at {t0:g}–{t1:g} s")
        mean_f0 = float(np.median(fin))
        span = max(0.0, t1 - t0)
        sus_st = t0 + 0.1 * span
        sus_en = t1 - 0.1 * span
        events.append(
            NoteEvent(
                index=idx,
                onset_s=t0,
                offset_s=t1,
                sustain_start_s=sus_st,
                sustain_end_s=max(sus_st, sus_en),
                mean_f0_hz=mean_f0,
                rms_db=_sustain_rms_db(x, sr, sus_st, sus_en),
            )
        )
    return events


def _evaluate_verdict(transitions: Sequence[TransitionResult], ruler: Mapping[str, Any] | None) -> str:
    if not ruler:
        return "indeterminate"
    bounds = ruler.get("tolerances") if isinstance(ruler.get("tolerances"), Mapping) else ruler
    checked = 0
    for tr in transitions:
        checks = (
            ("onset_interval_err_ms", abs(tr.onset_interval_err_ms)),
            ("transition_err_ms", abs(tr.transition_err_ms)),
            ("glide_cents_rms", tr.glide_cents_rms),
            ("level_dip_err_db", abs(tr.level_dip_err_db)),
            ("next_attack_erb_db", tr.next_attack_erb_db),
            ("overlap_err_ms", abs(tr.overlap_err_ms)),
        )
        for key, val in checks:
            if key in bounds and bounds[key] is not None:
                checked += 1
                if not math.isfinite(val) or val > float(bounds[key]):
                    return "fail"
    return "pass" if checked > 0 else "indeterminate"


def grade_phrase_arrays(
    sim_x: np.ndarray,
    ref_x: np.ndarray,
    phrase_spec: Mapping[str, Any],
    *,
    sr: int = SR,
    ref_segment_times_s: Sequence[Sequence[float]] | None = None,
    paired_recording_times_s: Sequence[Sequence[float]] | None = None,
    ruler: Mapping[str, Any] | None = None,
) -> PhraseResult:
    """Grade simulated vs reference mono phrase arrays against a declared `phrase_spec`."""
    sim_x = np.asarray(sim_x, dtype=np.float64)
    ref_x = np.asarray(ref_x, dtype=np.float64)
    phrase_id = str(phrase_spec.get("phrase_id") or phrase_spec.get("id") or "unnamed-phrase")
    spec_names, spec_f0s = _spec_target_f0s(phrase_spec)
    n_spec = len(spec_names)

    fmin_hz = float(phrase_spec.get("fmin_hz", max(DEFAULT_FMIN_HZ, 0.55 * min(spec_f0s))))
    fmax_hz = float(phrase_spec.get("fmax_hz", min(0.45 * sr, 1.85 * max(spec_f0s))))
    min_note_dur_s = float(phrase_spec.get("min_note_dur_s", DEFAULT_MIN_NOTE_DUR_S))
    pitch_split_cents = float(phrase_spec.get("pitch_split_cents", DEFAULT_PITCH_SPLIT_CENTS))
    max_extra_notes = int(phrase_spec.get("max_extra_notes", 0))
    grace_max_dur_s = float(phrase_spec.get("grace_max_dur_s", DEFAULT_GRACE_MAX_DUR_S))

    if paired_recording_times_s is not None:
        sim_events = _events_from_segments(sim_x, sr, paired_recording_times_s, spec_f0s)
    else:
        sim_events = segment_phrase_notes(
            sim_x, sr=sr, fmin_hz=fmin_hz, fmax_hz=fmax_hz, min_note_dur_s=min_note_dur_s, pitch_split_cents=pitch_split_cents
        )
    if ref_segment_times_s is not None:
        ref_events = _events_from_segments(ref_x, sr, ref_segment_times_s, spec_f0s)
    else:
        ref_events = segment_phrase_notes(
            ref_x, sr=sr, fmin_hz=fmin_hz, fmax_hz=fmax_hz, min_note_dur_s=min_note_dur_s, pitch_split_cents=pitch_split_cents
        )

    sim_idx, sim_extras, sim_cost = dtw_align_to_targets(
        sim_events,
        spec_f0s,
        max_extra_notes=max_extra_notes,
        grace_max_dur_s=grace_max_dur_s,
        label="sim",
    )
    ref_idx, ref_extras, ref_cost = dtw_align_to_targets(
        ref_events,
        spec_f0s,
        max_extra_notes=int(phrase_spec.get("max_extra_ref_notes", max_extra_notes)),
        grace_max_dur_s=grace_max_dur_s,
        label="ref",
    )

    sim_matched = [sim_events[k] for k in sim_idx]
    ref_matched = [ref_events[k] for k in ref_idx]
    sim_erbs = [_note_erb_profiles(sim_x, sr, ev) for ev in sim_matched]
    ref_erbs = [_note_erb_profiles(ref_x, sr, ev) for ev in ref_matched]

    notes_out: list[NoteResult] = []
    for k in range(n_spec):
        se = sim_matched[k]
        re_ = ref_matched[k]
        s_att, s_sus = sim_erbs[k]
        r_att, r_sus = ref_erbs[k]
        notes_out.append(
            NoteResult(
                spec_note=spec_names[k],
                sim_index=int(se.index),
                ref_index=int(re_.index),
                onset_s=float(se.onset_s),
                ref_onset_s=float(re_.onset_s),
                offset_s=float(se.offset_s),
                ref_offset_s=float(re_.offset_s),
                mean_f0_hz=float(se.mean_f0_hz),
                ref_mean_f0_hz=float(re_.mean_f0_hz),
                pitch_err_cents=float(cents(se.mean_f0_hz, re_.mean_f0_hz)),
                rms_db=float(se.rms_db),
                ref_rms_db=float(re_.rms_db),
                level_err_db=float(se.rms_db - re_.rms_db),
                attack_erb_db=float(erb_matrix_distance_db(s_att, r_att)),
                sustain_erb_db=float(erb_matrix_distance_db(s_sus, r_sus)),
            )
        )

    artics = phrase_spec.get("articulations") or []
    transitions_out: list[TransitionResult] = []
    for k in range(n_spec - 1):
        sa, sb = sim_matched[k], sim_matched[k + 1]
        ra, rb = ref_matched[k], ref_matched[k + 1]
        artic = str(artics[k]) if k < len(artics) else "unspecified"

        sim_ioi_ms = (sb.onset_s - sa.onset_s) * 1000.0
        ref_ioi_ms = (rb.onset_s - ra.onset_s) * 1000.0

        _tms, sim_10_90, sim_tr_ms, ts_rel, cs_rel = _extract_transition_pitch_curve(sim_x, sr, sa, sb)
        _tmr, ref_10_90, ref_tr_ms, tr_rel, cr_rel = _extract_transition_pitch_curve(ref_x, sr, ra, rb)
        glide_rms = _glide_rms_cents(
            ts_rel,
            cs_rel,
            sim_tr_ms,
            tr_rel,
            cr_rel,
            ref_tr_ms,
            cents(sb.mean_f0_hz, sa.mean_f0_hz),
            cents(rb.mean_f0_hz, ra.mean_f0_hz),
        )
        sim_dip = _measure_level_dip_db(sim_x, sr, sa, sb)
        ref_dip = _measure_level_dip_db(ref_x, sr, ra, rb)
        next_att_erb = float(erb_matrix_distance_db(sim_erbs[k + 1][0], ref_erbs[k + 1][0]))
        sim_ov = (sa.offset_s - sb.onset_s) * 1000.0
        ref_ov = (ra.offset_s - rb.onset_s) * 1000.0

        transitions_out.append(
            TransitionResult(
                from_note=spec_names[k],
                to_note=spec_names[k + 1],
                articulation=artic,
                onset_interval_ms=float(sim_ioi_ms),
                ref_onset_interval_ms=float(ref_ioi_ms),
                onset_interval_err_ms=float(sim_ioi_ms - ref_ioi_ms),
                transition_ms=float(sim_tr_ms),
                transition_10_90_ms=float(sim_10_90),
                ref_transition_ms=float(ref_tr_ms),
                ref_transition_10_90_ms=float(ref_10_90),
                transition_err_ms=float(sim_tr_ms - ref_tr_ms),
                glide_cents_rms=float(glide_rms),
                level_dip_db=float(sim_dip),
                ref_level_dip_db=float(ref_dip),
                level_dip_err_db=float(sim_dip - ref_dip),
                next_attack_erb_db=next_att_erb,
                overlap_ms=float(sim_ov),
                ref_overlap_ms=float(ref_ov),
                overlap_err_ms=float(sim_ov - ref_ov),
            )
        )

    pair_cost = float(sum(abs(nr.pitch_err_cents) for nr in notes_out))
    alignment = dict(
        method="dtw",
        cost=pair_cost,
        sim_to_spec_cost=float(sim_cost),
        ref_to_spec_cost=float(ref_cost),
        path=[[int(sim_idx[k]), int(ref_idx[k])] for k in range(n_spec)],
        sim_detected_count=len(sim_events),
        ref_detected_count=len(ref_events),
        extra_sim_notes=sim_extras,
        extra_ref_notes=ref_extras,
    )
    active_ruler = dict(ruler) if ruler is not None else (
        dict(phrase_spec["tolerances"]) if isinstance(phrase_spec.get("tolerances"), Mapping) else None
    )
    # phrasekit writes a boolean for planned performances. A join in the
    # source plan overrides a conflicting flag, even when the WAV is seamless.
    native = phrase_spec.get("native")
    if paired_recording_times_s is not None:
        route = "recordings"
        active_ruler = None
    elif native is False or "join" in phrase_spec:
        route = "montage"
    else:
        route = "native" if native is True else "unknown"
    return PhraseResult(
        phrase_id=phrase_id,
        notes=notes_out,
        transitions=transitions_out,
        alignment=alignment,
        ruler=active_ruler,
        render_route=route,
        acoustic_verdict=_evaluate_verdict(transitions_out, active_ruler),
    )


def grade_phrase(
    sim_wav: str | Path,
    ref_entry: Any,
    phrase_spec: Mapping[str, Any],
    *,
    ref_wav_path: str | Path | None = None,
    ruler: Mapping[str, Any] | None = None,
) -> PhraseResult:
    """Grade a simulated phrase WAV against a frozen, licensed reference entry and `phrase_spec`."""
    ref_x = read_reference(ref_entry, Path(ref_wav_path) if ref_wav_path is not None else None)
    sim_path = Path(sim_wav)
    if not sim_path.is_file():
        raise GraderRefusalError(f"IRPPHRASE_MISSING_SIM_WAV: {sim_path}")
    sim_x = load_wav(sim_path)
    seg_times = ref_entry.get("segment_times_s") if isinstance(ref_entry, Mapping) else None
    return grade_phrase_arrays(
        sim_x, ref_x, phrase_spec, sr=SR, ref_segment_times_s=seg_times, ruler=ruler
    )


def load_phrase_index(index_path: str | Path) -> dict[str, Any]:
    return json.loads(Path(index_path).read_text(encoding="utf-8"))


def indexed_recording_paths(spec: Mapping[str, Any], root: Path) -> tuple[Path, Path]:
    """Locate the two original takes in index order. read_reference verifies their bytes."""
    ref = spec["reference"]
    if isinstance(ref, str) and ref.startswith("BLOCKED"):
        raise ReferenceBlocked(f"IRPPHRASE_REFERENCE_BLOCKED: {ref}")
    pair = ref.get("real_vs_real_pair") if isinstance(ref, Mapping) else None
    if not isinstance(pair, Mapping):
        raise ReferenceNotFrozen("IRPPHRASE_REFERENCE_NOT_FROZEN: need two indexed recordings")
    files = {r["id"]: root / r["path"] for r in json.loads(REFERENCE_MANIFEST.read_text())["files"]}
    try:
        return files[ref["reference_id"]], files[pair["reference_id"]]
    except KeyError as exc:
        raise ReferenceNotFrozen(f"IRPPHRASE_REFERENCE_NOT_FROZEN: missing recording {exc}") from exc


def compare_recordings(spec: Mapping[str, Any], first: Path, second: Path) -> PhraseResult:
    """Measure the second take relative to the first, without a simulation or acceptance threshold."""
    ref = spec["reference"]
    a = read_reference(ref, first)
    pair = ref.get("real_vs_real_pair")
    if not isinstance(pair, Mapping) or pair.get("sha256") == ref["sha256"]:
        raise ReferenceNotFrozen("IRPPHRASE_REFERENCE_NOT_FROZEN: need two distinct recordings")
    b = read_reference(pair, second)
    result = grade_phrase_arrays(b, a, spec, ref_segment_times_s=ref["segment_times_s"],
                                 paired_recording_times_s=pair["segment_times_s"])
    result.alignment.update(ref_recording=ref["reference_id"], compared_recording=pair["reference_id"])
    return result


def _main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Grade a simulated instrument phrase WAV (M7.1-W4 / Q5).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grade", help="Grade sim WAV against a frozen reference entry JSON + spec JSON.")
    g.add_argument("--sim", required=True, type=Path)
    g.add_argument("--ref-entry", required=True, type=Path)
    g.add_argument("--spec", required=True, type=Path)
    g.add_argument("--ref-wav", type=Path, default=None, help="Original file matching the index hash (WAV or Iowa AIFF).")
    c = sub.add_parser("compare-recordings", help="Measure two indexed recordings, second relative to first.")
    c.add_argument("phrase_id")
    c.add_argument("--reference-dir", type=Path, help="Fetched originals (defaults to FRANKENSIM_REFERENCE_DIR).")
    c.add_argument("--first", type=Path, help="Original reference recording. Use with --second.")
    c.add_argument("--second", type=Path, help="Original real_vs_real_pair recording. Use with --first.")
    s = sub.add_parser("summary", help="Print status counts from data/instruments/phrases/index.json.")
    s.add_argument("--index", type=Path, default=PHRASE_INDEX)
    args = ap.parse_args(argv)
    if args.cmd == "compare-recordings":
        families = load_phrase_index(PHRASE_INDEX)["families"]
        spec = next((s for entries in families.values() for s in entries if s["phrase_id"] == args.phrase_id), None)
        if spec is None:
            ap.error(f"Unknown phrase {args.phrase_id}")
        if (args.first is None) != (args.second is None):
            ap.error("Supply --first and --second together.")
        if args.first is not None and args.reference_dir is not None:
            ap.error("Choose --reference-dir or an explicit pair of recordings.")
        try:
            first, second = args.first, args.second
            if first is None:
                root = args.reference_dir or os.environ.get("FRANKENSIM_REFERENCE_DIR")
                if not root:
                    ap.error("Set FRANKENSIM_REFERENCE_DIR, pass --reference-dir, or supply --first and --second.")
                first, second = indexed_recording_paths(spec, Path(root))
            result = compare_recordings(spec, first, second)
        except GraderRefusalError as exc:
            ap.error(str(exc))
        print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
        return 0
    if args.cmd == "summary":
        doc = load_phrase_index(args.index)
        fams = doc.get("families", {})
        counts: dict[str, int] = {}
        for entries in fams.values():
            for entry in entries:
                ref = entry.get("reference")
                if isinstance(ref, str) and ref.startswith("BLOCKED"):
                    key = "blocked"
                elif isinstance(ref, Mapping) and str(ref.get("status", "")).startswith("UNFROZEN"):
                    key = "unfrozen"
                else:
                    key = "frozen"
                counts[key] = counts.get(key, 0) + 1
        print(json.dumps({"families": len(fams), "counts": counts}, indent=2, sort_keys=True))
        return 0
    ref_entry = json.loads(args.ref_entry.read_text(encoding="utf-8"))
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    res = grade_phrase(args.sim, ref_entry, spec, ref_wav_path=args.ref_wav)
    print(json.dumps(res.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
