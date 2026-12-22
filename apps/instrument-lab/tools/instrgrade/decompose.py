#!/usr/bin/env python3
"""decompose: take a render and a real recording of the same note apart, side by side, and read every gap
against how far REAL recordings differ from one another.

  refs     reference-only pairs (no render yet): a real note, its spectrogram, scalogram, partial tracks and metrics,
           each metric with its real-vs-real ruler (other dynamics, other takes, neighbouring notes)
  pair     one render against the library's recording of the same note: the same, plus ours and the difference
  batch    pair for each candidate in a CANDIDATES.json (list of the pair arguments)
  listen   a render with no recording to compare it with: audio, maps and the reason, no gaps
  pair --unvoiced   one render against an UNVOICED library entry (a fricative, a flow rig's noise: no pitch), chosen by its
           file (--ref-file): only the measures that need no pitch are computed; the pitch measures are written
           not_applicable and never counted
  report   print every graded pair as a table, the worst gap against its real-vs-real ruler first
  diff     for every re-graded note, what moved against the ruler since the grading kept in superseded/

Output is P8's site contract: <out>/<family>/<note>/pair.json (frankensim.instrument-pair.v1) with the aligned,
loudness-matched real.wav / ours.wav and bare spectrogram / scalogram maps. See tools/build_instruments.py.

On trj (defaults point at the library built there; numpy + pillow + matplotlib):
  uv run --with numpy --with pillow --with matplotlib python3 -I decompose.py refs [--family clarinet] [--all] --jobs 16
  uv run --with numpy --with pillow --with matplotlib python3 -I decompose.py pair --render R.wav --family clarinet \
      --note D3 --git-sha SHA --observer "baffled_outlet 0 0 0.5" --recipe data/instruments/descriptions/clarinet/render.sh
The library (--lib) comes from buildlib.py, the 48 kHz mono WAVs (--wav-dir) from convert_refs.py.

Conventions (verisim.py, instrgrade.py): 48 kHz mono, the SAME note-aware high-pass on both signals, onset found
against the recording's noise floor and checked against a second, noise-independent criterion, loudness matched over
the same window. A gap is only ever a number computed here; nothing is typed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import time
import wave
from datetime import datetime, timezone
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).parent))
from descriptors import GraderRefusalError, fit_stiff_string_law, modal_lines, track_partials  # noqa: E402
from instrgrade import (BAR_INSTRUMENTS, CONDITION_FIELDS, GRADER_VERSION, SR, decode_wav, describe, distance, highpass, hz_of, load,  # noqa: E402
                        matches_condition, midi_of, name_of, performance_matches, restore_conditions, rms_gap, same_condition, spectrum,
                        third_octave_bands, write_wav)

DECOMPOSE_VERSION = "decompose-8"
PREROLL_S = 0.010  # both signals are cut this long before the detected onset
MAX_S = 3.0
ALIGN_TOL_MS = 1.5
HOP = SR // 100  # 10 ms: STFT hop and the grid of every curve
F_LO, F_HI = 40.0, 16000.0
SHOW_DB = 60.0  # cells within this many dB of the reference peak count in a spectrogram distance
N_PARTIALS = 12
STRONG_DB = 40.0  # a partial this far under the strongest is not a measurement of its own frequency


class OnsetMisaligned(ValueError):
    """IRPDECOMP_ONSET_MISALIGNED: the two onsets do not coincide after alignment."""


# ------------------------------------------------------------------------------------------ alignment
def env_rms_db(y, win=96, hop=48):
    """RMS envelope over `win` samples on a 1 ms grid, in dB re full scale (power)."""
    c = np.concatenate([[0.0], np.cumsum(y * y)])
    n = max(0, (len(y) - win) // hop + 1)
    idx = np.arange(n) * hop
    ms = (c[idx + win] - c[idx]) / win
    return 10 * np.log10(ms + 1e-18), (idx + win / 2) / SR


def env_window(f0_hz):
    """Envelope window: 2 ms, or two periods of the note if that is longer (a shorter window ripples with the tone)."""
    return 96 if not f0_hz else int(min(0.05 * SR, max(96, 2.0 / f0_hz * SR)))


def preroll_s(f0_hz):
    """Lead-in kept before the onset: 10 ms, or enough that the envelope window centred on the onset fits inside it."""
    return max(PREROLL_S, env_window(f0_hz) / 2 / SR + 0.005)


def floor_of(y):
    """Noise floor [dB re FS power]: 5th percentile of the 20 ms RMS over the whole recording."""
    hop = int(0.02 * SR)
    n = len(y) // hop
    return _floor_db(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1))


def _floor_db(ms):
    if len(ms) < 2:
        return -120.0
    return float(max(-120.0, 10 * np.log10(np.percentile(ms, 5) + 1e-18)))


def floor_corner_hz(f0_hz):
    """The corner of the note-aware high-pass that floor_of_file() applies, which is all of the note that the floor depends on: highpass() puts it at min(50 Hz, f0 / 2).
    Every note of 100 Hz and up has the same corner, so the same floor; a lower note has its own. decompose-4: Refs.aligned() keys its per-file floor on this corner; decompose-3 keyed it on
    the file alone, so the floor a note was aligned with was that of whichever note of its file a worker asked for first."""
    return min(50.0, 0.5 * float(f0_hz))


def floor_of_file(x, f0_hz, block=1 << 18):
    """The noise floor of a long recording: floor_of() of its high-passed signal, high-passed in blocks.

    One FFT high-pass over a 100 MB range file costs a minute and a gigabyte; the floor is a 5th percentile of
    20 ms frame levels, which a block-wise high-pass (a ringing frame at a block edge is loud, never quiet) gives
    to within a dB or so for a hundredth of the work.
    """
    if block <= 0:
        raise ValueError("floor block size must be positive")
    if len(x) <= 2 * block:
        return floor_of(highpass(x, f0_hz))
    # Keep the 20 ms grid anchored at sample zero even when a frame spans blocks.
    # Only one power per frame and the unfinished frame survive each block.
    hop = int(0.02 * SR)
    ms = np.empty(len(x) // hop)
    used = 0
    tail = np.empty(0)
    for i in range(0, len(x), block):
        y = highpass(x[i:i + block], f0_hz)
        if tail.size:
            y = np.concatenate((tail, y))
        count = len(y) // hop
        stop = count * hop
        ms[used:used + count] = np.mean(y[:stop].reshape(count, hop) ** 2, axis=1)
        used += count
        tail = y[stop:].copy()
    return _floor_db(ms)


ONSET_HOP = 48  # env_rms_db's hop in samples (1 ms): the grid the onset crossings sit on
STEADY_DROP_DB = 20.0  # the onset is where the envelope first reaches this far under the note's own steady level
STEADY_FRAMES_DB = 40.0  # "sounding" frames for the steady level: within this of the loudest


def steady_level_db(e):
    """The note's own steady level [dB]: the MEDIAN of the sounding frames (those within STEADY_FRAMES_DB of the loudest).

    A median, not a maximum: a maximum moves by a dB or two when the window slides by a few milliseconds (a noise peak,
    an overshoot), and on a steep onset that is milliseconds of onset. An overshoot or a priming step lasting a small
    part of the note does not move the median; a decaying note's median sits part-way down its decay, which only moves
    the threshold lower on an onset that is steep anyway.
    """
    e = np.asarray(e)
    top = float(e.max())
    return float(np.median(e[e > top - STEADY_FRAMES_DB]))


def onset_times(y, floor_db, anchor_s=None, f0_hz=None, steady_db=None):
    """(noise-floor crossing, steady-relative crossing) in seconds from the start of y; the onset is the later of the two.
    Both are frame centres on the 1 ms analysis grid; see _onset_crossings() for the rules and onset_times_subframe() for the same two crossings
    placed between frames."""
    return _onset_crossings(y, floor_db, anchor_s, f0_hz, steady_db)[:2]


def onset_times_subframe(y, floor_db, anchor_s=None, f0_hz=None, steady_db=None):
    """The same two crossings as onset_times(), placed BETWEEN the 1 ms analysis frames instead of on a frame centre.

    The window that makes the envelope is slid one sample at a time over the WHOLE envelope, and the crossing is the first window start whose level is
    over the threshold (for an anchored recording, found the way onset_times() finds it: from the anchor frame back to the last start under it). That is the
    same definition at sample resolution, so the result moves with the signal sample for sample (nothing is interpolated, and there is no interpolation
    error to bound). A short excursion between two grid frames is therefore seen, which a search limited to one hop would miss. If the fine envelope has no
    crossing the grid crossing is kept.
    """
    return _onset_crossings(y, floor_db, anchor_s, f0_hz, steady_db)[2:]


def _onset_crossings(y, floor_db, anchor_s=None, f0_hz=None, steady_db=None):
    """(ta, tb, ta_subframe, tb_subframe) in seconds from the start of y. ta and tb are what onset_times() has always returned.

    A: the envelope crosses floor + 12 dB.  B: it crosses (the signal's own steady level) - 20 dB, so a low priming
    step, a click or the skirt of a slow attack does not count and the same rule applies to a render and to a
    recording. Both are absolute levels, so cutting the signal at the onset and detecting again finds the same
    crossing. A alone fires on dust in a digital-silence render; B alone on a recording whose steady level is
    barely above its noise.

    With no anchor the first crossing is taken (a render). With an anchor (a time inside the note, from
    the library's segmentation, or the expected onset in a cut of such a recording) the crossing is the one that
    precedes it: walk back from the anchor to where the level was last under the threshold. If B never was under it
    within the window, the note begins legato on the previous one and has no level onset: refused, never guessed
    (align() hands a recording that begins at its own onset zeros to start from, so a plucked string is not mistaken
    for that).
    """
    e, t = env_rms_db(y, win=env_window(f0_hz))
    n = len(e)
    if not n:
        raise OnsetMisaligned("IRPDECOMP_NO_SIGNAL: empty signal")
    j0 = 0 if anchor_s is None else min(n - 1, int(anchor_s * 1000))
    pk = steady_level_db(e[j0: j0 + int((MAX_S + 1.0) * 1000)]) if steady_db is None else float(steady_db)
    if pk < floor_db + 20:
        raise OnsetMisaligned(f"IRPDECOMP_NO_SIGNAL: steady level {pk:.1f} dB is under floor {floor_db:.1f} dB + 20")

    # The same envelope at a hop of ONE sample (window power at every start), for the sample-resolution crossings. The 1 ms grid frames are a subset of it.
    cs = np.concatenate([[0.0], np.cumsum(y * y)])
    nf = len(y) - env_window(f0_hz) + 1
    # a difference of cumulative sums can come out slightly negative by rounding after loud earlier material: clamp it, or the log is NaN and reads as "under"
    lev_f = 10 * np.log10(np.maximum(cs[env_window(f0_hz): env_window(f0_hz) + nf] - cs[:nf], 0.0) / env_window(f0_hz) + 1e-18)
    t_f = (np.arange(nf) + env_window(f0_hz) / 2) / SR

    def crossing_fine(th, grid_t):
        """The crossing the way crossing() takes it, but on every window start instead of every 48th: the first start over th (no anchor), or walking back from
        the anchor frame to the last start under th. Falls back to the grid crossing `grid_t` if the fine envelope has none."""
        above = lev_f > th
        if anchor_s is None:
            idx = np.flatnonzero(above)
            return float(t_f[idx[0]]) if len(idx) else grid_t
        jf = min(n - 1, j0 + 25) * ONSET_HOP
        if not above[jf]:
            idx = np.flatnonzero(above[jf:])
            return float(t_f[jf + idx[0]]) if len(idx) else grid_t
        under = np.flatnonzero(~above[:jf])
        return float(t_f[under[-1] + 1]) if len(under) else grid_t

    def crossing(th, strict):
        above = e > th
        if anchor_s is None:
            idx = np.flatnonzero(above)
            g = float(t[idx[0]]) if len(idx) else None
        else:
            j = min(n - 1, j0 + 25)
            if not above[j]:
                idx = np.flatnonzero(above[j:])
                g = float(t[j + idx[0]]) if len(idx) else None
            else:
                i = j
                while i > 0 and above[i - 1]:
                    i -= 1
                if i == 0:
                    if strict:
                        raise OnsetMisaligned(f"IRPDECOMP_NO_QUIET_BEFORE_ONSET: the level never falls under {th:.1f} dB before the note "
                                              "(it begins legato on the previous note)")
                    return None
                g = float(t[i])
        return None if g is None else (g, crossing_fine(th, g))

    tb = crossing(pk - STEADY_DROP_DB, True)
    ta = crossing(floor_db + 12.0, False)
    if tb is None:
        raise OnsetMisaligned("IRPDECOMP_NO_SIGNAL: the note never reaches its own steady window")
    ta = tb if ta is None else ta
    return ta[0], tb[0], ta[1], tb[1]


def render_floor(y, f0_hz=None):
    """A render's noise floor is that of its pre-roll: the 20 ms frames before the note first reaches STEADY_DROP_DB under its own
    steady level, less 5 ms. A render that begins at its own onset has no pre-roll but the silence align() puts in front of it,
    so its floor is digital silence (floor_of's -120 dB) and the onset is criterion B's. The quietest 20 ms of the whole render is
    not a floor: on a decaying note they lie inside the note's own decay (a 2 s C6 piano render, steady level -41.9 dB, was refused
    as IRPDECOMP_NO_SIGNAL against a floor of -60.8 dB taken there)."""
    e, _ = env_rms_db(y, win=env_window(f0_hz))
    if not len(e):
        return -120.0
    first = int(np.flatnonzero(e > steady_level_db(e) - STEADY_DROP_DB)[0])
    return floor_of(y[: max(0, first * 48 - int(0.005 * SR))])  # env_rms_db's frame i starts at sample 48 i


def align(raw, f0_hz, floor_db, anchor_s=None, at_start=False):
    """High-pass with the note's corner, find the onset, cut `preroll_s` before it. Returns (y, info).

    decompose-2: the cut is placed at the onset found at sample resolution (onset_times_subframe), not at the frame centre the 1 ms analysis grid gives.
    Placed on the grid, the onset inside the cut kept up to 1 ms of the phase of the signal against that grid, which moved the cut's content and the
    pair check's verdict with it. Placed at the sample-resolution onset, the onset inside the cut is `preroll_s` to within a sample or two at any phase.

    A signal that begins at its own onset (a render, or a reference window that starts at the file's first sample:
    `at_start`) is given silence to start from before detection, so that a plucked note's step edge is found by the
    same detector, with the same window, on the signal and on its cut. A window that starts in the middle of a
    file is not padded: a note that begins on the tail of the previous one is refused by onset_times.
    The steady level that B is measured from is that of the cut itself (found by iterating), so slow ramps stay
    idempotent; re-detecting on the cut at the lead-in is the alignment assertion. Times in `info` are in the
    time of `raw`.
    """
    y = highpass(raw, f0_hz)
    pre = preroll_s(f0_hz)
    win = env_window(f0_hz)
    pad = int((pre + win / SR + 0.005) * SR) if (anchor_s is None or at_start) else 0
    if pad:
        y = np.concatenate([np.zeros(pad), y])
        anchor_s = None if anchor_s is None else anchor_s + pad / SR
    pk = None
    for _ in range(4):
        ta, tb, sa0, sb0 = _onset_crossings(y, floor_db, anchor_s, f0_hz, pk)
        t_on = max(ta, tb)  # on the 1 ms grid: what `onset_s` has always reported
        tau = max(sa0, sb0)  # the same onset at sample resolution: where the cut is placed (decompose-2; decompose-1 cut at t_on, on the 1 ms grid)
        a = a_in = int(round((tau - pre) * SR))
        ypad = y
        if a < 0:
            ypad, a = np.concatenate([np.zeros(-a), y]), 0
        cut = ypad[a:a + int(MAX_S * SR)]
        pk_cut = steady_level_db(env_rms_db(cut, win=win)[0][: int((MAX_S + 1.0) * 1000)])
        if pk is not None and abs(pk_cut - pk) < 0.01:
            break
        pk = pk_cut
    ra, rb, sa, sb = _onset_crossings(cut, floor_db, None, f0_hz)
    got = max(ra, rb)
    got_sub = max(sa, sb)  # the same onset placed between frames: what the pair check compares (the grid value above is on a 1 ms grid)
    if anchor_s is not None and abs(got_sub - pre) * 1000 > ALIGN_TOL_MS:
        # A recording's onset was found by walking back from the note to the last dip under the threshold. The first crossing of its cut
        # can be earlier: a touch, a click or a fret noise that reached the threshold, dropped back under it and was followed by the note
        # lies inside the lead-in (guitar Gb4/F5 and violin B5 were refused for it). Re-detect the way the onset was found, on the cut
        # given silence to start from (as above), and accept it only if that lands on the lead-in to the same tolerance.
        padc = int((pre + win / SR + 0.005) * SR)
        try:
            ra, rb, sa, sb = _onset_crossings(np.concatenate([np.zeros(padc), cut]), floor_db, padc / SR + pre, f0_hz, pk_cut)
            got = max(ra, rb) - padc / SR
            got_sub = max(sa, sb) - padc / SR
        except OnsetMisaligned:
            pass  # no better: the first-crossing miss below stands
    # The per-side assertion reads the same sample-resolution onset the cut was placed by (decompose-2). Read on the 1 ms grid it would refuse a note whose grid
    # crossing lags the true one by more than the tolerance (clarinet A4 and C5 on the site: 12.27 and 12.91 ms), which the grid-placed cut of decompose-1 hid.
    if abs(got_sub - pre) * 1000 > ALIGN_TOL_MS:
        raise OnsetMisaligned(f"IRPDECOMP_ONSET_MISALIGNED: cut onset {got_sub * 1000:.2f} ms, expected {pre * 1000:.1f} ms")
    off = pad / SR
    return cut, dict(onset_s=float(t_on) - off, noise_criterion_s=float(ta) - off, peak_criterion_s=float(tb) - off,
                     criteria_spread_ms=float(abs(ta - tb) * 1000), floor_db=float(floor_db), cut_onset_s=float(got),
                     cut_onset_subframe_s=float(got_sub), cut_start_s=a_in / SR - off, preroll_s=pre)


def onset_gap_ms(ours_info, real_info):
    """(gap, grid_gap) in ms between the render's and the recording's onset in their cuts: the gap the pair check refuses on, and the old one.

    The gap compares the onsets placed between frames (cut_onset_subframe_s). The grid gap compares the frame centres (cut_onset_s), which sit on a
    1 ms grid and move in steps of 1 ms with the phase of the signal against that grid: it is kept for the record and no longer decides. An info that
    has no sub-frame onset (one made by an earlier grader) falls back to the grid value on that side."""
    def pick(info):
        return info.get("cut_onset_subframe_s", info["cut_onset_s"])
    return (abs(pick(ours_info) - pick(real_info)) * 1000, abs(ours_info["cut_onset_s"] - real_info["cut_onset_s"]) * 1000)


# ------------------------------------------------------------------------------- time-frequency maps
def stft_db(y, n):
    """Hann STFT power [dB re 1; a full-scale sine reads -6 dB], centred frames, 10 ms hop."""
    w = np.hanning(n)
    pad = np.concatenate([np.zeros(n // 2), y, np.zeros(n)])
    cols = min(max(1, (len(pad) - n) // HOP), int(len(y) / HOP) + 1)
    idx = np.arange(cols)[:, None] * HOP + np.arange(n)[None, :]
    mag = np.abs(np.fft.rfft(pad[idx] * w, axis=1)) ** 2 / (w.sum() ** 2)
    return (10 * np.log10(mag.T + 1e-20)).astype(np.float32), np.fft.rfftfreq(n, 1 / SR)


def cwt_db(y, per_oct=24, f_lo=60.0, f_hi=F_HI, w0=20.0):
    """Analytic Morlet scalogram [dB, a full-scale sine reads -6 dB]: 24 scales per octave, Gaussian bandwidth f/20
    (about a semitone, so the low partials of a pitched note stay resolved), 10 ms frames.

    Each scale occupies a narrow band of the spectrum and only its envelope power per frame is wanted, so the
    band is inverse-transformed on its own at a reduced sample rate (at least ~500 Hz, enough for 10 ms frames)
    instead of at the full rate: a magnitude is unchanged by moving the band to baseband, and the 10 ms frame mean
    is taken from the integral of that envelope power. About 30 times less work than one full-length inverse FFT
    per scale, which cost 50 ms each on a loaded trj.
    """
    n = len(y)
    nfft = 1 << int(math.ceil(math.log2(n + SR // 4)))
    X = np.fft.rfft(y, nfft)
    f = np.fft.rfftfreq(nfft, 1 / SR)
    fc = f_lo * 2 ** (np.arange(int(per_oct * math.log2(f_hi / f_lo)) + 1) / per_oct)
    frames = n // HOP
    edges = np.arange(frames + 1) * HOP / SR
    out = np.empty((len(fc), frames), np.float32)
    for i, c in enumerate(fc):
        lo, hi = np.searchsorted(f, c * (1 - 6 / w0)), np.searchsorted(f, c * (1 + 6 / w0))
        band = X[lo:hi] * np.exp(-0.5 * ((f[lo:hi] - c) / (c / w0)) ** 2)
        m = max(4096, 1 << int(math.ceil(math.log2(max(hi - lo, 2)))))
        w = np.fft.ifft(band, m)  # numpy normalises by 1/m; the full-rate envelope is (m / nfft) times this
        p = (m / nfft) ** 2 * (w.real ** 2 + w.imag ** 2)
        dt = nfft / (m * SR)  # seconds per decimated sample; sample l sits at l * dt
        cum = np.concatenate([[0.0], np.cumsum(p)]) * dt
        e = np.interp(edges, (np.arange(m + 1) - 0.5) * dt, cum)
        out[i] = (e[1:] - e[:-1]) / (HOP / SR)
    return (10 * np.log10(out + 1e-20)).astype(np.float32), fc


def f0_comb(y, hint_hz, kind="sustained", max_cents=400.0, nh=8):
    """Fundamental of a harmonic note near `hint_hz` [Hz] by a harmonic sum of the AMPLITUDE spectrum.

    Candidates lie on a 1-cent grid within +-max_cents of the hint, so an octave or twelfth error is out of
    range by construction; each scores the sum of the spectral amplitudes at k f, k = 1..nh. Amplitude (not log)
    sums are dominated by the real peaks, which is what a bowed bass with a weak fundamental needs. The winner
    is refined by an amplitude-weighted least-squares fit of f_k / k over the peaks found within 1.2% of k f.
    """
    t0, t1 = (0.05, 0.6) if kind == "decaying" else (0.15, 1.5)
    seg = y[int(t0 * SR):int(t1 * SR)]
    if len(seg) < SR // 10:
        seg = y
    n = 1 << 19
    A = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    fr = np.fft.rfftfreq(n, 1 / SR)
    grid = hint_hz * 2 ** (np.arange(-int(max_cents), int(max_cents) + 1) / 1200)
    score = sum(np.interp(k * grid, fr, A) for k in range(1, nh + 1) if k * grid[0] < 0.45 * SR)
    f = float(grid[int(np.argmax(score))])
    num = den = 0.0
    for k in range(1, nh + 1):
        if k * f > 0.45 * SR:
            break
        m = (fr > k * f * 0.988) & (fr < k * f * 1.012)
        i = int(np.argmax(A * m))
        if m[i] and A[i] > 0.02 * A.max():
            w = A[i]
            num += w * k * fr[i]
            den += w * k * k
    return num / den if den else f


FUNDAMENTAL_FLOOR_DB = -50.0


def check_fundamental(y, f0, kind, label, named_hz=None):
    """Refuse a note that has no energy at its own measured fundamental. `f0` is the grader's pitch estimate for the signal; when
    `named_hz` (the named note's fundamental) is given the refusal says both, since the estimate of a signal that has locked
    onto a parasitic line is not the note's pitch and a reader takes "the fundamental near X Hz" for the note's.

    A pitched note carries its fundamental within 50 dB of its strongest spectral line (a bowed bass or a
    clarinet's even harmonics are weaker, not absent). A render that locks onto one high-order mode (the flute
    sounding 1558 Hz against a D4 name) has a strongest line 5 or more harmonic numbers above anything at the
    fundamental, so there is no note to compare, whatever the harmonic-sum estimator was able to place.
    """
    t0, t1 = (0.05, 0.6) if kind == "decaying" else (0.15, 1.5)
    seg = y[int(t0 * SR):int(t1 * SR)]
    if len(seg) < SR // 10:
        seg = y
    n = 1 << 18
    A = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    fr = np.fft.rfftfreq(n, 1 / SR)
    band = (fr > 50.0) & (fr < 10000.0)
    top = float(A[band].max())
    near = (fr > f0 * 0.98) & (fr < f0 * 1.02)
    lvl = 20 * math.log10(float(A[near].max()) / top + 1e-12)
    if lvl < FUNDAMENTAL_FLOOR_DB:
        f_top = float(fr[band][int(np.argmax(A[band]))])
        if named_hz is None:
            raise GraderRefusalError(f"IRPDECOMP_NOT_THE_NAMED_NOTE: {label or 'signal'}: the strongest spectral line is {f_top:.0f} Hz "
                                     f"and there is nothing at the fundamental near {f0:.1f} Hz ({lvl:.0f} dB re that line)")
        raise GraderRefusalError(f"IRPDECOMP_NOT_THE_NAMED_NOTE: {label or 'signal'}: the named note's fundamental is {named_hz:.1f} Hz; the "
                                 f"strongest spectral line is {f_top:.0f} Hz, the grader's pitch estimate for it is {f0:.1f} Hz, and there is "
                                 f"nothing at that estimate ({lvl:.0f} dB re the strongest line)")


def lowpass(x, cap_hz):
    """Raised-cosine FFT low-pass: unity below 0.8 cap, zero above cap. Used when a render is valid only up to a band
    (a receiver admitted to ka <= 20, say): the same filter goes on the render, the recording and every ruler note,
    so the grade says nothing about what the render does not model."""
    x = np.asarray(x, dtype=np.float64)
    n = 1 << int(np.ceil(np.log2(len(x) + SR // 2)))
    X = np.fft.rfft(x, n)
    f = np.fft.rfftfreq(n, 1 / SR)
    g = np.clip((cap_hz - f) / (0.2 * cap_hz), 0.0, 1.0)
    return np.fft.irfft(X * (0.5 - 0.5 * np.cos(np.pi * g)), n)[: len(x)]


def band_limit(x, band_hz):
    """`x` with everything above `band_hz` removed: the FFT bins at or below the band are untouched, the ones above it are zeroed. `lowpass` leaves a signal with nothing above its cap, but the cut
    that alignment makes (and any floor added after the filter) splatters back above it; a signal that is valid only below a band is analysed as the band-limited signal it is."""
    x = np.asarray(x, dtype=np.float64)
    X = np.fft.rfft(x)
    X[np.fft.rfftfreq(len(x), 1 / SR) > band_hz] = 0.0
    return np.fft.irfft(X, len(x))


def cepstral_envelope(P_db, freqs, f0, grid):
    """Smooth spectral envelope [dB] of the mean sounding spectrum, liftered below 0.6/f0, read on `grid` [Hz]."""
    n = (len(freqs) - 1) * 2
    c = np.fft.irfft(P_db, n)
    mc = max(4, int(0.6 / max(f0, 20.0) * SR))
    w = np.zeros(n)
    w[:mc] = 0.5 + 0.5 * np.cos(np.pi * np.arange(mc) / mc)
    w[n - mc + 1:] = w[1:mc][::-1]
    env = np.fft.rfft(c * w).real
    return np.interp(grid, freqs, env)


def modal_partials(y, f0, P, f, n_modes=N_PARTIALS):
    """Strongest spectral peaks of the first 0.6 s, for bars and plates whose modes are not integer multiples: the
    grader's descriptors.modal_lines, the same lines the note's HNR masks (instrgrade-7)."""
    return modal_lines(y, f0, sr=SR, n_modes=n_modes, f_hi=F_HI)


# ------------------------------------------------------------------------------------------- one note
def flux_cells(S, sf):
    """The cells the spectral flux is made of, for an STFT map `S` [dB] with bin frequencies `sf`: (positive dB step between
    consecutive frames, whether the step is live, the rows of `S` that are in F_LO..F_HI). A step is live when the louder of
    its two cells is within SHOW_DB of the map's peak."""
    m = (sf > F_LO) & (sf < F_HI)
    X = S[m]
    live = np.maximum(X[:, 1:], X[:, :-1]) > X.max() - SHOW_DB
    return np.where(live, np.maximum(np.diff(X, axis=1), 0.0), 0.0), live, m


def flux_curve(S, sf):
    """Spectral flux [dB] per frame (0 for the first): the RMS over the live cells of the positive frame-to-frame dB step."""
    pos, live, _ = flux_cells(S, sf)
    return np.concatenate([[0.0], np.sqrt(np.sum(pos ** 2, axis=0) / np.maximum(live.sum(axis=0), 1))])


def _level_window(y, kind):
    """Aligned attack for decaying notes and steady portion for sustained notes."""
    w0, w1 = (0.0, 0.3) if kind == "decaying" else (0.1, 0.8)
    return y[int(w0 * SR):int(w1 * SR)]


def match_level_db(y, kind):
    """Mean power in the level window, in dB relative to full scale."""
    seg = _level_window(y, kind)
    return float(10 * np.log10(np.mean(seg * seg) + 1e-18)) if len(seg) else float("nan")


def recording_gain_db(reference, candidate, kind):
    """Match actual signal levels before adding the floor. A display floor cannot supply a gain."""
    from chain import ChainError

    def level(y, side):
        seg = _level_window(y, kind)
        if not len(seg):
            raise ChainError(f"IRPCHAIN_TOO_SHORT: no {side} samples in the level window")
        peak = float(np.max(np.abs(seg)))
        if not math.isfinite(peak):
            raise ChainError(f"IRPCHAIN_NONFINITE: invalid {side} level window")
        if peak == 0:
            raise ChainError(f"IRPCHAIN_SILENT: silent {side} level window")
        return 20 * math.log10(peak) + 10 * math.log10(float(np.mean((seg / peak) ** 2)))

    return level(reference, "reference") - level(candidate, "candidate")


def strike_tail(y, floor_db):
    """Explorer's 300–350 ms block relative to the loudest of seven aligned 50 ms blocks.

    Read the filtered cut before trimming to the shared map length. As in descriptors.windows,
    a block at or below floor + 3 dB gives only a detection limit, never a fitted level.
    """
    block = SR // 20
    if len(y) < 7 * block:
        return None, "truncated", None
    if not real_number(floor_db):
        return None, "unknown floor", None
    power = np.mean(np.square(y[:7 * block].reshape(7, block), dtype=np.float64), axis=1)
    peak = float(power.max())
    threshold = 10 ** ((floor_db + 3.0) / 10)
    if peak <= threshold:
        return None, "peak below floor", None
    if power[-1] <= threshold:
        return None, "below floor", 10 * math.log10(threshold / peak)
    return 10 * math.log10(power[-1] / peak), None, None


class Note:
    """Everything the decomposition needs from one aligned signal, computed once."""

    def __init__(self, y, f0_hz, kind="sustained", inharmonic=False, label="", info=None, max_cents=50.0, band_hz=None,
                 *, comparison_samples=None):
        full = y
        y = y[:comparison_samples]
        if band_hz:
            y = band_limit(y, band_hz)
        if kind == "decaying":
            if band_hz:
                full = y if len(y) == len(full) else band_limit(full, band_hz)
            self.tail_db, self.tail_reason, self.tail_limit_db = strike_tail(full, (info or {}).get("floor_db"))
        self.y, self.kind, self.inharmonic, self.label, self.info = y, kind, inharmonic, label, info or {}
        self.band_hz = band_hz  # the band this signal was low-passed at (a render valid only below it), or None: nothing above it is signal
        self.f0_hint = f0_hz
        self.dur = len(y) / SR
        w0, w1 = (0.0, 0.3) if kind == "decaying" else (0.1, 0.8)
        self.match_window = [w0, min(w1, self.dur)]
        self.level_db = match_level_db(y, kind)
        f0_m = None if inharmonic else f0_comb(y, f0_hz, kind, 400.0)
        self.desc = describe(y, kind, f0_hz, inharmonic=inharmonic, _skip_q3_heavy=True, f0_override=f0_m)
        if self.desc is None:
            raise GraderRefusalError(f"IRPDECOMP_NO_PITCH: {label or 'signal'} has no pitch near {f0_hz:.1f} Hz")
        self.f0 = float(self.desc["f0"])
        off_c = 1200 * math.log2(self.f0 / f0_hz)
        if abs(off_c) > max_cents:
            raise GraderRefusalError(f"IRPDECOMP_PITCH_MISMATCH: {label or 'signal'} measures {off_c:+.0f} cents from the named note")
        if not inharmonic:
            check_fundamental(y, self.f0, kind, label, f0_hz)
        n = 8192 if self.f0 < 80 else 4096
        self.S, self.sf = stft_db(y, n)
        self.C, self.cf = cwt_db(y)
        # only frames whose whole window lies inside the signal: the zero-padded tail splatters
        self.frames = min(self.S.shape[1], self.C.shape[1], max(1, (len(y) - n // 2) // HOP))
        self.S, self.C = self.S[:, : self.frames], self.C[:, : self.frames]
        self.t = np.arange(self.frames) * HOP / SR
        self._curves()
        self._partials()
        grid = 100 * 2 ** (np.arange(0, int(6 * math.log2(12000 / 100)) + 1) / 6)
        ok = self.rms_db[: self.S.shape[1]] > self.rms_db.max() - 30
        mean_db = 10 * np.log10(np.mean(10 ** (self.S[:, : len(ok)][:, ok] / 10), axis=1) + 1e-20) if ok.any() else self.S[:, 0]
        self.env_grid, self.env_db = grid, cepstral_envelope(mean_db, self.sf, self.f0, grid)
        self.mean_db = mean_db

    def _partials(self):
        d = self.desc
        if self.inharmonic:
            modes = modal_partials(self.y, self.f0, self.S, self.sf)
            self.ratios = np.array([m / self.f0 for m in modes])
            self.pf = np.array(modes)
            tr = []
            for m in modes:
                sel = np.abs(self.sf - m) <= max(0.02 * m, 3 * (self.sf[1] - self.sf[0]))
                tr.append(10 * np.log10(np.sum(10 ** (self.S[sel][:, : self.frames] / 10), axis=0) + 1e-20))
            self.pl = np.array(tr).reshape(len(modes), self.frames)
            self.pk = np.arange(1, len(modes) + 1)
            tot = 10 * np.log10(np.mean(10 ** (self.rms_db[self.sound] / 10)) + 1e-20)
            self.pmean = np.array([10 * np.log10(np.mean(10 ** (p[self.sound] / 10)) + 1e-20) for p in self.pl]) - tot
            self.pdev = np.zeros(len(modes))
            self.pfreq_t = [np.full(self.frames, m) for m in modes]
            self.decay = np.array([_decay_db_s(self.t, p) for p in self.pl]) if self.kind == "decaying" else None
            self.strong = np.ones(len(modes), bool)
            self.B, self.B_fitted = float(d["inharmonicity_B"]), True
            return
        t0, t1 = d["windows"]["sustain"]
        ps = track_partials(self.y, self.f0, kmax=min(40, int(15000 // self.f0)), fit_inharmonicity=True, t_window=(t0, t1), f0_fixed=self.f0)
        self.pk = np.array([p.k for p in ps], int)
        self.pf = np.array([p.mean_f_hz for p in ps])
        self.pmean = np.array([p.mean_level_db for p in ps])
        self.ratios = self.pf / self.f0
        self.pl = np.array([np.interp(self.t, p.t_s, p.level_db) for p in ps]).reshape(len(ps), self.frames)
        self.pdev = 1200 * np.log2(self.pf / (self.pk * self.f0)) if len(ps) else np.array([])
        self.pfreq_t = [np.interp(self.t, p.t_s, p.f_hz) for p in ps]
        self.decay = np.array([_decay_db_s(self.t, self.pl[i]) for i in range(len(ps))]) if self.kind == "decaying" else None
        # A partial's frequency is a measurement only if the partial is there: within STRONG_DB of the strongest. Below
        # that the tracker is reporting whichever noise peak lies in its search window (a render with two real
        # partials has "partials" 4-12 at -60 to -90 dB), and a stiff-string fit or a frequency gap built on them is
        # an artifact. B is fitted on the strong partials only, with f0 free: a note whose pitch has not settled has
        # every partial offset together from the measured f0, and a fit that holds f0 would call that stiffness.
        # With fewer than three strong partials there is nothing to fit: B stays 0 for the callers that need a number, and
        # B_fitted is False, so no comparison takes that 0 for a measurement.
        self.strong = self.pmean > self.pmean.max() - STRONG_DB if len(self.pmean) else np.zeros(0, bool)
        self.B_fitted = bool(self.strong.sum() >= 3)
        if self.B_fitted:
            w = 10 ** ((self.pmean[self.strong] - self.pmean.max()) / 20.0)
            self.B = float(fit_stiff_string_law(self.pk[self.strong].astype(float), self.pf[self.strong], w)[1])
        else:
            self.B = 0.0

    def _curves(self):
        S = self.S[:, : self.frames].astype(np.float64)
        band = (self.sf > 80) & (self.sf < 10000)
        P = 10 ** (S[band] / 10)
        fb = self.sf[band][:, None]
        tot = P.sum(axis=0)
        self.rms_db = 10 * np.log10(np.sum(10 ** (S / 10), axis=0) + 1e-20)
        sound = self.rms_db > self.rms_db.max() - 40
        self.sound = sound
        self.centroid_hz = np.where(sound, (fb * P).sum(axis=0) / (tot + 1e-30), np.nan)
        self.flux_db = flux_curve(S, self.sf)

    def scalars(self):
        d = self.desc
        out = dict(f0_hz=self.f0, inharmonicity_B=self.B if self.B_fitted else None, odd_even_db=d["odd_even_db"], hnr_db=d["hnr_db"],
                   attack_ms=_attack_ms(d), centroid_rel=d["centroid_rel"], hi_share_db=d["hi_share_db"],
                   f0_sd_cents=d["f0_sd_cents"], level_db=self.level_db, duration_s=self.dur,
                   mean_centroid_hz=float(np.nanmean(self.centroid_hz)) if self.sound.any() else None,
                   mean_flux_db=float(np.mean(self.flux_db[self.sound])) if self.sound.any() else None)
        for k in ("decay_db_s", "slope1_db_s", "slope2_db_s", "knee_s"):
            if k in d:
                out[k] = d[k]
        dec = [v for v in (self.decay[:6] if self.decay is not None else []) if np.isfinite(v)]
        out["decay_med_db_s"] = float(np.median(dec)) if dec else None
        if self.kind == "decaying":
            out["tail_db"] = self.tail_db
        return out


def _decay_db_s(t, lvl):
    i = int(np.argmax(lvl))
    sel = np.arange(i, len(lvl))
    sel = sel[lvl[sel] > lvl[i] - 50]
    return float(np.polyfit(t[sel], lvl[sel], 1)[0]) if len(sel) >= 6 else float("nan")


# The high-pass of an unvoiced pair: the corner highpass() gives every note of 100 Hz and up (f1 = min(50, f0 / 2) = 50 Hz, f0 = 0.6 f1),
# fixed, since a noise has no pitch to set it by.
UNVOICED_HP_HZ = (30.0, 50.0)


def unvoiced_highpass(x):
    return highpass(x, f0=UNVOICED_HP_HZ[0], f1=UNVOICED_HP_HZ[1])


def spl_db(level_db, full_scale_pa):
    """dB re 20 uPa of a mean power `level_db` [dB re full scale], given the pressure of full scale; None without a declared scale."""
    return None if full_scale_pa is None else level_db + 20 * math.log10(float(full_scale_pa) / 20e-6)


class UnvoicedNote(Note):
    """What an unvoiced pair compares, from one high-passed, cut signal with no pitch: no f0, no partials, no onset.

    The maps, the centroid and flux curves and the band envelope are the voiced Note's own code; the STFT is the 4096-point one
    every note of 80 Hz and up gets. Read over the whole segment, which is steady (a noise cut from inside a blow): the level is
    the mean power over all of it, the third-octave bands come from one spectrum of all of it, and the cepstral envelope is
    liftered at cepstral_envelope's own floor (0.6 / 20 Hz = 30 ms), since there is no period to lifter below."""

    def __init__(self, y, label="", full_scale_pa=None, band_hz=None):
        if full_scale_pa is not None and not (real_number(full_scale_pa) and full_scale_pa > 0):
            raise GraderRefusalError(f"IRPDECOMP_UNVOICED_SCALE: {label or 'signal'}: full_scale_pa must be finite positive pascals, not {full_scale_pa!r}")
        if band_hz:
            y = band_limit(y, band_hz)
        self.y, self.kind, self.inharmonic, self.label, self.info = y, "unvoiced", False, label, {}
        self.band_hz, self.f0_hint, self.f0, self.desc = band_hz, None, None, None
        self.dur = len(y) / SR
        self.match_window = [0.0, self.dur]
        self.level_db = float(10 * np.log10(np.mean(y * y) + 1e-18)) if len(y) else float("nan")
        self.full_scale_pa = full_scale_pa
        self.spl_db = spl_db(self.level_db, full_scale_pa)
        n = 4096
        self.S, self.sf = stft_db(y, n)
        self.C, self.cf = cwt_db(y)
        self.frames = min(self.S.shape[1], self.C.shape[1], max(1, (len(y) - n // 2) // HOP))
        self.S, self.C = self.S[:, : self.frames], self.C[:, : self.frames]
        self.t = np.arange(self.frames) * HOP / SR
        self._curves()
        if not self.sound.any() or not np.isfinite(self.level_db) or self.level_db < -120.0:
            raise GraderRefusalError(f"IRPDECOMP_NO_SIGNAL: {label or 'signal'} is silent")
        f, s = spectrum(y, 0.0, self.dur)
        self.bands_db = third_octave_bands(f, s, s[(f > 25) & (f < 16000)].sum() + 1e-30)
        grid = 100 * 2 ** (np.arange(0, int(6 * math.log2(12000 / 100)) + 1) / 6)
        ok = self.rms_db[: self.S.shape[1]] > self.rms_db.max() - 30
        mean_db = 10 * np.log10(np.mean(10 ** (self.S[:, : len(ok)][:, ok] / 10), axis=1) + 1e-20)
        self.env_grid, self.env_db = grid, cepstral_envelope(mean_db, self.sf, 0.0, grid)  # f0 0: the lifter falls to the function's 20 Hz floor
        self.mean_db = mean_db
        self.pk, self.pf, self.pmean, self.strong, self.decay = np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0, bool), None

    def scalars(self):
        return dict(level_db=self.level_db, spl_db=self.spl_db, duration_s=self.dur,
                    mean_centroid_hz=float(np.nanmean(self.centroid_hz)) if self.sound.any() else None,
                    mean_flux_db=float(np.mean(self.flux_db[self.sound])) if self.sound.any() else None)


# --------------------------------------------------------------------------------------- the gaps
ALL_CATS = ("other_dynamic", "other_take", "neighbour")
B_RESOLUTION = 0.2  # B x 1e-4: smaller differences are inside the stiff-string fit's own scatter
SAME_NOTE = ("other_dynamic", "other_take")  # a neighbouring note is not a spread of THIS note's pitch-absolute measures
REPEAT_ONLY = BAR_INSTRUMENTS | {"kit", "tin-whistle"}
# Instruments whose partials are not a harmonic series: their pitch is their strongest line and no harmonic comb or
# fundamental check is applied. A struck membrane's modes are Bessel-function zeros, not integer multiples (MB 27665): the
# timpani, and the kit's drums (its cymbals and hi-hats are graded unvoiced).
INHARMONIC = ("xylophone", "marimba", "vibraphone", "timpani", "kit")


def _m(label, unit, gap_unit, note, cats=ALL_CATS, value=None, scale=1.0):
    return dict(label=label, unit=unit, gap_unit=gap_unit, note=note, cats=cats, value=value, scale=scale)


METRICS = OrderedDict([
    ("spec_db", _m("Spectral distance (grader)", "dB", "dB", "instrgrade spec_db: the RMS of the third-octave envelope gap and the harmonic-level gap.")),
    ("env_db", _m("Third-octave band envelope", "dB", "dB", "RMS gap of the mean spectrum in third-octave bands, relative to the total.")),
    ("harm_db", _m("Harmonic level pattern", "dB", "dB", "RMS gap of the tracked partials' mean levels, relative to the total.")),
    ("stft_lsd_db", _m("Spectrogram difference", "dB", "dB", "RMS dB difference of the two STFT maps over cells within 60 dB of the reference peak; onsets aligned, loudness matched.", SAME_NOTE)),
    ("cwt_lsd_db", _m("Scalogram difference", "dB", "dB", "RMS dB difference of the two Morlet scalograms over cells within 60 dB of the reference peak.", SAME_NOTE)),
    ("cepstral_env_db", _m("Spectral envelope (cepstral)", "dB", "dB", "RMS dB gap of the cepstrally smoothed mean spectra, liftered below 0.6/f0, 100 Hz to 12 kHz (to the band a render is valid up to, if it has one: a signal with a band is band-limited to it first).")),
    ("partial_traj_db", _m("Partial level trajectories", "dB", "dB", "Median over the first eight partials of the RMS difference of their level-versus-time curves with the mean removed.")),
    ("partial_freq_cents", _m("Partial frequencies", "cents", "cents", "RMS over partials of the difference in frequency deviation from the harmonic series (stretch, inharmonicity).")),
    ("f0_cents", _m("Fundamental frequency", "Hz", "cents", "Distance in cents between the two fitted fundamentals.", SAME_NOTE, "f0_hz")),
    ("inharmonicity_B", _m("Inharmonicity B", "B x 1e-4", "B x 1e-4", "Stiff-string law f_k = k f0 sqrt(1 + B k^2) fitted to the partials within 40 dB of the strongest; shown in units of 1e-4. Not measured with fewer than three of them.", ALL_CATS, "inharmonicity_B", 1e4)),
    ("odd_even_db", _m("Odd/even balance", "dB", "dB", "Level of the odd partials (3, 5, 7, 9) against the even ones (2-10).", ALL_CATS, "odd_even_db")),
    ("hnr_db", _m("Harmonics-to-noise", "dB", "dB", "Energy within 14 Hz of every harmonic against the energy between them, 80 Hz to 10 kHz, with the pitch held steady first, so vibrato and drift count as the tone.", ALL_CATS, "hnr_db")),
    ("attack_log2", _m("Attack time 10-90%", "ms", "octaves of time", "Time for the 5 ms RMS envelope to rise from 10% to 90% of its steady (or peak) level; the gap is log2 of the ratio. Not measured when the segment starts past the 90% point.", ALL_CATS, "attack_ms")),
    ("decay_db_s", _m("Partial decay rate", "dB/s", "dB/s", "Median over the first partials of the level slope after each partial's peak (decaying notes only).", ALL_CATS, "decay_med_db_s")),
    ("tail_db", _m("Level at 300–350 ms", "dB", "dB", "RMS relative to the loudest of the first seven aligned 50 ms blocks. "
                   "A block within 3 dB of the noise floor gives only a limit.", SAME_NOTE, "tail_db")),
    ("centroid_st", _m("Spectral centroid over time", "Hz", "semitones", "RMS over time of 12 log2(centroid ratio), sounding frames, 80 Hz to 10 kHz.", ALL_CATS, "mean_centroid_hz")),
    ("flux_db", _m("Spectral flux over time", "dB", "dB", "RMS over time of the difference in positive frame-to-frame spectral change.", ALL_CATS, "mean_flux_db")),
])


def _map_gap(A, B, fa, fb, off):
    """RMS dB difference over cells that count in either map, plus the signed mean (A - B)."""
    A, fa, B, fb = _unify(A, fa, B, fb)
    nf = min(A.shape[1], B.shape[1])
    A, B = A[:, :nf].astype(np.float64) + off, B[:, :nf].astype(np.float64)
    m = (fa > F_LO) & (fa < F_HI)
    A, B = A[m], B[m]
    live = np.maximum(A, B) > B.max() - SHOW_DB
    if not live.any():
        return float("nan"), float("nan")
    d = np.clip(A - B, -SHOW_DB, SHOW_DB)[live]
    return float(np.sqrt(np.mean(d * d))), float(np.mean(d))


def _halve(M):
    """Average a spectrogram's bin pairs in power: an 8192-point map onto the 4096-point grid."""
    n = (M.shape[0] - 1) // 2
    p = 10 ** (M.astype(np.float64) / 10)
    return (10 * np.log10(np.concatenate([(p[0:2 * n:2] + p[1:2 * n:2]) / 2, p[-1:]]) + 1e-20)).astype(np.float32)


def _unify(ma, fa, mb, fb):
    """Put two maps on one frequency grid (the coarser), and return them with that grid."""
    if ma.shape[0] > mb.shape[0]:
        ma, fa = _halve(ma), fb
    elif mb.shape[0] > ma.shape[0]:
        mb, fb = _halve(mb), fa
    return ma, fa, mb, fb


def _partial_match(a, b):
    """Index pairs (ia, ib) of partials present in both: same integer k, or the nearest mode ratio within 4%."""
    if a.inharmonic or b.inharmonic:
        pairs = []
        for i, r in enumerate(a.ratios):
            if not len(b.ratios):
                break
            j = int(np.argmin(np.abs(b.ratios - r)))
            if abs(b.ratios[j] / r - 1) < 0.04:
                pairs.append((i, j))
        return pairs
    kb = {int(k): j for j, k in enumerate(b.pk)}
    return [(i, kb[int(k)]) for i, k in enumerate(a.pk) if int(k) in kb]


def _attack_ms(desc):
    """The 10-90% attack, or None when the sound is already past 90% of its level where the segment starts: describe() then
    finds both crossings at the first sample and returns 0, which is no attack time (the 5 ms window alone takes 4 ms to rise)."""
    return desc["attack_ms"] if desc["attack_ms"] > 0 else None


def compare(a: Note, b: Note):
    """Gaps between candidate `a` and reference `b` for every metric: {id: (gap >= 0 | None, signed a - b | None)}.

    Loudness: a's absolute levels are moved to b's by the difference of their match-window levels.
    """
    off = b.level_db - a.level_db
    g = {}
    dist = distance(a.desc, b.desc)
    for k in ("spec_db", "env_db", "harm_db"):
        g[k] = (dist[k], None)
    g["stft_lsd_db"] = _map_gap(a.S, b.S, a.sf, b.sf, off)
    g["cwt_lsd_db"] = _map_gap(a.C, b.C, a.cf, b.cf, off)
    de = a.env_db + off - b.env_db
    # Above the band a signal was low-passed at there is nothing but a floor, and the dB of a floor is not a spectrum. The envelope is read from 100 Hz to 12 kHz; with a declared band the
    # gap is taken up to that band, signal and ruler alike (and the Note has already been band-limited to it, so what the smoothing carries across the band edge is the same on both sides).
    bands = [x for x in (a.band_hz, b.band_hz) if x]
    if bands:
        inb = a.env_grid <= min(bands)
        if inb.any():
            de = de[inb]
    g["cepstral_env_db"] = (float(np.sqrt(np.mean(de * de))), float(np.mean(de)))
    pairs = _partial_match(a, b)
    nf = min(a.frames, b.frames)
    traj, cents = [], []
    for ia, ib in pairs[:N_PARTIALS]:
        la, lb = a.pl[ia, :nf] + off, b.pl[ib, :nf]
        live = np.maximum(la, lb) > max(la.max(), lb.max()) - 40
        if ia < 8 and live.sum() >= 5 and b.pmean[ib] > b.pmean.max() - 50:
            d = (la[live] - la[live].mean()) - (lb[live] - lb[live].mean())
            traj.append(float(np.sqrt(np.mean(d * d))))
        if a.strong[ia] and b.strong[ib]:
            cents.append(1200 * math.log2(a.ratios[ia] / b.ratios[ib]) if (a.inharmonic or b.inharmonic) else float(a.pdev[ia] - b.pdev[ib]))
    g["partial_traj_db"] = (float(np.median(traj)) if traj else None, None)
    g["partial_freq_cents"] = (float(np.sqrt(np.mean(np.square(cents)))) if cents else None, float(np.mean(cents)) if cents else None)
    sc = 1200 * math.log2(a.f0 / b.f0)
    g["f0_cents"] = (abs(sc), sc)
    g["inharmonicity_B"] = (abs(a.B - b.B), a.B - b.B) if a.B_fitted and b.B_fitted else (None, None)
    for k in ("odd_even_db", "hnr_db"):
        g[k] = (abs(a.desc[k] - b.desc[k]), a.desc[k] - b.desc[k])
    ta, tb = _attack_ms(a.desc), _attack_ms(b.desc)
    r = math.log2(ta / tb) if ta and tb else None
    g["attack_log2"] = (abs(r) if r is not None else None, r)
    dd = ([a.decay[i] - b.decay[j] for i, j in pairs[:6] if np.isfinite(a.decay[i]) and np.isfinite(b.decay[j])]
          if a.decay is not None and b.decay is not None else [])
    g["decay_db_s"] = (float(np.median(np.abs(dd))), float(np.median(dd))) if dd else (None, None)
    if a.kind == b.kind == "decaying":
        delta = a.tail_db - b.tail_db if a.tail_db is not None and b.tail_db is not None else None
        g["tail_db"] = (abs(delta) if delta is not None else None, delta)
    both = a.sound[:nf] & b.sound[:nf]
    if both.sum() >= 5:
        cs = 12 * np.log2(a.centroid_hz[:nf][both] / b.centroid_hz[:nf][both])
        fl = a.flux_db[:nf][both] - b.flux_db[:nf][both]
        g["centroid_st"] = (float(np.sqrt(np.mean(cs * cs))), float(np.mean(cs)))
        g["flux_db"] = (float(np.sqrt(np.mean(fl * fl))), float(np.mean(fl)))
    else:
        g["centroid_st"] = g["flux_db"] = (None, None)
    return {k: ((v[0] if v[0] is not None and math.isfinite(v[0]) else None), v[1]) for k, v in g.items()}


# The measures an unvoiced pair does not compute, and why. Those that need a pitch read "unvoiced". spec_db is one: it is the RMS of
# the band-envelope gap and the harmonic-level gap, and with no harmonics distance() returns env_db x sqrt(2), the band envelope
# counted a second time. The attack is timed from an onset, and an unvoiced segment is cut from inside a steady blow and has none.
UNVOICED_NA = OrderedDict([(k, "unvoiced") for k in ("spec_db", "harm_db", "partial_traj_db", "partial_freq_cents", "f0_cents", "inharmonicity_B",
                                                     "odd_even_db", "hnr_db")] + [("attack_log2", "no onset")])
UNVOICED_NOTES = {
    "env_db": "RMS gap of the mean spectrum in third-octave bands, relative to the total, read from one spectrum of the whole segment.",
    "cepstral_env_db": "RMS dB gap of the cepstrally smoothed mean spectra, 100 Hz to 12 kHz (to the band a render is valid up to, if it has one). "
                       "With no pitch the lifter is cepstral_envelope's own floor, 0.6 / 20 Hz = 30 ms, where a voiced note's is 0.6 / f0.",
}
# Only an unvoiced pair compares absolute level, and only when both sides declare their full scale in pascals: a pitched pair is
# loudness-matched and holds no scale. A level ruler is another take at the same dynamic only: another dynamic differs in level by design.
LEVEL = ("level_db", _m("Sound pressure level", "dB re 20 uPa", "dB", "Mean power over the analysed segment after the 50 Hz high-pass, in dB re 20 uPa "
                        "from each side's declared full scale (the library entry's full_scale_pa, the render's --full-scale-pa).", ("other_take",), "spl_db"))


def compare_unvoiced(a: UnvoicedNote, b: UnvoicedNote):
    """Gaps between unvoiced candidate `a` and reference `b` over the measures that need no pitch, each computed as compare()
    computes it: {id: (gap >= 0 | None, signed a - b | None)}. a's levels are moved to b's by the difference of their mean powers."""
    off = b.level_db - a.level_db
    g = {"env_db": (rms_gap(a.bands_db, b.bands_db), None),
         "stft_lsd_db": _map_gap(a.S, b.S, a.sf, b.sf, off), "cwt_lsd_db": _map_gap(a.C, b.C, a.cf, b.cf, off)}
    de = a.env_db + off - b.env_db
    bands = [x for x in (a.band_hz, b.band_hz) if x]
    if bands:
        inb = a.env_grid <= min(bands)
        if inb.any():
            de = de[inb]
    g["cepstral_env_db"] = (float(np.sqrt(np.mean(de * de))), float(np.mean(de)))
    nf = min(a.frames, b.frames)
    both = a.sound[:nf] & b.sound[:nf]
    if both.sum() >= 5:
        cs = 12 * np.log2(a.centroid_hz[:nf][both] / b.centroid_hz[:nf][both])
        fl = a.flux_db[:nf][both] - b.flux_db[:nf][both]
        g["centroid_st"] = (float(np.sqrt(np.mean(cs * cs))), float(np.mean(cs)))
        g["flux_db"] = (float(np.sqrt(np.mean(fl * fl))), float(np.mean(fl)))
    else:
        g["centroid_st"] = g["flux_db"] = (None, None)
    if a.spl_db is not None and b.spl_db is not None:
        g["level_db"] = (abs(a.spl_db - b.spl_db), a.spl_db - b.spl_db)
    return {k: ((v[0] if v[0] is not None and math.isfinite(v[0]) else None), v[1]) for k, v in g.items()}


def unvoiced_metric_rows(gaps, real: UnvoicedNote, ours: UnvoicedNote, ruler, *, strict_categories=SAME_NOTE):
    """metric_rows for an unvoiced pair: METRICS in order, a not_applicable row (no gap, no ruler, counted nowhere) for each
    measure in UNVOICED_NA, no decay row (a steady segment, as for any sustained note), and the level row when both sides declare
    a full scale. There are no neighbouring notes. For kit strokes only repeats enter the strict ruler."""
    rs, rv = real.scalars(), ours.scalars()
    rows = []
    for mid, spec in list(METRICS.items()) + ([LEVEL] if "level_db" in gaps else []):
        if mid in ("decay_db_s", "tail_db"):
            continue
        base = dict(id=mid, label=spec["label"], unit=spec["unit"], gap_unit=spec["gap_unit"])
        if mid in UNVOICED_NA:
            why = "this measure needs a pitch and the recording has none" if UNVOICED_NA[mid] == "unvoiced" else "the segment is cut from inside a steady blow and has no onset to time"
            if mid == "spec_db":
                why = "with no harmonic levels the grader's spectral distance is the band envelope gap times sqrt(2), which would count the band envelope twice"
            rows.append(dict(base, real=None, ours=None, gap=None, signed_gap=None, ruler=[], ruler_strict=[], inside_loose=None, inside_strict=None,
                             other_instruments_and_articulations=[], not_applicable=UNVOICED_NA[mid], note=f'{spec["note"]} Not applicable: {why}.'))
            continue
        key, k = spec["value"], spec["scale"]
        sc = lambda v: None if v is None else v * k  # noqa: E731
        ruler_rows = [dict(label=r["label"], value=r["gaps"][mid] * k) for c in spec["cats"] for r in ruler.get(c, []) if r["gaps"].get(mid) is not None]
        strict_rows = [dict(label=r["label"], value=r["gaps"][mid] * k) for c in spec["cats"] if c in strict_categories for r in ruler.get(c, [])
                       if r["gaps"].get(mid) is not None]
        gap = sc(gaps[mid][0])
        rows.append(dict(base, real=sc(rs.get(key)) if key else None, ours=sc(rv.get(key)) if key else None, gap=gap, signed_gap=sc(gaps[mid][1]),
                         ruler=ruler_rows, ruler_strict=strict_rows, inside_loose=_inside(gap, ruler_rows), inside_strict=_inside(gap, strict_rows),
                         other_instruments_and_articulations=[], note=UNVOICED_NOTES.get(mid, spec["note"])))
    return rows


# ------------------------------------------------------------------------------- reference access
FAMILY = {"clarinet": "clarinet", "altosax": "saxophone", "tenortrombone": "trombone", "doublebass": "double-bass"}
INST = {v: k for k, v in FAMILY.items()}
CANON_ART = ("", "novib", "arco")


def family_of(inst):
    return FAMILY.get(inst, inst)


def canon_art(arts):
    for a in CANON_ART:
        if a in arts:
            return a
    return sorted(arts)[0]


def real_number(v):
    """True for a finite int or float that is not a bool (JSON's true is not a number of pascals or seconds)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def known_kit_stroke(entry):
    # VCSL uses "not stated" for the dynamics of open hi-hats. Two missing
    # dynamics cannot establish that strokes were played equally.
    return all(isinstance(entry.get(k), str) and entry[k].strip().lower() not in ("", "unknown", "not stated")
               for k in ("art", "dyn"))


def unvoiced_entry_problem(e, lib_path):
    """The typed reason unvoiced library entry `e` cannot be graded, or None: no MIDI note; a file name; a segment of real
    seconds, 0 <= start < end; and the text labels the ruler and the pair read (name, inst, art, dyn)."""
    f = e.get("file")
    if e.get("note") is not None:
        return f"IRPDECOMP_UNVOICED_NOTE: {lib_path}: {f!r}: an entry marked unvoiced carries no MIDI note, and this one carries {e['note']!r}"
    if not (isinstance(f, str) and f):
        return f"IRPDECOMP_UNVOICED_ENTRY: {lib_path}: an unvoiced entry has no file name (file {f!r})"
    if not (real_number(e.get("start")) and real_number(e.get("end")) and 0 <= e["start"] < e["end"]):
        return (f"IRPDECOMP_UNVOICED_ENTRY: {lib_path}: {f}: its segment must be real seconds with 0 <= start < end, "
                f"not start {e.get('start')!r} and end {e.get('end')!r}")
    bad = [k for k in ("name", "inst", "art", "dyn") if not isinstance(e.get(k), str)]
    if bad:
        return f"IRPDECOMP_UNVOICED_ENTRY: {lib_path}: {f}: {', '.join(bad)} must be text (the ruler and the pair read them)"
    return None


def reference_key(e, band_hz=None):
    """One analysis of a recording. Keep exact cuts and bands even in saved feature keys."""
    fields = (e.get("note"), e.get("kind"), e["inst"], e["name"], e["dyn"], e.get("art"),
              *(e.get(k) for k in CONDITION_FIELDS), e.get("full_scale_pa"), band_hz)
    return f'{e["file"]}@{e.get("start")}..{e.get("end")}|' + json.dumps(fields, separators=(",", ":"))


def distinct_recordings(entries, digests, target=None):
    """Prefer the selected cut, then the longest disjoint cuts. Keep the library's control order."""
    entries = list(entries)
    target_key = reference_key(target) if target is not None else None

    def priority(i):
        # Descriptors can include NaNs that compare unequal after the worker round trip.
        e = entries[i]
        key = reference_key(e)
        return key != target_key, e["start"] - e["end"], key

    spans = {}
    skip = set()
    timed = (i for i, e in enumerate(entries) if "start" in e and "end" in e)
    for i in sorted(timed, key=priority):
        e = entries[i]
        used = spans.setdefault(digests[e["file"]], [])
        if any(e["start"] < b and a < e["end"] for a, b in used):
            skip.add(i)
        else:
            used.append((e["start"], e["end"]))
    return [e for i, e in enumerate(entries) if i not in skip]


class Refs:
    """Library entries and their audio: raw files cached, notes analysed on demand."""

    def __init__(self, lib_path, wav_dir, refs_json=None):
        try:
            self.lib = json.loads(Path(lib_path).read_text())
        except ValueError as e:  # text that is not JSON; a file that cannot be read stays an OSError, the run's own trouble
            raise ValueError(f"IRPDECOMP_LIBRARY_SHAPE: {lib_path} is not JSON ({e})") from None
        if not isinstance(self.lib, list) or not all(isinstance(e, dict) for e in self.lib):
            raise ValueError(f"IRPDECOMP_LIBRARY_SHAPE: {lib_path} is not a list of entry objects")
        # An entry marked unvoiced has no MIDI note (a fricative, a flow rig's noise). It is graded only by pair --unvoiced,
        # chosen by its file, and is kept out of `lib`, so no pitched note's lookup or ruler ever reads it. An unvoiced entry
        # that cannot be graded (it carries a note, or its file, segment or labels are unusable) is set aside with its typed
        # reason in `unvoiced_refused`: a pair that names it is refused with that reason, and the rest of the library serves.
        self.unvoiced, self.unvoiced_refused = [], []
        for e in self.lib:
            if e.get("unvoiced"):
                why = unvoiced_entry_problem(e, lib_path)
                if why:
                    self.unvoiced_refused.append((e["file"] if isinstance(e.get("file"), str) else None, why))
                else:
                    self.unvoiced.append(e)
        self.lib = [restore_conditions(e) for e in self.lib if not e.get("unvoiced")]
        self.wav_dir = Path(wav_dir)
        self.refs_json = refs_json  # the manifest: also where a recording chain finds its session (session_chain)
        self._chains = {}  # gap selection depends on this library's note spans
        self.meta, self.external = {}, None
        if refs_json:
            manifest = json.loads(Path(refs_json).read_text())
            self.external = manifest.get("external")  # a recording set that is not in references.json (VocalSet)
            foreign = sorted({e["licence"] for e in manifest["files"] if e.get("licence")} - {"uiowa-mis"})
            if foreign:  # a set under another licence cannot be graded without the attribution its licence requires
                missing = [k for k in ("name", "url", "licence", "licence_url", "credit") if not (self.external or {}).get(k)]
                if missing:
                    raise ValueError(f"IRPDECOMP_SOURCE_MISSING: {refs_json} lists recordings under {foreign} but its `external` block "
                                     f"lacks {missing}: a pair would carry no attribution, and the page refuses it")
            for e in manifest["files"]:
                self.meta[Path(e["path"]).stem.replace(" ", "")] = dict(
                    page=e["page"], chain=e["chain"], id=e["id"], name=Path(e["path"]).name,
                    source_sha256=e.get("sha256"), take_id=e.get("take_id"))
        self._raw, self._floor, self._notes = OrderedDict(), {}, OrderedDict()
        self.wav_sha256 = {}  # one recording per filename across all cuts and bands
        self._unvoiced_notes = OrderedDict()
        self.band_hz = None  # set per pair by run_pair: every signal read through this Refs is low-passed there

    def info_of(self, e):
        return self.meta.get(Path(e["file"]).stem, {})

    def page(self, e):
        return self.info_of(e).get("page")

    def raw(self, fname):
        key = (fname, self.band_hz)
        if key not in self._raw:
            path = self.wav_dir / fname
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if self.wav_sha256.setdefault(fname, digest) != digest:
                raise OSError(f"{fname}: reference audio changed during grading")
            x = decode_wav(data, path)[0]
            self._raw[key] = lowpass(x, self.band_hz) if self.band_hz else x
            while len(self._raw) > 8:
                self._raw.popitem(last=False)
        return self._raw[key]

    def aligned(self, e):
        """(aligned samples, alignment info) of library entry `e`, in the file's own time."""
        f0 = hz_of(e["note"])
        x = self.raw(e["file"])
        fkey = (e["file"], self.band_hz, floor_corner_hz(f0))  # the floor of a file is a function of the high-pass corner, so of f0 only below 100 Hz: keyed on the corner, not on whichever note asked first
        if fkey not in self._floor:
            self._floor[fkey] = floor_of_file(x, f0)
        a = max(0, int((e["start"] - 2.0) * SR))
        b = min(len(x), int(e["end"] * SR) + int(0.1 * SR))
        y, info = align(x[a:b], f0, self._floor[fkey], anchor_s=e["start"] - a / SR, at_start=(a == 0))
        info = dict(info, source_onset_s=a / SR + info["onset_s"], source_cut_start_s=a / SR + info["cut_start_s"])
        return y, info

    def note(self, e) -> Note:
        key = reference_key(e, self.band_hz)
        if key not in self._notes:
            y, info = self.aligned(e)
            self._notes[key] = Note(y, hz_of(e["note"]), e["kind"], e["inst"] in INHARMONIC, f'{e["file"]}@{e["name"]}.{e["dyn"]}', info, band_hz=self.band_hz)
            while len(self._notes) > 160:
                self._notes.popitem(last=False)
        return self._notes[key]

    def find(self, inst, midi, dyn=None, art=None):
        return [e for e in self.lib if e["inst"] == inst and e["note"] == midi and (dyn is None or e["dyn"] == dyn)
                and (art is None or e["art"] == art)]

    def another_take(self, e, t):
        if e["file"] == t["file"] or e["dyn"] != t["dyn"]:
            return False
        if t["inst"] not in REPEAT_ONLY:
            return True
        # A filename alone cannot distinguish two strikes. Reject a shared
        # source or take even if the other identifier changed on conversion.
        a, b = self.info_of(e), self.info_of(t)
        shared = [k for k in ("take_id", "source_sha256") if a.get(k) and b.get(k)]
        return bool(shared) and all(a[k] != b[k] for k in shared)

    def controls(self, t, entries):
        # Include the target while resolving overlap so its own cut cannot become a control.
        candidates = [t, *entries]
        sources = {e["file"]: self.info_of(e).get("source_sha256") or e["file"] for e in candidates}
        return distinct_recordings(candidates, sources, t)[1:]

    def ruler_set(self, t, max_each=4, max_instruments=8):
        """Real recordings to measure against target entry `t`, by kind of difference."""
        same = self.controls(t, (e for e in self.lib if same_condition(e, t) and e is not t
                                and (e["note"] == t["note"] or e["dyn"] == t["dyn"] and abs(e["note"] - t["note"]) in (1, 2))
                                and (e["inst"] != "kit" or known_kit_stroke(e))))

        def prefer(es):  # the same string and session first
            return sorted(es, key=lambda e: (e["sul"] != t["sul"], self.page(e) != self.page(t), e["file"] != t["file"], e["file"]))
        cats = OrderedDict()
        cats["other_dynamic"] = prefer([e for e in same if e["note"] == t["note"] and e["dyn"] != t["dyn"]])[:max_each]
        cats["other_take"] = prefer([e for e in same if e["note"] == t["note"] and self.another_take(e, t)])[:max_each]
        cats["neighbour"] = prefer([e for e in same if e["dyn"] == t["dyn"] and abs(e["note"] - t["note"]) in (1, 2)])[:max_each]
        # Keep alternate performances as context only. A different mallet on
        # the same stroke can be informative even when it cannot be a repeat.
        peers = [e for e in self.lib if e["inst"] == t["inst"] and e["kind"] == t["kind"]
                 and e["note"] == t["note"] and e["dyn"] == t["dyn"]]
        cats["other_articulation"] = [e for e in peers if e["art"] != t["art"]][:2]
        if t["inst"] in REPEAT_ONLY:
            cats["other_articulation"] += [
                e for e in peers if e["art"] == t["art"]
                and any(e.get(k) and t.get(k) and e[k] != t[k] for k in CONDITION_FIELDS)
            ][:2]
        best = {}
        for e in self.lib:
            if e["inst"] != t["inst"] and e["kind"] == t["kind"] and e["dyn"] == t["dyn"] and abs(e["note"] - t["note"]) <= 1:
                k = e["inst"] + e["art"]
                if k not in best or abs(e["note"] - t["note"]) < abs(best[k]["note"] - t["note"]):
                    best[k] = e
        cats["other_instrument"] = list(best.values())[:max_instruments]
        return cats

    @staticmethod
    def label(cat, e, t):
        sul = f' ({e["sul"]})' if e["sul"] and e["sul"] != t["sul"] else ""
        if cat == "other_dynamic":
            return f'{e["dyn"]} against {t["dyn"]}, same note{sul}'
        if cat == "other_take":
            return f'another recording of {t["name"]} {t["dyn"]}{sul or " (" + Path(e["file"]).stem + ")"}'
        if cat == "neighbour":
            return f'neighbouring note {e["name"]}, {e["dyn"]}'
        if cat == "other_articulation":
            def performance(entry):
                return " ".join([entry["art"] or "plain", *(entry[k] for k in CONDITION_FIELDS if entry.get(k))])
            return f'{performance(e)} against {performance(t)}'
        return f'{e["inst"]}{" " + e["art"] if e["art"] else ""} {e["name"]}'

    def ruler(self, t):
        """{category: [{label, with_, gaps: {metric: gap}}]} for target entry `t`: real recordings against real."""
        tn = self.note(t)
        out = OrderedDict()
        for cat, es in self.ruler_set(t).items():
            rows = []
            for e in es:
                try:
                    gp = compare(self.note(e), tn)
                except (OnsetMisaligned, GraderRefusalError, ValueError, IndexError, KeyError):
                    continue
                rows.append(dict(label=self.label(cat, e, t), with_=f'{e["file"]}@{e["name"]}.{e["dyn"]}', gaps={k: v[0] for k, v in gp.items()}))
            out[cat] = rows
        return out

    def unvoiced_segment(self, e):
        """The samples of unvoiced entry `e`: the whole file high-passed at the fixed unvoiced corner, then its library segment
        [start, end] (at most MAX_S). A noise has no onset to align on and no pitch to set a corner by, so nothing is detected."""
        x = self.raw(e["file"])
        a, b = int(round(e["start"] * SR)), int(round(e["end"] * SR))
        if not 0 <= a < b <= len(x):
            raise GraderRefusalError(f"IRPDECOMP_SEGMENT_OUTSIDE: {e['file']} lasts {len(x) / SR:.3f} s; its library segment is {e['start']}-{e['end']} s")
        return unvoiced_highpass(x)[a:min(b, a + int(MAX_S * SR))]

    def unvoiced_note(self, e):
        key = reference_key(e, self.band_hz)
        if key not in self._unvoiced_notes:
            self._unvoiced_notes[key] = UnvoicedNote(self.unvoiced_segment(e), f'{e["file"]}@{e["name"]}.{e["dyn"]}', e.get("full_scale_pa"), self.band_hz)
            while len(self._unvoiced_notes) > 16:
                self._unvoiced_notes.popitem(last=False)
        return self._unvoiced_notes[key]

    def unvoiced_ruler(self, t, max_each=4):
        """{category: [{label, with_, gaps}]} for unvoiced entry `t`: the other unvoiced recordings of the same sound (instrument,
        articulation and name), real against real. Kit dynamics are descriptive controls only."""
        tn = self.unvoiced_note(t)
        same = self.controls(t, (e for e in self.unvoiced if same_condition(e, t) and e["name"] == t["name"] and e is not t
                                and (e["inst"] != "kit" or known_kit_stroke(e))))
        cats = OrderedDict(other_dynamic=[e for e in same if e["dyn"] != t["dyn"]][:max_each],
                           other_take=[e for e in same if self.another_take(e, t)][:max_each])
        labels = dict(other_dynamic=lambda e: f'{e["dyn"]} against {t["dyn"]}, the same sound', other_take=lambda e: f'another recording of {t["name"]} {t["dyn"]} ({Path(e["file"]).stem})')
        out = OrderedDict()
        for cat, es in cats.items():
            rows = []
            for e in es:
                try:
                    gp = compare_unvoiced(self.unvoiced_note(e), tn)
                except (GraderRefusalError, ValueError, IndexError, KeyError):
                    continue
                rows.append(dict(label=labels[cat](e), with_=f'{e["file"]}@{e["name"]}.{e["dyn"]}', gaps={k: v[0] for k, v in gp.items()}))
            out[cat] = rows
        return out


# ------------------------------------------------------------------------------------------- images
_FALLBACK_LUTS = {
    "magma": np.array(
        [
            (0.0, 0, 0, 4),
            (0.25, 81, 18, 124),
            (0.50, 183, 55, 121),
            (0.75, 252, 137, 97),
            (1.0, 252, 253, 191),
        ],
        dtype=np.float64,
    ),
    "RdBu_r": np.array(
        [
            (0.0, 5, 48, 97),
            (0.25, 67, 147, 195),
            (0.50, 247, 247, 247),
            (0.75, 214, 96, 77),
            (1.0, 103, 0, 31),
        ],
        dtype=np.float64,
    ),
}


def _lut(name):
    try:
        from matplotlib import colormaps

        return (colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    except ModuleNotFoundError:
        stops = _FALLBACK_LUTS.get(name)
        if stops is None:
            gray = np.arange(256, dtype=np.uint8)
            return np.stack([gray, gray, gray], axis=1)
        x = np.linspace(0.0, 1.0, 256)
        rgb = np.column_stack([np.interp(x, stops[:, 0], stops[:, c]) for c in (1, 2, 3)])
        return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def log_rows(M, f, f_lo, f_hi, rows=360):
    """Resample a (bins x frames) dB map onto `rows` log-spaced frequencies, high frequency at row 0."""
    fr = f_lo * (f_hi / f_lo) ** (1 - np.arange(rows) / (rows - 1))
    i = np.clip(np.searchsorted(f, fr) - 1, 0, len(f) - 2)
    w = np.clip((fr - f[i]) / (f[i + 1] - f[i]), 0, 1)[:, None]
    return M[i] * (1 - w) + M[i + 1] * w


def save_map(rgb, path, width):
    from PIL import Image
    im = Image.fromarray(rgb).resize((width, rgb.shape[0]), Image.BILINEAR)
    im.save(path, "WEBP", quality=86, method=2)


def map_images(kind, real: Note, ours: Note | None, off, out: Path, f_lo, f_hi, span_db=80.0, diff_db=30.0):
    """Bare spectrogram/scalogram images: real, ours, diff (ours minus real). x = time, y = log frequency."""
    Mr, fr = (real.S, real.sf) if kind == "spectrogram" else (real.C, real.cf)
    maps = {"real": (Mr, fr)}
    if ours is not None:
        maps["ours"] = (ours.S, ours.sf) if kind == "spectrogram" else (ours.C, ours.cf)
    nf = min(m.shape[1] for m, _ in maps.values())
    if ours is not None:
        Mr, fr, Mo, fo = _unify(Mr, fr, maps["ours"][0], maps["ours"][1])
        maps = {"real": (Mr, fr), "ours": (Mo, fo)}
    ref_pk = maps["real"][0][:, :nf][(maps["real"][1] > f_lo) & (maps["real"][1] < f_hi)].max()
    names = {}
    mag = _lut("magma")
    stack = {}
    for side, (M, f) in maps.items():
        o = off if side == "ours" else 0.0
        stack[side] = log_rows(M[:, :nf].astype(np.float64) + o - ref_pk, f, f_lo, f_hi)
        v = np.clip((stack[side] + span_db) / span_db, 0, 1)
        names[side] = f"{kind}-{side}.webp"
        save_map(mag[(v * 255).astype(int)], out / names[side], nf * 4)
    names["ours"] = names.get("ours")
    names["diff"] = None
    if ours is not None:
        D = np.clip(stack["ours"] - stack["real"], -diff_db, diff_db)
        D[np.maximum(stack["ours"], stack["real"]) <= -span_db] = 0.0
        names["diff"] = f"{kind}-diff.webp"
        save_map(_lut("RdBu_r")[((D / diff_db + 1) / 2 * 255).astype(int)], out / names["diff"], nf * 4)
    return dict(real=names["real"], ours=names["ours"], diff=names["diff"], f_lo_hz=f_lo, f_hi_hz=f_hi, span_db=span_db, diff_range_db=diff_db)


# ------------------------------------------------------------------------------------ review figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_fig(fig, path):
    fig.savefig(path, dpi=100)
    _plt().close(fig)


def fig_review(a: Note, b: Note, off, path):
    """One axes-and-titles sheet for people reading the numbers: maps, partials, envelope, centroid/flux, level."""
    plt = _plt()
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(4, 3, height_ratios=[1.4, 1.4, 1, 1])
    for row, (M, F) in enumerate((("S", "sf"), ("C", "cf"))):
        ma, fa, mb, fb = _unify(getattr(a, M), getattr(a, F), getattr(b, M), getattr(b, F))
        nf = min(ma.shape[1], mb.shape[1])
        keep = fa >= 0.8 * F_LO
        ma, mb, fk = ma[keep, :nf].astype(float), mb[keep, :nf].astype(float), fa[keep]
        pk = mb[(fk > F_LO) & (fk < F_HI)].max()
        t = np.arange(nf) * HOP / SR
        for k, (X, ttl) in enumerate(((mb, "real"), (ma + off, "ours"))):
            ax = fig.add_subplot(gs[row, k])
            ax.pcolormesh(t, fk, X - pk, vmin=-80, vmax=0, cmap="magma", shading="auto")
            ax.set_yscale("log"); ax.set_ylim(F_LO, F_HI); ax.set_title(f'{ttl}: {"STFT" if row == 0 else "Morlet scalogram"}', fontsize=9)
        ax = fig.add_subplot(gs[row, 2])
        D = np.clip(ma + off - mb, -30, 30)
        D[np.maximum(ma + off, mb) <= pk - SHOW_DB] = np.nan
        im = ax.pcolormesh(t, fk, D, vmin=-30, vmax=30, cmap="RdBu_r", shading="auto")
        ax.set_yscale("log"); ax.set_ylim(F_LO, F_HI); ax.set_title("ours - real (dB)", fontsize=9)
        fig.colorbar(im, ax=ax, pad=0.01)
    ax = fig.add_subplot(gs[2, 0])
    inh = a.inharmonic or b.inharmonic
    top = b.pmean.max() if len(b.pmean) else 0.0
    for n_, c_, lab, dx in ((b, "#222", "real", -0.12), (a, "#d55e00", "ours", 0.12)):
        x = (n_.ratios if inh else n_.pk) + dx
        ax.vlines(x, -80, n_.pmean - top, color=c_, lw=1.5)
        ax.plot(x, n_.pmean - top, "o", color=c_, ms=3, label=lab)
    ax.set_ylim(-70, 6); ax.set_title("partial levels (dB re strongest real partial)", fontsize=9); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[2, 1])
    nf = min(a.frames, b.frames)
    for n_, ls, o in ((b, "-", 0.0), (a, "--", off)):
        for rank, (ia, ib) in enumerate(_partial_match(a, b)[:6]):
            i = ib if n_ is b else ia
            ax.plot(n_.t[:nf], n_.pl[i, :nf] + o, ls, color=f"C{rank}", lw=1)
    if len(b.pl):
        ax.set_ylim(b.pl[:, :nf].max() - 70, b.pl[:, :nf].max() + 3)
    ax.set_title("partial level trajectories (solid real, dashed ours)", fontsize=9)
    ax = fig.add_subplot(gs[2, 2])
    for n_, c_, o in ((b, "#222", 0.0), (a, "#d55e00", off)):
        ax.semilogx(n_.sf[1:], n_.mean_db[1:] + o, color=c_, alpha=0.25, lw=0.6)
        ax.semilogx(n_.env_grid, n_.env_db + o, color=c_, lw=1.6)
    ax.set_xlim(80, 14000); ax.set_ylim(b.env_db.max() - 80, b.env_db.max() + 8); ax.set_title("cepstral envelope over the mean spectrum", fontsize=9)
    for k, (attr, ttl) in enumerate((("centroid_hz", "spectral centroid (Hz)"), ("flux_db", "spectral flux (dB / 10 ms)"), ("rms_db", "RMS level (dB)"))):
        ax = fig.add_subplot(gs[3, k])
        for n_, c_, o in ((b, "#222", 0.0), (a, "#d55e00", off if attr == "rms_db" else 0.0)):
            ax.plot(n_.t, getattr(n_, attr)[: len(n_.t)] + o, color=c_, lw=1.1)
        ax.set_title(ttl, fontsize=9)
    fig.tight_layout()
    save_fig(fig, path)


# ------------------------------------------------------------------------------------------ outputs
def clean(o, *, exact=False):
    if isinstance(o, dict):
        # Re-export must reproduce the live verdict and recording interval.
        # Rounding the gap and the ruler separately can turn a miss into a tie.
        return {k: clean(v, exact=exact or k in ("metrics", "segment_s", "analysis_segment_s", "alignment", "gain_db", "full_scale_pa", "render_record", "band_hz", "chain"))
                for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v, exact=exact) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist(), exact=exact)
    if isinstance(o, (np.floating, float)):
        if not math.isfinite(o):
            return None
        return float(o) if exact else float(f"{o:.5g}")
    if isinstance(o, np.integer):
        return int(o)
    return o


def tracks(n: Note, nf):
    return [dict(n=int(n.pk[i]), f_hz=np.round(n.pfreq_t[i][:nf], 3), level_db=np.round(n.pl[i, :nf], 2)) for i in range(min(len(n.pk), N_PARTIALS))]


def metric_rows(gaps, real: Note, ours: Note | None, ruler, *, strict_categories=SAME_NOTE):
    rs, rv = real.scalars(), (ours.scalars() if ours else {})
    rows = []
    for mid, spec in METRICS.items():
        if mid == "tail_db" and real.kind != "decaying":
            continue
        k = spec["scale"]
        sc = lambda v: None if v is None else v * k  # noqa: E731
        gp = gaps[mid][0] if gaps else None
        key = spec["value"]
        have = [r["gaps"].get(mid) for c in spec["cats"] for r in ruler.get(c, [])]
        if key is None and not any(v is not None for v in have) and gp is None:
            continue
        if mid == "decay_db_s" and rs.get(key) is None:
            continue
        ruler_rows = [dict(label=r["label"], value=r["gaps"][mid] * k) for c in spec["cats"] for r in ruler.get(c, [])
                      if r["gaps"].get(mid) is not None]
        context = [dict(label=r["label"], value=r["gaps"][mid] * k) for c in ("other_articulation", "other_instrument") for r in ruler.get(c, [])
                   if r["gaps"].get(mid) is not None]
        # Strike dynamics test response to changed input. Only repeats set the strict strike spread.
        strict_rows = [dict(label=r["label"], value=r["gaps"][mid] * k) for c in spec["cats"] if c in strict_categories for r in ruler.get(c, [])
                       if r["gaps"].get(mid) is not None]
        note = spec["note"]
        if mid == "tail_db" and (real.tail_reason or (ours and ours.tail_reason)):
            reasons = []
            for side, signal, other in (("recording", real, ours), ("render", ours, real)):
                if signal is None or not signal.tail_reason:
                    continue
                reasons.append(f"{side} {signal.tail_reason}")
                if signal.tail_limit_db is not None and other and other.tail_db is not None:
                    lower = other.tail_db - signal.tail_limit_db
                    if lower > 0:
                        reasons.append(f"gap at least {math.floor(10 * lower) / 10:.1f} dB")
            rows.append(dict(id=mid, label=spec["label"], unit=spec["unit"], gap_unit=spec["gap_unit"],
                             real=real.tail_db, ours=ours.tail_db if ours else None, gap=None, signed_gap=None,
                             ruler=[], ruler_strict=[], inside_loose=None, inside_strict=None,
                             other_instruments_and_articulations=[], not_applicable=", ".join(reasons), note=note))
            continue
        if mid == "inharmonicity_B" and ruler_rows and max(r["value"] for r in ruler_rows) < B_RESOLUTION:
            ruler_rows, note = [], note + " Real recordings of this note differ by less than the fit resolves, so no ruler is offered."
        if mid == "inharmonicity_B" and strict_rows and max(r["value"] for r in strict_rows) < B_RESOLUTION:
            strict_rows = []
        gap = sc(gp) if ours else None
        rows.append(dict(id=mid, label=spec["label"], unit=spec["unit"], gap_unit=spec["gap_unit"], real=sc(rs.get(key)) if key else None,
                         ours=sc(rv.get(key)) if key and ours else None, gap=gap,
                         signed_gap=sc(gaps[mid][1]) if gaps else None, ruler=ruler_rows, ruler_strict=strict_rows,
                         inside_loose=_inside(gap, ruler_rows), inside_strict=_inside(gap, strict_rows),
                         other_instruments_and_articulations=context, note=note))
    return rows


def _inside(gap, rows):
    """True/False: is the gap no larger than the largest ruler value? None: no gap (no render) or no ruler to judge by."""
    if gap is None or not rows:
        return None
    return bool(gap <= max(r["value"] for r in rows))


def verdict_counts(metrics):
    """Per-pair counts of the two verdicts: against the loose ruler (this note, other dynamics and takes, neighbouring notes)
    and the strict one (this note only). no_ruler = measures with a gap but nothing to judge it by."""
    out = {"measures": sum(1 for m in metrics if m["gap"] is not None)}
    for kind in ("loose", "strict"):
        v = [m[f"inside_{kind}"] for m in metrics if m["gap"] is not None]
        out[kind] = {"inside": sum(1 for x in v if x is True), "outside": sum(1 for x in v if x is False), "no_ruler": sum(1 for x in v if x is None)}
    return out


def staged(final, build):
    """Run build(stage) with a fresh staging directory inside note directory `final`; when it returns, swap the staged
    files in whole (the earlier files move to superseded/, nothing is deleted or overwritten). If it raises, the
    partial files move to superseded/aborted-<UTC>-<pid>-<n>/ and the earlier grading stays in place."""
    final.mkdir(parents=True, exist_ok=True)
    stage = final / f".staging-{os.getpid()}-{time.time_ns()}"
    stage.mkdir()
    try:
        result = build(stage)
        supersede_existing(final)
        for p in sorted(stage.iterdir()):
            p.rename(final / p.name)
        stage.rmdir()
        return result
    except BaseException:
        if stage.exists():
            if any(stage.iterdir()):
                aside = final / "superseded" / f"aborted-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}-{time.time_ns() % 10**6}"
                aside.parent.mkdir(parents=True, exist_ok=True)
                stage.rename(aside)
            else:
                stage.rmdir()
        raise


def write_pair(root, family, note_name, ref_e, refs: Refs, ref_y, ref_info, cand_y=None, cand_info=None, ours_meta=None, review=False, cand_meta=None,
               chain=None, *, destination=None):
    """Write <root>/<family>/<note>/pair.json and the files it names (the P8 site contract).

    Everything is built in a staging directory inside the note's directory and swapped in only when complete, so a
    note never sits without its pair while the slow ruler is computed, and a failure leaves the earlier grading in
    place. A failed attempt's partial files are moved to superseded/aborted-<UTC>-<pid>/, never deleted. `chain` is the
    receipt of the recording chain the render went through (chain id, floor source, ambient and gap hashes, flags), if any.
    """
    final = destination or Path(root) / family / note_name
    return staged(final, lambda stage: _write_pair_staged(stage, final, family, note_name, ref_e, refs, ref_y, ref_info,
                                                          cand_y, cand_info, ours_meta, review, cand_meta, chain))


def _write_pair_staged(stage, final, family, note_name, ref_e, refs, ref_y, ref_info, cand_y, cand_info, ours_meta, review, cand_meta=None,
                       chain=None):
    f0 = hz_of(ref_e["note"])
    inh = ref_e["inst"] in INHARMONIC
    n = len(ref_y) if cand_y is None else min(len(ref_y), len(cand_y))
    real = Note(ref_y, f0, ref_e["kind"], inh, "real", ref_info, band_hz=refs.band_hz, comparison_samples=n)
    ours = Note(cand_y, f0, ref_e["kind"], inh, "the render", cand_info, max_cents=400.0,
                band_hz=refs.band_hz, comparison_samples=n) if cand_y is not None else None
    if ours is not None:
        d_on, _ = onset_gap_ms(ours.info, real.info)
        if d_on > ALIGN_TOL_MS:
            raise OnsetMisaligned(f"IRPDECOMP_ONSET_MISALIGNED: ours and real onsets are {d_on:.2f} ms apart after alignment")
    nf = min(real.frames, ours.frames) if ours else real.frames
    dur = nf * HOP / SR
    off = real.level_db - ours.level_db if ours else 0.0
    out = stage
    ns = int(round(dur * SR))
    yr, yo = ref_y[:ns], (cand_y[:ns] * 10 ** (off / 20) if ours else None)
    peak = max(np.abs(yr).max(), np.abs(yo).max() if yo is not None else 0.0)
    g = 0.7 / peak
    write_wav(out / "real.wav", yr * g)
    if yo is not None:
        write_wav(out / "ours.wav", yo * g)
    gaps = compare(ours, real) if ours else None
    ruler = refs.ruler(ref_e)
    strict = ("other_take",) if ref_e["inst"] in REPEAT_ONLY else SAME_NOTE
    metrics = metric_rows(gaps, real, ours, ruler, strict_categories=strict)
    top_hz = float(refs.band_hz) if refs.band_hz else F_HI
    figs = dict(spectrogram=map_images("spectrogram", real, ours, off, out, F_LO, top_hz),
                scalogram=map_images("scalogram", real, ours, off, out, 60.0, top_hz))
    pm = _partial_match(ours, real) if ours else []
    parts = None
    if len(real.pk):
        ot = [dict(n=int(real.pk[ib]), f_hz=np.round(ours.pfreq_t[ia][:nf], 3), level_db=np.round(ours.pl[ia, :nf] + off, 2)) for ia, ib in pm
              if ib < N_PARTIALS] if ours else None
        parts = dict(t_s=np.round(real.t[:nf], 4), f0_hz=dict(real=real.f0, ours=ours.f0 if ours else None), real=tracks(real, nf), ours=ot or None)
    hp = min(50.0, 0.5 * f0)
    ref_start = round(ref_info["source_cut_start_s"] * SR)
    pj = dict(
        schema="frankensim.instrument-pair.v1", family=family, note=note_name, dynamic=ref_e["dyn"], duration_s=round(dur, 4),
        real=dict(reference_id=refs.info_of(ref_e).get("id"), file=refs.info_of(ref_e).get("name") or ref_e["file"],
                  source_sha256=refs.info_of(ref_e).get("source_sha256"), take_id=refs.info_of(ref_e).get("take_id"),
                  reference_wav_sha256=refs.wav_sha256[ref_e["file"]],
                  analysis_segment_s=[max(0, ref_start) / SR, (ref_start + len(ref_y)) / SR],
                  condition={k: ref_e[k] for k in ("art", "sul", *CONDITION_FIELDS) if k in ref_e},
                  segment_s=[round(ref_info["source_cut_start_s"], 4), round(ref_info["source_cut_start_s"] + dur, 4)],
                  **({"source": dict(refs.external, id=refs.info_of(ref_e).get("id"))} if refs.external else {})),
        ours=dict(wav=str(ours_meta["wav"]), git_sha=ours_meta["git_sha"], observer=ours_meta["observer"], sample_rate=ours_meta["sample_rate"],
                  raw_wav_sha256=ours_meta.get("raw_wav_sha256"), recipe=ours_meta["recipe"]) if ours else None,
        audio=dict(real="real.wav", ours="ours.wav" if ours else None, gain_db=20 * math.log10(g),
                   level_match=((f"Both clips are low-passed at {refs.band_hz:.0f} Hz (the render is valid only below it). " if refs.band_hz else "")
                                + f"One shared gain of {20 * math.log10(g):+.1f} dB puts the louder clip at 0.70 of full scale; "
                                + (f"the render was set {off:+.1f} dB beforehand so its RMS over {real.match_window[0]:.1f}-{real.match_window[1]:.1f} s "
                                   "equals the real recording's." if ours else "the real recording is otherwise untouched."))),
        alignment=dict(onset_real_s=ref_info["source_onset_s"], onset_ours_s=cand_info["onset_s"] if cand_info else None, highpass_hz=hp,
                       level_offset_db=off if ours else None, band_hz=refs.band_hz, preroll_ms=ref_info["preroll_s"] * 1000, tolerance_ms=ALIGN_TOL_MS,
                       onset_criteria_spread_ms=dict(real=ref_info["criteria_spread_ms"], ours=cand_info["criteria_spread_ms"] if cand_info else None),
                       **(dict(onset_gap_ms=onset_gap_ms(ours.info, real.info)[0], onset_gap_grid_ms=onset_gap_ms(ours.info, real.info)[1],
                               cut_onset_subframe_ms=dict(real=real.info.get("cut_onset_subframe_s", real.info["cut_onset_s"]) * 1000,
                                                          ours=ours.info.get("cut_onset_subframe_s", ours.info["cut_onset_s"]) * 1000))
                          if ours else {})),
        figures=figs, partials=parts, metrics=metrics,
        verdicts=verdict_counts(metrics) if ours else None,
        ruler_with={c: [r["with_"] for r in rs] for c, rs in ruler.items()},
        decompose=dict(version=DECOMPOSE_VERSION, grader=GRADER_VERSION, library_note=f'{ref_e["file"]}@{ref_e["name"]}.{ref_e["dyn"]}',
                       candidate=cand_meta),
        **({"chain": chain} if chain else {}),
    )
    write_pair_record(out, pj, ours_meta)
    if review and ours:
        fig_review(ours, real, off, out / "review.png")
    return pj


def single_map_image(kind, M, f, nf, out, f_lo, f_hi, span_db=80.0):
    """A bare spectrogram/scalogram of one signal, same axes, colours and span as map_images, normalised to its own peak."""
    M = M[:, :nf].astype(np.float64)
    pk = M[(f > f_lo) & (f < f_hi)].max()
    stack = log_rows(M - pk, f, f_lo, f_hi)
    v = np.clip((stack + span_db) / span_db, 0, 1)
    name = f"{kind}-ours.webp"
    save_map(_lut("magma")[(v * 255).astype(int)], out / name, nf * 4)
    return dict(real=None, ours=name, diff=None, f_lo_hz=f_lo, f_hi_hz=f_hi, span_db=span_db)


def write_listening(root, family, slot, y, info, meta, reason, dyn="mf", band_hz=None, full_scale_pa=None, *, destination=None):
    """A render with no recording to compare it with (an instrument with no licensed reference): audio, its two maps,
    and the reason there is no reference, in the contract P8 accepts (real null, no_reference.reason, alignment null,
    partials null, metrics []). No gap, no ruler, no claim."""
    if not reason or not str(reason).strip():
        raise ValueError("IRPDECOMP_LISTEN_REASON: a listening-only pair states why there is no reference")
    recorded_scale = (meta.get("render_record") or {}).get("full_scale_pa")
    if recorded_scale is not None:
        if full_scale_pa is not None and full_scale_pa != recorded_scale:
            raise ValueError("IRPDECOMP_LISTEN_SCALE: scale differs from the render record")
        full_scale_pa = recorded_scale
    if full_scale_pa is not None and (not real_number(full_scale_pa) or full_scale_pa <= 0):
        raise ValueError("IRPDECOMP_LISTEN_SCALE: full_scale_pa must be finite positive pascals")
    final = destination or Path(root) / family / slot

    def build(stage):
        n = 8192 if hz_of(midi_of(meta["note"])) < 80 else 4096
        S, sf = stft_db(y, n)
        C, cf = cwt_db(y)
        nf = min(S.shape[1], C.shape[1], max(1, (len(y) - n // 2) // HOP))
        top = float(band_hz) if band_hz else F_HI
        figs = dict(spectrogram=single_map_image("spectrogram", S, sf, nf, stage, F_LO, top),
                    scalogram=single_map_image("scalogram", C, cf, nf, stage, 60.0, top))
        dur = nf * HOP / SR
        yo = y[: int(round(dur * SR))]
        # A material/atmosphere experiment must retain its pressure ratios.
        # The declared native Pa-to-PCM scale is a calibration, never a gain to
        # fit this particular note. The default historical listening view is unchanged.
        g = 1.0 if full_scale_pa is not None else 0.7 / max(float(np.abs(yo).max()), 1e-12)
        write_wav(stage / "ours.wav", yo * g)
        level = (f"The render's level is retained at {full_scale_pa:g} Pa per full scale, without peak normalization. "
                 "Use the same full-scale pressure when comparing material or atmosphere variants."
                 if full_scale_pa is not None else
                 f"The peak is set to 0.70 of full scale ({20 * math.log10(g):+.1f} dB); there is no recording to match it to.")
        pj = dict(schema="frankensim.instrument-pair.v1", family=family, note=slot, dynamic=dyn, duration_s=round(dur, 4), real=None,
                  no_reference=dict(reason=str(reason).strip()),
                  ours=dict(wav=str(meta["wav"]), git_sha=meta["git_sha"], observer=meta["observer"], sample_rate=meta["sample_rate"],
                            raw_wav_sha256=meta.get("raw_wav_sha256"), recipe=meta["recipe"]),
                  audio=dict(real=None, ours="ours.wav", gain_db=20 * math.log10(g),
                             level_match=((f"The clip is low-passed at {band_hz:.0f} Hz (the render is valid only below it). " if band_hz else "")
                                          + level)),
                  alignment=None, figures=figs, partials=None, metrics=[],
                  decompose=dict(version=DECOMPOSE_VERSION, grader=GRADER_VERSION, mode="listening-only", onset_s=info["onset_s"]))
        if full_scale_pa is not None:
            pj["ours"]["full_scale_pa"] = full_scale_pa
        write_pair_record(stage, pj, meta)
        return pj

    return staged(final, build)


def run_listening(c, root, *, destination=None):
    """The listening-only twin of run_pair: no reference note is looked up and nothing is compared."""
    f0 = hz_of(midi_of(c["note"]))  # only the high-pass corner and the analysis window length use the nominal pitch
    raw, meta = read_render(music_render_candidate(c))
    if c.get("band_hz"):
        raw = lowpass(raw, c["band_hz"])
    y, info = _labelled("render", align, raw, f0, render_floor(highpass(raw, f0), f0))
    meta["note"] = c["note"]
    return write_listening(root, c["family"], c.get("slot") or c["note"], y, info, meta, c.get("reason"),
                           c.get("dyn", "mf"), c.get("band_hz"), c.get("full_scale_pa"), destination=destination)


DEFAULTS = dict(lib="/data/tmp/wa-inst/p2-grade/grade/library-v6-light.json", wav_dir="/data/tmp/wa-inst/refs-wav48",
                refs_json="/data/tmp/wa-inst/snap/a64e0c7b37d1/frankensim/data/instruments/references.json",
                out="/data/tmp/wa-inst/analysis")


def pick_entry(refs, family, note, dyn, art, contains=None, *, expected_key=None, **conditions):
    inst = INST.get(family, family)
    if inst in BAR_INSTRUMENTS and art is None:
        art = ""
    cands = refs.find(inst, midi_of(note), dyn, art)
    if art is None:
        arts = {e["art"] for e in refs.lib if e["inst"] == inst and e["note"] == midi_of(note) and e["dyn"] == dyn}
        if not arts:
            raise SystemExit(f"IRPDECOMP_REFERENCE_MISSING: {family} {note} {dyn}")
        cands = refs.find(inst, midi_of(note), dyn, canon_art(arts))
    cands = [e for e in cands if matches_condition(e, art=art, **conditions)]
    if contains:
        exact = [e for e in cands if Path(e["file"]).stem.lower() == contains.lower()]
        cands = exact or [e for e in cands if contains.lower() in e["file"].lower()]
    if expected_key is not None:
        cands = [e for e in cands if reference_key(e, refs.band_hz) == expected_key]
    if not cands:
        raise SystemExit(f"IRPDECOMP_REFERENCE_MISSING: {family} {note} {dyn} {art or ''} {contains or ''}")
    if len({tuple(e.get(k) for k in CONDITION_FIELDS) for e in cands}) > 1:
        raise SystemExit(f"IRPDECOMP_CONDITION_AMBIGUOUS: {family} {note} needs a mallet, pedal or release")
    selected = min(cands, key=lambda e: e["file"])
    if len({reference_key(e) for e in cands if e["file"] == selected["file"]}) > 1:
        raise SystemExit(f"IRPDECOMP_REFERENCE_AMBIGUOUS: multiple cuts of {note} in {selected['file']}")
    return selected


def _labelled(signal, fn, *a, **k):
    """Run an alignment and say WHICH signal it was when the onset check refuses."""
    try:
        return fn(*a, **k)
    except OnsetMisaligned as e:
        raise OnsetMisaligned(f"{e} [{signal}]") from None


def session_chain(refs, ref_e, refdir):
    """The recording chain (chain.py) of the session reference entry `ref_e` was recorded in, built once per process and session
    from the manifest this Refs was given and the fetched files in `refdir`. A session that has no chain record, or whose floor
    cannot be built, is a ChainError: the pair is refused, never graded without the chain it asked for."""
    import chain as chn

    if not refs.refs_json:
        raise chn.ChainError("IRPCHAIN_UNKNOWN_SESSION: a chain needs --refs-json, the manifest that records the sessions")
    page = refs.page(ref_e)
    if not page:
        raise chn.ChainError(f"IRPCHAIN_UNKNOWN_SESSION: {refs.refs_json} has no session record for {ref_e['file']}")
    key = (Path(refdir).resolve(), page)
    if key not in refs._chains:
        refs._chains[key] = chn.Chain.from_references(Path(refs.refs_json), page, key[0], refs.lib)
    return refs._chains[key]


def observe_render(refs, ref_e, c, raw, ref_y, cand_y, record):
    """Replay the same level match and recorded sample ranges in the pair and Q2."""
    from chain import check_render

    check_render(Path(c["wav"]), record)
    ch = c["chain"] if c.get("chain") is not None else session_chain(refs, ref_e, c["chain_refdir"])
    gain_db = recording_gain_db(ref_y, cand_y, ref_e["kind"])
    y, receipt = ch.apply(raw * 10 ** (gain_db / 20), f'{c["family"]} {c.get("slot") or c["note"]} {c["git_sha"]}')
    # The floor is broadband even when the input render was already low-passed.
    return (lowpass(y, refs.band_hz) if refs.band_hz else y), dict(receipt, level_match_db=gain_db)


def piano_record(report, data, digest, candidate):
    """Match an isolated note by bytes. An excerpt cannot certify one of its pitches."""
    import piano_bench as bench

    note, velocity = report["note_midi"], report["hammer_velocity_m_s"]
    if (candidate.get("family") != "piano" or report["status"] != "complete"
            or report["analysis_kind"] != "isolated_held_note" or note != midi_of(candidate["note"])
            or not real_number(velocity) or velocity <= 0 or report["sample_rate_hz"] != SR
            or not re.fullmatch("[0-9a-f]{64}", report["renderer_sha256"])):
        raise ValueError("expected a completed piano benchmark for this held note")
    if hashlib.sha256(bench.held_score(note, velocity)).hexdigest() != report["performance_sha256"]:
        raise ValueError("piano performance differs from the declared note or hammer speed")
    basis = report["velocity_basis"]
    if basis.startswith("nominal_") and (basis.split("_")[1] != candidate.get("dyn")
                                         or bench.NOMINAL_VELOCITIES.get(candidate.get("dyn")) != velocity):
        raise ValueError("piano nominal dynamic differs from the reference condition")
    frames = report["render_frames"]
    info = bench.inspect_wav_bytes(data, "piano render", frames)
    # Repeats can be byte-identical. A control and candidate with the same
    # samples cannot be distinguished by this file and must not be guessed.
    matches = [r for r in report["runs"] if r["measurement"]["sha256"] == digest]
    if len({r["variant"] for r in matches}) != 1:
        raise ValueError("piano WAV absent or ambiguous across board variants")
    repeats = report["repeats"]
    if (type(repeats) is not int or repeats < 1 or len(report["runs"]) != repeats * len(bench.VARIANTS)
            or {(r["variant"], r["repeat"]) for r in report["runs"]}
            != {(v, i) for v in bench.VARIANTS for i in range(1, repeats + 1)}):
        raise ValueError("piano benchmark has missing or duplicate runs")
    variant = matches[0]["variant"]
    band, reduction = bench.VARIANTS[variant]
    for r in matches:
        command = r["command"]
        expected = bench.render_command(report["renderer"], command[command.index("--performance") + 1],
                                        frames / SR, r["wav"], variant)
        if (r["returncode"] != 0 or r["errors"] or command != expected or r["measurement"]["wav"] != info
                or r["measurement"]["sample_rate_hz"] != SR or r["native"]["source_band_hz"] != band):
            raise ValueError("piano render command, board or pressure measurements disagree")
    # The native Float32 writer divides pressure by the stated full scale.
    # decode_wav reads the first receiver. Do not export local command paths.
    full_scale = float(command[command.index("--pcm-full-scale-pa") + 1])
    if candidate.get("full_scale_pa") not in (None, full_scale):
        raise ValueError("piano pressure scale mismatch")
    return dict(producer="grand_piano", renderer_sha256=report["renderer_sha256"],
                performance_sha256=report["performance_sha256"], note_midi=note,
                hammer_velocity_m_s=velocity, velocity_basis=basis, variant=variant,
                repeats=[r["repeat"] for r in matches], source_band_hz=band, board_reduction=reduction,
                microphone_m=[float(x) for x in command[command.index("--microphone") + 1].split(",")],
                full_scale_pa=full_scale, **info)


def render_record(path, data, digest, candidate):
    """Check a producer's record against the exact input, independent of the filename.

    Older bar-strike reports identify only PCM16. Each file must match its
    own digest. Only a producer that recorded its image can identify it.
    """
    try:
        payload = Path(path).read_bytes()
        record = json.loads(payload)
        if not isinstance(record, dict):
            raise ValueError("expected a renderer record")
        bar = record.get("suite") == "bar-strike" and record.get("case") == "strike-render"
        if candidate.get("renderer_blake3") is not None and (
                not bar or candidate["renderer_blake3"] != record.get("renderer_blake3")):
            raise ValueError("required executable digest absent or different")
        if record.get("format") == "piano-matched-render-v2":
            result = piano_record(record, data, digest, candidate)
            if candidate.get("renderer_sha256") not in (None, result["renderer_sha256"]):
                raise ValueError("required executable digest absent or different")
            return dict(receipt_sha256=hashlib.sha256(payload).hexdigest(), raw_wav_sha256=digest, **result)
        floating = False
        if bar and "f32_wav_blake3" in record:
            import piano_bench as bench

            info = bench.inspect_wav_bytes(data, "bar render")
            rate, frames, channels = info["sample_rate_hz"], info["frames"], info["channels"]
            floating = info["format_tag"] == 3
            if (not floating and info["bits"] != 16) or record["frames"] != frames:
                raise ValueError("expected the bar's Float32 or PCM16 output at its recorded length")
        else:
            with wave.open(io.BytesIO(data)) as wav:
                rate, frames, channels = wav.getframerate(), wav.getnframes(), wav.getnchannels()
                if wav.getsampwidth() != 2:
                    raise ValueError("expected the producer's PCM16 file")
        if record.get("sample_rate_hz") != rate:
            raise ValueError("WAV differs from the recorded sample rate")
        result = dict(receipt_sha256=hashlib.sha256(payload).hexdigest(), raw_wav_sha256=digest,
                      sample_rate_hz=rate, frames=frames, channels=channels)
        if record.get("schema") == "frankensim-percussion-wav-receipt-v1":
            renderer = record.get("renderer_sha256")
            if (record.get("wav_sha256") != digest or record.get("frames") != frames
                    or record.get("channels") != channels or not re.fullmatch("[0-9a-f]{64}", renderer or "")):
                raise ValueError("percussion output or executable identity mismatch")
            result.update(producer="percussion", renderer_sha256=renderer, command=record["command"])
        else:
            # The original listening fixtures and music_render use different
            # derive-key contexts with the same v1 sidecar schema.
            legacy = "org.frankensim.music-render.wav.v1"
            if bar:
                domains = ("org.frankensim.bar-strike.pressure-f32.wav.v1",) if floating else (legacy,)
                scale = record["full_scale_pa"]
                if not real_number(scale) or scale <= 0:
                    raise ValueError("invalid bar pressure scale")
                result.update(producer="bar-strike", bar=record["bar"], full_scale_pa=scale,
                              encoding="float32" if floating else "pcm16")
                if "receiver_m" in record:
                    receiver = record["receiver_m"]
                    if not isinstance(receiver, list) or len(receiver) != 3 or not all(map(real_number, receiver)):
                        raise ValueError("invalid bar receiver position")
                    result["receiver_m"] = receiver
                if any(k in record for k in ("renderer_blake3", "inputs_blake3", "build")):
                    import grade_ledger as gl
                    if "f32_wav_blake3" not in record or "renderer_sha256" in record:
                        raise ValueError("inconsistent bar render evidence")
                    result.update({k: record[k] for k in ("renderer_blake3", "inputs_blake3", "build", "observer",
                                                          "loss", "mallet_speed_m_s", "mallet_mass_kg", "strike_x_m")})
                    gl.recorded_binary(dict(render_record=result, raw_wav_sha256=digest))
            elif record.get("schema") == "frankensim-music-render-provenance-v1" and record.get("samples") == frames:
                domains = ("org.frankensim.fs-couple.music-render-wav.v1", legacy)
                result.update(producer="music-render", fixture=record["fixture"])
                if "full_scale_pa" in record:
                    scale = record["full_scale_pa"]
                    if not real_number(scale) or scale <= 0:
                        raise ValueError("invalid music-render pressure scale")
            else:
                raise ValueError("unknown producer or inconsistent sample count")
            if channels != 1:
                raise ValueError("expected mono WAV")
            expected = record.get("f32_wav_blake3" if floating else "wav_blake3")
            for domain in domains:
                check = subprocess.run(["b3sum", "--num-threads", "1", "--derive-key", domain, "--no-names"],
                                       input=data, capture_output=True, timeout=15, check=True)
                if check.stdout.decode().strip() == expected:
                    result.update(wav_blake3=expected, hash_domain=domain)
                    # Legacy listening fixtures also stored velocity and uncalibrated
                    # proxy amplitudes under full_scale_pa, with the same schema.
                    if not bar and domain != legacy and "full_scale_pa" in record:
                        result["full_scale_pa"] = record["full_scale_pa"]
                    break
            else:
                raise ValueError("WAV differs from the renderer's BLAKE3 digest")
            result["pcm16_clipped_samples" if floating else "clipped_samples"] = record["clipped_samples"]
        if candidate.get("renderer_sha256") is not None and candidate["renderer_sha256"] != result.get("renderer_sha256"):
            raise ValueError("required executable digest absent or different")
        if candidate.get("full_scale_pa") is not None and record.get("full_scale_pa") != candidate["full_scale_pa"]:
            raise ValueError("pressure scale absent or different")
        return result
    except (KeyError, IndexError, AttributeError, OSError, TypeError, ValueError, EOFError, wave.Error, subprocess.SubprocessError) as err:
        raise GraderRefusalError(f"IRPDECOMP_RENDER_RECEIPT: {err}") from None


def write_pair_record(stage, pair, meta):
    # These are the aligned, level-matched listening products, distinct from
    # the raw signal whose digest was taken before decoding.
    if meta and meta.get("render_record"):
        pair["ours"]["render_record"] = meta["render_record"]
        if "full_scale_pa" in meta["render_record"]:
            pair["ours"]["full_scale_pa"] = meta["render_record"]["full_scale_pa"]
    if meta and meta.get("raw_wav_sha256"):
        pair["ours"]["input_channel"] = 0  # decode_wav uses the first channel, not a stereo mix
    audio = pair["audio"]
    for side in ("ours", "real"):
        if audio.get(side):
            audio[side + "_sha256"] = hashlib.sha256((stage / audio[side]).read_bytes()).hexdigest()
    (stage / "pair.json").write_text(json.dumps(clean(pair), indent=1, allow_nan=False))


def music_render_candidate(c):
    """Discover a pressure record beside a WAV. Only render_audio can validate it."""
    if c.get("render_receipt") is None:
        path = Path(c["wav"]).with_suffix(".provenance.json")
        if path.is_file():
            record = json.loads(path.read_bytes())
            if (isinstance(record, dict) and record.get("schema") == "frankensim-music-render-provenance-v1"
                    and "full_scale_pa" in record):
                return dict(c, render_receipt=str(path))
    return c


def render_audio(c):
    """Identify exactly the bytes decoded, before resampling, filtering and level matching."""
    if c.get("input_channel") not in (None, 0):
        raise GraderRefusalError("IRPDECOMP_RENDER_MISMATCH: grading uses the first input channel")
    path = Path(c["wav"])
    try:
        data = path.read_bytes()
    except OSError as e:
        raise GraderRefusalError(f"IRPDECOMP_RENDER_UNREADABLE: {path}: {e}") from None
    digest = hashlib.sha256(data).hexdigest()
    if c.get("raw_wav_sha256") is not None and c["raw_wav_sha256"] != digest:
        raise GraderRefusalError("IRPDECOMP_RENDER_MISMATCH: render differs from the supplied digest")
    meta = dict(raw_wav_sha256=digest)
    if c.get("render_receipt") is not None:
        meta["render_record"] = render_record(c["render_receipt"], data, digest, c)
    elif c.get("renderer_sha256") is not None or c.get("renderer_blake3") is not None:
        raise GraderRefusalError("IRPDECOMP_RENDER_RECEIPT: an executable digest requires a producer record")
    raw, meta["sample_rate"] = decode_wav(data, path)
    return raw, meta


def read_render(c):
    raw, meta = render_audio(c)
    meta.update(wav=c["wav"], git_sha=c["git_sha"], observer=c["observer"], recipe=c["recipe"])
    return raw, meta


def check_performance(ref_e, c):
    """A named reference supplies evidence about the recording, never about the render."""
    if "kit" in (ref_e["inst"], c["family"]):
        if ref_e["inst"] != c["family"] or not known_kit_stroke(c):
            raise GraderRefusalError("IRPDECOMP_CONDITION_MISMATCH: declare the kit stroke and dynamic matching the recording")
    if (c.get("art") is not None and c["art"] != ref_e["art"]
            or c.get("dyn") is not None and c["dyn"] != ref_e["dyn"]
            or not performance_matches(ref_e, c)):
        raise GraderRefusalError("IRPDECOMP_CONDITION_MISMATCH: declare matching articulation, dynamic, string, mallet, pedal and release where applicable")


def run_pair(refs, c, root, *, destination=None):
    if c.get("wav"):
        from grade_ledger import open_set_aside
        open_set_aside(c["family"], c["note"], c["wav"], c.get("open_set_aside"))
    refs.band_hz = c.get("band_hz")  # a render valid only up to a band is graded only up to it, signal and ruler alike
    conditions = {k: c.get(k) for k in CONDITION_FIELDS}
    if c.get("sul"):
        conditions["sul"] = c["sul"]
    ref_e = pick_entry(refs, c["family"], c["note"], c.get("dyn", "mf"),
                       c.get("art"), c.get("ref_contains"), expected_key=c.get("reference_key"), **conditions)
    if c.get("ref_entry") is not None and c["ref_entry"] != ref_e:
        raise GraderRefusalError("IRPDECOMP_CONDITION_MISMATCH: supplied entry differs from the selected reference")
    cand_y = cand_info = ours_meta = None
    if c.get("wav"):  # the render first: it is cheap, and a render that is not the note should be refused for that
        check_performance(ref_e, c)
        f0 = hz_of(ref_e["note"])
        raw, ours_meta = read_render(c)
        if refs.band_hz:
            raw = lowpass(raw, refs.band_hz)
        hp = highpass(raw, f0)
        if ref_e["inst"] not in INHARMONIC:
            check_fundamental(hp, f0_comb(hp, f0, ref_e["kind"], 400.0), ref_e["kind"], "the render", f0)
        cand_y, cand_info = _labelled("render", align, raw, f0, render_floor(hp, f0))
    ref_y, ref_info = _labelled(f"reference {ref_e['file']}@{ref_e['name']}", refs.aligned, ref_e)
    receipt = None
    if c.get("wav") and (c.get("chain") is not None or c.get("chain_refdir")):
        raw, receipt = observe_render(refs, ref_e, c, raw, ref_y, cand_y, ours_meta.get("render_record"))
        cand_y, cand_info = _labelled("render through its session's chain", align, raw, f0, render_floor(highpass(raw, f0), f0))
    # `slot` names the pair's directory and note id when one musical note has several pairs (a vowel at C3: "C3-a")
    cand_meta = dict(note=c["note"], slot=c.get("slot"), art=ref_e["art"], dyn=ref_e["dyn"], band_hz=c.get("band_hz"),
                     reference_key=reference_key(ref_e, refs.band_hz),
                     ref_contains=Path(ref_e["file"]).stem, **conditions) if c.get("wav") else None
    return write_pair(root, c["family"], c.get("slot") or c["note"], ref_e, refs, ref_y, ref_info, cand_y, cand_info, ours_meta, c.get("review", False),
                      cand_meta, receipt, destination=destination)


def pick_unvoiced(refs, ref_file):
    """The one unvoiced library entry whose file is `ref_file` (its name with or without the extension, or its path): no MIDI note is read.
    An entry the library set aside (Refs.unvoiced_refused) is refused with its own typed reason."""
    if not (isinstance(ref_file, str) and ref_file):
        raise GraderRefusalError(f"IRPDECOMP_USAGE: an unvoiced pair names its recording by ref_file (it has no note to look one up by), not {ref_file!r}")
    for f, why in refs.unvoiced_refused:
        if f is not None and ref_file in (f, Path(f).name, Path(f).stem):
            raise GraderRefusalError(why)
    hits = [e for e in refs.unvoiced if ref_file in (e["file"], Path(e["file"]).name, Path(e["file"]).stem)]
    if not hits:
        raise SystemExit(f"IRPDECOMP_REFERENCE_MISSING: no unvoiced library entry has the file {ref_file!r}")
    if len(hits) > 1:
        raise SystemExit(f"IRPDECOMP_REFERENCE_AMBIGUOUS: {len(hits)} unvoiced library entries have the file {ref_file!r}")
    return hits[0]


def run_unvoiced(refs, c, root, *, destination=None):
    """One render against an unvoiced library entry. The recording is its entry's segment, the render its own last span of the same
    length (both high-passed at the fixed unvoiced corner first, the whole file at once); no onset is detected on either."""
    refs.band_hz = c.get("band_hz")
    ref_e = pick_unvoiced(refs, c.get("ref_file"))
    if c.get("ref_entry") is not None and c["ref_entry"] != ref_e:
        raise GraderRefusalError("IRPDECOMP_CONDITION_MISMATCH: supplied entry differs from the selected recording")
    check_performance(ref_e, c)
    raw, ours_meta = read_render(c)
    if refs.band_hz:
        raw = lowpass(raw, refs.band_hz)
    ref_y = refs.unvoiced_segment(ref_e)
    if len(raw) < len(ref_y):
        raise GraderRefusalError(f"IRPDECOMP_RENDER_SHORT: the render lasts {len(raw) / SR:.3f} s and the recording's segment {len(ref_y) / SR:.3f} s; "
                                 "an unvoiced pair compares the render's last span of the segment's length")
    start = len(raw) - len(ref_y)
    cand_y = unvoiced_highpass(raw)[start:]
    ours_meta["full_scale_pa"] = c.get("full_scale_pa")
    cand_meta = dict(note=c["note"], slot=c.get("slot"), unvoiced=True, ref_file=Path(ref_e["file"]).name,
                     **{k: c[k] for k in ("art", "dyn", *CONDITION_FIELDS) if c.get(k) is not None}, band_hz=c.get("band_hz"),
                     full_scale_pa=c.get("full_scale_pa"))  # what a regrade needs to rebuild the same candidate
    final = destination or Path(root) / c["family"] / (c.get("slot") or c["note"])
    return staged(final, lambda stage: _write_unvoiced_staged(stage, c["family"], c.get("slot") or c["note"], ref_e, refs, ref_y, cand_y, start / SR,
                                                              ours_meta, cand_meta))


def _write_unvoiced_staged(stage, family, slot, ref_e, refs, ref_y, cand_y, ours_start_s, ours_meta, cand_meta):
    ref_start = round(ref_e["start"] * SR)
    real = UnvoicedNote(ref_y, "real", ref_e.get("full_scale_pa"), refs.band_hz)
    ours = UnvoicedNote(cand_y, "the render", ours_meta.get("full_scale_pa"), refs.band_hz)
    nf = min(real.frames, ours.frames)
    dur = nf * HOP / SR
    off = real.level_db - ours.level_db
    ns = int(round(dur * SR))
    yr, yo = ref_y[:ns], cand_y[:ns] * 10 ** (off / 20)
    g = 0.7 / max(np.abs(yr).max(), np.abs(yo).max())
    write_wav(stage / "real.wav", yr * g)
    write_wav(stage / "ours.wav", yo * g)
    gaps = compare_unvoiced(ours, real)
    ruler = refs.unvoiced_ruler(ref_e)
    strict = ("other_take",) if ref_e["inst"] in REPEAT_ONLY else SAME_NOTE
    metrics = unvoiced_metric_rows(gaps, real, ours, ruler, strict_categories=strict)
    top_hz = float(refs.band_hz) if refs.band_hz else F_HI
    figs = dict(spectrogram=map_images("spectrogram", real, ours, off, stage, F_LO, top_hz),
                scalogram=map_images("scalogram", real, ours, off, stage, 60.0, top_hz))
    info = refs.info_of(ref_e)
    level = ("" if "level_db" in gaps else
             " No level row: " + " and ".join(w for w, s in (("the library entry declares no full_scale_pa", real.full_scale_pa), ("the render no --full-scale-pa", ours.full_scale_pa)) if s is None) + ".")
    pj = dict(
        schema="frankensim.instrument-pair.v1", family=family, note=slot, dynamic=ref_e["dyn"], duration_s=round(dur, 4),
        real=dict(reference_id=info.get("id"), file=info.get("name") or ref_e["file"],
                  source_sha256=info.get("source_sha256"), take_id=info.get("take_id"),
                  reference_wav_sha256=refs.wav_sha256[ref_e["file"]],
                  analysis_segment_s=[ref_start / SR, (ref_start + len(ref_y)) / SR],
                  condition={k: ref_e[k] for k in ("art", *CONDITION_FIELDS) if k in ref_e},
                  segment_s=[round(ref_e["start"], 4), round(ref_e["start"] + dur, 4)],
                  **({"source": dict(refs.external, id=info.get("id"))} if refs.external else {})),
        ours=dict(wav=str(ours_meta["wav"]), git_sha=ours_meta["git_sha"], observer=ours_meta["observer"], sample_rate=ours_meta["sample_rate"],
                  raw_wav_sha256=ours_meta["raw_wav_sha256"], recipe=ours_meta["recipe"],
                  **({"full_scale_pa": ours_meta["full_scale_pa"]} if ours_meta.get("full_scale_pa") is not None else {})),
        audio=dict(real="real.wav", ours="ours.wav", gain_db=20 * math.log10(g),
                   level_match=((f"Both clips are low-passed at {refs.band_hz:.0f} Hz (the render is valid only below it). " if refs.band_hz else "")
                                + f"Both clips are high-passed at {UNVOICED_HP_HZ[1]:.0f} Hz. One shared gain of {20 * math.log10(g):+.1f} dB puts the louder clip "
                                f"at 0.70 of full scale; the render was set {off:+.1f} dB beforehand so its mean power over the whole clip equals the recording's.")),
        alignment=dict(onset_real_s=None, onset_ours_s=None, highpass_hz=UNVOICED_HP_HZ[1], level_offset_db=off, band_hz=refs.band_hz,
                       segment_ours_s=[round(ours_start_s, 4), round(ours_start_s + dur, 4)],
                       method="unvoiced: no onset is detected; the recording is its library segment, the render its last span of the same length"),
        figures=figs, partials=None, metrics=metrics, verdicts=verdict_counts(metrics),
        ruler_with={cat: [r["with_"] for r in rs] for cat, rs in ruler.items()},
        decompose=dict(version=DECOMPOSE_VERSION, grader=GRADER_VERSION, library_note=f'{ref_e["file"]}@{ref_e["name"]}.{ref_e["dyn"]}', candidate=cand_meta,
                       mode="unvoiced", not_applicable=dict(UNVOICED_NA),
                       method="The measures that need no pitch, each as a voiced pair computes it, on the whole segment: no onset alignment, the "
                              f"{UNVOICED_HP_HZ[1]:.0f} Hz high-pass a note of 100 Hz and up gets, the 4096-point STFT, the cepstral lifter at its 20 Hz floor (30 ms)."
                              + level),
    )
    write_pair_record(stage, pj, ours_meta)
    return pj


_REFS = None


def _init(lib, wav, refs_json):
    global _REFS
    _REFS = Refs(lib, wav, refs_json)


# What is a fact about a note. An OSError is not (a moved directory, a full disk): it is the run's trouble and is never
# written into the data as a refusal. A render file that cannot be read IS a fact about the candidate: run_pair turns
# that one OSError into IRPDECOMP_RENDER_UNREADABLE.
REFUSALS = (OnsetMisaligned, GraderRefusalError, SystemExit, ValueError, IndexError, KeyError)
NOTE_REFUSALS = REFUSALS


def supersede_existing(d):
    """Move everything in note directory `d` (bar a superseded/ folder) into superseded/<UTC>/; nothing is deleted or
    overwritten. Returns the folder it moved into, or None if there was nothing to move."""
    old = [p for p in Path(d).iterdir() if p.name != "superseded" and not p.name.startswith(".staging")] if Path(d).is_dir() else []
    if not old:
        return None
    stamp, k = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), 1
    keep = Path(d) / "superseded" / stamp
    while keep.exists():  # never rename over an earlier superseded file
        k += 1
        keep = Path(d) / "superseded" / f"{stamp}-{k}"
    keep.mkdir(parents=True)
    for p in old:
        p.rename(keep / p.name)
    return keep


def refuse_pair(root, family, note, reason, render_sha=None, render_wav=None, dyn=None, *, destination=None):
    """Record that a note could not be graded, without deleting anything.

    Everything already in <root>/<family>/<note>/ (the old pair.json, audio, maps) is MOVED into
    superseded/<UTC>/, and pair.json is rewritten as a refusal record in the same contract: ours null,
    and a top-level `refused` {reason, render_sha, render_wav, time}. The page then says the note was
    refused and why, and leaves it out of the badge.
    """
    d = destination or Path(root) / family / note
    d.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    supersede_existing(d)
    rec = dict(schema="frankensim.instrument-pair.v1", family=family, note=note, dynamic=dyn, ours=None, partials=None, metrics=[],
               refused=dict(reason=str(reason), render_sha=render_sha, render_wav=str(render_wav) if render_wav else None,
                            time=now.strftime("%Y-%m-%dT%H:%M:%SZ"), decompose_version=DECOMPOSE_VERSION))
    (d / "pair.json").write_text(json.dumps(clean(rec), indent=1, allow_nan=False))
    return rec


def _written_since(root, family, note, epoch):
    """True if the note's pair.json is a reference-only pair written at or after `epoch` (seconds): a restarted run skips it."""
    p = Path(root) / family / note / "pair.json"
    try:
        return p.stat().st_mtime >= float(epoch) and json.loads(p.read_text()).get("ours") is None and not json.loads(p.read_text()).get("refused")
    except (OSError, ValueError):
        return False


def has_render(root, family, note):
    """True if <root>/<family>/<note>/pair.json already speaks for a render: ours filled in, or a refusal record that
    names the render it refused. A reference-only run leaves both alone."""
    try:
        j = json.loads((Path(root) / family / note / "pair.json").read_text())
    except (OSError, ValueError):
        return False
    return j.get("ours") is not None or bool((j.get("refused") or {}).get("render_sha"))


def _ref_job(args):
    """Reference-only pair for the first note of `notes` whose onset and pitch verify; every refusal is reported."""
    c, root = args
    refused = []
    for name in c["notes"]:
        if c.get("since") and _written_since(root, c["family"], name, c["since"]):
            return dict(family=c["family"], art=c["art"], note=name, ok=True, kept="already regenerated since --since", refused=refused)
        if has_render(root, c["family"], name):
            return dict(family=c["family"], art=c["art"], note=name, ok=True, kept="a graded or refused render pair is left untouched", refused=refused)
        try:
            pj = run_pair(_REFS, dict(c, note=name), root)
            return dict(family=c["family"], art=c["art"], note=name, ok=True, metrics=len(pj["metrics"]), refused=refused)
        except NOTE_REFUSALS as e:
            refused.append(dict(note=name, reason=str(e)))
            if (Path(root) / c["family"] / name / "pair.json").exists():  # an older pair of this note is stale: supersede it
                refuse_pair(root, c["family"], name, e, dyn=c.get("dyn"))
        except OSError as e:  # the run's own trouble (disk, a moved directory): reported, never written into the data as a refusal
            refused.append(dict(note=name, reason=f"I/O error, not a refusal: {e}"))
    return dict(family=c["family"], art=c["art"], ok=False, refused=refused)


def _say_set_aside(refs):
    for _, why in refs.unvoiced_refused:
        print(f"set aside: {why}", file=sys.stderr)


def _library(a):
    """The command's library, or a typed exit with no Traceback: a library that cannot be read or used stops the command before
    any note is graded, and nothing is recorded (the reason is the library's, not a note's). Unvoiced entries it set aside are
    printed; the rest of the library serves."""
    try:
        refs = Refs(a.lib, a.wav_dir, a.refs_json)
    except OSError as e:  # the run's own trouble, as everywhere: reported, never recorded as a refusal
        raise SystemExit(f"IRPDECOMP_LIBRARY_UNREADABLE: {e}") from None
    except REFUSALS as e:
        raise SystemExit(f"{e}\n(the library cannot be used: nothing was graded or recorded)") from None
    _say_set_aside(refs)
    return refs


def cmd_refs(a):
    """Reference-only pairs (ours null): four spread notes per family, mf, canonical articulation. A note whose
    onset or pitch does not verify emits nothing and the next-nearest note stands in; the refusal is printed."""
    refs = _library(a)
    jobs = []
    for inst in sorted({e["inst"] for e in refs.lib}):
        fam = family_of(inst)
        if a.family and fam not in a.family:
            continue
        es = [e for e in refs.lib if e["inst"] == inst and e["dyn"] == "mf"]
        art = canon_art({e["art"] for e in es})
        notes = sorted({e["note"] for e in es if e["art"] == art})
        if a.notes:  # exactly these notes (names, comma-separated), no fallback to a neighbour
            want = {midi_of(n) for n in a.notes.split(",")}
            centres = [k for k, m in enumerate(notes) if m in want]
        else:
            centres = list(range(len(notes))) if a.all else sorted({min(len(notes) - 1, int(q * len(notes))) for q in (0.1, 0.35, 0.6, 0.85)})
        reach = 0 if (a.all or a.notes) else min(4, max(1, len(notes) // 8))
        for ci in centres:
            order = [ci] + [ci + d * s_ for d in range(1, reach + 1) for s_ in (1, -1)]
            order = [k for k in order if 0 <= k < len(notes)]
            jobs.append((dict(family=fam, art=art, dyn="mf", notes=[name_of(notes[k]) for k in order], review=a.review, since=a.since), a.out))
    if a.jobs > 1:
        with ProcessPoolExecutor(min(a.jobs, 16), mp_context=multiprocessing.get_context("fork"), initializer=_init,
                                 initargs=(a.lib, a.wav_dir, a.refs_json)) as pool:
            # one instrument's notes go to one worker in turn: they share its range files and its analysed ruler notes
            res = list(pool.map(_ref_job, jobs, chunksize=4))
    else:
        _init(a.lib, a.wav_dir, a.refs_json)
        res = [_ref_job(j) for j in jobs]
    for r in res:
        print(json.dumps(r))
    raise SystemExit(0 if any(r["ok"] for r in res) else 1)


VARIANT_STATUSES = ("kept", "superseded", "dropped")


def variant_destination(root, family, name, status):
    """A trial, including one refused before grading, never displaces the selected pair."""
    destination = Path(root) / family / name
    if status != "kept":
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        destination = destination / "superseded" / f"{status}-{stamp}-{os.getpid()}"
        destination.mkdir(parents=True)
    return destination


def cmd_pair(a):
    if not a.unvoiced and a.family != "kit" and a.dyn is None:
        a.dyn = "mf"
    c = dict(family=a.family, note=a.note, dyn=a.dyn, art=a.art, ref_contains=a.ref_contains, band_hz=a.band_hz, wav=a.render, git_sha=a.git_sha, observer=a.observer, recipe=a.recipe, review=a.review,
             sul=a.sul, chain_refdir=a.chain_refdir, raw_wav_sha256=a.raw_wav_sha256, render_receipt=a.render_receipt,
             renderer_sha256=a.renderer_sha256, renderer_blake3=a.renderer_blake3, open_set_aside=a.open_set_aside,
             **{k: getattr(a, k) for k in CONDITION_FIELDS})
    if not all((a.render, a.git_sha, a.observer, a.recipe)):
        raise SystemExit("IRPDECOMP_USAGE: a render needs --git-sha, --observer and --recipe (the page shows them)")
    if a.unvoiced:
        if not a.ref_file:
            raise SystemExit("IRPDECOMP_USAGE: an unvoiced pair names its recording by --ref-file (it has no note to look one up by)")
        unused = [f for f, v in (("--ref-contains", a.ref_contains), ("--sul", a.sul), ("--chain-refdir", a.chain_refdir), ("--review", a.review)) if v]
        if unused:
            raise SystemExit(f"IRPDECOMP_USAGE: an unvoiced pair does not take {', '.join(unused)}")
        c.update(slot=a.slot, ref_file=a.ref_file, full_scale_pa=a.full_scale_pa)
    elif a.ref_file or a.full_scale_pa is not None:
        raise SystemExit("IRPDECOMP_USAGE: --ref-file and --full-scale-pa belong to --unvoiced")
    elif a.slot:
        c["slot"] = a.slot
    name = a.slot or a.note
    refs = _library(a)  # after the usage checks; a library fault is not the note's: typed, and the live pair is left as it is
    destination = variant_destination(a.out, a.family, name, a.variant_status)
    try:
        run = run_unvoiced if a.unvoiced else run_pair
        pj = run(refs, c, a.out, destination=destination)
    except REFUSALS as e:
        refuse_pair(a.out, a.family, name, e, a.git_sha, a.render, None if a.unvoiced else a.dyn, destination=destination)
        raise SystemExit(f"{e}\n(recorded as a refusal in {destination}/pair.json)")
    if a.variant_status != "kept":
        print(f"Archived {a.variant_status} trial in {destination}")
    for m in pj["metrics"]:
        top = max((r["value"] for r in m["ruler"]), default=None)
        verdict = f'not applicable: {m["not_applicable"]}' if m.get("not_applicable") else "no ruler" if top is None else ("inside" if m["gap"] is not None and m["gap"] <= top else "outside")
        print(f'{m["id"]:20s} gap {m["gap"] if m["gap"] is None else round(m["gap"], 3)!s:>9} {m["gap_unit"]:16s} real-vs-real max {top if top is None else round(top, 3)!s:>9}  {verdict}')
    if getattr(a, "append_ledger", None):
        import grade_ledger as gl
        repo_root = Path(__file__).resolve().parents[4]
        splits_path = Path(a.held_out_splits) if getattr(a, "held_out_splits", None) else repo_root / "data" / "instruments" / "held-out-notes.json"
        split = "tuned"
        prospective = False
        splits = {}
        if splits_path.is_file():
            splits = json.loads(splits_path.read_text(encoding="utf-8")).get("families") or {}
            fentry = splits.get(a.family) or {}
            prospective = name in (fentry.get("predeclared_future_held_out") or [])
            if prospective or name in (fentry.get("held_out") or []):
                split = "held_out"
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        variant_id = a.variant_id or ("current" if a.variant_status == "kept" else destination.name)
        row = gl.ledger_row_from_pair(
            a.family,
            name,
            pj,
            split=split,
            variant_status=a.variant_status,
            variant_id=variant_id,
            graded_utc=now_utc,
        )
        gl.check_pair_audio(pj, destination)
        ledger_path = Path(a.append_ledger)
        written = gl.append_or_supersede_row(ledger_path, row, prospective=prospective, splits=splits)
        print(f"grade-ledger: appended {written['row_id']} (split={written['split']}, status={a.variant_status}) to {ledger_path}")


def _batch_job(args):
    c, root = args
    name = c.get("slot") or c["note"]
    status = c.get("variant_status", "kept")
    result = dict(family=c["family"], note=name, wav=c.get("wav"), variant_status=status)
    try:
        destination = variant_destination(root, c["family"], name, status)
        if status != "kept":
            result["variant_id"] = destination.name
        try:
            if c.get("listening_only"):
                pj = run_listening(c, root, destination=destination)
            else:
                run = run_unvoiced if c.get("unvoiced") else run_pair
                pj = run(_REFS, c, root, destination=destination)
        except REFUSALS as e:
            refuse_pair(root, c["family"], name, e, c.get("git_sha"), c.get("wav"), c.get("dyn"), destination=destination)
            return dict(result, ok=False, error=str(e))
        return dict(result, ok=True, metrics=len(pj["metrics"]))
    except OSError as e:  # the run's own trouble: reported here, never recorded as a refusal, the note's pair untouched
        return dict(result, ok=False, error=f"I/O error, not a refusal: {e}")


def _batch_slot(indexed_jobs):
    return [(i, _batch_job(job)) for i, job in indexed_jobs]


def cmd_listen(a):
    c = dict(family=a.family, note=a.note, slot=a.slot, dyn=a.dyn, wav=a.render, git_sha=a.git_sha, observer=a.observer, recipe=a.recipe,
             reason=a.reason, band_hz=a.band_hz, full_scale_pa=a.full_scale_pa, raw_wav_sha256=a.raw_wav_sha256,
             render_receipt=a.render_receipt, renderer_sha256=a.renderer_sha256, renderer_blake3=a.renderer_blake3)
    try:
        pj = run_listening({k: v for k, v in c.items() if v is not None}, a.out)
    except REFUSALS as e:
        refuse_pair(a.out, a.family, a.slot or a.note, e, a.git_sha, a.render, a.dyn)
        raise SystemExit(f"{e}\n(recorded as a refusal in {a.out}/{a.family}/{a.slot or a.note}/pair.json)")
    print(f'listening-only pair written: {a.family}/{pj["note"]}  {pj["duration_s"]} s  ({pj["no_reference"]["reason"]})')


def cmd_batch(a):
    """Pair for every candidate in a JSON list of {family, note, wav, git_sha, observer, recipe, [dyn, art, sul, ref_contains]}."""
    _library(a)  # a library that cannot be used stops the batch here, typed, before any worker starts
    jobs = [(dict(c, dyn=c.get("dyn", "mf"), **({"chain_refdir": a.chain_refdir} if a.chain_refdir else {})), a.out)
            for c in json.loads(Path(a.candidates).read_text())]
    # Only distinct slots can publish in parallel. Revisions of one note must
    # see the preceding selection, just as in a single-worker run.
    slots = {}
    for i, (c, root) in enumerate(jobs):
        if c.get("variant_status", "kept") not in VARIANT_STATUSES:
            raise SystemExit(f"IRPDECOMP_USAGE: candidate {i} needs variant_status in {VARIANT_STATUSES}")
        path = Path(root) / c["family"] / (c.get("slot") or c["note"])
        slots.setdefault(path.resolve(), []).append((i, jobs[i]))
    if a.jobs > 1 and len(slots) > 1:
        with ProcessPoolExecutor(min(a.jobs, len(slots), 8), mp_context=multiprocessing.get_context("fork"), initializer=_init,
                                 initargs=(a.lib, a.wav_dir, a.refs_json)) as pool:
            res = [None] * len(jobs)
            for group in pool.map(_batch_slot, slots.values()):
                for i, result in group:
                    res[i] = result
    else:
        _init(a.lib, a.wav_dir, a.refs_json)
        res = [_batch_job(j) for j in jobs]
    for r in res:
        print(json.dumps(r))
    raise SystemExit(0 if all(r["ok"] for r in res) else 1)


def pair_report(pj):
    """Text table of one pair with a render: each metric's gap against the largest real-vs-real distance, worst first."""
    rows = []
    for m in pj["metrics"]:
        top = max((r["value"] for r in m["ruler"]), default=None)
        ratio = None if m["gap"] is None or not top else m["gap"] / top
        rows.append((ratio, m, top))
    rows.sort(key=lambda r: (r[0] is None, -(r[0] or 0)))
    o, al = pj["ours"], pj["alignment"]
    # an unvoiced pair has no onset (both null) and its measures that need a pitch are not applicable: shown as n/a, never formatted as numbers
    level = "level n/a" if al.get("level_offset_db") is None else f'ours set {al["level_offset_db"]:+.1f} dB'
    onset = ("onset n/a" if al.get("onset_ours_s") is None or al.get("onset_real_s") is None
             else f'onset {al["onset_ours_s"]:.3f} s / {al["onset_real_s"]:.3f} s')
    out = [f'{pj["family"]} {pj["note"]} {pj["dynamic"]}  ours {Path(o["wav"]).name} @{o["git_sha"]}  vs {pj["real"]["file"]}  '
           f'({level}; {onset})',
           f'  {"metric":34s} {"real":>10s} {"ours":>10s} {"gap":>9s}  {"ruler max":>9s} {"gap/max":>7s}']
    for ratio, m, top in rows:
        f = lambda v: "-" if v is None else f"{v:.4g}"  # noqa: E731
        out.append(f'  {m["label"] + " [" + m["gap_unit"] + "]":34.34s} {f(m["real"]):>10s} {f(m["ours"]):>10s} {f(m["gap"]):>9s}  {f(top):>9s} '
                   f'{("x" + format(ratio, ".2f")) if ratio is not None else "n/a" if m.get("not_applicable") else "no ruler":>7s}')
        if m["id"] == "tail_db" and m.get("not_applicable"):
            out.append(f'    {m["not_applicable"]}')
    return "\n".join(out)


def pair_view(pj):
    """{metric id: (gap, largest real-vs-real distance | None)} of a pair with a render."""
    return {m["id"]: (m["gap"], max((r["value"] for r in m["ruler"]), default=None)) for m in pj["metrics"] if m["gap"] is not None}


def diff_pairs(old, new):
    """What moved between two gradings of the same note: per metric the old and new gap, the old and new gap / ruler
    ratio (None where there is no ruler) and whether the verdict flipped, plus the inside/outside totals of each."""
    vo, vn = pair_view(old), pair_view(new)
    rows, tot = [], {"old": [0, 0], "new": [0, 0]}
    for mid in vn:
        if mid not in vo:
            continue
        (go, to), (gn, tn) = vo[mid], vn[mid]
        ro = None if not to else go / to
        rn = None if not tn else gn / tn
        for key, g, t in (("old", go, to), ("new", gn, tn)):
            if t is not None:
                tot[key][0 if g <= t else 1] += 1
        rows.append(dict(id=mid, label=next(m["label"] for m in new["metrics"] if m["id"] == mid), unit=next(m["gap_unit"] for m in new["metrics"] if m["id"] == mid),
                         gap_old=go, gap_new=gn, ratio_old=ro, ratio_new=rn,
                         flipped=(ro is not None and rn is not None and (ro <= 1.0) != (rn <= 1.0))))
    return rows, tot


def cmd_diff(a):
    """For every graded note that has an earlier grading in superseded/, print what moved against the real-vs-real ruler."""
    root = Path(a.out)
    for p in sorted(root.glob("*/*/pair.json")):
        pj = json.loads(p.read_text())
        if not pj.get("ours") or (a.family and pj["family"] not in a.family):
            continue
        prev = sorted((p.parent / "superseded").glob("*/pair.json")) if (p.parent / "superseded").is_dir() else []
        prev = [q for q in prev if not q.parent.name.startswith("dropped-")
                and (json.loads(q.read_text()).get("ours") or {}).get("git_sha") != pj["ours"]["git_sha"] and json.loads(q.read_text()).get("ours")]
        if a.against:  # compare with the newest earlier grading of a named render sha, not merely the latest different one
            prev = [q for q in prev if json.loads(q.read_text())["ours"]["git_sha"].startswith(a.against)]
        if not prev:
            continue
        old = json.loads(prev[-1].read_text())
        rows, tot = diff_pairs(old, pj)
        print(f'{pj["family"]} {pj["note"]}: {old["ours"]["git_sha"][:9]} -> {pj["ours"]["git_sha"][:9]}   inside {tot["old"][0]} -> {tot["new"][0]}, outside {tot["old"][1]} -> {tot["new"][1]}')
        for r in sorted(rows, key=lambda r: -abs((r["ratio_new"] or 0) - (r["ratio_old"] or 0))):
            if r["flipped"] or (r["ratio_old"] is not None and r["ratio_new"] is not None and abs(r["ratio_new"] - r["ratio_old"]) >= 0.5):
                arrow = "  FLIPPED" if r["flipped"] else ""
                print(f'    {r["label"]} [{r["unit"]}]: gap {r["gap_old"]:.4g} -> {r["gap_new"]:.4g}   x{r["ratio_old"]:.2f} -> x{r["ratio_new"]:.2f}{arrow}')


def cmd_report(a):
    root = Path(a.out)
    for p in sorted(root.glob("*/*/pair.json")):
        pj = json.loads(p.read_text())
        if pj.get("ours") and (not a.family or pj["family"] in a.family):
            print(pair_report(pj) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--lib", default=DEFAULTS["lib"])
        p.add_argument("--wav-dir", default=DEFAULTS["wav_dir"])
        p.add_argument("--refs-json", default=DEFAULTS["refs_json"])
        p.add_argument("--out", default=DEFAULTS["out"])
        p.add_argument("--review", action="store_true", help="also write review.png, an annotated sheet of every decomposition")
    def render_input(p):
        p.add_argument("--render", required=True)
        p.add_argument("--raw-wav-sha256", help="require this exact input WAV before any signal processing")
        p.add_argument("--render-receipt", help="check a matched piano report.json, percussion receipt, bar-strike Float32/PCM16 or music-render PCM record (BLAKE3 requires b3sum)")
        p.add_argument("--renderer-sha256", help="require this executable SHA-256 in the supplied render receipt")
        p.add_argument("--renderer-blake3", help="require this executable BLAKE3 digest in the supplied bar-strike receipt")

    p = sub.add_parser("pair")
    common(p)
    render_input(p)
    p.add_argument("--family", required=True)
    p.add_argument("--note", required=True)
    p.add_argument("--dyn", help="dynamic (default mf for pitched notes except kit). Declare explicitly for kit strokes")
    p.add_argument("--art", help="articulation, required for kit strokes including unvoiced cymbals")
    p.add_argument("--sul", help="require the named string of the reference recording, e.g. sulD")
    for field in CONDITION_FIELDS:
        p.add_argument("--" + field, help=f"declared performance {field} to match against the reference")
    p.add_argument("--ref-contains", help="substring of the library file name, to pick the string/session of the reference")
    p.add_argument("--band-hz", type=float, help="grade only up to this frequency: low-pass render, recording and ruler there (a render valid only below it)")
    p.add_argument("--git-sha")
    p.add_argument("--observer")
    p.add_argument("--recipe")
    p.add_argument("--chain-refdir", help="put the render through its reference session's recording chain (chain.py), reading the session's "
                                           "fetched files here (FRANKENSIM_REFERENCE_DIR); there is no default chain")
    p.add_argument("--slot", help="directory and note id of the pair when it differs from --note (a vowel at C3: C3-a; a fricative: s1-11-s-rig)")
    p.add_argument("--unvoiced", action="store_true", help="grade against an UNVOICED library entry (no pitch) named by --ref-file: only the measures "
                                                           "that need no pitch; --note is then a label, never read as a pitch")
    p.add_argument("--ref-file", help="with --unvoiced: the library entry's file (name, stem or path)")
    p.add_argument("--full-scale-pa", type=float, help="with --unvoiced: the pressure [Pa] of the render's full scale, for the level row")
    p.add_argument("--append-ledger", help="append a frankensim.instrument-grade-ledger.v1 JSONL row to this ledger path")
    p.add_argument("--open-set-aside", metavar="REASON", help="grade against a note that is set aside in held-out-notes.json, and record why")
    p.add_argument("--held-out-splits", help="held-out split manifest path (default data/instruments/held-out-notes.json)")
    p.add_argument("--variant-status", choices=VARIANT_STATUSES, default="kept",
                   help="only kept replaces the selected pair. Other trials go directly into its history")
    p.add_argument("--variant-id", help="explicit variant identifier for the appended ledger row")
    p.set_defaults(fn=cmd_pair)
    p = sub.add_parser("listen", help="a render with no recording to compare it with: audio, maps and the reason, no gaps")
    render_input(p)
    p.add_argument("--family", required=True)
    p.add_argument("--note", required=True, help="nominal note name (sets the high-pass corner only); nothing is compared with it")
    p.add_argument("--slot", help="directory and note id of the pair when it differs from --note")
    p.add_argument("--dyn", default="mf")
    p.add_argument("--git-sha", required=True)
    p.add_argument("--observer", required=True)
    p.add_argument("--recipe", required=True)
    p.add_argument("--reason", required=True, help="one sentence: why there is no recording to compare with")
    p.add_argument("--band-hz", type=float)
    p.add_argument("--full-scale-pa", type=float, help="retain the native render's amplitude at this declared Pa-to-PCM scale instead of peak-normalizing it")
    p.add_argument("--out", default=DEFAULTS["out"])
    p.set_defaults(fn=cmd_listen)
    p = sub.add_parser("batch")
    common(p)
    p.add_argument("candidates", help="JSON list. Only variant_status kept (default) replaces a slot. "
                   "Use dropped or superseded to archive other trials, including refusals.")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--chain-refdir", help="put the render through its reference session's recording chain (chain.py), reading the session's "
                                           "fetched files here (FRANKENSIM_REFERENCE_DIR); there is no default chain")
    p.set_defaults(fn=cmd_batch)
    p = sub.add_parser("refs")
    common(p)
    p.add_argument("--family", action="append")
    p.add_argument("--all", action="store_true", help="every mf note, not four spread ones")
    p.add_argument("--notes", help="only these notes, e.g. G5,C4 (with --family); no fallback to a neighbouring note")
    p.add_argument("--since", type=float, help="epoch seconds: skip notes whose reference-only pair.json is at least this new (resume a run)")
    p.add_argument("--jobs", type=int, default=1)
    p.set_defaults(fn=cmd_refs)
    p = sub.add_parser("diff", help="for every re-graded note, what moved against the real-vs-real ruler since the grading in superseded/")
    p.add_argument("--out", default=DEFAULTS["out"])
    p.add_argument("--family", action="append")
    p.add_argument("--against", help="sha (prefix) of the earlier grading to compare with")
    p.set_defaults(fn=cmd_diff)
    p = sub.add_parser("report", help="print each graded pair as a table, worst gap against its ruler first")
    p.add_argument("--out", default=DEFAULTS["out"])
    p.add_argument("--family", action="append")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
