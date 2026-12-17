"""Measurements for the percussion one-shot acceptance bench (issue #14).

All frequency and time windows are in physical units at the native sample rate.
Stereo microphones contribute energy independently. Energy shares and attack
timing use the same gain-independent analysis for recordings and renders.
Shares refer to the first two seconds after onset (or the available portion).
Only an already quiet tail can be extended to the calibrated horizon.
None denotes an unavailable observation (short clip, silent window, unexcited
octave, or insufficient observed decay), and must not count as a passing gate.
"""
from __future__ import annotations

import numpy as np
from scipy import fft, signal
from scipy.io import wavfile

from instrgrade.kitdecay import OCT, excited_octaves, observed_frames

OCTAVES = tuple(OCT)
CENTROID_TIMES_MS = (10, 50, 200, 1000)
# Same 50 dB relative range as the kit grader, applied to time windows here.
CENTROID_MIN_POWER_RATIO = 1e-5


def _spectrum(audio, sr, window=None):
    """One-sided energy by frequency, summed across microphones (Parseval)."""
    count = fft.next_fast_len(len(audio), real=True)
    tapered = audio if window is None else audio * window[:, None]
    power = (np.abs(fft.rfft(tapered, n=count, axis=0)) ** 2).sum(axis=1) / count
    power[1 : -1 if count % 2 == 0 else None] *= 2
    return fft.rfftfreq(count, 1 / sr), power


def _frame_power(power, width):
    count = len(power) // width
    return power[: count * width].reshape(count, width).mean(axis=1)


def quiet_tail(power, sr):
    """The reference bench permits extension only after 20 ms of quiet audio."""
    span = round(0.020 * sr)
    if len(power) < span:
        return False
    width = round(0.0005 * sr)
    rms_squared = np.convolve(power, np.ones(width) / width, mode="valid")
    return rms_squared[-(span - width + 1):].max() <= CENTROID_MIN_POWER_RATIO * rms_squared.max()


def aligned_recording(samples, frames, sr=48000):
    """Use a common FFT grid and decay horizon only after 20 ms of verified quiet."""
    if len(samples) >= frames:
        return samples[:frames]
    if len(samples) < round(0.020 * sr):
        return samples
    channels = samples.reshape(len(samples), -1).astype(np.float64)
    if quiet_tail(np.mean(channels**2, axis=1), sr):
        return np.pad(samples, [(0, frames - len(samples))] + [(0, 0)] * (samples.ndim - 1))
    return samples


def _rt60(frame_power, step_s, start_db, end_db):
    """Schroeder reverse integral, fitted over 0..-10 (EDT) or -5..-25 dB (T20).

    Both results are extrapolated to 60 dB. Require at least 6 dB of headroom
    below the end of the fit in the observed tail: even a truncated sustained
    tone's reverse integral would otherwise appear to reach -25 dB. Subtract
    the estimated stationary background before integrating.
    """
    tail_floor = float(frame_power[-max(10, len(frame_power) // 10):].mean())
    if frame_power.max() * 10 ** ((end_db - 6) / 10) <= tail_floor:
        return None
    integrated = np.cumsum((frame_power - tail_floor)[::-1])[::-1]
    if integrated[0] <= 0:
        return None
    db = 10 * np.log10(np.maximum(integrated / integrated[0], 1e-30))
    # A first contiguous crossing avoids fitting later noise fluctuations.
    begins, ends = np.flatnonzero(db <= start_db), np.flatnonzero(db <= end_db)
    if not len(begins) or not len(ends):
        return None
    first, last = int(begins[0]), int(ends[0])
    if last - first < 3:
        return None
    t = np.arange(last - first) * step_s
    slope = np.polyfit(t, db[first:last], 1)[0]
    return float(-60 / slope) if slope < 0 else None


def _decays(audio, sr, power, end):
    # A padded frame cannot prove a 40 dB drop or supply a decay fit.
    if end < round(0.020 * sr):
        return {"time_to_minus40_s": None,
                **{f"{method}_{fc}_s": None for fc in OCTAVES for method in ("edt", "t20")}}
    power = power[:end]
    # Preserve the calibrated horizon only for an already quiet recording.
    if end < len(audio) and not quiet_tail(power, sr):
        audio = audio[:end]
    excited = excited_octaves(audio[:end], sr)
    width = max(1, round(0.001 * sr))
    dt = width / sr
    result = {}
    full_peak = _frame_power(power, width).max()
    for center in OCTAVES:
        edt, t20 = None, None
        low, high = center / np.sqrt(2), center * np.sqrt(2)
        if high < sr / 2 and center in excited:
            # Causal octave filters avoid wrapping the file cut into the onset.
            sos = signal.butter(3, (low, high), btype="bandpass", fs=sr, output="sos")
            filtered = signal.sosfilt(sos, audio, axis=0)
            energy = _frame_power(np.mean(filtered**2, axis=1), width)
            peak = int(energy[:end // width].argmax())
            tail = energy[peak:]
            observed = energy[peak:end // width]
            if energy[peak] > full_peak * 1e-6 and len(observed) >= 20:
                # A quiet broadband tail can still contain a sustained mode.
                # Each fit must already exist before any permitted extension.
                edt = _rt60(observed, dt, 0, -10)
                t20 = _rt60(observed, dt, -5, -25)
                if len(tail) > len(observed):
                    if edt is not None:
                        edt = _rt60(tail, dt, 0, -10)
                    if t20 is not None:
                        t20 = _rt60(tail, dt, -5, -25)
        result[f"edt_{center}_s"] = edt
        result[f"t20_{center}_s"] = t20

    # Time from the broadband peak until the 10 ms RMS stays 40 dB below
    # it through the observed tail, with at least one full frame of evidence.
    broad_width = max(1, round(0.010 * sr))
    broad = _frame_power(power, broad_width)
    peak = int(broad.argmax())
    last_loud = int(np.flatnonzero(broad >= broad[peak] * 1e-4)[-1])
    # A final incomplete frame cannot establish a full quiet frame, but its
    # observed energy can disprove decay. Do not discard a late burst simply
    # because the file length is not an integer multiple of 10 ms.
    remainder = power[len(broad) * broad_width:]
    quiet_remainder = not len(remainder) or remainder.mean() < broad[peak] * 1e-4
    result["time_to_minus40_s"] = (
        (last_loud + 1 - peak) * broad_width / sr
        if last_loud < len(broad) - 1 and quiet_remainder else None
    )
    return result


def describe(samples, sample_rate_hz, *, centroid_states=None, recorded_frames=None):
    """Measure one finite mono or multichannel shot. Samples are frames first."""
    sr = sample_rate_hz
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    if not isinstance(sr, (int, np.integer)) or sr <= 20000:
        raise ValueError("sample rate must resolve the 3-10 kHz snare band")
    if audio.ndim != 2 or not audio.shape[1] or len(audio) < round(0.020 * sr):
        raise ValueError("expected at least 20 ms of audio, in frames by channels")
    if not np.isfinite(audio).all():
        raise ValueError("nonfinite audio sample")
    scale = np.max(np.abs(audio))
    if scale == 0 or not np.any(np.ptp(audio, axis=0)):
        raise ValueError("silent or constant recording")
    audio = audio / scale
    power = np.mean(audio**2, axis=1)
    width = max(1, round(0.0005 * sr))
    # Causal half-ms RMS; integrate only existing samples at an abrupt onset
    # (the preceding samples are silence). Thresholds below are in power.
    envelope = np.convolve(power, np.ones(width) / width, mode="full")[:len(power)]
    peak = envelope.max()
    rise10 = int(np.flatnonzero(envelope >= peak * 0.10**2)[0])
    rise90 = int(np.flatnonzero(envelope >= peak * 0.90**2)[0])
    # Use the first sample at the -40 dB crossing; starting with silence in the
    # file must not move a click relative to the spectral analysis windows.
    onset = int(np.flatnonzero(envelope >= peak * 1e-4)[0])
    audio, power = audio[onset:], power[onset:]
    # The optional calibrated extension is not an observed microphone window.
    recorded = audio if recorded_frames is None else audio[:max(0, recorded_frames - onset)]
    if len(recorded) < round(0.020 * sr):
        raise ValueError("less than 20 ms of audio after onset")
    # Use the same observed endpoint for centroids and decay. A terminal
    # digital gate cannot complete a Hann window or establish quiet.
    end = observed_frames(recorded, sr)
    recorded = recorded[:end]
    f, p = _spectrum(audio[:2 * sr], sr)
    total = p.sum()
    result = {
        "attack_ms": (rise90 - rise10) * 1000 / sr,
        "fraction_above_2000": float(p[f > 2000].sum() / total),
        "fraction_above_5000": float(p[f > 5000].sum() / total),
        "fraction_below_120": float(p[f < 120].sum() / total),
        "fraction_3000_10000": float(p[(f >= 3000) & (f <= 10000)].sum() / total),
    }
    # The rectangular click window includes a transient at its first sample.
    half = round(0.010 * sr)
    f, p = _spectrum(audio[:half], sr)
    click = p[f > 5000].sum()
    result["first_10ms_fraction_above_5000"] = float(click / p.sum()) if p.sum() > 0 else None
    result["first_10ms_above_5000_fraction_of_total"] = float(click / total)

    window = np.hanning(2 * half)
    # Convert window energy to mean channel power before comparing with the
    # peak envelope. A recorded tail 50 dB down can be microphone background.
    min_window_energy = peak * CENTROID_MIN_POWER_RATIO * (window @ window) * audio.shape[1]
    for ms in CENTROID_TIMES_MS:
        center = round(ms * 0.001 * sr)
        clip = recorded[center - half:center + half]
        centroid = None
        state = "short"
        if len(clip) == len(window):
            f, p = _spectrum(clip, sr, window)
            energy = p.sum()
            state = "quiet"
            if energy > min_window_energy:
                centroid = float((f * p).sum() / energy)
                state = "observed"
        key = f"centroid_{ms}ms_hz"
        result[key] = centroid
        if centroid_states is not None:
            centroid_states[key] = state
    result.update(_decays(audio, sr, power, end))
    return result


def measure_wav(path, *, max_frames=None, centroid_states=None):
    """Read native-rate integer PCM or IEEE float WAV, including 24-bit PCM."""
    sr, samples = wavfile.read(path)
    if samples.dtype == np.uint8:
        samples = samples.astype(np.float64) - 128
    return describe(samples[:max_frames], sr, centroid_states=centroid_states)
