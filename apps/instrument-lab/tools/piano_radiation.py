"""Measure piano radiation in aligned native-rate mono/stereo recordings (issue #15).

From apps/instrument-lab:
  uv run --with numpy --with pillow python tools/piano_radiation.py hero.wav
  uv run --with numpy --with pillow python tools/piano_radiation.py a3-mf.wav \
    --case A3-mf-held-pedal-up --reference take1.wav --reference take2.wav --check-range

Use independent takes of the same note, strike dynamic, hold time and receiver
setup. --check-range gates on the observed extrema of the supplied takes. Its
scope is that case; one recording is useful for diagnostics only. Exit 1 for
an out-of-range or unmeasurable required result, 2 for invalid inputs. All
inputs must cover the requested interval. Prefer manual acoustic onsets for
recorded reference work. --onsets-ms lists candidate first, then each reference.
Use --duration 8.28 and an explicit segment start for the issue's groove ratios;
centroid and decay descriptors are meaningful only for isolated strikes.
If an octave returns above -25 dB after crossing it, measurement_support.decay_rebounds
keeps the original post-peak fit for inspection. Only a sustained drop can supply a decay grade.
The period, when resolved, describes recurring dips in octave power.
Rates must be at least 24 kHz. Inputs are never resampled; the comparison uses
the lowest input Nyquist frequency as its common spectral ceiling.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from verisim import SR, read_wav


OCTAVES = (125, 250, 500, 1000, 2000, 4000, 8000)
# Observation support, not an acoustic acceptance target. The 10 dB clearance
# agrees with detect_onset/refscreen; the fallback is percussion_metrics' 50 dB
# relative window range. Lead-in durations follow instrgrade.refscreen.
MINIMUM_SNR_DB = 10.0
RELATIVE_FLOOR_DB = -50.0
BACKGROUND_MIN_SECONDS = 0.040
BACKGROUND_GUARD_SECONDS = 0.020


def _analysis_band(sample_rate_hz, max_frequency_hz=None):
    if not isinstance(sample_rate_hz, (int, np.integer)) or sample_rate_hz < 24000:
        raise ValueError("sample rate must be an integer of at least 24000 Hz to resolve the complete 8 kHz octave")
    ceiling = sample_rate_hz / 2 if max_frequency_hz is None else max_frequency_hz
    if not math.isfinite(ceiling) or not 0 < ceiling <= sample_rate_hz / 2:
        raise ValueError("max_frequency_hz must be finite, positive and at or below the input Nyquist frequency")
    return float(ceiling)


def detect_onset(audio, sample_rate_hz=SR):
    """First half-ms block above both the floor and -40 dB of the peak."""
    _analysis_band(sample_rate_hz)
    width = max(1, round(sample_rate_hz * 0.0005))
    complete = len(audio) // width
    if complete == 0:
        raise ValueError("clip too short for onset detection")
    # Preserve interaural timing and avoid cancellation between microphones.
    power = np.mean(audio[:complete * width].reshape(complete, width, -1) ** 2, axis=(1, 2))
    peak = power.max()
    if peak <= 0:
        raise ValueError("silent clip")
    # Admit a noise baseline only for a steady head preceding the peak.
    head = power[:round(0.020 * sample_rate_hz / width)]
    lo, hi = np.percentile(head, [10, 90])
    floor = hi if power.argmax() >= len(head) and hi <= 100 * lo else 0.0
    indices = np.flatnonzero(power > max(peak * 1e-4, floor * 10))
    if not len(indices):
        raise ValueError("onset indistinguishable from noise; supply a measured onset")
    return int(indices[0] * width)


def spectrum(frames, window, sample_rate_hz=SR):
    """One-sided mean-square spectrum, retaining channels on the last axis."""
    _analysis_band(sample_rate_hz)
    count = frames.shape[-2]
    tapered = frames * window[:, None]
    power = abs(np.fft.rfft(tapered, axis=-2)) ** 2 / (count * np.dot(window, window))
    power[..., 1:(-1 if count % 2 == 0 else None), :] *= 2
    return np.fft.rfftfreq(count, 1 / sample_rate_hz), power


def _decay_rebound(energy, times, top, end_level, window_s):
    """Describe completed dips after entering the decay fit range.

    A recurring minimum measures envelope motion. Pressure alone cannot tell
    whether it came from unison strings, the soundboard or the receiver.
    """
    # Nearly equal maxima can swap order on different sample clocks. Count
    # from the first entry within 5 dB of the peak so earlier cycles survive.
    first = int(np.argmax(energy >= top * 10 ** (-5 / 10)))
    energy, times = energy[first:], times[first:]
    edges = np.diff((energy <= end_level).astype(np.int8))
    returns = np.flatnonzero(edges == -1) + 1
    if not len(returns):
        return None
    # The final descent may have no return and cannot supply a minimum.
    falls = np.flatnonzero(edges == 1) + 1
    dips = [a + int(energy[a:b].argmin()) for a, b in zip(falls, returns)]
    period = None
    if len(dips) >= 3:
        # Resolve two or more full periods. Each sampled minimum can be
        # displaced by half a hop, hence at most two hops between spacings.
        gaps = np.diff(dips)
        hop_s = times[1] - times[0]
        contrast = 10 ** (MINIMUM_SNR_DB / 10)
        if (gaps.min() * hop_s >= window_s and np.ptp(gaps) <= 2
                and all(energy[a:b].max() >= contrast * max(energy[a], energy[b])
                        for a, b in zip(dips, dips[1:]))):
            period = float((times[dips[-1]] - times[dips[0]]) / len(gaps))
    return {"first_crossing_s": float(times[falls[0]]), "completed_dips": len(dips),
            "return_peak_db": float(10 * np.log10(energy[returns[0]:].max() / top)),
            "post_peak_fit_db_per_s": None, "period_s": period}


def _octave_statistics(audio, sample_rate_hz=SR, *, max_frequency_hz=None):
    """Post-attack decay from -5 to -25 dB, relative to each band's peak.

    The final 100 ms gives a conservative upper estimate of background. A fit
    requires its -25 dB endpoint to clear that level by 10 dB. Declare missing
    support on short, noisy, unexcited or nondecaying bands. Supply held notes
    for decay grading so a key release does not determine the measured slope.
    """
    ceiling = _analysis_band(sample_rate_hz, max_frequency_hz)
    n, hop = round(2048 * sample_rate_hz / SR), round(0.005 * sample_rate_hz)
    frames = np.lib.stride_tricks.sliding_window_view(audio, n, axis=0)[::hop].swapaxes(1, 2)
    f, power = spectrum(frames, np.hanning(n), sample_rate_hz)
    if ceiling < sample_rate_hz / 2:
        selected = f <= ceiling
        f, power = f[selected], power[:, selected, :]
    times = (np.arange(len(frames)) * hop + n / 2) / sample_rate_hz
    power = np.concatenate((power, power.sum(axis=2, keepdims=True)), axis=2)
    peak = power.sum(axis=1).max(axis=0)
    result = [{} for _ in peak]
    rebounds = [{} for _ in peak]
    for center in OCTAVES:
        band = (f >= center / math.sqrt(2)) & (f < center * math.sqrt(2))
        energy = power[:, band, :].sum(axis=1)
        for j, e in enumerate(energy.T):
            key = f"decay_{center}_db_per_s"
            result[j][key] = None
            if center * math.sqrt(2) > ceiling:
                continue  # A partial octave cannot establish its decay.
            post = np.flatnonzero(times >= 0.05)
            if not len(post):
                continue
            start = int(post[0] + np.argmax(e[post]))
            top = e[start]
            if top <= peak[j] * 1e-6:
                continue
            end_level = top * 10 ** (-25 / 10)
            # A beat null can cross -25 dB long before the sound dies away.
            # Report it even if the clip is too short for a decay fit.
            rebound = _decay_rebound(e[post[0]:], times[post[0]:], top, end_level, n / sample_rate_hz)
            if rebound is not None:
                rebounds[j][key] = rebound
            if np.median(e[times >= times[-1] - 0.100]) * 10 >= end_level:
                continue
            lower = np.flatnonzero(e[start:] <= end_level)
            if not len(lower):
                continue
            end = start + int(lower[0])
            upper = np.flatnonzero(e[start:end] <= top * 10 ** (-5 / 10))
            if not len(upper):
                continue
            begin = start + int(upper[0])
            # Omit the first sample below -25 dB (possibly digital silence).
            if end - begin >= 5:
                db = 10 * np.log10(e[begin:end])
                slope = float(np.polyfit(times[begin:end], db, 1)[0])
                if slope < 0:
                    if rebound is None:
                        result[j][key] = slope
                    else:
                        rebound["post_peak_fit_db_per_s"] = slope
    return result, peak, rebounds


def octave_slopes(audio, sample_rate_hz=SR, *, max_frequency_hz=None):
    """Post-attack octave decay; unavailable fits remain explicit None values."""
    return _octave_statistics(audio, sample_rate_hz, max_frequency_hz=max_frequency_hz)[0]


def _band_powers(f, power):
    bands = {"total": power.sum(axis=0)}
    for cutoff in (2000, 2400, 5000, 6000):
        bands[f"above_{cutoff}"] = power[f > cutoff].sum(axis=0)
    for lo, hi in ((200, 400), (3000, 4000)):
        bands[f"{lo}_{hi}"] = power[(f >= lo) & (f < hi)].sum(axis=0)
    return bands


def _describe(audio, sample_rate_hz=SR, *, max_frequency_hz=None, background=None):
    """Descriptors plus observation support, using only the common audio band."""
    ceiling = _analysis_band(sample_rate_hz, max_frequency_hz)
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise ValueError("expected mono or stereo audio in frames by channels")
    if len(audio) < round(0.210 * sample_rate_hz):
        raise ValueError("analysis interval must cover the 200 ms window")
    if not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("invalid or silent analysis interval")
    metrics, peak, rebounds = _octave_statistics(audio, sample_rate_hz, max_frequency_hz=ceiling)
    channels = ["mono"] if audio.shape[1] == 1 else ["left", "right"]
    channels.append("power_sum")
    unavailable = {channel: {key: "power rebound above -25 dB after the first crossing" for key in band}
                   for channel, band in zip(channels, rebounds)}
    noise, method = None, "relative_peak_fallback"
    window_samples = round(0.020 * sample_rate_hz)
    if background is not None:
        frames = np.lib.stride_tricks.sliding_window_view(background, window_samples, axis=0)
        frames = frames[::window_samples].swapaxes(1, 2)
        f, power = spectrum(frames, np.hanning(window_samples), sample_rate_hz)
        selected = f <= ceiling
        power = power[:, selected, :].mean(axis=0)
        noise = _band_powers(f[selected], np.column_stack((power, power.sum(axis=1))))
        method = "pre_onset_noise" if np.any(background) else "pre_onset_silence"

    def background_reason(value, band, channel):
        if noise is not None and noise[band][channel] > 0:
            if value <= noise[band][channel] * 10 ** (MINIMUM_SNR_DB / 10):
                return f"{band} power at or below pre-onset background + {MINIMUM_SNR_DB:g} dB"
        return None

    for center in (10, 50, 200, None):
        if center is None:
            x, window, label = audio, np.ones(len(audio)), "total"
        else:
            start = round((center - 10) * 0.001 * sample_rate_hz)
            x, window, label = audio[start:start + window_samples], np.hanning(window_samples), f"{center}ms"
        f, p = spectrum(x, window, sample_rate_hz)
        if ceiling < sample_rate_hz / 2:
            selected = f <= ceiling
            f, p = f[selected], p[selected]
        p = np.column_stack((p, p.sum(axis=1)))
        bands = _band_powers(f, p)
        for j, power in enumerate(p.T):
            row, total = metrics[j], power.sum()
            reasons = unavailable[channels[j]]
            reason = "zero total power" if not total else background_reason(total, "total", j)
            if noise is None and total <= peak[j] * 10 ** (RELATIVE_FLOOR_DB / 10):
                reason = f"total power at or below peak {RELATIVE_FLOOR_DB:g} dB; no sufficient pre-onset background"
            if center is not None:
                key = f"centroid_{label}_hz"
                row[key] = float(f @ power / total) if reason is None else None
                if reason:
                    reasons[key] = reason
            for cutoff in ((2000, 2400, 5000, 6000) if center is None else (2000, 5000)):
                key, band = f"fraction_above_{cutoff}_{label}", f"above_{cutoff}"
                missing = ("band outside common spectral ceiling" if cutoff >= ceiling else
                           reason or background_reason(bands[band][j], band, j))
                row[key] = float(bands[band][j] / total) if missing is None else None
                if missing:
                    reasons[key] = missing
            if center is None:
                key = "3_4khz_relative_to_200_400hz_db"
                hi, lo = bands["3000_4000"][j], bands["200_400"][j]
                missing = ("band outside common spectral ceiling" if ceiling < 4000 else
                           reason or background_reason(hi, "3000_4000", j) or
                           background_reason(lo, "200_400", j))
                if not hi or not lo:
                    missing = missing or "zero power in ratio numerator or denominator"
                row[key] = float(10 * np.log10(hi / lo)) if missing is None else None
                if missing:
                    reasons[key] = missing
    for channel, row in zip(channels, metrics):
        for key, value in row.items():
            if value is None and key not in unavailable[channel]:
                unavailable[channel][key] = "insufficient octave decay support"
    support = {"method": method, "minimum_snr_db": MINIMUM_SNR_DB,
               "relative_floor_db": RELATIVE_FLOOR_DB,
               "background_samples": 0 if background is None else len(background),
               "background_power": None if noise is None else {
                   channel: {band: float(values[j]) for band, values in noise.items()}
                   for j, channel in enumerate(channels)},
               "peak_power": dict(zip(channels, map(float, peak))),
               "unavailable_metrics": unavailable, "decay_rebounds": dict(zip(channels, rebounds))}
    return dict(zip(channels, metrics)), support


def describe(audio, sample_rate_hz=SR, *, max_frequency_hz=None):
    """Windowed pitch and energy ratios; quiet windows lack observation support.

    Without pre-onset audio, use a conservative -50 dB relative-to-peak guard.
    measure() instead uses measured background when the recording supplies it.
    """
    return _describe(audio, sample_rate_hz, max_frequency_hz=max_frequency_hz)[0]


def measure(path, duration_s, onset_ms, *, max_frequency_hz=None):
    """Measure a physical interval on the file's own clock, without resampling."""
    path = Path(path)
    sample_rate_hz, audio = read_wav(path, channel=slice(None))
    ceiling = _analysis_band(sample_rate_hz, max_frequency_hz)
    if not math.isfinite(duration_s) or duration_s < 0.210:
        raise ValueError("analysis duration must be finite and at least 0.21 s")
    count = round(duration_s * sample_rate_hz)
    if audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise ValueError(f"{path}: expected finite mono or stereo audio")
    if onset_ms is not None and (not math.isfinite(onset_ms) or onset_ms < 0):
        raise ValueError("onset must be finite and nonnegative")
    start = detect_onset(audio, sample_rate_hz) if onset_ms is None else round(onset_ms * sample_rate_hz / 1000)
    if start < 0 or start + count > len(audio):
        raise ValueError(f"{path}: requested interval extends outside the recording")
    # Keep the clip edge and attack out of the noise estimate, without filtering
    # the whole recording and leaking the attack backwards into its baseline.
    guard = round(BACKGROUND_GUARD_SECONDS * sample_rate_hz)
    background = audio[guard:max(guard, start - guard)]
    if len(background) < round(BACKGROUND_MIN_SECONDS * sample_rate_hz):
        background = None
    metrics, support = _describe(audio[start:start + count], sample_rate_hz,
                                 max_frequency_hz=ceiling, background=background)
    support["background_sample_range"] = None if background is None else [guard, start - guard]
    return {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "sample_rate_hz": sample_rate_hz, "duration_samples": count,
            "duration_seconds": count / sample_rate_hz, "onset_sample": start,
            "analysis_band_hz": [0.0, ceiling],
            "metrics": metrics, "measurement_support": support}


def compare(candidate, references):
    """A matched empirical range; missing candidates cannot pass a measured band."""
    failures, unsupported = [], []
    channels = candidate["metrics"]
    if any(ref["metrics"].keys() != channels.keys() for ref in references):
        raise ValueError("candidate and reference layouts must match")
    for channel, metrics in channels.items():
        decay_bands = 0
        for key, value in metrics.items():
            # The groove diagnostics have no cross-instrument target.
            if key == "3_4khz_relative_to_200_400hz_db" or key in (
                "fraction_above_2400_total", "fraction_above_6000_total"
            ):
                continue
            observed = [r["metrics"][channel][key] for r in references]
            if None in observed:
                unsupported.append([channel, key])
                if not key.startswith("decay_"):
                    failures.append({"channel": channel, "metric": key, "reason": "reference unavailable"})
                continue
            decay_bands += key.startswith("decay_")
            lo, hi = min(observed), max(observed)
            if value is None or not lo <= value <= hi:
                failures.append({"channel": channel, "metric": key, "candidate": value, "range": [lo, hi]})
        if not decay_bands:
            failures.append({"channel": channel, "reason": "no jointly measurable octave decay"})
    return {"outside_or_missing": failures, "unsupported_reference_metrics": unsupported}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--case", help="note, dynamic, hold and receiver setup for a matched comparison")
    parser.add_argument("--duration", type=float, default=1.5, help="common analysis interval in seconds")
    parser.add_argument("--onsets-ms", nargs="+", type=float, help="one acoustic onset per input, in input order")
    parser.add_argument("--check-range", action="store_true", help="exit 1 outside the observed reference range")
    args = parser.parse_args()
    if args.check_range and (len(args.reference) < 2 or not args.case):
        parser.error("--check-range requires a named case and at least two matched independent references")
    paths = [args.candidate, *args.reference]
    starts = args.onsets_ms if args.onsets_ms is not None else [None] * len(paths)
    if len(starts) != len(paths):
        parser.error("--onsets-ms requires one value for each input")
    try:
        rates = [read_wav(path)[0] for path in paths]
        ceiling = min(_analysis_band(rate) for rate in rates)
        takes = [measure(path, args.duration, start, max_frequency_hz=ceiling)
                 for path, start in zip(paths, starts)]
        if args.check_range and len({take["sha256"] for take in takes}) != len(takes):
            raise ValueError("range checking requires distinct candidate and reference files")
        report = {"format": "piano-radiation-v2", "case": args.case, "sample_rates_hz": rates,
                  "duration_seconds": args.duration, "analysis_band_hz": [0.0, ceiling],
                  "candidate": takes[0], "references": takes[1:]}
        if args.check_range:
            report.update(compare(takes[0], takes[1:]))
            report["passed"] = not report["outside_or_missing"]
        print(json.dumps(report, allow_nan=False, indent=2))
    except (AssertionError, OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    return 1 if args.check_range and not report["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
