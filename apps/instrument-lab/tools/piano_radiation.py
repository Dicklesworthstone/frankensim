"""Measure piano radiation in aligned 48 kHz mono/stereo recordings (issue #15).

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
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from verisim import SR, load


OCTAVES = (125, 250, 500, 1000, 2000, 4000, 8000)
WINDOW = round(0.020 * SR)


def detect_onset(audio):
    """First half-ms block above both the floor and -40 dB of the peak."""
    width = max(1, round(SR * 0.0005))
    complete = len(audio) // width
    if complete == 0:
        raise ValueError("clip too short for onset detection")
    # Preserve interaural timing and avoid cancellation between microphones.
    power = np.mean(audio[:complete * width].reshape(complete, width, -1) ** 2, axis=(1, 2))
    peak = power.max()
    if peak <= 0:
        raise ValueError("silent clip")
    # Admit a noise baseline only for a steady head preceding the peak.
    head = power[:40]
    lo, hi = np.percentile(head, [10, 90])
    floor = hi if power.argmax() >= len(head) and hi <= 100 * lo else 0.0
    indices = np.flatnonzero(power > max(peak * 1e-4, floor * 10))
    if not len(indices):
        raise ValueError("onset indistinguishable from noise; supply a measured onset")
    return int(indices[0] * width)


def spectrum(frames, window):
    """One-sided mean-square spectrum, retaining channels on the last axis."""
    count = frames.shape[-2]
    tapered = frames * window[:, None]
    power = abs(np.fft.rfft(tapered, axis=-2)) ** 2 / (count * np.dot(window, window))
    power[..., 1:(-1 if count % 2 == 0 else None), :] *= 2
    return np.fft.rfftfreq(count, 1 / SR), power


def octave_slopes(audio):
    """Post-attack decay from -5 to -25 dB, relative to each band's peak.

    The final 100 ms gives a conservative upper estimate of background. A fit
    requires its -25 dB endpoint to clear that level by 10 dB. Declare missing
    support on short, noisy, unexcited or nondecaying bands. Supply held notes
    for decay grading so a key release does not determine the measured slope.
    """
    n, hop = 2048, 240
    frames = np.lib.stride_tricks.sliding_window_view(audio, n, axis=0)[::hop].swapaxes(1, 2)
    f, power = spectrum(frames, np.hanning(n))
    times = (np.arange(len(frames)) * hop + n / 2) / SR
    power = np.concatenate((power, power.sum(axis=2, keepdims=True)), axis=2)
    peak = power.sum(axis=1).max(axis=0)
    result = [{} for _ in peak]
    for center in OCTAVES:
        band = (f >= center / math.sqrt(2)) & (f < center * math.sqrt(2))
        energy = power[:, band, :].sum(axis=1)
        for j, e in enumerate(energy.T):
            key = f"decay_{center}_db_per_s"
            result[j][key] = None
            post = np.flatnonzero(times >= 0.05)
            if not len(post):
                continue
            start = int(post[0] + np.argmax(e[post]))
            top = e[start]
            if top <= peak[j] * 1e-6:
                continue
            end_level = top * 10 ** (-25 / 10)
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
                    result[j][key] = slope
    return result


def describe(audio):
    """Windowed attack and post-attack pitch, and full-interval energy ratios."""
    if len(audio) < round(0.210 * SR):
        raise ValueError("analysis interval must cover the 200 ms window")
    if not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("invalid or silent analysis interval")
    metrics = octave_slopes(audio)
    for center in (10, 50, 200, None):
        if center is None:
            x, window, label = audio, np.ones(len(audio)), "total"
        else:
            start = round((center - 10) * 0.001 * SR)
            x, window, label = audio[start:start + WINDOW], np.hanning(WINDOW), f"{center}ms"
        f, p = spectrum(x, window)
        p = np.column_stack((p, p.sum(axis=1)))
        for j, power in enumerate(p.T):
            row, total = metrics[j], power.sum()
            if center is not None:
                row[f"centroid_{label}_hz"] = float(f @ power / total) if total else None
            for cutoff in ((2000, 2400, 5000, 6000) if center is None else (2000, 5000)):
                value = float(power[f > cutoff].sum() / total) if total else None
                row[f"fraction_above_{cutoff}_{label}"] = value
            if center is None:
                hi = power[(f >= 3000) & (f < 4000)].sum()
                lo = power[(f >= 200) & (f < 400)].sum()
                row["3_4khz_relative_to_200_400hz_db"] = float(10 * np.log10(hi / lo)) if hi and lo else None
    channels = ["mono"] if audio.shape[1] == 1 else ["left", "right"]
    return dict(zip([*channels, "power_sum"], metrics))


def measure(path, count, onset_ms):
    audio = load(path, channel=slice(None))
    if audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise ValueError(f"{path}: expected finite mono or stereo audio")
    start = detect_onset(audio) if onset_ms is None else round(onset_ms * SR / 1000)
    if start < 0 or start + count > len(audio):
        raise ValueError(f"{path}: requested interval extends outside the recording")
    return {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "onset_sample": start, "metrics": describe(audio[start:start + count])}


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
        count = round(args.duration * SR)
        if count < round(0.210 * SR):
            raise ValueError("--duration must be at least 0.21 s")
        takes = [measure(path, count, start) for path, start in zip(paths, starts)]
        if args.check_range and len({take["sha256"] for take in takes}) != len(takes):
            raise ValueError("range checking requires distinct candidate and reference files")
        report = {"format": "piano-radiation-v1", "case": args.case, "sample_rate_hz": SR,
                  "duration_samples": count, "candidate": takes[0], "references": takes[1:]}
        if args.check_range:
            report.update(compare(takes[0], takes[1:]))
            report["passed"] = not report["outside_or_missing"]
        print(json.dumps(report, allow_nan=False, indent=2))
    except (AssertionError, OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    return 1 if args.check_range and not report["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
