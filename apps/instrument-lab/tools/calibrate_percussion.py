#!/usr/bin/env python3
"""Rebuild the issue #14 percussion bench ranges from pinned original recordings.

python apps/instrument-lab/tools/calibrate_percussion.py --cache /tmp/percussion --fetch

Without --fetch, uses the verified local cache only. FFmpeg decodes the original
channels at the renderer's 48 kHz / PCM16 resolution without level adjustment.
Each specimen is measured over the same finite horizon as its candidate.
"""
import argparse
import hashlib
import itertools
import math
import json
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
from scipy.io import wavfile

from percussion_cases import SAMPLE_RATE, analysis_frames
from percussion_metrics import CENTROID_MIN_POWER_RATIO, CENTROID_TIMES_MS, describe

DATA = Path(__file__).resolve().parents[3] / "data" / "instruments"
SOURCES = DATA / "percussion-reference-sources.json"
RANGES = DATA / "percussion-reference-ranges.json"
SPREAD = "fraction_above_2000"
WIRE = "fraction_3000_10000"


def verified_source(row, cache, fetch):
    name = Path(unquote(urlsplit(row["url"]).path)).name
    path = cache / name
    if not path.is_file():
        if not fetch:
            raise ValueError(f"missing {name} in {cache} (supply --fetch for acquisition)")
        request = urllib.request.Request(row["url"], headers={
            "User-Agent": "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)"})
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = response.read(row["bytes"] + 1)
        verify_bytes(payload, row)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(payload)
        Path(tmp.name).replace(path)
    verify_bytes(path.read_bytes(), row)
    return path


def verify_bytes(payload, row):
    if len(payload) != row["bytes"] or hashlib.sha256(payload).hexdigest() != row["sha256"]:
        raise ValueError(f"source integrity check failed for {row['url']}")


def aligned_recording(samples, frames):
    """Limit the observation to the native render horizon.

    Extend a shorter recording only if every half-ms RMS in its last 20 ms
    is already at least 50 dB below its peak. A cut-off ringing cymbal ends
    where recording stopped; adding zeroes there would manufacture a decay.
    """
    if len(samples) >= frames:
        return samples[:frames]
    mono_or_stereo = samples.reshape(len(samples), -1).astype(np.float64)
    power = np.mean(mono_or_stereo**2, axis=1)
    width = round(0.0005 * SAMPLE_RATE)
    if len(power) >= round(0.020 * SAMPLE_RATE):
        rms_squared = np.convolve(power, np.ones(width) / width, mode="valid")
        tail = rms_squared[-(round(0.020 * SAMPLE_RATE) - width + 1):]
        if tail.max() <= CENTROID_MIN_POWER_RATIO * rms_squared.max():
            return np.pad(samples, [(0, frames - len(samples))] + [(0, 0)] * (samples.ndim - 1))
    return samples


def measure(path, wav, frames):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(path),
                    "-map", "0:a:0", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(wav)], check=True)
    sr, samples = wavfile.read(wav)
    if sr != SAMPLE_RATE or samples.dtype != np.int16:
        raise ValueError(f"{path}: reference decode did not produce native 48 kHz PCM16")
    states = {}
    metrics = describe(aligned_recording(samples, frames), sr, centroid_states=states)
    return metrics, states


def bounds(values):
    # Eight significant digits preserve the observed scale while keeping the
    # committed table stable across ordinary floating-point FFT differences.
    def outward(value, rounding):
        unit = 10 ** (math.floor(math.log10(abs(value))) - 7) if value else 1
        return float(format(rounding(value / unit) * unit, ".8g"))

    return [outward(min(values), math.floor), outward(max(values), math.ceil)]


def calibrated_piece(group, shots):
    ranges, unavailable = {}, {}
    for key in shots[0]["metrics"]:
        measured = [s["metrics"][key] for s in shots if s["metrics"][key] is not None]
        if len(measured) >= 2:
            ranges[key] = bounds(measured)
        else:
            unavailable[key] = f"observed in {len(measured)} of {len(shots)} recordings"

    kit = [s for s in shots if s["source"] == "virtuosity"]
    velocity, position, repeat = [], [], []
    for a, b in itertools.combinations(kit, 2):
        delta = abs(a["metrics"][SPREAD] - b["metrics"][SPREAD])
        if a["velocity"] != b["velocity"] and a["position"] == b["position"] and a["take"] == b["take"]:
            velocity.append(delta)
        if a["velocity"] == b["velocity"] and a["position"] != b["position"] and a["take"] == b["take"]:
            position.append(delta)
        if a["velocity"] == b["velocity"] and a["position"] == b["position"] and a["take"] != b["take"]:
            repeat.append(delta)

    # Iowa names normal and bell positions at the same nominal dynamic.
    iowa = [s for s in shots if s["source"] == "iowa"]
    for a, b in itertools.combinations(iowa, 2):
        if a["dynamic"] == b["dynamic"] and a["position"] != b["position"]:
            position.append(abs(a["metrics"][SPREAD] - b["metrics"][SPREAD]))

    spread = {"velocity": bounds(velocity)}
    basis = "no impact location for a pedal closure"
    if group != "hihat-pedal":
        spread["position"] = bounds(position or repeat)
        basis = ("contrasts between named strike locations at fixed velocity"
                 if position else "repeat hits at fixed velocity (location unlabelled)")
    quiet_counts = {key: sum(s.get("centroid_states", {}).get(key) == "quiet" for s in shots)
                    for key in (f"centroid_{ms}ms_hz" for ms in CENTROID_TIMES_MS)}
    return {"reference_group": group, "recordings": len(shots), "ranges": ranges,
            "centroid_quiet_counts": quiet_counts,
            "unavailable": unavailable, "spread": spread, "position_basis": basis}


def calibrate(manifest, cache, fetch):
    samples = []
    horizons = {}
    for piece, group in manifest["groups"].items():
        frames = analysis_frames(piece)
        if horizons.setdefault(group, frames) != frames:
            raise ValueError(f"{group}: grouped kit sizes require the same reference horizon")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "sample.wav"
        for row in manifest["recordings"]:
            path = verified_source(row, cache, fetch)
            metrics, states = measure(path, wav, horizons[row["group"]])
            samples.append({**row, "metrics": metrics, "centroid_states": states})
    groups = {}
    for group in sorted(set(manifest["groups"].values())):
        groups[group] = calibrated_piece(group, [s for s in samples if s["group"] == group])
    # Match microphone, relative velocity (MIDI selection in the original SFZ),
    # and named strike location on the same physical snare with wires on/off.
    snare = {g: {(s["position"], s["velocity"], s["take"]): s["metrics"][WIRE] for s in samples
                 if s["source"] == "virtuosity" and s["group"] == g} for g in ("snare", "snare-off")}
    if snare["snare"].keys() != snare["snare-off"].keys() or not snare["snare"]:
        raise ValueError("snare-on/off calibration is missing a matched pair")
    deltas = [val - snare["snare-off"][key] for key, val in snare["snare"].items()]
    return {"schema": "percussion-reference-ranges-v1", "source_manifest": SOURCES.name,
            "spread_metric": SPREAD, "snare_wire_metric": WIRE, "snare_wire_delta": bounds(deltas),
            "pieces": {piece: groups[group] for piece, group in manifest["groups"].items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="original audio, verified against SHA-256")
    parser.add_argument("--fetch", action="store_true", help="download missing recordings")
    parser.add_argument("--output", type=Path, default=RANGES)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(SOURCES.read_text())
    result = calibrate(manifest, args.cache, args.fetch)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
