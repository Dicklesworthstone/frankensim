#!/usr/bin/env python3
"""Rebuild the issue #14 percussion bench ranges from pinned original recordings.

python apps/instrument-lab/tools/calibrate_percussion.py --cache /tmp/percussion --fetch

Without --fetch, uses the verified local cache only. FFmpeg decodes the original
channels and native rate without level adjustment. The analyser is the same one
used on candidate renders.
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

from percussion_metrics import measure_wav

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
        with urllib.request.urlopen(row["url"], timeout=90) as response:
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


def measure(path, wav):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(path),
                    "-map", "0:a:0", "-c:a", "pcm_f32le", str(wav)], check=True)
    return measure_wav(wav)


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
    return {"reference_group": group, "recordings": len(shots), "ranges": ranges,
            "unavailable": unavailable, "spread": spread, "position_basis": basis}


def calibrate(manifest, cache, fetch):
    samples = []
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "sample.wav"
        for row in manifest["recordings"]:
            path = verified_source(row, cache, fetch)
            samples.append({**row, "metrics": measure(path, wav)})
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
