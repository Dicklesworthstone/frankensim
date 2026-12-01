#!/usr/bin/env python3
"""Score the native percussion WAV bank used by an mtdt final or draft mix."""
import argparse
from itertools import combinations
from collections.abc import Mapping
import json
import math
from pathlib import Path
import re
import sys
import wave

from percussion_bench import (RANGES, check_shot, check_wire_pair, compare, digest,
                             read_pcm_shot, save, shot_metrics, validate_reference)
from percussion_cases import KIT_IDS, PIECES, SAMPLE_RATE

PIECE_NAMES = {**{p: p for p in PIECES}, **{name: p for p, name in KIT_IDS.items() if p != "snare-off"}}
SHA256 = re.compile("[0-9a-f]{64}")


def inventory(plan):
    if plan["schema"] != "mtdt.frankensim_render.plan.v1" or plan["tier"] not in ("draft", "final"):
        raise ValueError("unsupported production plan")
    jobs = {}
    for job in plan["jobs"]:
        if job["tool"] == "percussion":
            if job["name"] in jobs:
                raise ValueError(f"duplicate percussion job {job['name']}")
            jobs[job["name"]] = job
    pieces = {}
    for label, spec in plan["drums"]["pieces"].items():
        piece = PIECE_NAMES.get(label)
        if piece is None or piece in pieces or spec.get("sampled"):
            raise ValueError(f"unsupported or duplicated native piece {label!r}")
        shots = []
        pieces[piece] = shots
        velocities = set()
        for layer in spec["layers"]:
            v = layer["velocity"]
            if (type(v) is not int or not 1 <= v <= 127 or v in velocities
                    or not isinstance(layer["wavs"], list) or not layer["wavs"]):
                raise ValueError(f"{label}: invalid velocity layer")
            velocities.add(v)
            for pos, wav in enumerate(layer["wavs"]):
                name = f"{label}_v{v:03d}_p{pos}"
                job = jobs.pop(name, None)
                if (wav != name + ".wav" or not job or Path(job["out"]).name != wav
                        or job.get("renderer", "percussion") != "percussion"
                        or type(job["frames"]) is not int or not 1 <= job["frames"] <= 480000
                        or type(job["channels"]) is not int or job["channels"] not in (1, 2)):
                    raise ValueError(f"{name}: expected one matching native PCM render job")
                args = job["argv"]
                if not isinstance(args, list) or not args or not all(isinstance(a, str) for a in args):
                    raise ValueError(f"{name}: invalid renderer arguments")
                if piece.startswith("snare") and args[0] not in (piece + "-wav", piece + "-mic"):
                    raise ValueError(f"{name}: mismatched snare wire command")
                shots.append((v, pos, job))
        if not shots:
            raise ValueError(f"{label}: no planned WAVs")
    if not pieces or jobs:
        raise ValueError("empty percussion bank or percussion jobs missing from the mix layers")
    return pieces


def measure(work, job, piece, renderer, ref):
    name = job["name"]
    row = {"id": name, "errors": []}
    try:
        wav = work / "drums" / (name + ".wav")
        record = json.loads((work / "logs" / (name + ".json")).read_text())
        row["wav_sha256"] = digest(wav)
        if (not isinstance(record, Mapping) or record["name"] != name or record["accepted"] is not True
                or record["exit"] != 0 or record["clipped_samples"] != 0
                or record["binary_sha256"] != renderer or record["out_sha256"] != row["wav_sha256"]):
            raise ValueError("producer receipt does not match the accepted, unclipped WAV and renderer")
        row["frames"], samples = read_pcm_shot(wav, piece, frames=job["frames"], channels=job["channels"])
        row.update(shot_metrics(samples))
        seconds = record.get("wall_s")
        if type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0:
            row["wall_seconds"] = seconds
            row["wall_seconds_per_audio_second"] = seconds / (row["frames"] / SAMPLE_RATE)
        check_shot(row, ref)
    except (ValueError, TypeError, KeyError, OSError, EOFError, wave.Error) as exc:
        row["errors"].append(str(exc) or "incomplete WAV")
    return row


def grade_bank(work):
    path = work / "plan.json"
    report = {"schema": "frankensim-percussion-bank-check-v1", "audio_verdict": "fail",
              "pieces": {}, "errors": []}
    try:
        plan = json.loads(path.read_text())
        pieces = inventory(plan)
        renderer = json.loads((work / "binaries.json").read_text())["percussion"]["sha256"]
        if not isinstance(renderer, str) or not SHA256.fullmatch(renderer):
            raise ValueError("invalid producer renderer digest")
        ref = json.loads(RANGES.read_text())
        validate_reference(ref)
        report.update(plan_sha256=digest(path), renderer_sha256=renderer,
                      reference_sha256=digest(RANGES), tier=plan["tier"],
                      absent_pieces=[p for p in PIECES if p not in pieces])
        snares = {"snare": {}, "snare-off": {}}
        for piece, cells in pieces.items():
            spec = ref["pieces"][piece]
            shots, variation = [], []
            for velocity, position, job in cells:
                shot = measure(work, job, piece, renderer, spec)
                shot.update(velocity=velocity, position=position)
                shots.append(shot)
                if piece in snares:
                    # The wire switch is the only allowed command difference.
                    command = "snare-" if piece == "snare" else "snare-off-"
                    if job["argv"][0] in (command + "wav", command + "mic"):
                        key = (velocity, position, job["argv"][0][len(command):],
                               tuple(job["argv"][1:]), job["frames"], job["channels"], job["full_scale_pa"])
                        snares[piece][key] = shot
            for a, b in combinations(shots, 2):
                for axis, bounds in spec["spread"].items():
                    fixed = "position" if axis == "velocity" else "velocity"
                    if a[fixed] != b[fixed] or a[axis] == b[axis]:
                        continue
                    metric = ref["spread_metric"]
                    value = (abs(a["metrics"][metric] - b["metrics"][metric])
                             if "metrics" in a and "metrics" in b else None)
                    comparison = {"axis": axis, "shots": [a["id"], b["id"]], "metric": metric,
                                  "value": value, "reference_range": bounds, "errors": []}
                    compare(comparison["errors"], axis + "_spread", value, bounds)
                    variation.append(comparison)
            report["pieces"][piece] = {"shots": shots, "variation": variation, "unobserved_axes": [
                axis for axis in spec["spread"] if not any(v["axis"] == axis for v in variation)]}
        on, off = snares["snare"], snares["snare-off"]
        report["snare_wire_comparisons"] = [check_wire_pair(shot, off[k], ref) for k, shot in on.items() if k in off]
        paired = {p[key] for p in report["snare_wire_comparisons"] for key in ("on", "off")}
        report["unpaired_snare_shots"] = [
            shot["id"] for piece in snares for shot in report["pieces"].get(piece, {}).get("shots", [])
            if shot["id"] not in paired]
        if all(not row["errors"] for p in report["pieces"].values() for row in p["shots"] + p["variation"]):
            report["audio_verdict"] = "pass"
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        report["errors"].append(str(exc))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="render work directory containing plan.json")
    parser.add_argument("--out", type=Path, required=True, help="fresh output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a fresh directory")
    args.out.mkdir(parents=True)
    report = grade_bank(args.work)
    save(args.out / "bank-check.json", report)
    print(f"{report['audio_verdict']} {args.out / 'bank-check.json'}")
    return int(report["audio_verdict"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
