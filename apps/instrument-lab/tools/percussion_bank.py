#!/usr/bin/env python3
"""Score the native percussion WAV bank used by an mtdt final or draft mix."""
import argparse
from itertools import combinations
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import wave

from percussion_bench import (RANGES, check_shot, check_wire_pair, compare, convert_pressure_wav, digest,
                             read_pcm_shot, save, shot_metrics, validate_reference)
from percussion_cases import KIT_IDS, PIECES, SAMPLE_RATE

PIECE_NAMES = {**{p: p for p in PIECES}, **{name: p for p, name in KIT_IDS.items() if p != "snare-off"}}
SHA256 = re.compile("[0-9a-f]{64}")
PRESSURE_RENDERERS = ("vkplate-cpu", "vkplate-cuda")
PRESET_HEADS = "preset-recording-fitted"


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
                        or job.get("renderer", "percussion") not in ("percussion", *PRESSURE_RENDERERS)
                        or type(job["frames"]) is not int or not 1 <= job["frames"] <= 480000
                        or type(job["channels"]) is not int or job["channels"] not in (1, 2)):
                    raise ValueError(f"{name}: expected one matching native render job")
                args = job["argv"]
                if not isinstance(args, list) or not args or not all(isinstance(a, str) for a in args):
                    raise ValueError(f"{name}: invalid renderer arguments")
                if job.get("renderer") in PRESSURE_RENDERERS:
                    if pos or job["channels"] != 1 or args[0] != piece:
                        raise ValueError(f"{name}: expected one mono preset at the native strike position")
                elif piece.startswith("snare") and args[0] not in (piece + "-wav", piece + "-mic"):
                    raise ValueError(f"{name}: mismatched snare wire command")
                shots.append((v, pos, job))
        if not shots:
            raise ValueError(f"{label}: no planned WAVs")
    if not pieces or jobs:
        raise ValueError("empty percussion bank or percussion jobs missing from the mix layers")
    return pieces


def pressure_input(work, job, record, hashes):
    """Check the producer's actual completion and the relocated one-hit score."""
    args = job["argv"]
    backend = job["renderer"].removeprefix("vkplate-")
    piece = args[0]
    head = PRESET_HEADS if piece in ("kick", "snare", "snare-off", "tom-12", "tom-14") else None
    options = (["--preset-heads"] if head else []) + ["--backend", backend, "--airy", "f64"]
    if (piece not in ("kick", "snare", "snare-off", "tom-12", "tom-14", "hihat-closed", "hihat-open", "ride", "crash")
            or len(args) != 4 + len(options) or args[2] != "{OUT}" or args[4:] != options
            or not math.isclose(float(args[3]), job["frames"] / SAMPLE_RATE, abs_tol=1e-10)
            or job.get("drum_head_model") != head or record.get("drum_head_model") != head
            or job["full_scale_pa"] != 1 or record["full_scale_pa"] != 1):
        raise ValueError("producer preset, head model, duration or pressure units disagree")
    evidence = record.get("percussion_accelerator")
    if (not isinstance(evidence, dict) or evidence.get("backend") != backend
            or type(evidence.get("simulations")) is not int or evidence["simulations"] != 1
            or not isinstance(evidence.get("device"), str) or not evidence["device"]
            or type(evidence.get("seconds")) not in (float, int) or not math.isfinite(evidence["seconds"])
            or evidence["seconds"] < job["frames"] / SAMPLE_RATE - 0.005):
        raise ValueError(f"missing completed {backend} render for the planned duration")
    score = work / "drums" / (job["name"] + ".csv")
    with score.open("rb") as stream:
        data = stream.read(128)  # The producer writes one header and one (0, speed) row.
    if (Path(args[1]).name != score.name or len(data) == 128
            or hashlib.sha256(data).hexdigest() != hashes.get(args[1])):
        raise ValueError("strike score differs from the planned input")
    hit = re.fullmatch(rb"time_s,speed_m_s\r?\n0,([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)\r?\n?", data)
    if not hit or not 0 < (speed := float(hit[1])) <= 12:
        raise ValueError("expected one strike at 0 s with a positive speed up to 12 m/s")
    return dict(backend=backend, device=evidence["device"], drum_head_model=head,
                score_sha256=hashes[args[1]], strike_speed_m_s=speed)


def measure(work, job, piece, renderer, ref, *, out=None, pressure_full_scale_pa=None, hashes=None):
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
        if job.get("renderer") in PRESSURE_RENDERERS:
            row.update(pressure_input(work, job, record, hashes))
            converted = out / (name + ".pcm16.wav")
            convert_pressure_wav(wav, converted, pressure_full_scale_pa)
            row.update(pressure_full_scale_pa=pressure_full_scale_pa, pcm_file=converted.name,
                       pcm_sha256=digest(converted))
            wav = converted
        row["frames"], samples = read_pcm_shot(wav, piece, frames=job["frames"], channels=job["channels"])
        row.update(shot_metrics(samples, piece))
        seconds = record.get("wall_s")
        if type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0:
            row["wall_seconds"] = seconds
            row["wall_seconds_per_audio_second"] = seconds / (row["frames"] / SAMPLE_RATE)
        check_shot(row, ref)
    except (ValueError, TypeError, KeyError, OSError, EOFError, wave.Error) as exc:
        row["errors"].append(str(exc) or "incomplete WAV")
    return row


def grade_bank(work, *, out=None, pressure_full_scale_pa=None):
    path = work / "plan.json"
    report = {"schema": "frankensim-percussion-bank-check-v1", "audio_verdict": "fail",
              "pieces": {}, "errors": []}
    try:
        plan = json.loads(path.read_text())
        pieces = inventory(plan)
        identity = json.loads((work / "binaries.json").read_text())["percussion"]
        renderer = identity["sha256"]
        if not isinstance(renderer, str) or not SHA256.fullmatch(renderer):
            raise ValueError("invalid producer renderer digest")
        engine = identity.get("renderer", "percussion")
        if any(job.get("renderer", "percussion") != engine for cells in pieces.values() for _, _, job in cells):
            raise ValueError("planned percussion renderer differs from the producer binary")
        conversion = {}
        if engine in PRESSURE_RENDERERS:
            if identity.get("required_backend") != engine.removeprefix("vkplate-"):
                raise ValueError("missing or inconsistent required pressure backend")
            if (out is None or type(pressure_full_scale_pa) not in (int, float)
                    or not math.isfinite(pressure_full_scale_pa) or pressure_full_scale_pa <= 0):
                raise ValueError("pressure banks require a positive --pressure-full-scale-pa and output directory")
            conversion = dict(out=out, pressure_full_scale_pa=pressure_full_scale_pa, hashes=plan["input_sha256"])
            report["pressure_full_scale_pa"] = pressure_full_scale_pa
        elif pressure_full_scale_pa is not None:
            raise ValueError("--pressure-full-scale-pa applies only to vkplate pressure banks")
        ref = json.loads(RANGES.read_text())
        validate_reference(ref)
        report.update(plan_sha256=digest(path), renderer_sha256=renderer, renderer=engine,
                      reference_sha256=digest(RANGES), tier=plan["tier"],
                      absent_pieces=[p for p in PIECES if p not in pieces])
        snares = {"snare": {}, "snare-off": {}}
        for piece, cells in pieces.items():
            spec = ref["pieces"][piece]
            shots, variation = [], []
            for velocity, position, job in cells:
                shot = measure(work, job, piece, renderer, spec, **conversion)
                shot.update(velocity=velocity, position=position)
                shots.append(shot)
                if piece in snares:
                    # The wire switch is the only allowed command difference.
                    command = "snare-" if piece == "snare" else "snare-off-"
                    if engine in PRESSURE_RENDERERS and "metrics" in shot:
                        key = (velocity, position, shot["score_sha256"], job["frames"])
                        snares[piece][key] = shot
                    elif job["argv"][0] in (command + "wav", command + "mic"):
                        key = (velocity, position, job["argv"][0][len(command):],
                               tuple(job["argv"][1:]), job["frames"], job["channels"], job["full_scale_pa"])
                        snares[piece][key] = shot
            for a, b in combinations(shots, 2):
                for axis, bounds in spec["spread"].items():
                    fixed = "position" if axis == "velocity" else "velocity"
                    if a[fixed] != b[fixed] or a[axis] == b[axis]:
                        continue
                    if engine in PRESSURE_RENDERERS and axis == "velocity":
                        # Different MIDI labels can hit the same physical speed floor.
                        if ("strike_speed_m_s" not in a or "strike_speed_m_s" not in b
                                or a["strike_speed_m_s"] == b["strike_speed_m_s"]):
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
    parser.add_argument("--pressure-full-scale-pa", type=float,
                        help="one fixed PCM16 scale in Pa for all vkplate CPU or CUDA pressure shots")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a fresh directory")
    args.out.mkdir(parents=True)
    report = grade_bank(args.work, out=args.out, pressure_full_scale_pa=args.pressure_full_scale_pa)
    save(args.out / "bank-check.json", report)
    print(f"{report['audio_verdict']} {args.out / 'bank-check.json'}")
    return int(report["audio_verdict"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
