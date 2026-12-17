#!/usr/bin/env python3
"""Gate newly rendered or existing percussion one-shots against measured recordings."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import warnings
import wave

import numpy as np
from scipy.io import wavfile

from percussion_cases import EXAMPLE, KIT_IDS, PIECES, SAMPLE_RATE, analysis_frames, cases, public_piece
from percussion_metrics import CENTROID_TIMES_MS, OCTAVES, aligned_recording, describe
from percussion_receipt import read_receipt

ROOT = EXAMPLE.parents[3]
RANGES = ROOT / "data/instruments/percussion-reference-ranges.json"
METRICS = {"attack_ms", "fraction_above_2000", "fraction_above_5000",
           "fraction_below_120", "fraction_3000_10000", "first_10ms_fraction_above_5000",
           "first_10ms_above_5000_fraction_of_total", "time_to_minus40_s"}
METRICS.update(f"centroid_{t}ms_hz" for t in CENTROID_TIMES_MS)
METRICS.update(f"{name}_{f}_s" for name in ("edt", "t20") for f in OCTAVES)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def validate_range(bounds):
    if (not isinstance(bounds, list) or len(bounds) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
            or bounds[1] < bounds[0]):
        raise ValueError(f"invalid calibration range {bounds!r}")


def validate_reference(ref):
    if (ref["schema"] != "percussion-reference-ranges-v1" or set(ref["pieces"]) != set(PIECES)
            or ref["spread_metric"] != "fraction_above_2000" or ref["snare_wire_metric"] != "fraction_3000_10000"):
        raise ValueError("unknown or incomplete percussion calibration")
    validate_range(ref["snare_wire_delta"])
    for name, spec in ref["pieces"].items():
        ranges, missing = set(spec["ranges"]), set(spec["unavailable"])
        required = {"attack_ms", "fraction_above_2000", "fraction_above_5000",
                    "first_10ms_fraction_above_5000", "centroid_10ms_hz"}
        if (ranges | missing != METRICS or ranges & missing or not required <= ranges
                or not any(key.startswith("edt_") for key in ranges)
                or not any(key.startswith("t20_") for key in ranges)
                or spec["recordings"] < 2):
            raise ValueError(f"{name}: incomplete measured descriptor inventory")
        axes = {"velocity"} if name == "hihat-pedal" else {"velocity", "position"}
        if set(spec["spread"]) != axes:
            raise ValueError(f"{name}: missing measured variation axis")
        quiet = spec["centroid_quiet_counts"]
        if (set(quiet) != {f"centroid_{t}ms_hz" for t in CENTROID_TIMES_MS}
                or any(type(n) is not int or not 0 <= n <= spec["recordings"] for n in quiet.values())):
            raise ValueError(f"{name}: invalid quiet-window counts")
        for interval in [*spec["ranges"].values(), *spec["spread"].values()]:
            validate_range(interval)


def compare(errors, name, value, bounds):
    if value is None or not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
        errors.append({"metric": name, "value": value, "reference_range": bounds})


def read_pcm_shot(path, piece, *, frames=None, channels=None):
    """Read native PCM; require an intact payload with headroom in every channel."""
    with wave.open(str(path), "rb") as audio:
        count, mics = audio.getnframes(), audio.getnchannels()
        if (audio.getframerate() != SAMPLE_RATE or audio.getsampwidth() != 2
                or audio.getcomptype() != "NONE" or mics not in (1, 2)):
            raise ValueError("expected a 48 kHz signed 16-bit PCM mono or stereo WAV")
        if (frames is not None and count != frames) or (channels is not None and mics != channels):
            raise ValueError("WAV payload and native receipt do not match the requested render")

        def checked_pcm(data, expected_frames, part):
            if len(data) != expected_frames * mics * 2:
                raise ValueError(f"truncated WAV {part}")
            values = np.frombuffer(data, dtype="<i2")
            # The quantized payload cannot distinguish saturation from a
            # rounded full-scale peak. Neither establishes unclipped audio.
            if np.any((values == -32768) | (values == 32767)):
                raise ValueError("PCM reaches full scale; clipping cannot be excluded")
            return values

        limit = min(count, analysis_frames(piece))
        samples = checked_pcm(audio.readframes(limit), limit, "payload").reshape(limit, mics)
        # Spectral analysis has a fixed horizon, but saturation or truncation
        # anywhere in the delivered WAV must still fail. Keep tail reads bounded.
        remaining = count - limit
        while remaining:
            chunk = min(remaining, 65536)
            checked_pcm(audio.readframes(chunk), chunk, "tail")
            remaining -= chunk
    return count, samples


def convert_pressure_wav(source, destination, full_scale_pa):
    """Export float pressure with the native PCM scale, preserving every frame."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", wavfile.WavFileWarning)
            rate, pressure = wavfile.read(source, mmap=True)
    except (ValueError, EOFError, struct.error, wavfile.WavFileWarning) as error:
        raise ValueError(f"invalid or truncated pressure WAV: {error}") from error
    channels = 1 if pressure.ndim == 1 else pressure.shape[1] if pressure.ndim == 2 else 0
    if (rate != SAMPLE_RATE or pressure.dtype.kind != "f" or pressure.dtype.itemsize not in (4, 8)
            or channels not in (1, 2)):
        raise ValueError("expected a 48 kHz float32 or float64 pressure mono or stereo WAV")
    partial = destination.with_suffix(destination.suffix + ".partial")
    with partial.open("xb") as stream, wave.open(stream, "wb") as audio:
        audio.setparams((channels, 2, SAMPLE_RATE, len(pressure), "NONE", "not compressed"))
        for start in range(0, len(pressure), 65536):
            values = np.asarray(pressure[start:start + 65536], dtype=np.float64)
            if not np.all(np.isfinite(values)):
                raise ValueError("pressure WAV contains nonfinite samples")
            # Match fs-couple::pcm_wav: division precedes multiplication, and
            # Rust rounds ties away from zero (NumPy's rint uses ties to even).
            with np.errstate(over="ignore"):
                scaled = values / full_scale_pa * 32767.0
            if not np.all(np.isfinite(scaled)):
                raise ValueError("pressure exceeds PCM headroom at the requested full scale")
            rounded = np.trunc(scaled)
            rounded += np.copysign(np.abs(scaled - rounded) >= 0.5, scaled)
            if np.any((rounded <= -32768) | (rounded >= 32767)):
                raise ValueError("PCM reaches full scale; increase --pressure-full-scale-pa")
            audio.writeframesraw(rounded.astype("<i2").tobytes())
    partial.rename(destination)


def shot_metrics(samples, piece=None):
    states = {}
    aligned = samples if piece is None else aligned_recording(samples, analysis_frames(piece), SAMPLE_RATE)
    recorded = min(len(samples), len(aligned))
    metrics = describe(aligned, SAMPLE_RATE, centroid_states=states, recorded_frames=recorded)
    return {"analysis_frames": len(aligned), "quiet_extension_frames": len(aligned) - recorded,
            "channels": samples.shape[1], "sample_rate_hz": SAMPLE_RATE,
            "centroid_states": states, "metrics": metrics}


def measure_render(partial, wav, log, shot, row):
    diagnostics = log.read_text()
    native = read_receipt(diagnostics, shot["args"][0])
    row["native_receipt"] = native
    if native["frames"] != shot["frames"] or native["command"] != shot["args"][0]:
        raise ValueError("native receipt does not match the requested render")
    _, samples = read_pcm_shot(partial, shot["piece"], frames=shot["frames"],
                               channels=native.get("channels"))
    if partial != wav:
        partial.rename(wav)
    row["wav_sha256"] = digest(wav)
    row["wall_seconds_per_audio_second"] = row["wall_seconds"] / (native["frames"] / SAMPLE_RATE)
    clips = re.search(r"^pressure WAV: .*?\bclips=(\d+),", diagnostics, re.MULTILINE)
    if clips and int(clips[1]):
        row["errors"].append(f"{clips[1]} clipped samples in the renderer's PCM export")
    row.update(shot_metrics(samples, shot["piece"]))


def render(binary, shot, cwd, out, deadline):
    stem = "{piece}-v{velocity}-p{position}".format(**shot)
    wav = out / (stem + ".wav")
    partial = out / (stem + ".wav.partial")
    log = out / (stem + ".log")
    row = {**shot, "id": stem, "errors": [], "bench_verdict": "fail"}
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        row["errors"].append("shard time budget exhausted before launch")
        return row
    start = time.monotonic()
    try:
        with partial.open("xb") as audio, log.open("xb") as stderr:
            run = subprocess.run([str(binary), *shot["args"]], cwd=cwd, stdout=audio,
                                 stderr=stderr, timeout=remaining, check=False)
        row["wall_seconds"] = time.monotonic() - start
        if run.returncode:
            raise ValueError(f"renderer exit {run.returncode}; see {log.name}")
        measure_render(partial, wav, log, shot, row)
    except subprocess.TimeoutExpired:
        row["errors"].append("renderer timed out")
    except (ValueError, OSError, EOFError, wave.Error) as error:
        row["errors"].append(str(error))
    row.setdefault("wall_seconds", time.monotonic() - start)
    return row


def public_render_key(shot, renderer_sha):
    """Bind the public native command and its input cards independently of output path."""
    args = list(shot["args"])
    for i, token in enumerate(shot["args"]):
        if token in ("--drum-spec", "--snare-spec", "--mallet-spec", "--radiation-spec", "--shell-profile"):
            args[i + 1] = {"card_sha256": digest(Path(args[i + 1]))}
        elif token.startswith("--") and token not in ("--analytic-newton", "--impact-substeps",
                "--head-stretching", "--microphone-right", "--strike-speed-m-s", "--strike-position-m"):
            return None  # Additional renderer options can introduce new input files.
    if args[0] == "hihat-wav":
        # Explicit shell paths in pedal variants may point into this run's output.
        card = Path(args[1])
        records = []
        for line in card.read_text().splitlines():
            fields = line.split("#", 1)[0].strip().split(",")
            if fields[0] == "shell":
                fields[3] = {"profile_sha256": digest(card.parent / fields[3])}
            records.append(fields)
        args[1] = {"hihat_records": records}
    recipe = ["public-percussion-render-v1", renderer_sha, shot["piece"], shot["velocity"],
              shot["position"], args, os.environ.get("FRANKENSIM_BEM_THREADS")]
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def checkpoint(out, row, key):
    """Publish the checkpoint atomically after the WAV and log are complete."""
    stem = row["id"]
    path = out / (stem + ".checkpoint.json")
    temp = path.with_suffix(".partial")
    save(temp, {"schema": "percussion-render-checkpoint-v1", "render_key": key,
                "wav_sha256": row["wav_sha256"], "log_sha256": digest(out / (stem + ".log")),
                "wall_seconds": row["wall_seconds"]})
    temp.replace(path)


def reuse_render(previous, out, shot, key):
    """Regrade verified native output; cached metrics and verdicts are never inputs."""
    stem = "{piece}-v{velocity}-p{position}".format(**shot)
    try:
        info = json.loads((previous / (stem + ".checkpoint.json")).read_text())
        if (not isinstance(info, dict) or info.get("schema") != "percussion-render-checkpoint-v1"
                or info.get("render_key") != key):
            return None
        elapsed = info["wall_seconds"]
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
            return None
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            wav, log = (Path(tmp) / (stem + ext) for ext in (".wav", ".log"))
            for path in (wav, log):
                shutil.copyfile(previous / path.name, path)
            if digest(log) != info["log_sha256"] or digest(wav) != info["wav_sha256"]:
                return None
            row = {**shot, "id": stem, "errors": [], "bench_verdict": "fail",
                   "wall_seconds": elapsed, "reused_from": str(previous)}
            measure_render(wav, wav, log, shot, row)
            wav.replace(out / wav.name)
            log.replace(out / log.name)
            return row
    except (KeyError, ValueError, EOFError, OSError, wave.Error):
        return None


def check_shot(shot, ref):
    # Some short articulations have finished sounding at a later checkpoint.
    # Accept silence there only if it was observed in at least two recordings.
    # A missing window (e.g. a short file) is never evidence of silence.
    states = shot.get("centroid_states", {})
    quiet_counts = ref["centroid_quiet_counts"]
    for metric, bounds in ref["ranges"].items():
        if states.get(metric) == "quiet" and quiet_counts.get(metric, 0) >= 2:
            continue
        compare(shot["errors"], metric, shot["metrics"][metric], bounds)
    for metric in ref["unavailable"]:
        if quiet_counts.get(metric, 0) >= 2 and states.get(metric) != "quiet":
            shot["errors"].append({"metric": metric, "state": states.get(metric), "expected": "quiet"})


def check_piece(shots, ref, spread_metric):
    grouped = {(s["velocity"], s["position"]): s for s in shots}
    comparisons = []
    for a in shots:
        if "metrics" not in a:
            continue
        check_shot(a, ref)
        for axis, bounds in ref["spread"].items():
            key = ((1, a["position"]) if axis == "velocity" else (a["velocity"], 1))
            if a[axis] != 0:
                continue
            b = grouped[key]
            value = None
            if "metrics" in b:
                value = abs(a["metrics"][spread_metric] - b["metrics"][spread_metric])
            check = {"axis": axis, "metric": spread_metric, "shots": [a["id"], b["id"]],
                     "value": value, "reference_range": bounds}
            comparisons.append(check)
            errors = []
            compare(errors, axis + "_spread", value, bounds)
            for shot in (a, b):
                shot["errors"].extend(errors)
    return comparisons


def check_wire_pair(on, off, ref):
    value = None
    if "metrics" in on and "metrics" in off:
        metric = ref["snare_wire_metric"]
        value = on["metrics"][metric] - off["metrics"][metric]
    bounds = ref["snare_wire_delta"]
    for shot in (on, off):
        compare(shot["errors"], "snare_wire_delta", value, bounds)
    return {"on": on["id"], "off": off["id"], "value": value, "reference_range": bounds}


def grade_wavs(piece, wav, off_wav, out, pressure_full_scale_pa=None):
    if pressure_full_scale_pa is not None and (not math.isfinite(pressure_full_scale_pa)
                                               or pressure_full_scale_pa <= 0):
        raise ValueError("pressure full scale must be positive and finite")
    ref = json.loads(RANGES.read_text())
    validate_reference(ref)
    out.mkdir(parents=True, exist_ok=False)
    shots = []
    report = {"schema": "frankensim-percussion-wav-check-v1", "reference_sha256": digest(RANGES),
              "shots": shots}
    files = [(piece, wav)]
    if off_wav is not None:
        files.append(("snare-off", off_wav))
    for label, path in files:
        shot = {"id": label, "file": str(path), "errors": []}
        shots.append(shot)
        try:
            if pressure_full_scale_pa is not None:
                shot.update(source_file=str(path), source_sha256=digest(path),
                            pressure_full_scale_pa=pressure_full_scale_pa)
                converted = out / (label + ".pcm16.wav")
                shot["file"] = str(converted)
                convert_pressure_wav(path, converted, pressure_full_scale_pa)
                path = converted
            shot["wav_sha256"] = digest(path)
            shot["frames"], samples = read_pcm_shot(path, label)
            shot.update(shot_metrics(samples, label))
            check_shot(shot, ref["pieces"][label])
        except (ValueError, OSError, EOFError, wave.Error) as error:
            shot["errors"].append(str(error) or "incomplete WAV header")
    if off_wav is not None:
        report["snare_wire_comparison"] = check_wire_pair(shots[0], shots[1], ref)
    report["audio_verdict"] = "fail" if any(s["errors"] for s in shots) else "pass"
    save(out / "wav-check.json", report)
    return report


def bench(binary, out, budget, selected, kit=None, resume_from=None):
    deadline = time.monotonic() + budget
    if resume_from is not None and (kit is not None or not resume_from.is_dir()):
        raise ValueError("resuming requires a previous public-kit output directory")
    ref = json.loads(RANGES.read_text())
    validate_reference(ref)
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(kit.read_text())["pieces"] if kit else None
    cwd = kit.parent if kit else inputs
    report = {"schema": "frankensim-percussion-bench-v1", "renderer_sha256": digest(binary),
              "reference_sha256": digest(RANGES), "budget_seconds": budget,
              "scope": list(selected), "pieces": {}, "bench_verdict": "fail"}
    if kit:
        report["kit_manifest_sha256"] = digest(kit)
    planned = []
    reused_seconds = 0.0
    for piece in selected:
        result = {"bench_verdict": "fail", "shots": [],
                  "unavailable_reference_metrics": ref["pieces"][piece]["unavailable"]}
        report["pieces"][piece] = result
        pending = []
        planned.append((piece, result, pending))
        try:
            spec = manifest[KIT_IDS.get(piece, piece)] if kit else public_piece(piece, inputs)
            for shot in cases(piece, spec, cwd, inputs):
                key = public_render_key(shot, report["renderer_sha256"]) if kit is None else None
                row = None
                if resume_from is not None and key is not None:
                    row = reuse_render(resume_from, out, shot, key)
                pending.append((shot, key, row))
                if row is not None:
                    reused_seconds += row["wall_seconds"]
        except (KeyError, ValueError, OSError) as error:
            result["error"] = f"{piece}: {error}"

    # A reusable shot can follow a missing shot or belong to a later piece.
    # Charge every verified original render before launching any new process.
    deadline -= reused_seconds
    for piece, result, pending in planned:
        try:
            for shot, key, row in pending:
                if row is None:
                    row = render(binary, shot, cwd, out, deadline)
                if (key is not None and "metrics" in row and "wav_sha256" in row
                        and key == public_render_key(shot, report["renderer_sha256"])):
                    checkpoint(out, row, key)
                result["shots"].append(row)
            if "error" not in result:
                result["variation"] = check_piece(result["shots"], ref["pieces"][piece], ref["spread_metric"])
        except (KeyError, ValueError, OSError) as error:
            result["error"] = f"{piece}: {error}"
    if "snare" in selected:
        on, off = [report["pieces"][p]["shots"] for p in ("snare", "snare-off")]
        pairs = [check_wire_pair(a, b, ref) for a, b in zip(on, off)]
        report["snare_wire_comparisons"] = pairs
        if len(pairs) != 4:
            for piece in ("snare", "snare-off"):
                report["pieces"][piece]["error"] = "incomplete matched snare on/off grid"
    all_shots = [s for p in report["pieces"].values() for s in p["shots"]]
    native_seconds = sum(s.get("wall_seconds", 0.0) for s in all_shots)
    report["native_render_seconds"] = native_seconds
    report["reused_shots"] = sum("reused_from" in s for s in all_shots)
    for piece, result in report["pieces"].items():
        shots = result["shots"]
        if report["reused_shots"] and native_seconds > budget:
            result["error"] = "combined original and new render time exceeds shard budget"
        complete = len(shots) == (2 if piece == "hihat-pedal" else 4)
        passed = complete and "error" not in result and all("metrics" in s and not s["errors"] for s in shots)
        result["bench_verdict"] = "pass" if passed else "fail"
        for shot in shots:
            # A single good hit cannot certify its piece if the paired tests failed.
            shot["bench_verdict"] = result["bench_verdict"]
            save(out / (shot["id"] + ".receipt.json"), {
                **shot.get("native_receipt", {}), **shot, "reference_sha256": report["reference_sha256"],
                "renderer_sha256": report["renderer_sha256"]})
    if all(p["bench_verdict"] == "pass" for p in report["pieces"].values()):
        report["bench_verdict"] = "pass"
    save(out / "bench.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav", type=Path, help="check an existing native-format WAV for --piece")
    source.add_argument("--renderer", type=Path, help="compiled percussion example")
    parser.add_argument("--out", required=True, type=Path, help="fresh directory for WAVs, timings and verdicts")
    parser.add_argument("--piece", choices=PIECES, help="kit piece to score (the renderer pairs snare states)")
    parser.add_argument("--resume-from", type=Path, help="reuse verified shot checkpoints from a public-kit run")
    parser.add_argument("--kit", type=Path, help="optional production kit.json with adjacent native input cards")
    parser.add_argument("--snare-off-wav", type=Path, help="matched wires-off WAV for --wav --piece snare")
    parser.add_argument("--pressure-full-scale-pa", type=float,
                        help="fixed pressure scale for float32/64 --wav inputs, including the wires-off WAV")
    parser.add_argument("--budget-seconds", type=int, default=3000)
    args = parser.parse_args()
    if not 1 <= args.budget_seconds <= 3300:
        parser.error("render budget must be 1..3300 seconds")
    if args.out.exists():
        parser.error("--out must be a fresh directory")
    if args.resume_from is not None and (args.wav or args.kit or not args.resume_from.is_dir()):
        parser.error("--resume-from requires a previous directory and the public-kit --renderer path")
    if args.pressure_full_scale_pa is not None:
        if not args.wav:
            parser.error("--pressure-full-scale-pa requires --wav")
        if not math.isfinite(args.pressure_full_scale_pa) or args.pressure_full_scale_pa <= 0:
            parser.error("--pressure-full-scale-pa must be positive and finite")
    if args.wav:
        if not args.piece or args.kit:
            parser.error("--wav requires --piece and cannot use a render kit")
        if args.snare_off_wav and args.piece != "snare":
            parser.error("--snare-off-wav requires a wires-on --wav and --piece snare")
        report = grade_wavs(args.piece, args.wav, args.snare_off_wav, args.out, args.pressure_full_scale_pa)
        print(f"{args.piece}: {report['audio_verdict']}", file=sys.stderr)
        print(args.out / "wav-check.json")
        return int(report["audio_verdict"] != "pass")
    if args.snare_off_wav:
        parser.error("--snare-off-wav requires --wav")
    selected = (("snare", "snare-off") if args.piece in ("snare", "snare-off")
                else (args.piece,) if args.piece else PIECES)
    report = bench(args.renderer.resolve(strict=True), args.out.resolve(), args.budget_seconds,
                   selected, args.kit.resolve(strict=True) if args.kit else None,
                   args.resume_from.resolve(strict=True) if args.resume_from else None)
    for piece, result in report["pieces"].items():
        print(f"{piece}: {result['bench_verdict']}", file=sys.stderr)
    print(args.out / "bench.json")
    return int(report["bench_verdict"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
