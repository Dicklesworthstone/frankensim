#!/usr/bin/env python3
"""Render the issue #15 control and 8 kHz candidate with one binary and score.

Development-only Python tool; see render-gpu-piano/README.md. A completed pair
is a measurement, not acoustic acceptance. Only --check-range grades the
candidate against supplied, independently recorded, matched held-note takes.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import statistics
import struct
import subprocess
import sys
import time

import numpy as np

from piano_radiation import SR, compare, measure


ROOT = Path(__file__).resolve().parents[3]
VARIANTS = {
    "control": (2400, "128,64,200,400,800,1600,2300"),
    "candidate": (8000, "octave-pod,128,64,16,8000"),
}
COMMON_ARGS = (
    "--preset", "steinway-d", "--wav-format", "float32",
    "--sample-rate", "48000", "--substeps", "4", "--rt0425-string-damping",
    "--modes", "auto", "--acoustic-refinement-levels", "2",
    "--microphone", "0.2,0.8,1.0", "--microphone-right", "1.2,0.8,1.0",
    "--pcm-full-scale-pa", "2",
)
MAX_RSS_BYTES = 16 * 1024**3
POLL_SECONDS = 0.01


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def render_command(renderer, performance, duration, wav, variant):
    band, reduction = VARIANTS[variant]
    return [str(renderer), *COMMON_ARGS, "--board-band-hz", str(band),
            "--board-reduction", reduction, "--performance", str(performance),
            "--duration", format(duration, ".12g"), "--render", str(wav)]


def inspect_wav(path, expected_frames=None):
    """Validate the complete RIFF, including chunks the shared reader skips.

References may be mono/stereo PCM16, PCM24 or Float32. Renderer output must
have exactly the requested number of stereo Float32 frames. Float excursions
beyond +/-1 are pressure samples, not evidence of clipping.
    """
    data = Path(path).read_bytes()
    if (len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE"
            or struct.unpack_from("<I", data, 4)[0] + 8 != len(data)):
        raise ValueError(f"{path}: incomplete or invalid RIFF/WAVE")
    chunks, offset = {}, 12
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError(f"{path}: truncated WAV chunk header")
        kind, size = struct.unpack_from("<4sI", data, offset)
        end = offset + 8 + size
        if end + (size & 1) > len(data):
            raise ValueError(f"{path}: truncated WAV chunk")
        if kind in (b"fmt ", b"data"):
            if kind in chunks:
                raise ValueError(f"{path}: duplicate WAV chunk")
            chunks[kind] = data[offset + 8:end]
        offset = end + (size & 1)
    fmt, payload = chunks.get(b"fmt ", b""), chunks.get(b"data", b"")
    if len(fmt) < 16 or not payload:
        raise ValueError(f"{path}: missing WAV format or samples")
    tag, channels, rate, byte_rate, block, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == 0xFFFE:
        if (len(fmt) < 40 or not 22 <= struct.unpack_from("<H", fmt, 16)[0] <= len(fmt) - 18
                or struct.unpack_from("<H", fmt, 18)[0] != bits
                or fmt[26:40] != bytes.fromhex("000000001000800000aa00389b71")):
            raise ValueError(f"{path}: unsupported extensible WAV format")
        tag = struct.unpack_from("<H", fmt, 24)[0]
    if ((tag, bits) not in ((1, 16), (1, 24), (3, 32)) or rate != SR
            or channels not in (1, 2) or block != channels * (bits // 8)
            or byte_rate != rate * block or len(payload) % block):
        raise ValueError(f"{path}: expected intact 48 kHz PCM16/PCM24/Float32 mono/stereo WAV")
    frames = len(payload) // block
    if expected_frames is not None and ((tag, bits, channels) != (3, 32, 2) or frames != expected_frames):
        raise ValueError(f"{path}: expected {expected_frames} stereo Float32 frames, got {frames}")
    if tag == 3 and not np.isfinite(np.frombuffer(payload, dtype="<f4")).all():
        raise ValueError(f"{path}: nonfinite WAV sample")
    return {"frames": frames, "channels": channels, "sample_rate_hz": rate, "bits": bits, "format_tag": tag}


def parse_native(log, variant, backend, frames):
    """Read existing native evidence; an environment request is not a GPU receipt."""
    prep = re.search(r"(\d+) retained modes; source band \(0,([\d.eE+-]+)\] Hz; preparation ([\d.eE+-]+) s\.", log)
    reduction = re.search(r"Bridge-informed reduction: (\d+) certified source modes -> (\d+) retained coordinates; (\d+) exact low modes;", log)
    render = re.search(r"([\d.eE+-]+) s, (\d+) channel\(s\) rendered in ([\d.eE+-]+) s;.*?Float32 output, no clipped samples\.", log)
    if not prep or not reduction or not render:
        raise ValueError("missing native preparation, reduction or completed Float32 render receipt")
    retained, band, prep_s = int(prep[1]), float(prep[2]), float(prep[3])
    source, reduced, protected = map(int, reduction.groups())
    seconds, channels, render_s = float(render[1]), int(render[2]), float(render[3])
    if (band != VARIANTS[variant][0] or not 64 <= retained <= 128 or retained != reduced
            or source < retained or protected != 64 or channels != 2
            or abs(seconds * SR - frames) > 0.1
            or not all(math.isfinite(v) and v >= 0 for v in (prep_s, render_s))):
        raise ValueError("native receipt does not match the requested board, duration or channel layout")
    result = {"source_band_hz": band, "source_modes": source, "retained_coordinates": retained,
              "protected_low_modes": protected, "preparation_seconds": prep_s,
              "render_seconds": render_s, "backend": "CPU (accelerator off)"}
    start = re.search(r"render-gpu-piano: contact-free stretches on (.*?);", log)
    end = re.search(r"render-gpu-piano: (\d+) steps in (\d+) stretches on (.*?) \(([\d.eE+-]+) us/step, ([\d.eE+-]+) s\);", log)
    if backend == "off":
        if start or end:
            raise ValueError("an accelerator ran despite --backend off")
    else:
        expected = {"cuda": r"\(CUDA, double,", "metal": r"\(Metal, double-float,",
                    "cpu": r"^CPU \(one core, phase emulator\)$",
                    "cores": r"^CPU \([1-8] threads, phase emulator\)$"}[backend]
        if (not start or not end or start[1] != end[3] or not re.search(expected, start[1])
                or int(end[1]) <= 0 or int(end[2]) <= 0):
            raise ValueError(f"missing or mismatched active {backend} backend receipts")
        result.update(backend=start[1], backend_steps=int(end[1]), backend_stretches=int(end[2]),
                      backend_us_per_step=float(end[4]), backend_seconds=float(end[5]))
    return result


def resident_bytes(pid):
    """Polled resident memory, not virtual address reservations used by GPUs."""
    if sys.platform.startswith("linux"):
        try:
            match = re.search(r"^VmRSS:\s+(\d+) kB$", Path(f"/proc/{pid}/status").read_text(), re.M)
            return int(match[1]) * 1024 if match else 0
        except FileNotFoundError:
            return 0
    result = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=2)
    return int(result.stdout.strip() or 0) * 1024


def run_process(command, log, env, timeout, threads):
    """Wait for one child with per-process rusage and a wall/RSS watchdog.

wait4 supplies this child's peak (RUSAGE_CHILDREN is a cumulative maximum).
    Completion/RSS are sampled at 10 ms; this is not a virtual-address-space cap.
    """
    started = time.monotonic()
    result = {"errors": []}
    with log.open("xb") as stream:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            if hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(proc.pid, sorted(os.sched_getaffinity(0))[:threads])
                except ProcessLookupError:
                    pass
            while True:
                pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    proc.returncode = os.waitstatus_to_exitcode(status)
                    break
                reason = None
                if time.monotonic() - started >= timeout:
                    reason = "renderer timed out (shared benchmark wall budget)"
                elif resident_bytes(proc.pid) > MAX_RSS_BYTES:
                    reason = "renderer exceeded the 16 GiB resident-memory budget"
                if reason:
                    result["errors"].append(reason)
                    os.killpg(proc.pid, signal.SIGKILL)
                    _, status, usage = os.wait4(proc.pid, 0)
                    proc.returncode = os.waitstatus_to_exitcode(status)
                    break
                time.sleep(POLL_SECONDS)
        finally:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, _ = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
    result.update(returncode=proc.returncode, wall_seconds=time.monotonic() - started,
                  peak_rss_bytes=int(usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)),
                  user_seconds=usage.ru_utime, system_seconds=usage.ru_stime)
    if proc.returncode:
        result["errors"].append(f"renderer exit {proc.returncode}; see {log.name}")
    if result["peak_rss_bytes"] > MAX_RSS_BYTES and not result["errors"]:
        result["errors"].append("renderer exceeded the 16 GiB resident-memory budget")
    return result


def measured(path, count, onset, excerpt=False, frames=None):
    info = inspect_wav(path, frames)
    result = measure(path, count, onset)
    if excerpt:
        # A polyphonic excerpt has no isolated-note attack or decay envelope.
        result["metrics"] = {ch: {k: v for k, v in row.items() if k.endswith("_total")
                                  or k == "3_4khz_relative_to_200_400hz_db"}
                             for ch, row in result["metrics"].items()}
    return {**result, "wav": info}


def summarize(report):
    report["comparisons"] = []
    for repeat in range(1, report["repeats"] + 1):
        pair = {r["variant"]: r for r in report["runs"] if r["repeat"] == repeat and not r["errors"]}
        if len(pair) != 2:
            continue
        a, b = pair["control"], pair["candidate"]
        delta = {channel: {key: (None if value is None or b["measurement"]["metrics"][channel][key] is None
                                else b["measurement"]["metrics"][channel][key] - value)
                           for key, value in metrics.items()}
                 for channel, metrics in a["measurement"]["metrics"].items()}
        report["comparisons"].append({"repeat": repeat, "candidate_minus_control": delta,
                                      "candidate_over_control_wall": b["wall_seconds"] / a["wall_seconds"]})
    report["timing"] = {}
    for variant in VARIANTS:
        rows = [r for r in report["runs"] if r["variant"] == variant and not r["errors"]]
        if rows:
            wall = statistics.median(r["wall_seconds"] for r in rows)
            report["timing"][variant] = {
                "completed_runs": len(rows), "median_wall_seconds": wall,
                "wall_seconds_per_audio_second": wall / report["render_duration_seconds"],
                "median_preparation_seconds": statistics.median(r["native"]["preparation_seconds"] for r in rows),
                "median_render_seconds": statistics.median(r["native"]["render_seconds"] for r in rows),
                "maximum_peak_rss_bytes": max(r["peak_rss_bytes"] for r in rows),
            }


def save_report(out, report):
    summarize(report)
    partial = out / "report.json.partial"
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    partial.replace(out / "report.json")
    lines = ["# Piano matched-render benchmark", "", f"Case: `{report['case']}`",
             f"Status: **{report['status']}**. Candidate reference verdict: **{report['reference_verdict']}**.", "",
             "A completed pair measures the configuration change. It does not establish real-grand fidelity,",
             "mesh convergence, or a validated 8 kHz acoustic response. No reference means no acoustic pass.", "",
             "## Cost", "", "Total process wall includes preparation, backend initialization and WAV output.",
             "Native preparation and audio-loop times are reported separately. Repeats alternate A/B then B/A;",
             "they do not flush OS or CUDA caches. Peak RSS is per process, not a cumulative child maximum.",
             "Process completion is polled every 10 ms (plus watchdog overhead); native loop timing is independent.", "",
             "| Configuration | Runs | Median wall (s) | Wall/audio | Board preparation (s) | Audio loop (s) | Peak RSS (MiB) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for variant, row in report["timing"].items():
        lines.append(f"| {variant} | {row['completed_runs']} | {row['median_wall_seconds']:.3f} | "
                     f"{row['wall_seconds_per_audio_second']:.3f} | {row['median_preparation_seconds']:.3f} | "
                     f"{row['median_render_seconds']:.3f} | {row['maximum_peak_rss_bytes'] / 1024**2:.1f} |")
    for pair in report["comparisons"]:
        repeat = pair["repeat"]
        rows = {r["variant"]: r["measurement"]["metrics"]["power_sum"]
                for r in report["runs"] if r["repeat"] == repeat}
        lines += ["", f"## Repeat {repeat}: summed microphone power", "",
                  "Channels are analyzed separately and their powers summed; opposite microphone polarities cannot cancel.",
                  "Fractions are 0–1; centroid units are Hz; decay units are dB/s. Unavailable is not zero or a pass.", "",
                  "| Metric | Control | Candidate | Candidate minus control |", "|---|---:|---:|---:|"]
        for key, delta in pair["candidate_minus_control"]["power_sum"].items():
            values = [rows["control"][key], rows["candidate"][key], delta]
            lines.append(f"| {key} | " + " | ".join("unavailable" if v is None else f"{v:.6g}" for v in values) + " |")
    errors = [e for r in report["runs"] for e in r["errors"]]
    if errors:
        lines += ["", "## Failures", "", *[f"- {e}" for e in errors]]
    lines += ["", "See `report.json` for exact commands, input hashes, backend identity, per-channel metrics,",
              "onsets, reference comparisons and individual run timings. Native logs and WAVs are retained.", ""]
    (out / "report.md").write_text("\n".join(lines))


def run_benchmark(args):
    started = time.monotonic()
    out, renderer = args.out.resolve(), args.renderer.resolve()
    frames = int(args.duration * SR + 0.5)
    count = int(args.analysis_duration * SR + 0.5)
    starts = args.onsets_ms if args.onsets_ms is not None else [None] * (2 + len(args.reference))
    excerpt = args.performance is not None
    references = [measured(p.resolve(), count, onset, excerpt) for p, onset in zip(args.reference, starts[2:])]
    if args.check_range and len({r["sha256"] for r in references}) != len(references):
        raise ValueError("range checking requires distinct independent reference files")
    if args.check_range and any(r["wav"]["channels"] != 2 for r in references):
        raise ValueError("--check-range needs matched stereo reference takes for the two physical microphones; mono is diagnostic only")
    score = (args.performance.read_bytes() if excerpt else
             f"sample,event,key,value\n2400,note_on,{args.note},{args.velocity:.17g}\n".encode())
    renderer_sha = digest(renderer)
    out.mkdir(parents=True, exist_ok=False)
    performance = out / "performance.csv"
    performance.write_bytes(score)
    score_sha = digest(performance)
    disabled = {k for k in os.environ if k.startswith("FS_PIANO_GPU") or k == "FS_PIANO_CONTACT_TRACE"}
    env = {k: v for k, v in os.environ.items() if k not in disabled}
    settings = {"FS_PIANO_GPU": args.backend, "FS_PIANO_GPU_REAL": "double", "FS_PIANO_GPU_ADD": "sloppy",
                "FS_PIANO_GPU_DEVICE": str(args.device), "FS_PIANO_CPU_THREADS": str(args.threads)}
    env.update(settings)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = str(args.threads)
    report = {
        "format": "piano-matched-render-v1", "status": "running", "reference_verdict": "not_evaluated",
        "case": args.case or (args.performance.stem if excerpt else f"midi{args.note}-v{args.velocity:g}-held-pedal-up"),
        "analysis_kind": "excerpt_total_ratios" if excerpt else "isolated_held_note",
        "note_midi": None if excerpt else args.note, "hammer_velocity_m_s": None if excerpt else args.velocity,
        "renderer": str(renderer), "renderer_sha256": renderer_sha, "performance_sha256": score_sha,
        "sample_rate_hz": SR, "render_frames": frames, "analysis_frames": count,
        "render_duration_seconds": frames / SR, "repeats": args.repeats, "environment": settings,
        "disabled_environment": sorted(disabled - settings.keys()),
        "host": {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
                 "logical_cpus": os.cpu_count(), "load_average": list(os.getloadavg())},
        "budget": {"wall_seconds": args.timeout_seconds, "rss_bytes": MAX_RSS_BYTES, "cpu_threads": args.threads},
        "process_poll_seconds": POLL_SECONDS,
        "references": references, "runs": [],
    }
    save_report(out, report)
    for repeat in range(1, args.repeats + 1):
        order = list(VARIANTS) if repeat % 2 else list(reversed(VARIANTS))
        for variant in order:
            wav, log = out / f"{variant}-{repeat:02d}.wav", out / f"{variant}-{repeat:02d}.log"
            command = render_command(renderer, performance, frames / SR, wav, variant)
            row = {"variant": variant, "repeat": repeat, "command": command, "wav": str(wav), "log": str(log), "errors": []}
            report["runs"].append(row)
            try:
                remaining = args.timeout_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    raise ValueError("shared benchmark wall budget exhausted before launch")
                if digest(renderer) != renderer_sha or digest(performance) != score_sha:
                    raise ValueError("renderer or performance changed during the matched benchmark")
                print(f"{variant} {repeat}/{args.repeats}: {wav.name}", file=sys.stderr, flush=True)
                row.update(run_process(command, log, env, remaining, args.threads))
                if row["errors"]:
                    raise ValueError("render did not complete; no acoustic measurements admitted")
                if digest(renderer) != renderer_sha or digest(performance) != score_sha:
                    raise ValueError("renderer or performance changed during the matched benchmark")
                row["native"] = parse_native(log.read_text(), variant, args.backend, frames)
                row["measurement"] = measured(wav, count, starts[list(VARIANTS).index(variant)], excerpt, frames)
                if args.check_range:
                    if row["measurement"]["sha256"] in {r["sha256"] for r in references}:
                        raise ValueError("a rendered candidate/control cannot be its own recorded reference")
                    checked = compare(row["measurement"], references)
                    row["reference_comparison"] = {**checked, "passed": not checked["outside_or_missing"]}
                if time.monotonic() - started > args.timeout_seconds:
                    raise ValueError("shared benchmark wall budget exhausted during measurement")
            except (OSError, ValueError, AssertionError, struct.error, OverflowError, subprocess.SubprocessError) as error:
                row["errors"].append(str(error))
            save_report(out, report)
            if row["errors"]:
                report["status"] = "failed"
                save_report(out, report)
                return report
    report["status"] = "complete"
    if args.check_range:
        verdicts = {v: ("pass" if all(r["reference_comparison"]["passed"] for r in report["runs"] if r["variant"] == v)
                        else "fail") for v in VARIANTS}
        report["reference_verdict_by_variant"] = verdicts
        report["reference_verdict"] = verdicts["candidate"]
    report["elapsed_seconds"] = time.monotonic() - started
    save_report(out, report)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", type=Path, required=True, help="one already-built render-gpu-piano or grand_piano binary")
    parser.add_argument("--out", type=Path, required=True, help="new output directory (never overwrites a previous run)")
    parser.add_argument("--backend", choices=("cuda", "metal", "cores", "cpu", "off"), required=True)
    score = parser.add_mutually_exclusive_group()
    score.add_argument("--note", type=int, default=57, help="MIDI note of generated held strike (default A3)")
    score.add_argument("--performance", type=Path, help="existing 48 kHz performance CSV; reports excerpt ratios only")
    parser.add_argument("--velocity", type=float, help="post-escapement hammer speed in m/s, not MIDI velocity (default 2)")
    parser.add_argument("--case", help="name declaring the matched note, dynamic, hold and receiver setup")
    parser.add_argument("--duration", type=float, default=6.0, help="render duration in seconds, including onset headroom")
    parser.add_argument("--analysis-duration", type=float, default=5.5, help="common interval after acoustic onset, seconds")
    parser.add_argument("--repeats", type=int, default=1, help="paired repeats; odd A/B, even B/A")
    parser.add_argument("--timeout-seconds", type=float, default=3600, help="shared wall budget for the whole benchmark, at most 3600")
    parser.add_argument("--threads", type=int, default=4, help="CPU worker budget, 1..8")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--reference", action="append", type=Path, default=[], help="matched recorded take (repeatable)")
    parser.add_argument("--onsets-ms", nargs="+", type=float, help="control, candidate, then each reference's acoustic onset in ms")
    parser.add_argument("--check-range", action="store_true", help="fail when the candidate is outside the measured held-note reference range")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.performance is not None and args.velocity is not None:
            raise ValueError("--velocity cannot override controls in --performance")
        if args.velocity is None:
            args.velocity = 2.0
        if not hasattr(os, "wait4") or not (sys.platform.startswith("linux") or sys.platform == "darwin"):
            raise ValueError("the native cost runner requires Linux or macOS wait4")
        if not args.renderer.is_file() or not os.access(args.renderer, os.X_OK):
            raise ValueError("--renderer must name an executable built binary")
        if args.out.exists():
            raise ValueError("--out already exists; use a fresh directory")
        if not (21 <= args.note <= 108 and math.isfinite(args.velocity) and 0 < args.velocity <= 8):
            raise ValueError("--note must be 21..108 and --velocity finite in (0,8] m/s")
        if not (math.isfinite(args.duration) and math.isfinite(args.analysis_duration)
                and 0.21 <= args.analysis_duration <= args.duration <= 120):
            raise ValueError("require 0.21 <= --analysis-duration <= --duration <= 120 seconds")
        if not (math.isfinite(args.timeout_seconds) and 0 < args.timeout_seconds <= 3600
                and 1 <= args.threads <= 8 and 1 <= args.repeats <= 10 and args.device >= 0):
            raise ValueError("require wall budget (0,3600], 1..8 threads, 1..10 repeats and nonnegative device")
        if args.onsets_ms is not None and (len(args.onsets_ms) != 2 + len(args.reference)
                or any(not math.isfinite(v) or v < 0 for v in args.onsets_ms)):
            raise ValueError("--onsets-ms needs one finite nonnegative value for control, candidate and every reference")
        if args.check_range and (args.performance or len(args.reference) < 2 or not args.case or not args.case.strip()):
            raise ValueError("--check-range needs a named generated held-note case and at least two independent matched references")
        report = run_benchmark(args)
    except (OSError, ValueError, AssertionError, struct.error, OverflowError) as error:
        parser.error(str(error))
    print(f"{report['status']}; candidate reference: {report['reference_verdict']}; {args.out / 'report.md'}")
    return int(report["status"] != "complete" or report["reference_verdict"] == "fail")


if __name__ == "__main__":
    raise SystemExit(main())
