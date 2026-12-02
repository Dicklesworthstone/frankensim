#!/usr/bin/env python3
"""Run an explicit list of screened piano cases under one shared wall budget.

Each case uses piano_bench's matched control/candidate pair. Screened recordings
remain population references. An explicit --acceptance-policy gates comparative
improvement and cost, not acoustic equivalence. --resume reuses verified complete
cases and gives unfinished cases fresh attempt directories.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import struct
import sys
import time

import piano_acceptance as acceptance
import piano_bench as bench


FORMAT = "piano-matched-campaign-v1"
SHARED = ("renderer", "backend", "duration", "analysis_duration", "repeats",
          "timeout_seconds", "threads", "device")
INPUT_ERRORS = (OSError, ValueError, AssertionError, struct.error, OverflowError, KeyError, TypeError)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    bench.add_render_arguments(parser)
    parser.add_argument("--reference-id", action="append", required=True, help="one screened clip per case; repeat explicitly")
    parser.add_argument("--reference-root", type=Path, required=True, help="clip root containing piano/<clip-id>.wav")
    parser.add_argument("--reference-manifest", type=Path, default=bench.SCREENED_REFERENCES)
    parser.add_argument("--acceptance-policy", type=Path, help="predeclared comparative descriptor and cost policy; acoustic acceptance remains unevaluated")
    parser.add_argument("--resume", action="store_true", help="reuse verified complete cases; retry others in fresh directories")
    return parser


def prepare(args):
    if len(set(args.reference_id)) != len(args.reference_id):
        raise ValueError("select each screened reference ID only once")
    policy = (acceptance.load_policy(args.acceptance_policy, args.reference_id, args.repeats)
              if args.acceptance_policy is not None else None)
    cases = []
    for identity in args.reference_id:
        case = bench.build_parser().parse_args(["--renderer", str(args.renderer), "--backend", args.backend,
                                               "--out", str(args.out)])
        for key in SHARED:
            setattr(case, key, getattr(args, key))
        case.reference_id, case.reference_root = [identity], args.reference_root
        case.reference_manifest, case.case = args.reference_manifest, identity
        bench.validate_args(case, allow_existing_out=True)
        cases.append(case)
    duration = min(case.analysis_duration for case in cases)
    ceiling = min(case.analysis_top_hz for case in cases)
    references = []
    for case in cases:
        case.analysis_duration, case.analysis_top_hz = duration, ceiling
        references.append(bench.reference_measurements(case))
        if policy is not None:
            reference = references[-1][0]
            required = policy["policy"]["cases"][case.case]["max_error_increase"]
            missing = [key for key in required if not acceptance.finite(reference["metrics"]["power_sum"].get(key))]
            if missing:
                raise ValueError(f"{case.case}: acceptance reference lacks supported measurements: {', '.join(missing)}")
    identity = {key: getattr(args, key) for key in ("backend", "threads", "device", "repeats")}
    identity.update(renderer_sha256=bench.digest(args.renderer), render_frames=int(args.duration * bench.SR + 0.5),
                    analysis_duration_seconds=duration, analysis_band_hz=[0.0, ceiling],
                    host={"node": platform.node(), "platform": platform.platform(), "machine": platform.machine()},
                    measurement_code_sha256={name: bench.digest(Path(__file__).with_name(name)) for name in
                                             ("piano_bench.py", "piano_radiation.py", "verisim.py")}, cases=[])
    if policy is not None:
        identity["acceptance_policy"] = policy
        identity["measurement_code_sha256"]["piano_acceptance.py"] = bench.digest(Path(acceptance.__file__))
    for case, refs in zip(cases, references):
        reference, clip = refs[0], refs[0]["provenance"]["clip"]
        identity["cases"].append({"id": case.case, "note_midi": case.note, "dynamic": clip["dynamic"],
                                  "hammer_velocity_m_s": case.velocity, "reference_sha256": reference["sha256"],
                                  "reference_onset_sample": reference["onset_sample"],
                                  "reference_sample_rate_hz": reference["sample_rate_hz"]})
    return cases, references, identity


def case_summary(report, references, repeats):
    metrics = {"reference": references[0]["metrics"]["power_sum"]}
    for variant in bench.VARIANTS:
        rows = [r["measurement"]["metrics"]["power_sum"] for r in report.get("runs", [])
                if r["variant"] == variant and not r["errors"] and "measurement" in r]
        metrics[variant] = {key: (statistics.median(row[key] for row in rows)
                                 if len(rows) == repeats and all(row.get(key) is not None for row in rows) else None)
                            for key in metrics["reference"]}
    delta = bench.metric_difference({"power_sum": metrics["candidate"]}, {"power_sum": metrics["control"]})["power_sum"]
    improvement = {key: (None if any(m[key] is None for m in metrics.values()) else
                         abs(metrics["control"][key] - value) - abs(metrics["candidate"][key] - value))
                   for key, value in metrics["reference"].items()}
    return {"metrics": metrics, "candidate_minus_control": delta, "absolute_error_reduction": improvement,
            "timing": report.get("timing", {})}


def artifacts(directory, report):
    names = ["performance.csv", "report.md"]
    names += [f"{r['variant']}-{r['repeat']:02d}.{extension}" for r in report.get("runs", [])
              for extension in ("wav", "log")]
    return {name: bench.digest(directory / name) for name in names if (directory / name).is_file()}


def completed_report(out, row, case, references, renderer_sha):
    """Reuse only a complete matched pair whose recorded evidence is unchanged."""
    attempt = row["attempts"][-1]
    relative = Path(attempt["directory"])
    if relative.parent != Path(case.case) or not relative.name.removeprefix("attempt-").isdigit():
        raise ValueError(f"{case.case}: invalid saved attempt directory")
    directory = out / relative
    if attempt["status"] != "complete" or bench.digest(directory / "report.json") != attempt["report_sha256"]:
        raise ValueError(f"{case.case}: completed report changed; use a new campaign directory")
    report = json.loads((directory / "report.json").read_text())
    score = f"sample,event,key,value\n2400,note_on,{case.note},{case.velocity:.17g}\n".encode()
    expected = {"status": "complete", "reference_verdict": "not_evaluated", "renderer_sha256": renderer_sha,
                "note_midi": case.note, "hammer_velocity_m_s": case.velocity, "repeats": case.repeats,
                "render_frames": int(case.duration * bench.SR + 0.5), "analysis_duration_seconds": case.analysis_duration,
                "analysis_band_hz": [0.0, case.analysis_top_hz], "performance_sha256": hashlib.sha256(score).hexdigest()}
    runs = [(repeat, variant) for repeat in range(1, case.repeats + 1)
            for variant in (list(bench.VARIANTS) if repeat % 2 else list(reversed(bench.VARIANTS)))]
    if (any(report.get(key) != value for key, value in expected.items())
            or [(r["repeat"], r["variant"]) for r in report["runs"]] != runs
            or [r["sha256"] for r in report["references"]] != [r["sha256"] for r in references]
            or any(r["errors"] or r["returncode"] != 0 for r in report["runs"])):
        raise ValueError(f"{case.case}: completed report does not match the experiment")
    saved = attempt["evidence_sha256"]
    required = {"performance.csv", "report.md"} | {f"{v}-{r:02d}.{ext}" for r, v in runs for ext in ("wav", "log")}
    if (set(saved) != required or artifacts(directory, report) != saved
            or saved["performance.csv"] != report["performance_sha256"]
            or any(saved[f"{r['variant']}-{r['repeat']:02d}.wav"] != r["measurement"]["sha256"] for r in report["runs"])):
        raise ValueError(f"{case.case}: completed score, WAV, log or report evidence changed")
    return report


def save_campaign(out, report):
    policy = report["identity"].get("acceptance_policy")
    report["comparative_verdict"] = "not_evaluated"
    if policy is not None and report["status"] != "running":
        for row in report["cases"]:
            if row["status"] != "complete" or "comparative_acceptance" not in row:
                row["comparative_acceptance"] = acceptance.evaluate_case({}, row["id"], policy["policy"])
        report["comparative_verdict"] = ("pass" if report["status"] == "complete" and report["cases"]
            and all(row["comparative_acceptance"]["verdict"] == "pass" for row in report["cases"]) else "fail")
    temporary = out / "campaign.json.partial"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(out / "campaign.json")
    identity = report["identity"]
    lines = ["# Piano matched-render campaign", "", f"Status: **{report['status']}**. Comparative gate: **{report['comparative_verdict']}**. Acoustic acceptance: **not evaluated**.", "",
             f"Common interval: {identity['analysis_duration_seconds']:g} s after onset; common band: 0–{identity['analysis_band_hz'][1]:g} Hz.",
             "Screened recordings are population diagnostics. Nominal hammer speeds are not measurements of recorded strikes.",
             "Descriptor medians require every requested repeat; unavailable values stay unavailable. No aggregate realism score is calculated.", ""]
    if policy is not None:
        limits = policy["policy"]["cost_limits"]
        lines += [f"Policy SHA-256: `{policy['sha256']}`. Its complete rules are frozen in campaign.json.",
                  "The comparative gate checks summed-power distance to the same population recording for every paired repeat; table medians do not decide it.",
                  f"Per-repeat candidate cost limits: wall/control ≤ {limits['max_wall_ratio']:g}; wall/audio ≤ {limits['max_wall_seconds_per_audio_second']:g} s/s; peak RSS ≤ {limits['max_peak_rss_bytes']} bytes.", ""]
    lines += ["| Case | State | Comparative gate | Control wall (s) | Candidate wall (s) | Latest attempt |", "|---|---|---|---:|---:|---|"]
    def formatted(value):
        return "unavailable" if value is None else f"{value:.6g}"
    for row in report["cases"]:
        timing = row["summary"]["timing"]
        costs = [formatted(timing.get(v, {}).get("median_wall_seconds")) for v in bench.VARIANTS]
        attempt = row["attempts"][-1] if row["attempts"] else None
        link = f"[{attempt['directory']}]({attempt['directory']}/report.md)" if attempt and attempt.get("report_sha256") else "not completed"
        verdict = row.get("comparative_acceptance", {}).get("verdict", "not_evaluated")
        lines.append(f"| {row['id']} | {row['status']} | {verdict} | {' | '.join(costs)} | {link} |")
    for row in report["cases"]:
        summary = row["summary"]
        lines += ["", f"## {row['id']}", "", f"MIDI {row['note_midi']}; {row['dynamic']}; nominal hammer speed {row['hammer_velocity_m_s']:g} m/s.", "",
                  "| Summed-power metric | Recording | Control | Candidate | Candidate − control | Absolute-error reduction |",
                  "|---|---:|---:|---:|---:|---:|"]
        for key in summary["metrics"]["reference"]:
            values = [summary["metrics"][v][key] for v in ("reference", "control", "candidate")]
            values += [summary["candidate_minus_control"][key], summary["absolute_error_reduction"][key]]
            lines.append(f"| {key} | " + " | ".join(formatted(value) for value in values) + " |")
        if row["attempts"] and row["attempts"][-1].get("error"):
            lines += ["", row["attempts"][-1]["error"]]
        failed = row.get("comparative_acceptance", {}).get("failures", [])
        if failed:
            lines += ["", "### Comparative failures", "", "| Repeat | Requirement | Observed | Required | Detail |",
                      "|---:|---|---:|---:|---|"]
            for check in failed:
                if check["kind"] == "metric":
                    observed, required = formatted(check["error_reduction"]), f"error reduction ≥ {check['minimum_error_reduction']:g}"
                elif check["kind"] == "cost":
                    observed, required = formatted(check["value"]), f"≤ {check['maximum']:g}"
                else:
                    observed, required = "unavailable", "complete paired evidence"
                reason = check.get("reason", "").replace("|", "\\|").replace("\n", " ")
                lines.append(f"| {check.get('repeat', '—')} | {check.get('metric', 'evidence')} | {observed} | {required} | {reason} |")
    lines += ["", "Positive absolute-error reduction means closer on that descriptor only. Each attempt retains its own native logs,",
              "WAVs, host/backend evidence, detailed costs and per-repeat measurement-support reasons. Reused costs remain the original measurements.", ""]
    (out / "campaign.md").write_text("\n".join(lines))


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    started = time.monotonic()
    out = args.out.resolve()
    try:
        if args.resume:
            report = json.loads((out / "campaign.json").read_text())
            if report.get("status") == "running":
                raise ValueError("campaign is marked running; do not resume concurrently or after an unclean termination")
        elif out.exists():
            raise ValueError("--out already exists; use --resume or a fresh directory")
        cases, references, identity = prepare(args)
        policy = identity.get("acceptance_policy")
        if args.resume:
            if report.get("format") != FORMAT or report.get("identity") != identity:
                raise ValueError("campaign experiment changed; use a fresh output directory")
            if [r["id"] for r in report["cases"]] != args.reference_id:
                raise ValueError("saved campaign case list differs from the requested experiment")
            for row, case, refs in zip(report["cases"], cases, references):
                if row["status"] == "complete":
                    prior = completed_report(out, row, case, refs, identity["renderer_sha256"])
                    row["summary"] = case_summary(prior, refs, case.repeats)
                    if policy is not None:
                        row["comparative_acceptance"] = acceptance.evaluate_case(prior, row["id"], policy["policy"])
        else:
            report = {"format": FORMAT, "identity": identity, "reference_verdict": "not_evaluated", "cases": []}
            for spec, case, refs in zip(identity["cases"], cases, references):
                report["cases"].append({**spec, "status": "pending", "attempts": [], "summary": case_summary({}, refs, case.repeats)})
            out.mkdir(parents=True, exist_ok=False)
    except KeyboardInterrupt:
        print("Campaign interrupted before native execution.", file=sys.stderr)
        return 130
    except INPUT_ERRORS as error:
        parser.error(str(error))
    report.update(status="running", invocation_wall_budget_seconds=args.timeout_seconds,
                  reused_cases=sum(row["status"] == "complete" for row in report["cases"]))
    interrupted, active = False, None
    try:
        save_campaign(out, report)
        for row, case, refs in zip(report["cases"], cases, references):
            if row["status"] == "complete":
                continue
            if args.timeout_seconds - (time.monotonic() - started) <= 0:
                break
            number = len(row["attempts"]) + 1
            while (out / row["id"] / f"attempt-{number:03d}").exists():
                number += 1
            attempt = {"directory": f"{row['id']}/attempt-{number:03d}", "status": "running"}
            row["attempts"].append(attempt)
            row["status"] = "running"
            active, case.out = (row, attempt), out / attempt["directory"]
            save_campaign(out, report)
            native = None
            try:
                if any(bench.digest(ref["file"]) != ref["sha256"] for ref in refs):
                    raise ValueError("recording changed after campaign preflight")
                case.timeout_seconds = args.timeout_seconds - (time.monotonic() - started)
                if case.timeout_seconds <= 0:
                    raise ValueError("shared campaign wall budget exhausted before native launch")
                native = bench.run_benchmark(case, references=refs, expected_renderer_sha=identity["renderer_sha256"])
                row["status"] = attempt["status"] = native["status"]
            except INPUT_ERRORS as error:
                row["status"] = attempt["status"] = "failed"
                attempt["error"] = str(error)
            report_path = case.out / "report.json"
            if report_path.is_file():
                native = native or json.loads(report_path.read_text())
                attempt["report_sha256"] = bench.digest(report_path)
                attempt["evidence_sha256"] = artifacts(case.out, native)
                row["summary"] = case_summary(native, refs, case.repeats)
                if policy is not None:
                    row["comparative_acceptance"] = acceptance.evaluate_case(native, row["id"], policy["policy"])
                errors = [error for run in native["runs"] for error in run["errors"]]
                if errors:
                    attempt["error"] = "; ".join(errors)
            save_campaign(out, report)
            active = None
            if row["status"] != "complete":
                break
    except KeyboardInterrupt:
        interrupted = True
        if active is not None:
            row, attempt = active
            row["status"] = attempt["status"] = "interrupted"
            attempt["error"] = "Interrupted; native evidence is retained. Resume uses a fresh attempt directory."
    report["status"] = "interrupted" if interrupted else ("complete" if all(r["status"] == "complete" for r in report["cases"]) else "incomplete")
    report["invocation_wall_seconds"] = time.monotonic() - started
    save_campaign(out, report)
    print(f"{report['status']}; comparative gate {report['comparative_verdict']}; acoustic acceptance not evaluated; {out / 'campaign.md'}")
    return 130 if interrupted else int(report["status"] != "complete" or report["comparative_verdict"] == "fail")


if __name__ == "__main__":
    raise SystemExit(main())
