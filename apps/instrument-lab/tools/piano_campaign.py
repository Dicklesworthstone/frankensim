#!/usr/bin/env python3
"""Run piano note or musical-performance cases under one shared wall budget.

Each case uses piano_bench's matched control/candidate pair. Screened recordings
remain population references. An explicit --acceptance-policy gates comparative
improvement and cost. --matched-cases instead checks empirical ranges from
declared matched real-grand takes. --performance-cases runs explicit 48 kHz
scores with per-score horizons; --cost-policy qualifies their measured cost.
--resume reuses verified complete cases and retries unfinished cases.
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
import piano_takes
import piano_workloads


FORMAT = "piano-matched-campaign-v1"
SHARED = ("renderer", "backend", "duration", "analysis_duration", "repeats",
          "timeout_seconds", "threads", "device")
INPUT_ERRORS = (OSError, ValueError, AssertionError, struct.error, OverflowError, KeyError, TypeError)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    bench.add_render_arguments(parser)
    parser.set_defaults(duration=None)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference-id", action="append", help="one screened clip per case; repeat explicitly")
    source.add_argument("--matched-cases", type=Path, help="declared matched real-grand cases with multiple pinned takes; grades measured ranges")
    source.add_argument("--performance-cases", type=Path, help="pinned 48 kHz musical scores with individual render/analysis intervals")
    parser.add_argument("--reference-root", type=Path, help="screened clip root containing piano/<clip-id>.wav")
    parser.add_argument("--reference-manifest", type=Path, default=bench.SCREENED_REFERENCES)
    parser.add_argument("--acceptance-policy", type=Path, help="predeclared comparative descriptor and cost policy; acoustic acceptance remains unevaluated")
    parser.add_argument("--resume", action="store_true", help="reuse verified complete cases; retry others in fresh directories")
    return parser


def prepare(args):
    if args.acceptance_policy is not None and args.cost_policy is not None:
        raise ValueError("--acceptance-policy already declares costs; do not combine it with --cost-policy")
    cost_policy = (acceptance.load_cost_policy(args.cost_policy, args.repeats)
                   if args.cost_policy is not None else None)
    matched, workloads = None, None
    if args.performance_cases is not None:
        if (args.reference_root or args.reference_manifest != bench.SCREENED_REFERENCES
                or args.acceptance_policy or args.duration is not None or args.analysis_duration is not None):
            raise ValueError("--performance-cases declares its own score intervals; reference options, --acceptance-policy and shared duration overrides do not apply")
        workloads = piano_workloads.load_manifest(args.performance_cases)
        ids = [case["id"] for case in workloads["cases"]]
    elif args.matched_cases is not None:
        if args.reference_root or args.reference_manifest != bench.SCREENED_REFERENCES or args.acceptance_policy:
            raise ValueError("--matched-cases uses its own takes and empirical ranges; screened reference and comparative-policy options do not apply")
        matched = piano_takes.load_manifest(args.matched_cases)
        ids = [case["id"] for case in matched["cases"]]
    else:
        ids = args.reference_id
        if not args.reference_root:
            raise ValueError("--reference-id requires --reference-root")
    if workloads is None and args.duration is None:
        args.duration = 6.0
    if len(set(ids)) != len(ids):
        raise ValueError("select each case ID only once")
    policy = (acceptance.load_policy(args.acceptance_policy, ids, args.repeats)
              if args.acceptance_policy is not None else None)
    cases = []
    for index, identity in enumerate(ids):
        case = bench.build_parser().parse_args(["--renderer", str(args.renderer), "--backend", args.backend,
                                               "--out", str(args.out)])
        for key in SHARED:
            setattr(case, key, getattr(args, key))
        case.case = identity
        if workloads is not None:
            spec = workloads["cases"][index]
            case.performance, case.duration = spec["performance"], spec["duration_seconds"]
            case.analysis_duration = spec["analysis_duration_seconds"]
            case.onsets_ms = [spec["onset_ms"], spec["onset_ms"]]
            case.expected_performance_sha = spec["sha256"]
        elif matched is None:
            case.reference_id, case.reference_root = [identity], args.reference_root
            case.reference_manifest = args.reference_manifest
        else:
            spec = matched["cases"][index]
            case.note, case.velocity = spec["note_midi"], spec["hammer_velocity_m_s"]
            case.reference, case.check_range = [take["path"] for take in spec["takes"]], True
            if case.analysis_duration is None:
                available = [(take["wav"]["frames"] - round(take["onset_ms"] * take["wav"]["sample_rate_hz"] / 1000))
                             / take["wav"]["sample_rate_hz"] for take in spec["takes"]]
                case.analysis_duration = min(2.0, case.duration - 0.25, *available)
        bench.validate_args(case, allow_existing_out=True)
        case.cost_policy_document = cost_policy
        if workloads is not None:
            case.velocity_basis = "declared_performance_csv"
        elif matched is not None:
            case.resolved_onsets = [None, None, *[take["onset_ms"] for take in spec["takes"]]]
            case.velocity_basis = "caller_declared_matched_recording_hammer_speed"
        cases.append(case)
    duration = None if workloads is not None else min(case.analysis_duration for case in cases)
    ceiling = min(case.analysis_top_hz for case in cases)
    references = []
    for index, case in enumerate(cases):
        if workloads is None:
            case.analysis_duration = duration
        case.analysis_top_hz = ceiling
        references.append(bench.reference_measurements(case))
        if matched is not None:
            for reference, take in zip(references[-1], matched["cases"][index]["takes"]):
                if reference["sha256"] != take["sha256"]:
                    raise ValueError(f"{case.case}: matched take changed before measurement: {take['id']}")
                reference["matched_take"] = {"id": take["id"], "case_id": case.case}
            unsupported = bench.compare(references[-1][0], references[-1])["outside_or_missing"]
            if unsupported:
                raise ValueError(f"{case.case}: matched takes lack required acoustic support: {json.dumps(unsupported)}")
        if policy is not None:
            reference = references[-1][0]
            required = policy["policy"]["cases"][case.case]["max_error_increase"]
            missing = [key for key in required if not acceptance.finite(reference["metrics"]["power_sum"].get(key))]
            if missing:
                raise ValueError(f"{case.case}: acceptance reference lacks supported measurements: {', '.join(missing)}")
    identity = {key: getattr(args, key) for key in ("backend", "threads", "device", "repeats")}
    identity.update(renderer_sha256=bench.digest(args.renderer),
                    render_frames=None if workloads is not None else int(args.duration * bench.SR + 0.5),
                    analysis_duration_seconds=duration, analysis_band_hz=[0.0, ceiling],
                    host={"node": platform.node(), "platform": platform.platform(), "machine": platform.machine()},
                    measurement_code_sha256={name: bench.digest(Path(__file__).with_name(name)) for name in
                                             ("piano_bench.py", "piano_radiation.py", "pressure_analysis.py", "verisim.py")}, cases=[])
    if policy is not None:
        identity["acceptance_policy"] = policy
        identity["measurement_code_sha256"]["piano_acceptance.py"] = bench.digest(Path(acceptance.__file__))
    if cost_policy is not None:
        identity["cost_policy"] = cost_policy
        identity["measurement_code_sha256"]["piano_acceptance.py"] = bench.digest(Path(acceptance.__file__))
    if matched is not None:
        identity["matched_takes_manifest"] = {key: matched[key] for key in ("sha256", "document")}
        identity["measurement_code_sha256"]["piano_takes.py"] = bench.digest(Path(piano_takes.__file__))
        identity["measurement_code_sha256"]["piano_campaign.py"] = bench.digest(Path(__file__))
    if workloads is not None:
        identity["performance_cases_manifest"] = {key: workloads[key] for key in ("sha256", "document")}
        identity["measurement_code_sha256"]["piano_workloads.py"] = bench.digest(Path(piano_workloads.__file__))
        identity["measurement_code_sha256"]["piano_campaign.py"] = bench.digest(Path(__file__))
    for index, (case, refs) in enumerate(zip(cases, references)):
        if workloads is not None:
            spec = workloads["cases"][index]
            identity["cases"].append({"id": case.case, "performance_sha256": spec["sha256"],
                                     "sample_rate_hz": bench.SR, "render_frames": int(case.duration * bench.SR + 0.5),
                                     "analysis_duration_seconds": case.analysis_duration,
                                     "analysis_onset_ms": spec["onset_ms"]})
        elif matched is None:
            reference, clip = refs[0], refs[0]["provenance"]["clip"]
            identity["cases"].append({"id": case.case, "note_midi": case.note, "dynamic": clip["dynamic"],
                                  "hammer_velocity_m_s": case.velocity, "reference_sha256": reference["sha256"],
                                  "reference_onset_sample": reference["onset_sample"],
                                  "reference_sample_rate_hz": reference["sample_rate_hz"]})
        else:
            spec = matched["cases"][index]
            identity["cases"].append({"id": case.case, "note_midi": case.note, "dynamic": spec["dynamic"],
                                    "hammer_velocity_m_s": case.velocity,
                                    "reference_takes": [{"id": ref["matched_take"]["id"], "sha256": ref["sha256"],
                                                         "onset_sample": ref["onset_sample"],
                                                         "sample_rate_hz": ref["sample_rate_hz"]} for ref in refs]})
    return cases, references, identity


def case_summary(report, references, repeats):
    takes = [reference["metrics"]["power_sum"] for reference in references]
    keys = takes[0] if takes else next((r["measurement"]["metrics"]["power_sum"]
        for r in report.get("runs", []) if "measurement" in r and not r.get("errors")), {})
    ranges = {key: ([min(row[key] for row in takes), max(row[key] for row in takes)]
                    if takes and all(row.get(key) is not None for row in takes) else None) for key in keys}
    metrics = {"reference": {key: statistics.median(row[key] for row in takes) if ranges[key] is not None else None
                             for key in keys}}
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
    return {"metrics": metrics, "reference_ranges": ranges, "reference_count": len(references),
            "candidate_minus_control": delta, "absolute_error_reduction": improvement,
            "timing": report.get("timing", {})}


def acoustic_results(report, references):
    """Regrade every microphone/repeat against all takes, including on resume."""
    comparisons = []
    for run in report.get("runs", []):
        if run.get("errors") or run.get("returncode") != 0 or "measurement" not in run:
            continue
        checked = bench.compare(run["measurement"], references)
        comparisons.append({"variant": run["variant"], "repeat": run["repeat"], **checked,
                            "passed": not checked["outside_or_missing"]})
    verdicts = {}
    repeats = report.get("repeats", 0)
    for variant in bench.VARIANTS:
        rows = [row for row in comparisons if row["variant"] == variant]
        complete = (report.get("status") == "complete" and repeats > 0 and len(rows) == repeats
                    and {row["repeat"] for row in rows} == set(range(1, repeats + 1)))
        verdicts[variant] = "pass" if complete and all(row["passed"] for row in rows) else "fail"
    return {"verdict": verdicts["candidate"], "verdict_by_variant": verdicts, "comparisons": comparisons}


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
    excerpt = case.performance is not None
    score = (case.performance.read_bytes() if excerpt else
             f"sample,event,key,value\n2400,note_on,{case.note},{case.velocity:.17g}\n".encode())
    expected = {"status": "complete", "renderer_sha256": renderer_sha,
                "analysis_kind": "excerpt_total_ratios" if excerpt else "isolated_held_note",
                "note_midi": None if excerpt else case.note,
                "hammer_velocity_m_s": None if excerpt else case.velocity, "repeats": case.repeats,
                "render_frames": int(case.duration * bench.SR + 0.5), "analysis_duration_seconds": case.analysis_duration,
                "analysis_band_hz": [0.0, case.analysis_top_hz], "performance_sha256": hashlib.sha256(score).hexdigest()}
    if not case.check_range:
        expected["reference_verdict"] = "not_evaluated"
    if case.cost_policy_document is not None:
        expected["cost_policy"] = case.cost_policy_document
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
    cost_policy = report["identity"].get("cost_policy")
    matched = report["identity"].get("matched_takes_manifest")
    workloads = report["identity"].get("performance_cases_manifest")
    report["reference_verdict"] = "not_evaluated"
    report["reference_verdict_by_variant"] = dict.fromkeys(bench.VARIANTS, "not_evaluated")
    if matched is not None and report["status"] != "running":
        for row in report["cases"]:
            if row["status"] != "complete" or "acoustic_acceptance" not in row:
                row["acoustic_acceptance"] = acoustic_results({}, [])
        report["reference_verdict_by_variant"] = {
            variant: ("pass" if report["status"] == "complete" and report["cases"]
                      and all(row["acoustic_acceptance"]["verdict_by_variant"][variant] == "pass"
                              for row in report["cases"]) else "fail") for variant in bench.VARIANTS}
        report["reference_verdict"] = report["reference_verdict_by_variant"]["candidate"]
    report["comparative_verdict"] = "not_evaluated"
    report["cost_verdict"] = "not_evaluated"
    if cost_policy is not None and report["status"] != "running":
        for row in report["cases"]:
            if row["status"] != "complete" or "cost_acceptance" not in row:
                row["cost_acceptance"] = acceptance.evaluate_cost({}, cost_policy["policy"])
        report["cost_verdict"] = ("pass" if report["status"] == "complete" and report["cases"]
            and all(row["cost_acceptance"]["verdict"] == "pass" for row in report["cases"]) else "fail")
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
    acoustic = report["reference_verdict"].replace("_", " ")
    lines = ["# Piano matched-render campaign", "", f"Status: **{report['status']}**. Comparative gate: **{report['comparative_verdict']}**. Cost gate: **{report['cost_verdict']}**. Acoustic acceptance: **{acoustic}**.", "",
             ("Each score uses its declared render horizon, onset and analysis interval."
              if workloads is not None else f"Common interval: {identity['analysis_duration_seconds']:g} s after onset; common band: 0–{identity['analysis_band_hz'][1]:g} Hz."),
             ("Matched-take empirical ranges grade each microphone and summed power, for every case and repeat. Matching conditions are the caller's declaration."
              if matched is not None else "Musical excerpts have total-band diagnostics and measured costs; acoustic acceptance is not evaluated."
              if workloads is not None else "Screened recordings are population diagnostics. Nominal hammer speeds are not measurements of recorded strikes."),
             "Descriptor medians require every requested repeat; unavailable values stay unavailable. No aggregate realism score is calculated.", ""]
    if workloads is not None:
        lines += [f"Performance manifest SHA-256: `{workloads['sha256']}`. Exact score identities and intervals are frozen in campaign.json.",
                  "Scores retain their authored event order, hammer speeds and pedal controls on the 48 kHz clock. No isolated-strike attack or decay grades apply to music.", ""]
    if matched is not None:
        setup = matched["document"]["setup"]
        lines += [f"Declared instrument: {setup['instrument']}. Recording setup: {setup['recording_notes']}",
                  f"Matched-takes manifest SHA-256: {matched['sha256']}. Pedal up; held notes; ordered microphone coordinates in metres: {setup['microphones_m']}.",
                  "A range pass is scoped to these declared takes and descriptors; it does not establish listening equivalence or mesh/high-band convergence.",
                  "Reference medians below are diagnostic only. Acceptance uses the extrema of all supported matched takes, separately for each channel.", ""]
    if policy is not None or cost_policy is not None:
        selected_policy = policy or cost_policy
        limits = selected_policy["policy"]["cost_limits"]
        lines += [f"Policy SHA-256: `{selected_policy['sha256']}`. Its complete rules are frozen in campaign.json.",
                  ("The comparative gate checks summed-power distance to the same population recording for every paired repeat; table medians do not decide it."
                   if policy is not None else "The cost gate checks every paired repeat independently of acoustic acceptance; table medians do not decide it."),
                  f"Per-repeat candidate cost limits: wall/control ≤ {limits['max_wall_ratio']:g}; wall/audio ≤ {limits['max_wall_seconds_per_audio_second']:g} s/s; peak RSS ≤ {limits['max_peak_rss_bytes']} bytes.", ""]
    lines += ["| Case | State | Comparative gate | Cost gate | Control range | Candidate range | Control wall (s) | Candidate wall (s) | Latest attempt |",
              "|---|---|---|---|---|---|---:|---:|---|"]
    def formatted(value):
        return "unavailable" if value is None else f"{value:.6g}"
    for row in report["cases"]:
        timing = row["summary"]["timing"]
        costs = [formatted(timing.get(v, {}).get("median_wall_seconds")) for v in bench.VARIANTS]
        attempt = row["attempts"][-1] if row["attempts"] else None
        link = f"[{attempt['directory']}]({attempt['directory']}/report.md)" if attempt and attempt.get("report_sha256") else "not completed"
        verdict = row.get("comparative_acceptance", {}).get("verdict", "not_evaluated")
        cost_verdict = row.get("cost_acceptance", {}).get("verdict", "not_evaluated")
        ranges = row.get("acoustic_acceptance", {}).get("verdict_by_variant", {})
        lines.append(f"| {row['id']} | {row['status']} | {verdict} | {cost_verdict} | {ranges.get('control', 'not_evaluated')} | {ranges.get('candidate', 'not_evaluated')} | {' | '.join(costs)} | {link} |")
    for row in report["cases"]:
        summary = row["summary"]
        speed_basis = "declared matched" if matched is not None else "nominal"
        lines += ["", f"## {row['id']}", ""]
        if workloads is not None:
            lines += [f"Render {row['render_frames'] / bench.SR:g} s; analyze {row['analysis_duration_seconds']:g} s from {row['analysis_onset_ms']:g} ms. Score SHA-256: `{row['performance_sha256']}`.", "",
                      "| Summed-power excerpt metric | Control | Candidate | Candidate − control |",
                      "|---|---:|---:|---:|"]
        else:
            lines += [f"MIDI {row['note_midi']}; {row['dynamic']}; {speed_basis} hammer speed {row['hammer_velocity_m_s']:g} m/s.", ""]
        if matched is not None:
            lines += ["Takes: " + ", ".join(f"{take['id']} ({take['sample_rate_hz']} Hz)" for take in row["reference_takes"]), "",
                      "| Summed-power metric | Reference median | Reference range | Control | Candidate | Candidate − control | Absolute-error reduction |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
        elif workloads is None:
            lines += ["| Summed-power metric | Recording | Control | Candidate | Candidate − control | Absolute-error reduction |",
                      "|---|---:|---:|---:|---:|---:|"]
        for key in summary["metrics"]["reference"]:
            values = [summary["metrics"][v][key] for v in ("reference", "control", "candidate")]
            values += [summary["candidate_minus_control"][key], summary["absolute_error_reduction"][key]]
            cells = [formatted(value) for value in values]
            if workloads is not None:
                cells = cells[1:4]
            if matched is not None:
                bound = summary["reference_ranges"][key]
                cells.insert(1, "unavailable" if bound is None else f"[{formatted(bound[0])}, {formatted(bound[1])}]")
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        if row["attempts"] and row["attempts"][-1].get("error"):
            lines += ["", row["attempts"][-1]["error"]]
        failed = (row.get("comparative_acceptance", {}).get("failures", [])
                  + row.get("cost_acceptance", {}).get("failures", []))
        if failed:
            lines += ["", "### Comparative failures" if policy is not None else "### Cost failures", "", "| Repeat | Requirement | Observed | Required | Detail |",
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
        comparisons = row.get("acoustic_acceptance", {}).get("comparisons", [])
        failed_ranges = [(comparison, failure) for comparison in comparisons
                         for failure in comparison["outside_or_missing"]]
        if failed_ranges:
            lines += ["", "### Outside matched-take ranges", "",
                      "| Variant | Repeat | Channel | Metric | Observed | Reference range | Reason |",
                      "|---|---:|---|---|---:|---|---|"]
            for comparison, failure in failed_ranges:
                bound = failure.get("range")
                interval = "unavailable" if bound is None else f"[{formatted(bound[0])}, {formatted(bound[1])}]"
                reason = failure.get("reason", "").replace("|", "\\|").replace("\n", " ")
                lines.append(f"| {comparison['variant']} | {comparison['repeat']} | {failure['channel']} | {failure.get('metric', 'octave decay')} | {formatted(failure.get('candidate'))} | {interval} | {reason} |")
    lines += ["", ("Excerpt descriptor differences are diagnostic; no reference agreement is evaluated. Each attempt retains its own native logs,"
                   if workloads is not None else "Positive absolute-error reduction means closer on that descriptor only. Each attempt retains its own native logs,"),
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
        cost_policy = identity.get("cost_policy")
        if args.resume:
            if report.get("format") != FORMAT or report.get("identity") != identity:
                raise ValueError("campaign experiment changed; use a fresh output directory")
            if [r["id"] for r in report["cases"]] != [case.case for case in cases]:
                raise ValueError("saved campaign case list differs from the requested experiment")
            for row, case, refs in zip(report["cases"], cases, references):
                if row["status"] == "complete":
                    prior = completed_report(out, row, case, refs, identity["renderer_sha256"])
                    row["summary"] = case_summary(prior, refs, case.repeats)
                    if case.check_range:
                        row["acoustic_acceptance"] = acoustic_results(prior, refs)
                    if policy is not None:
                        row["comparative_acceptance"] = acceptance.evaluate_case(prior, row["id"], policy["policy"])
                    if cost_policy is not None:
                        row["cost_acceptance"] = acceptance.evaluate_cost(prior, cost_policy["policy"])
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
                native = bench.run_benchmark(case, references=refs, expected_renderer_sha=identity["renderer_sha256"],
                                             expected_performance_sha=getattr(case, "expected_performance_sha", None))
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
                if case.check_range:
                    row["acoustic_acceptance"] = acoustic_results(native, refs)
                if policy is not None:
                    row["comparative_acceptance"] = acceptance.evaluate_case(native, row["id"], policy["policy"])
                if cost_policy is not None:
                    row["cost_acceptance"] = acceptance.evaluate_cost(native, cost_policy["policy"])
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
    print(f"{report['status']}; comparative gate {report['comparative_verdict']}; cost gate {report['cost_verdict']}; acoustic acceptance {report['reference_verdict']}; {out / 'campaign.md'}")
    return 130 if interrupted else int(report["status"] != "complete" or report["comparative_verdict"] == "fail"
                                      or report["reference_verdict"] == "fail" or report["cost_verdict"] == "fail")


if __name__ == "__main__":
    raise SystemExit(main())
