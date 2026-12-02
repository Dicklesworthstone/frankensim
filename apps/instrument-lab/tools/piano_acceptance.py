"""Comparative decisions for piano_campaign's already validated paired renders.

This development-only gate measures distance to population recordings. It does
not establish acoustic equivalence, source-slice convergence, or a default
renderer configuration. Tolerances and cost budgets must be declared in advance.
"""
import hashlib
import json
import math
from pathlib import Path
import re

from piano_radiation import OCTAVES


FORMAT = "piano-comparative-policy-v1"
CORE_METRICS = tuple(f"centroid_{ms}ms_hz" for ms in (10, 50, 200)) + tuple(
    f"fraction_above_{hz}_{window}"
    for window in ("10ms", "50ms", "200ms", "total") for hz in (2000, 5000))
DECAY_METRICS = tuple(f"decay_{hz}_db_per_s" for hz in OCTAVES)
KNOWN_METRICS = set(CORE_METRICS + DECAY_METRICS + (
    "fraction_above_2400_total", "fraction_above_6000_total", "3_4khz_relative_to_200_400hz_db"))
COST_KEYS = {"max_wall_ratio", "max_wall_seconds_per_audio_second", "max_peak_rss_bytes"}


def finite(value):
    """JSON booleans are not measurements; enormous integers are not finite floats."""
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate acceptance policy key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"nonfinite acceptance policy number: {value}")


def _keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{label}: expected exactly {', '.join(sorted(expected))}")


def load_policy(path, case_ids, repeats):
    """Freeze a complete policy before any render; never infer targets from results."""
    data = Path(path).read_bytes()
    policy = json.loads(data, object_pairs_hook=_object, parse_constant=_constant)
    _keys(policy, ("format", "minimum_repeats", "cases", "cost_limits"), "acceptance policy")
    if policy["format"] != FORMAT:
        raise ValueError(f"acceptance policy format must be {FORMAT}")
    minimum = policy["minimum_repeats"]
    if type(minimum) is not int or not 2 <= minimum <= 10:
        raise ValueError("minimum_repeats must be an integer in [2,10] for both A/B and B/A")
    if type(repeats) is not int or not minimum <= repeats <= 10:
        raise ValueError(f"acceptance policy requires --repeats in [{minimum},10]")
    cases = policy["cases"]
    if (not isinstance(cases, dict) or not cases or set(cases) != set(case_ids)
            or len(case_ids) != len(set(case_ids))):
        raise ValueError("acceptance policy cases must exactly match the selected reference IDs")
    improvements = 0
    for identity, rules in cases.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", identity):
            raise ValueError("invalid acceptance policy case ID")
        _keys(rules, ("max_error_increase", "min_error_reduction"), identity)
        guards, gains = rules["max_error_increase"], rules["min_error_reduction"]
        if (not isinstance(guards, dict) or not set(CORE_METRICS) <= set(guards)
                or not set(guards) <= KNOWN_METRICS or not set(guards).intersection(DECAY_METRICS)):
            raise ValueError(f"{identity}: guard all attack centroids, >2/>5 kHz shares and at least one named octave decay")
        if any(not finite(value) or value < 0 for value in guards.values()):
            raise ValueError(f"{identity}: max_error_increase values must be finite and nonnegative")
        if not isinstance(gains, dict) or not set(gains) <= set(guards):
            raise ValueError(f"{identity}: min_error_reduction must name guarded metrics")
        if any(not finite(value) or value <= 0 for value in gains.values()):
            raise ValueError(f"{identity}: required improvements must be finite and strictly positive")
        improvements += len(gains)
    if not improvements:
        raise ValueError("acceptance policy must require at least one strictly positive improvement")
    limits = policy["cost_limits"]
    _keys(limits, COST_KEYS, "cost_limits")
    if any(not finite(value) or value <= 0 for value in limits.values()):
        raise ValueError("cost limits must be finite and positive")
    if type(limits["max_peak_rss_bytes"]) is not int or limits["max_peak_rss_bytes"] > 16 * 1024**3:
        raise ValueError("max_peak_rss_bytes must be an integer of at most 16 GiB")
    return {"sha256": hashlib.sha256(data).hexdigest(), "policy": policy}


def evaluate_case(report, case_id, policy):
    """Check every pair, in native units, without averaging away a failed repeat.

The benchmark owns binary/score/native/WAV admission; the campaign owns pinned
reference and retained-artifact checks. This function consumes those admitted
measurements and refuses incomplete or unsupported comparative evidence.
"""
    checks = []

    def result():
        failures = [check for check in checks if not check["passed"]]
        return {"verdict": "fail" if failures else "pass", "checks": checks, "failures": failures}

    def refuse(reason):
        checks.append({"kind": "evidence", "reason": reason, "passed": False})
        return result()

    if case_id not in policy["cases"]:
        return refuse("case absent from the acceptance policy")
    repeats = report.get("repeats")
    if (report.get("status") != "complete" or report.get("case") != case_id
            or report.get("analysis_kind") != "isolated_held_note"
            or type(repeats) is not int or not policy["minimum_repeats"] <= repeats <= 10):
        return refuse("need a completed held-note case with every requested paired repeat")
    references = report.get("references", [])
    if (len(references) != 1
            or references[0].get("provenance", {}).get("clip", {}).get("id") != case_id):
        return refuse("need the same selected screened recording for both variants")
    rows = report.get("runs", [])
    expected = {(repeat, variant) for repeat in range(1, repeats + 1) for variant in ("control", "candidate")}
    pairs = {}
    for row in rows:
        key = (row.get("repeat"), row.get("variant"))
        if (type(key[0]) is not int or key not in expected or key in pairs
                or row.get("errors") != [] or type(row.get("returncode")) is not int
                or row["returncode"] != 0):
            return refuse("failed, duplicate or unexpected paired run")
        pairs[key] = row
    if set(pairs) != expected:
        return refuse("missing paired run")

    rules, limits = policy["cases"][case_id], policy["cost_limits"]
    reference = references[0]
    for repeat in range(1, repeats + 1):
        control, candidate = (pairs[repeat, variant] for variant in ("control", "candidate"))
        measurements = {"reference": reference, "control": control.get("measurement", {}),
                        "candidate": candidate.get("measurement", {})}
        for metric, tolerance in rules["max_error_increase"].items():
            values = {name: measurement.get("metrics", {}).get("power_sum", {}).get(metric)
                      for name, measurement in measurements.items()}
            missing = [name for name, value in values.items() if not finite(value)]
            reduction = None if missing else (abs(values["control"] - values["reference"])
                                              - abs(values["candidate"] - values["reference"]))
            minimum = rules["min_error_reduction"].get(metric, -tolerance)
            check = {"kind": "metric", "repeat": repeat, "metric": metric,
                     **{name: value if finite(value) else None for name, value in values.items()},
                     "error_reduction": reduction if finite(reduction) else None,
                     "minimum_error_reduction": minimum,
                     "passed": finite(reduction) and reduction >= minimum}
            if missing:
                reasons = [name + ": " + measurements[name].get("measurement_support", {}).get(
                    "unavailable_metrics", {}).get("power_sum", {}).get(metric, "missing or nonfinite measurement")
                    for name in missing]
                check["reason"] = "; ".join(reasons)
            elif not finite(reduction):
                check["reason"] = "nonfinite error reduction"
            checks.append(check)

        wall, baseline, duration = candidate.get("wall_seconds"), control.get("wall_seconds"), report.get("render_duration_seconds")

        def ratio(numerator, denominator):
            if not all(finite(value) and value > 0 for value in (numerator, denominator)):
                return None
            value = numerator / denominator
            return value if finite(value) else None

        costs = (("wall_ratio", ratio(wall, baseline), limits["max_wall_ratio"]),
                 ("wall_seconds_per_audio_second", ratio(wall, duration), limits["max_wall_seconds_per_audio_second"]),
                 ("peak_rss_bytes", candidate.get("peak_rss_bytes"), limits["max_peak_rss_bytes"]))
        for metric, value, maximum in costs:
            valid = finite(value) and value > 0 and (metric != "peak_rss_bytes" or type(value) is int)
            check = {"kind": "cost", "repeat": repeat, "metric": metric,
                     "value": value if valid else None, "maximum": maximum,
                     "passed": valid and value <= maximum}
            if not valid:
                check["reason"] = "missing, nonfinite or nonpositive measured cost"
            checks.append(check)
    return result()
