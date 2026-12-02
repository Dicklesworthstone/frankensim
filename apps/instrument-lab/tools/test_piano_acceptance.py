"""Synthetic comparative-gate decisions; no native acoustic or speed claims."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import piano_acceptance as acceptance


CASE = "synthetic-C6-mf"
CENTROID = "centroid_10ms_hz"
DECAY = "decay_4000_db_per_s"
CORE = tuple(f"centroid_{ms}ms_hz" for ms in (10, 50, 200)) + tuple(
    f"fraction_above_{hz}_{window}"
    for hz in (2000, 5000) for window in ("10ms", "50ms", "200ms", "total"))


def policy():
    return {
        "format": "piano-comparative-policy-v1", "minimum_repeats": 2,
        "cases": {CASE: {
            "max_error_increase": dict.fromkeys((*CORE, DECAY), 0.0),
            "min_error_reduction": {CENTROID: 150.0},
        }},
        "cost_limits": {"max_wall_ratio": 1.5,
                        "max_wall_seconds_per_audio_second": 3.0,
                        "max_peak_rss_bytes": 4096},
    }


def report():
    reference = {key: (1000.0 if key.startswith("centroid") else 0.4) for key in CORE}
    reference[DECAY] = -10.0
    result = {
        "format": "piano-matched-render-v2", "case": CASE, "status": "complete",
        "analysis_kind": "isolated_held_note", "reference_verdict": "not_evaluated",
        "repeats": 2, "render_duration_seconds": 1.0,
        "references": [{"metrics": {"power_sum": reference},
                        "provenance": {"clip": {"id": CASE}}}], "runs": [],
    }
    for repeat in (1, 2):
        for variant in (("control", "candidate") if repeat == 1 else ("candidate", "control")):
            candidate = variant == "candidate"
            metrics = {key: (950.0 if candidate else 800.0) if key.startswith("centroid")
                       else (0.35 if candidate else 0.2) for key in CORE}
            metrics[DECAY] = -9.5 if candidate else -8.0
            result["runs"].append({
                "variant": variant, "repeat": repeat, "returncode": 0, "errors": [],
                "wall_seconds": 3.0 if candidate else 2.0, "peak_rss_bytes": 4096,
                "measurement": {"metrics": {"power_sum": metrics}},
            })
    return result


def run_for(data, variant, repeat=1):
    return next(row for row in data["runs"] if (row["variant"], row["repeat"]) == (variant, repeat))


class PianoAcceptanceTests(unittest.TestCase):
    def setUp(self):
        # Keep the small protocol inputs inspectable, following the other piano tests.
        self.root = Path(tempfile.mkdtemp(prefix="piano-acceptance-tests-", dir="/tmp"))

    def load(self, document, case_ids=(CASE,), repeats=2):
        path = self.root / "policy.json"
        path.write_text(json.dumps(document))
        return acceptance.load_policy(path, list(case_ids), repeats)

    def evaluate(self, data=None, rules=None, expected="pass"):
        result = acceptance.evaluate_case(report() if data is None else data, CASE,
                                          policy() if rules is None else rules)
        self.assertEqual(result["verdict"], expected, result)
        self.assertEqual(bool(result["failures"]), expected == "fail")
        # Missing/nonfinite observations must still yield a writable failed receipt.
        json.dumps(result, allow_nan=False)
        return result

    def test_policy_is_bound_to_exact_bytes_cases_and_repeat_budget(self):
        document = policy()
        loaded = self.load(document)
        self.assertEqual(loaded["policy"], document)
        self.assertEqual(loaded["sha256"], hashlib.sha256((self.root / "policy.json").read_bytes()).hexdigest())
        self.assertEqual(set(acceptance.CORE_METRICS), set(CORE))
        self.assertIn(DECAY, acceptance.DECAY_METRICS)
        for ids, repeats in (((CASE, "missing"), 2), ((), 2), ((CASE,), 1)):
            with self.subTest(ids=ids, repeats=repeats), self.assertRaises(ValueError):
                self.load(document, ids, repeats)

    def test_policy_refuses_omitted_coverage_or_no_required_improvement(self):
        changes = [
            lambda p: p["cases"][CASE]["max_error_increase"].pop(CENTROID),
            lambda p: p["cases"][CASE]["max_error_increase"].pop(DECAY),
            lambda p: p["cases"][CASE]["min_error_reduction"].clear(),
            lambda p: p["cases"][CASE]["max_error_increase"].update(typo_metric=0),
            lambda p: p["cases"][CASE]["min_error_reduction"].update(decay_8000_db_per_s=1),
            lambda p: p["cost_limits"].pop("max_peak_rss_bytes"),
            lambda p: p.update(unknown_setting=True),
            lambda p: p["cases"][CASE].update(unknown_setting=True),
            lambda p: p["cost_limits"].update(unknown_setting=True),
        ]
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                document = policy()
                change(document)
                with self.assertRaises(ValueError):
                    self.load(document)

    def test_policy_refuses_nonfinite_boolean_and_out_of_domain_budgets(self):
        changes = [
            (lambda p, v: p.update(minimum_repeats=v), (True, 1, 11, 2.5)),
            (lambda p, v: p["cases"][CASE]["max_error_increase"].update({CENTROID: v}),
             (True, -1, float("nan"), float("inf"))),
            (lambda p, v: p["cases"][CASE]["min_error_reduction"].update({CENTROID: v}),
             (True, 0, -1, float("nan"))),
            (lambda p, v: p["cost_limits"].update(max_wall_ratio=v), (True, 0, -1, float("inf"))),
            (lambda p, v: p["cost_limits"].update(max_peak_rss_bytes=v), (True, 0, 1.5, 16 * 1024**3 + 1)),
        ]
        for index, (change, values) in enumerate(changes):
            for value in values:
                with self.subTest(change=index, value=value):
                    document = policy()
                    change(document, value)
                    with self.assertRaises(ValueError):
                        self.load(document)
        path = self.root / "duplicate.json"
        text = json.dumps(policy()).replace('"minimum_repeats": 2', '"minimum_repeats": 3, "minimum_repeats": 2')
        path.write_text(text)
        with self.assertRaises(ValueError):
            acceptance.load_policy(path, [CASE], 2)

    def test_exact_improvement_and_cost_boundaries_pass_per_repeat(self):
        result = self.evaluate()
        self.assertGreaterEqual(len(result["checks"]), 2 * (len(CORE) + 1 + 3))
        self.assertTrue(all(check["passed"] for check in result["checks"]))
        self.assertEqual({check["repeat"] for check in result["checks"]}, {1, 2})

    def test_brightness_overshoot_is_farther_from_the_recording(self):
        data = report()
        run_for(data, "candidate")["measurement"]["metrics"]["power_sum"][CENTROID] = 1400.0
        result = self.evaluate(data, expected="fail")
        self.assertTrue(any(row.get("metric") == CENTROID for row in result["failures"]))

    def test_one_regressing_repeat_cannot_be_hidden_by_a_better_median(self):
        data = report()
        run_for(data, "candidate", 1)["measurement"]["metrics"]["power_sum"][CENTROID] = 1000.0
        run_for(data, "candidate", 2)["measurement"]["metrics"]["power_sum"][CENTROID] = 750.0
        rules = policy()
        rules["cases"][CASE]["min_error_reduction"][CENTROID] = 50.0
        # The candidate median is 875, improving error by 75; the first repeat is perfect.
        # No aggregation is permitted to excuse the second repeat's larger error.
        result = self.evaluate(data, rules, expected="fail")
        self.assertTrue(any(row.get("repeat") == 2 for row in result["failures"]))

    def test_error_increase_tolerance_uses_descriptor_units_and_inclusive_boundary(self):
        data, rules = report(), policy()
        key = "centroid_50ms_hz"
        rules["cases"][CASE]["max_error_increase"][key] = 1.0
        metrics = run_for(data, "candidate")["measurement"]["metrics"]["power_sum"]
        metrics[key] = 799.0
        self.evaluate(data, rules)
        metrics[key] = 798.999
        self.evaluate(data, rules, expected="fail")

    def test_zero_control_error_is_not_a_division_or_an_automatic_improvement(self):
        data = report()
        key = "fraction_above_2000_total"
        data["references"][0]["metrics"]["power_sum"][key] = 0.0
        for row in data["runs"]:
            row["measurement"]["metrics"]["power_sum"][key] = 0.0
        self.evaluate(data)
        run_for(data, "candidate")["measurement"]["metrics"]["power_sum"][key] = 0.01
        self.evaluate(data, expected="fail")

    def test_unavailable_required_metrics_fail_with_json_safe_diagnostics(self):
        for source in ("reference", "control", "candidate"):
            for missing in (None, float("nan"), float("inf"), True):
                with self.subTest(source=source, value=missing):
                    data = report()
                    measurement = data["references"][0] if source == "reference" else run_for(data, source)["measurement"]
                    measurement["metrics"]["power_sum"][DECAY] = missing
                    self.evaluate(data, expected="fail")
        data = report()
        run_for(data, "candidate")["measurement"]["metrics"]["power_sum"].pop(CENTROID)
        self.evaluate(data, expected="fail")

    def test_cost_limits_require_every_pair_and_finite_positive_measurements(self):
        changes = [("candidate", "wall_seconds", v) for v in (3.001, None, 0, float("nan"), True)]
        changes += [("candidate", "peak_rss_bytes", v) for v in (4097, None, True)]
        changes += [("control", "wall_seconds", v) for v in (0, None, float("inf"), True)]
        for variant, key, value in changes:
            with self.subTest(variant=variant, key=key, value=value):
                data = report()
                run_for(data, variant, 2)[key] = value
                self.evaluate(data, expected="fail")
        data = report()
        run_for(data, "candidate", 1)["wall_seconds"] = 1.0
        run_for(data, "candidate", 2)["wall_seconds"] = 4.0
        self.evaluate(data, expected="fail")  # Median candidate cost 2.5 s is within budget.

    def test_incomplete_duplicate_failed_and_mismatched_evidence_never_passes(self):
        changes = [
            lambda r: r.update(status="failed"),
            lambda r: r.update(analysis_kind="excerpt_total_ratios"),
            lambda r: r.update(repeats=1),
            lambda r: r.update(case="different-note"),
            lambda r: r["runs"].pop(),
            lambda r: r["runs"].append(copy.deepcopy(r["runs"][0])),
            lambda r: r["runs"][0].update(repeat=3),
            lambda r: r["runs"][0].update(returncode=1),
            lambda r: r["runs"][0]["errors"].append("native receipt missing"),
            lambda r: r["references"].clear(),
            lambda r: r["references"][0]["provenance"]["clip"].update(id="different-recording"),
        ]
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                data = report()
                change(data)
                self.evaluate(data, expected="fail")


if __name__ == "__main__":
    unittest.main()
