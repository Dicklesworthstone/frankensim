"""Synthetic musical-workload protocol; the fixture does not perform the score."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import piano_campaign as campaign
import test_piano_bench as bench_fixture


class PianoPerformanceCampaignTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="piano-performance-campaign-tests-", dir="/tmp"))
        self.binary = bench_fixture.PianoBenchTests.renderer(self)
        self.manifest, self.policy = self.root / "performances.json", self.root / "cost.json"
        self.score_bytes = [
            ("# fixed chord and pedal order\r\nsample,event,key,value\r\n0,sustain,0,1\r\n"
             "2400,note_on,60,2\r\n2400,note_on,64,2.5\r\n2400,note_on,67,3\r\n"
             "18000,note_off,60,0\r\n18000,note_off,64,0\r\n18000,note_off,67,0\r\n23999,sustain,0,0\r\n").encode(),
            ("sample,event,key,value\n0,una_corda,0,1\n2400,note_on,57,1.2\n2400,note_on,69,3\n"
             "2400,sostenuto,0,1\n28800,note_off,57,0\n28800,note_off,69,0\n"
             "38399,sostenuto,0,0\n38399,una_corda,0,0\n").encode()]
        self.scores = [self.root / "chord.csv", self.root / "pedal.csv"]
        self.document = {"format": "piano-performance-cases-v1", "cases": []}
        for path, data, duration, analysis in zip(self.scores, self.score_bytes, (0.5, 0.8), (0.3, 0.5)):
            path.write_bytes(data)
            self.document["cases"].append({"id": path.stem, "performance": path.name,
                "sha256": hashlib.sha256(data).hexdigest(), "sample_rate_hz": 48000,
                "duration_seconds": duration, "analysis_duration_seconds": analysis, "onset_ms": 50})
        self.manifest.write_text(json.dumps(self.document))
        self.policy_document = {"format": "piano-cost-policy-v1", "minimum_repeats": 2,
            # Real subprocesses exercise the protocol; exact timing boundaries have unit coverage.
            "cost_limits": {"max_wall_ratio": 1000, "max_wall_seconds_per_audio_second": 1000,
                            "max_peak_rss_bytes": 1024**3}}
        self.policy.write_text(json.dumps(self.policy_document))

    def invoke(self, name="out", extra=(), *, qualify=True):
        out = self.root / name
        args = ["--performance-cases", str(self.manifest), "--renderer", str(self.binary),
                "--out", str(out), "--backend", "off", "--repeats", "2", "--threads", "1",
                "--timeout-seconds", "60"]
        if qualify:
            args += ["--cost-policy", str(self.policy)]
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            try:
                code = campaign.main([*args, *extra])
            except SystemExit as error:
                code = error.code
        self.stderr = stderr.getvalue()
        path = out / "campaign.json"
        return code, json.loads(path.read_text()) if path.exists() else None

    def calls(self):
        path = self.binary.with_suffix(".calls")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def attempt(self, report, index=0, name="out"):
        return self.root / name / report["cases"][index]["attempts"][-1]["directory"]

    @staticmethod
    def snapshot(directory):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir() if p.is_file()}

    def assert_diagnostic(self, report):
        self.assertEqual(report["reference_verdict"], "not_evaluated")
        self.assertEqual(report["comparative_verdict"], "not_evaluated")

    def test_mixed_horizons_preserve_scores_qualify_costs_and_resume_without_rendering(self):
        code, report = self.invoke()
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual((report["status"], report["cost_verdict"]), ("complete", "pass"))
        self.assert_diagnostic(report)
        self.assertEqual(report["identity"]["performance_cases_manifest"], {
            "sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(), "document": self.document})
        self.assertEqual(len(self.calls()), 8)
        evidence = []
        for index, spec in enumerate(self.document["cases"]):
            row, directory = report["cases"][index], self.attempt(report, index)
            expected = {"id": spec["id"], "performance_sha256": spec["sha256"], "sample_rate_hz": 48000,
                        "render_frames": round(spec["duration_seconds"] * 48000),
                        "analysis_duration_seconds": spec["analysis_duration_seconds"], "analysis_onset_ms": 50}
            self.assertEqual({key: row[key] for key in expected}, expected)
            self.assertEqual((directory / "performance.csv").read_bytes(), self.score_bytes[index])
            score_text = self.score_bytes[index].decode().replace("\r\n", "\n")
            self.assertEqual([call["score"] for call in self.calls()[index * 4:index * 4 + 4]], [score_text] * 4)
            self.assertEqual(row["cost_acceptance"]["verdict"], "pass")
            summary = row["summary"]
            self.assertEqual(summary["reference_count"], 0)
            self.assertTrue(summary["metrics"]["candidate"])
            self.assertTrue(all(value is None for value in summary["metrics"]["reference"].values()))
            native = json.loads((directory / "report.json").read_text())
            self.assertEqual(native["analysis_kind"], "excerpt_total_ratios")
            for run in native["runs"]:
                self.assertEqual(run["measurement"]["onset_sample"], 2400)
                self.assertTrue(all(key.endswith("_total") or key == "3_4khz_relative_to_200_400hz_db"
                                    for key in run["measurement"]["metrics"]["power_sum"]))
            evidence.append(self.snapshot(directory))
        code, resumed = self.invoke(extra=["--resume"])
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(resumed["cases"], report["cases"])
        self.assertEqual([self.snapshot(self.attempt(resumed, i)) for i in range(2)], evidence)
        self.assertEqual(len(self.calls()), 8)
        code, diagnostic = self.invoke("diagnostic", ["--repeats", "1"], qualify=False)
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(diagnostic["cost_verdict"], "not_evaluated")
        self.assert_diagnostic(diagnostic)

    def test_cost_failure_remains_complete_and_resume_regrades_forged_passes(self):
        self.policy_document["cost_limits"]["max_peak_rss_bytes"] = 1
        self.policy.write_text(json.dumps(self.policy_document))
        code, report = self.invoke()
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual((report["status"], report["cost_verdict"]), ("complete", "fail"))
        self.assert_diagnostic(report)
        evidence = [self.snapshot(self.attempt(report, i)) for i in range(2)]
        costs = [row["summary"]["timing"] for row in report["cases"]]
        report["cost_verdict"] = report["reference_verdict"] = report["comparative_verdict"] = "pass"
        for row in report["cases"]:
            row["cost_acceptance"] = {"verdict": "pass", "checks": [], "failures": []}
            row["summary"]["timing"] = {"forged": 0}
        (self.root / "out" / "campaign.json").write_text(json.dumps(report))
        code, resumed = self.invoke(extra=["--resume"])
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual((resumed["status"], resumed["cost_verdict"]), ("complete", "fail"))
        self.assert_diagnostic(resumed)
        self.assertTrue(all(row["cost_acceptance"]["failures"] for row in resumed["cases"]))
        self.assertEqual([row["summary"]["timing"] for row in resumed["cases"]], costs)
        self.assertEqual([self.snapshot(self.attempt(resumed, i)) for i in range(2)], evidence)
        self.assertEqual(len(self.calls()), 8)

    def test_input_changes_and_incompatible_options_refuse_before_launch_and_resume(self):
        original = self.manifest.read_bytes()
        for change in ("score", "clock", "horizon", "analysis", "missing"):
            with self.subTest(preflight=change):
                document = copy.deepcopy(self.document)
                spec = document["cases"][0]
                if change == "score":
                    self.scores[0].write_bytes(self.score_bytes[0] + b"# changed\n")
                else:
                    field, value = {"clock": ("sample_rate_hz", 24000), "horizon": ("duration_seconds", 0.49),
                                    "analysis": ("analysis_duration_seconds", 0.46),
                                    "missing": ("performance", "missing.csv")}[change]
                    spec[field] = value
                self.manifest.write_text(json.dumps(document))
                code, report = self.invoke(change)
                self.assertEqual(code, 2, self.stderr)
                self.assertIsNone(report)
                self.assertEqual(self.calls(), [])
                self.scores[0].write_bytes(self.score_bytes[0])
                self.manifest.write_bytes(original)
        for index, flags in enumerate((["--duration", "0.5"], ["--analysis-duration", "0.3"],
                ["--reference-id", "screened"], ["--matched-cases", str(self.manifest)],
                ["--reference-root", str(self.root)], ["--reference-manifest", str(self.manifest)],
                ["--acceptance-policy", str(self.policy)])):
            with self.subTest(flags=flags):
                code, _ = self.invoke(f"mixed-{index}", flags)
                self.assertEqual(code, 2, self.stderr)
                self.assertEqual(self.calls(), [])
        code, report = self.invoke()
        self.assertEqual(code, 0, self.stderr)
        evidence = self.snapshot(self.attempt(report))
        for change in ("score", "repinned_score", "clock", "horizon", "analysis", "onset", "manifest"):
            with self.subTest(resume=change):
                document = copy.deepcopy(self.document)
                spec = document["cases"][0]
                if change in ("score", "repinned_score"):
                    self.scores[0].write_bytes(self.score_bytes[0] + b"# changed\n")
                    if change == "repinned_score":
                        spec["sha256"] = hashlib.sha256(self.scores[0].read_bytes()).hexdigest()
                elif change != "manifest":
                    field, value = {"clock": ("sample_rate_hz", 24000), "horizon": ("duration_seconds", 0.51),
                                    "analysis": ("analysis_duration_seconds", 0.31), "onset": ("onset_ms", 51)}[change]
                    spec[field] = value
                self.manifest.write_bytes(original + b"\n" if change == "manifest" else json.dumps(document).encode())
                code, _ = self.invoke(extra=["--resume"])
                self.assertEqual(code, 2, self.stderr)
                self.assertEqual(len(self.calls()), 8)
                self.assertEqual(self.snapshot(self.attempt(report)), evidence)
                self.scores[0].write_bytes(self.score_bytes[0])
                self.manifest.write_bytes(original)

    def test_shared_budget_and_interrupt_cannot_qualify_unfinished_music(self):
        clock, original_run = [campaign.time.monotonic()], campaign.bench.run_benchmark

        def exhaust_budget(*args, **kwargs):
            result = original_run(*args, **kwargs)
            clock[0] += 61
            return result

        with patch.object(campaign, "time", SimpleNamespace(monotonic=lambda: clock[0])), \
                patch.object(campaign.bench, "run_benchmark", side_effect=exhaust_budget):
            code, report = self.invoke()
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual((report["status"], report["cost_verdict"]), ("incomplete", "fail"))
        self.assert_diagnostic(report)
        self.assertEqual([row["status"] for row in report["cases"]], ["complete", "pending"])
        self.assertEqual(len(self.calls()), 4)
        before, costs = self.snapshot(self.attempt(report)), report["cases"][0]["summary"]["timing"]
        code, resumed = self.invoke(extra=["--resume"])
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(resumed["cost_verdict"], "pass")
        self.assertEqual(resumed["cases"][0]["summary"]["timing"], costs)
        self.assertEqual(self.snapshot(self.attempt(resumed)), before)
        self.assertEqual(len(self.calls()), 8)
        with patch.object(campaign, "artifacts", side_effect=KeyboardInterrupt):
            code, interrupted = self.invoke("interrupted")
        self.assertEqual(code, 130, self.stderr)
        self.assertEqual((interrupted["status"], interrupted["cost_verdict"]), ("interrupted", "fail"))
        self.assert_diagnostic(interrupted)

    def test_score_mutation_after_preflight_stops_before_second_native_case(self):
        original_run = campaign.bench.run_benchmark

        def change_next_score(*args, **kwargs):
            result = original_run(*args, **kwargs)
            self.scores[1].write_bytes(self.score_bytes[1] + b"# changed after preflight\n")
            return result

        with patch.object(campaign.bench, "run_benchmark", side_effect=change_next_score):
            code, report = self.invoke()
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual((report["status"], report["cost_verdict"]), ("incomplete", "fail"))
        self.assertEqual([row["status"] for row in report["cases"]], ["complete", "failed"])
        self.assertIn("performance changed", report["cases"][1]["attempts"][-1]["error"])
        self.assertEqual(len(self.calls()), 4)
        before = self.snapshot(self.attempt(report))
        self.scores[1].write_bytes(self.score_bytes[1])
        code, resumed = self.invoke(extra=["--resume"])
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(resumed["cost_verdict"], "pass")
        self.assertEqual(self.snapshot(self.attempt(resumed)), before)
        self.assertEqual(len(self.calls()), 8)


if __name__ == "__main__":
    unittest.main()
