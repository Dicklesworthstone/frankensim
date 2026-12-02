"""Synthetic matched-take campaign protocol; no real-grand acceptance claims."""
import array
import contextlib
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import piano_campaign as campaign
import test_piano_bench as bench_fixture


class PianoMatchedCampaignTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="piano-matched-campaign-tests-", dir="/tmp"))
        self.binary = bench_fixture.PianoBenchTests.renderer(self)
        self.manifest = self.root / "matched.json"
        self.document = {"format": "piano-matched-takes-v1", "setup": {
            "instrument": "Synthetic protocol fixture", "recording_notes": "Not a recorded piano",
            "pedal": "up", "held_notes": True, "microphones_m": [[0.2, 0.8, 1], [1.2, 0.8, 1]]}, "cases": []}
        for identity, note, velocity, dynamic, gain in (("a3-mf", 57, 2, "mf", 1), ("c6-ff", 84, 4.5, "ff", 0.7)):
            takes = [self.reference(f"{identity}-{i}", gain, high, decay)
                     for i, (high, decay) in enumerate(((0.9, 7.5), (1.1, 8.5)))]
            self.document["cases"].append({"id": identity, "note_midi": note,
                "hammer_velocity_m_s": velocity, "dynamic": dynamic, "takes": takes})
        self.save_manifest()

    def reference(self, identity, gain, high, decay, *, noisy=False):
        samples, rng = array.array("f"), random.Random(17)
        for frame in range(57600):
            t = max(0, (frame - 2400) / 48000)
            value = gain * 2 * math.exp(-decay * t) * (math.sin(2 * math.pi * 400 * t)
                                                     + high * math.sin(2 * math.pi * 6000 * t))
            if noisy:
                value += 10 * rng.uniform(-1, 1)  # Stationary contamination prevents a supported decay.
            samples.extend((value, -value))
        if sys.byteorder != "little":
            samples.byteswap()
        payload = samples.tobytes()
        fmt = struct.pack("<HHIIHH", 3, 2, 48000, 384000, 8, 32)
        body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
        body += b"data" + struct.pack("<I", len(payload)) + payload
        path = self.root / f"{identity}.wav"
        data = b"RIFF" + struct.pack("<I", len(body)) + body
        path.write_bytes(data)
        return {"id": identity, "path": path.name, "sha256": hashlib.sha256(data).hexdigest(), "onset_ms": 50}

    def save_manifest(self, document=None):
        self.manifest.write_text(json.dumps(self.document if document is None else document))

    def invoke(self, name="out", extra=()):
        out = self.root / name
        args = ["--matched-cases", str(self.manifest), "--renderer", str(self.binary),
                "--out", str(out), "--backend", "off", "--duration", "1.2", "--analysis-duration", "1",
                "--repeats", "1", "--threads", "1", "--timeout-seconds", "60", *extra]
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            try:
                code = campaign.main(args)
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

    def test_matched_cases_pass_ranges_keep_controls_and_regrade_resume(self):
        code, report = self.invoke()
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["reference_verdict"], "pass")
        self.assertEqual(report["reference_verdict_by_variant"], {"control": "fail", "candidate": "pass"})
        self.assertEqual(report["comparative_verdict"], "not_evaluated")
        self.assertEqual(len(self.calls()), 4)
        for index, spec in enumerate(self.document["cases"]):
            row, directory = report["cases"][index], self.attempt(report, index)
            score = f"sample,event,key,value\n2400,note_on,{spec['note_midi']},{spec['hammer_velocity_m_s']:.17g}\n"
            self.assertEqual((directory / "performance.csv").read_text(), score)
            self.assertEqual([call["score"] for call in self.calls()[index * 2:index * 2 + 2]], [score, score])
            self.assertEqual(row["acoustic_acceptance"]["verdict"], "pass")
            failures = [failure for comparison in row["acoustic_acceptance"]["comparisons"]
                        for failure in comparison["outside_or_missing"]]
            self.assertEqual({failure["channel"] for failure in failures}, {"left", "right", "power_sum"})
            summary = row["summary"]
            self.assertEqual(summary["reference_count"], 2)
            native = json.loads((directory / "report.json").read_text())
            key = "centroid_10ms_hz"
            values = [ref["metrics"]["power_sum"][key] for ref in native["references"]]
            self.assertEqual(summary["reference_ranges"][key], [min(values), max(values)])
            self.assertEqual(summary["metrics"]["reference"][key], sum(values) / 2)
        first, costs = self.attempt(report), report["cases"][0]["summary"]["timing"]
        before = self.snapshot(first)
        report["reference_verdict"] = "fail"
        report["cases"][0]["acoustic_acceptance"] = {"verdict": "fail", "comparisons": [],
                                                       "verdict_by_variant": {"control": "pass", "candidate": "fail"}}
        (self.root / "out" / "campaign.json").write_text(json.dumps(report))
        code, resumed = self.invoke(extra=["--resume"])
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(resumed["reference_verdict_by_variant"], {"control": "fail", "candidate": "pass"})
        self.assertEqual(resumed["cases"][0]["summary"]["timing"], costs)
        self.assertEqual(self.snapshot(first), before)
        self.assertEqual(len(self.calls()), 4)

    def test_matched_acoustic_pass_also_requires_every_cost_budget_and_regrades_resume(self):
        policy = self.root / "cost.json"
        # Protocol success must not depend on scheduling noise; unit tests cover exact cost bounds.
        document = {"format": "piano-cost-policy-v1", "minimum_repeats": 2,
                    "cost_limits": {"max_wall_ratio": 1000, "max_wall_seconds_per_audio_second": 1000,
                                    "max_peak_rss_bytes": 1024**3}}
        policy.write_text(json.dumps(document))
        flags = ["--cost-policy", str(policy), "--repeats", "2"]
        code, report = self.invoke(extra=flags)
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual((report["reference_verdict"], report["cost_verdict"]), ("pass", "pass"))
        self.assertEqual(len(self.calls()), 8)
        document["cost_limits"]["max_wall_seconds_per_audio_second"] = 1e-12
        policy.write_text(json.dumps(document))
        code, report = self.invoke("slow", extra=flags)
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual(report["status"], "complete")
        self.assertEqual((report["reference_verdict"], report["cost_verdict"]), ("pass", "fail"))
        directory = self.attempt(report, name="slow")
        before = self.snapshot(directory)
        report["cost_verdict"] = "pass"
        for row in report["cases"]:
            row["cost_acceptance"] = {"verdict": "pass", "checks": [], "failures": []}
        (self.root / "slow" / "campaign.json").write_text(json.dumps(report))
        code, resumed = self.invoke("slow", extra=[*flags, "--resume"])
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual(resumed["cost_verdict"], "fail")
        self.assertTrue(all(row["cost_acceptance"]["failures"] for row in resumed["cases"]))
        self.assertEqual(self.snapshot(directory), before)
        self.assertEqual(len(self.calls()), 16)
        document["cost_limits"]["max_wall_seconds_per_audio_second"] = 1000
        policy.write_text(json.dumps(document))
        code, _ = self.invoke("slow", extra=[*flags, "--resume"])
        self.assertEqual(code, 2, self.stderr)
        self.assertEqual(len(self.calls()), 16)

    def test_one_dull_case_fails_the_complete_campaign_and_cannot_resume_as_a_pass(self):
        self.document["cases"][-1]["takes"] = [self.reference(f"dull-{i}", 0.7, high, decay)
            for i, (high, decay) in enumerate(((0.18, 7.5), (0.22, 8.5)))]
        self.save_manifest()
        code, report = self.invoke()
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["reference_verdict"], "fail")
        self.assertEqual([row["acoustic_acceptance"]["verdict"] for row in report["cases"]], ["pass", "fail"])
        report["reference_verdict"] = "pass"
        report["cases"][-1]["acoustic_acceptance"] = {"verdict": "pass", "comparisons": [],
                                                        "verdict_by_variant": {"control": "pass", "candidate": "pass"}}
        (self.root / "out" / "campaign.json").write_text(json.dumps(report))
        code, resumed = self.invoke(extra=["--resume"])
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual(resumed["reference_verdict"], "fail")
        self.assertEqual(len(self.calls()), 4)

    def test_invalid_missing_noisy_and_mixed_reference_inputs_refuse_before_rendering(self):
        noisy = self.reference("noisy", 1, 1, 8, noisy=True)
        for defect in ("missing", "hash", "noise"):
            with self.subTest(defect=defect):
                document = copy.deepcopy(self.document)
                take = document["cases"][-1]["takes"][-1]
                take.update({"path": "missing.wav"} if defect == "missing" else
                            {"sha256": "0" * 64} if defect == "hash" else noisy)
                self.save_manifest(document)
                code, report = self.invoke(defect)
                self.assertEqual(code, 2, self.stderr)
                self.assertIsNone(report)
                self.assertEqual(self.calls(), [])
        self.save_manifest()
        for index, flags in enumerate((["--reference-id", "screened"], ["--reference-root", str(self.root)],
                                      ["--reference-manifest", str(self.manifest)], ["--acceptance-policy", str(self.manifest)])):
            with self.subTest(flags=flags):
                code, _ = self.invoke(f"mixed-{index}", flags)
                self.assertEqual(code, 2, self.stderr)
                self.assertEqual(self.calls(), [])

    def test_resume_refuses_recording_manifest_onset_and_performance_changes(self):
        code, report = self.invoke()
        self.assertEqual(code, 0, self.stderr)
        directory, original = self.attempt(report), self.manifest.read_bytes()
        evidence = self.snapshot(directory)
        take_path = self.root / self.document["cases"][0]["takes"][0]["path"]
        audio = take_path.read_bytes()
        for change in ("audio", "manifest", "onset", "note", "velocity"):
            with self.subTest(change=change):
                document = copy.deepcopy(self.document)
                if change == "audio":
                    altered = bytearray(audio)
                    altered[-4] ^= 1
                    take_path.write_bytes(altered)
                elif change == "manifest":
                    self.manifest.write_bytes(original + b"\n")
                else:
                    if change == "onset":
                        document["cases"][0]["takes"][0]["onset_ms"] = 51
                    else:
                        document["cases"][0]["note_midi" if change == "note" else "hammer_velocity_m_s"] += 1
                    self.save_manifest(document)
                try:
                    code, _ = self.invoke(extra=["--resume"])
                    self.assertEqual(code, 2, self.stderr)
                    self.assertEqual(len(self.calls()), 4)
                    self.assertEqual(self.snapshot(directory), evidence)
                finally:
                    take_path.write_bytes(audio)
                    self.manifest.write_bytes(original)

    def test_shared_budget_and_interrupt_cannot_pass_unfinished_matched_cases(self):
        clock, original_run = [campaign.time.monotonic()], campaign.bench.run_benchmark

        def exhaust_budget(*args, **kwargs):
            result = original_run(*args, **kwargs)
            clock[0] += 61
            return result

        with patch.object(campaign, "time", SimpleNamespace(monotonic=lambda: clock[0])), \
                patch.object(campaign.bench, "run_benchmark", side_effect=exhaust_budget):
            code, report = self.invoke()
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["reference_verdict"], "fail")
        self.assertEqual([row["status"] for row in report["cases"]], ["complete", "pending"])
        first = self.attempt(report)
        before, costs = self.snapshot(first), report["cases"][0]["summary"]["timing"]
        code, resumed = self.invoke(extra=["--resume"])
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(resumed["reference_verdict"], "pass")
        self.assertEqual(resumed["cases"][0]["summary"]["timing"], costs)
        self.assertEqual(self.snapshot(first), before)
        self.assertEqual(len(self.calls()), 4)
        with patch.object(campaign, "artifacts", side_effect=KeyboardInterrupt):
            code, interrupted = self.invoke("interrupted")
        self.assertEqual(code, 130, self.stderr)
        self.assertEqual(interrupted["reference_verdict"], "fail")
        self.assertEqual(interrupted["comparative_verdict"], "not_evaluated")


if __name__ == "__main__":
    unittest.main()
