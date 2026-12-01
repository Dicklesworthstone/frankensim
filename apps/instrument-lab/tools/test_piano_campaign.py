"""Campaign protocol tests; synthetic recordings/receipts are not piano evidence.

Run from instrument-lab: python -m unittest discover -s tools -p test_piano_campaign.py
"""
import array
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import piano_campaign as campaign
import test_piano_bench as bench_fixture  # Do not import/collect its TestCase.


class PianoCampaignTests(unittest.TestCase):
    def setUp(self):
        # Retain bounded fixtures off the space-constrained repository disk.
        self.root = Path(tempfile.mkdtemp(prefix="piano-campaign-tests-", dir="/tmp"))
        self.binary = bench_fixture.PianoBenchTests.renderer(self)
        original, flags = bench_fixture.PianoBenchTests.corpus(self)
        self.reference_root = Path(flags[3])
        self.manifest = Path(flags[5])
        source = json.loads(self.manifest.read_text())["files"][0]
        self.ids = ["synthetic-G4-pp", "synthetic-C6-ff"]
        self.references, sources = {}, []
        for identity, note, dynamic, gain in zip(self.ids, ("G4", "C6"), ("pp", "ff"), (0.3, 1.0)):
            data = original.read_bytes()
            samples = array.array("f", data[44:])
            if sys.byteorder != "little":
                samples.byteswap()
            samples = array.array("f", (value * gain for value in samples))
            if sys.byteorder != "little":
                samples.byteswap()
            path = self.reference_root / "piano" / f"{identity}.wav"
            path.write_bytes(data[:44] + samples.tobytes())
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            clip = {**source["clips"][0], "id": identity, "note": note,
                    "dynamic": dynamic, "clip_sha256": sha}
            sources.append({**source, "id": f"source-{identity}", "path": path.name,
                            "sha256": sha, "clips": [clip]})
            self.references[identity] = path
        self.manifest.write_text(json.dumps({"schema": "frankensim.instrument-references.v1", "files": sources}))

    def invoke(self, name="out", *, renderer=None, ids=None, extra=()):
        out = self.root / name
        argv = ["--renderer", str(renderer or self.binary), "--out", str(out), "--backend", "off",
                "--duration", "0.5", "--analysis-duration", "0.3", "--threads", "1",
                "--timeout-seconds", "60", "--reference-root", str(self.reference_root),
                "--reference-manifest", str(self.manifest)]
        for identity in self.ids if ids is None else ids:
            argv += ["--reference-id", identity]
        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            try:
                code = campaign.main([*argv, *extra])
            except SystemExit as error:
                code = error.code
        self.stderr = stderr.getvalue()
        report = out / "campaign.json"
        return code, json.loads(report.read_text()) if report.exists() else None

    def calls(self, renderer=None):
        path = (renderer or self.binary).with_suffix(".calls")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def attempt(self, report, index=0, name="out", attempt=-1):
        return self.root / name / report["cases"][index]["attempts"][attempt]["directory"]

    @staticmethod
    def snapshot(directory):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir() if p.is_file()}

    def test_selected_notes_and_dynamics_freeze_distinct_scores_and_summaries(self):
        code, report = self.invoke()
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(report["format"], "piano-matched-campaign-v1")
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["reference_verdict"], "not_evaluated")
        self.assertEqual([case["id"] for case in report["cases"]], self.ids)
        calls = self.calls()
        self.assertEqual(len(calls), 4)
        for index, (note, velocity, dynamic) in enumerate(((67, 0.6, "pp"), (84, 4.5, "ff"))):
            case = report["cases"][index]
            self.assertEqual((case["note_midi"], case["dynamic"], case["status"]), (note, dynamic, "complete"))
            self.assertEqual(case["hammer_velocity_m_s"], velocity)
            score = (self.attempt(report, index) / "performance.csv").read_text()
            self.assertEqual([call["score"] for call in calls[2 * index:2 * index + 2]], [score, score])
            rows = list(csv.DictReader(io.StringIO(score)))
            self.assertEqual(len(rows), 1)
            self.assertEqual((int(rows[0]["sample"]), rows[0]["event"], int(rows[0]["key"])), (2400, "note_on", note))
            self.assertEqual(float(rows[0]["value"]), velocity)
            summary = case["summary"]
            self.assertEqual(set(summary["metrics"]), {"reference", "control", "candidate"})
            key = "centroid_10ms_hz"
            expected = summary["metrics"]["candidate"][key] - summary["metrics"]["control"][key]
            self.assertGreater(summary["candidate_minus_control"][key], 2700)
            self.assertAlmostEqual(summary["candidate_minus_control"][key], expected)
            self.assertGreater(summary["absolute_error_reduction"][key], 2700)
            self.assertEqual(summary["timing"]["candidate"]["completed_runs"], 1)
            self.assertGreater(summary["timing"]["control"]["median_wall_seconds"], 0)
        markdown = (self.root / "out" / "campaign.md").read_text()
        for identity in self.ids:
            self.assertIn(identity, markdown)

    def test_every_selected_reference_is_preflighted_before_any_renderer(self):
        original = self.manifest.read_bytes()
        for defect in ("hash", "interval"):
            with self.subTest(defect=defect):
                manifest = json.loads(original)
                clip = manifest["files"][-1]["clips"][0]
                if defect == "hash":
                    clip["clip_sha256"] = "0" * 64
                else:
                    clip["screen"]["onset_s"] = 0.5  # The requested .3 s does not fit.
                self.manifest.write_text(json.dumps(manifest))
                code, _ = self.invoke(defect)
                self.assertEqual(code, 2, self.stderr)
                self.assertEqual(self.calls(), [])

    def test_one_deadline_leaves_pending_cases_and_resume_reuses_completed_evidence(self):
        clock = [campaign.time.monotonic()]
        original_run = campaign.bench.run_benchmark

        def finish_first_case(*args, **kwargs):
            result = original_run(*args, **kwargs)
            clock[0] += 61  # Exhaust the shared 60 s budget without a test sleep.
            return result

        with patch.object(campaign, "time", SimpleNamespace(monotonic=lambda: clock[0])), \
                patch.object(campaign.bench, "run_benchmark", side_effect=finish_first_case):
            code, report = self.invoke()
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual([case["status"] for case in report["cases"]], ["complete", "pending"])
        self.assertEqual(len(self.calls()), 2)
        first = self.attempt(report)
        original_evidence = self.snapshot(first)
        code, resumed = self.invoke(extra=["--resume"])
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(resumed["status"], "complete")
        self.assertEqual(len(self.calls()), 4)
        self.assertEqual(len(resumed["cases"][0]["attempts"]), 1)
        self.assertEqual(self.snapshot(first), original_evidence)
        code, _ = self.invoke(extra=["--resume", "--timeout-seconds", "30"])
        self.assertEqual(code, 0, self.stderr)  # A new invocation may have a new wall budget.
        self.assertEqual(len(self.calls()), 4)

    def test_checkpoint_time_consumes_the_budget_before_native_launch(self):
        clock = [campaign.time.monotonic()]
        save, spent = campaign.save_campaign, []

        def spend_budget_at_attempt_checkpoint(out, report):
            if not spent and any(case["status"] == "running" for case in report["cases"]):
                clock[0] += 61
                spent.append(True)
            save(out, report)

        with patch.object(campaign, "time", SimpleNamespace(monotonic=lambda: clock[0])), \
                patch.object(campaign, "save_campaign", side_effect=spend_budget_at_attempt_checkpoint):
            code, report = self.invoke(ids=self.ids[:1])
        self.assertEqual(spent, [True])
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual(report["status"], "incomplete")
        self.assertNotEqual(report["cases"][0]["status"], "complete")
        self.assertEqual(self.calls(), [])

    def test_interrupt_during_evidence_hashing_is_retryable_and_running_resume_is_refused(self):
        original_artifacts = campaign.artifacts
        interrupted, concurrent_resume, retained = [], [], {}

        def interrupt_evidence_checkpoint(directory, native):
            if not interrupted:
                interrupted.append(True)
                retained.update(directory=directory, snapshot=self.snapshot(directory))
                # The real on-disk running marker must refuse a second invocation.
                code, _ = self.invoke(ids=self.ids[:1], extra=["--resume"])
                concurrent_resume.append(code)
                raise KeyboardInterrupt
            return original_artifacts(directory, native)

        with patch.object(campaign, "artifacts", side_effect=interrupt_evidence_checkpoint):
            code, report = self.invoke(ids=self.ids[:1])
        self.assertEqual(interrupted, [True])
        self.assertEqual(concurrent_resume, [2])
        self.assertEqual(code, 130, self.stderr)
        self.assertEqual(report["status"], "interrupted")
        case = report["cases"][0]
        self.assertEqual(case["status"], "interrupted")
        self.assertEqual(case["attempts"][0]["status"], "interrupted")
        self.assertEqual(len(self.calls()), 2)
        self.assertEqual(self.snapshot(retained["directory"]), retained["snapshot"])
        code, resumed = self.invoke(ids=self.ids[:1], extra=["--resume"])
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(resumed["status"], "complete")
        self.assertEqual(len(resumed["cases"][0]["attempts"]), 2)
        self.assertNotEqual(self.attempt(resumed), retained["directory"])
        self.assertEqual(len(self.calls()), 4)
        self.assertEqual(self.snapshot(retained["directory"]), retained["snapshot"])

    def test_failed_attempt_is_retained_when_resume_starts_a_fresh_attempt(self):
        binary = bench_fixture.PianoBenchTests.renderer(self, "exit")
        code, report = self.invoke(renderer=binary, ids=self.ids[:1])
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["cases"][0]["status"], "failed")
        first = self.attempt(report)
        evidence = self.snapshot(first)
        self.assertIn("control-01.log", evidence)
        code, resumed = self.invoke(renderer=binary, ids=self.ids[:1], extra=["--resume"])
        self.assertEqual(code, 1, self.stderr)
        self.assertEqual(resumed["status"], "incomplete")
        attempts = resumed["cases"][0]["attempts"]
        self.assertEqual(len(attempts), 2)
        self.assertNotEqual(attempts[0]["directory"], attempts[1]["directory"])
        self.assertEqual(self.snapshot(first), evidence)
        self.assertEqual(len(self.calls(binary)), 2)

    def test_resume_rejects_changed_binary_reference_or_configuration_before_launch(self):
        code, report = self.invoke(ids=self.ids[:1])
        self.assertEqual(code, 0, self.stderr)
        directory = self.attempt(report)
        evidence = self.snapshot(directory)
        reference = self.references[self.ids[0]]
        changed_reference = bytearray(reference.read_bytes())
        changed_reference[-4] ^= 1  # Finite Float32 still parses; the pinned bytes differ.
        changes = [("binary", self.binary, self.binary.read_bytes() + b"\n# changed binary\n", []),
                   ("reference", reference, bytes(changed_reference), []),
                   ("configuration", None, None, ["--duration", "0.6"])]
        for label, path, replacement, extra in changes:
            with self.subTest(change=label):
                original = path.read_bytes() if path else None
                try:
                    if path:
                        path.write_bytes(replacement)
                    code, _ = self.invoke(ids=self.ids[:1], extra=["--resume", *extra])
                    self.assertEqual(code, 2, self.stderr)
                    self.assertEqual(len(self.calls()), 2)
                    self.assertEqual(self.snapshot(directory), evidence)
                finally:
                    if path:
                        path.write_bytes(original)

    def test_resume_rejects_corrupted_completed_report_score_wav_and_log(self):
        code, report = self.invoke(ids=self.ids[:1])
        self.assertEqual(code, 0, self.stderr)
        directory = self.attempt(report)
        for filename in ("report.json", "performance.csv", "control-01.wav", "control-01.log"):
            with self.subTest(artifact=filename):
                path = directory / filename
                original = path.read_bytes()
                changed = bytearray(original)
                if filename.endswith(".wav"):
                    changed[-4] ^= 1
                elif filename == "report.json":
                    edited = json.loads(original)
                    edited["runs"][0]["wall_seconds"] *= 2
                    changed = json.dumps(edited).encode()
                elif filename == "performance.csv":
                    changed = original.replace(b",67,", b",68,")
                else:
                    changed += b"\nchanged retained log\n"
                self.assertNotEqual(bytes(changed), original)
                try:
                    path.write_bytes(changed)
                    corrupted = self.snapshot(directory)
                    code, _ = self.invoke(ids=self.ids[:1], extra=["--resume"])
                    self.assertEqual(code, 2, self.stderr)
                    self.assertEqual(len(self.calls()), 2)
                    self.assertEqual(self.snapshot(directory), corrupted)
                finally:
                    path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
