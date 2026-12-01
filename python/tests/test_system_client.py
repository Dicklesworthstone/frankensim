"""Existing system-scene SDK API, using the native subprocess wire format.

These fixtures exercise Python command construction and result projection;
they do not execute a simulation or verify a checkpoint's contents.
"""

import json
from pathlib import Path
import subprocess
from unittest import TestCase
from unittest.mock import patch

import frankensim
from frankensim import FrankenSimClient, InputError, RefusalError, SystemOutcome, UsageError


def scene_result(checkpoint=None):
    record = {
        "schema": "frankensim.system.result.v0", "scene": "scene with spaces.json",
        "time_s": 0.25, "steps": 25, "iterations": 25, "shortenings": 0,
        "ledger_steps": 25, "plan": {"blocks": 1, "loops": 0},
        "elements": [], "boundaries": [], "connections": [], "sinks": [],
        "totals": {"stored_change_j": 0.0, "boundary_energy_in_j": 0.0,
                   "sink_heat_j": 0.0, "numerical_loss_j": 0.0, "energy_residual_j": 0.0,
                   "connection_defect_j": 0.0, "entropy_generated_j_per_k": 0.0,
                   "mass_residual_kg": None, "carried_residual_kg": []},
        "samples": [], "no_claim": "Only the declared scene laws are modeled.",
    }
    if checkpoint is not None:
        record["checkpoint"] = checkpoint
    return subprocess.CompletedProcess([], 0, json.dumps(record), ""), record


class TestSystemClient(TestCase):
    def setUp(self):
        self.client = FrankenSimClient()
        self.scene = Path("scene with spaces.json")

    def test_system_outcome_remains_public_and_preserves_native_report(self):
        self.assertIn("SystemOutcome", frankensim.__all__)
        process, record = scene_result()
        with patch("frankensim.client.subprocess.run", return_value=process) as run:
            result = self.client.run_system(self.scene)
        self.assertIsInstance(result, SystemOutcome)
        self.assertEqual(result.report, record)
        self.assertIsNone(result.resume_root)
        self.assertEqual(run.call_args.args[0], [
            self.client.binary_path, "--json", "system", str(self.scene),
        ])

    def test_checkpoint_forwards_absolute_horizon_including_zero_and_whole_steps(self):
        checkpoint = {"path": "saved prefix.bin", "resume_root": "a" * 64}
        process, record = scene_result(checkpoint)
        with patch("frankensim.client.subprocess.run", return_value=process) as run:
            result = self.client.run_system(
                self.scene, until_s=0.0, whole_steps=True,
                checkpoint=Path(checkpoint["path"]), timeout_s=3.0,
            )
        self.assertEqual(run.call_args.args[0], [
            self.client.binary_path, "--json", "system", str(self.scene),
            "--until", "0.0", "--whole-steps", "--checkpoint", "saved prefix.bin",
        ])
        self.assertEqual(run.call_args.kwargs["timeout"], 3.0)
        self.assertEqual(result.report, record)
        self.assertEqual(result.resume_root, "a" * 64)

    def test_resume_forwards_checkpoint_and_independently_supplied_root(self):
        process, _ = scene_result()
        with patch("frankensim.client.subprocess.run", return_value=process) as run:
            result = self.client.run_system(
                self.scene, resume=Path("saved prefix.bin"), resume_root="a" * 64,
                until_s=0.5, checkpoint=Path("next prefix.bin"),
            )
        self.assertEqual(run.call_args.args[0], [
            self.client.binary_path, "--json", "system", str(self.scene),
            "--until", "0.5", "--checkpoint", "next prefix.bin",
            "--resume", "saved prefix.bin", "--resume-root", "a" * 64,
        ])
        self.assertIsNone(result.resume_root, "requesting a checkpoint is not a save receipt")

    def test_native_system_diagnostics_keep_typed_failures_and_nullable_report(self):
        for exit_code, error_type, code in [
            (2, UsageError, "system-usage"), (3, InputError, "system-input"),
            (4, RefusalError, "system-step"),
        ]:
            with self.subTest(exit_code=exit_code):
                diagnostic = {
                    "schema": "frankensim.system.diagnostic.v0",
                    "code": code,
                    "message": "native scene execution refused",
                }
                process = subprocess.CompletedProcess([], exit_code, "", json.dumps(diagnostic))
                with patch("frankensim.client.subprocess.run", return_value=process):
                    with self.assertRaises(error_type) as stopped:
                        self.client.run_system(self.scene)
                    result = self.client.run_system(self.scene, strict=False)
                self.assertIsNone(result.report)
                self.assertIsNone(result.resume_root)
                self.assertEqual(result.exit_code, exit_code)
                self.assertEqual(result.diagnostics, stopped.exception.diagnostics)
                self.assertEqual(len(result.diagnostics), 1)
                parsed = result.diagnostics[0]
                self.assertEqual((parsed.schema, parsed.command, parsed.code, parsed.message),
                                 (diagnostic["schema"], "system", diagnostic["code"], diagnostic["message"]))

    def test_success_without_native_system_schema_still_refuses_in_non_strict_mode(self):
        process = subprocess.CompletedProcess([], 0, '{"schema":"frankensim.cli.result.v1"}', "")
        with patch("frankensim.client.subprocess.run", return_value=process):
            with self.assertRaises(InputError):
                self.client.run_system(self.scene, strict=False)
