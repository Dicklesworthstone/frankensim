"""Assembly run and retained-evidence contract of the Python client."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from frankensim import BudgetExceededError, FrankenSimClient, InputError


class TestAssemblyClient(TestCase):
    def setUp(self):
        self.client = FrankenSimClient()
        self.ledger = Path("assembly runs.db")

    def test_run_preserves_analysis_and_assembly_artifact_identities(self):
        record = {
            "kind": "assembly", "status": "completed", "run": "abc",
            "analysis": "stationary", "stages_completed": 6, "plan_hash": "plan",
            "report_content_hash": "report", "package_root": "package", "checker": "pass",
        }
        with patch.object(self.client, "_execute", return_value=(0, record, [], "", "")) as run:
            result = self.client.run("slab.fsim", self.ledger, ["a.pack"], ["b.pack"],
                                     analysis="stationary", timeout_s=2.0)
        run.assert_called_once_with(
            ["run", "slab.fsim", str(self.ledger), "--materials", "a.pack",
             "--interfaces", "b.pack", "--analysis", "stationary"], timeout_s=2.0
        )
        self.assertEqual(result.kind, "assembly")
        self.assertEqual(result.stages_completed, 6)
        self.assertEqual((result.plan_hash, result.report_content_hash, result.package_root),
                         ("plan", "report", "package"))
        self.assertEqual(result.checker, "pass")
        self.assertEqual(result.report_file, "")

    def test_native_budget_stop_carries_resume_id_in_strict_mode(self):
        partial = {"kind": "assembly", "status": "budget_exceeded", "run": "xyz",
                   "stages_completed": 3}
        complete = {"kind": "assembly", "status": "completed", "run": "xyz",
                    "stages_completed": 6}
        with patch.object(self.client, "_execute", side_effect=[
            (6, partial, [], "", ""), (0, complete, [], "", ""),
        ]) as run:
            with self.assertRaises(BudgetExceededError) as stop:
                self.client.run("network.fsim", self.ledger)
            saved = stop.exception.run_outcome
            self.assertEqual(saved.stages_completed, 3)
            self.assertIsNone(saved.package_root)
            result = self.client.resume_assembly(saved.run_id, self.ledger)
        run.assert_called_with(["run", "--resume", "xyz", str(self.ledger)], timeout_s=None)
        self.assertEqual(result.run_id, saved.run_id)
        self.assertEqual(result.status, "completed")

    def test_explain_preserves_scientific_payload_and_absent_stages(self):
        budget = {"terms": [{"kind": "model-form", "state": "NO-DATA", "value": None}]}
        probes = {"probes": [{"name": "hot", "unit": "K", "values": [297.15]}]}
        record = {"status": "ok", "run": "xyz", "stages_completed": 1,
                  "probe_series": probes, "qoi_budget": budget,
                  "stages": [{"stage": "lower", "op_id": 12, "receipt": "hash"}]}
        with patch.object(self.client, "_execute", return_value=(0, record, [], "", "")) as run:
            result = self.client.explain_assembly("xyz", self.ledger)
        run.assert_called_once_with(["explain", "xyz", str(self.ledger)], timeout_s=None)
        self.assertEqual(result.probe_series, probes)
        self.assertEqual(result.qoi_budget, budget)
        self.assertIsNone(result.window_ledger)
        self.assertEqual((result.stages[0].op_id, result.stages[0].receipt), (12, "hash"))

    def test_explain_refusal_keeps_missing_artifacts_absent(self):
        with patch.object(self.client, "_execute", return_value=(3, {"status": "refused"}, [], "", "missing ledger")):
            with self.assertRaises(InputError):
                self.client.explain_assembly("bad", self.ledger)
            result = self.client.explain_assembly("bad", self.ledger, strict=False)
        self.assertEqual(result.exit_code, 3)
        self.assertIsNone(result.run_id)
        self.assertIsNone(result.probe_series)
        self.assertEqual(result.stages, [])
