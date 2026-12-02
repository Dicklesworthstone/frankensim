"""Assembly run and retained-evidence contract of the Python client."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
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

    def test_csv_keeps_each_transient_probe_cadence_and_event_times(self):
        series = {
            "schema": "frankensim.cli.assembly-probe-series.v1", "analysis": "transient",
            "probes": [
                {"name": "fast", "kind": "field-quantity", "unit": "m/s", "count": 3,
                 "values": [-0.0, 1e-12, -2.5]},
                {"name": "slow, Δ", "kind": "thermocouple", "unit": "K", "count": 1,
                 "values": [300.125]},
                {"name": "hit", "kind": "timing", "unit": "s", "count": 1, "values": [0.375]},
                {"name": "no crossing", "kind": "timing", "unit": "s", "count": 0, "values": []},
            ],
        }
        rows = self.export_rows(series)
        self.assertEqual([r["sample_index"] for r in rows], ["0", "1", "2", "0", "0"])
        self.assertEqual([r["time_s"] for r in rows], ["", "", "", "", "0.375"])
        self.assertEqual([r["value"] for r in rows], ["-0.0", "1e-12", "-2.5", "300.125", "0.375"])
        self.assertEqual((rows[3]["probe"], rows[3]["unit"]), ("slow, Δ", "K"))
        self.assertTrue(all(r["frequency_hz"] == "" for r in rows))

    def test_csv_modal_frequencies_and_non_time_analyses(self):
        series = {
            "schema": "frankensim.cli.assembly-probe-series.v1", "analysis": "modal",
            "probes": [
                {"name": "modal.damping_ratio", "kind": "modal-spectrum", "unit": "1",
                 "count": 2, "values": [0.1, 0.2]},
                {"name": "modal.frequency_hz", "kind": "modal-spectrum", "unit": "Hz",
                 "count": 2, "values": [10.0, 23.5]},
            ],
        }
        rows = self.export_rows(series)
        self.assertEqual([r["frequency_hz"] for r in rows], ["10.0", "23.5"] * 2)
        self.assertTrue(all(r["time_s"] == "" for r in rows))
        for analysis, kind, unit in [("harmonic", "harmonic-response", "m/N"),
                                     ("stationary", "stationary-equilibrium", "K")]:
            series.update(analysis=analysis, probes=[
                {"name": "result", "kind": kind, "unit": unit, "count": 1, "values": [1.25]}
            ])
            row, = self.export_rows(series)
            self.assertEqual((row["analysis"], row["unit"]), (analysis, unit))
            self.assertEqual((row["time_s"], row["frequency_hz"]), ("", ""))

    def export_rows(self, series):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "probe series.csv"
            result = self.explanation(series)
            count = result.write_probe_csv(path)
            with path.open(encoding="utf-8", newline="") as saved:
                rows = list(csv.DictReader(saved))
            self.assertEqual(count, len(rows))
            return rows

    def explanation(self, series):
        record = {"run": "abc", "probe_series": series}
        with patch.object(self.client, "_execute", return_value=(0, record, [], "", "")):
            return self.client.explain_assembly("abc", self.ledger)

    def test_csv_absent_or_malformed_series_preserves_previous_export(self):
        malformed = {"schema": "frankensim.cli.assembly-probe-series.v1", "analysis": "transient",
                     "probes": [{"name": "hot", "kind": "thermocouple", "unit": "K",
                                 "count": 2, "values": [300.0]}]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "probes.csv"
            path.write_text("existing export")
            for series in [None, malformed]:
                with self.assertRaises(ValueError):
                    self.explanation(series).write_probe_csv(path)
                self.assertEqual(path.read_text(), "existing export")
        malformed["probes"] = []
        self.assertEqual(self.export_rows(malformed), [])
