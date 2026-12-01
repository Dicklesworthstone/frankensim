"""Native study export/reader behavior without a compiled simulation engine."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from frankensim import Diagnostic, FrankenSimClient, InputError, RefusalError, StudyReport


def fan_case_summary():
    # Wire fields come from study_uncertainty/design.rs and design/cases.rs.
    # A promising but incomplete next candidate must not replace the incumbent.
    selected = {
        "fan_speed_ratio": 0.8, "temperature_k": 318.0, "final_temperature_k": 310.0,
        "time_s": 3.0, "state": 30, "run": "governing-child-run",
        "project_hash": "selected-source", "qoi_receipt": "qoi", "conduction_receipt": "solve",
    }
    return {
        "schema": "frankensim.cli.native-fan-case-design-result.v1",
        "driver": "native-cooling-fan-case-design-v1",
        "study_id": "model-identity-not-a-run-pointer", "status": "budget-exhausted",
        "termination": "evaluation-budget", "objective": "minimize-fan-speed-ratio",
        "temperature_observation": "fine-grid-sampled-peak-including-initial",
        "temperature_limit_k": 320.0, "temperature_tolerance_k": 0.01,
        "evaluations_completed": 3, "evaluations_planned": 64,
        "selected": selected, "history": [selected], "failure": None,
        "operating_cases": [
            {"name": "cool", "inputs": [{"coordinate": "air-inlet-temperature",
              "entity": "inlet", "unit": "K", "value": 293.15}]},
            {"name": "warm", "inputs": [{"coordinate": "air-inlet-temperature",
              "entity": "inlet", "unit": "K", "value": 303.15}]},
        ],
        "cases_per_candidate": 2, "candidates_completed": 1,
        "pending_candidate": {"coordinate": 0.7, "cases_completed": 1, "cases_required": 2},
        "selected_operating_case": "warm",
        "selected_project_scope": "evaluated-governing-operating-case",
        "robustness_scope": "authored-finite-cases-only", "authority": "Estimated",
        "no_claim": "Observed feasible incumbent; no global optimum or probability guarantee.",
    }


class TestStudyReport(TestCase):
    def test_offline_case_report_keeps_incumbent_partial_work_and_native_scope(self):
        payload = fan_case_summary()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "case study.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with patch("subprocess.run", side_effect=AssertionError("reader launched the engine")):
                result = StudyReport.from_json_file(path)
        self.assertEqual(result.study_status, "budget-exhausted")
        self.assertEqual(result.selected, payload["selected"])
        self.assertEqual(result.selected["fan_speed_ratio"], 0.8)
        self.assertEqual(result.selected["temperature_k"], 318.0)
        self.assertEqual(result.selected["final_temperature_k"], 310.0)
        self.assertEqual(result.pending_candidate, payload["pending_candidate"])
        self.assertEqual(result.operating_cases, payload["operating_cases"])
        self.assertEqual(result.raw["robustness_scope"], "authored-finite-cases-only")
        self.assertEqual(result.raw, payload)
        self.assertEqual((result.authority, result.no_claim), ("Estimated", payload["no_claim"]))
        self.assertIsNone(result.run_id)
        self.assertIsNone(result.selected_project_path)
        self.assertEqual(result.export, {})

    def test_report_study_exports_selected_project_through_cli_without_replaying(self):
        client = FrankenSimClient()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "study result.json"
            path.write_text(json.dumps(fan_case_summary()), encoding="utf-8")
            envelope = {
                "command": "report", "status": "ok", "run": "study-receipt-hash",
                "study_status": "budget-exhausted", "authority": "projection-of-retained-estimates",
                "verification": "sealed-evidence", "report_json": str(path),
                "report_html": "study.html", "selected_project": "selected design.fsim",
            }
            process = subprocess.CompletedProcess([], 0, json.dumps(envelope), "")
            with patch("frankensim.client.subprocess.run", return_value=process) as execute:
                result = client.report_study("study-receipt-hash", Path("study ledger.db"), timeout_s=3.0)
        self.assertEqual(execute.call_args.args[0], [client.binary_path, "--json", "report",
                         "study-receipt-hash", "study ledger.db"])
        self.assertEqual(execute.call_args.kwargs["timeout"], 3.0)
        execute.assert_called_once()
        self.assertEqual(result.run_id, "study-receipt-hash")
        self.assertNotEqual(result.run_id, result.study_id)
        self.assertEqual((result.json_path, result.html_path, result.selected_project_path),
                         (str(path), "study.html", "selected design.fsim"))
        self.assertEqual((result.exit_code, result.study_status), (0, "budget-exhausted"))
        self.assertEqual(result.authority, "Estimated")
        self.assertEqual(result.export, envelope)

    def test_elasticity_export_keeps_design_iterations_and_unavailable_field_reason(self):
        payload = {
            "driver": "affine-load-space-sdf3-elasticity-study-v1",
            "study_id": "structural-model", "status": "budget-exhausted",
            "optimization_status": "iteration-limit", "selected_design": "none-feasible",
            "selected_feasible": False, "selected": None, "last_accepted": None,
            "stop": {"reason": "work-budget"}, "authority": "Estimated",
            "no_claim": "No global optimum or physical validation.",
        }
        client = FrankenSimClient()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "structure.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            envelope = {
                "run": "study-structural", "status": "ok", "study_status": "budget-exhausted",
                "report_json": str(path), "design": "structure.design.json",
                "iterations": "structure.stages.json", "field_vtu": None,
                "field_vtu_status": "no-solved-baseline", "field_vtu_source_design": "design-hash",
                "field_vtu_scope": "Projection of retained native displacement fields.",
            }
            with patch.object(client, "_execute", return_value=(0, envelope, [], "", "")):
                result = client.report_study("study-structural", "ledger.db")
        self.assertIsNone(result.selected)
        self.assertIsNone(result.field_vtu_path)
        self.assertIsNone(result.selected_project_path)
        self.assertEqual((result.design_path, result.iterations_path),
                         ("structure.design.json", "structure.stages.json"))
        self.assertFalse(result.raw["selected_feasible"])
        self.assertEqual(result.raw["stop"], payload["stop"])
        self.assertEqual(result.export, envelope)

    def test_uncertainty_and_legacy_thermal_reports_keep_native_numbers_and_nulls(self):
        uncertainty = {
            "schema": "frankensim.cli.native-uncertainty-result.v1",
            "driver": "native-cooling-uncertainty-v1", "study_id": "uncertain-model",
            "status": "completed", "termination": "sample-budget", "seed": str(2**64 - 1),
            "unit": "K", "statistics": {"mean_k": 310.0, "std_dev_k": None,
                                         "sampling_standard_error_k": None},
            "authority": "Estimated", "no_claim": "No confidence bound from one sample.",
        }
        thermal = {
            "study_id": "thermal-model", "status": "completed", "iterations_completed": 2,
            "target_iterations": 2, "final_compliance": 0.0, "final_area": 0.8,
            "trace_hash": "thermal-trace", "authority": "Estimated",
            "no_claim": "Normalized thermal radius study.",
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "study.json"
            for payload in (uncertainty, thermal):
                with self.subTest(study=payload["study_id"]):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    result = StudyReport.from_json_file(path)
                    self.assertEqual(result.raw, payload)
                    self.assertIsNone(result.selected)
                    self.assertEqual(result.study_status, "completed")
                    self.assertIsNone(result.run_id)

    def test_native_export_failure_keeps_diagnostics_and_never_reads_stale_summary(self):
        client = FrankenSimClient()
        envelope = {"status": "refused", "report_json": "stale.json"}
        diagnostics = [Diagnostic.from_dict({"command": "report", "code": "study-missing",
                                           "message": "retained study is missing"})]
        with patch.object(client, "_execute", return_value=(4, envelope, diagnostics, "", "")), \
                patch.object(StudyReport, "from_json_file") as read:
            with self.assertRaisesRegex(RefusalError, "retained study is missing"):
                client.report_study("study-missing", "ledger.db")
            result = client.report_study("study-missing", "ledger.db", strict=False)
        read.assert_not_called()
        self.assertEqual(result.exit_code, 4)
        self.assertEqual(result.diagnostics, diagnostics)
        self.assertEqual(result.export, envelope)
        self.assertEqual(result.raw, {})
        self.assertIsNone(result.selected)
        self.assertIsNone(result.json_path)
        self.assertIsNone(result.study_status)

    def test_successful_export_requires_matching_pointer_status_and_readable_summary(self):
        client = FrankenSimClient()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "study.json"
            path.write_text(json.dumps(fan_case_summary()), encoding="utf-8")
            correct = {"run": "study-requested", "study_status": "budget-exhausted", "report_json": str(path)}
            for envelope in (
                {**correct, "run": "study-other"},
                {**correct, "study_status": "completed"},
                {**correct, "report_json": ""},
                {**correct, "report_json": str(Path(directory) / "absent.json")},
            ):
                with self.subTest(envelope=envelope), \
                        patch.object(client, "_execute", return_value=(0, envelope, [], "", "")):
                    with self.assertRaises(InputError):
                        client.report_study("study-requested", "ledger.db", strict=False)

    def test_invalid_summary_and_nonfinite_evidence_refuse(self):
        payload = fan_case_summary()
        invalid = [[], {**payload, "schema": "unrelated.v1"}, {**payload, "study_id": None},
                   {**payload, "selected": 0.8}, {**payload, "operating_cases": None}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "study.json"
            for value in invalid:
                with self.subTest(value=value):
                    path.write_text(json.dumps(value), encoding="utf-8")
                    with self.assertRaises(InputError):
                        StudyReport.from_json_file(path)
            for number in ("NaN", "Infinity", "1e400"):
                with self.subTest(number=number):
                    text = json.dumps({**payload, "temperature_limit_k": "invalid-number"})
                    path.write_text(text.replace('"invalid-number"', number), encoding="utf-8")
                    with self.assertRaises(InputError):
                        StudyReport.from_json_file(path)
