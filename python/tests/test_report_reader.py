"""Retained engineering-report reading, without a compiled simulation engine."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from frankensim import (
    EngineeringReport, EvidenceColorKind, FrankenSimClient, InputError, RefusalError,
)


def engineering_twin():
    # Wire names match fs-report::EngineeringReport::render_json, including
    # label-only colors and null magnitudes for unavailable evidence.
    return {
        "schema": "frankensim.report.engineering.v1",
        "run_id": "retained-run",
        "project_name": "cooled plate",
        "provenance": {"rng_seed": 2**64 - 1, "units_system": "SI"},
        "qois": [{
            "name": "temperature-max", "value": 301.995778, "unit": "K",
            "color": "Verified", "discretization_error": 1.1198816231389978e-7,
            "parameter_uncertainty": None, "surrogate_error": 0.0,
            "total_budget": None, "source_root": "retained-qoi-root",
        }, {
            "name": "pressure", "value": None, "unit": "Pa",
            "color": "Estimated", "discretization_error": None,
            "parameter_uncertainty": None, "surrogate_error": None,
            "total_budget": None, "source_root": "retained-pressure-root",
        }],
        "requirements": [{
            "id": "thermal-limit", "qoi": "temperature-max", "outcome": "indeterminate",
            "nominal_margin": 18.004222, "required_margin": 2.0, "unit": "K",
            "unmeasured_terms": ["material"], "decision_headroom": 16.004221888011837,
        }],
        "budget_terms": [{
            "qoi": "temperature-max", "kind": "material", "state": "no-data",
            "value": None, "reason": "uncertainty not measured", "owner": "material-card",
        }],
        "no_claims": [{"component": "airflow", "status": "gap", "statement": "No turbulence model"}],
        "convergence": {"observed_order": None, "rungs": []},
        "lineage": [{"label": "thermal solve", "hash": "retained-solve-root"}],
        "replay_command": "frankensim run plate.fsim ledger.db",
    }


class TestEngineeringReportReader(TestCase):
    def test_offline_read_exposes_values_and_preserves_unknown_evidence(self):
        payload = engineering_twin()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "plate report.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with patch("subprocess.run", side_effect=AssertionError("offline reader launched engine")):
                report = EngineeringReport.from_json_file(path)

        hot, pressure = report.qois
        self.assertEqual((hot.name, hot.nominal_value, hot.unit), ("temperature-max", 301.995778, "K"))
        self.assertEqual(hot.color.kind, EvidenceColorKind.VERIFIED)
        self.assertIsNone(hot.color.bounds, "a label does not carry an interval")
        self.assertEqual(hot.discretization_error, 1.1198816231389978e-7)
        self.assertEqual(hot.surrogate_error, 0.0)
        self.assertIsNone(hot.parameter_uncertainty)
        self.assertIsNone(hot.total_uncertainty_budget)
        self.assertEqual(pressure.color.kind, EvidenceColorKind.ESTIMATED)
        self.assertIsNone(pressure.nominal_value)
        self.assertIsNone(pressure.color.estimator)
        self.assertIsNone(pressure.color.dispersion)
        self.assertEqual(report.provenance["rng_seed"], 2**64 - 1)
        self.assertEqual(report.requirements, payload["requirements"])
        self.assertEqual(report.budget_terms, payload["budget_terms"])
        self.assertEqual(report.no_claims, payload["no_claims"])
        self.assertEqual(report.raw, payload)
        self.assertIs(report.twin, report.raw)
        self.assertEqual((report.content_hash, report.html_path, report.verdict), ("", "", ""))

    def test_report_export_populates_reader_and_native_metadata(self):
        client = FrankenSimClient()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "plate report.json"
            path.write_text(json.dumps(engineering_twin()), encoding="utf-8")
            record = {
                "report_json": str(path), "report_html": "plate.html", "field_vtu": "plate.vtu",
                "content_hash": "native-report-hash", "verdict": "indeterminate",
            }
            with patch.object(client, "_execute", return_value=(0, record, [], "", "")) as export:
                report = client.report("retained-run", "study ledger.db", timeout_s=3.0)
        export.assert_called_once_with(["report", "retained-run", "study ledger.db"], timeout_s=3.0)
        self.assertEqual(len(report.qois), 2)
        self.assertEqual(report.project_name, "cooled plate")
        self.assertEqual((report.content_hash, report.html_path, report.field_vtu_path),
                         ("native-report-hash", "plate.html", "plate.vtu"))
        self.assertEqual(report.verdict, "indeterminate")
        self.assertEqual(report.requirements[0]["unmeasured_terms"], ["material"])
        self.assertIs(report.twin, report.raw)

    def test_existing_report_call_preserves_system_and_study_twins(self):
        client = FrankenSimClient()
        system = {
            "schema": "frankensim.cli.system-report.v1", "driver": "fs-system",
            "scene_hash": "scene", "totals": {"energy_residual_j": 1e-15},
            "elements": [{"name": "mass", "state": {"position_m": 0.1}}],
            "authority": "Estimated", "no_claim": "Discrete scene only.",
        }
        study = {
            "study_id": "model", "status": "budget-exhausted", "iterations_completed": 1,
            "target_iterations": 2, "final_compliance": 0.01, "final_area": 0.8,
            "trace_hash": "trace", "authority": "Estimated", "no_claim": "No optimum claimed.",
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "retained.json"
            for run_id, payload in (("system-receipt", system), ("study-receipt", study)):
                with self.subTest(run_id=run_id):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    envelope = {"run": run_id, "report_json": str(path), "report_html": "report.html",
                                "study_status": payload.get("status")}
                    with patch.object(client, "_execute", return_value=(0, envelope, [], "", "")):
                        report = client.report(run_id, "ledger.db")
                    self.assertEqual(report.twin, payload)
                    self.assertIs(report.twin, report.raw)
                    self.assertEqual(report.qois, [])
                    self.assertEqual(report.run_id, run_id)
                    self.assertEqual(report.html_path, "report.html")
                    with patch.object(client, "_execute", return_value=(0, envelope, [], "", "")):
                        with self.assertRaises(InputError):
                            client.report("other-receipt", "ledger.db")

    def test_invalid_twins_refuse_instead_of_returning_empty_or_invented_qois(self):
        bad_schema = engineering_twin()
        bad_schema["schema"] = "unrelated.v1"
        missing_value = engineering_twin()
        del missing_value["qois"][0]["value"]
        unknown_color = engineering_twin()
        unknown_color["qois"][0]["color"] = "Certified"
        invalid_number = engineering_twin()
        invalid_number["qois"][0]["value"] = True
        nonfinite = engineering_twin()
        nonfinite["qois"][0]["value"] = float("nan")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            for payload in [bad_schema, missing_value, unknown_color, invalid_number, nonfinite]:
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(InputError):
                        EngineeringReport.from_json_file(path)
            path.write_text("{broken JSON", encoding="utf-8")
            with self.assertRaises(InputError):
                EngineeringReport.from_json_file(path)
            overflow = engineering_twin()
            overflow["requirements"][0]["decision_headroom"] = "overflow"
            path.write_text(json.dumps(overflow).replace('"overflow"', "1e400"), encoding="utf-8")
            with self.assertRaises(InputError):
                EngineeringReport.from_json_file(path)
            with self.assertRaises(InputError):
                EngineeringReport.from_json_file(Path(directory) / "absent.json")

    def test_successful_export_requires_twin_for_the_requested_run(self):
        client = FrankenSimClient()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(engineering_twin()), encoding="utf-8")
            with patch.object(client, "_execute", return_value=(0, {"report_json": str(path)}, [], "", "")):
                with self.assertRaisesRegex(InputError, "does not match requested run"):
                    client.report("different-run", strict=False)
            with patch.object(client, "_execute", return_value=(0, {}, [], "", "")):
                with self.assertRaisesRegex(InputError, "did not name its JSON twin"):
                    client.report("retained-run")

    def test_failed_native_export_preserves_error_and_does_not_read_stale_artifact(self):
        client = FrankenSimClient()
        record = {"report_json": "stale.json", "status": "refused"}
        with patch.object(client, "_execute", return_value=(4, record, [], "", "run incomplete")), \
                patch.object(EngineeringReport, "from_json_file") as read:
            with self.assertRaisesRegex(RefusalError, "run incomplete"):
                client.report("retained-run")
            result = client.report("retained-run", strict=False)
        read.assert_not_called()
        self.assertEqual(result.exit_code, 4)
        self.assertEqual(result.qois, [])
        self.assertEqual(result.raw, {})
