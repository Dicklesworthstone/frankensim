"""
Unit and integration tests for the FrankenSim Python SDK.
"""

import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from subprocess import CompletedProcess
from unittest.mock import patch

from frankensim import (
    FrankenSimClient,
    EvidenceColor,
    EvidenceColorKind,
    ExitCode,
    UsageError,
    InputError,
    RefusalError,
    UnavailableError,
    BudgetExceededError,
)
from frankensim.models import PackageAuditResult, ValidationResult


class TestFrankenSimModels(unittest.TestCase):
    def test_evidence_color_parsing(self):
        v = EvidenceColor.from_dict({"verified": {"lo": 300.0, "hi": 350.0}})
        self.assertEqual(v.kind, EvidenceColorKind.VERIFIED)
        self.assertEqual(v.bounds, (300.0, 350.0))

        val = EvidenceColor.from_dict({"validated": {"regime": "turbulent"}})
        self.assertEqual(val.kind, EvidenceColorKind.VALIDATED)
        self.assertEqual(val.regime, "turbulent")

        est = EvidenceColor.from_dict({"estimated": {"estimator": "gci", "dispersion": 0.05}})
        self.assertEqual(est.kind, EvidenceColorKind.ESTIMATED)
        self.assertEqual(est.dispersion, 0.05)

        w = EvidenceColor.from_dict({"waived": {}})
        self.assertEqual(w.kind, EvidenceColorKind.WAIVED)

        self.assertEqual(EvidenceColor.from_dict({"kind": "verified", "lo": -2, "hi": 3}).bounds, (-2.0, 3.0))
        self.assertEqual(EvidenceColor.from_dict({"kind": "validated", "regime": "laminar"}).regime, "laminar")
        self.assertEqual(EvidenceColor.from_dict({"verified": {"lo": 0, "hi": 0}}).bounds, (0.0, 0.0))
        self.assertEqual(EvidenceColor.from_dict({"kind": "estimated", "estimator": "gci", "dispersion": 0}).dispersion, 0.0)
        self.assertEqual(EvidenceColor.from_dict({"kind": "waived"}).kind, EvidenceColorKind.WAIVED)

    def test_malformed_evidence_is_never_defaulted_or_promoted(self):
        cases = [
            None, [], "verified", {}, {"kind": "verified"}, {"verified": {"lo": 1}},
            {"kind": "estimated", "verified": {"lo": 1, "hi": 2}},
            {"verified": {"lo": 1, "hi": 2}, "waived": {}},
            {"verified": {"lo": 2, "hi": 1}},
            {"verified": {"lo": float("nan"), "hi": 1}},
            {"verified": {"lo": 0, "hi": float("inf")}},
            {"verified": {"lo": False, "hi": 1}},
            {"verified": {"lo": 0, "hi": 10**1000}},
            {"verified": None}, {"validated": {}},
            {"estimated": {"estimator": "gci", "dispersion": -1}},
            {"estimated": {"estimator": "gci"}}, {"kind": "unknown"},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(ValueError):
                EvidenceColor.from_dict(record)

    def test_success_helpers_respect_failed_process_exits(self):
        validation = ValidationResult("ok", "validate", "p", None, None, 0)
        package = PackageAuditResult("ok", "package", "p", "root", 1, "pass")
        self.assertTrue(validation.is_valid)
        self.assertTrue(package.is_verified)
        for code in [ExitCode.INPUT, ExitCode.REFUSED, ExitCode.BUDGET, ExitCode.CANCELLED, -9]:
            self.assertFalse(replace(validation, exit_code=code).is_valid)
            self.assertFalse(replace(package, exit_code=code).is_verified)

    def test_evidence_integer_conversion_preserves_bounds(self):
        exact = EvidenceColor.from_dict({"verified": {"lo": 2**53, "hi": 2**53 + 2}})
        self.assertEqual(exact.bounds, (float(2**53), float(2**53 + 2)))
        for lo, hi in [(2**53, 2**53 + 1), (2**53 + 1, 2**53)]:
            with self.subTest(lo=lo, hi=hi), self.assertRaisesRegex(ValueError, "precision"):
                EvidenceColor.from_dict({"verified": {"lo": lo, "hi": hi}})


class TestReportClient(unittest.TestCase):
    def test_report_reads_typed_quantities_and_full_twin(self):
        client = FrankenSimClient()
        row = {"name": "temperature-max", "unit": "K", "value": 313.5, "color": "Verified",
               "discretization_error": 0.125, "parameter_uncertainty": None,
               "surrogate_error": 0.0, "total_budget": None, "source_root": "source"}
        twin = {
            "schema": "frankensim.report.engineering.v1",
            "run_id": "run",
            "project_name": "cooling",
            "provenance": {"rng_seed": 1, "units_system": "SI"},
            "qois": [row],
            "requirements": [{"outcome": "indeterminate"}],
            "budget_terms": [],
            "no_claims": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "engineering report.json"
            path.write_text(json.dumps(twin), encoding="utf-8")
            with patch.object(client, "_execute", return_value=(0, {"report_json": str(path)}, [], "", "")):
                result = client.report("run")
        self.assertEqual(result.twin, twin)
        qoi, = result.qois
        self.assertEqual((qoi.nominal_value, qoi.unit), (313.5, "K"))
        self.assertEqual(qoi.color.kind, EvidenceColorKind.VERIFIED)
        self.assertIsNone(qoi.color.bounds)
        self.assertIsNone(qoi.parameter_uncertainty)
        self.assertEqual(qoi.surrogate_error, 0.0)
        self.assertIsNone(qoi.total_uncertainty_budget)
        self.assertEqual(qoi.source_root, "source")


class TestSystemClient(unittest.TestCase):
    def test_pause_and_resume_forward_native_scene_controls_and_state(self):
        client = FrankenSimClient()
        root = "a" * 64
        saved = {"schema": "frankensim.system.result.v0", "time_s": 0, "steps": 0,
                 "checkpoint": {"path": "saved scene.fssnap", "resume_root": root}}
        completed = {"schema": saved["schema"], "time_s": 1, "steps": 100,
                     "totals": {"mass_residual_kg": None, "energy_residual_j": 0.0},
                     "samples": [{"time_s": 1.0, "values": {"mass.speed": 2.0}}]}
        with patch.object(client, "_execute", side_effect=[
            (0, saved, [], "", ""), (0, completed, [], "", ""),
        ]) as execute:
            prefix = client.run_system("device.json", until_s=0, whole_steps=True,
                                       checkpoint="saved scene.fssnap")
            execute.assert_called_with(["system", "device.json", "--until", "0", "--whole-steps",
                                        "--checkpoint", "saved scene.fssnap"], timeout_s=None)
            result = client.run_system("device.json", resume="saved scene.fssnap",
                                       resume_root=prefix.resume_root, timeout_s=2)
            execute.assert_called_with(["system", "device.json", "--resume", "saved scene.fssnap",
                                        "--resume-root", root], timeout_s=2)
        self.assertEqual(result.report, completed)
        self.assertIsNone(result.resume_root)

    def test_native_refusal_and_missing_result(self):
        client = FrankenSimClient()
        diagnostic = {"schema": "frankensim.system.diagnostic.v0", "code": "example",
                      "message": "checkpoint does not match the scene"}
        response = CompletedProcess([], 4, "", json.dumps(diagnostic))
        with patch("subprocess.run", return_value=response):
            result = client.run_system("scene.json", strict=False)
            self.assertIsNone(result.report)
            self.assertIsNone(result.resume_root)
            self.assertEqual(result.diagnostics[0].code, "example")
            with self.assertRaisesRegex(RefusalError, "does not match"):
                client.run_system("scene.json")
        with patch("subprocess.run", return_value=CompletedProcess([], 0, "{}", "")):
            with self.assertRaises(InputError):
                client.run_system("scene.json")


class TestComparisonClient(unittest.TestCase):
    def test_partial_and_unit_converted_qois(self):
        client = FrankenSimClient()
        rows = [
            {"name": "old", "nominal_left": 0.0, "unit_left": "W", "color_left": "Estimated",
             "nominal_right": None, "unit_right": None, "color_right": None, "delta": None,
             "rel_delta": None, "classification": "removed"},
            {"name": "temperature", "nominal_left": 20.0, "unit_left": "degC",
             "nominal_right": 295.15, "unit_right": "K", "delta": 2.0, "delta_unit": "K",
             "rel_delta": None, "identity_same": False},
        ]
        record = {"status": "ok", "qoi_diffs": rows, "requirements": [{"verdict_changed": True}]}
        with patch.object(client, "_execute", return_value=(0, record, [], "", "")):
            result = client.compare("before", "after")
        removed, temperature = result.qoi_diffs
        self.assertEqual(removed.nominal_left, 0.0)
        self.assertIsNone(removed.nominal_right)
        self.assertIsNone(removed.delta)
        self.assertEqual((temperature.delta, temperature.delta_unit), (2.0, "K"))
        self.assertIsNone(temperature.rel_delta)
        self.assertFalse(temperature.identity_same)
        self.assertEqual(result.receipt["requirements"], record["requirements"])

    def test_system_comparison_preserves_scene_and_state_differences(self):
        client = FrankenSimClient()
        record = {
            "status": "ok",
            "changed": True,
            "same_scene": False,
            "states": [
                {"name": "speed", "left": 0, "right": 2, "delta": 2, "rel_delta": None,
                 "classification": "changed"},
            ],
        }
        with patch.object(client, "_execute", return_value=(0, record, [], "", "")):
            result = client.compare("system-a", "system-b")
        self.assertIsNone(result.same_project)
        self.assertEqual(result.receipt, record)


class TestFrankenSimExceptions(unittest.TestCase):
    def test_exception_exit_codes(self):
        self.assertEqual(UsageError("bad args").exit_code, ExitCode.USAGE)
        self.assertEqual(InputError("missing file").exit_code, ExitCode.INPUT)
        self.assertEqual(RefusalError("invalid physics").exit_code, ExitCode.REFUSED)
        self.assertEqual(UnavailableError("bead open").exit_code, ExitCode.UNAVAILABLE)
        self.assertEqual(BudgetExceededError("timeout").exit_code, ExitCode.BUDGET)


class TestFrankenSimClientIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Locate project files relative to repository root
        repo_root = Path(__file__).resolve().parents[2]
        cls.repo_root = repo_root
        cls.fsim = repo_root / "examples" / "heatsink-fan" / "heatsink-fan.fsim"
        cls.stl = repo_root / "examples" / "heatsink-fan" / "heatsink.stl"
        cls.pack = repo_root / "data" / "reference-project" / "aa6061.fsmcdpk"
        cls.reference_fsim = repo_root / "data" / "reference-project" / "cooling-reference.fsim"
        cls.reference_stl = repo_root / "data" / "reference-project" / "plate.stl"

        # Build frankensim binary if needed or locate
        cls.client = FrankenSimClient()

    def test_checkpointed_system_scene_matches_uninterrupted_run(self):
        if not Path(self.client.binary_path).is_file():
            self.skipTest("native frankensim executable unavailable")
        scene = self.repo_root / "examples" / "system" / "adaptive_oscillator.json"
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "accepted state.fssnap"
            full = self.client.run_system(scene)
            prefix = self.client.run_system(scene, until_s=0.5, whole_steps=True,
                                            checkpoint=snapshot)
            self.assertTrue(snapshot.is_file())
            self.assertEqual(len(prefix.resume_root), 64)
            resumed = self.client.run_system(scene, resume=snapshot, resume_root=prefix.resume_root)
        for field in ("time_s", "steps", "samples", "elements", "totals"):
            self.assertEqual(resumed.report[field], full.report[field], field)

    def test_stationary_assembly_exposes_slab_heat_rate_and_verdict(self):
        gallery = self.repo_root / "examples" / "assemblies"
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "slab.db"
            outcome = self.client.run(
                gallery / "srm1453_slab.fsim", ledger,
                materials=[gallery / "packs" / "eps-nist-srm1453-2013.fsmcdpk"],
                analysis="stationary",
            )
            evidence = self.client.explain_assembly(outcome.run_id, ledger)
        self.assertEqual((outcome.kind, outcome.analysis), ("assembly", "stationary"))
        self.assertEqual(evidence.plan_hash, outcome.plan_hash)
        self.assertEqual(len(evidence.stages), outcome.stages_completed)
        rate = next(p for p in evidence.probe_series["probes"] if p["name"] == "slab_heat_rate")
        self.assertEqual(rate["unit"], "W")
        k = 0.00111 - 0.0000424 * 41.0 + 0.000115 * 297.15
        self.assertAlmostEqual(rate["final"], k * 0.25**2 * 20.0 / 0.01343, places=10)
        req = evidence.qoi_budget["requirements"][0]
        # Independent ±0.05 K face tolerances take ΔT outside the 20 K that NIST
        # measured. The model-form term bounds that 0.1 K from the card's values
        # around both faces and at their mean, which the tolerances move by up to
        # 0.05 K; with fixed face temperatures it is not needed.
        self.assertEqual(req["outcome"], "pass")
        self.assertEqual(req["unmeasured_terms"], [])
        form = next(t for t in req["terms"] if t["kind"] == "model-form")
        self.assertAlmostEqual(form["value"], 0.00179000, places=8)
        with tempfile.TemporaryDirectory() as tmpdir:
            fixed_src = Path(tmpdir) / "srm1453_fixed.fsim"
            lines = (gallery / "srm1453_slab.fsim").read_text(encoding="utf-8").splitlines()
            fixed_lines = [
                line.replace(':target "hot_face"', ':target "environment.ambient-temp"')
                for line in lines
                if not ('envelope boundary-conditions' in line and '"cold_face"' in line)
            ]
            fixed_src.write_text("\n".join(fixed_lines) + "\n", encoding="utf-8")
            fixed_ledger = Path(tmpdir) / "slab-fixed.db"
            fixed_out = self.client.run(
                fixed_src, fixed_ledger,
                materials=[gallery / "packs" / "eps-nist-srm1453-2013.fsmcdpk"],
                analysis="stationary",
            )
            fixed_ev = self.client.explain_assembly(fixed_out.run_id, fixed_ledger)
        self.assertEqual(fixed_ev.qoi_budget["requirements"][0]["outcome"], "pass")

    def test_thermal_study_budget_stop_then_resume_from_ledger(self):
        fixture = self.repo_root / "examples" / "marquee" / "thermal-2d.fsim"
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "thermal study.fsim"
            ledger = Path(tmpdir) / "study ledger.db"
            source.write_text(
                fixture.read_text().replace(":steps 8", ":steps 2")
                .replace(":mesh-level 4", ":mesh-level 3")
            )
            with self.assertRaises(BudgetExceededError) as stopped:
                self.client.study(source, ledger, budget=1)
            first = stopped.exception.study_outcome
            self.assertEqual(first.status, "budget-exhausted")
            self.assertTrue(first.run_id.startswith("study-"))
            self.assertEqual(first.receipt["iterations_completed"], 1)

            source.unlink()  # Resume must use the retained source.
            last = self.client.resume_study(first.run_id, ledger)
            self.assertEqual(last.exit_code, ExitCode.SUCCESS)
            self.assertEqual(last.status, "completed")
            self.assertNotEqual(last.run_id, first.run_id)
            self.assertEqual(last.receipt["iterations_completed"], 2)
            self.assertTrue(self.client.package(last.run_id, ledger).is_verified)

    def test_assembly_study_design_and_uncertainty_roundtrip(self):
        design_src = self.repo_root / "examples" / "studies" / "gas_cavity_modal_tuning.fsim"
        uq_src = self.repo_root / "examples" / "studies" / "srm1453_slab_uq.fsim"
        if not (design_src.exists() and uq_src.exists()):
            self.skipTest("assembly study fixtures missing")
        with tempfile.TemporaryDirectory() as tmpdir:
            design_ledger = Path(tmpdir) / "design.db"
            design_out = self.client.study(design_src, design_ledger)
            self.assertEqual(design_out.exit_code, ExitCode.SUCCESS)
            self.assertEqual(design_out.driver, "assembly-study-v1")
            self.assertEqual(design_out.status, "completed")
            self.assertEqual(design_out.study_status, "completed")
            self.assertIsNotNone(design_out.run_id)
            self.assertTrue(design_out.run_id.startswith("study-"))
            design_rep = self.client.report_study(design_out.run_id, design_ledger)
            self.assertEqual(design_rep.driver, "assembly-study-v1")
            self.assertEqual(design_rep.raw["kind"], "design")
            self.assertIsNotNone(design_rep.selected)
            self.assertAlmostEqual(design_rep.selected["raw_objective_qoi"], 13.5, delta=0.05)
            self.assertEqual(
                self.client.report(design_out.run_id, design_ledger).raw,
                design_rep.raw,
            )
            self.assertTrue(self.client.package(design_out.run_id, design_ledger).is_verified)

            uq_ledger = Path(tmpdir) / "uq.db"
            uq_out = self.client.study(uq_src, uq_ledger)
            self.assertEqual(uq_out.exit_code, ExitCode.SUCCESS)
            self.assertEqual(uq_out.driver, "assembly-study-v1")
            self.assertEqual(uq_out.status, "completed")
            self.assertIsNotNone(uq_out.run_id)
            self.assertTrue(uq_out.run_id.startswith("study-"))
            uq_rep = self.client.report_study(uq_out.run_id, uq_ledger)
            self.assertEqual(uq_rep.raw["kind"], "uncertainty")
            self.assertIsNone(uq_rep.selected)
            self.assertGreater(uq_rep.raw["samples_completed"], 0)
            self.assertTrue(len(uq_rep.raw["parameters"]) > 0)
            self.assertEqual(
                self.client.report(uq_out.run_id, uq_ledger).raw,
                uq_rep.raw,
            )
            self.assertTrue(self.client.package(uq_out.run_id, uq_ledger).is_verified)

    def test_study_admission_failure_has_no_retained_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "invalid.fsim"
            ledger = Path(tmpdir) / "never-created.db"
            source.write_text("(study)")
            result = self.client.study(source, ledger, strict=False)
            self.assertNotEqual(result.exit_code, ExitCode.SUCCESS)
            self.assertIsNone(result.run_id)
            self.assertIsNone(result.receipt)
            self.assertTrue(result.diagnostics)
            self.assertFalse(ledger.exists())

    def test_validate_success(self):
        if not self.fsim.exists():
            self.skipTest("heatsink-fan.fsim not found")
        res = self.client.validate(self.fsim, strict=False)
        self.assertEqual(res.exit_code, ExitCode.SUCCESS)
        self.assertTrue(res.is_valid)
        self.assertEqual(res.finding_count, 0)

    def test_validate_nonexistent_fails_with_input_error(self):
        with self.assertRaises(InputError):
            self.client.validate("/nonexistent/fake_project.fsim", strict=True)

    def test_import_and_solve_workflow(self):
        if not (self.fsim.exists() and self.stl.exists() and self.pack.exists()):
            self.skipTest("Test fixtures missing")

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "python_test_ledger.db"

            # 1. Import
            imp = self.client.import_mesh(
                project_path=self.fsim,
                source_path=self.stl,
                ledger_path=ledger,
                unit="m",
                max_hole_edges=0,
                strict=True,
            )
            self.assertEqual(imp.exit_code, ExitCode.SUCCESS)
            self.assertGreater(imp.artifact_count, 0)
            self.assertEqual(imp.op_id, 1)

            # 2. Solve: the heatsink example declares a conduction section
            # with an airflow-convection law, so every stage executes and the
            # run completes (executed 2026-09-02 on yto with the release
            # binary; the old expectation of a conduction gap is gone).
            solve_res = self.client.solve(
                project_path=self.fsim,
                ledger_path=ledger,
                materials=[self.pack],
                strict=True,
            )
            self.assertEqual(solve_res.exit_code, ExitCode.SUCCESS)
            self.assertEqual(solve_res.status, "completed")
            self.assertEqual(solve_res.stages_completed, 7)

            # 3. Compare reads retained runs only: an unknown run id refuses
            # through the solve loader, and a run compared with itself is
            # a real, empty comparison (one QoI, zero delta, nothing changed).
            with self.assertRaises(RefusalError):
                self.client.compare(
                    solve_res.run_id,
                    "f" * 64,
                    ledger_path=ledger,
                    strict=True,
                )

            comp = self.client.compare(
                solve_res.run_id,
                solve_res.run_id,
                ledger_path=ledger,
                strict=True,
            )
            self.assertEqual(comp.status, "ok")
            self.assertEqual(comp.exit_code, ExitCode.SUCCESS)
            self.assertEqual(comp.authority, "projection-of-retained-receipts")
            self.assertFalse(comp.changed)
            self.assertTrue(comp.same_project)
            self.assertEqual(len(comp.project_hash_left), 64)
            self.assertEqual(comp.project_hash_left, comp.project_hash_right)
            self.assertEqual(comp.qoi_count, 3)
            self.assertEqual(len(comp.qoi_diffs), 3)
            # The run is compared with itself, so every QoI is unchanged. The
            # binary's QoI order is not promised: find the decision QoI by name.
            for diff in comp.qoi_diffs:
                self.assertEqual(diff.delta, 0.0, diff.name)
                self.assertEqual(diff.classification, "same", diff.name)
            self.assertIn("temperature-max", [diff.name for diff in comp.qoi_diffs])
            self.assertIn("identical runs", comp.summary)

    def test_report_names_the_files_the_binary_exports(self):
        # The client once read `html_report`/`json_twin`/`project_name`, keys
        # the report verb never emits, so every path came back "". Execute
        # against the real binary and check each path exists.
        example = self.repo_root / "examples" / "contact-pair"
        fsim = example / "contact-pair.fsim"
        sources = [example / "cold-body.stl", example / "hot-body.stl"]
        interfaces = example / "cold-hot.fsintpk"
        if not (fsim.exists() and interfaces.exists() and self.pack.exists()
                and Path(self.client.binary_path).is_file()):
            self.skipTest("contact-pair fixtures or frankensim binary unavailable")

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "python_report_ledger.db"
            imported = self.client.import_mesh(
                project_path=fsim,
                source_path=sources,
                ledger_path=ledger,
                unit="m",
                max_hole_edges=0,
            )
            self.assertEqual(imported.artifact_count, 2)
            solved = self.client.solve(
                project_path=fsim,
                ledger_path=ledger,
                materials=[self.pack],
                interfaces=[interfaces],
            )
            self.assertEqual(solved.stages_completed, 7)
            report = self.client.report(solved.run_id, ledger_path=ledger)
            for path in (report.html_path, report.json_path, report.field_vtu_path):
                self.assertTrue(path and Path(path).is_file(), path)
            self.assertTrue(report.field_vtu_path.endswith(".field.vtu"))
            self.assertEqual(report.project_name, "solve-reference")
            self.assertEqual([q.name for q in report.qois], [row["name"] for row in report.twin["qois"]])
            self.assertTrue(report.qois)
            self.assertEqual(report.verdict, "indeterminate")
            self.assertEqual(len(report.content_hash), 64)

    def test_run_exposes_retained_qoi_vocabulary(self):
        if not (
            self.reference_fsim.exists()
            and self.reference_stl.exists()
            and self.pack.exists()
            and Path(self.client.binary_path).is_file()
        ):
            self.skipTest("reference fixtures or frankensim binary unavailable")

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "python_run_ledger.db"
            imported = self.client.import_mesh(
                project_path=self.reference_fsim,
                source_path=self.reference_stl,
                ledger_path=ledger,
                unit="m",
                max_hole_edges=0,
            )
            self.assertEqual(imported.exit_code, ExitCode.SUCCESS)

            outcome = self.client.run(
                project_path=self.reference_fsim,
                ledger_path=ledger,
                materials=[self.pack],
            )
            self.assertEqual(outcome.exit_code, ExitCode.SUCCESS)
            self.assertEqual(outcome.status, "completed")
            self.assertIn(outcome.verdict, {"pass", "fail", "indeterminate"})

            report_path = Path(outcome.report_file)
            self.assertTrue(report_path.is_file(), outcome)
            report = json.loads(report_path.read_text())
            self.assertEqual(report["schema"], "frankensim.report.engineering.v1")

            qois = report["qois"]
            self.assertEqual(len(qois), 1)
            self.assertEqual(qois[0]["name"], "temperature-max")
            self.assertIn(qois[0]["color"], {"Verified", "Validated", "Estimated"})

            requirements = report["requirements"]
            self.assertEqual(len(requirements), 1)
            self.assertEqual(requirements[0]["qoi"], "temperature-max")
            self.assertEqual(requirements[0]["outcome"], outcome.verdict)

            budget_terms = report["budget_terms"]
            self.assertEqual(len(budget_terms), 8)

            # An indeterminate requirement states what would decide it: the
            # unmeasured terms, and how large they may be combined before it
            # fails (the budget total is a conservative linear sum).
            requirement = requirements[0]
            unmeasured = [t["kind"] for t in budget_terms if t["value"] is None]
            self.assertEqual(requirement["unmeasured_terms"], unmeasured)
            if requirement["outcome"] == "indeterminate":
                measured = sum(t["value"] for t in budget_terms if t["value"] is not None)
                expected = (requirement["nominal_margin"]
                            - requirement["required_margin"] - measured)
                self.assertAlmostEqual(requirement["decision_headroom"], expected, places=5)
                html = report_path.with_name(
                    report_path.name.replace(".report.json", ".report.html")).read_text()
                self.assertIn("What would decide temperature-max", html)
            else:
                self.assertIsNone(requirement["decision_headroom"])
            for term in budget_terms:
                self.assertEqual(term["qoi"], "temperature-max")
                # fs-airflow's term receipt states (interval / negligible /
                # gap), with gap projected as no-data in the report.
                self.assertIn(term["state"], {"interval", "negligible", "no-data"})
                if term["state"] == "no-data":
                    self.assertIsNone(term["value"])
                else:
                    self.assertIsInstance(term["value"], (int, float))

            # Independent re-derivation (bead q61wp.14 item 1): `package`
            # re-runs the solver-free checker on the retained bytes, and the
            # QoI claim's colour read from the package itself must equal the
            # colour the report shows. A report that coloured a claim more
            # strongly than its package would fail here.
            audit = self.client.package(outcome.run_id, ledger_path=ledger, strict=True)
            self.assertEqual(audit.exit_code, ExitCode.SUCCESS)
            self.assertTrue(audit.is_verified, audit)
            self.assertEqual(audit.authority, "structural-integrity-only")
            self.assertEqual(len(audit.merkle_root), 64)
            self.assertGreaterEqual(audit.claim_count, 2)
            package_path = Path(audit.package_path)
            self.assertTrue(package_path.is_file(), audit)
            package = json.loads(package_path.read_text())
            prefix = f"qoi.{qois[0]['name']}."
            claims = [c for c in package["claims"] if c["id"].startswith(prefix)]
            self.assertEqual(len(claims), 1, [c["id"] for c in package["claims"]])
            package_color = claims[0]["color"]["kind"].capitalize()
            self.assertEqual(package_color, qois[0]["color"], claims[0])

    def test_run_without_materials_surfaces_material_resolve_refusal(self):
        if not (
            self.reference_fsim.exists()
            and self.reference_stl.exists()
            and Path(self.client.binary_path).is_file()
        ):
            self.skipTest("reference fixtures or frankensim binary unavailable")

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "python_no_materials_ledger.db"
            imported = self.client.import_mesh(
                project_path=self.reference_fsim,
                source_path=self.reference_stl,
                ledger_path=ledger,
                unit="m",
                max_hole_edges=0,
            )
            self.assertEqual(imported.exit_code, ExitCode.SUCCESS)

            # The public client emits no --materials flags for None; the real
            # CLI must therefore reach its material-resolve refusal rather
            # than inventing a default card or a success-shaped export.
            outcome = self.client.run(
                project_path=self.reference_fsim,
                ledger_path=ledger,
                materials=None,
                strict=False,
            )
            self.assertEqual(outcome.exit_code, ExitCode.REFUSED)
            self.assertEqual(outcome.status, "refused")
            self.assertEqual(outcome.command, "solve")
            self.assertEqual(outcome.stage, "material-resolve")
            self.assertEqual(outcome.report_file, "")
            self.assertEqual(outcome.package_file, "")
            self.assertTrue(
                any(
                    diagnostic.code == "project-material-card-unknown"
                    for diagnostic in outcome.diagnostics
                ),
                outcome.diagnostics,
            )


if __name__ == "__main__":
    unittest.main()
