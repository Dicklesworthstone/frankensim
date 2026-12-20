"""Python projections of the two native compare wire formats.

Fixtures follow fs-cli/src/compare.rs and system_ledger.rs. These exercise
the subprocess JSON boundary, not a native solve or an independent verifier.
"""

import json
import subprocess
from unittest import TestCase
from unittest.mock import patch

from frankensim import FrankenSimClient, RefusalError, SystemDiffItem


def qoi(name, left, right, left_unit="W", right_unit="W", *, delta=None,
        relative=None, classification="changed", reason=None, delta_unit=None):
    return {
        "name": name, "unit_left": left_unit, "unit_right": right_unit,
        "nominal_left": left, "nominal_right": right, "delta": delta,
        "rel_delta": relative, "color_left": "estimated" if left is not None else None,
        "color_right": "estimated" if right is not None else None,
        "color_evolution": "same" if left is not None and right is not None else classification,
        "classification": classification, "identity_same": False,
        "delta_unit": delta_unit, "comparison_reason": reason,
    }


class TestCompareClient(TestCase):
    def setUp(self):
        self.client = FrankenSimClient()

    def compare_record(self, record):
        completed = subprocess.CompletedProcess([], 0, json.dumps(record), "")
        with patch("frankensim.client.subprocess.run", return_value=completed) as run:
            result = self.client.compare("left", "right", "design runs.db", timeout_s=2.0)
        self.assertEqual(run.call_args.args[0], [
            self.client.binary_path, "--json", "compare", "left", "right", "design runs.db",
        ])
        self.assertEqual(run.call_args.kwargs["timeout"], 2.0)
        return result

    @staticmethod
    def project_record(rows):
        return {
            "schema": "frankensim.cli.result.v1", "command": "compare", "status": "ok",
            "left_run": "left", "right_run": "right", "project_hash_left": "design-a",
            "project_hash_right": "design-b", "same_project": False, "changed": True,
            "summary": "retained candidates differ", "qoi_count": len(rows), "qoi_diffs": rows,
            "authority": "projection-of-retained-receipts", "verification": "sealed-evidence",
            "no_claim": "a changed value is a change between two Estimated candidates, not a verified effect",
        }

    def test_converted_and_affine_deltas_keep_the_producers_units(self):
        record = self.project_record([
            qoi("pressure", 1, 1500, "kPa", "Pa", delta=500, relative=0.5,
                delta_unit="kg·m^-1·s^-2"),
            qoi("temperature", 20, 303.15, "degC", "K", delta=10, delta_unit="K"),
        ])
        result = self.compare_record(record)
        pressure, temperature = result.qoi_diffs
        self.assertEqual((pressure.nominal_left, pressure.nominal_right), (1, 1500))
        self.assertEqual((pressure.unit_left, pressure.unit_right), ("kPa", "Pa"))
        self.assertEqual((pressure.delta, pressure.rel_delta, pressure.delta_unit),
                         (500, 0.5, "kg·m^-1·s^-2"))
        self.assertEqual((temperature.delta, temperature.delta_unit), (10, "K"))
        self.assertIsNone(temperature.rel_delta)
        self.assertEqual(temperature.color_right, "estimated")
        self.assertFalse(temperature.identity_same)
        self.assertFalse(result.same_project)
        self.assertIsNone(result.same_scene)

    def test_added_removed_and_incomparable_outputs_do_not_abort_comparison(self):
        rows = [
            qoi("added", None, 2, None, "W", classification="added"),
            qoi("removed", 1, None, "W", None, classification="removed"),
            qoi("bad-dimensions", 1, 2, "K", "Pa", classification="incomparable",
                reason="incompatible-dimensions"),
            qoi("overflow", -1e308, 1e308, "K", "K", classification="incomparable",
                reason="delta-overflow", delta_unit="K"),
            qoi("zero-baseline", 0, 1, delta=1, delta_unit="W"),
            qoi("relative-overflow", 1e-300, 1e300, delta=1e300, delta_unit="W"),
        ]
        result = self.compare_record(self.project_record(rows))
        self.assertEqual(result.qoi_count, 6)
        added, removed, incompatible, overflow, zero, huge = result.qoi_diffs
        self.assertEqual((added.nominal_left, added.unit_left, added.color_left), (None, None, None))
        self.assertEqual((removed.nominal_right, removed.unit_right, removed.color_right), (None, None, None))
        self.assertEqual(incompatible.comparison_reason, "incompatible-dimensions")
        self.assertEqual(overflow.comparison_reason, "delta-overflow")
        self.assertEqual((incompatible.delta, overflow.delta), (None, None))
        self.assertEqual((zero.delta, huge.delta), (1, 1e300))
        self.assertTrue(all(row.rel_delta is None for row in result.qoi_diffs))

    def test_requirement_budget_material_and_stage_changes_are_available(self):
        record = self.project_record([])
        record.update({
            "requirements": [{"id": "limit", "outcome_left": "pass", "outcome_right": "fail",
                              "verdict_changed": True, "nominal_margin_left": 2,
                              "nominal_margin_right": -1, "classification": "changed"}],
            "budget_terms": [{"kind": "model-form", "state_left": "NO-DATA",
                              "state_right": "NO-DATA", "half_width_left_kelvin": None,
                              "half_width_right_kelvin": None, "changed": False}],
            "materials": {"pack_set_root_left": "a", "pack_set_root_right": "b", "changed": True,
                          "packs": [{"kind": "solid", "card_left": "metal", "card_right": "foam"}]},
            "stages": [{"stage": "qoi", "left": "r1", "right": "r2", "status": "changed",
                        "differing_keys": ["qoi", "requirements"]}],
            "evidence_regime": {"classification": "same", "changed": False,
                                "left": {"colors": ["estimated"], "measured_budget_terms": 4,
                                         "total_budget_terms": 8, "unmeasured_budget_terms": ["model-form"],
                                         "verification": "sealed-evidence"},
                                "right": {"colors": ["estimated"], "measured_budget_terms": 4,
                                          "total_budget_terms": 8, "unmeasured_budget_terms": ["model-form"],
                                          "verification": "sealed-evidence"}},
            "solver_path": {"classification": "same", "changed": False, "differing_fields": []},
            "warnings_and_no_claims": {"left_count": 2, "right_count": 2, "unchanged_count": 2,
                                       "classification": "same", "changed": False,
                                       "added": [], "removed": []},
            "next_actions": [{"rank": 1, "category": "verdict-changed",
                              "action": "Review verdict flip", "reason": "limit flipped"}],
            "future_section": {"source": "retained", "missing": None},
        })
        result = self.compare_record(record)
        for key in ("requirements", "budget_terms", "materials", "stages",
                    "evidence_regime", "solver_path", "warnings_and_no_claims",
                    "next_actions", "verification", "no_claim"):
            self.assertEqual(getattr(result, key), record[key])
        self.assertEqual(result.raw, record)
        self.assertIs(result.receipt, result.raw)
        self.assertEqual(result.authority, "projection-of-retained-receipts")

    def test_system_comparison_exposes_states_and_conservation_totals(self):
        record = {
            "schema": "frankensim.cli.result.v1", "command": "compare", "status": "ok",
            "driver": "fs-system", "left_run": "system-a", "right_run": "system-b",
            "scene_hash_left": "scene-a", "scene_hash_right": "scene-b", "same_scene": False,
            "changed": True, "steps_left": 10, "steps_right": 20,
            "totals": [{"name": "boundary_energy_in_j", "left": 0, "right": 12,
                        "delta": 12, "rel_delta": None, "classification": "changed"},
                       {"name": "mass_residual_kg", "left": None, "right": None,
                        "delta": None, "rel_delta": None, "classification": "same"}],
            "states": [{"name": "new-body:0", "left": None, "right": 300,
                        "delta": None, "rel_delta": None, "classification": "added"}],
            "authority": "projection-of-retained-receipts", "verification": "sealed-evidence",
            "no_claim": "differences compare two Estimated discrete runs",
        }
        result = self.compare_record(record)
        self.assertEqual((result.left_run, result.right_run), ("system-a", "system-b"))
        self.assertEqual(result.driver, "fs-system")
        self.assertEqual((result.scene_hash_left, result.scene_hash_right), ("scene-a", "scene-b"))
        self.assertFalse(result.same_scene)
        self.assertEqual((result.steps_left, result.steps_right), (10, 20))
        self.assertEqual(result.totals, [
            SystemDiffItem("boundary_energy_in_j", 0, 12, 12, None, "changed"),
            SystemDiffItem("mass_residual_kg", None, None, None, None, "same"),
        ])
        self.assertEqual(result.states, [SystemDiffItem("new-body:0", None, 300, None, None, "added")])
        self.assertEqual(result.qoi_diffs, [])
        self.assertIsNone(result.qoi_count)
        self.assertIsNone(result.same_project)
        self.assertIsNone(result.project_hash_left)
        self.assertEqual(result.raw, record)
        self.assertIs(result.receipt, result.raw)

    def test_refused_comparison_does_not_fabricate_unchanged_results(self):
        record = {"schema": "frankensim.cli.result.v1", "command": "compare", "status": "refused"}
        diagnostic = {"schema": "frankensim.cli.diagnostic.v1", "command": "compare",
                      "code": "cli-compare-kind-mismatch", "message": "both runs must be system-*",
                      "fix": "compare two runs of the same kind"}
        completed = subprocess.CompletedProcess([], 4, json.dumps(record), json.dumps(diagnostic))
        with patch("frankensim.client.subprocess.run", return_value=completed):
            with self.assertRaises(RefusalError) as refused:
                self.client.compare("system-a", "project-b")
            result = self.client.compare("system-a", "project-b", strict=False)
        self.assertEqual(refused.exception.diagnostics[0].code, "cli-compare-kind-mismatch")
        self.assertEqual(result.exit_code, 4)
        self.assertIsNone(result.changed)
        self.assertIsNone(result.same_project)
        self.assertIsNone(result.same_scene)
        self.assertEqual(result.authority, "none")
        self.assertEqual(result.raw, record)
