#!/usr/bin/env python3
"""Pure-Python unittest suite for apps/kitchen-explorer (build.py, publish.py, static assets)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
APP_DIR = TOOLS_DIR.parent
REPO_ROOT = APP_DIR.parents[1]

sys.path.insert(0, str(TOOLS_DIR))
import build as builder  # noqa: E402
import publish as publisher  # noqa: E402


def seal_receipt(payload: dict[str, Any]) -> str:
    """Serialize a canonical kitchengrade receipt line with exact trailing SHA-256 seal."""
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert body.endswith("}")
    return f'{body[:-1]},"receipt_sha256":"{digest}"}}'


def make_nulls(
    cand_p: float,
    cand_c: float,
    *,
    beats_all: bool = True,
    claim_beaten: bool | None = None,
) -> dict[str, Any]:
    np1 = cand_p + (1.8 if beats_all else -0.4)
    nc1 = cand_c + (0.9 if beats_all else -0.2)
    np2 = cand_p + 1.2
    nc2 = cand_c + 0.7
    np3 = cand_p + 2.4
    nc3 = cand_c + 1.3
    b1 = beats_all if claim_beaten is None else claim_beaten
    return {
        "static_nameplate": {
            "null_primary_error": np1,
            "candidate_primary_error": cand_p,
            "primary_margin": np1 - cand_p,
            "null_composite_error": nc1,
            "candidate_composite_error": cand_c,
            "composite_margin": nc1 - cand_c,
            "beaten": b1,
        },
        "lumped_const_h": {
            "null_primary_error": np2,
            "candidate_primary_error": cand_p,
            "primary_margin": np2 - cand_p,
            "null_composite_error": nc2,
            "candidate_composite_error": cand_c,
            "composite_margin": nc2 - cand_c,
            "beaten": True,
        },
        "fldt_stub_v0": {
            "null_primary_error": np3,
            "candidate_primary_error": cand_p,
            "primary_margin": np3 - cand_p,
            "null_composite_error": nc3,
            "candidate_composite_error": cand_c,
            "composite_margin": nc3 - cand_c,
            "beaten": True,
        },
        "beats_all_three": beats_all if claim_beaten is None else claim_beaten,
    }


def make_receipt_payload(
    family: str,
    scenario_id: str,
    *,
    partition: str = "holdout",
    tier: str = "KQ1",
    verdict: str = "verified-inside",
    refusals: list[dict[str, str]] | None = None,
    conservation: dict[str, Any] | None = None,
    metrics: list[dict[str, Any]] | None = None,
    null_baselines: dict[str, Any] | None = None,
    render_git_sha: str = "abc1234def56",
    host: str = "build-worker-01",
    command: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "schema": builder.RECEIPT_SCHEMA,
        "grader_version": "kitchengrade-1",
        "family": family,
        "scenario_id": scenario_id,
        "partition": partition,
        "qualification_tier": tier,
        "grader_sha256": "1" * 64,
        "reference_sha256": "2" * 64,
        "holdout_manifest_sha256": "3" * 64,
        "render_git_sha": render_git_sha,
        "host": host,
        "command": command if command is not None else ["kitchengrade", "grade", scenario_id],
        "verdict": verdict,
        "refusals": refusals if refusals is not None else [],
        "conservation": conservation
        if conservation is not None
        else {
            "energy_residual_rel": 2.1e-11,
            "mass_residual_rel": 4.0e-12,
            "elemental_residual_rel": 1.0e-12,
            "kq0_limit": 1e-9,
            "passed": True,
        },
        "metrics": metrics
        if metrics is not None
        else [
            {
                "name": "core_rmse_c",
                "unit": "K",
                "candidate_error": 0.45,
                "strict_ruler": 0.80,
                "loose_ruler": 1.50,
                "ruler_verdict": "inside",
            },
            {
                "name": "energy_kwh",
                "unit": "kWh",
                "candidate_error": 0.04,
                "strict_ruler": 0.10,
                "loose_ruler": 0.20,
                "ruler_verdict": "inside",
            },
        ],
        "null_baselines": null_baselines if null_baselines is not None else make_nulls(0.45, 0.52, beats_all=True),
    }


def write_wave1_fixture_tree(root: Path) -> None:
    """Create a realistic isolated Wave-1 fixture tree using the real 19-family kitchen-claims.json."""
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "kitchen-claims.json", root / "kitchen-claims.json")
    vv_dst = root / "data" / "vv-corpus" / "kitchen"
    vv_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "vv-corpus" / "kitchen" / "kitchen-v1.tsv", vv_dst / "kitchen-v1.tsv")
    shutil.copy2(APP_DIR / "decisions.json", root / "decisions.json")

    (root / "commits.json").write_text(
        json.dumps(
            [
                {
                    "sha": "aa11bb22cc",
                    "when": "2026-11-23 11:00",
                    "type": "feat",
                    "scope": "fs-gas",
                    "subject": "Add open-top burner impingement flux model for ASTM F1521 boil recovery",
                },
                {
                    "sha": "dd33ee44ff",
                    "when": "2026-11-23 11:30",
                    "type": "feat",
                    "scope": "fs-airflow",
                    "subject": "Wire Gosney-Olama doorway infiltration and walk-in BTU wall oracle",
                },
            ]
        ),
        encoding="utf-8",
    )

    # 1. gas-ranges-and-woks: genuinely INSIDE on both strict & loose rulers + longitudinal history + traces.
    gas_fam = root / "data" / "kitchens" / "families" / "gas-ranges-and-woks"
    gas_fam.mkdir(parents=True, exist_ok=True)
    (gas_fam / "status.json").write_text(
        json.dumps(
            {
                "archetype_id": "ARCH-GAS-OPENTOP-30KBTU",
                "parameter_source_tier": "measured",
                "calibration_window_utc": "2026-11-01T00:00:00Z..2026-11-20T00:00:00Z",
                "calibration_expiry_utc": "2027-02-20T00:00:00Z",
                "limits_summary": "Wave-1 open-top gas burner recovers emergent 38.4% ASTM F1521 efficiency; wok flame roll-up deferred to Wave 2.",
                "known_limits": [
                    "Radiant grate emission uses 2-band gray closure rather than full spectral soot RT.",
                    "High-output jet wok burner swirl mixing deferred to Wave 2.",
                ],
                "physics_present": [
                    "Stoichiometric methane/propane combustion equilibrium",
                    "Impinging-jet pan bottom convective transfer",
                    "Buoyant exhaust plume enthalpy accounting",
                ],
                "physics_missing": [
                    "Soot particulate band radiation",
                    "3D transient cross-draft flame deflection",
                ],
                "reference_protocol": "ASTM F1521 heavy-load boil efficiency",
                "citations": ["ASTM F1521 Standard Test Methods for Performance of Range Tops"],
            }
        ),
        encoding="utf-8",
    )
    (gas_fam / "unknowns.tsv").write_text(
        "id\tparameter\tseverity\timpact\tresolution\n"
        "UNK-GAS-01\tgrate_emissivity\tmedium\t+/-1.8% boil efficiency shift\tMeasure seasoned cast-iron grate emissivity\n",
        encoding="utf-8",
    )
    (gas_fam / "traces.json").write_text(
        json.dumps(
            [
                {
                    "id": "astm-f1521-pot-core",
                    "title": "ASTM F1521 Pot Water Core Temperature",
                    "sensor_type": "thermocouple",
                    "channel": "core_temp_k",
                    "unit": "K",
                    "timestamps_s": [0, 60, 120, 180, 240, 300],
                    "measured": [293.15, 311.4, 329.8, 347.9, 364.5, 373.1],
                    "simulated": [293.15, 311.8, 330.1, 348.2, 364.9, 373.15],
                    "null_fldt": [293.15, 309.0, 325.0, 341.0, 357.0, 373.0],
                    "redistributable": False,
                    "clip_path": "internal/lab_video_01.mp4",
                    "non_redistributable_clip": "restricted/raw_fstc_clip.mov",
                }
            ]
        ),
        encoding="utf-8",
    )
    gas_grade = root / "data" / "kitchens" / "grades" / "gas-ranges-and-woks"
    gas_grade.mkdir(parents=True, exist_ok=True)
    r_old = seal_receipt(
        make_receipt_payload(
            "gas-ranges-and-woks",
            "kx-gas-01-boil",
            render_git_sha="1111111aaaa1",
            verdict="outside",
            metrics=[
                {
                    "name": "core_rmse_c",
                    "unit": "K",
                    "candidate_error": 1.90,
                    "strict_ruler": 0.80,
                    "loose_ruler": 1.50,
                    "ruler_verdict": "outside",
                }
            ],
            null_baselines=make_nulls(1.90, 1.40, beats_all=True),
        )
    )
    r_new = seal_receipt(
        make_receipt_payload(
            "gas-ranges-and-woks",
            "kx-gas-01-boil",
            render_git_sha="2222222bbbb2",
            verdict="verified-inside",
        )
    )
    (gas_grade / "receipt.jsonl").write_text(r_old + "\n" + r_new + "\n", encoding="utf-8")

    # 2. cold-chain: WEAKEST-RULER TEST — loose 2/2 inside, strict 1/2 inside -> MUST be `mixed`,
    #    even though status.json lies and writes `"badge": "green"`!
    cold_fam = root / "data" / "kitchens" / "families" / "cold-chain-walkins-blast-chillers-and-ice-machines"
    cold_fam.mkdir(parents=True, exist_ok=True)
    (cold_fam / "status.json").write_text(
        json.dumps(
            {
                "badge": "green",  # PLANTED LIE — build.py must ignore and recompute `mixed`!
                "archetype_id": "NSF-WALKIN-35F-120SQFT",
                "parameter_source_tier": "derived",
                "limits_summary": "Wave-1 lumped cooling coil and Gosney-Olama doorway infiltration; defrost frost growth deferred to Wave 2.",
            }
        ),
        encoding="utf-8",
    )
    cold_grade = root / "data" / "kitchens" / "grades" / "cold-chain-walkins-blast-chillers-and-ice-machines"
    cold_grade.mkdir(parents=True, exist_ok=True)
    cold_rec = seal_receipt(
        make_receipt_payload(
            "cold-chain-walkins-blast-chillers-and-ice-machines",
            "kx-btuwall-01a",
            tier="KQ1",
            verdict="verified-loose-only",
            metrics=[
                {
                    "name": "walkin_peak_f",
                    "unit": "degF",
                    "candidate_error": 1.10,
                    "strict_ruler": 0.75,  # outside strict, inside loose!
                    "loose_ruler": 1.60,
                    "ruler_verdict": "loose-only",
                },
                {
                    "name": "energy_kwh",
                    "unit": "kWh",
                    "candidate_error": 0.08,
                    "strict_ruler": 0.15,  # inside strict & loose
                    "loose_ruler": 0.30,
                    "ruler_verdict": "inside",
                },
            ],
            null_baselines=make_nulls(1.10, 0.90, beats_all=True),
        )
    )
    (cold_grade / "receipt.jsonl").write_text(cold_rec + "\n", encoding="utf-8")

    # 3. hot-holding-cabinets-and-cambros: ZERO receipts, but status.json plants lying `"badge": "green"` -> MUST be `ungraded`!
    hold_fam = root / "data" / "kitchens" / "families" / "hot-holding-cabinets-and-cambros"
    hold_fam.mkdir(parents=True, exist_ok=True)
    (hold_fam / "status.json").write_text(
        json.dumps(
            {
                "badge": "green",  # PLANTED LIE — zero receipts means MUST become `ungraded`!
                "archetype_id": "ARCH-CARRIER-INSULATED-UPC",
                "limits_summary": "Awaiting Wave-1 carrier cooling decay receipt.",
            }
        ),
        encoding="utf-8",
    )

    # 4. dish-pit-booster-heater-and-warewasher-load: KQ0 conservation residual > 1e-9 while lying `passed: true` & `badge: green` -> MUST be `off`!
    boost_fam = root / "data" / "kitchens" / "families" / "dish-pit-booster-heater-and-warewasher-load"
    boost_fam.mkdir(parents=True, exist_ok=True)
    (boost_fam / "status.json").write_text(
        json.dumps({"badge": "green", "archetype_id": "ARCH-BOOSTER-180F-24KW"}),
        encoding="utf-8",
    )
    boost_grade = root / "data" / "kitchens" / "grades" / "dish-pit-booster-heater-and-warewasher-load"
    boost_grade.mkdir(parents=True, exist_ok=True)
    boost_rec = seal_receipt(
        make_receipt_payload(
            "dish-pit-booster-heater-and-warewasher-load",
            "kx-boost-01",
            verdict="verified-inside",  # PLANTED LIE!
            conservation={
                "energy_residual_rel": 2.5e-5,  # FAILS 1e-9 ceiling!
                "mass_residual_rel": 1.0e-12,
                "elemental_residual_rel": None,
                "kq0_limit": 1e-9,
                "passed": True,  # PLANTED LIE!
            },
        )
    )
    (boost_grade / "receipt.jsonl").write_text(boost_rec + "\n", encoding="utf-8")

    # 5. electric-and-induction-ranges: RED GRADER REFUSAL (`ProbeDetached`) -> MUST stay visibly flagged & `off`!
    ind_grade = root / "data" / "kitchens" / "grades" / "electric-and-induction-ranges"
    ind_grade.mkdir(parents=True, exist_ok=True)
    ind_rec = seal_receipt(
        make_receipt_payload(
            "electric-and-induction-ranges",
            "kx-induct-01",
            verdict="refused",
            refusals=[{"code": "ProbeDetached", "detail": "Thermocouple open-circuit at t=142 s (1285 K > 1200 K)"}],
            metrics=[],
            null_baselines=None,
        )
    )
    (ind_grade / "receipt.jsonl").write_text(ind_rec + "\n", encoding="utf-8")

    # 6. Full-kitchen shift benchmark fixture.
    shifts_dir = root / "data" / "kitchens" / "shifts"
    shifts_dir.mkdir(parents=True, exist_ok=True)
    (shifts_dir / "commissary-t1-t0.json").write_text(
        json.dumps(
            {
                "id": "commissary-t1-t0",
                "title": "Commissary T-1 / T-0 Walk-In Stage-1 Spread Shift",
                "archetype": "1,500 sq ft Commissary Hub",
                "archetype_id": "ARCH-COMMISSARY-HUB-1500SQFT",
                "meal_volume": 1000,
                "window_hours": 10,
                "summary": "Coupled 25-pan hot-load staging into walk-in cooler comparing T-0 dump vs T-1/T-0 split.",
                "traces": [
                    {
                        "id": "walkin-air-temp",
                        "title": "Walk-In Return Air Temperature",
                        "sensor_type": "thermocouple",
                        "channel": "walkin_air_k",
                        "unit": "K",
                        "timestamps_s": [0, 1800, 3600, 5400, 7200],
                        "measured": [275.3, 277.6, 277.8, 276.7, 275.9],
                        "simulated": [275.3, 277.4, 277.9, 276.8, 275.8],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    shift_grades = root / "data" / "kitchens" / "grades" / "shifts"
    shift_grades.mkdir(parents=True, exist_ok=True)
    shift_rec = seal_receipt(
        make_receipt_payload(
            "shifts",
            "commissary-t1-t0",
            tier="KQ3",
            partition="holdout",
            metrics=[
                {
                    "name": "walkin_peak_f",
                    "unit": "degF",
                    "candidate_error": 0.40,
                    "strict_ruler": 0.75,
                    "loose_ruler": 1.25,
                    "ruler_verdict": "inside",
                },
                {
                    "name": "dock_out_p90_min",
                    "unit": "min",
                    "candidate_error": 2.1,
                    "strict_ruler": 4.0,
                    "loose_ruler": 6.5,
                    "ruler_verdict": "inside",
                },
            ],
            null_baselines=make_nulls(0.40, 0.53, beats_all=True),
        )
    )
    (shift_grades / "receipt.jsonl").write_text(shift_rec + "\n", encoding="utf-8")


class KitchenExplorerBuildAndPublishTests(unittest.TestCase):
    def test_build_wave1_fixture_schemas_badge_recomputation_and_19_families(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fixture = tmp_path / "fixture"
            out_dir = tmp_path / "built"
            write_wave1_fixture_tree(fixture)

            rc = builder.main(["--fixture-dir", str(fixture), "--out", str(out_dir), "--require-claims"])
            self.assertEqual(rc, 0)

            idx = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx["schema"], "frankensim-kitchen-explorer-index-v1")
            self.assertEqual(idx["disclaimer"], builder.DISCLAIMER)
            self.assertEqual(idx["totals"]["families_total"], 19)
            self.assertEqual(len(idx["families"]), 19)

            by_id = {f["id"]: f for f in idx["families"]}

            # 1. gas-ranges-and-woks genuinely inside
            self.assertEqual(by_id["gas-ranges-and-woks"]["badge"], "inside")
            self.assertFalse(by_id["gas-ranges-and-woks"]["has_red_refusal"])

            # 2. cold-chain: lying "green" overridden to "mixed" via weakest-ruler rule!
            cold = by_id["cold-chain-walkins-blast-chillers-and-ice-machines"]
            self.assertEqual(cold["badge"], "mixed")
            self.assertTrue(cold["hand_authored_badge_overridden"])
            cold_doc = json.loads((out_dir / "families" / "cold-chain-walkins-blast-chillers-and-ice-machines.json").read_text(encoding="utf-8"))
            self.assertEqual(cold_doc["verdict"]["weakest_ruler_loose"], "inside")
            self.assertEqual(cold_doc["verdict"]["weakest_ruler_strict"], "mixed")
            self.assertEqual(cold_doc["verdict"]["ignored_hand_authored_badge"], "green")

            # 3. hot-holding: lying "green" with 0 receipts overridden back to "ungraded"!
            hold = by_id["hot-holding-cabinets-and-cambros"]
            self.assertEqual(hold["badge"], "ungraded")
            self.assertTrue(hold["hand_authored_badge_overridden"])

            # 4. dish-pit-booster: lying `passed: true` & `badge: green` with KQ0 energy residual 2.5e-5 > 1e-9 -> MUST be `off`!
            boost = by_id["dish-pit-booster-heater-and-warewasher-load"]
            self.assertEqual(boost["badge"], "off")
            self.assertTrue(boost["has_red_refusal"])
            self.assertTrue(boost["hand_authored_badge_overridden"])
            boost_doc = json.loads((out_dir / "families" / "dish-pit-booster-heater-and-warewasher-load.json").read_text(encoding="utf-8"))
            self.assertFalse(boost_doc["receipts_latest"][0]["conservation"]["passed"])
            self.assertEqual(boost_doc["receipts_latest"][0]["verdict"], "conservation-failed")
            self.assertTrue(boost_doc["receipts_latest"][0]["recorded_verdict_overridden"])

            # 5. induction: ProbeDetached red refusal stays visibly flagged & forces `off`!
            ind = by_id["electric-and-induction-ranges"]
            self.assertEqual(ind["badge"], "off")
            self.assertTrue(ind["has_red_refusal"])
            self.assertIn("ProbeDetached", ind["refusal_codes"])

            # 6. Wave-2/Wave-3 unimplemented families remain honestly `ungraded` (0 fake greens).
            for wave2_id in (
                "commercial-deep-fryers",
                "commercial-ovens-and-steamers",
                "commercial-microwaves",
                "baking-crusting-and-yeast-fermentation",
                "exhaust-hoods-makeup-air-and-hvac",
                "knives-slicers-graters-and-food-processors",
            ):
                self.assertEqual(by_id[wave2_id]["badge"], "ungraded")

            # 7. Shift benchmark built and graded inside.
            shifts_doc = json.loads((out_dir / "shifts.json").read_text(encoding="utf-8"))
            self.assertEqual(len(shifts_doc["shifts"]), 1)
            self.assertEqual(shifts_doc["shifts"][0]["badge"], "inside")

            # 8. Manifest SHA-256 digests match every emitted JSON file.
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(manifest["file_count"], 23)
            for rel, expected_sha in manifest["files"].items():
                actual_sha = hashlib.sha256((out_dir / rel).read_bytes()).hexdigest()
                self.assertEqual(actual_sha, expected_sha, f"manifest hash mismatch for {rel}")

    def test_all_five_red_refusals_tamper_and_null_failure_force_off(self) -> None:
        all_codes = [
            "ProbeDetached",
            "CameraOccludedBelow70Pct",
            "ScaleTareDrift",
            "HoldoutLeakageDetected",
            "PeakNormalizedTraceDetected",
        ]
        for code in all_codes:
            line = seal_receipt(
                make_receipt_payload(
                    "gas-ranges-and-woks",
                    f"sc-{code}",
                    verdict="verified-inside",  # Even if receipt lies!
                    refusals=[{"code": code, "detail": f"synthetic {code}"}],
                )
            )
            rec = builder.parse_and_recompute_receipt(line, 1, "test.jsonl")
            self.assertEqual(rec["verdict"], "refused")
            v = builder.judge_family([rec], {"badge": "green"})
            self.assertEqual(v["badge"], "off")
            self.assertTrue(v["has_red_refusal"])
            self.assertEqual(v["refusals"][0]["code"], code)

        # Tampered receipt byte after SHA-256 sealing -> ReceiptTamperDetected -> off!
        valid_line = seal_receipt(make_receipt_payload("gas-ranges-and-woks", "sc-tamper"))
        tampered_line = valid_line.replace('"candidate_error":0.45', '"candidate_error":0.01')
        rec_t = builder.parse_and_recompute_receipt(tampered_line, 1, "tamper.jsonl")
        self.assertFalse(rec_t["receipt_sha256_verified"])
        self.assertEqual(rec_t["verdict"], "refused")
        self.assertIn("ReceiptTamperDetected", [r["code"] for r in rec_t["refusals"]])

        # Lying null baseline (`beats_all_three: true` while candidate error > null error) -> off!
        null_fail_line = seal_receipt(
            make_receipt_payload(
                "gas-ranges-and-woks",
                "sc-null-fail",
                verdict="verified-inside",
                null_baselines=make_nulls(0.45, 0.52, beats_all=False, claim_beaten=True),
            )
        )
        rec_n = builder.parse_and_recompute_receipt(null_fail_line, 1, "nullfail.jsonl")
        self.assertFalse(rec_n["null_baselines"]["beats_all_three"])
        self.assertEqual(rec_n["verdict"], "failed-null-baseline")
        self.assertEqual(builder.judge_family([rec_n], {"badge": "inside"})["badge"], "off")

    def test_loose_ruler_decides_pass_and_strict_ruler_inside_versus_mixed(self) -> None:
        # One metric graded as a single published run is: a strict ruler set by the report's
        # printing precision (0.214 K) and a 10% loose ruler (10.59 K), as in the ASTM F1361
        # fryer preheat grade. The receipts' own verdicts are recomputed, never trusted.
        def judge(candidate: float, *, beats_all: bool = True) -> tuple[str, str]:
            line = seal_receipt(
                make_receipt_payload(
                    "commercial-deep-fryers",
                    f"sc-{candidate}-{beats_all}",
                    metrics=[
                        {
                            "name": "core_rmse_c",
                            "unit": "K",
                            "candidate_error": candidate,
                            "strict_ruler": 0.214,
                            "loose_ruler": 10.59,
                            "ruler_verdict": "inside",
                        }
                    ],
                    null_baselines=make_nulls(candidate, candidate, beats_all=beats_all),
                )
            )
            rec = builder.parse_and_recompute_receipt(line, 1, "rule.jsonl")
            return rec["verdict"], builder.judge_family([rec], None)["badge"]

        self.assertEqual(judge(0.1), ("verified-inside", "inside"))
        # Inside the loose ruler, outside the strict one: mixed, never off.
        self.assertEqual(judge(1.59), ("verified-loose-only", "mixed"))
        self.assertEqual(judge(12.0), ("outside", "off"))
        # A null baseline the model fails to beat still forces off.
        self.assertEqual(judge(1.59, beats_all=False), ("failed-null-baseline", "off"))

    def test_scenario_verdict_uses_each_metric_and_requires_complete_comparisons(self) -> None:
        def grade(payload: dict[str, Any]) -> tuple[str, str]:
            rec = builder.parse_and_recompute_receipt(seal_receipt(payload), 1, "grade.jsonl")
            return rec["verdict"], builder.judge_family([rec], None)["badge"]

        payload = make_receipt_payload("gas-ranges-and-woks", "rulers")
        first, second = payload["metrics"]
        first.update(strict_ruler=None, loose_ruler=None)
        self.assertEqual(grade(payload), ("verified-loose-only", "mixed"))
        second.update(strict_ruler=None, loose_ruler=None)
        self.assertEqual(grade(payload), ("no-ruler", "ungraded"))
        second.update(loose_ruler=0.2)
        self.assertEqual(grade(payload), ("verified-loose-only", "mixed"))
        first.update(strict_ruler=0.1)
        self.assertEqual(grade(payload), ("outside", "mixed"))
        payload["null_baselines"] = make_nulls(0.45, 0.52, beats_all=False)
        self.assertEqual(grade(payload), ("outside", "off"))
        payload["conservation"]["energy_residual_rel"] = 0.01
        self.assertEqual(grade(payload), ("conservation-failed", "off"))

        for key in ("metrics", "conservation", "null_baselines"):
            payload = make_receipt_payload("gas-ranges-and-woks", key)
            payload[key] = None
            self.assertEqual(grade(payload), ("refused", "off"), key)
        for error in (None, -1, 0.01):
            payload = make_receipt_payload("gas-ranges-and-woks", "bad-baseline")
            payload["null_baselines"]["fldt_stub_v0"]["candidate_composite_error"] = error
            self.assertEqual(grade(payload), ("refused", "off"), error)

    def test_compare_uses_only_matching_fryer_measurements(self) -> None:
        reader = builder.SourceReader(REPO_ROOT, "HEAD", None)
        path = "data/kitchens/grades/commercial-deep-fryers/receipt.jsonl"
        cases = {r["scenario_id"]: r for r in builder.load_receipts_for_path(reader, path)}
        preheat = cases["f1361-electric-fryer-17kw-50lb"]
        samples = builder.comparison_samples(reader, preheat)
        self.assertEqual([s["time_s"] for s in samples], [0.0, 385.2])
        self.assertAlmostEqual(samples[1]["measured"], 445.3722222)
        self.assertAlmostEqual(samples[1]["simulated"], 447.6227520)
        idle = cases["f1361-electric-fryer-17kw-50lb-idle"]
        energy, = builder.comparison_samples(reader, idle)
        self.assertEqual(energy["unit"], "kWh")
        self.assertAlmostEqual(energy["measured"], 444000 / 3600000)
        self.assertEqual(builder.comparison_samples(reader, {**idle, "reference_sha256": "0" * 64}), [])
        idle["metrics"][0]["candidate_error"] = 0.0
        self.assertEqual(builder.comparison_samples(reader, idle), [])

    def test_build_git_mode_strictly_reads_committed_ref(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Verify against real repo HEAD (must run fast via cached ls-tree and emit 19 honest families).
            out_dir = tmp_path / "git-built"
            rc = builder.main(["--ref", "HEAD", "--out", str(out_dir)])
            self.assertEqual(rc, 0)
            idx = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx["source_mode"], "git")
            self.assertEqual(idx["ref"], "HEAD")
            self.assertEqual(len(idx["families"]), 19)
            totals = idx["totals"]
            self.assertEqual(
                totals["families_inside"]
                + totals["families_mixed"]
                + totals["families_off"]
                + totals["families_ungraded"],
                19,
            )
            # A family is graded exactly when HEAD commits a receipt for it (the hand-written
            # receipts were withdrawn; see data/kitchens/withdrawn/README.md).
            listed = subprocess.run(
                ["git", "-C", str(builder.REPO_ROOT), "ls-tree", "-r", "--name-only", "HEAD", "--", "data/kitchens/grades"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.split()
            with_receipt = {p.split("/")[3] for p in listed if p.count("/") == 4 and p.endswith("/receipt.jsonl")}
            graded = {f["id"] for f in idx["families"] if f["badge"] != "ungraded"}
            self.assertEqual(graded, with_receipt & {f["id"] for f in idx["families"]})
            self.assertEqual(totals["families_with_refusals"], 0)

            # 2. Prove dirty working-tree files are NEVER ingested in git mode!
            mini = tmp_path / "mini-repo"
            write_wave1_fixture_tree(mini)
            subprocess.run(["git", "init", "-b", "main", str(mini)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(mini), "config", "user.email", "verify@example.invalid"], check=True)
            subprocess.run(["git", "-C", str(mini), "config", "user.name", "Verifier"], check=True)
            subprocess.run(["git", "-C", str(mini), "add", "."], check=True)
            subprocess.run(["git", "-C", str(mini), "commit", "-m", "init committed wave1"], check=True, capture_output=True)

            # Now write an UNCOMMITTED dirty working-tree receipt giving commercial-deep-fryers an inside grade.
            dirty_grade = mini / "data" / "kitchens" / "grades" / "commercial-deep-fryers"
            dirty_grade.mkdir(parents=True, exist_ok=True)
            (dirty_grade / "receipt.jsonl").write_text(
                seal_receipt(make_receipt_payload("commercial-deep-fryers", "dirty-uncommitted")) + "\n",
                encoding="utf-8",
            )
            mini_out = tmp_path / "mini-out"
            rc2 = builder.main(["--repo", str(mini), "--ref", "main", "--out", str(mini_out), "--require-claims"])
            self.assertEqual(rc2, 0)
            mini_idx = json.loads((mini_out / "index.json").read_text(encoding="utf-8"))
            by_id = {f["id"]: f for f in mini_idx["families"]}
            # Committed gas-ranges-and-woks is inside; dirty uncommitted deep-fryers MUST stay ungraded!
            self.assertEqual(by_id["gas-ranges-and-woks"]["badge"], "inside")
            self.assertEqual(by_id["commercial-deep-fryers"]["badge"], "ungraded")

    def test_publish_passes_clean_bundle_and_strips_non_redistributable_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fixture = tmp_path / "fixture"
            built = tmp_path / "built"
            staged = tmp_path / "staged"
            priv_file = tmp_path / "private-names.txt"
            priv_file.write_text("# Private test clients\nMeridian Commissary Partners\nGolden Skillet Bistro\n", encoding="utf-8")

            write_wave1_fixture_tree(fixture)
            self.assertEqual(builder.main(["--fixture-dir", str(fixture), "--out", str(built), "--require-claims"]), 0)

            rc = publisher.main(
                ["--src", str(APP_DIR), "--data", str(built), "--out", str(staged), "--private-names", str(priv_file)]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((staged / "publish-manifest.json").is_file())
            self.assertTrue((staged / "index.html").is_file())
            self.assertFalse((staged / "tools").exists())

            # Non-redistributable clip refs must be stripped/withheld in staged output!
            gas_staged = json.loads((staged / "data" / "families" / "gas-ranges-and-woks.json").read_text(encoding="utf-8"))
            comp = gas_staged["comparisons"][0]
            self.assertNotIn("non_redistributable_clip", comp)
            self.assertIsNone(comp["clip_path"])
            self.assertIn("withheld_reason", comp)

    def test_run_download_preserves_the_selected_request_or_refuses_to_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            request = Path("crates/fs-cli/tests/kitchen_wasm_parity/commissary_fried_3200.request.json")
            original = builder.SourceReader(REPO_ROOT, "HEAD", None).read_bytes(str(request))
            self.assertIsNotNone(original)
            (source / request.parent).mkdir(parents=True)
            (source / request).write_bytes(original)
            appliance = Path("data/kitchens/appliances/wave1/kx_lamp_01_heatlamp.fsim.json")
            layout = builder.SourceReader(REPO_ROOT, "HEAD", None).read_bytes(str(appliance))
            self.assertIsNotNone(layout)
            (source / appliance.parent).mkdir(parents=True)
            (source / appliance).write_bytes(layout)
            built = root / "built"
            builder.build_site(builder.SourceReader(REPO_ROOT, None, source), built)
            staged = root / "staged"
            policy = publisher.load_private_patterns(None, ["Private Kitchen"])
            publisher.stage_and_audit(APP_DIR, built, staged, policy)
            families = staged / "data/families"
            fryer = json.loads((families / "commercial-deep-fryers.json").read_text())
            self.assertEqual(fryer["example"]["filename"], request.name)
            self.assertFalse(fryer["example"].get("layout_only"))
            lamp = json.loads((families / "overhead-ir-heat-lamps.json").read_text())
            self.assertEqual(lamp["example"], {"filename": appliance.name, "layout_only": True})
            self.assertEqual((staged / "data/examples" / appliance.name).read_bytes(), layout)
            self.assertNotIn("example", json.loads((families / "gas-ranges-and-woks.json").read_text()))
            self.assertEqual((staged / "data/examples" / request.name).read_bytes(), original)

            for bad in (b"[", b"[]", b'{"schema":"frankensim.kitchen_run.v1"}'):
                (source / request).write_bytes(bad)
                with self.assertRaisesRegex(RuntimeError, "commissary_fried_3200"):
                    builder.build_site(builder.SourceReader(REPO_ROOT, None, source), root / "invalid")

            # Reformatting or redacting an input could change its identity or its behavior.
            for key, value in [("private_notes", "internal"), ("label", "Private Kitchen")]:
                changed = {**json.loads(original), key: value}
                (built / "examples" / request.name).write_text(json.dumps(changed).replace("Private", r"\u0050rivate"))
                with self.assertRaisesRegex(publisher.RedactionViolationError, request.name):
                    publisher.stage_and_audit(APP_DIR, built, root / key, policy)

    def test_publish_hard_fails_on_private_client_name_and_local_path_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fixture = tmp_path / "fixture"
            built = tmp_path / "built"
            priv_file = tmp_path / "private-names.txt"
            priv_file.write_text("Meridian Commissary Partners\n", encoding="utf-8")

            write_wave1_fixture_tree(fixture)
            self.assertEqual(builder.main(["--fixture-dir", str(fixture), "--out", str(built), "--require-claims"]), 0)

            # Case A: Planted private client name leak -> HARD-FAIL!
            built_a = tmp_path / "built_priv"
            shutil.copytree(built, built_a)
            p_a = built_a / "families" / "gas-ranges-and-woks.json"
            doc_a = json.loads(p_a.read_text(encoding="utf-8"))
            doc_a["status"]["limits_summary"] += " Tested at Meridian Commissary Partners downtown hub."
            p_a.write_text(json.dumps(doc_a), encoding="utf-8")

            res_a = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "publish.py"),
                    "--src",
                    str(APP_DIR),
                    "--data",
                    str(built_a),
                    "--out",
                    str(tmp_path / "staged_a"),
                    "--private-names",
                    str(priv_file),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_a.returncode, 0)
            self.assertIn("HARD-FAIL REDACTION GATE", res_a.stderr)
            self.assertIn("Meridian Commissary Partners", res_a.stderr)

            # Case B: Planted local macOS `/Users/...` path leak -> HARD-FAIL!
            built_b = tmp_path / "built_path"
            shutil.copytree(built, built_b)
            p_b = built_b / "families" / "gas-ranges-and-woks.json"
            doc_b = json.loads(p_b.read_text(encoding="utf-8"))
            doc_b["receipts_latest"][0]["host"] = "/Users/jemanuel/private-kitchen/lab_run_01.csv"
            p_b.write_text(json.dumps(doc_b), encoding="utf-8")

            res_b = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "publish.py"),
                    "--src",
                    str(APP_DIR),
                    "--data",
                    str(built_b),
                    "--out",
                    str(tmp_path / "staged_b"),
                    "--private-names",
                    str(priv_file),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_b.returncode, 0)
            self.assertIn("macos-users-path", res_b.stderr)

            # Case C: Planted Windows path + Law V-L16 OEM brand in fixture archetype + PII email + API secret -> HARD-FAIL!
            built_c = tmp_path / "built_multi"
            shutil.copytree(built, built_c)
            p_c = built_c / "families" / "commercial-ovens-and-steamers.json"
            doc_c = json.loads(p_c.read_text(encoding="utf-8"))
            doc_c["provenance"]["archetype_id"] = "ARCH-RATIONAL-ICOMBI-10"
            doc_c["status"]["limits_summary"] = (
                r"Log C:\Users\operator\oven.csv sent to chef.ops@clientkitchen.org with sk-test1234567890abcdef1234"
            )
            p_c.write_text(json.dumps(doc_c), encoding="utf-8")

            res_c = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "publish.py"),
                    "--src",
                    str(APP_DIR),
                    "--data",
                    str(built_c),
                    "--out",
                    str(tmp_path / "staged_c"),
                    "--private-names",
                    str(priv_file),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_c.returncode, 0)
            self.assertIn("law-v-l16-oem", res_c.stderr)
            self.assertIn("windows-drive-path", res_c.stderr)
            self.assertIn("email-address", res_c.stderr)
            self.assertIn("openai-key", res_c.stderr)

    def test_static_html_css_js_smoke_zero_cdn_disclaimer_and_node_syntax(self) -> None:
        index_html = (APP_DIR / "index.html").read_text(encoding="utf-8")
        method_js = (APP_DIR / "js" / "method.js").read_text(encoding="utf-8")

        # Non-waivable regulatory disclaimer present in footer (index.html) AND method.js (via store/banner).
        self.assertIn("PreOperationalDesignScreen / NoRegulatoryCertification", index_html)
        self.assertTrue(
            "PreOperationalDesignScreen / NoRegulatoryCertification" in method_js
            or "disclaimerCallout" in method_js,
            "method.js must render the non-waivable PreOperationalDesignScreen / NoRegulatoryCertification banner",
        )
        store_js = (APP_DIR / "js" / "store.js").read_text(encoding="utf-8")
        self.assertIn("PreOperationalDesignScreen / NoRegulatoryCertification", store_js)

        # Every local <script src> and <link rel="stylesheet" href> exists locally; zero http(s):// external CDN loads.
        refs = re.findall(r"""<(?:script|link)\b[^>]+(?:src|href)\s*=\s*['"]([^'"]+)['"]""", index_html, re.I)
        self.assertTrue(refs)
        for ref in refs:
            if ref.startswith("data:"):
                continue
            self.assertFalse(ref.startswith(("http://", "https://", "//")), f"external CDN link forbidden: {ref}")
            target = (APP_DIR / ref).resolve()
            self.assertTrue(target.is_file(), f"referenced static asset missing: {ref} -> {target}")

        # Verify zero external http(s) imports/fonts in styles.css, app.js, and js/*.js, and zero vittles.cloud leakage.
        asset_files = [APP_DIR / "index.html", APP_DIR / "styles.css", APP_DIR / "app.js", *sorted((APP_DIR / "js").glob("*.js"))]
        for p in asset_files:
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("vittles.cloud", txt.lower(), f"private SaaS domain leaked in {p.name}")
            self.assertNotRegex(txt, r"https?://(?:fonts\.googleapis|cdn\.|unpkg\.com|jsdelivr\.net)", f"external CDN in {p.name}")

        # Verify all expected ES modules exist and pass `node --check` when node is installed.
        expected_js = [
            APP_DIR / "app.js",
            APP_DIR / "js" / "store.js",
            APP_DIR / "js" / "charts.js",
            APP_DIR / "js" / "overview.js",
            APP_DIR / "js" / "exemplars.js",
            APP_DIR / "js" / "family.js",
            APP_DIR / "js" / "shift.js",
            APP_DIR / "js" / "method.js",
            APP_DIR / "js" / "decisions.js",
            APP_DIR / "js" / "provenance.js",
        ]
        for js_file in expected_js:
            self.assertTrue(js_file.is_file(), f"missing JS module: {js_file}")

        node_bin = shutil.which("node")
        if node_bin:
            for js_file in expected_js:
                res = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"node --check failed on {js_file.name}: {res.stderr}")

    def test_canonical_3d_exemplars_gallery_scorecards_and_planted_collision_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fixture = tmp_path / "fixture"
            built = tmp_path / "built"
            staged = tmp_path / "staged"
            write_wave1_fixture_tree(fixture)

            # Build with all 5 real canonical 3D exemplars + KM10.8 scenario diagnostics
            rc = builder.main(
                [
                    "--fixture-dir",
                    str(fixture),
                    "--exemplars-root",
                    str(REPO_ROOT),
                    "--out",
                    str(built),
                    "--require-claims",
                ]
            )
            self.assertEqual(rc, 0)

            ex_doc = json.loads((built / "exemplars.json").read_text(encoding="utf-8"))
            self.assertEqual(ex_doc["schema"], "frankensim-kitchen-explorer-exemplars-v1")
            self.assertEqual(len(ex_doc["exemplars"]), 5)
            for ex in ex_doc["exemplars"]:
                self.assertEqual(ex["badge"], "inside", f"Expected inside for {ex['id']}: {ex}")
                self.assertIn("../kitchen-studio/?exemplar=", ex["studio_href"])
                self.assertIsNotNone(ex["thumbnail"])
                self.assertTrue((built / ex["thumbnail"]).is_file(), f"Missing thumbnail {ex['thumbnail']}")
                self.assertLess(ex["conservation"]["max_defect_rel"], 1e-11)
                self.assertLess(ex["collision"]["max_penetration_mm"], 1.0)
                self.assertEqual(ex["collision"]["joint_rom_violations"], 0)

            # Clean publish with all 5 exemplars & floorplan thumbnails MUST pass
            self.assertEqual(publisher.main(["--src", str(APP_DIR), "--data", str(built), "--out", str(staged)]), 0)
            self.assertTrue((staged / "data" / "exemplars.json").is_file())
            self.assertTrue((staged / "js" / "exemplars.js").is_file())

            # Planted-negative 1: lying diagnostics claiming status="pass" with 5.0 mm collision -> build forces `off` AND publish hard-fails!
            bad_ex = tmp_path / "bad_exemplars"
            shutil.copytree(REPO_ROOT / "assets" / "kitchens" / "exemplars", bad_ex / "assets" / "kitchens" / "exemplars")
            shutil.copytree(REPO_ROOT / "scenarios" / "kitchen_exemplars", bad_ex / "scenarios" / "kitchen_exemplars")
            diag_p = bad_ex / "scenarios" / "kitchen_exemplars" / "mall_qsr_lunch_burst" / "diagnostics.json"
            diag = json.loads(diag_p.read_text(encoding="utf-8"))
            diag["zero_collision_audit"]["max_penetration_mm"] = 5.0
            diag["zero_collision_audit"]["status"] = "pass"  # Planted lie!
            diag_p.write_text(json.dumps(diag, indent=2), encoding="utf-8")

            built_bad = tmp_path / "built_bad"
            self.assertEqual(
                builder.main(
                    [
                        "--fixture-dir",
                        str(fixture),
                        "--exemplars-root",
                        str(bad_ex),
                        "--out",
                        str(built_bad),
                        "--require-claims",
                    ]
                ),
                0,
            )
            bad_doc = json.loads((built_bad / "exemplars.json").read_text(encoding="utf-8"))
            mall = next(e for e in bad_doc["exemplars"] if e["id"] == "mall_qsr_400")
            self.assertEqual(mall["badge"], "off")
            self.assertTrue(mall["hand_authored_status_overridden"])
            self.assertIn("CollisionPenetrationExceeded", [r["code"] for r in mall["refusals"]])

            # publish.py MUST hard-fail on staged > 1 mm collision receipt!
            res_col = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "publish.py"),
                    "--src",
                    str(APP_DIR),
                    "--data",
                    str(built_bad),
                    "--out",
                    str(tmp_path / "staged_bad_col"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_col.returncode, 0)
            self.assertIn("collision-penetration-exceeded", res_col.stderr)

            # Planted-negative 2: OEM brand & /Users/... path leak injected into exemplars.json -> publish hard-fails!
            built_oem = tmp_path / "built_oem"
            shutil.copytree(built, built_oem)
            ex_p = built_oem / "exemplars.json"
            ex_tampered = json.loads(ex_p.read_text(encoding="utf-8"))
            ex_tampered["exemplars"][0]["summary"] += " Vulcan range test /Users/jemanuel/leak.glb"
            ex_p.write_text(json.dumps(ex_tampered, indent=2), encoding="utf-8")
            res_oem = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "publish.py"),
                    "--src",
                    str(APP_DIR),
                    "--data",
                    str(built_oem),
                    "--out",
                    str(tmp_path / "staged_bad_oem"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_oem.returncode, 0)
            self.assertIn("law-v-l16-oem", res_oem.stderr)
            self.assertIn("macos-users-path", res_oem.stderr)


if __name__ == "__main__":
    unittest.main()
