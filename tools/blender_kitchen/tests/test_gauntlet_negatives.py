#!/usr/bin/env python3
"""Planted-Negative Regression Suite for KM10.10 3D Exemplar QA Gauntlet.

Proves every defect detector fails closed (deterministic non-zero exit code)
in isolated scratch temporary directories — NEVER mutating real repository assets:
  (a) 5 mm cook-vs-counter collision frame (> 1.0 mm) -> COLLISION_PENETRATION_EXCEEDED
  (b) 10 mm fixture dimension drift (> 2.0 mm) -> FIXTURE_DIMENSION_DRIFT
  (c) Math.random() determinism violation in scratch Studio JS/TS -> VALIDATE_VIZ_FAILED
  (d) Law V-L16 OEM brand leak (Vulcan/Rational/Hobart/McDonald) + /Users/... path leak
      -> OEM_BRAND_LEAK + LOCAL_PATH_LEAK

Run:
    python3 -m unittest -v tools/blender_kitchen/tests/test_gauntlet_negatives.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
GAUNTLET_SCRIPT = REPO_ROOT / "tools" / "blender_kitchen" / "verify_all_exemplars.py"


def _copy_isolated_workspace(tmp_root: Path) -> tuple[Path, Path, Path]:
    """Copy assets/kitchens, scenarios/kitchen_exemplars, and kitchen-studio/src into isolated scratch."""
    assets_dst = tmp_root / "assets" / "kitchens"
    scenarios_dst = tmp_root / "scenarios" / "kitchen_exemplars"
    studio_dst = tmp_root / "studio_src"
    shutil.copytree(REPO_ROOT / "assets" / "kitchens", assets_dst)
    shutil.copytree(REPO_ROOT / "scenarios" / "kitchen_exemplars", scenarios_dst)
    shutil.copytree(REPO_ROOT / "apps" / "kitchen-studio" / "src", studio_dst)
    return assets_dst, scenarios_dst, studio_dst


def _run_gauntlet_cli(assets_dir: Path, scenarios_dir: Path, studio_src: Path) -> tuple[int, dict]:
    res = subprocess.run(
        [
            sys.executable,
            str(GAUNTLET_SCRIPT),
            "--verify-existing",
            "--assets-dir",
            str(assets_dir),
            "--scenarios-dir",
            str(scenarios_dir),
            "--studio-src",
            str(studio_src),
            "--no-receipt",
            "--skip-viewports",
            "--skip-explorer",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    payload = json.loads(res.stdout)
    return res.returncode, payload


class TestGauntletPlantedNegatives(unittest.TestCase):
    def test_00_clean_isolated_baseline_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="km10_10_base_") as tmp:
            a, s, st = _copy_isolated_workspace(Path(tmp))
            rc, payload = _run_gauntlet_cli(a, s, st)
            self.assertEqual(rc, 0, f"Clean baseline failed: {payload}")
            self.assertEqual(payload["status"], "PASS")
            self.assertEqual(payload["violation_count"], 0)

    def test_01_planted_5mm_cook_collision_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="km10_10_col_") as tmp:
            a, s, st = _copy_isolated_workspace(Path(tmp))
            diag_path = s / "mall_qsr_lunch_burst" / "diagnostics.json"
            diag = json.loads(diag_path.read_text(encoding="utf-8"))
            diag["zero_collision_audit"]["max_penetration_mm"] = 5.0
            diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")

            rc, payload = _run_gauntlet_cli(a, s, st)
            self.assertNotEqual(rc, 0, "5 mm collision penetration must fail closed!")
            codes = {v["code"] for v in payload["violations"]}
            self.assertIn("COLLISION_PENETRATION_EXCEEDED", codes)

    def test_02_planted_10mm_fixture_dimension_drift_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="km10_10_dim_") as tmp:
            a, s, st = _copy_isolated_workspace(Path(tmp))
            scene_path = a / "exemplars" / "mall_qsr_400" / "mall_qsr_400.scene3d.v1.json"
            scene = json.loads(scene_path.read_text(encoding="utf-8"))
            scene["fixtures"][0]["local_extents_m"][0] += 0.010  # +10 mm drift (> 2 mm)
            scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")

            rc, payload = _run_gauntlet_cli(a, s, st)
            self.assertNotEqual(rc, 0, "10 mm fixture dimension drift must fail closed!")
            codes = {v["code"] for v in payload["violations"]}
            self.assertIn("FIXTURE_DIMENSION_DRIFT", codes)

    def test_03_planted_math_random_in_studio_src_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="km10_10_rng_") as tmp:
            a, s, st = _copy_isolated_workspace(Path(tmp))
            bad_ts = st / "planted_nondeterministic_probe.ts"
            bad_ts.write_text(
                "export function badThermalNoise(): number { return Math.random() * 2.5; }\n",
                encoding="utf-8",
            )

            rc, payload = _run_gauntlet_cli(a, s, st)
            self.assertNotEqual(rc, 0, "Math.random() in studio src must fail closed!")
            codes = {v["code"] for v in payload["violations"]}
            self.assertIn("VALIDATE_VIZ_FAILED", codes)

    def test_04_planted_oem_trademarks_and_local_path_leak_fail_closed(self) -> None:
        for oem_token in ("Vulcan", "Rational", "Hobart", "McDonald"):
            with self.subTest(oem_token=oem_token):
                with tempfile.TemporaryDirectory(prefix=f"km10_10_oem_{oem_token}_") as tmp:
                    a, s, st = _copy_isolated_workspace(Path(tmp))
                    meta_path = a / "exemplars" / "fast_casual_1100" / "fast_casual_1100.site_metadata.json"
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    meta["planted_note"] = f"Tested {oem_token} prototype at /Users/dev/private/kitchen.glb"
                    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

                    rc, payload = _run_gauntlet_cli(a, s, st)
                    self.assertNotEqual(rc, 0, f"OEM token {oem_token} + /Users path must fail closed!")
                    codes = {v["code"] for v in payload["violations"]}
                    self.assertIn("OEM_BRAND_LEAK", codes)
                    self.assertIn("LOCAL_PATH_LEAK", codes)

    def test_05_planted_swept_volume_obstruction_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="km10_10_swept_") as tmp:
            a, s, st = _copy_isolated_workspace(Path(tmp))
            scene_path = a / "exemplars" / "fine_dining_950" / "fine_dining_950.scene3d.v1.json"
            scene = json.loads(scene_path.read_text(encoding="utf-8"))
            # Extend undercounter-garde-1 door swing north into sink-scullery-fd!
            for fx in scene["fixtures"]:
                if fx["fixture_id"] == "undercounter-garde-1":
                    fx["swept_volumes"][0]["aabb_world_m"]["max_m"][1] = 12.45
            scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")

            rc, payload = _run_gauntlet_cli(a, s, st)
            self.assertNotEqual(rc, 0, "Obstructed door swept volume must fail closed!")
            codes = {v["code"] for v in payload["violations"]}
            self.assertIn("SWEPT_VOLUME_OBSTRUCTED", codes)


if __name__ == "__main__":
    unittest.main()
