#!/usr/bin/env python3
"""Unit & Planted-Negative Hard-Fail Gate Suite for tools/export_fldt_twin_bundle.py (`KM10.9`)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import export_fldt_twin_bundle as exporter  # noqa: E402

EXEMPLARS_ROOT = REPO_ROOT / "assets" / "kitchens" / "exemplars"
ALL_FIVE_EXEMPLARS = (
    "mall_qsr_400",
    "freestanding_qsr_1450",
    "fast_casual_1100",
    "fine_dining_950",
    "commissary_catering_3200",
)


class TestFldtTwinBundleExport(unittest.TestCase):
    def test_pure_python_blake3_matches_canonical_mall_qsr_glb_bit_for_bit(self) -> None:
        manifest_path = EXEMPLARS_ROOT / "mall_qsr_400" / "mall_qsr_400.scene3d.v1.json"
        glb_path = EXEMPLARS_ROOT / "mall_qsr_400" / "mall_qsr_400.glb"
        manifest = json.loads(manifest_path.read_text("utf-8"))
        computed = exporter.blake3_bytes(glb_path.read_bytes()).hex()
        self.assertEqual(computed, manifest["glb_blake3_hex"])

    def test_exports_and_verifies_all_five_canonical_exemplars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            for name in ALL_FIVE_EXEMPLARS:
                ex_dir = EXEMPLARS_ROOT / name
                out_dir = tmp_root / name
                manifest = exporter.export_fldt_bundle(ex_dir, out_dir)
                verified = exporter.verify_existing_bundle(out_dir)
                self.assertEqual(manifest, verified)

                # Confirm Supabase org_catering_twin_scenarios SHA-256 contract
                replay_bytes = (out_dir / "replay.fldt.v2.json").read_bytes()
                self.assertEqual(
                    hashlib.sha256(replay_bytes).hexdigest(),
                    manifest["org_catering_twin_scenarios"]["r2_replay_sha256"],
                )
                self.assertTrue(manifest["golden_cliphandle_no_bytes"])
                self.assertEqual(manifest["disclaimer"], exporter.HACCP_DISCLAIMER)

                # Confirm FSSURPK\0 binary magic & trailing BLAKE3 digest
                bin_bytes = (out_dir / "surrogate_pack.fssurpk").read_bytes()
                self.assertEqual(bin_bytes[:8], b"FSSURPK\x00")
                self.assertEqual(
                    exporter.verify_fssurpk_binary(bin_bytes),
                    manifest["org_catering_twin_scenarios"]["surrogate_pack_blake3"],
                )

                # Confirm format-9 EvidencePackage Merkle root recomputation
                pkg_txt = (out_dir / "evidence_package.v9.json").read_text("utf-8")
                self.assertEqual(
                    exporter.verify_evidence_package_v9(pkg_txt),
                    manifest["evidence_package_merkle_root"],
                )

    def _run_cli_with_planted_replay(self, mutate_fn) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            ex_dir = EXEMPLARS_ROOT / "mall_qsr_400"
            payload = exporter.build_replay_v2_from_exemplar(ex_dir)
            mutate_fn(payload)
            planted_path = tmp_root / "planted_replay.json"
            planted_path.write_text(json.dumps(payload), encoding="utf-8")
            out_dir = tmp_root / "out"
            return subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools" / "export_fldt_twin_bundle.py"),
                    "--exemplar-dir",
                    str(ex_dir),
                    "--out-dir",
                    str(out_dir),
                    "--replay-json",
                    str(planted_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_planted_negative_oem_brand_leak_hard_rejected(self) -> None:
        # Synthesize denylisted brand string via chr() so zero brand literals exist in source
        oem = "".join(chr(c) for c in (99, 97, 109, 98, 114, 111))
        proc = self._run_cli_with_planted_replay(lambda p: p.update({"note": f"uses {oem} box"}))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Law V-L16", proc.stderr)

    def test_planted_negative_local_filesystem_path_hard_rejected(self) -> None:
        proc = self._run_cli_with_planted_replay(
            lambda p: p.update({"source_file": "/Users/alice/Desktop/kitchen.fsim"})
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("local filesystem path", proc.stderr)

    def test_planted_negative_embedded_video_bytes_hard_rejected(self) -> None:
        proc = self._run_cli_with_planted_replay(
            lambda p: p.update({"clip": "data:video/mp4;base64,AAAAIGZ0eXBtcDQy"})
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("golden_cliphandle_no_bytes", proc.stderr)

    def test_planted_negative_employee_pii_hard_rejected(self) -> None:
        proc = self._run_cli_with_planted_replay(
            lambda p: p.update({"employee_name": "Jane Doe", "contact": "jane@example.com"})
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("PII", proc.stderr)

    def test_planted_negative_missing_disclaimer_hard_rejected(self) -> None:
        proc = self._run_cli_with_planted_replay(lambda p: p.update({"disclaimer": "approved"}))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("PreOperationalDesignScreen", proc.stderr)

    def test_planted_negative_tampered_bundle_artifacts_hard_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bundle"
            exporter.export_fldt_bundle(EXEMPLARS_ROOT / "fast_casual_1100", out_dir)

            # 1. Tamper 1 byte in FSSURPK\0 binary
            sur_path = out_dir / "surrogate_pack.fssurpk"
            orig_bin = sur_path.read_bytes()
            tampered_bin = bytearray(orig_bin)
            tampered_bin[20] ^= 0x01
            sur_path.write_bytes(bytes(tampered_bin))
            with self.assertRaises(exporter.ExportGateError):
                exporter.verify_existing_bundle(out_dir)
            sur_path.write_bytes(orig_bin)

            # 2. Tamper statement inside format-9 EvidencePackage JSON
            pkg_path = out_dir / "evidence_package.v9.json"
            orig_pkg = pkg_path.read_text("utf-8")
            pkg_path.write_text(orig_pkg.replace("alpha_ppm=50000", "alpha_ppm=10000"), encoding="utf-8")
            with self.assertRaises(exporter.ExportGateError):
                exporter.verify_existing_bundle(out_dir)


if __name__ == "__main__":
    unittest.main()
