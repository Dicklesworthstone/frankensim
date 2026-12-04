#!/usr/bin/env python3
"""Tests that data/instruments/provenance-table.json publishes cleanly into Instrument Explorer site data."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parents[2]
sys.path.insert(0, str(TOOLS_DIR))

import build as explorer_build  # noqa: E402


class ProvenanceSiteDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = explorer_build.load_provenance_table("HEAD", worktree_overlay=True)
        cls.beads_by_id = explorer_build.load_all_beads_index()
        cls.site_doc = explorer_build.build_provenance_site_doc(cls.table, cls.beads_by_id)

    def test_all_entries_and_specimen_mismatches_map_to_explorer_families(self) -> None:
        from_git = explorer_build.load_provenance_table("HEAD", worktree_overlay=False)
        self.assertEqual(from_git, self.table)
        self.assertEqual(self.site_doc["schema"], "frankensim.instrument-provenance-table.v1")
        self.assertGreaterEqual(len(self.site_doc["entries"]), 20)
        self.assertEqual(len(self.site_doc["specimen_mismatches"]), 6)

        for entry in self.site_doc["entries"]:
            self.assertTrue(
                entry["explorer_families"],
                f"provenance entry {entry['instrument']}:{entry['parameter']} did not map to any explorer family",
            )
            if entry["provenance_class"] in explorer_build.NON_MEASURED_PROVENANCE_CLASSES:
                bead_id = entry.get("replacement_bead") or ""
                self.assertTrue(
                    bead_id.startswith("frankensim-"),
                    f"non-measured row {entry['instrument']}:{entry['parameter']} ({entry['provenance_class']}) missing replacement bead",
                )
            if entry.get("replacement_bead"):
                self.assertIn(
                    entry.get("replacement_bead_status"),
                    {"open", "in_progress", "closed", "blocked"},
                    f"replacement bead {entry['replacement_bead']} did not resolve live status",
                )

        for mismatch in self.site_doc["specimen_mismatches"]:
            self.assertTrue(
                mismatch["explorer_families"],
                f"specimen mismatch {mismatch['family']} did not map to any explorer family",
            )
            self.assertTrue(
                (mismatch.get("tracking_bead") or "").startswith("frankensim-"),
                f"specimen mismatch {mismatch['family']} missing tracking bead",
            )
            self.assertIn(
                mismatch.get("tracking_bead_status"),
                {"open", "in_progress", "closed", "blocked"},
                f"tracking bead {mismatch['tracking_bead']} did not resolve live status",
            )

    def test_per_family_provenance_covers_key_instruments_and_mismatches(self) -> None:
        expected_mismatches = {
            "piano": "Steinway Model B",
            "guitar": "Raimundo",
            "horn": "Modern orchestral French horn",
            "kit": "Salamander Drumkit",
            "snare": "Salamander Drumkit",
            "timpani": "VCSL Timpani 2B",
            "voice": "Story (2008)",
        }
        for fid, expected_recorded in expected_mismatches.items():
            prov = explorer_build.provenance_for(self.table, fid, self.beads_by_id)
            self.assertIsNotNone(prov["specimen_mismatch"], f"missing specimen mismatch for {fid}")
            self.assertIn(expected_recorded, prov["specimen_mismatch"]["recorded_specimen"])
            self.assertTrue((REPO / prov["specimen_mismatch"]["unknowns_path"]).is_file())

        for fid in ("piano", "kit", "snare", "voice", "cello", "viola", "timpani"):
            prov = explorer_build.provenance_for(self.table, fid, self.beads_by_id)
            self.assertGreater(len(prov["entries"]), 0, f"expected provenance entries for {fid}")
            self.assertEqual(sum(prov["counts"].values()), len(prov["entries"]))
            self.assertIn(fid, self.site_doc["by_family"])

        snare_params = {e["parameter"] for e in explorer_build.provenance_for(self.table, "snare", self.beads_by_id)["entries"]}
        kit_params = {e["parameter"] for e in explorer_build.provenance_for(self.table, "kit", self.beads_by_id)["entries"]}
        for cymbal_param in explorer_build.SNARE_EXCLUDED_KIT_PARAMETERS:
            self.assertNotIn(cymbal_param, snare_params)
            self.assertIn(cymbal_param, kit_params)

    def test_site_doc_serializes_cleanly_without_host_paths(self) -> None:
        encoded = json.dumps(self.site_doc, separators=(",", ":"))
        for forbidden in ("/Users/", "/home/ubuntu/", "/data/tmp/"):
            self.assertNotIn(forbidden, encoded)

    def test_main_writes_provenance_and_family_site_json_end_to_end(self) -> None:
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mirror = tmp_path / "mirror"
            (mirror / "analysis").mkdir(parents=True)
            phrases = tmp_path / "phrases"
            phrases.mkdir(parents=True)
            (phrases / "phrases.json").write_text('{"phrases": []}', encoding="utf-8")
            out = tmp_path / "site"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "build.py"),
                    "--mirror",
                    str(mirror),
                    "--phrases",
                    str(phrases),
                    "--out",
                    str(out),
                    "--ref",
                    "HEAD",
                    "--worktree-overlay",
                    "--jobs",
                    "2",
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"build.py failed:\n{proc.stdout}\n{proc.stderr}")

            prov_path = out / "provenance.json"
            self.assertTrue(prov_path.is_file(), "site/provenance.json not written")
            prov_doc = json.loads(prov_path.read_text(encoding="utf-8"))
            self.assertEqual(prov_doc["schema"], "frankensim.instrument-provenance-table.v1")
            self.assertEqual(len(prov_doc["specimen_mismatches"]), 6)
            self.assertGreaterEqual(len(prov_doc["entries"]), 20)

            idx_doc = json.loads((out / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(idx_doc["totals"]["provenance_entries"], len(prov_doc["entries"]))
            self.assertEqual(idx_doc["totals"]["specimen_mismatches"], 6)
            self.assertGreaterEqual(idx_doc["totals"]["provenance_bead_linked"], 10)

            for fid in ("piano", "kit", "snare", "voice", "cello", "viola", "timpani", "guitar", "horn"):
                fam_doc = json.loads((out / "family" / f"{fid}.json").read_text(encoding="utf-8"))
                self.assertIn("provenance", fam_doc)
                self.assertTrue(
                    fam_doc["provenance"]["entries"] or fam_doc["provenance"]["specimen_mismatch"],
                    f"family/{fid}.json has empty provenance",
                )


if __name__ == "__main__":
    unittest.main()
