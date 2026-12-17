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


class ReedMachineTests(unittest.TestCase):
    def test_g2_all_static_readings_keep_their_reed_position_and_pressure(self) -> None:
        flow, force = explorer_build.clarinet_machines("HEAD")
        curves = {group["psi_mm"]: group["flows"] for group in flow["curves"]}
        self.assertEqual(len(curves), 7)
        raw = explorer_build.git("show", "HEAD:" + flow["source"]).decode()
        rows = explorer_build.tsv_rows(raw)
        samples = {(float(r["psi_mm"]), r["reed"], float(r["x_value"])): float(r["y_value"])
                   for r in rows if r["figure"] == "4.12"}
        self.assertEqual(len(samples), 1931)
        for position, group in curves.items():
            self.assertEqual(set(group), {"R02", "R05", "R06", "R07"})
            for reed, values in group.items():
                self.assertEqual(values, [samples.get((position, reed, i / 5)) for i in range(71)])
        self.assertEqual(curves[1.750]["R02"][13], 321.39)
        for key, quantity, count in [("area", "aeraulic_section", 471), ("left", "tip_deflection_left_sensor", 478),
                                     ("right", "tip_deflection_right_sensor", 482)]:
            observed = {(float(r["psi_mm"]), float(r["x_value"])): float(r["y_value"]) for r in rows
                        if r["reed"] == "average-40-break-in" and r["y_quantity"] == quantity}
            self.assertEqual(len(observed), count)
            for group in flow["curves"]:
                self.assertEqual(group["means"][key], [observed.get((group["psi_mm"], i / 5)) for i in range(71)])
        self.assertIsNone(flow["curves"][0]["means"]["area"][0])  # Clipped by the figure boundary.
        self.assertEqual(force["stats"][0]["values"], [[12.21, 0.18], [12.18, 0.71]])
        self.assertEqual(force["stats"][1]["values"], [[3.05, 0.06], [3.36, 0.26]])

    def test_g3_pressure_gaps_never_move_adjacent_readings(self) -> None:
        flow = explorer_build.clarinet_machines("HEAD")[0]
        rows = explorer_build.tsv_rows(explorer_build.git("show", "HEAD:" + flow["source"]).decode())
        self.assertEqual(explorer_build.m30_curves(rows[::-1]), flow["curves"])
        index = next(i for i, row in enumerate(rows) if row["figure"] == "4.12" and row["reed"] == "R02"
                     and float(row["psi_mm"]) == 1.75 and float(row["x_value"]) == 2.6)
        peak = rows.pop(index)
        gap = explorer_build.m30_curves(rows)[0]["flows"]["R02"]
        self.assertEqual(gap[12:15], [321.3, None, 320.08])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            explorer_build.m30_curves(rows + [peak, peak])
        for bad in (dict(x_unit="Pa"), dict(y_unit="m3/s"), dict(x_value="2.61"), dict(y_value="nan")):
            with self.assertRaises(ValueError):
                explorer_build.m30_curves(rows + [dict(peak, **bad)])


class BowForceTests(unittest.TestCase):
    def test_g2_machine_limits_keep_both_e_strings_and_disconnected_points(self) -> None:
        sweeps = explorer_build.bowed_sweeps("HEAD", "violin")
        series, = [s["series"] for s in sweeps if "series" in s]
        path = "data/instruments/descriptions/violin/schoonderwaldt2008-monochord-limits.tsv"
        limits = explorer_build.tsv_rows(explorer_build.git_show("HEAD", path).decode())
        self.assertEqual(len(series), 9)
        self.assertEqual(len({(s["label"], s["beta"]) for s in series}), 9)
        for s in series:
            points = s["points"]
            target, = [r for r in limits if r["card"] == points[0]["card"] and r["beta"] == s["beta"]]
            self.assertEqual(len(points), 49)
            hits = [p["force_n"] for p in points if p["slip_match"]]
            self.assertEqual(len(hits), int(target["helmholtz_points"]))
            self.assertAlmostEqual(hits[0], float(target["model_lowest_helmholtz_n"]), places=6)
            self.assertAlmostEqual(hits[-1], float(target["model_highest_helmholtz_n"]), places=5)
        # The D fit at 1/16 propagates 0.04 mN through 1/β² and 8 mN through 1/β.
        d = next(s for s in series if s["beta"] == "1/16" and s["points"][0]["card"].endswith("-D"))
        self.assertAlmostEqual(d["low_se"], 0.01024)
        self.assertAlmostEqual(d["high_se"], 0.128)
        self.assertTrue(any(p["cls"] == "playable" and not p["slip_match"] for p in d["points"]))

    def test_g3_force_order_is_irrelevant_but_a_missing_run_cannot_shift_the_slider(self) -> None:
        series, = [s["series"] for s in explorer_build.bowed_sweeps("HEAD", "violin") if "series" in s]
        rows = [p for s in series for p in s["points"]]
        self.assertEqual(explorer_build.monochord_series("HEAD", rows[::-1]), series)
        with self.assertRaisesRegex(ValueError, "force ladder"):
            explorer_build.monochord_series("HEAD", rows[1:])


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
        import importlib.util
        import math
        import struct
        import subprocess
        import tempfile
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mirror = tmp_path / "mirror"
            (mirror / "analysis").mkdir(parents=True)
            # G3 is requested in each case. A middle-second check alone misses the late jump.
            violin = mirror / "renders" / "violin-assembled"
            violin.mkdir(parents=True)
            for name, pitches in [("steady", [196] * 4), ("late", [196, 196, 196, 535]), ("silent", [0] * 4)]:
                with wave.open(str(violin / f"{name}.wav"), "wb") as wav:
                    wav.setparams((1, 2, 48000, 0, "NONE", ""))
                    for hz in pitches:
                        samples = (round(16000 * math.sin(math.tau * hz * i / 48000)) for i in range(24000))
                        wav.writeframes(struct.pack("<24000h", *samples))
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

            clarinet = json.loads((out / "family" / "clarinet.json").read_text())["evidence"]
            self.assertEqual([e for e in clarinet if e["kind"].startswith("reed-")],
                             explorer_build.clarinet_machines("HEAD"))
            sax = json.loads((out / "family" / "saxophone.json").read_text())["evidence"]
            tenor, = [e for e in sax if e["kind"] == "tenor-area"]
            self.assertEqual([(a["area_m2"], a["spread"]) for a in tenor["areas"]],
                             [(3.37e-4, .015), (3.08e-4, .01), (2.9e-4, .03), (2.94e-4, .014)])
            for fid, expected in [("recorder", {"X-Rc1"}), ("violin", {"M-VN-QP1", "X-Bw0"}),
                                  ("saxophone", {"M-SX-QP1"}), ("piano", set())]:
                milestones = json.loads((out / "family" / f"{fid}.json").read_text())["milestones"]
                self.assertEqual({g["gate"] for m in milestones for g in m.get("machine_gaps", [])}, expected)

            cards = json.loads((out / "family" / "violin.json").read_text(encoding="utf-8"))["extras"]
            clips = {card["id"]: card for card in cards}
            for name in ("steady", "late", "silent"):
                self.assertIn("synthetic", clips[name]["era"])
                self.assertNotIn("Cannone", clips[name]["era"])
            self.assertIn("pitch unavailable", clips["silent"]["title"])
            if importlib.util.find_spec("numpy"):
                self.assertIn("196.0 Hz", clips["steady"]["title"])
                self.assertIn("off pitch", clips["late"]["title"])
                self.assertIn("535.0 Hz", clips["late"]["era"])
            else:
                self.assertIn("pitch unavailable", clips["steady"]["title"])
                self.assertIn("pitch unavailable", clips["late"]["title"])

            for fid in ("piano", "kit", "snare", "voice", "cello", "viola", "timpani", "guitar", "horn"):
                fam_doc = json.loads((out / "family" / f"{fid}.json").read_text(encoding="utf-8"))
                self.assertIn("provenance", fam_doc)
                self.assertTrue(
                    fam_doc["provenance"]["entries"] or fam_doc["provenance"]["specimen_mismatch"],
                    f"family/{fid}.json has empty provenance",
                )


if __name__ == "__main__":
    unittest.main()
