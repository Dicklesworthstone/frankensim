#!/usr/bin/env python3
"""Verify apps/instrument-explorer/tools/phrases/phrases.py consumes unified description.tsv files
with zero dependence on legacy per-note .performance cards and zero hardcoded SET_DOWN/CARD_ONSET
dicts (bead frankensim-rc-1109-root-3gc12.12.2)."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[2]
DESC_ROOT = REPO_ROOT / "data/instruments/descriptions"
PHRASES_SCRIPT = REPO_ROOT / "apps/instrument-explorer/tools/phrases/phrases.py"


class PhrasesUnifiedDescriptionTests(unittest.TestCase):
    def test_g3_cello_controls_reuse_the_stroke_and_delay_only_distance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            subprocess.run([sys.executable, "-IB", str(PHRASES_SCRIPT), str(DESC_ROOT), folder,
                            "--cello-motion", "all"], check=True, capture_output=True)
            pairs = [p for p in json.loads((root / "plan.json").read_text()).values() if p["kind"] == "bow-motion"]
            self.assertEqual(len(pairs), 20)
            self.assertEqual(len({p["native"] for p in pairs}), 4)
            self.assertEqual(len({p["control"] for p in pairs}), 20)
            jobs = (root / "jobs.txt").read_text().splitlines()
            for name in {p[key] for p in pairs for key in ("native", "control")}:
                self.assertEqual(sum(row.startswith(f"ensemble {name} ") for row in jobs), 1)
            for p in pairs:
                bow = p["bow_motion"]
                if bow["held"] == "lag":
                    speed, station = zip(*bow["sim"])
                    other_speed, delayed = zip(*bow["control"])
                    self.assertEqual(speed, other_speed)
                    self.assertEqual(station[:-36], delayed[36:])
                    self.assertNotEqual(station, delayed)

    def test_g3_whistle_rest_is_shared_at_the_same_breath_noise_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            subprocess.run([sys.executable, "-I", str(PHRASES_SCRIPT), str(DESC_ROOT), folder,
                            "--whistle-jet", "--clare-holes", "corrected"], check=True, capture_output=True)
            plan = json.loads((root / "plan.json").read_text())
            short, long = [plan["tin-whistle/pressure-change" + suffix] for suffix in ("", "-long")]
            self.assertEqual(short["rest"], long["rest"])
            self.assertEqual(short["entry_s"], long["entry_s"])
            self.assertIn("freezes the jet's history", long["how"])
            self.assertEqual((short["start_s"], long["start_s"]), (1.25, 0))
            a, b, rest = [(root / name).with_suffix(".performance").read_text().splitlines()
                          for name in (short["native"], long["native"], short["rest"])]
            self.assertEqual(a[:-4], b[:-4])
            self.assertEqual(a[:-5], rest[:-3])
            self.assertEqual(a[-2:], b[-2:])
            self.assertEqual(a[-2:], rest[-2:])
            self.assertNotEqual(a[-4:-2], b[-4:-2])
            self.assertIn("jet 90 0 3 0", a)
            self.assertTrue(any(line.startswith("jet_noise ") for line in a))
            self.assertEqual(sum(line.startswith("duct_node closed-hole ") and " matching series " in line
                                 for line in a), 4)

    def test_phrases_script_has_no_hardcoded_set_down_or_card_onset(self) -> None:
        text = PHRASES_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("SET_DOWN =", text)
        self.assertNotIn("CARD_ONSET =", text)

    def test_phrases_runs_from_unified_descriptions_alone_with_zero_legacy_cards(self) -> None:
        # Stage a descriptions tree containing ONLY unified description.tsv files (plus trumpet head/render.sh)
        # and ZERO legacy per-note .performance files!
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            staged_desc = root / "descriptions"
            for fam in ("violin", "viola", "cello", "double-bass", "tin-whistle", "pan-pipes", "voice",
                        "recorder", "organ", "flute"):
                dst = staged_desc / fam
                dst.mkdir(parents=True)
                shutil.copy2(DESC_ROOT / fam / "description.tsv", dst / "description.tsv")
            trumpet_dst = staged_desc / "trumpet"
            trumpet_dst.mkdir(parents=True)
            shutil.copy2(DESC_ROOT / "trumpet/trumpet-open.head", trumpet_dst / "trumpet-open.head")
            shutil.copy2(DESC_ROOT / "trumpet/render.sh", trumpet_dst / "render.sh")

            # Confirm zero legacy .performance files exist in staged_desc
            self.assertEqual(list(staged_desc.rglob("*.performance")), [])

            out_from_unified = root / "out-unified"
            out_from_repo = root / "out-repo"
            r1 = subprocess.run(
                [sys.executable, str(PHRASES_SCRIPT), str(staged_desc), str(out_from_unified)],
                capture_output=True,
                text=True,
                check=True,
            )
            r2 = subprocess.run(
                [sys.executable, str(PHRASES_SCRIPT), str(DESC_ROOT), str(out_from_repo)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(r1.stdout.strip(), "140 renders, 36 phrases")
            self.assertEqual(r2.stdout.strip(), "140 renders, 36 phrases")

            plan = json.loads((out_from_unified / "plan.json").read_text())
            for fam in ("flute", "pan-pipes"):
                pair = plan[f"{fam}/jet-angle"]
                moving, fixed = [(out_from_unified / pair[k]).with_suffix(".performance").read_text()
                                 for k in ("native", "fixed")]
                breath, tilt = moving.split("track\tangle\tjet-angle\n")
                self.assertEqual(breath, fixed.replace("tracks\t1\n", "tracks\t2\n"))
                self.assertNotIn("sample-clock", fixed)
                self.assertEqual(tilt.splitlines(), [
                    "initial\tangle-rad\t0e0", "events\t3",
                    "event\t4e-1\t2e-2\tangle-rad\t3e-2",
                    "event\t5.45e-1\t2e-2\tangle-rad\t-2e-2",
                    "event\t7.45e-1\t1e-2\tangle-rad\t0e0"])
            for fam in ("tin-whistle", "pan-pipes", "organ", "recorder", "flute"):
                pair = plan[f"{fam}/pressure-change"]
                def card(key):
                    return (out_from_unified / pair[key]).with_suffix(".performance").read_text()
                body, played = card("native").split("events\t")
                other, rest = card("rest").split("events\t")
                self.assertEqual(body, other)
                if fam != "recorder":
                    self.assertIn("jet 90 1e-6 3 0 sample-clock\n", body)
                    self.assertIn("same random draws", pair["how"])
                self.assertEqual(len(played.splitlines()) - 1, 2 * int(rest.splitlines()[0]))
                self.assertTrue(played.endswith(rest.split("\n", 1)[1]))

            short = plan["recorder/pressure-change"]
            long = plan["recorder/pressure-change-long"]
            self.assertNotIn("freezes the jet's history", long["how"])
            self.assertEqual(short["rest"], long["rest"])
            self.assertEqual(short["seq"], long["seq"])
            self.assertEqual(short["entry_s"], long["entry_s"])
            self.assertEqual((short["start_s"], long["start_s"]), (1.25, 0))
            self.assertEqual(long["seq"][0][1], .46)
            def records(phrase):
                return (out_from_unified / phrase["native"]).with_suffix(".performance").read_text().splitlines()
            a, b = records(short), records(long)
            self.assertEqual(a[:-4], b[:-4])
            self.assertEqual(a[-2:], b[-2:])
            self.assertNotEqual(a[-4:-2], b[-4:-2])
            self.assertIn("jet 90 0 3 0", a)
            self.assertTrue(any(line.startswith("jet_noise ") for line in a))

            notes = plan["tin-whistle/melody"]["notes"]
            # The first two beats have the same pressure events as the
            # comparison, but only the paired job opts into the new clock.
            paired = plan["tin-whistle/pressure-change"]["native"]
            self.assertNotEqual(paired, notes[0]["wav"])
            self.assertEqual(
                (out_from_unified / paired).with_suffix(".performance").read_text().replace(" sample-clock", ""),
                (out_from_unified / notes[0]["wav"]).with_suffix(".performance").read_text(),
            )
            self.assertEqual(len(notes), 15)
            self.assertEqual([i for i, n in enumerate(notes) if n.get("offset_s")], [1, 4, 9, 12, 14])
            for previous, beat in zip(notes, notes[1:]):
                if beat["note"] == previous["note"]:
                    self.assertEqual(beat["wav"], previous["wav"])
                    self.assertEqual(beat["offset_s"], previous["dur"])
                else:
                    self.assertNotEqual(beat["wav"], previous["wav"])

            files_u = sorted(p.relative_to(out_from_unified) for p in out_from_unified.rglob("*") if p.is_file())
            files_r = sorted(p.relative_to(out_from_repo) for p in out_from_repo.rglob("*") if p.is_file())
            self.assertEqual(files_u, files_r)
            self.assertGreaterEqual(len(files_u), 120)
            for rel in files_u:
                self.assertEqual(
                    (out_from_unified / rel).read_bytes(),
                    (out_from_repo / rel).read_bytes(),
                    f"phrases output diverged on {rel}",
                )


if __name__ == "__main__":
    unittest.main()
