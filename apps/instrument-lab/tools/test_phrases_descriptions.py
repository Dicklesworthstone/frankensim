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
            self.assertEqual(r1.stdout.strip(), "130 renders, 31 phrases")
            self.assertEqual(r2.stdout.strip(), "130 renders, 31 phrases")

            plan = json.loads((out_from_unified / "plan.json").read_text())
            for fam in ("tin-whistle", "pan-pipes", "organ", "recorder", "flute"):
                pair = plan[f"{fam}/pressure-change"]
                def card(key):
                    return (out_from_unified / pair[key]).with_suffix(".performance").read_text()
                body, played = card("native").split("events\t")
                other, rest = card("rest").split("events\t")
                self.assertEqual(body, other)
                self.assertEqual(len(played.splitlines()) - 1, 2 * int(rest.splitlines()[0]))
                self.assertTrue(played.endswith(rest.split("\n", 1)[1]))

            notes = plan["tin-whistle/melody"]["notes"]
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
