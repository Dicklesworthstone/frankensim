#!/usr/bin/env python3
"""Regression tests for double-reed description lowering (bassoon, oboe) and zero shell dispatch (bead 3gc12.12.2)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DESC_ROOT = REPO / "data/instruments/descriptions"
LOWER_PY = DESC_ROOT / "lower_reed_performance.py"


class DoubleReedDescriptionTests(unittest.TestCase):
    def _lower(self, desc_rel: str, out: Path, notes_csv: str | None = None) -> None:
        cmd = [sys.executable, "-I", str(LOWER_PY), str(DESC_ROOT / desc_rel), str(out)]
        if notes_csv is not None:
            cmd.append(notes_csv)
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")

    def test_bassoon_lowers_staple_recovery_line_ladder_and_per_note_pressures_directly(self) -> None:
        render_sh = (DESC_ROOT / "bassoon/render.sh").read_text(encoding="utf-8")
        self.assertNotIn("case ", render_sh)
        self.assertNotIn("text.replace", render_sh)

        expected_pressures = {
            "D2": "1.961e3",
            "F2": "2e3",
            "G2": "2.05e3",
            "A2": "2.1e3",
            "Bb2": "2.15e3",
            "C3": "2.2e3",
            "D3": "2.3e3",
            "E3": "2.4e3",
            "F3": "2.5e3",
            "Bb3": "2.6e3",
            "C5": "3.8e3",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._lower("bassoon/description.tsv", out, "d2,f2,g2,a2,bb2,c3,d3,e3,f3,bb3,c5")
            for note, p_exp in expected_pressures.items():
                text = (out / f"Bassoon.mf.{note}.performance").read_text(encoding="utf-8")
                self.assertIn("\nstaple_recovery 0.75 2.8e-5\nbaffled_outlet ", text, note)
                self.assertIn("\nline_ladder 1e-6 131072\ncompile_limits ", text, note)
                self.assertIn(f"\tpressure-pa\t{p_exp}\n", text, note)

    def test_oboe_conservatoire_lowers_staple_contraction_eb6_reed_and_pressures_directly(self) -> None:
        render_sh = (DESC_ROOT / "oboe/render.sh").read_text(encoding="utf-8")
        self.assertNotIn("case ", render_sh)
        self.assertNotIn("text.replace", render_sh)

        expected_pressures = {
            "Db4": "5.908e3",
            "D4": "6.178e3",
            "F4": "6.865e3",
            "Bb4": "7.551e3",
            "D5": "8.041e3",
            "G5": "1.0689e4",
            "Ab5": "1.0983e4",
            "Eb6": "1.14e4",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._lower("oboe/description-conservatoire-v1.tsv", out, "db4,d4,f4,bb4,d5,g5,ab5,eb6")
            for note, p_exp in expected_pressures.items():
                text = (out / f"Oboe.ff.{note}.performance").read_text(encoding="utf-8")
                self.assertIn(f"\tpressure-pa\t{p_exp}\n", text, note)
                if note == "Eb6":
                    self.assertIn("reed 0.00024 0.0056 16800 7.20e-6 2950 0.16\n", text)
                    self.assertIn("\nstaple_recovery 0.8 4.0e-6\nbaffled_outlet ", text)
                    self.assertNotIn("\ncontraction ", text)
                else:
                    self.assertIn("reed 0.00036 0.0056 14894 9.61e-6 2297 0.145\n", text)
                    self.assertIn("\nstaple_recovery 0.8 4.0e-6\ncontraction 0.611\nbaffled_outlet ", text, note)

    def test_clarinet_remains_byte_identical_across_all_24_cards_and_index(self) -> None:
        committed = DESC_ROOT / "clarinet/performances"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._lower("clarinet/description.tsv", out)
            expected_files = sorted(p.name for p in committed.glob("*.performance")) + ["index.tsv"]
            self.assertEqual(len(expected_files), 25)
            for fname in expected_files:
                self.assertEqual(
                    (out / fname).read_bytes(),
                    (committed / fname).read_bytes(),
                    f"clarinet {fname} drifted",
                )


if __name__ == "__main__":
    unittest.main()
