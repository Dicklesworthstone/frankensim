#!/usr/bin/env python3
"""Parity and unit tests for frankensim.flue-instrument-description.v1 (bead 3gc12.12.2)."""

from __future__ import annotations

import pathlib
import sys
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[2]
DESC_ROOT = REPO_ROOT / "data/instruments/descriptions"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import flue_instrument_description as fid


class FlueInstrumentDescriptionTests(unittest.TestCase):
    def test_all_5_flue_families_lower_all_81_cards_byte_for_byte(self) -> None:
        expected = {
            "organ": 5,
            "recorder": 14,
            "pan-pipes": 17,
            "flute": 18,
            "tin-whistle": 27,
        }
        total = 0
        for family, count in expected.items():
            fam_dir = DESC_ROOT / family
            desc = fid.FlueInstrumentDescription.load(fam_dir / "description.tsv")
            self.assertEqual(desc.family, family)
            self.assertEqual(len(desc.config_order), count, f"{family} config count")
            for cfg in desc.config_order:
                lowered = desc.lower_card(cfg)
                filename = desc.filename_for(cfg)
                committed = (fam_dir / filename).read_text(encoding="utf-8")
                self.assertEqual(
                    lowered,
                    committed,
                    f"{family}/{filename} lowered text diverged from committed card",
                )
                total += 1
        self.assertEqual(total, 81)

    def test_seed_override_non_si_units_and_refusals(self) -> None:
        raw = (DESC_ROOT / "organ/description.tsv").read_text(encoding="utf-8")
        converted = raw.replace(
            "default.wave_memory_bytes\t67108864\tB",
            "default.wave_memory_bytes\t64\tMiB",
        ).replace(
            "default.gesture.control_rate_hz\t1000\tHz",
            "default.gesture.control_rate_hz\t1\tkHz",
        )
        desc = fid.FlueInstrumentDescription.parse(converted)
        base_card = desc.lower_card("organ-principal-rise")
        ref_card = (DESC_ROOT / "organ/organ-principal-rise.performance").read_text(encoding="utf-8")
        self.assertEqual(base_card, ref_card)

        seeded = desc.lower_card("organ-principal-rise", seed=17)
        self.assertIn("\njet 90 1e-6 17 0\n", seeded)
        self.assertEqual(seeded.replace("\njet 90 1e-6 17 0\n", "\njet 90 1e-6 3 0\n"), ref_card)

        with self.assertRaises(KeyError):
            desc.lower_card("missing-config")

        bad_unit = raw.replace(
            "default.wave_memory_bytes\t67108864\tB",
            "default.wave_memory_bytes\t67108864\tHz",
        )
        with self.assertRaisesRegex(ValueError, "incompatible unit"):
            fid.FlueInstrumentDescription.parse(bad_unit)


if __name__ == "__main__":
    unittest.main()
