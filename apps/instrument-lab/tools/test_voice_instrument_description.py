#!/usr/bin/env python3
"""Parity and unit tests for frankensim.voice-instrument-description.v1 (bead 3gc12.12.2)."""

from __future__ import annotations

import pathlib
import sys
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[2]
VOICE_DIR = REPO_ROOT / "data/instruments/descriptions/voice"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import voice_instrument_description as vid


class VoiceInstrumentDescriptionTests(unittest.TestCase):
    def test_voice_description_lowers_all_69_cards_byte_for_byte(self) -> None:
        desc = vid.VoiceInstrumentDescription.load(VOICE_DIR / "description.tsv")
        self.assertEqual(desc.family, "voice")
        self.assertEqual(len(desc.config_order), 69)
        self.assertEqual(len(desc.default_configs), 47)
        self.assertEqual(len(desc.tracts), 10)

        for cfg in desc.config_order:
            lowered = desc.lower_card(cfg)
            filename = desc.filename_for(cfg)
            committed = (VOICE_DIR / filename).read_text(encoding="utf-8")
            self.assertEqual(
                lowered,
                committed,
                f"voice/{filename} lowered text diverged from committed card",
            )

    def test_non_si_pressure_conversion_and_refusals(self) -> None:
        raw = (VOICE_DIR / "description.tsv").read_text(encoding="utf-8")
        converted = raw.replace("preset.full_scale_pa_1.full_scale_pa\t8.0\tPa", "preset.full_scale_pa_1.full_scale_pa\t0.008\tkPa")
        desc = vid.VoiceInstrumentDescription.parse(converted)
        card = desc.lower_card("story2008-a-C3")
        self.assertIn("\nfull_scale_pa 8\n", card)

        with self.assertRaises(KeyError):
            desc.lower_card("missing-vowel")

        bad = raw.replace("preset.full_scale_pa_1.full_scale_pa\t8.0\tPa", "preset.full_scale_pa_1.full_scale_pa\t8.0\tHz")
        with self.assertRaisesRegex(ValueError, "incompatible unit"):
            vid.VoiceInstrumentDescription.parse(bad)


if __name__ == "__main__":
    unittest.main()
