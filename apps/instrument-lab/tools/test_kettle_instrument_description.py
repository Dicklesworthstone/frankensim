#!/usr/bin/env python3
"""Parity and unit tests for frankensim.kettle-instrument-description.v1 (bead 3gc12.12.2)."""

from __future__ import annotations

import pathlib
import sys
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[2]
TIMPANI_DIR = REPO_ROOT / "data/instruments/descriptions/timpani"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import kettle_instrument_description as kid


class KettleInstrumentDescriptionTests(unittest.TestCase):
    def test_timpani_description_lowers_timpani_2b_byte_for_byte(self) -> None:
        desc = kid.KettleInstrumentDescription.load(TIMPANI_DIR / "description.tsv")
        self.assertEqual(desc.family, "timpani")
        self.assertEqual(desc.config_order, ["timpani-2b"])

        lowered = desc.lower_card("timpani-2b")
        committed = (TIMPANI_DIR / "timpani-2b.fsk").read_text(encoding="utf-8")
        self.assertEqual(lowered, committed)

    def test_non_si_khz_conversion_and_refusals(self) -> None:
        raw = (TIMPANI_DIR / "description.tsv").read_text(encoding="utf-8")
        converted = raw.replace(
            "default.air_maximum_hz\t1500\tHz",
            "default.air_maximum_hz\t1.5\tkHz",
        ).replace(
            "default.rate_hz\t288000\tHz",
            "default.rate_hz\t288\tkHz",
        )
        desc = kid.KettleInstrumentDescription.parse(converted)
        self.assertEqual(
            desc.lower_card("timpani-2b"),
            (TIMPANI_DIR / "timpani-2b.fsk").read_text(encoding="utf-8"),
        )

        with self.assertRaises(KeyError):
            desc.lower_card("missing-drum")

        bad = raw.replace("default.rate_hz\t288000\tHz", "default.rate_hz\t288000\tm")
        with self.assertRaisesRegex(ValueError, "incompatible unit"):
            kid.KettleInstrumentDescription.parse(bad)


if __name__ == "__main__":
    unittest.main()
