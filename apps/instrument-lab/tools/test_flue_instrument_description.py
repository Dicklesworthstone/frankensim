#!/usr/bin/env python3
"""Parity and unit tests for frankensim.flue-instrument-description.v1 (bead 3gc12.12.2)."""

from __future__ import annotations

import csv
import pathlib
import sys
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[2]
DESC_ROOT = REPO_ROOT / "data/instruments/descriptions"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import flue_instrument_description as fid
from wind_phrase import jet_angle, return_ramp, wind_phrase


class FlueInstrumentDescriptionTests(unittest.TestCase):
    def test_g3_recorder_return_retraces_pressure_without_restarting_the_bore(self):
        desc = fid.FlueInstrumentDescription.load(DESC_ROOT / "recorder/description.tsv")
        for note in ("f1", "a1", "bb1", "b1"):
            source = desc.lower_card(f"recorder-{note}-crescendo")
            before, after = source.splitlines(), return_ramp(source).splitlines()
            # The only body changes are the audio span and the control clock budget.
            self.assertEqual([s for s in before[:-4] if not s.startswith(("output ", "controls "))],
                             [s for s in after[:-5] if not s.startswith(("output ", "controls "))])
            self.assertIn("output 623904 5 1000000", after)
            self.assertIn("controls 12998 100000", after)
            self.assertEqual(after[-5:], ["events\t4", *before[-3:-1],
                                          "event\t6.5e0\t5.998e0\tpressure-pa\t3e0",
                                          "event\t1.2498e1\t1.05e-2\tpressure-pa\t0e0"])
        with self.assertRaisesRegex(ValueError, "crescendo"):
            return_ramp(desc.lower_card("recorder-bb1-held"))
        with self.assertRaisesRegex(ValueError, "finite pressure"):
            return_ramp(source.replace("pressure-pa\t6e2", "pressure-pa\tNaN"))

    def test_g3_measured_wall_preserves_the_fingering_chart_and_loss_paths(self):
        geometry = DESC_ROOT.parent / "geometry/tinwhistle-clare-d-davies2006"
        whistle = fid.FlueInstrumentDescription.load(DESC_ROOT / "tin-whistle/description.tsv")
        with (geometry / "fingerings.tsv").open() as stream:
            next(stream)
            chart = list(csv.DictReader(stream, delimiter="\t"))
        for fingering in chart[:8]:
            stem = f"tin-whistle-{fingering['fingering']}-fletcher-spreading-borrowed-offset-re700"
            card = whistle.lower_card(stem, clare_dimensions=geometry / "dimensions.tsv")
            rows = [s.split() for s in card.splitlines()]
            nodes = [r[1:] for r in rows if r[0] == "duct_node"]
            edges = [r[1:] for r in rows if r[0] == "duct_section"]
            losses = [edges[int(r[1])] for r in rows if r[0] == "loss_section"]
            holes = [int(n) for n in fingering["open_holes"].split(",") if n != "-"]
            self.assertEqual([float(r[2]) for r in rows if r[0] == "outlet"],
                             [-[.0377, .0627, .0812, .1042, .1273, .147][n - 1] for n in reversed(holes)])
            self.assertEqual(len(nodes), 10 + len(holes))
            self.assertEqual(len(edges), len(nodes) - 1)
            self.assertEqual(sum(n[0] == "closed-hole" and float(n[2]) == .0003 for n in nodes), 6 - len(holes))
            self.assertEqual(sum(float(e[2]) == .0003 for e in edges), len(holes))
            self.assertEqual(len(losses), 7)
            self.assertTrue(all(float(e[3]) == .0061 for e in losses))
            self.assertEqual(losses[-1][1], str(len(nodes) - 1))
            corrected = whistle.lower_card(stem, clare_dimensions=geometry / "dimensions.tsv",
                                           correct_closed_holes=True)
            self.assertEqual(corrected.splitlines(), [
                line + (" matching series 0.0061000" if line.startswith("duct_node closed-hole ") else "")
                for line in card.splitlines()])
            centred = whistle.lower_card(f"tin-whistle-{fingering['fingering']}",
                                         clare_dimensions=geometry / "dimensions.tsv")
            self.assertEqual([s for s in centred.splitlines() if s.startswith("duct_")],
                             [s for s in card.splitlines() if s.startswith("duct_")])

    def test_g3_jet_turns_preserve_initial_tilt_and_budget_both_tracks(self):
        card = (DESC_ROOT / "flute/flute-d4-forced-jet-momentum-jet-noise-re700.performance").read_text()
        card = card.replace("0.00029 0 0\n", "0.00029 -0.01 0\n")
        moved = jet_angle(card, [(0.4, 0.02, 0.03)])
        self.assertIn("controls 5000 100000\n", moved)
        self.assertIn("initial\tangle-rad\t-1e-2\n", moved)
        for turns in [[], [(0, .1, float("nan"))], [(.4, .1, 1.6)], [(2.45, .1, 0)],
                      [(.4, .2, .01), (.5, .1, .02)]]:
            with self.subTest(turns=turns), self.assertRaises(ValueError):
                jet_angle(card, turns)
        with self.assertRaises(ValueError):
            jet_angle(moved, [(.4, .02, .03)])
        with self.assertRaises(ValueError):
            jet_angle((DESC_ROOT / "tin-whistle/tin-whistle-fs5.performance").read_text(), [(.4, .02, .03)])

    def test_g3_pressure_break_keeps_attack_shape_and_native_clock(self):
        organ = fid.FlueInstrumentDescription.load(DESC_ROOT / "organ/description.tsv")
        base = organ.lower_card("organ-principal-short")
        self.assertEqual(wind_phrase(base, [(0, 2.2)]), base)
        pair = wind_phrase(base, [(0, .46), (.5, .96)])
        rest = wind_phrase(base, [(.5, .96)])
        self.assertEqual(pair.split("events\t")[0], base.split("events\t")[0])
        self.assertEqual(pair.splitlines()[-3:], rest.splitlines()[-3:])
        self.assertEqual(pair.splitlines()[-3:], [
            "event\t5e-1\t9e-3\tpressure-pa\t1.25e2",
            "event\t5.09e-1\t3.6e-2\tpressure-pa\t3.6e2",
            "event\t9.6e-1\t1.05e-2\tpressure-pa\t0e0",
        ])
        reed = (DESC_ROOT / "clarinet/performances/BbClar.mf.D3.performance").read_text()
        self.assertEqual(wind_phrase(reed, [(.115, 2.45)]), reed)
        self.assertEqual(wind_phrase(reed, [(1, 2.45)]).split("events\t")[0], reed.split("events\t")[0])

    def test_pressure_break_refuses_truncation_overlap_and_nonfinite_times(self):
        card = (DESC_ROOT / "organ/organ-principal-short.performance").read_text()
        for breaths in ([], [(0, .04)], [(0, .46), (.47, .96)], [(0, 2.5)], [(float("nan"), 1)]):
            with self.subTest(breaths=breaths), self.assertRaises(ValueError):
                wind_phrase(card, breaths)
        with self.assertRaises(ValueError):
            wind_phrase(card, [(0, .46)], duration_s=.47)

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
