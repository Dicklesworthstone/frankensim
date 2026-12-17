#!/usr/bin/env python3
"""Parity and unit tests for frankensim.voice-instrument-description.v1 (bead 3gc12.12.2)."""

from __future__ import annotations

import io
import pathlib
import sys
import unittest
from contextlib import redirect_stdout

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[2]
VOICE_DIR = REPO_ROOT / "data/instruments/descriptions/voice"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import voice_instrument_description as vid


class VoiceInstrumentDescriptionTests(unittest.TestCase):
    def test_g3_vowel_return_uses_one_fold_and_only_the_rigs_measured_tract(self):
        path = VOICE_DIR / "description.tsv"
        desc = vid.VoiceInstrumentDescription.load(path)
        base, rig = "dvtd-s1-ala-C3-vcv", "dvtd-s1-11-bass-s-rig-1003mW-stevens"
        with redirect_stdout(io.StringIO()) as out:
            vid.main([str(path), "--config", base, "--via-tract", rig,
                      "--move-s", ".35", ".45", ".55", ".65", "--steps-per-move", "2"])
        rows = out.getvalue().splitlines()
        held = desc.tract_phrase(base).splitlines()
        self.assertEqual([r for r in rows if not r.startswith(("# Via ", "keyframe", "tract_move ", "fricative_noise "))],
                         held)
        self.assertEqual([r for r in rows if r.startswith("tract_move ")],
                         ["tract_move 0.35 0.45 via 2", "tract_move 0.55 0.65 card 2"])
        self.assertEqual([r.removeprefix("keyframe_section via ") for r in rows if r.startswith("keyframe_section ")],
                         [r.removeprefix("section ") for r in desc.lower_card(rig).splitlines() if r.startswith("section ")])
        # Vowel sections 80 and 86 land in /s/ sections 84 and 90. Vowel
        # section 84 has the largest area downstream of the constriction.
        self.assertEqual([r for r in rows if r.startswith("fricative_noise ")], ["fricative_noise 1 80 84 stevens 86"])
        self.assertFalse(any(r.startswith(("glottal_orifice ", "subglottal_tube ", "fold_tension ")) for r in rows))
        shared = ("fold ", "ambient ", "tract_wall ", "section ", "jet_noise ", "microphone ", "subglottal ")
        self.assertEqual([r for r in rows if r.startswith(shared)],
                         [r for r in desc.lower_card(base).splitlines() if r.startswith(shared)])

    def test_g3_pressure_change_is_independent_of_tract_motion(self):
        desc = vid.VoiceInstrumentDescription.load(VOICE_DIR / "description.tsv")
        base = "dvtd-s1-ala-C3-vcv"
        motion = dict(via="dvtd-s1-la-C3-word", move_s=(.35, .45, .55, .65), steps=2)
        steady = desc.tract_phrase(base, **motion)
        changed = desc.tract_phrase(base, pressure=[(0, 0), (.15, 400), (.95, 400), (1.05, 0)], **motion)
        self.assertEqual(changed, steady.replace("489.687", "400"))
        self.assertNotIn("fricative_noise ", changed)
        self.assertEqual(desc.lower_card(base), (VOICE_DIR / f"{base}.performance").read_text())

    def test_g3_fold_opening_leaves_the_pressure_and_tract_gestures_intact(self):
        path = VOICE_DIR / "description.tsv"
        base = "dvtd-s1-ala-C3-vcv"
        args = [str(path), "--config", base, "--via-tract", "dvtd-s1-11-bass-s-rig-1003mW-stevens",
                "--move-s", ".35", ".45", ".55", ".65", "--steps-per-move", "2",
                "--subglottal", "0", "0", "--subglottal", ".15", "400"]
        with redirect_stdout(io.StringIO()) as original:
            vid.main(args)
        with redirect_stdout(io.StringIO()) as changed:
            vid.main([*args, "--rest-gap", ".35", "3.57e-4", "--rest-gap", ".5", "1e-3",
                      "--rest-gap", ".65", "3.57e-4"])
        rows = changed.getvalue().splitlines()
        self.assertEqual([r for r in rows if r.startswith("rest_gap ")],
                         ["rest_gap 0.35 0.000357", "rest_gap 0.5 0.001", "rest_gap 0.65 0.000357"])
        self.assertEqual([r for r in rows if not r.startswith("rest_gap ")], original.getvalue().splitlines())
        desc = vid.VoiceInstrumentDescription.load(path)
        for points in ([(0, 0)], [(0, float("inf"))], [(.2, .001), (.2, .002)], [(1.51, .001)]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                desc.tract_phrase(base, rest_gap=points)
        desc.configs[base].scalars["fold"] = "one_dof"
        with self.assertRaisesRegex(ValueError, "two_mass"):
            desc.tract_phrase(base, rest_gap=[(0, .001)])

    def test_tract_phrase_refuses_unbound_shapes_and_bad_controls(self):
        desc = vid.VoiceInstrumentDescription.load(VOICE_DIR / "description.tsv")
        base, rig = "dvtd-s1-ala-C3-vcv", "dvtd-s1-11-bass-s-rig-1003mW-stevens"
        motion = dict(via=rig, move_s=(.35, .45, .55, .65), steps=2)
        with self.assertRaisesRegex(ValueError, "moving folds"):
            desc.tract_phrase(rig)
        for invalid in (dict(via=base), dict(via="story2008-a-C3"), dict(steps=256),
                        dict(move_s=(.3, .5, .4, .6)), dict(move_s=(0, 1e-7, .5, .7)),
                        dict(pressure=[(0, 0), (.2, float("nan"))]), dict(pressure=[(.2, 1), (.2, 2)])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                desc.tract_phrase(base, **(motion | invalid))
        with self.assertRaisesRegex(ValueError, "no base section"):
            vid._moving_fricative("1 1 2", ["1 1", "1 1"], ["1 1", "1 0.01", "2 1"])
        desc.configs[rig].scalars["tract_source"] = "dvtd-2020-s2-11-bass-s"
        with self.assertRaisesRegex(ValueError, "same DVTD subject"):
            desc.tract_phrase(base, **motion)
        desc.configs[base].scalars["audio"] = "0 72000 4"
        with self.assertRaisesRegex(ValueError, "audio rate"):
            desc.tract_phrase(base)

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
