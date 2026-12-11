#!/usr/bin/env python3
"""Parity and unit tests for frankensim.string-instrument-description.v1 (bead 3gc12.12.2)."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[2]
DESC_ROOT = REPO_ROOT / "data/instruments/descriptions"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import render_material_strings
import string_instrument_description as sid


class StringInstrumentDescriptionTests(unittest.TestCase):
    def test_bow_change_keeps_contact_and_identical_return_after_rest(self) -> None:
        desc = sid.StringInstrumentDescription.load(DESC_ROOT / "cello/description.tsv")
        for note in desc.default_notes:
            moving = desc.lower_note_card(note, bow_change_s=1.25)
            rest = desc.lower_note_card(note, bow_change_s=1.25, rest_first=True)
            header, forward = moving.split("events\t4\n")
            control_header, backwards = rest.split("events\t2\n")
            self.assertEqual(header, control_header)
            self.assertTrue(backwards.startswith("event\t1.25e0\t1.5e-1\tbow\t-1.5e-1\t"))
            self.assertEqual(forward.splitlines()[2:], backwards.splitlines())
            commands = [list(map(float, row.split()[4:])) for row in forward.splitlines()]
            self.assertEqual([c[0] for c in commands], [0.15, 0, -0.15, -0.15])
            self.assertEqual(len({c[2] for c in commands}), 1)
            self.assertEqual(len({c[1] for c in commands[:-1]}), 1)
            self.assertEqual(commands[-1][1], 0)
            self.assertEqual([float(r.split()[1]) for r in forward.splitlines()], [0, 1.1, 1.25, 2.5])
        for change in (0.1, 2.4, float("nan")):
            with self.assertRaisesRegex(ValueError, "bow change"):
                desc.lower_note_card("A3", bow_change_s=change)
        with self.assertRaisesRegex(ValueError, "rest control"):
            desc.lower_note_card("A3", rest_first=True)

    def test_guitar_description_lowers_all_8_esteso_cards_byte_for_byte(self) -> None:
        desc_path = DESC_ROOT / "guitar/description.tsv"
        desc = sid.StringInstrumentDescription.load(desc_path)
        self.assertEqual(desc.family, "guitar")
        self.assertEqual(desc.mode, "per_note_string")
        self.assertEqual(desc.default_notes, ["G3", "B3", "E4", "Gb4", "F5", "E2", "Ab2"])
        self.assertEqual(
            desc.note_order,
            ["G3", "B3", "E4", "Gb4", "F5", "E2", "Ab2", "Ab2-fret-stop"],
        )
        self.assertEqual(desc.compile_packs, ["nylon-g3", "nylon-b3", "nylon-e4", "wound-basses"])

        for note in desc.note_order:
            lowered = desc.lower_note_card(note)
            filename = desc.card_filename_for(note)
            committed = (DESC_ROOT / "guitar" / filename).read_text(encoding="utf-8")
            self.assertEqual(
                lowered,
                committed,
                f"guitar/{filename} lowered text diverged from committed card",
            )
        ab2_plan = desc.resolve_note_plan("Ab2", REPO_ROOT)
        self.assertIn("1.524 m", ab2_plan.observer or "")
        ab2_stop_plan = desc.resolve_note_plan("Ab2-fret-stop", REPO_ROOT)
        self.assertEqual(
            ab2_stop_plan.stop_profile,
            (DESC_ROOT / "guitar/esteso-ab2-fret-stop.stops").resolve(),
        )

    def test_violin_description_lowers_all_4_open_string_bow_cards_byte_for_byte(self) -> None:
        desc_path = DESC_ROOT / "violin/description.tsv"
        desc = sid.StringInstrumentDescription.load(desc_path)
        self.assertEqual(desc.family, "violin")
        self.assertEqual(desc.mode, "bowed_bank")
        self.assertEqual(desc.default_notes, ["G3", "D4", "A4", "E5"])

        for note in desc.default_notes:
            lowered = desc.lower_note_card(note)
            filename = desc.card_filename_for(note)
            committed = (DESC_ROOT / "violin" / filename).read_text(encoding="utf-8")
            self.assertEqual(
                lowered,
                committed,
                f"violin/{filename} lowered text diverged from committed card",
            )

    def test_cello_double_bass_and_viola_lower_all_12_open_cards_byte_for_byte(self) -> None:
        expected = {
            "cello": ["C2", "G2", "D3", "A3"],
            "double-bass": ["E1", "A1", "D2", "G2"],
            "viola": ["C3", "G3", "D4", "A4"],
        }
        total = 0
        for family, expected_notes in expected.items():
            desc = sid.StringInstrumentDescription.load(DESC_ROOT / family / "description.tsv")
            self.assertEqual(desc.family, family)
            self.assertEqual(desc.mode, "bowed_solo")
            self.assertEqual(desc.default_notes, expected_notes)
            for note in expected_notes:
                lowered = desc.lower_note_card(note)
                filename = desc.card_filename_for(note)
                committed = (DESC_ROOT / family / filename).read_text(encoding="utf-8")
                self.assertEqual(
                    lowered,
                    committed,
                    f"{family}/{filename} lowered text diverged from committed card",
                )
                total += 1
        self.assertEqual(total, 12)

    def test_render_material_strings_prepare_only_matches_legacy_violin_byte_for_byte(self) -> None:
        violin_dir = DESC_ROOT / "violin"
        materials = REPO_ROOT / "crates/fs-couple/examples/material_strings"
        geometry = REPO_ROOT / "data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026"
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for idx, note in enumerate(["G3", "D4", "A4", "E5"]):
                legacy_out = root / f"legacy-{note}"
                unified_out = root / f"unified-{note}"
                rc_legacy = render_material_strings.main([
                    "--prepare-only",
                    "--out", str(legacy_out),
                    "--performance", str(materials / "cannone-dominant-g3-h6.material-strings"),
                    "--pack-root", str(materials / "packs"),
                    "--shell-table", str(geometry / "shell-assembly-h6.tsv"),
                    "--assembly-options", str(materials / "cannone-h6.assembly"),
                    "--bow-card", str(violin_dir / f"arco-open-{note}.performance"),
                    "--string-index", str(idx),
                    "--bow-distance-from-bridge", "0.1",
                    "--family", "violin",
                    "--note", note,
                ])
                rc_unified = render_material_strings.main([
                    "--prepare-only",
                    "--out", str(unified_out),
                    "--instrument", str(violin_dir / "description.tsv"),
                    "--note", note,
                ])
                self.assertEqual(rc_legacy, 0)
                self.assertEqual(rc_unified, 0)
                for fname in (
                    "performance.material-strings",
                    "shell-table.tsv",
                    "shell-options.assembly",
                    "experiment.native.json",
                ):
                    self.assertEqual(
                        (unified_out / fname).read_bytes(),
                        (legacy_out / fname).read_bytes(),
                        f"violin {note} staged {fname} diverged between --instrument and legacy route",
                    )

    def test_render_material_strings_prepare_only_matches_legacy_guitar_byte_for_byte(self) -> None:
        guitar_dir = DESC_ROOT / "guitar"
        materials = REPO_ROOT / "crates/fs-couple/examples/material_strings"
        geometry = REPO_ROOT / "data/instruments/geometry/guitar-esteso-1964-zimmer2024"
        legacy_map = [
            ("G3", "esteso-g3", "g", "nylon-g3", "1 m", None),
            ("B3", "esteso-b3", "b", "nylon-b3", "1 m", None),
            ("E4", "esteso-e4", "e", "nylon-e4", "1 m", None),
            ("Gb4", "esteso-gb4", "b", "nylon-b3", "1 m", None),
            ("F5", "esteso-f5", "b", "nylon-b3", "1 m", None),
            ("E2", "esteso-e2", "e2", "wound-basses", "1 m", None),
            ("Ab2", "esteso-ab2", "e2", "wound-basses", "1.524 m", None),
            ("Ab2-fret-stop", "esteso-ab2-fret-stop", "e2", "wound-basses", "1 m", "esteso-ab2-fret-stop.stops"),
        ]
        # Stage dummy precompiled pack blobs with distinct content to prove identical pack resolution
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            packs_dir = root / "packs"
            packs_dir.mkdir()
            for stem in ("nylon-g3", "nylon-b3", "nylon-e4", "wound-basses"):
                (packs_dir / f"{stem}.fsmatpk").write_bytes(f"PACK-{stem}".encode("ascii"))

            for note, card, string_id, pack, obs_dist, stop_name in legacy_map:
                legacy_out = root / f"legacy-{note}"
                unified_out = root / f"unified-{note}"
                legacy_argv = [
                    "--prepare-only",
                    "--out", str(legacy_out),
                    "--performance", str(guitar_dir / f"{card}.material-strings"),
                    "--pack-root", str(materials / "packs"),
                    "--pack", f"{pack}.fsmatpk={packs_dir / f'{pack}.fsmatpk'}",
                    "--shell-table", str(geometry / "shell-assembly-h12-bridge.tsv"),
                    "--assembly-options", str(guitar_dir / f"esteso-h12-{string_id}.assembly"),
                    "--family", "guitar",
                    "--note", note,
                    "--observer", f"material shell-volume and cavity pressure at {obs_dist}; compact receiver approximation",
                    "--recipe", "data/instruments/descriptions/guitar/render.sh",
                ]
                if stop_name is not None:
                    legacy_argv.extend(["--stop-profile", str(guitar_dir / stop_name)])
                rc_legacy = render_material_strings.main(legacy_argv)
                rc_unified = render_material_strings.main([
                    "--prepare-only",
                    "--out", str(unified_out),
                    "--instrument", str(guitar_dir / "description.tsv"),
                    "--note", note,
                    "--compiled-pack-dir", str(packs_dir),
                ])
                self.assertEqual(rc_legacy, 0)
                self.assertEqual(rc_unified, 0)
                expected_files = [
                    "performance.material-strings",
                    "shell-table.tsv",
                    "shell-options.assembly",
                    f"{pack}.fsmatpk",
                    "experiment.native.json",
                ]
                if stop_name is not None:
                    expected_files.append("stops.profile")
                for fname in expected_files:
                    self.assertEqual(
                        (unified_out / fname).read_bytes(),
                        (legacy_out / fname).read_bytes(),
                        f"guitar {note} staged {fname} diverged between --instrument and legacy route",
                    )

    def test_non_si_units_convert_and_bad_units_or_notes_refuse(self) -> None:
        sample = (DESC_ROOT / "guitar/description.tsv").read_text(encoding="utf-8")
        converted = sample.replace(
            "note.G3.speaking_length_m\t0.680\tm",
            "note.G3.speaking_length_m\t680\tmm",
        ).replace(
            "note.G3.preload_N\t1.1726\tN",
            "note.G3.preload_N\t1172.6\tmN",
        )
        desc = sid.StringInstrumentDescription.parse(converted)
        card = desc.lower_note_card("G3")
        self.assertIn("string nylon-g3.fsmatpk 0.68 0.00051181", card)
        self.assertIn("1.1726", card)

        with self.assertRaises(KeyError):
            desc.lower_note_card("C9")

        bad_unit = sample.replace(
            "note.G3.speaking_length_m\t0.680\tm",
            "note.G3.speaking_length_m\t0.680\tHz",
        )
        with self.assertRaisesRegex(ValueError, "incompatible unit"):
            sid.StringInstrumentDescription.parse(bad_unit)


if __name__ == "__main__":
    unittest.main()
