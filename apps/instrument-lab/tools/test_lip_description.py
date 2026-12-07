#!/usr/bin/env python3
"""Byte-for-byte lowering tests for brass lip descriptions (bead 3gc12.12.2)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DESC_ROOT = REPO / "data/instruments/descriptions"
sys.dont_write_bytecode = True
sys.path.insert(0, str(DESC_ROOT))

import lower_lip_performance as lip_lower  # noqa: E402


class LipDescriptionLoweringTests(unittest.TestCase):
    def test_tuba_lowers_all_six_notes_byte_for_byte_matching_legacy_format(self) -> None:
        expected_notes = {
            "C2": ("tuba-cc-open.head", "7.2e-1", "8.5e3", "5.2e3", "4e-2", "2e-1"),
            "G2": ("tuba-cc-open.head", "9.6e-1", "1.4e4", "7.5e3", "2e-2", "1e-1"),
            "Bb2": ("tuba-cc-v1.head", "1.17e0", "1.5e4", "8e3", "2e-2", "1e-1"),
            "B2": ("tuba-cc-v2.head", "1.26e0", "1.1e4", "8.2e3", "4e-2", "2e-1"),
            "C3": ("tuba-cc-open.head", "1.3e0", "1.5e4", "7.5e3", "2e-2", "1e-1"),
            "G3": ("tuba-cc-open.head", "2.05e0", "1.6e4", "8.8e3", "2e-2", "1e-1"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            written = lip_lower.lower_lip_description(
                DESC_ROOT / "tuba/description.tsv",
                out,
                root=REPO,
            )
            self.assertEqual(len(written), 6)
            for note, (head_name, ps, atk, sus, rise, hold) in expected_notes.items():
                head_text = (DESC_ROOT / "tuba" / head_name).read_text(encoding="utf-8")
                expected = (
                    "frankensim-lip-performance-v1\n"
                    "audio 12000 36000\n"
                    f"{head_text}"
                    "schedule\n"
                    "frankensim-gesture-schedule-v1\n"
                    "control_rate_hz\t700\n"
                    "tracks\t2\n"
                    "track\tblow\tblowing-pressure\n"
                    "initial\tpressure-pa\t0e0\n"
                    "events\t2\n"
                    f"event\t0e0\t{rise}\tpressure-pa\t{atk}\n"
                    f"event\t{hold}\t1.2e-1\tpressure-pa\t{sus}\n"
                    "track\tlip\tpre-stress\n"
                    f"initial\tmultiplier\t{ps}\n"
                    "events\t0\n"
                )
                actual = (out / f"Tuba.mf.{note}.performance").read_text(encoding="utf-8")
                self.assertEqual(actual, expected, f"Tuba {note} differs from legacy render.sh")

    def test_tuba_render_sh_executes_without_shell_case_dispatch(self) -> None:
        render_sh = (DESC_ROOT / "tuba/render.sh").read_text(encoding="utf-8")
        self.assertNotIn("case ", render_sh)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            packs = Path(tmp) / "packs"
            packs.mkdir()
            proc = subprocess.run(
                ["bash", str(DESC_ROOT / "tuba/render.sh")],
                cwd=REPO,
                env={**dict(PATH="/usr/bin:/bin:/opt/homebrew/bin"), "BIN": "/usr/bin/true", "PACKS": str(packs), "OUT": str(out)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
            self.assertEqual(len(list(out.glob("Tuba.mf.*.performance"))), 6)

    def test_trombone_description_lowers_all_six_holds_matching_compose_attack(self) -> None:
        head_text = (DESC_ROOT / "trombone/tenor-trombone.head").read_text(encoding="utf-8")
        holds = [
            ("5e-1", "6e3"),
            ("6e-1", "6e3"),
            ("7e-1", "6e3"),
            ("8.5e-1", "6e3"),
            ("1e0", "7.132e3"),
            ("1.15e0", "6.22e3"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            written = lip_lower.lower_lip_description(
                DESC_ROOT / "trombone/description.tsv",
                out,
                root=REPO,
            )
            self.assertEqual(len(written), 6)
            for tension, sustain in holds:
                expected = (
                    "frankensim-lip-performance-v1\n"
                    "audio 19200 76800\n"
                    f"{head_text}"
                    "schedule\n"
                    "frankensim-gesture-schedule-v1\n"
                    "control_rate_hz\t700\n"
                    "tracks\t2\n"
                    "track\tblow\tblowing-pressure\n"
                    "initial\tpressure-pa\t0e0\n"
                    "events\t2\n"
                    "event\t0e0\t5e-2\tpressure-pa\t1.2e4\n"
                    f"event\t8e-1\t5e-1\tpressure-pa\t{sustain}\n"
                    "track\tlip\tpre-stress\n"
                    f"initial\tmultiplier\t{tension}\n"
                    "events\t0\n"
                )
                actual = (out / f"hold-t{tension}.performance").read_text(encoding="utf-8")
                self.assertEqual(actual, expected, f"Trombone hold-t{tension} differs")

    def test_horn_description_lowers_all_six_hand_notes_byte_for_byte_matching_render_sh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_sh = tmp_path / "sh"
            out_py = tmp_path / "py"
            packs = tmp_path / "packs"
            packs.mkdir()
            proc = subprocess.run(
                ["bash", str(DESC_ROOT / "horn/render.sh")],
                cwd=REPO,
                env={
                    "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
                    "BIN": "/usr/bin/true",
                    "SNAP": str(REPO),
                    "PACKS": str(packs),
                    "OUT": str(out_sh),
                    "DRY": "1",
                    "STAGE": "hand",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
            written = lip_lower.lower_lip_description(DESC_ROOT / "horn/description.tsv", out_py, root=REPO)
            self.assertEqual(len(written), 6)
            sh_files = sorted(p.name for p in out_sh.glob("*.performance"))
            py_files = sorted(p.name for p in out_py.glob("*.performance"))
            self.assertEqual(py_files, sh_files)
            for fname in sh_files:
                self.assertEqual(
                    (out_py / fname).read_text(encoding="utf-8"),
                    (out_sh / fname).read_text(encoding="utf-8"),
                    f"Horn {fname} differs from horn/render.sh STAGE=hand",
                )
            # Expressive profile + stevens-shadle constriction noise mode lower cleanly on horn.
            out_expr = tmp_path / "expr"
            w_expr = lip_lower.lower_lip_description(
                DESC_ROOT / "horn/description.tsv",
                out_expr,
                wanted=["hand-D4"],
                root=REPO,
                expressive_profile="lyrical",
                constriction_noise_mode="stevens-shadle",
            )
            self.assertIn("constriction_noise_mode stevens-shadle\n", w_expr[0][1])

    def test_trumpet_description_lowers_all_five_holds_byte_for_byte_matching_render_sh(self) -> None:
        open_head = (DESC_ROOT / "trumpet/trumpet-open.head").read_text(encoding="utf-8")
        v2_head = (DESC_ROOT / "trumpet/trumpet-v2-a5.head").read_text(encoding="utf-8")
        open_holds = [
            ("9.3e-1", "1.4e4", "5.71e3"),
            ("1.401e0", "1.4e4", "8.56e3"),
            ("1.843e0", "1.4e4", "1.142e4"),
            ("2.341e0", "1.439e4", "1.439e4"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "steady"
            written = lip_lower.lower_lip_description(DESC_ROOT / "trumpet/description.tsv", out, root=REPO)
            self.assertEqual(len(written), 5)
            for tension, atk, sus in open_holds:
                expected = (
                    "frankensim-lip-performance-v1\n"
                    "audio 48000 192000\n"
                    f"{open_head}"
                    "schedule\n"
                    "frankensim-gesture-schedule-v1\n"
                    "control_rate_hz\t700\n"
                    "tracks\t2\n"
                    "track\tblow\tblowing-pressure\n"
                    "initial\tpressure-pa\t0e0\n"
                    "events\t2\n"
                    f"event\t0e0\t5e-2\tpressure-pa\t{atk}\n"
                    f"event\t8e-1\t5e-1\tpressure-pa\t{sus}\n"
                    "track\tlip\tpre-stress\n"
                    f"initial\tmultiplier\t{tension}\n"
                    "events\t0\n"
                )
                self.assertEqual((out / f"hold-t{tension}.performance").read_text(encoding="utf-8"), expected)
            expected_a5 = (
                "frankensim-lip-performance-v1\n"
                "audio 48000 192000\n"
                f"{v2_head}"
                "schedule\n"
                "frankensim-gesture-schedule-v1\n"
                "control_rate_hz\t700\n"
                "tracks\t2\n"
                "track\tblow\tblowing-pressure\n"
                "initial\tpressure-pa\t0e0\n"
                "events\t2\n"
                "event\t0e0\t4e-2\tpressure-pa\t2.5e4\n"
                "event\t1.8e-1\t1.5e-1\tpressure-pa\t2.156e4\n"
                "track\tlip\tpre-stress\n"
                "initial\tmultiplier\t3.58e0\n"
                "events\t0\n"
            )
            self.assertEqual((out / "hold-v2-A5-t3.58e0.performance").read_text(encoding="utf-8"), expected_a5)
            # trumpet-v2-a5.head has constriction_noise (accepts mode); trumpet-open.head does not (refuses).
            w_a5 = lip_lower.lower_lip_description(
                DESC_ROOT / "trumpet/description.tsv",
                Path(tmp) / "a5_ss",
                wanted=["hold-v2-A5-t3.58e0"],
                root=REPO,
                constriction_noise_mode="stevens-shadle",
            )
            self.assertIn("constriction_noise_mode stevens-shadle\n", w_a5[0][1])
            with self.assertRaises(SystemExit) as ctx_open:
                lip_lower.lower_lip_description(
                    DESC_ROOT / "trumpet/description.tsv",
                    Path(tmp) / "open_bad",
                    wanted=["hold-t9.3e-1"],
                    root=REPO,
                    constriction_noise_mode="stevens-shadle",
                )
            self.assertIn("constriction_noise", str(ctx_open.exception))

    def test_unknown_note_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                lip_lower.lower_lip_description(
                    DESC_ROOT / "tuba/description.tsv",
                    Path(tmp),
                    wanted=["Z9"],
                    root=REPO,
                )
            self.assertIn("unknown note 'Z9'", str(ctx.exception))

    def test_lip_area_exponent_emits_and_invalid_numeric_or_pattern_refuses(self) -> None:
        base = (DESC_ROOT / "tuba/description.tsv").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with_exp = tmp_path / "exp.tsv"
            with_exp.write_text(
                base.replace(
                    "note.C2\thead_open 7.2e-1 8.5e3 5.2e3 - 4e-2 2e-1",
                    "note.C2\thead_open 7.2e-1 8.5e3 5.2e3 1.4 4e-2 2e-1",
                ),
                encoding="utf-8",
            )
            out = tmp_path / "out_exp"
            lip_lower.lower_lip_description(with_exp, out, wanted=["C2"], root=REPO)
            card = (out / "Tuba.mf.C2.performance").read_text(encoding="utf-8")
            self.assertIn("\nlip_area_exponent 1.4\nschedule\n", card)

            bad_num = tmp_path / "bad_num.tsv"
            bad_num.write_text(
                base.replace("8.5e3", "UNKNOWN", 1),
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                lip_lower.lower_lip_description(bad_num, tmp_path / "out_bad_num", wanted=["C2"], root=REPO)
            self.assertIn("attack_pa", str(ctx.exception))

            with self.assertRaises(SystemExit) as ctx:
                lip_lower.lower_lip_description(
                    DESC_ROOT / "tuba/description.tsv",
                    tmp_path / "out_neg_rate",
                    wanted=["C2"],
                    root=REPO,
                    rate_override=-12000,
                    duration_override=-3.0,
                )
            self.assertIn("audio.rate_hz", str(ctx.exception))

            bad_pat = tmp_path / "bad_pat.tsv"
            bad_pat.write_text(base + "output.file_pattern\tsame.performance\t-\tauthored\t-\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                lip_lower.lower_lip_description(bad_pat, tmp_path / "out_pat", wanted=["C2", "G2"], root=REPO)
            self.assertIn("already wrote", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
