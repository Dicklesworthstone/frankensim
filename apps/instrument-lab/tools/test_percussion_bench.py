import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from percussion_bench import RANGES, bench, check_piece, check_shot, render, shot_metrics, validate_reference
from percussion_cases import PIECES, SAMPLE_RATE, cases, public_piece


def records():
    return json.loads(RANGES.read_text())


class AcceptanceBenchTests(unittest.TestCase):
    def test_custom_kit_switches_only_the_wires_at_every_strike(self):
        """G3. Both renderer modes dispatch the native disengaged bank."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = public_piece("snare", root)
            for mode in ("wav", "mic"):
                card = dict(spec, command="snare-" + mode, mic=[] if mode == "wav" else spec["mic"])
                on, off = [list(cases(p, card, root, root)) for p in ("snare", "snare-off")]
                self.assertEqual(len(on), 4)
                for a, b in zip(on, off, strict=True):
                    self.assertEqual(a["args"][0], "snare-" + mode)
                    self.assertEqual(b["args"][0], "snare-off-" + mode)
                    self.assertEqual(a["args"][1:], b["args"][1:])
            with self.assertRaisesRegex(ValueError, "snare wire command"):
                list(cases("snare", dict(spec, command="snare-off-mic"), root, root))

    def test_public_matrix_drives_the_native_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for piece in PIECES:
                spec = public_piece(piece, root)
                grid = list(cases(piece, spec, root, root))
                with self.subTest(piece=piece):
                    self.assertEqual(len(grid), 2 if piece == "hihat-pedal" else 4)
                    self.assertTrue(all(s["frames"] <= 480000 for s in grid))
                    self.assertTrue(all(s["args"][0] == spec["command"] for s in grid))
                    for s in grid:
                        args = s["args"]
                        for i, flag in enumerate(args):
                            if flag.endswith("-spec") or flag == "--shell-profile":
                                self.assertTrue(Path(args[i+1]).is_file())
                        if args[0] == "hihat-wav":
                            card = Path(args[1])
                            for row in card.read_text().splitlines():
                                if row.startswith("shell,"):
                                    self.assertTrue((card.parent / row.split(",")[-1]).is_file())
                    if piece == "hihat-pedal":
                        self.assertNotEqual(Path(grid[0]["args"][1]).read_text(),
                                            Path(grid[1]["args"][1]).read_text())
                    else:
                        self.assertNotEqual(grid[0]["args"][-2:], grid[1]["args"][-2:])
                        self.assertNotEqual(grid[0]["args"][-4], grid[2]["args"][-4])

    def test_public_pedal_forces_end_within_the_rendered_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for piece in ("hihat-closed", "hihat-open", "hihat-pedal"):
                spec = public_piece(piece, root)
                for shot in cases(piece, spec, root, root):
                    card = Path(shot["args"][1])
                    knots = [[float(v) for v in row.split(",")[1:]] for row in card.read_text().splitlines()
                             if row.startswith("pedal,")]
                    self.assertEqual(knots[0][1], 0)
                    self.assertEqual(knots[-1][1], 0)
                    self.assertLessEqual(knots[-1][0], shot["frames"] / SAMPLE_RATE)
                    self.assertTrue(all(a[0] < b[0] for a, b in zip(knots, knots[1:])))
                    if piece == "hihat-closed":
                        self.assertGreater(knots[-2][1], 0)
                        self.assertAlmostEqual(knots[-2][0], (shot["frames"]-1) / SAMPLE_RATE)

    def test_public_shell_profiles_fit_the_stand_and_hats_start_at_their_own_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for piece, edge, band in (("hihat-open", 0.00075, 560), ("hihat-pedal", 0.00075, 560),
                                      ("hihat-closed", 0.00075, 560), ("crash", 0.000625, 500),
                                      ("ride", 0.000775, 420)):
                public_piece(piece, root)
                profile = (root / f"{piece}.profile").read_text().splitlines()
                sections = [list(map(float, r.split(",")[1:])) for r in profile if r.startswith("station,")]
                self.assertLess(sections[0][0], 0.012)  # The 12 mm stand felts sit on the shell.
                self.assertAlmostEqual(sections[-1][2], edge)
                self.assertIn(f"band_hz,50,{band}", profile)
                if piece.startswith("hihat"):
                    card = (root / f"{piece}.fshh").read_text().splitlines()
                    gap = float(next(r for r in card if r.startswith("separation_m,")).split(",")[1])
                    self.assertEqual(gap, 0.0008 if piece == "hihat-closed" else 0.008)
                    self.assertGreater(gap, edge)  # Both outer skins initially clear.

    def test_reference_includes_every_required_measure_or_reason(self):
        ref = records()
        validate_reference(ref)
        del ref["pieces"]["hihat-closed"]["ranges"]["fraction_above_5000"]
        with self.assertRaises(ValueError):
            validate_reference(ref)

    def test_measured_gates_reject_dull_cloned_hits_even_with_correct_decay(self):
        ref = records()["pieces"]["hihat-closed"]
        nominal = {k: (a+b)/2 for k,(a,b) in ref["ranges"].items()}
        shots = [dict(id=f"{v}-{p}", velocity=v, position=p, errors=[], metrics=nominal.copy())
                 for v in range(2) for p in range(2)]
        for shot in shots:
            shot["metrics"]["fraction_above_2000"] = 0.
            shot["metrics"]["fraction_above_5000"] = 0.
            shot["metrics"]["time_to_minus40_s"] = None
        comparisons = check_piece(shots, ref, "fraction_above_2000")
        self.assertEqual(len(comparisons), 4)
        for shot in shots:
            self.assertTrue({"fraction_above_2000", "fraction_above_5000", "position_spread",
                             "velocity_spread", "time_to_minus40_s"} <=
                            {e["metric"] for e in shot["errors"]})

    def test_paired_wire_gate_propagates_to_both_wav_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "renderer"
            binary.touch()
            ref = records()
            for piece in ("snare", "snare-off"):
                spec = ref["pieces"][piece]
                spec["ranges"] = {k: [-1e6, 1e6] for k in spec["ranges"]}
                spec["spread"] = {"velocity": [0, 1], "position": [0, 1]}
            ref["snare_wire_delta"] = [0.05, 0.15]
            ranges = root / "calibration.json"
            ranges.write_text(json.dumps(ref))

            def shot_result(binary, shot, cwd, out, deadline):
                spec = ref["pieces"][shot["piece"]]
                metrics = dict.fromkeys(spec["ranges"], 0.01)
                if shot["piece"] == "snare":
                    metrics["fraction_3000_10000"] += wire_share
                return dict(**shot, id="{piece}-{velocity}-{position}".format(**shot),
                            errors=[], metrics=metrics,
                            centroid_states={k: "quiet" for k in spec["unavailable"]})

            for seq, (wire_share, expected) in enumerate(((0.10, "pass"), (0, "fail"))):
                out = root / str(seq)
                with patch("percussion_bench.RANGES", ranges), patch("percussion_bench.render", shot_result):
                    report = bench(binary, out, 5, ["snare","snare-off"])
                self.assertEqual(report["bench_verdict"], expected)
                self.assertEqual(len(report["snare_wire_comparisons"]), 4)
                receipts = list(out.glob("*.receipt.json"))
                self.assertEqual(len(receipts), 8)
                self.assertTrue(all(json.loads(p.read_text())["bench_verdict"] == expected for p in receipts))

    def test_late_hat_window_distinguishes_measured_quiet_from_missing_audio(self):
        late = "centroid_1000ms_hz"
        ref = {"ranges": {}, "spread": {}, "unavailable": {late: "no audible observations"},
               "centroid_quiet_counts": {late: 3}}
        for state in ("quiet", "short", "observed"):
            shot = dict(id="hat", velocity=0, position=0, errors=[], metrics={late: None},
                        centroid_states={late: state})
            check_piece([shot], ref, "fraction_above_2000")
            self.assertEqual(bool(shot["errors"]), state != "quiet")

    def test_g3_digital_gate_cannot_pass_the_closed_hat_quiet_check(self):
        late = "centroid_1000ms_hz"
        ref = records()["pieces"]["hihat-closed"]
        t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
        tone = np.cos(2 * np.pi * 1000 * t)
        for tail, expected in ((0, "short"), (10, "quiet"), (10000, "observed")):
            with self.subTest(tail=tail):
                samples = (tone * np.where(t < .4, 10000, tail)).astype(np.int16)
                shot = shot_metrics(np.column_stack((samples, -samples)), "hihat-closed")
                shot["errors"] = []
                check_shot(shot, ref)
                self.assertEqual(shot["centroid_states"][late], expected)
                self.assertEqual(any(e["metric"] == late for e in shot["errors"]), expected != "quiet")

    def test_subprocess_timeout_and_missing_receipt_fail_with_elapsed_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            spec = public_piece("kick", out)
            shot = next(cases("kick", spec, out, out))
            for i, (body, error) in enumerate((("exec sleep 3", "timed out"),
                                                ("exit 0", "expected one percussion WAV receipt"))):
                target = out / str(i)
                target.mkdir()
                binary = target / "renderer"
                binary.write_text("#!/bin/sh\n" + body + "\n")
                binary.chmod(0o755)
                result = render(binary, shot, out, target, time.monotonic() + 0.2)
                self.assertIn(error, result["errors"][0])
                self.assertIn("wall_seconds", result)
                self.assertNotIn("metrics", result)


if __name__ == "__main__":
    unittest.main()
