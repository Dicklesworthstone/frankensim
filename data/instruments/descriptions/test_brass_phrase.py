#!/usr/bin/env python3
"""Unit and E2E tests for physical brass gesture generation (`brass_phrase.py`)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import brass_phrase as bp
import lower_lip_performance as llp


def parse_gesture_schedule(text: str) -> dict:
    """Strict parser matching `frankensim-gesture-schedule-v1` wire grammar."""
    lines = text.splitlines()
    assert lines[0] == "frankensim-gesture-schedule-v1", lines[0]
    k_rate, v_rate = lines[1].split("\t")
    assert k_rate == "control_rate_hz"
    rate = int(v_rate)
    assert rate > 0
    k_tr, v_tr = lines[2].split("\t")
    assert k_tr == "tracks"
    n_tracks = int(v_tr)
    tracks = {}
    idx = 3
    for _ in range(n_tracks):
        tag, name, target = lines[idx].split("\t")
        assert tag == "track"
        idx += 1
        itag, iunit, ival = lines[idx].split("\t")
        assert itag == "initial"
        init_val = float(ival)
        assert math.isfinite(init_val)
        idx += 1
        etag, ecount = lines[idx].split("\t")
        assert etag == "events"
        count = int(ecount)
        idx += 1
        events = []
        prev_end = -1.0
        for _ in range(count):
            ev_tag, s_str, r_str, u_str, v_str = lines[idx].split("\t")
            assert ev_tag == "event"
            assert u_str == iunit
            s_val, r_val, val = float(s_str), float(r_str), float(v_str)
            assert math.isfinite(s_val) and s_val >= 0.0
            assert math.isfinite(r_val) and r_val >= 0.0
            assert math.isfinite(val)
            assert s_val >= prev_end, f"{name}: overlap {s_val!r} < {prev_end!r}"
            prev_end = s_val + r_val
            events.append((s_val, r_val, val))
            idx += 1
        tracks[name] = {"target": target, "unit": iunit, "initial": init_val, "events": events}
    assert idx == len(lines), f"trailing lines at {idx}/{len(lines)}"
    return {"control_rate_hz": rate, "tracks": tracks}


def eval_track(track: dict, t_s: float) -> float:
    """Evaluate piecewise-linear gesture track at instant `t_s`."""
    cur = track["initial"]
    for start, ramp, target in track["events"]:
        if t_s <= start:
            return cur
        if ramp > 0.0 and t_s < start + ramp:
            return cur + (target - cur) * ((t_s - start) / ramp)
        cur = target
    return cur


class TestBrassPhrase(unittest.TestCase):
    def test_determinism_and_seed_sensitivity(self) -> None:
        notes = [bp.PhraseNote(0.0, 1.5, "head_open", 1.10, 6500.0, attack_pa=9000.0, flags="tv")]
        c1 = bp.compile_phrase(notes, seed=42)
        c2 = bp.compile_phrase(notes, seed=42)
        c3 = bp.compile_phrase(notes, seed=99)
        self.assertEqual(c1.schedule_text, c2.schedule_text)
        self.assertEqual(c1.sidecar, c2.sidecar)
        self.assertNotEqual(c1.schedule_text, c3.schedule_text)

    def test_zero_pitch_prescription_and_strict_schema(self) -> None:
        notes = [
            bp.PhraseNote(0.0, 2.0, "head_open", 0.72, 5200.0, attack_pa=8500.0, flags="tv"),
            bp.PhraseNote(2.0, 1.5, "head_v1", 0.96, 6800.0, flags="sd"),
        ]
        compiled = bp.compile_phrase(notes, seed=7)
        lower_txt = compiled.schedule_text.lower()
        for forbidden in ("pitch", "midi", "frequency", "\thz\t", "note\t"):
            self.assertNotIn(forbidden, lower_txt)
        parsed = parse_gesture_schedule(compiled.schedule_text)
        self.assertEqual(set(parsed["tracks"].keys()), {"blow", "lip"})
        self.assertEqual(parsed["tracks"]["blow"]["target"], "blowing-pressure")
        self.assertEqual(parsed["tracks"]["blow"]["unit"], "pressure-pa")
        self.assertEqual(parsed["tracks"]["lip"]["target"], "pre-stress")
        self.assertEqual(parsed["tracks"]["lip"]["unit"], "multiplier")
        self.assertGreaterEqual(parsed["tracks"]["blow"]["initial"], 0.0)
        self.assertGreater(parsed["tracks"]["lip"]["initial"], 0.0)
        for _, _, v in parsed["tracks"]["blow"]["events"]:
            self.assertGreaterEqual(v, 0.0)
        for _, _, v in parsed["tracks"]["lip"]["events"]:
            self.assertGreater(v, 0.0)

    def test_articulations_crescendo_diminuendo_tongue_scoop_bend_vibrato(self) -> None:
        zero_jitter = bp.PhraseConfig(
            bpm=60.0,
            tail_s=0.1,
            jitter_pressure=0.0,
            jitter_pre_stress_fast=0.0,
            jitter_pre_stress_slow=0.0,
            fatigue_pressure_drop=0.0,
            fatigue_pre_stress_drop=0.0,
            arch_swell_floor=1.0,
            phrase_end_taper_s=0.0,
            vibrato_pre_stress_depth=0.0,
            vibrato_pressure_depth=0.0,
            tongue_pre_stress_droop=0.0,
            decimate_rel_tol=5e-4,
        )
        # Crescendo rises across middle of note.
        cresc = parse_gesture_schedule(
            bp.compile_phrase([bp.PhraseNote(0.0, 2.0, "h", 1.0, 6000.0, flags="c")], zero_jitter).schedule_text
        )["tracks"]["blow"]
        self.assertLess(eval_track(cresc, 0.25), eval_track(cresc, 1.0))
        self.assertLess(eval_track(cresc, 1.0), eval_track(cresc, 1.8))

        # Diminuendo falls across middle of note.
        dim = parse_gesture_schedule(
            bp.compile_phrase([bp.PhraseNote(0.0, 2.0, "h", 1.0, 6000.0, flags="d")], zero_jitter).schedule_text
        )["tracks"]["blow"]
        self.assertGreater(eval_track(dim, 0.25), eval_track(dim, 1.0))
        self.assertGreater(eval_track(dim, 1.0), eval_track(dim, 1.8))

        # Tongued burst starts cleanly near 0, overshoots sustain without exceeding attack_pa, and settles.
        tongued = parse_gesture_schedule(
            bp.compile_phrase(
                [bp.PhraseNote(0.0, 1.0, "h", 1.0, 5000.0, attack_pa=9000.0, flags="t")], zero_jitter
            ).schedule_text
        )["tracks"]["blow"]
        peak_early = max(eval_track(tongued, 0.005 * k) for k in range(1, 30))
        self.assertLess(eval_track(tongued, 0.0), 500.0)
        self.assertGreater(peak_early, 6200.0)
        self.assertLessEqual(peak_early, 9000.0)
        self.assertAlmostEqual(eval_track(tongued, 0.6), 5000.0, delta=60.0)

        # Scoop ('g') lowers pre-stress at t=0 and recovers to 1.0 by t=0.15s.
        scoop = parse_gesture_schedule(
            bp.compile_phrase([bp.PhraseNote(0.0, 1.0, "h", 1.0, 5000.0, flags="g")], zero_jitter).schedule_text
        )["tracks"]["lip"]
        self.assertLess(eval_track(scoop, 0.005), 0.965)
        self.assertAlmostEqual(eval_track(scoop, 0.20), 1.0, delta=0.002)

        # Mid-note bend ('b') dips near 26% progress and recovers by 60%.
        bend = parse_gesture_schedule(
            bp.compile_phrase([bp.PhraseNote(0.0, 1.0, "h", 1.0, 5000.0, flags="b")], zero_jitter).schedule_text
        )["tracks"]["lip"]
        self.assertLess(eval_track(bend, 0.26), 0.97)
        self.assertAlmostEqual(eval_track(bend, 0.70), 1.0, delta=0.002)

        # Delayed-bloom vibrato stays quiet before delay and oscillates later; short notes stay flat.
        vib_cfg = bp.PhraseConfig(
            bpm=60.0,
            jitter_pressure=0.0,
            jitter_pre_stress_fast=0.0,
            jitter_pre_stress_slow=0.0,
            tongue_pre_stress_droop=0.0,
            fatigue_pre_stress_drop=0.0,
            vibrato_pre_stress_depth=0.02,
            vibrato_delay_s=0.30,
            vibrato_min_note_s=0.45,
            decimate_rel_tol=5e-4,
        )
        long_lip = parse_gesture_schedule(
            bp.compile_phrase([bp.PhraseNote(0.0, 2.0, "h", 1.0, 5000.0, flags="v")], vib_cfg).schedule_text
        )["tracks"]["lip"]
        early_span = max(abs(eval_track(long_lip, t) - 1.0) for t in [0.05, 0.12, 0.20])
        late_span = max(abs(eval_track(long_lip, 1.2 + 0.01 * k) - 1.0) for k in range(30))
        self.assertLess(early_span, 0.001)
        self.assertGreater(late_span, 0.012)

        short_lip = parse_gesture_schedule(
            bp.compile_phrase([bp.PhraseNote(0.0, 0.30, "h", 1.0, 5000.0, flags="v")], vib_cfg).schedule_text
        )["tracks"]["lip"]
        self.assertEqual(len(short_lip["events"]), 0)

    def test_slur_dip_breath_windows_fatigue_and_valve_transitions(self) -> None:
        cfg = bp.PhraseConfig(
            bpm=60.0,
            lead_in_s=0.5,
            jitter_pressure=0.0,
            jitter_pre_stress_fast=0.0,
            jitter_pre_stress_slow=0.0,
            arch_swell_floor=1.0,
            phrase_end_taper_s=0.0,
            vibrato_pre_stress_depth=0.0,
            vibrato_pressure_depth=0.0,
            slur_dip=0.25,
            fatigue_min_phrase_s=2.0,
            fatigue_pressure_drop=0.20,
            decimate_rel_tol=5e-4,
        )
        notes = [
            bp.PhraseNote(0.0, 1.5, "head_open", 1.0, 6000.0),
            bp.PhraseNote(1.5, 1.5, "head_v1", 1.12, 6000.0, flags="s"),
            # Gap of 1.0s triggers a breath & resets fatigue for phrase 2.
            bp.PhraseNote(4.0, 1.0, "head_open", 1.0, 6000.0),
        ]
        compiled = bp.compile_phrase(notes, cfg)
        self.assertEqual(compiled.sidecar["phrase_count"], 2)
        self.assertEqual(len(compiled.sidecar["breaths"]), 2)  # lead-in + inter-phrase
        self.assertEqual(len(compiled.sidecar["valve_transitions"]), 2)
        self.assertTrue(compiled.sidecar["valve_transitions"][0]["slurred"])
        self.assertTrue(compiled.sidecar["valve_transitions"][0]["small_embouchure_step"])

        blow = parse_gesture_schedule(compiled.schedule_text)["tracks"]["blow"]
        # Slur dip at boundary t = lead_in + 1.5 = 2.0s drops below surrounding pressure.
        p_before = eval_track(blow, 1.6)
        p_mid_slur = eval_track(blow, 2.0)
        p_after_fatigued = eval_track(blow, 2.8)
        p_fresh_phrase = eval_track(blow, 5.0)
        self.assertLess(p_mid_slur, p_before * 0.85)
        # Note 2 carries fatigue (~0.5 * 0.20 = 10% lower) while fresh phrase 2 recovers near 6000 Pa.
        self.assertLess(p_after_fatigued, p_fresh_phrase * 0.94)

    def test_decimation_respects_max_events_cap(self) -> None:
        cfg = bp.PhraseConfig(bpm=60.0, max_events_per_track=64, decimate_rel_tol=1e-5)
        notes = [bp.PhraseNote(0.0, 4.0, "head_open", 1.0, 7000.0, attack_pa=10000.0, flags="tv")]
        compiled = bp.compile_phrase(notes, cfg, seed=11)
        self.assertLessEqual(len(compiled.blow_events), 64)
        self.assertLessEqual(len(compiled.lip_events), 64)
        parse_gesture_schedule(compiled.schedule_text)

    def test_fail_closed_refusals(self) -> None:
        with self.assertRaises(bp.GestureError):
            bp.compile_phrase([])
        with self.assertRaises(bp.GestureError):
            bp.compile_phrase([bp.PhraseNote(0.0, 1.0, "h", 0.0, 5000.0)])
        with self.assertRaises(bp.GestureError):
            bp.compile_phrase([bp.PhraseNote(0.0, 1.0, "h", 1.0, -10.0)])
        with self.assertRaises(bp.GestureError):
            bp.compile_phrase([bp.PhraseNote(0.0, 1.0, "h", math.nan, 5000.0)])
        with self.assertRaises(bp.GestureError):
            bp.compile_phrase([bp.PhraseNote(0.0, 1.0, "h", 1.0, 5000.0, flags="z")])
        with self.assertRaises(bp.GestureError):
            bp.compile_phrase(
                [
                    bp.PhraseNote(0.0, 2.0, "h", 1.0, 5000.0),
                    bp.PhraseNote(1.5, 1.0, "h", 1.0, 5000.0),
                ]
            )
        with self.assertRaises(bp.GestureError):
            bp.compile_single_note_profile(
                profile="bogus",
                head_key="h",
                pre_stress=1.0,
                attack_pa=6000.0,
                sustain_pa=5000.0,
                attack_rise_s=0.04,
                duration_s=1.0,
                control_rate_hz=700,
            )
        # Strict 0.0 ULP overlap & NonMonotoneTime rejection matching fs-scenario GestureSchedule::try_new.
        with self.assertRaises(bp.GestureError):
            bp.format_gesture_schedule(
                700,
                0.0,
                [(0.0, 0.5, 5000.0), (math.nextafter(0.5, 0.0), 0.1, 4000.0)],
                1.0,
                [],
            )
        with self.assertRaises(bp.GestureError):
            bp.format_gesture_schedule(
                700,
                0.0,
                [(0.5, 0.0, 5000.0), (0.5, 0.0, 6000.0)],
                1.0,
                [],
            )
        # Canonical Rust {:e} float round-trip check.
        for x in (0.0, 1.0, 0.001, 5000.0, 0.34714285714285714, 1e-12, 1.2345678901234567e5, -2.5):
            tok = bp._fmt_f64(x)
            self.assertIn("e", tok)
            self.assertEqual(float(tok), x)
        # Large timing jitter cannot invert adjacent notes or break strict non-overlap.
        jitter_cfg = bp.PhraseConfig(
            bpm=60.0,
            timing_jitter_min_s=-0.08,
            timing_jitter_max_s=0.08,
        )
        tight_notes = [
            bp.PhraseNote(0.0, 0.04, "h", 1.0, 5000.0, flags="g"),
            bp.PhraseNote(0.04, 0.04, "h", 1.1, 5200.0, flags="g"),
        ]
        compiled_j = bp.compile_phrase(tight_notes, jitter_cfg, seed=13)
        parse_gesture_schedule(compiled_j.schedule_text)
        # Very short single-note expressive profile stays bounded within duration_s.
        tiny = bp.compile_single_note_profile(
            profile="tongued",
            head_key="h",
            pre_stress=1.0,
            attack_pa=7000.0,
            sustain_pa=5000.0,
            attack_rise_s=0.01,
            duration_s=0.02,
            control_rate_hz=700,
        )
        self.assertAlmostEqual(tiny.duration_s, 0.02)
        parse_gesture_schedule(tiny.schedule_text)

    def test_e2e_lower_lip_description_steady_vs_expressive_and_example_json(self) -> None:
        tuba_desc = REPO_ROOT / "data/instruments/descriptions/tuba/description.tsv"
        example_json = REPO_ROOT / "data/instruments/descriptions/tuba/ballad-phrase.example.json"
        with tempfile.TemporaryDirectory() as td:
            out_default = Path(td) / "default"
            out_steady = Path(td) / "steady"
            out_vib = Path(td) / "vibrato"
            w_def = llp.lower_lip_description(tuba_desc, out_default, wanted=["C2"], root=REPO_ROOT)
            w_std = llp.lower_lip_description(
                tuba_desc, out_steady, wanted=["C2"], root=REPO_ROOT, expressive_profile="steady"
            )
            self.assertEqual(w_def, w_std)
            # Confirm legacy steady has exact 2 blow events and 0 lip events.
            self.assertIn("events\t2\n", w_def[0][1])
            self.assertIn("events\t0\n", w_def[0][1])
            # Default optional policy/noise flags emit zero extra lines (byte-identical).
            out_opt_def = Path(td) / "opt_def"
            w_opt_def = llp.lower_lip_description(
                tuba_desc,
                out_opt_def,
                wanted=["C2"],
                root=REPO_ROOT,
                constriction_noise_mode="steady-oldham",
                lip2_tension_policy="fixed",
            )
            self.assertEqual(w_def, w_opt_def)
            out_opt_on = Path(td) / "opt_on"
            w_opt_on = llp.lower_lip_description(
                tuba_desc,
                out_opt_on,
                wanted=["C2"],
                root=REPO_ROOT,
                constriction_noise_mode="stevens-shadle",
            )
            self.assertIn("constriction_noise_mode stevens-shadle\n", w_opt_on[0][1])
            # tuba-cc-open.head has no lip_response_mode2 row, so non-fixed policy must fail closed.
            with self.assertRaises(SystemExit) as ctx_lip2:
                llp.lower_lip_description(
                    tuba_desc,
                    Path(td) / "opt_bad_lip2",
                    wanted=["C2"],
                    root=REPO_ROOT,
                    lip2_tension_policy="matched-ratio",
                )
            self.assertIn("lip_response_mode2", str(ctx_lip2.exception))
            # Synthetic head containing lip_response_mode2 emits lip_response_mode2_tension cleanly.
            syn_head = Path(td) / "syn.head"
            syn_head.write_text(
                (REPO_ROOT / "data/instruments/descriptions/tuba/tuba-cc-open.head").read_text(encoding="utf-8")
                + "lip_response_mode2 244.5 11.0 -0.073\n",
                encoding="utf-8",
            )
            syn_desc = Path(td) / "syn.tsv"
            syn_desc.write_text(
                tuba_desc.read_text(encoding="utf-8").replace(
                    "data/instruments/descriptions/tuba/tuba-cc-open.head",
                    str(syn_head),
                ),
                encoding="utf-8",
            )
            w_syn = llp.lower_lip_description(
                syn_desc,
                Path(td) / "opt_syn",
                wanted=["C2"],
                root=Path("/"),
                lip2_tension_policy="matched-ratio",
            )
            self.assertIn("lip_response_mode2_tension matched-ratio\n", w_syn[0][1])

            for prof in ("tongued", "vibrato", "lyrical"):
                out_p = Path(td) / prof
                w_p = llp.lower_lip_description(
                    tuba_desc,
                    out_p,
                    wanted=["C2"],
                    root=REPO_ROOT,
                    expressive_profile=prof,
                    seed=5,
                    write_sidecar=True,
                )
                fname, ptext = w_p[0]
                self.assertTrue((out_p / f"{fname}.gesture.json").is_file())
                sched = ptext.split("schedule\n", 1)[1]
                parsed = parse_gesture_schedule(sched)
                self.assertGreater(len(parsed["tracks"]["blow"]["events"]), 2)
                self.assertGreater(len(parsed["tracks"]["lip"]["events"]), 0)

            # Verify CLI execution of example tuba ballad phrase JSON.
            out_sched = out_vib / "ballad.gesture"
            out_side = out_vib / "ballad.sidecar.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(HERE / "brass_phrase.py"),
                    str(example_json),
                    "--out-schedule",
                    str(out_sched),
                    "--out-sidecar",
                    str(out_side),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            parsed = parse_gesture_schedule(out_sched.read_text(encoding="utf-8"))
            self.assertLessEqual(len(parsed["tracks"]["blow"]["events"]), 1024)
            side = json.loads(out_side.read_text(encoding="utf-8"))
            self.assertEqual(side["note_count"], 5)
            self.assertEqual(side["phrase_count"], 3)
            self.assertEqual(len(side["valve_transitions"]), 3)


if __name__ == "__main__":
    unittest.main()
