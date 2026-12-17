#!/usr/bin/env python3
"""Verify apps/instrument-explorer/tools/phrases/phrases.py consumes unified description.tsv files
with zero dependence on legacy per-note .performance cards and zero hardcoded SET_DOWN/CARD_ONSET
dicts (bead frankensim-rc-1109-root-3gc12.12.2)."""

from __future__ import annotations

import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[2]
DESC_ROOT = REPO_ROOT / "data/instruments/descriptions"
PHRASES_SCRIPT = REPO_ROOT / "apps/instrument-explorer/tools/phrases/phrases.py"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


class PhrasesUnifiedDescriptionTests(unittest.TestCase):
    def test_g3_flute_played_octave_freezes_only_the_lip_distance(self):
        from flue_instrument_description import FlueInstrumentDescription
        from wind_phrase import flute_played_octave, flute_pressure_pair

        flute = FlueInstrumentDescription.load(DESC_ROOT / "flute/description.tsv")
        base = flute.lower_card("flute-g4-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss"
                                "-outlet-mutual-opening-losses")
        _, held, *_ = flute_pressure_pair(base, flute.lower_card("flute-g4"))
        trace = (DESC_ROOT / "players/flute-g-octave-delacuadra-2008-fig6-reads.tsv").read_text()
        (body, travel), (control, fixed) = (card.split("track\tlip\tjet-length\n")
                                            for card in flute_played_octave(held, trace))
        for card, path in zip(flute_played_octave(held, trace, measured_height=True), (travel, fixed), strict=True):
            self.assertIn("flue 0.00589 0.00078 0.0071 ", card)
            self.assertEqual(card.replace(" 0.00078 ", " 0.00098 "), body + "track\tlip\tjet-length\n" + path)
        self.assertEqual(body, control)
        self.assertIn("jet_length_domain 5.38e-3 7.33e-3\n", body)
        self.assertIn("control_rate_hz\t48000\ntracks\t2\n", body)
        self.assertEqual(travel.splitlines()[:2], fixed.splitlines()[:2])
        pressure = [r.split() for r in body.splitlines() if r.startswith("event\t")]
        self.assertEqual(len(pressure), 35)
        self.assertEqual(pressure[-1][1:], ["1.973e0", "5.4e-2", "pressure-pa", "0e0"])
        self.assertEqual(pressure[18][1:], ["1.047e0", "5.8e-2", "pressure-pa", "5e2"])
        self.assertEqual(float(travel.splitlines()[20].split()[4]), 0.00562)
        for p, a, b in zip(pressure, travel.splitlines()[2:], fixed.splitlines()[2:], strict=True):
            self.assertEqual(a.split()[1:3], p[1:3])
            self.assertEqual(a.split()[:4], b.split()[:4])
            self.assertEqual(float(b.split()[4]), 0.00710)
        with self.assertRaises(ValueError):
            flute_played_octave(held, trace.replace("6553\t", "6434\t"))

        detail = (DESC_ROOT / "players/flute-g-octave-delacuadra-2008-fig6-pressure.txt").read_text()
        fine, _ = flute_played_octave(held, trace, pressure_reads=detail)
        blow, lip = fine.split("track\tlip\tjet-length\n")
        self.assertEqual(lip, travel)
        ramps = [r.split() for r in blow.splitlines() if r.startswith("event\t")]
        self.assertEqual(len(ramps), 506)
        self.assertEqual(ramps[6][1:], ["2.4e-2", "4e-3", "pressure-pa", "1.13e2"])
        self.assertEqual(ramps[-1][1:], ["2.02e0", "7e-3", "pressure-pa", "0e0"])
        with self.assertRaises(ValueError):
            flute_played_octave(held, trace, pressure_reads=detail.rsplit(None, 1)[0])

    def test_g3_flute_slit_shape_preserves_the_played_area_and_breath(self):
        from flue_instrument_description import FlueInstrumentDescription
        from wind_phrase import flute_played_octave, flute_pressure_pair

        flute = FlueInstrumentDescription.load(DESC_ROOT / "flute/description.tsv")
        base = flute.lower_card("flute-g4-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss"
                                "-outlet-mutual-opening-losses")
        _, held, *_ = flute_pressure_pair(base, flute.lower_card("flute-g4"))
        players = DESC_ROOT / "players"
        trace = (players / "flute-g-octave-delacuadra-2008-fig6-reads.tsv").read_text()
        pressure = (players / "flute-g-octave-delacuadra-2008-fig6-pressure.txt").read_text()
        area = (players / "flute-g-octave-delacuadra-2005-fig3-6-area.tsv").read_text()
        commands = set()
        for measured, h in ((True, 0.78), (False, 0.98)):
            pair = flute_played_octave(held, trace, measured_height=measured, pressure_reads=pressure, area_reads=area)
            openings = []
            for card in pair:
                geom = next(r.split() for r in card.splitlines() if r.startswith("flue "))
                self.assertAlmostEqual(float(geom[2]) * 1000, h)
                self.assertIn("controls 180000 35280000\ngesture\n", card)
                prefix, width = card.split("track\tspan\tjet-width\n")
                self.assertIn("control_rate_hz\t24000\ntracks\t3\n", prefix)
                commands.add(prefix.split("track\tblow\t")[1])
                openings.append([float(line.split()[-1]) * 1000 * h for line in width.splitlines()
                                 if line.startswith(("initial\t", "event\t"))])
            moving, fixed = openings
            # Fig. 3.6 counts 8 pixels at launch, 14 at the first maximum,
            # 7 at the last low pitch and 5 at the final sounding point.
            self.assertEqual(len(moving), 36)
            for i, count in ((0, 8), (3, 14), (17, 7), (-2, 5), (-1, 5)):
                self.assertAlmostEqual(moving[i], count * 40 / 97, delta=5e-7)
            self.assertEqual(len(set(fixed)), 1)
            self.assertAlmostEqual(fixed[0], 11 * 40 / 97, delta=5e-7)
        self.assertEqual(len(commands), 1)
        with self.assertRaisesRegex(ValueError, "video grid"):
            flute_played_octave(held, trace, area_reads=area.replace("7368\t", "7369\t"))

        for mode, target in (("measured", moving), ("fixed", fixed)):
            sheets = flute_played_octave(held, trace, pressure_reads=pressure, area_reads=area, sheet_area=mode)
            for i, card in enumerate(sheets):
                prefix, shape = card.split("track\tspan\tjet-width\n")
                self.assertIn("jet_height_min 5.45e-4\ncontrols 240000 75660000\n", prefix)
                self.assertIn("control_rate_hz\t24000\ntracks\t4\n", prefix)
                self.assertIn(prefix.split("track\tblow\t")[1], commands)
                widths, heights = ([float(r.split()[-1]) * 1000 for r in text.splitlines()
                                    if r.startswith(("initial\t", "event\t"))]
                                   for text in shape.split("track\tslit\tjet-height\n"))
                self.assertEqual(len(heights), 351)
                self.assertEqual(len(widths), len(heights))
                self.assertEqual((min(heights), max(heights)), (0.778, 0.778) if i else (0.545, 0.855))
                for w, h, a in zip(widths[::10], heights[::10], target, strict=True):
                    self.assertAlmostEqual(w * h, a, delta=1e-6)
                # The product of linear ramps deviates most from its chord halfway through.
                for j in range(350):
                    error = abs((widths[j+1] - widths[j]) * (heights[j+1] - heights[j])) / 4
                    self.assertLess(error + 1e-6, 0.001)

        # G3. Reconstruct signed jet position from the native angle and the
        # independent distance and height tracks, including between video frames.
        for ratio in (0.24, 0.34, -0.26):
            aimed, fixed = flute_played_octave(held, trace, pressure_reads=pressure, area_reads=area,
                                                sheet_area="measured", aim_ratio=ratio)
            body, angles = aimed.split("track\tangle\tjet-angle\n")
            control, zero = fixed.split("track\tangle\tjet-angle\n")
            self.assertEqual(body, control)
            self.assertIn("controls 200000 64840000\ngesture\n", body)
            self.assertIn("control_rate_hz\t16000\ntracks\t5\n", body)

            def knots(text):
                rows = text.splitlines()
                return [(0, float(rows[0].split()[-1])),
                        *((float(r[1]) + float(r[2]), float(r[4])) for r in map(str.split, rows[2:]))]

            self.assertTrue(all(a == 0 for _, a in knots(zero)))
            lip = knots(body.split("track\tlip\tjet-length\n")[1].split("track\tspan")[0])
            height = knots(body.split("track\tslit\tjet-height\n")[1])
            turns = knots(angles)
            self.assertEqual([t for t, _ in turns], [t for t, _ in height])
            for j, (time, angle) in enumerate(turns):
                i = min(j // 10, len(lip) - 2)
                a, w0 = lip[i]
                b, w1 = lip[i + 1]
                w = w0 + (time - a) / (b - a) * (w1 - w0)
                self.assertAlmostEqual((0.00029 - w * math.tan(angle)) / height[j][1], ratio)

        repeated, rest = flute_played_octave(held, trace, pressure_reads=pressure, area_reads=area,
                                              sheet_area="measured", repeat=True)
        first, cold = (card.split("track\t") for card in (repeated, rest))
        self.assertEqual(first[0], cold[0])
        self.assertIn("output 219600 5 ", first[0])
        self.assertIn("jet 90 1e-6 3 0 sample-clock\n", first[0])
        self.assertIn("control_rate_hz\t12000\ntracks\t4\n", first[0])
        self.assertEqual(first[2:], cold[2:])
        self.assertTrue(all(float(r.split()[-1]) == 0 for r in cold[1].splitlines()[3:510]))
        self.assertEqual(first[1].splitlines()[509:], cold[1].splitlines()[509:])
        for section in first[1:]:
            events = [line.split() for line in section.splitlines()[3:]]
            mid = len(events) // 2
            self.assertEqual(events[mid][1:3], ["2.027e0", "4.8e-2"])
            self.assertEqual(events[mid][4], section.splitlines()[1].split()[-1])
            for a, b in zip(events[:mid], events[mid+1:], strict=True):
                self.assertAlmostEqual(float(b[1]) - float(a[1]), 2.075)
                self.assertEqual(a[2:], b[2:])

        fall = (players / "flute-g-entry-delacuadra-2008-fig6-pressure.txt").read_text()
        trailing, closed = flute_played_octave(held, trace, pressure_reads=pressure, area_reads=area,
                                               sheet_area="measured", repeat=True, entry_reads=fall)
        # G3. The distance includes the open chimney before the foot.
        # Changing the pause cannot change either the path or the lip commands.
        from wind_phrase import flute_acoustic_feedback
        for take in (trailing, closed):
            acoustic = flute_acoustic_feedback(take)
            self.assertEqual(acoustic.replace("jet_feedback acoustic 0.3960188\n", ""), take)
            self.assertIn("jet_feedback acoustic 0.3960188\n", acoustic)
        with self.assertRaises(ValueError):
            flute_acoustic_feedback(trailing.replace("outlet 26 ", "outlet 1000 "))
        a, b = (card.split("track\t") for card in (trailing, closed))
        self.assertEqual(a[0], b[0])
        for take in (a, b):
            # The native work budget grows with the extra pressure events.
            self.assertEqual(take[0].split("controls ")[0], first[0].split("controls ")[0])
            self.assertEqual(take[2:], first[2:])
            self.assertEqual(take[1].splitlines()[-506:], first[1].splitlines()[-506:])
        diffs = [(float(u[1]), float(u[4]), float(v[4])) for u, v in
                 zip(map(str.split, a[1].splitlines()), map(str.split, b[1].splitlines()), strict=True) if u != v]
        self.assertEqual(diffs, [((2027 + 4 * i) / 1000, p, 0) for i, p in
                                 enumerate([38, 28, 31, 21, 19, 11, 4, 5, 5, 3, 2])])

    def test_g3_flute_octaves_shift_only_lip_timing_across_the_same_breath(self):
        from flue_instrument_description import FlueInstrumentDescription
        from wind_phrase import flute_octave, flute_pressure_pair, flute_register_return

        flute = FlueInstrumentDescription.load(DESC_ROOT / "flute/description.tsv")
        reads = (DESC_ROOT / "players/flute-controls-delacuadra-2005-fig3-4-reads.tsv").read_text()
        for note, target, p0, p1, w0, w1, work in (
            ("G4", "G5", 438, 614, 0.00625, 0.00563, 2880000),
            ("A5", "A4", 628, 478, 0.00521, 0.00604, 1440000),
        ):
            stem = f"flute-{note.lower()}"
            bore = stem + "-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss"
            if note == "G4":
                bore += "-outlet-mutual"
            card = flute.lower_card(bore + "-opening-losses")
            _, held, *_ = flute_pressure_pair(card, flute.lower_card(stem))
            other, takes = flute_octave(held, note, reads)
            self.assertEqual(other, target)
            same, marker = takes["together"].split("track\tlip\tjet-length\n")
            domain = next(line for line in same.splitlines() if line.startswith("jet_length_domain "))
            self.assertEqual(list(map(float, domain.split()[1:])), sorted([w0, w1]))
            self.assertIn(f"controls 240000 {work}\n", same)
            self.assertIn("control_rate_hz\t48000\ntracks\t2\n", same)
            self.assertEqual(float(marker.splitlines()[0].split()[2]), w0)
            pressure = [x.split() for x in same.splitlines()[-3:]]
            self.assertEqual([(float(x[1]), float(x[4])) for x in pressure], [(0.65, p1), (1.55, p0), (2.2, 0)])
            for label, lag_ms in (("early", -200), ("together", 0), ("late", 200)):
                breath, travel = takes[label].split("track\tlip\tjet-length\n")
                self.assertEqual(breath, same)
                self.assertEqual(travel.splitlines()[:2], marker.splitlines()[:2])
                events = [x.split() for x in travel.splitlines()[2:]]
                self.assertEqual([(float(x[1]), float(x[2]), x[3], float(x[4])) for x in events],
                                 [((650 + lag_ms) / 1000, 0.1, "length-m", w1),
                                  ((1550 + lag_ms) / 1000, 0.1, "length-m", w0)])
            with self.assertRaises(ValueError):
                flute_octave(held, "G4" if note == "A5" else "A5", reads)
            with self.assertRaises(ValueError):
                flute_octave(held, note, reads.replace(f"\t{target}\t", "\tmissing\t"))

            # G3: identical cards except for one target width. The third
            # track shares the two length ramps and never retimes the breath.
            _, widths = flute_octave(held, note, reads, vary_width=True)
            start, middle = (0.00589, 0.00440) if note == "G4" else (0.00421, 0.00505)
            moving, fixed = (widths[k].splitlines() for k in ("moving", "fixed"))
            self.assertEqual(moving[:-2], fixed[:-2])
            self.assertEqual(moving[-1], fixed[-1])
            self.assertEqual(moving[-2].split()[:-1], fixed[-2].split()[:-1])
            self.assertEqual([float(line.split()[-1]) for line in (moving[-4], moving[-2], fixed[-2], moving[-1])],
                             [start, middle, start, start])
            self.assertIn(domain, moving)
            self.assertIn("control_rate_hz\t24000", moving)
            self.assertIn("tracks\t3", moving)
            self.assertIn(f"controls 180000 {1920000 if note == 'G4' else 1200000}", moving)
            self.assertEqual([r for r in takes["together"].splitlines() if r.startswith("event\t")],
                             [r for r in moving[:-5] if r.startswith("event\t")])

            low = "A4" if note == "A5" else note
            high, down = flute_register_return(held, low, reads)
            self.assertEqual(high, low[0] + "5")
            reach, direct = (down[k].splitlines() for k in ("reach", "press"))
            diffs = [(a, b) for a, b in zip(reach, direct, strict=True) if a != b]
            self.assertEqual(len(diffs), 1)
            self.assertEqual(diffs[0][0], "event\t1.55e0\t1e-1\tlength-m\t7.5e-3")
            self.assertEqual(float(diffs[0][1].split()[-1]), max(w0, w1))
            self.assertIn("event\t1.55e0\t1e-1\tpressure-pa\t3.32e2", reach)
            self.assertIn("control_rate_hz\t24000", reach)
            self.assertEqual(next(r.split()[-1] for r in reach if r.startswith("jet_length_domain ")), "7.5e-3")
            restored = [float(r.split()[-1]) for r in reach if r.startswith("event\t1.85e0\t")]
            self.assertEqual(restored, [min(p0, p1), max(w0, w1), max(start, middle)])
            if low == "G4":
                _, softer = flute_register_return(held, low, reads, dip_pa=234.9)
                for path, original in down.items():
                    self.assertEqual(softer[path], original.replace(
                        "event\t1.55e0\t1e-1\tpressure-pa\t3.32e2", "event\t1.55e0\t1e-1\tpressure-pa\t2.349e2"))
                for invalid in (0, 438, math.nan):
                    with self.assertRaises(ValueError):
                        flute_register_return(held, low, reads, dip_pa=invalid)
            with self.assertRaises(ValueError):
                flute_register_return(held, low, reads.replace("\tD4\t", "\tmissing\t"))

    def test_g3_low_a_starts_on_its_own_mouth_and_keeps_the_a_fingering(self):
        from flue_instrument_description import FlueInstrumentDescription
        from wind_phrase import flute_octave, flute_pressure_pair

        flute = FlueInstrumentDescription.load(DESC_ROOT / "flute/description.tsv")
        card = flute.lower_card("flute-a5-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss-opening-losses")
        held = flute_pressure_pair(card, flute.lower_card("flute-a5"))[1]
        reads = (DESC_ROOT / "players/flute-controls-delacuadra-2005-fig3-4-reads.tsv").read_text()
        target, low = flute_octave(held, "A4", reads, vary_width=True)
        _, high = flute_octave(held, "A5", reads, vary_width=True)
        self.assertEqual(target, "A5")
        start, gesture = low["moving"].split("gesture\n")
        changed = [a for a, b in zip(start.splitlines(), high["moving"].split("gesture\n")[0].splitlines(),
                                    strict=True) if a != b]
        self.assertEqual([a.split()[0] for a in changed], ["flue", "jet_response", "window"])
        self.assertEqual(changed[0].split()[1:4], ["0.00505", "0.00098", "0.00604"])
        self.assertTrue(changed[1].endswith("reference-pa 4.78e2"))
        self.assertEqual(changed[2].split()[5], "0.0052742")
        self.assertEqual([float(r.split()[-1]) for r in gesture.splitlines() if r.startswith(("event\t", "initial\t"))],
                         [0, 478, 628, 478, 0, .00604, .00521, .00604, .00505, .00421, .00505])
        self.assertEqual(low["fixed"], low["moving"].replace("length-m\t4.21e-3", "length-m\t5.05e-3"))
        with self.assertRaises(ValueError):
            flute_octave(held.replace("open-strip source", "open-strip source contraction"), "A4", reads)

    def test_g3_flute_offset_moves_the_jet_only_during_the_hold(self):
        from flue_instrument_description import FlueInstrumentDescription
        from wind_phrase import flute_audio_controls, flute_offset_pair, flute_pressure_pair

        flute = FlueInstrumentDescription.load(DESC_ROOT / "flute/description.tsv")
        card = flute.lower_card("flute-a5-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss-opening-losses")
        moving, held, *_ = flute_pressure_pair(card, flute.lower_card("flute-a5"))
        turn, fixed = flute_offset_pair(held)
        self.assertEqual(fixed, flute_audio_controls(held))
        same, angle = turn.split("track\tangle\tjet-angle\n")

        def common(text):
            return [line for line in text.splitlines() if not line.startswith(("controls ", "tracks\t"))]

        self.assertEqual(common(same), common(fixed))
        self.assertIn("control_rate_hz\t48000\ntracks\t2\n", turn)
        events = [line.split() for line in angle.splitlines()[2:]]
        self.assertEqual([float(r[1]) for r in events], [0.4, 0.9, 1.5])
        self.assertEqual([float(r[2]) for r in events], [0.2, 0.3, 0.2])
        for event, expected in zip(events, (0.49, -0.01, 0.29 / 0.98), strict=True):
            self.assertEqual(event[3], "angle-rad")
            self.assertAlmostEqual((0.29 - 5.21 * math.tan(float(event[4]))) / 0.98, expected)
        with self.assertRaises(ValueError):
            flute_offset_pair(moving)
        with self.assertRaises(ValueError):
            flute_offset_pair(held.replace("0.00521 0.00029", "0 0.00029"))

    def test_g3_flute_release_joins_player_columns_before_the_modeled_continuation(self):
        from flue_instrument_description import FlueInstrumentDescription
        from wind_phrase import (flute_a4_motion, flute_a4_release, flute_a5_vibrato, flute_momentum_pair, flute_pressure_pair,
                                 flute_release_pair, flute_vibrato, flute_vibrato_aim)

        flute = FlueInstrumentDescription.load(DESC_ROOT / "flute/description.tsv")
        card = flute.lower_card("flute-a5-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss-opening-losses")
        moving, held, *_ = flute_pressure_pair(card, flute.lower_card("flute-a5"))
        reads = (DESC_ROOT / "players/flute-a5-release-delacuadra-2005-fig3-4-reads.tsv").read_text()
        trace, quick, at = flute_release_pair(moving, reads)
        def events(text):
            return [line.split() for line in text.splitlines() if line.startswith("event\t")]
        tail = events(trace)[-4:]
        self.assertEqual(events(trace)[:-4], events(moving)[:43])
        self.assertEqual(events(quick)[:-1], events(trace)[:-4])
        self.assertEqual(float(events(quick)[-1][1]), at)
        self.assertEqual(float(events(quick)[-1][2]), 0.0105)
        self.assertEqual([float(e[4]) for e in tail], [437.8, 214.9, 52.7, 0.0])
        for i, e in enumerate(tail):
            self.assertAlmostEqual(float(e[1]), at + i / 43)
            self.assertAlmostEqual(float(e[2]), 1 / 43)
        for take in (trace, quick):
            self.assertIn("control_rate_hz\t48000\n", take)
            self.assertIn("output 69600 ", take)
            self.assertIn("reference-pa 6.28e2", take)
        with self.assertRaises(ValueError):
            flute_release_pair(held, reads)

        bore = "flute-d4-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss-outlet-mutual-opening-losses"
        d4 = flute_pressure_pair(flute.lower_card(bore), flute.lower_card("flute-d4"))[1]
        points = (DESC_ROOT / "players/flute-controls-delacuadra-2005-fig3-4-reads.tsv").read_text()
        long, short, start = flute_a4_release(held, d4, points, trace)
        rise = events(long)[:-4]
        self.assertEqual(rise, events(short)[:-1])
        self.assertEqual([e[1:3] for e in rise], [e[1:3] for e in events(d4)[:-1]])
        self.assertEqual([float(e[4]) for e in rise], [round(478 * float(e[4]) / 332, 1) for e in events(d4)[:-1]])
        self.assertEqual([float(e[4]) for e in events(long)[-4:]], [366.1, 179.7, 44.1, 0])
        self.assertAlmostEqual(start, at - 0.05 + 12 / 43)
        self.assertEqual(float(events(long)[-4][1]), start)
        self.assertEqual([float(v) for v in events(short)[-1][1:3]], [start, 0.0105])
        for take in (long, short):
            self.assertIn("control_rate_hz\t24000\ntracks\t1", take)
            self.assertIn("flue 0.00505 0.00098 0.00604 ", take)
            self.assertIn("reference-pa 4.78e2", take)
        with self.assertRaises(ValueError):
            flute_a4_release(held, d4, points, quick)

        # G3. An integer number of pressure cycles fits inside each hold.
        # The A4 case also preserves every column of the longer release.
        a4, _, _ = flute_a4_release(held, d4, points, trace, long_jet=True)
        self.assertIn("flue 0.00505 0.00098 0.00657 ", a4)
        self.assertEqual(events(a4), events(long))
        g4 = flute_pressure_pair(flute.lower_card(bore.replace("-d4-", "-g4-")), flute.lower_card("flute-g4"))[1]
        c5 = flute_momentum_pair(flute.lower_card(
            "flute-c5-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss-opening-losses"))[1]
        self.assertIn("reference-pa 4.52e2", c5)
        for base, count, tail_len in ((d4, 7, 1), (g4, 9, 1), (a4, 4, 4), (c5, 9, 1), (held, 9, 1)):
            wave, level, release, cycles = flute_vibrato(base)
            self.assertEqual(cycles, count)
            self.assertEqual(wave.split("controls ")[0], level.split("controls ")[0])
            self.assertTrue(all("control_rate_hz\t48000\ntracks\t1" in c for c in (wave, level)))
            attack, ending = events(base)[:-tail_len], events(base)[-tail_len:]
            self.assertEqual(events(level), attack + ending)
            self.assertEqual(events(wave)[:len(attack)], attack)
            self.assertEqual(events(wave)[-tail_len:], ending)
            self.assertEqual(release, float(ending[0][1]))
            ramps = events(wave)[len(attack):-tail_len]
            self.assertEqual(len(ramps), 20 * cycles)
            ref = float(attack[-1][4])
            for i, e in enumerate(ramps):
                self.assertEqual([float(e[1]), float(e[2])], [(40 + i) / 100, 0.01])
                self.assertAlmostEqual(float(e[4]) / ref, 1 + 0.1 * math.sin(math.tau * (i + 1) / 20))
            self.assertEqual(float(ramps[-1][4]), ref)
            turns = flute_vibrato_aim(wave, cycles)
            for take in turns.values():
                self.assertEqual(events(take)[:len(events(wave))], events(wave))
                self.assertIn("control_rate_hz\t48000\ntracks\t2", take)
            inward, outward = (events(turns[k])[-len(ramps):] for k in ("in", "out"))
            self.assertGreater(float(inward[4][4]), 0)
            self.assertEqual(float(inward[-1][4]), 0)
            flue = next(line.split() for line in base.splitlines() if line.startswith("flue "))
            h, length, offset = map(float, flue[2:5])
            self.assertAlmostEqual((offset - length * math.tan(float(outward[4][4]))) / h, 0.49)
            for left, right, breath in zip(inward, outward, ramps, strict=True):
                self.assertEqual(left[1:3], breath[1:3])
                self.assertEqual(left[1:3], right[1:3])
                self.assertEqual(float(left[4]), -float(right[4]))
        with self.assertRaises(ValueError):
            flute_vibrato(moving)

        pulses = (DESC_ROOT / "players/flute-a5-vauthrin-fig8-10-pressure.txt").read_text()
        take = flute_a5_vibrato(held, pulses)
        self.assertEqual(take.split("controls ")[0], held.split("controls ")[0])
        self.assertEqual([events(take)[0], events(take)[-1]], events(held))
        breathing = events(take)[1:-1]
        self.assertEqual([float(r[1]) for r in breathing], [i / 100 for i in range(40, 175)])
        self.assertTrue(all(float(r[2]) == 0.01 for r in breathing))
        pressure = [float(r[4]) for r in breathing]
        self.assertEqual((pressure[0], min(pressure), max(pressure), pressure[-1]), (621.5, 580.6, 660.9, 628))
        with self.assertRaises(ValueError):
            flute_a5_vibrato(held, pulses.rsplit(None, 1)[0])
        with self.assertRaises(ValueError):
            flute_a5_vibrato(g4, pulses)

        # The 18 printed A4 columns play once at their original pace. A
        # common ramp back to the median joins the borrowed release.
        data = (DESC_ROOT / "players/flute-a4-delacuadra-2005-fig3-4-reads.tsv").read_text()
        takes, stop = flute_a4_motion(long, data)
        self.assertAlmostEqual(stop, (12 + 18 + 1) / 43)
        static, breath, both = (events(takes[k]) for k in ("level", "breath", "both"))
        self.assertEqual(static[:12], rise)
        self.assertEqual(static[:12], breath[:12])
        self.assertEqual(static[30:], breath[30:])
        self.assertEqual(breath[:35], both[:35])
        self.assertEqual([float(e[4]) for e in static[12:31]], [478] * 19)
        self.assertEqual([float(breath[i][4]) for i in (12, 18, 26, 30)], [454.1, 445.9, 539.2, 478])
        scaled, end = flute_a4_motion(long, data, geometry="scaled")
        self.assertEqual(end, stop)
        for key, original in takes.items():
            flue = next(r for r in scaled[key].splitlines() if r.startswith("flue ")).split()
            self.assertAlmostEqual(float(flue[4]) / float(flue[2]), 0.24)
            self.assertEqual(scaled[key], original.replace("0.00604 0.00029 0 0", "0.00604 0.0002352 0 0"))
        with self.assertRaises(ValueError):
            flute_a4_motion(long.replace("0.00029 0 0", "0.00029 0.02 0"), data, geometry="scaled")
        farther, end = flute_a4_motion(long, data, geometry="distance")
        self.assertEqual(stop, end)
        for key, original in takes.items():
            expected = (original.replace("0.00604 ", "0.00657 ")
                        .replace("6.04e-3", "6.57e-3").replace("6.25e-3", "6.78e-3"))
            self.assertEqual(farther[key], expected)
        with self.assertRaises(ValueError):
            flute_a4_motion(long, data, geometry="unknown")
        self.assertEqual(len(both), 35 + 2 * 19)
        for offset, initial, moved in ((35, 0.00604, 0.00625), (54, 0.00505, 0.00463)):
            lip = both[offset:offset + 19]
            self.assertEqual([e[1:3] for e in lip], [e[1:3] for e in both[12:31]])
            self.assertEqual({float(e[4]) for e in lip}, {initial, moved})
            self.assertEqual(float(lip[-1][4]), initial)
            self.assertEqual({float(e[4]) for e in breath[offset:offset + 19]}, {initial})
        with self.assertRaises(ValueError):
            flute_a4_motion(long, data.replace("227\t38", "228\t38"))

    def test_g3_flute_strip_loss_keeps_the_jet_and_recorder_coefficient(self):
        from flue_instrument_description import FlueInstrumentDescription
        from wind_phrase import flute_audio_controls, flute_strip_loss

        flute = FlueInstrumentDescription.load(DESC_ROOT / "flute/description.tsv")
        card = flute.lower_card("flute-a5-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss-opening-losses")
        area = "jet_forcing_area open-strip source"
        strip = flute_strip_loss(card)
        self.assertIn(area + " contraction\n", strip)
        self.assertEqual(strip.replace(area + " contraction", area), card)
        self.assertEqual(flute_strip_loss(flute_audio_controls(card)), flute_audio_controls(strip))
        for invalid in (strip, card.replace(area, "jet_forcing_area open-strip"),
                        card.replace("mouth_loss contraction", "mouth_loss none"),
                        card.replace("window embouchure", "window rectangle")):
            with self.assertRaises(ValueError):
                flute_strip_loss(invalid)

    def test_g3_flute_audio_clock_preserves_events_and_accounts_for_both_tracks(self):
        from flue_instrument_description import FlueInstrumentDescription
        from wind_phrase import flute_audio_controls, jet_angle

        flute = FlueInstrumentDescription.load(DESC_ROOT / "flute/description.tsv")
        card = flute.lower_card("flute-a5-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss-opening-losses")
        for source, tracks in ((card, 1), (jet_angle(card, [(0.4, .02, .03)]), 2)):
            result = flute_audio_controls(source)
            events = sum(line.startswith("event\t") for line in source.splitlines())
            work = 120000 * (tracks * (tracks + 1) + events)
            self.assertIn(f"controls {tracks * 120000} {work}\n", result)
            self.assertIn("control_rate_hz\t48000\n", result)
            self.assertEqual(source.split("tracks\t")[1], result.split("tracks\t")[1])
        with self.assertRaises(ValueError):
            flute_audio_controls(card.replace("output 120000 ", "output 262145 "))

    def test_g3_flute_drive_changes_only_momentum_on_four_fingerings(self):
        from flue_instrument_description import FlueInstrumentDescription
        from wind_phrase import flute_momentum_pair, flute_pressure_pair

        flute = FlueInstrumentDescription.load(DESC_ROOT / "flute/description.tsv")
        for note, pressure in (("d4", 332), ("g4", 438), ("c5", 452), ("a5", 628)):
            with self.subTest(note=note):
                stem = f"flute-{note}"
                bore = stem + "-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss"
                if note in ("d4", "g4"):
                    bore += "-outlet-mutual"
                held = flute.lower_card(bore + "-opening-losses")
                if note != "c5":
                    held = flute_pressure_pair(held, flute.lower_card(stem))[1]
                profile, lumped, plateau, stop = flute_momentum_pair(held)
                self.assertEqual(plateau, pressure)
                self.assertEqual(stop, float(held.splitlines()[-1].split()[1]))
                self.assertEqual(profile.split("gesture\n")[-1], held.split("gesture\n")[-1])
                self.assertIn("jet_swing_limit fletcher-1976\njet_cut_width station\n", profile)
                self.assertIn("momentum_drive bickley-profile\n", profile)
                self.assertEqual(profile.replace("momentum_drive bickley-profile\n",
                                                 "momentum_drive 1\n"), lumped)
                if note != "c5":
                    self.assertIn(held, (profile, lumped))
                with self.assertRaises(ValueError):
                    flute_momentum_pair(lumped.replace("momentum_drive 1\n", "momentum_drive 2.6\n"))

    def test_g3_flute_hold_changes_only_the_pressure_between_attack_and_release(self):
        from flue_instrument_description import FlueInstrumentDescription
        from wind_phrase import flute_pressure_pair, flute_receiver

        flute = FlueInstrumentDescription.load(DESC_ROOT / "flute/description.tsv")
        for note, expected in [("d4", 332), ("g4", 438), ("a5", 628)]:
            with self.subTest(note=note):
                stem = f"flute-{note}"
                bore = stem + "-pf661-5ft-unflanged-exact-held-flow-bore-and-chimney-loss"
                if note != "a5":
                    bore += "-outlet-mutual"
                original = flute.lower_card(bore + "-opening-losses")
                moving, held, pressure, change, release = flute_pressure_pair(original, flute.lower_card(stem))
                self.assertEqual(pressure, expected)
                ref = next(line.split()[-1] for line in flute.lower_card(stem).splitlines()
                           if line.startswith("event\t"))
                self.assertIn(f"jet_response forced-bickley 0.1 90 reference-pa {ref}\n", moving)
                self.assertEqual(moving.replace(f" reference-pa {ref}\n", "\n"), original)
                body, events = moving.split("events\t")
                out, control = held.split("events\t")
                self.assertEqual(body, out)
                rows = events.splitlines()[1:]
                kept = control.splitlines()[1:]
                count = len(kept) - 1
                self.assertEqual(kept[:count], rows[:count])
                self.assertEqual(kept[-1], rows[-1])
                self.assertEqual(float(kept[-2].split()[-1]), pressure)
                self.assertNotIn(pressure, [float(r.split()[-1]) for r in kept[:-2]])
                self.assertGreater(max(float(r.split()[-1]) for r in rows), pressure)
                self.assertEqual(change, float(rows[count].split()[1]))
                self.assertEqual(release, float(rows[-1].split()[1]))
                for angle in (-30, 30):
                    turned = flute_receiver(held, angle)
                    changes = [(a.split(), b.split()) for a, b in zip(
                        held.splitlines(), turned.splitlines(), strict=True) if a != b]
                    (before, after), = changes
                    self.assertEqual(after[0], "receiver")
                    self.assertEqual(after[2], before[2])
                    self.assertEqual(after[4:], before[4:])
                    dx = float(after[1]) - float(before[1])
                    z = float(after[3])
                    self.assertAlmostEqual(math.hypot(dx, z), float(before[3]), places=10)
                    self.assertAlmostEqual(math.degrees(math.atan2(dx, z)), angle, places=9)

    def test_g3_cello_controls_reuse_the_stroke_and_delay_only_distance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            subprocess.run([sys.executable, "-IB", str(PHRASES_SCRIPT), str(DESC_ROOT), folder,
                            "--cello-motion", "all"], check=True, capture_output=True)
            pairs = [p for p in json.loads((root / "plan.json").read_text()).values() if p["kind"] == "bow-motion"]
            self.assertEqual(len(pairs), 20)
            self.assertEqual(len({p["native"] for p in pairs}), 4)
            self.assertEqual(len({p["control"] for p in pairs}), 20)
            jobs = (root / "jobs.txt").read_text().splitlines()
            for name in {p[key] for p in pairs for key in ("native", "control")}:
                self.assertEqual(sum(row.startswith(f"ensemble {name} ") for row in jobs), 1)
            for p in pairs:
                bow = p["bow_motion"]
                if bow["held"] == "lag":
                    speed, station = zip(*bow["sim"])
                    other_speed, delayed = zip(*bow["control"])
                    self.assertEqual(speed, other_speed)
                    self.assertEqual(station[:-36], delayed[36:])
                    self.assertNotEqual(station, delayed)

    def test_g3_whistle_rest_is_shared_at_the_same_breath_noise_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            subprocess.run([sys.executable, "-I", str(PHRASES_SCRIPT), str(DESC_ROOT), folder,
                            "--whistle-jet", "--clare-holes", "corrected"], check=True, capture_output=True)
            plan = json.loads((root / "plan.json").read_text())
            short, long = [plan["tin-whistle/pressure-change" + suffix] for suffix in ("", "-long")]
            self.assertEqual(short["rest"], long["rest"])
            self.assertEqual(short["entry_s"], long["entry_s"])
            self.assertIn("freezes the jet's history", long["how"])
            self.assertEqual((short["start_s"], long["start_s"]), (1.25, 0))
            a, b, rest = [(root / name).with_suffix(".performance").read_text().splitlines()
                          for name in (short["native"], long["native"], short["rest"])]
            self.assertEqual(a[:-4], b[:-4])
            self.assertEqual(a[:-5], rest[:-3])
            self.assertEqual(a[-2:], b[-2:])
            self.assertEqual(a[-2:], rest[-2:])
            self.assertNotEqual(a[-4:-2], b[-4:-2])
            self.assertIn("jet 90 0 3 0", a)
            self.assertTrue(any(line.startswith("jet_noise ") for line in a))
            self.assertEqual(sum(line.startswith("duct_node closed-hole ") and " matching series " in line
                                 for line in a), 4)

    def test_phrases_script_has_no_hardcoded_set_down_or_card_onset(self) -> None:
        text = PHRASES_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("SET_DOWN =", text)
        self.assertNotIn("CARD_ONSET =", text)

    def test_phrases_runs_from_unified_descriptions_alone_with_zero_legacy_cards(self) -> None:
        # Stage a descriptions tree containing ONLY unified description.tsv files (plus trumpet head/render.sh)
        # and ZERO legacy per-note .performance files!
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            staged_desc = root / "descriptions"
            for fam in ("violin", "viola", "cello", "double-bass", "tin-whistle", "pan-pipes", "voice",
                        "recorder", "organ", "flute"):
                dst = staged_desc / fam
                dst.mkdir(parents=True)
                shutil.copy2(DESC_ROOT / fam / "description.tsv", dst / "description.tsv")
            trumpet_dst = staged_desc / "trumpet"
            trumpet_dst.mkdir(parents=True)
            shutil.copy2(DESC_ROOT / "trumpet/trumpet-open.head", trumpet_dst / "trumpet-open.head")
            shutil.copy2(DESC_ROOT / "trumpet/render.sh", trumpet_dst / "render.sh")

            # Confirm zero legacy .performance files exist in staged_desc
            self.assertEqual(list(staged_desc.rglob("*.performance")), [])

            out_from_unified = root / "out-unified"
            out_from_repo = root / "out-repo"
            r1 = subprocess.run(
                [sys.executable, str(PHRASES_SCRIPT), str(staged_desc), str(out_from_unified)],
                capture_output=True,
                text=True,
                check=True,
            )
            r2 = subprocess.run(
                [sys.executable, str(PHRASES_SCRIPT), str(DESC_ROOT), str(out_from_repo)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(r1.stdout.strip(), "140 renders, 36 phrases")
            self.assertEqual(r2.stdout.strip(), "140 renders, 36 phrases")

            plan = json.loads((out_from_unified / "plan.json").read_text())
            for fam in ("flute", "pan-pipes"):
                pair = plan[f"{fam}/jet-angle"]
                moving, fixed = [(out_from_unified / pair[k]).with_suffix(".performance").read_text()
                                 for k in ("native", "fixed")]
                breath, tilt = moving.split("track\tangle\tjet-angle\n")
                self.assertEqual(breath, fixed.replace("tracks\t1\n", "tracks\t2\n"))
                self.assertNotIn("sample-clock", fixed)
                self.assertEqual(tilt.splitlines(), [
                    "initial\tangle-rad\t0e0", "events\t3",
                    "event\t4e-1\t2e-2\tangle-rad\t3e-2",
                    "event\t5.45e-1\t2e-2\tangle-rad\t-2e-2",
                    "event\t7.45e-1\t1e-2\tangle-rad\t0e0"])
            for fam in ("tin-whistle", "pan-pipes", "organ", "recorder", "flute"):
                pair = plan[f"{fam}/pressure-change"]
                def card(key):
                    return (out_from_unified / pair[key]).with_suffix(".performance").read_text()
                body, played = card("native").split("events\t")
                other, rest = card("rest").split("events\t")
                self.assertEqual(body, other)
                if fam in ("flute", "organ"):
                    self.assertIn(" reference-pa " + {"flute": "3.32e2", "organ": "3.6e2"}[fam] + "\n", body)
                if fam != "recorder":
                    self.assertIn("jet 90 1e-6 3 0 sample-clock\n", body)
                    self.assertIn("same random draws", pair["how"])
                self.assertEqual(len(played.splitlines()) - 1, 2 * int(rest.splitlines()[0]))
                self.assertTrue(played.endswith(rest.split("\n", 1)[1]))

            short = plan["recorder/pressure-change"]
            long = plan["recorder/pressure-change-long"]
            self.assertNotIn("freezes the jet's history", long["how"])
            self.assertEqual(short["rest"], long["rest"])
            self.assertEqual(short["seq"], long["seq"])
            self.assertEqual(short["entry_s"], long["entry_s"])
            self.assertEqual((short["start_s"], long["start_s"]), (1.25, 0))
            self.assertEqual(long["seq"][0][1], .46)
            def records(phrase):
                return (out_from_unified / phrase["native"]).with_suffix(".performance").read_text().splitlines()
            a, b = records(short), records(long)
            self.assertEqual(a[:-4], b[:-4])
            self.assertEqual(a[-2:], b[-2:])
            self.assertNotEqual(a[-4:-2], b[-4:-2])
            self.assertIn("jet 90 0 3 0", a)
            self.assertTrue(any(line.startswith("jet_noise ") for line in a))

            notes = plan["tin-whistle/melody"]["notes"]
            # The first two beats have the same pressure events as the
            # comparison, but only the paired job opts into the new clock.
            paired = plan["tin-whistle/pressure-change"]["native"]
            self.assertNotEqual(paired, notes[0]["wav"])
            self.assertEqual(
                (out_from_unified / paired).with_suffix(".performance").read_text().replace(" sample-clock", ""),
                (out_from_unified / notes[0]["wav"]).with_suffix(".performance").read_text(),
            )
            self.assertEqual(len(notes), 15)
            self.assertEqual([i for i, n in enumerate(notes) if n.get("offset_s")], [1, 4, 9, 12, 14])
            for previous, beat in zip(notes, notes[1:]):
                if beat["note"] == previous["note"]:
                    self.assertEqual(beat["wav"], previous["wav"])
                    self.assertEqual(beat["offset_s"], previous["dur"])
                else:
                    self.assertNotEqual(beat["wav"], previous["wav"])

            files_u = sorted(p.relative_to(out_from_unified) for p in out_from_unified.rglob("*") if p.is_file())
            files_r = sorted(p.relative_to(out_from_repo) for p in out_from_repo.rglob("*") if p.is_file())
            self.assertEqual(files_u, files_r)
            self.assertGreaterEqual(len(files_u), 120)
            for rel in files_u:
                self.assertEqual(
                    (out_from_unified / rel).read_bytes(),
                    (out_from_repo / rel).read_bytes(),
                    f"phrases output diverged on {rel}",
                )


if __name__ == "__main__":
    unittest.main()
