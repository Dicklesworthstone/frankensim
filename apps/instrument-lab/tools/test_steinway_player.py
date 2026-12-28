"""G0/G3. String construction and articulation, independent of rendered audio."""
from collections import defaultdict
import csv
import math
from statistics import median
import unittest
from dataclasses import replace

import numpy as np

from cello_alloy import yellow_gold
from steinway_alloy import axial_rigidities
from steinway_fingering import SCALE, plan
from steinway_player import (ACCENT, ACCOMPANY, CATCH, CLEARS, CUT, EVEN, FOOT_DOWN, FOOT_UP,
                             INDIVIDUAL, LEAPS, REACH, RETURN, SHIFT, SHIFTING, STOPS, TOUCH,
                             UNREAD, Reading, KNEE, at_string, reported, pedal_arcs, pedal_moves, pedal_presses,
                             reach, shift_arcs, smooth, table, travel_time)


# Bars in which the reading has a pitch that the engraving does not.
VARIANTS = {21, 22, 26, 38, 52, 53, 83, 85, 109, 140, 148, 182, 183, 186, 188}
# Soft strokes set in tenths of a decibel, at the softest speed their finger
# can reach there. Every other level is in half decibels.
SOFTEST = {"1947", "4203", "4805"}


class Phrased(Reading):
    """The touch before the unevenness and the limits of a hand."""

    def _scatter(self, chance):
        pass

    def _spread(self, chance):
        pass

    def _single(self):
        pass

    def _swell(self):
        pass

    def _accent(self):
        pass

    def _return(self):
        pass


class Declared(Phrased):
    """The written touch, before the levels of the stretches."""

    def _phrase(self):
        pass


class Free(Reading):
    """Before the limits of a hand and a key."""

    def _return(self):
        pass


class Swelled(Free):
    """Before the accents of the accompaniment are widened."""

    def _accent(self):
        pass


class Voiced(Swelled):
    """With the single blows, before the swells are widened."""

    def _swell(self):
        pass


class Uneven(Voiced):
    """Without the single blows and the wider swells, which are not chance."""

    def _single(self):
        pass


class Construction(unittest.TestCase):
    def test_the_core_carries_tension_even_in_the_wound_bass(self):
        # A solid circular core has (EA)^2 = 4 pi E (EI). The measured
        # composite line mass in the scale includes the slipping wrap.
        steel = dict(axial_rigidities())
        metal = yellow_gold()
        gold = dict(axial_rigidities(metal))
        self.assertEqual(sorted(steel), list(range(21, 109)))
        self.assertEqual(gold.keys(), steel.keys())
        with SCALE.open() as file:
            for row in csv.DictReader(line for line in file if not line.startswith("#")):
                key = int(row["midi"])
                e = 212e9 if key <= 40 else 202e9
                ei = float(row["flexural_rigidity_nm2"])
                self.assertAlmostEqual(steel[key]**2/(4*math.pi*e*ei), 1., places=12)
                self.assertAlmostEqual(gold[key]/steel[key], metal.young/e, places=12)


class LeftFoot(unittest.TestCase):
    def test_the_action_moves_only_between_strokes(self):
        reading = Reading()
        launches = sorted(s.launch for s in reading.strokes)
        arcs = list(shift_arcs(reading))
        self.assertEqual(len(arcs), len(SHIFT))
        for a, b in arcs:
            for t in (a + SHIFTING[0], b - SHIFTING[1]):
                self.assertGreater(min(abs(t - x) for x in launches), 9.)
        # Every stroke of the quiet pages, none of the climaxes.
        for bars, held in (((9, 122, 128, 133, 168), {True}),
                           ((1, 29, 63, 109, 137, 173, 204), {False})):
            for bar in bars:
                self.assertEqual({any(a < s.launch < b for a, b in arcs)
                                  for s in reading.strokes if s.bar == bar}, held, bar)


class Opening(unittest.TestCase):
    def test_written_let_off_speeds_survive_chord_voicing(self):
        strokes = {s.source: s for s in Declared().strokes}
        for source, target in INDIVIDUAL.items():
            s = strokes[source]
            if s.voice in ("song", "turn"):
                self.assertEqual(s.velocity, TOUCH*reach(target), source)
            else:
                self.assertGreaterEqual(s.velocity, TOUCH*reach(target), source)
        # Transfer from the singing left thumb to the right-hand line.
        self.assertGreater(strokes["6"].velocity, strokes["7"].velocity)
        self.assertGreater(strokes["12"].velocity, strokes["6"].velocity)
        self.assertLess(strokes["261"].velocity, strokes["279"].velocity)

    def test_accompaniment_keeps_the_share_measured_on_pianists(self):
        self.assertLessEqual(max(s.velocity for s in Reading().strokes), REACH)
        strokes = Declared().strokes
        # G3. Every voice of a full loud bar, on the authored scale.
        bar = [s for s in strokes if s.bar == 3]
        lead = median(s.velocity for s in bar if s.voice == "song")
        for hand, (_, share) in ACCOMPANY.items():
            part = [s.velocity for s in bar if s.hand == hand and s.voice != "song"]
            self.assertGreater(median(part)/lead, .93*share, hand)
            self.assertLess(max(part), lead, hand)

    def test_reported_speeds_become_the_speeds_at_the_strings(self):
        # The map keeps the order of all strokes and has no step at its
        # lower end. Only quiet strokes lose much of their speed.
        speeds = [.05 + .01*i for i in range(600)]
        met = [at_string(v) for v in speeds]
        self.assertTrue(all(b > a > 0 for a, b in zip(met, met[1:])))
        self.assertAlmostEqual(at_string(KNEE-1e-9), at_string(KNEE+1e-9), places=6)
        self.assertLess(at_string(.5)/.5, .8)
        self.assertGreater(at_string(4.)/4., 1.)
        for v in speeds:
            self.assertAlmostEqual(reported(at_string(v)), v, places=9)
        # The strings are met when the reading says, however fast.
        for s in Reading().strokes[:200]:
            self.assertAlmostEqual(s.launch + 2/at_string(s.velocity), s.arrival, places=6)

    def test_a_softer_hammer_of_the_same_grip_arrives_later(self):
        # Goebl (2001): the melody leads by some 30 ms at the strings and
        # by nothing at the key.
        self.assertAlmostEqual(travel_time(.5) - travel_time(1.5), 58.4, delta=.5)
        written = {s.source: s for s in Declared().strokes}
        grips = defaultdict(list)
        for s in Reading().strokes:
            if s.voice != "turn" and "." not in s.source:
                n = written[s.source]
                grips[n.bar, n.arrival, n.hand].append(s)
        first = [max(g, key=lambda s: s.velocity) for g in grips.values()]
        gaps = [(s.arrival-f.arrival, travel_time(s.velocity)-travel_time(f.velocity))
                for f, g in zip(first, grips.values()) for s in g if s is not f]
        later = [real-taken for real, taken in gaps if taken > 10]
        self.assertGreater(len(later), 25)  # enough cases for a median
        self.assertLess(abs(median(later)), 3.)
        # Nothing the reading has parted changes its place.
        order = {s.source: s.arrival for s in Reading().strokes}
        for s in written.values():
            self.assertLess(abs(order[s.source]-s.arrival), 90 if s.voice != "turn" else 1)
        self.assertLess(UNREAD, 20)

    def test_the_hand_is_as_uneven_as_measured_and_no_more(self):
        written = {s.source: s.velocity for s in Phrased().strokes}
        off = defaultdict(list)
        for s in Uneven().strokes:
            if s.source not in LEAPS and at_string(s.velocity) > 1.05*RETURN:
                off[s.voice].append(20*math.log10(s.velocity/written[s.source]))
        self.assertLess(max(map(abs, off.pop("turn"))), 1e-9)
        for voice, x in off.items():
            centre = median(x)
            spread = 1.4826*median(abs(d-centre) for d in x)
            self.assertLess(abs(centre), .25, voice)
            limit = EVEN["song"] if voice == "song" else EVEN["rest"]
            self.assertTrue(.65*EVEN["running"] < spread < 1.15*limit, (voice, spread))

    def test_every_stroke_has_a_level_within_reason(self):
        rows = {r["id"]: (float(r["level"]), float(r["own"])) for r in table("level")}
        self.assertEqual(set(rows), {s.source for s in Declared().strokes})
        for source, pair in rows.items():
            for x in pair:
                steps = 10 if source in SOFTEST else 2
                self.assertAlmostEqual(x*steps, round(x*steps), places=9, msg=source)
            self.assertLess(max(map(abs, pair)), 12.5, source)
        # A stroke gains or loses its own level at the string.
        plain, own = ({s.source: at_string(s.velocity) for s in r.strokes}
                      for r in (Uneven(), Voiced()))
        checked = 0
        for source, (_, x) in rows.items():
            if x and min(plain[source], own[source]) > .13 and own[source] < .98*at_string(REACH):
                self.assertAlmostEqual(20*math.log10(own[source]/plain[source]), x, places=6)
                checked += 1
        self.assertGreater(checked, 1000)

    def test_a_phrase_swells_as_much_as_a_single_pianist(self):
        def swell(strokes):
            parts = []
            for hand in "LR":
                part = [s for s in strokes if s.hand == hand]
                at = np.array([s.arrival/1000 for s in part])
                x = np.array([20*math.log10(at_string(s.velocity)) for s in part])
                parts.append(smooth(at, x, .3)-smooth(at, x, 2))
            return np.concatenate(parts)
        common, played = swell(Voiced().strokes), swell(Swelled().strokes)
        # Ten measured performances: 1.6 to 2.1 dB each.
        self.assertLess(common.std(), 1.6)
        self.assertTrue(1.6 < played.std() < 2.1, played.std())
        # The same shape, only wider.
        self.assertGreater(np.corrcoef(common, played)[0, 1], .97)

    def test_accents_are_widened_in_the_accompaniment_alone(self):
        # Before the fingers of a grip part, which moves arrivals.
        class Together(Free):
            def _spread(self, chance):
                pass

        class Unaccented(Together, Swelled):
            pass

        before, after = Unaccented().strokes, Together().strokes
        level = {s.source: 20*math.log10(at_string(s.velocity)) for s in before}
        part = [s for s in before if s.voice not in ("song", "turn")]
        at = np.array([s.arrival/1000 for s in part])
        # The chance of a single blow is not an accent and stays as it was.
        meant = np.array([level[s.source]-s.chance for s in part])
        accent = {}
        for s, t, own in zip(part, at, meant):
            near = meant[np.abs(at-t) < .75]
            accent[s.source] = own-near.mean() if len(near) >= 4 else 0.
        checked = 0
        for s in after:
            now, was = 20*math.log10(at_string(s.velocity)), level[s.source]
            if s.voice in ("song", "turn"):
                self.assertEqual(now, was, s.source)
            elif min(now, was) > -17.7 and at_string(s.velocity) < .98*at_string(REACH):
                self.assertAlmostEqual(now-was, (ACCENT-1)*accent[s.source], places=6, msg=s.source)
                checked += 1
        self.assertGreater(checked, 2500)

    def test_the_right_foot_moves_once_at_a_time(self):
        arcs = list(pedal_arcs())
        for down, up, depth in arcs:
            self.assertGreaterEqual(up-down, 110)
            self.assertTrue(.2 < depth <= 1.)
        for (_, up, _), (down, _, _) in zip(arcs, arcs[1:]):
            self.assertGreaterEqual(down, up)

    def test_the_foot_takes_the_time_of_a_foot(self):
        presses = list(pedal_presses())
        table_rows = list(pedal_arcs())
        self.assertEqual(len(presses), len(table_rows))
        for (down, _, depth), (start, end, deep, press, release) in zip(table_rows, presses):
            self.assertEqual((down, depth), (start, deep))
            self.assertGreaterEqual(press, 60.)
            self.assertGreaterEqual(release, 90.)
            self.assertGreaterEqual(end-start, press+release-1e-9)
        # The foot may turn round on its way up, never before it rises.
        for (_, end, _, _, release), (start, *_) in zip(presses, presses[1:]):
            self.assertGreater(start, end-release)
        # Only between changes that follow each other at once does it hurry.
        hurried = sum(p < FOOT_DOWN or r < FOOT_UP for _, _, _, p, r in presses)
        self.assertLess(hurried, 20)
        times = [t for t, _ in pedal_moves()]
        self.assertTrue(all(a < b for a, b in zip(times, times[1:])))

    def test_no_press_leaves_the_felts_on_the_strings(self):
        # The solved lever reaches .19 of its travel at a depth of .33 and .52
        # at .65. The felts touch the strings below .33.
        self.assertGreaterEqual(min(depth for _, _, depth in pedal_arcs()), .5)

    def test_a_key_waits_until_the_foot_has_its_string(self):
        free = [(down+CLEARS, up-STOPS) for down, up, _ in pedal_arcs()]
        nearly = 0
        for s in Reading().strokes:
            rest = [a-s.up for a, _ in free if 0 < a-s.up <= CATCH]
            if rest and not any(a <= s.up < b for a, b in free) and s.source not in CUT:
                nearly += 1
        # Only a key that has to speak again is let go that shortly before.
        self.assertLess(nearly, 12)

    def test_no_key_is_asked_back_faster_than_it_returns(self):
        last = {}
        soft = 0
        for s in Reading().strokes:
            before = last.get(s.key)
            if before and s.arrival-before.arrival < 1000:
                self.assertGreater(at_string(s.velocity), RETURN-1e-9, s.source)
                soft += at_string(s.velocity) < RETURN+1e-9
            last[s.key] = s
        # Without the limit the written touch asks for more than that.
        self.assertGreater(soft, 20)

    def test_the_opening_slurs_are_set_down(self):
        reading = Declared()
        top = defaultdict(list)
        for s in reading.strokes:
            if s.voice == "song":
                top[s.bar].append(s)
        # The printed slur leans on the last chord of the bar and ends
        # on the next downbeat. The climb then passes both.
        for bar in (2, 6, 10):
            end = top[bar][0]
            self.assertLess(end.velocity, .87*top[bar-1][-1].velocity, bar)
            self.assertLess(top[bar][1].velocity, end.velocity, bar)
            self.assertGreater(top[bar][-1].velocity, end.velocity, bar)
        # A rest follows the first of them. No finger and no pedal
        # bridges it.
        chord = [s for s in reading.strokes if s.source in map(str, range(19, 26))]
        climb = next(s for s in reading.strokes if s.source == "26")
        held, following = list(pedal_arcs())[4:6]
        self.assertLess(chord[0].arrival, held[0])
        self.assertLess(held[1], climb.launch - 100.)
        self.assertGreater(following[0], held[1] + 100.)
        self.assertLess(max(s.up for s in chord), climb.launch - 100.)

    def test_finger_holds_through_the_answer_after_the_pedal_clears(self):
        reading = Reading()
        line = reading.strokes[:13]
        placed = plan(line)
        self.assertGreater(placed[0]["approach"], 0.)
        self.assertEqual([g["approach"] for g in placed[1:5]], [0.] * 4)
        long_note = line[4]
        self.assertEqual((long_note.key, placed[4]["digit"]), (66, 4))
        first, second, *_ = pedal_arcs()
        # The run down to B4 rings on until F sharp is struck. The foot then
        # clears under the held finger, and is down again before the triad.
        self.assertLess(first[0], line[0].arrival)
        self.assertLess(placed[3]["up"], long_note.arrival)
        self.assertLess(long_note.arrival, first[1])
        self.assertLess(first[1], second[0])
        self.assertLess(second[0], line[5].arrival)
        self.assertGreater(second[1], max(s.arrival for s in line[5:8]))
        self.assertLess(max(s.arrival for s in line[5:8]), placed[4]["up"])
        self.assertLess(placed[4]["up"], line[8].launch)
        self.assertLess(placed[4]["up"], long_note.up)
        # G3. A written rest before the answer overrides that overlap.
        short = line.copy()
        short[4] = replace(long_note, up=line[5].launch - 100.)
        self.assertLess(plan(short)[4]["up"], short[4].up)

    def test_every_written_note_is_struck_or_held(self):
        # The engraving's MIDI file strikes a tied note again. The pianist
        # does not, and keeps the key down for the whole written span.
        reading = Reading()
        struck = {(r["id"].split(".")[0], int(r["key"])) for r in reading.reading}
        sounding = defaultdict(list)
        for s in reading.strokes:
            sounding[s.key].append((s.arrival, s.up))
        silent = set()
        for i, n in reading.notes.items():
            if n.bar not in reading.starts or n.length < 48 or (i, n.key) in struck:
                continue
            middle = reading.time(reading.starts[n.bar] + (n.tick+n.length/2)/384)
            if not any(a <= middle <= up for a, up in sounding[n.key]):
                silent.add(n.bar)
        # Kissin has other notes than this engraving in these bars.
        self.assertEqual(silent, VARIANTS)
        # D sharp resolves to E, and bar 107 opens on the whole chord.
        for bar, key in ((65, 64), (107, 72), (107, 76), (107, 80), (136, 80), (140, 77)):
            self.assertTrue(any(s.bar == bar and s.key == key for s in reading.strokes), (bar, key))
        held = next(s for s in reading.strokes if s.bar == 78 and s.key == 67 and s.arrival > 212000)
        self.assertGreater(held.up, reading.time(reading.starts[78]+2.9))

    def test_no_finger_is_held_through_its_next_attack(self):
        reading = Reading()
        line = reading.strokes
        grips = {}
        release = {}
        for stroke, grip in zip(line, plan(line), strict=True):
            digit = (grip["hand"], grip["digit"])
            grips[stroke.source] = (digit, grip["up"])
            for owner in (digit, stroke.key):
                self.assertLess(release.get(owner, 0.), stroke.launch, stroke.source)
                release[owner] = grip["up"]
            self.assertGreater(grip["up"], stroke.launch, stroke.source)

        self.assertEqual([grips[k][0] for k in ("2889", "2890")], [("R", 5), ("R", 4)])
        hand, up = grips["699"]
        self.assertEqual(hand, ("L", 5))
        bass = next(s for s in line if s.source == "699")
        leap = next(s for s in line if s.source == "701")
        # Time the change *during* the short finger contact. The lever
        # is still rising as the foot takes the bass from the fifth.
        self.assertTrue(any(bass.arrival < down < up < leap.arrival < end
                            for down, end, _ in pedal_arcs()))


if __name__ == "__main__":
    unittest.main()
