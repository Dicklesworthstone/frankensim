"""Kinematics and actual digit histories. CELLO_TAKES may name the
--recital --performer output with wood at the root or in wood/, gold
in gold/ and, if available, the shared bow experiment in shared/.
"""
import os
from pathlib import Path
import unittest

import numpy as np
import cello_player as hand
import cello_prelude as p


class Cellist(unittest.TestCase):
    def test_positions(self):
        """G0. Neither a third simultaneous contact nor an out-of-range
        stop can be rescued by increasing the bow pressure."""
        with self.assertRaisesRegex(ValueError, "No finger position"):
            hand.fingering([[50, 100, 0, 27, 1]], [50], p.strings(), p.OPEN)
        for strings in ([0, 1, 2], [0, 2], [0, 3]):
            control = np.zeros((25, 4, 4))
            control[12, strings, 3] = 1.
            with self.assertRaisesRegex(ValueError, "reach"):
                hand.right_arm(control, np.full(25, .3), p.strings(), np.zeros(4))

    def test_marked_string(self):
        """G0. Two appearances of one pitch can call for different strings."""
        notes = [[50, 500, 2, 52, 1], [500, 950, 2, 52, 2]]
        args = notes, [50, 500], p.strings(p.yellow_gold()), p.GOLD_OPEN
        stops = hand.fingering(*args, on_string={0: 2, 1: 3})
        self.assertEqual([s.wire for s in stops], [2, 3])
        self.assertGreater(stops[0].finger, 0)
        self.assertEqual(stops[1].finger, 0)
        with self.assertRaisesRegex(ValueError, "Unreachable string"):
            hand.fingering(*args, on_string={0: 0})

    def test_trill_then_fifth(self):
        """G3. Do not flatten a finger early, masking a lower neighbour."""
        same = hand.Fingering(1, 2, .14, .15)
        higher = hand.Fingering(1, 3, .17, .15)
        lower = hand.Fingering(2, 1, .08, .15)
        other = hand.Fingering(2, 2, .14, .15)
        notes = [[100, 300, 1, 47, 1], [300, 500, 1, 48, 1],
                 [300, 500, 2, 52, 1], [500, 700, 1, 47, 1],
                 [600, 900, 2, 54, 1]]
        stops = [same, higher, lower, same, other]
        held = hand.contacts(notes, stops, [], {})[1]
        self.assertEqual([e.indexes for e in held], [[0], [3, 4]])
        self.assertEqual(held[-1].end, 892)
        # Absent the fifth the lower pad can stay through the turn.
        turn, = hand.contacts(notes[:-1], stops[:-1], [], {})[1]
        self.assertEqual((turn.begin, turn.end), (62, 692))
        with self.assertRaisesRegex(ValueError, "Simultaneous"):
            hand.contacts(notes, stops[:-1]+[same], [], {})

    def test_two_independent_returns(self):
        """G1. Half load transmits a quarter on the way out and back.
        Releasing the front pad immediately restores the lower stop."""
        notes = [[20, 110, 0, 38, 1], [110, 230, 0, 39, 1], [230, 300, 0, 38, 1]]
        w = p.strings()
        stops = [hand.Fingering(0, i, w[0, 0]*(1-2**(-n/12)), .12)
                 for i, n in ((1, 2), (2, 3), (1, 2))]
        left = hand.prepare(notes, stops, 350, w, np.full(4, .0006), [])
        c = np.zeros((351, 4, 4))
        y = np.zeros((351, 4, 12))
        y[80:260, 0, 4] = 20.
        action, tension, l, r = left.rows[151, 1, 3:7]
        y[150:190, 1, 4] = hand.seat_force(tension, action, l, l+r)/2
        y[190:210, 1, 4] = 20.
        owner, _, ratio, front, behind, past = hand.string_ends(
            c, notes, stops, left, y, w, np.zeros(4))
        self.assertEqual((owner[160, 0], owner[215, 0], owner[300, 0]), (1, 0, -1))
        self.assertAlmostEqual(ratio[160, 0], 2**(-3/12))
        self.assertAlmostEqual(behind[160, 0], 2**(-2/12))
        self.assertAlmostEqual(front[160, 0], .5)
        self.assertAlmostEqual(past[160, 0], .25)
        self.assertEqual(past[200, 0], 0.)
        self.assertTrue((front+past <= 1.).all())

    def test_vibrato_needs_a_seated_voice(self):
        """G3. An open string cannot start or prolong the hand roll."""
        w = p.strings()
        notes = [[100, 800, 1, 43, 1], [200, 700, 2, 52, 1]]
        stops = [hand.Fingering(1, 0, 0., .12),
                 hand.Fingering(2, 1, w[2, 0]*(1-2**(-2/12)), .12)]
        left = hand.prepare(notes, stops, 900, w, np.full(4, .0006), [])
        motion = np.zeros((901, 4, 12))
        action = left.rows[300, 0, 3]
        motion[190:680, 0, 3] = action/2
        motion[280:560, 0, 3] = action
        motion[280:560, 0, 4] = 10.
        c = np.zeros((901, 4, 4))
        _, roll, ratio, *_ = hand.string_ends(c, notes, stops, left, motion, w, np.zeros(4))
        self.assertFalse(roll[:280].any() or roll[560:].any())
        self.assertGreater(abs(roll).max(), .002)
        self.assertLess(abs(np.diff(roll)).max(), .00015)
        self.assertFalse(hand.vibrato(notes[:1], stops[:1], left, motion).any())
        np.testing.assert_array_equal(roll, hand.vibrato(notes[1:], stops[1:], left, motion))
        np.testing.assert_allclose((1-ratio[280:560, 2])*w[2, 0],
                                   stops[1].stop+roll[280:560])

    def test_a_listed_note_rolls_as_its_row_says(self):
        """G3. A note the performer leaves still has no roll, however long it is held."""
        w = p.strings()
        notes = [[100, 1100, 2, 52, 1], [1300, 2300, 2, 53, 1]]
        stops = [hand.Fingering(2, i, w[2, 0]*(1-2**(-k/12)), .12) for i, k in ((1, 2), (2, 3))]
        left = hand.prepare(notes, stops, 2400, w, np.full(4, .0006), [])
        motion = np.zeros((2401, 4, 12))
        for i, (a, b, *_) in enumerate(notes):
            motion[a:b, i, 3] = left.rows[a+200, i, 3]
        roll = hand.vibrato(notes, stops, left, motion, {1300: (.005, 6.5)})
        self.assertFalse(roll[:1300].any())
        self.assertAlmostEqual(abs(roll).max(), .005, delta=.0002)
        turns = np.flatnonzero(np.diff(np.sign(roll[1700:2200])))
        self.assertAlmostEqual(500/np.diff(turns).mean(), 6.5, delta=.05)
        # Several widths run through the note: here it opens from 1 to 5 mm.
        roll = abs(hand.vibrato(notes, stops, left, motion, {1300: (np.array([.001, .003, .005]), 6.5)}))
        self.assertAlmostEqual(roll[1760:1840].max(), .003, delta=.0003)
        self.assertAlmostEqual(roll[2130:2220].max(), .005, delta=.0002)

    def test_the_recitals_own_vibrato_falls_on_stopped_notes(self):
        """A row for an open string would say that the string or the note list is wrong."""
        score, strokes, _ = p.score(recital=True)
        w = p.strings()
        for tuning in (p.OPEN, p.GOLD_OPEN):
            notes, strokes, stops = hand.reaches(score, strokes, w, tuning)
            rolls = p.rolls(notes)
            # With the top string down a fourth two of them fall on it open, and stay still.
            if tuning == p.OPEN:
                self.assertTrue(all(any(s.finger for n, s in zip(notes, stops) if n[0] == a) for a, (width, _) in rolls.items() if width.any()))
            self.assertLess(max(width.max() for width, _ in rolls.values()), .010)
            held = [n for n in notes if n[4] == 44 and n[3] == 57][-1]
            self.assertEqual((held[2], held[1]-held[0] > 600), (2, True))
            trill = [n[2] for n in notes if n[4] == 81 and n[3] in (50, 51)]
            self.assertEqual(set(trill[-18:]), {1})

    def test_a_finger_goes_as_far_to_the_other_side_as_its_note_was_heard_off(self):
        """G1. The length left to sound gives the pitch; one press has one place."""
        w = p.strings()
        notes = [[100, 600, 2, 52, 1], [600, 1100, 2, 53, 1], [1100, 1600, 2, 52, 1]]
        stops = [hand.Fingering(2, i, w[2, 0]*(1-2**(-k/12)), .12) for i, k in ((1, 2), (2, 3), (1, 2))]
        presses = hand.contacts(notes, stops, [], {})
        played = lambda heard: hand.landings(notes, stops, presses, w[:, 0], p.OPEN, heard)
        pitch = lambda s: -1200*np.log2(1-s.stop/w[s.wire, 0])
        self.assertEqual(played({}), stops)
        flat = played({(2, 2): -10., (2, 5): 30., (3, 2): 30.})
        self.assertAlmostEqual(pitch(flat[0]), 210., delta=1e-9)
        self.assertAlmostEqual(pitch(flat[2]), 210., delta=1e-9)
        self.assertEqual(flat[1], stops[1])
        # The hand carries it to the string.
        left = hand.prepare(notes, stops, 1700, w, np.full(4, .0006), [], tuning=p.OPEN, heard={(2, 2): -10.})
        motion = np.zeros((1701, 4, 12))
        motion[250:500, 0, 3] = left.rows[250:500, 0, 3]
        motion[250:500, 0, 4] = 10.
        ratio = hand.string_ends(np.zeros((1701, 4, 4)), notes, stops, left, motion, w, np.zeros(4),
                                 roll=np.zeros(1701))[2]
        np.testing.assert_allclose(-1200*np.log2(ratio[260:490, 2]), 210., atol=.01)
        # Two strings under one flat finger share its place.
        notes = [[100, 600, 2, 52, 1], [100, 600, 3, 59, 1]]
        stops = [hand.Fingering(i, 1, w[i, 0]*(1-2**(-2/12)), .12) for i in (2, 3)]
        presses = hand.contacts(notes, stops, [], {})
        self.assertEqual([e.indexes for row in presses for e in row], [[0, 1]])
        both = hand.landings(notes, stops, presses, w[:, 0], p.OPEN, {(2, 2): -4., (3, 2): -12.})
        self.assertAlmostEqual(both[0].stop-stops[0].stop, both[1].stop-stops[1].stop, delta=1e-12)
        self.assertAlmostEqual(pitch(both[0]), 208., delta=1e-9)

    def test_the_palm_goes_along_with_its_fingers(self):
        """G0. A position's palm takes the middle of what its fingers ask for."""
        w = p.strings()
        notes = [[100, 600, 2, 52, 1], [600, 1100, 2, 53, 1], [1100, 1600, 2, 50, 1]]
        stops = [hand.Fingering(2, 1, w[2, 0]*(1-2**(-2/12)), .12), hand.Fingering(2, 2, w[2, 0]*(1-2**(-3/12)), .12),
                 hand.Fingering(2, 0, 0., .12)]
        moved = lambda *by: [hand.replace(s, stop=s.stop+x) for s, x in zip(stops, by)]
        np.testing.assert_allclose(hand.leaning(notes, stops, moved(.004, .004, 0.), 1700), .004, atol=1e-15)
        np.testing.assert_allclose(hand.leaning(notes, stops, moved(.006, .001, 0.), 1700), .0035, atol=1e-15)
        np.testing.assert_array_equal(hand.leaning(notes, stops, stops, 1700), 0.)
        # Open strings ask nothing of the palm.
        np.testing.assert_array_equal(hand.leaning(notes[2:], stops[2:], stops[2:], 1700), 0.)

    def test_a_take_tells_how_its_stops_sound(self):
        """G1. A string that sounds flat of its length is told so, wherever the finger stood."""
        notes = [[100, 600, 2, 52, 1], [600, 700, 2, 52, 1], [700, 1200, 3, 57, 1], [1200, 1330, 3, 64, 2]]
        control, force = np.zeros((1501, 17)), np.zeros((1501*48, 4))
        clock = np.arange(len(force))/48000
        for (a, b, i, pitch, _), placed, off in zip(notes, (4., 4., 0., -6.), (-9., 30., 5., 12.)):
            control[a:b, 1+4*i] = 2**(-(pitch-p.OPEN[i]+placed/100)/12)
            control[a:b, 4+4*i] = 1.
            hz = 440*2**((pitch-69+(placed+off)/100)/12)
            force[48*a:48*b, i] = (hz*clock[48*a:48*b]) % 1.
        heard = p.heard_stops(notes, control, force)
        # The open string has no finger; the short note yields to the long one.
        self.assertEqual({stop: n for stop, (_, n) in heard.items()}, {(2, 2): 1, (3, 7): 1})
        self.assertAlmostEqual(heard[2, 2][0], -9., delta=.3)
        self.assertAlmostEqual(heard[3, 7][0], 12., delta=.6)

    def test_every_listed_stop_is_one_the_recital_plays(self):
        """A row for a stop nobody plays would say that the table belongs to another fingering."""
        w = p.strings()
        notes, _, stops = hand.reaches(*p.score(recital=True)[:2], w, p.OPEN)
        played = {(s.wire, round(n[3]-p.OPEN[s.wire])) for n, s in zip(notes, stops) if s.finger}
        heard = p.practised_stops()
        self.assertLessEqual(set(heard), played)
        self.assertLess(max(map(abs, heard.values())), 25.)

    def test_gold_changes_the_wire_but_keeps_the_same_fingertip(self):
        """G3. The turns of wire rub under tension on every string, and a stop always loses."""
        wood = p.strings()
        gold = p.strings(p.yellow_gold())
        losses = p.fingertip_losses(gold, p.GOLD_OPEN)
        self.assertTrue((gold[:, 4] > 0.).all())
        self.assertTrue((losses > 0.).all())
        np.testing.assert_array_equal(losses, p.fingertip_losses(wood, p.OPEN))

    def test_trill_lifts_the_finger_without_lifting_the_bow(self):
        """G3. A fast return to the same stop needs no lateral travel."""
        notes = [[100, 175, 3, 63, 90], [175, 250, 3, 62, 90],
                 [250, 325, 3, 63, 90]]
        upper = hand.Fingering(3, 4, .19, .15)
        lower = hand.Fingering(3, 3, .16, .15)
        left = hand.prepare(notes, [upper, lower, upper], 400, p.strings(),
                            np.full(4, .0006), [])
        first, second = left.presses[3]
        self.assertLessEqual(first.end+24, second.begin-4)
        self.assertEqual(left.assigned[200, 3], -1)
        # The low neighbour is still sounding under this bow. Leave it
        # alone until the upper finger needs to start closing the pad.
        self.assertFalse(left.rows[175:230, 3, 7].any())
        self.assertGreater(left.rows[240, 3, 7], 0.)
        # The old bow draws at speed until just before it turns. A finger
        # that came down with it would change the pitch before the beat.
        separate = hand.contacts(notes, [upper, lower, upper], [], {}, strokes=[100, 250])
        self.assertEqual(separate[3][1].begin, second.begin)
        # Two fingers of a chord land together, before the turn.
        chord = [*notes, [250, 325, 2, 55, 90]]
        pair = hand.contacts(chord, [upper, lower, upper, hand.Fingering(2, 2, .12, .15)], [], {}, strokes=[100, 250])
        self.assertEqual(pair[3][1].begin, pair[1][0].begin)
        c = np.zeros((401, 4, 4))
        c[100:325, 3, 3] = .6
        hand.coordinate(notes, c, np.linspace(.35, .26, len(c)), left)
        self.assertTrue((c[100:325, 3, 3] == .6).all())

    def test_the_octave_above_the_solve_is_heard(self):
        """G0. A higher basis adds sound above the solve and leaves what the strings feel alone."""
        low = 2*np.pi*np.array([100., 2000., 9900.])
        high = 2*np.pi*np.array([10_100., 14_000.])
        w = np.r_[low, high]
        rng = np.random.default_rng(3)
        body = np.column_stack((w, w/40, rng.normal(size=(5, 8))))
        flux, neck = rng.normal(size=(7, 5)), rng.normal(size=5)
        model = body, rng.normal(size=(7, 3)), flux, neck, "surface"
        kept = p.felt(model)
        np.testing.assert_array_equal(kept[0], body[:3])
        np.testing.assert_array_equal(kept[2], flux[:, :3])
        np.testing.assert_array_equal(kept[3], neck[:3])
        self.assertIs(p.felt(kept), kept)  # a basis that ends below the line passes untouched
        # The pressure of all modes is that of the lower ones up to the line.
        def heard(of):
            shapes, _, _, flow, *_ = of
            return p.shell.kernels(shapes, flow[None, :])
        whole, below = heard(model), heard(kept)
        n = max(whole.shape[-1], below.shape[-1])
        gap = np.fft.rfft(whole, n)-np.fft.rfft(below, n)
        f = np.fft.rfftfreq(n, 1/p.RATE)
        near = abs(f-2000) < 100
        above = abs(f-14_000) < 500
        self.assertGreater(abs(gap[:, above]).max(), 30*abs(gap[:, near]).max())

    def test_recital(self):
        """G3. Every shift, chord and skip, under both tunings."""
        for metal in (None, p.yellow_gold()):
            with self.subTest(material="gold" if metal else "wood"):
                self.check_recital(metal)

    def test_rough_crossings(self):
        """G0. A crossing is rough where practice pressed harder than the plan on the string the bow reaches."""
        score, strokes, duration = p.score(1, recital=True)
        notes, strokes, _ = hand.reaches(score, strokes, p.strings(), p.OPEN)
        crossings = p.transfers(notes, strokes)
        self.assertGreater(len(crossings), 1)
        planned = np.ones((duration+1, 4))
        practised = planned.copy()
        self.assertEqual(p.rough_crossings(notes, strokes, planned, practised), [])
        b, old, new = crossings[1]
        practised[b:b+200, old] = 1.5
        self.assertEqual(p.rough_crossings(notes, strokes, planned, practised), [])
        practised[b:b+200, new] = 1.2
        (bar, which), = p.rough_crossings(notes, strokes, planned, practised)
        self.assertEqual((bar, sorted({n[0] for n in notes})[which]), (1, b))

    def check_recital(self, metal):
        w = p.strings(metal)
        tuning = p.GOLD_OPEN if metal else p.OPEN
        radii = np.array([c["diameter_"+k]/2 for _, k, c in p.string_cards()])
        score, strokes, duration = p.score(recital=True)
        notes, strokes, stops = hand.reaches(score, strokes, w, tuning)
        self.assertEqual(len(stops), len(score))
        for (_, _, _, pitch, _), s in zip(score, stops):
            self.assertAlmostEqual(tuning[s.wire]-12*np.log2(1-s.stop/w[s.wire, 0]), pitch)
            self.assertEqual(s.finger == 0, s.stop == 0.)
        c, x = p.gestures(notes, strokes, duration, w, tuning, recital=True)
        crossings = p.transfers(notes, strokes)
        if not metal:
            # The arm slows down for a string only where the bow comes over to one.
            self.assertLessEqual(p.careful(notes), {b for b, *_ in crossings})
        left = hand.prepare(notes, stops, duration, w, radii, crossings, tuning=tuning,
                            strokes=strokes, closing=p.HELD)
        # The damping touches have contact geometry but no score events.
        self.assertEqual(len(notes), len(score))
        damped = [s.wire for s in left.damping]
        if metal:
            self.assertEqual(damped[:4], [1, 2, 3, 3])
            self.assertIn(2, damped[4:])
            # Open D rings over the last G of bar 47. A light touch
            # catches D without stopping the G.
            low = next(a for a, _, _, m, bar in reversed(notes) if bar == 47 and m == 43)
            touched = lambda t: [left.damping[j-len(notes)].wire for j in left.assigned[t] if j >= len(notes)]
            self.assertEqual(touched(low+125).count(2), 1)
            self.assertNotIn(1, touched(low+125))
            self.assertNotIn(2, touched(low-60)+touched(low+270))
        else:
            self.assertEqual(damped[:3], [1, 2, 3])
        # A free finger quiets each open string that the bow leaves for longer.
        for j, (_, b, k, _, _) in enumerate(notes):
            again = min([n[0] for n in notes[j+1:] if n[2] == k], default=duration)
            if not stops[j].finger and again-b > 400 and b < duration-1200:
                near = left.assigned[b:min(again, b+1050)]
                self.assertTrue(any(left.damping[i-len(notes)].wire == k for i in np.unique(near) if i >= len(notes)), b)
        bass = next(j for j, n in enumerate(notes) if n[4] == 49 and n[3] == 37)
        rest = notes[bass][1] + 60      # the hand stays when the bow has gone, then moves up to the next stop
        self.assertEqual(left.assigned[rest, 0], bass)
        np.testing.assert_array_equal(left.assigned[rest, 1:], np.arange(3)+len(notes))
        self.assertFalse(c[rest, :, 3].any())
        if metal:
            open_d = [s for s, (_, _, _, pitch, bar) in zip(stops, score)
                      if bar == 47 and pitch == tuning[2]]
            self.assertEqual([(s.wire, s.finger) for s in open_d], [(2, 0), (2, 0)])
            lead = next(j for j, n in enumerate(notes) if n[4] == 61 and n[3] == 52)
            turn = [s for n, s in zip(notes[lead:], stops[lead:]) if n[4] == 61]
            self.assertEqual({s.wire for s in turn}, {2})
            self.assertEqual({s.finger for s in turn}, {1, 3, 4})
            self.assertEqual(len({s.position for s in turn}), 1)
            self.assertEqual(left.assigned[notes[lead][1]+500, 1], len(notes)+3)
        high = next(j for j, n in enumerate(notes) if n[4] == 74 and n[3] == 59)
        self.assertEqual(stops[high].wire, 2)
        if not metal:
            fifth = stops[high-1:high+3]
            self.assertEqual([(s.wire, s.finger) for s in fifth],
                             [(2, 1), (2, 3), (2, 1), (3, 1)])
            self.assertEqual(len({s.position for s in fifth}), 1)
            self.assertIn([high+1, high+2], [e.indexes for e in left.presses[0]])
        # The standard tuning can hold the low fifth under the final
        # pair. The alloy fingering must leave it to reach the top.
        sustained = [k for seq in left.presses for e in seq if e.end == duration+1
                     for k in e.indexes]
        self.assertEqual(sorted(sustained), list(range(len(notes)-(2 if metal else 4), len(notes))))
        # They press as they did under the bow until the hand lets go, and the bow
        # leaves them while it is still drawn: at rest it would stop the strings.
        off = notes[-1][1]
        last = [k for k in sustained if notes[k][1] == off]
        self.assertEqual(last, [len(notes)-2, len(notes)-1])
        pressed = left.rows[:, sorted({stops[k].finger-1 for k in last}), 7]
        np.testing.assert_allclose(pressed[off:off+p.HELD-30], np.broadcast_to(pressed[off-300], (p.HELD-30, pressed.shape[1])), rtol=.02)
        self.assertLess((pressed[off+p.HELD+100]/pressed[off-300]).max(), .6)
        # The low fifth goes when the bow has left it. Under a pressing finger it hums on below the upper pair.
        for k in set(sustained)-set(last):
            low = left.rows[:, stops[k].finger-1, 7]
            self.assertLess(low[notes[k][1]+150], .5*low[notes[k][1]-300])
            self.assertGreater(low[notes[k][1]+150:off].min(), 0.)
        lifted = np.flatnonzero(c[:, :, 3].any(axis=1))[-1]
        self.assertAlmostEqual(lifted, off, delta=2)
        self.assertGreater(abs(c[lifted, 0, 2]), .9*abs(c[off-150, 0, 2]))
        self.assertEqual(c[-1, 0, 2], 0.)
        # Neither knuckle separation nor the order of the loaded pads
        # may change as a result of taking a different string.
        np.testing.assert_allclose(np.diff(left.knuckles, axis=1),
                                    np.broadcast_to(np.diff(hand.MCP, axis=0),
                                                    (duration+1, 3, 3)), atol=1e-12)
        self.assertLessEqual(abs(np.diff(left.knuckles[:, 0, 1])).max(), .0022)
        dragged = 0
        for i, seq in enumerate(left.presses):
            for e in seq:
                self.assertGreater(e.end, e.begin)
                self.assertTrue((left.assigned[e.begin:e.end, i] == e.indexes[0]).all())
                off = e.light or e.end
                still = off if e.drag is None else min(e.drag, off)
                t = np.arange(e.begin, still)
                share = np.array([e.share(k, t)*np.ones(len(t)) for k in e.indexes])
                pad = share.T@left.points[e.indexes, :3]/share.sum(axis=0)[:, None]
                self.assertLess(abs(left.aim[e.begin:still, i]-pad).max(), 1e-10)
                if still < off:
                    # The finger of a sounding note goes along with a shift, still pressing.
                    dragged += 1
                    along = left.aim[still:off, i, 1]-left.knuckles[still:off, i, 1]
                    self.assertLess(abs(along-along[0]).max(), .001)
                    over = min(off, notes[e.last][1])
                    _, _, _, action, tension, stop, rest, press = left.rows[still:over, i].T
                    self.assertGreater((press-hand.seat_force(tension, action, stop, stop+rest)).min(), 1.)
                    self.assertLess(abs(12*np.log2(rest[-1]/rest[0])), hand.SLIDE)
                if e.light and e.turn is None:
                    # The guiding pad stays put in the hand, along the string.
                    held = left.aim[off:e.end, i, 1]-left.knuckles[off:e.end, i, 1]
                    self.assertLess(abs(held-held[0]).max(), .001)
                    self.assertLess(left.rows[e.end-1, i, 7], .8*left.rows[off-1, i, 7])
            for j in range(i):
                both = (left.assigned[:, i] >= 0) & (left.assigned[:, j] >= 0)
                self.assertTrue(np.all(left.aim[both, i, 1] > left.aim[both, j, 1]))
        self.assertGreater(dragged, 20)
        hand.distribute_bow(strokes, c, x, hand.right_arm(c, x, w, radii)[1])
        # A down-bow opens the piece: the frog leaves the string.
        self.assertLess(x[strokes[1]], x[strokes[0]])
        travel = hand.soften(x, 13)
        arrivals = [c[b, new, 3] for b, _, new in crossings]
        hand.coordinate(notes, c, x, left)
        # A shift can release the outgoing stop before a slurred crossing.
        # In that case the hair must not jump back onto the abandoned
        # string at the written change. Ordinary overlaps should survive.
        early = [(b, old) for b, old, _ in crossings if not c[b-1, old, 3]]
        self.assertTrue(early)
        self.assertFalse([(b, k) for b, k in early if c[b:b+12, k, 3].any()])
        self.assertTrue(any(c[b, old, 3] and c[b, new, 3] for b, old, new in crossings))
        np.testing.assert_array_equal([c[b, new, 3] for b, _, new in crossings], arrivals)
        # Every bass of the opening figure leaves its string inside a bow.
        # In wood the hand can reach the top string over the held bass, so
        # the string rings on under its finger until the bow is well into
        # the leap. The gold tuning needs a shift.
        leaps = [e for seq in left.presses for e in seq if e.last in (0, 8, 16, 24)]
        self.assertEqual(len(leaps), 4)
        for e in leaps:
            a, b = notes[e.last][:2]
            low, high = stops[e.last:e.last+2]
            off = a + np.flatnonzero(c[a:b, low.wire, 3])[-1] + 1
            self.assertLess(off, min(b, e.end))
            self.assertGreater(abs(c[off-20, 0, 2]), .5*abs(c[(off+a)//2, 0, 2]))
            i = low.finger-1
            self.assertTrue(0. < left.rows[e.end-1, i, 7] < left.rows[e.begin, i, 7])
            if not metal:
                self.assertNotEqual(low.finger, high.finger)
                self.assertGreater(e.end-off, 250)
                resting = left.knuckles[b:e.end, i, 1]-hand.MCP[i, 1]
                self.assertLess(abs(low.stop-resting-hand.OFFSETS[i]).max(), hand.EXTENSION[i]+1e-9)
        frog, angle, lift, distances = hand.right_arm(c, x, w, radii)
        # The widest swing passes one string from the middle of the bow (bar
        # 70), with the hand 35 cm from the bridge. The opening leap crosses all four.
        self.assertLess(np.linalg.norm(np.diff(frog, axis=0), axis=1).max(), .0028)
        self.assertLess(abs(np.diff(angle)).max(), .011)
        np.testing.assert_array_equal(c[:, 0, 2], np.gradient(x, .001))
        # Measure the actual hair line against the four string crowns.
        normal = np.column_stack((np.sin(angle), np.zeros(len(angle)), np.cos(angle)))
        seats = hand.BRIDGE+(hand.NUT-hand.BRIDGE)*(w[:, 6]/w[:, 0])[:, None]
        gap = (frog*normal).sum(axis=1)[:, None] - normal@seats.T - radii
        bearing = c[:, :, 3] > 0.
        self.assertGreaterEqual((gap-lift[:, None]).min(), -1e-10)
        self.assertLess(abs(gap[bearing]).max(), 1e-10)
        self.assertGreater(distances[bearing].min(), .03)
        self.assertLess(distances[bearing].max(), .61)
        # A bow told to stay where it is moves exactly as one told nothing.
        still = hand.right_arm(c, x, w, radii, place=np.full(len(x), p.BOW))
        for told, untold in zip(still, (frog, angle, lift, distances)):
            np.testing.assert_allclose(told, untold, atol=1e-9)
        # Towards the bridge the strings lie closer together. The hair must
        # still rest on the crowns of those it plays and clear the others.
        lane = p.lane(notes, duration, tuning=tuning)
        ending = min(a for a, *_, bar in notes if bar == 91)
        # It lies nearer the bridge the louder the mark, within the measured
        # range, never far out on a string that a finger has made short, and
        # comes back before the last chord.
        marks = np.interp(p.markings(notes, duration)[1], *p.DYNAMICS)[:ending-700]
        loud, soft = marks > np.percentile(marks, 90), marks < np.percentile(marks, 10)
        self.assertLess(np.median(lane[:ending-700][loud]), np.median(lane[:ending-700][soft])-.02)
        for a, b, k, pitch, bar in notes:
            if bar < 91:
                sounding = w[k, 0]*2**((tuning[k]-pitch)/12)
                self.assertLess(lane[a:b].max(), 1.001*p.FARTHEST*sounding, (a, k, pitch))
        # The limit of a note falls with its loudness and its length, and is
        # the measured share itself at each of the nine measured bows.
        for length, louder, shares in zip(p.LASTING, p.LOUDER, p.SHARES):
            for loudness, share in zip(louder, shares):
                self.assertAlmostEqual(p.farthest(loudness, 1000*length), min(p.FARTHEST, share), 12)
        self.assertLess(p.farthest(1., 1700), p.farthest(1., 300)-.03)
        self.assertLess(p.farthest(3., 500), p.farthest(-3., 500))
        self.assertGreaterEqual(lane[:ending].min(), p.LANES[0])
        self.assertLessEqual(lane[:ending].max(), p.LANES[1])
        self.assertTrue((lane[ending:ending+50] == p.BOW).all())
        self.assertLess(lane[ending:].min(), p.BOW-.03)
        # The solver takes a contact from 45 mm off the bridge to a quarter of the open string.
        self.assertGreaterEqual(lane.min(), .045)
        self.assertLessEqual(lane.max(), .25*w[:, 0].min())
        # An arm that draws at half a metre a second moves along the string at less than half of that.
        self.assertLess(abs(np.diff(lane[:ending])).max(), .00025)
        frog, angle, lift, distances = hand.right_arm(c, x, w, radii, place=lane)
        normal = np.column_stack((np.sin(angle), np.zeros(len(angle)), np.cos(angle)))
        seats = hand.BRIDGE+(hand.NUT-hand.BRIDGE)*(lane[:, None]/w[:, 0])[..., None]
        gap = (frog*normal).sum(axis=1)[:, None]-np.einsum("ti,tki->tk", normal, seats)-radii
        self.assertGreaterEqual((gap-lift[:, None]).min(), -1e-10)
        self.assertLess(abs(gap[bearing]).max(), 1e-10)
        self.assertLess(abs(np.diff(angle)).max(), .011)
        for a, b, k, _, _ in notes:
            self.assertTrue(bearing[a:b, k].any(), (a, b, k))

    def test_a_bow_that_lands_on_another_string_starts_gently(self):
        """The hair comes up to speed as real cellists' does: half as fast on a string that was not sounding."""
        for kind, count in (("same", 59), ("other", 15)):
            table = p.drawn_strokes(kind)
            self.assertEqual(len(table), count)
            for opening, turn in table:
                self.assertEqual((opening[0], opening[-1], turn[0], turn[-1]), (0., 1., 1., 0.))
        w = p.strings()
        score, strokes, duration = p.score(recital=True)
        notes, strokes, _ = hand.reaches(score, strokes, w, p.OPEN)
        speed = abs(p.gestures(notes, strokes, duration, w, recital=True)[0][:, 0, 2])
        eight = {bar for bar in range(2, 91) if len([n for n in notes if n[4] == bar]) == 8}
        begins = {a: bar for a, *_, bar in notes}
        early = {True: [], False: []}
        for a, b in zip(strokes, strokes[1:]):
            if begins.get(a) in eight and b-a < 1200:
                early[p.turning(notes, a)].append(speed[a+20]/speed[a:b].mean())
        self.assertGreater(min(len(q) for q in early.values()), 90)
        self.assertLess(np.median(early[False]), .6*np.median(early[True]))

    def test_notes_swell_where_the_recording_does(self):
        """Each note moves as its own marks say, and no long bow fades before it turns."""
        w = p.strings()
        score, strokes, duration = p.score(recital=True)
        notes, strokes, _ = hand.reaches(score, strokes, w, p.OPEN)
        course, accent = p.swells(notes)
        rows = [line.split("\t") for line in p.SWELLS.read_text().splitlines() if not line.startswith("#")]
        self.assertEqual(len(course), sum(row[2] != "-" for row in rows))
        self.assertEqual(len(accent), sum(row[3] != "-" for row in rows))
        # Read in notes of 200 ms or more; the tempo plan has moved some of them a little since.
        self.assertGreaterEqual(min(len(q) for q in course.values()), 170)
        speed = abs(p.gestures(notes, strokes, duration, w, recital=True)[0][:, 0, 2])
        # Speed over the distance from the bridge is what a mark asks for.
        draw = speed*p.BOW/p.nearness(notes, duration)
        asked, drawn = [], []
        for a, shape in course.items():
            if len(shape) < 290:
                continue
            at = np.linspace(a+110, a+len(shape)-90, 3).astype(int)
            level = np.array([np.mean(draw[t-40:t+40]**2) for t in at])
            asked.append(shape[at-a]-shape[at-a].mean())
            drawn.append(10*np.log10(level)-10*np.log10(level).mean())
        self.assertGreater(np.corrcoef(np.ravel(asked), np.ravel(drawn))[0, 1], .9)
        # Without their marks the same notes would not move so.
        self.assertGreater(np.std(asked), 1.)
        # An instrument that answers unevenly gets the accents all the same.
        uneven = np.random.default_rng(1).uniform(-4., 4., (4, 32))
        speed = abs(p.gestures(notes, strokes, duration, w, recital=True, answer=uneven)[0][:, 0, 2])
        power = (speed*p.BOW/p.nearness(notes, duration))**2
        asked, sounding = [], []
        for bar in sorted({n[4] for n in notes if n[0] in accent}):
            eight = [n for n in notes if n[4] == bar]
            asked.append([accent[n[0]] for n in eight])
            sounding.append([10*np.log10(power[n[0]:n[1]].mean())+uneven[n[2], round(n[3]-p.OPEN[n[2]])] for n in eight])
        asked, sounding = (np.array(q)-np.mean(q, axis=1, keepdims=True) for q in (asked, sounding))
        self.assertGreater(np.corrcoef(asked.ravel(), sounding.ravel())[0, 1], .8)
        speed = abs(p.gestures(notes, strokes, duration, w, recital=True)[0][:, 0, 2])
        # An accent is read against its whole bar. What the marks do inside the bar must not come on top of it.
        power = (speed*p.BOW/p.nearness(notes, duration))**2
        marks = np.interp(p.markings(notes, duration)[1], *p.DYNAMICS)
        eights = [[n for n in notes if n[4] == bar] for bar in sorted({n[4] for n in notes if n[0] in accent})]
        asked, sounding, inside = (np.array([[f(n) for n in eight] for eight in eights]) for f in (
            lambda n: accent[n[0]], lambda n: 10*np.log10(power[n[0]:n[1]].mean()), lambda n: marks[n[0]:n[1]].mean()))
        asked, sounding, inside = (q-q.mean(axis=1, keepdims=True) for q in (asked, sounding, inside))
        moving = np.ptp(inside, axis=1) > 2.
        self.assertGreater(moving.sum(), 15)
        twice = np.sum((sounding-asked)[moving]*inside[moving])/np.sum(inside[moving]**2)
        self.assertLess(abs(twice), .2)
        held = 0
        for a, b in zip(strokes, strokes[1:]):
            if b-a > 1200 and max(n[1] for n in notes if a <= n[0] < b) == b and b < strokes[-1]:
                held += 1
                self.assertGreater(speed[b-90], .4*np.median(speed[b-400:b-90]), a)
        self.assertGreater(held, 25)

    def test_practised_weight(self):
        """G1. A hand that lags is asked early until it gives the practised weight."""
        n = 2000
        t = np.arange(n)
        loads = np.zeros((n, 4))
        loads[:, 1] = 2+np.sin(t/90.)
        loads[:, 2] = .5*loads[:, 1]
        cellist = object.__new__(hand.Performance)
        cellist.distance, cellist.angle = np.full((n, 4), .3), np.zeros(n)
        off = []
        def press(solver, folder, control, name, *, drive=None):
            given = control[:, :, 3].copy()
            for i in range(1, n):
                given[i] = given[i-1]+(given[i]-given[i-1])/6.
            off.append(abs(loads-given).max())
            control[:, :, 3] = given
            grip = np.zeros((n, 4, 12))
            grip[:, :, 4] = 20.
            return grip, None
        cellist.press = press
        control = np.zeros((n, 4, 4))
        _, thumb = cellist.follow(None, None, control, loads)
        # The strings get the practised weight to the last bit.
        np.testing.assert_array_equal(control[:, :, 3], loads)
        self.assertLess(off[-1], .2*off[0])
        self.assertLess(abs(cellist.wrist).max(), .3*2*off[-1]+1e-12)
        np.testing.assert_allclose(thumb, 80.+hand.bow_weight(cellist.angle)-loads.sum(axis=1))

    @unittest.skipUnless(os.getenv("CELLO_TAKES"), "requires native player renders")
    def test_native_performances(self):
        """G3. Real Rust pad trajectories, pressure, returns and score agree."""
        takes = Path(os.environ["CELLO_TAKES"])
        tunings = {"wood": p.OPEN, "gold": p.GOLD_OPEN}
        if (takes/"shared").exists():
            tunings["shared"] = p.OPEN
        for name, tuning in tunings.items():
            folder = takes/name
            if name == "wood" and not folder.is_dir():
                folder = takes
            with (folder/"cello-prelude.bin").open("rb") as f:
                import json
                f.read(4)
                card = json.loads(f.read(int.from_bytes(f.read(4), "little")))
            def samples(key, *shape):
                return np.memmap(folder/key, mode="r", dtype="<f8").reshape(-1, *shape)
            paths = samples("returns.f64", 4, 4)
            if (folder/"grip-commands.f64").is_file():
                # G3. Replay through the separate player executable must
                # give the same loads, including the first frame after
                # each change of effort. Compare the inputs to the hair,
                # before ribbon compliance changes the contact reactions.
                trial = samples("hand.f64", 5)
                c = samples("controls.f64")
                frames, modes = int(c[0])+1, int(c[1])
                start = 46 + 10*modes
                replay = c[start:start+17*frames].reshape(frames, 17)
                self.assertTrue(np.isin(trial[:, 0], hand.EFFORT).all())
                np.testing.assert_array_equal(trial[:, 1:], replay[:, 4::4])
            # Every string seats fully at least once. The strongest
            # direct return loses just the declared finger-side fraction.
            np.testing.assert_allclose(paths[:, :, 1].max(axis=0),
                                       np.exp(-2*np.pi*p.strings()[:, 4]), rtol=1e-12)
            if card["notes"][-1][4] == 91:
                # Inspect the physical returns after the bow stops.
                tail = paths[card["notes"][-1][1]:]
                self.assertGreater(len(tail), 0)
                for j in range(-2 if name == "gold" else -4, 0):
                    k = card["playedStrings"][j]
                    ratio = 2**((tuning[k]-card["notes"][j][3])/12)
                    np.testing.assert_allclose(tail[:, k, 0], ratio, rtol=1e-12)
                    self.assertTrue((tail[:, k, 1] > .99).all())
                if name == "gold":
                    self.assertTrue((tail[:, 0, 1] == 0.).all())
            motion = samples("stopping-motion.f64", 4, 12)
            grips = samples("grip-motion.f64", 4, 12)
            thumbs = samples("thumbs-motion.f64", 2, 12)
            force = np.memmap(folder/"contacts.f32", mode="r", dtype="<f4").reshape(-1, 4)
            # The bass pad should still be touching lightly after the
            # bow lifts, with paths to both the fingertip and the nut.
            for a, b, _, pitch, bar in card["notes"]:
                if bar <= 4 and pitch == 39:
                    # The first two octaves now fit the same hand
                    # station in standard tuning. The bass stop stays
                    # closed into the reply and then lifts under it.
                    lift = a + np.flatnonzero(force[3*a:3*b:3, 0] >= .01)[-1] + 1
                    carry = bar <= 2 and name != "gold"
                    end = b+58 if carry else b
                    if carry:
                        # Full seating up to the 85 ms unloading gesture.
                        # Through the crossing, the stopped path must
                        # still dominate the return from the nut.
                        self.assertLess(lift, end-85)
                        self.assertTrue((paths[lift:end-85, 0, 1] > .95).all())
                        self.assertTrue((paths[end-85:b+1, 0, 1] > paths[end-85:b+1, 0, 3]).all())
                    front, rear = paths[lift:end, 0, 1], paths[lift:end, 0, 3]
                    touch = (front > .15) & (front < .65) & (rear > 0.)
                    released = force[3*lift:3*end:3, 0] < .01
                    self.assertGreater(np.count_nonzero(touch & released), 15, (name, bar))
            # During the rest only C sharp is seated. The other strings
            # have a partial return from the pad and a path to the nut.
            if card["notes"][-1][4] >= 49:
                rest = next(b for _, b, _, m, bar in card["notes"] if bar == 49 and m == 37)+500
                self.assertGreater(paths[rest, 0, 1], .99)
                self.assertTrue((paths[rest, 1:, 1] > 0).all())
                self.assertTrue((paths[rest, 1:, 3] > 0).all())
                self.assertTrue((motion[rest, :, 4] > 0).all())
                self.assertFalse(force[3*rest].any())
            if name == "gold" and card["notes"][-1][4] >= 61:
                # Sound the turn entirely on D. The middle finger touches
                # E lightly even while the bow is bearing on its neighbour.
                turn = next(b for _, b, _, m, bar in card["notes"] if bar == 61 and m == 52)+500
                self.assertGreater(motion[turn, 1, 4], 0.)
                self.assertGreater(paths[turn, 3, 1], 0.)
                self.assertGreater(paths[turn, 3, 3], 0.)
                self.assertGreater(force[3*turn, 2], .1)
                self.assertEqual(force[3*turn, 3], 0.)
            for m in (motion, grips, thumbs):
                self.assertEqual(len(m), len(paths))
                self.assertTrue(np.isfinite(m).all())
                self.assertGreaterEqual(m[:, :, 2:9].min(), 0.)
            self.assertGreater(thumbs[:, :, 4].min(), 0.)
            for j, (a, b, _, pitch, bar) in enumerate(card["notes"]):
                k = card["playedStrings"][j]
                ratio = 2**((tuning[k]-pitch)/12)
                rays = paths[a:b, k].reshape(b-a, 2, 2)
                seated = ((abs(rays[:, :, 0]-ratio)<.009) & (rays[:, :, 1]>.6)).any(axis=1)
                self.assertTrue((seated & (force[a*3:b*3:3, k]>.1)).any(),
                                (name, j, bar, a, pitch))


if __name__ == "__main__":
    unittest.main()
