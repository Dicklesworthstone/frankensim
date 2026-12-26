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

    def test_recital(self):
        """G3. Every shift, chord and skip, under both tunings."""
        for metal in (None, p.yellow_gold()):
            with self.subTest(material="gold" if metal else "wood"):
                self.check_recital(metal)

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
        left = hand.prepare(notes, stops, duration, w, radii, crossings, tuning=tuning,
                            strokes=strokes)
        # The damping touches have contact geometry but no score events.
        self.assertEqual(len(notes), len(score))
        damped = [s.wire for s in left.damping]
        if metal:
            self.assertEqual(damped[:4], [1, 2, 3, 3])
            self.assertEqual(set(damped[4:]), {2})
            # Open D rings over the last G of bar 47. A light touch
            # catches D without stopping the G.
            low = next(a for a, _, _, m, bar in reversed(notes) if bar == 47 and m == 43)
            rest = left.assigned[low+125]
            contact, = [j for j in rest if j >= len(notes)]
            self.assertEqual(left.damping[contact-len(notes)].wire, 2)
            self.assertFalse((left.assigned[low-60] >= len(notes)).any())
            self.assertFalse((left.assigned[low+270] >= len(notes)).any())
        else:
            self.assertEqual(damped, [1, 2, 3])
        bass = next(j for j, n in enumerate(notes) if n[4] == 49 and n[3] == 37)
        rest = notes[bass][1] + 500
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
        # Neither knuckle separation nor the order of the loaded pads
        # may change as a result of taking a different string.
        np.testing.assert_allclose(np.diff(left.knuckles, axis=1),
                                    np.broadcast_to(np.diff(hand.MCP, axis=0),
                                                    (duration+1, 3, 3)), atol=1e-12)
        self.assertLessEqual(abs(np.diff(left.knuckles[:, 0, 1])).max(), .0022)
        for i, seq in enumerate(left.presses):
            for e in seq:
                self.assertGreater(e.end, e.begin)
                self.assertTrue((left.assigned[e.begin:e.end, i] == e.indexes[0]).all())
                off = e.light or e.end
                t = np.arange(e.begin, off)
                share = np.array([e.share(k, t)*np.ones(len(t)) for k in e.indexes])
                pad = share.T@left.points[e.indexes, :3]/share.sum(axis=0)[:, None]
                self.assertLess(abs(left.aim[e.begin:off, i]-pad).max(), 1e-10)
                if e.light and e.turn is None:
                    # The guiding pad stays put in the hand, along the string.
                    held = left.aim[off:e.end, i, 1]-left.knuckles[off:e.end, i, 1]
                    self.assertLess(abs(held-held[0]).max(), .001)
                    self.assertLess(left.rows[e.end-1, i, 7], .8*left.rows[off-1, i, 7])
            for j in range(i):
                both = (left.assigned[:, i] >= 0) & (left.assigned[:, j] >= 0)
                self.assertTrue(np.all(left.aim[both, i, 1] > left.aim[both, j, 1]))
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
        lane = p.lane(notes, duration)
        ending = min(a for a, *_, bar in notes if bar == 91)
        self.assertTrue((lane[:ending+50] == p.BOW).all())
        self.assertLess(lane.min(), p.BOW-.03)
        frog, angle, lift, distances = hand.right_arm(c, x, w, radii, place=lane)
        normal = np.column_stack((np.sin(angle), np.zeros(len(angle)), np.cos(angle)))
        seats = hand.BRIDGE+(hand.NUT-hand.BRIDGE)*(lane[:, None]/w[:, 0])[..., None]
        gap = (frog*normal).sum(axis=1)[:, None]-np.einsum("ti,tki->tk", normal, seats)-radii
        self.assertGreaterEqual((gap-lift[:, None]).min(), -1e-10)
        self.assertLess(abs(gap[bearing]).max(), 1e-10)
        self.assertLess(abs(np.diff(angle)).max(), .011)
        for a, b, k, _, _ in notes:
            self.assertTrue(bearing[a:b, k].any(), (a, b, k))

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
