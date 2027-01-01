"""Run with python3 -B -m unittest violin_test from instrument-lab/tools."""
import os
from pathlib import Path
import unittest

import numpy as np
from scipy.io import wavfile

from bounded_travel import travel
from modal_response import crossed_pair
from cello_prelude import voicing
from violin import (BRIDGE, FACING, MESH, RATE, G, SOURCE, PressureBank, bow, cardioid,
                    instrument, pair_offsets, recital_card, shell, hands as plan, AFTERLENGTH, wolf_weight)
from cello_alloy import yellow_gold
from violin_frame import Fittings, bridge_depth
from violin_player import (CATCH, CONCERT_EFFORT, DYNAMICS, GOLD_OPEN, MEZZO_FORTE, OPEN, RING_MS, SEATED, VIBRATO,
                           directions, distribute, events, perform, readings, recital_pulse, rehearsal,
                           score, tempo)
from violin_fields import cycle_starts, edge_states, encode, unisons


class BoundedTravel(unittest.TestCase):
    def test_indexing_carriage(self):
        """G1/G3. A short return at its limit still slides along the rail."""
        # On a 540 mm carriage the two feeds can share 640 mm if the
        # return uses its full 100 mm. Equal costs give up 100 mm each.
        target = np.array([.44, -.09, .40])
        lo, hi = np.array([.05, -.1, .05]), np.array([.5, -.05, .5])
        x = travel(target, lo, hi, 1., 0., .54)
        np.testing.assert_allclose(x, [0., .34, .24, .54], atol=1e-14)
        # Insert an unrelated approach and reverse the direction of travel.
        y = travel(np.r_[-.2, target], np.r_[-.3, lo], np.r_[-.1, hi], 1., 0., .54)
        np.testing.assert_allclose(y[1:], x, atol=1e-14)
        np.testing.assert_allclose(travel(-target, -hi, -lo, 1., 0., .54), .54-x, atol=1e-14)

    def test_fixed_and_weighted_strokes(self):
        """G1. Twice the weight gives up half as much travel."""
        x = travel([.34, .38], 0., .4, [1., 2.], 0., .6)
        np.testing.assert_allclose(x, [0., .26, .6], atol=1e-14)
        fixed = travel([.1, .2], [.1, .2], [.1, .2], 1., 0., .3)
        np.testing.assert_allclose(fixed, [0., .1, .3], atol=1e-14)
        with self.assertRaises(ValueError):
            travel([.4, .4], .35, .45, 1., 0., .6)

    def test_carriage_clearance(self):
        """G1. A moving fence constrains the first feed, then retracts."""
        x = travel([.35, -.18, .48], [-.1, -.3, 0.], .5, 1., 0.,
                   [.6, .2, .6, .6])
        np.testing.assert_allclose(x, [0., .2, .02, .5], atol=1e-14)
        with self.assertRaises(ValueError):
            travel([.4, -.1], [.33, -.2], .5, 1., 0., [.6, .3, .6])
        with self.assertRaises(ValueError):
            travel([.4], 0., .5, 1., 0., [.6, np.nan])

    def test_carriage_waits_at_the_stop(self):
        """G1. A feed that may stand still keeps the carriage on the rail."""
        # Three feeds of 400 mm share 600 mm. The third step stays where it is.
        x = travel([.4, .4, 0., .4], [.05, .05, 0., .05], [.5, .5, .2, .5], 1., 0., .6)
        np.testing.assert_allclose(x, [0., .2, .4, .4, .6], atol=1e-14)


class Chaconne(unittest.TestCase):
    def test_crossing_inside_stroke(self):
        """G3. Reversing the stroke leaves the same reach at the crossing."""
        from violin_hands import crossing_limits
        x = np.array([.20,.32,.33,.45,.28,.33,.32,.20])
        # 0.32 m at the crossing, twice the available angular speed.
        cap = crossing_limits(x,np.full(7,4.16),np.array([1,5]),2.25)
        np.testing.assert_allclose(cap,[.16,.16])

    def test_swing_between_strings(self):
        """G1. The bow turns through every tangent between two sets of strings."""
        from violin_hands import swing
        edge = np.array([-34., -14., 7., 19., 32.])
        for before, after, angle in (({2, 3}, {0, 1}, 33.), ({3}, {0}, 33.), ({3}, {1}, 12.),
                                     ({1, 2}, {0}, 21.), ({1}, {2}, 0.), ({1, 2}, {2}, 0.)):
            self.assertEqual(swing(before, after, edge), angle)
            self.assertEqual(swing(after, before, edge), angle)

    def test_near_the_hand_only_while_crossing(self):
        """G1. A stroke that crosses at once starts at the frog and still gets its whole length."""
        # The first bow goes down, so the second comes back to the frog.
        lengths = (.2, .2, .45)
        wanted, spans = [np.full(1000, v) for v in lengths], [(0, 1000), (1000, 2000), (2000, 3000)]
        free, turned = np.full(4, .595), np.ones(3, bool)
        # Over the first tenth of the long stroke the bow may be .15 m out.
        x = directions(wanted, spans, free, turned, [[], [], [(0., .15), (.1, .15)]])
        self.assertLess(max(x[2], .9*x[2]+.1*x[3]), .15+1e-9)
        np.testing.assert_allclose(abs(np.diff(x)), lengths, atol=.004)
        # The same bound over the end of the stroke before it.
        x = directions(wanted[::2], spans[:2], free[:3], turned[:2], [[], [(.9, .15), (1., .15)]])
        self.assertLess(max(x[2], .1*x[1]+.9*x[2]), .15+1e-9)
        np.testing.assert_allclose(abs(np.diff(x)), lengths[::2], atol=.004)

    def test_stopped_answers(self):
        """G3. Same pitches, but the opening replies now have a moving stop."""
        from violin_hands import REACH, hand, notation
        wires = instrument(True, concert=True)[0]
        _, control, bars, events, starts, _ = perform(wires, 257, concert=True, score_cues=True)
        notes = notation(events, bars)
        stops = hand.fingering(notes, starts, wires, OPEN,
                               on_string=dict(enumerate(notes[:, 2])), reach=REACH)
        self.assertEqual(notes[:4, 3].tolist(), [62, 65, 69, 69])
        self.assertEqual(notes[10:13, 3].tolist(), [69, 76, 76])
        self.assertEqual([stops[i].finger for i in (2, 3, 10, 11, 12)], [0, 3, 0, 0, 4])
        for j in (3, 12):
            a, b, k = notes[j, :3]
            self.assertIn(a, starts)
            # As little as the recital's hand rolls here (bwv1004-chaconne-vibrato.tsv).
            self.assertGreater(np.ptp(control[a:b, k, 0]), .005)
        # Come over the inner strings onto the open fifth. D is still
        # loaded when A arrives, and A stays under the entering E.
        a, b = notes[11, :2]
        self.assertEqual(notes[10, 0], notes[8, 1])
        self.assertLess(notes[10, 0], a)
        self.assertEqual(notes[9, 1], a)
        self.assertTrue(np.all(control[notes[10, 0]+30:a-30, 1:3, 3] > 0))
        self.assertTrue(np.all(control[a+40:b-80, 2:, 3] > 0))
        self.assertTrue(np.all(control[a:b, 2:, 0] == 1))
        fifth = [j for j, (_, _, k, pitch, bar) in enumerate(notes)
                 if bar == 10 and (k,pitch) in ((1,69), (2,76))]
        self.assertEqual(len(fifth), 2)
        i, j = fifth
        self.assertEqual(stops[i].finger,stops[j].finger)
        self.assertGreater(stops[i].finger,0)
        np.testing.assert_array_equal(notes[i,:2],notes[j,:2])
        # The quiet E in 17 used to whistle, followed by a lost G.
        echo = notes[notes[:,4] == 17]
        self.assertEqual(echo[2:7,2:4].tolist(), [[2,76],[3,77],[3,79],[3,81],[3,82]])
        self.assertEqual([a in starts for a in echo[2:7,0]], [True,True,False,False,True])
        # The flat first finger can let go on G while it stays on D.
        # Reusing the next finger for D and C sharp on A ended its
        # hold before the roll had carried the bow onto that D.
        turn, = [j for j, (_, _, k, pitch, bar) in enumerate(notes)
                 if bar == 60 and (k,pitch) == (0,57)]
        self.assertEqual([s.finger for s in stops[turn:turn+4]], [1,1,3,2])
        # Keep the written B flat while three different notes above
        # it pass under the hair. Nothing else shares this bow.
        for bar in (19, 23):
            phrase = notes[notes[:,4] == bar]
            low, = phrase[(phrase[:,3] == 70) & (phrase[:,2] == 1)]
            sounding = phrase[(phrase[:,0] >= low[0]) & (phrase[:,0] < low[1])]
            self.assertEqual(sounding[:,2:4].tolist(), [[1,70],[2,76],[2,74],[2,73]])
            self.assertEqual(sounding[-1,1],low[1])
            self.assertTrue(np.all(control[low[0]+70:low[1]-70,1,3] > 0))
        # The two stopped Fs answer on the same string as the open
        # D. Do not spend the entire return on the neighbouring opens.
        calls = notes[notes[:,4] == 69][5:9]
        self.assertEqual(calls[:,3].tolist(), [65,62,65,69])
        travel = np.array([control[a:z,k,2].sum() for a,z,k,_,_ in calls])
        # Which way the bow goes here follows from the plan of the whole piece.
        travel *= -np.sign(travel[1])
        self.assertTrue(np.all(travel[::2] > -.4*travel[1::2]))
        self.assertTrue(np.all(travel[1::2] < 0))
        # One extra A in the first sweep of the chorale. The finger
        # reaches F sharp before high D. Both following chords start on F sharp.
        chord = notes[notes[:,4] == 197]
        self.assertEqual(chord[:,3].tolist(), [62,69,78,86]+[62,78,86]*2)
        self.assertEqual(chord[:4,2].tolist(), [1,2,2,3])
        self.assertEqual(chord[0,0],chord[1,0])
        self.assertEqual(chord[1,1],chord[2,0])
        self.assertLess(chord[2,0],chord[0,1])
        self.assertEqual(chord[0,1],chord[3,0])
        # Two written attacks, each on a stopped and an open D.
        self.assertEqual(len(events), 3667+1+2)
        self.assertEqual([(k,p) for _,_,k,p,_ in notes[-4:]], [(0,62),(1,62)]*2)
        for first,second in ((-4,-3),(-2,-1)):
            a,b = notes[first,:2]
            np.testing.assert_array_equal(notes[second,:2],[a,b])
            self.assertTrue(np.all(control[a+100:b-30,1,3] > 0))
            # The stopped D leads both attacks. The last draw pivots
            # fully onto the open D before the common lift.
            self.assertGreater(control[a+100,0,3], control[a+100,1,3])
            if first == -2:
                trailing = control[a:b,0,3] > 0
                last = np.flatnonzero(trailing)[-1]
                self.assertTrue(trailing[100:last+1].all())
                self.assertTrue(.93 < last/(b-a) < .96)
            else:
                self.assertTrue(np.all(control[a+100:b-30,0,3] > 0))
            self.assertGreater(np.ptp(control[a:b,0,0]),.01)
            self.assertTrue(np.all(control[a:b,1,0] == 1))
        turn = notes[-2,0]
        self.assertLess(control[turn-80,0,2]*control[turn+80,0,2], 0.)
        self.assertTrue(np.all(control[b:,0,0] < .7))
        # The first arpeggio rocks G-D-A-D. The small longitudinal gap
        # between G and D stops is playable with neighbouring fingers.
        # Reusing one pad here lifts the bass before half the note.
        for bar, bass, middle in ((93, 57, 65), (94, 60, 66)):
            pairs = [j for j, (_, _, k, pitch, b) in enumerate(notes)
                     if b == bar and k == 0 and pitch == bass]
            self.assertEqual(len(pairs), 2)
            for j in pairs:
                self.assertEqual(notes[j+1, 2:4].tolist(), [1, middle])
                self.assertNotEqual(stops[j].finger, stops[j+1].finger)

    def test_loudness_of_every_stop(self):
        """G0. A body of one stiff mode answers at every stop, up to where only the fundamental is heard."""
        wires, _, sections = instrument(steel=True, concert=True)
        body = np.r_[2*np.pi*9000., .02, np.full(8, .1)][None]
        ears = [np.full((8, 1), 1.), np.full((8, 1), .5)]
        level = voicing(ears, wires, body, [r for _, r in sections], place=wires[0, 6], rate=RATE)
        self.assertEqual(level.shape, (4, 32))
        self.assertTrue(np.isfinite(level).all())
        # Half the pressure in both ears is 6 dB less at every stop.
        half = voicing([e/2 for e in ears], wires, body, [r for _, r in sections], place=wires[0, 6], rate=RATE)
        np.testing.assert_allclose(level-half, 20*np.log10(2), atol=1e-9)

    def test_graduated_shell(self):
        """G1/G3. Integrate the back mass and check both skins at the glued seams."""
        from violin_plates import components, table
        source = table(MESH.table.read_bytes())
        parts = {}
        mass = 0.
        for name, tag, thickness, n, t, _ in components(source):
            parts[name] = thickness, n
            if name.startswith("back-"):
                self.assertEqual(tag, "bs-maple")
                # Heron's formula, independently of the construction.
                edges = np.linalg.norm(n[t, :3]-n[np.roll(t, 1, axis=1), :3], axis=2)
                s = edges.sum(axis=1)/2
                mass += 545.*thickness*np.sqrt(s*np.prod(s[:, None]-edges, axis=1)).sum()
        self.assertAlmostEqual(mass, .0943, places=9)
        for side, bounds in (("top-", (.0021, .0034)), ("back-", (.0022, .004))):
            values = [g for name, (g, _) in parts.items() if name.startswith(side)]
            self.assertEqual((min(values), max(values)), bounds)
        rows = iter(source.decode().splitlines())
        seated = set()
        for row in rows:
            if not row.startswith("tie\t"):
                continue
            _, plate, part, side, *_ = row.split()
            if int(side):
                a, b = (np.array(next(rows).split()[1:], int) for _ in range(2))
                t, p = parts[plate]
                skin = p[a, :3]+.5*int(side)*t*p[a, 3:]
                np.testing.assert_allclose(parts[part][1][b, :3], skin, atol=1e-7, rtol=0.)
                seated.add(part)
        self.assertEqual(seated, {"rib", "bridge", "bass-bar", "soundpost"})
        # Grain from foot to foot, on facets small enough to bend at the
        # waist. Cutting them moves no vertex of the scan and adds no wood.
        rows = source.decode().splitlines()
        k = next(i for i, row in enumerate(rows) if row.startswith("component\tbridge\t"))
        np.testing.assert_array_equal(np.array(rows[k+1].split()[1:], float), [1., 0., 0.])
        scan, coarse = next((p, t) for name, p, t, _ in shell.geometry(MESH.table.read_bytes())
                            if name == "bridge")
        fine, faces = next((p, t) for name, p, t, _ in shell.geometry(source) if name == "bridge")
        self.assertEqual(len(faces), 16*len(coarse))

        def area(points, tri):
            a, b, c = points[tri, :3].transpose(1, 0, 2)
            return np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()/2

        self.assertAlmostEqual(area(fine, faces)/area(fine, coarse), 1., places=9)
        # Only the feet moved, to meet the thinner top.
        moved = np.linalg.norm(fine[:len(scan), :3]-scan[:, :3], axis=1)
        self.assertGreater(moved.max(), 0.)
        self.assertEqual(moved[scan[:, 1] < scan[:, 1].max()-.006].max(), 0.)
        side = np.linalg.norm(fine[faces, :3]-fine[np.roll(faces, 1, axis=1), :3], axis=2)
        self.assertLess(side.max(), .0021)

    def test_sleeve(self):
        """G1. Match displacement and the slope jump at the G sleeve."""
        wires = instrument(True)[0]
        i, d, mass = wolf_weight(wires)
        self.assertEqual(i, 0)
        self.assertTrue(0 < d < AFTERLENGTH and mass > 0)
        _, tension, mu = wires[i, :3]
        # Independent transfer calculation from the fixed bridge, with
        # unit initial slope. The far end must land on a displacement node.
        omega = 2*np.pi*440*2**(4/12)
        k = omega*np.sqrt(mu/tension)
        y = np.sin(k*d)/k
        slope = np.cos(k*d) - mass*omega**2*y/tension
        phase = k*(AFTERLENGTH-d)
        self.assertAlmostEqual(y*np.cos(phase)+slope*np.sin(phase)/k, 0., places=14)
        self.assertGreater(abs(np.sin(k*AFTERLENGTH)/k), .01)

    def test_bridge_depth(self):
        """G3. Replace uniform maple by CT sections without adding wood."""
        source = MESH.table.read_bytes()
        nominal = next(float(line.split()[3]) for line in source.decode().splitlines()
                       if line.startswith("component\tbridge\t"))
        xyz, faces = next((p[:, :2], t) for name, p, t, _ in shell.geometry(source)
                          if name == "bridge")
        tri = xyz[faces]
        area = abs(np.linalg.det(tri[:, 1:]-tri[:, :1]))/2
        y = tri[:, :, 1].mean(axis=1)
        t = bridge_depth(G, y, area, nominal)
        self.assertTrue(np.all(t > 0))
        self.assertLess(t[y < -.05].mean(), nominal)
        self.assertGreater(t[y > -.03].mean(), nominal)
        self.assertAlmostEqual(area @ t, area.sum()*nominal, places=16)
        # The two visible faces taper about the same midsurface. Integrate
        # the piecewise linear drawing independently of the solver's strips.
        from violin_plates import seating
        view = seating(MESH.table)
        depth = np.array(view["bridgeDepth"])
        self.assertEqual(depth.shape, (len(xyz),))
        self.assertTrue(np.all(depth > 0.))
        self.assertLess(depth[xyz[:, 1] < -.05].mean(), depth[xyz[:, 1] > -.03].mean())
        self.assertAlmostEqual(area @ depth[faces].mean(axis=1), area @ t, places=16)

    def test_the_recital_hall(self):
        """G1. Everyone sits inside, and the left ear is where a listener's left is."""
        card = recital_card()
        room, source = np.array(card["room"]), np.array(card["source"])
        places = np.array([card["source"], *card["seats"], *(c["point"] for c in card["capsules"])])
        self.assertTrue(((places > .5) & (places < room-.5)).all())
        x0, x1, z0, z1 = card["platform"]
        self.assertTrue(x0 < source[0] < x1 and z0 < source[1] < z1)
        left, right = (np.array(c["point"]) for c in card["capsules"])
        self.assertAlmostEqual(np.linalg.norm(left-source), np.linalg.norm(right-source))
        self.assertAlmostEqual(np.linalg.norm(left-source), 2.4, delta=.02)
        # The scroll points at the audience, the strings up. From there E is on
        # the left and G on the right.
        self.assertLess(left[0], right[0])
        ears = np.array(pair_offsets()) @ FACING
        treble, bass = BRIDGE[3]-BRIDGE[0], ears[0]-ears[1]
        self.assertGreater(treble @ bass, 0)
        scroll, belly = np.array([0., 0., 1.]), np.array([0., -1., 0.])
        self.assertGreater(ears.mean(axis=0) @ scroll, 1.)
        self.assertGreater(np.array([0., 0., 1.]) @ FACING @ belly, .8)

    def test_stereo_arrivals(self):
        """G1. The on-axis centre arrives equally, a side image does not."""
        (left, a), (right, b) = crossed_pair(SOURCE, [0., 1., .12], 1.85, spacing=.17, opening=np.deg2rad(110.))
        self.assertAlmostEqual(np.linalg.norm(left-right), .17)
        self.assertAlmostEqual(a @ b, np.cos(np.deg2rad(110)))
        self.assertAlmostEqual(np.linalg.norm(left-SOURCE), np.linalg.norm(right-SOURCE))
        cells = np.array([[0, 0, 0], [-1, 0, 0]])

        def response(point, axis):
            return cardioid(cells, np.array([point, point*[-1, 1, 1]])-SOURCE, axis)

        l, r = response(left, a), response(right, b)
        self.assertAlmostEqual(l[0], r[0])
        self.assertLess(l[1], r[1])

    def test_pressure_memory(self):
        """G1. Two unequal paths, including a return beyond a block boundary."""
        n = PressureBank.block
        delayed = np.zeros((8, n+3))
        delayed[0, -1] = .5
        delayed[7, 0] = -1.
        direct = np.zeros((8, 1))
        direct[1, 0] = 1.
        bank = PressureBank(n+6, [delayed, direct])
        force = np.zeros((n+6, 8))
        force[:4, 0] = [1., -2., 3., -4.]
        force[n-1:n+2, 1] = [-.125, .25, .125]
        force[n+3, 7] = .5
        bank.observe(force[:n])
        bank.observe(force[n:n+2])
        bank.observe(force[n+2:])
        a, b = bank.finish()
        np.testing.assert_allclose(a[:n+2], 0, atol=1e-12)
        np.testing.assert_allclose(a[n+2:], [.25, -.75, .75, -1.])
        np.testing.assert_allclose(b, force[:, 1]/2, atol=1e-12)

    def test_cardioid_image_arrivals(self):
        """G1. A source in front, to the side and behind the microphone.

        The reflection from the wall behind the mic leaves the source
        in the same direction as the direct ray but hits the rear null.
        """
        cells = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 0], [0, -1, 0]])
        delta = np.array([[0, 2, 0], [1, 0, 0], [0, -3, 0], [0, 8, 0], [0, -6, 0]])
        np.testing.assert_allclose(cardioid(cells, delta, np.array([0, 2, 0])), [1, .5, 0, 0, 1])

    def test_concert_reading(self):
        """G3. Preserve the written pitches through the shift and re-bowing."""
        wires = instrument(True, concert=True)[0]
        np.testing.assert_array_equal(wires[:, 6], .028)
        x, c, bars, notes = plan(wires, 257, 1., None, concert=True)
        _, _, study, matched = plan(instrument(True)[0], 257, 1., None)
        expected = [OPEN[k]+s for _, _, k, s in matched]
        # Only rotate the unwritten middle-bass-middle-top figures.
        # Keep the written-out model, unisons and four-string sweeps.
        start = next(j for j, r in enumerate(matched) if r[0] >= study[88])
        end = next(j for j, r in enumerate(matched) if r[0] >= study[120])
        self.assertEqual(end-start, 32*24)
        for j in range(start, end, 4):
            m, lo, repeat, hi = expected[j:j+4]
            if lo < m == repeat < hi:
                expected[j:j+4] = lo, m, hi, m
        self.assertEqual([OPEN[k]+s for _, _, k, s in notes], expected)
        self.assertGreater(bars[1], study[1])
        self.assertEqual(len(x), bars[-1]+RING_MS+1)
        self.assertEqual([b for b, _ in cycle_starts(study)], [b for b, _ in cycle_starts(bars)])
        self.assertTrue(.054 < x.min() < x.max() < .596)
        np.testing.assert_allclose(np.diff(x)*1000, c[1:, 0, 2], atol=1e-12)
        self.assertLessEqual(abs(c[:, :, 2]).max(), .8)
        self.assertLessEqual(c[:, :, 3].sum(axis=1).max(), 2.3+1e-12)
        self.assertFalse(np.any(c[-RING_MS:, :, 3]))
        # The stopped D must not become a plucked open G during the tail.
        np.testing.assert_allclose(c[-RING_MS:, 0, 0], 2**(-7/12))
        # The bow lifts between the last two Ds. The finger stays down.
        turn = bars[-2]
        self.assertFalse(c[turn-90:turn-SEATED, :, 3].any())
        self.assertTrue(np.all(c[turn-90:turn, 0, 0] < .7))
        self.assertLess(c[turn-140, 0, 2]*c[turn+90, 0, 2], 0)
        a, z, _, _ = notes[3]
        self.assertEqual((a, z), (2455, 3180))
        self.assertFalse(np.any(c[z-70:z-SEATED, :, 3]))
        # Open fifth in the theme. The two strings meet the hair in
        # succession. The wrist can rock F below A without moving A.
        for bar in (1, 5, 249):
            phrase = [r for r in notes if bars[bar-1] <= r[0] < bars[bar]]
            self.assertEqual([r[2:] for r in phrase[-3:]], [(1, 3), (2, 0), (2, 0)])
            a, z, _, _ = phrase[-2]
            self.assertGreater(np.ptp(c[a:z, 1, 0]), .01)
            self.assertTrue(np.all(c[a:phrase[-1][1], 2, 0] == 1))
            self.assertLess(c[z-40, 2, 2]*c[z+40, 2, 2], 0)
        for bar in (2, 6, 126, 250):
            chord = [r for r in notes if bars[bar-1] <= r[0] < bars[bar]]
            # B flat and E ring into the lift before C sharp. The
            # restatement in 126 goes straight to the new bass.
            bass = chord[4][0]
            self.assertTrue(c[bass-500, 2:, 3].all())
            if bar == 126:
                self.assertTrue(c[bass-60, 2:, 3].all())
            else:
                self.assertFalse(c[bass-300:bass-SEATED, :, 3].any())
            self.assertTrue(c[bass+40, :2, 3].all())
            self.assertEqual([r[2:] for r in chord[-3:]], [(2, 0), (3, 0), (3, 0)])
            self.assertLess(chord[-3][0], chord[-2][0])
            a, z, _, _ = chord[-2]
            self.assertGreater(z-a, 1000)
            self.assertTrue(np.all(c[a+30:z-60, 2:, 3] > 0))
            self.assertTrue(np.all(c[a:z, 2:, 0] == 1))
        # In the variations, leave time to stop both notes on D/A.
        for bar in (10, 14, 191):
            fifth = [r for r in notes if bars[bar-1] <= r[0] < bars[bar]
                     and r[2] in (1, 2) and r[3] == 7]
            self.assertEqual([r[2:] for r in fifth], [(1, 7), (2, 7)])
            a, z, _, _ = fifth[0]
            self.assertEqual(fifth[1][:2], (a, z))
            self.assertFalse(c[a-40:a-SEATED, :, 3].any())
            self.assertTrue(np.all(c[a+30:z-60, 1:3, 3] > 0))
            self.assertTrue(np.all(np.ptp(c[a:z, 1:3, 0], axis=0) > .01))
        # A slur continues through a short clearance onto the open D.
        for bar in (89, 248):
            t = next(a for a, _, k, stop in notes
                     if bars[bar-1] <= a < bars[bar] and k == 1 and stop == 0)
            self.assertTrue(np.all(c[t-20:t+21, 0, 2]*c[t, 0, 2] > 0))
            self.assertFalse(c[t-3:t+4, :, 3].any())
            self.assertGreater(c[t+20, 1, 3], 0)

    def test_concert_articulation(self):
        """G3. Check the bow between attacks, including both moving voices."""
        clock = tempo(257, True)
        self.assertGreater(np.diff(clock).min(), 0)
        np.testing.assert_array_equal(tempo(121, True), clock[:2*(121*72-24)+1])
        _, c, bars, notes = plan(instrument(True, concert=True)[0], 257, 1., None, concert=True)

        def at(bar, tick):
            return clock[2*(72*(bar-1)+tick-24)]

        # A continuously rocked C sharp on A. In the free interval
        # before the second stroke, the hair and the finger move
        # independently. Do not reset the finger at the crossing.
        a, t, z = (at(99, u) for u in (27, 33, 45))
        self.assertTrue(np.all(c[a:z, 2, 1] == .989))
        self.assertFalse(c[t-60:t-24, 2, 3].any())
        self.assertGreater(np.ptp(c[t-17:t, 2, 0]), .0001)
        self.assertGreater(np.ptp(c[a:z, 2, 0]), .01)
        # E is absent in 104 beat two and 105 beat one. Release F
        # between its returns despite the identical fingering.
        self.assertEqual(c[at(105, 0), 3, 0], 1.)

        # The outside string leads. Keep the middle finger rocking
        # through its next unloading, including the two high C sharps.
        for b in range(110, 117):
            for t in range(0, 72, 6):
                a, z = at(b, t), at(b, t+6)
                outside = 1 if t % 12 == 0 else 3
                self.assertGreater(c[a+30, outside, 3], 0.)
                self.assertEqual(c[a+30, 2, 3], 0.)
                self.assertTrue(c[a+80:z-35, [outside, 2], 3].all())
        a = at(112, 54)
        self.assertGreater(np.ptp(c[a+4:a+40, 2, 0]), .0001)
        self.assertTrue(np.all(c[a:a+42, 2, 1] == .989))

        # Leave the strings after the octave and separate bass notes.
        # Keep moving through the adjacent slur and across the bar line.
        for bar, tick in ((65, 0), (65, 30), (69, 42), (71, 18)):
            a, z = at(bar, tick), at(bar, tick+6)
            self.assertGreater(c[a+50, :, 3].sum(), 0)
            # The hair is back on the string just before the next pull.
            self.assertFalse(c[z-35:z, :, 2].any())
            self.assertFalse(c[z-35:z-SEATED, :, 3].any())
        for bar, tick in ((67, 36), (70, 0), (71, 0)):
            a = at(bar, tick)
            self.assertGreater(c[a-35, 0, 2]*c[a+35, 0, 2], 0)
            self.assertGreater(c[a-35, :, 3].sum(), 0)

        # The bass takes appreciably more time than the same written
        # length at the head of the next two sweeps.
        bass = [at(b, 12)-at(b, 0) for b in (121, 122, 123)]
        self.assertGreater(bass[0], bass[1])
        self.assertGreater(bass[1], bass[2])
        self.assertGreater(bass[0], 1300)
        self.assertLess(bars[171]-bars[168], 9000)
        for b in (169, 170, 171, 172):
            for tick in (6, 12, 18, 24):
                a, z = at(b, tick), at(b, tick+6)
                self.assertGreater(c[a+40, 0, 3], 0)
                self.assertFalse(c[z-60:z-SEATED, :, 3].any())
                self.assertFalse(c[z-60:z, :, 2].any())
        for b, t, end, pitch in [(132, 24, 72, 64), (133, 24, 72, 62),
                                  (178, 0, 24, 74), (178, 24, 60, 76),
                                  (179, 0, 24, 71), (179, 24, 60, 72),
                                  (180, 0, 24, 67), (181, 0, 24, 74), (181, 24, 60, 74),
                                  (182, 0, 24, 74), (182, 24, 60, 73), (184, 24, 72, 64),
                                  (188, 24, 60, 74), (192, 24, 60, 74), (193, 0, 24, 74),
                                  (196, 24, 72, 76), (199, 0, 24, 83), (200, 0, 24, 74),
                                  (200, 24, 60, 73), (256, 0, 24, 55)]:
            (string,) = [k for a, z, k, s in notes
                         if at(b, t) <= a < at(b, t+12) and z == at(b, end) and OPEN[k]+s == pitch]
            # After the other voice changes, both still bear weight.
            force = c[at(b, end-12)+80, :, 3]
            self.assertGreater(force[string], 0)
            self.assertEqual(np.count_nonzero(force), 2)
        for i in range(4):
            on_string = [(a, z) for a, z, k, _ in notes if k == i]
            self.assertTrue(all(z <= a for (_, z), (a, _) in zip(on_string, on_string[1:])))
        # Change bow under C sharp, keep it going as C sharp resolves.
        a, z = at(132, 24), at(132, 60)
        self.assertLess(c[a+100, 0, 2]*c[z-100, 0, 2], 0)
        self.assertGreater(c[z-50, 0, 2]*c[z+50, 0, 2], 0)
        self.assertTrue(c[z-50:z+50, 1:3, 3].all())
        for b in (133, 209):
            a = at(b, 24)
            self.assertFalse(c[a-500:a-SEATED, :, 3].any())
            self.assertTrue(c[a+80, :, 3].any())
        a = at(133, 60)
        self.assertGreater(c[a-40, 0, 2]*c[a+40, 0, 2], 0)
        a = at(209, 18)
        self.assertEqual(c[a, 1, 3], 0.)
        self.assertGreater(c[a, 2, 3], 0.)
        for b, ticks in [(47, [30, 54]), (121, [30, 48]), (122, [30, 48]),
                         (123, [30, 48]), (255, [12, 24, 36, 42])]:
            for tick in ticks:
                a = at(b, tick)
                self.assertLess(c[a-30, 0, 2]*c[a+30, 0, 2], 0.)
        self.assertFalse(c[at(255, 0)-460:at(255, 0)-SEATED, :, 3].any())
        self.assertIn((at(255, 36), at(255, 42), 2, 7), notes)
        # Carry the ascent through the open D, recovering the hair on
        # G5. A reversal at every note would break up this run.
        run = c[at(248, 6):at(248, 72), 0, 2]
        turns = np.flatnonzero(np.diff(np.sign(run[run != 0])))
        self.assertEqual(len(turns), 1)
        peak = at(248, 42)
        self.assertLess(c[peak-30, 0, 2]*c[peak+30, 0, 2], 0)
        self.assertGreater(abs(c[peak-100, 0, 2]), abs(c[at(248, 6)+100, 0, 2]))
        self.assertGreater(abs(c[peak+100, 0, 2]), abs(c[at(248, 66), 0, 2]))
        self.assertGreater(abs(c[at(249, 12)-100, 0, 2]), abs(c[at(248, 66), 0, 2]))
        # The bow turns twice during the last pair but the fingers stay
        # down. It then lifts clear before the first of the two Ds.
        a, z = at(256, 24), at(256, 60)
        stroke = c[a:z, 0, 2]
        nz = np.flatnonzero(stroke)
        turns = nz[1:][np.diff(np.sign(stroke[nz])) != 0]
        np.testing.assert_array_equal(turns, [1481, 2931])
        self.assertTrue(np.all(c[a:z, :2, 0] < 1))
        self.assertFalse(c[z-325:z-SEATED, :, 3].any())
        self.assertGreater(c[z+70, 0, 3], 0)

    def test_a_hook_spares_the_long_note(self):
        """G3. In a dotted figure the long notes keep their hair: two notes go one way, then two the other."""
        long, short = np.full(1000, .4), np.full(330, .4)
        draws, spans, a = [], [], 0
        for v in [long, short]*6:
            spans.append((a, a+len(v)))
            draws.append(v)
            a += len(v)
        limit = np.full(len(draws)+1, .595)
        never = np.ones(len(draws), bool)
        lost = {}
        for name, turned in (("hooked", ~never), ("alternate", never)):
            sign = np.sign(np.diff(directions(draws, spans, limit, turned)))
            way = abs(np.diff(distribute(draws, concert=True, limit=limit, sign=sign)))
            lost[name] = 20*np.log10([d/v.sum()*1000 for d, v in zip(way, draws)])
            hooks = np.flatnonzero(sign[1:] == sign[:-1])
            self.assertEqual(len(hooks) > 0, name == "hooked")
        self.assertLess(abs(lost["hooked"]).max(), 2.5)
        self.assertGreater(np.ptp(lost["alternate"][2:-2]), 4)
        # Quick notes never share a direction, whatever that costs.
        quick = [np.full(n, .4) for n in (300, 100)*6]
        ends = np.cumsum([0]+[len(v) for v in quick])
        sign = directions(quick, list(zip(ends, ends[1:])), limit, ~never)
        self.assertTrue((sign[1:] != sign[:-1]).all())

    def test_pull_within_the_arm(self):
        """G3. No start asks for more than the hair can hold under the arm's weight."""
        wires = instrument(True, concert=True)[0]
        impedance = np.sqrt(wires[:, 1]*wires[:, 2])
        hz = 440*2**((np.array(OPEN)-69)/12)
        _, control, _, _, starts, _ = perform(wires, 257, CONCERT_EFFORT, concert=True, score_cues=True)
        speed, weight, length = abs(control[:, 0, 2]), control[:, :, 3], control[:, :, 0]
        caught = []
        for a in sorted(starts)[1:]:
            gain = 1000*np.diff(speed[a-1:a+60])
            t = int(gain.argmax())
            lead = np.flatnonzero((weight[a:a+60] > 0).mean(axis=0) > .5)
            # F beta/(Z T a) where the hair gains speed fastest.
            beta = wires[lead, 6]/wires[lead, 0]/length[a+t, lead]
            caught.extend(weight[a+t, lead]*beta*hz[lead]/length[a+t, lead]/(impedance[lead]*gain[t]))
        self.assertGreater(len(caught), 2300)
        # A pair divides what the arm has while its second string takes over.
        self.assertGreater(min(caught), .5*CATCH)
        self.assertGreater(np.percentile(caught, 10), .9*CATCH)
        # The hair stays on the strings through a change of bow, except
        # where it has to jump over one.
        lifted = weight.sum(axis=1) == 0
        landings = np.flatnonzero(lifted[:-1] & ~lifted[1:])
        flights = [a-np.flatnonzero(~lifted[:a+1])[-1] for a in landings[1:]]
        self.assertLess(np.sum(np.array(flights) < 20), .2*len(starts))

    def test_recital_follows_its_marks(self):
        """G3. The hair moves as the marks and the readings of the recital ask, on the recital's own clock."""
        pulse = recital_pulse()
        self.assertEqual(pulse[0], ((1, 24), 0.))
        self.assertTrue(np.all(np.diff([72*b+t for (b, t), _ in pulse]) > 0))
        self.assertGreater(np.diff([s for _, s in pulse]).min(), .1)
        wires = instrument(True, concert=True)[0]
        way, control, _, notes, _, _ = perform(wires, 257, CONCERT_EFFORT, concert=True, score_cues=True)
        speed, clock = control[:, 0, 2], tempo(257, True, score_cues=True)
        # Told that every second stop speaks 4 dB louder, the player gives it less hair.
        uneven = np.tile([4., 0.], (4, 16))
        known = perform(wires, 257, CONCERT_EFFORT, concert=True, score_cues=True, answer=uneven)[1][:, 0, 2]
        less = np.array([(10*np.log10(np.mean(known[a+60:z-40]**2)/np.mean(speed[a+60:z-40]**2)), uneven[i, int(round(stop))])
                         for a, z, i, stop in notes if z-a > 300])
        apart = np.median(less[less[:, 1] == 0, 0])-np.median(less[less[:, 1] == 4, 0])
        self.assertGreater(apart, 1.5)
        self.assertLess(apart, 4.)
        self.assertGreater(way.min(), .04)
        self.assertLess(way.max(), .61)
        # Beat by beat, within the 5 dB by which the accents spread them.
        beats = clock[::48]
        drawn = np.array([np.sqrt(np.mean(speed[a:b]**2)) for a, b in zip(beats, beats[1:])])
        place = 1+(np.arange(len(drawn))+1.5)/3
        marked = MEZZO_FORTE*10**(np.interp(place, *DYNAMICS)/20)
        self.assertGreater(np.corrcoef(np.log(drawn+.01), np.log(marked))[0, 1], .85)
        # Inside a held note of one stroke, as it was read.
        told, read = readings(), []
        for b, t, n, *_ in events(concert=True):
            a, z = (clock[int(2*(72*(b-1)+u-24))] for u in (t, t+n))
            course = speed[a+60:z-60]
            if (b, t) in told and z-a > 600 and (np.all(course > 0) or np.all(course < 0)):
                levels = told[b, t][0]
                middles = a+70+(z-a-120)*(np.arange(len(levels))+.5)/len(levels)
                read.append(np.corrcoef(20*np.log10(abs(speed[middles.astype(int)])+1e-3), levels)[0, 1])
        self.assertGreater(len(read), 60)
        self.assertGreater(np.median(read), .85)
        # The hand rolls wide where the recital's does and hardly where it does not.
        told = {(int(b), int(k)): np.mean([float(c) for c in cents.split()]) for b, k, cents, _ in
                (row.split("\t") for row in VIBRATO.read_text().splitlines() if not row.startswith("#"))}
        at = {clock[int(2*(72*(b-1)+t-24))]: told[b, t] for b, t, *_ in events(concert=True) if (b, t) in told}
        rolled = []
        for a, z, i, stop in notes:
            if stop and a in at and z-a > 500:
                cents = -1731.2*np.log(control[a+100:z-60, i, 0])
                u = np.arange(len(cents))
                rolled.append((at[a], (cents-np.polyval(np.polyfit(u, cents, 1), u)).std()*2**.5))
        rolled = np.array(rolled)
        self.assertGreater(len(rolled), 200)
        self.assertGreater(np.corrcoef(rolled.T)[0, 1], .8)

    def test_starts_to_practise(self):
        """G3. Each note is judged once, from hair laid on before it, in an order the solver can keep."""
        wires = instrument(True, concert=True)[0]
        _, control, _, notes, _, _ = perform(wires, 40, CONCERT_EFFORT, concert=True, score_cues=True)
        rows, share = rehearsal(control, notes, wires)
        laid, begins, ends, string = rows[:, :4].astype(int).T
        self.assertTrue(np.all((0 < laid) & (laid <= begins) & (begins < ends) & (ends < len(control)-1)))
        self.assertTrue(np.all(np.diff(laid) >= 0))
        self.assertEqual(len(set(zip(begins, string))), len(rows))
        # Nothing of one start is left to judge when the next hair is laid on.
        first = np.flatnonzero(np.r_[True, np.diff(laid) > 0])
        self.assertTrue(np.all(np.maximum.reduceat(begins, first)[:-1] < laid[first][1:]))
        # Almost every note that lasts eight periods is in the list.
        lasting = [(a, i) for a, b, i, stop in notes if control[a:min(a+60, b), i, 3].any()
                   and (b-a)*440*2**((OPEN[i]+stop-69)/12) >= 8000]
        heard = [np.any((string == i) & (abs(begins-a) < 60)) for a, i in lasting]
        self.assertGreater(np.mean(heard), .99)
        # The tried weight comes and goes smoothly.
        self.assertEqual((share.min(), share.max()), (0., 1.))
        self.assertLess(abs(np.diff(share)).max(), .12)

    def test_written_voices_and_rolls(self):
        """G3. Do not lose an inner voice when resolving the two signs."""
        bars = list(score())
        self.assertEqual([b for b, _ in bars], list(range(1, 258)))
        self.assertEqual(sum(len(ns) for _, ns in bars), 3085)
        played = list(events())
        for b, notes in bars:
            emitted = [(u, ks) for bar, u, _, ks, *_ in played if bar == b]
            for t, k, n in notes:
                self.assertTrue(any(t <= u < t+n and k in ks for u, ks in emitted), (b, t, k))
        self.assertEqual([ks for b, u, _, ks, *_ in played if b == 89 and 24 <= u < 36],
                         [[65], [62], [81], [62]])
        self.assertEqual([(ks, i) for b, u, _, ks, _, i in played if b == 91 and u < 12],
                         [([62], 0), ([62], 1), ([77], 2), ([62], 1)])
        self.assertEqual([ks for b, u, _, ks, *_ in played if b == 202 and u < 24],
                         [[59, 62], [62], [71, 78], [62]])

    def test_one_ribbon(self):
        """G0. All driven points fit on the same bow and straddle at most one gap."""
        wires, _, _ = instrument()
        x, hands, bars, notes = perform(wires)
        axial, _, _, offsets = bow(wires)
        self.assertEqual(len(notes), 3667)
        self.assertEqual([row[2:] for row in notes[-2:]], [(0, 7), (0, 7)])
        self.assertGreater(notes[-2][1]-notes[-2][0], 1800)
        self.assertTrue(12000 < bars[88]-bars[84] < 13000)
        windows = cycle_starts(bars)
        self.assertEqual(len(windows), 21)
        for bar, n in windows[:-1]:
            self.assertEqual(n % 3840, 0)
            self.assertTrue(96*bars[bar-1] <= n < n+3840 <= 96*bars[bar])
        self.assertEqual(windows[-1][0], 257)
        self.assertTrue(96*bars[-1] < windows[-1][1] < 96*(bars[-1]+301))
        self.assertLessEqual(hands[:, :, 3].sum(axis=1).max(), 2.3+1e-12)
        # The opening holds F under A and then echoes A on D.
        self.assertTrue(np.all(hands[300:1600, 1:3, 3] > 0))
        self.assertEqual(notes[3][2:], (1, 7))
        # A bow reversal should not split the opening slurred run.
        run = hands[bars[84]+60:bars[84]+500, 0, 2]
        self.assertTrue(np.all(run*run[0] > 0))
        self.assertGreater(x.min()+offsets.min(), 0)
        self.assertLess(x.max()+offsets.max(), axial[-1])
        self.assertEqual(len(x), bars[-1]+RING_MS+1)
        np.testing.assert_allclose(np.diff(x)*1000, hands[1:, 0, 2], atol=1e-12)
        self.assertLessEqual(abs(hands[:, :, 2]).max(), .8)
        self.assertTrue(np.all((hands[:, :, 0] > 0) & (hands[:, :, 0] <= 1)))
        for i, j in [(0, 2), (0, 3), (1, 3)]:
            self.assertFalse(np.any(hands[:, i, 3]*hands[:, j, 3]))

    def test_alloy(self):
        """G3. Retuning changes the stops, preserving all the score pitches."""
        metal = yellow_gold()
        wood, air, _ = instrument(True)
        wires, other, sections = instrument(metal=metal)
        np.testing.assert_allclose(wires[:, 1], wood[:, 1], rtol=1e-12)
        self.assertTrue(np.all(np.any(air != other, axis=1)))
        for i, (name, radius) in enumerate(sections):
            self.assertEqual(name, "gold-14k-px0314")
            area = np.pi*radius**2
            self.assertAlmostEqual(wires[i, 2]/area, metal.density)
            self.assertLess(wires[i, 1]/area, metal.proof)
            if i >= 2:
                with self.assertRaisesRegex(ValueError, "MPa"):
                    metal.wire(wires[i, 0], 2*radius, OPEN[i], .036)
        frame = Fittings(MESH.table.parent, metal=metal)
        for material in [frame.maple, frame.spruce, frame.board]:
            self.assertEqual(material, (metal.young, metal.shear, metal.density, metal.loss))
        with self.assertRaises(ValueError):
            instrument(True, metal=metal)
        x, wood_controls, bars, expected = plan(wood, 257, 1., None)
        y, control, clock, actual = plan(wires, 257, 1., metal)
        np.testing.assert_array_equal(control[:, :, 2:], wood_controls[:, :, 2:])
        self.assertNotEqual(control[600, 2, 0], wood_controls[600, 2, 0])
        np.testing.assert_array_equal(bars, clock)
        np.testing.assert_array_equal(x, y)
        self.assertEqual([(a, z, i, stop+OPEN[i]) for a, z, i, stop in expected],
                         [(a, z, i, stop+GOLD_OPEN[i]) for a, z, i, stop in actual])
        self.assertTrue(np.all(wires[:, 0]*control[:, :, 0].min(axis=0) > wires[:, 6]+bow(wires)[1][0]/2))
        self.assertLessEqual(control[:, :, 3].sum(axis=1).max(), 2.3+1e-12)

    def test_station_events(self):
        """G0. Carry grip, slip and lift even below the plot resolution."""
        loads = np.array([[0., 0, 0, 0], [.2, .3, .3, 0], [0, 0, 0, .7], [.5, 0, 0, 0]])
        tag = edge_states(loads, np.array([0., .3, 1, 0]),
                          np.array([0., 1e-8, 0., -1.]), np.array([0., 0., 2., -1.]))
        np.testing.assert_array_equal(tag, [0, 32+2+4, 64+1, 16+8])
        np.testing.assert_array_equal(encode(np.array([0., 1e-8, 1., -1.]), 1.), [0, 0, 127, -127])
        with self.assertRaises(ValueError):
            encode(np.array([1.2]), 1.)

    def test_cavity_and_notches(self):
        """G1. Independently integrate the air volume. Reject a doubled air charge."""
        source = MESH.table.read_bytes()
        measured = float(next(s.split()[1] for s in source.decode().splitlines()
                              if s.startswith("cavity\t")))
        _, weights = shell.cavity_points(source, MESH.step, rib_nodes=MESH.rib_nodes)
        self.assertLess(abs(weights.sum()/measured-1), .01)
        self.assertGreater(abs(2*weights.sum()/measured-1), .9)
        self.assertLess(np.linalg.norm(BRIDGE-MESH.contacts[:, 0], axis=1).max(), .0006)

    def test_material_and_twist(self):
        """G3. A one-section substitution changes wave speed and displaced air."""
        a, air, _ = instrument()
        b, other, _ = instrument(True)
        np.testing.assert_array_equal(a[:3], b[:3])
        np.testing.assert_array_equal(air[:3], other[:3])
        self.assertGreater(b[3, 1], a[3, 1])
        self.assertFalse(np.array_equal(air[3], other[3]))
        near = a[3, 6]-bow(a)[1][0]/(2*np.sqrt(3))
        samples = near*RATE/(a[3, 0]*a[3, 7])
        self.assertGreater(samples, 0)
        self.assertLess(samples, 1)
        old = (.034-bow(a)[1][0]/(2*np.sqrt(3)))*RATE/(a[3, 0]*a[3, 7])
        self.assertLess(1, old)
        self.assertLess(old, 2)

    @unittest.skipUnless(os.environ.get("VIOLIN_TAKE"), "supply the completed mechanical solve")
    def test_decoded_performance(self):
        """G3. Inspect actual contacts, A after the roll, and free decay."""
        src = Path(os.environ["VIOLIN_TAKE"])
        hands = np.load(src/"hands.npz")
        load = np.memmap(src/"contact.bin", "<f4", "r").reshape(-1, 4)
        rate, pressure = wavfile.read(src/"room32.wav", mmap=True)
        self.assertEqual(rate, RATE)
        if pressure.ndim == 2:
            self.assertEqual(pressure.shape[1], 2)
            self.assertFalse(np.array_equal(pressure[:rate, 0], pressure[:rate, 1]))
            self.assertLess(abs(pressure[:, 1]).max(), 1)
            # G3. Excess weight can pull one voice flat despite a correct
            # stop. Check both wires in the full take, over several cycles
            # of vibrato. Cold starts at bar 20 can miss the failure.
            for bar, string, shift in [(15, 2, 7), (20, 2, 7), (20, 3, 3), (23, 3, 3)]:
                start, end = hands["bars"][bar-1:bar+1]
                (a, z), = [(a, z) for a, z, k, stop in hands["notes"]
                           if start <= a < end and k == string and stop == shift and z-a >= 600]
                raw = np.memmap(src/"ports.bin", "<f4", "r", offset=a*96*29*4,
                                shape=((z-a)*96, 29))
                target = 440*2**((OPEN[string]+shift-69)/12)
                pitches = []
                for t in range(60, z-a-120, 60):
                    g = raw[t*96:(t+60)*96, 3+string].astype(float)
                    pitches.append(abs(np.fft.rfft((g-g.mean())*np.hanning(len(g)), rate)).argmax())
                self.assertGreaterEqual(len(pitches), 8)
                self.assertLess(abs(1200*np.log2(np.median(pitches)/target)), 50, (bar, pitches))
            # G3. An overloaded handover to open D can choke the note.
            # Check the dominant bridge reaction after leaving G in 248.
            start, end = hands["bars"][247:249]
            (a, z), = [(a, z) for a, z, k, stop in hands["notes"]
                       if start <= a < end and k == 1 and stop == 0]
            raw = np.memmap(src/"ports.bin", "<f4", "r", offset=(a+14)*96*29*4,
                            shape=((z-a-26)*96, 29))
            g = raw[:, 4].astype(float)
            peak = abs(np.fft.rfft((g-g.mean())*np.hanning(len(g)), rate)).argmax()
            self.assertLess(abs(peak-440*2**(-7/12)), 5)
            pressure = pressure[:, 0]
        self.assertEqual(len(pressure), len(load)*16)
        self.assertEqual(len(pressure), (hands["bars"][-1]+RING_MS)*96)
        self.assertTrue(np.all(load[-RING_MS*6:] == 0.))
        self.assertEqual(len(hands["notes"]), 3670 if "player.bin" in hands else 3667)
        if "player.bin" in hands:
            # G3. A string change near the tip once required the hand
            # to move at 3.31 m/s despite modest speed along the hair.
            # Inspect the path actually sent to the viewer. Each end
            # of a CEL1 chord is rounded to the nearest 20 micrometres.
            import json
            from violin_hands import HOLD
            with (src/"player.bin").open("rb") as f:
                self.assertEqual(f.read(4), b"CEL1")
                card = json.loads(f.read(int.from_bytes(f.read(4), "little")))
                player = np.fromfile(f, "<i2").reshape(-1, card["stride"])
                xyz = player[:, :3].astype(float)
            end = hands["bars"][-1]+RING_MS
            self.assertEqual(card["duration"], end)
            dt = np.diff(np.r_[np.arange(0, end, card["step"]), end])*.001
            travel_m = np.linalg.norm(np.diff(xyz, axis=0), axis=1)/50000
            self.assertEqual(len(travel_m), len(dt))
            self.assertTrue(np.all(travel_m <= HOLD["sweep_speed_mps"]*dt+np.sqrt(3)/50000))
            # The tail starts with a freely ringing D. The middle pad
            # then bears on D while the fourth still holds D on G.
            # Compare CEL1 forces and masks to the solver's two returns.
            lift = hands["bars"][-1]
            early, late = player[(lift+1500)//card["step"]], player[(lift+3000)//card["step"]]
            self.assertEqual(early[26], 0)
            self.assertEqual((late[33], late[57]), (2, 1))
            self.assertTrue(0 < late[26] < late[50])
            returns = np.memmap(src/"returns.f64", "<f8", "r").reshape(-1, 4, 4)
            d = returns[-end-1:, 1]
            self.assertEqual(d[lift+1500, 1], 0.)
            self.assertTrue(0 < d[lift+3000, 1] < 1)
            self.assertTrue(0 < d[lift+3000, 3] < d[lift+1500, 3])
        gallery_rate, gallery = wavfile.read(src/"gallery.wav", mmap=True)
        self.assertEqual(gallery_rate, rate)
        self.assertEqual(gallery.shape, pressure.shape)
        box_rate, box = wavfile.read(src/"box.wav", mmap=True)
        self.assertEqual(box_rate, rate)
        self.assertEqual(box.shape, pressure.shape)
        tags = np.memmap(src/"edges.bin", "u1", "r")
        self.assertEqual(len(tags), len(pressure))
        np.testing.assert_array_equal(tags[::16] > 0, load.max(axis=1) > 0)
        self.assertFalse(np.array_equal(box[:rate], pressure[:rate]))
        for mic in (pressure, gallery, box):
            self.assertLess(float(mic.max()), 1)
            self.assertGreater(float(mic.min()), -1)
        self.assertFalse(np.array_equal(gallery[:rate], pressure[:rate]))
        # Unison vs sympathetic response. The bow excites G, then D.
        # In the coda neither carries bow pressure but D still moves.
        ports = np.memmap(src/"ports.bin", "<f4", "r").reshape(-1, 29)
        frames = []
        for _, n in cycle_starts(hands["bars"]):
            f = np.zeros((3840, 44), "<f4")
            f[:, 1:3] = -ports[n:n+3840, 3:5]
            f[:, 40:44] = load[n//16:n//16+240].repeat(16, axis=0)
            frames.append(f)
        stopped, opened, free = unisons(hands["bars"], frames)
        self.assertGreater(stopped["load"][0], stopped["load"][1])
        self.assertGreater(opened["load"][1], opened["load"][0])
        self.assertEqual(free["load"], [0., 0.])
        gold = hands["notes"][2, 3] == OPEN[2]-GOLD_OPEN[2]
        if gold:
            # The detuned A needs a stopped finger. Confirm the two
            # sources in the forces, independent of the hall transfer.
            np.testing.assert_array_equal(np.fromfile(src/"drive.bin", "<f8", 40, offset=6*8)
                                          .reshape(4, 10), instrument(metal=yellow_gold())[0])
            for k, hz in [(4, 349), (5, 440)]:
                force = ports[RATE:RATE*3//2, k].astype(float)
                spectrum = abs(np.fft.rfft((force-force.mean())*np.hanning(len(force))))
                self.assertLess(abs(2*(spectrum[20:].argmax()+20)-hz), 12)
            for k in (0, 1):
                self.assertGreater(free["rms"][k], 0)
                self.assertLess(free["rms"][k], (stopped, opened)[k]["rms"][k])
        else:
            self.assertGreater(free["rms"][1], free["rms"][0])
        lo, hi = np.array(free["envelope"][1]).T
        self.assertAlmostEqual(hi.max(), frames[-1][:, 2].max(), places=5)
        self.assertAlmostEqual(lo.min(), frames[-1][:, 2].min(), places=5)
        for a, b, i, _ in hands["notes"]:
            self.assertGreater(load[a*6:b*6, i].mean(), 0)
        a = pressure[RATE:RATE*3//2]
        peaks = abs(np.fft.rfft(a*np.hanning(len(a))))
        for hz in (349, 440):
            band = slice((hz-30)//2, (hz+30)//2)
            self.assertLess(abs(2*(band.start+peaks[band].argmax())-hz), 12)
            if not gold:
                self.assertGreater(peaks[band].max(), .025*peaks.max())
        self.assertGreater(np.linalg.norm(a), 100*np.linalg.norm(pressure[-len(a):]))


if __name__ == "__main__":
    unittest.main()
