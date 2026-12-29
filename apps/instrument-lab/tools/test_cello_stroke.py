import math
import struct
import unittest

import cello_stroke as cello


class CelloStroke(unittest.TestCase):
    def test_bearing_changes(self):
        """G0. Lift, re-contact and a changed leader between two loaded probes."""
        from cello_prelude import bearing_changes
        # Ignore every intervening native frame, including transient recontacts.
        frames = b"".join(bytes([tag])+b"\x15"*15 for tag in (0, 0x26, 0x29, 0x45, 0, 0x45))
        self.assertEqual(bearing_changes(frames), [[1,2], [3,4], [4,0], [5,4]])

    def test_recital_cadences(self):
        """G3. The new fingerings leave room for a bowed resolution and a rest."""
        import numpy as np
        import cello_prelude as p
        notes, strokes, duration = p.score(recital=True)
        self.assertEqual(len(notes), 826+21+11+14)
        self.assertEqual(strokes, sorted(set(strokes)))
        bars = {bar: [n for n in notes if n[4] == bar] for bar in range(1, 92)}
        crossings = p.transfers(notes, strokes)
        # The recording draws 329 bows. Inside them the hair goes over to
        # another string 272 times, 62 times past one or two in between.
        self.assertEqual(len(strokes), 329)
        apart = [abs(k-i) for _, i, k in crossings]
        self.assertEqual([apart.count(n) for n in (1, 2, 3)], [210, 34, 28])
        # Two eighths to a bow in the running figure, and every bar on a
        # down-bow unless a slur crosses the bar line.
        for bar, played in bars.items():
            if bar not in p.BOWING and len(played) == 8:
                self.assertEqual([n[0] in strokes for n in played], [True, False]*4)
        self.assertEqual([bar for bar, played in bars.items() if played[0][0] not in strokes],
                         [50, 51, 72, 73, 74, 75])
        # The fermata splits two strokes, not the rising scale after it.
        pickup = bars[49][1:]
        self.assertGreater(bars[48][-1][1]-bars[48][-1][0], 1000)
        self.assertGreater(bars[49][0][1]-bars[49][0][0], 3400)
        self.assertGreater(pickup[0][0]-bars[49][0][1], 500)
        rolls = [bars[bar][0][1]-bars[bar][0][0] for bar in (59, 60)]
        self.assertGreater(rolls[0], rolls[1])
        self.assertGreater(rolls[1], 350)
        self.assertEqual([(t, i, k) for t, i, k in crossings
                          if bars[49][0][0] <= t < bars[50][0][0]],
                         [(pickup[1][0], 1, 2), (pickup[-1][0], 2, 3)])
        self.assertEqual([n[0] in strokes for n in bars[49]], [True, True]+[False]*5)
        self.assertEqual([n[3] for n in bars[1]], [n[3] for n in bars[2]])
        self.assertGreater(bars[1][0][1]-bars[1][0][0], 2*(bars[2][0][1]-bars[2][0][0]))
        self.assertEqual({n[0]-bars[91][0][0] for n in bars[91]}, {0,1200})
        self.assertEqual([n[3] for n in bars[61][-23:]], [55, 54]*11+[55])
        self.assertEqual([n[3] for n in bars[90][:16]], [62, 63]*7+[62, 58])
        # The recording runs through the trill of bar 90 without a turn.
        self.assertNotIn(bars[90][14][0], strokes)
        # The low B flat is struck with the first trilled note and left; the trill goes on alone,
        # from the upper note the bow already held.
        bass, = [n for n in bars[81] if n[2] == 1]
        top = [n for n in bars[81] if n[2] == 2 and n[0] >= bass[0]]
        self.assertEqual([n[3] for n in top], [51, 50]*6+[51])
        self.assertEqual((top[0][0],top[0][0]+680),tuple(bass[:2]))
        self.assertGreater(top[-1][1]-bass[1], 2000)
        # The first chord of bar 59 stands on D and A natural, a fifth under one finger.
        self.assertEqual(sorted(n[3] for n in bars[59] if n[0] == bars[59][0][0]), [38, 45])
        # The trill of bar 61 ends in a breath. That of bar 81 runs into bar 82, as the recording does.
        for bar, delay in ((61, 610), (81, 0)):
            end = max(n[1] for n in bars[bar])
            self.assertEqual(bars[bar+1][0][0]-end, delay)
        for metal in (None, p.yellow_gold()):
            controls, x = p.gestures(notes, strokes, duration, p.strings(metal),
                                     p.GOLD_OPEN if metal else p.OPEN, recital=True)
            self.assertTrue(np.all((x>0) & (x<p.hair()[2])))
            self.assertTrue(np.allclose(2000*np.diff(x),controls[:-1,0,2]+controls[1:,0,2]))
            # Down and up in turn, two eighths each. No bow of the piece repeats a direction.
            for i, (start, end) in enumerate(n[:2] for n in bars[1]):
                self.assertTrue((controls[start+30:end-30,0,2]*(-1)**(i//2) < 0).all())
            ways = [np.sign(controls[a:b, 0, 2].sum()) for a, b in zip(strokes, strokes[1:]+[duration])]
            self.assertTrue(all(a == -b for a, b in zip(ways, ways[1:])))
            # A bow that turns on one string slows down under its own weight, not under
            # that of the next stroke, and has the new weight soon after it draws again.
            turns = [(a, i) for a, _, i, *_ in notes if a in strokes and any(n[1:3] == [a, i] for n in notes)]
            self.assertGreater(len(turns), 150)
            grows = 0
            for a, i in turns:
                self.assertLessEqual(controls[a-1, i, 3], controls[a-90:a-59, i, 3].max()*(1+1e-9))
                self.assertGreater(controls[a-90:a+40, i, 3].min(), 0.)
                grows += controls[a+int(p.RELEASED), i, 3] > 1.2*controls[a-60, i, 3]
            self.assertGreater(grows, 3)
            # Inside a bow the hair slows on the way to the next string, with
            # both strings loaded halfway, and never stops. The new note
            # opens out from there: it is fastest later, not at the change.
            opened, slowed, rough = [], {}, p.careful(notes)
            for t, old, new in crossings:
                before = t-max(n[0] for n in notes if n[1] == t)
                after = min(n[1] for n in notes if n[0] == t)-t
                if min(before, after) > 280 and abs(new-old) == 1:
                    drawn = abs(controls[t-60:t+after, 0, 2])
                    self.assertGreater(drawn[:120].min(), .05*drawn[60:].max())
                    opened.append(drawn[60]/drawn[60:].max())
                    # Where the string scraped in practice the arm has slowed before the weight has gone over.
                    slowed.setdefault(t in rough, []).append(drawn[60-p.SLOW[0]]/drawn[:15].max())
                    self.assertTrue((controls[t, [old, new], 3] > 0.).all())
                    self.assertFalse(controls[t+p.ROLL//2+1, old, 3])
            self.assertLess(max(slowed[True]), .6)
            self.assertGreater(np.median(slowed[False]), .6)
            self.assertLess(np.median(opened), .75)
            self.assertLess(max(opened), .9)
            a = bars[1][1][0]
            # Real vibrator motion changes travel time on a held stop.
            self.assertGreater(np.ptp(controls[a:bars[1][1][1]-30,3,0]), .008)
            # The pressure migrates to each new string without a lift.
            for t, old, new in ((pickup[1][0], 1, 2), (pickup[-1][0], 2, 3)):
                self.assertTrue((controls[t, [old, new], 3] > 0.).all())
                self.assertTrue((controls[t-45:t+45, :, 3].sum(axis=1) > 0.).all())
            speed = abs(controls[:, 0, 2])
            for bar in range(1, 5):
                start, end = bars[bar][-1][:2]
                self.assertGreater(speed[end-100], speed[start+40])
            start, end = bars[49][0][:2]
            # The held bass opens for about a second, as in the recording, and dies to less than half.
            top = start+speed[start:end].argmax()
            self.assertGreater(top, start+700)
            self.assertLess(top, start+1500)
            self.assertLess(speed[end-360], .5*speed[top])
            self.assertLess(speed[pickup[0][0]+200], .5*speed[pickup[-1][0]+p.AGAIN])
            for start, end in [(bars[49][0][1], bars[49][1][0]),
                               (bars[61][-1][1], bars[62][0][0]),
                               (bars[81][-1][1], bars[82][0][0])]:
                # The hair is at rest, off the string until it is set down for the next stroke.
                self.assertFalse(controls[start:end,:,2].any())
                self.assertFalse(controls[start:end-26,:,3].any())
            # A long stroke keeps a hand's breadth of hair in reserve, where it stiffens.
            for start, end in zip(strokes, strokes[1:]):
                if end-start > p.LONG:
                    self.assertGreater(x[end], p.HAIR[0]+p.RESERVE-.002)
                    self.assertLess(x[end], p.HAIR[1]-p.RESERVE+.002)
            # The marks reach the arm: the whispered bars take a third of the loud ones' hair speed.
            loud, soft = (np.median([speed[a:b].max() for a, b in zip(strokes, strokes[1:])
                                     if bars[bar][0][0] <= a < bars[bar+1][0][0]]) for bar in (84, 63))
            self.assertLess(soft, loud/3)

    def test_every_string_of_a_chord_is_practised(self):
        """G0. Practice hears all strings that set out together, the lowest first."""
        import cello_prelude as p
        notes, strokes, duration = p.score(recital=True)
        slurred = {b for b, _, _ in p.transfers(notes, strokes)}
        entries = sorted({*strokes, *slurred})
        rows = p.rehearsal(notes, entries, duration, p.strings(), p.OPEN, slurred)
        chords = 0
        for a in entries:
            lowest, *others = sorted((n[3], n[2], (n[1]-a)*.44*2**((n[3]-69)/12)) for n in notes if n[0] == a)
            judged = [int(r[3]) for r in rows if r[1] == a]
            self.assertEqual(judged[0], lowest[1])
            chords += bool(others)
            for _, wire, periods in others:
                self.assertEqual(wire in judged, periods >= 8, a)
        self.assertGreater(chords, 3)

    def test_hair_plan(self):
        """G1. Strokes that fit keep their lengths; the ones before a long note give way to it."""
        import numpy as np
        import cello_prelude as p
        lengths = np.array([.1, .1, .08, .12, .1])
        places = p.hair_plan(lengths, [400]*5)
        np.testing.assert_allclose(abs(np.diff(places)), lengths, atol=.0011)
        np.testing.assert_array_equal(np.sign(np.diff(places)), [-1, 1, -1, 1, -1])
        # From the middle of the bow no way is left for a long note, .42 m of
        # hair. The greedy player drew what was left: .205 m, or 6 dB softer.
        lengths = np.array([.1, .1, .1, .1, .42])
        durations = np.array([400, 400, 400, 400, 2200])
        places = p.hair_plan(lengths, durations)
        self.assertGreater(abs(places[-1]-places[-2]), .35)        # within 1.6 dB of the length it asks for
        self.assertGreaterEqual(places.min(), p.HAIR[0]-1e-9)
        self.assertLessEqual(places.max(), p.HAIR[1]+1e-9)
        self.assertGreaterEqual(places[-1], p.HAIR[0]+p.RESERVE-1e-9)
        # No other plan that alternates is cheaper: try a coarse grid by hand.
        change = lambda x: (durations/1000*(20*np.log10(np.maximum(abs(np.diff(x)), 1e-9)/lengths))**2).sum()
        rng = np.random.default_rng(7)
        turns = np.sign(np.diff(places))
        for _ in range(2000):
            other = np.clip(places+np.r_[0, rng.normal(0, .02, 5)], *p.HAIR)
            other[-1] = np.clip(other[-1], p.HAIR[0]+p.RESERVE, p.HAIR[1]-p.RESERVE)
            if (np.sign(np.diff(other)) == turns).all():
                self.assertGreater(change(other), change(places)-.05)

    def test_fixed_hand(self):
        """G3. Both strings share one multiplier across the entire crossing."""
        import numpy as np
        from cello_prelude import apply_hand
        control = np.zeros((4, 4, 4))
        control[1:, 1:3, 3] = [[2,0], [1,1], [0,2]]
        apply_hand(control, np.array([1., .875, .875, .875]))
        np.testing.assert_array_equal(control[1:, 1:3, 3], [[1.75,0], [.875,.875], [0,1.75]])
        with self.assertRaisesRegex(ValueError, "within a stroke"):
            apply_hand(control, np.array([1., .875, 1., 1.]))
        with self.assertRaisesRegex(ValueError, "duration"):
            apply_hand(control, np.ones(3))
        with self.assertRaisesRegex(ValueError, "range"):
            apply_hand(control, np.full(4, np.nan))

    def test_grip_rehearsal_requires_fresh_finger_controls(self):
        """G0. Refuse a missing hand or a fixed replay before building the shell."""
        from argparse import Namespace
        from cello_prelude import run
        for player, stored in [(None, None), ("cello_performer", "hand.f64")]:
            args = Namespace(performer=player, recital=True, hand=stored, grip_rehearsal=True)
            with self.assertRaisesRegex(ValueError, "fresh pressure plan"):
                run(args)

    def test_bearing_strings(self):
        """G0. Both contacts survive rounding, with no phantom contact at lift."""
        import numpy as np
        from cello_fields import contact_shares
        loads = np.array([[0,0,0,0], [0,1,0,0], [0,1,1,0], [0,0,1e-8,1]], dtype="f4")
        total = loads.sum(axis=1)
        codes = contact_shares(loads, total)
        np.testing.assert_array_equal(codes > 0, loads > 0)
        np.testing.assert_array_equal(codes.sum(axis=1), [0,255,255,255])
        self.assertLessEqual(abs(int(codes[2,1])-int(codes[2,2])), 1)
        with self.assertRaisesRegex(ValueError, "played bow"):
            contact_shares(loads, total[::-1])

    def test_probe_contact_states(self):
        """G0. Companding must not invent lift or stick on either edge."""
        import numpy as np
        from cello_prelude import probe_codes
        rows = np.zeros((3, 27), dtype=np.float32)
        rows[1, [0,1,2,26]] = [1e-8, 1e-8, -1e-8, 1e-8]
        rows[2] = 1
        codes = probe_codes(rows, rows.max(axis=0))
        np.testing.assert_array_equal(codes[:, [0,1,2,26]],
                                      [[0,0,0,0], [0,1,-1,1], [127]*4])
        rows = np.zeros((5, 28))
        rows[:,27] = [0., 1e-7, .25, 1.-1e-7, 1.]
        np.testing.assert_array_equal(probe_codes(rows,np.ones(28))[:,27],
                                      [0,1,32,126,127])

    def test_prelude_forces(self):
        """G3. Same length and instrument do not imply the same performance."""
        import json
        import numpy as np
        from scipy import signal
        from cello_fields import prelude_probes
        for tag, width in ((b"BWV8", 27), (b"BWV9", 28)):
            raw = np.zeros((48, width+1), dtype=np.float32)
            raw[16, 3:11] = [1,-1,1,-1,-1,1,-1,1]
            scale = float(signal.resample_poly(raw[:,3], 1, 16)[1])
            codes = np.zeros((3, width), dtype="i1")
            codes[1, 3:7] = [127,-127,127,-127]
            codes[1, 14:18] = -codes[1, 3:7]
            meta = json.dumps(dict(count=3, rate=3000, scales=[scale]*width)).encode()
            take = tag+struct.pack("<I",len(meta))+meta+bytes(2)+codes.tobytes()
            self.assertEqual(prelude_probes(take, raw)[0]["lined"], tag == b"BWV9")
            if tag == b"BWV9":
                # The same ribbon probes on the original unlined body.
                unlined = json.dumps(dict(json.loads(meta), lined=False)).encode()
                split = tag+struct.pack("<I",len(unlined))+unlined+bytes(2)+codes.tobytes()
                self.assertFalse(prelude_probes(split, raw)[0]["lined"])
            with self.assertRaisesRegex(ValueError, "clocks"):
                prelude_probes(take, raw[:-1])
            for j, change in ((3, -1), (10, 2)):
                other = raw.copy()
                other[:, j] *= change
                with self.assertRaisesRegex(ValueError, "Bridge reaction"):
                    prelude_probes(take, other)

    def test_bridge_power(self):
        """G3. Average work, not the product of two averaged signals."""
        import numpy as np
        from cello_fields import bridge_power
        rows = np.zeros((96, 28), dtype="<f4")
        rows[::2,3:11] = [-1, 2, 0, 0, -1, 0, -3, 1]
        rows[1::2,3:11] = -rows[::2,3:11]
        rows[:48:2,11:19] = [1, 1, 0, 0, 2, 0, 1, 0]
        rows[1:48:2,11:19] = -rows[:48:2,11:19]
        rows[48:,18] = rows[48:,10]
        np.testing.assert_array_equal(bridge_power(rows), [[3,-2,3,0],[0,0,0,-1]])
        with self.assertRaises(ValueError):
            bridge_power(rows[48:])

    def test_alloy_shell(self):
        """G1. Unit square, rigid motion, uniaxial strain and a hinge."""
        import numpy as np
        from cello_alloy import forms, yellow_gold
        metal = yellow_gold()
        x = np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
        faces = np.array([[0,1,2],[0,2,3]])
        u = np.zeros((4,3,4))
        u[:,0,0] = 1.
        u[:,:,1] = np.cross([1.,2.,3.], x)
        u[:,0,2] = x[:,0]
        u[3,2,3] = 1.
        t = np.full(2,.004)
        k,m = forms(x,faces,t,u,metal)
        np.testing.assert_allclose(k[:2],0.,atol=1e-7)
        self.assertAlmostEqual(m[0,0],.004*metal.density)
        self.assertAlmostEqual(m[2,2],m[0,0]/3)
        self.assertAlmostEqual(k[2,2]*(1-metal.poisson**2)/metal.young,.004)
        self.assertGreater(k[3,3],0.)
        thick,_ = forms(x,faces,t*2,u,metal)
        self.assertAlmostEqual(thick[3,3]/k[3,3],8.)

    def test_drawn_strings(self):
        """G1. Tuned copies in pull and bending stiffness, inside the strength of the metal."""
        import numpy as np
        import cello_prelude as p
        metal = p.yellow_gold()
        self.assertEqual(metal.density,13600.)
        self.assertAlmostEqual(p.shielded_effusivity(metal),
                               (13600*75*295 * 1010*.113*250)**.25)
        self.assertLess(metal.proof,metal.ultimate)
        wires = p.strings(metal)
        length,tension,mu,ei = wires.T[:4]
        f = np.sqrt((tension+ei*(np.pi/length)**2)/mu)/(2*length)
        np.testing.assert_allclose(f,[65.4064,97.9989,146.8324,164.8138],rtol=1e-6)
        np.testing.assert_allclose(wires[:,[1,3]],p.strings()[:,[1,3]],rtol=1e-6)
        # I = A²/4π for the round core that carries the pull.
        core = np.sqrt(4*np.pi*ei/metal.young)
        self.assertTrue(np.all(tension/core < metal.proof))
        self.assertTrue(np.all(mu > metal.density*core))
        # Turns cannot fill their layer, and add weight before they add twist.
        self.assertTrue(np.all(mu < metal.density*np.pi*np.array(p.gauges(metal))**2))
        self.assertTrue(np.all(2*length*wires[:,7] < np.sqrt(metal.shear/metal.density)))
        # What a bow can still drive: the tenth partial of a string with stiff ends.
        sharp = 1200*np.log2(np.sqrt((1+100*ei*(np.pi/length)**2/tension)/(1+ei*(np.pi/length)**2/tension)))
        self.assertLess(sharp.max(),10.)
        *_, rod = metal.tensioned_rod(length[0],.0014,65.4064,p.BOW)[:4]
        self.assertGreater(rod/ei[0],20.)
        with self.assertRaisesRegex(ValueError,"MIDI 57"):
            metal.wire(length[-1],.00068,57,p.BOW)

    def test_stiffness_from_composition(self):
        """G2. Four cast alloys measured by their makers, and the gold of the recital."""
        import numpy as np
        from cello_alloy import composed_gold, yellow_gold
        from elastic_alloy import hill_average
        # kg/m³, bulk and shear modulus in GPa
        element = dict(Au=(19300,180,27), Ag=(10490,100,30), Cu=(8960,140,48), Zn=(7140,70,43), Pd=(12023,180,44))

        def mixed(**shares):
            density, bulk, shear = np.array([element[k] for k in shares], dtype=float).T
            volumes = np.array(list(shares.values()))/density
            k, g = hill_average(volumes, bulk), hill_average(volumes, shear)
            return sum(shares.values())/volumes.sum(), 9*k*g/(3*k+g), (3*k-2*g)/(6*k+2*g)

        cast = [(dict(Au=77,Pd=1,Ag=13.54,Cu=7.95),15800,82.7), (dict(Au=60,Pd=3.75,Ag=26.7,Cu=8.8),14200,96.5),
                (dict(Au=46,Pd=6,Ag=39.5,Cu=7.49,Zn=1),13100,103.4), (dict(Au=40,Ag=47,Cu=7.5,Pd=4,Zn=1),12400,88.)]
        for shares, density, young in cast:
            rho, e, _ = mixed(**shares)
            self.assertLess(abs(rho/density-1),.021)
            self.assertTrue(.95 < young/e < 1.2)
        gold = composed_gold()
        rho, e, nu = mixed(Au=585,Ag=205,Cu=210)
        self.assertLess(abs(rho/gold.density-1),.01)
        self.assertLess(abs(e*1e9/gold.young-1),.005)
        self.assertLess(abs(nu-gold.poisson),.005)
        self.assertEqual(yellow_gold().young,80e9)
        # One constituent is itself. Voids of no stiffness are refused.
        self.assertEqual(hill_average([2.,0.],[5.,9.]),5.)
        with self.assertRaises(ValueError):
            hill_average([1.,1.],[5.,0.])

    def test_wrapped_rod(self):
        """G1. An overhead line under a serving of wire, by helix length and by one turn weighed as a ring."""
        import numpy as np
        from elastic_alloy import Alloy
        copper = Alloy(8960.,120e9,.34,1e-3,300e6,350e6,390.,385.)
        row, outside = copper.wrapped_rod(40.,900.,75e6,.8,1.,friction=0.,bending_loss=.05,twist_quality=30.)
        core = 2*np.sqrt(900./75e6/np.pi)
        wire = (outside-core)/2
        turn = np.hypot(np.pi*(core+wire),wire)*np.pi*wire**2/4
        self.assertAlmostEqual(row[2]/(copper.density*(np.pi*core**2/4+turn/wire)),1.,places=9)
        self.assertAlmostEqual(np.sqrt((row[1]+row[3]*(np.pi/40)**2)/row[2])/80,.8,places=9)
        # Twist is slower than in a plain rod, whose core would carry all the inertia.
        self.assertLess(row[7]*80,.6*np.sqrt(copper.shear/copper.density))
        for load, stress in ((900.,400e6),(9.,75e6),(0.,75e6)):
            with self.assertRaises(ValueError):
                copper.wrapped_rod(40.,load,stress,.8 if load > 10 else 40.,1.,friction=0.,bending_loss=.05,twist_quality=30.)

    def test_measured_twist(self):
        """G2. The share fitted to one steel bass string foretells the twist of a wound cello D."""
        import numpy as np
        import cello_prelude as p
        from elastic_alloy import served_twist
        def strand(bending, mass):
            # A steel core sized by its bending, everything else is winding.
            core = 7850*np.sqrt(4*np.pi*bending/200e9)
            return served_twist(bending/1.29, core, mass-core)
        self.assertAlmostEqual(strand(1.5e-3,20.2e-3)/3.1e-3,1.,delta=.01)
        # The D was not in the fit. All of its mass at the uniform radius of gyration.
        length,_,mu,ei,*_,hz,_,_ = p.strings()[2]
        inertia = .5*mu*p.gauges()[2]**2
        self.assertLess(abs(np.sqrt(strand(ei,mu)/inertia)/(2*length*hz)-1),.02)
        # Without the winding the same string would twist a fifth too slowly.
        self.assertLess(np.sqrt(ei/1.29/inertia)/(2*length*hz),.85)

    def test_wall_heat_and_shear(self):
        """G1. Linear pressure on a tilted 2 by 3 m patch, integrated exactly."""
        import numpy as np
        import cello_shell as s
        x = np.array([0.,2.,2.,0.])
        y = np.array([0.,0.,3.,3.])
        points = np.column_stack([x,.8*y,.6*y])
        p = np.stack([np.ones(4),x,y])
        mass,shear = s.wall_forms(points,np.array([[0,1,2],[3,2,0]]),p)
        np.testing.assert_allclose(shear,np.diag([0.,6.,6.]),atol=1e-13)
        np.testing.assert_allclose(mass,[[6,6,9],[6,8,9],[9,9,18]])
        w = np.array([500.])
        rate = s.wall_loss(w,np.array([[500.],[0.],[0.]]),mass,shear,1.)
        expected = .4*np.sqrt(2*.0257/(1005*s.RHO*500))*6*500/2
        self.assertAlmostEqual(rate[0],expected)

    def test_displaced_air(self):
        """G1. Shrinking the void multiplies just the air spring by V/V'."""
        import numpy as np
        import cello_shell as s
        g = np.array([23.,-70.,205.])
        k = np.diag([200.**2,300.**2,0.])+np.outer(g,g)
        values, vec = np.linalg.eigh(k)
        w = np.sqrt(values)
        q = s.uniform_compression(w,vec[-1]*.02)
        np.testing.assert_allclose(vec @ q,g)
        volume = .03
        ratio = .032/volume
        omega,*_ = s.couple_air(w,np.ones(3),np.eye(3),np.eye(3),vec[-1],
            np.empty(0),np.empty((0,3)),volume,cavity=(q,ratio,np.zeros((1,1)),np.zeros((1,1)),0.,[]))
        np.testing.assert_allclose(omega**2,np.linalg.eigvalsh(k+(ratio-1)*np.outer(g,g)))

    def test_surface_wrench(self):
        """G0. Rigid trace and its transpose preserve translation, torque and work."""
        import numpy as np
        from elastic_attachment import patch_frame, arm
        pts = np.array([[.1,.1,0.],[-.2,.1,0.],[.2,-.1,0.],[.01,.03,0.]])
        origin = np.array([.08,.05,-.1])
        fit = patch_frame(pts, np.array([.2,.3,.1,.4]), origin)
        rigid = np.vstack([arm(p-origin)[:3] for p in pts])
        np.testing.assert_allclose(fit @ rigid, np.eye(6), atol=1e-13)
        load = np.array([5.,-1.,.03,.4,2.,.1])
        f = (fit.T @ load).reshape(-1,3)
        np.testing.assert_allclose(f.sum(0),load[:3],atol=1e-13)
        np.testing.assert_allclose(np.cross(pts-origin,f).sum(0),load[3:],atol=1e-13)

    def test_supported_mode(self):
        """G1. A dashpot absorbs power only where the substrate moves."""
        import numpy as np
        import cello_shell as s
        k,d = s.half_space(.02,1000.,1000.,.5)
        w,loss,*_ = s.couple_air(np.array([100.,200.]), np.zeros(2), np.eye(2),
                np.eye(2), np.zeros(2), np.empty(0), np.empty((0,2)), .05,
                [(np.array([2.,0.]),k,d)])
        np.testing.assert_allclose(w**2,[10000+4*160,40000])
        np.testing.assert_allclose(loss,[4*2.72,0.])

    def test_unsteady_air_load(self):
        """G1. Independent dimensionless oracle in fs-couple/air_path/cylinder/tests.rs."""
        import numpy as np
        import cello_prelude as p
        z = p.cylinder_impedance(1.,np.array([.01,1.,100.]),1.,1.)
        np.testing.assert_allclose(z,[4.710527336547042+1.467473027780596j,
            14.346304543275211+12.465886293099675j,95.03108417164636+403.11396197909926j])
        gas = p.fluid_loading(p.strings()).view('<c16')
        self.assertFalse(gas[1].any())
        self.assertTrue(np.all(gas[[0,2,3],1:].real > 0))

    def test_bonded_strip(self):
        """G1. An eccentric strip follows rigid rotation and carries axial strain."""
        import os
        import numpy as np
        from elastic_attachment import Frame, arm
        if not os.getenv("BEAM_ELEMENTS"):
            self.skipTest("set BEAM_ELEMENTS to the compiled tools/beam_elements.rs")
        centres = np.array([[0.,.02,0.],[.1,.02,0.],[.3,.02,0.]])
        def surface(x):
            pts = np.array([[x-.01,0.,0.],[x+.01,0.,0.],[x,0.,.01],[x,0.,-.01]])
            # Six rigid fields plus unit axial strain on the host.
            field = np.stack([np.column_stack((arm(p)[:3], [p[0],0.,0.])) for p in pts])
            return pts, np.ones(4), field
        frame = Frame()
        volume = frame.bonded_strip(centres, np.tile([0.,1.,0.],(3,1)),
                                    map(surface, centres[:,0]), .004,.015,(1e10,1e9,460.,.01))
        self.assertAlmostEqual(volume,.3*.004*.015)
        k,m,_ = frame.matrices(os.environ["BEAM_ELEMENTS"])
        motion = np.vstack(list(frame.ties.values()))
        np.testing.assert_allclose(motion[:,:6],np.vstack([arm(p) for p in centres]),atol=1e-12)
        reduced = motion.T @ k @ motion
        np.testing.assert_allclose(reduced[:6],0.,atol=1e-8)
        self.assertAlmostEqual(reduced[6,6]/volume/1e10,1.)
        self.assertAlmostEqual((motion.T @ m @ motion)[0,0],volume*460)

    def test_native_frame(self):
        """G1. A displaced cantilever under an eccentric axial force."""
        import os
        import numpy as np
        from elastic_attachment import Frame, rectangle
        if not os.getenv("BEAM_ELEMENTS"):
            self.skipTest("set BEAM_ELEMENTS to the compiled tools/beam_elements.rs")
        frame = Frame()
        a = frame.node([0.,0.,0.])
        b = frame.node([.3,0.,0.])
        sec = rectangle(.04,.02)
        frame.member(a,b,(0,0,1),sec,(1.e10,1.e9,650.,.02),(0.,.01,0.))
        k,m,d = frame.matrices(os.environ["BEAM_ELEMENTS"])
        rigid = np.tile([1.,0.,0.,0.,0.,0.],2)
        self.assertAlmostEqual(rigid @ m @ rigid, .3*650*sec[0])
        np.testing.assert_allclose(d,.02*k,atol=1e-9)
        displacement = np.linalg.solve(k[6:,6:],[1.,0.,0.,0.,0.,0.])
        expected = .3/1.e10*(1/sec[0]+.01**2/sec[2])
        self.assertAlmostEqual(displacement[0]/expected,1.,places=8)

        frame.ties[a] = np.zeros((6,1))
        frame.ties[a][0,0] = 1.
        w,loss,shape = frame.reduce(os.environ["BEAM_ELEMENTS"],np.array([200.]),np.array([2.]),1.e6)
        self.assertTrue((loss>0).all())
        self.assertLess(w[0],200.)
        self.assertAlmostEqual(np.sum((shape[0]/w)**2)*200**2,1.,places=9)

    def test_cavity_half_wave(self):
        """G1. Rigid box with opposite pressures at the two ends."""
        import numpy as np
        import cello_shell as s
        # Integrate all pairs of degree-20 trial functions exactly.
        x,w = np.polynomial.legendre.leggauss(21)
        extent = np.array([.22, .12, .72])
        points = np.array(np.meshgrid(x,x,x)).reshape(3,-1).T*extent/2
        weights = np.prod(np.meshgrid(w,w,w),axis=0).ravel()*extent.prod()/8
        ends = np.array([[0.,0.,-.36],[0.,0.,.36]])
        for matched in (False, True):
            omega, shapes = s.standing_waves(points, weights, ends, matched=matched)
            self.assertAlmostEqual(omega[0]/(2*np.pi),s.C/(2*.72),places=5)
            np.testing.assert_allclose(shapes[0,0], -shapes[0,1], atol=1e-6)
            self.assertAlmostEqual(abs(shapes[0,0]),np.sqrt(2),places=5)

    def test_acoustic_coupling(self):
        """G1. Nonuniform waves split frequencies but relax at zero frequency."""
        import numpy as np
        import cello_shell as s
        w = np.array([1000.])
        f, loss, p, _, _ = s.couple_air(w, np.array([10.]), np.ones((1,1)),
            np.array([[.02],[-.02]]), np.zeros(1), w, np.array([[1.,-1.]]), .03)
        self.assertTrue(f[0]<w[0]<f[1])
        self.assertTrue((loss>0).all())
        np.testing.assert_allclose(np.sum((p[:,0]/f)**2),1/w[0]**2,rtol=1e-10)

    def test_matched_aperture_mass(self):
        """G1/G3. Independent angular integral, signed mutual mass and plug budget."""
        import numpy as np
        import cello_shell as s
        from radiating_surface import half_space_inertance
        xy = np.array([[0.,0.],[.12,.05]])
        k = 42.
        # Integrate sin(kr)/(kr) independently by Gauss quadrature.
        nodes,weights = np.polynomial.legendre.leggauss(16)
        mutual = weights @ np.sinc((1+nodes)*k*.13/(2*np.pi))/2
        unit = s.RHO*k/np.pi**2
        for sign in (-1,1):
            mass = half_space_inertance(xy,np.array([.5,sign*.5]),s.RHO,k)
            self.assertAlmostEqual(mass,unit*(1+sign*mutual)/2)
        self.assertAlmostEqual(half_space_inertance(xy*0,np.array([1.,-1.]),s.RHO,k),0.)
        with self.assertRaises(ValueError):
            half_space_inertance([[0.,0.],[np.nan,0.]], [1.,-1.], s.RHO, k)
        # One unit-mass spring, with 1/4 of its inertia already
        # represented in the resolved region. The spring stays fixed.
        def mode(end):
            return s.couple_air(np.array([100.]),np.array([3.]),np.eye(1),
                                np.eye(1),np.array([.5]),np.empty(0),np.empty((0,1)),
                                .02,resolved_end=end)
        w,loss,port,flux,neck = mode(1.)
        np.testing.assert_allclose([w[0]**2,port.item()**2,flux.item()**2,neck[0]**2],
                                   np.array([10000.,1.,1.,.25])/.75)
        # Hysteretic loss keeps the original loss factor at the new frequency.
        self.assertAlmostEqual(loss[0]/w[0],3./100.)
        with self.assertRaises(ValueError):
            mode(4.)

    def test_notch_polarization(self):
        """G1. A symmetric crown produces mirrored, unit bow tangents."""
        import numpy as np
        import cello_shell as s
        y = np.array([-.106, -.112, -.112, -.106])
        x = np.array([-.024, -.008, .008, .024])
        axes = s.bow_axes(np.column_stack((x, y)), .075, np.full(4, .69))
        np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1.)
        np.testing.assert_allclose(axes[::-1], axes*[1, -1])
        self.assertTrue(np.all(np.diff(axes[:, 1]) > 0))

    def test_exterior_breathing_sphere(self):
        """G1. Independent spherical wave, including near pressure and the inertial load."""
        import numpy as np
        import cello_shell as s
        from radiating_surface import Exterior
        radius, count = .12, 2048
        z = (np.arange(count)+.5)*2/count-1
        angle = np.pi*(3-np.sqrt(5))*np.arange(count)
        r = np.sqrt(1-z*z)
        unit = np.column_stack((r*np.cos(angle), r*np.sin(angle), z))
        area = 4*np.pi*radius**2
        flux = np.full((count, 1), area/count)
        xyz = radius*unit
        ext = Exterior(xyz, unit*flux, np.zeros((1, 3)), s.C)
        omega = 2*np.pi*np.array([430.])
        k = omega/s.C
        impedance = s.RHO*area*1j*omega*radius/(1+1j*k*radius)
        np.testing.assert_allclose(ext.added_mass(omega, flux, s.RHO), impedance.imag/omega)
        # Identical breathing patterns of opposite sign cancel, including
        # the exterior kinetic energy. Diagonal masses alone fail this.
        pair = ext.mass_form(omega.repeat(2),np.hstack((flux,-flux)),s.RHO)
        np.testing.assert_allclose(pair,impedance.imag/omega*np.array([[1.,-1.],[-1.,1.]]))
        self.assertAlmostEqual(pair.sum(),0.)
        power = s.radiation_loss(omega, xyz, flux, rays=12, surface=ext)
        np.testing.assert_allclose(power, impedance.real, rtol=.0005)
        offset = [0., 0., .6]-xyz
        distance = np.linalg.norm(offset, axis=1)
        time = distance*s.RATE/s.C
        gain = 1/(4*np.pi*distance)
        single = s.delays(time, gain, flux)
        h = ext.impulse(time, gain, offset/distance[:, None], 1/distance, flux, s.delays, s.RATE)
        h[:len(single)] += single
        pressure = 1j*omega*s.RHO*(np.exp(-1j*omega*np.arange(len(h))/s.RATE) @ h)
        expected = impedance/area*radius/.6*np.exp(-1j*k*(.6-radius))
        np.testing.assert_allclose(pressure, expected, rtol=.001)

    def test_diffuse_absorption_and_grazing_sign(self):
        """G1. Compare the inverse wall law to an independent angular midpoint sum."""
        import numpy as np
        from room_boundary import diffuse_wall, reflection, paths
        mu = (np.arange(20000)+.5)/20000
        for alpha in (.10, .15, .60):
            y = diffuse_wall(alpha)
            reflected = reflection(mu, y)
            self.assertLess(reflected.min(), 0.)
            self.assertLess(np.max(abs(reflected)), 1.)
            self.assertAlmostEqual((2*mu*(1-reflected**2)).mean(), alpha)
        cells = np.array([[-3, 0, 0], [3, 0, 0], [0, 0, 0]])
        result = paths(cells, np.tile([1., 0., 0.], (3, 1)), [(.5, .25)]*3)
        np.testing.assert_allclose(result, [.6/9, .6**2/3, 1.])

    def test_lined_room(self):
        """G1. The vented face is passive, sealed at DC and leaves the floor alone."""
        import numpy as np
        from room_boundary import diffuse_wall, lined_paths, paths, reflection, vented_panel
        panel = vented_panel(48000, 1024, 1.2, 343.)
        self.assertGreaterEqual(panel.real.min(), -1e-15)
        self.assertEqual(panel[0], 0)
        floor, wall = diffuse_wall(.10), diffuse_wall(.15)
        cells = np.array([[0, 0, 0], [0, 0, -1], [0, 0, 1], [-3, 1, -5]])
        delta = np.array([[0., -1., 0.], [0., 0., -1.], [0., 0., 1.], [-4., 2., -5.]])
        hard = lined_paths(cells, delta, floor, wall, panel, 0)
        gains = paths(cells, delta, [(wall, wall), (wall, wall), (floor, wall)])
        np.testing.assert_allclose(hard[:, 0], gains)
        np.testing.assert_allclose(hard[:, 1:], 0, atol=1e-15)
        impulse = lined_paths(cells, delta, floor, wall, panel, .35)
        np.testing.assert_allclose(impulse[:2], hard[:2])
        self.assertLess(np.max(abs(impulse[:, -16:])), 1e-9)
        response = np.fft.rfft(impulse)
        self.assertLessEqual(np.max(abs(response)), 1+1e-14)
        self.assertAlmostEqual(response[2, 0].real, reflection(1, .65*wall))
        self.assertLess(abs(response[2, 64]), abs(response[2, 3]))

    def test_air_and_distinct_room_faces(self):
        """G1/G3. ISO table band, passive travel and mirror/parity laws."""
        import numpy as np
        from room_boundary import air_propagation, cavity_paths, paths
        air = air_propagation(48000, 4800, .50)
        self.assertEqual(air[0], 0)
        self.assertGreaterEqual(air.real.min(), 0)
        self.assertTrue(4 < 8686*air[100].real < 6)
        self.assertGreater(air[400].real, air[100].real)
        with self.assertRaises(ValueError):
            air_propagation(48000, 1024, 50)
        cells = np.array([[0, 0, 0], [0, -3, 0], [0, 3, 0], [-2, -1, 4]])
        delta = np.array([[0., -1., 0.], [0., -35., 0.], [0., 37., 0.], [-16., -9., 24.]])
        walls = [(.02, .02), (.03, .21), (.04, .37)]
        impulse = cavity_paths(cells, delta, walls, air)
        gain = paths(cells, delta, walls)
        np.testing.assert_allclose(impulse.sum(axis=1), gain)
        self.assertGreater(gain[1], gain[2])
        # Compare a 35 m flight to 35 identical 1 m flights in cascade.
        h = np.fft.rfft(impulse)
        np.testing.assert_allclose(h[1], gain[1]*h[0]**35, atol=1e-13)
        self.assertLess(np.max(abs(impulse[:, -16:])), 1e-9)

    def test_prelude_propagation(self):
        """G1. Geometric floor echo."""
        import numpy as np
        import cello_prelude as p
        centre, gain, order = p.images(0., 1)
        self.assertEqual(len(centre), 7)
        np.testing.assert_allclose(centre[order == 0], [[0., -1., 0.]])
        floor = centre[:, 2] < 0
        np.testing.assert_allclose(centre[floor], [[0., -1., -1.76]])
        self.assertAlmostEqual(gain[order == 0].item(), 1.)
        length = math.hypot(1,1.76)
        y = p.diffuse_wall(.10)
        pressure = (1.76-y*length)/(1.76+y*length)
        self.assertAlmostEqual(gain[floor].item(),pressure*(1+1/length)/2)
        # Ray off the wall behind the mic arrives in its rear null.
        self.assertAlmostEqual(gain[centre[:,1] < -2].item(),0.)
        left, right = (p.images(t, 1)[0] for t in (-math.pi/4, math.pi/4))
        self.assertAlmostEqual(np.linalg.norm(left[floor]), np.linalg.norm(right[floor]))
        self.assertNotEqual(left[:, 0].min(), right[:, 0].min())

    def test_signed_volume_and_apertures(self):
        """G0. Winding cannot reverse motion. Both f-holes share one plug."""
        import numpy as np
        import cello_shell as s
        top = [(v, t) for name, v, t, _ in s.geometry(s.TABLE.read_bytes())
               if name.startswith("top-")]
        area = 0.
        for nodes, tri in top:
            normal = s.patches(nodes, tri)
            np.testing.assert_allclose(normal, s.patches(nodes, tri[:, ::-1]), atol=1e-16)
            area -= normal[:, 1].sum()
        self.assertAlmostEqual(area, .247497-.001471-.001405, places=5)
        throats = []
        (left, a), (right, b) = s.apertures(top, throats)
        self.assertAlmostEqual(sum(t[1] for t in throats), .001471+.001405,delta=.00005)
        # Dividing the same total flow equally between two identical
        # bores halves the shear dissipation.
        single = s.bore_loss(500.,.3,.004,[(.3,.0014,1.)])
        twin = s.bore_loss(500.,.3,.004,[(.3,.0014,.5)]*2)
        self.assertAlmostEqual(2*twin,single)
        self.assertTrue(left[:, 0].max() < 0 < right[:, 0].min())
        self.assertAlmostEqual(a.sum()+b.sum(), 1.)

    def test_slices_share_one_cavity(self):
        """G1/G3. Recover the full coupled stiffness despite arbitrary mode signs."""
        import numpy as np
        import cello_shell as s
        def coupled(freq, shape):
            k = np.diag(np.square([*freq, 0.]))+np.outer(shape, shape)
            w2, v = np.linalg.eigh(k)
            v[:, ::2] *= -1
            return np.column_stack((np.sqrt(w2), np.ones(len(v)), .3*v[-1], v[:-1].T)), None
        low = coupled([100., 200.], [18., 25., 53.])
        high = coupled([200., 300.], [-25., 11., 53.])
        merged, _ = s.join([low, high])
        u = np.column_stack((merged[:, 3:], merged[:, 2]/.3))
        g = [18., 25., 11., 53.]
        expected = np.diag([100**2, 200**2, 300**2, 0])+np.outer(g, g)
        np.testing.assert_allclose((u.T*merged[:, 0]**2) @ u, expected, atol=1e-8)
        with self.assertRaises(ValueError):
            s.join([low, coupled([250., 300.], [15., 11., 53.])])

    def test_modal_radiation(self):
        """G1/G3. Spherical wave power, phase cancellation and sign invariance."""
        import numpy as np
        import cello_shell as s
        w = np.array([2*np.pi*230])
        point = np.zeros((1, 3))
        area = np.array([[.1]])
        expected = s.RHO*(w*.1)**2/(4*np.pi*s.C)
        np.testing.assert_allclose(s.radiation_loss(w, point, area), expected)
        xyz = np.array([[-.04, 0., 0.], [.04, 0., 0.]])
        flux = np.array([[.1], [-.1]])
        body = np.array([[w[0], 45., 1., .5, -.5, -1.]])
        forces = np.zeros((1200, 4))
        forces[0] = [1., 0., 0., -1.]
        def pressure(angle, sign):
            model = (body*[1, 1, sign, sign, sign, sign], xyz, sign*flux, None)
            return s.microphone(model, forces, angle)
        np.testing.assert_allclose(pressure(0, 1), 0., atol=1e-16)
        right = pressure(np.pi/4, 1)
        self.assertGreater(abs(right).max(), 0.)
        np.testing.assert_allclose(right, -pressure(-np.pi/4, 1))
        np.testing.assert_allclose(right, pressure(np.pi/4, -1))

    def test_common_nut(self):
        """G1. One nut and four distinct distances to the loaded bridge nodes."""
        import numpy as np
        import cello_prelude as p
        slots, bridge = p.shell.setup()
        self.assertAlmostEqual(np.ptp(slots[:,0]), .022)
        self.assertEqual(np.ptp(slots[:,2]), 0.)
        lengths = p.strings()[:,0]
        np.testing.assert_allclose(np.linalg.norm(slots-bridge,axis=1),lengths)
        self.assertAlmostEqual(lengths[2],.690)
        self.assertLess(np.ptp(lengths),.001)

    def test_ribbon_sections(self):
        """G1. Independent fibres in parallel. Only the exposed layer stretches."""
        import numpy as np
        import cello_prelude as p
        card = p.hair_card()
        mass, tension, ei, qt, count, qa = p.ribbon_modes()
        length = p.hair()[2]
        number = card["cello_bow_hair_count_estimate"]
        radius = np.sqrt(mass/(card["density"]*length*number*np.pi))
        self.assertLess(p.ribbon()[1], mass)
        self.assertGreaterEqual(2*radius, card["hair_diameter_printed_range_low"])
        self.assertLessEqual(2*radius, card["hair_diameter_printed_range_high"])
        self.assertAlmostEqual(ei, number*card["young_modulus_dynamic"]*np.pi*radius**4/4)
        self.assertGreater(min(qt, qa), 0.)
        k = count*np.pi/length
        highest = k*np.sqrt((tension + ei*k*k)*length/mass)/(2*np.pi)
        self.assertGreaterEqual(highest, 5000.)
        self.assertLess(highest, p.RATE/2)

    def test_bow_and_finger_motion(self):
        """G3. The opening attack seats the bow and keeps its travel on the hair."""
        import numpy as np
        import cello_prelude as p
        notes, strokes, duration = p.score()
        wires = p.strings()
        control, x = p.gestures(notes, strokes, duration, wires)
        self.assertTrue(np.all((0 < x) & (x < p.hair()[2])))
        self.assertTrue(np.allclose(2000*np.diff(x), control[:-1,0,2]+control[1:,0,2]))
        a,b,i,_,_ = notes[0]
        self.assertEqual(control[a+6,i,2], 0.)
        self.assertGreater(control[a+6,i,3], 0.)
        self.assertGreater(control[a+18,i,3], control[a+6,i,3])
        # Legato regression. The separate bow on the high E-flat must
        # arrive on the beat. A long exercise ramp left the low string
        # at 9% of peak speed and the high one at 34% at these offsets.
        # Measure the hair itself, independently of the string being crossed.
        speed = abs(np.diff(x))*1000
        self.assertGreater(speed[b-80], .65*speed[a:b].max())
        self.assertGreater(speed[b+95], .75*speed[b:notes[1][1]].max())
        for start,stop in zip(strokes[1:10:4],strokes[2:11:4],strict=True):
            self.assertGreater(speed[start+95:stop-80].min(),.6*speed[start:stop].max())
        # G3. Separate bow for the leap, same stroke through the next
        # finger change and the adjoining A-to-D crossing.
        self.assertEqual(strokes[:4], [notes[j][0] for j in (0,1,4,6)])
        self.assertIn((notes[3][0],3,2), p.transfers(notes, strokes))
        self.assertTrue(np.all(control[b+1:notes[3][1]-80,:,3].sum(axis=1)>0.))
        self.assertGreater(np.ptp(control[a:b-30,i,0]), 0.)
        # The left hand can hold the bass through the leap. A later
        # B-flat on G needs the same finger, so it has to let go.
        self.assertAlmostEqual(control[b+200,i,0], 2**(-3/12))
        self.assertGreater(control[b+200,i,1], .99)
        self.assertLess(control[b+200,i,1], 1.)
        self.assertEqual(control[notes[7][0],i,0], 1.)
        # The first two treble notes switch fingers on the A string.
        # Do not drag the previous stop through the intervening pitches.
        a,_,i,_,_ = notes[2]
        self.assertEqual(len(np.unique(control[a-20:a+1,i,0])), 2)
        # The next finger stops the same moving string. The stroke does
        # not release and re-seat the bow three ms after that change.
        for (_, end, i, *_), (start, _, k, *_) in zip(notes, notes[1:]):
            if end == start and i == k and start not in strokes:
                # The last millisecond must continue the ramp even
                # when the player is steadily easing off the string.
                drive = control[start-1:start+4, i, 3]
                self.assertGreater(drive.min(), 0.)
                np.testing.assert_allclose(np.diff(drive), np.diff(drive)[0], atol=1e-12)
        self.assertGreater(notes[-1][1]-notes[-1][0], 2000)
        self.assertGreater(duration-notes[-1][1], 1500)
        # Check the full interpolated interval, including the final roll.
        # A pair of strings has to fit on one straight segment of hair.
        pressed = control[:,:,3] > 0
        active = pressed[:-1] | pressed[1:]
        self.assertTrue(np.all(active.sum(axis=1) <= 2))
        self.assertFalse(np.any(active[:, :2] & active[:, 2:]))
        self.assertFalse(np.any(active[:, 0] & active[:, 3]))
        offsets = p.bow_stations(wires)
        nuts, bridge = p.shell.setup()
        points = bridge + (nuts-bridge)*(wires[:, 6]/wires[:, 0])[:, None]
        spacing = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
        np.testing.assert_allclose(-np.diff(offsets), spacing)
        # The relative travel divided by spacing recovers the change
        # of bow angle, including the half-turns at the outer strings.
        angles = np.unwrap(np.arctan2(*np.diff(points[:, :2], axis=0).T[::-1]))
        left, right = np.diff(angles)
        np.testing.assert_allclose(2*p.bow_roll(wires)/spacing, [left, (left+right)/2, right])
        stations = x[:, None] + offsets
        self.assertGreater(stations.min(), 0.)
        self.assertLess(stations.max(), p.hair()[2])
        for t,old,new in p.transfers(notes, strokes):
            load = control[t-6, :, 3]
            self.assertGreater(load[old], 0.)
            self.assertAlmostEqual(load[old],load[new])
            self.assertGreater(control[t-24:t+13,:,3].sum(axis=1).min(),0.)
        for a,b,i,_,_ in notes:
            self.assertGreater(control[a:b,i,3].max(), 0.)
        self.assertTrue(np.all(control[-1,:,3] == 0))

    def test_rocking_directivity(self):
        """G1/G3. Opposite patches cancel on axis and reverse across the centre."""
        import numpy as np
        import cello_receiver as receiver
        spread = receiver.spacing()
        self.assertAlmostEqual(spread, .070290816)
        def observe(angle, n):
            return receiver.rocking(spread, angle, n)

        self.assertLess(abs(observe(0, 32)).max(), 1e-15)
        right = observe(math.pi/4, 32)
        self.assertGreater(abs(right).max(), 0)
        np.testing.assert_allclose(right, -observe(-math.pi/4, 32), atol=1e-15)
        # The first time moment is zero since R cancels 1/R and the two
        # patches have identical areas. Linear interpolation preserves it.
        self.assertLess(abs(right @ np.arange(len(right))), 1e-13)
        fine = observe(math.pi/4, 64)
        self.assertLess(np.linalg.norm(right-fine)/np.linalg.norm(fine), .01)

    def test_measured_lengths_and_fixed_ribbon(self):
        """G0. The entire hair ribbon must lie in front of the bridge."""
        lines = cello.stroke().splitlines()
        self.assertEqual(lines[1], "audio 48000 77600 4 128")
        wires = [s.split() for s in lines if s.startswith("string ")]
        self.assertEqual(len(wires), 4)
        for row, stop in zip(wires, [.69, .70, .69, .69]):
            length, ratio = float(row[2]), float(row[8])
            self.assertAlmostEqual(length * ratio, stop)
            self.assertAlmostEqual(length * (1-ratio), .116)
        motion = [r.split() for r in lines if r.startswith(("initial\t", "event\t"))]
        self.assertEqual(len(motion), 270)
        self.assertEqual(len({r[-1] for r in motion}), 1)
        centre = float(motion[0][-1]) * float(wires[0][2])
        self.assertTrue(.005 < centre < .69 - .005)
        self.assertEqual(float(motion[-1][-2]), 0)
        self.assertGreater(max(float(r[-3]) for r in motion), .3)

    def test_distinct_physical_bridge_nodes(self):
        """G3. A misplaced bridge or repeated contact must fail this check."""
        points = []
        active = False
        for line in cello.TABLE.read_text().splitlines():
            if line.startswith("component\t"):
                active = line.split()[1] == "bridge"
            if active and line.startswith("node\t"):
                points.append(tuple(map(float, line.split()[1:3])))
        contacts = [tuple(map(float, r.split()[1:])) for r in cello.OPTIONS.read_text().splitlines()
                    if r.startswith("bridge ")]
        nodes = [min(points, key=lambda p: math.dist(x, p)) for x in contacts]
        self.assertEqual(len(set(nodes)), 4)
        self.assertLess(max(math.dist(x, p) for x, p in zip(contacts, nodes)), .0021)
        self.assertEqual(sorted(range(4), key=lambda i: nodes[i][0]), [2, 1, 0, 3])

    def test_signed_reactions_and_clock(self):
        """G0. Preserve one PCM sample, ribbon signs and mixed contact."""
        bow = ["sample port regime slip_velocity_m_s traction_n normal_force_n".split(),
               "1 0 Sticking 0 1 2".split(), "1 1 Sliding -1 -0.25 1".split(),
               "1 2 Released 0 0 0".split()]
        links = ["sample connection_0_n connection_1_n connection_2_n connection_3_n".split(),
                 "1 -2 3 4 -5".split()]
        def join(rows, reactions):
            return cello.join_frames(struct.pack("<h", -42), iter(rows), iter(reactions))
        self.assertEqual(cello.FRAME.unpack(join(bow, links)), (-42, 1, 2, .75, 3, 0, -2, 3, 4, -5))
        for rows, forces in [(bow[:-1], links), (bow, links[:-1]), (bow + bow[1:], links),
                             (bow[:2] + bow[2:][::-1], links), (bow, links + links[1:])]:
            with self.assertRaises(ValueError):
                join(rows, forces)


if __name__ == "__main__":
    unittest.main()
