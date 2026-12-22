"""Build the actual Cargo script. Keep test probes in a fresh directory."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from flute_allemande import (RATE, PORTS, ROOT, AIRWAY, BODY, intake_pressure, device, metal_card, pads, player,
                             perform, performance, register_study, score, sheet_text, syllables)
from flute_room import kernel
from wind_phrase import slot_flow, velocity_head


def pitch(signal):
    if np.std(signal) < 1e-8:
        raise ValueError("silent port")
    spectrum = abs(np.fft.rfft(signal*np.hanning(len(signal)), RATE))
    return np.argmax(spectrum[100:])+100


def continuity(flow, onset):
    """Quietest to strongest 10 ms of oscillatory flow around a key change."""
    rms = flow[(onset-40)*48:(onset+40)*48].reshape(8,-1).std(axis=1)
    return rms.min()/rms.max()


class Performance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = subprocess.run(["cargo", "-Zscript", "build", "--release", "--jobs", "2",
                                "--manifest-path", "tools/jet_pipe.rs", "--message-format=json"],
                               cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True, timeout=100)
        artifacts = [json.loads(line) for line in build.stdout.splitlines()]
        cls.binary, = [r["executable"] for r in artifacts
                       if r.get("executable") and r["target"]["name"] == "jet_pipe"]
        cls.lab = Path(tempfile.mkdtemp(prefix="jet-"))
        print("Retaining test traces in", cls.lab)
        cls.notes = [[100, 500, 69, 1], [500, 900, 76, 1]]
        cls.warm = cls.run_pipe("warm", player(cls.notes))

    @classmethod
    def run_pipe(cls, name, gestures, cold=False, windows=(), metal=None, law="lip"):
        out = cls.lab/name
        out.mkdir()
        geo, spec = device(128, 4, cold)
        (out/"device.txt").write_text(spec)
        if metal:
            (out/"sheet.txt").write_text(sheet_text(metal_card(metal, geo)))
        gestures.tofile(out/"controls.f32")
        if windows:
            (out/"windows.txt").write_text(" ".join(map(str,windows)))
        subprocess.run([cls.binary, out, law], check=True, timeout=25)
        return np.fromfile(out/"ports.f32", "<f4").reshape(-1, PORTS+6)

    def test_g2_fingering_and_pitch(self):
        # Frequency in the radiated field, never an input to the executable.
        self.assertLess(abs(pitch(self.warm[12000:22000,0])-440), 12)
        self.assertLess(abs(pitch(self.warm[32000:40000,0])-659.26), 15)
        self.assertLess(np.max(abs(self.warm[-2400:,0])), 1e-5)

    def test_g3_cooling(self):
        cold = self.run_pipe("dry", player(self.notes), True)
        ratio = pitch(cold[12000:22000,0])/pitch(self.warm[12000:22000,0])
        self.assertTrue(.945 < ratio < .979, ratio)

    def test_g3_g5_sheet_coupling(self):
        u = player(self.notes)
        silver = self.run_pipe("ag", u, metal="silver")
        gold = self.run_pipe("au", u, metal="gold")
        repeat = self.run_pipe("replay", u, metal="gold")
        np.testing.assert_array_equal(gold, repeat)
        # Same boundary gestures. Changes reach bore pressure and jet
        # displacement before either instrument ever sees a microphone.
        def probe(label, name, width):
            return np.fromfile(self.lab/label/name, "<f4").reshape(-1,width)
        a,b = (probe(key,"field.f32",150) for key in ("ag","au"))
        np.testing.assert_array_equal(a[:,:21],b[:,:21])
        self.assertGreater(np.std(a[:,21:]-b[:,21:]),0)
        self.assertGreater(np.std(silver[:,2]-gold[:,2]),0)
        self.assertGreater(np.std(self.warm[:,1]-silver[:,1]),0)
        x,y,z = (probe(key,"motion.f32",145) for key in ("ag","au","replay"))
        np.testing.assert_array_equal(y,z)
        for group in (slice(129),slice(129,None)):
            self.assertGreater(np.std(x[:,group]-y[:,group]),0)
        for ports in (silver,gold):
            self.assertLess(abs(pitch(ports[12000:22000,1])-440),12)
        u[:,0] = 0
        self.assertFalse(np.any(self.run_pipe("still",u,metal="gold")))
        self.assertFalse(np.any(probe("still","motion.f32",145)))

    def test_g5_replay_and_history(self):
        replay = self.run_pipe("repeat",player(self.notes),windows=(191,527))
        np.testing.assert_array_equal(self.warm,replay)
        scope = np.fromfile(self.lab/"repeat/scope.f32","<f4").reshape(2,1152,51)
        flight = np.fromfile(self.lab/"repeat/flight.f32","<f4").reshape(2,1152,3,13)
        # Three distinct intermediate solves, then the jet recorded in scope.
        self.assertGreater(np.std(np.diff(flight[:,:,:,-1],axis=2)),1e-9)
        for i,ms in enumerate((191,527)):
            np.testing.assert_array_equal(scope[i,:,45], replay[ms*48:ms*48+1152,2])
            self.assertGreater(np.ptp(scope[i,:,33:46]),1e-5)
            self.assertTrue(np.all(scope[i,:,50]>=0))
        # Both approaches must use the same tongue gesture on the leap.
        other = [[100,500,70,1], self.notes[1]]
        # The 48 ms command transition and its 12 ms smoothing have
        # ended. The loaded lip can still remember a different pressure.
        same = 500+24+12
        np.testing.assert_array_equal(player(self.notes, positions_only=True)[same:],
                                      player(other, positions_only=True)[same:])
        first, second = player(self.notes), player(other)
        self.assertNotEqual(first[same,2], second[same,2])
        # Give the bore exactly the same boundary from here, including
        # the lip displacement. The remaining difference must be in
        # the column, not the person blowing into it.
        second[same:] = first[same:]
        alt = self.run_pipe("alt", second)
        window = slice(same*48,(same+18)*48)
        self.assertGreater(np.std(self.warm[window,1]-alt[window,1]), 1e-7)

    def test_g0_no_future_jet_velocity(self):
        # At this short reach even the slowest path to station 1
        # takes less than one tick. Both stations must see the most
        # recent completed velocity, including after the ring wraps.
        u = register_study()[:101]
        u[:,0] = 1500
        u[:,1] = .0007
        self.run_pipe("short",u,windows=(50,))
        probes = np.fromfile(self.lab/"short/scope.f32","<f4").reshape(1152,51)
        self.assertGreater(np.ptp(probes[:,33]),1e-9)
        growth = np.exp(.3*u[0,1]/(12*u[0,2]))
        np.testing.assert_allclose(probes[:,34],growth*probes[:,33],rtol=1e-6,atol=1e-14)

    def test_g0_reject_port_outside_elastic_tube(self):
        out = self.lab/"outside"
        out.mkdir()
        geo, spec = device(128, 4, False)
        values = spec.split()
        values[11+geo["cells"]+4*(PORTS-1)] = str(geo["length"]+.01)
        (out/"device.txt").write_text(" ".join(values))
        (out/"sheet.txt").write_text(sheet_text(metal_card("gold",geo)))
        register_study()[:10].tofile(out/"controls.f32")
        run = subprocess.run([self.binary,out,"lip"],capture_output=True,text=True,timeout=5)
        self.assertNotEqual(run.returncode,0)
        self.assertIn("invalid elastic duct",run.stderr)

    def test_g1_moving_jet_flight(self):
        # Recover incident velocity from the observed slot angle. Transport
        # it independently on the full sample history across a pressure drop.
        u = register_study()[:101]
        u[:,0] = 800
        u[61:,0] = 200
        u[61:,1] *= 1.1
        self.run_pipe("moving",u,law="transport",windows=(50,))
        scope = np.fromfile(self.lab/"moving/scope.f32","<f4").reshape(-1,51)
        ticks = np.fromfile(self.lab/"moving/flight.f32","<f4").reshape(-1,3,13)
        jet = np.concatenate((ticks,scope[:,None,33:46]),axis=1).reshape(-1,13).astype(float)
        ms = 50+np.arange(len(jet))//4/48
        p,w,h = (np.interp(ms,np.arange(len(u)),v) for v in u[:,:3].T)
        speed = np.sqrt(2*p/device(128,4,False)[0]["gas"][0])
        path = np.r_[0,np.cumsum(speed/w/(4*RATE))[:-1]]
        # Station zero sees the last completed tick.
        sine = jet[1:,0]/h[1:]
        velocity = speed[1:]*sine/np.sqrt(1-sine*sine)
        rays = .3+.2*(np.arange(12)+.5)/12
        v = np.mean([np.interp(path-1/g,path[:-1],velocity) for g in rays],axis=0)
        expected = h*np.exp(.3*w/h)*v/np.hypot(speed,v)
        arrived = path > 1/rays.min()
        self.assertGreater(np.ptp(expected[arrived]),1e-5)
        np.testing.assert_allclose(jet[arrived,12],expected[arrived],atol=2e-9,rtol=1e-5)

    def test_g3_memory_at_fixed_supply(self):
        u = register_study()
        np.testing.assert_array_equal(u[1900:3401],u[9500:11001])
        self.assertTrue(np.all(u[1900:3401,0]==700))
        for data in (u[1900:3401],u[9500:11001]):
            self.assertTrue(np.all(data==data[0]))
        take = self.run_pipe("ladder",u,metal="silver",law="transport")
        for channel in [0,1]:
            low,high = [pitch(take[t*48:(t+500)*48,channel]) for t in (2380,9900)]
            self.assertLess(abs(low-440),10)
            self.assertLess(abs(high/low-2),.03)
            after = pitch(take[12800*48:13300*48,channel])
            self.assertLess(abs(after-low),10)

    def test_g0_no_supply_and_closed_ports(self):
        u = player(self.notes)
        u[:,0] = 0
        silent = self.run_pipe("rest", u)
        self.assertFalse(np.any(silent))
        with self.assertRaises(ValueError):
            pitch(silent[:,0])
        self.assertFalse(np.any(self.warm[:,6:9]))

    def test_g1_direct_arrival(self):
        # No image arrives before the direct source 1.524 m away.
        arrival = np.flatnonzero(kernel("recital", 0.0))[0]
        self.assertEqual(arrival, int(RATE*1.524/343.233814))
        # The headjoint is equidistant from the two central capsules.
        # The far end of the pipe must arrive first on the foot side.
        for room, free, radius, pair in (("salon","direct",1.,(-5,5)),
                                         ("gallery","free",1.524,(28,34))):
            for x in (0.,.6425):
                for angle in pair:
                    theta = np.deg2rad(angle)
                    r = np.hypot(x-radius*np.sin(theta),radius*np.cos(theta))
                    hall = kernel(room,x,angle)
                    direct = kernel(free,x,angle)
                    self.assertEqual(np.flatnonzero(hall)[0],int(RATE*r/343.233814))
                    self.assertEqual(np.flatnonzero(direct)[0],int(RATE*r/343.233814))
                    self.assertLess(len(direct),len(hall))

    def test_g0_score(self):
        events = score()
        self.assertEqual(len(events), 1022)
        self.assertEqual([sum(n[3]==b for n in events) for b in (1,19,20)], [30,8,15])
        self.assertEqual(events[-1][2:], [93,47])
        self.assertTrue(all(a[1]<=b[0] for a,b in zip(events,events[1:])))
        self.assertEqual(pads(88)[6:9], [1,0,0])
        self.assertEqual(pads(69), pads(81))

    def test_g1_slot_nozzle(self):
        # A 50 mm wide air curtain at 10 m/s. Integrate its outlet
        # profile directly, independently of the supply reduction.
        z = np.linspace(-.02, .02, 2001)
        profile = 10./np.cosh(z/.0008)**2
        self.assertAlmostEqual(velocity_head(10., 1.2), 60.)
        self.assertAlmostEqual(slot_flow(60., .002, .05, 1.2),
                               .05*profile.sum()*(z[1]-z[0]), places=13)

    def test_g0_chromatic_survey_has_no_score_slurs(self):
        scale = [[100+i*400,500+i*400,k,0] for i,k in enumerate(range(62,87))]
        self.assertEqual(''.join(s for _,_,s in syllables(scale)), 't'*25)
        controls = player(scale)
        for a,_,k,_ in scale:
            np.testing.assert_array_equal(controls[a+160,5:], pads(k))

    def test_g2_keywork(self):
        # Same 30–70% optical statistic as Almeida Table I. These are
        # calibration targets for each drive, not independent validation.
        def movement(old, new):
            u = np.array([[0,.006,.001,.005,0,*pads(m)] for m in [old]+[new]*60])
            v = perform(u)[:,5:]
            np.testing.assert_array_equal(v[0], pads(old))
            np.testing.assert_array_equal(v[-1], pads(new))
            self.assertTrue(np.all((v>=0)&(v<=1)))
            return np.abs(v-v[0]).T
        def duration(x):
            a,b = np.interp([.3,.7],x,np.arange(len(x)))
            return 2.5*(b-a)
        for old,new,cup,press,lift in [
            (73,72,2,11.3,15.9),(72,71,3,8.7,9.2),(70,69,5,15.2,16.9),
            (69,67,6,17.,22.2),(67,68,7,12.1,12.9),(67,65,9,11.2,15.6),
            (65,64,10,8.9,15.3),(67,66,11,8.3,16.7),(62,63,12,12.1,12.9)]:
            self.assertAlmostEqual(duration(movement(old,new)[cup]),press,delta=.05)
            self.assertAlmostEqual(duration(movement(new,old)[cup]),lift,delta=.05)
        for pair in [movement(66,67),movement(67,66)]:
            np.testing.assert_equal(pair[8],pair[11])
        swap = movement(65,66)
        self.assertLess(np.argmax(swap[11]>.5), np.argmax(swap[9]>.5))

    def test_g2_g3_slurred_turn_and_tongued_repeats(self):
        notes = score()
        u, motion, _ = performance(notes)
        np.testing.assert_array_equal(u[:,0], motion[:,1].astype("<f4"))
        np.testing.assert_array_equal(u[:,2], motion[:,2].astype("<f4"))
        marks = [s for _,_,s in syllables(notes)]
        for i,(a,_,key,_) in enumerate(notes):
            if marks[i]=='-':
                self.assertEqual(notes[i-1][1], a)
                self.assertNotEqual(notes[i-1][2], key)
                self.assertTrue(np.all(u[a-36:a+20,0]>0), (i,a))
                self.assertFalse(motion[a-36:a+20,4].any(), (i,a))
                # An open tongue must not conceal a step in the breath
                # command. Check the pressure either side of the join.
                p = u[a-10:a+11,0]
                self.assertLess(np.max(np.abs(np.diff(p))/p[:-1]), .1, (i,a))
        # Both turns carry A–G sharp–A. Brush C the first time and
        # make a clean separation there on the return.
        turns = [i for i,(j,_,_) in enumerate(syllables(notes)) if notes[i][3]==1 and j==1]
        self.assertEqual([marks[i+1:i+4] for i in turns], [list('--d'),list('--t')])
        for i in (294,589):
            a = notes[i][0]
            self.assertEqual(notes[i-1][2], notes[i][2])
            self.assertEqual(u[a-40:a+5,0].min(), 0)
            # Same fingering and continued breath. Only contact can
            # silence the jet between the two Es.
            stopped = motion[a-40:a+5]
            self.assertTrue(np.any((stopped[:,0]>0) & (stopped[:,4]>0) & (stopped[:,1]==0)))

        # The brush into the opening C constricts without occlusion.
        # The blade actually touches the ridge on the bass pivot.
        a, bass = notes[4][0], notes[7][0]
        brush = motion[a-28:a+8]
        self.assertFalse(brush[:,4].any())
        self.assertTrue(0 < brush[:,1].min() < .5 * brush[:,0].min())
        second = notes[turns[1]+3][0]
        self.assertTrue(motion[second-45:second+8,4].any())
        self.assertGreater(motion[bass-65:bass+10,4].max(), 0.)

        # A held supply alone does not guarantee an audible slur. At
        # A–G sharp–A, listen to the solved flow in consecutive 10 ms
        # windows across both key exchanges, the five-cup descent
        # to E and the separate bass attack.
        flow = self.run_pipe("turn", u[:notes[8][0]+1], metal="silver", law="shear")[:,1]
        for i in (1,2,3):
            a,b,key,_ = notes[i]
            hz = pitch(flow[(a+45)*48:(b-25)*48])
            self.assertLess(abs(1200*np.log2(hz/440)-100*(key-69)), 50)
        self.assertGreater(min(continuity(flow,notes[i][0]) for i in (2,3)), .25)
        self.assertGreater(continuity(flow,notes[6][0]), .15)
        self.assertLess(continuity(flow,notes[7][0]), .15)

    def test_g3_clock_and_ornaments(self):
        notes=score()
        u=player(notes)
        # The same pitch sequence returns, with different stresses.
        entrances=[a for a,b,key,k in notes if k==1]
        self.assertFalse(np.array_equal(np.diff(entrances[:15]),np.diff(entrances[15:])))
        # The quick G4–D5 jumps need the vent clear earlier than the
        # longer ones, regardless of the duration of the final fermata.
        jumps = [(a,b) for (_,end,old,_),(a,b,key,_) in zip(notes,notes[1:])
                 if end==a and (old,key)==(67,74)]
        self.assertEqual(len(jumps),5)
        for a,b in jumps:
            seated = np.array_equal(u[a-12,5:],pads(74))
            self.assertEqual(seated, b-a<200, f'D5 at {a} ms')
        for a,b,key,bar in notes:
            if key==78 and bar in (19,20) and b-a>500:
                moving=u[a+10:b-24,13]
                self.assertGreater(moving[0], .5)
                edges = np.diff((moving>.5).astype(int), prepend=0)
                opened, = np.nonzero(edges==1)
                closed, = np.nonzero(edges==-1)
                self.assertEqual(len(opened), 5 if bar==19 else 3)
                self.assertEqual(len(closed), len(opened))
                # The upper neighbour is sustained before the shorter taps.
                self.assertGreater(closed[0]-opened[0], 150)
                self.assertTrue(np.all(np.diff(closed-opened)<0))
                self.assertTrue(np.all(np.diff(np.diff(opened))<0))
                self.assertGreater(len(moving)-closed[-1], 70 if bar==19 else 205)
                np.testing.assert_equal(moving,u[a+10:b-24,16])

    def test_g3_double_breath(self):
        notes = score()
        u, motion, _ = performance(notes)
        suction = intake_pressure(motion)
        gaps = [(end, start) for (_,end,_,_), (start,_,_,bar) in zip(notes,notes[1:])
                if bar == 39 and start > end]
        self.assertEqual([b-a for a,b in gaps], [240, 90])
        # In Pahud's reading these notes resolve the preceding figure.
        # Moving the breath before them still passes a pitch-only check.
        endings = [(bar, key) for (_,end,key,bar), (start,*_) in zip(notes,notes[1:])
                   if start>end and bar in (9,13,15,34,41,42)]
        self.assertEqual(endings, [(9,76), (13,75), (15,75), (9,76), (13,72),
                                   (15,75), (34,80), (41,72), (42,80)])
        for a,b in gaps:
            self.assertGreater(suction[a:b].max(), 0)
            self.assertGreater(motion[a:b,5].max(), 0)
            self.assertFalse(u[a:b,0].any())
        self.assertFalse(suction[u[:,0] > 0].any())
        # The open mouth follows a profile, not the old straight line.
        self.assertEqual(len(AIRWAY), 47)
        self.assertGreater(max(AIRWAY[2:]), 3*min(AIRWAY[2:]))
        # The acoustic termination is the two fully open mouth corners.
        self.assertAlmostEqual(AIRWAY[-1], motion[:,13].max(), delta=2e-6)
        # Two phases of a single, longer intake before the written repeat.
        a,b = next((p[1],q[0]) for p,q in zip(notes,notes[1:]) if q[0]-p[1]>1000)
        flow = motion[a:b,6]
        active = flow[flow>0]
        self.assertGreater(len(active), 900)
        self.assertEqual(len(active), np.ptp(np.flatnonzero(flow))+1)
        first, middle, last = np.array_split(active, 3)
        peak = min(first.max(), last.max())
        self.assertLess(middle.min(), .96*peak)
        self.assertGreater(middle.min(), .8*peak)
        # Independently integrate the prescribed outflow and the mean
        # flow recovered from the head at the acoustic restriction.
        card = json.loads(BODY.read_text())
        incoming = AIRWAY[1]*np.sqrt(2*suction/1.20410543)
        outgoing = slot_flow(u[:,0], u[:,2], u[:,3], 1.18)
        volume = card["initial_m3"]+.001*np.cumsum(incoming-outgoing, dtype=float)
        # Four mouth steps per knot. Check both the actual volume
        # transfers and a reconstruction from the 1 kHz controls.
        exact = card["initial_m3"]+.001*np.cumsum(motion[:,6]-motion[:,7])
        np.testing.assert_allclose(motion[:,8], exact, rtol=0, atol=1e-12)
        np.testing.assert_allclose(volume, exact, rtol=0, atol=1e-5)
        self.assertGreater(volume.min(), 0.)
        self.assertLess(volume.max(), card["vital_capacity_m3"])
        self.assertGreater(outgoing.sum()*.001, card["vital_capacity_m3"])

    def test_g2_sounding_rhythm(self):
        # A correct pitch in the middle can hide a missing lift or a
        # pickup played during the inhalation. Check both repetitions.
        notes = score()
        u, motion, _ = performance(notes)
        air = intake_pressure(motion)
        for i, key, gap in [(199,75,110), (255,75,170), (283,71,120),
                            (550,75,180), (578,71,140)]:
            start, stop, midi, _ = notes[i]
            following = notes[i+1][0]
            self.assertEqual((midi, following-stop), (key, gap))
            self.assertFalse(u[stop:following,0].any())
            self.assertGreater(air[stop:following].max(), 0)
        # The return in bar 13 has its catch after C, not after D sharp.
        self.assertEqual(notes[494][1], notes[495][0])
        for i, pickup in [(678,142690), (726,152880)]:
            self.assertEqual(notes[i][0], pickup)
            self.assertFalse(u[pickup-110:pickup,0].any())

        # The solved mouth flow must die away during both bar 17
        # catches and return on B. Test the sounding notes either side.
        for i in (255,550):
            _, release, _, _ = notes[i]
            attack, end, _, _ = notes[i+1]
            origin = max(b for (_,b,_,_), (a,*_) in zip(notes,notes[1:])
                         if b<a<release)
            data = self.run_pipe(f"catch-{i}", u[origin:end+1],
                                 metal="silver", law="shear")
            flow = data[:,1]
            def rms(a, b):
                return flow[(a-origin)*48:(b-origin)*48].std()

            body = rms(release-120, release-40)
            self.assertGreater(body, 1e-7)
            self.assertLess(rms(attack-80, attack-10), body/10)
            self.assertGreater(rms(attack+90, attack+190), body/10)

    def test_g2_cadence_breath(self):
        # The held E and high A should sing into their middle, then
        # release. Measure the oscillating mouth flow, not the pressure
        # command. Start before the trill and before the ascent to A.
        notes = score()
        u = player(notes)
        for i, key in [(294,76), (1021,93)]:
            start, end, midi, _ = notes[i]
            self.assertEqual(midi, key)
            origin = max(b for (_,b,_,_), (a,*_) in zip(notes,notes[1:]) if b<a<start)
            flow = self.run_pipe(f"cadence-{i}", u[origin:end+1],
                                 metal="silver", law="shear")[:,1]
            if i==294:
                # First E: do not spend half the note starting the jet
                # again after the last turn of the right ring finger.
                at = notes[i-1][0]-origin
                early = flow[(at+25)*48:(at+85)*48]
                self.assertLess(abs(pitch(early)-659), 15)
                self.assertGreater(early.std(), flow[(at+130)*48:(at+190)*48].std()/3)
            sections = np.array_split(flow[(start-origin)*48:], 6)
            first, _, body, _, _, release = map(np.std, sections)
            self.assertGreater(body, first)
            self.assertGreater(first, release)

    def test_g2_allemande_register_crossings(self):
        # Start at a breath. Starting from rest in the middle of F4
        # can leave the wrong mode ringing through the drop to D4.
        # Check the continuous performance separately before release.
        notes = score()
        u = player(notes)
        breaths = [0] + [end for (_,end,_,_), (start,_,_,_) in zip(notes,notes[1:])
                         if start > end]
        # Index into the performed score so a change of tempo or an
        # anticipated fingering keeps testing the same musical leap.
        warm = [(43,64), (52,74), (96,65), (149,82), (175,62), (319,76), (322,64),
                (328,76), (405,74), (521,76), (523,76), (553,74), (980,79), (981,62),
                (817,68), (995,71), (1001,76), (220,74), (734,74),
                (303,76), (559,79), (693,62), (709,62), (742,74), (804,78), (834,79),
                (114,76), (272,76), (431,79), (567,76), (722,76),
                (244,77), (507,76), (515,74), (539,77), (152,79)]
        cold_crossings = [(212,76,True), (226,76,True), (312,76,True), (331,77,True), (758,77,True),
                          (521,76,True), (647,75,True), (698,78,True), (722,76,True), (944,75,True),
                          (982,77,True), (152,79,True)]
        for i, midi, cold in [(i,m,False) for i,m in warm] + cold_crossings:
            onset, end, actual, _ = notes[i]
            with self.subTest(onset=onset, cold=cold):
                self.assertEqual(actual, midi)
                start = max(t for t in breaths if t < onset)
                data = self.run_pipe(f"leap-{onset}-{'cold' if cold else 'warm'}", u[start:end+1],
                                     cold=cold, metal="silver", law="shear")
                body = onset+int(.4*(end-onset))
                hz = pitch(data[(body-start)*48:,1])
                target = 440*2**((midi-69)/12)
                self.assertLess(abs(1200*np.log2(hz/target)), 75)
                if i == 220:
                    # D to F sharp with a moving index vent, two notes earlier.
                    self.assertGreater(continuity(data[:,1],notes[218][0]-start), .15)
                if i == 431:
                    # The G starting the slur into high C can linger
                    # on G4. Its late pitch alone misses the split.
                    attack = data[(onset-start)*48:(onset-start+40)*48,1]
                    self.assertLess(abs(1200*np.log2(pitch(attack)/target)), 75)
                if i == 709:
                    # The four upper answers over the returning bass
                    # build from F to F sharp. Check solved flow, not
                    # the intentions written into the breath line.
                    def answer(index):
                        offset = notes[index][0]-start
                        return data[(offset+50)*48:(offset+115)*48,1].std()
                    self.assertGreater(answer(690), answer(682))
                    self.assertGreater(min(answer(698),answer(706)), answer(690))
                if i in (43,114,152,244,272,303,312,331,507,515,521,539,559,567,698,722,742,834,982):
                    # A high partial can dominate E4 or the E5 entering
                    # a slur from C or G. F5 and G5 can split high or
                    # drop an octave. Also catch a late D or G.
                    attack = data[(onset-start+45)*48:(onset-start+95)*48,1]
                    self.assertLess(abs(1200*np.log2(pitch(attack)/target)), 75)
                if i==981:
                    # The G5–D4 drop can catch mode five for a moment
                    # and recover before the end of the low D.
                    for offset in range(100,301,40):
                        pos = (onset-start+offset)*48
                        hz = pitch(data[pos:pos+40*48,1])
                        self.assertLess(abs(1200*np.log2(hz/target)),75)
                if i==96:
                    # F4 after the intake used to spend its first half on F5.
                    first = pitch(data[(onset-start+40)*48:(onset-start+145)*48,1])
                    self.assertLess(abs(1200*np.log2(first/target)), 75)
                if i in (43,52,220,693,709,734,804,817,1001):
                    # These had the right late pitch while the preceding
                    # note covered the attack. Measure coherent flow at the
                    # written pitch, so neither hiss nor an octave counts.
                    def fundamental(x, hz=target):
                        w = np.hanning(len(x))
                        phase = 2j*np.pi*hz*np.arange(len(x))/RATE
                        return abs(np.dot(x*w,np.exp(phase)))/w.sum()

                    note = data[(onset-start)*48:,1]
                    early = fundamental(note[30*48:100*48])
                    late = fundamental(note[-85*48:-15*48])
                    # At the two bass entries in bars 27–28 a slow low D
                    # can lose the beat even with the right late pitch.
                    if i in (693,709):
                        early = fundamental(note[55*48:105*48])
                        self.assertGreater(early, late/3)
                    else:
                        self.assertGreater(early, late/5)
                    if i==804:
                        # The F sharp under the bar line once sounded only
                        # in the last few cycles before G sharp. Compare
                        # to the A that the listener is still hearing.
                        at = (onset-start)*48
                        upper = fundamental(data[at-100*48:at-30*48,1], 880)
                        self.assertGreater(early, upper/3)
                    if i in (220,734):
                        # A D that stays weak throughout can pass the
                        # attack/tail ratio and still be buried by G.
                        at = (onset-start)*48
                        g = fundamental(data[at-140*48:at-70*48,1], 392)
                        self.assertGreater(fundamental(note[60*48:130*48]), g/4)

    def test_g2_g5_edge_and_tract(self):
        u=player(self.notes)
        data=self.run_pipe("edge",u,metal="silver",law="transport",windows=(230,))
        repeat=self.run_pipe("edge-again",u,metal="silver",law="transport")
        np.testing.assert_array_equal(data,repeat)
        self.assertLess(abs(pitch(data[12000:22000,0])-440),12)
        self.assertGreater(data[12000:22000,4].std(),0)
        axial=np.fromfile(self.lab/"edge"/"axial.f32","<f4").reshape(1152,33)
        self.assertGreater(axial[:,0].std(),.01)
        # The 28th exposure starts 160 samples into the 230 ms capture.
        # Reconstruct it from the independent 48 kHz microscope output.
        run = self.lab/"edge"
        live = np.fromfile(run/"live.f32","<f4").reshape(-1,104)
        np.testing.assert_array_equal(live.ravel(), np.fromfile(self.lab/"edge-again"/"live.f32","<f4"))
        scope = np.fromfile(run/"scope.f32","<f4").reshape(1152,51)[160:560].astype(float)
        rho, bulk = map(float, (run/"device.txt").read_text().split()[7:9])
        np.testing.assert_allclose(live[28,:5], scope[:,46:].mean(axis=0), atol=1e-9)
        np.testing.assert_array_equal(live[28,5:38], axial[160])
        for sign, start in ((1,38),(-1,71)):
            wave = (scope[:,:33] + sign*np.sqrt(rho*bulk)*axial[160:560])/2
            np.testing.assert_allclose(live[28,start:start+33], np.sqrt((wave**2).mean(axis=0)), rtol=1e-5)
        # A free inward breath draws approximately the Bernoulli volume.
        notes=[[100,1800,69,1],[2050,2300,69,1]]
        u,motion,_=performance(notes)
        suction=intake_pressure(motion)
        self.assertFalse(np.any(suction[u[:,0]>0]))
        out=self.lab/"intake"
        out.mkdir()
        (out/"tract.txt").write_text(" ".join(map(str,AIRWAY)))
        suction.tofile(out/"suction.f32")
        subprocess.run([self.binary,out,"intake"],check=True,timeout=25)
        flux=np.fromfile(out/"intake.f32","<f4")
        self.assertFalse(np.any(flux[:1800*48]))
        expected=AIRWAY[1]*np.sqrt(2*suction/1.20410543).sum()*.001
        self.assertGreater(expected,.0001)
        self.assertAlmostEqual(-flux.sum()/RATE/expected,1.,delta=.04)


if __name__ == "__main__":
    unittest.main()
