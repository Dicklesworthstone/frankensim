"""The derivation of the stroke tables, checked on a bow whose movement is known by construction, and the committed tables.

Run: python3 -m unittest data/instruments/descriptions/players/test_derive_cello_strokes.py -v   (from the repository root)
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import derive_cello_strokes as D  # noqa: E402

TABLE = Path(__file__).resolve().parent/"cello-quick-strokes-vienna-2022.tsv"
SLOW = Path(__file__).resolve().parent/"cello-slow-strokes-vienna-2022.tsv"
SCATTER = Path(__file__).resolve().parent/"cello-stroke-scatter-vienna-2022.tsv"
RATE, STROKE, REACH = 240., .6, .15       # frames/s, s, m of hair in a stroke


def bow(count=16, *, sway=0., unit=1000.):
    """A bow drawn to and fro over a bridge marker as a sine of its place: speed (pi/2) sin(pi t/STROKE) in mean speeds.

    The stick points along x and is .7 m long. `sway` moves cello and bow together, as a player's body does."""
    t = np.arange(int(count*STROKE*RATE)+1)/RATE
    place = .3-REACH/2*np.cos(np.pi*t/STROKE)
    drift = sway*np.sin(2*np.pi*.4*t)
    zero = np.zeros_like(t)
    frog = np.column_stack((drift-place, zero, zero+.03))
    bridge = np.column_stack((drift, zero, zero))
    return tuple(unit*m for m in (frog+[.7, 0., 0.], frog, bridge))


def level(speed, strokes=4, step=15.):
    """The tilt of a bow that goes to the next string, `step` degrees away, after so many strokes."""
    return step*(np.arange(len(speed))//int(1000*STROKE*strokes))


class Movement(unittest.TestCase):
    def test_the_speed_and_its_course_come_out_of_the_markers(self):
        speed = D.hair_speed(*bow(), RATE)
        middle = int(4.5*STROKE*1000)
        self.assertAlmostEqual(abs(speed[middle]), REACH*np.pi/2/STROKE, delta=.002)
        table = D.rows(3, speed, level(speed))
        self.assertGreaterEqual(len(table), 13)
        wanted = np.pi/2*np.sin(np.pi*np.linspace(0, 1, D.MOMENTS))
        for player, number, length, string, w in table[1:-1]:
            self.assertEqual(player, 3)
            nth = round(D.strokes(speed)[number-1][0]/1000/STROKE)
            self.assertEqual(string, "same" if nth % 4 else "other")
            self.assertLessEqual(abs(length-1000*STROKE), 6)
            np.testing.assert_allclose(w, wanted, atol=.03)

    def test_the_string_is_read_from_the_tilt_of_the_bow(self):
        """A stick that leans over to the next string in steps, on a cello that lies askew in the room."""
        tip, frog, bridge = bow()
        lean = np.radians(np.repeat([-24., -8., 8., 24.], len(tip)//4+1)[:len(tip)])
        stick = np.column_stack((np.cos(lean), np.zeros(len(lean)), np.sin(lean)))*700.
        turn = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
        turn *= np.sign(np.linalg.det(turn))
        scroll = bridge+[0., 650., 0.]
        angle = D.tilt((frog+stick)@turn.T, frog@turn.T, scroll@turn.T, bridge@turn.T, RATE)
        steps = [np.median(angle[a:a+2000]) for a in (200, 2600, 5000, 7400)]
        np.testing.assert_allclose(abs(np.diff(steps)), 16., atol=.01)
        self.assertEqual([D.string(angle, (a, a+500), (a+600, a+1100)) for a in (200, 800, 1800)], ["same", "same", "other"])

    def test_whole_notes_are_read_after_another_whole_note(self):
        slow = np.repeat(D.hair_speed(*bow(), RATE), 4)     # 2.4 s each
        table = D.whole_notes(5, slow, np.zeros(len(slow)))
        self.assertGreaterEqual(len(table), 10)
        wanted = np.pi/2*np.sin(np.pi*np.linspace(0, 1, D.FINE))
        for player, _, length, string, w in table[1:-1]:
            self.assertEqual((player, string), (5, "same"))
            self.assertLessEqual(abs(length-4000*STROKE), 24)
            np.testing.assert_allclose(w, wanted, atol=.03)
        quick = D.hair_speed(*bow(), RATE)
        self.assertEqual(D.whole_notes(5, quick, np.zeros(len(quick))), [])

    def test_the_player_may_sway_and_the_unit_does_not_matter(self):
        still = D.hair_speed(*bow(), RATE)
        np.testing.assert_allclose(D.hair_speed(*bow(sway=.05), RATE), still, atol=1e-9)
        np.testing.assert_allclose(D.hair_speed(*bow(unit=1.), RATE), still, atol=1e-9)

    def test_lost_frames_are_bridged(self):
        tip, frog, bridge = bow()
        tip[200:204] = np.nan
        np.testing.assert_allclose(D.hair_speed(tip, frog, bridge, RATE), D.hair_speed(*bow(), RATE), atol=.004)

    def test_a_player_without_sixteen_strokes_is_left_out(self):
        few = D.hair_speed(*bow(count=9), RATE)
        self.assertEqual(D.rows(4, few, level(few)), [])
        slow = np.repeat(D.hair_speed(*bow(), RATE), 3)     # 1.8 s each: not quick
        self.assertEqual(D.rows(4, slow, level(slow)), [])
        self.assertEqual(D.scatter(slow, True), [])

    def test_the_scatter_is_that_of_one_stroke(self):
        """Strokes of a known random unevenness: the table's mean square is the variance of one stroke, not of a difference."""
        rng = np.random.default_rng(5)
        u = (np.arange(1800)+.5)/1800
        uneven, speed = .1, []
        for j in range(600):
            shape = 1+uneven*2**.5*rng.normal()*np.cos(np.pi*u)
            speed.append((-1)**j*.2*np.r_[0., shape[1:]])
        found = np.array(D.scatter(np.concatenate(speed), False))
        self.assertGreater(len(found), 500)
        middle = (np.arange(10)+.5)/10
        wanted = uneven*2**.5*abs(np.cos(np.pi*middle))
        np.testing.assert_allclose(np.sqrt((found**2).mean(axis=0)), wanted, atol=.012)
        # A player who draws every stroke alike has none.
        even = D.scatter(np.repeat(D.hair_speed(*bow(), RATE), 3), False)
        self.assertLess(abs(np.array(even[1:-1])).max(), .02)


class Table(unittest.TestCase):
    def test_every_row_starts_and_ends_at_rest_and_has_a_mean_of_one(self):
        lines = [line.split("\t") for line in TABLE.read_text().splitlines()]
        self.assertEqual(lines[0][:5], ["player", "stroke", "ms", "string", "v0"])
        w = np.array([line[4:] for line in lines[1:]], float)
        self.assertEqual(w.shape, (74, D.MOMENTS))
        self.assertTrue((w >= 0).all() and not w[:, (0, -1)].any())
        np.testing.assert_allclose(np.trapezoid(w, axis=1)/(D.MOMENTS-1), 1., atol=1e-3)
        self.assertEqual({line[0] for line in lines[1:]}, set("23456"))
        # A bow that comes from another string starts more gently in every player, and in four of five at half the pace.
        share = []
        for player in "23456":
            early = {kind: np.mean([np.interp(20., np.linspace(0, float(line[2]), D.MOMENTS), np.array(line[4:], float))
                                    for line in lines[1:] if line[0] == player and line[3] == kind]) for kind in ("same", "other")}
            share.append(early["other"]/early["same"])
        self.assertLess(max(share), .85)
        self.assertLess(sorted(share)[3], .55)

    def test_a_slow_bow_builds_and_is_drawn_to_its_end(self):
        lines = [line.split("\t") for line in SLOW.read_text().splitlines()]
        w = np.array([line[4:] for line in lines[1:]], float)
        self.assertEqual(w.shape, (91, D.FINE))
        self.assertTrue((w >= 0).all() and not w[:, (0, -1)].any())
        np.testing.assert_allclose(np.trapezoid(w, axis=1)/(D.FINE-1), 1., atol=1e-3)
        kind = np.array([line[3] for line in lines[1:]])
        self.assertEqual([(kind == k).sum() for k in ("same", "other")], [73, 18])
        ms = np.array([float(line[2]) for line in lines[1:]])
        def at(early, rows):        # speed so many ms after the start, or before the end
            return np.mean([np.interp(t+early if early < 0 else early, np.linspace(0, t, D.FINE), q)
                            for t, q in zip(ms[rows], w[rows])])
        same, other = kind == "same", kind == "other"
        self.assertLess(abs(at(50., same)-at(200., same)), .06)
        self.assertLess(at(200., same), .7)
        self.assertGreater(w[:, 60:140].mean(), 1.1)
        self.assertGreater(at(-60., same), .9)
        self.assertLess(at(45., other), .6*at(45., same))

    def test_a_departure_changes_the_shape_and_not_the_length_of_hair(self):
        lines = [line.split("\t") for line in SCATTER.read_text().splitlines()]
        self.assertEqual(lines[0][:3], ["kind", "player", "tenth_1"])
        w = np.array([line[2:] for line in lines[1:]], float)
        self.assertEqual(w.shape, (109, 10))
        np.testing.assert_allclose(w.mean(axis=1), 0., atol=1e-4)
        self.assertEqual({line[0] for line in lines[1:]}, {"quick", "slow"})
        # Steadiest in the middle of a stroke, loosest at its end.
        spread = w.std(axis=0)
        self.assertLess(spread[2:6].max(), spread[8:].min())


if __name__ == "__main__":
    unittest.main()
