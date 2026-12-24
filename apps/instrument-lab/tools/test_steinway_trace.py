import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from steinway_trace import LIMB, STEP, Action, BoardTrace

HEAD = "index,key,digit,start,launch,end\n"


def solved(root, travel, start=0):
    """The files of an action that moved nothing but one pedal."""
    root.mkdir()
    rows = np.zeros((len(travel), 11), "<f4")
    rows[:, 2] = travel
    rows.tofile(root/"action.f32")
    (root/"action.csv").write_text(HEAD + f"0,0,0,{start},0,{start+LIMB*len(travel)}\n")
    (root/"performance.csv").write_text("sample,event,key,value\n0,sustain,0,.4\n")
    return root


class Motion(unittest.TestCase):
    def take(self, root, motion, name, values):
        root.mkdir()
        (root/"model.json").write_text(json.dumps({"boardCoordinates": motion.shape[1]}))
        for file, x in (("modes", np.zeros((motion.shape[1], 90))), ("mic", motion[:, 0]),
                        ("surface", np.zeros((12, 4+motion.shape[1]))), (name, values)):
            x.astype("<f4").tofile(root/f"{file}.f32")
        return BoardTrace(root)

    def test_frame_speeds_may_replace_the_motion(self):
        # The last frame is a part of one.
        motion = np.random.default_rng(1).standard_normal((3*STEP+100, 5)).astype("f4")
        rms = np.array([np.sqrt(np.mean(np.square(motion[i:i+STEP]), axis=0))
                        for i in range(0, len(motion), STEP)])
        with tempfile.TemporaryDirectory() as folder:
            full = self.take(Path(folder)/"full", motion, "velocity", motion)
            short = self.take(Path(folder)/"short", motion, "speed", rms)
            for first, end in ((0, 4), (1, 3), (3, 4)):
                np.testing.assert_array_equal(full.speeds(first, end), rms[first:end])
                np.testing.assert_array_equal(short.speeds(first, end), rms[first:end])
            with self.assertRaisesRegex(ValueError, "frame speeds"):
                self.take(Path(folder)/"cut", motion, "speed", rms[:-1])
            with self.assertRaisesRegex(ValueError, "receiver"):
                self.take(Path(folder)/"torn", motion, "velocity", motion[:-1])


class Pedals(unittest.TestCase):
    def events(self, foot, left):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            action = Action(solved(folder/"right", foot))
            action.write_guided_performance(
                folder/"events.csv", None if left is None else solved(folder/"left", left, 4800))
            with (folder/"events.csv").open(newline="") as stream:
                return [(int(n), kind, float(v)) for n, kind, _, v in list(csv.reader(stream))[1:]]

    def test_the_hammers_shift_at_half_the_solved_travel(self):
        down = np.r_[np.linspace(0, .018, 100), np.full(50, .018), np.linspace(.018, 0, 100)]
        shift = [e for e in self.events([0., .003], down) if e[1] == "una_corda"]
        self.assertEqual(shift, [(4800 + 50*LIMB, "una_corda", 1.),
                                 (4800 + (150 + 50)*LIMB, "una_corda", 0.)])

    def test_a_foot_resting_on_the_pedal_shifts_nothing(self):
        self.assertFalse([e for e in self.events([0.], np.full(300, .0085)) if e[1] == "una_corda"])

    def test_the_right_pedal_does_not_depend_on_the_left(self):
        foot = np.linspace(0, .018, 40)
        both = [e for e in self.events(foot, foot) if e[1] == "sustain"]
        self.assertEqual(both, [e for e in self.events(foot, None)])
        # Three millimetres of lost travel, then the dampers to the stop.
        self.assertEqual(both[0][2], 0.)
        self.assertAlmostEqual(both[-1][2], 1., places=6)


if __name__ == "__main__":
    unittest.main()
