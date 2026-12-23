import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from steinway_trace import LIMB, Action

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
