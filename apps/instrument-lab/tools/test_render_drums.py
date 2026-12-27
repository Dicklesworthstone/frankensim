"""render_drums.py: what one drum of a set hears of another. The law itself is free_body.py's, tested there against boundary elements."""
import unittest

import numpy as np

import drums_player
import drums_room
import render_drums

HZ, RATE, C = 90.0, drums_room.RATE, drums_room.C


def score():
    """The set's four drums, each struck once, as far as `neighbours` and `beside` read one."""
    rows = []
    for t, piece in enumerate(render_drums.TOGETHER):
        rows += [f"piece\t{piece}\tkit\t{piece}", f"strike\t{t}.0\t{piece}\t0\t0\t1\tright"]
    return "\n".join(rows) + "\n"


def wall_pressures(source, cells, near, far):
    """What the solver's law gives when both heads of `source` pump the slow burst `near(t)`, `far(t)` [m³/s²] out of their ends: each place hears only
    the end it faces, as a small piston in a wide wall."""
    depth = render_drums.body(source, "kit", source)[1]
    t = np.arange(RATE // 4) / RATE
    out = []
    for p in cells:
        q, r = (near, np.linalg.norm(p)) if p[2] > 0 else (far, np.linalg.norm(p + [0, 0, depth]))
        out.append((q(t - r / C) if p[2] > 0 or p[2] < -depth else 0 * t) * 1.204 / (2 * np.pi * r))
    return np.column_stack(out)


def burst(t):
    return np.exp(-(((t - 0.09) / 0.02) ** 2)) * np.sin(2 * np.pi * HZ * (t - 0.09))


class OneDrumAtAnother(unittest.TestCase):
    def setUp(self):
        self.score = score()
        self.places = drums_player.stage()[0]
        self.frame = drums_player.own_frame(self.places["tom-12"][1])
        _, points, _ = render_drums.neighbours(self.score)
        self.names = [name for name, _ in points["tom-12"]]
        self.cells = [np.array([float(c) for c in cell.split(",")]) for _, cell in points["tom-12"]]
        self.distant = [np.array(self.frame(drums_room.FAR * d)) for d in drums_room.rays()]

    def heard(self, near, far):
        solved = wall_pressures("tom-12", self.cells + self.distant, near, far)
        return dict(zip(self.names, render_drums.beside("tom-12", self.score, solved).T, strict=True)), dict(zip(self.names, solved.T))

    def test_a_drum_is_heard_where_the_other_stands(self):
        kick, tom = (np.array(self.places[p][0]) for p in ("kick", "tom-12"))
        at = self.cells[self.names.index("tom-12-at-kick-straight.f32")]
        self.assertLess(at[2], -0.4)  # under the rack tom, behind its far head
        np.testing.assert_allclose(at, self.frame(kick - tom), atol=1e-5)

    def test_ends_that_breathe_together_are_one_small_source_all_round(self):
        there, wall = self.heard(burst, burst)
        t = np.arange(RATE // 4) / RATE
        for name, cell in zip(self.names, self.cells):
            r = np.linalg.norm(cell + [0, 0, 0.1778 / 2])
            alone = 2 * 1.204 * burst(t - r / C) / (4 * np.pi * r)
            self.assertLess(abs(20 * np.log10(np.abs(there[name]).max() / np.abs(alone).max())), 1.5, name)

    def test_opposed_heads_nearly_cancel_beside_the_drum(self):
        # The snare and the floor tom stand level with the rack tom: its lowest note, heads moving one way, all but misses them. In a wall it would not.
        there, wall = self.heard(burst, lambda t: -burst(t))
        for name in ("tom-12-at-snare-straight.f32", "tom-12-at-tom-14-straight.f32"):
            self.assertLess(20 * np.log10(np.abs(there[name]).max() / np.abs(wall[name]).max()), -9, name)

    def test_other_points_are_refused(self):
        with self.assertRaises(ValueError):
            render_drums.beside("tom-12", self.score, np.zeros((4800, 5)))



class WhatStandsAround(unittest.TestCase):
    def test_every_set_has_its_pieces_and_its_player(self):
        rows = [line.split("\t") for line in score().splitlines()]
        bodies, own = render_drums.standing(rows, "snare")
        self.assertEqual([kind for kind, *_ in bodies], ["plate"]*8+["bar"]*6)
        at, axis = drums_player.stage()[0]["snare"]
        middle, up, radius, depth = bodies[own][1:]
        self.assertAlmostEqual(np.linalg.norm(np.subtract(at, middle)), depth/2)
        self.assertGreater(np.subtract(at, middle) @ up, 0)       # the body hangs under the struck head
        self.assertGreater(up @ axis, 0)
        for bongo in ("bongo-macho", "bongo-hembra"):
            card = f"data/instruments/descriptions/drums/{bongo}.tsv"
            rows = [["piece", name, "rig", card] for name in ("bongo-macho", "bongo-hembra")]
            bodies, own = render_drums.standing(rows, bongo)
            self.assertEqual(len(bodies), 2+4)
            self.assertEqual(own, ["bongo-macho", "bongo-hembra"].index(bongo))

    def test_a_speck_in_the_way_changes_nothing(self):
        # Open air over the floor: with a body too small to matter the room step must be the one without bodies.
        at, ear = [0., .7, 0.], [.3, 1.6, .2]
        solved = np.zeros((4800, 2+drums_room.RAYS), np.float32)
        solved[200:900] = np.random.default_rng(3).normal(size=(700, 1))
        plain = drums_room.observe(solved, at, [ear], [None])
        speck = (("plate", [.15, 1.2, .1], np.array([0., 1, 0]), 1e-6, 0.),)
        np.testing.assert_allclose(drums_room.observe(solved, at, [ear], [None], None, speck), plain, atol=2e-5*abs(plain).max())
        board = (("plate", [.15, 1.15, .1], np.array([0., 1, 0]), .2, 0.),)
        heard = drums_room.observe(solved, at, [ear], [None], None, board)
        self.assertLess(np.sum(heard**2), .7*np.sum(plain**2))


if __name__ == "__main__":
    unittest.main()
