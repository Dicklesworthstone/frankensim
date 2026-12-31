"""The piano case as walls: no slots between parts, the board's volume kept, and the numbers of the drawing."""
import re
import unittest
from pathlib import Path

import numpy as np
import steinway_case as piano
from steinway_room import HINGE, OPENING, PROFILE
from thin_wall_radiation import ThinWalls


def board(n=60):
    """A plate with the board's diagonal front edge and rounded tail."""
    x, y = np.meshgrid((np.arange(n)+.5)/n*1.36, (np.arange(n)+.5)/n*2.04, indexing="ij")
    keep = (y > .2*(x-.98)/.38) & (x < 1.36-.75*np.clip((y-.6)/1.44, 0, 1)**.6)
    x, y = x[keep], y[keep]
    shapes = np.column_stack((np.ones(len(x)), np.sin(2*x)*np.cos(y), x-y))
    return np.column_stack((x, y, 0*x, np.full(len(x), 1.36*2.04/n**2), shapes))


def free_edges(walls):
    """Middles of the panel edges that no other panel touches."""
    c, u, v = walls.centre, walls.half_u, walls.half_v
    lu, lv = (np.linalg.norm(w, axis=1) for w in (u, v))
    out = []
    for middle in (c+u, c-u, c+v, c-v):
        for n, p in enumerate(middle):
            r = p-c
            a, b = ((r*u).sum(1)/lu, (r*v).sum(1)/lv)
            off = r-(a/lu)[:, None]*u-(b/lv)[:, None]*v
            gap = np.sqrt((off**2).sum(1)+np.maximum(abs(a)-lu, 0)**2+np.maximum(abs(b)-lv, 0)**2)
            gap[n] = 1
            if gap.min() > 1e-6:
                out.append(p)
    return np.array(out)


class Case(unittest.TestCase):
    def test_only_the_edges_that_are_open_in_the_drawing_are_free(self):
        for width in (.1, .07):
            walls, _ = piano.case(board(), width)
            edges = free_edges(walls)
            self.assertTrue(self.open_in_the_drawing(edges, width).all())
            for level in piano.RIM:
                self.assertGreater(np.isclose(edges[:, 2], level).sum(), 20)
            # A single missing panel of the cheek beside the keys is found.
            c = walls.centre
            keep = np.arange(len(c)) != np.argmin(np.linalg.norm(c-(c[:, 0].max(), -.3, -.07), axis=1))
            slot = free_edges(ThinWalls(c[keep], walls.half_u[keep], walls.half_v[keep]))
            self.assertFalse(self.open_in_the_drawing(slot, width).all())

    def open_in_the_drawing(self, edges, width):
        x, y, z = edges.T
        low, high = piano.RIM
        lid = (edges-HINGE)@(-np.sin(OPENING), 0, np.cos(OPENING))
        keys = round(piano.KEYS/width)*width
        return (np.isclose(z, low) | np.isclose(z, high)        # the rim's lower and upper edge
                | (abs(lid) < 1e-6) & (z > HINGE[2]-1e-6)       # the lid's outline
                | (z > high-1e-6) & (x < 1e-6)                  # ends of the strip at its hinge
                | np.isclose(y, keys)                           # the front of the key bed and cheeks
                | np.isclose(y, piano.CORNICE) & np.isclose(z, piano.FALLBOARD[1])
                | np.isclose(z, piano.PINBLOCK[2]) & (np.isclose(y, piano.PINBLOCK[0])
                                                      | np.isclose(y, piano.PINBLOCK[1])))

    def test_the_cells_move_the_volume_that_the_board_moves(self):
        rows = board()
        for width in (.1, .07):
            walls, motion = piano.case(rows, width)
            area = walls.area[:len(motion)]
            np.testing.assert_allclose(area@motion, rows[:, 3]@rows[:, 4:], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(walls.normal[:len(motion)], np.tile([0, 0, 1.], (len(motion), 1)), atol=1e-12)
            self.assertLess(abs(area.sum()/rows[:, 3].sum()-1), .05)

    def test_the_walls_stand_where_the_page_draws_them(self):
        source = Path(__file__).resolve().parents[1]/"src"
        text = "".join((source/n).read_text() for n in ("steinwayCabinet.ts", "steinwayHarp.ts"))
        number = r"(-?[\d.]+)"

        def drawn(pattern):
            found = re.findall(pattern.replace("#", number), text)
            self.assertEqual(len(found), 1, pattern)
            return np.array([float(n) for n in np.ravel(found[0])])
        level, fall, hinge, top, tilt = drawn(r"BOARD_Y=#, FALL=#, HINGE=#, LEVEL=#, LID=#\*Math")

        def heights(y, h):
            return y-h/2-level, y+h/2-level

        def depths(z, d):
            return -z-d/2-fall, -z+d/2-fall
        y, h = drawn(r"band\(g,m\.lacquer,#,#,0,-\.082\)")
        np.testing.assert_allclose(piano.RIM, (y-level, y+h-level), atol=2e-3)
        np.testing.assert_allclose(HINGE, (hinge+.675, 0, top-level), atol=1e-6)
        self.assertAlmostEqual(np.rad2deg(OPENING), tilt)
        upper, lower = (drawn(rf"box\(g,m\.lacquer,0,{y},{z},{x},#,#,") for y, z, x in
                        ((r"-\.099", r"-\.355", r"1\.54"), (r"-\.168", r"-\.364", r"1\.531")))
        self.assertLess(heights(-.168, lower[0])[0], piano.KEYBED)
        self.assertGreater(heights(-.099, upper[0])[1], piano.KEYBED)
        self.assertAlmostEqual(depths(-.355, upper[1])[0], piano.KEYS, delta=2e-3)
        z, d = drawn(r"box\(g,m\.lacquer,0,\.059,#,1\.388,\.106,#,")
        self.assertAlmostEqual(np.mean(depths(z, d)), piano.FALLBOARD[0], delta=5e-3)
        # The shelf is one sheet in the solve. The drawing steps it up behind
        # its front edge, over the struts: by 1/18 of the shortest wavelength.
        outline = re.findall(r"shelf=section\(g,m\.lacquer,(\[\[.*?\]\])\S*,-\.708,1\.416,(\.003)\)", text, re.S)
        self.assertEqual(len(outline), 1)
        points = np.array([[float(n) for n in q] for q in re.findall(rf"\[{number},{number}\]", outline[0][0])])
        self.assertEqual(points.shape, (6, 2))
        edge = float(outline[0][1])
        rear = points[points[:, 0] == points[:, 0].min(), 1]
        middle = (points[:, 1].min()+points[:, 1].max())/2-level
        self.assertAlmostEqual(middle, piano.FALLBOARD[1], delta=6e-3)
        self.assertAlmostEqual(rear.mean()-level, piano.FALLBOARD[1], delta=.011)
        self.assertAlmostEqual(-(points[:, 0].min()-edge)-fall, piano.CORNICE, delta=2e-3)
        y, z, h, d = drawn(r"box\(g,m\.walnut,0,#,#,1\.36,#,#,")
        np.testing.assert_allclose(piano.PINBLOCK, (*depths(z, d), np.mean(heights(y, h))), atol=2e-3)
        self.assertAlmostEqual(PROFILE[-1, 0], 2.14, delta=.01)


if __name__ == "__main__":
    unittest.main()
