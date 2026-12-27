"""free_body.py against exact limits, an exact sphere and fs-bem's boundary-element solves of closed cylinders."""
import unittest
from pathlib import Path

import numpy as np
from scipy.special import jv

import free_body
from free_body import TwoEnds

C = 343.23
TABLES = Path(__file__).resolve().parents[3]/"crates/fs-vkplate/data/closed-body"
UP = np.array([0., 0., 1.])


def table(piece):
    """fs-bem's closed cylinder: size, microphone, its floor and the pressure at the microphone per head shape and frequency."""
    head, shapes, rows = {}, [], {}
    for line in (TABLES/f"{piece}.tsv").read_text().splitlines():
        c = line.split("\t")
        if c[0] == "source":
            shapes.append((c[2], int(c[3]), int(c[4]), c[5], float(c[6])))
        elif c[0] == "row":
            rows[int(c[1]), int(c[2])] = complex(float(c[3]), float(c[4]))
        elif c[0] in ("drum", "mic", "floor", "gas", "rate", "fft"):
            head[c[0]] = [float(v) for v in c[1:]]
    return head, shapes, rows


class TwoEndsInFreeSpace(unittest.TestCase):
    def test_a_small_body_halves_the_wall_and_sends_it_everywhere(self):
        body = TwoEnds(.1, .15, UP, C)
        for cosine in (-1., -.4, 0., .4, 1.):
            self.assertLess(abs(body.wrap(cosine, np.array([5.]))[0]-.5), .01)

    def test_far_above_the_wrap_an_end_keeps_to_its_own_side(self):
        body = TwoEnds(.1, .15, UP, C)
        high = np.array([free_body.FADE[1]*C/(2*np.pi*.1)*1.01])
        self.assertAlmostEqual(abs(body.wrap(.8, high)[0]), 1, delta=1e-12)
        self.assertEqual(abs(body.wrap(-.8, high)[0]), 0)

    def test_a_breathing_sphere_is_exact(self):
        # The two caps of half a sphere each, moving outwards together, are the pulsating sphere: e^{ikb} / (1 + ikb).
        body = TwoEnds(.1, .15, UP, C)
        body.rim = 0.
        k = np.array([.5, 3., 10., 25.])
        for cosine in (-.9, .1, .7):
            both = (body.cap(cosine, k)+body.cap(-cosine, k))/2
            exact = np.exp(1j*k*body.sphere)/(1+1j*k*body.sphere)
            self.assertLess(np.abs(both/exact-1).max(), 1e-9)

    def test_near_the_sphere_the_cap_alone_moves(self):
        """The near pressure's slope at the surface is the motion it was made from: the same everywhere on the cap, none
        off it. Away from the rim, where forty terms cannot follow the step."""
        body = TwoEnds(.0876, .152, [0, 0, 1], 343.23)
        for k in (2., 6., 20.):
            field = lambda c, r: body.cap(c, np.array([k]), r)[0]*np.exp(-1j*k*r)/r
            step = 1e-6
            slope = lambda c: (field(c, body.sphere*(1+step))-field(c, body.sphere))/(body.sphere*step)
            on, off = [slope(c) for c in np.linspace(.9, 1, 9)], [slope(c) for c in np.linspace(-1, .2, 25)]
            self.assertLess(np.std(on)/abs(np.mean(on)), .05)
            self.assertLess(abs(np.mean(off))/abs(np.mean(on)), .01)
        far = body.cap(.6, np.array([3., 9.]), 400.)
        np.testing.assert_allclose(far, body.cap(.6, np.array([3., 9.])), rtol=5e-3)

    def test_opposed_ends_make_the_dipole_a_boundary_solve_finds(self):
        # A ventilator housing whose covers move the same way. Lengths of the dipole from the axisymmetric boundary
        # solve of the closed cylinder that crates/fs-vkplate/src/closed_body_tests.rs is held against.
        for piece, solved in (("snare-off", .3705), ("tom-12", .3666), ("tom-14", .5764), ("kick", .7436)):
            radius, depth = table(piece)[0]["drum"]
            body, k = TwoEnds(radius, depth, UP, C), .05
            f = np.array([k*C/(2*np.pi)])
            length = 2*abs(body.wrap(1., f)[0]-body.wrap(-1., f)[0])/k/abs(body.wrap(1., f)[0]+body.wrap(-1., f)[0])
            self.assertLess(abs(length/solved-1), .08, f"{piece}: {length:.4f} m against {solved} m")

    def test_the_lowest_shapes_against_boundary_elements(self):
        # Overhead microphone, floor included. The wall's law misses the struck head's lowest shape by 4 to 10 dB below k a = 0.6.
        free_errors, wall_errors = [], []
        for piece in ("snare", "tom-12", "tom-14"):
            head, shapes, rows = table(piece)
            (a, depth), mic, floor, (density, speed) = head["drum"], np.array(head["mic"]), np.array(head["floor"]), head["gas"]
            rate, size = head["rate"][0], head["fft"][0]
            body = TwoEnds(a, depth, UP, speed)
            image = mic-2*((mic-floor[:3]) @ floor[3:])*floor[3:]
            bins = np.unique(np.round(np.array([.15, .3, .45, .6, .8, 1., 1.3, 1.6])*speed/a/(2*np.pi)*size/rate).astype(int))
            f = bins*rate/size
            k = 2*np.pi*f/speed
            r, turn = np.meshgrid((np.arange(24)+.5)/24*a, np.arange(48)*2*np.pi/48, indexing="ij")
            cell = r*(a/24)*(2*np.pi/48)
            for i, (which, m, n, parity, zero) in enumerate(shapes):
                if parity != "cos" or m > 1 or n > 1:
                    continue
                shape = jv(m, zero*r/a)*np.cos(m*turn)
                shape /= np.sqrt((shape**2*cell).sum()/cell.sum())
                sign, plane = (1., 0.) if which == "batter" else (-1., -depth)
                free = wall = 0
                for q in (mic, image):
                    high = (q[2]-plane)*sign
                    away = np.sqrt((q[0]-r*np.cos(turn))**2+(q[1]-r*np.sin(turn))**2+high**2)
                    heard = np.array([(1j*w*density/(2*np.pi)*shape*np.exp(-1j*w/speed*away)/away*cell).sum() for w in 2*np.pi*f])
                    cosine = high/np.sqrt(q[0]**2+q[1]**2+high**2)
                    free = free+heard*body.wrap(cosine, f)*np.exp(-.5j*k*depth*abs(cosine))*np.exp(-.5j*k*depth*(cosine-abs(cosine)))
                    wall = wall+(heard if high > 0 else 0)
                solved = np.conj(np.array([rows[i, b] for b in bins]))
                if which == "batter":
                    self.assertGreater((free/solved).real.min(), 0)         # and the pressure has the right sign
                    free_errors.append(20*np.log10(np.abs(free/solved)))
                    wall_errors.append(20*np.log10(np.abs(wall/solved)))
        free_errors, wall_errors = np.array(free_errors), np.array(wall_errors)
        print("free/solved dB", np.round(free_errors, 1).tolist(), "\nwall/solved dB", np.round(wall_errors, 1).tolist())
        self.assertLess(np.sqrt((free_errors**2).mean()), 2.2)
        self.assertGreater(np.sqrt((wall_errors**2).mean()), 4.)

    def corrected(self, signs, listener):
        """Two uniform pistons, one on each end, each a tone burst; the wall's pressures at 32 directions, then the body's at one listener."""
        body = TwoEnds(.12, .2, UP, C)
        i = np.arange(32)+.5
        up, turn = 1-2*i/32, np.pi*(1+5**.5)*i
        directions = np.column_stack((np.sqrt(1-up*up)*np.cos(turn), np.sqrt(1-up*up)*np.sin(turn), up))
        rate, far, n = 48000, 9., 9600
        t = np.arange(n)/rate
        burst = lambda late: np.exp(-((t-.08-late)/.012)**2)*np.sin(2*np.pi*120*(t-.08-late))
        wall = lambda place: signs[0 if place[2] > 0 else 1]*burst(np.linalg.norm(place-np.array([0, 0, 0. if place[2] > 0 else -.2]))/C)/np.linalg.norm(place)
        pressures = np.column_stack([wall(far*d) for d in directions])
        change = body.correction(pressures, rate, directions, far)(listener)
        return wall(listener), wall(listener)+change

    def test_ends_that_breathe_together_add_and_opposed_ones_cancel(self):
        place = np.array([1.2, 0., .5])
        wall, together = self.corrected((1., 1.), place)
        _, opposed = self.corrected((1., -1.), place)
        level = lambda y: np.sqrt((y**2).mean())
        spread = np.linalg.norm(place)/np.linalg.norm(place+.1*UP)   # the body's middle lies a little farther off than its end
        self.assertAlmostEqual(level(together)/level(wall), spread, delta=.05)   # twice a half
        self.assertLess(level(opposed)/level(wall), .25)

    def test_a_bad_request_is_refused(self):
        with self.assertRaises(ValueError):
            TwoEnds(0, .1, UP, C)
        body = TwoEnds(.12, .2, UP, C)
        with self.assertRaises(ValueError):
            body.correction(np.zeros((100, 4)), 48000, np.eye(4)[:, :3], 9.)


if __name__ == "__main__":
    unittest.main()
