"""G1. Compare the delayed mode plus its wavefront with direct time integration."""
import unittest

import numpy as np
from scipy.linalg import expm

from modal_arrivals import fold_paths, separate


class Arrivals(unittest.TestCase):
    def test_damped_mode_and_two_surface_patches(self):
        # A unit force applied for one step at a port of participation -2.
        # Two areas emit with opposite signs, on either side of the centre lag.
        rate, n, lag = 48000, 512, 14
        w, loss, port = 21300., 450., -2.
        step = expm(np.array([[0., 1.], [-w*w, -loss]])/rate)
        motion = np.empty((n+1, 2))
        motion[0] = 0.
        for i in range(n):
            motion[i+1] = step @ (motion[i] + [0., port/rate if i == 0 else 0.])
        h = np.zeros((24, 1))
        h[3:5, 0] = .46, .54
        h[19, 0] = -.6
        acceleration = np.diff(motion[:, 1])*rate
        direct = np.convolve(acceleration, h[:, 0])[:n]

        (speed, strain), onset = separate(np.array([[w, loss, port]]), h, lag, rate)
        tail = np.diff(motion @ [w*strain, speed])*rate
        delayed = np.pad(tail[:-lag], (lag, 0))
        front = np.diff(np.pad(onset[:, 0], (1, n-len(onset))))
        self.assertGreater(np.linalg.norm(delayed-direct), .1)
        np.testing.assert_allclose(delayed+front, direct, atol=2e-14, rtol=2e-13)

        # G1. Observe the same two patches of a pump enclosure through
        # three reflected paths. The fold must preserve the entire decay
        # even though it stores no further taps after the last arrival.
        paths = np.zeros(88)
        paths[[1, 17, 87]] = .6, -.2, .04
        field = np.convolve(paths, h[:, 0])
        k, (speed, strain) = fold_paths(np.array([[w, loss, port]]), field[:, None], rate)
        tail = np.diff(motion @ [w*strain, speed])*rate
        folded = np.diff(np.pad(k[:, 0], (1, n-len(k))))
        delay = len(field)-1
        folded[delay:] += tail[:n-delay]
        np.testing.assert_allclose(folded, np.convolve(paths, direct)[:n],
                                   atol=2e-14, rtol=2e-13)
