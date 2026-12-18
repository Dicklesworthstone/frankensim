"""Unit tests for the O(B) 1D Bark Wasserstein-1 perceptual-physics evaluator."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bark_wasserstein as bw


class BarkWassersteinTests(unittest.TestCase):
    def test_metric_axioms_and_dirac_shift(self):
        p = np.zeros(24)
        q = np.zeros(24)
        r = np.zeros(24)
        p[2] = 1.0
        q[9] = 1.0
        r[17] = 1.0

        pq = bw.bark24_wasserstein_1d(p, q)
        qp = bw.bark24_wasserstein_1d(q, p)
        pp = bw.bark24_wasserstein_1d(p, p)
        self.assertAlmostEqual(pq.w1_bark, 7.0, places=12)
        self.assertAlmostEqual(pq.w1_bark, qp.w1_bark, places=12)
        self.assertEqual(pp.w1_bark, 0.0)
        self.assertAlmostEqual(pq.signed_centroid_shift_bark, -7.0, places=12)

        a = np.array([1.0 / (1.0 + i) for i in range(24)])
        b = np.array([1.0 / (1.0 + (i - 8.0) ** 2) for i in range(24)])
        c = np.array([1.0 / (1.0 + (i - 18.0) ** 2) for i in range(24)])
        dab = bw.bark24_wasserstein_1d(a, b).w1_bark
        dbc = bw.bark24_wasserstein_1d(b, c).w1_bark
        dac = bw.bark24_wasserstein_1d(a, c).w1_bark
        self.assertLessEqual(dac, dab + dbc + 1e-12)

    def test_phase_invariance_vs_spectral_tilt_and_gain_complementarity(self):
        sr = 48_000.0
        n = 8192
        f0 = 220.0
        t = np.arange(n) / sr

        def synth(dt_s: float, tilt_db_per_oct: float, gain: float = 1.0) -> np.ndarray:
            out = np.zeros(n)
            for k in range(1, 17):
                fk = f0 * k
                amp = gain * (10.0 ** (tilt_db_per_oct * np.log2(fk / f0) / 20.0)) / k
                out += amp * np.sin(2.0 * np.pi * fk * (t + dt_s))
            return out

        ref = synth(0.0, 0.0)
        phase_shifted = synth(0.00045, 0.0)
        tilted = synth(0.0, 3.0)
        scaled = synth(0.0, 0.0, gain=2.0)

        ev = bw.BarkWassersteinEvaluator(sr)
        r_phase = ev.compare_pcm(phase_shifted, ref)
        r_tilt = ev.compare_pcm(tilted, ref)
        r_gain = ev.compare_pcm(
            scaled,
            ref,
            cand_loudness_sone=24.0,
            ref_loudness_sone=15.0,
            cand_t60_s=[1.6, 0.9],
            ref_t60_s=[2.0, 1.2],
            cand_inharmonicity_b=0.00042,
            ref_inharmonicity_b=0.00035,
        )
        self.assertLess(r_phase["w1_bark"], 0.01)
        self.assertGreater(r_tilt["w1_bark"], 1.0)
        self.assertGreater(r_tilt["signed_centroid_shift_bark"], 1.0)
        self.assertLess(r_gain["w1_bark"], 1e-12)
        self.assertAlmostEqual(r_gain["loudness_diff_sone"], 9.0, places=12)
        self.assertAlmostEqual(r_gain["max_t60_rel_error"], 0.25, places=12)
        self.assertAlmostEqual(r_gain["inharmonicity_b_rel_error"], 0.2, places=12)

    def test_refuses_invalid_inputs(self):
        with self.assertRaises(ValueError):
            bw.bark_wasserstein_1d_ordered([1.0, 1.0], [1.0, 1.0], [1.0, 1.0])
        with self.assertRaises(ValueError):
            bw.bark_wasserstein_1d_ordered([0.5, 1.5], [-1.0, 2.0], [1.0, 1.0])
        with self.assertRaises(ValueError):
            bw.bark_wasserstein_1d_ordered([0.5, 1.5], [0.0, 0.0], [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
