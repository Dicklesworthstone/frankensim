"""Run with: uv run --with numpy --with pillow python -m unittest discover -s tools -p test_piano_radiation.py"""
import unittest

import numpy as np

from piano_radiation import SR, compare, describe, detect_onset


class PianoRadiationTest(unittest.TestCase):
    def test_attack_and_sustain_have_independent_band_metrics(self):
        t = np.arange(SR) / SR
        low = np.sin(2 * np.pi * 400 * t)
        high = np.sin(2 * np.pi * 6000 * t)
        # One physical source in opposite polarity reaches the two receivers.
        signal = low + np.where(t < 0.03, 1.0, 0.0) * high
        report = describe(np.column_stack((signal, -signal)))
        for channel in ("left", "right", "power_sum"):
            row = report[channel]
            self.assertAlmostEqual(row["centroid_10ms_hz"], 3200.0, delta=1.0)
            self.assertAlmostEqual(row["fraction_above_5000_10ms"], 0.5, delta=1e-4)
            self.assertAlmostEqual(row["centroid_200ms_hz"], 400.0, delta=1.0)
            self.assertLess(row["fraction_above_5000_50ms"], 1e-8)

    def test_first_arrival_is_shared_and_octave_decay_has_units(self):
        pre = 1200
        t = np.arange(2 * SR) / SR
        tone = 10 ** (-40 * t / 20) * np.cos(2 * np.pi * 4000 * t)
        first = np.pad(tone, (pre, 300))
        second = np.pad(tone, (pre + 300, 0))
        pair = np.column_stack((first, second))
        self.assertEqual(detect_onset(pair), pre)
        row = describe(pair[pre:pre + len(tone)])["power_sum"]
        self.assertAlmostEqual(row["decay_4000_db_per_s"], -40.0, delta=0.1)
        self.assertIsNone(row["decay_125_db_per_s"])

    def test_missing_or_outside_measurements_fail_comparison(self):
        def take(centroid, decay):
            return {"metrics": {"left": {"centroid_10ms_hz": centroid, "decay_4000_db_per_s": decay}}}

        refs = [take(1000, -20), take(1400, -30)]
        self.assertFalse(compare(take(1200, -25), refs)["outside_or_missing"])
        self.assertEqual(len(compare(take(600, None), refs)["outside_or_missing"]), 2)
        self.assertTrue(compare(take(1200, None), [take(1100, None), take(1300, None)])["outside_or_missing"])


if __name__ == "__main__":
    unittest.main()
