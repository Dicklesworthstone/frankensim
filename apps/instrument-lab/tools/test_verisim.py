"""Focused spectrogram/decay regressions; run with unittest and NumPy/Pillow."""
import unittest

import numpy as np

import verisim as V
import kitgrade as K
from lab_spectrum import spectrogram


class SpectrogramTiming(unittest.TestCase):
    def test_impulses_keep_their_time_including_the_clip_tail(self):
        for time_s in (0.15, 0.55, 0.99):
            with self.subTest(time_s=time_s):
                signal = np.zeros(V.SR)
                sample = round(time_s * V.SR)
                signal[sample] = 1.0
                spectrum = V.spec_db(signal)
                column = int(np.argmax(spectrum.max(axis=0)))
                expected = round(sample / (len(signal) - 1) * 699)
                self.assertLessEqual(abs(column - expected), 1)
                self.assertGreater(spectrum.max(), -1.0, "impulse was omitted")

    def test_short_and_empty_silence_keep_a_finite_image(self):
        for samples in (0, 1, 50, 4000):
            with self.subTest(samples=samples):
                spectrum = V.spec_db(np.zeros(samples))
                self.assertEqual(spectrum.shape, (V.ROWS, 700))
                self.assertTrue(np.isfinite(spectrum).all())

    def test_main_asset_generator_preserves_spectrogram_time(self):
        for sr in (32000, 44100, 48000):
            for time_s in (0.15, 0.55, 0.99):
                with self.subTest(sr=sr, time_s=time_s):
                    signal = np.zeros(sr)
                    sample = round(time_s * sr)
                    signal[sample] = 1
                    spectrum = spectrogram(signal, sr, 700)
                    column = int(np.argmax(spectrum.max(axis=0)))
                    self.assertLessEqual(abs(column - round(sample / (sr - 1) * 699)), 1)
                    self.assertGreater(spectrum.max(), -90, "impulse was omitted")


class OctaveDecay(unittest.TestCase):
    def test_exponential_decay_across_all_reported_octaves(self):
        """G1: amplitude exp(-t/tau) falls 20 dB in tau*ln(10)."""
        t = np.arange(2 * V.SR) / V.SR
        for i, frequency in enumerate(K.OCT[1:8]):
            with self.subTest(frequency=frequency):
                tau = 0.08 + 0.03 * i
                signal = np.sin(2 * np.pi * frequency * t) * np.exp(-t / tau)
                measured = K.decay_ms(signal)[i]
                self.assertIsNotNone(measured)
                self.assertLessEqual(abs(measured - 1000 * tau * np.log(10)), 10)

    def test_slow_out_of_band_fundamental_does_not_set_125hz_decay(self):
        """G3: a strong 44 Hz component cannot set a weak 125 Hz decay."""
        t = np.arange(2 * V.SR) / V.SR
        weak = 0.01 * np.sin(2 * np.pi * 125 * t) * np.exp(-t / 0.12)
        low = np.sin(2 * np.pi * 44 * t) * np.exp(-t / 0.65)
        self.assertLessEqual(abs(K.decay_ms(weak + low)[0] - K.decay_ms(weak)[0]), 10)
        self.assertEqual(K.decay_ms(low), [None] * 7)

    def test_silence_short_input_and_unended_decay(self):
        for samples in (0, 1, 100, V.SR):
            with self.subTest(samples=samples):
                self.assertEqual(K.decay_ms(np.zeros(samples)), [None] * 7)
        t = np.arange(V.SR) / V.SR
        self.assertEqual(K.decay_ms(np.sin(2 * np.pi * 125 * t)), [None] * 7)

    def test_late_band_is_measured_despite_an_early_low_tone(self):
        """G3: delayed energy transfer must not be hidden by an early-only floor."""
        t = np.arange(3 * V.SR) / V.SR
        low = np.sin(2 * np.pi * 125 * t) * np.exp(-t / 0.15)
        def tone(delay):
            u = np.maximum(0, t - delay)
            return (1 - np.exp(-u / 0.02)) * np.exp(-u / 0.2) * np.sin(2 * np.pi * 4000 * t)
        baseline = K.decay_ms(tone(0))[5]
        for delay in (0.6, 1.6):
            with self.subTest(delay=delay):
                measured = K.decay_ms(low + tone(delay))[5]
                self.assertIsNotNone(measured)
                self.assertLessEqual(abs(measured - baseline), 10)
                alone = K.decay_ms(tone(delay))
                self.assertTrue(all(v is None for i, v in enumerate(alone) if i != 5))


if __name__ == "__main__":
    unittest.main()
