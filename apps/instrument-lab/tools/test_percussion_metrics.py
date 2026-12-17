"""Run with python -m unittest discover -s apps/instrument-lab/tools -p test_percussion_metrics.py."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import wavfile

from percussion_metrics import describe, measure_wav


class PercussionMetricsTests(unittest.TestCase):
    def test_octave_falls_reject_kick_leakage_and_keep_delayed_energy(self):
        """G1/G3. A 20 dB amplitude drop of exp(-t/tau) takes tau * ln(10)."""
        import kitgrade
        t = np.arange(2 * kitgrade.SR) / kitgrade.SR
        bass = np.sin(2 * np.pi * 44 * t) * np.exp(-t / .55)
        for i, fc in enumerate(kitgrade.OCT[1:8]):
            tone = np.sin(2 * np.pi * fc * t) * np.exp(-t / .12)
            decay = kitgrade.decay_ms(tone)
            self.assertAlmostEqual(decay[i], 120 * np.log(10), delta=10)
            self.assertEqual(sum(ms is not None for ms in decay), 1)
            if fc == 125:
                self.assertEqual(kitgrade.decay_ms(bass + .1 * tone)[0], decay[i])
        for onset in (.6, 1.6):
            late = np.where(t >= onset, .3 * np.sin(2 * np.pi * 4000 * t) * np.exp(-(t - onset) / .1), 0)
            self.assertAlmostEqual(kitgrade.decay_ms(bass + late)[5], 100 * np.log(10), delta=10)

    def test_zero_padding_does_not_measure_the_gate_or_the_filter_ring_down(self):
        """G3. Cut, slowly decaying and short impulse inputs have no observed tail."""
        import kitgrade
        sr = 48000
        t = np.arange(2 * sr) / sr
        tone = np.cos(2 * np.pi * 1000 * t)
        for x in (np.where(t < .25, tone, 0), np.where(t < .25, tone * 10**(-t), 0),
                  np.where(t < .005, tone, 0)):
            d = describe(x, sr)
            for key, value in d.items():
                if key.startswith(("edt_", "t20_")) or key == "time_to_minus40_s":
                    self.assertIsNone(value, key)
            self.assertEqual(kitgrade.decay_ms(x), [None] * 7)
        ringing = tone * 10**(-3*t)
        times = kitgrade.decay_ms(ringing)
        self.assertAlmostEqual(times[3], 1000 / 3, delta=10)
        self.assertEqual(sum(d is not None for d in times), 1)
        self.assertIsNone(kitgrade.log_decay_gap(times, [None] * 7))
        # A zero channel cannot censor another microphone or a later strike.
        stereo = np.column_stack((np.zeros_like(t), ringing))
        self.assertAlmostEqual(describe(stereo, sr)["t20_1000_s"], 1, delta=.01)
        stereo[sr // 2:sr, :] = 0
        stereo[sr:, 0] = tone[sr:]
        states = {}
        self.assertIsNone(describe(stereo, sr, centroid_states=states)["time_to_minus40_s"])
        self.assertEqual(states["centroid_1000ms_hz"], "observed")
        # A partly captured window cannot use a digital cut as its second half.
        stereo[sr:, :] = 0
        stereo[sr // 2:sr, 1] = tone[sr // 2:sr]
        describe(stereo, sr, centroid_states=states)
        self.assertEqual(states["centroid_1000ms_hz"], "short")

    def test_quiet_extension_cannot_supply_a_missing_octave_fit(self):
        """G3. The high tone is quiet relative to the drum but never decays."""
        sr = 48000
        t = np.arange(sr // 2) / sr
        drum = np.sin(2 * np.pi * 125 * t) * 10 ** (-8 * t)
        hit = drum + .002 * np.sin(2 * np.pi * 4000 * t)
        for audio in (hit, np.pad(hit, (0, sr))):
            d = describe(audio, sr)
            for method in ("edt", "t20"):
                self.assertIsNone(d[f"{method}_4000_s"])
                self.assertAlmostEqual(d[f"{method}_125_s"], 60 / 160, delta=.005)

    def test_centroid_and_click_follow_onset_in_antiphase_stereo(self):
        sr = 44100
        t = np.arange(round(1.2 * sr)) / sr
        # Separate frequencies in the four analysis windows.
        f = np.select([t < .030, t < .100, t < .500], [6200, 3400, 80], default=800)
        x = np.pad(np.cos(2 * np.pi * f * t), (sr // 4, 0))
        for gain in [1.0, 0.1]:
            d = describe(np.column_stack((gain * x, -gain * x)), sr)
            for ms, hz in ((10, 6200), (50, 3400), (200, 80), (1000, 800)):
                self.assertAlmostEqual(d[f"centroid_{ms}ms_hz"], hz, delta=2)
            self.assertGreater(d["first_10ms_fraction_above_5000"], 0.99)
            self.assertAlmostEqual(d["fraction_below_120"], 0.4 / 1.2, delta=0.005)
            self.assertAlmostEqual(d["fraction_above_5000"], 0.03 / 1.2, delta=0.005)
            self.assertAlmostEqual(d["fraction_3000_10000"], 0.1 / 1.2, delta=0.005)
            self.assertAlmostEqual(d["first_10ms_above_5000_fraction_of_total"], 0.01 / 1.2, delta=0.001)

    def test_attack_ten_to_ninety_and_silent_late_windows(self):
        sr = 48000
        t = np.arange(sr // 2) / sr
        # A linear 50 ms amplitude ramp: the 10-90% rise occupies 40 ms.
        x = np.minimum(1.0, t / .050) * np.cos(2 * np.pi * 8000 * t)
        d = describe(x, sr)
        self.assertAlmostEqual(d["attack_ms"], 40, delta=0.2)
        self.assertIsNone(d["centroid_1000ms_hz"])
        self.assertIsNone(d["t20_8000_s"])
        self.assertIsNone(d["time_to_minus40_s"])

    def test_near_silent_tail_is_not_a_centroid_observation(self):
        sr = 48000
        t = np.arange(2 * sr) / sr
        tone = np.cos(2 * np.pi * 4000 * t)
        x = np.where(t < 0.5, tone, tone * 0.001)
        d = describe(x, sr)
        self.assertIsNone(d["centroid_1000ms_hz"])
        self.assertAlmostEqual(d["centroid_200ms_hz"], 4000, delta=1)

    def test_full_tail_decay_beyond_spectral_horizon(self):
        sr = 32000
        t = np.arange(5 * sr) / sr
        x = 10 ** (-15 * t / 20) * np.cos(2 * np.pi * 2000 * t)
        d = describe(x, sr)
        self.assertAlmostEqual(d["time_to_minus40_s"], 40 / 15, delta=.012)
        for key in ("edt_2000_s", "t20_2000_s"):
            self.assertAlmostEqual(d[key], 60 / 15, delta=.01)
        y = x.copy()
        y[2 * sr:] += np.cos(2 * np.pi * 8000 * t[2 * sr:])
        long_tail = describe(y, sr)
        self.assertAlmostEqual(d["fraction_above_5000"], long_tail["fraction_above_5000"], places=10)
        self.assertIsNone(long_tail["time_to_minus40_s"])

    def test_invalid_and_truncated_inputs(self):
        sr = 48000
        for x in (np.zeros(sr), np.repeat(float("nan"), sr), np.ones(sr), [0., 1.]):
            with self.assertRaises(ValueError):
                describe(x, sr)
        with self.assertRaises(ValueError):
            describe(np.sin(np.arange(12000)), 12000)
        with self.assertRaises(ValueError):
            describe(np.r_[np.zeros(sr), 1.0], sr)

    def test_decay_observes_incomplete_final_frame(self):
        sr = 48000
        t = np.arange(round(1.006 * sr)) / sr
        tone = np.cos(2 * np.pi * 2000 * t)
        x = 10 ** (-60 * t / 20) * tone
        self.assertAlmostEqual(describe(x, sr)["time_to_minus40_s"], 40 / 60, delta=.012)
        # The last six milliseconds must invalidate sustained decay even
        # though they do not fill another 10 ms analysis frame.
        x[sr:] = tone[sr:]
        self.assertIsNone(describe(x, sr)["time_to_minus40_s"])
        # Conversely, six quiet milliseconds alone do not prove decay.
        tone[sr:] = 0
        self.assertIsNone(describe(tone, sr)["time_to_minus40_s"])

    def test_pcm_and_float_wav_use_identical_analysis(self):
        sr = 48000
        t = np.arange(sr // 2) / sr
        pcm = np.asarray(np.sin(2 * np.pi * 4000 * t) * 20000, dtype=np.int16)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "shot.wav"
            wavfile.write(path, sr, pcm)
            expected = measure_wav(path)
            wavfile.write(path, sr, pcm.astype(np.float32) / 32768)
            self.assertEqual(measure_wav(path), expected)
            json.dumps(expected, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
