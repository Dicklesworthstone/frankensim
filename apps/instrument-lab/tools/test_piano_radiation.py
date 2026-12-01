"""Run with: uv run --with numpy --with pillow python -m unittest discover -s tools -p test_piano_radiation.py"""
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from piano_radiation import SR, compare, describe, detect_onset, main, measure
from verisim import load, read_wav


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


class NativeRateRadiationTest(unittest.TestCase):
    """G3: the same physical signal has the same descriptors on different clocks."""

    def test_transient_windows_and_energy_shares_use_physical_time(self):
        for rate in (44100, 48000, 96000):
            with self.subTest(rate=rate):
                t = np.arange(rate) / rate
                signal = np.sin(2 * np.pi * 400 * t) + (t < 0.03) * np.sin(2 * np.pi * 6000 * t)
                audio = np.column_stack((signal, -signal))
                result = describe(audio, rate, max_frequency_hz=22050)
                for row in result.values():
                    self.assertAlmostEqual(row["centroid_10ms_hz"], 3200, delta=1)
                    self.assertAlmostEqual(row["fraction_above_5000_10ms"], 0.5, delta=1e-4)
                    self.assertAlmostEqual(row["centroid_200ms_hz"], 400, delta=1)
                    self.assertLess(row["fraction_above_5000_50ms"], 1e-8)
                if rate == SR:
                    self.assertEqual(describe(audio), describe(audio, SR, max_frequency_hz=SR / 2))

    def test_onset_and_octave_decay_have_rate_independent_units(self):
        for rate in (44100, 48000, 96000):
            with self.subTest(rate=rate):
                pre, delay = round(0.025 * rate), round(0.00625 * rate)
                t = np.arange(2 * rate) / rate
                tone = 10 ** (-40 * t / 20) * np.cos(2 * np.pi * 4000 * t)
                audio = np.column_stack((np.pad(tone, (pre, delay)), np.pad(tone, (pre + delay, 0))))
                self.assertAlmostEqual(detect_onset(audio, rate) / rate, 0.025, delta=0.0005)
                row = describe(audio[pre:pre + len(tone)], rate)["power_sum"]
                self.assertAlmostEqual(row["decay_4000_db_per_s"], -40, delta=0.1)
                self.assertIsNone(row["decay_125_db_per_s"])

    def test_shared_band_excludes_unavailable_energy_and_partial_octaves(self):
        def tones(rate, ultrasonic=False):
            t = np.arange(rate) / rate
            x = np.sin(2 * np.pi * 400 * t) + np.sin(2 * np.pi * 6000 * t)
            if ultrasonic:
                x += 3 * np.sin(2 * np.pi * 30000 * t)
            return x[:, None]

        ref = describe(tones(44100), 44100)["power_sum"]
        full = describe(tones(96000, True), 96000)["power_sum"]
        common = describe(tones(96000, True), 96000, max_frequency_hz=22050)["power_sum"]
        self.assertGreater(full["centroid_10ms_hz"], 24000)
        for key in ("centroid_10ms_hz", "centroid_200ms_hz", "fraction_above_5000_total"):
            self.assertAlmostEqual(common[key], ref[key], delta=0.001)
        self.assertAlmostEqual(common["fraction_above_5000_total"], 0.5, delta=1e-10)
        t = np.arange(2 * SR) / SR
        decay = 10 ** (-40 * t / 20) * (np.cos(2 * np.pi * 4000 * t) + np.cos(2 * np.pi * 8000 * t))
        full = describe(decay[:, None])["mono"]
        limited = describe(decay[:, None], max_frequency_hz=6000)["mono"]
        self.assertAlmostEqual(full["decay_8000_db_per_s"], -40, delta=0.1)
        self.assertIsNone(limited["decay_8000_db_per_s"])
        self.assertAlmostEqual(limited["decay_4000_db_per_s"], -40, delta=0.1)

    def test_native_reader_measurement_and_standalone_common_band(self):
        scratch = Path(__file__).resolve().parents[3] / "target" / "piano-radiation-tests"
        scratch.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=scratch))  # retain tiny fixtures for inspection
        paths = []
        for rate in (44100, 48000, 96000):
            t = np.arange(round(0.75 * rate)) / rate
            tone = np.where(t >= 0.1, np.sin(2 * np.pi * 400 * (t - 0.1)), 0)
            audio = np.column_stack((tone, -tone)).astype("<f4")
            fmt = struct.pack("<HHIIHH", 3, 2, rate, rate * 8, 8, 32)
            body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
            body += b"data" + struct.pack("<I", audio.nbytes) + audio.tobytes()
            path = root / f"tone-{rate}.wav"
            path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
            paths.append(path)
            actual_rate, actual_audio = read_wav(path, channel=slice(None))
            self.assertEqual(actual_rate, rate)
            np.testing.assert_array_equal(actual_audio, audio.astype(np.float64))
            if rate == SR:
                np.testing.assert_array_equal(load(path), actual_audio[:, 0])
            else:
                with self.assertRaises(AssertionError):
                    load(path)  # Other scorecard consumers keep their 48 kHz contract.
            result = measure(path, 0.4, 100, max_frequency_hz=12000)
            self.assertEqual(result["sample_rate_hz"], rate)
            self.assertEqual(result["onset_sample"], round(0.1 * rate))
            self.assertEqual(result["duration_samples"], round(0.4 * rate))
            self.assertEqual(result["duration_seconds"], 0.4)
            self.assertEqual(result["analysis_band_hz"], [0, 12000])
            self.assertAlmostEqual(result["metrics"]["power_sum"]["centroid_10ms_hz"], 400, delta=1)
        stdout = io.StringIO()
        argv = ["piano_radiation.py", str(paths[2]), "--reference", str(paths[0]),
                "--duration", "0.4", "--onsets-ms", "100", "100"]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout):
            self.assertEqual(main(), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["format"], "piano-radiation-v2")
        self.assertEqual(report["sample_rates_hz"], [96000, 44100])
        self.assertEqual(report["analysis_band_hz"], [0, 22050])
        self.assertEqual(report["candidate"]["duration_samples"], 38400)
        self.assertEqual(report["references"][0]["duration_samples"], 17640)

    def test_unresolved_rates_and_invalid_spectral_ceilings_refuse(self):
        audio = np.ones((SR, 1))
        for rate in (0, 22050, 48000.0):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "at least 24000"):
                describe(audio, rate)
        for ceiling in (0, -1, float("nan"), 24001):
            with self.subTest(ceiling=ceiling), self.assertRaisesRegex(ValueError, "Nyquist"):
                describe(audio, max_frequency_hz=ceiling)


if __name__ == "__main__":
    unittest.main()
