"""Regression checks for grading exported one-shots without the renderer."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np
from scipy.io import wavfile

from percussion_bench import RANGES, convert_pressure_wav, digest, grade_wavs, main, read_pcm_shot, shot_metrics
from percussion_cases import SAMPLE_RATE, analysis_frames
from percussion_metrics import measure_wav


def write_wav(path, samples, rate=SAMPLE_RATE):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((samples.shape[1], 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(samples.astype("<i2").tobytes())


class ExportedShots(unittest.TestCase):
    def test_quiet_take_uses_the_reference_horizon_without_inventing_observations(self):
        """G3. The same take must get the same spectrum and decay on both paths."""
        from percussion_metrics import aligned_recording, describe
        t = np.arange(78409) / SAMPLE_RATE
        tone = np.cos(2 * np.pi * 119.75 * t) * 16000
        shot = np.rint(tone * np.exp(-6 * t)).astype(np.int16)[:, None]
        expected = describe(aligned_recording(shot, analysis_frames("snare")), SAMPLE_RATE)
        result = shot_metrics(shot, "snare")
        self.assertEqual(result["metrics"], expected)
        self.assertEqual(result["quiet_extension_frames"], analysis_frames("snare") - len(t))
        self.assertNotEqual(result["metrics"]["fraction_below_120"],
                            describe(shot, SAMPLE_RATE)["fraction_below_120"])
        ringing = shot_metrics(tone[:, None].astype(np.int16), "snare")
        self.assertEqual(ringing["quiet_extension_frames"], 0)
        self.assertIsNone(ringing["metrics"]["time_to_minus40_s"])
        short = shot_metrics(shot[:24000] * np.exp(-15 * t[:24000, None]), "snare")
        self.assertGreater(short["quiet_extension_frames"], 0)
        self.assertEqual(short["centroid_states"]["centroid_1000ms_hz"], "short")

    def test_pressure_pair_matches_direct_pcm_grading_and_binds_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pressure, pcm = [], []
            t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
            for index, frequency in enumerate((3600, 900)):
                x = np.rint(np.cos(2 * np.pi * frequency * t) * np.exp(-12 * t) * 16000).astype(np.int16)
                samples = np.column_stack((x, -x))
                pressure.append(root / f"pressure-{index}.wav")
                pcm.append(root / f"pcm-{index}.wav")
                wavfile.write(pressure[-1], SAMPLE_RATE, samples.astype(np.float32))
                write_wav(pcm[-1], samples)
            original_hashes = [digest(path) for path in pressure]
            direct = grade_wavs("snare", *pcm, root / "direct")
            converted = grade_wavs("snare", *pressure, root / "converted", pressure_full_scale_pa=32767.0)
            self.assertEqual(converted["audio_verdict"], direct["audio_verdict"])
            self.assertEqual(converted["snare_wire_comparison"], direct["snare_wire_comparison"])
            for index, (expected, shot) in enumerate(zip(direct["shots"], converted["shots"])):
                for field in ("frames", "channels", "sample_rate_hz", "analysis_frames", "metrics",
                              "centroid_states", "errors", "wav_sha256"):
                    self.assertEqual(shot[field], expected[field])
                self.assertEqual(shot["source_file"], str(pressure[index]))
                self.assertEqual(shot["source_sha256"], original_hashes[index])
                self.assertEqual(shot["pressure_full_scale_pa"], 32767.0)
                self.assertEqual(Path(shot["file"]).read_bytes(), pcm[index].read_bytes())
                self.assertFalse(Path(shot["file"] + ".partial").exists())
            self.assertEqual([digest(path) for path in pressure], original_hashes)
            unscaled = grade_wavs("snare", pressure[0], None, root / "unscaled")
            self.assertEqual(unscaled["audio_verdict"], "fail")
            self.assertNotIn("metrics", unscaled["shots"][0])

    def test_pressure_quantization_uses_native_rounding_and_operation_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dtype in (np.float32, np.float64):
                with self.subTest(dtype=dtype):
                    source, output = root / f"{dtype.__name__}.wav", root / f"{dtype.__name__}-pcm.wav"
                    wavfile.write(source, SAMPLE_RATE, np.array([-2.5, -1.5, -0.5, 0, 0.5, 1.5, 2.5], dtype=dtype))
                    convert_pressure_wav(source, output, 32767.0)
                    frames, samples = read_pcm_shot(output, "kick")
                    self.assertEqual(frames, 7)
                    np.testing.assert_array_equal(samples, np.array([[-3], [-2], [-1], [0], [1], [2], [3]]))
            # The first value divides to exactly 0.5 after multiplication;
            # the second divides to just below 1.5. Multiplying by a precomputed
            # 32767/scale factor changes the rounding outcome in both cases.
            for index, (scale, value) in enumerate(((1.1, "0x1.199bccd1333c0p-16"),
                                                     (0.3, "0x1.ccd0666d99a7fp-17"))):
                source, output = root / f"order-{index}.wav", root / f"order-{index}-pcm.wav"
                p = float.fromhex(value)
                wavfile.write(source, SAMPLE_RATE, np.array([[p, -p]], dtype=np.float64))
                convert_pressure_wav(source, output, scale)
                frames, samples = read_pcm_shot(output, "kick")
                self.assertEqual(frames, 1)
                np.testing.assert_array_equal(samples, [[1, -1]])

    def test_pressure_checks_nonfinite_values_and_rounded_rails_in_the_whole_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "pressure.wav"
            horizon = analysis_frames("kick")
            samples = np.full((horizon + 65536 + 480, 2), 0.1, dtype=np.float64)
            for index, (value, message) in enumerate(((np.nan, "nonfinite"), (np.inf, "nonfinite"),
                    (-np.inf, "nonfinite"), (32766.5 / 32767, "full scale"), (-32767.5 / 32767, "full scale"))):
                with self.subTest(value=value):
                    frame = horizon + 1 if index % 2 else len(samples) - 1
                    samples[frame, 1] = value
                    wavfile.write(source, SAMPLE_RATE, samples)
                    samples[frame, 1] = 0.1
                    out = root / f"refused-{index}"
                    report = grade_wavs("kick", source, None, out, pressure_full_scale_pa=1.0)
                    self.assertEqual(report["audio_verdict"], "fail")
                    self.assertIn(message, report["shots"][0]["errors"][0])
                    self.assertNotIn("metrics", report["shots"][0])
                    self.assertFalse((out / "kick.pcm16.wav").exists())
                    self.assertTrue((out / "kick.pcm16.wav.partial").exists())

    def test_pressure_rejects_wrong_formats_and_truncated_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "pressure.wav"
            for index, (rate, samples) in enumerate(((44100, np.zeros(480, np.float32)),
                    (SAMPLE_RATE, np.zeros((480, 3), np.float32)), (SAMPLE_RATE, np.zeros(480, np.int16)))):
                wavfile.write(source, rate, samples)
                report = grade_wavs("kick", source, None, root / f"format-{index}", pressure_full_scale_pa=1.0)
                self.assertEqual(report["audio_verdict"], "fail")
                self.assertIn("48 kHz float32 or float64", report["shots"][0]["errors"][0])
            wavfile.write(source, SAMPLE_RATE, np.zeros(analysis_frames("kick") + 480, np.float32))
            for index, length in enumerate((source.stat().st_size - 4, 12)):
                with source.open("r+b") as stream:
                    stream.truncate(length)
                report = grade_wavs("kick", source, None, root / f"truncated-{index}", pressure_full_scale_pa=1.0)
                self.assertEqual(report["audio_verdict"], "fail")
                self.assertIn("truncated pressure WAV", report["shots"][0]["errors"][0])
                self.assertNotIn("metrics", report["shots"][0])

    def test_pressure_cli_refuses_render_mode_and_invalid_scales(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            inputs = [["--renderer", "renderer", "--pressure-full-scale-pa=1"]]
            inputs.extend(["--wav", "pressure.wav", f"--pressure-full-scale-pa={scale}"]
                          for scale in ("0", "-1", "nan", "inf"))
            for arguments in inputs:
                with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()) as errors:
                    with patch("sys.argv", ["percussion_bench.py", "--piece", "kick", "--out", str(out), *arguments]):
                        with self.assertRaises(SystemExit) as refused:
                            main()
                    self.assertEqual(refused.exception.code, 2)
                    self.assertIn("--pressure-full-scale-pa", errors.getvalue())
                    self.assertFalse(out.exists())

    def test_stereo_pcm_uses_same_measurements_and_catches_identical_wires(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "shot.wav"
            t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
            # PCM16 rounds the faster decay to zero before the late window.
            tone = np.cos(2 * np.pi * 3600 * t) * 16000
            fast = tone * np.exp(-12 * t)
            cut = np.column_stack((fast, -fast)).astype(np.int16)
            self.assertEqual(shot_metrics(cut)["centroid_states"]["centroid_1000ms_hz"], "short")
            x = tone * np.exp(-8 * t)
            write_wav(wav, np.column_stack((x, -x)))
            frames, samples = read_pcm_shot(wav, "snare")
            self.assertEqual(frames, len(t))
            measured = shot_metrics(samples)
            self.assertEqual(measured["centroid_states"]["centroid_1000ms_hz"], "quiet")
            self.assertEqual(measured["metrics"], measure_wav(wav))

            # Use exact single-hit measurements to isolate the cross-file verdict.
            ref = json.loads(RANGES.read_text())
            for piece in ("snare", "snare-off"):
                spec = ref["pieces"][piece]
                spec["ranges"] = {k: [v, v] for k, v in measured["metrics"].items() if v is not None}
                spec["unavailable"] = {k: "quiet" for k, v in measured["metrics"].items() if v is None}
            ranges = root / "ranges.json"
            ranges.write_text(json.dumps(ref))
            with patch("percussion_bench.RANGES", ranges):
                single = grade_wavs("snare", wav, None, root / "single")
                self.assertEqual(single["audio_verdict"], "pass")
                self.assertNotIn("bench_verdict", single)
                paired = grade_wavs("snare", wav, wav, root / "paired")
            self.assertEqual(paired["snare_wire_comparison"]["value"], 0)
            self.assertEqual(paired["audio_verdict"], "fail")
            for shot in paired["shots"]:
                self.assertEqual([e["metric"] for e in shot["errors"]], ["snare_wire_delta"])

    def test_wrong_rate_and_truncated_unmeasured_tail_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "long.wav"
            data = np.ones((analysis_frames("kick") + 480, 1), dtype=np.int16)
            write_wav(wav, data, rate=44100)
            invalid = grade_wavs("kick", wav, None, root / "invalid")
            self.assertIn("48 kHz", invalid["shots"][0]["errors"][0])
            write_wav(wav, data)
            with wav.open("r+b") as stream:
                stream.truncate(wav.stat().st_size - 2)
            truncated = grade_wavs("kick", wav, None, root / "truncated")
            self.assertEqual(truncated["audio_verdict"], "fail")
            self.assertIn("truncated WAV tail", truncated["shots"][0]["errors"])

    def test_pcm_headroom_is_checked_in_both_channels_and_the_whole_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "headroom.wav"
            horizon = analysis_frames("kick")
            # Even the first unanalysed tail chunk must be scanned; examining
            # only the final frame would miss this saturated sample.
            data = np.tile(np.array([-32767, 32766], dtype=np.int16), (horizon + 65536 + 480, 1))
            write_wav(wav, data)
            frames, samples = read_pcm_shot(wav, "kick", frames=len(data), channels=2)
            self.assertEqual(frames, len(data))
            np.testing.assert_array_equal(samples, data[:horizon])

            for frame in (0, horizon + 1, len(data) - 1):
                for channel in (0, 1):
                    for rail in (-32768, 32767):
                        with self.subTest(frame=frame, channel=channel, rail=rail):
                            original = data[frame, channel]
                            data[frame, channel] = rail
                            write_wav(wav, data)
                            data[frame, channel] = original
                            with self.assertRaisesRegex(ValueError, "PCM reaches full scale"):
                                read_pcm_shot(wav, "kick")

            report = grade_wavs("kick", wav, None, root / "check")
            self.assertEqual(report["audio_verdict"], "fail")
            self.assertEqual(report["shots"][0]["errors"],
                             ["PCM reaches full scale; clipping cannot be excluded"])
            self.assertNotIn("metrics", report["shots"][0])


if __name__ == "__main__":
    unittest.main()
