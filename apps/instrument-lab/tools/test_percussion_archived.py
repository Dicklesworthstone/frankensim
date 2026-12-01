"""Regression checks for grading exported one-shots without the renderer."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from percussion_bench import RANGES, grade_wavs, read_pcm_shot, shot_metrics
from percussion_cases import SAMPLE_RATE, analysis_frames
from percussion_metrics import measure_wav


def write_wav(path, samples, rate=SAMPLE_RATE):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((samples.shape[1], 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(samples.astype("<i2").tobytes())


class ExportedShots(unittest.TestCase):
    def test_stereo_pcm_uses_same_measurements_and_catches_identical_wires(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "shot.wav"
            t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
            x = np.cos(2 * np.pi * 3600 * t) * np.exp(-12 * t) * 16000
            write_wav(wav, np.column_stack((x, -x)))
            frames, samples = read_pcm_shot(wav, "snare")
            self.assertEqual(frames, len(t))
            measured = shot_metrics(samples)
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
