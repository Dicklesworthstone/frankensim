"""Checks on the empirical limits consumed offline by the percussion lane."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from calibrate_percussion import RANGES, SOURCES, SPREAD, WIRE, aligned_recording, bounds, calibrated_piece, verified_source
from percussion_cases import PIECES, SAMPLE_RATE
from percussion_metrics import CENTROID_TIMES_MS, OCTAVES, describe


class PercussionReferenceTests(unittest.TestCase):
    def test_all_kit_states_have_pinned_independent_recordings_and_gates(self):
        sources = json.loads(SOURCES.read_text())
        table = json.loads(RANGES.read_text())
        self.assertEqual(set(table["pieces"]), set(PIECES))
        self.assertEqual(set(sources["groups"]), set(PIECES))
        recordings = sources["recordings"]
        self.assertEqual(len(recordings), len({r["sha256"] for r in recordings}))
        for row in recordings:
            self.assertRegex(row["sha256"], r"^[a-f0-9]{64}$")
            self.assertGreater(row["bytes"], 0)
            self.assertIn(row["source"], sources["sources"])
        for piece, limits in table["pieces"].items():
            with self.subTest(piece=piece):
                group = sources["groups"][piece]
                self.assertEqual(group, limits["reference_group"])
                self.assertEqual(limits["recordings"], sum(r["group"] == group for r in recordings))
                expected = {"attack_ms", "fraction_above_5000", "first_10ms_fraction_above_5000",
                            "time_to_minus40_s", "first_10ms_above_5000_fraction_of_total",
                            "fraction_below_120", SPREAD, WIRE}
                expected.update(f"centroid_{ms}ms_hz" for ms in CENTROID_TIMES_MS)
                expected.update(f"{metric}_{hz}_s" for hz in OCTAVES for metric in ("edt", "t20"))
                self.assertEqual(expected, set(limits["ranges"]) | set(limits["unavailable"]))
                self.assertIn(SPREAD, limits["ranges"])
                for lo, hi in limits["ranges"].values():
                    self.assertLessEqual(lo, hi)
                for lo, hi in limits["spread"].values():
                    self.assertGreater(lo, 0)  # An identical repeated waveform must fail.
                    self.assertGreaterEqual(hi, lo)
                self.assertEqual("position" in limits["spread"], piece != "hihat-pedal")
        self.assertGreater(table["snare_wire_delta"][0], 0)

    def test_spreads_compare_one_axis_at_a_time(self):
        shots = [dict(source="virtuosity", position=pos, velocity=vel, take=1, metrics={SPREAD: value})
                 for pos, vel, value in [("center", 20, 0.0), ("center", 80, 0.125),
                                          ("edge", 20, 0.5), ("edge", 80, 0.625)]]
        spread = calibrated_piece("snare", shots)["spread"]
        self.assertEqual(spread["position"], [0.5, 0.5])
        self.assertEqual(spread["velocity"], [0.125, 0.125])

    def test_bad_cached_source_is_refused_and_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / "shot.flac").write_bytes(b"bad")
            row = {"url": "https://example.invalid/shot.flac", "sha256": "0" * 64, "bytes": 3}
            with self.assertRaisesRegex(ValueError, "integrity"):
                verified_source(row, cache, fetch=False)
            self.assertEqual((cache / "shot.flac").read_bytes(), b"bad")

    def test_fetch_identifies_project_and_verifies_bounded_download(self):
        payload = b"recording"
        row = {"url": "https://example.invalid/shot.flac",
               "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
        with tempfile.TemporaryDirectory() as tmp:
            with patch("calibrate_percussion.urllib.request.urlopen") as open_source:
                response = open_source.return_value.__enter__.return_value
                response.read.return_value = payload
                path = verified_source(row, Path(tmp), fetch=True)
            request = open_source.call_args.args[0]
            self.assertEqual(request.full_url, row["url"])
            self.assertEqual(request.get_header("User-agent"),
                             "frankensim-agent (+https://github.com/Dicklesworthstone/frankensim)")
            open_source.assert_called_once_with(request, timeout=90)
            response.read.assert_called_once_with(len(payload) + 1)
            self.assertEqual(path.read_bytes(), payload)

    def test_horizon_preserves_quiet_tails_and_censors_cut_tones(self):
        # A live 400 ms tone stopped by the recorder provides no 1 s centroid
        # observation. A genuinely silent final 50 ms supports a quiet window.
        frames = 2 * SAMPLE_RATE
        t = np.arange(int(0.4 * SAMPLE_RATE)) / SAMPLE_RATE
        ringing = np.int16(10000 * np.sin(2 * np.pi * 1000 * t))
        short = aligned_recording(ringing, frames)
        self.assertEqual(len(short), len(ringing))
        states = {}
        describe(short, SAMPLE_RATE, centroid_states=states)
        self.assertEqual(states["centroid_1000ms_hz"], "short")
        ringing[-SAMPLE_RATE // 20:] = 0
        quiet = aligned_recording(ringing, frames)
        self.assertEqual(len(quiet), frames)
        describe(quiet, SAMPLE_RATE, centroid_states=states)
        self.assertEqual(states["centroid_1000ms_hz"], "quiet")
        self.assertEqual(states["centroid_10ms_hz"], "observed")
        np.testing.assert_array_equal(aligned_recording(quiet, len(short)), ringing)

    def test_rounding_preserves_observed_extrema(self):
        for values in [(0.000000123456789987, 0.1261050123), (-0.123456789, -0.00123456789), (0.0, 1.0)]:
            lo, hi = bounds(values)
            self.assertLessEqual(lo, min(values))
            self.assertGreaterEqual(hi, max(values))


if __name__ == "__main__":
    unittest.main()
