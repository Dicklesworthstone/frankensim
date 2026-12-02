"""Synthetic manifest admission tests; no recording authenticity or piano claims."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from piano_takes import load_manifest


class PianoTakesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="piano-takes-tests-", dir="/tmp"))
        self.path = self.root / "takes.json"
        self.document = {
            "format": "piano-matched-takes-v1",
            "setup": {"instrument": "Synthetic fixture", "recording_notes": "Not a recorded piano",
                      "pedal": "up", "held_notes": True,
                      "microphones_m": [[0.2, 0.8, 1.0], [1.2, 0.8, 1.0]]},
            "cases": [{"id": "a3-mf", "note_midi": 57, "hammer_velocity_m_s": 2,
                       "dynamic": "mf", "takes": [self.take("one", value=1), self.take("two", value=2)]}],
        }

    def take(self, identity, *, value=1, rate=24000, channels=2, bits=32, duration=0.3):
        tag = 3 if bits == 32 else 1
        sample = struct.pack("<f", value / 10) if tag == 3 else value.to_bytes(bits // 8, "little", signed=True)
        payload = sample * (round(rate * duration) * channels)
        block = channels * (bits // 8)
        fmt = struct.pack("<HHIIHH", tag, channels, rate, rate * block, block, bits)
        body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
        body += b"data" + struct.pack("<I", len(payload)) + payload
        data = b"RIFF" + struct.pack("<I", len(body)) + body
        path = self.root / f"{identity}.wav"
        path.write_bytes(data)
        return {"id": identity, "path": path.name, "sha256": hashlib.sha256(data).hexdigest(), "onset_ms": 90}

    def load(self, document=None):
        self.path.write_text(json.dumps(self.document if document is None else document))
        return load_manifest(self.path)

    def test_relative_and_absolute_paths_preserve_the_exact_manifest_document(self):
        self.document["cases"][0]["takes"][1]["path"] = str(self.root / "two.wav")
        result = self.load()
        self.assertEqual(result["sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(result["document"], self.document)
        take = result["cases"][0]["takes"][0]
        self.assertEqual(take["path"], (self.root / "one.wav").resolve())
        self.assertEqual(take["wav"]["frames"], 7200)
        self.assertEqual(take["wav"]["channels"], 2)
        take["id"] = "normalized-copy-edited"
        self.assertEqual(result["document"], self.document)

    def test_schema_and_matching_setup_are_explicit(self):
        changes = [lambda d: d.update(unrecognized=True), lambda d: d.pop("setup"),
                   lambda d: d["setup"].update(instrument=" "),
                   lambda d: d["setup"].update(recording_notes=""),
                   lambda d: d["setup"].update(pedal="down"),
                   lambda d: d["setup"].update(held_notes=1),
                   lambda d: d["setup"].update(microphones_m=[[0.2, 0.8, True], [1.2, 0.8, 1.0]]),
                   lambda d: d["setup"]["microphones_m"].reverse(),
                   lambda d: d["cases"][0].update(unknown=True),
                   lambda d: d["cases"][0]["takes"][0].update(unknown=True)]
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                document = copy.deepcopy(self.document)
                change(document)
                with self.assertRaises(ValueError):
                    self.load(document)

    def test_unique_case_take_and_recording_identities_are_required(self):
        changes = [lambda d: d.update(cases=[]), lambda d: d["cases"][0].update(id="../escape"),
                   lambda d: d["cases"][0]["takes"].pop(),
                   lambda d: d["cases"].append(copy.deepcopy(d["cases"][0])),
                   lambda d: d["cases"][0]["takes"][1].update(id="one"),
                   lambda d: d["cases"][0]["takes"][1].update(sha256=d["cases"][0]["takes"][0]["sha256"])]
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                document = copy.deepcopy(self.document)
                change(document)
                with self.assertRaises(ValueError):
                    self.load(document)
        second = copy.deepcopy(self.document["cases"][0])
        second.update(id="c4-mf", note_midi=60)
        for take in second["takes"]:
            take["id"] += "-different-note"
        self.document["cases"].append(second)
        with self.assertRaisesRegex(ValueError, "globally distinct"):
            self.load()  # Changing the case/IDs cannot recycle the same recorded bytes.

    def test_nonfinite_boolean_and_out_of_range_controls_refuse(self):
        for field, values in (("note_midi", (True, 20, 109, 57.0)),
                              ("hammer_velocity_m_s", (True, 0, 8.1, float("nan"), float("inf"))),
                              ("dynamic", ("", None))):
            for value in values:
                with self.subTest(field=field, value=value):
                    document = copy.deepcopy(self.document)
                    document["cases"][0][field] = value
                    with self.assertRaises(ValueError):
                        self.load(document)
        self.path.write_text(json.dumps(self.document).replace('"note_midi": 57', '"note_midi": 60, "note_midi": 57'))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_manifest(self.path)

    def test_recording_hash_layout_and_payload_are_checked(self):
        self.document["cases"][0]["takes"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            self.load()
        for label, kwargs in (("mono", {"channels": 1}), ("low-rate", {"rate": 23999}),
                              ("unsupported", {"bits": 8}), ("short", {"duration": 0.2})):
            with self.subTest(layout=label):
                self.document["cases"][0]["takes"][0] = self.take(label, **kwargs)
                with self.assertRaises(ValueError):
                    self.load()
        take = self.take("truncated")
        path = self.root / take["path"]
        path.write_bytes(path.read_bytes()[:-8])
        take["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.document["cases"][0]["takes"][0] = take
        with self.assertRaisesRegex(ValueError, "RIFF"):
            self.load()

    def test_native_stereo_pcm16_pcm24_and_float32_rates_are_retained(self):
        for bits, rate in ((16, 24000), (24, 44100), (32, 48000)):
            with self.subTest(bits=bits, rate=rate):
                self.document["cases"][0]["takes"] = [self.take(f"{bits}-{value}", bits=bits, rate=rate, value=value)
                                                       for value in (1, 2)]
                takes = self.load()["cases"][0]["takes"]
                self.assertEqual([t["wav"]["sample_rate_hz"] for t in takes], [rate, rate])
                self.assertEqual([t["wav"]["bits"] for t in takes], [bits, bits])

    def test_onset_needs_a_supported_native_post_onset_interval(self):
        self.load()  # 90 ms onset in .3 s leaves exactly .21 s at 24 kHz.
        for onset in (-1, True, float("nan"), 90.1, 300, 1e300):
            with self.subTest(onset=onset):
                self.document["cases"][0]["takes"][0]["onset_ms"] = onset
                with self.assertRaises(ValueError):
                    self.load()


if __name__ == "__main__":
    unittest.main()
