"""Small native-grammar and manifest fixtures; no renderer or acoustic claims."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import piano_workloads as workloads


class PianoWorkloadsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="piano-workloads-tests-", dir="/tmp"))
        self.manifest, self.score = self.root / "workloads.json", self.root / "score.csv"
        self.score.write_bytes(b"# fixed source order\r\nsample,event,key,value\r\n0,note_on,57,2\r\n14399,note_off,57,0\r\n")
        self.document = {"format": "piano-performance-cases-v1", "cases": [{
            "id": "phrase", "performance": "score.csv", "sha256": self.digest(), "sample_rate_hz": 48000,
            "duration_seconds": 0.3, "analysis_duration_seconds": 0.21, "onset_ms": 90}]}

    def digest(self):
        return hashlib.sha256(self.score.read_bytes()).hexdigest()

    def load(self, document=None, score=None):
        document = copy.deepcopy(self.document if document is None else document)
        if score is not None:
            self.score.write_bytes(score.encode("utf-8") if isinstance(score, str) else score)
            document["cases"][0]["sha256"] = self.digest()
        self.manifest.write_text(json.dumps(document))
        return workloads.load_manifest(self.manifest)

    def test_native_controls_same_sample_order_and_exact_bytes_are_preserved(self):
        text = ("# native comments and whitespace\r\n\r\nsample,event,key,value\r\n"
                "0,note_on,21,0.6\r\n0,note_off,21,0\r\n0,sostenuto,0,1\r\n"
                "+1, note_on, 108, +8.0\r\n2,sustain,0,.5\r\n3,silent_key_down,60,0\r\n"
                "4,note_off,60,-0\r\n5,una_corda,0,1\r\n6,jack_staccato,60,200\r\n"
                "7,jack_legato,64,1e2\r\n8,sostenuto,0,0\r\n9,una_corda,0,0\r\n14399,sustain,0,0\r\n")
        result = self.load(score=text)
        original = json.loads(self.manifest.read_text())
        self.assertEqual(result["document"], original)
        self.assertEqual(result["sha256"], hashlib.sha256(self.manifest.read_bytes()).hexdigest())
        self.assertEqual(result["cases"][0]["performance"], self.score.resolve())
        self.assertEqual(self.score.read_bytes(), text.encode("utf-8"))
        result["cases"][0]["id"] = "changed-normalized-copy"
        self.assertEqual(result["document"], original)
        original["cases"][0]["performance"] = str(self.score.resolve())
        # Reusing a score for another analysis interval is legitimate; IDs stay unique.
        original["cases"].append({**original["cases"][0], "id": "whole-phrase", "onset_ms": 0})
        self.assertEqual(len(self.load(original)["cases"]), 2)

    def test_manifest_is_strict_about_identity_clock_and_finite_intervals(self):
        changes = [lambda d: d.update(extra=True), lambda d: d.update(cases=[]),
                   lambda d: d["cases"].append(copy.deepcopy(d["cases"][0])),
                   lambda d: d["cases"][0].update(id="../escape"),
                   lambda d: d["cases"][0].pop("onset_ms"),
                   lambda d: d["cases"][0].update(sample_rate_hz=24000),
                   lambda d: d["cases"][0].update(sample_rate_hz=True),
                   lambda d: d["cases"][0].update(duration_seconds=121),
                   lambda d: d["cases"][0].update(analysis_duration_seconds=0.2),
                   lambda d: d["cases"][0].update(onset_ms=True),
                   lambda d: d["cases"][0].update(onset_ms=-1),
                   lambda d: d["cases"][0].update(onset_ms=1e300),
                   lambda d: d["cases"][0].update(duration_seconds=float("nan"))]
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                document = copy.deepcopy(self.document)
                change(document)
                with self.assertRaises(ValueError):
                    self.load(document)
        self.manifest.write_text(json.dumps(self.document).replace('"onset_ms": 90', '"onset_ms": 0, "onset_ms": 90'))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            workloads.load_manifest(self.manifest)

    def test_native_frame_boundaries_do_not_truncate_events_or_analysis(self):
        self.load()  # The strike precedes this valid tail-only analysis interval.
        for field, value in (("duration_seconds", 0.29998), ("onset_ms", 90.02),
                             ("analysis_duration_seconds", 0.211)):
            with self.subTest(field=field):
                document = copy.deepcopy(self.document)
                document["cases"][0][field] = value
                with self.assertRaises(ValueError):
                    self.load(document)
        for rows in ("0,note_on,57,2\n14400,note_off,57,0", "1,note_on,57,2\n0,note_off,57,0"):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "ordered|horizon"):
                self.load(score="sample,event,key,value\n" + rows)
        document = copy.deepcopy(self.document)
        document["cases"][0].update(duration_seconds=0.29999, analysis_duration_seconds=0.21001)
        self.load(document, score="sample,event,key,value\n0,note_on,57,2\n14399,note_off,57,0\n")

    def test_invalid_native_controls_and_empty_music_are_refused(self):
        invalid = ("0,note_on,20,2", "0,note_on,109,2", "0,note_on,57,0", "0,note_on,57,8.1",
                   "0,note_on,57,nan", "0,note_on,57,1_0", "0,sustain,60,1", "0,sustain,0,1.1",
                   "0,sostenuto,0,0.5", "0,una_corda,0,-1", "0,note_off,57,1",
                   "0,silent_key_down,57,1", "0,jack_legato,57,201", "0,jack_staccato,57,0",
                   "0,unknown,0,0", "0.5,note_on,57,2", "-0,note_on,57,2", '"0",note_on,57,2')
        for row in invalid:
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.load(score="sample,event,key,value\n0,note_on,57,2\n" + row)
        for text in ("", "sample,event,key,value\n", "sample,event,key,value\n0,jack_legato,57,100\n",
                     "sample,event,key, value\n0,note_on,57,2\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.load(score=text)
        with patch.object(workloads, "MAX_EVENTS", 2), self.assertRaisesRegex(ValueError, "event budget"):
            self.load(score="sample,event,key,value\n0,note_on,57,2\n1,note_off,57,0\n2,sustain,0,0\n")

    def test_exact_score_hash_path_and_utf8_are_checked(self):
        self.score.write_bytes(self.score.read_bytes() + b"# changed bytes\n")
        with self.assertRaisesRegex(ValueError, "hash"):
            self.load()
        document = copy.deepcopy(self.document)
        document["cases"][0]["performance"] = "missing.csv"
        with self.assertRaises(OSError):
            self.load(document)
        document["cases"][0].update(performance="score.csv", sha256="F" * 64)
        with self.assertRaisesRegex(ValueError, "lowercase"):
            self.load(document)
        with self.assertRaises(UnicodeDecodeError):
            self.load(score=b"sample,event,key,value\n0,note_on,57,2\n\xff")


if __name__ == "__main__":
    unittest.main()
