"""G3: exercise the published card commands outside the source directory."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parent
DESCRIPTIONS = TOOLS.parents[2] / "data/instruments/descriptions"


class PerformanceCliTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)

    def lower(self, tool, family, *args, refusal=None):
        script = TOOLS / f"{tool}_instrument_description.py"
        source = DESCRIPTIONS / family / "description.tsv"
        result = subprocess.run(
            [sys.executable, "-B", str(script), str(source), *args],
            cwd=self.work, capture_output=True, text=True, timeout=15, check=False,
        )
        if refusal is None:
            self.assertEqual(result.returncode, 0, f"{family} {args}: {result.stderr}")
        else:
            self.assertNotEqual(result.returncode, 0, f"accepted {family} {args}")
            self.assertIn(refusal, result.stderr)
            self.assertEqual(result.stdout, "", "partial card emitted on refusal")
        return result.stdout

    def check_cards(self, tool, family, count):
        expected = {p.name: p.read_bytes() for p in (DESCRIPTIONS / family).glob("*.performance")}
        self.assertEqual(len(expected), count, family)
        self.lower(tool, family, "--lower", "cards")
        cards = self.work / "cards"
        self.assertEqual({p.name for p in cards.iterdir()}, set(expected))
        for name, content in expected.items():
            self.assertEqual((cards / name).read_bytes(), content, name)
        return cards

    def test_cello_export_and_bow_reversal(self):
        cards = self.check_cards("string", "cello", 4)
        args = ("string", "cello", "--note", "A3", "--bow-change-s")
        self.lower(*args, "0.1", refusal="bow change must allow time")
        played = self.lower(*args, "1.25").splitlines()
        rested = self.lower(*args, "1.25", "--rest-first").splitlines()
        original = (cards / "arco-open-A3.performance").read_text().splitlines()
        self.assertEqual(played[:-5], original[:-3], "instrument and initial contact")
        self.assertEqual(played[-5:-3], ["events\t4", original[-2]])
        self.assertEqual(rested, [*original[:-3], "events\t2", *played[-2:]])
        # Stop at 1.25 s without lifting. Reverse at the same force and
        # position, then release at the original time.
        _, _, ramp, _, speed, force, position = original[-2].split("\t")
        self.assertEqual(played[-3], f"event\t1.1e0\t{ramp}\tbow\t0e0\t{force}\t{position}")
        self.assertEqual(played[-2], f"event\t1.25e0\t{ramp}\tbow\t-{speed}\t{force}\t{position}")
        release = original[-1].split("\t")
        release[4] = f"-{speed}"
        self.assertEqual(played[-1], "\t".join(release))

    def test_recorder_export_and_pressure_return(self):
        cards = self.check_cards("flue", "recorder", 14)
        args = ("flue", "recorder", "--return-ramp", "--config")
        self.lower(*args, "recorder-bb1-held", refusal="crescendo")
        ramp = self.lower(*args, "recorder-bb1-crescendo").splitlines()
        source = (cards / "recorder-bb1-crescendo.performance").read_text().splitlines()
        self.assertIn("output 623904 5 1000000", ramp)
        self.assertIn("controls 12998 100000", ramp)
        self.assertEqual(ramp[-5:], [
            "events\t4", *source[-3:-1],
            "event\t6.5e0\t5.998e0\tpressure-pa\t3e0",
            "event\t1.2498e1\t1.05e-2\tpressure-pa\t0e0",
        ])
