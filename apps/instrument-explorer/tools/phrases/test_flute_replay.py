"""G3 pressure and phase checks for the two PF-661 exterior replays."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phrasekit import SR, flute_partials  # noqa: E402


class FlutePartials(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.table = Path(tmp.name) / "harmonics.tsv"
        self.rows = (
            "frankensim-aperture-harmonics-v1\n"
            "# body test, receivers three, flows test.flows, bind bind.tsv\n"
            "# window_s 0.01 0.11; exp(-i w t)\n"
            "flow\t1\t1000\tmouth\t1\t0\nflow\t1\t1000\tfoot\t1\t0\n"
            "contribution\t1\t1000\toverhead\tmouth\t3\t0\n"
            f"contribution\t1\t1000\toverhead\tfoot\t2\t{math.pi}\n"
            "pressure\t1\t1000\toverhead\t1\t0\n"
        )
        # A physical quarter-cycle lag and two unequal numerical filter delays.
        n = np.arange(SR // 8)
        self.audio = {"overhead": (np.cos(2 * np.pi * 1000 * (n - 3) / SR),
                                   0.5 * np.sin(2 * np.pi * 1000 * (n - 19) / SR))}

    def read(self, rows):
        self.table.write_text(rows)
        return flute_partials(self.table, "test.flows", self.audio, [3, 19])[1]["overhead"][0]

    def test_preserves_physical_delay_and_cancellation(self):
        row = self.read(self.rows)
        self.assertAlmostEqual(row["baffle_pa"], 1 / math.sqrt(2), places=7)
        self.assertAlmostEqual(row["shell_pa"], 0.5 / math.sqrt(2), places=7)
        self.assertAlmostEqual(row["phase_deg"], 90, places=4)
        self.assertAlmostEqual(row["cancellation_db"], 20 * math.log10(1 / 5))

    def test_refuses_mismatched_or_unresolved_contributions(self):
        for before, after, reason in (
            ("test.flows", "other.flows", "signed flows"),
            ("1000", "3000", "out-of-band"),
            ("0.11;", "0.125;", "outside replay"),
            ("overhead\tfoot", "head\tfoot", "incomplete"),
            (str(math.pi), "0", "do not reconstruct"),
        ):
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                self.read(self.rows.replace(before, after))


if __name__ == "__main__":
    unittest.main()
