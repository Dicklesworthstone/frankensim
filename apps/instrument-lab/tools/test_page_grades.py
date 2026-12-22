"""G3: a page's grades belong to the engine and the audio they were made from.

    python3 -m unittest apps/instrument-lab/tools/test_page_grades.py
"""
import json
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import page_grades as pg  # noqa: E402

PLAYED = "a" * 64


def session(engine):
    return dict(page="https://frankensim.org/flute/play/", recorded_utc="2026-12-22T00:00:00Z", browser="test", programs={},
                engines={"/flute.wasm": engine}, notes=[dict(note="D4", velocity=80, hold_s=3, file="D4.wav", sha256=PLAYED)])


class PageGradesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.args = Namespace(work=self.dir / "work", library=self.dir, ledger=self.dir / "page-grades.jsonl", notes=None, open_set_aside=None)

    def grade(self, engine, graded_audio=PLAYED):
        def job(work):
            c, root = work
            folder = Path(root) / c["family"] / c["note"]
            folder.mkdir(parents=True, exist_ok=True)
            pair = dict(note=c["note"], dynamic="mf", ours=dict(git_sha=c["git_sha"], raw_wav_sha256=graded_audio), real={},
                        metrics=[dict(id="spec_db", unit="dB", gap=3.0, ruler=[dict(value=2.0)], ruler_strict=[dict(value=2.0)],
                                      inside_loose=False, inside_strict=False),
                                 dict(id="f0_cents", unit="cents", gap=1.0, real=294.0, ours=293.8, ruler=[dict(value=2.0)],
                                      ruler_strict=[dict(value=2.0)], inside_loose=True, inside_strict=True)])
            (folder / "pair.json").write_text(json.dumps(pair))
            return dict(ok=True)

        grader = types.SimpleNamespace(_init=lambda *a: None, _batch_job=job)
        with mock.patch.dict(sys.modules, decompose=grader), mock.patch.object(pg, "record", return_value=session(engine)):
            return pg.grade("flute", self.args)

    def check(self, engine):
        with mock.patch.object(pg, "record", return_value=session(engine)):
            return pg.check("flute", self.args)

    def test_a_new_engine_makes_the_grades_stale_until_the_page_is_graded_again(self):
        self.assertFalse(self.check("1" * 64))
        self.grade("1" * 64)
        self.assertTrue(self.check("1" * 64))
        self.assertFalse(self.check("2" * 64))
        self.grade("2" * 64)
        self.assertTrue(self.check("2" * 64))
        rows = pg.rows_of(self.args.ledger)
        self.assertEqual([r["variant_status"] for r in rows], ["superseded", "kept"])

    def test_audio_that_the_page_did_not_play_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "not what the page played"):
            self.grade("1" * 64, graded_audio="b" * 64)
        self.assertFalse(self.args.ledger.exists())

    def test_committed_grades_are_complete_and_use_no_untouched_note(self):
        splits = json.loads(pg.gl.SPLITS_PATH.read_text())["families"]
        rows = pg.rows_of(pg.LEDGER)
        for name, page in pg.PAGES.items():
            self.assertEqual([r["note"] for r in pg.current(pg.LEDGER, name)], page["notes"])
        for r in rows:
            self.assertEqual(pg.gl.verify_row(r), [], r["row_id"])
            self.assertEqual(r["binary_id"], pg.engine_id(dict(r["page"], page=r["page"]["url"])))
            self.assertGreater(min(r["pitch_hz"].values()), 20.0)
            self.assertEqual(r["summary"], pg.summary(r))
            # The piano's list names the dynamic too: A3-mf is tuned, A3-pp is held out.
            self.assertTrue({r["note"], f"{r['note']}-{r['dynamic']}"} & set(splits[r["family"]]["tuned"]), r["row_id"])


if __name__ == "__main__":
    unittest.main()
