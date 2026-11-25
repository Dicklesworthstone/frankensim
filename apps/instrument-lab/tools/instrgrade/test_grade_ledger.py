"""Tests for the committed instrument grade ledger, held-out splits, grader
reproduction, and Instrument Explorer site integration
(bead frankensim-rc-1109-root-3gc12.12.4).

Runs with plain stdlib Python:
    python3 -m unittest discover -s apps/instrument-lab/tools/instrgrade -p 'test_grade_ledger.py' -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "apps" / "instrument-explorer" / "tools"))

import grade_ledger as gl  # noqa: E402
import build as site_build  # noqa: E402


class GradeLedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger_path = REPO / "data" / "instruments" / "grade-ledger.jsonl"
        cls.splits_path = REPO / "data" / "instruments" / "held-out-notes.json"
        cls.rows = [
            json.loads(line)
            for line in cls.ledger_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.splits = json.loads(cls.splits_path.read_text(encoding="utf-8"))

    def test_committed_ledger_and_splits_pass_full_schema_validation(self) -> None:
        errors = gl.verify_files(self.ledger_path, self.splits_path)
        self.assertEqual(errors, [], f"unexpected ledger validation errors: {errors[:5]}")
        self.assertGreaterEqual(len(self.rows), 2000)
        self.assertGreaterEqual(len(self.splits["families"]), 25)

    def test_every_multi_note_family_holds_out_at_least_one_quarter_spread_across_range(self) -> None:
        for fam, spec in self.splits["families"].items():
            tuned = set(spec["tuned"])
            held = set(spec["held_out"])
            self.assertFalse(tuned & held, f"{fam}: overlapping tuned & held_out")
            total = len(tuned) + len(held)
            self.assertEqual(total, spec["graded_note_count"])
            if total >= 2:
                self.assertGreaterEqual(
                    len(held) / total,
                    gl.MIN_HELD_OUT_FRACTION,
                    f"{fam}: held-out fraction {len(held)}/{total} < 0.25",
                )

    def test_grader_reproduces_committed_row_from_pair_inputs(self) -> None:
        # Take the first kept row from the committed ledger, reconstruct its raw
        # pair.json metric payload, and assert ledger_row_from_pair reproduces it exactly.
        target = next(r for r in self.rows if r["variant_status"] == "kept" and r["split"] == "held_out")
        raw_pair = {
            "schema": "frankensim.instrument-pair.v1",
            "family": target["family"],
            "note": target["note"],
            "dynamic": target["dynamic"],
            "ours": {
                "git_sha": target["commit"],
                "rendered_utc": target["rendered_utc"],
                "recipe": "",
            },
            "real": {"reference_id": target["reference_id"]},
            "decompose": {
                "version": target["grader_version"].split("/")[0],
                "grader": target["grader_version"].split("/")[1],
            },
            "metrics": [
                {
                    "id": m["id"],
                    "unit": m["unit"],
                    "gap": m["gap"],
                    "ruler": [{"label": f"r{i}", "value": v} for i, v in enumerate(m["ruler_values"])],
                    "ruler_strict": [
                        {"label": f"s{i}", "value": v} for i, v in enumerate(m["ruler_strict_values"])
                    ],
                    **({"not_applicable": m["not_applicable"]} if m.get("not_applicable") else {}),
                }
                for m in target["measures"]
            ],
        }
        reproduced = gl.ledger_row_from_pair(
            target["family"],
            target["note_id"],
            raw_pair,
            split=target["split"],
            variant_status=target["variant_status"],
            variant_id=target["variant_id"],
            graded_utc=target["graded_utc"],
            description_hash=target["description_hash"],
            card_hashes=target["card_hashes"],
            binary_id=target["binary_id"],
        )
        self.assertEqual(reproduced, target)

        # Also check reproduction against live mirror pair.json when available locally.
        mirror = Path.home() / ".local" / "share" / "instrument-explorer" / "mirror-20261124T1535Z"
        pair_file = mirror / "analysis" / target["family"] / target["note_id"] / "pair.json"
        if pair_file.is_file():
            live_pair = json.loads(pair_file.read_text(encoding="utf-8"))
            desc_hash, card_hashes = gl.hash_family_inputs(REPO, target["family"])
            reproduced_live = gl.ledger_row_from_pair(
                target["family"],
                target["note_id"],
                live_pair,
                split=target["split"],
                variant_status=target["variant_status"],
                variant_id=target["variant_id"],
                graded_utc=target["graded_utc"],
                description_hash=desc_hash,
                card_hashes=card_hashes,
            )
            self.assertEqual(reproduced_live["tally"], target["tally"])
            self.assertEqual(reproduced_live["measures"], target["measures"])
            self.assertEqual(reproduced_live["commit"], target["commit"])
            self.assertEqual(reproduced_live["grader_version"], target["grader_version"])

    def test_site_builder_computes_family_badges_and_held_out_scores_from_ledger(self) -> None:
        summaries, splits = site_build.load_committed_grade_ledger("WORKTREE")
        self.assertEqual(set(summaries.keys()), set(splits.keys()))
        # Total kept graded notes across site families must equal exact ledger kept count
        # (kit/snare* partitioned onto snare without double counting).
        total_site_kept = sum(s["all"]["notes"] for s in summaries.values())
        total_ledger_kept = sum(1 for r in self.rows if r["variant_status"] == "kept")
        self.assertEqual(total_site_kept, total_ledger_kept)
        total_site_variants = sum(
            s["variants_kept"] + s["variants_superseded"] + s["variants_dropped"]
            for s in summaries.values()
        )
        self.assertEqual(total_site_variants, len(self.rows))
        for fam, summary in summaries.items():
            verdict = site_build.judge([], None, summary)
            self.assertEqual(verdict["source"], "committed-grade-ledger")
            self.assertEqual(verdict["badge"], summary["badge"])
            self.assertEqual(verdict["counts"]["graded"], summary["all"]["notes"])
            self.assertEqual(verdict["counts"]["inside"], summary["all"]["inside"])
            self.assertEqual(verdict["counts"]["outside"], summary["all"]["outside"])
            self.assertEqual(verdict["ledger"]["tuned"], summary["tuned"])
            self.assertEqual(verdict["ledger"]["held_out"], summary["held_out"])


if __name__ == "__main__":
    unittest.main()
