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
    def test_pair_bound_at_render_time(self) -> None:
        # A legacy recipe or a family name cannot identify the executable that made the WAV.
        pair = dict(ours=dict(recipe="bar_strike demonstration", git_sha="cb0604b3ef"), real={})
        def export():
            return gl.ledger_row_from_pair("xylophone", "B4", pair, split="tuned",
                                           variant_status="kept", variant_id="current", graded_utc="2026-12-11T00:00:00Z")
        row = export()
        self.assertEqual((row["binary_id"], row["description_hash"], row["card_hashes"]),
                         ("unrecorded", "unrecorded", {}))
        self.assertNotIn("raw_wav_sha256", row)
        pair["ours"].update(raw_wav_sha256="a"*64)
        self.assertEqual(export()["raw_wav_sha256"], "a"*64)

    def test_split_extension_keeps_unseen_groups(self) -> None:
        prior = dict(tuned=["D2"], held_out=[], predeclared_future_held_out=["Eb2", "Db4"])
        self.assertEqual(gl.extend_frozen_split(["C3", "D2", "Eb2"], prior),
                         (["D2", "C3"], ["Eb2"], ["Db4"]))
        prior = dict(tuned=["D2", "C3"], held_out=["Eb2"], predeclared_future_held_out=["Db4"])
        notes = ["Db4", "Eb2", "D2", "C3", "G2"]
        for order in (notes, notes[::-1]):
            self.assertEqual(gl.extend_frozen_split(order, prior), (["D2", "G2", "C3"], ["Eb2", "Db4"], []))
        with self.assertRaises(ValueError):
            gl.extend_frozen_split(["C3", "Eb2"], prior)
        with self.assertRaises(ValueError):
            gl.extend_frozen_split(notes, dict(prior, predeclared_future_held_out=["D2"]))

        original = dict(family="voice", note_id="C4-u", split="tuned", source_sha256="a"*64,
                        segment_s=[3.0861, 5.1961], reference_id="v1", excerpt_sha256="b"*64)
        shared = dict(original, note_id="C4-u-rigid", split="held_out", reference_id="v2")
        reencoded = dict(shared, excerpt_sha256="c"*64, segment_s=[5.0, 5.3])
        for other in (shared, reencoded, dict(shared, source_sha256="d"*64)):
            self.assertEqual(gl.shared_references([original, other]), {("voice", "C4-u-rigid")})
        self.assertFalse(gl.shared_references([original, dict(reencoded, segment_s=[5.1961, 6.2])]))
        rows = [original, shared, dict(reencoded, take_id="same"), dict(reencoded, note_id="D4", take_id="same",
                source_sha256="e"*64, excerpt_sha256="f"*64, segment_s=[6, 7]), dict(shared, note_id="legacy")]
        self.assertEqual(gl.exclude_exposed_additions(rows, {"voice": {"held_out": ["legacy"]}}),
                         {("voice", "legacy")})
        self.assertEqual([r["split"] for r in rows], ["tuned"] * 4 + ["held_out"])

    def test_close_requires_applicable_strict_evidence(self) -> None:
        self.assertEqual(site_build.tally([dict(gap=0, not_applicable="unvoiced")])["measures"], 0)
        self.assertEqual(gl.badge_from_counts(1, 1, 0, 0, 0), "ungraded")
        self.assertEqual(gl.badge_from_counts(1, 2, 0, 1, 0, 1), "ungraded")
        self.assertEqual(gl.badge_from_counts(1, 1, 0, 1, 0), "close")
        for missing in (0, 1):
            pair = dict(kind="graded", tally=dict(loose=dict(inside=2, outside=0),
                                                  strict=dict(inside=2-missing, outside=0, no_ruler=missing)))
            self.assertEqual(site_build.judge([pair], None)["badge"], "ungraded" if missing else "close")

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

        # Also check reproduction against the newest local mirror pair.json when available.
        mirrors_root = Path.home() / ".local" / "share" / "instrument-explorer"
        mirrors = sorted(p for p in mirrors_root.glob("mirror-*") if (p / "analysis").is_dir())
        mirror = mirrors[-1] if mirrors else mirrors_root / "mirror-20261124T1535Z"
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

    def test_append_or_supersede_preserves_unique_kept_row_and_dropped_trials(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ledger_file = tmp_dir / "ledger.jsonl"
            splits_file = tmp_dir / "splits.json"
            splits_file.write_text(
                json.dumps(
                    {
                        "schema": gl.SPLITS_SCHEMA,
                        "min_held_out_fraction": 0.25,
                        "families": {
                            "demo": {
                                "graded_note_count": 2,
                                "tuned": ["C4"],
                                "held_out": ["G4"],
                                "predeclared_future_held_out": [],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            sample = next(r for r in self.rows if r["variant_status"] == "kept")
            row_c4_v1 = {**sample, "family": "demo", "note_id": "C4", "note": "C4", "split": "tuned",
                         "variant_status": "kept", "variant_id": "current", "row_id": "demo/C4/current",
                         "graded_utc": "2026-11-24T00:00:00Z"}
            row_g4_v1 = {**sample, "family": "demo", "note_id": "G4", "note": "G4", "split": "held_out",
                         "variant_status": "kept", "variant_id": "current", "row_id": "demo/G4/current",
                         "graded_utc": "2026-11-24T00:00:00Z"}
            row_c4_drop = {**row_c4_v1, "variant_status": "dropped", "variant_id": "dropped-trial1",
                           "row_id": "demo/C4/dropped-trial1", "graded_utc": "2026-11-25T00:00:00Z"}
            row_c4_v2 = {**row_c4_v1, "variant_status": "kept", "variant_id": "current",
                         "row_id": "demo/C4/current", "graded_utc": "2026-11-25T01:00:00Z"}

            gl.append_or_supersede_row(ledger_file, row_c4_v1)
            gl.append_or_supersede_row(ledger_file, row_g4_v1)
            future = tmp_dir / "prospective.jsonl"
            gl.append_or_supersede_row(future, dict(row_c4_v1, take_id="shared"))
            for _ in range(2):
                alias = gl.append_or_supersede_row(future, dict(row_g4_v1, take_id="shared"), prospective=True)
                self.assertEqual(alias["split"], "tuned")
            gl.append_or_supersede_row(ledger_file, row_c4_drop)
            gl.append_or_supersede_row(ledger_file, row_c4_v2)

            self.assertEqual(gl.verify_files(ledger_file, splits_file), [])
            loaded = [json.loads(l) for l in ledger_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(loaded), 4)
            summary = gl.summarize_ledger(loaded)["demo"]
            self.assertEqual(summary["variants_kept"], 2)
            self.assertEqual(summary["variants_superseded"], 1)
            self.assertEqual(summary["variants_dropped"], 1)


if __name__ == "__main__":
    unittest.main()
