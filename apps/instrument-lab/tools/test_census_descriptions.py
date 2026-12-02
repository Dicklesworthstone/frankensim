#!/usr/bin/env python3
"""Unit tests for census_descriptions.py (bead 3gc12.12.2)."""

import json
import pathlib
import tempfile
import unittest

import census_descriptions as cd


class CensusDescriptionsTests(unittest.TestCase):
    def test_synthetic_fixture_counts_cards_schemas_and_shell_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Shared data dir must be excluded from instrument families
            (root / "bars").mkdir()
            (root / "bars" / "loss.tsv").write_text("f\tloss\n")

            # Migrated family: unified description.tsv, zero per-note cards
            (root / "oboe").mkdir()
            (root / "oboe" / "description.tsv").write_text("key\tvalue\tunits\n")

            # Unmigrated family: per-note cards + shell case dispatch
            (root / "guitar").mkdir()
            (root / "guitar" / "g3.material-strings").write_text(
                "frankensim-material-strings-v3\nschedule\nfrankensim-gesture-schedule-v1\n"
            )
            (root / "guitar" / "render.sh").write_text(
                '#!/usr/bin/env bash\ncase "$note" in\n  G3) card=g3 ;;\nesac\n'
            )

            # Bar family: .bar card
            (root / "marimba").mkdir()
            (root / "marimba" / "a3.bar").write_text("frankensim.bar-card.v1\nname\ta3\n")

            census = cd.scan_descriptions(root)
            s = census["summary"]
            self.assertEqual(s["instrument_families"], 3)
            self.assertEqual(s["unified_description_families"], 1)
            self.assertEqual(s["remaining_without_description"], 2)
            self.assertEqual(s["total_per_note_cards"], 2)
            self.assertEqual(s["shell_note_dispatch_scripts"], 1)
            self.assertEqual(s["distinct_card_schemas"], 3)
            self.assertEqual(census["shared_data_dirs"], ["bars"])
            self.assertTrue(census["families"]["oboe"]["has_unified_description"])
            self.assertEqual(census["families"]["guitar"]["shell_note_dispatch_scripts"], ["render.sh"])
            self.assertIn("frankensim.bar-card.v1", census["schemas"])
            self.assertIn("frankensim-material-strings-v3", census["schemas"])

            md = cd.render_markdown(census)
            self.assertIn("| `guitar` | no | 1 | 1 |", md)
            self.assertIn("| `oboe` | yes | 0 | 0 |", md)

    def test_repo_descriptions_census_runs_and_is_json_serializable(self):
        repo_desc = pathlib.Path(__file__).resolve().parents[3] / "data/instruments/descriptions"
        census = cd.scan_descriptions(repo_desc)
        raw = json.dumps(census)
        self.assertGreaterEqual(census["summary"]["instrument_families"], 20)
        self.assertIn("clarinet", census["families"])
        self.assertIn("guitar", census["families"])
        self.assertIn("marimba", census["families"])
        self.assertGreater(len(raw), 100)


if __name__ == "__main__":
    unittest.main()
