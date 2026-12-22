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
        pair["ours"]["render_record"] = dict(producer="percussion", renderer_sha256="b"*64,
                                             raw_wav_sha256="a"*64, receipt_sha256="c"*64)
        pair["metrics"] = [dict(id="spec_db", gap=2, ruler=[{"value": 1}])]
        pair["audio"] = dict(ours_sha256="d"*64, real_sha256="e"*64)
        bound = export()
        self.assertEqual(bound["binary_id"], "sha256:" + "b"*64)
        self.assertEqual((bound["listening_wav_sha256"], bound["excerpt_sha256"]), ("d"*64, "e"*64))
        self.assertEqual(gl.verify_row(bound), [])
        self.assertTrue(gl.verify_row(dict(bound, binary_id="other")))
        self.assertTrue(gl.verify_row(dict(bound, raw_wav_sha256="d"*64)))
        pair["ours"]["raw_wav_sha256"] = "d"*64
        with self.assertRaisesRegex(ValueError, "raw WAV"):
            export()

    def test_bar_history_preserves_render_time_inputs_after_replacement(self) -> None:
        """G3. Reusing a card name cannot rewrite a prior strike's material data."""
        import tempfile
        note = Path(tempfile.mkdtemp()) / "xylophone/B4"
        prior = note / "superseded/first"
        prior.mkdir(parents=True)
        def save(folder, wood):
            inputs = dict.fromkeys(("card", "wood_youngs_longitudinal", "wood_ratios",
                                    "gas", "mallet_contact", "mallet_properties"), "a"*64)
            inputs["wood_density"] = wood
            rec = dict(producer="bar-strike", bar="B4", renderer_blake3="b"*64, inputs_blake3=inputs,
                       build=dict(fs_instruments="0.0.1", arch="x86_64", os="linux", debug_assertions=True),
                       receipt_sha256="c"*64, raw_wav_sha256=wood, sample_rate_hz=48000, frames=4800,
                       full_scale_pa=2, channels=1, encoding="float32", observer="modal", receiver_m=[0, 0, 1],
                       loss="none (lossless diagnostic)", mallet_speed_m_s=1, mallet_mass_kg=0.01, strike_x_m=0.1)
            pair = dict(family="xylophone", note="B4", real={}, ours=dict(render_record=rec,
                        raw_wav_sha256=wood, input_channel=0, sample_rate=48000), metrics=[dict(id="spec_db", gap=2)])
            (folder / "pair.json").write_text(json.dumps(pair))
            return pair

        first = save(prior, "d"*64)
        current = save(note, "e"*64)
        history = site_build.history_of(note, current)
        self.assertEqual([h["ours"]["render_record"]["inputs_blake3"]["wood_density"] for h in history],
                         ["d"*64, "e"*64])
        fields = dict(split="tuned", variant_status="superseded", variant_id="first", graded_utc="2026-12-13T00:00:00Z")
        row = gl.ledger_row_from_pair("xylophone", "B4", first, **fields)
        self.assertEqual(row["description_hash"], "unrecorded")
        self.assertEqual(row["card_hashes"]["wood_density"], "blake3:" + "d"*64)
        for conflict in (dict(binary_id="guessed"), dict(card_hashes={"wood_density": "e"*64}),
                         dict(description_hash="f"*64)):
            with self.assertRaisesRegex(ValueError, "conflict"):
                gl.ledger_row_from_pair("xylophone", "B4", first, **fields, **conflict)

    def test_piano_history_keeps_the_receivers_and_variants_separate(self) -> None:
        """G3. One executable and one score can produce two different board runs."""
        import tempfile
        note = Path(tempfile.mkdtemp()) / "piano/A3"
        prior = note / "superseded/20261212T123456Z"
        prior.mkdir(parents=True)
        def save(folder, variant, band, digest):
            rec = dict(producer="grand_piano", renderer_sha256="a"*64, performance_sha256="b"*64,
                       receipt_sha256="c"*64, raw_wav_sha256=digest, note_midi=57, channels=2,
                       sample_rate_hz=48000, bits=32, format_tag=3, frames=48000, full_scale_pa=2,
                       microphone_m=[0.2, 0.8, 1.0], hammer_velocity_m_s=2, repeats=[1], variant=variant, source_band_hz=band)
            pair = dict(family="piano", note="A3", ours=dict(render_record=rec, raw_wav_sha256=digest,
                        input_channel=0, sample_rate=48000), real={}, metrics=[dict(id="spec_db", gap=2)])
            (folder / "pair.json").write_text(json.dumps(pair))
            return pair
        first = save(prior, "control", 2400, "d"*64)
        current = save(note, "candidate", 8000, "e"*64)
        history = site_build.history_of(note, current)
        self.assertEqual([s["ours"]["render_record"]["variant"] for s in history], ["control", "candidate"])
        row = gl.ledger_row_from_pair("piano", "A3-mf", first, split="tuned", variant_status="superseded",
                                      variant_id="old", graded_utc="2026-12-12T12:34:56Z")
        self.assertEqual(gl.verify_row(row), [])
        self.assertTrue(gl.verify_row(dict(row, note="A4")))
        for edit in (dict(microphone_m=[1.2, 0.8, 1.0]), dict(full_scale_pa=1), dict(repeats=[1, 1])):
            self.assertTrue(gl.verify_row(dict(row, render_record=dict(row["render_record"], **edit))))
        first["ours"]["input_channel"] = 1
        (prior / "pair.json").write_text(json.dumps(first))
        history = site_build.history_of(note, current)
        self.assertIsNone(history[0]["tally"])
        self.assertIn("receiver", history[0]["refused"])
        self.assertEqual(history[1]["ours"]["raw_wav_sha256"], "e"*64)

    def test_changed_clip_cannot_inherit_a_grade(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            note = root / "analysis/piano/A4"
            note.mkdir(parents=True)
            clip = note / "ours.wav"
            clip.write_bytes(b"a" * 1200)
            pair = dict(ours=dict(raw_wav_sha256="b"*64), real=dict(reference_id="r"),
                        metrics=[dict(id="spec_db", gap=3)], audio=dict(ours="ours.wav", ours_sha256=gl.sha256_file(clip)))
            (note / "pair.json").write_text(json.dumps(pair))
            prior = root / "prior.json"
            prior.write_text(json.dumps(dict(schema=gl.SPLITS_SCHEMA, families={})))
            def export():
                return gl.export_from_mirror(root, root, root / "ledger.jsonl", root / "splits.json", prior)
            def display():
                return site_build.build_pair("piano", "A4", note, site_build.Media(root), "analysis")
            self.assertIn(pair["audio"]["ours_sha256"], display()["audio"]["ours"])
            self.assertEqual(export()[0][0]["listening_wav_sha256"], pair["audio"]["ours_sha256"])
            clip.write_bytes(b"c" * 1200)
            self.assertIsNone(display())
            with self.assertRaisesRegex(ValueError, "listening WAV"):
                export()
            previous = note / "superseded/earlier"
            previous.mkdir(parents=True)
            (previous / "pair.json").write_text(json.dumps(pair))
            clip.rename(previous / "ours.wav")
            clip.write_bytes(b"a" * 1200)
            with self.assertRaisesRegex(ValueError, "listening WAV"):
                export()

    def test_kit_coverage_distinguishes_recordings_comparisons_and_scored_strokes(self) -> None:
        """G3. A snare grade belongs on one card and a cymbal grade covers only its own stroke."""
        ranges = json.loads((REPO / "data/instruments/percussion-reference-ranges.json").read_text())["pieces"]
        tally = dict(loose=dict(inside=1, outside=2), strict=dict(inside=0, outside=0, no_ruler=3))
        snare = dict(id="snare", kind="graded", tally=tally)
        kit = [dict(snare, shared=site_build.SHARED_SNARE), dict(id="kit9-kick", kind="compared"),
               dict(id="ride", kind="graded", tally=dict(tally, strict=dict(inside=0, outside=2, no_ruler=0)))]
        rows = {s["id"]: s for s in site_build.kit_states("kit", kit, ranges)}
        self.assertEqual(rows["snare"]["family"], "snare")
        self.assertEqual(rows["snare"]["strict_measures"], 0)
        self.assertEqual(rows["ride"]["strict_measures"], 2)
        self.assertEqual(rows["kick"]["comparison"], "kit9-kick")
        self.assertEqual(rows["tom-10"]["reference_group"], rows["tom-12"]["reference_group"])
        self.assertEqual(rows["floor-16"]["reference_group"], "low-tom")
        self.assertEqual(rows["hihat-pedal"]["recordings"], ranges["hihat-pedal"]["recordings"])
        for missing in ("kick", "snare-off", "snare-roll", "hihat-pedal", "hihat-choke", "ride-tip", "splash"):
            self.assertIsNone(rows[missing]["kind"])
        self.assertEqual(site_build.judge(kit, None)["counts"]["graded"], 1)
        self.assertEqual(site_build.judge([snare], None)["counts"]["graded"], 1)
        own = site_build.kit_states("snare", [snare], ranges)
        self.assertEqual({s["id"] for s in own}, {"snare", "snare-off", "snare-light", "snare-roll"})

    def test_holdout_cannot_reuse_analyzed_decay_under_a_new_filename(self) -> None:
        """G3. Distinct listening clips can draw measurements from the same WAV samples."""
        def row(note, split, start):
            real = dict(reference_id=note, reference_wav_sha256="a" * 64,
                        segment_s=[start, start + 0.2], analysis_segment_s=[start, start + 1])
            return gl.ledger_row_from_pair("xylophone", note, dict(real=real), split=split,
                                           variant_id="current", variant_status="kept", graded_utc="2026-12-13")

        tuned = row("A4", "tuned", 2)
        self.assertEqual(gl.shared_references([tuned, row("B4", "held_out", 2.9)]), {("xylophone", "B4")})
        self.assertFalse(gl.shared_references([tuned, row("B4", "held_out", 3)]))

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

        # A historical holdout selected by grade keeps its label, but an alias
        # arriving later cannot reuse that recording as a fresh test.
        prior = {"voice": {"held_out": ["legacy"], "development_history": {"legacy": "ranked"}}}
        for order in (["legacy", "C4-u-rigid"], ["C4-u-rigid", "legacy"]):
            trial = [dict(original, note_id=name, split="held_out") for name in order]
            gl.exclude_exposed_additions(trial, prior)
            self.assertEqual({r["note_id"]: r["split"] for r in trial}, {"legacy": "held_out", "C4-u-rigid": "tuned"})

    def test_a_set_aside_note_is_graded_only_for_a_stated_reason_and_then_logged(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            splits, wav, log = (Path(tmp) / n for n in ("held-out-notes.json", "render.wav", "set-aside-gradings.jsonl"))
            families = {"flute": dict(tuned=["D4"], held_out=["C5"], predeclared_future_held_out=["Bb5"])}
            splits.write_text(json.dumps(dict(schema=gl.SPLITS_SCHEMA, families=families)))
            wav.write_bytes(b"a render")
            for note in ("D4", "C5", "E5"):
                gl.open_set_aside("flute", note, wav, splits_path=splits)
            for reason in (None, "", "  ", True):
                with self.assertRaisesRegex(ValueError, "IRPGRADE_SET_ASIDE: flute Bb5"):
                    gl.open_set_aside("flute", "Bb5", wav, reason, splits_path=splits)
            with self.assertRaisesRegex(ValueError, "IRPGRADE_SET_ASIDE: flute A#5"):
                gl.open_set_aside("flute", "A#5", wav, splits_path=splits)
            self.assertFalse(log.exists())
            for reason in ("final grade", "second reading"):
                gl.open_set_aside("flute", "Bb5", wav, reason, splits_path=splits)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([(r["family"], r["note"], r["reason"]) for r in rows],
                             [("flute", "Bb5", "final grade"), ("flute", "Bb5", "second reading")])
            self.assertEqual({r["render_sha256"] for r in rows}, {gl.sha256_file(wav)})

            # An instrument with nothing graded yet keeps its set-aside notes through an export.
            families["duduk"] = dict(tuned=[], held_out=[], predeclared_future_held_out=["E3"])
            splits.write_text(json.dumps(dict(schema=gl.SPLITS_SCHEMA, families=families)))
            for note in ("D4", "C5"):
                directory = Path(tmp) / "analysis" / "flute" / note
                directory.mkdir(parents=True)
                (directory / "pair.json").write_text(json.dumps(dict(ours={}, real=dict(reference_id=note),
                                                                     metrics=[dict(id="gap", gap=1)])))
            _, doc = gl.export_from_mirror(Path(tmp), Path(tmp), Path(tmp) / "ledger.jsonl", splits)
            self.assertEqual(doc["families"]["duduk"]["predeclared_future_held_out"], ["E3"])
            self.assertEqual(doc["families"]["flute"]["predeclared_future_held_out"], ["Bb5"])

    def test_no_committed_set_aside_note_has_been_graded(self) -> None:
        graded = {(r["family"], n) for r in self.rows for n in (r["note"], r["note_id"])}
        aside = {(fam, n) for fam, spec in self.splits["families"].items() for n in spec["predeclared_future_held_out"]}
        self.assertFalse(aside & graded)

    def test_g3_reexport_keeps_exposure_when_the_recording_changes(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger, splits = root / "ledger.jsonl", root / "splits.json"
            prior = dict(tuned=["C4"], held_out=["D4"], predeclared_future_held_out=["E4", "F4", "G4"],
                         development_history={"F4": "Selected from graded trials"})
            splits.write_text(json.dumps(dict(schema=gl.SPLITS_SCHEMA, families={"voice": prior})))

            def pair(note, take):
                directory = root / "analysis" / "voice" / note
                directory.mkdir(parents=True, exist_ok=True)
                record = dict(ours={}, real=dict(reference_id=note, take_id=take), metrics=[dict(id="gap", gap=1)])
                (directory / "pair.json").write_text(json.dumps(record))

            pair("C4", "first")
            pair("D4", "first")
            _, initial = gl.export_from_mirror(root, root, ledger, splits)
            self.assertEqual(initial["families"]["voice"]["shared_reference_notes"], ["D4"])
            # The next mirror only has the replacement take. D4 stays frozen
            # and exposed, including when its replacement appears as E4.
            pair("D4", "second")
            pair("E4", "second")
            pair("F4", "ranked")
            pair("G4", "unseen")
            for _ in range(2):
                rows, doc = gl.export_from_mirror(root, root, ledger, splits)
                entry = doc["families"]["voice"]
                self.assertEqual(entry["held_out"], ["D4", "G4"])
                self.assertEqual(entry["tuned"], ["C4", "E4", "F4"])
                self.assertEqual(entry["shared_reference_notes"], ["D4"])
                held = gl.summarize_ledger(rows, doc["families"])["voice"]["held_out"]
                self.assertEqual(held["independent_upper_bound"], 1)
                self.assertEqual(held["minimum_shortfall"], 1)
                self.assertEqual(gl.verify_files(ledger, splits), [])

            # A mirror can include every note but omit an earlier trial
            # recorded by the append path. Neither output may be replaced.
            candidate = next(row for row in rows if row["note_id"] == "C4")
            gl.append_or_supersede_row(ledger, dict(candidate, variant_status="dropped",
                                                     variant_id="dropped-trial", row_id="voice/C4/dropped-trial"))
            before = ledger.read_bytes(), splits.read_bytes()
            with self.assertRaisesRegex(ValueError, "voice/C4/dropped-trial"):
                gl.export_from_mirror(root, root, ledger, splits)
            self.assertEqual((ledger.read_bytes(), splits.read_bytes()), before)

    def test_g3_frozen_alias_cannot_hide_a_development_recording(self):
        # An overlap exposes a frozen note. Its other take was dropped during
        # selection, then reappears as a renamed source under a new note.
        prior = {"voice": {"held_out": ["legacy"]}}
        tuned = dict(family="voice", note_id="first", split="tuned", reference_id="a", segment_s=[0, 1])
        frozen = dict(tuned, note_id="legacy", split="held_out", segment_s=[.5, 1.5])
        dropped = dict(frozen, reference_id="b", variant_status="dropped", take_id="second")
        alias = dict(frozen, note_id="alias", reference_id="c", take_id="second", excerpt_sha256="a"*64)
        renamed = dict(frozen, note_id="new", reference_id="d", source_sha256="a"*64)
        adjacent = dict(frozen, note_id="next", segment_s=[1.5, 2])
        for order in (1, -1):
            rows = [r.copy() for r in (tuned, frozen, dropped, alias, renamed, adjacent)[::order]]
            self.assertEqual(gl.shared_references(rows, prior),
                             {("voice", name) for name in ("legacy", "alias", "new")})
            self.assertEqual(gl.exclude_exposed_additions(rows, prior), {("voice", "legacy")})
            self.assertEqual({r["note_id"] for r in rows if r["split"] == "held_out"}, {"legacy", "next"})
        self.assertFalse(gl.shared_references([frozen, dropped, alias, renamed, adjacent], prior))
        # An unknown or reversed window cannot show that two clips are disjoint.
        for span in ([], [2], [2, 1], [2, 2], [2, None]):
            self.assertEqual(gl.shared_references([tuned, dict(adjacent, segment_s=span)]), {("voice", "next")})

    def test_explorer_respects_strike_windows_and_floor_limits(self) -> None:
        # G3: the listening clip can change length without changing the full-cut measurement.
        import struct
        import tempfile

        tail = dict(id="tail_db", real=-20.63, ours=-67.439, gap=46.809,
                    other_instruments_and_articulations=[dict(label="roll against plain", value=50)],
                    ruler=[dict(label="ff", value=2.8018)], ruler_strict=[])
        pair = dict(ours=dict(observer="mic"), real=dict(condition=dict(art="", mallet="hardrubber")),
                    decompose=dict(version="decompose-6"), metrics=[tail],
                    ruler_with=dict(other_dynamic=["ff"], other_take=[]),
                    audio=dict(ours="clip.wav", real="clip.wav"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def export():
                (root / "pair.json").write_text(json.dumps(pair))
                return site_build.build_pair("xylophone", "B4", root, site_build.Media(root), "analysis")

            def clip(blocks):
                samples = struct.pack("<f", 0.5) * (2400 * blocks)
                header = struct.pack("<4sI8sIHHIIHH4sI", b"RIFF", 36 + len(samples), b"WAVEfmt ",
                                     16, 3, 1, 48000, 192000, 4, 32, b"data", len(samples))
                (root / "clip.wav").write_bytes(header + samples)

            clip(6)
            short = export()
            clip(7)
            full = export()
            s = full["strike"]
            self.assertEqual(short["strike"], s)
            self.assertEqual((s["version"], s["real"], s["ours"]), ("decompose-6", -20.63, -67.439))
            self.assertEqual(full["history"][-1]["grader"], "decompose-6/instrgrade-unknown")
            self.assertEqual((s["repeats"], s["dynamics"], full["tally"]["strict"]["no_ruler"]), (0, 1, 1))
            self.assertFalse(full["metrics"][0]["inside"])
            self.assertEqual(full["metrics"][0]["context"], tail["other_instruments_and_articulations"])
            self.assertEqual(full["metrics"][0]["ruler_max"], 2.8018)

            # Even a stale numeric gap and a playable clip cannot score a censored tail.
            tail.update(ours=None, not_applicable="render below floor, gap at least 34.1 dB")
            limited = export()
            self.assertIsNone(limited["strike"]["ours"])
            self.assertEqual(limited["strike"]["tail_reason"], tail["not_applicable"])
            self.assertEqual(limited["tally"]["measures"], 0)
            self.assertIsNone(limited["metrics"][0]["inside"])
            self.assertIsNone(limited["metrics"][0]["gap"])

            pair.update(real=dict(file="xylophone.hardrubber.roll.mf.C5B5.aif"),
                        metrics=[dict(id="spec_db", gap=0)], decompose=dict(version="decompose-4"))
            old = export()
            self.assertTrue(old["strike"]["legacy"] and old["strike"]["rolled"])
            self.assertFalse(old["strike"]["graded_tail"])
            self.assertEqual(old["strike"]["ours"], 0)
            self.assertIsNone(old["metrics"][0]["inside"])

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
        # A family with only set-aside notes has no grade to summarize.
        self.assertEqual(set(summaries.keys()), {fam for fam, spec in splits.items() if spec["tuned"] or spec["held_out"]})
        # The December split moved all six original clarinet holdouts into tuning.
        # Count overlapping exclusions just once and keep the nominal scores visible.
        clarinet = summaries["clarinet"]["held_out"]
        self.assertEqual(set(clarinet["development_history"]), {"F3", "Bb3", "F4", "Bb4", "F5", "Bb5"})
        self.assertEqual(clarinet["independent_upper_bound"], 0)
        self.assertEqual(clarinet["minimum_shortfall"], 6)
        self.assertIn("B5", summaries["xylophone"]["held_out"]["development_history"])
        # The hi-hat page selected among eight renders even though it
        # contributed a single row. The tuba comparison is in an older recipe.
        self.assertIn("hihat-closed", summaries["kit"]["held_out"]["development_history"])
        self.assertIn("B2", summaries["tuba"]["held_out"]["development_history"])
        self.assertEqual(summaries["double-bass"]["held_out"]["independent_upper_bound"], 0)
        piano = summaries["piano"]["held_out"]
        self.assertEqual(piano["same_pitch_as_tuned"], {"A3-pp": ["A3-ff", "A3-mf"]})
        self.assertNotIn("A3-pp", piano["shared_reference_notes"])
        self.assertFalse(summaries["kit"]["held_out"]["same_pitch_as_tuned"])
        # Changing only the split list cannot erase prior tuning on either side.
        self.assertFalse(piano["split_conflicts"])
        prior = {"piano": {"tuned": ["A3-pp", "A3-ff", "C6-mf"], "held_out": ["A3-mf"]}}
        replay = gl.summarize_ledger(self.rows, prior)["piano"]["held_out"]
        self.assertEqual(replay["notes"], piano["notes"])
        self.assertEqual(replay["split_conflicts"], ["A3-mf", "A3-pp"])
        self.assertEqual(replay["independent_upper_bound"], 0)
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
            exposed = {"demo": {"development_history": {"G4": "selected after grading"}}}
            held = dict(row_g4_v1, reference_id="ranked")
            trial = gl.append_or_supersede_row(tmp_dir / "ranked.jsonl", held, prospective=True, splits=exposed)
            self.assertEqual(trial["split"], "tuned")
            history = tmp_dir / "history.jsonl"
            gl.append_or_supersede_row(history, held)
            new = dict(held, note_id="A4", row_id="demo/A4/current")
            self.assertEqual(gl.append_or_supersede_row(history, new, prospective=True, splits=exposed)["split"], "tuned")
            # Replay an old clip imported as a whole source under another name.
            chain = tmp_dir / "aliases.jsonl"
            gl.append_or_supersede_row(chain, dict(row_c4_v1, reference_id="development"))
            gl.append_or_supersede_row(chain, dict(held, reference_id="development", excerpt_sha256="c"*64))
            renamed = dict(new, reference_id="renamed", source_sha256="c"*64)
            self.assertEqual(gl.append_or_supersede_row(chain, renamed, prospective=True)["split"], "tuned")
            self.assertEqual([json.loads(line)["split"] for line in chain.read_text().splitlines()],
                             ["tuned", "held_out", "tuned"])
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
