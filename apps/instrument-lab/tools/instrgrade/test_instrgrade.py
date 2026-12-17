"""G0 guards and G2 audit reproduction (dB bands are grader-only).

uv run --with numpy --with matplotlib python3 -I test_instrgrade.py -v
Reproduce requires IRP_GRADE_SCRATCH/grade/library.json, IRP_UIOWA_WAV48,
and IRP_CONVERSION_CMD. The tracked reed uses b3sum to verify its pressure record.
The clarinet bore case additionally requires
IRP_CLARINET_BORE_WAV, IRP_CLARINET_RENDER_SHA and IRP_CLARINET_RENDER_COMMAND.
Missing external inputs fail explicitly; no skipped test counts as evidence.
The performance fixture transcribes Appendix C's bore/pressure with the
existing reed fixture parameters. Its historical attack timing is unretained;
only a successful native reproduction can establish the audit correspondence.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[3]
sys.path.insert(0, str(TOOLS))
import instrgrade as ig
import radiate


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def required_env(name):
    value = os.environ.get(name)
    if not value:
        raise AssertionError(f"IRPGRADE_INPUT_MISSING: set {name}")
    return value


def required_file(path):
    path = Path(path)
    if not path.is_file():
        raise AssertionError(f"IRPGRADE_INPUT_MISSING: {path}")
    return path


def aligned(path):
    x = ig.highpass(ig.load(path))
    return x[ig.onset(x):]


def run_script(name, *args, env=None):
    return subprocess.run([sys.executable, "-I", str(TOOLS / name), *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, env=env, timeout=60)


class NoAbsolutePaths(unittest.TestCase):
    def test_no_absolute_paths(self):
        """G0: zero machine-local path literals in the committed tool set."""
        tracked = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--",
                                  str(TOOLS.relative_to(ROOT))], cwd=ROOT, check=True,
                                 capture_output=True, text=True, timeout=10).stdout.splitlines()
        self.assertTrue(tracked)
        forbidden = [b"/" + part + b"/" for part in (b"Users", b"home", b"Volumes")]
        forbidden += [b"Down" + b"loads", b"scratch" + b"pad"]
        for name in tracked:
            content = (ROOT / name).read_bytes()
            for token in forbidden:
                self.assertNotIn(token, content, name)


class Identity(unittest.TestCase):
    def test_grader_version_and_links_pinned(self):
        """G0: pin the condition-aware grader and the original reference manifest."""
        self.assertEqual(ig.GRADER_VERSION, "instrgrade-9")
        self.assertTrue((TOOLS / "descriptors.py").is_file())
        self.assertEqual(sha256(TOOLS / "uiowa-links.json"),
                         "39a1406f8e409f890aaada93cc28a51101a4064bf5fcb8f1abe9388e0d9b3301")

    def test_iowa_vibraphone_conditions(self):
        """G0: each catalogued action survives parsing without guessing a mallet or dynamic."""
        links = json.loads((TOOLS / "uiowa-links.json").read_text())["Misvibraphone.html"]
        self.assertEqual(len(links), 40)
        for path in links:
            stem = Path(path).stem
            action = stem.split(".")[1]
            with self.subTest(stem=stem):
                meta = ig.parse_ref_name(stem)
                self.assertEqual(meta["art"], "bow" if action == "bow" else "")
                self.assertEqual(meta.get("pedal"), None if action == "bow" else action)
                if action == "bow":
                    self.assertIsNone(meta["dyn"])
                self.assertFalse(ig.same_condition(meta, meta))
                self.assertFalse(ig.performance_matches(meta, {"pedal": action, "mallet": "yarn"}))

    def test_bar_label_conflicts_refuse(self):
        """G0: a stale cache or an unrecognised action cannot turn a take into a plain strike."""
        for stem in ("Vibraphone.sustain.dampen.mf.C4B4", "Vibraphone.bow.roll.mf.C4B4",
                     "Marimba.yarn.pp.ff.C4B4", "xylophone.rosewood.unknown.mf.F4B4"):
            with self.subTest(stem=stem), self.assertRaises(ValueError):
                ig.parse_ref_name(stem)
        entry = dict(file="Vibraphone.dampen.mf.C4B4.wav", inst="vibraphone", dyn="mf", art="")
        for stale in ({"pedal": "sustain"}, {"dyn": "ff"}, {"inst": "marimba"}, {"art": "roll"}):
            with self.subTest(stale=stale), self.assertRaisesRegex(ValueError, "conflicting"):
                ig.restore_conditions(dict(entry, **stale))

    def test_distance_self_is_zero(self):
        """G0: spec self-distance 0; three distance components symmetric to 1e-12 dB."""
        t = np.arange(2 * ig.SR) / ig.SR
        x = sum(np.sin(2 * np.pi * 220 * k * t) / k for k in range(1, 13))
        y = sum(np.sin(2 * np.pi * 220 * k * t) / k ** 2 for k in range(1, 13))
        a, b = ig.describe(x, f0_hint=220), ig.describe(y, f0_hint=220)
        self.assertEqual(ig.distance(a, a)["spec_db"], 0.0)
        ab, ba = ig.distance(a, b), ig.distance(b, a)
        for key in ("spec_db", "env_db", "harm_db"):
            self.assertAlmostEqual(ab[key], ba[key], delta=1e-12)


class Guards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Retain tiny test outputs; no shared-tree cleanup or external audio copies.
        cls.work = Path(tempfile.mkdtemp(prefix="instrgrade-test-"))

    def test_vibraphone_pedal_selection_from_legacy_cache(self):
        """G3: alternate pedals are context, never repeats or implicit targets."""
        import decompose as dc

        # This fixture supplies the mallet separately. The Iowa stems omit it.
        entries = [dict(file=f"Vibraphone.{pedal}.mf.C4B4.wav", inst="vibraphone", art="", dyn="mf",
                        mallet="yarn", kind="decaying", sul="", name="C4", note=60)
                   for pedal in ("sustain", "dampen", "shortsustain")]
        cache = self.work / "pedals.json"
        cache.write_text(json.dumps(entries))
        refs = dc.Refs(cache, self.work)
        self.assertEqual(ig.build_library(self.work, cache), refs.lib)
        self.assertEqual(json.loads(cache.read_text()), entries)
        with self.assertRaisesRegex(SystemExit, "CONDITION_AMBIGUOUS"):
            dc.pick_entry(refs, "vibraphone", "C4", "mf", None)
        for pedal in ("sustain", "dampen", "shortsustain"):
            target = dc.pick_entry(refs, "vibraphone", "C4", "mf", None, pedal=pedal)
            self.assertEqual(target["file"], f"Vibraphone.{pedal}.mf.C4B4.wav")
            self.assertEqual(ig.find(refs.lib, "vibraphone", 60, pedal=pedal), [target])
            sets = refs.ruler_set(target)
            self.assertEqual(sets["other_take"], [])
            self.assertEqual(len(sets["other_articulation"]), 2)
            other = "dampen" if pedal == "sustain" else "sustain"
            with self.assertRaisesRegex(SystemExit, "REFERENCE_MISSING"):
                dc.pick_entry(refs, "vibraphone", "C4", "mf", None, f"Vibraphone.{other}.mf.C4B4", pedal=pedal)
        bowed = ig.restore_conditions(dict(entries[0], file="Vibraphone.bow.C4B4.wav", mallet=""))
        self.assertEqual(bowed["art"], "bow")
        self.assertEqual(ig.find([bowed], "vibraphone", 60), [])

    def test_identity_evaluations_do_not_pool_mallets_or_rolls(self):
        """G3: two compatible controls cannot reach MIN_SET by adding a roll or a different mallet."""
        from contextlib import redirect_stdout
        from io import StringIO
        import identity_eval as ev

        stems = ("hardrubber.mf", "hardrubber.pp", "hardrubber.ff", "rosewood.mf", "hardrubber.roll.mf")
        rows = [dict(file=f"xylophone.{s}.F4B4.wav", inst="xylophone", name="B4", note=71,
                     dyn=s.split(".")[-1], art="", kind="decaying", mallet="") for s in stems]
        neighbour = dict(rows[0], file="xylophone.hardrubber.mf.C5B5.wav", name="C5", note=72)
        features = dict(bands_db=[0], harm_db=[0], env_rel_db=[0], mean_flux_db=1,
                        decay_amp_db=1, decay_freq_db=1, decay_spread_db=1)
        for count, library in ((0, rows), (1, rows + [neighbour])):
            root = self.work / f"identity-{count}"
            root.mkdir()
            source = dict(lib=str(root / "library.json"), wav=str(root), refs=str(root / "refs.json"))
            Path(source["refs"]).write_text(json.dumps({"files": []}))
            Path(source["lib"]).write_text(json.dumps(library))
            with mock.patch.dict(ev.SETS, {"iowa": source}, clear=True), mock.patch.dict(ev.DECAY_SET, source), \
                    mock.patch.dict(ev._RULERS, clear=True):
                for phase, entries, lib, prefix, result, measure in (
                    (ev.phase3, ev.load_lib("iowa"), "lib-iowa.json", "", "identity-eval.json", "A"),
                    (ev.dphase3, ev.decay_lib(), "decay-lib.json", "decay-", "decay-eval.json", "E1"),
                ):
                    with self.subTest(phase=phase.__name__, count=count):
                        (root / lib).write_text(json.dumps(dict(features={ev.key(e): features for e in entries})))
                        candidate = dict(which="iowa", key=ev.key(entries[0]), real=features, nulls={}, shift={"refused": True})
                        (root / f"{prefix}cands.json").write_text(json.dumps([candidate]))
                        with redirect_stdout(StringIO()):
                            phase(root)
                        report = json.loads((root / result).read_text())
                        self.assertEqual(report["grader_version"], ig.GRADER_VERSION)
                        self.assertEqual(report["real_pooled"][measure], [count, count])

    def test_radiated_candidate_refused(self):
        """G0: flag or suffix refuses with exit 2 before opening audio or references."""
        for index, (wav, flag) in enumerate((("candidate.wav", True), ("candidate-radiated.wav", False))):
            with self.subTest(wav=wav, radiated=flag):
                candidates = self.work / f"guard-{index}.json"
                candidates.write_text(json.dumps([dict(id="guard", wav=wav, radiated=flag)]))
                output = self.work / f"refused-{index}"
                result = run_script("grade_run.py", self.work, candidates, output)
                self.assertEqual(result.returncode, 2, result.stderr)
                refusal = json.loads(result.stderr.strip().splitlines()[-1])
                self.assertEqual(refusal["error"], "IRPGRADE_RADIATED_CANDIDATE_REFUSED")
                self.assertIn("DIAGNOSTIC-ONLY", refusal["message"])
                self.assertFalse(output.exists())

    def test_vibraphone_entry_is_a_decaying_inharmonic_bar(self):
        """A UIowa Vibraphone stem is a struck bar like the marimba's: its library entry is decaying and described inharmonic."""
        t = np.arange(int(2.5 * ig.SR)) / ig.SR
        f1 = 440 * 2 ** (-9 / 12)
        bar = sum(a * np.sin(2 * np.pi * r * f1 * t) * np.exp(-d * t) for r, a, d in ((1, 1.0, 0.4), (4, 0.3, 2.0), (9.2, 0.1, 6.0)))
        x = np.concatenate([np.zeros(int(0.2 * ig.SR)), bar])
        wav = self.work / "vibraphone" / "Vibraphone.sustain.mf.C4.wav"
        wav.parent.mkdir()
        ig.write_wav(wav, 0.5 * x / np.abs(x).max())
        with mock.patch.object(ig, "describe", wraps=ig.describe) as spy:
            entries = ig.library_entries(wav, heavy=False)
        self.assertEqual([(e["inst"], e["kind"], e["name"]) for e in entries], [("vibraphone", "decaying", "C4")])
        self.assertEqual([(c.args[1], c.kwargs["inharmonic"]) for c in spy.call_args_list], [("decaying", True)])

    def identity_fixture(self, root):
        wavdir = root / "real" / "wav48"
        wavdir.mkdir(parents=True)
        (root / "grade").mkdir(parents=True)
        wav = wavdir / "Synthetic.mf.A3.wav"
        t = np.arange(2 * ig.SR) / ig.SR
        ig.write_wav(wav, sum(np.sin(2 * np.pi * 220 * k * t) / (20 * k) for k in range(1, 13)))
        entry = dict(file=wav.name, start=0, end=2, note=57, name="A3", kind="sustained", inst="synthetic",
                     dyn="mf", art="", desc=ig.describe(aligned(wav), f0_hint=220))
        libpath = root / "grade/library.json"
        libpath.write_text(json.dumps([entry]))
        return wav, libpath, dict(os.environ, IRP_UIOWA_WAV48=str(wavdir), LIBFILE="library.json")

    def test_grade_never_substitutes_a_neighbour_another_dynamic_or_an_unknown_string(self):
        """G3. An A3 mf without a named string cannot satisfy any of these commands."""
        root = self.work / "missing-takes"
        wav, _, env = self.identity_fixture(root)
        requests = root / "candidates.json"
        requests.write_text(json.dumps([
            dict(id=name, label=name, wav=str(wav), inst="synthetic", note=note, dyn=dyn, sul=sul)
            for name, note, dyn, sul in (("neighbour", "Bb3", "mf", None), ("dynamic", "A3", "ff", None),
                                         ("string", "A3", "mf", "sulG"))
        ]))
        out = root / "out"
        result = run_script("grade_run.py", root, requests, out, env=env)
        self.assertEqual(result.returncode, 1, result.stderr)
        rows = json.loads((out / "results.json").read_text())
        self.assertEqual([row["id"] for row in rows], ["neighbour", "dynamic", "string"])
        for row in rows:
            self.assertIn("IRPGRADE_REFERENCE_MISSING", row["error"])
            self.assertNotIn("distance", row)
        self.assertFalse(any((out / "pairs").iterdir()))

    def test_bad_renders_cannot_grade_the_room_or_abort_the_batch(self):
        """G3. Refuse silence before filtering a cut or adding a recording floor."""
        from test_chain import RefusalTests, aiff_bytes, floor_noise

        root = self.work / "bad-input"
        wav, _, env = self.identity_fixture(root)
        manifest = RefusalTests.manifest(root, aiff_bytes(floor_noise(3, -70, 5)))
        data = json.loads(manifest.read_text())
        data["files"].append(dict(id="note", path=wav.name, page="P.html", kind="chromatic-scale", gradable=True))
        manifest.write_text(json.dumps(data))
        env.update(FRANKENSIM_REFERENCES_MANIFEST=str(manifest), FRANKENSIM_REFERENCE_DIR=str(root))
        note = dict(label="A3", inst="synthetic", note="A3", dyn="mf")
        signal = ig.load(wav)
        invalid = signal.copy()
        invalid[100] = np.nan
        batch = []
        for name, x in (("silence", np.zeros(ig.SR)), ("invalid", invalid),
                        ("short", signal[:6000]), ("cut", np.r_[signal[:ig.SR], np.zeros(ig.SR)])):
            path = root / f"{name}.wav"
            ig.write_wav(path, x)
            batch.append(dict(note, id=name, wav=str(path)))
        batch[-1].update(t0=1, t1=2)
        batch.append(dict(note, id="valid", wav=str(wav)))
        candidates = root / "batch.json"
        candidates.write_text(json.dumps(batch))
        for mode, args in (("raw", []), ("recorded", ["--chain", "P.html"])):
            with self.subTest(mode=mode):
                out = root / mode
                result = run_script("grade_run.py", *args, root, candidates, out, env=env)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                rows = json.loads((out / "results.json").read_text())
                receipts = [json.loads(line) for line in (out / "receipt.jsonl").read_text().splitlines()]
                self.assertEqual([r["verdict"] for r in receipts], ["error"] * 4 + ["measured", "fail"])
                for i, reason in enumerate(("SILENT", "NONFINITE", "TOO_SHORT", "SILENT")):
                    self.assertIn(reason, rows[i]["error"])
                    self.assertNotIn("distance", rows[i])
                    self.assertIsNone(receipts[i]["spec_db"])
                    self.assertFalse(list((out / "pairs").glob(rows[i]["id"] + "--*")))
                self.assertEqual(rows[-1]["id"], "valid")
                self.assertTrue(np.isfinite(rows[-1]["distance"]["spec_db"]))

    def test_grade_chain_only_records_the_selected_session(self):
        """G3. A measured floor changes the identity control. A different page cannot grade it."""
        from test_chain import RefusalTests, aiff_bytes, floor_noise

        root = self.work / "session"
        wav, libpath, env = self.identity_fixture(root)
        candidates = root / "candidates.json"
        candidates.write_text(json.dumps([dict(id="note", label="chain control", wav=str(wav),
                                               inst="synthetic", note="A3", dyn="mf", pa_per_full_scale=200)]))
        manifest = RefusalTests.manifest(root, aiff_bytes(floor_noise(3, -70, 5)))
        data = json.loads(manifest.read_text())
        env.update(FRANKENSIM_REFERENCES_MANIFEST=str(manifest), FRANKENSIM_REFERENCE_DIR=str(root))
        wrong = root / "wrong"
        result = run_script("grade_run.py", "--chain", "P.html", root, candidates, wrong, env=env)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("IRPCHAIN_SESSION_MISMATCH", (wrong / "results.json").read_text())
        data["files"].append(dict(id="note", path=wav.name, page="P.html", kind="chromatic-scale", gradable=True))
        manifest.write_text(json.dumps(data))
        # A valid take on another page precedes the requested session in the cache.
        other = wav.with_name("Earlier.mf.A3.wav")
        ig.write_wav(other, 0.5 * ig.load(wav))
        entry, = json.loads(libpath.read_text())
        # Off-page takes would supply both rulers and win the tie for nearest instrument.
        libpath.write_text(json.dumps([
            dict(entry, file=other.name), dict(entry, file=other.name, dyn="ff"),
            dict(entry, file=other.name, name="Bb3", note=58),
            dict(entry, file=other.name, inst="contrast"), entry,
        ]))
        out = root / "recorded"
        result = run_script("grade_run.py", "--chain", "P.html", root, candidates, out, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        row, = json.loads((out / "results.json").read_text())
        receipt, terminal = map(json.loads, (out / "receipt.jsonl").read_text().splitlines())
        self.assertEqual(terminal["verdict"], "pass")
        self.assertEqual(receipt["reference_file"], wav.name)
        self.assertEqual(receipt["psycho"]["rulers"], [])
        self.assertEqual(receipt["rulers"]["other_dynamic"], [])
        self.assertEqual(receipt["rulers"]["neighbour"], [])
        self.assertIn("contrast", receipt["rulers"]["other_instruments"])
        self.assertNotIn("ratio_to_neighbour_ruler", row)
        self.assertNotIn("ratio_to_dynamic_ruler", row)
        self.assertEqual({k: name for k, _, name in row["nearest"]}["synthetic"], wav.name + "@A3")
        self.assertEqual(row["psycho"]["ours"]["calibration_source"], "assumed")
        self.assertEqual(row["psycho"]["ours"]["pa_per_full_scale"], 1.0)
        self.assertGreater(row["distance"]["spec_db"], 0)
        self.assertEqual(receipt["chain"], row["chain"])
        self.assertEqual(row["chain"]["ambient_sha256"], [data["files"][0]["sha256"]])
        self.assertEqual(row["chain"]["chain_id"], "c1@P.html")
        self.assertEqual(row["chain"]["low_cutoff_flagged_bands_hz"], [39.4, 49.6, 62.5, 78.7, 99.2])
        for side in ("ours", "real"):
            affected = row["chain"]["low_cutoff_flagged_descriptors"][side]
            self.assertIn("bands_db[4]", affected)
            self.assertNotIn("bands_db[5]", affected)
            self.assertIn("descriptors.band_hnr_db", affected)
            self.assertNotIn("f0", affected)

    def test_results_and_receipt_record_pass_and_failed_reproduction(self):
        """G0: real CLI computes identity, binds hashes, and fails a 1 dB mismatch."""
        scratch = self.work / "receipt"
        wav, libpath, env = self.identity_fixture(scratch)
        entry, = json.loads(libpath.read_text())
        libpath.write_text(json.dumps([dict(entry, sul="sulA"), dict(entry, sul="sulG")]))
        for index, expected in enumerate((0.0, 1.0)):
            candidates = scratch / f"candidates-{index}.json"
            candidates.write_text(json.dumps([dict(id="identity", label="synthetic identity control",
                wav=str(wav), inst="synthetic", note="A3", dyn="mf", sul="sulG", radiated=False, band_split_hz=1000.0,
                expected_db=expected, tolerance_db=1e-12, conversion_cmd="synthetic float WAV; no conversion")]))
            output = scratch / f"output-{index}"
            result = run_script("grade_run.py", scratch, candidates, output, env=env)
            self.assertEqual(result.returncode, index, result.stderr)
            row = json.loads((output / "results.json").read_text())[0]
            receipt, terminal = map(json.loads, (output / "receipt.jsonl").read_text().splitlines())
            self.assertEqual(row["grader_version"], ig.GRADER_VERSION)
            self.assertNotIn("chain", row)
            self.assertNotIn("chain", receipt)
            self.assertIn("windows", row)
            self.assertIn("q3", row)
            self.assertIn("descriptors", row)
            self.assertIn("baselines", row)
            self.assertEqual(row["band_split_hz"], 1000.0)
            self.assertEqual(receipt["grader_version"], ig.GRADER_VERSION)
            self.assertEqual(receipt["candidate_wav_sha256"], sha256(wav))
            self.assertEqual(receipt["library_sha256"], sha256(libpath))
            self.assertEqual(receipt["tool_sha256"]["instrgrade.py"], sha256(TOOLS / "instrgrade.py"))
            self.assertEqual(receipt["tool_sha256"]["descriptors.py"], sha256(TOOLS / "descriptors.py"))
            self.assertEqual(receipt["reference_file"], wav.name)
            self.assertEqual(receipt["reference_note"], "A3")
            self.assertEqual(receipt["reference_dynamic"], "mf")
            self.assertEqual(receipt["reference_condition"]["sul"], "sulG")
            self.assertEqual(receipt["reference_wav_sha256"], sha256(wav))
            self.assertAlmostEqual(receipt["spec_db"], 0.0, delta=1e-12)
            for field in ("windows", "band_split_hz", "q3", "descriptors", "baselines", "env_db", "harm_db",
                          "rulers", "expected_db", "tolerance_db", "conversion_cmd", "elapsed_s", "host", "git_sha", "command"):
                self.assertIn(field, receipt)
            self.assertEqual(terminal["event"], "terminal")
            self.assertEqual(terminal["verdict"], "pass" if index == 0 else "fail")
        diagnostic_dir = scratch / "diagnostic"
        diagnostic = run_script("radiate.py", libpath, wav, diagnostic_dir,
                                "--instrument", "synthetic", "--note", "A3",
                                "--segments", '[["cyl", 0.0073, 0.57]]', "--flanged")
        self.assertEqual(diagnostic.returncode, 0, diagnostic.stderr)
        self.assertEqual(diagnostic.stdout.splitlines()[0], "DIAGNOSTIC-ONLY: never a graded render")
        diagnostic_row = json.loads(diagnostic.stdout.splitlines()[-1])
        self.assertIs(diagnostic_row["radiated"], True)
        self.assertIs(diagnostic_row["diagnostic_only"], True)
        self.assertEqual(diagnostic_row["grader_version"], ig.GRADER_VERSION)
        self.assertTrue((diagnostic_dir / "Synthetic.mf.A3-radiated.wav").is_file())


class Reproduce(unittest.TestCase):
    def inputs(self, note):
        scratch = Path(required_env("IRP_GRADE_SCRATCH"))
        wavdir = Path(required_env("IRP_UIOWA_WAV48"))
        required_env("IRP_CONVERSION_CMD")
        libpath = required_file(scratch / "grade" / os.environ.get("LIBFILE", "library.json"))
        library = json.loads(libpath.read_text())
        targets = ig.find(library, "clarinet", ig.midi_of(note), dyn="mf")
        self.assertTrue(targets, f"IRPGRADE_REFERENCE_MISSING: clarinet {note} mf")
        target = targets[0]
        required_file(wavdir / target["file"])
        live = ig.describe(ig.ref_audio(target, wavdir), f0_hint=ig.hz_of(ig.midi_of(note)))
        self.assertLessEqual(ig.distance(live, target["desc"])["spec_db"], 0.65,
                             "IRPGRADE_REFERENCE_DRIFT: W2 live descriptor vs W1 cached descriptor exceeds window-shift bound")
        return scratch, wavdir, dict(target, desc=live), library

    def test_reed_sustained_row(self):
        """G2: original tracked WAV vs E3 mf under instrgrade-3 (23.5612 dB, instrgrade-2 24.8430 dB, W1 23.5407 dB)."""
        scratch, wavdir, target, library = self.inputs("E3")
        wav = required_file(ROOT / "data" / "listening" / "reed-sustained.wav")
        hint = ig.hz_of(ig.midi_of("E3"))
        x = ig.highpass(ig.load(wav), hint)
        desc = ig.describe(x[ig.onset(x):], f0_hint=hint)
        observed = ig.distance(desc, target["desc"])["spec_db"]
        self.assertAlmostEqual(observed, 23.561156089943047, delta=0.1)
        # Grade the same take through the public command and check the pressure against the tracked render.
        root = Path(tempfile.mkdtemp())
        candidates = root / "candidates.json"
        candidates.write_text(json.dumps([dict(id="reed", label="E3", wav=str(wav), inst="clarinet",
                                               note="E3", dyn="mf", expected_db=23.561156089943047,
                                               tolerance_db=0.1)]))
        out = root / "grade"
        result = run_script("grade_run.py", scratch.resolve(), candidates, out,
                            env=dict(os.environ, IRP_UIOWA_WAV48=str(wavdir.resolve())))
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        row, = json.loads((out / "results.json").read_text())
        receipt, terminal = map(json.loads, (out / "receipt.jsonl").read_text().splitlines())
        self.assertEqual((receipt["verdict"], terminal["verdict"]), ("pass", "pass"))
        self.assertEqual(receipt["reference_file"], target["file"])
        self.assertAlmostEqual(receipt["spec_db"], observed)
        self.assertEqual(receipt["psycho"], row["psycho"])
        self.assertEqual(row["psycho"]["ours"]["pa_per_full_scale"], 20000)
        self.assertEqual(row["psycho"]["ours"]["receipt_sha256"], sha256(wav.with_suffix(".provenance.json")))
        self.assertTrue(row["psycho"]["real"]["level_unverified"])
        for control in row["psycho"]["rulers"]:
            ref = control["reference"]
            self.assertTrue(ref["name"] == "E3" or ref["dyn"] == "mf", ref)
        print(json.dumps(dict(grader_version=ig.GRADER_VERSION, test=self.id(), spec_db=observed,
                              w1_spec_db=23.540685215529912, expected_db=23.561156089943047, tolerance_db=0.1,
                              candidate_wav_sha256=sha256(wav))))

    def test_clarinet_bore_row(self):
        """G2: native D3 mf row under instrgrade-3 (26.3714 dB vs W1 26.3501 dB); radiation diagnostic record-only.

        Pinned on the native render at 30fa619b4816 (instrgrade-2 on that render: 26.5457 dB; on the 10-16 render
        at aeb0c36ee it was 26.2623 dB)."""
        scratch, wavdir, target, library = self.inputs("D3")
        wav = required_file(required_env("IRP_CLARINET_BORE_WAV"))
        render_sha = required_env("IRP_CLARINET_RENDER_SHA")
        self.assertRegex(render_sha, r"^[0-9a-f]{40}$", "IRPGRADE_RENDER_SHA_INVALID")
        required_env("IRP_CLARINET_RENDER_COMMAND")
        hint = ig.hz_of(ig.midi_of("D3"))
        x = ig.highpass(ig.load(wav), hint)
        x = x[ig.onset(x):]
        raw = ig.describe(x, f0_hint=hint)
        grade = ig.distance(raw, target["desc"])["spec_db"]
        self.assertAlmostEqual(grade, 26.37142108676846, delta=0.1)
        y, _, _ = radiate.apply(x, [("cyl", 0.0073, 0.57)], True)
        diagnostic = ig.distance(ig.describe(y, f0_hint=146.8), target["desc"])["spec_db"]
        self.assertTrue(diagnostic == diagnostic and 0.0 < diagnostic < 200.0, diagnostic)
        print(json.dumps(dict(grader_version=ig.GRADER_VERSION, test=self.id(), spec_db=grade,
                              w1_spec_db=26.35009379703497, diagnostic_only_spec_db=diagnostic, diagnostic_only=True,
                              expected_db=26.37142108676846, diagnostic_expected_db=None,
                              expected_source="native render at 30fa619b4816, graded under instrgrade-3", tolerance_db=0.1,
                              render_git_sha=render_sha, candidate_wav_sha256=sha256(wav))))


if __name__ == "__main__":
    unittest.main()
