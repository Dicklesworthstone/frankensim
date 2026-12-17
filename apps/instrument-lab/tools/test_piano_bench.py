"""G2/G3 benchmark protocol tests; synthetic tones are not native piano evidence.

Run from instrument-lab: python -m unittest discover -s tools -p test_piano_bench.py
"""
import contextlib
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

from piano_bench import inspect_wav, main, render_command


ROOT = Path(__file__).resolve().parents[3]
SCRATCH = ROOT / "target" / "piano-bench-tests"

# A real child process exercises argv, environment, WAV admission and accounting.
# Its invented native receipts are deliberately confined to this test fixture.
FAKE_RENDERER = r'''
import array, json, math, os, struct, sys, time
from pathlib import Path
args = sys.argv[1:]
def option(name):
    return args[args.index(name) + 1]
score = Path(option("--performance")).read_text()
with Path(__file__).with_suffix(".calls").open("a") as stream:
    stream.write(json.dumps({"args": args, "score": score, "env": {
        key: os.environ.get(key) for key in ("FS_PIANO_GPU", "FS_PIANO_GPU_SKIP",
        "FS_PIANO_GPU_BENCH", "FS_PIANO_GPU_CHECK", "FS_PIANO_GPU_REAL",
        "FS_PIANO_CPU_THREADS", "FS_PIANO_CONTACT_TRACE")}}) + "\n")
if MODE == "exit":
    print("synthetic renderer failure", file=sys.stderr)
    sys.exit(7)
if MODE == "sleep":
    time.sleep(3)
duration = float(option("--duration"))
band = int(option("--board-band-hz"))
frames = round(duration * 48000)
samples = array.array("f")
for i in range(frames):
    t = max(0, (i - 2400) / 48000)
    value = 2 * math.exp(-8 * t) * math.sin(2 * math.pi * 400 * t)
    if band == 8000:
        value += 2 * math.exp(-8 * t) * math.sin(2 * math.pi * 6000 * t)
    samples.extend((value, -value))
if MODE == "nonfinite":
    samples[-1] = float("nan")
if sys.byteorder != "little":
    samples.byteswap()
rate = 44100 if MODE == "wrong_rate" else 48000
payload = samples.tobytes()
fmt = struct.pack("<HHIIHH", 3, 2, rate, rate * 8, 8, 32)
if MODE == "extensible":
    # Match the native high_resolution.rs Float32 container, including fact.
    fmt = struct.pack("<HHIIHHHHI", 0xfffe, 2, rate, rate * 8, 8, 32, 22, 32, 3)
    fmt += bytes.fromhex("0300000000001000800000aa00389b71")
body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
if MODE == "extensible":
    body += b"fact" + struct.pack("<II", 4, frames)
body += b"data" + struct.pack("<I", len(payload)) + payload
wav = b"RIFF" + struct.pack("<I", len(body)) + body
if MODE == "truncated":
    wav = wav[:-8]
Path(option("--render")).write_bytes(wav)
print(f"Flat plate 1.000000 m^2, 1.000000 kg (panel+ribs/bridges), 200 free DOFs, 128 retained modes; source band (0,{band}] Hz; preparation 0.010000 s.")
print("Bridge-informed reduction: 166 certified source modes -> 128 retained coordinates; 64 exact low modes; 10 normalized static/harmonic snapshots; requested seeds [] Hz; maximum displacement projection residual 1.000000000e-6. This residual does not certify transfer, acoustic or mesh convergence.")
print("Computed half-space microphone output; Float32 full scale 2 Pa, no peak normalization. Infinite baffle; no room/lid scattering or measured-SPL calibration. Air backreaction: absent.")
print(f"{duration:.6f} s, 2 channel(s) rendered in 0.010000 s; wall/audio ratio 0.0200; peak 4.000000 Pa-equivalent; Float32 output, no clipped samples.")
print("Input 1.000000000 J; stored 0.100000000 J; component losses 0.900000000 J; closure 0.000e0 J; worst substep defect 0.000e0 J.")
if MODE in ("fallback", "cuda"):
    name = "CPU (one core, phase emulator)" if MODE == "fallback" else "Synthetic device (CUDA, double, 1 blocks x 256)"
    print(f"render-gpu-piano: contact-free stretches on {name}; 100 string modes in 20 bridge groups, 128 board coordinates, 10 damper pads (20 stations), 10 contacts.")
    print(f"render-gpu-piano: 100 steps in 2 stretches on {name} (1.0 us/step, 0.1 s); 0 rollbacks; 0 reruns after a GPU stall; 1 damper rebuilds (0.01 s); hammer replay 0.01 s; 0.1 s since start.")
'''


class PianoBenchTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        # Retain bounded test artifacts under ignored target/ for inspection.
        self.root = Path(tempfile.mkdtemp(dir=SCRATCH))

    def renderer(self, mode="ok"):
        path = self.root / (mode + ".py")
        path.write_text(f"#!{sys.executable}\nMODE = {mode!r}\n" + FAKE_RENDERER)
        path.chmod(0o755)
        return path

    def invoke(self, renderer, name="out", extra=(), short=True):
        out = self.root / name
        argv = ["--renderer", str(renderer), "--out", str(out), "--backend", "off"]
        if short:
            argv += ["--duration", "0.5", "--analysis-duration", "0.3"]
        argv += list(extra)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = main(argv)
            except SystemExit as error:
                code = error.code
        report = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else None
        return code, report

    def test_cost_policy_qualifies_music_without_recordings(self):
        binary = self.renderer()
        score = self.root / "music.csv"
        score.write_text("sample,event,key,value\n0,sustain,0,1\n2400,note_on,57,2\n6000,note_off,57,0\n12000,sustain,0,0\n")
        policy = self.root / "cost.json"
        # Protocol success must not depend on scheduling noise; unit tests cover exact cost bounds.
        document = {"format": "piano-cost-policy-v1", "minimum_repeats": 2,
                    "cost_limits": {"max_wall_ratio": 1000, "max_wall_seconds_per_audio_second": 1000,
                                    "max_peak_rss_bytes": 1024**3}}
        policy.write_text(json.dumps(document))
        flags = ["--performance", str(score), "--cost-policy", str(policy), "--repeats", "2"]
        code, report = self.invoke(binary, extra=flags)
        self.assertEqual(code, 0, report)
        self.assertEqual(report["analysis_kind"], "excerpt_total_ratios")
        self.assertEqual(report["cost_verdict"], "pass")
        self.assertEqual(report["reference_verdict"], "not_evaluated")
        self.assertEqual(len(report["cost_acceptance"]["checks"]), 6)
        self.assertEqual((self.root / "out" / "performance.csv").read_bytes(), score.read_bytes())
        document["cost_limits"]["max_wall_seconds_per_audio_second"] = 1e-12
        policy.write_text(json.dumps(document))
        code, report = self.invoke(binary, "slow", extra=flags)
        self.assertEqual(code, 1, report)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["cost_verdict"], "fail")
        self.assertEqual({row["repeat"] for row in report["cost_acceptance"]["failures"]}, {1, 2})
        code, report = self.invoke(binary, "insufficient", extra=[*flags, "--repeats", "1"])
        self.assertEqual(code, 2)
        self.assertIsNone(report)
        self.assertEqual(len(binary.with_suffix(".calls").read_text().splitlines()), 8)

    def corpus(self, name="corpus", changes=None):
        """A synthetic 44.1 kHz clip; its manifest is protocol input, not real-piano evidence."""
        root = self.root / name
        path = root / "piano" / "synthetic-piano-G4-mf.wav"
        path.parent.mkdir(parents=True)
        values = []
        for i in range(26460):
            t = max(0, (i - 2205) / 44100)
            value = 2 * math.exp(-8 * t) * (math.sin(2 * math.pi * 400 * t)
                                           + math.sin(2 * math.pi * 6000 * t))
            values.extend((value, -value))
        payload = struct.pack(f"<{len(values)}f", *values)
        fmt = struct.pack("<HHIIHH", 3, 2, 44100, 352800, 8, 32)
        body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
        body += b"data" + struct.pack("<I", len(payload)) + payload
        path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        row = {"id": path.stem, "family": "piano", "note": "G4", "dynamic": "mf",
               "kind": "decaying", "articulation": "synthetic held key", "status": "VALID",
               "failed": [], "trim_start_s": 0, "trim_end_s": 0.6, "sample_rate_hz": 44100,
               "channels": 2, "clip_frames": 26460, "clip_sha256": sha, "screen": {"onset_s": 0.05}}
        row.update(changes or {})
        manifest = root / "references.json"
        manifest.write_text(json.dumps({"schema": "frankensim.instrument-references.v1",
            "files": [{"id": "synthetic-source", "family": "piano", "path": path.name,
                       "url": "https://example.invalid/synthetic-piano", "sha256": sha,
                       "bytes": path.stat().st_size, "licence": "synthetic-test-only", "clips": [row]}]}))
        return path, ["--reference-id", path.stem, "--reference-root", str(root),
                      "--reference-manifest", str(manifest)]

    def test_only_board_parameters_and_output_path_change(self):
        first = render_command(Path("renderer"), Path("score.csv"), 6, Path("a.wav"), "control")
        second = render_command(Path("renderer"), Path("score.csv"), 6, Path("b.wav"), "candidate")

        def common(argv):
            argv = list(map(str, argv))
            for flag in ("--board-band-hz", "--board-reduction", "--render"):
                offset = argv.index(flag)
                del argv[offset:offset + 2]
            return argv

        self.assertEqual(common(first), common(second))
        self.assertIn("128,64,200,400,800,1600,2300", first)
        self.assertIn("octave-pod,128,64,16,8000", second)
        for flag, value in (("--sample-rate", "48000"), ("--substeps", "4"),
                            ("--wav-format", "float32"), ("--modes", "auto"),
                            ("--acoustic-refinement-levels", "2"),
                            ("--microphone", "0.2,0.8,1.0"),
                            ("--microphone-right", "1.2,0.8,1.0")):
            self.assertEqual(first[first.index(flag) + 1], value)

    def test_matched_processes_measure_spectra_and_alternate_order(self):
        binary = self.renderer()
        dirty = {"FS_PIANO_GPU_SKIP": "7", "FS_PIANO_GPU_BENCH": "1",
                 "FS_PIANO_GPU_CHECK": "32", "FS_PIANO_GPU_REAL": "df64", "FS_PIANO_CONTACT_TRACE": "1"}
        with patch.dict(os.environ, dirty):
            code, report = self.invoke(binary, extra=["--repeats", "2"])
        self.assertEqual(code, 0, report)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["reference_verdict"], "not_evaluated")
        self.assertEqual([row["variant"] for row in report["runs"]],
                         ["control", "candidate", "candidate", "control"])
        calls = [json.loads(line) for line in binary.with_suffix(".calls").read_text().splitlines()]
        self.assertEqual(len(calls), 4)
        self.assertEqual(len({call["score"] for call in calls}), 1)
        score = list(csv.DictReader(io.StringIO(calls[0]["score"])))
        self.assertEqual(len(score), 1)
        self.assertEqual((int(score[0]["sample"]), score[0]["event"], int(score[0]["key"])),
                         (2400, "note_on", 57))
        self.assertEqual(float(score[0]["value"]), 2.0)
        for call in calls:
            env = call["env"]
            self.assertIn(env["FS_PIANO_GPU_SKIP"], (None, "0"))
            self.assertIsNone(env["FS_PIANO_GPU_BENCH"])
            self.assertIn(env["FS_PIANO_GPU_CHECK"], (None, "0"))
            self.assertEqual(env["FS_PIANO_GPU_REAL"], "double")
            self.assertIsNone(env["FS_PIANO_CONTACT_TRACE"])
            self.assertLessEqual(int(env["FS_PIANO_CPU_THREADS"]), 8)
        for row in report["runs"]:
            self.assertFalse(row["errors"])
            self.assertGreater(row["wall_seconds"], 0)
            self.assertGreater(row["peak_rss_bytes"], 0)
        for pair in report["comparisons"]:
            delta = pair["candidate_minus_control"]["power_sum"]
            self.assertGreater(delta["centroid_10ms_hz"], 2700)
            self.assertGreater(delta["fraction_above_5000_10ms"], 0.49)

    def test_invalid_payload_is_failure_even_after_successful_process_exit(self):
        for mode in ("truncated", "nonfinite", "wrong_rate"):
            with self.subTest(mode=mode):
                code, report = self.invoke(self.renderer(mode), mode)
                self.assertEqual(code, 1, report)
                self.assertEqual(report["status"], "failed")
                self.assertTrue(any(row["errors"] for row in report["runs"]))

    def test_failed_timed_out_and_wrong_backend_runs_cannot_be_comparisons(self):
        for mode, extra in (("exit", []), ("sleep", ["--timeout-seconds", "0.2"]),
                            ("fallback", ["--backend", "cuda"])):
            with self.subTest(mode=mode):
                code, report = self.invoke(self.renderer(mode), mode, extra)
                self.assertEqual(code, 1, report)
                self.assertEqual(report["status"], "failed")
                self.assertFalse(report["comparisons"])

    def test_existing_results_and_invalid_controls_are_refused_before_launch(self):
        binary = self.renderer()
        out = self.root / "existing"
        out.mkdir()
        marker = out / "keep.txt"
        marker.write_bytes(b"previous evidence\n")
        code, _ = self.invoke(binary, "existing")
        self.assertEqual(code, 2)
        self.assertEqual(marker.read_bytes(), b"previous evidence\n")
        for i, extra in enumerate((["--threads", "9"], ["--duration", "nan"],
                                   ["--check-range"], ["--onsets-ms", "50"])):
            with self.subTest(extra=extra):
                code, _ = self.invoke(binary, str(i), extra)
                self.assertEqual(code, 2)
        self.assertFalse(binary.with_suffix(".calls").exists())

    def test_music_excerpt_preserves_score_and_omits_isolated_decay_grades(self):
        binary = self.renderer()
        score = self.root / "groove.csv"
        content = "sample,event,key,value\n0,note_on,57,2\n4800,note_on,64,1\n"
        score.write_text(content)
        code, report = self.invoke(binary, extra=["--performance", str(score), "--onsets-ms", "0", "0"])
        self.assertEqual(code, 0, report)
        for row in report["runs"]:
            metrics = row["measurement"]["metrics"]["power_sum"]
            self.assertIn("fraction_above_5000_total", metrics)
            self.assertFalse(any(key.startswith(("centroid_", "decay_")) for key in metrics))
            self.assertNotIn("decay_rebounds", row["measurement"]["measurement_support"])
        for call in map(json.loads, binary.with_suffix(".calls").read_text().splitlines()):
            self.assertEqual(call["score"], content)

    def test_declared_frame_count_is_checked_independently_of_metrics(self):
        binary = self.renderer()
        code, report = self.invoke(binary)
        self.assertEqual(code, 0, report)
        command = report["runs"][0]["command"]
        wav = Path(command[command.index("--render") + 1])
        with self.assertRaises(ValueError):
            inspect_wav(wav, expected_frames=24001)

    def test_native_extensible_float_container_and_matching_gpu_receipts(self):
        for mode, extra in (("extensible", []), ("cuda", ["--backend", "cuda"])):
            with self.subTest(mode=mode):
                code, report = self.invoke(self.renderer(mode), mode, extra)
                self.assertEqual(code, 0, report)
                self.assertEqual(report["status"], "complete")
                if mode == "cuda":
                    self.assertTrue(all("CUDA, double" in row["native"]["backend"] for row in report["runs"]))

    def test_reference_ranges_gate_candidate_without_promoting_the_control(self):
        binary = self.renderer()

        def reference(name, high, decay):
            values = []
            for i in range(57600):
                t = max(0, (i - 2400) / 48000)
                value = 2 * math.exp(-decay * t) * (math.sin(2 * math.pi * 400 * t)
                                                  + high * math.sin(2 * math.pi * 6000 * t))
                values.extend((value, -value))
            payload = struct.pack(f"<{len(values)}f", *values)
            fmt = struct.pack("<HHIIHH", 3, 2, 48000, 384000, 8, 32)
            body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
            body += b"data" + struct.pack("<I", len(payload)) + payload
            path = self.root / name
            path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
            return path

        for name, high, expected in (("bracket", 1.0, "pass"), ("too_dull", 0.2, "fail")):
            refs = [reference(name + "-a.wav", high * 0.9, 7.5),
                    reference(name + "-b.wav", high * 1.1, 8.5)]
            extra = ["--duration", "1.2", "--analysis-duration", "1.0", "--check-range",
                     "--case", "synthetic-held-note", "--reference", str(refs[0]),
                     "--reference", str(refs[1]), "--onsets-ms", "50", "50", "50", "50"]
            code, report = self.invoke(binary, name, extra)
            self.assertEqual(code, int(expected == "fail"), report)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["reference_verdict"], expected)
            self.assertEqual(report["reference_verdict_by_variant"]["control"], "fail")
        before = binary.with_suffix(".calls").read_bytes()
        code, _ = self.invoke(binary, "duplicate", ["--check-range", "--case", "synthetic-held-note",
                                                   "--reference", str(refs[0]), "--reference", str(refs[0])])
        self.assertEqual(code, 2)
        self.assertEqual(binary.with_suffix(".calls").read_bytes(), before)

    def test_screened_native_rate_reference_infers_case_and_reports_distances(self):
        binary = self.renderer()
        reference, flags = self.corpus()
        original = reference.read_bytes()
        code, report = self.invoke(binary, extra=[*flags, "--duration", "0.8",
                                                  "--onsets-ms", "50", "50", "50"], short=False)
        self.assertEqual(code, 0, report)
        self.assertEqual(report["note_midi"], 67)
        self.assertEqual(report["hammer_velocity_m_s"], 2.0)
        self.assertTrue(report["velocity_basis"].startswith("nominal_mf"))
        self.assertIn("not_measured_reference_hammer_speed", report["velocity_basis"])
        self.assertEqual(report["analysis_band_hz"], [0, 22050])
        self.assertLessEqual(report["analysis_frames"], round(0.55 * 48000))
        self.assertGreaterEqual(report["analysis_frames"], round(0.21 * 48000))
        self.assertEqual(report["references"][0]["wav"]["sample_rate_hz"], 44100)
        self.assertEqual(report["reference_verdict"], "not_evaluated")
        self.assertEqual(reference.read_bytes(), original)
        self.assertEqual(len(report["reference_diagnostics"]), 1)
        diagnostic = report["reference_diagnostics"][0]
        self.assertEqual((diagnostic["repeat"], diagnostic["reference_index"]), (1, 0))
        key = "centroid_10ms_hz"
        rows = {row["variant"]: row["measurement"]["metrics"]["power_sum"][key]
                for row in report["runs"]}
        value = report["references"][0]["metrics"]["power_sum"][key]
        for variant in ("control", "candidate"):
            self.assertAlmostEqual(diagnostic[variant + "_minus_reference"]["power_sum"][key],
                                   rows[variant] - value)
        improvement = abs(rows["control"] - value) - abs(rows["candidate"] - value)
        self.assertAlmostEqual(diagnostic["absolute_error_reduction"]["power_sum"][key], improvement)
        self.assertGreater(improvement, 2700)
        markdown = (self.root / "out" / "report.md").read_text()
        self.assertIn("synthetic-piano-G4-mf", markdown)
        self.assertIn("| Recording | Control minus recording | Candidate minus recording |", markdown)

    def test_screened_manifest_refusals_happen_before_any_render(self):
        binary = self.renderer()
        changes = [{"status": "INVALID"}, {"clip_sha256": "0" * 64}, {"clip_frames": 26459},
                   {"sample_rate_hz": 48000}, {"channels": 1}, {"family": "violin"}, {"kind": "sustained"}]
        for i, change in enumerate(changes):
            with self.subTest(change=change):
                _, flags = self.corpus(f"corpus-{i}", change)
                code, _ = self.invoke(binary, f"out-{i}", flags)
                self.assertEqual(code, 2)
        _, flags = self.corpus("wrong-note")
        code, _ = self.invoke(binary, "mismatch", [*flags, "--note", "68"])
        self.assertEqual(code, 2)
        self.assertFalse(binary.with_suffix(".calls").exists())

    def test_corpus_cannot_supply_a_matched_range_or_invent_missing_tail(self):
        binary = self.renderer()
        _, flags = self.corpus()
        for name, extra in (("range", ["--check-range", "--case", "synthetic-held-note"]),
                            ("tail", ["--duration", "0.8", "--analysis-duration", "0.7"])):
            with self.subTest(name=name):
                code, _ = self.invoke(binary, name, [*flags, *extra])
                self.assertEqual(code, 2)
        self.assertFalse(binary.with_suffix(".calls").exists())

    def test_raw_native_rate_reference_keeps_render_rate_fixed(self):
        binary = self.renderer()
        reference, _ = self.corpus()
        code, report = self.invoke(binary, extra=["--reference", str(reference),
                                                  "--onsets-ms", "50", "50", "50"])
        self.assertEqual(code, 0, report)
        self.assertEqual(report["analysis_band_hz"], [0, 22050])
        self.assertEqual(report["references"][0]["wav"]["sample_rate_hz"], 44100)
        self.assertTrue(all(row["measurement"]["wav"]["sample_rate_hz"] == 48000
                            for row in report["runs"]))
        self.assertEqual(report["reference_verdict"], "not_evaluated")
        self.assertEqual(len(report["reference_diagnostics"]), 1)

    def test_recording_noise_cannot_be_a_treble_target_or_range_pass(self):
        references = []
        for seed in (13, 29):
            rng = random.Random(seed)
            samples = []
            for i in range(24000):
                t = (i - 2400) / 48000
                tone = math.sin(2 * math.pi * 400 * t) if 0 <= t < 0.08 else 0
                samples.extend((tone + rng.gauss(0, 1e-4), -tone + rng.gauss(0, 1e-4)))
            payload = struct.pack(f"<{len(samples)}f", *samples)
            fmt = struct.pack("<HHIIHH", 3, 2, 48000, 384000, 8, 32)
            body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
            body += b"data" + struct.pack("<I", len(payload)) + payload
            path = self.root / f"noisy-reference-{seed}.wav"
            path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
            references.append(path)
        code, report = self.invoke(self.renderer(), extra=[
            "--reference", str(references[0]), "--reference", str(references[1]),
            "--onsets-ms", "50", "50", "50", "50", "--check-range",
            "--case", "synthetic-note-then-background"])
        self.assertEqual(code, 1, report)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["reference_verdict"], "fail")
        for reference in report["references"]:
            self.assertIsNone(reference["metrics"]["power_sum"]["centroid_200ms_hz"])
            self.assertIsNone(reference["metrics"]["power_sum"]["fraction_above_5000_200ms"])
            unsupported = reference["measurement_support"]["unavailable_metrics"]["power_sum"]
            self.assertIn("centroid_200ms_hz", unsupported)
        for row in report["reference_diagnostics"]:
            self.assertIsNone(row["absolute_error_reduction"]["power_sum"]["centroid_200ms_hz"])
        markdown = (self.root / "out" / "report.md").read_text()
        self.assertIn("## Measurement support", markdown)
        self.assertIn("background", markdown.lower())


if __name__ == "__main__":
    unittest.main()
