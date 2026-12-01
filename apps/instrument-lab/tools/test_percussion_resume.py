"""Recovery of successful native shots after a partial acceptance run."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import percussion_bench as bench
from percussion_cases import cases, public_piece


class PercussionResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.binary = self.root / "renderer"
        # Deterministic, low-frequency PCM that should fail the real audio gates.
        self.binary.write_text('''#!/usr/bin/env python3
import io, json, struct, sys, wave
count = int(sys.argv[2])
pcm = struct.pack("<32h", *([3000]*16 + [-3000]*16))
buf = io.BytesIO()
with wave.open(buf, "wb") as wav:
    wav.setparams((1, 2, 48000, count, "NONE", ""))
    wav.writeframes((pcm * (count//32+1))[:2*count])
sys.stdout.buffer.write(buf.getvalue())
print("percussion_wav_receipt "+json.dumps(dict(schema="frankensim-percussion-wav-receipt-v1",
      bench_verdict="not_run",command=sys.argv[1],frames=count,sample_rate_hz=48000,
      structural_mode_count=2,fitted_acoustic_band_hz=[40,350])),file=sys.stderr)
''')
        self.binary.chmod(0o755)

    def test_interrupt_then_resume_preserves_original_timings_and_regrades(self):
        previous = self.root / "first"
        native_render = bench.render
        calls = 0

        def interrupt(*args):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt
            return native_render(*args)

        with patch.object(bench, "render", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            bench.bench(self.binary, previous, 60, ["kick"])
        checkpoints = sorted(previous.glob("*.checkpoint.json"))
        self.assertEqual(len(checkpoints), 2)
        self.assertFalse((previous / "bench.json").exists())
        with patch.object(bench, "render", wraps=native_render) as run:
            report = bench.bench(self.binary, self.root / "retry", 60, ["kick"], resume_from=previous)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(report["reused_shots"], 2)
        self.assertEqual(report["bench_verdict"], "fail")
        shots = report["pieces"]["kick"]["shots"]
        self.assertEqual([s["wall_seconds"] for s in shots[:2]],
                         [json.loads(f.read_text())["wall_seconds"] for f in checkpoints])
        self.assertTrue(all("metrics" in s and s["errors"] for s in shots))
        self.assertEqual(report["native_render_seconds"], sum(s["wall_seconds"] for s in shots))

    def test_corrupt_shot_or_changed_binary_is_rerendered(self):
        previous = self.root / "first"
        bench.bench(self.binary, previous, 60, ["kick"])
        (previous / "kick-v0-p0.wav").write_bytes(b"truncated")
        (previous / "kick-v0-p1.log").write_text("changed log")
        retry = self.root / "retry"
        report = bench.bench(self.binary, retry, 60, ["kick"], resume_from=previous)
        self.assertEqual(report["reused_shots"], 2)
        with self.binary.open("a") as f:
            f.write("# rebuilt\n")
        report = bench.bench(self.binary, self.root / "rebuilt", 60, ["kick"], resume_from=retry)
        self.assertEqual(report["reused_shots"], 0)

    def test_nested_hat_profiles_bind_the_key_across_output_paths(self):
        ids = []
        for label in ["fresh", "again"]:
            path = self.root / label
            path.mkdir()
            spec = public_piece("hihat-pedal", path)
            shot = next(cases("hihat-pedal", spec, path, path))
            ids.append(bench.public_render_key(shot, "renderer"))
        self.assertEqual(*ids)
        with (path / "hihat-pedal.profile").open("a") as f:
            f.write("# different profile bytes\n")
        self.assertNotEqual(ids[0], bench.public_render_key(shot, "renderer"))

    def test_original_times_still_count_towards_budget(self):
        previous = self.root / "first"
        bench.bench(self.binary, previous, 60, ["kick"])
        for path in previous.glob("*.checkpoint.json"):
            receipt = json.loads(path.read_text())
            receipt["wall_seconds"] = 25
            path.write_text(json.dumps(receipt))
        report = bench.bench(self.binary, self.root / "again", 60, ["kick"], resume_from=previous)
        self.assertEqual(report["reused_shots"], 4)
        self.assertEqual(report["native_render_seconds"], 100)
        self.assertIn("exceeds shard budget", report["pieces"]["kick"]["error"])
