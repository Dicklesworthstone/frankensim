"""Production bank discovery, receipt binding and matched-strike comparisons."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np
from scipy.io import wavfile

import percussion_bank as bank
from percussion_bench import digest, grade_wavs


def planned(label, velocity, pos, command):
    name = f"{label}_v{velocity:03d}_p{pos}"
    return {"tool": "percussion", "name": name, "out": f"/old/render/drums/{name}.wav",
            "argv": [command, "960", "{FULL_SCALE_PA}", "--strike-speed-m-s", str(velocity / 32),
                     "--strike-position-m", str(pos / 10), "0.01"],
            "frames": 960, "channels": 1, "full_scale_pa": 200}


def production(work, jobs):
    layers = {}
    for job in jobs:
        label, velocity, _ = job["name"].rsplit("_", 2)
        layers.setdefault(label, {}).setdefault(int(velocity[1:]), []).append(Path(job["out"]).name)
    doc = {"schema": "mtdt.frankensim_render.plan.v1", "tier": "final", "jobs": jobs,
           "drums": {"pieces": {p: {"layers": [{"velocity": v, "wavs": wavs} for v, wavs in group.items()]}
                                for p, group in layers.items()}}}
    (work / "plan.json").write_text(json.dumps(doc))
    (work / "binaries.json").write_text(json.dumps({"percussion": {"sha256": "a" * 64}}))
    return doc


class ProductionBank(unittest.TestCase):
    def test_pressure_bank_uses_the_exported_wav_scale_and_matching_strike(self):
        """G3. A moved bank agrees with the individual pressure check."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "drums").mkdir()
            (work / "logs").mkdir()
            jobs = [planned("snare", 64, 0, "snare"), planned("snare", 80, 0, "snare"),
                    planned("snare-off", 64, 0, "snare-off")]
            doc = production(work, jobs)
            doc["input_sha256"] = {}
            wavs = []
            for job, hz in zip(jobs, (3600, 3600, 900), strict=True):
                name = job["name"]
                score = work / "drums" / (name + ".csv")
                score.write_text("time_s,speed_m_s\n0,2.5\n")
                old_score = "/old/render/drums/" + score.name
                doc["input_sha256"][old_score] = digest(score)
                job.update(renderer="vkplate-cpu", frames=24000, full_scale_pa=1.0,
                           drum_head_model="preset-recording-fitted",
                           argv=[job["argv"][0], old_score, "{OUT}", "0.5", "--preset-heads",
                                 "--backend", "cpu", "--airy", "f64"])
                wav = work / "drums" / (name + ".wav")
                t = np.arange(job["frames"]) / 48000
                wavfile.write(wav, 48000, (2 * np.sin(2*np.pi*hz*t) * np.exp(-12*t)).astype(np.float32))
                wavs.append(wav)
                record = dict(name=name, accepted=True, exit=0, clipped_samples=0,
                              binary_sha256="a"*64, out_sha256=digest(wav), full_scale_pa=1.0,
                              drum_head_model=job["drum_head_model"],
                              percussion_accelerator=dict(backend="cpu", device="CPU", simulations=1, seconds=.5))
                log = work / "logs" / (name + ".json")
                log.write_text(json.dumps(record))
            (work / "plan.json").write_text(json.dumps(doc))
            identity = dict(sha256="a"*64, renderer="vkplate-cpu", required_backend="cpu")
            (work / "binaries.json").write_text(json.dumps({"percussion": identity}))
            self.assertIn("--pressure-full-scale-pa", bank.grade_bank(work)["errors"][0])
            direct = grade_wavs("snare", wavs[0], wavs[-1], work / "direct", 4)
            def grade():
                out = Path(tempfile.mkdtemp(dir=work))
                return bank.grade_bank(work, out=out, pressure_full_scale_pa=4)
            report = grade()
            for shot in direct["shots"]:
                row = report["pieces"][shot["id"]]["shots"][0]
                self.assertEqual(row["strike_speed_m_s"], 2.5)
                self.assertEqual(row["pcm_sha256"], shot["wav_sha256"])
                self.assertEqual(row["metrics"], shot["metrics"])
            self.assertEqual(report["snare_wire_comparisons"][0]["value"], direct["snare_wire_comparison"]["value"])
            self.assertEqual(report["pieces"]["snare"]["unobserved_axes"], ["velocity", "position"])
            self.assertEqual(report["pieces"]["snare"]["variation"], [])
            layer = jobs[1]["argv"][1]
            layer_score = work / "drums" / Path(layer).name
            layer_score.write_text("time_s,speed_m_s\n0,2.75\n")
            doc["input_sha256"][layer] = digest(layer_score)
            (work / "plan.json").write_text(json.dumps(doc))
            comparison, = grade()["pieces"]["snare"]["variation"]
            self.assertEqual(comparison["axis"], "velocity")
            self.assertTrue(comparison["errors"], "same audio at genuinely different speeds still fails")
            for change in (dict(drum_head_model=None), dict(percussion_accelerator=dict(
                    record["percussion_accelerator"], backend="cuda")), dict(out_sha256="b"*64)):
                log.write_text(json.dumps(dict(record, **change)))
                self.assertNotIn("metrics", grade()["pieces"]["snare-off"]["shots"][0])
            log.write_text(json.dumps(record))
            score.write_text("time_s,speed_m_s\n0,3\n")
            self.assertIn("strike score", grade()["pieces"]["snare-off"]["shots"][0]["errors"][0])
            doc["input_sha256"][old_score] = digest(score)
            (work / "plan.json").write_text(json.dumps(doc))
            self.assertEqual(grade()["snare_wire_comparisons"], [])
            for events in ("0,2.5\n0.05,2.5", "0.1,2.5", "0,inf", "0,0"):
                score.write_text("time_s,speed_m_s\n" + events + "\n")
                doc["input_sha256"][old_score] = digest(score)
                (work / "plan.json").write_text(json.dumps(doc))
                rejected, = grade()["pieces"]["snare-off"]["shots"]
                self.assertIn("one strike", rejected["errors"][0])

    def test_inventory_refuses_missing_duplicate_and_unmixed_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            job = planned("tom10", 64, 0, "drum-stretch-mic")
            doc = production(work, [job])
            self.assertEqual(list(bank.inventory(doc)), ["tom-10"])
            for jobs in ([], [job, job], [job, planned("tom10", 80, 0, "drum-stretch-mic")]):
                with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                    bank.inventory(dict(doc, jobs=jobs))

    def test_accepted_receipt_must_bind_the_exact_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "drums").mkdir()
            (work / "logs").mkdir()
            job = planned("kick", 64, 0, "drum-stretch-mic")
            production(work, [job])
            name = job["name"]
            wav = work / "drums" / (name + ".wav")
            with wave.open(str(wav), "wb") as f:
                f.setparams((1, 2, 48000, 960, "NONE", ""))
                f.writeframes(b"\x10\x00\xf0\xff" * 480)
            record = dict(name=name, accepted=True, exit=0, clipped_samples=0,
                          binary_sha256="a" * 64, out_sha256=digest(wav), wall_s=4)
            log = work / "logs" / (name + ".json")
            log.write_text(json.dumps(record))
            report = bank.grade_bank(work)
            shot = report["pieces"]["kick"]["shots"][0]
            self.assertEqual(shot["frames"], 960)
            self.assertIn("metrics", shot)
            self.assertEqual(shot["wall_seconds_per_audio_second"], 200)
            self.assertEqual(report["audio_verdict"], "fail")
            log.write_text(json.dumps(dict(record, out_sha256="0" * 64)))
            shot = bank.grade_bank(work)["pieces"]["kick"]["shots"][0]
            self.assertNotIn("metrics", shot)
            self.assertIn("producer receipt", shot["errors"][0])

    def test_actual_velocity_and_position_pairs_and_missing_wire_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            jobs = [planned("snare", v, p, "snare-mic") for v in (64, 96) for p in (0, 1)]
            off = planned("snare-off", 64, 0, "snare-off-mic")
            production(work, jobs + [off])

            def fixed_shot(work, job, piece, renderer, spec):
                return {"id": job["name"], "errors": [], "metrics": {
                    "fraction_above_2000": 0.1, "fraction_3000_10000": 0.1}}

            with patch.object(bank, "measure", side_effect=fixed_shot):
                report = bank.grade_bank(work)
                self.assertEqual(report["audio_verdict"], "fail")
                self.assertEqual(len(report["pieces"]["snare"]["variation"]), 4)
                self.assertEqual(report["pieces"]["snare"]["unobserved_axes"], [])
                self.assertEqual(len(report["snare_wire_comparisons"]), 1)
                self.assertEqual(len(report["unpaired_snare_shots"]), 3)
                self.assertIn("ride", report["absent_pieces"])
                off["argv"][-1] = "0.05"
                production(work, jobs + [off])
                self.assertEqual(bank.grade_bank(work)["snare_wire_comparisons"], [])


if __name__ == "__main__":
    unittest.main()
