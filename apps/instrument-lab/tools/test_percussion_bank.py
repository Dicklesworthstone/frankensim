"""Production bank discovery, receipt binding and matched-strike comparisons."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import percussion_bank as bank
from percussion_bench import digest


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
