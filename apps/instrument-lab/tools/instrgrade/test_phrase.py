#!/usr/bin/env python3
"""Unit and contract tests for M7.1-W4 phrase grading (`instrgrade/phrase.py`).

Covers every named unit test in `frankensim-irp-v5-instrument-realism-pexfp.12`:
  - test_legato_vs_detached (G1)
  - test_glide_trajectory (G1)
  - test_onset_interval_error (G1)
  - test_dynamics_change (G1)
  - test_tongued_vs_slurred_attack (G1)
  - test_dtw_alignment_with_extra_note (G0)
  - test_identity_and_invariance (G3)
  - test_real_vs_real_string_scales (G2, requires IRP_UIOWA_WAV48)
  - test_blocked_reference_refused (G0)
plus frozen-reference hash/segment enforcement and `data/instruments/phrases/index.json` honesty.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from instrgrade import hz_of, midi_of  # noqa: E402
from phrase import (  # noqa: E402
    ReferenceBlocked,
    ReferenceNotFrozen,
    SR,
    SegmentationMismatch,
    grade_phrase,
    grade_phrase_arrays,
    load_phrase_index,
)

REPO_ROOT = _HERE.parents[3]
INDEX_PATH = REPO_ROOT / "data" / "instruments" / "phrases" / "index.json"
REFS_PATH = REPO_ROOT / "data" / "instruments" / "references.json"


def _synth_harmonic_phrase(
    notes: list[tuple[float, float, float]],
    *,
    sr: int = SR,
    n_harmonics: int = 12,
    gap_s: float = 0.0,
    crossfade_s: float = 0.0,
    glide_s: float = 0.0,
    lead_silence_s: float = 0.05,
    tail_silence_s: float = 0.05,
    fade_edge_s: float = 0.008,
    onset_burst_idx: int | None = None,
    burst_amp: float = 0.28,
    burst_dur_s: float = 0.032,
    seed: int = 12345,
) -> np.ndarray:
    """Synthesize a deterministic 1/n-harmonic monophonic phrase for G1/G3 unit oracles.

    `notes` is a list of `(f0_hz, dur_s, amp)` tuples.
    - When `gap_s > 0`, notes are separated by exact silent gaps (detached).
    - When `crossfade_s > 0`, adjacent notes overlap with raised-cosine crossfade (true legato).
    - When `glide_s > 0`, phase-continuous linear log-frequency portamento spans `glide_s`
      centered on each note boundary.
    """
    assert not (gap_s > 0 and crossfade_s > 0)
    assert not (gap_s > 0 and glide_s > 0)

    if glide_s > 0 or (gap_s == 0.0 and crossfade_s == 0.0):
        # Phase-continuous synthesis.
        total_note_s = sum(d for _, d, _ in notes)
        n_lead = int(round(lead_silence_s * sr))
        n_tail = int(round(tail_silence_s * sr))
        n_body = int(round(total_note_s * sr))
        f_curve = np.zeros(n_body, dtype=np.float64)
        a_curve = np.zeros(n_body, dtype=np.float64)
        bounds = [0]
        cur = 0.0
        for f0, dur, amp in notes:
            i0 = int(round(cur * sr))
            cur += dur
            i1 = min(n_body, int(round(cur * sr)))
            f_curve[i0:i1] = f0
            a_curve[i0:i1] = amp
            bounds.append(i1)
        if glide_s > 0.0:
            half = int(round(0.5 * glide_s * sr))
            for k in range(len(notes) - 1):
                b = bounds[k + 1]
                g0 = max(bounds[k], b - half)
                g1 = min(bounds[k + 2], b + half)
                if g1 > g0:
                    f_a = notes[k][0]
                    f_b = notes[k + 1][0]
                    u = np.linspace(0.0, 1.0, g1 - g0, endpoint=False)
                    # Linear pitch (log-frequency / cents) portamento of exact duration glide_s.
                    f_curve[g0:g1] = f_a * (f_b / f_a) ** u
                    a_curve[g0:g1] = notes[k][2] * (1.0 - u) + notes[k + 1][2] * u
        # Smooth outer phrase edges.
        nf = max(1, min(int(round(fade_edge_s * sr)), n_body // 4))
        a_curve[:nf] *= 0.5 * (1.0 - np.cos(math.pi * np.arange(nf) / nf))
        a_curve[-nf:] *= 0.5 * (1.0 + np.cos(math.pi * np.arange(nf) / nf))
        phase = 2.0 * math.pi * np.cumsum(f_curve) / float(sr)
        body = np.zeros(n_body, dtype=np.float64)
        nyq = 0.46 * sr
        for h in range(1, n_harmonics + 1):
            mask = (h * f_curve) < nyq
            body += np.where(mask, np.sin(h * phase) / float(h), 0.0)
        body *= a_curve
        out = np.concatenate([np.zeros(n_lead), body, np.zeros(n_tail)])
        onsets = [n_lead + b for b in bounds[:-1]]
    else:
        # Individual note tones combined with either silent gaps or crossfaded overlap.
        onsets_s: list[float] = []
        t_cur = lead_silence_s
        for idx, (_, dur, _) in enumerate(notes):
            onsets_s.append(t_cur)
            if idx + 1 < len(notes):
                t_cur += dur + gap_s - crossfade_s
            else:
                t_cur += dur
        total_n = int(round((t_cur + tail_silence_s) * sr))
        out = np.zeros(total_n, dtype=np.float64)
        onsets = [int(round(t * sr)) for t in onsets_s]
        for idx, (f0, dur, amp) in enumerate(notes):
            i0 = onsets[idx]
            n_seg = int(round(dur * sr))
            i1 = min(total_n, i0 + n_seg)
            m = i1 - i0
            t = np.arange(m, dtype=np.float64) / float(sr)
            tone = np.zeros(m, dtype=np.float64)
            for h in range(1, n_harmonics + 1):
                if h * f0 >= 0.46 * sr:
                    break
                tone += np.sin(2.0 * math.pi * h * f0 * t) / float(h)
            env = np.full(m, amp, dtype=np.float64)
            fade_in_s = crossfade_s if (crossfade_s > 0 and idx > 0) else fade_edge_s
            fade_out_s = crossfade_s if (crossfade_s > 0 and idx + 1 < len(notes)) else fade_edge_s
            n_in = max(1, min(int(round(fade_in_s * sr)), m // 2))
            n_out = max(1, min(int(round(fade_out_s * sr)), m // 2))
            env[:n_in] *= 0.5 * (1.0 - np.cos(math.pi * np.arange(n_in) / n_in))
            env[-n_out:] *= 0.5 * (1.0 + np.cos(math.pi * np.arange(n_out) / n_out))
            out[i0:i1] += tone * env

    if onset_burst_idx is not None:
        rng = np.random.default_rng(seed)
        nb = int(round(burst_dur_s * sr))
        b0 = onsets[onset_burst_idx]
        b1 = min(len(out), b0 + nb)
        raw = rng.standard_normal(b1 - b0)
        # High-pass-ish difference filter to put consonant/tongued burst energy cleanly in 1-10 kHz.
        burst = np.diff(raw, prepend=raw[0])
        burst /= max(float(np.std(burst)), 1e-12)
        win = np.hanning(len(burst))
        out[b0:b1] += burst_amp * win * burst

    return out


def _write_wav_f32(path: Path, x: np.ndarray, sr: int = SR) -> str:
    data = np.asarray(x, dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    payload = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    raw = b"RIFF" + struct.pack("<I", len(payload)) + payload
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class PhraseGraderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.note_names = ["C4", "D4", "E4", "G4"]
        self.f0s = [hz_of(midi_of(n)) for n in self.note_names]
        self.base_notes = [(f, 0.30, 0.35) for f in self.f0s]
        self.spec = {
            "phrase_id": "synth-4note-cdeg",
            "notes": self.note_names,
            "articulations": ["slur", "slur", "slur"],
        }

    def test_legato_vs_detached(self) -> None:
        """G1: legato vs 40 ms gaps -> level_dip_db diff >= 20 dB and overlap_ms sign flips; self == 0."""
        legato = _synth_harmonic_phrase(self.base_notes, crossfade_s=0.025)
        detached = _synth_harmonic_phrase(self.base_notes, gap_s=0.040)

        self_res = grade_phrase_arrays(legato, legato, self.spec, sr=SR)
        for tr in self_res.transitions:
            self.assertEqual(tr.level_dip_err_db, 0.0)
            self.assertEqual(tr.overlap_err_ms, 0.0)
            self.assertEqual(tr.onset_interval_err_ms, 0.0)
            self.assertEqual(tr.glide_cents_rms, 0.0)
            self.assertEqual(tr.next_attack_erb_db, 0.0)

        cmp_res = grade_phrase_arrays(legato, detached, self.spec, sr=SR)
        self.assertEqual(len(cmp_res.transitions), 3)
        for tr in cmp_res.transitions:
            self.assertGreaterEqual(
                tr.ref_level_dip_db - tr.level_dip_db,
                20.0,
                f"expected >= 20 dB dip difference, got legato={tr.level_dip_db:.2f} detached={tr.ref_level_dip_db:.2f}",
            )
            self.assertGreater(tr.overlap_ms, 0.0, f"expected positive legato overlap, got {tr.overlap_ms:.2f} ms")
            self.assertLess(tr.ref_overlap_ms, -30.0, f"expected ~-40 ms detached overlap, got {tr.ref_overlap_ms:.2f} ms")

    def test_glide_trajectory(self) -> None:
        """G1: 80 ms linear portamento vs instant step -> glide_cents_rms >= 50 c; duration 80 +/- 5 ms."""
        notes = [(hz_of(midi_of(n)), 0.34, 0.35) for n in ["C4", "E4", "A4", "E4"]]
        spec = {"phrase_id": "glide-80ms", "notes": ["C4", "E4", "A4", "E4"]}
        glided = _synth_harmonic_phrase(notes, glide_s=0.080)
        stepped = _synth_harmonic_phrase(notes, glide_s=0.0)

        res = grade_phrase_arrays(glided, stepped, spec, sr=SR)
        self.assertEqual(len(res.transitions), 3)
        for tr in res.transitions:
            self.assertGreaterEqual(
                tr.glide_cents_rms,
                50.0,
                f"expected glide_cents_rms >= 50 c on {tr.from_note}->{tr.to_note}, got {tr.glide_cents_rms:.2f}",
            )
            self.assertAlmostEqual(
                tr.transition_ms,
                80.0,
                delta=5.0,
                msg=f"expected 80 +/- 5 ms glide on {tr.from_note}->{tr.to_note}, got {tr.transition_ms:.2f} ms",
            )

    def test_onset_interval_error(self) -> None:
        """G1: onsets displaced by +15 ms -> IOI error 15 +/- 1 ms."""
        ref_notes = [(f, 0.28, 0.35) for f in self.f0s]
        # Lengthen each note by +15 ms so every inter-onset interval shifts by exactly +15 ms.
        sim_notes = [(f, 0.295, 0.35) for f in self.f0s]
        ref_x = _synth_harmonic_phrase(ref_notes, gap_s=0.045)
        sim_x = _synth_harmonic_phrase(sim_notes, gap_s=0.045)

        res = grade_phrase_arrays(sim_x, ref_x, self.spec, sr=SR)
        for tr in res.transitions:
            self.assertAlmostEqual(
                tr.onset_interval_err_ms,
                15.0,
                delta=1.0,
                msg=f"expected +15 +/- 1 ms IOI error, got {tr.onset_interval_err_ms:.3f} ms",
            )

    def test_dynamics_change(self) -> None:
        """G1: crescendo +6 dB over 4 notes recovered within 0.5 dB per note."""
        target_db = [0.0, 2.0, 4.0, 6.0]
        ref_notes = [(f, 0.30, 0.25) for f in self.f0s]
        sim_notes = [(f, 0.30, 0.25 * (10.0 ** (db / 20.0))) for f, db in zip(self.f0s, target_db)]
        ref_x = _synth_harmonic_phrase(ref_notes, gap_s=0.035)
        sim_x = _synth_harmonic_phrase(sim_notes, gap_s=0.035)

        res = grade_phrase_arrays(sim_x, ref_x, self.spec, sr=SR)
        for nr, expected_db in zip(res.notes, target_db):
            self.assertAlmostEqual(
                nr.level_err_db,
                expected_db,
                delta=0.5,
                msg=f"note {nr.spec_note}: expected {expected_db:.1f} dB, got {nr.level_err_db:.3f} dB",
            )

    def test_tongued_vs_slurred_attack(self) -> None:
        """G1: onset noise burst on note 2 (index 1) only -> next_attack_erb_db >= 3 dB there, <= 0.05 dB elsewhere."""
        slurred = _synth_harmonic_phrase(self.base_notes, gap_s=0.040)
        tongued = _synth_harmonic_phrase(self.base_notes, gap_s=0.040, onset_burst_idx=1, burst_amp=0.30)

        res = grade_phrase_arrays(tongued, slurred, self.spec, sr=SR)
        self.assertGreaterEqual(res.transitions[0].next_attack_erb_db, 3.0)
        self.assertLessEqual(res.transitions[1].next_attack_erb_db, 0.05)
        self.assertLessEqual(res.transitions[2].next_attack_erb_db, 0.05)

    def test_dtw_alignment_with_extra_note(self) -> None:
        """G0: inserted grace note is aligned out and reported; mismatch beyond spec raises SegmentationMismatch."""
        ref_x = _synth_harmonic_phrase(self.base_notes, gap_s=0.040)
        # Insert a 55 ms F#4 grace note before G4.
        with_grace = [
            self.base_notes[0],
            self.base_notes[1],
            self.base_notes[2],
            (hz_of(midi_of("Gb4")), 0.055, 0.30),
            self.base_notes[3],
        ]
        sim_grace = _synth_harmonic_phrase(with_grace, gap_s=0.040)

        # Strict default (max_extra_notes=0) refuses the extra note.
        with self.assertRaises(SegmentationMismatch):
            grade_phrase_arrays(sim_grace, ref_x, self.spec, sr=SR)

        # Allowing 1 grace note aligns it out explicitly without merging into G4.
        spec_grace = dict(self.spec, max_extra_notes=1, grace_max_dur_s=0.10)
        res = grade_phrase_arrays(sim_grace, ref_x, spec_grace, sr=SR)
        self.assertEqual(res.alignment["method"], "dtw")
        self.assertEqual(len(res.alignment["extra_sim_notes"]), 1)
        extra = res.alignment["extra_sim_notes"][0]
        self.assertEqual(extra["detected_index"], 3)
        self.assertAlmostEqual(extra["mean_f0_hz"], hz_of(midi_of("Gb4")), delta=8.0)
        self.assertAlmostEqual(res.notes[3].mean_f0_hz, hz_of(midi_of("G4")), delta=2.0)

        # Two inserted notes exceed max_extra_notes=1 and raise SegmentationMismatch.
        with_two = [
            self.base_notes[0],
            (hz_of(midi_of("Db4")), 0.055, 0.30),
            self.base_notes[1],
            self.base_notes[2],
            (hz_of(midi_of("Gb4")), 0.055, 0.30),
            self.base_notes[3],
        ]
        sim_two = _synth_harmonic_phrase(with_two, gap_s=0.040)
        with self.assertRaises(SegmentationMismatch):
            grade_phrase_arrays(sim_two, ref_x, spec_grace, sr=SR)

        # A missing note always raises SegmentationMismatch.
        sim_short = _synth_harmonic_phrase(self.base_notes[:3], gap_s=0.040)
        with self.assertRaises(SegmentationMismatch):
            grade_phrase_arrays(sim_short, ref_x, spec_grace, sr=SR)

    def test_identity_and_invariance(self) -> None:
        """G3: self == 0; +20 c -> ERB distance < 1 dB; +10 ms global shift -> onset interval errors < 2 ms."""
        base = _synth_harmonic_phrase(self.base_notes, gap_s=0.040)
        self_res = grade_phrase_arrays(base, base, self.spec, sr=SR)
        self.assertEqual(self_res.alignment["cost"], 0.0)
        for nr in self_res.notes:
            self.assertEqual(nr.pitch_err_cents, 0.0)
            self.assertEqual(nr.level_err_db, 0.0)
            self.assertEqual(nr.attack_erb_db, 0.0)
            self.assertEqual(nr.sustain_erb_db, 0.0)

        # +20 cents pitch shift invariance.
        ratio = 2.0 ** (20.0 / 1200.0)
        shifted_pitch_notes = [(f * ratio, d, a) for f, d, a in self.base_notes]
        up_20c = _synth_harmonic_phrase(shifted_pitch_notes, gap_s=0.040)
        p_res = grade_phrase_arrays(up_20c, base, self.spec, sr=SR)
        for nr in p_res.notes:
            self.assertAlmostEqual(nr.pitch_err_cents, 20.0, delta=1.5)
            self.assertLess(nr.sustain_erb_db, 1.0, f"{nr.spec_note} sustain ERB {nr.sustain_erb_db:.3f} >= 1 dB")
        for tr in p_res.transitions:
            self.assertLess(tr.next_attack_erb_db, 1.0, f"attack ERB {tr.next_attack_erb_db:.3f} >= 1 dB")

        # +10 ms global time shift invariance.
        pad = np.zeros(int(round(0.010 * SR)), dtype=np.float64)
        shifted_time = np.concatenate([pad, base])
        t_res = grade_phrase_arrays(shifted_time, base, self.spec, sr=SR)
        for tr in t_res.transitions:
            self.assertLess(abs(tr.onset_interval_err_ms), 2.0)

    def test_blocked_reference_refused(self) -> None:
        """G0: grading against a BLOCKED family reference raises ReferenceBlocked."""
        with self.assertRaises(ReferenceBlocked):
            grade_phrase("unused.wav", "BLOCKED (no licensed phrase reference)", self.spec)
        with self.assertRaises(ReferenceBlocked):
            grade_phrase("unused.wav", {"status": "BLOCKED", "reason": "needs TU Berlin license"}, self.spec)

    def test_unfrozen_and_tampered_reference_refused_and_valid_wav_passes(self) -> None:
        """G0: missing sha256, missing segment_times_s, or wrong sha256 raises ReferenceNotFrozen."""
        base = _synth_harmonic_phrase(self.base_notes, gap_s=0.040)
        with tempfile.TemporaryDirectory() as td:
            sim_wav = Path(td) / "sim.wav"
            ref_wav = Path(td) / "ref.wav"
            _write_wav_f32(sim_wav, base)
            ref_sha = _write_wav_f32(ref_wav, base)

            with self.assertRaises(ReferenceNotFrozen):
                grade_phrase(sim_wav, {"sha256": ref_sha, "segment_times_s": None}, self.spec, ref_wav_path=ref_wav)

            with self.assertRaises(ReferenceNotFrozen):
                grade_phrase(
                    sim_wav,
                    {"sha256": "0" * 64, "segment_times_s": [[0.05, 0.35]]},
                    self.spec,
                    ref_wav_path=ref_wav,
                )

            frozen_ref = {
                "status": "FROZEN",
                "sha256": ref_sha,
                "licence": "synthetic-unit-oracle",
                "segment_times_s": [[0.05, 0.35], [0.39, 0.69], [0.73, 1.03], [1.07, 1.37]],
            }
            ruler = {
                "tolerances": {
                    "onset_interval_err_ms": 5.0,
                    "transition_err_ms": 10.0,
                    "glide_cents_rms": 25.0,
                    "level_dip_err_db": 3.0,
                    "next_attack_erb_db": 2.0,
                    "overlap_err_ms": 10.0,
                }
            }
            res = grade_phrase(sim_wav, frozen_ref, self.spec, ref_wav_path=ref_wav, ruler=ruler)
            self.assertEqual(res.verdict, "pass")
            self.assertEqual(len(res.notes), 4)
            self.assertEqual(len(res.transitions), 3)

            # Without a ruler, verdict stays honest "indeterminate" rather than fabricating "pass".
            res_no_ruler = grade_phrase(sim_wav, frozen_ref, self.spec, ref_wav_path=ref_wav)
            self.assertEqual(res_no_ruler.verdict, "indeterminate")

    def test_index_json_schema_and_honesty(self) -> None:
        """G0: data/instruments/phrases/index.json covers all 27 families with real sha256s or BLOCKED."""
        self.assertTrue(INDEX_PATH.is_file(), f"missing {INDEX_PATH}")
        doc = load_phrase_index(INDEX_PATH)
        self.assertEqual(doc["schema"], "frankensim.instrument-phrases.v1")
        fams = doc["families"]
        self.assertGreaterEqual(len(fams), 27)
        refs_doc = json.loads(REFS_PATH.read_text(encoding="utf-8"))
        ref_by_id = {f["id"]: f for f in refs_doc["files"]}

        required_kinds = {"scale", "slur", "articulation_change", "dynamics_change"}
        for fam, entries in fams.items():
            kinds = {e["kind"] for e in entries}
            self.assertEqual(kinds, required_kinds, f"family {fam} missing phrase kinds")
            for e in entries:
                self.assertIn(e["split"], ("dev", "held-out"))
                perf = e.get("performance_path")
                if perf is not None:
                    self.assertTrue((REPO_ROOT / perf).is_file(), f"missing performance file {perf}")
                ref = e["reference"]
                if isinstance(ref, str):
                    self.assertTrue(ref.startswith("BLOCKED ("), f"{fam}/{e['phrase_id']} invalid ref string: {ref}")
                else:
                    rid = ref["reference_id"]
                    self.assertIn(rid, ref_by_id, f"unknown reference_id {rid}")
                    self.assertEqual(ref["sha256"], ref_by_id[rid]["sha256"])
                    self.assertEqual(ref["url"], ref_by_id[rid]["url"])
                    self.assertEqual(ref["licence"], ref_by_id[rid]["licence"])
                    pair = ref.get("real_vs_real_pair")
                    if pair is not None:
                        pid = pair["reference_id"]
                        self.assertIn(pid, ref_by_id, f"unknown pair reference_id {pid}")
                        self.assertEqual(pair["sha256"], ref_by_id[pid]["sha256"])
                        self.assertEqual(pair["url"], ref_by_id[pid]["url"])
                        self.assertEqual(pair["licence"], ref_by_id[pid]["licence"])
                    # Unfrozen scales must cleanly refuse grading until segment_times_s is committed.
                    if ref.get("segment_times_s") is None:
                        with self.assertRaises(ReferenceNotFrozen):
                            grade_phrase("unused.wav", ref, self.spec)

    def test_real_vs_real_string_scales(self) -> None:
        """G2: pre-2012 vs 2012 UIowa violin scale -> finite transition descriptors (skipped without corpus)."""
        root_env = os.environ.get("IRP_UIOWA_WAV48")
        if not root_env:
            self.skipTest("IRP_UIOWA_WAV48 not set (off-repo UIowa WAV48 corpus required for G2 real-vs-real ruler)")
        root = Path(root_env)
        pre = sorted(root.glob("**/Violin.arco.mf.sulG.G3B3*.wav"))
        if len(pre) < 2:
            self.skipTest(f"paired pre-2012/2012 violin G3-B3 scales not found under {root}")
        from instrgrade import load as load_wav

        spec = {"phrase_id": "uiowa-violin-sulg-g3b3", "notes": ["G3", "Ab3", "A3", "Bb3", "B3"], "max_extra_notes": 1}
        res = grade_phrase_arrays(load_wav(pre[0]), load_wav(pre[1]), spec, sr=SR)
        for tr in res.transitions:
            self.assertTrue(math.isfinite(tr.onset_interval_err_ms))
            self.assertTrue(math.isfinite(tr.transition_ms))
            self.assertTrue(math.isfinite(tr.glide_cents_rms))
            self.assertTrue(math.isfinite(tr.level_dip_db))
            self.assertTrue(math.isfinite(tr.next_attack_erb_db))
            self.assertTrue(math.isfinite(tr.overlap_ms))


if __name__ == "__main__":
    unittest.main()
