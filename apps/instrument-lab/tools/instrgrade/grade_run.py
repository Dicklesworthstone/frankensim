#!/usr/bin/env python3
"""Grade a list of candidate renders against the UIowa library and write figures, pairs and JSON.

usage: grade_run.py [--chain PAGE] SCRATCH CANDIDATES.json OUTDIR
--chain uses the specified Iowa session from FRANKENSIM_REFERENCES_MANIFEST (default data/instruments/references.json)
and FRANKENSIM_REFERENCE_DIR. Only single notes from that page are eligible for the
target and same-instrument comparisons. Other instruments remain library-wide contrasts.
Run with: uv run --with numpy --with matplotlib python3 -I grade_run.py ...
Each candidate: {"id", "label", "wav", "inst", "note" (name), "dyn", "art", "kind",
                 optional "sul" (string, e.g. "sulD"), "t0"/"t1" (seconds: excerpt of the wav), "chord": [names], "stagger_s"}
Optional reproduction fields: expected_db, tolerance_db, conversion_cmd,
render_git_sha, render_command, performance_sha256.
The optional render_receipt or adjacent music_render .provenance.json binds
full_scale_pa to the WAV. A declared pa_per_full_scale must agree with it.
Receipts report descriptor reproduction only, never instrument acceptance.
A note set aside in held-out-notes.json is refused unless "open_set_aside" gives a reason, which is recorded.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from instrgrade import (CONDITION_FIELDS, GRADER_VERSION, SR, cents, describe, distance, find, highpass, hz_of,
                        midi_of, nearest_instruments, performance_matches, restore_conditions, same_condition,
                        null_baselines, onset, ref_audio, rulers, write_wav)
from decompose import FAMILY, distinct_recordings, music_render_candidate, render_audio
from descriptors import GraderRefusalError
from grade_ledger import open_set_aside
from psycho import (compare_psycho_blocks, detect_candidate_calibration, evaluate_psycho_signal,
                    evaluate_psycho_wav, missing_binary_block, psycho_bin_sha256)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
except ModuleNotFoundError:
    plt = None

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--chain", metavar="PAGE")
parser.add_argument("scratch", type=Path)
parser.add_argument("candidates", type=Path)
parser.add_argument("outdir", type=Path)
args = parser.parse_args()
STARTED = time.monotonic()
S = args.scratch
CANDS = json.loads(args.candidates.read_text())
for candidate in CANDS:
    if candidate.get("radiated") is True or Path(candidate["wav"]).stem.lower().endswith("-radiated"):
        print(json.dumps(dict(error="IRPGRADE_RADIATED_CANDIDATE_REFUSED", id=candidate["id"],
                              message="DIAGNOSTIC-ONLY: never a graded render")), file=sys.stderr)
        raise SystemExit(2)
OUT = args.outdir
(OUT / "fig").mkdir(parents=True, exist_ok=True)
(OUT / "pairs").mkdir(parents=True, exist_ok=True)
WAVDIR = Path(os.environ["IRP_UIOWA_WAV48"]) if "IRP_UIOWA_WAV48" in os.environ else S / "real" / "wav48"
LIBPATH = S / "grade" / os.environ.get("LIBFILE", "library.json")
LIB = [restore_conditions(e) for e in json.loads(LIBPATH.read_text())]
TOOLDIR = Path(__file__).resolve().parent
TOOL_SHA256 = {name: hashlib.sha256((TOOLDIR / name).read_bytes()).hexdigest()
               for name in ("instrgrade.py", "descriptors.py", "psycho.py", "decompose.py", "grade_run.py", "radiate.py", "summarize.py", "buildlib.py", "uiowa-links.json")}
session = None
if args.chain is not None:
    from chain import Chain, ChainError, DEFAULT_MANIFEST, check_render, low_cutoff_descriptors
    from decompose import recording_gain_db

    if any(c.get("chord") for c in CANDS):
        raise SystemExit("IRPCHAIN_SESSION_MISMATCH: a composite chord has no single measured session")
    if not os.environ.get("FRANKENSIM_REFERENCE_DIR"):
        raise SystemExit("IRPCHAIN_AMBIENT_MISSING: set FRANKENSIM_REFERENCE_DIR")
    try:
        session = Chain.from_references(Path(os.environ.get("FRANKENSIM_REFERENCES_MANIFEST", DEFAULT_MANIFEST)),
                                        args.chain, Path(os.environ["FRANKENSIM_REFERENCE_DIR"]), LIB)
    except ChainError as exc:
        raise SystemExit(str(exc)) from None
    TOOL_SHA256["chain.py"] = hashlib.sha256((TOOLDIR / "chain.py").read_bytes()).hexdigest()
GIT = subprocess.run(["git", "-C", str(TOOLDIR), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
PSYCHO_SHA256 = psycho_bin_sha256()
CONTEXT = dict(grader_version=GRADER_VERSION, library_sha256=hashlib.sha256(LIBPATH.read_bytes()).hexdigest(),
               tool_sha256=TOOL_SHA256, psycho_bin_sha256=PSYCHO_SHA256, host=platform.node(),
               git_sha=GIT.stdout.strip() or None,
               command=[sys.executable, "-I", *sys.argv], utc=datetime.now(timezone.utc).isoformat())
RECEIPTS = []


def receipt(candidate, result, started, target=None):
    dist = result.get("distance", {})
    expected, tolerance = candidate.get("expected_db"), candidate.get("tolerance_db")
    observed = dist.get("spec_db")
    if "error" in result:
        verdict = "error"
    elif expected is None:
        verdict = "measured"
    elif (tolerance is not None and math.isfinite(expected) and math.isfinite(tolerance)
          and tolerance >= 0 and math.isfinite(observed) and abs(observed - expected) <= tolerance):
        verdict = "pass"
    else:
        verdict = "fail"
    path = Path(candidate["wav"])
    return dict(CONTEXT, event="candidate", id=candidate["id"], verdict=verdict,
                **({"chain": result["chain"]} if "chain" in result else {}),
                candidate_wav_sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
                reference_file=target["file"] if target else None,
                reference_note=target["name"] if target else candidate.get("chord"),
                reference_dynamic=target["dyn"] if target else candidate.get("dyn"),
                reference_condition={k: target.get(k) for k in ("art", "sul", *CONDITION_FIELDS)} if target else None,
                reference_wav_sha256=hashlib.sha256((WAVDIR / target["file"]).read_bytes()).hexdigest() if target else None,
                windows=result.get("windows"),
                band_split_hz=result.get("band_split_hz"),
                spec_db=observed, env_db=dist.get("env_db"), harm_db=dist.get("harm_db"),
                attack_erb_distance_db=dist.get("attack_erb_distance_db"),
                sustain_erb_distance_db=dist.get("sustain_erb_distance_db"),
                release_erb_distance_db=dist.get("release_erb_distance_db"),
                q3=result.get("q3"),
                descriptors=result.get("descriptors"),
                psycho=result.get("psycho"),
                baselines=result.get("baselines"),
                rulers=result.get("rulers"), expected_db=expected, tolerance_db=tolerance,
                conversion_cmd=candidate.get("conversion_cmd", os.environ.get("IRP_CONVERSION_CMD")),
                render_git_sha=candidate.get("render_git_sha"), render_command=candidate.get("render_command"),
                performance_sha256=candidate.get("performance_sha256"), error=result.get("error"),
                elapsed_s=time.monotonic() - started)


def stft_db(x, n=4096, hop=256):
    win = np.hanning(n)
    pad = np.concatenate([np.zeros(n // 2), x, np.zeros(n)])
    cols = max(1, (len(pad) - n) // hop)
    frames = np.stack([pad[i * hop:i * hop + n] * win for i in range(cols)])
    mag = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return 10 * np.log10(mag.T + 1e-20), np.fft.rfftfreq(n, 1 / SR), np.arange(cols) * hop / SR


def rms(x):
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def prep_candidate(c, raw):
    # Check the requested samples before filtering. An adjacent note can
    # otherwise leak into a silent cut through the high-pass filter.
    cut = slice(int(c["t0"] * SR), int(c["t1"] * SR)) if session is None and "t0" in c else slice(None)
    if not len(raw[cut]):
        raise GraderRefusalError("IRPGRADE_ANALYSIS_TOO_SHORT: empty candidate excerpt")
    if not np.isfinite(raw).all():
        raise GraderRefusalError("IRPGRADE_NONFINITE: invalid candidate samples")
    if not np.any(raw[cut]):
        raise GraderRefusalError("IRPGRADE_SILENT: silent candidate excerpt")
    f0_exp = hz_of(midi_of(c["note"])) if "note" in c else (hz_of(midi_of(c["chord"][0])) if c.get("chord") else None)
    x = highpass(raw, f0_exp)[cut]
    o = onset(x)
    return x[o:]


def real_chord(names, dyn, inst, stagger, command):
    parts = []
    conditions = {k: command.get(k) for k in CONDITION_FIELDS}
    for k, nm in enumerate(names):
        es = [e for e in find(LIB, inst, midi_of(nm), dyn=dyn, art=command.get("art"), sul=command.get("sul"), **conditions)
              if performance_matches(e, conditions)]
        if not es:
            return None
        y = ref_audio(es[0], WAVDIR)
        y = np.concatenate([np.zeros(int(k * stagger * SR)), y])
        parts.append(y)
    n = max(len(p) for p in parts)
    return sum(np.pad(p, (0, n - len(p))) for p in parts)


def psycho_controls(target, field, comparisons):
    """Use independent cuts, varying pitch or dynamic one at a time within the chosen session."""
    candidates = [target]
    for entry in comparisons:
        if entry is target or not same_condition(entry, target) or entry["kind"] != target["kind"]:
            continue
        if entry["note"] != target["note"] and (
                entry["dyn"] != target["dyn"] or abs(entry["note"] - target["note"]) > 2):
            continue
        path = WAVDIR / entry["file"]
        if path.is_file():
            candidates.append(entry)
    digests = {name: hashlib.sha256((WAVDIR / name).read_bytes()).hexdigest()
               for name in {e["file"] for e in candidates}}
    controls = distinct_recordings(candidates, digests, target)[1:]
    controls.sort(key=lambda e: (e.get("sul") != target.get("sul"), abs(e["note"] - target["note"]),
                                 e["dyn"] != target["dyn"], e["file"], e["start"]))
    blocks = []
    for entry in controls[:4]:
        if PSYCHO_SHA256 is None:
            block = missing_binary_block("no executable FS_PSYCHO_BIN for reference", field=field)
        else:
            block = evaluate_psycho_signal(ref_audio(entry, WAVDIR), field=field, scratch_dir=OUT / "pairs")
        block["reference"] = {k: entry.get(k) for k in ("file", "name", "dyn", "sul", "start", "end")}
        block["reference"]["wav_sha256"] = digests[entry["file"]]
        blocks.append(block)
    return blocks


def figure(cid, title, panels, desc_pairs, path):
    if plt is None:
        return False
    fig = plt.figure(figsize=(14, 8.6), dpi=110)
    gs = fig.add_gridspec(2, len(panels), height_ratios=[2.2, 1])
    vmax = None
    specs = []
    for lab, x in panels:
        d, f, t = stft_db(x[: int(3.0 * SR)])
        specs.append((lab, d, f, t))
        m = d[(f > 40) & (f < 16000)].max()
        vmax = m if vmax is None else max(vmax, m)
    for i, (lab, d, f, t) in enumerate(specs):
        ax = fig.add_subplot(gs[0, i])
        # each panel normalised to its own peak: we compare SHAPE, the level is matched separately
        dd = d - d[(f > 40) & (f < 16000)].max()
        ax.pcolormesh(t, f, dd, vmin=-90, vmax=0, cmap="magma", shading="auto")
        ax.set_yscale("log")
        ax.set_ylim(40, 16000)
        ax.set_xlim(0, min(3.0, t[-1] if len(t) else 3.0))
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("s")
        if i == 0:
            ax.set_ylabel("Hz (log)")
    ax = fig.add_subplot(gs[1, : max(1, len(panels) // 2)])
    for lab, d in desc_pairs:
        h = np.array(d["harm_db"][:24])
        if not len(h):
            continue
        ax.plot(np.arange(1, len(h) + 1), h - h.max(), marker="o", ms=3, label=lab)
    ax.set_xlabel("harmonic number")
    ax.set_ylabel("dB re strongest")
    ax.set_ylim(-80, 3)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax2 = fig.add_subplot(gs[1, max(1, len(panels) // 2):])
    fc = 1000 * 2 ** (np.arange(-14, 15) / 3)
    for lab, d in desc_pairs:
        b = np.array(d["bands_db"])
        ax2.semilogx(fc, b, marker=".", label=lab)
    ax2.set_xlabel("third-octave band centre (Hz)")
    ax2.set_ylabel("dB re total")
    ax2.set_ylim(-70, 0)
    ax2.grid(alpha=0.3)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


results = []
for c in CANDS:
    candidate_started = time.monotonic()
    chain_record = None
    try:
        cand_wav_path = Path(c["wav"])
        for note in c.get("chord") or [c["note"]]:
            open_set_aside(FAMILY.get(c["inst"], c["inst"]), note, cand_wav_path, c.get("open_set_aside"))
        raw, meta = render_audio(c if session is not None else music_render_candidate(c))
        record = meta.get("render_record")
        if session is not None:
            check_render(cand_wav_path, record)
            # Level matching changes full scale. The recording session supplies no calibration.
            cand_pa, cand_cal_src = 1.0, "assumed"
        else:
            cand_pa, cand_cal_src = detect_candidate_calibration(c, cand_wav_path, render_record=record)
        if session is not None and "t0" in c:
            raw = raw[int(c["t0"] * SR):int(c["t1"] * SR)]
        ours = prep_candidate(c, raw)
    except Exception as e:  # noqa: BLE001
        result = dict(id=c["id"], grader_version=GRADER_VERSION, error=str(e))
        results.append(result)
        RECEIPTS.append(receipt(c, result, candidate_started))
        continue
    kind = c.get("kind", "sustained")
    band_split_hz = c.get("band_split_hz")
    if c.get("chord"):
        real = real_chord(c["chord"], c["dyn"], c["inst"], c.get("stagger_s", 0.08), c)
        if real is None:
            result = dict(id=c["id"], grader_version=GRADER_VERSION,
                          error=f"IRPGRADE_REFERENCE_MISSING: {c['inst']} {c['chord']}")
            results.append(result)
            RECEIPTS.append(receipt(c, result, candidate_started))
            continue
        f0_hint = hz_of(midi_of(c["chord"][0]))
        target = None
        ref_signal = highpass(real, f0_hint)
        options = dict(chord=True)
    else:
        nm = midi_of(c["note"])
        conditions = {k: c.get(k) for k in CONDITION_FIELDS}
        # Neighbouring pitches and other dynamics belong only in the real-vs-real rulers.
        cand_t = find(LIB, c["inst"], nm, dyn=c.get("dyn"), art=c.get("art"), sul=c.get("sul"), **conditions)
        if session is not None and cand_t:
            # Several sessions may contain the same note. Select before opening a WAV.
            cand_t = [e for e in cand_t if Path(e["file"]).stem in session.reference_stems]
            if not cand_t:
                result = dict(id=c["id"], grader_version=GRADER_VERSION,
                              error=f"IRPCHAIN_SESSION_MISMATCH: no matching {c['inst']} {c['note']} on {session.page}")
                results.append(result)
                RECEIPTS.append(receipt(c, result, candidate_started))
                continue
        if len({tuple(e.get(k) for k in CONDITION_FIELDS) for e in cand_t}) > 1:
            cand_t = []  # never choose a mallet or pedal by file order
        cand_t = [e for e in cand_t if performance_matches(e, conditions)]
        if not cand_t:
            result = dict(id=c["id"], grader_version=GRADER_VERSION,
                          error=f"IRPGRADE_REFERENCE_MISSING: {c['inst']} {c['note']} {c.get('dyn') or ''}".rstrip())
            results.append(result)
            RECEIPTS.append(receipt(c, result, candidate_started))
            continue
        target = cand_t[0]
        real = ref_audio(target, WAVDIR)
        if session is not None:
            try:
                gain_db = recording_gain_db(real, ours, kind)
                recorded, chain_record = session.apply(raw * 10 ** (gain_db / 20), c["id"])
                chain_record["level_match_db"] = gain_db
                ours = prep_candidate(c, recorded)
            except (ChainError, GraderRefusalError) as exc:
                result = dict(id=c["id"], grader_version=GRADER_VERSION, error=str(exc))
                results.append(result)
                RECEIPTS.append(receipt(c, result, candidate_started, target))
                continue
        f0_hint = hz_of(nm)
        ref_signal = real
        options = dict(inharmonic=c["inst"] in ("xylophone", "marimba", "vibraphone"))
    try:
        dr = describe(ref_signal, kind, f0_hint, band_split_hz=band_split_hz, **options)
        do = describe(ours, kind, f0_hint, band_split_hz=band_split_hz, **options)
    except GraderRefusalError as exc:
        result = dict(id=c["id"], grader_version=GRADER_VERSION, error=str(exc))
        results.append(result)
        RECEIPTS.append(receipt(c, result, candidate_started, target))
        continue
    if target is None:
        rl = {"other_dynamic": [], "neighbour": [], "other_instruments": {}}
        for shift in (1, 2, -1):
            nb = [__import__("instrgrade").name_of(midi_of(n) + shift) for n in c["chord"]]
            rc = real_chord(nb, c["dyn"], c["inst"], c.get("stagger_s", 0.08), c)
            if rc is not None:
                rl["neighbour"].append(distance(dr, describe(highpass(rc, f0_hint), kind, f0_hint, chord=True))["spec_db"])
    else:
        # A different recording chain can change a distance even at identical
        # pitch and dynamic. Use the same takes for every within-instrument comparison.
        comparisons = LIB if session is None else [
            e for e in LIB if e["inst"] != target["inst"] or Path(e["file"]).stem in session.reference_stems
        ]
        rl = rulers(comparisons, dict(target, desc=dr))
    if do is None:
        result = dict(id=c["id"], grader_version=GRADER_VERSION, error="no pitch found in candidate")
        if chain_record is not None:
            result["chain"] = chain_record
        results.append(result)
        RECEIPTS.append(receipt(c, result, candidate_started, target))
        continue
    if chain_record is not None and any(f["flag"] == "low_cutoff_undocumented" for f in chain_record["flags"]):
        chain_record["low_cutoff_flagged_descriptors"] = {
            "ours": low_cutoff_descriptors(do), "real": low_cutoff_descriptors(dr)}
    dist = distance(do, dr)
    near = nearest_instruments(comparisons, do, do["f0"], kind) if target is not None else []
    same_ruler = min(rl.get("other_dynamic") or [float("nan")]) if rl else float("nan")
    clarinet_note = target is not None and target["inst"] == "clarinet" and kind == "sustained"
    dynamics = []
    if clarinet_note and target.get("dyn"):
        dynamics = [e for e in comparisons if e.get("dyn") and e["dyn"] != target["dyn"]
                    and e["note"] == target["note"] and same_condition(e, target)]
    baselines = null_baselines(dr, cand_spec_db=dist["spec_db"], dyn_ruler_db=same_ruler,
                               harmonic_candidate=do if clarinet_note else None, other_dynamics=dynamics)
    low = baselines.get("h2_to_h5_re_h1")
    q3_summary = dict(
        attack_erb_distance_db=dict(value=dist.get("attack_erb_distance_db"), unit="dB"),
        partial_onset_order_vs_reference=dict(value=dist.get("partial_onset_order_tau"), unit="kendall_tau"),
        ours=do.get("q3"),
        real=dr.get("q3"),
    )
    desc_summary = dict(
        erb_distance_db=dict(
            attack_db=dist.get("attack_erb_distance_db"),
            sustain_db=dist.get("sustain_erb_distance_db"),
            release_db=dist.get("release_erb_distance_db"),
            unit="dB",
        ),
        ours=do.get("descriptors"),
        real=dr.get("descriptors"),
    )
    psycho_field = c.get("field", "free")
    if chain_record is None and "t0" not in c and cand_wav_path.is_file():
        psycho_ours = evaluate_psycho_wav(
            cand_wav_path,
            pa_per_full_scale=cand_pa,
            calibration_source=cand_cal_src,
            field=psycho_field,
        )
    else:
        psycho_ours = evaluate_psycho_signal(
            ours,
            pa_per_full_scale=cand_pa,
            calibration_source=cand_cal_src,
            field=psycho_field,
            scratch_dir=OUT / "pairs",
        )
    if record and "full_scale_pa" in record and chain_record is None:
        if "t0" not in c and psycho_ours["wav_sha256"] != meta["raw_wav_sha256"]:
            result = dict(id=c["id"], grader_version=GRADER_VERSION,
                          error="IRPGRADE_CALIBRATION: WAV changed after receipt verification")
            results.append(result)
            RECEIPTS.append(receipt(c, result, candidate_started, target))
            continue
        psycho_ours["receipt_sha256"] = record["receipt_sha256"]
    psycho_real = evaluate_psycho_signal(
        real,
        pa_per_full_scale=1.0,
        calibration_source="assumed",
        field=psycho_field,
        scratch_dir=OUT / "pairs",
    )
    psycho_rulers = psycho_controls(target, psycho_field, comparisons) if target is not None else []
    do["psycho"] = psycho_ours
    dr["psycho"] = psycho_real
    psycho_summary = compare_psycho_blocks(psycho_ours, psycho_real, ruler_blocks=psycho_rulers)
    res = dict(
        id=c["id"],
        **({"chain": chain_record} if chain_record is not None else {}),
        grader_version=GRADER_VERSION,
        psycho_bin_sha256=PSYCHO_SHA256,
        label=c["label"],
        inst=c["inst"],
        target=(target["file"] + "@" + target["name"] + "." + target["dyn"]) if target else "chord",
        windows=do.get("windows"),
        band_split_hz=band_split_hz,
        ours_f0=do["f0"],
        ours_cents_vs_et=cents(do["f0"], hz_of(round(69 + 12 * math.log2(do["f0"] / 440)))),
        ours=do,
        real=dr,
        distance=dist,
        q3=q3_summary,
        descriptors=desc_summary,
        psycho=psycho_summary,
        baselines=baselines,
        rulers=rl,
        nearest=near[:6],
    )
    if rl and rl.get("neighbour"):
        res["ratio_to_neighbour_ruler"] = dist["spec_db"] / max(1e-9, float(np.median(rl["neighbour"])))
    if rl and rl.get("other_dynamic"):
        res["ratio_to_dynamic_ruler"] = dist["spec_db"] / max(1e-9, float(np.median(rl["other_dynamic"])))
    if rl and rl.get("other_instruments"):
        res["closest_other_instrument_db"] = min(rl["other_instruments"].values())
    results.append(res)
    # level-matched listening pair (equal RMS over the first second, shared -1 dBFS peak)
    a, b = real[: int(4 * SR)], ours[: int(4 * SR)]
    ga, gb = 1 / max(rms(a[:SR]), 1e-12), 1 / max(rms(b[:SR]), 1e-12)
    a, b = a * ga, b * gb
    pk = max(np.abs(a).max(), np.abs(b).max())
    a, b = a / pk * 0.89, b / pk * 0.89
    write_wav(OUT / "pairs" / f"{c['id']}--real.wav", a)
    write_wav(OUT / "pairs" / f"{c['id']}--frankensim.wav", b)
    tlab = res["target"]
    figure(c["id"], f"{c['label']}  vs  real {c['inst']} ({tlab})   spec distance {dist['spec_db']:.1f} dB",
           [(f"REAL {c['inst']} {tlab}", real), (f"FRANKENSIM: {c['label']}", ours)],
           [("real", dr), ("frankensim", do)], OUT / "fig" / f"{c['id']}.png")
    RECEIPTS.append(receipt(c, res, candidate_started, target))
    print(json.dumps(dict(id=c["id"], grader_version=GRADER_VERSION, f0=round(do["f0"], 2), dist=round(dist["spec_db"], 1), env=round(dist["env_db"], 1),
                          harm=round(dist["harm_db"], 1), ruler_dyn=[round(v, 1) for v in rl.get("other_dynamic", [])] if rl else None, ruler_nb=[round(v, 1) for v in rl.get("neighbour", [])][:4] if rl else None, peaks=[round(v, 2) for v in do.get("peak_ratios", [])], peaks_real=[round(v, 2) for v in dr.get("peak_ratios", [])],
                          others={k: round(v, 1) for k, v in (rl.get("other_instruments") or {}).items()} if rl else None,
                          nearest=[(n[0], round(n[1], 1)) for n in near[:4]],
                          **({"h2_to_h5_error_db": low["candidate_minus_reference_db"]} if low else {}),
                          hnr=(round(do["hnr_db"], 1), round(dr["hnr_db"], 1)),
                          cent_rel=(round(do["centroid_rel"], 2), round(dr["centroid_rel"], 2)),
                          attack_ms=(round(do["attack_ms"]), round(dr["attack_ms"])),
                          f0_sd=(round(do["f0_sd_cents"], 1) if do["f0_sd_cents"] == do["f0_sd_cents"] else None,
                                 round(dr["f0_sd_cents"], 1) if dr["f0_sd_cents"] == dr["f0_sd_cents"] else None))))
(OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))
failed = not RECEIPTS or any(r["verdict"] in ("fail", "error") for r in RECEIPTS)
RECEIPTS.append(dict(CONTEXT, event="terminal", verdict="fail" if failed else "pass", candidates=len(results),
                     elapsed_s=time.monotonic() - STARTED))
(OUT / "receipt.jsonl").write_text("".join(json.dumps(r, default=float) + "\n" for r in RECEIPTS))
if failed:
    raise SystemExit(1)
