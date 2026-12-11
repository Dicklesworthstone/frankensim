#!/usr/bin/env python3
"""Build a self-contained offline 2AFC blind listening or spectrogram-pair session (IRP M7.1-W3).

Usage:
  python3 make_session.py --spec SPEC.json --out SESSION_DIR
  python3 make_session.py --spec SESSION_DIR/private.json --responses L*.json --out RESULT.json

Give each listener only their single HTML file from participants/. Keep all
other files private. Verify that the plotted pixels contain no source labels.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import platform
import secrets
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
INSTRGRADE_DIR = THIS_DIR.parent
if str(INSTRGRADE_DIR) not in sys.path:
    sys.path.insert(0, str(INSTRGRADE_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from equivalence import SessionSpec, analyze_session, build_balanced_trials  # noqa: E402
from instrgrade import SR, highpass, hz_of, load, midi_of, onset, write_wav  # noqa: E402
from psycho import evaluate_psycho_signal, resolve_psycho_bin  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rms_first_second(x: np.ndarray) -> float:
    seg = x[: min(len(x), SR)]
    if seg.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))


def match_audio_pair(
    real_wav: Path,
    ours_wav: Path,
    out_real: Path,
    out_ours: Path,
    *,
    note: str | None = None,
    matching_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply onset alignment and level matching (loudness or rms-1s) to a WAV pair."""
    cfg = matching_cfg or {"level": "loudness", "onset": True, "pitch": "setup-protocol-only"}
    f0_hint = hz_of(midi_of(note)) if note else None
    x_real = highpass(load(real_wav), f0_hint)
    x_ours = highpass(load(ours_wav), f0_hint)

    onset_aligned = bool(cfg.get("onset", True))
    if onset_aligned:
        o_real = int(onset(x_real))
        o_ours = int(onset(x_ours))
        x_real = x_real[o_real:]
        x_ours = x_ours[o_ours:]
    else:
        o_real = 0
        o_ours = 0

    max_samples = min(4 * SR, len(x_real), len(x_ours))
    x_real = np.asarray(x_real[:max_samples], dtype=np.float64)
    x_ours = np.asarray(x_ours[:max_samples], dtype=np.float64)
    if any(not np.isfinite(x).all() or _rms_first_second(x) <= 1e-12 for x in (x_real, x_ours)):
        raise ValueError("no common finite, audible matching window")

    requested_level = str(cfg.get("level", "loudness"))
    applied_level = "rms-1s"
    sone_real: float | None = None
    sone_ours: float | None = None

    if requested_level == "loudness" and resolve_psycho_bin() is not None:
        pr = evaluate_psycho_signal(x_real, pa_per_full_scale=1.0, calibration_source="assumed")
        po = evaluate_psycho_signal(x_ours, pa_per_full_scale=1.0, calibration_source="assumed")
        sr_val = pr.get("loudness_sone")
        so_val = po.get("loudness_sone")
        if sr_val is not None and so_val is not None and sr_val > 1e-6 and so_val > 1e-6:
            sone_real = float(sr_val)
            sone_ours = float(so_val)
            # ISO 532-1 sone ~ doubling per 10 dB => amplitude gain ~ sone^(-1 / 0.6)
            g_real = float(sone_real ** (-1.0 / 0.6))
            g_ours = float(sone_ours ** (-1.0 / 0.6))
            applied_level = "loudness"
        else:
            g_real = 1.0 / max(_rms_first_second(x_real), 1e-12)
            g_ours = 1.0 / max(_rms_first_second(x_ours), 1e-12)
    else:
        g_real = 1.0 / max(_rms_first_second(x_real), 1e-12)
        g_ours = 1.0 / max(_rms_first_second(x_ours), 1e-12)

    a = x_real * g_real
    b = x_ours * g_ours
    pk = float(max(np.max(np.abs(a)) if a.size else 1.0, np.max(np.abs(b)) if b.size else 1.0, 1e-12))
    scale = 0.89 / pk
    a = (a * scale).astype(np.float32)
    b = (b * scale).astype(np.float32)

    out_real.parent.mkdir(parents=True, exist_ok=True)
    write_wav(out_real, a, sr=SR)
    write_wav(out_ours, b, sr=SR)

    return {
        "level_method_requested": requested_level,
        "level_method": applied_level,
        "onset_aligned": onset_aligned,
        "matched_samples": max_samples,
        "onset_samples_real": o_real,
        "onset_samples_ours": o_ours,
        "gain_real": float(g_real * scale),
        "gain_ours": float(g_ours * scale),
        "loudness_sone_real_pre": sone_real,
        "loudness_sone_ours_pre": sone_ours,
        "pitch_policy": str(cfg.get("pitch", "setup-protocol-only")),
        "recording_chain_emulation": str(cfg.get("recording_chain", "dry-matched")),
        "level_unverified": True,
        "source_real_sha256": _sha256_file(real_wav),
        "source_ours_sha256": _sha256_file(ours_wav),
        "matched_real_sha256": _sha256_file(out_real),
        "matched_ours_sha256": _sha256_file(out_ours),
    }


def _render_html(spec: SessionSpec, trials: list[dict[str, Any]], root: Path) -> str:
    """Embed one listener's media in presentation order, without private metadata."""
    media = {}
    public = []
    mime = "audio/wav" if spec.modality == "audio" else "image/png"
    for trial in trials:
        row = {"trial_id": trial["trial_id"], "modality": spec.modality}
        for side in ("stimulus_a", "stimulus_b"):
            name = trial[side]
            if name not in media:
                data = base64.b64encode((root / name).read_bytes()).decode("ascii")
                media[name] = f"data:{mime};base64,{data}"
            row[side] = name
        public.append(row)
    trials_json = json.dumps(public)
    family_esc = html.escape(spec.family)
    modality_esc = html.escape(spec.modality)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>2AFC Equivalence Session — {family_esc} ({modality_esc})</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; color: #111; background: #fafafa; }}
  .card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 1.25rem; margin-bottom: 1rem; }}
  .stimuli {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: 1rem 0; }}
  button {{ padding: 0.6rem 1.1rem; border-radius: 6px; border: 1px solid #444; background: #fff; cursor: pointer; font-size: 0.95rem; }}
  button.primary {{ background: #111; color: #fff; }}
  img.spec {{ max-width: 100%; border: 1px solid #ccc; border-radius: 4px; }}
  .meta {{ color: #555; font-size: 0.88rem; }}
</style>
</head>
<body>
  <h1>Blind 2AFC Equivalence Session — {family_esc}</h1>
  <p class="meta">Compare both {modality_esc} samples. Choose the real recording.</p>
  <div class="card">
    <span id="progress-label"></span>
  </div>
  <div id="trial-container" class="card"></div>
  <div class="card">
    <button id="download-btn" class="primary" disabled>Download responses JSON</button>
  </div>
<script>
const MEDIA = {json.dumps(media)};
const ALL_TRIALS = {trials_json};
const responses = [];

function renderCurrent() {{
  const prog = document.getElementById("progress-label");
  const box = document.getElementById("trial-container");
  const tr = ALL_TRIALS[responses.length];
  if (!tr) {{
    prog.textContent = "All trials complete";
    box.textContent = "Download your responses to save them.";
    document.getElementById("download-btn").disabled = false;
    return;
  }}
  prog.textContent = `Trial ${{responses.length + 1}} of ${{ALL_TRIALS.length}}`;
  const mediaA = tr.modality === "spectrogram"
    ? `<img class="spec" src="${{MEDIA[tr.stimulus_a]}}" alt="Stimulus A">`
    : `<audio controls preload="auto" src="${{MEDIA[tr.stimulus_a]}}"></audio>`;
  const mediaB = tr.modality === "spectrogram"
    ? `<img class="spec" src="${{MEDIA[tr.stimulus_b]}}" alt="Stimulus B">`
    : `<audio controls preload="auto" src="${{MEDIA[tr.stimulus_b]}}"></audio>`;
  box.innerHTML = `
    <h3>Which one is the real recording?</h3>
    <div class="stimuli">
      <div><h4>Stimulus A</h4>${{mediaA}}<p><button onclick="choose(1)">A is real</button></p></div>
      <div><h4>Stimulus B</h4>${{mediaB}}<p><button onclick="choose(2)">B is real</button></p></div>
    </div>
  `;
}}

window.choose = function(pos) {{
  const tr = ALL_TRIALS[responses.length];
  if (!tr) return;
  responses.push({{trial_id: tr.trial_id, choice_position: pos}});
  renderCurrent();
}};

document.getElementById("download-btn").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify(responses, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "{trials[0]['listener_id']}.json";
  a.click();
}});
renderCurrent();
</script>
</body>
</html>
"""


def build_session(
    spec: SessionSpec,
    out_dir: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build private scoring inputs and a standalone page for each listener."""
    out_p = Path(out_dir)
    stim_dir = out_p / "stimuli"
    if out_p.exists() and any(out_p.iterdir()):
        raise FileExistsError("use an empty session directory")
    stim_dir.mkdir(parents=True)
    root_p = Path(base_dir) if base_dir is not None else Path.cwd()

    prepared_items: list[dict[str, Any]] = []
    item_manifests: list[dict[str, Any]] = []

    for item in spec.items:
        iid = str(item["id"])
        real_src = Path(item["real"])
        if not real_src.is_absolute():
            real_src = root_p / real_src
        ours_src = Path(item["ours"])
        if not ours_src.is_absolute():
            ours_src = root_p / ours_src

        modality = str(item.get("modality", spec.modality))
        ext = ".png" if modality == "spectrogram" else ".wav"
        rel_real = f"stimuli/{secrets.token_hex(16)}{ext}"
        rel_ours = f"stimuli/{secrets.token_hex(16)}{ext}"
        dst_real = out_p / rel_real
        dst_ours = out_p / rel_ours
        if modality == "spectrogram":
            from PIL import Image

            with Image.open(real_src) as a, Image.open(ours_src) as b:
                if a.size != b.size:
                    raise ValueError("spectrograms must use the same dimensions")
                for panel, target in ((a, dst_real), (b, dst_ours)):
                    # Rebuild from pixels, dropping captions, EXIF and encoder metadata.
                    rgb = panel.convert("RGB")
                    rgb.info.clear()
                    rgb.save(target, format="PNG")
            matching_log = {
                "modality": "spectrogram",
                "level_method": "supplied-panels-unverified",
                "onset_aligned": None,
                "pitch_policy": str(spec.matching.get("pitch", "setup-protocol-only")),
                "level_unverified": True,
                "source_real_sha256": _sha256_file(real_src),
                "source_ours_sha256": _sha256_file(ours_src),
                "matched_real_sha256": _sha256_file(dst_real),
                "matched_ours_sha256": _sha256_file(dst_ours),
            }
        else:
            matching_log = match_audio_pair(
                real_src,
                ours_src,
                dst_real,
                dst_ours,
                note=item.get("note"),
                matching_cfg=spec.matching,
            )

        prepared_items.append(
            {
                **item,
                "real": rel_real,
                "ours": rel_ours,
                "modality": modality,
                "matching_log": matching_log,
            }
        )
        item_manifests.append(
            {
                "id": iid,
                "modality": modality,
                "real": rel_real,
                "ours": rel_ours,
                "matching_log": matching_log,
            }
        )

    prepared_spec = SessionSpec(
        family=spec.family,
        items=prepared_items,
        listeners_planned=spec.listeners_planned,
        items_per_listener=spec.items_per_listener,
        design=spec.design,
        band=spec.band,
        alpha=spec.alpha,
        seed=spec.seed,
        session_key=secrets.token_hex(32),
        matching=spec.matching,
        modality=spec.modality,
    )
    spec_bytes = json.dumps(prepared_spec.to_dict(), sort_keys=True).encode("utf-8")
    spec_sha256 = _sha256_bytes(spec_bytes)

    trials = build_balanced_trials(prepared_spec)
    (out_p / "private.json").write_bytes(spec_bytes)
    participants = out_p / "participants"
    participants.mkdir()
    pages = []
    for start in range(0, len(trials), spec.items_per_listener):
        subset = trials[start:start + spec.items_per_listener]
        page = participants / f"{subset[0]['listener_id']}.html"
        page.write_text(_render_html(prepared_spec, subset, out_p), encoding="utf-8")
        pages.append(page)
    (out_p / "trials.json").write_text(json.dumps(trials, indent=2) + "\n", encoding="utf-8")

    git_proc = subprocess.run(
        ["git", "-C", str(THIS_DIR), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    manifest_entry = {
        "event": "session_built",
        "schema": "instrgrade-listening-session/2",
        "spec_sha256": spec_sha256,
        "family": prepared_spec.family,
        "modality": prepared_spec.modality,
        "seed": prepared_spec.seed,
        "design": prepared_spec.design,
        "band": list(prepared_spec.band),
        "alpha": prepared_spec.alpha,
        "listeners_planned": prepared_spec.listeners_planned,
        "items_per_listener": prepared_spec.items_per_listener,
        "n_trials": len(trials),
        "items": item_manifests,
        "host": platform.node(),
        "git_sha": git_proc.stdout.strip() or None,
        "command": [sys.executable, *sys.argv],
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out_p / "manifest.jsonl"
    with manifest_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(manifest_entry) + "\n")

    return {
        "spec": prepared_spec,
        "spec_sha256": spec_sha256,
        "trials": trials,
        "manifest_path": manifest_path,
        "index_html_path": pages[0],
        "participant_pages": pages,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an offline 2AFC equivalence session.")
    parser.add_argument("--spec", required=True, help="Path to SessionSpec JSON")
    parser.add_argument("--out", required=True, help="New session directory or private score file")
    parser.add_argument("--responses", type=Path, nargs="+", help="Score exports against private.json")
    args = parser.parse_args(argv)

    spec_path = Path(args.spec)
    spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
    spec = SessionSpec.from_dict(spec_data)
    if args.responses:
        if not spec.session_key:
            parser.error("scoring requires the prepared private.json")
        responses = [row for path in args.responses for row in json.loads(path.read_text())]
        result = analyze_session(spec, responses)
        with Path(args.out).open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2)
        print(result["verdict"], result["n_trials"], result["ci90"])
        return 0
    build_session(spec, Path(args.out), base_dir=spec_path.parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
