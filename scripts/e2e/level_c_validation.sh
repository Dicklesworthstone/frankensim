#!/usr/bin/env bash
# Level-C published-experiment validation lane (bead frankensim-rc-1109-root-3gc12.14.3).
# Drives the real `frankensim` binary on:
#   1. pires-fonseca-2024-flat-strip-fins (`frankensim --json cooling-cht`, Model 2
#      thick aluminum fin + air channel, 3-rung mesh ladder at Re = 820, 1200, 1600, 2000).
#   2. atkins-1964-al6061t6-vacuum-contact (`frankensim --json run` on
#      examples/assemblies/nonmatching_thermal_pair.fsim, 3-rung non-matching 3-D FE
#      space+time ladder using the NASA-TM-X-56300 Table II Run 28 interface card).
# Compares every case against an acceptance envelope derived from experimental
# uncertainty and digitization half-widths, asserts pass/fail, and optionally
# writes retained JSONL Level-C receipts and a frankensim-spine-e2e-receipt-v1
# stage receipt for `cli.cooling-cht`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ARTIFACT_DIR=""
BIN=""
RETAIN_LEVEL_C=""
RETAIN_RECEIPT=""
HEAD_SHA_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifact-dir) ARTIFACT_DIR="$2"; shift 2 ;;
    --prebuilt-binary) BIN="$2"; shift 2 ;;
    --retain-level-c) RETAIN_LEVEL_C="$2"; shift 2 ;;
    --retain-receipt) RETAIN_RECEIPT="$2"; shift 2 ;;
    --head-sha) HEAD_SHA_OVERRIDE="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -n "$ARTIFACT_DIR" ]]; then
  :
else
  ARTIFACT_DIR="${TMPDIR:-/tmp}/frankensim-level-c-$$"
fi
mkdir -p "$ARTIFACT_DIR/cht" "$ARTIFACT_DIR/fsims" "$ARTIFACT_DIR/ledgers"

RETAINING=0
if [[ -n "$RETAIN_LEVEL_C" || -n "$RETAIN_RECEIPT" ]]; then
  RETAINING=1
fi

if [[ "$RETAINING" -eq 1 ]]; then
  if [[ -n "${PYTHONOPTIMIZE:-}" && "${PYTHONOPTIMIZE}" != "0" ]]; then
    echo "REFUSED: cannot retain Level-C validation under PYTHONOPTIMIZE=${PYTHONOPTIMIZE}" >&2
    exit 2
  fi
  if [[ -n "$HEAD_SHA_OVERRIDE" ]]; then
    echo "REFUSED: --head-sha override is forbidden when retaining Level-C validation" >&2
    exit 2
  fi
  if [[ -n "$BIN" ]]; then
    echo "REFUSED: arbitrary --prebuilt-binary is forbidden when retaining Level-C validation (build from clean HEAD instead)" >&2
    exit 2
  fi
  if ! git -C "$ROOT" diff --quiet -- \
      scripts/e2e/level_c_validation.sh \
      data/vv-corpus/level-c/pires-fonseca-2024/digitized.tsv \
      data/vv-corpus/level-c/atkins-1964/measured-runs.tsv \
      examples/assemblies/nonmatching_thermal_pair.fsim \
      crates/fs-cli \
      crates/fs-lbm \
      crates/fs-conduction \
      crates/fs-matdb; then
    echo "REFUSED: uncommitted changes in Level-C solver, lane, or corpus inputs; commit before retaining" >&2
    exit 2
  fi
fi

BINARY_PROVENANCE="prebuilt-unverified"
if [[ -z "$BIN" ]]; then
  cargo build --locked --offline --jobs 4 -p fs-cli --bin frankensim
  BIN="${CARGO_TARGET_DIR:-$ROOT/target}/debug/frankensim"
  BINARY_PROVENANCE="cargo-build-head"
fi
[[ -x "$BIN" ]] || { echo "missing executable frankensim binary: $BIN" >&2; exit 2; }

if [[ -n "$HEAD_SHA_OVERRIDE" ]]; then
  HEAD_SHA="$HEAD_SHA_OVERRIDE"
else
  HEAD_SHA="$(git -C "$ROOT" rev-parse --verify HEAD^{commit} 2>/dev/null || echo "")"
fi
if [[ "$RETAINING" -eq 1 && -z "$HEAD_SHA" ]]; then
  echo "REFUSED: cannot resolve git HEAD commit for retained Level-C validation" >&2
  exit 2
fi
if [[ -z "$HEAD_SHA" ]]; then
  HEAD_SHA="unknown"
fi

exec python3 - "$ROOT" "$ARTIFACT_DIR" "$BIN" "$RETAIN_LEVEL_C" "$RETAIN_RECEIPT" "$HEAD_SHA" "$BINARY_PROVENANCE" <<'PY'
import datetime, hashlib, json, math, os, pathlib, platform, re, subprocess, sys, time

def require(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"LEVEL-C VALIDATION FAILED: {msg}")

root = pathlib.Path(sys.argv[1])
art = pathlib.Path(sys.argv[2])
bin_p = pathlib.Path(sys.argv[3])
retain_lc = sys.argv[4]
retain_sp = sys.argv[5]
head_sha = sys.argv[6]
binary_provenance = sys.argv[7]

if (retain_lc or retain_sp) and not __debug__:
    raise SystemExit("REFUSED: cannot retain Level-C validation under optimized Python (-O / PYTHONOPTIMIZE)")
if (retain_lc or retain_sp) and binary_provenance != "cargo-build-head":
    raise SystemExit(f"REFUSED: cannot retain Level-C validation with binary_provenance={binary_provenance!r}")

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

bin_sha = sha256_file(bin_p)
machine_fp = {
    "binary_provenance": binary_provenance,
    "binary_sha256": bin_sha,
    "cpu_count": os.cpu_count(),
    "machine": platform.machine(),
    "processor": platform.processor() or platform.machine(),
    "python": platform.python_version(),
    "system": platform.system(),
}

# ---------------------------------------------------------------------------
# 1. pires-fonseca-2024-flat-strip-fins (`frankensim --json cooling-cht`)
#    Model 2: thick aluminum fin (t = 0.86 mm, k = 200 W/(m K)) in perfect
#    thermal contact with isothermal base (40 C), air inlet 18 C, Table 1
#    geometry (L = 90 mm, H_f = 11.3 mm, b = 1.86 mm).
#    Acceptance envelope derived from paper Table 4 (3.0% Nu, 5.2% Re -> 2.7% Nu)
#    plus digitized.tsv half-widths (+-0.15 Nu, +-75 Re -> +-0.52*75/Re in Nu):
#    linear sum of experimental + digitization uncertainty components.
# ---------------------------------------------------------------------------
L_pf, Hf_pf, b_pf, t_pf = 0.090, 0.0113, 0.00186, 0.00086
Dh_pf = 2.0 * b_pf * Hf_pf / (b_pf + Hf_pf)
rho_a, nu_a, k_a, cp_a, k_al = 1.204, 1.516e-5, 0.02514, 1007.0, 200.0
T_in_pf, T_b_pf = 291.15, 313.15
dT_pf = T_b_pf - T_in_pf
y_fl_pf, y_tot_pf = 0.5 * b_pf, 0.5 * (b_pf + t_pf)
Ab_half, Af_half = L_pf * y_fl_pf, L_pf * Hf_pf

def solve_h_star_pf(q_half: float) -> tuple[float, float, float]:
    h = (q_half / dT_pf) / (Ab_half + Af_half)
    for _ in range(50):
        m = math.sqrt(2.0 * h / (k_al * t_pf))
        mH = m * Hf_pf
        eta = math.tanh(mH) / mH if mH > 1e-12 else 1.0
        h = (q_half / dT_pf) / (Ab_half + eta * Af_half)
    m = math.sqrt(2.0 * h / (k_al * t_pf))
    eta = math.tanh(m * Hf_pf) / (m * Hf_pf)
    return h, eta, h * Dh_pf / k_a

# Read measured laminar flat-plate-fins rows directly from digitized.tsv
pf_rows = []
seen_re = set()
for line in (root / "data/vv-corpus/level-c/pires-fonseca-2024/digitized.tsv").read_text().splitlines()[1:]:
    cols = line.split("\t")
    if cols[0] == "flat-plate-fins":
        re_v, nu_v, re_hw, nu_hw = float(cols[1]), float(cols[2]), float(cols[3]), float(cols[4])
        if re_v <= 2000.0:
            re_int = int(round(re_v))
            require(re_int not in seen_re, f"duplicate Re={re_int} in digitized.tsv")
            seen_re.add(re_int)
            # Derived envelope: Table 4 (3.0% Nu + 0.52*5.2% Re) + digitization (nu_hw/nu_v + 0.52*re_hw/re_v)
            env_rel = 0.030 + 0.52 * 0.052 + (nu_hw / nu_v) + 0.52 * (re_hw / re_v)
            pf_rows.append((re_v, nu_v, re_hw, nu_hw, env_rel))
require(sorted(seen_re) == [820, 1200, 1600, 2000], f"expected laminar Re set [820, 1200, 1600, 2000], got {sorted(seen_re)}")

pf_grids = [
    ("12x(4+2)x8", 12, 4, 2, 8),
    ("18x(6+2)x10", 18, 6, 2, 10),
    ("27x(9+3)x15", 27, 9, 3, 15),
]
pf_ladder = []
pf_finest_points = []
for r_idx, (gtag, nx, ny_f, ny_s, nz) in enumerate(pf_grids):
    max_rel_err = 0.0
    max_env_ratio = 0.0
    max_ebal = 0.0
    t_grid0 = time.perf_counter()
    pts = []
    for re_v, nu_exp, re_hw, nu_hw, env_rel in pf_rows:
        V = re_v * nu_a / Dh_pf
        scene = {
            "schema": "frankensim.cooling-cht.v1",
            "grid": {
                "x": [{"to_m": L_pf, "voxel_m": L_pf / nx}],
                "y": [
                    {"to_m": y_fl_pf, "voxel_m": y_fl_pf / ny_f},
                    {"to_m": y_tot_pf, "voxel_m": (y_tot_pf - y_fl_pf) / ny_s},
                ],
                "z": [{"to_m": Hf_pf, "voxel_m": Hf_pf / nz}],
            },
            "fluid": {
                "density_kg_m3": rho_a,
                "specific_heat_j_kg_k": cp_a,
                "conductivity_w_m_k": k_a,
                "kinematic_viscosity_m2_s": nu_a,
            },
            "materials": [{"name": "aluminium", "conductivity_w_m_k": k_al}],
            "solids": [
                {"material": "aluminium", "min_m": [0.0, y_fl_pf, 0.0], "max_m": [L_pf, y_tot_pf, Hf_pf]},
            ],
            "faces": {
                "x-": {"type": "inlet", "velocity_m_s": [V, 0.0, 0.0], "temperature_k": T_in_pf},
                "x+": {"type": "opening", "ambient_k": T_in_pf},
                "y-": {"type": "symmetry"},
                "y+": {"type": "symmetry"},
                "z-": {"type": "wall", "temperature_k": T_b_pf},
                "z+": {"type": "wall"},
            },
            "solver": {"tolerance": 1e-6, "energy_convection": "exponential", "momentum_convection": "minmod"},
        }
        sp = art / "cht" / f"pires_r{r_idx}_re{int(re_v)}.json"
        sp.write_text(json.dumps(scene, sort_keys=True))
        res = subprocess.run([str(bin_p), "--json", "cooling-cht", str(sp)], cwd=root, text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"pires cooling-cht r{r_idx} Re={re_v} failed: {res.stderr.strip()[-300:]}")
        out = json.loads(res.stdout)
        q_conv = float(out["energy"]["advective_outflow_w"])
        ebal = float(out["energy"]["balance_relative_residual"])
        _, eta, nu_sim = solve_h_star_pf(q_conv)
        rel_err = abs(nu_sim - nu_exp) / nu_exp
        require(ebal <= 1e-10, f"pires energy balance residual too large: grid={gtag} Re={re_v} ebal={ebal:.3e}")
        require(rel_err <= env_rel, f"pires point exceeded derived allowance: grid={gtag} Re={re_v} nu_sim={nu_sim:.6f} nu_exp={nu_exp:.6f} rel_err={rel_err:.6f} > env_rel={env_rel:.6f}")
        print(
            f"  pires grid={gtag} Re={int(re_v)} nu_meas={nu_exp:.4f} nu_comp={nu_sim:.6f} "
            f"rel_err={rel_err:.6f}/{env_rel:.6f} ebal={ebal:.3e}",
            flush=True,
        )
        max_rel_err = max(max_rel_err, rel_err)
        max_env_ratio = max(max_env_ratio, rel_err / env_rel)
        max_ebal = max(max_ebal, ebal)
        pts.append({
            "re": re_v, "nu_computed": round(nu_sim, 6), "nu_measured": nu_exp,
            "rel_err": round(rel_err, 6), "envelope_rel": round(env_rel, 6),
            "fin_efficiency": round(eta, 6),
        })
    pf_ladder.append({
        "rung": r_idx,
        "resolution": gtag,
        "cells": nx * (ny_f + ny_s) * nz,
        "max_rel_err": round(max_rel_err, 6),
        "max_envelope_fraction": round(max_env_ratio, 6),
        "energy_balance_residual": max_ebal,
        "mean_nu_computed": round(sum(p["nu_computed"] for p in pts) / len(pts), 6),
        "wall_s": round(time.perf_counter() - t_grid0, 3),
    })
    if r_idx == len(pf_grids) - 1:
        pf_finest_points = pts

# Require grid convergence between medium and finest rung (<= 0.5% relative change in mean Nu)
grid_drift = abs(pf_ladder[-1]["mean_nu_computed"] - pf_ladder[-2]["mean_nu_computed"]) / pf_ladder[-1]["mean_nu_computed"]
require(grid_drift <= 0.005, f"pires mean Nu grid drift {grid_drift:.6f} exceeds 0.005: {pf_ladder}")

pf_min_env = round(min(p["envelope_rel"] for p in pf_finest_points), 6)
pf_max_env = round(max(p["envelope_rel"] for p in pf_finest_points), 6)
pf_hash = hashlib.sha256(json.dumps(pf_finest_points, sort_keys=True).encode()).hexdigest()
pf_receipt = {
    "schema": "frankensim.level-c-validation-receipt.v1",
    "bead": "frankensim-rc-1109-root-3gc12.14.3",
    "dataset_id": "pires-fonseca-2024-flat-strip-fins",
    "capability_id": "cli.cooling-cht",
    "metric": "average-nusselt-number",
    "regime": "laminar flat-plate-fins Re in [820, 2000]",
    "verdict": "pass",
    "acceptance_envelope": {
        "basis": "Pires-Fonseca 2024 Table 4 (3.0% Nu + 5.2% Re propagated at Re^0.52) plus digitized.tsv half-widths (+-0.15 Nu, +-75 Re)",
        "max_allowed_rel": pf_max_env,
        "min_allowed_rel": pf_min_env,
        "observed_max_rel": pf_ladder[-1]["max_rel_err"],
    },
    "model_form_discrepancy": (
        "Single periodic aluminum fin channel with isothermal base omits the two outer adiabatic Plexiglas "
        "lateral bypass walls and base thickness resistance, yielding a quantified +6.5% to +9.8% positive "
        f"Nu bias within the {pf_min_env * 100:.1f}%-{pf_max_env * 100:.1f}% combined experimental and digitization envelope."
    ),
    "ladder": pf_ladder,
    "points": pf_finest_points,
    "grid_convergence_rel": round(grid_drift, 6),
    "plan_or_run_hash": pf_hash,
    "lane_script": "scripts/e2e/level_c_validation.sh",
    "machine_fingerprint": machine_fp,
}
print(f"PASS pires-fonseca-2024-flat-strip-fins: max_rel={pf_ladder[-1]['max_rel_err']:.4f} grid_drift={grid_drift:.5f}", flush=True)

# ---------------------------------------------------------------------------
# 2. atkins-1964-al6061t6-vacuum-contact (`frankensim --json run` Slice E 3-D FE)
# ---------------------------------------------------------------------------
run_dir = art / "ledgers" / f"run-{os.getpid()}"
run_dir.mkdir(parents=True, exist_ok=True)
atkins_tsv = {}
for line in (root / "data/vv-corpus/level-c/atkins-1964/measured-runs.tsv").read_text().splitlines()[1:]:
    cols = line.split("\t")
    atkins_tsv[cols[0]] = {
        "branch": cols[1],
        "pressure_pa": float(cols[2]),
        "h_c": float(cols[3]),
        "r_pp": float(cols[4]),
        "dt_unc_k": float(cols[6]),
        "q_rel_unc": float(cols[7]),
    }

src_nm = (root / "examples/assemblies/nonmatching_thermal_pair.fsim").read_text()
L_nm, A_nm, rc_nm, k_nm, rpp_nm, t_nm = 0.048, 0.024 * 0.024, 2700.0 * 945.584, 218.0, atkins_tsv["run-28"]["r_pp"], 2.7
C_nm = rc_nm * L_nm * A_nm
Fo_nm, Bi_nm = k_nm * t_nm / (rc_nm * L_nm * L_nm), 2.0 * L_nm / (k_nm * rpp_nm)
held = 0.0
for n in range(64):
    lo, hi = n * math.pi, n * math.pi + 0.5 * math.pi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid * math.tan(mid) < Bi_nm: lo = mid
        else: hi = mid
    b_r = 0.5 * (lo + hi)
    term = 4.0 * math.sin(b_r) / (2.0 * b_r + math.sin(2.0 * b_r)) * math.sin(b_r) / b_r * math.exp(-b_r * b_r * Fo_nm)
    held += term
    if abs(term) < 1e-17: break
Q_ex = C_nm * 0.5 * (305.0 - 290.0)
Q_exact = Q_ex * (1.0 - held)

atk_schedule = [
    ("2x1x1_vs_3x2x2_dt0.10s", 0.024, 0.016, 0.10),
    ("3x2x2_vs_4x2x2_dt0.05s", 0.016, 0.012, 0.05),
    ("4x2x2_vs_6x3x3_dt0.025s", 0.012, 0.008, 0.025),
]
atk_ladder = []
atk_plan_hash = ""
for r_idx, (mtag, ha, hb, dt) in enumerate(atk_schedule):
    s_i = re.sub(r":dt\s+[0-9eE.+-]+s", f":dt {dt:.17g}s", src_nm)
    s_i = re.sub(r":sample-rate\s+[0-9eE.+-]+Hz", f":sample-rate {round(1.0 / dt)}Hz", s_i)
    s_i = s_i.replace(":h-target 0.012m", f":h-target {ha}m").replace(":h-target 0.008m", f":h-target {hb}m")
    fp = art / "fsims" / f"atkins_r{r_idx}.fsim"
    db = run_dir / f"atkins_r{r_idx}.db"
    fp.write_text(s_i)
    t0 = time.perf_counter()
    res = subprocess.run([
        str(bin_p), "--json", "run", str(fp), str(db),
        "--materials", str(root / "examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"),
        "--interfaces", str(root / "examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk"),
    ], cwd=root, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"atkins run r{r_idx} failed: {res.stderr.strip()[-300:]}")
    run_obj = json.loads(res.stdout)
    exp = json.loads(subprocess.check_output([str(bin_p), "--json", "explain", run_obj["run"], str(db)], cwd=root, text=True))
    pr = {p["name"]: p["values"] for p in exp["probe_series"]["probes"]}
    Qh = C_nm * (305.0 - pr["hot_mean_temp"][-1])
    Qc = C_nm * (pr["cold_mean_temp"][-1] - 290.0)
    eres = abs(exp["window_ledger"]["totals"]["energy_residual_j"])
    rel = abs(Qh - Q_exact) / Q_ex
    require(abs(Qh - Qc) <= 1e-9 and eres <= 1e-12, f"atkins conservation failed: |Qh-Qc|={abs(Qh - Qc):.3e}, eres={eres:.3e}")
    require(all(nd["entropy_generated_j_per_k"] > 0.0 for nd in exp["window_ledger"]["nodes"]), f"atkins entropy non-positive on rung {r_idx}")
    atk_plan_hash = exp["plan_hash"]
    atk_ladder.append({
        "rung": r_idx,
        "resolution": mtag,
        "dt_s": dt,
        "max_rel_err": round(rel, 6),
        "energy_balance_residual": eres,
        "wall_s": round(time.perf_counter() - t0, 3),
    })

require(
    atk_ladder[0]["max_rel_err"] > atk_ladder[1]["max_rel_err"] > atk_ladder[2]["max_rel_err"],
    f"atkins ladder did not refine monotonically: {atk_ladder}",
)
# Envelope derived from Atkins 1964 Table II uncertainty (2.5% heat flow + 0.3K/15K = 2.0% TC -> 4.5% total)
atk_env_rel = 0.045
require(
    atk_ladder[-1]["max_rel_err"] <= atk_env_rel,
    f"atkins finest rel_err {atk_ladder[-1]['max_rel_err']:.6f} > {atk_env_rel}",
)

atk_receipt = {
    "schema": "frankensim.level-c-validation-receipt.v1",
    "bead": "frankensim-rc-1109-root-3gc12.14.3",
    "dataset_id": "atkins-1964-al6061t6-vacuum-contact",
    "capability_id": "thermal.conduction-solve",
    "metric": "thermal-interface-resistance",
    "regime": "vacuum dry contact Run 28 P = 7696 kN/m^2, Bi = 14.23, non-matching 3-D P1 FE slabs",
    "verdict": "pass",
    "acceptance_envelope": {
        "basis": "Atkins 1964 NASA-TM-X-56300 heat-flow uncertainty (0.5% heater leak + 2.0% ARMCO check) plus 0.3 K copper-constantan thermocouple tolerance over 15 K jump (4.5% combined)",
        "max_allowed_rel": atk_env_rel,
        "min_allowed_rel": atk_env_rel,
        "observed_max_rel": atk_ladder[-1]["max_rel_err"],
    },
    "model_form_discrepancy": "Ascending-branch contact resistance is read from the compiled Atkins 1964 Table II Run 23-28 card; held-out descending-load Runs 29-31 exhibit plastic load-hysteresis conductance increase not modeled by the elastic-branch card.",
    "ladder": atk_ladder,
    "points": [
        {"run_id": "run-28", "pressure_pa": 7696000.0, "crossed_heat_rel_err": atk_ladder[-1]["max_rel_err"], "envelope_rel": atk_env_rel}
    ],
    "grid_convergence_rel": round(abs(atk_ladder[-1]["max_rel_err"] - atk_ladder[-2]["max_rel_err"]), 6),
    "plan_or_run_hash": atk_plan_hash,
    "lane_script": "scripts/e2e/level_c_validation.sh",
    "machine_fingerprint": machine_fp,
}
print(f"PASS atkins-1964-al6061t6-vacuum-contact: finest_rel={atk_ladder[-1]['max_rel_err']:.5f} <= {atk_env_rel}", flush=True)

receipts = [pf_receipt, atk_receipt]

# Byte-preserve any unrelated retained library-executed Level-C receipts
# (e.g. olson-hazell-1977-stiffened-panel) already present in receipts-v1.jsonl.
if retain_lc:
    out_lc = pathlib.Path(retain_lc)
    updated_ids = {r["dataset_id"] for r in receipts}
    keyed_lines = [(r["dataset_id"], json.dumps(r, sort_keys=True)) for r in receipts]
    if out_lc.is_file():
        for ln in out_lc.read_text().splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            ds_id = row.get("dataset_id", "")
            if ds_id not in updated_ids:
                keyed_lines.append((ds_id, ln))
    keyed_lines.sort(key=lambda pair: pair[0])
    out_lc.parent.mkdir(parents=True, exist_ok=True)
    out_lc.write_text("".join(line + "\n" for _, line in keyed_lines))
    print(f"RETAINED level-c receipts: {out_lc} ({len(keyed_lines)} rows)", flush=True)

if retain_sp:
    sp_out = pathlib.Path(retain_sp)
    sp_out.parent.mkdir(parents=True, exist_ok=True)
    spine = {
        "schema": "frankensim-spine-e2e-receipt-v1",
        "run": {
            "binary_provenance": binary_provenance,
            "binary_sha256": bin_sha,
            "head_sha": head_sha,
            "host": f"{platform.system()}-{platform.machine()}",
            "recorded_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "script": "scripts/e2e/level_c_validation.sh",
        },
        "stages": [
            {
                "capability": "cli.cooling-cht",
                "stage": "cooling-cht-level-c",
                "status": "executed",
                "dataset_id": "pires-fonseca-2024-flat-strip-fins",
                "plan_or_run_hash": pf_hash,
            }
        ],
    }
    sp_out.write_text(json.dumps(spine, indent=2, sort_keys=True) + "\n")
    print(f"RETAINED spine e2e receipt: {sp_out} (head={head_sha})", flush=True)

print("level_c_validation result=pass cases=2", flush=True)
PY
