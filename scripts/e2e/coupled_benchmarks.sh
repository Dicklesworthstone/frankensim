#!/usr/bin/env bash
# Coupled benchmark ladder with asserting method-derived bands (bead 3gc12.14.2).
# Runs 9 coupled physics benchmarks from .fsim assembly files through `frankensim run`
# on fresh SQLite ledgers, each on a 3-rung refinement ladder, emitting one JSONL
# receipt per case (ladder, observed order, deviation, error-estimate band, machine
# fingerprint, plan hash) plus an aggregated summary receipt.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ARTIFACT_DIR=""
BIN=""
ONLY_CASE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifact-dir) ARTIFACT_DIR="$2"; shift 2 ;;
    --prebuilt-binary) BIN="$2"; shift 2 ;;
    --case) ONLY_CASE="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$ARTIFACT_DIR" ]]; then
  ARTIFACT_DIR="${TMPDIR:-/tmp}/frankensim-coupled-benchmarks-$$"
fi
mkdir -p "$ARTIFACT_DIR/cases" "$ARTIFACT_DIR/ledgers" "$ARTIFACT_DIR/fsims"

if [[ -z "$BIN" ]]; then
  cargo build --locked --offline -p fs-cli --bin frankensim
  BIN="${CARGO_TARGET_DIR:-$ROOT/target}/debug/frankensim"
fi
[[ -x "$BIN" ]] || { echo "missing executable frankensim binary: $BIN" >&2; exit 2; }

exec python3 - "$ROOT" "$ARTIFACT_DIR" "$BIN" "$ONLY_CASE" <<'PY'
import hashlib, json, math, os, pathlib, platform, re, subprocess, sys, time

root = pathlib.Path(sys.argv[1])
art = pathlib.Path(sys.argv[2])
bin_p = pathlib.Path(sys.argv[3])
only_case = sys.argv[4]

def want_case(cid: str) -> bool:
    return not only_case or only_case == cid

PACKS = {
    "steel": root / "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
    "alum": root / "examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk",
    "sens": root / "examples/assemblies/packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk",
    "pg50": root / "examples/assemblies/packs/dowfrost-pg50-40-60c.fsmcdpk",
    "n2": root / "examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk",
    "hickory": root / "crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk",
    "mylar": root / "crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk",
    "atkins": root / "examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk",
    "kats": root / "examples/assemblies/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk",
}

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

machine_fp = {
    "system": platform.system(),
    "machine": platform.machine(),
    "processor": platform.processor() or platform.machine(),
    "python": platform.python_version(),
    "cpu_count": os.cpu_count(),
    "binary_sha256": sha256_file(bin_p),
}

run_dir = art / "ledgers" / f"run-{os.getpid()}"
run_dir.mkdir(parents=True, exist_ok=True)

def run_fsim(tag: str, fsim_text: str, mats: list[str], ifaces: list[str], analysis: str | None = None):
    f_path = art / "fsims" / f"{tag}.fsim"
    db_path = run_dir / f"{tag}.db"
    f_path.write_text(fsim_text)
    cmd = [str(bin_p), "--json", "run", str(f_path), str(db_path)]
    if analysis:
        cmd += ["--analysis", analysis]
    for m in mats:
        cmd += ["--materials", str(PACKS[m])]
    for ic in ifaces:
        cmd += ["--interfaces", str(PACKS[ic])]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=root, text=True, capture_output=True)
    wall_s = time.perf_counter() - t0
    if r.returncode != 0:
        raise RuntimeError(f"{tag} failed rc={r.returncode}: {r.stderr.strip()[-400:]}")
    run_obj = json.loads(r.stdout)
    run_id = run_obj["run"]
    ex = subprocess.check_output([str(bin_p), "--json", "explain", run_id, str(db_path)], cwd=root, text=True)
    exp = json.loads(ex)
    return run_obj, exp, wall_s

def set_dt(src: str, dt_s: float, sr_hz: float) -> str:
    dt_str = f"{dt_s:.17g}s"
    sr_str = f"{sr_hz:.17g}Hz"
    out = re.sub(r":dt\s+[0-9eE.+-]+s", f":dt {dt_str}", src)
    out = re.sub(r":sample-rate\s+[0-9eE.+-]+Hz", f":sample-rate {sr_str}", out)
    return out

def probes(exp) -> dict[str, list[float]]:
    return {p["name"]: p["values"] for p in exp["probe_series"]["probes"]}

def wres(exp) -> float:
    return abs(exp["window_ledger"]["totals"]["energy_residual_j"])

def plan_hash(exp) -> str:
    return exp["plan_hash"]

def assembly_hash(exp) -> str:
    return exp["lowering_receipt"]["body"]["assembly_hash"]

def lowering_receipt_hash(exp) -> str:
    return exp["lowering_receipt"]["receipt_hash"]

def obs_order(e_coarse: float, e_fine: float, ratio: float = 2.0) -> float | None:
    if e_coarse <= 0.0 or e_fine <= 0.0:
        return None
    return math.log(e_coarse / e_fine) / math.log(ratio)

def receipt_param(exp, section: str, name_key: str, item_name: str, param: str) -> float:
    body = exp["lowering_receipt"]["body"]
    for item in body[section]:
        if item.get(name_key) == item_name:
            for ps in item["parameter_sources"]:
                if ps["parameter"] == param:
                    return float(ps["value"])
    raise KeyError((section, item_name, param))

def emit_case(case_id: str, assembly_rel: str, rungs: list[dict], order_list: list[float | None],
              deviation: dict, error_band: dict, extra: dict | None = None) -> dict:
    ph = rungs[-1]["plan_hash"]
    ah = rungs[-1]["assembly_hash"]
    lh = rungs[-1]["lowering_receipt_hash"]
    for label, h in (("plan_hash", ph), ("assembly_hash", ah), ("lowering_receipt_hash", lh)):
        assert isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h), (case_id, label, h)
    rec = {
        "schema": "frankensim.coupled-benchmark-ladder.v1",
        "authority": "Estimate-only",
        "bead": "frankensim-rc-1109-root-3gc12.14.2",
        "case_id": case_id,
        "assembly": assembly_rel,
        "verdict": "pass",
        "ladder": rungs,
        "observed_order": order_list,
        "deviation": deviation,
        "error_estimate_band": error_band,
        "plan_hash": ph,
        "assembly_hash": ah,
        "lowering_receipt_hash": lh,
        "machine_fingerprint": machine_fp,
    }
    if extra:
        rec["diagnostics"] = extra
    out_p = art / "cases" / f"{case_id}.jsonl"
    out_p.write_text(json.dumps(rec, sort_keys=True) + "\n")
    print(f"PASS {case_id}: orders={order_list} dev={deviation}", flush=True)
    return rec

all_cases = []

# ---------------------------------------------------------------------------
# 1. Hertz elastic sphere impact (Johnson 1985 / Landau-Lifshitz closed form)
# ---------------------------------------------------------------------------
if want_case("hertz_sphere_elastic"):
    src_he = (root / "examples/benchmarks/hertz_sphere_elastic.fsim").read_text()
    rungs_he = []
    for i, dt in enumerate((4e-6, 2e-6, 1e-6)):
        _, exp, ws = run_fsim(f"hertz_el_r{i}", set_dt(src_he, dt, round(1.0 / dt)), ["hickory", "mylar"], [])
        pr = probes(exp)
        x, v = pr["ball_pos"], pr["ball_vel"]
        rho = receipt_param(exp, "components", "part_name", "ball", "density")
        e_star = receipt_param(exp, "interfaces", "interface_name", "hit", "effective_modulus")
        r_star = receipt_param(exp, "interfaces", "interface_name", "hit", "effective_radius")
        assert abs(r_star - 0.01) <= 1e-12, ("hertz_sphere_elastic_radius", r_star)
        m = rho * (4.0 / 3.0) * math.pi * (r_star ** 3)
        v0 = 0.5
        k_hz = (4.0 / 3.0) * e_star * math.sqrt(r_star)
        d_exact = (5.0 * m * v0 * v0 / (4.0 * k_hz)) ** 0.4
        tau_exact = 2.943275184324705 * d_exact / v0
        ys = [-xi for xi in x]
        k_pk = max(range(1, len(ys) - 1), key=lambda k: ys[k])
        y_m, y_0, y_p = ys[k_pk - 1], ys[k_pk], ys[k_pk + 1]
        denom_p = y_m - 2.0 * y_0 + y_p
        peak = y_0 - ((y_p - y_m) ** 2) / (8.0 * denom_p) if denom_p < 0.0 else y_0
        v_end = v[-1]
        last_contact = max(idx for idx, w in enumerate(v) if abs(w - v_end) > 1e-9 * v0)
        tau_meas = (last_contact + 1) * dt
        e_res = wres(exp)
        rungs_he.append({
            "rung": i, "dt_s": dt, "plan_hash": plan_hash(exp), "assembly_hash": assembly_hash(exp), "lowering_receipt_hash": lowering_receipt_hash(exp),
            "measured": peak, "reference": d_exact, "abs_err": abs(peak - d_exact),
            "rel_err": abs(peak - d_exact) / d_exact, "tau_meas_s": tau_meas, "tau_exact_s": tau_exact,
            "rebound_ratio": v_end / v0, "energy_residual_j": e_res, "wall_s": round(ws, 4),
        })
        assert e_res <= 1e-11, (case_id := "hertz_sphere_elastic", i, e_res)
    p01 = obs_order(rungs_he[0]["abs_err"], rungs_he[1]["abs_err"])
    p12 = obs_order(rungs_he[1]["abs_err"], rungs_he[2]["abs_err"])
    rich_band = 2.5 * abs(rungs_he[1]["measured"] - rungs_he[2]["measured"]) / 3.0 + 1e-12
    assert p12 is not None and p12 >= 1.65, (p01, p12, rungs_he)
    assert rungs_he[2]["abs_err"] <= rich_band, (rungs_he[2]["abs_err"], rich_band)
    assert abs(rungs_he[2]["tau_meas_s"] - rungs_he[2]["tau_exact_s"]) <= 2.5 * rungs_he[2]["dt_s"]
    assert abs(rungs_he[2]["rebound_ratio"] - 1.0) <= 1e-5
    all_cases.append(emit_case(
        "hertz_sphere_elastic", "examples/benchmarks/hertz_sphere_elastic.fsim", rungs_he, [p01, p12],
        {"peak_penetration_rel": rungs_he[2]["rel_err"], "tau_err_s": abs(rungs_he[2]["tau_meas_s"] - rungs_he[2]["tau_exact_s"]),
         "rebound_err": abs(rungs_he[2]["rebound_ratio"] - 1.0)},
        {"method": "richardson_o2_plus_sample_grid", "peak_penetration_m": rich_band, "tau_s": 2.5 * rungs_he[2]["dt_s"]},
    ))

# ---------------------------------------------------------------------------
# 2. Hertz inelastic sphere impact (Hunt-Crossley restitution e = 0.8)
# ---------------------------------------------------------------------------
if want_case("hertz_sphere_inelastic"):
    src_hi = (root / "examples/benchmarks/hertz_sphere_inelastic.fsim").read_text()
    rungs_hi = []
    for i, dt in enumerate((4e-6, 2e-6, 1e-6)):
        _, exp, ws = run_fsim(f"hertz_inel_r{i}", set_dt(src_hi, dt, round(1.0 / dt)), ["hickory", "mylar"], [])
        pr = probes(exp)
        v_end = pr["ball_vel"][-1]
        e_meas = v_end / 0.5
        e_ref = 0.8
        e_res = wres(exp)
        rungs_hi.append({
            "rung": i, "dt_s": dt, "plan_hash": plan_hash(exp), "assembly_hash": assembly_hash(exp), "lowering_receipt_hash": lowering_receipt_hash(exp),
            "measured": e_meas, "reference": e_ref, "abs_err": abs(e_meas - e_ref),
            "rel_err": abs(e_meas - e_ref) / e_ref, "energy_residual_j": e_res, "wall_s": round(ws, 4),
        })
        assert e_res <= 1e-11, ("hertz_sphere_inelastic", i, e_res)
    p01 = obs_order(rungs_hi[0]["abs_err"], rungs_hi[1]["abs_err"])
    p12 = obs_order(rungs_hi[1]["abs_err"], rungs_hi[2]["abs_err"])
    rich_band = 2.5 * abs(rungs_hi[1]["measured"] - rungs_hi[2]["measured"]) / 3.0 + 1e-7
    assert p12 is not None and p12 >= 1.65, (p01, p12, rungs_hi)
    assert rungs_hi[2]["abs_err"] <= rich_band, (rungs_hi[2]["abs_err"], rich_band)
    all_cases.append(emit_case(
        "hertz_sphere_inelastic", "examples/benchmarks/hertz_sphere_inelastic.fsim", rungs_hi, [p01, p12],
        {"restitution_abs": rungs_hi[2]["abs_err"], "restitution_rel": rungs_hi[2]["rel_err"]},
        {"method": "richardson_o2", "restitution_abs": rich_band},
    ))

# ---------------------------------------------------------------------------
# 3. Adiabatic gas-piston oscillator: linear modal f0 + finite-amplitude period T(E)
# ---------------------------------------------------------------------------
if want_case("adiabatic_gas_piston_finite_amp"):
    src_gp_lin = (root / "examples/assemblies/gas_piston.fsim").read_text()
    src_gp = (root / "examples/benchmarks/adiabatic_gas_piston_finite_amp.fsim").read_text()
    _, exp_gpm, _ = run_fsim("gas_piston_modal", src_gp_lin, ["steel", "n2"], [], analysis="modal")
    f_modal = max(probes(exp_gpm)["modal.frequency_hz"])
    m_p = 7800.0 * (0.1 ** 3)
    A_p = math.pi * (0.15 ** 2)
    L0, P0_lin, P0, T0_gp, v0_gp = 0.20, 90000.0, 88000.0, 300.0, 1.2
    gp_cp_R = lambda T: (22103.71497 * T**-2 - 381.846182 * T**-1 + 6.08273836
                         - 8.53091441e-3 * T + 1.384646189e-5 * T**2
                         - 9.62579362e-9 * T**3 + 2.519705809e-12 * T**4)
    gamma_n2 = gp_cp_R(T0_gp) / (gp_cp_R(T0_gp) - 1.0)
    f_ruch_lin = math.sqrt(gamma_n2 * P0_lin * A_p / (m_p * L0)) / (2.0 * math.pi)
    f_ruch = math.sqrt(gamma_n2 * P0 * A_p / (m_p * L0)) / (2.0 * math.pi)
    T_lin = 1.0 / f_ruch
    assert abs(f_modal - f_ruch_lin) / f_ruch_lin <= 1e-6, (f_modal, f_ruch_lin)

    # Exact NASA-9 real-gas isentropic energy integral T(E) = sqrt(2m) * int_{x-}^{x+} dx / sqrt(E - U_nasa9(x))
    E_gp = 0.5 * m_p * v0_gp * v0_gp
    gp_cv_R = lambda T: gp_cp_R(T) - 1.0
    def int_cv_over_T(T: float) -> float:
        return (-0.5 * 22103.71497 * T**-2 + 381.846182 * T**-1 + (6.08273836 - 1.0) * math.log(T)
                - 8.53091441e-3 * T + 0.5 * 1.384646189e-5 * T**2
                - (1.0 / 3.0) * 9.62579362e-9 * T**3 + 0.25 * 2.519705809e-12 * T**4)
    def int_cv(T: float) -> float:
        return (-22103.71497 * T**-1 - 381.846182 * math.log(T) + (6.08273836 - 1.0) * T
                - 0.5 * 8.53091441e-3 * T**2 + (1.0 / 3.0) * 1.384646189e-5 * T**3
                - 0.25 * 9.62579362e-9 * T**4 + 0.2 * 2.519705809e-12 * T**5)
    s0_gp, u0_gp, nR_gp = int_cv_over_T(T0_gp), int_cv(T0_gp), P0 * A_p * L0 / T0_gp
    def U_nasa9(x: float) -> float:
        target = s0_gp - math.log(1.0 + x / L0)
        T = T0_gp * (1.0 + x / L0) ** (-1.0 / gp_cv_R(T0_gp))
        for _ in range(30):
            T -= (int_cv_over_T(T) - target) / (gp_cv_R(T) / T)
        return nR_gp * (int_cv(T) - u0_gp) + P0 * A_p * x

    # Turning points x_minus < 0 < x_plus solving U_nasa9(x) = E
    lo, hi = -0.95 * L0, 0.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if U_nasa9(mid) > E_gp: lo = mid
        else: hi = mid
    x_minus = 0.5 * (lo + hi)
    lo, hi = 0.0, 2.0 * L0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if U_nasa9(mid) < E_gp: lo = mid
        else: hi = mid
    x_plus = 0.5 * (lo + hi)

    # Gauss-Chebyshev quadrature removing endpoint sqrt((x - x_minus)(x_plus - x)) singularities
    half_span = 0.5 * (x_plus - x_minus)
    center = 0.5 * (x_plus + x_minus)
    N_q = 128
    quad_sum = 0.0
    for k in range(1, N_q + 1):
        th = (2 * k - 1) * math.pi / (2 * N_q)
        x = center + half_span * math.cos(th)
        denom = math.sqrt(max(E_gp - U_nasa9(x), 1e-30))
        quad_sum += (math.pi / N_q) * half_span * math.sin(th) / denom
    T_n9_exact = math.sqrt(2.0 * m_p) * quad_sum

    def measure_first_period(xs: list[float], dt: float) -> float:
        # Starts at x=0 going negative (v0 = -1.2 m/s); first downward crossing of 0 is one full period
        crossings = []
        for k in range(1, len(xs)):
            if xs[k - 1] > 0.0 and xs[k] <= 0.0:
                frac = xs[k - 1] / (xs[k - 1] - xs[k])
                crossings.append((k - 1 + frac) * dt)
        assert crossings, "missing full oscillation cycle"
        return crossings[0]

    rungs_gp = []
    for i, dt in enumerate((5e-4, 2.5e-4, 1.25e-4)):
        _, exp, ws = run_fsim(f"gas_piston_r{i}", set_dt(src_gp, dt, round(1.0 / dt)), ["steel", "n2"], [])
        pr = probes(exp)
        T_m = measure_first_period(pr["piston_pos"], dt)
        e_res = wres(exp)
        rungs_gp.append({
            "rung": i, "dt_s": dt, "plan_hash": plan_hash(exp), "assembly_hash": assembly_hash(exp), "lowering_receipt_hash": lowering_receipt_hash(exp),
            "measured": T_m, "reference": T_n9_exact, "abs_err": abs(T_m - T_n9_exact),
            "rel_err": abs(T_m - T_n9_exact) / T_n9_exact, "energy_residual_j": e_res, "wall_s": round(ws, 4),
        })
        assert e_res <= 1e-10, ("adiabatic_gas_piston_finite_amp", i, e_res)
    p01 = obs_order(rungs_gp[0]["abs_err"], rungs_gp[1]["abs_err"])
    p12 = obs_order(rungs_gp[1]["abs_err"], rungs_gp[2]["abs_err"])
    rich_band = 2.5 * abs(rungs_gp[1]["measured"] - rungs_gp[2]["measured"]) / 3.0 + 1e-10
    shift_exact = T_n9_exact - T_lin
    shift_meas = rungs_gp[2]["measured"] - T_lin
    assert p01 is not None and p01 >= 1.9 and p12 is not None and p12 >= 1.9, (p01, p12, rungs_gp)
    assert rungs_gp[2]["abs_err"] <= rich_band, (rungs_gp[2]["abs_err"], rich_band)
    assert shift_exact * shift_meas > 0.0 and abs(shift_meas - shift_exact) / abs(shift_exact) <= 0.02, (shift_meas, shift_exact)
    all_cases.append(emit_case(
        "adiabatic_gas_piston_finite_amp", "examples/benchmarks/adiabatic_gas_piston_finite_amp.fsim",
        rungs_gp, [p01, p12],
        {"modal_f0_rel": abs(f_modal - f_ruch_lin) / f_ruch_lin, "period_rel_vs_nasa9": rungs_gp[2]["rel_err"],
         "anharmonic_shift_s": shift_meas, "anharmonic_shift_nasa9_s": shift_exact},
        {"method": "richardson_o2_exact_nasa9_isentrope", "period_s": rich_band},
        {"T_linear_s": T_lin, "T_nasa9_exact_s": T_n9_exact, "x_minus_m": x_minus, "x_plus_m": x_plus},
    ))

# ---------------------------------------------------------------------------
# 4. Stick-slip oscillator (Katsivardi 2025 dry friction, 3-rung dt ladder)
# ---------------------------------------------------------------------------
if want_case("stick_slip_oscillator"):
    src_ss = (root / "examples/assemblies/block_on_belt.fsim").read_text()
    m_b, k_b, N_b, V_b = 0.5, 1000.0, 5.0, 0.0025
    mu_s, mu_k = 0.371, 0.195
    w0 = math.sqrt(k_b / m_b)
    x_s, x_k = mu_s * N_b / k_b, mu_k * N_b / k_b
    d_ss = x_s - x_k
    T_ss_exact = 2.0 * d_ss / V_b + 2.0 * (math.pi - math.atan(w0 * d_ss / V_b)) / w0
    W_ss_exact = mu_k * N_b * V_b * T_ss_exact

    rungs_ss = []
    for i, dt in enumerate((4e-3, 2e-3, 1e-3)):
        _, exp, ws = run_fsim(f"stick_slip_r{i}", set_dt(src_ss, dt, round(1.0 / dt)), ["steel"], ["kats"])
        pr = probes(exp)
        bpos, bvel = pr["block_pos"], pr["block_vel"]
        crossings = [
            (idx - 1 + (x_k - bpos[idx - 1]) / (bpos[idx] - bpos[idx - 1])) * dt
            for idx in range(1, len(bpos))
            if abs(bvel[idx] - V_b) < 1e-6 and bpos[idx - 1] < x_k <= bpos[idx]
        ]
        assert len(crossings) >= 4, (i, len(crossings))
        periods = [crossings[j + 1] - crossings[j] for j in range(len(crossings) - 1)]
        T_meas = sum(periods) / len(periods)
        err = max(abs(t - T_ss_exact) for t in periods)
        w_cyc = exp["window_ledger"]["totals"]["dissipated_j"] / len(periods)
        w_rel = abs(w_cyc - W_ss_exact) / W_ss_exact
        e_res = wres(exp)
        rungs_ss.append({
            "rung": i, "dt_s": dt, "plan_hash": plan_hash(exp), "assembly_hash": assembly_hash(exp), "lowering_receipt_hash": lowering_receipt_hash(exp),
            "measured": T_meas, "reference": T_ss_exact, "abs_err": err,
            "rel_err": err / T_ss_exact, "work_per_cycle_rel": w_rel, "energy_residual_j": e_res, "wall_s": round(ws, 4),
        })
        assert err < dt and w_rel <= dt / T_ss_exact + 1e-9, ("stick_slip_oscillator", i, err, dt, w_rel)
        assert e_res <= 1e-11, ("stick_slip_oscillator", i, e_res)
    p01 = obs_order(rungs_ss[0]["abs_err"], rungs_ss[1]["abs_err"])
    p12 = obs_order(rungs_ss[1]["abs_err"], rungs_ss[2]["abs_err"])
    assert rungs_ss[2]["abs_err"] < rungs_ss[0]["abs_err"], rungs_ss
    all_cases.append(emit_case(
        "stick_slip_oscillator", "examples/assemblies/block_on_belt.fsim", rungs_ss, [p01, p12],
        {"period_abs_s": rungs_ss[2]["abs_err"], "period_rel": rungs_ss[2]["rel_err"],
         "work_per_cycle_rel": rungs_ss[2]["work_per_cycle_rel"]},
        {"method": "discrete_event_boundary_o1", "period_bound_s": rungs_ss[2]["dt_s"]},
    ))

# ---------------------------------------------------------------------------
# 5. Non-matching 3-D FE thermal contact (Slice E, Bi = 14.23, 3-rung h+dt ladder)
# ---------------------------------------------------------------------------
if want_case("nonmatching_fe_thermal_contact"):
    src_nm = (root / "examples/assemblies/nonmatching_thermal_pair.fsim").read_text()
    L_nm, A_nm, rc_nm, k_nm, rpp_nm, t_nm = 0.048, 0.024 * 0.024, 2700.0 * 945.584, 218.0, 3.0946e-5, 2.7
    C_nm = rc_nm * L_nm * A_nm
    Fo_nm, Bi_nm = k_nm * t_nm / (rc_nm * L_nm * L_nm), 2.0 * L_nm / (k_nm * rpp_nm)
    held = 0.0
    for n in range(64):
        lo, hi = n * math.pi, n * math.pi + 0.5 * math.pi
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if mid * math.tan(mid) < Bi_nm: lo = mid
            else: hi = mid
        b = 0.5 * (lo + hi)
        term = 4.0 * math.sin(b) / (2.0 * b + math.sin(2.0 * b)) * math.sin(b) / b * math.exp(-b * b * Fo_nm)
        held += term
        if abs(term) < 1e-17: break
    Q_ex = C_nm * 0.5 * (305.0 - 290.0)
    Q_exact = Q_ex * (1.0 - held)

    rungs_nm = []
    # 3 strictly non-matching space+time refinement rungs
    nm_schedule = [
        ("2x1x1_vs_3x2x2", 0.024, 0.016, 0.10),
        ("3x2x2_vs_4x2x2", 0.016, 0.012, 0.05),
        ("4x2x2_vs_6x3x3", 0.012, 0.008, 0.025),
    ]
    for i, (mtag, ha, hb, dt) in enumerate(nm_schedule):
        s_i = set_dt(src_nm, dt, round(1.0 / dt))
        s_i = s_i.replace(":h-target 0.012m", f":h-target {ha}m").replace(":h-target 0.008m", f":h-target {hb}m")
        _, exp, ws = run_fsim(f"nonmatching_fe_r{i}", s_i, ["alum"], ["atkins"])
        pr = probes(exp)
        Qh = C_nm * (305.0 - pr["hot_mean_temp"][-1])
        Qc = C_nm * (pr["cold_mean_temp"][-1] - 290.0)
        e_res = wres(exp)
        assert abs(Qh - Qc) <= 1e-9 and e_res <= 1e-12
        assert all(nd["entropy_generated_j_per_k"] > 0.0 for nd in exp["window_ledger"]["nodes"])
        rungs_nm.append({
            "rung": i, "mesh": mtag, "dt_s": dt, "plan_hash": plan_hash(exp), "assembly_hash": assembly_hash(exp), "lowering_receipt_hash": lowering_receipt_hash(exp),
            "measured": Qh, "reference": Q_exact, "abs_err": abs(Qh - Q_exact),
            "rel_err": abs(Qh - Q_exact) / Q_ex, "energy_residual_j": e_res, "wall_s": round(ws, 4),
        })
    assert rungs_nm[0]["rel_err"] > rungs_nm[1]["rel_err"] > rungs_nm[2]["rel_err"], rungs_nm
    assert rungs_nm[2]["rel_err"] <= 1.2e-2
    all_cases.append(emit_case(
        "nonmatching_fe_thermal_contact", "examples/assemblies/nonmatching_thermal_pair.fsim", rungs_nm,
        [obs_order(rungs_nm[0]["rel_err"], rungs_nm[1]["rel_err"], 1.5),
         obs_order(rungs_nm[1]["rel_err"], rungs_nm[2]["rel_err"], 1.5)],
        {"crossed_heat_rel": rungs_nm[2]["rel_err"], "biot_number": Bi_nm},
        {"method": "monotonic_space_time_fe_refinement", "finest_rel_bound": 1.2e-2},
    ))

# ---------------------------------------------------------------------------
# 6. Two-body thermal contact (Atkins 1964, 3-rung dt ladder)
# ---------------------------------------------------------------------------
if want_case("two_body_thermal_contact"):
    src_tb = (root / "examples/assemblies/two_body_conduction.fsim").read_text()
    Ch = 2700.0 * (0.06 * 0.05 * 0.05) * 945.584
    Cc = 2700.0 * (0.04 * 0.05 * 0.05) * 945.584
    G_tb, Q_tb, T0_tb = 0.0025 / 3.1606e-4, 500.0, 293.15
    tau_tb = Ch * Cc / (G_tb * (Ch + Cc))
    t_tb = 5.0
    t_avg = T0_tb + (Q_tb / (Ch + Cc)) * t_tb
    dlt = (Q_tb * Cc / (G_tb * (Ch + Cc))) * (1.0 - math.exp(-t_tb / tau_tb))
    Th_exact = t_avg + (Cc / (Ch + Cc)) * dlt

    rungs_tb = []
    for i, dt in enumerate((0.2, 0.1, 0.05)):
        _, exp, ws = run_fsim(f"two_body_r{i}", set_dt(src_tb, dt, round(1.0 / dt)), ["alum"], ["atkins"])
        pr = probes(exp)
        th_end, tc_end = pr["hot_temp"][-1], pr["cold_temp"][-1]
        e_res = wres(exp)
        assert abs(Ch * (th_end - T0_tb) + Cc * (tc_end - T0_tb) - Q_tb * t_tb) <= 1e-8
        assert e_res <= 1e-9
        rungs_tb.append({
            "rung": i, "dt_s": dt, "plan_hash": plan_hash(exp), "assembly_hash": assembly_hash(exp), "lowering_receipt_hash": lowering_receipt_hash(exp),
            "measured": th_end, "reference": Th_exact, "abs_err": abs(th_end - Th_exact),
            "rel_err": abs(th_end - Th_exact) / (Th_exact - T0_tb), "energy_residual_j": e_res, "wall_s": round(ws, 4),
        })
    p01 = obs_order(rungs_tb[0]["abs_err"], rungs_tb[1]["abs_err"])
    p12 = obs_order(rungs_tb[1]["abs_err"], rungs_tb[2]["abs_err"])
    rich_band = 2.5 * abs(rungs_tb[1]["measured"] - rungs_tb[2]["measured"]) / 3.0 + 1e-12
    assert p12 is not None and p12 >= 1.85 and rungs_tb[2]["abs_err"] <= rich_band, (p01, p12, rungs_tb)
    all_cases.append(emit_case(
        "two_body_thermal_contact", "examples/assemblies/two_body_conduction.fsim", rungs_tb, [p01, p12],
        {"hot_temp_abs_k": rungs_tb[2]["abs_err"], "temp_rise_rel": rungs_tb[2]["rel_err"]},
        {"method": "richardson_o2", "hot_temp_k": rich_band},
    ))

# ---------------------------------------------------------------------------
# 7. Thermo-mechanical oscillator (dissipative heating + thermocouple lag)
# ---------------------------------------------------------------------------
if want_case("thermo_mech_oscillator"):
    src_tm = (root / "examples/assemblies/thermo_mech_slider.fsim").read_text()
    m_s = 7800.0 * 0.1 * 0.05 * 0.05
    cs, ks, F0, Af, om, phi = 12.0, 400.0, 5.0, 15.0, 2.0 * math.pi * 3.0, 0.25
    wns = math.sqrt(ks / m_s); zs = cs / (2.0 * math.sqrt(ks * m_s)); wds = wns * math.sqrt(1.0 - zs * zs)
    amp_c = Af * complex(math.cos(phi), math.sin(phi)) / complex(ks - m_s * om * om, cs * om)
    xp = lambda t: F0 / ks + (amp_c * complex(math.cos(om * t), math.sin(om * t))).imag
    vp = lambda t: (1j * om * amp_c * complex(math.cos(om * t), math.sin(om * t))).imag
    C1 = -xp(0.0); C2 = (-vp(0.0) + zs * wns * C1) / wds
    x_tm_exact = xp(0.05) + math.exp(-zs * wns * 0.05) * (C1 * math.cos(wds * 0.05) + C2 * math.sin(wds * 0.05))

    rungs_tm = []
    for i, dt in enumerate((2e-3, 1e-3, 5e-4)):
        _, exp, ws = run_fsim(f"thermo_mech_r{i}", set_dt(src_tm, dt, round(1.0 / dt)), ["steel"], [])
        pr = probes(exp)
        x_end = pr["slider_pos"][-1]
        e_res = wres(exp)
        assert e_res <= 1e-12
        rungs_tm.append({
            "rung": i, "dt_s": dt, "plan_hash": plan_hash(exp), "assembly_hash": assembly_hash(exp), "lowering_receipt_hash": lowering_receipt_hash(exp),
            "measured": x_end, "reference": x_tm_exact, "abs_err": abs(x_end - x_tm_exact),
            "rel_err": abs(x_end - x_tm_exact) / abs(x_tm_exact), "energy_residual_j": e_res, "wall_s": round(ws, 4),
        })
    p01 = obs_order(rungs_tm[0]["abs_err"], rungs_tm[1]["abs_err"])
    p12 = obs_order(rungs_tm[1]["abs_err"], rungs_tm[2]["abs_err"])
    rich_band = 2.5 * abs(rungs_tm[1]["measured"] - rungs_tm[2]["measured"]) / 3.0 + 1e-12
    assert p12 is not None and p12 >= 1.85 and rungs_tm[2]["abs_err"] <= rich_band, (p01, p12, rungs_tm)
    all_cases.append(emit_case(
        "thermo_mech_oscillator", "examples/assemblies/thermo_mech_slider.fsim", rungs_tm, [p01, p12],
        {"pos_abs_m": rungs_tm[2]["abs_err"], "pos_rel": rungs_tm[2]["rel_err"]},
        {"method": "richardson_o2", "pos_m": rich_band},
    ))

# ---------------------------------------------------------------------------
# 8. Viscous shear-film spin-down + thermal heating (Dowfrost PG50, exact exp propagator)
# ---------------------------------------------------------------------------
if want_case("viscous_shear_film"):
    src_sf = (root / "examples/assemblies/shear_film_pair.fsim").read_text()
    Iz_sf = 2700.0 * math.pi * (0.05 ** 2) * 0.01 * (0.05 ** 2) / 2.0
    ct_sf = 0.0031 * (math.pi * (0.05 ** 2)) ** 2 / (2.0 * math.pi) / 1e-4
    Cc_sf = 2700.0 * (0.02 ** 3) * 945.584
    w_sf_exact = 10.0 * math.exp(-2.0 * ct_sf * 1.0 / Iz_sf)
    Q_sf_exact = 0.5 * (Iz_sf / 2.0) * (20.0 ** 2) * (1.0 - math.exp(-4.0 * ct_sf * 1.0 / Iz_sf))

    rungs_sf = []
    for i, dt in enumerate((0.04, 0.02, 0.01)):
        _, exp, ws = run_fsim(f"shear_film_r{i}", set_dt(src_sf, dt, round(1.0 / dt)), ["sens", "pg50"], [])
        pr = probes(exp)
        w_end = pr["lower_spin"][-1]
        t_low = pr["lower_cell_temp"][-1]
        e_res = wres(exp)
        w_err = abs(w_end - w_sf_exact)
        q_err_ulp = abs(Cc_sf * (t_low - 293.15) - 0.7 * Q_sf_exact) / (2.0 * math.ulp(t_low) * Cc_sf)
        assert w_err / 10.0 <= 1e-12 and q_err_ulp <= 1.0 and e_res <= 1e-12, (i, w_err, q_err_ulp, e_res)
        rungs_sf.append({
            "rung": i, "dt_s": dt, "plan_hash": plan_hash(exp), "assembly_hash": assembly_hash(exp), "lowering_receipt_hash": lowering_receipt_hash(exp),
            "measured": w_end, "reference": w_sf_exact, "abs_err": w_err,
            "rel_err": w_err / abs(w_sf_exact), "cell_heat_over_2ulp": q_err_ulp, "energy_residual_j": e_res, "wall_s": round(ws, 4),
        })
    all_cases.append(emit_case(
        "viscous_shear_film", "examples/assemblies/shear_film_pair.fsim", rungs_sf, [None, None],
        {"spin_abs_rad_s": rungs_sf[2]["abs_err"], "spin_rel": rungs_sf[2]["rel_err"],
         "cell_heat_over_2ulp": rungs_sf[2]["cell_heat_over_2ulp"]},
        {"method": "exact_exponential_propagator_machine_precision", "spin_rel_bound": 1e-12, "cell_heat_ulp_bound": 2.0},
    ))

# ---------------------------------------------------------------------------
# 9. Drum cavity + baffled acoustic radiation (3-rung 24/48/96 kHz ladder)
# ---------------------------------------------------------------------------
if want_case("drum_cavity_radiation"):
    src_dr = (root / "examples/assemblies/drum_strike.fsim").read_text()
    rungs_dr = []
    for i, sr in enumerate((24000, 48000, 96000)):
        dt = 1.0 / sr
        _, exp, ws = run_fsim(f"drum_rad_r{i}", set_dt(src_dr, dt, sr), ["mylar", "hickory", "n2"], [])
        pr = probes(exp)
        mb, mr = pr["mb"], pr["mr"]
        pk_b = max(abs(v) for v in mb)
        rms_b = math.sqrt(sum(v * v for v in mb) / len(mb))
        rms_r = math.sqrt(sum(v * v for v in mr) / len(mr))
        ib = next(idx for idx, v in enumerate(mb) if abs(v) > 1e-3 * pk_b)
        dr_pr = {m["member_name"]: {q["parameter"]: q["value"] for q in m["parameter_sources"]}
                 for m in exp["lowering_receipt"]["body"]["acoustic_members"]}
        c_air = dr_pr["probe:mb"]["exterior_air_sound_speed"]
        tof_exact = 0.0002 / 2.0 + 0.35 / c_air
        tof_meas = (ib + 1) * dt
        e_res = wres(exp)
        assert abs(tof_meas - tof_exact) <= 3.0 * dt and e_res <= 1e-10
        assert rms_r > 0.0 and rms_b > rms_r
        rungs_dr.append({
            "rung": i, "dt_s": dt, "sample_rate_hz": sr, "plan_hash": plan_hash(exp), "assembly_hash": assembly_hash(exp), "lowering_receipt_hash": lowering_receipt_hash(exp),
            "measured": rms_r, "batter_rms_pa": rms_b, "reference": None, "tof_meas_s": tof_meas, "tof_exact_s": tof_exact,
            "energy_residual_j": e_res, "wall_s": round(ws, 4),
        })
    d01_r = abs(rungs_dr[0]["measured"] - rungs_dr[1]["measured"])
    d12_r = abs(rungs_dr[1]["measured"] - rungs_dr[2]["measured"])
    d01_b = abs(rungs_dr[0]["batter_rms_pa"] - rungs_dr[1]["batter_rms_pa"])
    d12_b = abs(rungs_dr[1]["batter_rms_pa"] - rungs_dr[2]["batter_rms_pa"])
    p_self_r = obs_order(d01_r, d12_r)
    p_self_b = obs_order(d01_b, d12_b)
    assert p_self_r is not None and p_self_r >= 1.5, (d01_r, d12_r, p_self_r)
    assert p_self_b is not None and p_self_b >= 1.2, (d01_b, d12_b, p_self_b)
    all_cases.append(emit_case(
        "drum_cavity_radiation", "examples/assemblies/drum_strike.fsim", rungs_dr, [p_self_r, p_self_b],
        {"resonant_rms_step_diff_pa": d12_r, "batter_rms_step_diff_pa": d12_b,
         "tof_err_s": abs(rungs_dr[2]["tof_meas_s"] - rungs_dr[2]["tof_exact_s"])},
        {"method": "richardson_self_convergence_plus_tof_grid",
         "resonant_rms_est_err_pa": d12_r / 3.0, "batter_rms_est_err_pa": d12_b / 3.0,
         "tof_bound_s": 3.0 * rungs_dr[2]["dt_s"]},
    ))

if only_case and not all_cases:
    raise SystemExit(f"unknown --case: {only_case}")

summary = {
    "schema": "frankensim.coupled-benchmark-summary.v1",
    "authority": "Estimate-only",
    "bead": "frankensim-rc-1109-root-3gc12.14.2",
    "green_cases": len(all_cases),
    "required_min_green": 8,
    "cases": [c["case_id"] for c in all_cases],
    "named_gaps": [
        {"case": "joule_heated_wire_r_of_t", "reason": "no .fsim electrical-thermal R(T) resistor owner in fs-system"},
        {"case": "neumann_stefan_melting_front", "reason": "no moving-front phase-change Stefan owner in fs-system"},
        {"case": "zener_thermoelastic_beam", "reason": "no coupled thermoelastic beam Component in fs-system"},
        {"case": "luikov_conjugate_plate", "reason": "no coupled heat-moisture conjugate boundary-layer owner in fs-system"},
        {"case": "sommerfeld_journal_bearing", "reason": "fs-tribo journal bearing not yet wired as lowered .fsim interface family"},
        {"case": "eddy_current_brake", "reason": "no fs-em eddy-current owner in fs-system"},
        {"case": "turek_hron_fsi", "reason": "no field-fluid Component on fs-ports yet"},
    ],
    "machine_fingerprint": machine_fp,
}
(art / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(f"coupled_benchmarks result=pass green={len(all_cases)} summary={art / 'summary.json'}", flush=True)
PY
