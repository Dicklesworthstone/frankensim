#!/usr/bin/env bash
# No-mock E2E runner for the tracked assembly gallery (examples/assemblies/).
# Numerical, conservation, determinism, and provenance validation only (Estimate-only).
set -euo pipefail

CALLER_PWD="$PWD"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

ARTIFACT_DIR=""
PREBUILT_BINARY=""

usage() {
  printf '%s\n' \
    'usage: scripts/e2e/assemblies.sh --artifact-dir PATH [--prebuilt-binary PATH]' \
    'Runs examples/assemblies/*.fsim through real frankensim, checks independent' \
    'closed-form oracles, replay-audit determinism, resume, and refusals, and' \
    'writes stages.jsonl + summary-receipt.json into a new --artifact-dir.'
}

die() {
  printf 'assemblies_e2e result=refused elapsed_s=%s reason=%s\n' "$SECONDS" "$*" >&2
  exit 2
}

sha256_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -- "$1" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- "$1" | awk '{print $1}'
  else
    die 'shasum or sha256sum is required for SHA-256 provenance'
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifact-dir) [[ $# -ge 2 && -n "${2:-}" ]] || die '--artifact-dir requires a path'; ARTIFACT_DIR="$2"; shift 2 ;;
    --prebuilt-binary) [[ $# -ge 2 && -n "${2:-}" ]] || die '--prebuilt-binary requires a path'; PREBUILT_BINARY="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

[[ -n "$ARTIFACT_DIR" ]] || die '--artifact-dir is required'
[[ "$ARTIFACT_DIR" = /* ]] || ARTIFACT_DIR="$CALLER_PWD/$ARTIFACT_DIR"
[[ -z "$PREBUILT_BINARY" || "$PREBUILT_BINARY" = /* ]] || PREBUILT_BINARY="$CALLER_PWD/$PREBUILT_BINARY"
[[ ! -e "$ARTIFACT_DIR" && ! -L "$ARTIFACT_DIR" ]] || die "refusing existing artifact dir: $ARTIFACT_DIR"
command -v python3 >/dev/null 2>&1 || die 'python3 is required for oracle verification'

ASM_DIR="examples/assemblies"
STEEL_PACK="$ASM_DIR/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
ALUM_PACK="$ASM_DIR/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"
ATKINS_PACK="examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk"
SENS_PACK="$ASM_DIR/packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk"
PG50_PACK="$ASM_DIR/packs/dowfrost-pg50-40-60c.fsmcdpk"
SRM_PACK="$ASM_DIR/packs/eps-nist-srm1453-2013.fsmcdpk"
N2_PACK="$ASM_DIR/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk"
KATS_PACK="$ASM_DIR/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk"
RUBBER_PACK="$ASM_DIR/packs/rouleau-2015-self-adhesive-rubber-shear.fsintpk"
MYLAR_PACK="crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk"
HICKORY_PACK="crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk"
A36_PACK="$ASM_DIR/packs/steel-a36-onlinemetals-reference.fsmcdpk"
ROPE_PACK="$ASM_DIR/packs/wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk"
OIL_PACK="$ASM_DIR/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk"
BOUGOFFA_PACK="$ASM_DIR/packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk"
UO2_PACK="$ASM_DIR/packs/uo2-solid-fink2000-iaea1496.fsmcdpk"
SPERT3_PACK="$ASM_DIR/packs/point-reactor-spert3-ecore-u235-thermal.fsmcdpk"
PWR_COOL_PACK="$ASM_DIR/packs/pwr-uo2-pin-to-coolant-vera-dittus-boelter.fsintpk"
BASSWOOD_PACK="$ASM_DIR/packs/basswood-american-fpl-gtr282.fsmcdpk"
BALSA_PACK="$ASM_DIR/packs/balsa-fpl-gtr282.fsmcdpk"
NACA0012_PACK="$ASM_DIR/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk"
GEAR_ISO_PACK="$ASM_DIR/packs/iso1996-method-c-spur-20t-40t.fsintpk"
STEEL316_PACK="examples/system/steel316/stainless-316-nasa.fsmcdpk"
NI200_PACK="examples/system/nickel200/nickel-200-annealed.fsmcdpk"
WATER_PACK="$ASM_DIR/packs/water-liquid-iapws-sr6-08.fsmcdpk"
AL2024_PACK="$ASM_DIR/packs/aluminum-2024-t3-nasa-tn-d6448.fsmcdpk"
FILM_INPUTS=("$ASM_DIR/shear_film_pair.fsim" "$SENS_PACK" "$PG50_PACK" "$ASM_DIR/srm1453_slab.fsim" "$SRM_PACK"
  "$ASM_DIR/two_mass_chain.fsim" "$ASM_DIR/gas_piston.fsim" "$N2_PACK"
  "$ASM_DIR/block_on_belt.fsim" "$KATS_PACK"
  "$ASM_DIR/rubber_mount_creep_288k.fsim" "$ASM_DIR/rubber_mount_creep_298k.fsim" "$RUBBER_PACK"
  "$ASM_DIR/servo_mass.fsim" "$ASM_DIR/thermostat_pair.fsim"
  "$ASM_DIR/drum_strike.fsim" "$MYLAR_PACK" "$HICKORY_PACK"
  "$ASM_DIR/nonmatching_thermal_pair.fsim" "$ASM_DIR/balance_hairspring.fsim"
  "$ASM_DIR/gas_piston_double_acting.fsim"
  "$ASM_DIR/elevator.fsim" "$A36_PACK" "$ROPE_PACK"
  "$ASM_DIR/pocket_watch_escapement.fsim" "$OIL_PACK" "$BOUGOFFA_PACK"
  "$ASM_DIR/pires_fonseca_laminar_fin_cht.fsim"
  "$ASM_DIR/fuel_pin_reactivity_step.fsim" "$UO2_PACK" "$SPERT3_PACK" "$PWR_COOL_PACK"
  "$ASM_DIR/rotor_spinup_bearing.fsim" "$BASSWOOD_PACK" "$NACA0012_PACK"
  "$ASM_DIR/glider_phugoid.fsim" "$BALSA_PACK"
  "$ASM_DIR/involute_gear_pair.fsim" "$GEAR_ISO_PACK"
  "$ASM_DIR/eddy_current_brake.fsim" "$NI200_PACK"
  "$ASM_DIR/joule_heated_wire.fsim"
  "$ASM_DIR/sommerfeld_journal_bearing.fsim"
  "$ASM_DIR/steel316_heated_bar.fsim" "$STEEL316_PACK"
  "$ASM_DIR/gas_pressure_regulator.fsim"
  "$ASM_DIR/zener_thermoelastic_beam.fsim" "$AL2024_PACK"
  "$ASM_DIR/luikov_conjugate_plate.fsim"
  "$ASM_DIR/neumann_stefan_melting_front.fsim" "$WATER_PACK"
  "$ASM_DIR/turek_hron_fsi.fsim"
  "$ASM_DIR/double_pendulum.fsim"
  "$ASM_DIR/articulated_arm_7dof.fsim"
  "$ASM_DIR/fuel_pin_fe_centreline.fsim"
  "$ASM_DIR/planar_four_bar_linkage.fsim")
for req in "$ASM_DIR/forced_oscillator.fsim" "$ASM_DIR/two_body_conduction.fsim" \
           "$ASM_DIR/thermo_mech_slider.fsim" "$STEEL_PACK" "$ALUM_PACK" "$ATKINS_PACK" "${FILM_INPUTS[@]}"; do
  [[ -f "$req" ]] || die "missing tracked input: $req"
done

if [[ -n "$PREBUILT_BINARY" ]]; then
  [[ -f "$PREBUILT_BINARY" && -x "$PREBUILT_BINARY" ]] || die "not executable: $PREBUILT_BINARY"
  BIN="$PREBUILT_BINARY"
  SOURCE_IDENTITY="prebuilt-binary-sha256:$(sha256_file "$BIN")"
else
  command -v git >/dev/null 2>&1 || die 'git is required unless --prebuilt-binary is supplied'
  git ls-files --error-unmatch Cargo.toml Cargo.lock "$ASM_DIR/forced_oscillator.fsim" \
    "$ASM_DIR/two_body_conduction.fsim" "$ASM_DIR/thermo_mech_slider.fsim" \
    "$STEEL_PACK" "$ALUM_PACK" "$ATKINS_PACK" "${FILM_INPUTS[@]}" >/dev/null 2>&1 \
    || die 'required sources or gallery files are untracked; commit or pass --prebuilt-binary'
  if [[ -n "$(git status --porcelain --untracked-files=all -- Cargo.toml Cargo.lock crates "$ASM_DIR" "$ATKINS_PACK" "$STEEL316_PACK" "$NI200_PACK")" ]]; then
    die 'dirty or untracked inputs in Cargo.toml, Cargo.lock, crates/, or gallery; pass --prebuilt-binary'
  fi
  SOURCE_IDENTITY="git-head:$(git rev-parse --verify HEAD);inputs=clean"
  "${CARGO:-cargo}" build --locked -p fs-cli --bin frankensim >/dev/null
  BIN="${CARGO_TARGET_DIR:-$REPO_ROOT/target}/debug/frankensim"
  [[ -x "$BIN" ]] || die "built binary not found at $BIN"
fi

RUNNER_SHA256="$(sha256_file "${BASH_SOURCE[0]}")"
mkdir -p "$ARTIFACT_DIR/ledgers" "$ARTIFACT_DIR/explains"
JSONL="$ARTIFACT_DIR/stages.jsonl"
RECEIPT="$ARTIFACT_DIR/summary-receipt.json"
: > "$JSONL"

run_case() {
  local tag="$1" fsim="$2"; shift 2
  local db="$ARTIFACT_DIR/ledgers/${tag}.db"
  local out="$ARTIFACT_DIR/explains/${tag}.run.json"
  local err="$ARTIFACT_DIR/explains/${tag}.stderr.jsonl"
  local rc=0
  "$BIN" --json run "$fsim" "$db" "$@" > "$out" 2> "$err" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    printf 'assemblies_e2e result=fail case=%s rc=%s fsim=%s\n' "$tag" "$rc" "$fsim" >&2
    cat "$out" >&2
    printf '\n' >&2
    exit "$rc"
  fi
  local run_id
  run_id="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["status"]=="completed" and d["stages_completed"]==6 and d["checker"]=="pass", d; print(d["run"])' "$out")"
  "$BIN" --json explain "$run_id" "$db" > "$ARTIFACT_DIR/explains/${tag}.explain.json"
  python3 -c 'import json,sys
tag, errp, outp = sys.argv[1:4]
with open(outp, "a") as w:
  for ln in open(errp):
    ln = ln.strip()
    if ln.startswith("{"):
      rec = json.loads(ln); rec["case"] = tag; w.write(json.dumps(rec, sort_keys=True) + "\n")' "$tag" "$err" "$JSONL"
}

run_case fo_transient "$ASM_DIR/forced_oscillator.fsim" --materials "$STEEL_PACK"
run_case fo_modal "$ASM_DIR/forced_oscillator.fsim" --materials "$STEEL_PACK" --analysis modal
run_case fo_harmonic "$ASM_DIR/forced_oscillator.fsim" --materials "$STEEL_PACK" --analysis harmonic
run_case fo_stationary "$ASM_DIR/forced_oscillator.fsim" --materials "$STEEL_PACK" --analysis stationary
run_case two_body "$ASM_DIR/two_body_conduction.fsim" --materials "$ALUM_PACK" --interfaces "$ATKINS_PACK"
run_case slider "$ASM_DIR/thermo_mech_slider.fsim" --materials "$STEEL_PACK"
run_case film "$ASM_DIR/shear_film_pair.fsim" --materials "$SENS_PACK" --materials "$PG50_PACK"
run_case srm1453 "$ASM_DIR/srm1453_slab.fsim" --materials "$SRM_PACK" --analysis stationary
# The device added as a file only (no Rust change), and its transient again at half the step
run_case tmc_modal "$ASM_DIR/two_mass_chain.fsim" --materials "$STEEL_PACK" --analysis modal
run_case tmc_stationary "$ASM_DIR/two_mass_chain.fsim" --materials "$STEEL_PACK" --analysis stationary
run_case tmc_transient "$ASM_DIR/two_mass_chain.fsim" --materials "$STEEL_PACK"
TMC_HALF="$ARTIFACT_DIR/two_mass_chain_half_dt.fsim"
sed 's/:dt 0.001s/:dt 0.0005s/; s/:sample-rate 1000Hz/:sample-rate 2000Hz/g' "$ASM_DIR/two_mass_chain.fsim" > "$TMC_HALF"
grep -q ":dt 0.0005s" "$TMC_HALF" || die "half-step copy of two_mass_chain.fsim has no :dt 0.0005s"
grep -q ":sample-rate 1000Hz" "$TMC_HALF" && die "half-step copy of two_mass_chain.fsim still samples at 1000 Hz"
run_case tmc_half "$TMC_HALF" --materials "$STEEL_PACK"
# Gas piston (adiabatic Ruchardt modal, equilibrium transient, and +500 N compression transient)
run_case gp_modal "$ASM_DIR/gas_piston.fsim" --materials "$STEEL_PACK" --materials "$N2_PACK" --analysis modal
run_case gp_transient "$ASM_DIR/gas_piston.fsim" --materials "$STEEL_PACK" --materials "$N2_PACK"
GP_COMP="$ARTIFACT_DIR/gas_piston_comp.fsim"
sed 's/-6361.725123519331N/-6861.725123519331N/' "$ASM_DIR/gas_piston.fsim" > "$GP_COMP"
grep -q -- "-6861.725123519331N" "$GP_COMP" || die "compression copy of gas_piston.fsim missing shifted load"
run_case gp_comp "$GP_COMP" --materials "$STEEL_PACK" --materials "$N2_PACK"
# Dry-friction stick-slip block on belt (Katsivardi et al. 2025 pure PLA / dry metallic plate)
run_case bob "$ASM_DIR/block_on_belt.fsim" --materials "$STEEL_PACK" --interfaces "$KATS_PACK"
# Rouleau 2015 rubber mount: creep under a held 0.1 N at two chamber temperatures, two exact 0.25 s steps each
for t in 288k 298k; do
  run_case "rubber_$t" "$ASM_DIR/rubber_mount_creep_$t.fsim" --materials "$STEEL_PACK" --materials "$SENS_PACK" --interfaces "$RUBBER_PACK"
done
# A PID position servo lowered from the file (.11.15), against the same loop written out
run_case servo "$ASM_DIR/servo_mass.fsim" --materials "$STEEL_PACK"
# A PI thermostat on the two_body pair (.11.15): a heater behind a limiter at 0 W, against the loop written out
run_case thermostat "$ASM_DIR/thermostat_pair.fsim" --materials "$ALUM_PACK" --interfaces "$ATKINS_PACK"
# Two-head Mylar drum + N2 cavity + hickory strike + baffled-pressure microphones (.11.9 R4 / .11.10 item 4)
run_case drum "$ASM_DIR/drum_strike.fsim" --materials "$MYLAR_PACK" --materials "$HICKORY_PACK" --materials "$N2_PACK"
# Two abutting pure-Al FE slabs on non-matching cross grids through Atkins 1964 contact (.11.10 item 5, Slice E)
run_case nonmatching "$ASM_DIR/nonmatching_thermal_pair.fsim" --materials "$ALUM_PACK" --interfaces "$ATKINS_PACK"
# A steel balance on a spiral hairspring its staff mounts (.13.6): the beat from the blade and the card's modulus
run_case hairspring "$ASM_DIR/balance_hairspring.fsim" --materials "$STEEL_PACK"
# O3b's safety catch as a .fsim (.13.1 O4f2): A36 boxes, a 3 mm rope cut by a latch, Katsivardi shoes
run_case elevator "$ASM_DIR/elevator.fsim" --materials "$A36_PACK" --materials "$ROPE_PACK" --interfaces "$KATS_PACK"
# Double-acting adiabatic N2 gas piston (.11.10 item 2 & item 7 pure-data file): modal, +500 N drive, and 0 N equilibrium
run_case dp_modal "$ASM_DIR/gas_piston_double_acting.fsim" --materials "$STEEL_PACK" --materials "$N2_PACK" --analysis modal
run_case dp_transient "$ASM_DIR/gas_piston_double_acting.fsim" --materials "$STEEL_PACK" --materials "$N2_PACK"
DP_EQ="$ARTIFACT_DIR/gas_piston_double_acting_eq.fsim"
sed 's/constant 500N/constant 0N/' "$ASM_DIR/gas_piston_double_acting.fsim" > "$DP_EQ"
grep -q "constant 0N" "$DP_EQ" || die "equilibrium copy of gas_piston_double_acting.fsim missing zero load"
run_case dp_eq "$DP_EQ" --materials "$STEEL_PACK" --materials "$N2_PACK"
# Self-sustaining card-backed pocket-watch escapement (.13.2): music wire + Shell S2 pivot oil + Bougoffa 2024 pallet friction
run_case pocket_watch "$ASM_DIR/pocket_watch_escapement.fsim" --materials "$STEEL_PACK" --materials "$OIL_PACK" --interfaces "$BOUGOFFA_PACK"
# Pires & Fonseca (2024) Model 2 laminar flat-strip aluminum fin CHT (.11.10 item 6 / .11.19 L4 bridge)
run_case pires_fonseca "$ASM_DIR/pires_fonseca_laminar_fin_cht.fsim" --materials "$ALUM_PACK"
# UO2 fuel pin under +0.2 beta reactivity step (0.1 s) and -10 beta scram (30 s) (.11.21.6)
run_case fuel_pin "$ASM_DIR/fuel_pin_reactivity_step.fsim" --materials "$UO2_PACK" --materials "$SPERT3_PACK" --interfaces "$PWR_COOL_PACK"
# Two-blade basswood NACA 0012 rotor on a Shell S2 hydrodynamic journal bearing (.11.20.8)
run_case rotor_bearing "$ASM_DIR/rotor_spinup_bearing.fsim" --materials "$BASSWOOD_PACK" --materials "$NACA0012_PACK" --materials "$ALUM_PACK" --materials "$OIL_PACK"
# Free-flight ballasted balsa NACA 0012 glider phugoid (.11.20.7)
run_case glider "$ASM_DIR/glider_phugoid.fsim" --materials "$BALSA_PACK" --materials "$ALUM_PACK" --materials "$NACA0012_PACK"
# External 20T/40T A36 steel involute spur gear pair with ISO 6336:1996 Method C stiffness (.11.16 GM3)
run_case gear_pair "$ASM_DIR/involute_gear_pair.fsim" --materials "$A36_PACK" --interfaces "$GEAR_ISO_PACK"
# Remaining 12 tracked gallery assemblies (completing 35/35 gallery coverage)
run_case eddy_brake "$ASM_DIR/eddy_current_brake.fsim" --materials "$NI200_PACK"
run_case joule_wire "$ASM_DIR/joule_heated_wire.fsim" --materials "$NI200_PACK"
run_case sommerfeld "$ASM_DIR/sommerfeld_journal_bearing.fsim" --materials "$ALUM_PACK" --materials "$OIL_PACK"
run_case steel316 "$ASM_DIR/steel316_heated_bar.fsim" --materials "$STEEL316_PACK"
run_case gas_reg "$ASM_DIR/gas_pressure_regulator.fsim" --materials "$N2_PACK"
run_case zener_beam "$ASM_DIR/zener_thermoelastic_beam.fsim" --materials "$AL2024_PACK"
run_case luikov "$ASM_DIR/luikov_conjugate_plate.fsim" --materials "$STEEL316_PACK"
run_case stefan "$ASM_DIR/neumann_stefan_melting_front.fsim" --materials "$WATER_PACK"
run_case turek_fsi "$ASM_DIR/turek_hron_fsi.fsim" --materials "$WATER_PACK"
run_case double_pend "$ASM_DIR/double_pendulum.fsim" --materials "$STEEL_PACK"
run_case arm_7dof "$ASM_DIR/articulated_arm_7dof.fsim" --materials "$STEEL_PACK"
run_case fuel_pin_fe "$ASM_DIR/fuel_pin_fe_centreline.fsim" --materials "$UO2_PACK" --materials "$SPERT3_PACK" --interfaces "$PWR_COOL_PACK"
run_case planar_four_bar "$ASM_DIR/planar_four_bar_linkage.fsim" --materials "$STEEL_PACK" --materials "$ALUM_PACK" --interfaces "$GEAR_ISO_PACK" --interfaces "$BOUGOFFA_PACK"

# Determinism repeat + replay-audit on slider across two fresh ledgers
sleep 0.05
run_case slider_repeat "$ASM_DIR/thermo_mech_slider.fsim" --materials "$STEEL_PACK"
"$BIN" --json replay-audit "$ARTIFACT_DIR/ledgers/slider.db" "$ARTIFACT_DIR/ledgers/slider_repeat.db" \
  > "$ARTIFACT_DIR/explains/replay_audit.json"

# Resume idempotency drill on completed slider ledger
SLIDER_RUN="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["run"])' "$ARTIFACT_DIR/explains/slider.run.json")"
"$BIN" --json run --resume "$SLIDER_RUN" "$ARTIFACT_DIR/ledgers/slider.db" > "$ARTIFACT_DIR/explains/slider_resume.json"

# Refusal drills (missing material card, invalid analysis mode, missing :area on contact resistance)
expect_refusal() {
  local tag="$1" want_rc="$2" needle="$3"; shift 3
  local rc=0 err="$ARTIFACT_DIR/explains/refusal_${tag}.stderr"
  "$BIN" "$@" >/dev/null 2>"$err" || rc=$?
  [[ "$rc" -eq "$want_rc" ]] || die "refusal $tag expected rc=$want_rc got rc=$rc"
  grep -q "$needle" "$err" || die "refusal $tag stderr missing '$needle'"
}
expect_refusal missing_card 4 "cli-assembly-card-missing" --json run "$ASM_DIR/thermo_mech_slider.fsim" "$ARTIFACT_DIR/ledgers/ref1.db"
expect_refusal bad_analysis 2 "cli-run-analysis-usage" --json run "$ASM_DIR/thermo_mech_slider.fsim" "$ARTIFACT_DIR/ledgers/ref2.db" --analysis bogus
NO_AREA="$ARTIFACT_DIR/two_body_no_area.fsim"
sed 's/:area 0.0025m\^2 //' "$ASM_DIR/two_body_conduction.fsim" > "$NO_AREA"
expect_refusal missing_area 4 "requires positive :area" --json run "$NO_AREA" "$ARTIFACT_DIR/ledgers/ref3.db" --materials "$ALUM_PACK" --interfaces "$ATKINS_PACK"
expect_refusal srm_transient 4 "cli-assembly-fidelity-analysis" --json run "$ASM_DIR/srm1453_slab.fsim" "$ARTIFACT_DIR/ledgers/ref4.db" --materials "$SRM_PACK" --analysis transient
SRM_BAD_DT="$ARTIFACT_DIR/srm1453_bad_dt.fsim"
sed 's/307.15K/309.15K/' "$ASM_DIR/srm1453_slab.fsim" > "$SRM_BAD_DT"
expect_refusal srm_bad_dt 4 "face temperature difference must be 20 K" --json run "$SRM_BAD_DT" "$ARTIFACT_DIR/ledgers/ref5.db" --materials "$SRM_PACK" --analysis stationary
SRM_BAD_LX="$ARTIFACT_DIR/srm1453_bad_lx.fsim"
sed 's/0.01343m/0.0254m/' "$ASM_DIR/srm1453_slab.fsim" > "$SRM_BAD_LX"
expect_refusal srm_bad_lx 4 "outside SRM 1453 production-run range" --json run "$SRM_BAD_LX" "$ARTIFACT_DIR/ledgers/ref6.db" --materials "$SRM_PACK" --analysis stationary
SRM_FIXED="$ARTIFACT_DIR/srm1453_fixed.fsim"
sed -e '/envelope boundary-conditions.*"cold_face"/d' -e 's/:target "hot_face"/:target "environment.ambient-temp"/' "$ASM_DIR/srm1453_slab.fsim" > "$SRM_FIXED"
run_case srm1453_fixed "$SRM_FIXED" --materials "$SRM_PACK" --analysis stationary
SRM_FAIL="$ARTIFACT_DIR/srm1453_fail.fsim"
sed 's/3.35W/2.95W/' "$SRM_FIXED" > "$SRM_FAIL"
run_case srm1453_fail "$SRM_FAIL" --materials "$SRM_PACK" --analysis stationary
SRM_IND="$ARTIFACT_DIR/srm1453_ind.fsim"
sed 's/3.35W/3.20W/' "$SRM_FIXED" > "$SRM_IND"
run_case srm1453_ind "$SRM_IND" --materials "$SRM_PACK" --analysis stationary
BOB_OOD="$ARTIFACT_DIR/block_on_belt_ood_n.fsim"
sed 's/:normal-force 5N/:normal-force 6N/' "$ASM_DIR/block_on_belt.fsim" > "$BOB_OOD"
expect_refusal bob_ood_n 4 "outside the validity" --json run "$BOB_OOD" "$ARTIFACT_DIR/ledgers/ref7.db" --materials "$STEEL_PACK" --interfaces "$KATS_PACK"
PF_SUPER="$ARTIFACT_DIR/pires_fonseca_supercritical_re.fsim"
sed 's/5.695713163720512m\/s/12.0m\/s/' "$ASM_DIR/pires_fonseca_laminar_fin_cht.fsim" > "$PF_SUPER"
expect_refusal pf_supercritical_re 4 "exceeds laminar CHT ceiling" --json run "$PF_SUPER" "$ARTIFACT_DIR/ledgers/ref8.db" --materials "$ALUM_PACK"
FP_OOD="$ARTIFACT_DIR/fuel_pin_ood_temp.fsim"
sed 's/:temperature 600K/:temperature 400K/' "$ASM_DIR/fuel_pin_reactivity_step.fsim" > "$FP_OOD"
expect_refusal fp_ood_temp 4 "outside feedback temperature domain" --json run "$FP_OOD" "$ARTIFACT_DIR/ledgers/ref9.db" --materials "$UO2_PACK" --materials "$SPERT3_PACK" --interfaces "$PWR_COOL_PACK"
RB_LOW_RE="$ARTIFACT_DIR/rotor_bearing_low_re.fsim"
sed 's/45rad\/s/5rad\/s/' "$ASM_DIR/rotor_spinup_bearing.fsim" > "$RB_LOW_RE"
expect_refusal rb_low_re 4 "station-section-domain" --json run "$RB_LOW_RE" "$ARTIFACT_DIR/ledgers/ref10.db" --materials "$BASSWOOD_PACK" --materials "$NACA0012_PACK" --materials "$ALUM_PACK" --materials "$OIL_PACK"

# Independent closed-form Python oracles + summary receipt emission
python3 - "$ARTIFACT_DIR" "$SOURCE_IDENTITY" "$RUNNER_SHA256" "$JSONL" "$RECEIPT" \
  "$ASM_DIR/forced_oscillator.fsim" "$ASM_DIR/two_body_conduction.fsim" "$ASM_DIR/thermo_mech_slider.fsim" \
  "$STEEL_PACK" "$ALUM_PACK" "$ATKINS_PACK" "${FILM_INPUTS[@]}" <<'PY'
import hashlib, json, math, pathlib, sys
art, src_id, runner_sha, jsonl_p, rcpt_p = sys.argv[1:6]
inputs = sys.argv[6:]
exp = pathlib.Path(art) / "explains"
ld = lambda name: json.loads((exp / name).read_text())
probes = lambda e: {p["name"]: p["values"] for p in e["probe_series"]["probes"]}
wres = lambda e: abs(e["window_ledger"]["totals"]["energy_residual_j"])

# 1. Forced oscillator (m=1.95 kg, c=4 N*s/m, k=200 N/m, F=10 N)
m, c, k, F = 7800.0 * 0.1 * 0.05 * 0.05, 4.0, 200.0, 10.0
wn = math.sqrt(k / m); zeta = c / (2.0 * math.sqrt(k * m)); wd = wn * math.sqrt(1.0 - zeta * zeta)
e_ft, e_fm, e_fh, e_fs = ld("fo_transient.explain.json"), ld("fo_modal.explain.json"), ld("fo_harmonic.explain.json"), ld("fo_stationary.explain.json")
pm, ph, ps, pt = probes(e_fm), probes(e_fh), probes(e_fs), probes(e_ft)
err_wn = abs(pm["modal.natural_rad_s"][0] - wn)
err_fd = abs(pm["modal.frequency_hz"][0] - wd / (2.0 * math.pi))
err_z = abs(pm["modal.damping_ratio"][0] - zeta)
assert max(err_wn, err_fd, err_z) <= 1e-9, (err_wn, err_fd, err_z)
err_harm = max(abs(got - abs(complex(c, m * 2*math.pi*f) / complex(k - m*(2*math.pi*f)**2, c*2*math.pi*f)))
               for f, got in zip((1.0, 2.0, 5.0), ph["harmonic.transfer_magnitude"]))
assert err_harm <= 1e-9, err_harm
err_xeq = abs(abs(ps["stationary.state.joint.spring_damper.spring.state"][0]) - F / k)
assert err_xeq <= 1e-9 and ps["stationary.residual_norm"][0] <= 1e-9, (err_xeq, ps)
xs, vs = pt["mass_pos"], pt["mass_vel"]
fo_ex = max(abs(x - (F/k)*(1.0 - math.exp(-zeta*wn*i*0.001)*(math.cos(wd*i*0.001) + (zeta*wn/wd)*math.sin(wd*i*0.001)))) for i, x in enumerate(xs))
fo_ev = max(abs(v - (F/(m*wd))*math.exp(-zeta*wn*i*0.001)*math.sin(wd*i*0.001)) for i, v in enumerate(vs))
assert fo_ex <= 1e-5 and fo_ev <= 1e-4 and wres(e_ft) <= 1e-12, (fo_ex, fo_ev, wres(e_ft))

# 2. Two-body conduction (NBS C447 Al + Atkins 1964 R''=3.1606e-4 at 313 kPa, A=0.0025 m^2)
e_tb = ld("two_body.explain.json"); ptb = probes(e_tb)
assert "area-specific-thermal-contact-resistance" in json.dumps(e_tb["lowering_receipt"])
Ch = 2700.0 * (0.06 * 0.05 * 0.05) * 945.584; Cc = 2700.0 * (0.04 * 0.05 * 0.05) * 945.584
G = 0.0025 / 3.1606e-4; Q = 500.0; T0 = 293.15; tau = Ch * Cc / (G * (Ch + Cc))
Th, Tc = ptb["hot_temp"], ptb["cold_temp"]
tb_eh = tb_ec = tb_en = 0.0
for i, (th, tc) in enumerate(zip(Th, Tc)):
  t = i * 0.05; t_avg = T0 + (Q / (Ch + Cc)) * t; dlt = (Q * Cc / (G * (Ch + Cc))) * (1.0 - math.exp(-t / tau))
  tb_eh = max(tb_eh, abs(th - (t_avg + (Cc / (Ch + Cc)) * dlt)))
  tb_ec = max(tb_ec, abs(tc - (t_avg - (Ch / (Ch + Cc)) * dlt)))
  tb_en = max(tb_en, abs(Ch * (th - T0) + Cc * (tc - T0) - Q * t))
assert tb_eh <= 1e-4 and tb_ec <= 1e-4 and tb_en <= 1e-8 and wres(e_tb) <= 1e-9, (tb_eh, tb_ec, tb_en)
assert 289.35 <= Th[-1] <= 305.85 and 289.35 <= Tc[-1] <= 305.85, (Th[-1], Tc[-1])

# 3. Thermo-mech slider (m=1.95 kg, C=947.7 J/K, c=12, k=400, F=5+15 sin(6pi t + 0.25))
e_sl = ld("slider.explain.json"); psl = probes(e_sl)
C_s = m * 486.0; cs, ks, F0, Af, om, phi, dt = 12.0, 400.0, 5.0, 15.0, 2*math.pi*3.0, 0.25, 0.001
wns = math.sqrt(ks / m); zs = cs / (2.0 * math.sqrt(ks * m)); wds = wns * math.sqrt(1.0 - zs * zs)
amp_c = Af * complex(math.cos(phi), math.sin(phi)) / complex(ks - m*om*om, cs*om)
xp = lambda t: F0/ks + (amp_c * complex(math.cos(om*t), math.sin(om*t))).imag
vp = lambda t: (1j * om * amp_c * complex(math.cos(om*t), math.sin(om*t))).imag
C1 = -xp(0.0); C2 = (-vp(0.0) + zs * wns * C1) / wds
sxs, svs, traw, tlag = psl["slider_pos"], psl["slider_vel"], psl["slider_temp_raw"], psl["slider_temp"]
sl_ex = sl_ev = 0.0
for i, (x, v) in enumerate(zip(sxs, svs)):
  t = i * dt; et = math.exp(-zs * wns * t)
  xh = et * (C1*math.cos(wds*t) + C2*math.sin(wds*t))
  vh = et * ((-zs*wns*C1 + wds*C2)*math.cos(wds*t) + (-zs*wns*C2 - wds*C1)*math.sin(wds*t))
  sl_ex = max(sl_ex, abs(x - (xp(t) + xh))); sl_ev = max(sl_ev, abs(v - (vp(t) + vh)))
sinc = math.sin(0.5 * om * dt) / (0.5 * om * dt)
W_ext = Q_damp = sl_etot = sl_eth = 0.0
for i in range(len(sxs) - 1):
  vm = 0.5 * (svs[i] + svs[i + 1]); fm = F0 + Af * math.sin(om * (i + 0.5) * dt + phi) * sinc
  W_ext += dt * fm * vm; Q_damp += dt * cs * vm * vm
  Em = 0.5 * m * svs[i + 1]**2 + 0.5 * ks * sxs[i + 1]**2; Et = C_s * (traw[i + 1] - traw[0])
  sl_etot = max(sl_etot, abs(Em + Et - W_ext)); sl_eth = max(sl_eth, abs(Et - Q_damp))
alpha = 1.0 - math.exp(-dt / 0.005); tf = [traw[0]]
for y in traw[1:]: tf.append(tf[-1] + alpha * (y - tf[-1]))
sl_tc = max(abs(a - b) for a, b in zip(tlag, tf))
assert sl_ex <= 1e-5 and sl_ev <= 1e-4 and sl_etot <= 1e-9 and sl_eth <= 1e-9 and sl_tc <= 1e-12 and wres(e_sl) <= 1e-12

# 4. Eight-term QoI uncertainty budgets & verdicts across all gallery runs
CANON_TERMS = ["roundoff", "solver-algebraic", "discretization", "geometry", "parameters", "boundary-conditions", "model-form", "measurement"]
def check_budget(e, req_id, min_disc=0.0, roundoff_measured=True):
  qb = e["qoi_budget"]
  assert qb and len(qb["requirements"]) == 1 and qb["requirements"][0]["id"] == req_id, qb
  r = qb["requirements"][0]
  assert r["outcome"] == "indeterminate" and [t["kind"] for t in r["terms"]] == CANON_TERMS, r
  byk = {t["kind"]: t for t in r["terms"]}
  if roundoff_measured:
    assert byk["roundoff"]["state"] == "measured" and byk["roundoff"]["value"] >= 0.0, r
  else:
    assert byk["roundoff"]["state"] == "no-data" and "roundoff" in r["unmeasured_terms"], r
  assert byk["solver-algebraic"]["state"] == "measured" and byk["solver-algebraic"]["value"] >= 0.0, r
  assert byk["discretization"]["state"] == "measured" and byk["discretization"]["value"] >= min_disc, r
  assert all(k in r["unmeasured_terms"] and byk[k]["state"] == "no-data" for k in ("geometry", "parameters", "boundary-conditions", "model-form", "measurement")), r
  assert any(x["label"] == "step_halving" and x["wall_s"] >= 0.0 for x in qb["extra_runs"]), qb["extra_runs"]
  return {"id": req_id, "outcome": r["outcome"], "solver_state": byk["solver-algebraic"]["state"], "unmeasured_terms": r["unmeasured_terms"]}
bv_ft, bv_tb, bv_sl = check_budget(e_ft, "pos_limit", fo_ex), check_budget(e_tb, "hot_limit", tb_eh), check_budget(e_sl, "temp_limit")
bv_fm = check_budget(e_fm, "mode1_freq", roundoff_measured=True)
bv_fh = check_budget(e_fh, "harm_peak", roundoff_measured=False)
bv_fs = check_budget(e_fs, "eq_extension", roundoff_measured=False)

# 5. Determinism replay-audit + resume idempotency
ra = ld("replay_audit.json"); sr = ld("slider.run.json"); sres = ld("slider_resume.json")
assert ra["status"] == "clean" and ra["clean"] is True and ra["compared"] == 7 and not ra["deterministic_mismatches"], ra
assert sres["run"] == sr["run"] and sres["status"] == "completed" and sres["stages_completed"] == 6 and e_sl["plan_hash"] == sr["plan_hash"], sres

# 6. Shear-film pair (Al discs r=0.05 m, h=0.01 m, +-10 rad/s about the shared axis; PG50 mu=3.10 mPa*s, gap 0.1 mm)
e_sf = ld("film.explain.json"); wl = e_sf["window_ledger"]; tot = wl["totals"]; Qf = tot["dissipated_j"]
nodes = {n["name"]: n for n in wl["nodes"]}
Iz = 2700.0 * math.pi * 0.05**2 * 0.01 * 0.05**2 / 2.0; ct = 0.0031 * (math.pi * 0.05**2)**2 / (2.0 * math.pi) / 1e-4
sf_q = abs(Qf / (0.5 * (Iz / 2.0) * 20.0**2 * (1.0 - math.exp(-4.0 * ct * wl["duration_s"] / Iz))) - 1.0)
sf_acc = max(abs(nodes["thermal-timeline"]["stored_change_j"] - 0.9 * Qf), abs(tot["sink_heat_j"] - 0.1 * Qf),
             abs(nodes["viscous-network"]["stored_change_j"] + Qf), wres(e_sf), abs(tot["numerical_loss_j"])) / Qf
assert wl["duration_s"] == 1.0 and tot["boundary_energy_in_j"] == 0.0 and sf_q <= 1e-12 and sf_acc <= 1e-12, (sf_q, sf_acc, tot)
# Each disc's spin decays at 2 c_t / I_z (the energy at twice that); each cell's C (T - T0) is its share of the heat,
# within two roundings at T's size, 2 ulp(T) C, from each sample's own T (MB 39197, 39225).
psf = probes(e_sf); Cc = 2700.0 * 0.02**3 * 945.584; Qt = lambda t: 0.5 * (Iz / 2.0) * 20.0**2 * (1.0 - math.exp(-4.0 * ct * t / Iz))
sf_w = max(abs(w - s * 10.0 * math.exp(-2.0 * ct * i * 0.01 / Iz)) / 10.0
           for s, k in ((1.0, "lower_spin"), (-1.0, "upper_spin")) for i, w in enumerate(psf[k]))
sf_c = max(abs(Cc * (T - 293.15) - f * Qt(i * 0.01)) / (2.0 * math.ulp(T) * Cc)
           for f, k in ((0.7, "lower_cell_temp"), (0.2, "upper_cell_temp")) for i, T in enumerate(psf[k]))
assert all(len(v) == 101 for v in psf.values()) and len(psf) == 4 and sf_w <= 1e-12 and sf_c <= 1.0, (sf_w, sf_c)
bv_sf = check_budget(e_sf, "cell_temp_limit")

# 7. NIST SRM 1453 EPS slab (stationary 1-D steady conduction + 8-term determinate pass/fail/indeterminate)
e_srm = ld("srm1453.explain.json"); psrm = probes(e_srm)
k_srm = 0.00111 - 0.0000424 * 41.0 + 0.000115 * 297.15
q_srm = k_srm * (0.25 * 0.25 / 0.01343) * 20.0
srm_rel = abs(psrm["slab_heat_rate"][0] - q_srm) / q_srm
assert srm_rel <= 1e-12 and psrm["stationary.residual_norm"][0] == 0.0, (srm_rel, psrm)
r_srm = e_srm["qoi_budget"]["requirements"][0]
byk_srm = {t["kind"]: t for t in r_srm["terms"]}
assert r_srm["outcome"] == "pass" and r_srm["unmeasured_terms"] == [], r_srm
assert [t["kind"] for t in r_srm["terms"]] == CANON_TERMS and byk_srm["model-form"]["state"] == "measured", r_srm
# What the source cannot see: conductivity off its measured average in the 0.1 K of tolerance outside the 20 K span.
# That average is the card's at the mean of the faces, which their tolerances move by 0.05 K at most.
f_srm = lambda t: 0.00111 - 0.0000424 * 41.0 + 0.000115 * t
up_srm = (20.0 * f_srm(313.0) * 1.015 - 4.25 * f_srm(293.0) * 0.985) / 15.75 - 0.985 * f_srm(297.10)
lo_srm = 1.015 * f_srm(297.20) - (20.0 * f_srm(281.0) * 0.985 - 3.95 * f_srm(301.0) * 1.015) / 16.05
form_srm = max(up_srm, lo_srm) * 0.2505**2 / 0.01318 * 0.1
assert abs(byk_srm["model-form"]["value"] - form_srm) < 1e-9 and 1.7e-3 < form_srm < 1.9e-3, (byk_srm["model-form"], form_srm)
assert all(byk_srm[k]["state"] == "measured" and byk_srm[k]["value"] > 0.0 for k in ("roundoff", "parameters", "geometry", "boundary-conditions", "measurement")), byk_srm
joint_hi = 1.015 * k_srm * 0.2505**2 * 20.1 / 0.01318 + 0.005
assert abs(q_srm + sum(byk_srm[k]["value"] for k in ("parameters", "geometry", "boundary-conditions", "measurement")) - joint_hi) < 1e-11, byk_srm
# Fixed prescribed temperatures with only the ambient air varying keep ΔT at 20 K.
r_pass = ld("srm1453_fixed.explain.json")["qoi_budget"]["requirements"][0]
byk_fixed = {t["kind"]: t for t in r_pass["terms"]}
assert r_pass["outcome"] == "pass" and r_pass["unmeasured_terms"] == [] and [t["kind"] for t in r_pass["terms"]] == CANON_TERMS, r_pass
assert byk_srm["discretization"]["state"] == byk_fixed["discretization"]["state"] == byk_fixed["model-form"]["state"] == "negligible", byk_fixed
assert byk_fixed["boundary-conditions"]["state"] == "measured" and byk_fixed["boundary-conditions"]["value"] == 0.0, byk_fixed
r_fail = ld("srm1453_fail.explain.json")["qoi_budget"]["requirements"][0]
r_ind = ld("srm1453_ind.explain.json")["qoi_budget"]["requirements"][0]
assert r_fail["outcome"] == "fail" and r_fail["unmeasured_terms"] == [], r_fail
assert r_ind["outcome"] == "indeterminate" and r_ind["unmeasured_terms"] == [], r_ind

# 8. Two-mass chain, added as a file only (steel card rho = 7800 kg/m^3: m1 = 1.95 kg, m2 = 1.17 kg; anchor -k1,c1- m1 -k2,c2- m2,
# k1 = 200, k2 = 150 N/m, c = 0.02 k (stiffness-proportional, so the undamped modes decouple), F = 10 N on m2 from rest)
m1, m2 = 7800.0 * 0.1 * 0.05 * 0.05, 7800.0 * 0.06 * 0.05 * 0.05
k1, k2, beta, Ft = 200.0, 150.0, 0.02, 10.0
qa, qb, qc = m1 * m2, -(m1 * k2 + m2 * (k1 + k2)), k1 * k2
tm_modes = []
for w2 in sorted(((-qb - math.sqrt(qb*qb - 4*qa*qc)) / (2*qa), (-qb + math.sqrt(qb*qb - 4*qa*qc)) / (2*qa))):
  phi = (k2, k1 + k2 - w2 * m1); w = math.sqrt(w2); zt = beta * w / 2.0
  tm_modes.append((w2, phi, phi[1] * Ft / (m1 * phi[0]**2 + m2 * phi[1]**2), w, zt, w * math.sqrt(1.0 - zt * zt)))
def tm_exact(t):
  x = [0.0, 0.0]
  for w2, phi, f, w, zt, wd in tm_modes:
    q = f / w2 * (1.0 - math.exp(-zt*w*t) * (math.cos(wd*t) + zt*w/wd * math.sin(wd*t)))
    x[0] += phi[0] * q; x[1] += phi[1] * q
  return x
e_tm, e_ts, e_tt, e_th = ld("tmc_modal.explain.json"), ld("tmc_stationary.explain.json"), ld("tmc_transient.explain.json"), ld("tmc_half.explain.json")
ptm, pts = probes(e_tm), probes(e_ts)
# Each mode appears once per conjugate eigenvalue: (w1, w1, w2, w2)
tm_err_modal = max(abs(got - want) for key, pick in (("modal.natural_rad_s", lambda m: m[3]), ("modal.frequency_hz", lambda m: m[5] / (2.0 * math.pi)),
                                                    ("modal.damping_ratio", lambda m: m[4]))
                   for got, want in zip(ptm[key], [pick(m) for m in tm_modes for _ in (0, 1)]))
assert all(len(ptm[k]) == 4 for k in ("modal.natural_rad_s", "modal.frequency_hz", "modal.damping_ratio")) and tm_err_modal <= 1e-9, (tm_err_modal, ptm)
tm_err_stat = max(abs(pts["stationary.state.joint.ground_link.spring.state"][0] + Ft / k1),
                  abs(pts["stationary.state.joint.middle_link.spring.state"][0] + Ft / k2),
                  abs(pts["stationary.state.inner.velocity_m_s"][0]), abs(pts["stationary.state.outer.velocity_m_s"][0]))
assert tm_err_stat <= 1e-9 and pts["stationary.residual_norm"][0] <= 1e-9, (tm_err_stat, pts)
def tm_err(e, horizon=1.0):
  pr = probes(e); xi, xo = pr["inner_pos"], pr["outer_pos"]; dt = horizon / (len(xi) - 1)
  return (max(abs(x - tm_exact(i * dt)[0]) for i, x in enumerate(xi)), max(abs(x - tm_exact(i * dt)[1]) for i, x in enumerate(xo)), len(xi))
tm_full, tm_half = tm_err(e_tt), tm_err(e_th)
tm_ratio = (tm_full[0] / tm_half[0], tm_full[1] / tm_half[1])
# Second order: the error against the exact modal superposition falls by 4 when dt halves
assert tm_full[2] == 1001 and tm_half[2] == 2001 and max(tm_full[:2]) <= 5e-6 and all(3.9 <= r <= 4.1 for r in tm_ratio), (tm_full, tm_half, tm_ratio)
assert wres(e_tt) <= 1e-12 and wres(e_th) <= 1e-12, (wres(e_tt), wres(e_th))
bv_tm_m = check_budget(e_tm, "mode2_freq", roundoff_measured=True)
bv_tm_s = check_budget(e_ts, "outer_eq_ext", roundoff_measured=False)
bv_tm_t = check_budget(e_tt, "outer_pos_limit", roundoff_measured=True)
bv_tm_h = check_budget(e_th, "outer_pos_limit", roundoff_measured=True)

# 9. Gas piston (N2 NASA-9 McBride 2002 + Lemmon 2004, r=0.15 m, h=0.20 m, T0=300 K, p0=90 kPa; steel 0.1 m cube m=7.8 kg)
gp_r, gp_h, gp_t0, gp_p0, gp_mp = 0.15, 0.20, 300.0, 90000.0, 7800.0 * 0.1**3
gp_A, gp_V0 = math.pi * gp_r**2, math.pi * gp_r**2 * gp_h
# Exact NASA-9 N2 (200..1000 K, McBride 2002) cp/R and molar mass 0.0280134 kg/mol:
gp_R = 8.31446261815324 / 0.0280134
gp_cp_R = lambda T: (22103.71497 * T**-2 - 381.846182 * T**-1 + 6.08273836
                     - 8.53091441e-3 * T + 1.384646189e-5 * T**2
                     - 9.62579362e-9 * T**3 + 2.519705809e-12 * T**4)
gp_cv0 = (gp_cp_R(gp_t0) - 1.0) * gp_R; gp_gam = gp_cp_R(gp_t0) / (gp_cp_R(gp_t0) - 1.0)
gp_wiso2 = gp_p0 * gp_A**2 / (gp_mp * gp_V0); gp_wad2 = gp_gam * gp_wiso2
gp_fad = math.sqrt(gp_wad2) / (2.0 * math.pi)
e_gpm, e_gpt, e_gpc = ld("gp_modal.explain.json"), ld("gp_transient.explain.json"), ld("gp_comp.explain.json")
pgpm, pgpt, pgpc = probes(e_gpm), probes(e_gpt), probes(e_gpc)
gp_ad_idx = next(i for i, f in enumerate(pgpm["modal.frequency_hz"]) if f > 1.0)
gp_fad_rel = abs(pgpm["modal.frequency_hz"][gp_ad_idx] - gp_fad) / gp_fad
gp_z_ad = abs(pgpm["modal.damping_ratio"][gp_ad_idx])
assert gp_fad_rel <= 1e-6 and gp_z_ad <= 1e-6, (gp_fad_rel, gp_z_ad, pgpm)
bv_gpm = check_budget(e_gpm, "ruchardt_freq", roundoff_measured=True)
bv_gpt = check_budget(e_gpt, "gas_temp_max", roundoff_measured=False)
bv_gpc = check_budget(e_gpc, "gas_temp_max", roundoff_measured=False)
gp_eq_v = max(abs(v) for v in pgpt["piston_vel"]); gp_eq_t = max(abs(t - gp_t0) for t in pgpt["gas_temp"])
assert gp_eq_v <= 1e-11 and gp_eq_t <= 1e-11 and wres(e_gpt) <= 1e-12, (gp_eq_v, gp_eq_t, wres(e_gpt))
# Independent RK4 adiabatic ideal-gas ODE for +500 N compression step (dt_rk4 = 1e-5 s)
gp_st = [0.0, 0.0, gp_V0, gp_t0]; gp_fext = -gp_p0 * gp_A - 500.0
gp_mg = gp_p0 * gp_V0 / (gp_R * gp_t0)
def gp_rhs(y):
  p = gp_mg * gp_R * y[3] / y[2]; cv = (gp_cp_R(y[3]) - 1.0) * gp_R
  return [y[1], (p * gp_A + gp_fext) / gp_mp, gp_A * y[1], -(p * gp_A * y[1]) / (gp_mg * cv)]
gp_rk = [gp_st[:]]
for _ in range(40):
  for _ in range(50):
    h4 = 1e-5; k1 = gp_rhs(gp_st)
    k2 = gp_rhs([a + 0.5*h4*b for a, b in zip(gp_st, k1)])
    k3 = gp_rhs([a + 0.5*h4*b for a, b in zip(gp_st, k2)])
    k4 = gp_rhs([a + h4*b for a, b in zip(gp_st, k3)])
    gp_st = [a + h4*(b1 + 2*b2 + 2*b3 + b4)/6.0 for a, b1, b2, b3, b4 in zip(gp_st, k1, k2, k3, k4)]
  gp_rk.append(gp_st[:])
gp_comp_x = max(abs(a - b[0]) for a, b in zip(pgpc["piston_pos"], gp_rk))
gp_comp_v = max(abs(a - b[1]) for a, b in zip(pgpc["piston_vel"], gp_rk))
gp_comp_t = max(abs(a - b[3]) for a, b in zip(pgpc["gas_temp"], gp_rk))
assert len(pgpc["gas_temp"]) == 41 and gp_comp_x <= 5e-6 and gp_comp_v <= 1e-4 and gp_comp_t <= 2e-3 and wres(e_gpc) <= 1e-9, (gp_comp_x, gp_comp_v, gp_comp_t, wres(e_gpc))

# 10. Dry-friction stick-slip block on belt (Katsivardi et al. 2025 Table 3: mu_s=0.371, mu_k=0.195 at N=5 N, v=0.0025 m/s; 500 g steel sled m=0.5 kg, k=1000 N/m, ambient heat)
e_bob = ld("bob.explain.json"); pbob = probes(e_bob)
bob_m, bob_k, bob_N, bob_v, bob_mus, bob_muk, bob_dt = 0.5, 1000.0, 5.0, 0.0025, 0.371, 0.195, 0.001
bob_w = math.sqrt(bob_k / bob_m); bob_xs, bob_xk = bob_mus * bob_N / bob_k, bob_muk * bob_N / bob_k; bob_d = bob_xs - bob_xk
bob_T_ex = 2.0 * bob_d / bob_v + 2.0 * (math.pi - math.atan(bob_w * bob_d / bob_v)) / bob_w
bob_W_ex = bob_muk * bob_N * bob_v * bob_T_ex; bob_vslip_ex = bob_v + math.hypot(bob_v, bob_d * bob_w)
bpos, bvel = pbob["block_pos"], pbob["block_vel"]
bob_cr = [(i - 1 + (bob_xk - bpos[i - 1]) / (bpos[i] - bpos[i - 1])) * bob_dt
          for i in range(1, len(bpos)) if abs(bvel[i] - bob_v) < 1e-6 and bpos[i - 1] < bob_xk <= bpos[i]]
bob_periods = [bob_cr[j + 1] - bob_cr[j] for j in range(len(bob_cr) - 1)]
bob_T_err = max(abs(t - bob_T_ex) for t in bob_periods)
bob_tot = e_bob["window_ledger"]["totals"]; bob_diss = bob_tot["dissipated_j"]
bob_W_cyc = bob_diss / len(bob_periods); bob_W_rel = abs(bob_W_cyc - bob_W_ex) / bob_W_ex
bob_amb_rel = abs(bob_tot["sink_heat_j"] - bob_diss) / bob_diss
bob_vslip_pk = max(abs(bob_v - v) for v in bvel)
bob_rcpt = json.dumps(e_bob["lowering_receipt"])
print(f"block_on_belt: cycles={len(bob_periods)} T_exact={bob_T_ex:.9f}s max_period_err={bob_T_err:.3e}s (<dt={bob_dt}s) W_cyc={bob_W_cyc*1e3:.6f}mJ W_rel={bob_W_rel:.3e} peak_slip={bob_vslip_pk*1e3:.3f}mm/s (exact {bob_vslip_ex*1e3:.3f}mm/s, {bob_vslip_pk/bob_v:.2f}xV)")
assert len(bob_periods) == 4 and bob_T_err < bob_dt and bob_W_rel <= bob_dt / bob_T_ex + 1e-9, (len(bob_periods), bob_T_err, bob_W_rel)
assert bob_amb_rel <= 1e-12 and wres(e_bob) <= 1e-12 and abs(bob_vslip_pk - bob_vslip_ex) / bob_vslip_ex <= 1e-2, (bob_amb_rel, wres(e_bob), bob_vslip_pk, bob_vslip_ex)
assert "static-friction-coefficient.held" in bob_rcpt and "kinetic-friction-coefficient.held" in bob_rcpt
assert "default: no thermal side; all heat to ambient" in bob_rcpt
bv_bob = check_budget(e_bob, "block_pos_cap", roundoff_measured=True)

# 11. Rouleau 2015 self-adhesive rubber mount (seed card: Table 1's 12 Maxwell branches and G0 at Tr = 293.15 K, each
# k = G / 11 N/m on x only; WLF C1 = 9.23, C2 = 141.2 K) between free steel boxes (m_a = 1.95 kg, m_b = 0.975 kg),
# drive_x 0.1 N from relaxed rest, all of its heat to the Al chamber cell whose temperature shifts it. The moving box's
# x velocity at each 0.25 s step end against exp(A dt) of the relative system [v, e_eq, e_1..e_12, 1] in 50-digit
# decimal arithmetic; three planted mutations (eq dropped, a_T = 1, tau_1 and tau_2 swapped) each miss by >= 100 rb_tol.
import decimal
decimal.getcontext().prec = 50; Dd = decimal.Decimal
rb_G = [150000, 43000, 80000, 157000, 416000, 1522000, 2282000, 5795000, 6282000, 13890000, 15670000, 15400000, 8180000]
rb_tau = ["3.25e-1", "1.29e-1", "4.97e-2", "1.43e-2", "3.50e-3", "1.30e-3", "5.89e-4", "2.27e-4", "8.84e-5", "2.53e-5", "4.55e-6", "2.04e-7"]
rb_ma, rb_mb, rb_F, rb_n, rb_tol = Dd(7800) * Dd("0.1") * Dd("0.05")**2, Dd(7800) * Dd("0.05")**3, Dd("0.1"), 15, 1e-9
rb_dt = Dd("0.25")
rb_mu = rb_ma * rb_mb / (rb_ma + rb_mb)
rb_aT = lambda T: Dd(10) ** (Dd("-9.23") * (Dd(repr(T)) - Dd("293.15")) / (Dd("141.2") + Dd(repr(T)) - Dd("293.15")))
rb_mul = lambda X, Y: [[sum(X[i][m] * Y[m][j] for m in range(rb_n)) for j in range(rb_n)] for i in range(rb_n)]
def rb_creep(T, mut=""):
  tau, aT = rb_tau[:], Dd(1) if mut == "aT1" else rb_aT(T)
  if mut == "swap": tau[0], tau[1] = tau[1], tau[0]
  k = [Dd(0 if (mut == "no_eq" and i == 0) else g) / 11 for i, g in enumerate(rb_G)]
  A = [[Dd(0)] * rb_n for _ in range(rb_n)]; A[0][14] = rb_F / rb_mu
  for i in range(13):
    A[0][1 + i], A[1 + i][0] = -k[i] / rb_mu, Dd(1)
    if i: A[1 + i][1 + i] = -1 / (aT * Dd(tau[i - 1]))
  s = 0
  while max(sum(abs(x) for x in r) for r in A) * rb_dt / 2**s > Dd("0.5"): s += 1
  M = [[x * rb_dt / 2**s for x in r] for r in A]; E = [[Dd(int(i == j)) for j in range(rb_n)] for i in range(rb_n)]; t = E
  for j in range(1, 30):
    t = [[x / j for x in r] for r in rb_mul(t, M)]; E = [[a + b for a, b in zip(r, q)] for r, q in zip(E, t)]
  for _ in range(s): E = rb_mul(E, E)
  z, vs = [Dd(0)] * 14 + [Dd(1)], [0.0]
  for _ in range(2):
    z = [sum(E[i][m] * z[m] for m in range(rb_n)) for i in range(rb_n)]; vs.append(float(z[0] * rb_ma / (rb_ma + rb_mb)))
  # From rest e_eq is the stretch u: drive work F u; the network holds the memory plus the relative kinetic energy
  return vs, float(rb_F * z[1]), float(sum(ki * zi**2 / 2 for ki, zi in zip(k, z[1:14])) + rb_mu * z[0]**2 / 2)
rb = {}
for T in (288.15, 298.0):
  tag = f"rubber_{int(T)}k"; e = ld(f"{tag}.explain.json"); p = probes(e); wl = e["window_ledger"]; tot = wl["totals"]
  nd = {x["name"]: x for x in wl["nodes"]}; (vs, W, S), Q, Ca = rb_creep(T), tot["dissipated_j"], 2700.0 * 0.05**3 * 945.584
  vmax = max(abs(v) for v in vs); rel = lambda xs: max(abs(a - b) for a, b in zip(xs, vs)) / vmax
  err, plant = rel(p["moving_v"]), min(rel(rb_creep(T, m)[0]) for m in ("no_eq", "aT1", "swap"))
  led = max(abs(tot["boundary_energy_in_j"] / W - 1), abs(Q / (W - S) - 1), abs(nd["relaxation-network"]["port_energy_in_j"] / S - 1))
  cell = abs(Ca * (p["chamber_t"][-1] - T) - Q) / (2.0 * math.ulp(T) * Ca)
  # The cell warms by Q / C over the run, which moves a_T by d(ln a_T)/dT * Q / C of itself
  drift = math.log(10) * 9.23 * 141.2 / (141.2 + T - 293.15)**2 * Q / Ca
  assert len(p["moving_v"]) == 3 and err <= rb_tol and plant >= 100 * rb_tol and led <= 1e-8 and cell <= 1.0, (tag, err, plant, led, cell)
  assert tot["sink_heat_j"] == 0.0 and drift <= rb_tol and wres(e) <= 1e-18, (tag, drift, tot)
  rb[tag] = {"a_t": float(rb_aT(T)), "vel_rel": err, "smallest_plant_rel": plant, "ledger_rel": led,
             "cell_heat_over_2ulp_floor": cell, "a_t_drift_rel": drift, "energy_residual_j": wres(e),
             "verdict": check_budget(e, "chamber_temp_limit", roundoff_measured=True)}

# 11. PID servo (7.8 kg steel cube, -12 N push, PID position law sampled at 16 Hz, held over four 1/64 s steps)
sv_m, sv_T, sv_dt, sv_push = 7800.0 * 0.1**3, 1.0 / 16.0, 1.0 / 64.0, -12.0
sv_kp, sv_ki, sv_kd, sv_r = 72.0, 36.0, 38.4, 0.05
sv_x, sv_v, sv_s, sv_ep, sv_xs, sv_vs = 0.0, 0.0, 0.0, 0.0, [0.0], [0.0]
for _ in range(192):
  sv_e = sv_r - sv_x; sv_s += sv_e; sv_u = sv_kp * sv_e + sv_ki * sv_T * sv_s + sv_kd * (sv_e - sv_ep) / sv_T; sv_ep = sv_e
  for _ in range(4):
    sv_v1 = sv_v + (sv_u + sv_push) * sv_dt / sv_m; sv_x += 0.5 * (sv_v + sv_v1) * sv_dt; sv_v = sv_v1
    sv_xs.append(sv_x); sv_vs.append(sv_v)
e_sv = ld("servo.explain.json"); psv = probes(e_sv)
sv_ex = max(abs(a - b) for a, b in zip(psv["mass_pos"], sv_xs)); sv_ev = max(abs(a - b) for a, b in zip(psv["mass_vel"], sv_vs))
# The integral term holds the push: without it the body would settle at r + push/kp = -0.1167 m
sv_off = abs(psv["mass_pos"][-1] - sv_r)
assert len(psv["mass_pos"]) == len(sv_xs) == 769 and sv_ex <= 1e-12 and sv_ev <= 1e-12, (sv_ex, sv_ev, len(psv["mass_pos"]))
assert sv_off <= 1e-4 and wres(e_sv) <= 1e-12, (sv_off, wres(e_sv))
bv_sv = check_budget(e_sv, "setpoint_final_cap", roundoff_measured=False)

# 12. PI thermostat (the two_body pair; PI on "hot" at 16 Hz, its command clamped at 0 W and held over four 1/64 s steps)
e_th = ld("thermostat.explain.json"); pth = probes(e_th); rb_th = e_th["lowering_receipt"]["body"]
th_C = {c["part_name"]: next(p["value"] for p in c["parameter_sources"] if p["parameter"] == "heat_capacity")
        for c in rb_th["components"]}
th_G = next(p["value"] for p in rb_th["interfaces"][0]["parameter_sources"] if p["parameter"] == "thermal_conductance")
th_Ch, th_Cc, th_a, th_T0, th_r = th_C["hot"], th_C["cold"], 0.5 * sv_dt * th_G, 293.15, 303.15
th_h, th_c, th_s, th_cut, th_w, th_hs, th_cs = th_T0, th_T0, 0.0, 0, 0.0, [th_T0], [th_T0]
for _ in range(960):
  th_e = th_r - th_h; th_s += th_e; th_u = 200.0 * th_e + 40.0 * sv_T * th_s; th_p = max(th_u, 0.0); th_cut += th_u < 0.0
  for _ in range(4):
    th_b1 = (th_Ch - th_a) * th_h + th_a * th_c + sv_dt * th_p; th_b2 = th_a * th_h + (th_Cc - th_a) * th_c
    th_det = (th_Ch + th_a) * (th_Cc + th_a) - th_a * th_a
    th_h, th_c = (th_b1 * (th_Cc + th_a) + th_a * th_b2) / th_det, ((th_Ch + th_a) * th_b2 + th_a * th_b1) / th_det
    th_w += th_p * sv_dt; th_hs.append(th_h); th_cs.append(th_c)
Th8, Tc8 = pth["hot_temp"], pth["cold_temp"]
th_eh = max(abs(a - b) for a, b in zip(Th8, th_hs)); th_ec = max(abs(a - b) for a, b in zip(Tc8, th_cs))
# Every heat the heater gave is in the two blocks; a loop whose heater could cool would differ from this one by 0.066 K
th_en = abs(th_Ch * (Th8[-1] - th_T0) + th_Cc * (Tc8[-1] - th_T0) - th_w)
assert len(Th8) == len(th_hs) == 3841 and th_cut > 0 and th_eh <= 1e-9 and th_ec <= 1e-9, (th_eh, th_ec, th_cut, len(Th8))
assert th_en <= 1e-6 and abs(Th8[-1] - th_r) <= 0.02 and wres(e_th) <= 1e-9, (th_en, Th8[-1], wres(e_th))
assert 289.35 <= min(Tc8) and max(Th8) <= 305.85, (min(Tc8), max(Th8))
bv_th = check_budget(e_th, "hot_atkins_window", roundoff_measured=True)

# 13. Drum strike (2 Mylar heads + N2 cavity + hickory stick + baffled-pressure mics mb/mr at (0.08, 0.05, 0.35) m)
import struct
e_dr = ld("drum.explain.json"); pdr_map = {p["name"]: p for p in e_dr["probe_series"]["probes"]}
dmb, dmr = pdr_map["mb"]["values"], pdr_map["mr"]["values"]
assert len(dmb) == len(dmr) == 240 and all(pdr_map[k]["kind"] == "microphone" and pdr_map[k]["unit"] == "Pa" for k in ("mb", "mr"))
dr_pr = {m["member_name"]: {q["parameter"]: q["value"] for q in m["parameter_sources"]}
         for m in e_dr["lowering_receipt"]["body"]["acoustic_members"]}
dr_c, dr_rho = dr_pr["probe:mb"]["exterior_air_sound_speed"], dr_pr["probe:mb"]["exterior_air_density"]
assert dr_pr["probe:mr"]["exterior_air_sound_speed"] == dr_c and dr_pr["probe:mr"]["exterior_air_density"] == dr_rho
assert abs(dr_c / math.sqrt(1.4 * 287.058 * 293.15) - 1.0) <= 2e-3 and abs(dr_rho / (90000.0 / (287.058 * 293.15)) - 1.0) <= 2e-3
dr_sil = int((0.35 / dr_c) * 48000.0)
assert all(v == 0.0 for v in dmb[:dr_sil]) and all(v == 0.0 for v in dmr[:dr_sil])
dr_pkb, dr_pkr = max(abs(v) for v in dmb), max(abs(v) for v in dmr)
dr_ib = next(i for i, v in enumerate(dmb) if abs(v) > 1e-3 * dr_pkb)
dr_ir = next(i for i, v in enumerate(dmr) if abs(v) > 1e-3 * dr_pkr)
dr_tof = (0.0002 / 2.0 + 0.35 / dr_c) * 48000.0 - 1.0
assert abs(dr_ib - dr_tof) <= 2.0 and dr_ir > dr_ib and dmb[dr_ib] < 0.0 and dmr[dr_ir] > 0.0, (dr_ib, dr_ir, dr_tof, dmb[dr_ib], dmr[dr_ir])
dr_f32 = lambda x: struct.unpack("<I", struct.pack("<f", x))[0]
assert abs(dmb[238] - (-18.529363842422068)) <= 1e-10 and abs(dmr[238] - (-12.80474246230435)) <= 1e-10, (dmb[238], dmr[238])
assert dr_f32(dmb[115]) == 0x41de6933 and wres(e_dr) <= 1e-10, (hex(dr_f32(dmb[115])), wres(e_dr))
bv_dr = check_budget(e_dr, "batter_mic_peak", roundoff_measured=False)

# 14. Two pure-Al FE slabs on non-matching cross grids (4x2x2 vs 6x3x3) through Atkins 1964 contact (Bi=14.23, Slice E)
e_nm = ld("nonmatching.explain.json"); pnm = probes(e_nm); rb_nm = e_nm["lowering_receipt"]["body"]
nm_cm = {c["part_name"]: {q["parameter"]: q["value"] for q in c["parameter_sources"]} for c in rb_nm["components"]}
nm_im = {q["parameter"]: q["value"] for q in rb_nm["interfaces"][0]["parameter_sources"]}
assert nm_cm["slab_hot"]["cells_x"] == 4.0 and nm_cm["slab_hot"]["cells_y"] == 2.0 and nm_cm["slab_hot"]["cells_z"] == 2.0
assert nm_cm["slab_cold"]["cells_x"] == 6.0 and nm_cm["slab_cold"]["cells_y"] == 3.0 and nm_cm["slab_cold"]["cells_z"] == 3.0
assert nm_im["trace_a_vertices"] == 9.0 and nm_im["trace_b_vertices"] == 16.0 and nm_im["overlap_quadrature_points"] == 144.0
nm_L, nm_A = 0.048, 0.024 * 0.024
nm_rc, nm_k = nm_cm["slab_hot"]["volumetric_heat_capacity.held"], nm_cm["slab_hot"]["thermal_conductivity.held"]
nm_rpp, nm_G = nm_im["area-specific-thermal-contact-resistance.reference"], nm_im["contact_conductance.reference"]
assert abs(nm_G - nm_A / nm_rpp) <= 1e-9 * (nm_A / nm_rpp), (nm_G, nm_A / nm_rpp)
nm_C, nm_t = nm_rc * nm_L * nm_A, 2.7
nm_Fo, nm_Bi = nm_k * nm_t / (nm_rc * nm_L * nm_L), 2.0 * nm_L / (nm_k * nm_rpp)
nm_held = 0.0
for n in range(64):
  lo, hi = n * math.pi, n * math.pi + 0.5 * math.pi
  for _ in range(80):
    mid = 0.5 * (lo + hi)
    if mid * math.tan(mid) < nm_Bi: lo = mid
    else: hi = mid
  b = 0.5 * (lo + hi)
  term = 4.0 * math.sin(b) / (2.0 * b + math.sin(2.0 * b)) * math.sin(b) / b * math.exp(-b * b * nm_Fo)
  nm_held += term
  if abs(term) < 1e-17: break
nm_Qex = nm_C * 0.5 * (305.0 - 290.0); nm_Qexact = nm_Qex * (1.0 - nm_held)
nm_Qlump = nm_Qex * (1.0 - math.exp(-2.0 * nm_G * nm_t / nm_C))
nm_th, nm_tc = pnm["hot_mean_temp"], pnm["cold_mean_temp"]
assert len(nm_th) == len(nm_tc) == 55 and 289.35 <= min(nm_tc) and max(nm_th) <= 305.85
nm_Qh, nm_Qc = nm_C * (305.0 - nm_th[-1]), nm_C * (nm_tc[-1] - 290.0)
nm_fe_rel, nm_lump_rel = abs(nm_Qh - nm_Qexact) / nm_Qex, abs(nm_Qlump - nm_Qexact) / nm_Qex
nm_enth, nm_ent = abs(nm_Qh - nm_Qc), e_nm["window_ledger"]["totals"]["entropy_generated_j_per_k"]
assert nm_fe_rel <= 1.2e-2 and nm_lump_rel >= 0.40, (nm_fe_rel, nm_lump_rel)
assert nm_enth <= 1e-9 and wres(e_nm) <= 1e-12 and nm_ent > 0.01, (nm_enth, wres(e_nm), nm_ent)
assert all(nd["entropy_generated_j_per_k"] > 0.0 for nd in e_nm["window_ledger"]["nodes"])
bv_nm = check_budget(e_nm, "hot_temp_window", roundoff_measured=False)

# 15. Balance on a hairspring (Heptonstall music wire: E = 2.12e11 Pa, rho = 7800 kg/m^3; 10 x 10 x 1 mm balance,
# 12-turn spiral from 0.5 to 2.5 mm, blade 50 um x 0.3 mm). k = E*h*t^3/(12*L), L = 2*pi*r_mean*turns, and
# I = rho*V*(lx^2 + ly^2)/12. Released at zero twist turning w0, the implicit midpoint turns (omega*theta, w)
# through phi = 2*atan(omega*dt/2), so theta_n = (w0/omega)*sin(n*phi) exactly.
hs_E, hs_rho, hs_w0, hs_dt = 2.12e11, 7800.0, 80.0, 1.0e-3
hs_k = hs_E * 3.0e-4 * 5.0e-5**3 / (12.0 * 2.0 * math.pi * 1.5e-3 * 12.0)
hs_I = hs_rho * (0.01 * 0.01 * 0.001) * (0.01**2 + 0.01**2) / 12.0
hs_om = math.sqrt(hs_k / hs_I); hs_phi = 2.0 * math.atan(0.5 * hs_om * hs_dt); hs_A = hs_w0 / hs_om
e_hs = ld("hairspring.explain.json"); phs = probes(e_hs)["turn"]
hs_src = {s["parameter"]: s for c in e_hs["lowering_receipt"]["body"]["components"] for s in c["parameter_sources"]}
assert hs_src["young_modulus"]["value"] == hs_E and hs_src["young_modulus"]["source"]["kind"] == "matdb_claim", hs_src.get("young_modulus")
hs_dev = [abs(a - hs_A * math.sin(n * hs_phi)) for n, a in enumerate(phs)]
hs_err = max(hs_dev); hs_ret = next(n for n, a in enumerate(phs) if a < 0.0)
# Round-off of a few eps of the swing a step, summed over the steps
assert len(phs) == 1001 and all(d <= 64 * 2.0**-52 * (n + 1) * hs_A for n, d in enumerate(hs_dev)), (len(phs), hs_err)
assert hs_ret == math.ceil(math.pi / hs_phi) == 149, (hs_ret, math.pi / hs_phi)
assert wres(e_hs) <= 1e-12, wres(e_hs)
bv_hs = check_budget(e_hs, "swing_cap", roundoff_measured=True)

# 16. Double-acting adiabatic N2 gas piston (pure-data file, zero Rust changes; opposing piston-face :sign +1/-1)
# Static chamber pressures cancel identically (+p0*A - p0*A = 0), modal frequency is exactly sqrt(2)*f_single,
# and a +500 N drive compresses gas_right while expanding gas_left in antiphase with exact nonlinear NASA-9 RK4 agreement.
dp_fad = math.sqrt(2.0) * gp_fad
e_dpm, e_dpt, e_dpe = ld("dp_modal.explain.json"), ld("dp_transient.explain.json"), ld("dp_eq.explain.json")
pdpm, pdpt, pdpe = probes(e_dpm), probes(e_dpt), probes(e_dpe)
dp_ad_idx = next(i for i, f in enumerate(pdpm["modal.frequency_hz"]) if f > 1.0)
dp_fad_rel = abs(pdpm["modal.frequency_hz"][dp_ad_idx] - dp_fad) / dp_fad
dp_z_ad = abs(pdpm["modal.damping_ratio"][dp_ad_idx])
assert dp_fad_rel <= 1e-6 and dp_z_ad <= 1e-6, (dp_fad_rel, dp_z_ad, pdpm)
bv_dpm = check_budget(e_dpm, "double_ruchardt_freq", roundoff_measured=True)
bv_dpt = check_budget(e_dpt, "gas_right_temp_max", roundoff_measured=False)
dp_eq_v = max(abs(v) for v in pdpe["piston_vel"])
dp_eq_tl = max(abs(t - gp_t0) for t in pdpe["gas_left_temp"])
dp_eq_tr = max(abs(t - gp_t0) for t in pdpe["gas_right_temp"])
assert dp_eq_v <= 1e-11 and dp_eq_tl <= 1e-11 and dp_eq_tr <= 1e-11 and wres(e_dpe) <= 1e-12, (dp_eq_v, dp_eq_tl, dp_eq_tr, wres(e_dpe))
dp_st = [0.0, 0.0, gp_V0, gp_t0, gp_V0, gp_t0]
def dp_rhs(y):
  pl = gp_mg * gp_R * y[3] / y[2]; pr = gp_mg * gp_R * y[5] / y[4]
  cvl = (gp_cp_R(y[3]) - 1.0) * gp_R; cvr = (gp_cp_R(y[5]) - 1.0) * gp_R
  return [y[1], (gp_A * (pl - pr) + 500.0) / gp_mp, gp_A * y[1], -(pl * gp_A * y[1]) / (gp_mg * cvl),
          -gp_A * y[1], (pr * gp_A * y[1]) / (gp_mg * cvr)]
dp_rk = [dp_st[:]]
for _ in range(40):
  for _ in range(50):
    h4 = 1e-5; k1 = dp_rhs(dp_st)
    k2 = dp_rhs([a + 0.5*h4*b for a, b in zip(dp_st, k1)])
    k3 = dp_rhs([a + 0.5*h4*b for a, b in zip(dp_st, k2)])
    k4 = dp_rhs([a + h4*b for a, b in zip(dp_st, k3)])
    dp_st = [a + h4*(b1 + 2*b2 + 2*b3 + b4)/6.0 for a, b1, b2, b3, b4 in zip(dp_st, k1, k2, k3, k4)]
  dp_rk.append(dp_st[:])
dp_ex = max(abs(a - b[0]) for a, b in zip(pdpt["piston_pos"], dp_rk))
dp_ev = max(abs(a - b[1]) for a, b in zip(pdpt["piston_vel"], dp_rk))
dp_etl = max(abs(a - b[3]) for a, b in zip(pdpt["gas_left_temp"], dp_rk))
dp_etr = max(abs(a - b[5]) for a, b in zip(pdpt["gas_right_temp"], dp_rk))
dp_tl_min, dp_tr_max = min(pdpt["gas_left_temp"]), max(pdpt["gas_right_temp"])
assert len(pdpt["gas_right_temp"]) == 41 and dp_tl_min < 296.0 and dp_tr_max > 304.0 and (dp_tr_max - gp_t0) > (gp_t0 - dp_tl_min), (dp_tl_min, dp_tr_max)
assert dp_ex <= 5e-6 and dp_ev <= 2.5e-4 and dp_etl <= 2e-3 and dp_etr <= 2e-3 and wres(e_dpt) <= 1e-9, (dp_ex, dp_ev, dp_etl, dp_etr, wres(e_dpt))

# 17. Elevator catch (A36 card: rho = 7805.73312827728 kg/m^3, 0.1 x 0.05 x 0.05 m platform; Katsivardi
# mu_k = 0.195 at N = 5 N). Held until the latch frees the rope at step 32; from the rope's slack it slides
# at a = g - mu_k N / M, the implicit midpoint's second difference a dt^2 every step; the second plate's top
# meets the tip at the strut FIRST + PITCH - ARM (1 - cos 0.3) below the start, past which it presses at
# most DEPTH / 4 (the plate's penetration, about 34 um).
el_M, el_dt = 7805.73312827728 * (0.1 * 0.05 * 0.05), 2.0**-20
el_a = 9.80665 - 0.195 * 5.0 / el_M
el_s = 2.0e-4 + 2.5e-3 - 0.02 * (1.0 - math.cos(0.3))
e_el = ld("elevator.explain.json"); pel = probes(e_el)["fall"]
el_held = max(abs(x) for x in pel[:32])
el_ff = max(abs((pel[n + 1] - 2.0 * pel[n] + pel[n - 1]) / (el_a * el_dt**2) - 1.0) for n in range(1000, 20000))
el_pen = max(pel) - el_s
assert len(pel) == 23553 and el_held <= 1e-15 and el_ff <= 1e-6, (len(pel), el_held, el_ff)
assert 0.0 < el_pen <= 3.0e-4 / 4.0, el_pen
bv_el = check_budget(e_el, "caught")

# 18. Pocket-watch escapement (.13.2): music-wire balance/hairspring + Shell S2 pivot oil shear film
# + Bougoffa 2024 Swiss-lever anchor escapement (zero hard-coded damping or friction).
pw_I = 7800.0 * (0.01 * 0.01 * 0.001) * (0.01**2 + 0.01**2) / 12.0
pw_k = 212.0e9 * 0.0003 * (0.00005**3) / (12.0 * 2.0 * math.pi * 0.0015 * 12.0)
pw_w0 = math.sqrt(pw_k / pw_I)
pw_f0 = pw_w0 / (2.0 * math.pi)
pw_J = (6.0e-6**2) / (2.0 * math.pi)
pw_c = (843.5 * (2.5e-5 + (4.7e-6 - 2.5e-5) / 6.0)) * pw_J / 5.0e-6
pw_mu = 0.24
pw_tan = math.tan(0.45)
pw_eta = (1.0 - pw_mu * pw_tan) / (1.0 + pw_mu / pw_tan)
pw_wnet = 0.5 * 2.5e-5 * (pw_eta * 0.30 - (pw_mu + math.tan(0.15)) * 0.10)
pw_astar = math.sqrt(2.0 * pw_wnet / (math.pi * pw_c * pw_w0))
e_pw = ld("pocket_watch.explain.json"); ppw = probes(e_pw)["turn"]
assert len(ppw) == 10001, len(ppw)
pw_peaks = [abs(ppw[i]) for i in range(1, len(ppw) - 1)
            if (ppw[i] > ppw[i - 1] and ppw[i] >= ppw[i + 1]) or (ppw[i] < ppw[i - 1] and ppw[i] <= ppw[i + 1])]
assert len(pw_peaks) >= 12, len(pw_peaks)
pw_early = sum(pw_peaks[:4]) / 4.0
pw_amp = sum(pw_peaks[-8:]) / 8.0
pw_amp_rel = abs(pw_amp - pw_astar) / pw_astar
pw_zcs = [i + 1 for i in range(len(ppw) - 1) if ppw[i] <= 0.0 and ppw[i + 1] > 0.0]
pw_freq = 8.0 / ((pw_zcs[-1] - pw_zcs[-9]) * 0.001)
assert pw_amp > pw_early + 0.4 and pw_amp_rel <= 0.015, (pw_early, pw_amp, pw_astar, pw_amp_rel)
assert pw_freq < pw_f0 and (pw_f0 - pw_freq) / pw_f0 < 0.01 and wres(e_pw) <= 1e-12, (pw_freq, pw_f0, wres(e_pw))
bv_pw = check_budget(e_pw, "amplitude_cap", roundoff_measured=True)

# 19. Pires & Fonseca (2024) Model 2 laminar flat-strip aluminum fin CHT (.11.10 item 6 / .11.19):
# Periodic half-channel + aluminum fin lowered onto VoxelChtDomain (Re=1200, T_in=291.15 K, T_base=313.15 K).
e_pf = ld("pires_fonseca.explain.json"); ppf = probes(e_pf)["fin_peak_temp"]
pf_ps = {s["parameter"]: s for c in e_pf["lowering_receipt"]["body"]["components"] for s in c["parameter_sources"]}
pf_dh = 2.0 * (2.0 * 0.00093) * 0.0113 / (2.0 * 0.00093 + 0.0113)
pf_re = 5.695713163720512 * pf_dh / 1.516e-5
assert pf_ps["voxel_count"]["value"] == 576.0, pf_ps.get("voxel_count")
assert abs(pf_ps["hydraulic_diameter"]["value"] - pf_dh) <= 1e-9, (pf_ps["hydraulic_diameter"]["value"], pf_dh)
assert abs(pf_ps["reynolds_number"]["value"] - pf_re) <= 1e-6, (pf_ps["reynolds_number"]["value"], pf_re)
assert pf_ps["solid.density"]["source"]["kind"] == "matdb_claim"
assert len(ppf) == 11 and ppf[0] == 291.15 and all(ppf[i + 1] >= ppf[i] for i in range(10)), ppf
assert 312.5 <= ppf[-1] < 313.15 and (ppf[-1] - ppf[-2]) <= 1e-4, (ppf[-2], ppf[-1])
pf_tot = e_pf["window_ledger"]["totals"]
assert pf_tot["stored_change_j"] > 20.0 and abs(pf_tot["boundary_energy_in_j"] - pf_tot["stored_change_j"]) <= 1e-8, pf_tot
assert pf_tot["dissipated_j"] == 0.0 and wres(e_pf) <= 1e-12, pf_tot
bv_pf = check_budget(e_pf, "fin_temp_cap", roundoff_measured=False)

# 20. UO2 fuel pin under +0.2 beta step (0.1 s) and -10 beta scram (30 s) (.11.21.6):
e_fp = ld("fuel_pin.explain.json"); pfp = probes(e_fp)["pin_temp"]
fp_ps = {s["parameter"]: s for c in e_fp["lowering_receipt"]["body"]["components"] for s in c["parameter_sources"]}
fp_is = {s["parameter"]: s for i in e_fp["lowering_receipt"]["body"]["interfaces"] for s in i["parameter_sources"]}
assert fp_ps["fuel.density"]["source"]["kind"] == "matdb_claim"
assert fp_ps["nuclear.feedback.coefficient"]["source"]["kind"] == "matdb_claim"
assert fp_ps["nuclear.delayed_energy_authority"]["value"] == 1.0
assert fp_ps["nuclear.initial_precursors_assumption"]["value"] == 1.0
assert fp_ps["nuclear.initial_delayed_reservoirs_assumption"]["value"] == 1.0
assert fp_ps["nuclear.initial_u235_nuclei"]["value"] > 5.0e21
fp_alpha = fp_ps["nuclear.feedback.coefficient"]["value"]
fp_tref = fp_ps["nuclear.feedback.reference_temperature_k"]["value"]
fp_t_ss = fp_tref - (-fp_alpha * (600.0 - fp_tref) + 0.0013) / fp_alpha
fp_g = fp_is["thermal_conductance"]["value"]
fp_peak = max(pfp)
assert pfp[0] == 600.0 and 620.0 < fp_peak < fp_t_ss and pfp[-1] < 576.0, (pfp[0], fp_peak, fp_t_ss, pfp[-1])
# At 100 s post-scram, residual ANS-5.1 decay heat (~10 W) keeps pin strictly above 573.15 K coolant.
assert pfp[-1] > 573.15 + 0.7, (pfp[-1], fp_g)
fp_rel_res = wres(e_fp) / max(1.0, fp_ps["nuclear.initial_delayed_energy_total_j"]["value"])
assert fp_rel_res < 1e-12, (wres(e_fp), fp_rel_res)
bv_fp = check_budget(e_fp, "pin_temp_domain")

# 21. Two-blade basswood NACA 0012 rotor on a Shell S2 journal bearing (.11.20.8):
e_rb = ld("rotor_bearing.explain.json"); prb = probes(e_rb)
rb_w, rb_t, rb_q, rb_vi, rb_th = (
    prb["rotor_spin"], prb["rotor_thrust"], prb["rotor_aero_torque"],
    prb["rotor_inflow"], prb["housing_temp"],
)
rb_ps = {s["parameter"]: s for c in e_rb["lowering_receipt"]["body"]["components"] if c["part_name"] == "rotor" for s in c["parameter_sources"]}
assert rb_ps["density"]["source"]["kind"] == "matdb_claim" and abs(rb_ps["density"]["value"] - 414.4) < 1e-9
assert "DynamicInflow" in rb_ps["rotor.inflow_mode"]["source"]["field"]
assert rb_ps["air.density"]["value"] > 1.0 and rb_ps["air.dynamic_viscosity"]["value"] > 1.0e-5
assert len(rb_w) == 601 and rb_w[0] == 45.0 and rb_th[0] == 313.15
assert all(rb_th[i + 1] > rb_th[i] for i in range(600)) and rb_th[-1] > 316.0, (rb_th[0], rb_th[-1])
# Shell S2 linear [313.15, 373.15] K viscosity * Petroff * Sommerfeld M(0.5).
rb_tf = rb_th[-1]
rb_u = (rb_tf - 313.15) / 60.0
rb_mu = (850.0 + (811.0 - 850.0) * rb_u) * (25.0e-6 + (4.7e-6 - 25.0e-6) * rb_u)
rb_meps = 2.0 * (1.0 + 2.0 * 0.25) / ((2.0 + 0.25) * math.sqrt(0.75))
rb_cp = 2.0 * math.pi * rb_mu * (0.025 ** 3) * 0.06 / 0.0001 * rb_meps
rb_k = rb_q[-1] / (rb_w[-1] ** 2)
rb_wss_p = (-rb_cp + math.sqrt(rb_cp * rb_cp + 4.0 * rb_k * 1.0)) / (2.0 * rb_k)
rb_err_p = abs(rb_w[-1] - rb_wss_p) / rb_wss_p
assert rb_err_p < 0.01, (rb_w[-1], rb_wss_p, rb_err_p)
# Uniform-disk momentum balance check at final step: T ~= 2 * rho * pi * R^2 * v_i^2.
rb_tmom = 2.0 * rb_ps["air.density"]["value"] * math.pi * (0.4 ** 2) * (rb_vi[-1] ** 2)
rb_terr = abs(rb_t[-1] - rb_tmom) / rb_tmom
assert rb_t[-1] > 10.0 and rb_terr < 0.01, (rb_t[-1], rb_tmom, rb_terr)
rb_work_est = 0.005 * sum(0.5 * (rb_w[i] + rb_w[i + 1]) for i in range(600))
rb_rel_res = wres(e_rb) / max(1.0, rb_work_est)
assert rb_rel_res <= 1.0e-9, (wres(e_rb), rb_rel_res)
bv_rb = check_budget(e_rb, "oil_temp_domain")

# 22. Free-flight ballasted balsa NACA 0012 glider phugoid (.11.20.7):
e_gl = ld("glider.explain.json"); pgl = probes(e_gl)
gl_vx, gl_vz = pgl["vx"], pgl["vz"]
gl_ps = {s["parameter"]: s for c in e_gl["lowering_receipt"]["body"]["components"] if c["part_name"] == "fuselage" for s in c["parameter_sources"]}
assert gl_ps["density"]["source"]["kind"] == "matdb_claim"
assert abs(gl_ps["density"]["value"] - 191.61676646706587) < 1e-9
assert "try_new_moist_air" in gl_ps["air.density"]["source"]["field"]
assert gl_ps["composite_mass"]["value"] > 1.0
assert len(gl_vx) == 801 and len(gl_vz) == 801 and abs(gl_vx[0] - 21.5) < 1e-12
gl_t = [i * 0.04 for i in range(len(gl_vx))]
gl_v = [math.hypot(x, z) for x, z in zip(gl_vx, gl_vz)]
def gl_extrema(is_max):
  out = []
  for i in range(1, len(gl_v) - 1):
    if gl_t[i] < 1.5:
      continue
    if (gl_v[i] > gl_v[i - 1] and gl_v[i] >= gl_v[i + 1]) if is_max else (gl_v[i] < gl_v[i - 1] and gl_v[i] <= gl_v[i + 1]):
      ym, y0, yp = gl_v[i - 1], gl_v[i], gl_v[i + 1]
      den = ym - 2.0 * y0 + yp
      d = 0.5 * (ym - yp) / den if abs(den) > 1e-18 else 0.0
      out.append((gl_t[i] + d * 0.04, y0 - 0.25 * (ym - yp) * d))
  return out
gl_max, gl_min = gl_extrema(True), gl_extrema(False)
assert len(gl_max) >= 3 and len(gl_min) >= 3, (gl_max, gl_min)
gl_periods = [gl_max[i + 1][0] - gl_max[i][0] for i in range(len(gl_max) - 1)] + [gl_min[i + 1][0] - gl_min[i][0] for i in range(len(gl_min) - 1)]
gl_t_meas = sum(gl_periods) / len(gl_periods)
gl_vc = [v for ti, v in zip(gl_t, gl_v) if gl_max[0][0] <= ti <= gl_max[-1][0]]
gl_v_trim = sum(gl_vc) / len(gl_vc)
gl_t_lanch = math.pi * math.sqrt(2.0) * gl_v_trim / 9.80665
gl_t_rel = abs(gl_t_meas - gl_t_lanch) / gl_t_lanch
assert gl_t_rel <= 0.05, (gl_t_meas, gl_t_lanch, gl_t_rel)
gl_swings = [(0.5 * (gl_max[k][0] + gl_min[k][0]), abs(gl_max[k][1] - gl_min[k][1])) for k in range(min(len(gl_max), len(gl_min)))]
assert gl_swings[-1][1] < gl_swings[0][1], gl_swings
gl_tot = e_gl["window_ledger"]["totals"]
gl_drop = -gl_tot["stored_change_j"]
gl_diss_rel = abs(gl_drop - gl_tot["dissipated_j"]) / gl_drop
gl_rel_res = wres(e_gl) / gl_drop
assert gl_drop > 200.0 and gl_diss_rel <= 1e-9 and gl_rel_res <= 1e-9, (gl_tot, gl_diss_rel, gl_rel_res)
bv_gl = check_budget(e_gl, "subsonic_forward_speed")

# 23. 20T/40T A36 steel involute spur gear pair with ISO 6336:1996 Method C stiffness (.11.16 GM3):
e_gr = ld("gear_pair.explain.json"); pgr = probes(e_gr)
gr_a1, gr_a2, gr_w1, gr_w2 = pgr["pinion_angle"], pgr["wheel_angle"], pgr["pinion_spin"], pgr["wheel_spin"]
gr_ps = {c["part_name"]: {s["parameter"]: s["value"] for s in c["parameter_sources"]} for c in e_gr["lowering_receipt"]["body"]["components"]}
gr_i1, gr_i2 = gr_ps["pinion"]["moment_of_inertia"], gr_ps["wheel"]["moment_of_inertia"]
gr_gm = e_gr["lowering_receipt"]["body"]["gear_meshes"][0]
gr_k = {s["parameter"]: s for s in gr_gm["parameter_sources"]}["mesh_stiffness"]
assert gr_gm["ratio"] == -0.5 and gr_k["source"]["kind"] == "matdb_claim"
gr_kt, gr_dt, gr_invr = gr_k["value"], 2.0e-6, 2.0
assert len(gr_a1) == 501 and gr_w1[0] == 20.0 and gr_w2[0] == 0.0
gr_q1 = gr_q2 = gr_v2 = 0.0; gr_v1 = 20.0
gr_wn2 = gr_kt * (1.0 / gr_i1 + 4.0 / gr_i2); gr_cm = 1.0 + 0.25 * gr_dt * gr_dt * gr_wn2
gr_ea = gr_ew = gr_emom = gr_eh = 0.0
gr_inv0 = gr_invr * gr_i1 * 20.0; gr_h0 = 0.5 * gr_i1 * 400.0
for s in range(len(gr_a1)):
  gr_ea = max(gr_ea, abs(gr_a1[s] - gr_q1), abs(gr_a2[s] - gr_q2))
  gr_ew = max(gr_ew, abs(gr_w1[s] - gr_v1), abs(gr_w2[s] - gr_v2))
  gr_emom = max(gr_emom, abs((gr_invr * gr_i1 * gr_w1[s] - gr_i2 * gr_w2[s]) - gr_inv0))
  gr_d = gr_a1[s] + gr_invr * gr_a2[s]
  gr_eh = max(gr_eh, abs(0.5 * gr_i1 * gr_w1[s] ** 2 + 0.5 * gr_i2 * gr_w2[s] ** 2 + 0.5 * gr_kt * gr_d ** 2 - gr_h0))
  gr_umid = ((gr_q1 + gr_invr * gr_q2) + 0.5 * gr_dt * (gr_v1 + gr_invr * gr_v2)) / gr_cm
  gr_tau = gr_kt * gr_umid
  gr_v1n = gr_v1 - gr_dt * gr_tau / gr_i1
  gr_v2n = gr_v2 - gr_dt * gr_invr * gr_tau / gr_i2
  gr_q1 += 0.5 * gr_dt * (gr_v1 + gr_v1n); gr_q2 += 0.5 * gr_dt * (gr_v2 + gr_v2n)
  gr_v1, gr_v2 = gr_v1n, gr_v2n
gr_ratio_turn = gr_a2[-1] / gr_a1[-1]
assert abs(gr_ratio_turn - (-0.5)) < 0.05 and abs(gr_ratio_turn - (-2.0)) > 1.0, gr_ratio_turn
assert gr_ea < 1e-14 and gr_ew < 1e-11 and gr_emom < 1e-15 and gr_eh < 1e-14 and wres(e_gr) < 1e-15, (gr_ea, gr_ew, gr_emom, gr_eh, wres(e_gr))
bv_gr = check_budget(e_gr, "pinion_turn_bound", roundoff_measured=False)

# Independent first-law, EOS, structural-lowering, and 8-term budget checks for the remaining 12 gallery assemblies (35/35).
def check_req_budgets(e, expected_ids, roundoff_measured=True, disc_measured=True):
  qb = e["qoi_budget"]
  assert qb and [r["id"] for r in qb["requirements"]] == list(expected_ids), qb
  assert any(x["label"] == "step_halving" and x["wall_s"] >= 0.0 for x in qb["extra_runs"]), qb["extra_runs"]
  out = []
  for r in qb["requirements"]:
    assert r["outcome"] == "indeterminate" and [t["kind"] for t in r["terms"]] == CANON_TERMS, r
    byk = {t["kind"]: t for t in r["terms"]}
    for kind, expect_m in (("roundoff", roundoff_measured), ("solver-algebraic", True), ("discretization", disc_measured)):
      if expect_m:
        assert byk[kind]["state"] == "measured" and byk[kind]["value"] >= 0.0, r
      else:
        assert byk[kind]["state"] == "no-data" and kind in r["unmeasured_terms"], r
    assert all(k in r["unmeasured_terms"] and byk[k]["state"] == "no-data" for k in ("geometry", "parameters", "boundary-conditions", "model-form", "measurement")), r
    out.append({"id": r["id"], "outcome": r["outcome"], "solver_state": byk["solver-algebraic"]["state"], "unmeasured_terms": r["unmeasured_terms"]})
  return out[0] if len(out) == 1 else out

part_params = lambda e, name: {s["parameter"]: s["value"] for c in e["lowering_receipt"]["body"]["components"] if c["part_name"] == name for s in c["parameter_sources"]}

e_eb = ld("eddy_brake.explain.json"); peb = probes(e_eb); ceb = part_params(e_eb, "plate"); wleb = e_eb["window_ledger"]["totals"]
eb_m = ceb["density"] * 0.16 * 0.10 * 0.004; eb_c = eb_m * ceb["specific_heat_capacity"]
eb_dke = 0.5 * eb_m * (peb["plate_vel"][0] ** 2 - peb["plate_vel"][-1] ** 2)
eb_dth = eb_c * (peb["plate_temp"][-1] - peb["plate_temp"][0])
assert peb["plate_vel"][0] == 30.0 and peb["plate_vel"][-1] < 5.0
assert all(b < a for a, b in zip(peb["plate_vel"], peb["plate_vel"][1:]))
assert all(b > a for a, b in zip(peb["plate_temp"], peb["plate_temp"][1:]))
assert abs(eb_dke - eb_dth) < 1e-10 and abs(eb_dke - wleb["dissipated_j"]) < 1e-11 and wres(e_eb) < 1e-12
bv_eb = check_req_budgets(e_eb, ["braked_speed", "plate_temp_ceiling"])

e_jw = ld("joule_wire.explain.json"); pjw = probes(e_jw); cjw = part_params(e_jw, "wire"); wljw = e_jw["window_ledger"]["totals"]
jw_c = cjw["density"] * (1.0 * 0.0005 * 0.0004) * cjw["specific_heat_capacity"]
jw_r0 = cjw["electrical-resistivity"] * 1.0 / (0.0005 * 0.0004)
jw_dth = jw_c * (pjw["wire_temp"][-1] - pjw["wire_temp"][0])
jw_rate0 = (pjw["wire_temp"][1] - pjw["wire_temp"][0]) / 0.25
jw_rate_end = (pjw["wire_temp"][-1] - pjw["wire_temp"][-2]) / 0.25
jw_rate_ref = (1.0 / jw_r0) / jw_c
assert all(b > a for a, b in zip(pjw["wire_temp"], pjw["wire_temp"][1:])) and jw_rate_end < jw_rate0
assert abs(jw_rate0 - jw_rate_ref) / jw_rate_ref < 0.01 and abs(jw_dth - wljw["dissipated_j"]) < 1e-12 and wres(e_jw) < 1e-13
bv_jw = check_req_budgets(e_jw, ["wire_within_linear_segment"])

e_sj = ld("sommerfeld.explain.json"); psj = probes(e_sj); wlsj = e_sj["window_ledger"]["totals"]
sj_cs, sj_ch = part_params(e_sj, "shaft"), part_params(e_sj, "housing")
sj_iz = 0.5 * sj_cs["density"] * math.pi * (0.025 ** 4) * 0.05
sj_c = sj_ch["density"] * (0.01 * 0.01 * 0.005) * sj_ch["specific_heat_capacity"]
sj_dke = 0.5 * sj_iz * (psj["shaft_spin"][0] ** 2 - psj["shaft_spin"][-1] ** 2)
sj_dth = sj_c * (psj["housing_temp"][-1] - psj["housing_temp"][0])
assert all(b < a for a, b in zip(psj["shaft_spin"], psj["shaft_spin"][1:]))
assert all(b > a for a, b in zip(psj["housing_temp"], psj["housing_temp"][1:]))
assert abs(sj_dke - sj_dth) < 1e-11 and abs(sj_dke - wlsj["dissipated_j"]) < 1e-13 and wres(e_sj) < 1e-13
bv_sj = check_req_budgets(e_sj, ["oil_temp_ceiling"])

e_s3 = ld("steel316.explain.json"); ps3 = probes(e_s3); cs3 = part_params(e_s3, "bar"); wls3 = e_s3["window_ledger"]["totals"]
s3_c = cs3["volumetric_heat_capacity.held"] * (0.04 * 0.02 * 0.02)
s3_dts = [b - a for a, b in zip(ps3["mean_temperature"], ps3["mean_temperature"][1:])]
s3_dth = s3_c * (ps3["mean_temperature"][-1] - ps3["mean_temperature"][0])
assert max(s3_dts) - min(s3_dts) < 1e-11 and abs(s3_dth - 20.0) < 1e-10 and abs(wls3["dissipated_j"] - 20.0) < 1e-10 and wres(e_s3) < 1e-12
bv_s3 = check_req_budgets(e_s3, ["bar_temp_cap"], roundoff_measured=False)

e_rg = ld("gas_reg.explain.json"); prg = probes(e_rg)
rg_p, rg_v, rg_t, rg_u = prg["gas_pressure"], prg["gas_volume"], prg["gas_temp"], prg["gas_energy"]
rg_pvt = [P * V / T for P, V, T in zip(rg_p, rg_v, rg_t)]
rg_eos_rel = (max(rg_pvt) - min(rg_pvt)) / rg_pvt[0]
rg_work = sum(-0.5 * (rg_p[i] + rg_p[i + 1]) * (rg_v[i + 1] - rg_v[i]) for i in range(len(rg_p) - 1))
rg_du = rg_u[-1] - rg_u[0]
assert rg_p[0] < rg_p[-1] <= 93000.0 and rg_v[-1] < rg_v[0] and rg_t[-1] > rg_t[0]
assert rg_eos_rel < 1e-14 and abs(rg_du - rg_work) < 1e-4 and wres(e_rg) < 1e-11
bv_rg = check_req_budgets(e_rg, ["regulator_pressure_cap"], roundoff_measured=False)

e_zn = ld("zener_beam.explain.json"); pzn = probes(e_zn); czn = part_params(e_zn, "beam"); wlzn = e_zn["window_ledger"]["totals"]
zn_c = czn["density"] * (0.098 * 0.010 * 0.001) * czn["specific_heat_capacity"]
zn_dth = zn_c * (pzn["beam_temp"][-1] - pzn["beam_temp"][0])
assert zn_dth > 0.0 and abs(zn_dth - wlzn["dissipated_j"]) < 1e-11
assert min(pzn["beam_tip_pos"]) < 0.0 < max(pzn["beam_tip_pos"]) and wres(e_zn) < 1e-15
bv_zn = check_req_budgets(e_zn, ["beam_temp_cap"])

e_lk = ld("luikov.explain.json"); plk = probes(e_lk); wllk = e_lk["window_ledger"]["totals"]
assert plk["outer_surface_temp"][0] == 300.0 and plk["outer_surface_temp"][-1] > 350.0
assert all(b > a for a, b in zip(plk["outer_surface_temp"], plk["outer_surface_temp"][1:]))
assert abs(wllk["dissipated_j"] - 8000.0) < 1e-6 and wres(e_lk) < 1e-9
bv_lk = check_req_budgets(e_lk, ["heated_face_rise"], roundoff_measured=False)

e_st = ld("stefan.explain.json"); pst = probes(e_st); wlst = e_st["window_ledger"]["totals"]
st_face_err = max(abs(x - 283.15) for x in pst["outer_surface_temp"])
assert st_face_err == 0.0 and abs(wlst["stored_change_j"]) > 1e4
assert abs(wlst["boundary_energy_in_j"] - wlst["stored_change_j"]) < 1e-7 and wres(e_st) < 1e-7
bv_st = check_req_budgets(e_st, ["outer_surface_cap"], roundoff_measured=False, disc_measured=False)

e_thf = ld("turek_fsi.explain.json"); pthf = probes(e_thf); wlthf = e_thf["window_ledger"]["totals"]
thf_peak = max(abs(x) for x in pthf["flag_tip_y"])
assert thf_peak > 1e-5 and wlthf["dissipated_j"] > 0.0 and wres(e_thf) < 1e-14
bv_thf = check_req_budgets(e_thf, ["flag_deflection_bound"], roundoff_measured=False, disc_measured=False)

e_dpd = ld("double_pend.explain.json"); pdpd = probes(e_dpd); wldpd = e_dpd["window_ledger"]["totals"]
assert wldpd["dissipated_j"] == 0.0 and abs(wldpd["stored_change_j"]) < 1e-10 and wres(e_dpd) < 1e-14
assert max(abs(x) for x in pdpd["link_1_omega_y"]) > 1.0 and max(abs(x) for x in pdpd["link_2_omega_y"]) > 1.0
bv_dpd = check_req_budgets(e_dpd, ["link_1_speed_bounded", "link_2_speed_bounded"])

e_a7 = ld("arm_7dof.explain.json"); pa7 = probes(e_a7); wla7 = e_a7["window_ledger"]["totals"]
a7_bal = abs(wla7["stored_change_j"] + wla7["dissipated_j"] + wla7["numerical_loss_j"])
assert wla7["dissipated_j"] > 0.0 and pa7["wrist_vz"][-1] < 0.0 and a7_bal < 1e-13 and wres(e_a7) < 1e-14
bv_a7 = check_req_budgets(e_a7, ["shoulder_speed_bounded", "elbow_speed_bounded"])

e_fpe = ld("fuel_pin_fe.explain.json"); pfpe = probes(e_fpe)["pin_mean_temp"]; wlfpe = e_fpe["window_ledger"]["totals"]
fpe_comp = e_fpe["lowering_receipt"]["body"]["components"][0]
fpe_pm = part_params(e_fpe, "pin")
assert fpe_comp["created_nodes"] == ["pin.conduction", "pin.reactor"]
assert (fpe_pm["fe.radial_rings"], fpe_pm["fe.angular_sectors"], fpe_pm["fe.vertex_count"], fpe_pm["fe.tet_count"]) == (6.0, 24.0, 242.0, 648.0)
fpe_peak = max(pfpe); fpe_rel_res = wres(e_fpe) / wlfpe["dissipated_j"]
assert len(pfpe) == 81 and pfpe[0] == 650.0 and pfpe[0] < pfpe[-1] < fpe_peak < 1200.0 and fpe_rel_res < 1e-5
bv_fpe = check_req_budgets(e_fpe, ["pin_mean_temp_domain"])

# Grashof crank-rocker four-bar transmission + RotatingMachineMonitor (.28.7 / .28.15)
e_fb = ld("planar_four_bar.explain.json"); pfb = probes(e_fb); wlfb = e_fb["window_ledger"]["totals"]
fb_ifaces = [n for i in e_fb["lowering_receipt"]["body"]["interfaces"] for n in i["created_nodes"]]
assert "machine_four_bar:four_bar" in fb_ifaces and "machine_four_bar_coupler:four_bar" in fb_ifaces
assert "machine_monitor:spindle_monitor" in fb_ifaces
fb_bal = abs(wlfb["stored_change_j"] + wlfb["dissipated_j"] + wlfb["numerical_loss_j"])
assert len(pfb["crank_spin"]) == 101 and abs(pfb["crank_spin"][0] - 12.0) < 1e-12
assert 0.0 < pfb["crank_spin"][-1] < 12.0 and max(pfb["rocker_spin"]) > 4.0
assert wlfb["dissipated_j"] > 0.0 and wlfb["entropy_generated_j_per_k"] > 0.0
assert fb_bal < 1e-12 and wres(e_fb) < 1e-14
bv_fb = check_req_budgets(e_fb, ["rocker_spin_bounded"], roundoff_measured=False)

# Every tracked gallery assembly and explain artifact is exercised with an eight-term verdict table (bead .11.8 Accept).
tracked_fsim = {str(p) for p in pathlib.Path("examples/assemblies").glob("*.fsim")}
covered_fsim = {p for p in inputs if p.endswith(".fsim")}
assert tracked_fsim == covered_fsim, f"gallery mismatch: {sorted(tracked_fsim ^ covered_fsim)}"
all_explains = sorted((pathlib.Path(art) / "explains").glob("*.explain.json"))
assert len(all_explains) >= 47, f"expected >= 47 gallery explains, got {len(all_explains)}"
for exp_p in all_explains:
  exp_j = json.loads(exp_p.read_text())
  qb_j = exp_j.get("qoi_budget")
  assert qb_j and qb_j.get("requirements"), f"{exp_p.name} missing qoi_budget verdict table"
  for req_j in qb_j["requirements"]:
    assert [t["kind"] for t in req_j["terms"]] == CANON_TERMS, (exp_p.name, req_j)

receipt = {
  "schema": "frankensim.e2e.assemblies-summary.v1",
  "authority": "Estimate-only",
  "no_claim": "Numerical, conservation, determinism, and provenance check against closed-form analytical oracles only; no experimental or physical validation claim.",
  "source_identity": src_id, "runner_sha256": runner_sha,
  "inputs_sha256": {p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in inputs},
  "assemblies": {
    "forced_oscillator": {"runs": {m: ld(f"fo_{m}.run.json")["run"] for m in ("transient","modal","harmonic","stationary")},
      "verdict": bv_ft, "mode_verdicts": {"modal": bv_fm, "harmonic": bv_fh, "stationary": bv_fs},
      "errors": {"modal_wn_rad_s": err_wn, "modal_fd_hz": err_fd, "modal_zeta": err_z, "harmonic_max": err_harm, "stationary_x_m": err_xeq, "transient_x_m": fo_ex, "transient_v_m_s": fo_ev, "energy_residual_j": wres(e_ft)}},
    "two_body_conduction": {"run": ld("two_body.run.json")["run"], "verdict": bv_tb,
      "errors": {"hot_temp_k": tb_eh, "cold_temp_k": tb_ec, "enthalpy_j": tb_en, "energy_residual_j": wres(e_tb)}},
    "thermo_mech_slider": {"run": sr["run"], "verdict": bv_sl,
      "errors": {"pos_m": sl_ex, "vel_m_s": sl_ev, "midpoint_total_energy_j": sl_etot, "midpoint_thermal_energy_j": sl_eth, "thermocouple_lag_k": sl_tc, "energy_residual_j": wres(e_sl)}},
    "shear_film_pair": {"run": ld("film.run.json")["run"], "verdict": bv_sf,
      "errors": {"free_pair_dissipated_rel": sf_q, "ledger_accounts_rel": sf_acc, "energy_residual_j": wres(e_sf),
                 "disc_spin_rel": sf_w, "cell_heat_over_2ulp_floor": sf_c}},
    "srm1453_slab": {"run": ld("srm1453.run.json")["run"],
      "verdict": {"id": r_srm["id"], "outcome": r_srm["outcome"], "unmeasured_terms": r_srm["unmeasured_terms"],
                  "fixed_faces": {"pass_drill": r_pass["outcome"], "fail_drill": r_fail["outcome"], "indeterminate_drill": r_ind["outcome"]}},
      "errors": {"heat_rate_rel": srm_rel, "stationary_residual_norm": psrm["stationary.residual_norm"][0]}},
    "two_mass_chain": {"runs": {m: ld(f"tmc_{m}.run.json")["run"] for m in ("modal", "stationary", "transient", "half")}, "added_as_file_only": True,
      "mode_verdicts": {"modal": bv_tm_m, "stationary": bv_tm_s, "transient": bv_tm_t, "half": bv_tm_h},
      "errors": {"modal_max": tm_err_modal, "stationary_max": tm_err_stat, "transient_x_m": max(tm_full[:2]), "half_step_x_m": max(tm_half[:2]),
                 "half_step_error_ratio": list(tm_ratio), "energy_residual_j": wres(e_tt)}},
    "gas_piston": {"runs": {m: ld(f"gp_{m}.run.json")["run"] for m in ("modal", "transient", "comp")},
      "mode_verdicts": {"modal": bv_gpm, "transient": bv_gpt, "comp": bv_gpc},
      "errors": {"ruchardt_freq_rel": gp_fad_rel, "adiabatic_zeta": gp_z_ad, "equilibrium_v_m_s": gp_eq_v, "equilibrium_t_k": gp_eq_t,
                 "comp_pos_m": gp_comp_x, "comp_vel_m_s": gp_comp_v, "comp_temp_k": gp_comp_t, "comp_energy_residual_j": wres(e_gpc)}},
    "block_on_belt": {"run": ld("bob.run.json")["run"], "verdict": bv_bob,
      "errors": {"max_period_s": bob_T_err, "work_per_cycle_rel": bob_W_rel, "ambient_heat_rel": bob_amb_rel,
                 "peak_slip_speed_m_s": bob_vslip_pk, "energy_residual_j": wres(e_bob)}},
    "rubber_mount_creep": {"runs": {t: ld(f"rubber_{t}.run.json")["run"] for t in ("288k", "298k")}, "errors": rb},
    "servo_mass": {"run": ld("servo.run.json")["run"], "verdict": bv_sv,
      "errors": {"pos_m": sv_ex, "vel_m_s": sv_ev, "final_offset_m": sv_off, "energy_residual_j": wres(e_sv)}},
    "thermostat_pair": {"run": ld("thermostat.run.json")["run"], "clamped_samples": th_cut, "verdict": bv_th,
      "errors": {"hot_temp_k": th_eh, "cold_temp_k": th_ec, "heat_j": th_en, "final_offset_k": abs(Th8[-1] - th_r),
                 "energy_residual_j": wres(e_th)}},
    "drum_strike": {"run": ld("drum.run.json")["run"], "verdict": bv_dr,
      "exterior_air": {"sound_speed_m_s": dr_c, "density_kg_m3": dr_rho},
      "arrival_samples": {"batter": dr_ib, "resonant": dr_ir, "expected_tof": dr_tof},
      "errors": {"batter_peak_pa": dr_pkb, "resonant_peak_pa": dr_pkr, "energy_residual_j": wres(e_dr)}},
    "nonmatching_thermal_pair": {"run": ld("nonmatching.run.json")["run"], "verdict": bv_nm,
      "biot_number": nm_Bi, "trace_vertices": [9, 16], "overlap_quadrature_points": 144,
      "errors": {"fe_crossed_heat_rel": nm_fe_rel, "lumped_crossed_heat_rel": nm_lump_rel,
                 "enthalpy_j": nm_enth, "entropy_generated_j_per_k": nm_ent, "energy_residual_j": wres(e_nm)}},
    "balance_hairspring": {"run": ld("hairspring.run.json")["run"], "verdict": bv_hs,
      "beat_hz": hs_om / (2.0 * math.pi), "amplitude_rad": hs_A, "first_return_step": hs_ret,
      "errors": {"turn_rad": hs_err, "energy_residual_j": wres(e_hs)}},
    "gas_piston_double_acting": {"runs": {m: ld(f"dp_{m}.run.json")["run"] for m in ("modal", "transient", "eq")},
      "added_as_file_only": True, "mode_verdicts": {"modal": bv_dpm, "transient": bv_dpt},
      "antiphase_temp_k": {"left_min": dp_tl_min, "right_max": dp_tr_max},
      "errors": {"double_ruchardt_freq_rel": dp_fad_rel, "adiabatic_zeta": dp_z_ad,
                 "zero_load_eq_v_m_s": dp_eq_v, "zero_load_eq_t_k": max(dp_eq_tl, dp_eq_tr),
                 "pos_m": dp_ex, "vel_m_s": dp_ev, "left_temp_k": dp_etl, "right_temp_k": dp_etr,
                 "energy_residual_j": wres(e_dpt)}},
    "elevator": {"run": ld("elevator.run.json")["run"], "verdict": bv_el, "accel_m_s2": el_a, "plate_top_m": el_s,
      "errors": {"held_m": el_held, "free_fall_rel": el_ff, "penetration_m": el_pen, "energy_residual_j": wres(e_el)}},
    "pocket_watch_escapement": {"run": ld("pocket_watch.run.json")["run"], "verdict": bv_pw,
      "beat_hz": pw_freq, "free_hz": pw_f0, "early_amplitude_rad": pw_early, "steady_amplitude_rad": pw_amp,
      "closed_form_amplitude_rad": pw_astar,
      "errors": {"steady_amplitude_rel": pw_amp_rel, "airy_shift_rel": (pw_f0 - pw_freq) / pw_f0, "energy_residual_j": wres(e_pw)}},
    "pires_fonseca_laminar_fin_cht": {"run": ld("pires_fonseca.run.json")["run"], "verdict": bv_pf,
      "reynolds_number": pf_re, "voxel_count": 576, "final_peak_temp_k": ppf[-1],
      "stored_change_j": pf_tot["stored_change_j"],
      "errors": {"boundary_stored_mismatch_j": abs(pf_tot["boundary_energy_in_j"] - pf_tot["stored_change_j"]),
                 "tail_drift_k": ppf[-1] - ppf[-2], "energy_residual_j": wres(e_pf)}},
    "fuel_pin_reactivity_step": {"run": ld("fuel_pin.run.json")["run"], "verdict": bv_fp,
      "peak_temp_k": fp_peak, "equilibrium_temp_k": fp_t_ss, "final_decay_temp_k": pfp[-1],
      "thermal_conductance_w_k": fp_g,
      "errors": {"energy_residual_j": wres(e_fp), "energy_residual_rel": fp_rel_res}},
    "rotor_spinup_bearing": {"run": ld("rotor_bearing.run.json")["run"], "verdict": bv_rb,
      "final_omega_rad_s": rb_w[-1], "petroff_omega_ss_rad_s": rb_wss_p,
      "final_thrust_n": rb_t[-1], "final_temp_k": rb_tf, "final_inflow_m_s": rb_vi[-1],
      "errors": {"omega_ss_petroff_rel": rb_err_p, "thrust_momentum_rel": rb_terr,
                 "energy_residual_j": wres(e_rb), "energy_residual_rel": rb_rel_res}},
    "glider_phugoid": {"run": ld("glider.run.json")["run"], "verdict": bv_gl,
      "trim_speed_m_s": gl_v_trim, "phugoid_period_s": gl_t_meas,
      "lanchester_period_s": gl_t_lanch, "mechanical_drop_j": gl_drop,
      "errors": {"lanchester_period_rel": gl_t_rel, "dissipated_rel": gl_diss_rel,
                 "energy_residual_j": wres(e_gl), "energy_residual_rel": gl_rel_res}},
    "involute_gear_pair": {"run": ld("gear_pair.run.json")["run"], "verdict": bv_gr,
      "mesh_stiffness_nm_rad": gr_kt, "receipt_ratio": gr_gm["ratio"], "final_turn_ratio": gr_ratio_turn,
      "errors": {"angle_im_rad": gr_ea, "spin_im_rad_s": gr_ew, "momentum_invariant_nms": gr_emom,
                 "hamiltonian_j": gr_eh, "energy_residual_j": wres(e_gr)}},
    "eddy_current_brake": {"run": ld("eddy_brake.run.json")["run"], "verdict": bv_eb,
      "final_vel_m_s": peb["plate_vel"][-1], "final_temp_k": peb["plate_temp"][-1],
      "errors": {"ke_to_thermal_j": abs(eb_dke - eb_dth), "ke_to_dissipated_j": abs(eb_dke - wleb["dissipated_j"]), "energy_residual_j": wres(e_eb)}},
    "joule_heated_wire": {"run": ld("joule_wire.run.json")["run"], "verdict": bv_jw,
      "final_temp_k": pjw["wire_temp"][-1],
      "errors": {"thermal_to_dissipated_j": abs(jw_dth - wljw["dissipated_j"]), "initial_rate_rel": abs(jw_rate0 - jw_rate_ref) / jw_rate_ref, "energy_residual_j": wres(e_jw)}},
    "sommerfeld_journal_bearing": {"run": ld("sommerfeld.run.json")["run"], "verdict": bv_sj,
      "final_spin_rad_s": psj["shaft_spin"][-1], "final_temp_k": psj["housing_temp"][-1],
      "errors": {"ke_to_thermal_j": abs(sj_dke - sj_dth), "ke_to_dissipated_j": abs(sj_dke - wlsj["dissipated_j"]), "energy_residual_j": wres(e_sj)}},
    "steel316_heated_bar": {"run": ld("steel316.run.json")["run"], "verdict": bv_s3,
      "final_temp_k": ps3["mean_temperature"][-1],
      "errors": {"step_spread_k": max(s3_dts) - min(s3_dts), "thermal_to_input_j": abs(s3_dth - 20.0), "energy_residual_j": wres(e_s3)}},
    "gas_pressure_regulator": {"run": ld("gas_reg.run.json")["run"], "verdict": bv_rg,
      "final_pressure_pa": rg_p[-1], "final_temp_k": rg_t[-1],
      "errors": {"ideal_gas_invariant_rel": rg_eos_rel, "first_law_du_work_j": abs(rg_du - rg_work), "energy_residual_j": wres(e_rg)}},
    "zener_thermoelastic_beam": {"run": ld("zener_beam.run.json")["run"], "verdict": bv_zn,
      "dissipated_j": wlzn["dissipated_j"],
      "errors": {"thermal_to_dissipated_j": abs(zn_dth - wlzn["dissipated_j"]), "energy_residual_j": wres(e_zn)}},
    "luikov_conjugate_plate": {"run": ld("luikov.run.json")["run"], "verdict": bv_lk,
      "final_surface_temp_k": plk["outer_surface_temp"][-1],
      "errors": {"dissipated_mismatch_j": abs(wllk["dissipated_j"] - 8000.0), "energy_residual_j": wres(e_lk)}},
    "neumann_stefan_melting_front": {"run": ld("stefan.run.json")["run"], "verdict": bv_st,
      "stored_change_j": wlst["stored_change_j"],
      "errors": {"boundary_temp_err_k": st_face_err, "boundary_stored_mismatch_j": abs(wlst["boundary_energy_in_j"] - wlst["stored_change_j"]), "energy_residual_j": wres(e_st)}},
    "turek_hron_fsi": {"run": ld("turek_fsi.run.json")["run"], "verdict": bv_thf,
      "peak_flag_tip_y_m": thf_peak, "dissipated_j": wlthf["dissipated_j"],
      "errors": {"energy_residual_j": wres(e_thf)}},
    "double_pendulum": {"run": ld("double_pend.run.json")["run"], "verdict": bv_dpd,
      "errors": {"stored_change_j": abs(wldpd["stored_change_j"]), "energy_residual_j": wres(e_dpd)}},
    "articulated_arm_7dof": {"run": ld("arm_7dof.run.json")["run"], "verdict": bv_a7,
      "dissipated_j": wla7["dissipated_j"],
      "errors": {"ledger_sum_j": a7_bal, "energy_residual_j": wres(e_a7)}},
    "fuel_pin_fe_centreline": {"run": ld("fuel_pin_fe.run.json")["run"], "verdict": bv_fpe,
      "peak_temp_k": fpe_peak, "final_temp_k": pfpe[-1],
      "errors": {"energy_residual_j": wres(e_fpe), "energy_residual_rel": fpe_rel_res}},
    "planar_four_bar_linkage": {"run": ld("planar_four_bar.run.json")["run"], "verdict": bv_fb,
      "final_crank_spin_rad_s": pfb["crank_spin"][-1], "peak_rocker_spin_rad_s": max(pfb["rocker_spin"]),
      "dissipated_j": wlfb["dissipated_j"],
      "errors": {"ledger_sum_j": fb_bal, "energy_residual_j": wres(e_fb)}},
  },
  "drills": {"replay_audit_clean": True, "resume_idempotent": True, "refusals": ["missing_card", "bad_analysis", "missing_area", "srm_transient", "srm_bad_dt", "srm_bad_lx", "bob_ood_n", "pf_supercritical_re", "fp_ood_temp", "rb_low_re"]},
}
pathlib.Path(rcpt_p).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
with open(jsonl_p, "a") as w:
  w.write(json.dumps({"stage": "oracles_and_drills", "status": "pass", "receipt": rcpt_p}, sort_keys=True) + "\n")
print(f"assemblies_e2e result=pass receipt={rcpt_p}")
PY
