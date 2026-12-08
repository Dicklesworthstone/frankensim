//! End-to-end emergence tests for `examples/assemblies/fuel_pin_reactivity_step.fsim`
//! (bead `frankensim-rc-1109-root-3gc12.11.21.6`):
//! 1. Prompt jump (`beta / (beta - rho)` within 1% on fission power & `n`; heat delivered jumps less).
//! 2. Feedback-set equilibrium (`T_f,ss` solving `rho_ext + d_rho_fb(T) = 0`, `P_ss = G * (T_f,ss - T_c)`):
//!    30 s hold bounded by the exact slowest coupled inhour mode; separate 2000 s long-hold to `<= 1e-6`.
//! 3. Post-scram decay heat: prompt drop `~1/11`, reservoir decay power vs exact 23-group closed form
//!    driven by the run's own accepted fission history to `<= 1e-8`, and ANSI/ANS-5.1-1979 Table 4
//!    band check at 10 s and 100 s post-scram.
//! 4. Doppler coefficient card swap: 1.5x more negative coefficient lowers `P_ss` in the predicted
//!    direction and exact predicted magnitude (`<= 1e-6`).
//! 5. Window energy ledger closure and bitwise-identical replay across independent runs.

#![cfg(feature = "nuclear-slices")]
#![deny(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::{PackCatalog, admit_assembly_source};
use fs_matdb::nuclear::nuclear_property_key;
use fs_matdb::{
    ClaimSet, MaterialCard, MaterialStateId, NormalizedInterfacePack, NormalizedMaterialCardPack,
    PropertyClaim, PropertyValue, QueryPoint, SelectionPolicy,
};
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Dims, QuantitySpec};
use fs_scenario::assembly::draft::StepPolicy;
use fs_system::lowering::ParameterSource;
use fs_system::lowering::owners::register_owner_defaults;
use fs_system::{LoweredSystem, LoweringRegistry, PortRef};

const POWER_FISSION_W: usize = 0;
const POWER_DECAY_W: usize = 1;
const POWER_NEUTRON_POP: usize = 2;
const POWER_ESCAPED_W: usize = 3;

const MEV_J: f64 = 1.602_176_634e-13;

const FSIM_REL: &str = "examples/assemblies/fuel_pin_reactivity_step.fsim";
const UO2_PACK_REL: &str = "examples/assemblies/packs/uo2-solid-fink2000-iaea1496.fsmcdpk";
const SPERT_PACK_REL: &str =
    "examples/assemblies/packs/point-reactor-spert3-ecore-u235-thermal.fsmcdpk";
const IFACE_PACK_REL: &str =
    "examples/assemblies/packs/pwr-uo2-pin-to-coolant-vera-dittus-boelter.fsintpk";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn temp_pt(t_k: f64) -> QueryPoint {
    QueryPoint::new()
        .with_quantity(
            "temperature",
            QuantitySpec::semantic(SemanticType::new(
                QuantityKind::AbsoluteTemperature,
                ValueForm::Static,
            )),
            t_k,
        )
        .expect("temperature query point")
}

fn idx_pt(axis: &str, idx: usize) -> QueryPoint {
    #[allow(clippy::cast_precision_loss)]
    QueryPoint::new()
        .with_quantity(axis, QuantitySpec::dimensional(Dims::NONE), idx as f64)
        .expect("index query point")
}

struct NuclearCardParams {
    beta_groups: Vec<(f64, f64)>, // (beta_i, lambda_i)
    beta_total: f64,
    lambda_gen_s: f64,
    alpha_lin_per_k: f64,
    t_ref_k: f64,
    q_prompt_j: f64,
    decay_groups: Vec<(f64, f64)>, // (q_k = alpha_k/lambda_k, lambda_k)
    q_dep_j: f64,
    r_double_prime: f64,
}

fn read_card_params(root: &Path) -> NuclearCardParams {
    let spert_bytes = fs::read(root.join(SPERT_PACK_REL)).expect("read spert pack");
    let spert = NormalizedMaterialCardPack::from_bytes(&spert_bytes).expect("decode spert");
    let c = spert.card().claims();
    let pol = SelectionPolicy::SingleClaimOnly;

    let mut beta_groups = Vec::with_capacity(6);
    let mut beta_total = 0.0;
    for i in 1..=6 {
        let b = c
            .query("delayed_neutron_group_fraction", &idx_pt("delayed_group", i), pol)
            .expect("beta_i")
            .evidence
            .value
            .value;
        let l = c
            .query("delayed_neutron_decay_constant", &idx_pt("delayed_group", i), pol)
            .expect("lambda_i")
            .evidence
            .value
            .value;
        beta_total += b;
        beta_groups.push((b, l));
    }
    let pt600 = temp_pt(600.0);
    let lambda_gen_s = c
        .query("prompt_neutron_generation_time", &pt600, pol)
        .expect("Lambda")
        .evidence
        .value
        .value;
    let alpha_lin_per_k = c
        .query("fuel_temperature_reactivity_coefficient_linear", &pt600, pol)
        .expect("alpha_lin")
        .evidence
        .value
        .value;
    let t_ref_key =
        nuclear_property_key("fission_feedback_reference_temperature").expect("t_ref key");
    let t_ref_k = c
        .query_typed(&t_ref_key, &pt600, pol)
        .expect("T_ref")
        .evidence
        .value
        .value;
    let q_prompt_j = c
        .query("fission_energy_prompt_deposited", &pt600, pol)
        .expect("q_prompt")
        .evidence
        .value
        .value;
    let mut decay_groups = Vec::with_capacity(23);
    let mut q_delayed_j = 0.0;
    for k in 1..=23 {
        let alpha_k = c
            .query("decay_heat_group_alpha", &idx_pt("decay_group", k), pol)
            .expect("alpha_k")
            .evidence
            .value
            .value;
        let lam_k = c
            .query("decay_heat_group_lambda", &idx_pt("decay_group", k), pol)
            .expect("lambda_k")
            .evidence
            .value
            .value;
        let q_k = alpha_k / lam_k;
        q_delayed_j += q_k;
        decay_groups.push((q_k, lam_k));
    }

    let iface_bytes = fs::read(root.join(IFACE_PACK_REL)).expect("read iface pack");
    let iface = NormalizedInterfacePack::from_bytes(&iface_bytes).expect("decode iface");
    let pt_cool = temp_pt(573.15)
        .with_quantity(
            "pressure",
            QuantitySpec::semantic(SemanticType::new(QuantityKind::Pressure, ValueForm::Static)),
            15_513_000.0,
        )
        .expect("coolant query point");
    let r_double_prime = iface
        .card()
        .claims()
        .query("area-specific-thermal-contact-resistance", &pt_cool, pol)
        .expect("R''")
        .evidence
        .value
        .value;

    NuclearCardParams {
        beta_groups,
        beta_total,
        lambda_gen_s,
        alpha_lin_per_k,
        t_ref_k,
        q_prompt_j,
        decay_groups,
        q_dep_j: q_prompt_j + q_delayed_j,
        r_double_prime,
    }
}

struct PinPorts {
    therm_heat: PortRef,
    reactor_heat: PortRef,
    reactor_power: PortRef,
}

fn lower_fsim(
    fsim_bytes: &[u8],
    root: &Path,
    override_spert: Option<MaterialCard>,
) -> (LoweredSystem, PinPorts, f64, u64) {
    let uo2_bytes = fs::read(root.join(UO2_PACK_REL)).expect("read uo2 pack");
    let spert_bytes = fs::read(root.join(SPERT_PACK_REL)).expect("read spert pack");
    let iface_bytes = fs::read(root.join(IFACE_PACK_REL)).expect("read iface pack");
    let catalog = PackCatalog::from_raw_bytes(&[&uo2_bytes, &spert_bytes, &iface_bytes])
        .unwrap_or_else(|e| panic!("pack catalog failed: {}", e.what));
    let mut admitted = admit_assembly_source(fsim_bytes, &catalog)
        .unwrap_or_else(|e| panic!("admit failed: {}: {}", e.code, e.what));

    let draft_to_lower = if let Some(new_card) = override_spert {
        let new_hash = admitted.card_store.insert_material(new_card);
        let mut input = admitted.draft.input().clone();
        let pin = input
            .parts
            .iter_mut()
            .find(|p| p.name == "pin")
            .expect("pin part");
        pin.nuclear_data
            .as_mut()
            .expect("nuclear_data")
            .card = new_hash;
        let scenario = fs_scenario::Scenario::new(
            &input.name,
            admitted.seed,
            input.environment.base.clone(),
        );
        fs_scenario::assembly::draft::DraftAssembly::admit(input, &scenario)
            .expect("re-admit swapped card draft")
    } else {
        admitted.draft.clone()
    };

    let mut reg = LoweringRegistry::with_kernel_defaults().with_precision(admitted.precision);
    register_owner_defaults(&mut reg);
    let lowered = reg
        .lower(&draft_to_lower, &admitted.card_store)
        .unwrap_or_else(|e| panic!("lowering failed: {e}"));
    let StepPolicy::Fixed { dt } = draft_to_lower.input().time_plan.step_policy else {
        panic!("expected fixed step policy");
    };
    let therm_node = *lowered.node_map.get("pin.thermal").expect("pin.thermal");
    let reactor_node = *lowered.node_map.get("pin.reactor").expect("pin.reactor");
    let ports = PinPorts {
        therm_heat: lowered.system.port(therm_node, "heat").expect("therm.heat"),
        reactor_heat: lowered
            .system
            .port(reactor_node, "heat")
            .expect("reactor.heat"),
        reactor_power: lowered
            .system
            .port(reactor_node, "power")
            .expect("reactor.power"),
    };
    (lowered, ports, dt.value, admitted.seed)
}

#[derive(Clone, Copy)]
struct Sample {
    t_s: f64,
    dt_s: f64,
    temp_k: f64,
    p_heat_w: f64,
    p_fiss_w: f64,
    p_decay_w: f64,
    n_pop: f64,
    p_esc_w: f64,
}

fn run_samples(
    lowered: &mut LoweredSystem,
    ports: &PinPorts,
    seed: u64,
    horizon_s: f64,
    dt_s: f64,
) -> Vec<Sample> {
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let est = (horizon_s / dt_s).ceil() as usize + 8;
    let mut out = Vec::with_capacity(est);
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 2106,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        while lowered.system.time_s() + 1.0e-12 < horizon_s {
            let t_prev = lowered.system.time_s();
            let next = (t_prev + dt_s).min(horizon_s);
            let rep = lowered
                .system
                .step_toward(next, dt_s, &cx)
                .unwrap_or_else(|e| panic!("step failed at t={t_prev:.6}: {e}"));
            let pw = lowered.system.last_output(ports.reactor_power);
            out.push(Sample {
                t_s: rep.time_s,
                dt_s: rep.dt_s,
                temp_k: lowered.system.last_output(ports.therm_heat)[0],
                p_heat_w: -lowered.system.last_output(ports.reactor_heat)[0],
                p_fiss_w: pw[POWER_FISSION_W],
                p_decay_w: pw[POWER_DECAY_W],
                n_pop: pw[POWER_NEUTRON_POP],
                p_esc_w: pw[POWER_ESCAPED_W],
            });
        }
    });
    out
}

/// Solve the linearized 8-state coupled point-kinetics + lumped-thermal characteristic
/// equation `s * (Lambda + sum_i beta_i / (s + lambda_i)) + |alpha| * (T_ss - T_c) * (Q_prompt/Q_dep) / (1 + s * tau_th) = 0`
/// for its slowest real root `s_slow in (-lambda_1, 0)`.
fn slowest_coupled_mode_rate_s_inv(
    params: &NuclearCardParams,
    tau_th_s: f64,
    delta_t_ss_k: f64,
) -> f64 {
    let lambda_1 = params
        .beta_groups
        .iter()
        .map(|&(_, l)| l)
        .fold(f64::INFINITY, f64::min);
    let gain = params.alpha_lin_per_k.abs() * delta_t_ss_k * (params.q_prompt_j / params.q_dep_j);
    let eval = |s: f64| -> f64 {
        let inhour: f64 = params
            .beta_groups
            .iter()
            .map(|&(b, l)| b / (s + l))
            .sum::<f64>();
        s * (params.lambda_gen_s + inhour) + gain / (1.0 + s * tau_th_s)
    };
    // As s -> -lambda_1^+, inhour -> +inf so s * inhour -> -inf; at s = 0, eval(0) = gain > 0.
    let mut lo = -lambda_1 * (1.0 - 1.0e-9);
    let mut hi = 0.0_f64;
    assert!(eval(lo) < 0.0 && eval(hi) > 0.0, "root must bracket in (-lambda_1, 0)");
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if eval(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    -(0.5 * (lo + hi))
}

fn find_param_value(lowered: &LoweredSystem, name: &str) -> f64 {
    for c in &lowered.receipt.components {
        if let Some(p) = c.parameter_sources.iter().find(|p| p.parameter == name) {
            return p.value;
        }
    }
    for i in &lowered.receipt.interfaces {
        if let Some(p) = i.parameter_sources.iter().find(|p| p.parameter == name) {
            return p.value;
        }
    }
    panic!("missing parameter `{name}` in lowering receipt");
}

#[test]
fn fuel_pin_gallery_prompt_jump_equilibrium_decay_heat_ledger_and_replay() {
    let root = repo_root();
    let fsim_bytes = fs::read(root.join(FSIM_REL)).expect("read fuel_pin_reactivity_step.fsim");
    let fsim_text = std::str::from_utf8(&fsim_bytes).expect("utf-8 fsim");
    // The assembly file states no equilibrium power or temperature.
    assert!(!fsim_text.contains("668.37"));
    assert!(!fsim_text.contains("1047.6"));

    let params = read_card_params(&root);
    let (mut lowered, ports, dt_s, seed) = lower_fsim(&fsim_bytes, &root, None);
    let c_th = find_param_value(&lowered, "heat_capacity");
    let g_th = find_param_value(&lowered, "thermal_conductance");
    let area = find_param_value(&lowered, "area");
    assert!(
        ((g_th - area / params.r_double_prime) / g_th).abs() < 1.0e-12,
        "thermal conductance receipt must equal A / R''"
    );
    let p0_w = find_param_value(&lowered, "initial.fission_power_w");
    let f0 = p0_w / params.q_dep_j;
    let t_c = 573.15;
    let rho_trim = -params.alpha_lin_per_k * (600.0 - params.t_ref_k);
    let rho_step = 0.2 * params.beta_total;
    let rho_ext_hold = rho_trim + rho_step;

    // Verify receipt explicitly records equilibrium delayed-energy reservoirs assumption.
    let res_param = lowered.receipt.components[0]
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "nuclear.initial_delayed_reservoirs_assumption")
        .expect("reservoir assumption in receipt");
    assert_eq!(res_param.value, 1.0);
    assert!(matches!(
        &res_param.source,
        ParameterSource::DeclaredAssemblyField { field, .. } if field.contains("equilibrium")
    ));

    // Full 130 s transient (0.1 s +0.2 beta step, 30 s -10 beta scram, 100 s decay heat).
    // Stop explicitly at t = 40.0 s (10 s post-scram) and t = 130.0 s (100 s post-scram)
    // so the ANS-5.1 band comparison lands squarely on those exact cooling times even
    // when the scram halves a single step.
    let mut samples = run_samples(&mut lowered, &ports, seed, 40.0, dt_s);
    samples.extend(run_samples(&mut lowered, &ports, seed, 130.0, dt_s));
    assert!(!samples.is_empty());

    // ------------------------------------------------------------------------
    // 1. Prompt jump at t = 0.1 s (+0.2 beta -> beta / (beta - rho) = 1.25).
    // ------------------------------------------------------------------------
    let before = samples
        .iter()
        .rfind(|s| s.t_s <= 0.1 + 1.0e-12)
        .expect("sample right at t = 0.1 s");
    let after_1 = samples
        .iter()
        .find(|s| s.t_s > 0.1 + 0.5 * dt_s)
        .expect("first sample after t = 0.1 s");
    let after_2 = samples
        .iter()
        .find(|s| s.t_s > after_1.t_s + 0.5 * dt_s)
        .expect("second sample after t = 0.1 s");

    let rho_eff_1 = rho_step + params.alpha_lin_per_k * (after_1.temp_k - before.temp_k);
    let expected_jump_1 = params.beta_total / (params.beta_total - rho_eff_1);
    let got_n_jump = after_1.n_pop / before.n_pop;
    let n_jump_rel = (got_n_jump - expected_jump_1).abs() / expected_jump_1;
    assert!(
        n_jump_rel < 0.01,
        "neutron prompt jump rel_err={n_jump_rel:.4} >= 1%: got={got_n_jump:.6} expected={expected_jump_1:.6}"
    );

    let rho_eff_2 = rho_step + params.alpha_lin_per_k * (after_2.temp_k - before.temp_k);
    let expected_jump_2 = params.beta_total / (params.beta_total - rho_eff_2);
    let got_fiss_jump = after_2.p_fiss_w / before.p_fiss_w;
    let fiss_jump_rel = (got_fiss_jump - expected_jump_2).abs() / expected_jump_2;
    assert!(
        fiss_jump_rel < 0.01,
        "fission-power prompt jump rel_err={fiss_jump_rel:.4} >= 1%: got={got_fiss_jump:.6} expected={expected_jump_2:.6}"
    );

    // Delivered heat jumps strictly less because the delayed-energy reservoirs do not jump.
    let got_heat_jump = after_2.p_heat_w / before.p_heat_w;
    let expected_heat_jump = 1.0 + (params.q_prompt_j / params.q_dep_j) * (got_fiss_jump - 1.0);
    assert!(
        got_heat_jump < got_fiss_jump - 0.01,
        "delivered heat must jump strictly less than fission power: heat={got_heat_jump:.6} vs fiss={got_fiss_jump:.6}"
    );
    assert!(
        (got_heat_jump - expected_heat_jump).abs() / expected_heat_jump < 0.01,
        "delivered heat jump mismatch: got={got_heat_jump:.6} expected={expected_heat_jump:.6}"
    );

    // ------------------------------------------------------------------------
    // 2a. Pre-scram 30 s equilibrium residual bounded by exact slowest coupled mode.
    // ------------------------------------------------------------------------
    let t_f_ss = params.t_ref_k - rho_ext_hold / params.alpha_lin_per_k;
    let p_ss = g_th * (t_f_ss - t_c);
    let tau_th_s = c_th / g_th;
    let slow_rate = slowest_coupled_mode_rate_s_inv(&params, tau_th_s, t_f_ss - t_c);
    let residual_factor = (-slow_rate * (30.0 - 0.1)).exp();
    let at_30 = samples
        .iter()
        .rfind(|s| s.t_s <= 30.0 + 1.0e-12)
        .expect("sample at t = 30.0 s");
    let init_dt_err = (t_f_ss - 600.0).abs();
    let init_dp_err = (p_ss - p0_w).abs();
    assert!(
        at_30.temp_k > 600.0 && (at_30.temp_k - t_f_ss).abs() <= 1.25 * residual_factor * init_dt_err,
        "T(30s)={:.4} K outside slowest-mode bound around T_ss={t_f_ss:.4} K (slow_rate={slow_rate:.5}/s, factor={residual_factor:.4})",
        at_30.temp_k
    );
    assert!(
        at_30.p_heat_w > p0_w && (at_30.p_heat_w - p_ss).abs() <= 1.25 * residual_factor * init_dp_err,
        "P_heat(30s)={:.4} W outside slowest-mode bound around P_ss={p_ss:.4} W (factor={residual_factor:.4})",
        at_30.p_heat_w
    );

    // ------------------------------------------------------------------------
    // 3. Post-scram prompt drop (~1/11), exact 23-group closed-form decay heat (<= 1e-8),
    //    and ANSI/ANS-5.1-1979 Table 4 band at 10 s and 100 s post-scram.
    // ------------------------------------------------------------------------
    let post_scram = samples
        .iter()
        .find(|s| s.t_s > 30.0 + 0.5 * dt_s)
        .expect("first sample after scram");
    let drop_ratio = post_scram.n_pop / at_30.n_pop;
    // Exact prompt-drop formula from the non-equilibrium state at t = 30 s (`rho_before > 0`
    // while still climbing toward `T_f,ss`), with one-step Keepin precursor decay across `dt_s`.
    let rho_before = rho_ext_hold + params.alpha_lin_per_k * (at_30.temp_k - params.t_ref_k);
    let rho_after = rho_before - 10.0 * params.beta_total
        + params.alpha_lin_per_k * (post_scram.temp_k - at_30.temp_k);
    let prec_decay: f64 = params
        .beta_groups
        .iter()
        .map(|&(b, l)| (b / params.beta_total) * (-l * post_scram.dt_s).exp())
        .sum();
    let expected_drop =
        ((params.beta_total - rho_before) / (params.beta_total - rho_after)) * prec_decay;
    assert!(
        (drop_ratio - expected_drop).abs() / expected_drop < 0.03,
        "scram prompt drop mismatch: got={drop_ratio:.5} expected={expected_drop:.5} (static 1/11={:.5})",
        1.0 / 11.0
    );
    // Also stays in the physical ~1/11 neighborhood (slightly below due to rho_before > 0 and precursor decay).
    assert!(drop_ratio > 0.06 && drop_ratio < 1.0 / 11.0);

    // Exact closed-form recurrence for all 23 delayed-energy reservoirs driven by the run's
    // own accepted fission history F_m = P_fiss,m / Q_dep, starting from equilibrium at F_0.
    let mut e_exact: Vec<f64> = params
        .decay_groups
        .iter()
        .map(|&(q_k, lam_k)| q_k * f0 / lam_k)
        .collect();
    let mut max_post_scram_decay_rel = 0.0_f64;
    let mut decay_at_10s = None;
    let mut decay_at_100s = None;
    let mut ref_excess_at_10s = 0.0_f64;
    let mut ref_excess_at_100s = 0.0_f64;
    // Also track incremental reservoir energy above pure infinite-op at F_0 that stops at t=30 s.
    let mut e_pure_inf: Vec<f64> = e_exact.clone();
    for s in &samples {
        let f_m = s.p_fiss_w / params.q_dep_j;
        let f_inf = if s.t_s <= 30.0 + 1.0e-12 { f0 } else { 0.0 };
        let mut p_dec_ref = 0.0;
        let mut p_dec_inf = 0.0;
        for (idx, &(q_k, lam_k)) in params.decay_groups.iter().enumerate() {
            let x = lam_k * s.dt_s;
            let one_minus_exp = -(-x).exp_m1();
            let decay = (-x).exp();
            e_exact[idx] = e_exact[idx] * decay + (q_k * f_m / lam_k) * one_minus_exp;
            p_dec_ref += lam_k * e_exact[idx];
            e_pure_inf[idx] = e_pure_inf[idx] * decay + (q_k * f_inf / lam_k) * one_minus_exp;
            p_dec_inf += lam_k * e_pure_inf[idx];
        }
        if s.t_s > 30.0 + 1.0e-12 {
            let rel = (s.p_decay_w - p_dec_ref).abs() / p_dec_ref;
            if rel > max_post_scram_decay_rel {
                max_post_scram_decay_rel = rel;
            }
            if (s.t_s - 40.0).abs() < 0.5 * dt_s && decay_at_10s.is_none() {
                assert!((s.t_s - 40.0).abs() < 1.0e-5, "40 s sample drift: {}", s.t_s);
                decay_at_10s = Some(s.p_decay_w);
                ref_excess_at_10s = p_dec_ref - p_dec_inf;
            }
            if (s.t_s - 130.0).abs() < 0.5 * dt_s {
                assert!((s.t_s - 130.0).abs() < 1.0e-5, "130 s sample drift: {}", s.t_s);
                decay_at_100s = Some(s.p_decay_w);
                ref_excess_at_100s = p_dec_ref - p_dec_inf;
            }
        }
    }
    assert!(
        max_post_scram_decay_rel <= 1.0e-8,
        "post-scram decay heat vs 23-group closed form: max_rel={max_post_scram_decay_rel:.3e} > 1e-8"
    );

    // ANSI/ANS-5.1-1979 U-235 thermal infinite-operation decay heat F(t_s, inf) [MeV/fission]
    // with NO neutron-capture correction (G = 1, matching the card's scope) and 1-sigma band <= 2.0%:
    //   t_s = 10 s:  9.494 MeV/fiss (23-group fit: 9.499 MeV/fiss, delta 0.06%)
    //   t_s = 100 s: 6.198 MeV/fiss (23-group fit: 6.204 MeV/fiss, delta 0.09%)
    let p_dec_10 = decay_at_10s.expect("sample at t = 40 s (10 s post-scram)");
    let p_dec_100 = decay_at_100s.expect("sample at t = 130 s (100 s post-scram)");
    let ans51_10_w = f0 * 9.494 * MEV_J;
    let ans51_100_w = f0 * 6.198 * MEV_J;
    // Expected full history = ANS-5.1-1979 infinite-operation baseline at F_0 plus the run's
    // incremental 30 s elevated operation & post-scram residual fission contribution.
    let expected_10_w = ans51_10_w + ref_excess_at_10s;
    let expected_100_w = ans51_100_w + ref_excess_at_100s;
    let rel_ans_10 = (p_dec_10 - expected_10_w).abs() / expected_10_w;
    let rel_ans_100 = (p_dec_100 - expected_100_w).abs() / expected_100_w;
    assert!(
        rel_ans_10 <= 0.02,
        "10 s post-scram decay heat outside ANS-5.1-1979 1-sigma (2%) band: got={p_dec_10:.4} W expected={expected_10_w:.4} W rel={rel_ans_10:.4}"
    );
    assert!(
        rel_ans_100 <= 0.02,
        "100 s post-scram decay heat outside ANS-5.1-1979 1-sigma (2%) band: got={p_dec_100:.4} W expected={expected_100_w:.4} W rel={rel_ans_100:.4}"
    );
    // Physical bracket: strictly above pure infinite-op at F_0 (since power rose during [0.1, 30] s)
    // and strictly below infinite-op at the peak pre-scram rate F(30 s).
    let f_peak = at_30.p_fiss_w / params.q_dep_j;
    assert!(p_dec_10 > ans51_10_w && p_dec_10 < f_peak * 9.494 * MEV_J);
    assert!(p_dec_100 > ans51_100_w && p_dec_100 < f_peak * 6.198 * MEV_J);

    // ------------------------------------------------------------------------
    // 5. Window energy ledger closure and bitwise replay.
    // ------------------------------------------------------------------------
    let ledger_res_j = lowered.system.ledger().energy_residual_j();
    let total_energy_j: f64 = samples.iter().map(|s| s.p_heat_w * s.dt_s).sum();
    let init_delayed_j = find_param_value(&lowered, "nuclear.initial_delayed_energy_total_j");
    // Scale includes equilibrium ANS-5.1 group-23 (1.4 Myr) reservoir energy ~4.7e11 J.
    let rel_ledger = ledger_res_j.abs() / (total_energy_j + init_delayed_j);
    assert!(
        ledger_res_j.is_finite() && rel_ledger < 1.0e-12,
        "window ledger did not close: residual={ledger_res_j:.3e} J, scale={:.3e} J, rel={rel_ledger:.3e}",
        total_energy_j + init_delayed_j
    );

    // Second completely independent admission, lowering, and run must be bitwise identical.
    let (mut lowered_2, ports_2, dt_2, seed_2) = lower_fsim(&fsim_bytes, &root, None);
    let mut samples_2 = run_samples(&mut lowered_2, &ports_2, seed_2, 40.0, dt_2);
    samples_2.extend(run_samples(&mut lowered_2, &ports_2, seed_2, 130.0, dt_2));
    assert_eq!(samples.len(), samples_2.len());
    for (idx, (a, b)) in samples.iter().zip(&samples_2).enumerate() {
        assert_eq!(a.t_s.to_bits(), b.t_s.to_bits(), "replay t_s drift at {idx}");
        assert_eq!(a.temp_k.to_bits(), b.temp_k.to_bits(), "replay T drift at {idx}");
        assert_eq!(a.p_heat_w.to_bits(), b.p_heat_w.to_bits(), "replay P_heat drift at {idx}");
        assert_eq!(a.p_fiss_w.to_bits(), b.p_fiss_w.to_bits(), "replay P_fiss drift at {idx}");
        assert_eq!(a.p_decay_w.to_bits(), b.p_decay_w.to_bits(), "replay P_decay drift at {idx}");
        assert_eq!(a.n_pop.to_bits(), b.n_pop.to_bits(), "replay n drift at {idx}");
        assert_eq!(a.p_esc_w.to_bits(), b.p_esc_w.to_bits(), "replay P_esc drift at {idx}");
    }
    assert_eq!(
        ledger_res_j.to_bits(),
        lowered_2.system.ledger().energy_residual_j().to_bits(),
        "replay ledger residual drift"
    );
}

#[test]
fn fuel_pin_long_hold_equilibrium_to_1e_6_and_doppler_card_swap() {
    let root = repo_root();
    let fsim_src = fs::read_to_string(root.join(FSIM_REL)).expect("read fsim");
    // Remove the 30 s scram and extend the horizon to 120_000 s so both the slowest Keepin
    // mode (lambda_1 = 0.0124/s) AND the day-scale ANS-5.1 decay-heat groups (k = 12..13,
    // lambda ~ 1e-5..2e-5/s, whose slow rise otherwise keeps P_heat ~ 3e-6 above P_ss at 25_000 s)
    // relax cleanly below 1e-6 relative. Use dt = 1 s across the initial 200 s transient, then
    // dt = 5 s through the asymptotic tail (stays inside 1e-11 kinetics rel tol).
    let long_hold_src = fsim_src
        .replace(
            ":horizon 130s :dt 0.05s :sample-rate 20Hz",
            ":horizon 120000s :dt 1.0s :sample-rate 1Hz",
        )
        .replace(":after -0.065", ":after 0");
    assert_ne!(long_hold_src, fsim_src, "expected scram neutralization and horizon extension");

    let params = read_card_params(&root);
    let t_c = 573.15;
    let rho_trim = -params.alpha_lin_per_k * (600.0 - params.t_ref_k);
    let rho_ext_hold = rho_trim + 0.2 * params.beta_total;

    // ------------------------------------------------------------------------
    // 2b. Baseline SPERT-III card long-hold equilibrium to <= 1e-6.
    // ------------------------------------------------------------------------
    let (mut base_sys, base_ports, dt_base, seed_base) =
        lower_fsim(long_hold_src.as_bytes(), &root, None);
    let g_th = find_param_value(&base_sys, "thermal_conductance");
    let _ = run_samples(&mut base_sys, &base_ports, seed_base, 200.0, dt_base);
    let base_samples = run_samples(&mut base_sys, &base_ports, seed_base, 120_000.0, 5.0);
    let base_end = *base_samples.last().expect("baseline final sample");

    let t_ss_base = params.t_ref_k - rho_ext_hold / params.alpha_lin_per_k;
    let p_ss_base = g_th * (t_ss_base - t_c);
    let t_rel_base = (base_end.temp_k - t_ss_base).abs() / t_ss_base;
    let p_rel_base = (base_end.p_heat_w - p_ss_base).abs() / p_ss_base;
    assert!(
        t_rel_base <= 1.0e-6,
        "long-hold T_f,ss rel_err={t_rel_base:.3e} > 1e-6: got={:.8} expected={t_ss_base:.8}",
        base_end.temp_k
    );
    assert!(
        p_rel_base <= 1.0e-6,
        "long-hold P_ss (delivered heat) rel_err={p_rel_base:.3e} > 1e-6: got={:.8} expected={p_ss_base:.8}",
        base_end.p_heat_w
    );
    // Exact quasi-steady balance for fission power accounting for slow ANS-5.1 decay groups.
    let expected_fiss_base =
        (p_ss_base - base_end.p_decay_w) * (params.q_dep_j / params.q_prompt_j);
    let fiss_rel_base = (base_end.p_fiss_w - expected_fiss_base).abs() / expected_fiss_base;
    assert!(
        fiss_rel_base <= 1.0e-6,
        "long-hold P_fiss balance rel_err={fiss_rel_base:.3e} > 1e-6"
    );

    // ------------------------------------------------------------------------
    // 4. Card swap: 1.5x more negative linear Doppler coefficient lowers T_ss and P_ss
    //    in the predicted direction and exact predicted magnitude (<= 1e-6).
    // ------------------------------------------------------------------------
    let alpha_stronger = 1.5 * params.alpha_lin_per_k;
    let spert_bytes = fs::read(root.join(SPERT_PACK_REL)).expect("read spert pack");
    let spert = NormalizedMaterialCardPack::from_bytes(&spert_bytes)
        .expect("decode spert")
        .card()
        .clone();
    let mut swapped_claims = ClaimSet::new();
    for (_, claim) in spert.claims().claims_ordered() {
        let mut c: PropertyClaim = claim.clone();
        if c.key.name() == "fuel_temperature_reactivity_coefficient_linear" {
            c.value = PropertyValue::Scalar {
                value: alpha_stronger,
                dims: Dims([0, 0, 0, -1, 0, 0]),
            };
        }
        c.observations.clear();
        swapped_claims.insert_claim(c).expect("insert claim");
    }
    let swapped_card = MaterialCard::assemble(
        MaterialStateId {
            chemistry: "point-reactor-spert3-doppler-1p5x".into(),
            phase: "solid".into(),
            process: "card-swap-sensitivity-fixture".into(),
            revision: 0,
        },
        swapped_claims,
        Vec::new(),
    )
    .expect("assemble swapped card");

    let (mut swap_sys, swap_ports, dt_swap, seed_swap) =
        lower_fsim(long_hold_src.as_bytes(), &root, Some(swapped_card));
    let _ = run_samples(&mut swap_sys, &swap_ports, seed_swap, 200.0, dt_swap);
    let swap_samples = run_samples(&mut swap_sys, &swap_ports, seed_swap, 120_000.0, 5.0);
    let swap_end = *swap_samples.last().expect("swapped final sample");

    let t_ss_swap = params.t_ref_k - rho_ext_hold / alpha_stronger;
    let p_ss_swap = g_th * (t_ss_swap - t_c);
    assert!(
        swap_end.temp_k < base_end.temp_k && swap_end.p_heat_w < base_end.p_heat_w,
        "stronger negative Doppler must lower equilibrium T and P"
    );
    let t_rel_swap = (swap_end.temp_k - t_ss_swap).abs() / t_ss_swap;
    let p_rel_swap = (swap_end.p_heat_w - p_ss_swap).abs() / p_ss_swap;
    assert!(
        t_rel_swap <= 1.0e-6,
        "swapped-card T_f,ss rel_err={t_rel_swap:.3e} > 1e-6: got={:.8} expected={t_ss_swap:.8}",
        swap_end.temp_k
    );
    assert!(
        p_rel_swap <= 1.0e-6,
        "swapped-card P_ss rel_err={p_rel_swap:.3e} > 1e-6: got={:.8} expected={p_ss_swap:.8}",
        swap_end.p_heat_w
    );
    let expected_dp = p_ss_swap - p_ss_base;
    let got_dp = swap_end.p_heat_w - base_end.p_heat_w;
    assert!(
        (got_dp - expected_dp).abs() / expected_dp.abs() <= 1.0e-5,
        "card-swap delta-P mismatch: got={got_dp:.6} W expected={expected_dp:.6} W"
    );
}
