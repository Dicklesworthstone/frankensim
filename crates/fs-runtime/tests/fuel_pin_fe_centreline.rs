//! Integration and P1 order-2 convergence tests for finite-element nuclear fuel pin
//! lowering (`part:(solid, {thermal, nuclear}, finite_element)` -> `PointReactor` +
//! `ConductionBody` with `PatchPort::Volume("fission")` and `PatchPort::Mean("outer")`,
//! bead `frankensim-rc-1109-root-3gc12.11.21.7`).

#![cfg(all(feature = "nuclear-slices", feature = "conduction-slices"))]
#![deny(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::{PackCatalog, admit_assembly_source};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, NormalizedMaterialCardPack,
    PropertyClaim, PropertyValue,
};
use fs_qty::Dims;
use fs_scenario::assembly::draft::StepPolicy;
use fs_system::lowering::owners::register_owner_defaults;
use fs_system::{LoweredSystem, LoweringError, LoweringRegistry};

const FSIM_REL: &str = "examples/assemblies/fuel_pin_fe_centreline.fsim";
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

fn find_param(lowered: &LoweredSystem, name: &str) -> f64 {
    for c in &lowered.receipt.components {
        if let Some(p) = c.parameter_sources.iter().find(|p| p.parameter == name) {
            return p.value;
        }
    }
    panic!("missing receipt parameter `{name}`");
}

fn lower_fe_pin(
    fsim_bytes: &[u8],
    root: &Path,
    override_uo2: Option<MaterialCard>,
    override_spert: Option<MaterialCard>,
) -> Result<(LoweredSystem, f64, u64), LoweringError> {
    let uo2_bytes = fs::read(root.join(UO2_PACK_REL)).expect("read uo2 pack");
    let spert_bytes = fs::read(root.join(SPERT_PACK_REL)).expect("read spert pack");
    let iface_bytes = fs::read(root.join(IFACE_PACK_REL)).expect("read iface pack");
    let catalog = PackCatalog::from_raw_bytes(&[&uo2_bytes, &spert_bytes, &iface_bytes])
        .unwrap_or_else(|e| panic!("pack catalog failed: {}", e.what));
    let mut admitted = admit_assembly_source(fsim_bytes, &catalog)
        .unwrap_or_else(|e| panic!("admit failed: {}: {}", e.code, e.what));

    let draft = if override_uo2.is_some() || override_spert.is_some() {
        let mut input = admitted.draft.input().clone();
        if let Some(card) = override_uo2 {
            let h = admitted.card_store.insert_material(card);
            let pin = input.parts.iter_mut().find(|p| p.name == "pin").unwrap();
            pin.materials[0].card = h;
        }
        if let Some(card) = override_spert {
            let h = admitted.card_store.insert_material(card);
            let pin = input.parts.iter_mut().find(|p| p.name == "pin").unwrap();
            pin.nuclear_data.as_mut().unwrap().card = h;
        }
        let scenario = fs_scenario::Scenario::new(
            &input.name,
            admitted.seed,
            input.environment.base.clone(),
        );
        fs_scenario::assembly::draft::DraftAssembly::admit(input, &scenario)
            .expect("re-admit modified draft")
    } else {
        admitted.draft.clone()
    };

    let mut reg = LoweringRegistry::with_kernel_defaults().with_precision(admitted.precision);
    register_owner_defaults(&mut reg);
    let lowered = reg.lower(&draft, &admitted.card_store)?;
    let StepPolicy::Fixed { dt } = draft.input().time_plan.step_policy else {
        panic!("expected fixed step policy");
    };
    Ok((lowered, dt.value, admitted.seed))
}

fn step_to(lowered: &mut LoweredSystem, seed: u64, end_s: f64, dt_s: f64) {
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 2107,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        while lowered.system.time_s() + 1.0e-12 < end_s {
            let next = (lowered.system.time_s() + dt_s).min(end_s);
            lowered
                .system
                .step_toward(next, dt_s, &cx)
                .expect("FE nuclear step accepted");
        }
    });
}

fn make_constant_k_uo2_card(root: &Path, k_w_m_k: f64) -> MaterialCard {
    let uo2_bytes = fs::read(root.join(UO2_PACK_REL)).expect("read uo2");
    let uo2 = NormalizedMaterialCardPack::from_bytes(&uo2_bytes)
        .expect("decode uo2")
        .card()
        .clone();
    let mut claims = ClaimSet::new();
    let cond_dims = Dims([1, 1, -3, -1, 0, 0]);
    for (_, claim) in uo2.claims().claims_ordered() {
        let mut c: PropertyClaim = claim.clone();
        c.observations.clear();
        if c.key.name() == "thermal_conductivity" {
            c.value = PropertyValue::Scalar {
                value: k_w_m_k,
                dims: cond_dims,
            };
            c.interpolation = InterpolationPolicy::ConstantWithinValidity;
        }
        claims.insert_claim(c).expect("insert claim");
    }
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "uo2-constant-k-benchmark".into(),
            phase: "solid".into(),
            process: "analytic-order2-fixture".into(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .expect("assemble constant-k card")
}

fn make_zero_feedback_spert_card(root: &Path) -> MaterialCard {
    let bytes = fs::read(root.join(SPERT_PACK_REL)).expect("read spert");
    let card = NormalizedMaterialCardPack::from_bytes(&bytes)
        .expect("decode spert")
        .card()
        .clone();
    let mut claims = ClaimSet::new();
    for (_, claim) in card.claims().claims_ordered() {
        let mut c: PropertyClaim = claim.clone();
        if c.key.name() == "fuel_temperature_reactivity_coefficient_linear" {
            c.value = PropertyValue::Scalar {
                value: 0.0,
                dims: Dims([0, 0, 0, -1, 0, 0]),
            };
        }
        c.observations.clear();
        claims.insert_claim(c).expect("insert claim");
    }
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "spert3-zero-feedback-steady-power".into(),
            phase: "solid".into(),
            process: "analytic-order2-fixture".into(),
            revision: 0,
        },
        claims,
        Vec::new(),
    )
    .expect("assemble zero-feedback card")
}

#[test]
fn fuel_pin_fe_gallery_nonlinear_fink2000_profile_ledger_and_refusals() {
    let root = repo_root();
    let src = fs::read_to_string(root.join(FSIM_REL)).expect("read fuel_pin_fe_centreline.fsim");
    let (mut lowered, dt_s, seed) =
        lower_fe_pin(src.as_bytes(), &root, None, None).expect("lower FE UO2 pin");
    assert_eq!(
        lowered.receipt.components[0].created_nodes,
        vec!["pin.conduction", "pin.reactor"]
    );
    // h_target = 0.0007 m -> nr = 6, O-grid m = 3 -> stride = 12*9 + 12 + 1 = 121 (242 verts, 648 tets).
    assert_eq!(find_param(&lowered, "fe.radial_rings"), 6.0);
    assert_eq!(find_param(&lowered, "fe.angular_sectors"), 24.0);
    assert_eq!(find_param(&lowered, "fe.vertex_count"), 242.0);
    assert_eq!(find_param(&lowered, "fe.tet_count"), 648.0);
    assert_eq!(find_param(&lowered, "fe.centreline_vertex_index"), 0.0);

    step_to(&mut lowered, seed, 20.0, dt_s);

    let fe_node = *lowered.node_map.get("pin.conduction").expect("pin.conduction");
    let reactor_node = *lowered.node_map.get("pin.reactor").expect("pin.reactor");
    let fe_outer = lowered.system.port(fe_node, "outer").expect("outer port");
    let fe_fission = lowered.system.port(fe_node, "fission").expect("fission port");
    let reactor_heat = lowered.system.port(reactor_node, "heat").expect("reactor heat");

    let field = lowered
        .system
        .state::<Vec<f64>>(fe_node)
        .expect("nodal temperature field");
    let stride = 12 * 3 * 3 + 4 * 3 + 1;
    let t_centre = 0.5 * (field[0] + field[stride]);
    let t_mean = lowered.system.last_output(fe_fission)[0];
    let t_surf = lowered.system.last_output(fe_outer)[0];
    let p_th = -lowered.system.last_output(reactor_heat)[0];

    // Strict physical radial ordering emerges from uniform volumetric fission heating.
    assert!(
        t_centre > t_mean && t_mean > t_surf && t_surf > 573.15,
        "expected T_centre > T_mean > T_surf > T_coolant, got {t_centre:.2} > {t_mean:.2} > {t_surf:.2} > 573.15"
    );
    let dt_radial = t_centre - t_surf;
    // With Fink 2000 k_95(T) ~ 4.4..4.8 W/(m*K) and q' = p_th / 0.10, q'/(4*pi*k) is ~100..250 K.
    let q_prime = p_th / 0.10;
    let approx_dt = q_prime / (4.0 * core::f64::consts::PI * 4.6);
    assert!(
        dt_radial > 80.0 && (dt_radial - approx_dt).abs() / approx_dt < 0.25,
        "unexpected nonlinear radial rise dt_radial={dt_radial:.2} K vs approx={approx_dt:.2} K (p_th={p_th:.1} W)"
    );

    let init_delayed_j = find_param(&lowered, "nuclear.initial_delayed_energy_total_j");
    let res = lowered.system.ledger().energy_residual_j();
    assert!(
        res.is_finite() && res.abs() / (init_delayed_j + 1.0) < 1.0e-12,
        "FE nuclear pin ledger residual too large: {res:.3e}"
    );

    // Named refusals: non-cylinder geometry, order != 1, and h_target exceeding MAX_RADIAL_RINGS.
    let bad_geom = src.replace("(cylinder 0.004096m 0.1m)", "(box 0.01m 0.01m 0.1m)");
    let err_g = lower_fe_pin(bad_geom.as_bytes(), &root, None, None)
        .err()
        .expect("box FE nuclear pin must refuse");
    assert!(matches!(err_g, LoweringError::Invalid { detail, .. } if detail.contains("Cylinder")));

    let bad_order = src.replace(
        "(finite-element :order 1 :h-target 0.0007m)",
        "(finite-element :order 2 :h-target 0.0007m)",
    );
    let err_o = lower_fe_pin(bad_order.as_bytes(), &root, None, None)
        .err()
        .expect("order-2 FE nuclear pin must refuse");
    assert!(matches!(err_o, LoweringError::Invalid { detail, .. } if detail.contains("order 1")));

    let bad_h = src.replace(
        "(finite-element :order 1 :h-target 0.0007m)",
        "(finite-element :order 1 :h-target 0.00001m)",
    );
    let err_h = lower_fe_pin(bad_h.as_bytes(), &root, None, None)
        .err()
        .expect("excessive mesh density must refuse");
    assert!(
        matches!(err_h, LoweringError::Invalid { detail, .. } if detail.contains("MAX_RADIAL_RINGS"))
    );
}

#[test]
fn steady_centre_to_surface_rise_matches_q_prime_over_4_pi_k_at_order_2() {
    let root = repo_root();
    let k_const = 5.0_f64;
    let radius_m = 0.004_096_f64;
    let height_m = 0.10_f64;
    let p_w = 1_000.0_f64;
    let q_prime = p_w / height_m;
    let dt_exact = q_prime / (4.0 * core::f64::consts::PI * k_const);
    let dt_mean_exact = q_prime / (8.0 * core::f64::consts::PI * k_const);

    let const_k_uo2 = make_constant_k_uo2_card(&root, k_const);
    let zero_fb_spert = make_zero_feedback_spert_card(&root);
    let base_src = fs::read_to_string(root.join(FSIM_REL))
        .expect("read fsim")
        .replace(":fission-power 1500W", ":fission-power 1000W")
        .replace("0.0022244776901868107", "0")
        .replace(":after 0.000975", ":after 0");

    let mut errs_centre = Vec::new();
    let mut errs_mean = Vec::new();
    for nr in [4usize, 8, 16] {
        #[allow(clippy::cast_precision_loss)]
        let h_target = radius_m / (nr as f64);
        let mesh_src = base_src.replace(
            "(finite-element :order 1 :h-target 0.0007m)",
            &format!("(finite-element :order 1 :h-target {h_target:.12}m)"),
        );
        let (mut lowered, _, seed) = lower_fe_pin(
            mesh_src.as_bytes(),
            &root,
            Some(const_k_uo2.clone()),
            Some(zero_fb_spert.clone()),
        )
        .expect("lower constant-k FE pin");
        #[allow(clippy::cast_precision_loss)]
        {
            assert_eq!(find_param(&lowered, "fe.radial_rings"), nr as f64);
            assert_eq!(find_param(&lowered, "fe.angular_sectors"), (4 * nr) as f64);
        }

        // Radial diffusion time constant tau_r = R^2 / (alpha * j_{0,1}^2) ~= 1.75 s;
        // stepping to 60 s (> 34 tau_r) extinguishes the temporal transient below 1e-12.
        step_to(&mut lowered, seed, 60.0, 2.0);

        let fe_node = *lowered.node_map.get("pin.conduction").expect("pin.conduction");
        let reactor_node = *lowered.node_map.get("pin.reactor").expect("pin.reactor");
        let fe_outer = lowered.system.port(fe_node, "outer").expect("outer");
        let fe_fission = lowered.system.port(fe_node, "fission").expect("fission");
        let reactor_heat = lowered.system.port(reactor_node, "heat").expect("heat");

        let p_th = -lowered.system.last_output(reactor_heat)[0];
        assert!(
            ((p_th - p_w) / p_w).abs() < 1.0e-10,
            "zero-feedback equilibrium reactor power should hold at {p_w} W, got {p_th}"
        );
        let field = lowered
            .system
            .state::<Vec<f64>>(fe_node)
            .expect("nodal field");
        let m = nr / 2;
        let stride = 12 * m * m + 4 * m + 1;
        let t_centre = 0.5 * (field[0] + field[stride]);
        let t_surf = lowered.system.last_output(fe_outer)[0];
        let t_mean = lowered.system.last_output(fe_fission)[0];

        let e_c = ((t_centre - t_surf) - dt_exact).abs() / dt_exact;
        let e_m = ((t_mean - t_surf) - dt_mean_exact).abs() / dt_mean_exact;
        eprintln!(
            "FE_PIN nr={nr:<2} dt_c={:.6} (exact={dt_exact:.6}) rel_c={e_c:.6e}  dt_m={:.6} rel_m={e_m:.6e}",
            t_centre - t_surf,
            t_mean - t_surf
        );
        errs_centre.push(e_c);
        errs_mean.push(e_m);
    }

    let order_c_1 = (errs_centre[0] / errs_centre[1]).log2();
    let order_c_2 = (errs_centre[1] / errs_centre[2]).log2();
    let order_m_2 = (errs_mean[1] / errs_mean[2]).log2();
    eprintln!(
        "FE_PIN_ORDERS centre=[{order_c_1:.4}, {order_c_2:.4}] mean_fine={order_m_2:.4}"
    );
    assert!(
        errs_centre[2] < errs_centre[1] && errs_centre[1] < errs_centre[0],
        "expected monotone P1 convergence: {errs_centre:?}"
    );
    assert!(
        order_c_1 >= 1.85 && order_c_2 >= 1.90,
        "expected second-order P1 convergence on q'/(4*pi*k), got orders [{order_c_1:.4}, {order_c_2:.4}] (errs={errs_centre:?})"
    );
    assert!(
        order_m_2 >= 1.90,
        "expected second-order P1 convergence on q'/(8*pi*k) mean rise, got {order_m_2:.4}"
    );
    assert!(
        errs_centre[2] < 5.0e-3,
        "fine mesh (nr=16) centreline rise rel_err={:.3e} >= 0.5%",
        errs_centre[2]
    );
}
