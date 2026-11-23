//! Verification battery for commercial kitchen electromagnetic components (`KM3.1`):
//! - [`InductionCoilComponent`]: G0 energy closure (`< 1e-11`), `fs_ports`
//!   conformance, G1 analytical semi-infinite/finite slab skin-depth Joule
//!   power (`< 1%`), cast iron & tri-ply SS 84–90% net electrical-to-pan
//!   coupling, pure aluminum & 25 mm pan-lift & undersized & Curie-point
//!   safety cutouts (`0 W` within `< 0.2 s`), coil over-temperature derating,
//!   and content-hash eddy-map cache reuse/invalidation.
//! - [`DielectricHeating1dComponent`]: G0 energy closure (`< 1e-11`), `fs_ports`
//!   conformance, G1 analytical 1D layered dielectric reflection/absorption
//!   (`PlanarDielectricLayers` + `DebyeWithOhmic` vs closed-form Fresnel and
//!   Lambert-Beer `< 1%`), frozen-slab microwave thawing thermal runaway
//!   (`> 15x` thawed-surface vs frozen-core volumetric power), continuous
//!   inverter vs pulsed magnetron duty-cycle gradient comparison, and mandatory
//!   `EdgeFocusRefusal` when `L_edge / D_p < 4.0`.

use core::f64::consts::PI;
use core::ops::ControlFlow;
use std::sync::Mutex;

use fs_em::dielectric_component::{
    AttenuationModel, DielectricCellSpec, DielectricHeating1dComponent, DielectricHeating1dConfig,
    DielectricHeating1dState, DielectricHeatingError, DielectricLayerProperties,
    FoodDielectricComposition, LayerDielectricSpec, MICROWAVE_915_MHZ_HZ, MICROWAVE_2450_MHZ_HZ,
    PowerModulationMode, SPEED_OF_LIGHT_M_PER_S, attenuation_and_penetration_depth,
    evaluate_1d_dielectric_stack,
};
use fs_em::induction_component::{
    CookwareBaseSpec, InductionCoilComponent, InductionCoilConfig, InductionCoilError,
    InductionCoilState, InductionDiagnosticStatus, MU_0_H_PER_M, finite_slab_surface_impedance_ohm,
    multilayer_surface_impedance_ohm, semi_infinite_slab_joule_power_w_m2, skin_depth_m,
};
use fs_exec::{Cancelled, Cx, Reduce, TileKernel, TilePlan, TilePool};
use fs_math::{c64::C64, det};
use fs_ports::component::conformance::{Case, Observed, check_component};
use fs_ports::component::{Component, Proposal};

struct Slot<T>(Option<T>);

impl<T: Send> Reduce for Slot<T> {
    fn identity() -> Self {
        Self(None)
    }

    fn merge(self, other: Self) -> Self {
        Self(self.0.or(other.0))
    }
}

struct OneShotKernel<F, R> {
    func: Mutex<Option<F>>,
    _marker: core::marker::PhantomData<fn() -> R>,
}

impl<F, R> TileKernel for OneShotKernel<F, R>
where
    F: FnOnce(&Cx<'_>) -> R + Send,
    R: Send + 'static,
{
    type Out = Slot<R>;

    fn tiles(&self) -> TilePlan {
        TilePlan::new("km31-test-cx", 1)
    }

    fn run(&self, _tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        if let Err(c) = cx.checkpoint() {
            return ControlFlow::Break(c);
        }
        let f = self
            .func
            .lock()
            .expect("single-tile test mutex")
            .take()
            .expect("single tile runs once");
        ControlFlow::Continue(Slot(Some(f(cx))))
    }
}

fn with_cx<R: Send + 'static>(f: impl FnOnce(&Cx<'_>) -> R + Send) -> R {
    let pool = TilePool::for_host(1, 42);
    let kernel = OneShotKernel {
        func: Mutex::new(Some(f)),
        _marker: core::marker::PhantomData,
    };
    pool.run(&kernel)
        .expect("single-tile test pool succeeds")
        .0
        .expect("single tile produced output")
}

#[test]
fn induction_g0_energy_balance_conformance_and_state_codec() {
    let config = InductionCoilConfig::commercial_3500w(CookwareBaseSpec::cast_iron(0.22), 4);
    let comp = InductionCoilComponent::new(config).unwrap();

    // Literal StateIdentityCharterV2 must be declared and state codec must round-trip.
    let charter = InductionCoilComponent::STATE_CHARTER.expect("literal STATE_CHARTER");
    assert_eq!(charter.codec_version, 1);
    let mut id_a = Vec::new();
    let mut id_b = Vec::new();
    comp.identity_words(&mut id_a);
    comp.identity_words(&mut id_b);
    assert!(!id_a.is_empty());
    assert_eq!(id_a, id_b);

    let state = InductionCoilState::new(300.0);
    let stale = InductionCoilState {
        coil_temp_k: 345.0,
        fault_elapsed_s: 0.02,
        status: InductionDiagnosticStatus::DeratedOverTemp,
        last_pan_power_w: 1234.0,
        last_ambient_loss_w: 99.0,
        last_skin_depth_m: 0.001,
        last_reflected_resistance_ohm: 0.9,
        last_coupling_efficiency: 0.85,
    };

    // Inputs: [V_rms, P_cmd, freq_hz, gap_m, T_pan[0..4], T_amb]
    let inputs = [
        240.0, 3_500.0, 25_000.0, 0.004, 340.0, 350.0, 355.0, 345.0, 298.15,
    ];
    let dt_s = 0.25;

    let observed = with_cx(|cx| {
        check_component(
            &comp,
            &Case {
                state: &state,
                stale: &stale,
                dt_s,
                inputs: &inputs,
            },
            cx,
        )
    })
    .expect("InductionCoilComponent must pass full fs_ports conformance");

    let Observed::Stepped {
        receipt,
        audit,
        outputs,
    } = observed
    else {
        panic!("expected Stepped proposal");
    };

    // Explicit G0 energy balance: P_elec * dt == (sum(Q_pan) + Q_amb) * dt + dE_coil (< 1e-11).
    let p_elec = inputs[0] * outputs[0];
    let q_pan_total: f64 = outputs[1..5].iter().map(|&q| -q).sum();
    let q_amb = -outputs[5];
    let imbalance_j =
        (dt_s * p_elec - (dt_s * (q_pan_total + q_amb) + receipt.stored_change_j)).abs();
    assert!(
        imbalance_j < 1.0e-11 * (dt_s * p_elec),
        "G0 induction energy imbalance {imbalance_j:e} J exceeds 1e-11 relative bound (audit={audit:?})"
    );
    assert!(receipt.entropy_generated_j_per_k > 0.0);

    // State encode/decode round-trip after stepping.
    let mut next = stale;
    let mut out = vec![0.0; 7];
    with_cx(|cx| comp.propose(&state, dt_s, &inputs, &mut next, &mut out, cx)).unwrap();
    let mut words = Vec::new();
    assert!(comp.encode_state(&next, &mut words));
    assert_eq!(comp.decode_state(&words), Some(next));
    assert_eq!(comp.decode_state(&words[..words.len() - 1]), None);
}

#[test]
fn induction_g1_analytical_semi_infinite_and_finite_slab_skin_depth_joule_power() {
    // Semi-infinite ferromagnetic steel/cast-iron slab analytical oracle:
    //   delta = sqrt(2 / (omega * mu_0 * mu_r * sigma))
    //   R_s   = sqrt(omega * mu_0 * mu_r / (2 * sigma)) = 1 / (sigma * delta)
    //   P''   = 0.5 * R_s * |H_0|^2
    let h0_peak = 3_200.0; // A/m
    let mu_r = 120.0;
    let sigma = 1.1e6; // S/m

    for freq_hz in [20_000.0, 25_000.0, 50_000.0, 100_000.0] {
        let omega = 2.0 * PI * freq_hz;
        let mu = MU_0_H_PER_M * mu_r;
        let expected_delta = det::sqrt(2.0 / (omega * mu * sigma));
        let expected_rs = det::sqrt((omega * mu) / (2.0 * sigma));
        let expected_power = 0.5 * expected_rs * h0_peak * h0_peak;

        let actual_delta = skin_depth_m(freq_hz, mu_r, sigma).unwrap();
        let actual_power =
            semi_infinite_slab_joule_power_w_m2(h0_peak, freq_hz, mu_r, sigma).unwrap();
        assert!((actual_delta / expected_delta - 1.0).abs() < 1.0e-12);
        assert!((actual_power / expected_power - 1.0).abs() < 1.0e-12);

        // Thick finite slab (t = 12 * delta) must match semi-infinite slab to < 0.01% (<< 1%).
        let z_thick =
            finite_slab_surface_impedance_ohm(freq_hz, mu_r, sigma, 12.0 * expected_delta).unwrap();
        let power_thick = 0.5 * z_thick.re * h0_peak * h0_peak;
        assert!(
            (power_thick / expected_power - 1.0).abs() < 1.0e-4,
            "thick finite slab deviated from semi-infinite analytical Joule power at {freq_hz} Hz"
        );
        assert!(
            (z_thick.im / expected_rs - 1.0).abs() < 1.0e-4,
            "semi-infinite surface reactance X_s must equal R_s"
        );

        // Thin non-magnetic foil (t = 1e-5 * delta) must recover exact DC sheet resistance 1/(sigma*t).
        let t_thin = 1.0e-5 * expected_delta;
        let z_thin = finite_slab_surface_impedance_ohm(freq_hz, mu_r, sigma, t_thin).unwrap();
        let r_dc_sheet = 1.0 / (sigma * t_thin);
        assert!((z_thin.re / r_dc_sheet - 1.0).abs() < 1.0e-6);
    }

    // Multilayer cast iron (single layer) matches finite_slab_surface_impedance_ohm identically.
    let ci = CookwareBaseSpec::cast_iron(0.22);
    let (z_multi, delta, sig, mu) =
        multilayer_surface_impedance_ohm(&ci.layers, 25_000.0, 1_500.0, 350.0).unwrap();
    let z_single =
        finite_slab_surface_impedance_ohm(25_000.0, mu, sig, ci.layers[0].thickness_m).unwrap();
    assert!((z_multi.re - z_single.re).abs() < 1.0e-14);
    assert!((z_multi.im - z_single.im).abs() < 1.0e-14);
    assert!((delta - skin_depth_m(25_000.0, mu, sig).unwrap()).abs() < 1.0e-15);
}

#[test]
#[allow(clippy::too_many_lines)]
fn induction_cookware_coupling_safety_cutouts_curie_derating_and_cache() {
    let dt_s = 0.10; // >= 0.05 s cutout_response_s (< 0.2 s)

    // 1. Cast iron skillet: 84-90% net electrical-to-pan coupling, Nominal status.
    let cast_iron = InductionCoilComponent::new(InductionCoilConfig::commercial_3500w(
        CookwareBaseSpec::cast_iron(0.22),
        4,
    ))
    .unwrap();
    let state0 = InductionCoilState::new(300.0);
    let inputs_nominal = [
        240.0, 3_500.0, 25_000.0, 0.004, 350.0, 350.0, 350.0, 350.0, 298.15,
    ];
    let mut state_ci = state0.clone();
    let mut out_ci = vec![0.0; 7];
    with_cx(|cx| {
        cast_iron.propose(
            &state0,
            dt_s,
            &inputs_nominal,
            &mut state_ci,
            &mut out_ci,
            cx,
        )
    })
    .unwrap();
    assert_eq!(state_ci.status, InductionDiagnosticStatus::Nominal);
    assert!(
        (0.84..=0.90).contains(&state_ci.last_coupling_efficiency),
        "cast iron net electrical-to-pan coupling {:.2}% outside 84-90%",
        100.0 * state_ci.last_coupling_efficiency
    );
    assert!(state_ci.last_pan_power_w > 2_900.0);

    // Cache reuse test: second step at nearly identical temperature (within delta_tol = 5%)
    // hits the content-hash cache without recomputing the 2D PlanarEddy map!
    assert_eq!(cast_iron.cache_misses(), 1);
    assert_eq!(cast_iron.cache_hits(), 0);
    let hash_first = cast_iron.last_map_hash().expect("map cached");
    let inputs_near = [
        240.0, 3_500.0, 25_000.0, 0.004, 351.0, 351.0, 351.0, 351.0, 298.15,
    ];
    let mut state_ci2 = state0.clone();
    with_cx(|cx| {
        cast_iron.propose(
            &state_ci,
            dt_s,
            &inputs_near,
            &mut state_ci2,
            &mut out_ci,
            cx,
        )
    })
    .unwrap();
    assert_eq!(
        cast_iron.cache_misses(),
        1,
        "within delta_tol must reuse cached map"
    );
    assert_eq!(cast_iron.cache_hits(), 1);
    assert_eq!(cast_iron.last_map_hash(), Some(hash_first));

    // Large temperature shift changing (sigma, mu) beyond delta_tol triggers recomputation.
    let inputs_hot = [
        240.0, 3_500.0, 25_000.0, 0.004, 780.0, 780.0, 780.0, 780.0, 298.15,
    ];
    with_cx(|cx| {
        cast_iron.propose(
            &state_ci2,
            dt_s,
            &inputs_hot,
            &mut state_ci,
            &mut out_ci,
            cx,
        )
    })
    .unwrap();
    assert_eq!(
        cast_iron.cache_misses(),
        2,
        "large (sigma, mu) shift must invalidate cache and recompute map"
    );
    assert_ne!(cast_iron.last_map_hash(), Some(hash_first));

    // 2. Tri-ply stainless cookware: 84-90% net electrical-to-pan coupling.
    let tri_ply = InductionCoilComponent::new(InductionCoilConfig::commercial_3500w(
        CookwareBaseSpec::tri_ply_stainless(0.22),
        4,
    ))
    .unwrap();
    let mut state_tp = state0.clone();
    let mut out_tp = vec![0.0; 7];
    with_cx(|cx| {
        tri_ply.propose(
            &state0,
            dt_s,
            &inputs_nominal,
            &mut state_tp,
            &mut out_tp,
            cx,
        )
    })
    .unwrap();
    assert_eq!(state_tp.status, InductionDiagnosticStatus::Nominal);
    assert!(
        (0.84..=0.90).contains(&state_tp.last_coupling_efficiency),
        "tri-ply SS net electrical-to-pan coupling {:.2}% outside 84-90%",
        100.0 * state_tp.last_coupling_efficiency
    );

    // 3. Pure aluminum pan: deterministically trips low-impedance cutout -> 0 W within < 0.2 s!
    let aluminum = InductionCoilComponent::new(InductionCoilConfig::commercial_3500w(
        CookwareBaseSpec::pure_aluminum(0.22),
        4,
    ))
    .unwrap();
    let mut state_al = state0.clone();
    let mut out_al = vec![0.0; 7];
    with_cx(|cx| {
        aluminum.propose(
            &state0,
            dt_s,
            &inputs_nominal,
            &mut state_al,
            &mut out_al,
            cx,
        )
    })
    .unwrap();
    assert_eq!(
        state_al.status,
        InductionDiagnosticStatus::CutoutLowImpedance
    );
    assert!(state_al.status.is_cutout());
    assert_eq!(state_al.last_pan_power_w.to_bits(), 0.0_f64.to_bits());
    assert_eq!(out_al[0].to_bits(), 0.0_f64.to_bits()); // 0 A bus draw
    assert!(out_al[1..5].iter().all(|&q| q == 0.0));

    // 4. Lifted cast iron pan (gap = 25 mm > 20 mm): trips pan-lift cutout -> 0 W within < 0.2 s!
    let inputs_lifted = [
        240.0, 3_500.0, 25_000.0, 0.025, 350.0, 350.0, 350.0, 350.0, 298.15,
    ];
    let mut state_lift = state0.clone();
    let mut out_lift = vec![0.0; 7];
    with_cx(|cx| {
        cast_iron.propose(
            &state0,
            dt_s,
            &inputs_lifted,
            &mut state_lift,
            &mut out_lift,
            cx,
        )
    })
    .unwrap();
    assert_eq!(state_lift.status, InductionDiagnosticStatus::CutoutPanLift);
    assert_eq!(state_lift.last_pan_power_w.to_bits(), 0.0_f64.to_bits());
    assert_eq!(out_lift[0].to_bits(), 0.0_f64.to_bits());

    // 5. Undersized pan (D_pan = 0.07 m < D_min = 0.10 m): trips small-object cutout -> 0 W!
    let tiny_pan = InductionCoilComponent::new(InductionCoilConfig::commercial_3500w(
        CookwareBaseSpec::cast_iron(0.07),
        4,
    ))
    .unwrap();
    let mut state_tiny = state0.clone();
    let mut out_tiny = vec![0.0; 7];
    with_cx(|cx| {
        tiny_pan.propose(
            &state0,
            dt_s,
            &inputs_nominal,
            &mut state_tiny,
            &mut out_tiny,
            cx,
        )
    })
    .unwrap();
    assert_eq!(
        state_tiny.status,
        InductionDiagnosticStatus::CutoutUndersizedPan
    );
    assert_eq!(state_tiny.last_pan_power_w.to_bits(), 0.0_f64.to_bits());

    // 6. Ferromagnetic Curie-point collapse (T_pan = 1100 K > T_C = 1043 K):
    //    permeability collapses to 1.0, skin depth jumps > 5x, cutout trips!
    let inputs_curie = [
        240.0, 3_500.0, 25_000.0, 0.004, 1_100.0, 1_100.0, 1_100.0, 1_100.0, 298.15,
    ];
    let mut state_curie = state0.clone();
    let mut out_curie = vec![0.0; 7];
    with_cx(|cx| {
        cast_iron.propose(
            &state0,
            dt_s,
            &inputs_curie,
            &mut state_curie,
            &mut out_curie,
            cx,
        )
    })
    .unwrap();
    assert_eq!(
        state_curie.status,
        InductionDiagnosticStatus::CutoutCurieLoss
    );
    assert!(
        state_curie.last_skin_depth_m > 5.0 * state_ci2.last_skin_depth_m,
        "skin depth must jump sharply above Curie temperature"
    );
    assert_eq!(state_curie.last_pan_power_w.to_bits(), 0.0_f64.to_bits());

    // 7. Coil over-temperature linear derating (halfway between 393.15 K and 433.15 K -> ~50% power).
    let hot_coil_state = InductionCoilState::new(413.15);
    let mut state_derated = state0;
    let mut out_derated = vec![0.0; 7];
    with_cx(|cx| {
        cast_iron.propose(
            &hot_coil_state,
            dt_s,
            &inputs_nominal,
            &mut state_derated,
            &mut out_derated,
            cx,
        )
    })
    .unwrap();
    assert_eq!(
        state_derated.status,
        InductionDiagnosticStatus::DeratedOverTemp
    );
    let p_elec_derated = inputs_nominal[0] * out_derated[0];
    assert!(
        (p_elec_derated - 1_750.0).abs() < 1.0,
        "halfway coil over-temp must derate 3500 W command to 1750 W, got {p_elec_derated}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn dielectric_g0_conformance_and_g1_analytical_layered_reflection_absorption() {
    // G1 Analytical Oracle: homogeneous lossy dielectric slab in free space at 2.45 GHz.
    // Independent closed-form Fabry-Perot complex reflection & transmission:
    //   n = sqrt(eps' - i * eps''_total), r01 = (1 - n)/(1 + n),
    //   p = exp(-i * k0 * n * d),
    //   r_tot = r01 * (1 - p^2) / (1 - r01^2 * p^2),
    //   t_tot = (1 - r01^2) * p / (1 - r01^2 * p^2),
    //   R = |r_tot|^2, T = |t_tot|^2, A = 1 - R - T.
    let props = DielectricLayerProperties {
        eps_prime: 52.0,
        eps_double_prime_dipolar: 11.0,
        sigma_ionic_s_m: 0.45,
    };
    let d_slab = 0.025; // 25 mm food slab
    let freq = MICROWAVE_2450_MHZ_HZ;
    let sol_coherent = evaluate_1d_dielectric_stack(
        freq,
        &[d_slab],
        &[props],
        AttenuationModel::CoherentPlaneWave,
    )
    .unwrap();

    let eps_pp_tot = props.total_eps_double_prime(freq);
    let n_c = C64::new(props.eps_prime, -eps_pp_tot).sqrt();
    let k0 = 2.0 * PI * freq / SPEED_OF_LIGHT_M_PER_S;
    let phase = n_c.scale(k0 * d_slab);
    // exp(-i * (a - i*b)) = exp(-b - i*a) = exp(-b) * (cos a - i sin a)
    let atten = det::exp(phase.im); // phase.im < 0
    let (s, c) = det::sin_cos(phase.re);
    let p_prop = C64::new(atten * c, -atten * s);
    let r01 = (C64::ONE - n_c) / (C64::ONE + n_c);
    let p2 = p_prop * p_prop;
    let r01_2 = r01 * r01;
    let denom = C64::ONE - r01_2 * p2;
    let r_tot = r01 * (C64::ONE - p2) / denom;
    let t_tot = (C64::ONE - r01_2) * p_prop / denom;
    let r_analytic = r_tot.norm_sq();
    let t_analytic = t_tot.norm_sq();
    let a_analytic = 1.0 - r_analytic - t_analytic;

    assert!(
        (sol_coherent.reflected_power_fraction - r_analytic).abs() < 1.0e-6,
        "coherent R={} vs analytical {r_analytic}",
        sol_coherent.reflected_power_fraction,
    );
    assert!(
        (sol_coherent.transmitted_power_fraction - t_analytic).abs() < 1.0e-6,
        "coherent T={} vs analytical {t_analytic}",
        sol_coherent.transmitted_power_fraction,
    );
    assert!(
        (sol_coherent.absorbed_power_fraction - a_analytic).abs() < 1.0e-6,
        "coherent A={} vs analytical {a_analytic}",
        sol_coherent.absorbed_power_fraction,
    );

    // Optically thick slab (6 * D_p): coherent plane wave matches Lambert-Beer to < 1%!
    let (_alpha, dp) =
        attenuation_and_penetration_depth(freq, props.eps_prime, eps_pp_tot).unwrap();
    let thick_cells = vec![dp; 6];
    let thick_props = vec![props; 6];
    let sol_coh_thick = evaluate_1d_dielectric_stack(
        freq,
        &thick_cells,
        &thick_props,
        AttenuationModel::CoherentPlaneWave,
    )
    .unwrap();
    let sol_lb_thick = evaluate_1d_dielectric_stack(
        freq,
        &thick_cells,
        &thick_props,
        AttenuationModel::LambertBeer,
    )
    .unwrap();
    assert!(
        (sol_coh_thick.absorbed_power_fraction - sol_lb_thick.absorbed_power_fraction).abs()
            < 0.005,
        "thick-slab coherent A={} vs Lambert-Beer A={}",
        sol_coh_thick.absorbed_power_fraction,
        sol_lb_thick.absorbed_power_fraction
    );
    assert!(
        (sol_coh_thick.reflected_power_fraction - sol_lb_thick.reflected_power_fraction).abs()
            < 0.005
    );

    // G0 + fs_ports conformance + StateIdentityCharterV2 on BOTH Inverter and MagnetronDutyCycle!
    let charter = DielectricHeating1dComponent::STATE_CHARTER.expect("literal STATE_CHARTER");
    assert_eq!(charter.codec_version, 1);

    for modulation in [
        PowerModulationMode::InverterContinuous,
        PowerModulationMode::MagnetronDutyCycle { period_s: 30.0 },
    ] {
        let cfg = DielectricHeating1dConfig {
            rated_power_w: 2_200.0,
            frequency_hz: MICROWAVE_2450_MHZ_HZ,
            magnetron_efficiency: 0.65,
            modulation,
            attenuation_model: AttenuationModel::CoherentPlaneWave,
            tray_length_m: 0.20,
            tray_width_m: 0.20,
            cells: vec![
                DielectricCellSpec {
                    thickness_m: 0.006,
                    dielectric: LayerDielectricSpec::Fixed(props),
                };
                4
            ],
        };
        let comp = DielectricHeating1dComponent::new(cfg).unwrap();
        let state = DielectricHeating1dState::new();
        let stale = DielectricHeating1dState {
            cycle_clock_s: match modulation {
                PowerModulationMode::InverterContinuous => 0.0,
                PowerModulationMode::MagnetronDutyCycle { .. } => 7.5,
            },
            last_duty_fraction: 0.5,
            last_rf_active_fraction: 0.5,
            last_food_power_w: 400.0,
            last_ambient_loss_w: 700.0,
            last_reflected_fraction: 0.3,
            last_transmitted_fraction: 0.05,
            last_effective_dp_m: 0.01,
        };
        // Inputs: [V_rms, P_cmd, duty, T_food[0..4], T_amb]
        let inputs = [208.0, 2_000.0, 0.5, 310.0, 305.0, 300.0, 298.0, 295.0];
        let dt_s = 2.0;

        let observed = with_cx(|cx| {
            check_component(
                &comp,
                &Case {
                    state: &state,
                    stale: &stale,
                    dt_s,
                    inputs: &inputs,
                },
                cx,
            )
        })
        .expect("DielectricHeating1dComponent must pass full fs_ports conformance");

        let Observed::Stepped {
            receipt, outputs, ..
        } = observed
        else {
            panic!("expected Stepped proposal");
        };

        // G0 exact electrical == food + ambient waste heat (< 1e-11).
        let p_elec = inputs[0] * outputs[0];
        let q_food: f64 = outputs[1..5].iter().map(|&q| -q).sum();
        let q_amb = -outputs[5];
        let imbalance = (p_elec - (q_food + q_amb)).abs();
        assert!(
            imbalance < 1.0e-11 * p_elec.max(1.0),
            "G0 microwave energy imbalance {imbalance:e} W exceeds 1e-11"
        );
        assert!(receipt.entropy_generated_j_per_k > 0.0);

        // State codec round-trip.
        let mut next = stale;
        let mut out = vec![0.0; 7];
        with_cx(|cx| comp.propose(&state, dt_s, &inputs, &mut next, &mut out, cx)).unwrap();
        let mut words = Vec::new();
        assert!(comp.encode_state(&next, &mut words));
        assert_eq!(comp.decode_state(&words), Some(next));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn dielectric_frozen_slab_thawing_runaway_and_inverter_vs_magnetron_comparison() {
    // 1. Frozen-slab microwave thawing runaway:
    //    6 cells of 5 mm each (30 mm thick food slab) on a 0.35 m x 0.35 m commercial
    //    gastronorm tray (L_edge = 0.35 m >= 4 * D_p_eff), 2.45 GHz, 1800 W.
    let food = FoodDielectricComposition {
        water_mass_fraction: 0.78,
        salt_mass_fraction: 0.012,
        freezing_temp_k: 271.5,
        mushy_half_width_k: 1.5,
    };
    let n_cells = 6;
    let dz = 0.005;
    let make_comp = |modulation: PowerModulationMode, tray_edge_m: f64| {
        DielectricHeating1dComponent::new(DielectricHeating1dConfig {
            rated_power_w: 2_000.0,
            frequency_hz: MICROWAVE_2450_MHZ_HZ,
            magnetron_efficiency: 0.65,
            modulation,
            attenuation_model: AttenuationModel::CoherentPlaneWave,
            tray_length_m: tray_edge_m,
            tray_width_m: tray_edge_m,
            cells: vec![
                DielectricCellSpec {
                    thickness_m: dz,
                    dielectric: LayerDielectricSpec::FoodComposition(food),
                };
                n_cells
            ],
        })
        .unwrap()
    };

    let comp_thaw = make_comp(PowerModulationMode::InverterContinuous, 0.35);

    // Surface cell thawed (283 K), interior cells still frozen (255 K):
    // thawed surface pocket must absorb > 15x volumetric power vs frozen core!
    let temps_partial_thaw = [283.0, 255.0, 255.0, 255.0, 255.0, 255.0];
    let mut inputs = vec![208.0, 1_800.0, 1.0];
    inputs.extend_from_slice(&temps_partial_thaw);
    inputs.push(295.0);
    let state0 = DielectricHeating1dState::new();
    let mut state_next = state0.clone();
    let mut outputs = vec![0.0; n_cells + 3];
    let prop =
        with_cx(|cx| comp_thaw.propose(&state0, 1.0, &inputs, &mut state_next, &mut outputs, cx))
            .unwrap();
    assert!(matches!(prop, Proposal::Step(_)));
    let q_surface = -outputs[1];
    let q_core = -outputs[4]; // cell index 3 (deep frozen interior)
    assert!(q_core > 0.0 && q_surface > 0.0);
    let runaway_ratio = q_surface / q_core;
    assert!(
        runaway_ratio > 15.0,
        "thawed surface pocket absorbed only {runaway_ratio:.2}x frozen core (expected > 15x runaway)"
    );

    // 2. Compare InverterContinuous vs MagnetronDutyCycle (period = 30 s) at 50% power
    //    for 60 s coupled to a 1D single-portion conductive slab (0.12 m x 0.12 m,
    //    L_edge / D_p ~ 14.6 >= 4.0, k = 0.55 W/(m K), rho*cp = 3.6e6 J/(m^3 K)).
    //    Both deliver the exact same 60-second electrical energy (900 W * 60 s = 54 kJ),
    //    but pulsed 15 s ON / 15 s OFF spikes peak surface temperature higher during ON
    //    and equilibrates during OFF, yielding a measurably distinct peak-vs-core profile.
    let portion_edge_m = 0.12;
    let comp_inv = make_comp(PowerModulationMode::InverterContinuous, portion_edge_m);
    let comp_mag = make_comp(
        PowerModulationMode::MagnetronDutyCycle { period_s: 30.0 },
        portion_edge_m,
    );
    let area = portion_edge_m * portion_edge_m;
    let c_cell = 3.6e6 * area * dz;
    let k_cond = 0.55 * area / dz;

    let run_coupled = |comp: &DielectricHeating1dComponent| -> (Vec<f64>, f64, f64) {
        let mut temps = vec![290.0; n_cells];
        let mut em_state = DielectricHeating1dState::new();
        let mut next_state = em_state.clone();
        let mut out = vec![0.0; n_cells + 3];
        let mut peak_grad = 0.0_f64;
        let mut total_elec_j = 0.0_f64;
        let dt = 1.0;
        for _step in 0..60 {
            let mut inp = vec![208.0, 1_800.0, 0.5];
            inp.extend_from_slice(&temps);
            inp.push(295.0);
            with_cx(|cx| comp.propose(&em_state, dt, &inp, &mut next_state, &mut out, cx)).unwrap();
            total_elec_j += dt * inp[0] * out[0];
            em_state = next_state.clone();

            // Explicit 1D conduction + microwave cell-integrated Watts update.
            let mut next_t = temps.clone();
            for i in 0..n_cells {
                let q_mw = -out[1 + i];
                let q_left = if i > 0 {
                    k_cond * (temps[i - 1] - temps[i])
                } else {
                    0.0
                };
                let q_right = if i + 1 < n_cells {
                    k_cond * (temps[i + 1] - temps[i])
                } else {
                    0.0
                };
                next_t[i] = temps[i] + dt * (q_mw + q_left + q_right) / c_cell;
            }
            temps = next_t;
            peak_grad = peak_grad.max((temps[0] - temps[n_cells - 1]).abs());
        }
        (temps, peak_grad, total_elec_j)
    };

    let (t_inv, peak_grad_inv, elec_inv) = run_coupled(&comp_inv);
    let (t_mag, peak_grad_mag, elec_mag) = run_coupled(&comp_mag);

    // Identical total electrical energy delivered over 2 full 30 s duty cycles.
    assert!((elec_inv - elec_mag).abs() < 1.0e-6);
    assert!((elec_inv - 54_000.0).abs() < 1.0e-6);

    // Distinct peak-vs-core gradient & end-of-cycle thermal equilibration profile.
    assert!(
        (peak_grad_mag - peak_grad_inv).abs() > 0.25,
        "expected measurable peak gradient difference: inverter={peak_grad_inv:.3} K, magnetron={peak_grad_mag:.3} K"
    );
    assert!(
        (t_inv[0] - t_mag[0]).abs() > 0.1,
        "expected distinct final surface temperature after magnetron OFF equilibration: inv={:.3} K, mag={:.3} K",
        t_inv[0],
        t_mag[0]
    );

    // Verify next_event_s aligns on exact magnetron switch edge (15.0 s ON / 15.0 s OFF).
    let mut s_mid = DielectricHeating1dState::new();
    s_mid.cycle_clock_s = 5.0;
    s_mid.last_duty_fraction = 0.5;
    assert_eq!(
        comp_mag.next_event_s(&s_mid).map(f64::to_bits),
        Some(10.0_f64.to_bits())
    );
    s_mid.cycle_clock_s = 20.0;
    assert_eq!(
        comp_mag.next_event_s(&s_mid).map(f64::to_bits),
        Some(10.0_f64.to_bits())
    );
    assert_eq!(comp_inv.next_event_s(&s_mid), None);
}

#[test]
#[allow(clippy::too_many_lines)]
fn planted_negatives_edge_focus_refusal_and_invalid_inputs_rejected() {
    // 1. Mandatory 1D EdgeFocusRefusal when L_edge / D_p == 2.0 < 4.0 (e.g. 915 MHz or small tray).
    let props = DielectricLayerProperties {
        eps_prime: 48.0,
        eps_double_prime_dipolar: 10.0,
        sigma_ionic_s_m: 0.30,
    };
    let freq = MICROWAVE_915_MHZ_HZ;
    let (_alpha, dp) = attenuation_and_penetration_depth(
        freq,
        props.eps_prime,
        props.total_eps_double_prime(freq),
    )
    .unwrap();

    // Small tray with exact L_edge / D_p = 2.0 < 4.0 -> MUST fire EdgeFocusRefusal!
    let small_tray = DielectricHeating1dComponent::new(DielectricHeating1dConfig {
        rated_power_w: 1_500.0,
        frequency_hz: freq,
        magnetron_efficiency: 0.65,
        modulation: PowerModulationMode::InverterContinuous,
        attenuation_model: AttenuationModel::CoherentPlaneWave,
        tray_length_m: 2.0 * dp,
        tray_width_m: 4.5 * dp,
        cells: vec![DielectricCellSpec {
            thickness_m: 0.02,
            dielectric: LayerDielectricSpec::Fixed(props),
        }],
    })
    .unwrap();

    let state = DielectricHeating1dState::new();
    let mut next = state.clone();
    let mut out = vec![0.0; 4];
    let inputs = [208.0, 1_000.0, 1.0, 300.0, 295.0];
    let err = with_cx(|cx| small_tray.propose(&state, 1.0, &inputs, &mut next, &mut out, cx))
        .expect_err("L_edge / D_p = 2.0 < 4.0 MUST trigger EdgeFocusRefusal");
    match err {
        DielectricHeatingError::EdgeFocusRefusal {
            ratio,
            min_required_ratio,
            ..
        } => {
            assert!((ratio - 2.0).abs() < 1.0e-9);
            assert_eq!(min_required_ratio.to_bits(), 4.0_f64.to_bits());
        }
        other => panic!("expected EdgeFocusRefusal, got {other:?}"),
    }

    // Wide tray with L_edge / D_p = 4.5 >= 4.0 succeeds cleanly.
    let wide_tray = DielectricHeating1dComponent::new(DielectricHeating1dConfig {
        rated_power_w: 1_500.0,
        frequency_hz: freq,
        magnetron_efficiency: 0.65,
        modulation: PowerModulationMode::InverterContinuous,
        attenuation_model: AttenuationModel::CoherentPlaneWave,
        tray_length_m: 4.5 * dp,
        tray_width_m: 4.5 * dp,
        cells: vec![DielectricCellSpec {
            thickness_m: 0.02,
            dielectric: LayerDielectricSpec::Fixed(props),
        }],
    })
    .unwrap();
    with_cx(|cx| wide_tray.propose(&state, 1.0, &inputs, &mut next, &mut out, cx))
        .expect("L_edge / D_p = 4.5 >= 4.0 must be admitted");

    // 2. Planted negative dielectric properties (eps' < 1, eps'' < 0, sigma < 0, f <= 0, NaN).
    assert!(matches!(
        DielectricLayerProperties {
            eps_prime: 0.5,
            eps_double_prime_dipolar: 1.0,
            sigma_ionic_s_m: 0.0,
        }
        .validate(),
        Err(DielectricHeatingError::InvalidInput { .. })
    ));
    assert!(matches!(
        DielectricLayerProperties {
            eps_prime: 20.0,
            eps_double_prime_dipolar: -0.1,
            sigma_ionic_s_m: 0.0,
        }
        .validate(),
        Err(DielectricHeatingError::InvalidInput { .. })
    ));
    assert!(matches!(
        attenuation_and_penetration_depth(0.0, 20.0, 5.0),
        Err(DielectricHeatingError::InvalidInput { .. })
    ));
    assert!(matches!(
        attenuation_and_penetration_depth(f64::NAN, 20.0, 5.0),
        Err(DielectricHeatingError::InvalidInput { .. })
    ));

    // Invalid port inputs on DielectricHeating1dComponent (T <= 0, duty > 1, V <= 0, NaN).
    for bad_inputs in [
        [208.0, 1_000.0, 1.0, 0.0, 295.0],
        [208.0, 1_000.0, 1.0, -10.0, 295.0],
        [208.0, 1_000.0, 1.2, 300.0, 295.0],
        [0.0, 1_000.0, 1.0, 300.0, 295.0],
        [208.0, f64::NAN, 1.0, 300.0, 295.0],
    ] {
        assert!(matches!(
            with_cx(|cx| wide_tray.propose(&state, 1.0, &bad_inputs, &mut next, &mut out, cx)),
            Err(DielectricHeatingError::InvalidInput { .. })
        ));
    }

    // 3. Planted negative inputs on InductionCoilComponent (f <= 0, f out of band, gap < 0, T <= 0, NaN).
    let ind = InductionCoilComponent::new(InductionCoilConfig::commercial_3500w(
        CookwareBaseSpec::cast_iron(0.22),
        2,
    ))
    .unwrap();
    let ind_state = InductionCoilState::new(300.0);
    let mut ind_next = ind_state.clone();
    let mut ind_out = vec![0.0; 5];
    for bad in [
        [240.0, 2_000.0, 0.0, 0.004, 350.0, 350.0, 298.0],
        [240.0, 2_000.0, 5_000.0, 0.004, 350.0, 350.0, 298.0],
        [240.0, 2_000.0, 25_000.0, -0.001, 350.0, 350.0, 298.0],
        [240.0, 2_000.0, 25_000.0, 0.004, 0.0, 350.0, 298.0],
        [240.0, 2_000.0, 25_000.0, 0.004, 350.0, 350.0, -5.0],
        [240.0, 2_000.0, f64::NAN, 0.004, 350.0, 350.0, 298.0],
    ] {
        assert!(matches!(
            with_cx(|cx| ind.propose(&ind_state, 0.1, &bad, &mut ind_next, &mut ind_out, cx)),
            Err(InductionCoilError::InvalidInput { .. })
        ));
    }
    assert!(matches!(
        skin_depth_m(-1.0, 100.0, 1.0e6),
        Err(InductionCoilError::InvalidInput { .. })
    ));
}
