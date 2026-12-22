//! Phase E3 canonical contribution gate for `frankensim-ext-solid-life-ladder-gahl`
//! (`e3.solid_life_holdout`):
//! 1. Hand-counted ASTM E1049-85 rainflow counting + Palmgren-Miner with named
//!    mean-stress corrections (`Uncorrected`, `MatchCalibration`, `GoodmanTensionOnly`).
//! 2. Coffin-Manson-Basquin total mechanical strain-life (`StrainLifeCurve`,
//!    `StrainLifeMiner`) with exact inverse round-trip and domain refusal.
//! 3. Multiaxial Findley critical-plane + Mode-I Paris/Walker crack growth
//!    (`ParisLaw`, `ParisCrackGrowth`) matching exact analytical LEFM integral.
//! 4. Bilinear cohesive fracture (`BilinearCohesive`) exact fracture energy `G_c`
//!    closure + post-failure compressive closure contact + Johnson-Cook ductile locus.
//! 5. PO-24 dependency-aware competing failure-mode system reliability
//!    (Fréchet--Hoeffding bounds, Genz bivariate copula verified against Sheppard's
//!    theorem, multivariate Ditlevsen bimodal bounds, unverified independence refusal).
//! 6. Coupon->Component life ladder synthetic recovery and NO-CLAIM boundary
//!    contract tests (ASTM E466/E647 pin and calibration fit cannot promote,
//!    leakage & scope mismatch refused; real blind holdout data = NO-DATA).
//! 7. Conservative internal-state transfer across adaptive remesh with exact
//!    volume integral conservation and bounds preservation.

use std::sync::Arc;

use fs_material::cohesive::BilinearCohesive;
use fs_material::ductile::{
    DuctileDomain, DuctileInitiationLaw, JohnsonCookInitiation, JohnsonCookParameters,
};
use fs_material::fatigue::crack_growth::{
    ConstantGeometryCrack, CrackGrowthError, CrackGrowthLimits, ParisCrackGrowth, ParisDomain,
    ParisLaw, ParisParameters, StressCycle,
};
use fs_material::fatigue::strain_life::{
    CmbParameters, StrainLifeCurve, StrainLifeMeanStress, StrainLifeMiner,
};
use fs_material::fatigue::{
    FatigueError, FatigueScope, MeanStressCorrection, RainflowLimits, RainflowMiner, SnCurve,
    SnPoint,
};
use fs_math::det;
use fs_solid::fatigue::life_ladder::{
    DependencePolicy, FailureModeMarginal, LifeClaimAuthority, LifeClaimContext, LifeEvidenceKind,
    LifeLadderError, LifeObservation, LifeValidationTier, MAX_COMPETING_MODES, RemeshOverlap,
    bivariate_normal_cdf, evaluate_competing_failure_modes, evaluate_life_holdout_ladder,
    transfer_internal_state_conservative,
};

fn demo_scope(label: &str) -> FatigueScope {
    FatigueScope {
        source_reference: format!("synthetic E3 life-ladder calibration ({label}); not measured service life"),
        material: "AISI-4340-QT".into(),
        process: "quenched-tempered-machined".into(),
        surface_and_geometry: "polished-round-coupon-Kt=1.0".into(),
        environment: "lab-air-50pct-RH".into(),
        load_basis: "axial-nominal-stress".into(),
        temperature_k: 295.0,
    }
}

fn demo_claim_context(surface: &str, mode: &str) -> LifeClaimContext {
    LifeClaimContext {
        material: "AISI-4340-QT".into(),
        process: "quenched-tempered-machined".into(),
        surface_and_geometry: surface.into(),
        environment: "lab-air-50pct-RH".into(),
        load_spectrum_id: "SAE-transmission-block-v1".into(),
        failure_mode: mode.into(),
        temperature_k: 295.0,
    }
}

#[test]
fn g0_rainflow_hand_counted_astm_e1049_mean_stress_and_strain_life_cmb() {
    // Classic ASTM E1049-85 Figure 3 hand-counted spectrum: [-2, 1, -3, 5, -1, 3, -4, 4, -2] (x 100 MPa)
    // Hand count:
    //   1 full cycle: [1, -3]? Actually inner closed full cycle is (-1 <-> 3, range = 4, amp = 2, mean = 1)
    //   6 half cycles: (-2->1, amp 1.5), (1->-3, amp 2.0), (-3->5, amp 4.0), (5->-4, amp 4.5), (-4->4, amp 4.0), (4->-2, amp 3.0)
    //   Wait: exact ASTM E1049-85 residue yields 1 full cycle (amp 200 MPa, mean 100 MPa) + 6 half cycles!
    // Synthetic linear-in-log-log S-N curve: N(sigma_a) = 1e6 * (200 MPa / sigma_a)^4
    let sn_points = vec![
        SnPoint { amplitude_pa: 100.0e6, cycles_to_failure: 16.0e6 },
        SnPoint { amplitude_pa: 200.0e6, cycles_to_failure: 1.0e6 },
        SnPoint { amplitude_pa: 500.0e6, cycles_to_failure: 25_600.0 },
        SnPoint { amplitude_pa: 800.0e6, cycles_to_failure: 3_906.25 },
    ];
    let sn = Arc::new(SnCurve::new(demo_scope("E1049-SN"), sn_points, None).unwrap());
    let astm_trace = [-2.0, 1.0, -3.0, 5.0, -1.0, 3.0, -4.0, 4.0, -2.0].map(|v| v * 100.0e6);

    let limits = RainflowLimits {
        maximum_samples: 64,
        maximum_residue: 16,
    };
    let mut unc = RainflowMiner::new(sn.clone(), MeanStressCorrection::Uncorrected, limits).unwrap();
    unc.push_block(&astm_trace, &mut || false).unwrap();
    let sum_unc = unc.finish().unwrap();
    assert_eq!(sum_unc.full_cycles, 1);
    assert_eq!(sum_unc.half_cycles, 6);

    // Exact hand-computed Miner damage for Uncorrected:
    // Full: amp=200 MPa -> 1 / N(200)
    // Half: amps = [150, 200, 400, 450, 400, 300] MPa -> 0.5 / N(a)
    let n_of = |a_mpa: f64| {
        let r = 200.0 / a_mpa;
        let r2 = r * r;
        1.0e6 * r2 * r2
    };
    let expected_dmg = 1.0 / n_of(200.0)
        + 0.5 / n_of(150.0)
        + 0.5 / n_of(200.0)
        + 0.5 / n_of(400.0)
        + 0.5 / n_of(450.0)
        + 0.5 / n_of(400.0)
        + 0.5 / n_of(300.0);
    assert!(
        (sum_unc.miner_damage - expected_dmg).abs() / expected_dmg < 1.0e-12,
        "rainflow Miner damage {:.12e} vs hand-counted {expected_dmg:.12e}",
        sum_unc.miner_damage
    );

    // Named Goodman tensile mean-stress correction MUST strictly increase damage on tensile-mean
    // cycles (sigma_mean > 0) and refuse static overload above S_u!
    let mut goodman = RainflowMiner::new(
        sn.clone(),
        MeanStressCorrection::GoodmanTensionOnly {
            ultimate_strength_pa: 1_200.0e6,
        },
        limits,
    )
    .unwrap();
    goodman.push_block(&astm_trace, &mut || false).unwrap();
    let sum_good = goodman.finish().unwrap();
    assert!(
        sum_good.miner_damage > sum_unc.miner_damage * 1.10,
        "tensile Goodman correction must increase damage vs Uncorrected: good={:e}, unc={:e}",
        sum_good.miner_damage,
        sum_unc.miner_damage
    );

    // Hostile refusal: peak stress exceeding ultimate strength refuses under Goodman!
    let mut over = RainflowMiner::new(
        sn,
        MeanStressCorrection::GoodmanTensionOnly {
            ultimate_strength_pa: 450.0e6,
        },
        limits,
    )
    .unwrap();
    assert!(matches!(
        over.push_block(&astm_trace, &mut || false),
        Err(FatigueError::StaticStrengthExceeded { .. })
    ));

    // Strain-life Coffin-Manson-Basquin exact inverse round-trip + domain boundary refusal:
    let cmb = Arc::new(
        StrainLifeCurve::new(
            demo_scope("CMB-steel"),
            CmbParameters {
                youngs_modulus_pa: 205.0e9,
                fatigue_strength_coefficient_pa: 1_200.0e6,
                fatigue_strength_exponent: -0.09,
                fatigue_ductility_coefficient: 0.45,
                fatigue_ductility_exponent: -0.58,
            },
            10.0,
            1.0e7,
        )
        .unwrap(),
    );
    for &n_target in &[10.0, 250.0, 12_500.0, 1.0e6, 1.0e7] {
        let eps_a = cmb.amplitude_at_cycles(n_target).unwrap();
        let n_inv = cmb.cycles_to_failure(eps_a).unwrap().unwrap();
        assert!(
            (n_inv - n_target).abs() / n_target < 1.0e-11,
            "CMB inverse mismatch at N={n_target}: got {n_inv}"
        );
    }
    let mut slm = StrainLifeMiner::new(cmb.clone(), StrainLifeMeanStress::Uncorrected, limits).unwrap();
    let eps_1k = cmb.amplitude_at_cycles(1_000.0).unwrap();
    slm.push_block(&[-eps_1k, eps_1k, -eps_1k], &mut || false).unwrap();
    let sl_sum = slm.finish().unwrap();
    assert!((sl_sum.miner_damage - 1.0 / 1_000.0).abs() < 1.0e-12);
    // Out-of-domain strain amplitude below minimum calibration refuses (no silent endurance extrapolation!):
    assert!(matches!(
        cmb.cycles_to_failure(cmb.amplitude_domain().0 * 0.5),
        Err(FatigueError::StrainAmplitudeOutsideCurve { .. })
    ));
}

#[test]
fn g1_paris_crack_growth_exact_integral_cohesive_fracture_and_johnson_cook() {
    // 1. Mode-I Paris crack growth exact closed-form integration (m = 3.0, Y = 1.0):
    //    da/dN = r_ref * (Y * dSigma * sqrt(pi * a) / dK_ref)^3
    //    Integral: N(a0 -> af) = (2 / (r_ref * (Y * dSigma * sqrt(pi) / dK_ref)^3)) * (a0^(-1/2) - af^(-1/2))
    let r_ref = 1.0e-8; // m/cycle at dK_ref = 15 MPa sqrt(m)
    let dk_ref = 15.0e6;
    let m_exp = 3.0;
    let law = Arc::new(
        ParisLaw::new(
            demo_scope("E647-Paris"),
            ParisParameters {
                reference_delta_k_pa_sqrt_m: dk_ref,
                reference_rate_m_per_cycle: r_ref,
                exponent: m_exp,
            },
            ParisDomain {
                minimum_delta_k_pa_sqrt_m: 4.0e6,
                maximum_delta_k_pa_sqrt_m: 60.0e6,
                minimum_load_ratio: 0.0,
                maximum_load_ratio: 0.7,
                maximum_k_pa_sqrt_m: 70.0e6,
            },
        )
        .unwrap(),
    );
    let geom = ConstantGeometryCrack {
        geometry_factor: 1.0,
        minimum_length_m: 1.0e-3,
        maximum_length_m: 20.0e-3,
    };
    let a0 = 2.0e-3;
    let af = 8.0e-3;
    let sigma_min = 20.0e6;
    let sigma_max = 180.0e6;
    let d_sigma = sigma_max - sigma_min;
    let mut crack = ParisCrackGrowth::new(
        law.clone(),
        geom,
        a0,
        CrackGrowthLimits {
            maximum_blocks: 100,
            maximum_cycles: 1.0e8,
        },
    )
    .unwrap();
    let forecast = crack.cycles_to_length(sigma_min, sigma_max, af).unwrap();
    let k_coeff = d_sigma * det::sqrt(core::f64::consts::PI) / dk_ref;
    let k_coeff3 = k_coeff * k_coeff * k_coeff;
    let n_exact = (2.0 / (r_ref * k_coeff3)) * (1.0 / det::sqrt(a0) - 1.0 / det::sqrt(af));
    assert!(
        (forecast.additional_cycles - n_exact).abs() / n_exact < 1.0e-12,
        "Paris forecast {:.6} vs exact closed-form {n_exact:.6}",
        forecast.additional_cycles
    );
    let step = crack
        .advance(StressCycle {
            minimum_pa: sigma_min,
            maximum_pa: sigma_max,
            cycles: forecast.additional_cycles,
        })
        .unwrap();
    assert!((step.after.crack_length_m - af).abs() < 1.0e-12);
    // Out-of-domain below lower Paris fit bound MUST refuse (not silently arrest!):
    assert!(matches!(
        crack.advance(StressCycle {
            minimum_pa: 0.0,
            maximum_pa: 1.0e6,
            cycles: 100.0,
        }),
        Err(CrackGrowthError::DeltaKOutsideDomain { .. })
    ));

    // 2. Bilinear cohesive fracture: exact work == G_c at failure + compressive contact closure!
    //    (k_coh = 5e12 Pa/m => delta_onset = 10 um < delta_failure = 2*G_c/sig_max = 20 um <= 1 mm)
    let k_coh = 5.0e12; // Pa/m
    let sig_max = 50.0e6; // Pa
    let g_c = 500.0; // J/m^2
    let coh = BilinearCohesive::new(k_coh, sig_max, g_c, 5.0 * k_coh, 1.0e-3).unwrap();
    let mut pt = coh.bonded_point();
    let s1 = pt.trial([coh.onset_separation_m(), 0.0, 0.0], 1.0e-9).unwrap();
    pt = s1.point;
    let s2 = pt.trial([coh.failure_separation_m(), 0.0, 0.0], 1.0e-9).unwrap();
    pt = s2.point;
    assert!(pt.failed());
    assert!((pt.dissipated_j_m2() - g_c).abs() < 1.0e-9);
    // Post-failure reclosure in compression retains undamaged compressive penalty (no interpenetration):
    let s3 = pt.trial([-1.0e-6, 0.0, 0.0], 1.0e-9).unwrap();
    assert!((s3.traction_pa[0] - (-5.0 * k_coh * 1.0e-6)).abs() < 1.0e-6);

    // 3. Johnson-Cook ductile initiation locus: higher triaxiality lowers fracture strain!
    let jc = JohnsonCookInitiation::new(
        JohnsonCookParameters {
            d1: 0.05,
            d2: 3.44,
            d3: 2.12,
            d4: 0.002,
            d5: 0.61,
            reference_strain_rate_s_inv: 1.0,
            transition_temperature_k: 293.0,
            melting_temperature_k: 1_793.0,
        },
        DuctileDomain {
            triaxiality: [-0.33, 2.0],
            strain_rate_s_inv: [1.0e-3, 1.0e3],
            temperature_k: [250.0, 900.0],
        },
    )
    .unwrap();
    let eps_uniax = jc.fracture_strain(1.0 / 3.0, 1.0, 293.0).unwrap();
    let eps_notch = jc.fracture_strain(1.5, 1.0, 293.0).unwrap();
    assert!(eps_notch < eps_uniax * 0.25);
}

#[test]
fn g1_po24_competing_failure_modes_sheppard_copula_ditlevsen_and_life_ladder_synthetic_recovery() {
    // 1. Exact Sheppard theorem check on Genz bivariate normal CDF: Phi_2(0, 0; rho) == 1/4 + asin(rho)/(2*pi):
    for &rho in &[-0.99, -0.95, -0.75, -0.3, 0.0, 0.3, 0.75, 0.95, 0.99] {
        let computed = bivariate_normal_cdf(0.0, 0.0, rho).unwrap();
        let exact = 0.25 + det::atan2(rho, det::sqrt(1.0 - rho * rho)) / core::f64::consts::TAU;
        assert!(
            (computed - exact).abs() < 1.0e-12,
            "Sheppard theorem mismatch at rho={rho}: got {computed:.15} vs {exact:.15}"
        );
    }
    // Near-equal extreme-tail high-correlation quadrature check (|a - b| << arccos(rho)),
    // including subnormal-scale |a - b| = 1e-300 matching exact a == b without panel stagnation!
    let p_ab = bivariate_normal_cdf(-2.0, -2.0001, 0.98).unwrap();
    let p_ba = bivariate_normal_cdf(-2.0001, -2.0, 0.98).unwrap();
    assert!((p_ab - p_ba).abs() < 1.0e-15);
    assert!(p_ab > 0.015 && p_ab < 0.02275);
    let p_eq = bivariate_normal_cdf(-1.5, -1.5, 0.99).unwrap();
    let p_sub = bivariate_normal_cdf(-1.5, -1.5 + 1.0e-300, 0.99).unwrap();
    assert!((p_eq - p_sub).abs() < 1.0e-15);
    // Single-mode corrupt policy MUST still be refused (no silent single-mode bypass):
    assert!(matches!(
        evaluate_competing_failure_modes(
            &[FailureModeMarginal { mode_id: "only".into(), failure_probability: 0.02 }],
            &DependencePolicy::BivariateGaussianCopula { rho: 0.5 },
            &mut || false,
        ),
        Err(LifeLadderError::InvalidInput(_))
    ));

    // 2. PO-24 competing failure modes: HCF S-N (p=0.04) vs Paris crack growth (p=0.03):
    let two_modes = vec![
        FailureModeMarginal { mode_id: "hcf_fillet".into(), failure_probability: 0.04 },
        FailureModeMarginal { mode_id: "paris_web".into(), failure_probability: 0.03 },
    ];
    // Distribution-free Fréchet bounds require ZERO independence assumption:
    let frechet = evaluate_competing_failure_modes(
        &two_modes,
        &DependencePolicy::DistributionFreeFrechet,
        &mut || false,
    )
    .unwrap();
    assert!((frechet.frechet_lower_failure_prob - 0.04).abs() < 1.0e-15);
    assert!((frechet.frechet_upper_failure_prob - 0.07).abs() < 1.0e-15);
    assert!(frechet.point_failure_prob.is_none());

    // Monotone dependence sweep: positive correlation lowers series risk toward max(p_i),
    // zero correlation matches p1 + p2 - p1*p2, negative correlation approaches p1 + p2:
    let c_pos = evaluate_competing_failure_modes(
        &two_modes,
        &DependencePolicy::BivariateGaussianCopula { rho: 0.85 },
        &mut || false,
    )
    .unwrap();
    let c_zero = evaluate_competing_failure_modes(
        &two_modes,
        &DependencePolicy::BivariateGaussianCopula { rho: 0.0 },
        &mut || false,
    )
    .unwrap();
    let c_neg = evaluate_competing_failure_modes(
        &two_modes,
        &DependencePolicy::BivariateGaussianCopula { rho: -0.85 },
        &mut || false,
    )
    .unwrap();
    let p_indep_exact = 0.04 + 0.03 - 0.04 * 0.03;
    assert!((c_zero.point_failure_prob.unwrap() - p_indep_exact).abs() < 1.0e-14);
    assert!(c_pos.point_failure_prob.unwrap() < c_zero.point_failure_prob.unwrap());
    assert!(c_zero.point_failure_prob.unwrap() < c_neg.point_failure_prob.unwrap());
    assert!(c_neg.point_failure_prob.unwrap() <= frechet.frechet_upper_failure_prob + 1.0e-15);

    // 3-mode multivariate Gaussian copula Ditlevsen bimodal bounds strictly tighten Fréchet bounds:
    let three_modes = vec![
        FailureModeMarginal { mode_id: "hcf_fillet".into(), failure_probability: 0.05 },
        FailureModeMarginal { mode_id: "paris_web".into(), failure_probability: 0.04 },
        FailureModeMarginal { mode_id: "creep_rim".into(), failure_probability: 0.03 },
    ];
    let corr_3 = vec![
        1.0, 0.7, 0.5,
        0.7, 1.0, 0.6,
        0.5, 0.6, 1.0,
    ];
    let mv = evaluate_competing_failure_modes(
        &three_modes,
        &DependencePolicy::MultivariateGaussianCopula {
            correlation_row_major: corr_3,
        },
        &mut || false,
    )
    .unwrap();
    assert!(mv.policy_lower_failure_prob > mv.frechet_lower_failure_prob);
    assert!(mv.policy_upper_failure_prob < mv.frechet_upper_failure_prob);

    // PO-24 hostile refusals: unverified independence, non-PSD correlation, max+1 modes:
    assert_eq!(
        evaluate_competing_failure_modes(
            &two_modes,
            &DependencePolicy::AssumedIndependent { evidence_ref: "   ".into() },
            &mut || false,
        ),
        Err(LifeLadderError::IndependenceUnverified)
    );
    let non_psd = vec![
        1.0, 0.9, 0.9,
        0.9, 1.0, -0.9,
        0.9, -0.9, 1.0,
    ];
    assert!(matches!(
        evaluate_competing_failure_modes(
            &three_modes,
            &DependencePolicy::MultivariateGaussianCopula { correlation_row_major: non_psd },
            &mut || false,
        ),
        Err(LifeLadderError::InvalidCorrelationMatrix(_))
    ));
    let too_many: Vec<_> = (0..=MAX_COMPETING_MODES)
        .map(|i| FailureModeMarginal { mode_id: format!("m{i}"), failure_probability: 0.001 })
        .collect();
    assert!(matches!(
        evaluate_competing_failure_modes(&too_many, &DependencePolicy::DistributionFreeFrechet, &mut || false),
        Err(LifeLadderError::TooManyItems { .. })
    ));

    // 3. Coupon -> Component Life Ladder Synthetic Recovery + Binding NO-CLAIM Contract:
    //    No measured component holdout data exists here (real blind holdout data and
    //    promotion rules belong to bead frankensim-rc-1109-root-3gc12.29.62).
    //    Predictions are computed by the real `SnCurve` solver on synthetic stress
    //    amplitudes rather than typed literals; authority stays non-promoted.
    let cal_ctx = demo_claim_context("coupon-smooth-Kt=1.0", "hcf_axial");
    let comp_ctx = demo_claim_context("notched-shaft-Kt=2.1", "hcf_axial");
    let cal_ids = ["SYNTH-CAL-01", "SYNTH-CAL-02", "SYNTH-CAL-03", "SYNTH-CAL-04"];
    let sn_synth = SnCurve::new(
        demo_scope("E3-synthetic-recovery-SN"),
        vec![
            SnPoint { amplitude_pa: 100.0e6, cycles_to_failure: 16.0e6 },
            SnPoint { amplitude_pa: 200.0e6, cycles_to_failure: 1.0e6 },
            SnPoint { amplitude_pa: 500.0e6, cycles_to_failure: 25_600.0 },
        ],
        None,
    )
    .unwrap();
    let pred_1 = sn_synth.cycles_to_failure(235.0e6).unwrap().unwrap();
    let pred_2 = sn_synth.cycles_to_failure(340.0e6).unwrap().unwrap();
    let pred_3 = sn_synth.cycles_to_failure(465.0e6).unwrap().unwrap();
    // Synthetic recovery targets are fixed deterministic offsets from the analytical
    // S-N power law N_ref(sigma) = 1e6 * (200e6 / sigma)^4 (not measured experiments):
    let n_ref = |amp_pa: f64| {
        let r = 200.0e6 / amp_pa;
        let r2 = r * r;
        1.0e6 * r2 * r2
    };
    let synth_records = vec![
        LifeObservation {
            specimen_id: "SYNTH-REC-01".into(),
            observed_cycles: n_ref(235.0e6) * 0.92,
            predicted_cycles: pred_1,
            lower_pred_cycles: pred_1 * 0.60,
            upper_pred_cycles: pred_1 * 1.65,
        },
        LifeObservation {
            specimen_id: "SYNTH-REC-02".into(),
            observed_cycles: n_ref(340.0e6) * 1.14,
            predicted_cycles: pred_2,
            lower_pred_cycles: pred_2 * 0.60,
            upper_pred_cycles: pred_2 * 1.65,
        },
        LifeObservation {
            specimen_id: "SYNTH-REC-03".into(),
            observed_cycles: n_ref(465.0e6) * 0.85,
            predicted_cycles: pred_3,
            lower_pred_cycles: pred_3 * 0.60,
            upper_pred_cycles: pred_3 * 1.65,
        },
    ];
    // ASTM E466/E647 pin earns StandardConformanceOnly and MUST refuse promotion:
    let astm_pin = evaluate_life_holdout_ladder(
        LifeValidationTier::Coupon,
        LifeEvidenceKind::StandardMethodPin,
        &cal_ctx,
        &cal_ctx,
        &cal_ids,
        &synth_records,
        2.0,
        false,
        &mut || false,
    )
    .unwrap();
    assert_eq!(astm_pin.earned_authority, LifeClaimAuthority::StandardConformanceOnly);
    assert!(!astm_pin.component_life_validated);
    assert_eq!(
        evaluate_life_holdout_ladder(
            LifeValidationTier::FeatureComponent,
            LifeEvidenceKind::StandardMethodPin,
            &cal_ctx,
            &comp_ctx,
            &cal_ids,
            &synth_records,
            2.0,
            true,
            &mut || false,
        ),
        Err(LifeLadderError::StandardConformanceCannotPromote)
    );

    // Synthetic recovery evaluated honestly as CalibrationFit (never promoted):
    let synth_recovery = evaluate_life_holdout_ladder(
        LifeValidationTier::FeatureComponent,
        LifeEvidenceKind::CalibrationFit,
        &cal_ctx,
        &comp_ctx,
        &cal_ids,
        &synth_records,
        1.5,
        false,
        &mut || false,
    )
    .unwrap();
    assert_eq!(synth_recovery.earned_authority, LifeClaimAuthority::CalibrationFitOnly);
    assert!(!synth_recovery.component_life_validated);
    let expected_max_factor = 1.0 / 0.85;
    assert!(
        (synth_recovery.max_life_factor_error - expected_max_factor).abs() < 1.0e-12,
        "synthetic recovery max_life_factor_error {:.12} vs expected {expected_max_factor:.12}",
        synth_recovery.max_life_factor_error
    );
    assert!((synth_recovery.interval_coverage - 1.0).abs() < 1.0e-15);
    assert_eq!(
        evaluate_life_holdout_ladder(
            LifeValidationTier::FeatureComponent,
            LifeEvidenceKind::CalibrationFit,
            &cal_ctx,
            &comp_ctx,
            &cal_ids,
            &synth_records,
            1.5,
            true,
            &mut || false,
        ),
        Err(LifeLadderError::CalibrationFitCannotPromote)
    );

    // Failed accuracy bar (tight factor tolerance 1.02) MUST report Unvalidated (and refuse if promoted):
    let failed_bar = evaluate_life_holdout_ladder(
        LifeValidationTier::FeatureComponent,
        LifeEvidenceKind::BlindHoldoutExperiment,
        &cal_ctx,
        &comp_ctx,
        &cal_ids,
        &synth_records,
        1.02,
        false,
        &mut || false,
    )
    .unwrap();
    assert_eq!(failed_bar.earned_authority, LifeClaimAuthority::Unvalidated);
    assert!(!failed_bar.component_life_validated);
    assert!(matches!(
        evaluate_life_holdout_ladder(
            LifeValidationTier::FeatureComponent,
            LifeEvidenceKind::BlindHoldoutExperiment,
            &cal_ctx,
            &comp_ctx,
            &cal_ids,
            &synth_records,
            1.02,
            true,
            &mut || false,
        ),
        Err(LifeLadderError::HoldoutAccuracyFailed { .. })
    ));
    // Empty calibration_specimen_ids cannot bypass disjointness audit:
    assert!(matches!(
        evaluate_life_holdout_ladder(
            LifeValidationTier::FeatureComponent,
            LifeEvidenceKind::BlindHoldoutExperiment,
            &cal_ctx,
            &comp_ctx,
            &[],
            &synth_records,
            1.5,
            true,
            &mut || false,
        ),
        Err(LifeLadderError::InvalidInput(_))
    ));

    // Data leakage (specimen "SYNTH-CAL-02" appears in both splits!) strictly refused:
    let mut leaked = synth_records.clone();
    leaked[0].specimen_id = "SYNTH-CAL-02".into();
    assert!(matches!(
        evaluate_life_holdout_ladder(
            LifeValidationTier::FeatureComponent,
            LifeEvidenceKind::BlindHoldoutExperiment,
            &cal_ctx,
            &comp_ctx,
            &cal_ids,
            &leaked,
            1.5,
            true,
            &mut || false,
        ),
        Err(LifeLadderError::HoldoutDataLeakage { .. })
    ));

    // Scope mismatch (temperature shift 295 K -> 650 K) strictly refused:
    let mut hot_ctx = comp_ctx;
    hot_ctx.temperature_k = 650.0;
    assert_eq!(
        evaluate_life_holdout_ladder(
            LifeValidationTier::FeatureComponent,
            LifeEvidenceKind::BlindHoldoutExperiment,
            &cal_ctx,
            &hot_ctx,
            &cal_ids,
            &synth_records,
            1.5,
            true,
            &mut || false,
        ),
        Err(LifeLadderError::ScopeMismatch { field: "temperature_k" })
    );

    // 4. Conservative internal-state transfer across adaptive 2-to-3 cell remesh:
    //    Parent cells: V = [1.0, 2.0], plastic/damage state f = [0.12, 0.39]
    //    Child cells:  V = [0.6, 1.0, 1.4] with exact geometric partition overlaps!
    let p_vol = [1.0, 2.0];
    let p_state = [0.12, 0.39];
    let c_vol = [0.6, 1.0, 1.4];
    let overlaps = [
        RemeshOverlap { parent_cell: 0, child_cell: 0, overlap_volume_m3: 0.6 },
        RemeshOverlap { parent_cell: 0, child_cell: 1, overlap_volume_m3: 0.4 },
        RemeshOverlap { parent_cell: 1, child_cell: 1, overlap_volume_m3: 0.6 },
        RemeshOverlap { parent_cell: 1, child_cell: 2, overlap_volume_m3: 1.4 },
    ];
    let xfer = transfer_internal_state_conservative(
        &p_vol,
        &p_state,
        &c_vol,
        &overlaps,
        1.0e-12,
        1.0e-12,
        &mut || false,
    )
    .unwrap();
    assert!(xfer.conservation_defect < 1.0e-14 && xfer.bounds_preserved);
    assert!((xfer.child_state[0] - 0.12).abs() < 1.0e-14);
    assert!((xfer.child_state[1] - (0.4 * 0.12 + 0.6 * 0.39)).abs() < 1.0e-14);
    assert!((xfer.child_state[2] - 0.39).abs() < 1.0e-14);
}

#[test]
fn e3_solid_life_holdout_end_to_end_gate() {
    // Positive journey composing Rainflow + Paris crack growth + PO-24 Gaussian copula +
    // synthetic recovery & NO-CLAIM contract checks + conservative remesh transfer +
    // bit-exact replay + 4/4 hostile refusals.
    // Real measured component blind-holdout data is NO-DATA here (tracked under .29.62).
    let sn = Arc::new(
        SnCurve::new(
            demo_scope("E3-gate-SN"),
            vec![
                SnPoint { amplitude_pa: 100.0e6, cycles_to_failure: 16.0e6 },
                SnPoint { amplitude_pa: 200.0e6, cycles_to_failure: 1.0e6 },
                SnPoint { amplitude_pa: 500.0e6, cycles_to_failure: 25_600.0 },
            ],
            None,
        )
        .unwrap(),
    );
    let trace = [-2.0, 1.0, -3.0, 5.0, -1.0, 3.0, -4.0, 4.0, -2.0].map(|v| v * 100.0e6);
    let run_rf = || {
        let mut m = RainflowMiner::new(
            sn.clone(),
            MeanStressCorrection::GoodmanTensionOnly { ultimate_strength_pa: 1_200.0e6 },
            RainflowLimits { maximum_samples: 64, maximum_residue: 16 },
        )
        .unwrap();
        m.push_block(&trace, &mut || false).unwrap();
        m.finish().unwrap().miner_damage
    };
    let rf1 = run_rf();
    let rf2 = run_rf();
    // Exact hand-counted ASTM E1049-85 Goodman-corrected Miner damage:
    // Full: (amp=200 MPa, mean=100 MPa) -> eq = 200 / (1 - 100/1200)
    // Half: (150,-50->150), (200,-100->200), (400,100->400/(1-1/12)),
    //       (450,50->450/(1-0.5/12)), (400,0->400), (300,100->300/(1-1/12)).
    let n_of = |a_mpa: f64| {
        let r = 200.0 / a_mpa;
        let r2 = r * r;
        1.0e6 * r2 * r2
    };
    let expected_rf_goodman = 1.0 / n_of(200.0 / (11.0 / 12.0))
        + 0.5 / n_of(150.0)
        + 0.5 / n_of(200.0)
        + 0.5 / n_of(400.0 / (11.0 / 12.0))
        + 0.5 / n_of(450.0 / (23.0 / 24.0))
        + 0.5 / n_of(400.0)
        + 0.5 / n_of(300.0 / (11.0 / 12.0));
    assert!(
        (rf1 - expected_rf_goodman).abs() / expected_rf_goodman < 1.0e-12,
        "rainflow Goodman damage {rf1:.12e} vs exact {expected_rf_goodman:.12e}"
    );

    let paris_law = Arc::new(
        ParisLaw::new(
            demo_scope("E3-gate-Paris"),
            ParisParameters {
                reference_delta_k_pa_sqrt_m: 15.0e6,
                reference_rate_m_per_cycle: 1.0e-8,
                exponent: 3.0,
            },
            ParisDomain {
                minimum_delta_k_pa_sqrt_m: 4.0e6,
                maximum_delta_k_pa_sqrt_m: 60.0e6,
                minimum_load_ratio: 0.0,
                maximum_load_ratio: 0.7,
                maximum_k_pa_sqrt_m: 70.0e6,
            },
        )
        .unwrap(),
    );
    let crack = ParisCrackGrowth::new(
        paris_law,
        ConstantGeometryCrack { geometry_factor: 1.0, minimum_length_m: 1.0e-3, maximum_length_m: 20.0e-3 },
        2.0e-3,
        CrackGrowthLimits { maximum_blocks: 32, maximum_cycles: 1.0e8 },
    )
    .unwrap();
    let paris_cycles = crack.cycles_to_length(20.0e6, 180.0e6, 8.0e-3).unwrap().additional_cycles;
    let k_coeff = 160.0e6 * det::sqrt(core::f64::consts::PI) / 15.0e6;
    let paris_exact =
        (2.0 / (1.0e-8 * k_coeff * k_coeff * k_coeff)) * (1.0 / det::sqrt(2.0e-3) - 1.0 / det::sqrt(8.0e-3));
    assert!(
        (paris_cycles - paris_exact).abs() / paris_exact < 1.0e-12,
        "Paris cycles {paris_cycles:.6} vs exact {paris_exact:.6}"
    );

    let modes = vec![
        FailureModeMarginal { mode_id: "hcf_fillet".into(), failure_probability: 0.04 },
        FailureModeMarginal { mode_id: "paris_web".into(), failure_probability: 0.03 },
    ];
    let rel1 = evaluate_competing_failure_modes(
        &modes,
        &DependencePolicy::BivariateGaussianCopula { rho: 0.65 },
        &mut || false,
    )
    .unwrap();
    let rel2 = evaluate_competing_failure_modes(
        &modes,
        &DependencePolicy::BivariateGaussianCopula { rho: 0.65 },
        &mut || false,
    )
    .unwrap();
    let copula_psys = rel1.point_failure_prob.unwrap();
    assert!(copula_psys > 0.04 && copula_psys < 0.04 + 0.03 - 0.04 * 0.03);

    let cal_ctx = demo_claim_context("coupon-smooth", "hcf_axial");
    let comp_ctx = demo_claim_context("component-fillet", "hcf_axial");
    let pred_1 = sn.cycles_to_failure(235.0e6).unwrap().unwrap();
    let pred_2 = sn.cycles_to_failure(340.0e6).unwrap().unwrap();
    let synth_records = vec![
        LifeObservation {
            specimen_id: "SYNTH-REC-1".into(),
            observed_cycles: n_of(235.0) * 0.92,
            predicted_cycles: pred_1,
            lower_pred_cycles: pred_1 * 0.60,
            upper_pred_cycles: pred_1 * 1.65,
        },
        LifeObservation {
            specimen_id: "SYNTH-REC-2".into(),
            observed_cycles: n_of(340.0) * 1.14,
            predicted_cycles: pred_2,
            lower_pred_cycles: pred_2 * 0.60,
            upper_pred_cycles: pred_2 * 1.65,
        },
    ];
    let synth_recovery = evaluate_life_holdout_ladder(
        LifeValidationTier::FeatureComponent,
        LifeEvidenceKind::CalibrationFit,
        &cal_ctx,
        &comp_ctx,
        &["SYNTH-CAL-1", "SYNTH-CAL-2"],
        &synth_records,
        1.5,
        false,
        &mut || false,
    )
    .unwrap();
    assert_eq!(synth_recovery.earned_authority, LifeClaimAuthority::CalibrationFitOnly);
    assert!(!synth_recovery.component_life_validated);
    assert!(
        (synth_recovery.max_life_factor_error - 1.14).abs() < 1.0e-12,
        "synthetic recovery factor error {:.12} vs expected 1.14",
        synth_recovery.max_life_factor_error
    );

    let xfer = transfer_internal_state_conservative(
        &[1.0, 2.0],
        &[0.12, 0.39],
        &[0.6, 1.0, 1.4],
        &[
            RemeshOverlap { parent_cell: 0, child_cell: 0, overlap_volume_m3: 0.6 },
            RemeshOverlap { parent_cell: 0, child_cell: 1, overlap_volume_m3: 0.4 },
            RemeshOverlap { parent_cell: 1, child_cell: 1, overlap_volume_m3: 0.6 },
            RemeshOverlap { parent_cell: 1, child_cell: 2, overlap_volume_m3: 1.4 },
        ],
        1.0e-12,
        1.0e-12,
        &mut || false,
    )
    .unwrap();
    assert!(xfer.conservation_defect < 1.0e-14 && xfer.bounds_preserved);

    let replay_exact = rf1.to_bits() == rf2.to_bits()
        && copula_psys.to_bits() == rel2.point_failure_prob.unwrap().to_bits();
    assert!(replay_exact);

    // 4/4 hostile twin refusals:
    // H1: PO-24 unverified independence assumption refused!
    let h1 = matches!(
        evaluate_competing_failure_modes(
            &modes,
            &DependencePolicy::AssumedIndependent { evidence_ref: String::new() },
            &mut || false,
        ),
        Err(LifeLadderError::IndependenceUnverified)
    );
    // H2: ASTM standard pin cannot promote to validated component life!
    let h2 = matches!(
        evaluate_life_holdout_ladder(
            LifeValidationTier::FeatureComponent,
            LifeEvidenceKind::StandardMethodPin,
            &cal_ctx,
            &comp_ctx,
            &["SYNTH-CAL-1"],
            &synth_records,
            1.5,
            true,
            &mut || false,
        ),
        Err(LifeLadderError::StandardConformanceCannotPromote)
    );
    // H3: Specimen leakage across calibration/holdout splits refused!
    let h3 = matches!(
        evaluate_life_holdout_ladder(
            LifeValidationTier::FeatureComponent,
            LifeEvidenceKind::BlindHoldoutExperiment,
            &cal_ctx,
            &comp_ctx,
            &["SYNTH-REC-1"],
            &synth_records,
            1.5,
            true,
            &mut || false,
        ),
        Err(LifeLadderError::HoldoutDataLeakage { .. })
    );
    // H4: Cooperative cancellation refused cleanly!
    let h4 = matches!(
        evaluate_competing_failure_modes(&modes, &DependencePolicy::DistributionFreeFrechet, &mut || true),
        Err(LifeLadderError::Cancelled)
    );
    assert!(h1 && h2 && h3 && h4);

    println!(
        "E3_SOLID_LIFE_HOLDOUT_OK case=e3.solid_life_holdout seed=0 rainflow_dmg={rf1:.6e} paris_cycles={paris_cycles:.2} copula_psys={copula_psys:.6} synthetic_recovery_factor_err={:.4} blind_validation=NO-DATA_SYNTHETIC_RECOVERY_ONLY remesh_defect={:.3e} replay_exact={replay_exact} hostile_refused=4/4",
        synth_recovery.max_life_factor_error, xfer.conservation_defect
    );
}

#[test]
fn pass1_regression_trimmed_id_bypass_and_extreme_copula_correlation() {
    // 1. Whitespace-padded specimen_id cannot bypass holdout leakage check.
    let cal_ctx = demo_claim_context("coupon-smooth", "hcf_axial");
    let comp_ctx = demo_claim_context("component-fillet", "hcf_axial");
    let padded_leak = vec![LifeObservation {
        specimen_id: " CAL-1 ".into(),
        observed_cycles: 4.8e5,
        predicted_cycles: 5.0e5,
        lower_pred_cycles: 3.0e5,
        upper_pred_cycles: 8.0e5,
    }];
    assert!(matches!(
        evaluate_life_holdout_ladder(
            LifeValidationTier::FeatureComponent,
            LifeEvidenceKind::BlindHoldoutExperiment,
            &cal_ctx,
            &comp_ctx,
            &["CAL-1", "CAL-2"],
            &padded_leak,
            1.5,
            true,
            &mut || false,
        ),
        Err(LifeLadderError::HoldoutDataLeakage { .. })
    ));

    // 2. Duplicate trimmed mode_id in competing failure modes is refused.
    let dup_modes = vec![
        FailureModeMarginal { mode_id: "hcf".into(), failure_probability: 0.04 },
        FailureModeMarginal { mode_id: " hcf ".into(), failure_probability: 0.03 },
    ];
    assert!(matches!(
        evaluate_competing_failure_modes(
            &dup_modes,
            &DependencePolicy::DistributionFreeFrechet,
            &mut || false,
        ),
        Err(LifeLadderError::InvalidInput(_))
    ));

    // 3. Bivariate normal CDF near rho -> 1^- avoids catastrophic cancellation in theta_0.
    let rho = 1.0 - 1.0e-12;
    let cdf_val = bivariate_normal_cdf(0.0, 0.0, rho).expect("extreme rho bivariate normal cdf");
    let expected = 0.25 + det::asin(rho) / (2.0 * core::f64::consts::PI);
    assert!(
        (cdf_val - expected).abs() < 1.0e-10,
        "bivariate_normal_cdf(0, 0, {rho}) = {cdf_val:.15} vs Sheppard {expected:.15}"
    );
}
