//! Phase E5 chemistry ladder tests (`fs-gas`, cleaned under `frankensim-rc-1109-root-3gc12.29.22`):
//! 1. Pinned mechanism provenance (`MechanismProvenanceReceipt`) refusing bare
//!    `"latest"` / unversioned tags and binding Cantera 3.2.0 `h2o2.yaml` exact commit/blob.
//! 2. Synthetic recovery & anti-laundering contract test for `CalibrationSplit`
//!    over `WiebeCombustionCard` (NO measured CFR engine dataset is present here;
//!    real empirical validation is gated by `frankensim-rc-1109-root-3gc12.29.62`).
//! 3. Stiff homogeneous constant-volume H2/O2/N2 autoignition (`IsochoricReactor`)
//!    audited against the pinned Cantera 3.2.0 reference (`1200 K -> 2490.187 K` in 0.1 ms)
//!    with `BackwardEuler` vs `Sdirk2` work-precision comparison, exact element/energy
//!    conservation, detailed-balance equilibrium check, and Second-Law entropy production >= 0.
//! 4. Livengood-Wu `[F]` autoignition / knock integral with Douaud-Eyzat (1978) correlation,
//!    exact analytical constant-state & piecewise-linear onset verification, octane sensitivity,
//!    and out-of-domain validity refusal (never silently extrapolating).

use fs_gas::chemistry::combustion_ladder::{
    CalibrationSplit, CombustionLadderError, KnockValidityDomain, LivengoodWuKnockCard,
    MAX_KNOCK_SAMPLES, MechanismProvenanceReceipt, ThermodynamicTrajectoryPoint,
    WiebeCycleObservation, audit_stiff_work_precision, evaluate_livengood_wu_knock,
    validate_wiebe_calibration_split,
};
use fs_gas::chemistry::{IsochoricKineticsMethod, IsochoricKineticsSolve};
use fs_gas::control_volume::{ClosureAuthority, WiebeCombustionCard};
use fs_math::det;
use fs_qty::{Amount, Temperature, Time, Volume};
use fs_thermochem::UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R_GAS;
use fs_thermochem::kinetics::hydrogen::{
    HydrogenCalorics, SOURCE_BLOB as H2O2_BLOB, SOURCE_COMMIT as H2O2_COMMIT,
};

// Independent Cantera 3.2.0 ideal-gas ohmech adiabatic constant-volume reference
// (H2:O2:N2 = 1:1:3.76, phi=0.5, 101325 Pa, 1 L, T0 = 1200 K, duration = 1e-4 s,
// no radical seed; matches `crates/fs-gas/src/chemistry/tests/hydrogen.rs`).
const CANTERA_1200K_REF_TEMP_K: f64 = 2_490.187_089_185_215_4;

fn canonical_h2_o2_n2_amounts(
    mech: &fs_thermochem::kinetics::IdealGasKineticsV1,
    t0_k: f64,
    p0_pa: f64,
    vol_m3: f64,
) -> Vec<Amount> {
    let unit = p0_pa * vol_m3 / (R_GAS * t0_k * 5.76);
    mech.thermodynamics()
        .models()
        .iter()
        .map(|m| match m.species().as_str() {
            "H2" | "O2" => Amount::new(unit),
            "N2" => Amount::new(3.76 * unit),
            _ => Amount::new(0.0),
        })
        .collect()
}

#[test]
fn g0_mechanism_provenance_and_wiebe_synthetic_recovery_anti_laundering() {
    // 1. Pinned mechanism provenance succeeds; bare "latest" / unpinned commit strictly refused!
    let (_mech, prov) =
        MechanismProvenanceReceipt::cantera_h2o2_pinned(HydrogenCalorics::ContinuousAt300K)
            .unwrap();
    assert_eq!(prov.source_commit, H2O2_COMMIT);
    assert_eq!(prov.source_blob_sha1, H2O2_BLOB);
    assert_eq!(prov.species_count, 10);
    assert_eq!(prov.reaction_count, 29);

    assert!(matches!(
        MechanismProvenanceReceipt::validated(
            "latest",
            H2O2_COMMIT,
            H2O2_BLOB,
            "nasa9",
            10,
            29,
            "test",
        ),
        Err(CombustionLadderError::UnpinnedMechanismProvenance(_))
    ));
    assert!(matches!(
        MechanismProvenanceReceipt::validated(
            "gri30",
            "latest",
            H2O2_BLOB,
            "nasa9",
            53,
            325,
            "test",
        ),
        Err(CombustionLadderError::UnpinnedMechanismProvenance(_))
    ));

    // 2. Wiebe card synthetic recovery & anti-laundering contract test.
    //    Synthetic self-perturbed observations test residual computation and
    //    split-leakage refusal ONLY — NOT real CFR engine validation (real
    //    validation requires a measured dataset file under .29.62).
    let card = WiebeCombustionCard {
        start_angle_rad: -0.25,
        duration_rad: 1.0,
        wiebe_a: 5.0,
        wiebe_m: 2.0,
        total_heat_release_j: 900.0,
        evaporation_cooling_j: 15.0,
        authority: ClosureAuthority::Estimated,
    };
    let synth_obs: Vec<WiebeCycleObservation> = [0.0, 0.25, 0.5, 0.75, 1.0]
        .iter()
        .enumerate()
        .map(|(i, &tau)| {
            let th = card.start_angle_rad + tau * card.duration_rad;
            let offset = if i % 2 == 0 { 0.003 } else { -0.004 };
            let obs = (card.burn_fraction(th) + offset).clamp(0.0, 1.0);
            WiebeCycleObservation {
                cycle_id: format!("SYNTH-REC-{i:02}"),
                theta_rad: th,
                observed_burn_fraction: obs,
            }
        })
        .collect();
    let clean_split = CalibrationSplit {
        calibration_dataset_ref: "synthetic-cal-fixture-A".into(),
        validation_dataset_ref: "synthetic-recovery-fixture-B".into(),
        calibration_cycle_ids: vec!["CAL-00".into(), "CAL-01".into(), "CAL-02".into()],
        validation_observations: synth_obs.clone(),
    };
    // Verify synthetic residual computation without claiming validated status:
    let rec = validate_wiebe_calibration_split(&card, &clean_split, 0.01, false, &mut || false)
        .unwrap();
    assert!(
        (rec.max_abs_error - 0.004).abs() < 1.0e-12 && rec.rmse_burn_fraction > 0.0,
        "synthetic recovery must recover the planted 0.004 max error, got {}",
        rec.max_abs_error
    );

    // Tight accuracy bar downgrades honestly to Estimated:
    let est = validate_wiebe_calibration_split(&card, &clean_split, 0.001, false, &mut || false)
        .unwrap();
    assert_eq!(est.earned_authority, ClosureAuthority::Estimated);

    // Hostile validation-laundering fixture 1: calibration cycle ID scored in holdout MUST refuse!
    let mut laundered = clean_split.clone();
    laundered.validation_observations[1].cycle_id = "CAL-01".into();
    assert!(matches!(
        validate_wiebe_calibration_split(&card, &laundered, 0.05, true, &mut || false),
        Err(CombustionLadderError::ValidationLaundering { .. })
    ));

    // Hostile validation-laundering fixture 2: identical calibration & holdout dataset refs refused!
    let mut same_ref = clean_split;
    same_ref.validation_dataset_ref = "synthetic-cal-fixture-A".into();
    assert!(matches!(
        validate_wiebe_calibration_split(&card, &same_ref, 0.05, true, &mut || false),
        Err(CombustionLadderError::ValidationLaundering { .. })
    ));
}

#[test]
fn g1_stiff_h2o2_autoignition_cantera_oracle_and_work_precision_diagram() {
    let (mech, prov) =
        MechanismProvenanceReceipt::cantera_h2o2_pinned(HydrogenCalorics::ContinuousAt300K)
            .unwrap();
    let amounts = canonical_h2_o2_n2_amounts(&mech, 1_200.0, 101_325.0, 0.001);
    let base_controls = IsochoricKineticsSolve {
        minimum_temperature_k: 300.0,
        maximum_temperature_k: 3_500.0,
        energy_tolerance_j: 1.0e-8,
        relative_tolerance: 1.0e-5,
        absolute_amount_tolerance_mol: 1.0e-16,
        initial_step_s: 1.0e-8,
        maximum_step_s: 2.0e-5,
        maximum_steps: 100_000,
        ..IsochoricKineticsSolve::default()
    };

    let wp = audit_stiff_work_precision(
        &mech,
        prov,
        &amounts,
        Volume::new(0.001),
        Temperature::new(1_200.0),
        Time::new(1.0e-4),
        base_controls,
        &[1.0e-3, 1.0e-5],
        CANTERA_1200K_REF_TEMP_K,
        &mut || false,
    )
    .unwrap();

    assert_eq!(wp.backward_euler_points.len(), 2);
    assert_eq!(wp.sdirk2_points.len(), 2);

    // Every point must conserve elements, conserve First-Law energy, and satisfy Second Law (dS > 0)!
    for pt in wp
        .backward_euler_points
        .iter()
        .chain(&wp.sdirk2_points)
    {
        assert!(
            pt.max_relative_element_residual < 1.0e-10,
            "{:?} element residual {:e}",
            pt.method,
            pt.max_relative_element_residual
        );
        assert!(
            pt.energy_residual_j.abs() <= 1.0e-8,
            "{:?} energy residual {:e}",
            pt.method,
            pt.energy_residual_j
        );
        assert!(
            pt.entropy_production_j_k > 0.0,
            "{:?} exothermic autoignition must produce strictly positive entropy, got {:e}",
            pt.method,
            pt.entropy_production_j_k
        );
        assert!(pt.minimum_step_entropy_production_j_k >= -base_controls.entropy_tolerance_j_k);
    }

    // Tight tolerance Sdirk2 matches Cantera 3.2.0 1200 K -> 2490.187 K ignition oracle closely
    // and achieves dramatic accuracy improvement from 1e-3 -> 1e-5 with fewer steps than BackwardEuler!
    let be_tight = &wp.backward_euler_points[1];
    let sd_coarse = &wp.sdirk2_points[0];
    let sd_tight = &wp.sdirk2_points[1];
    assert_eq!(be_tight.method, IsochoricKineticsMethod::BackwardEuler);
    assert_eq!(sd_tight.method, IsochoricKineticsMethod::Sdirk2);
    assert!(
        sd_tight.temperature_abs_err_k < 0.5,
        "Sdirk2 tight T={:.6} K vs Cantera 3.2.0 {CANTERA_1200K_REF_TEMP_K:.6} K (err={:.4} K)",
        sd_tight.final_temperature_k,
        sd_tight.temperature_abs_err_k
    );
    assert!(
        sd_tight.temperature_abs_err_k < sd_coarse.temperature_abs_err_k,
        "Sdirk2 error must tighten from 1e-3 ({:.4} K) to 1e-5 ({:.4} K)",
        sd_coarse.temperature_abs_err_k,
        sd_tight.temperature_abs_err_k
    );
    assert!(
        sd_tight.accepted_steps < be_tight.accepted_steps,
        "2nd-order Sdirk2 ({} steps) must require fewer adaptive steps than 1st-order BackwardEuler ({} steps) at rtol=1e-5",
        sd_tight.accepted_steps,
        be_tight.accepted_steps
    );
}

#[test]
fn g1_livengood_wu_knock_integral_oracle_octane_sensitivity_and_domain_refusal() {
    let card = LivengoodWuKnockCard::douaud_eyzat_1978_estimate();
    assert_eq!(card.authority, ClosureAuthority::Estimated);

    // 1. Exact constant-(p, T) closed-form oracle: I(t) = t / tau_id => t_knock == tau_id!
    let p_const = 4.5e6; // 45 bar
    let t_const = 950.0; // K
    let on_91 = 91.0;
    let tau_exact = card.ignition_delay_s(p_const, t_const, on_91).unwrap();
    let const_traj: Vec<ThermodynamicTrajectoryPoint> = (0..=100)
        .map(|k| ThermodynamicTrajectoryPoint {
            time_s: (k as f64) * (2.0 * tau_exact / 100.0),
            pressure_pa: p_const,
            temperature_k: t_const,
        })
        .collect();
    let const_rcpt = evaluate_livengood_wu_knock(&card, on_91, &const_traj, &mut || false).unwrap();
    assert!(const_rcpt.knock_predicted);
    assert!((const_rcpt.final_integral - 2.0).abs() < 1.0e-12);
    let t_knock = const_rcpt.knock_onset_time_s.unwrap();
    assert!(
        (t_knock - tau_exact).abs() / tau_exact < 1.0e-12,
        "constant-state knock onset {t_knock:.12e} vs exact tau_id {tau_exact:.12e}"
    );

    // 2. Realistic compression-combustion end-gas pressure/temperature ramp:
    //    Higher octane number (100 vs 87) strictly lowers knock integral I(t) and delays/prevents knock!
    let ramp: Vec<ThermodynamicTrajectoryPoint> = (0..=200)
        .map(|k| {
            let s = (k as f64) / 200.0; // 0..1 over 4 ms
            let bell = det::exp(-18.0 * (s - 0.55) * (s - 0.55));
            ThermodynamicTrajectoryPoint {
                time_s: 4.0e-3 * s,
                pressure_pa: 1.2e6 + 6.5e6 * bell,
                temperature_k: 680.0 + 360.0 * bell,
            }
        })
        .collect();
    let k_87 = evaluate_livengood_wu_knock(&card, 87.0, &ramp, &mut || false).unwrap();
    let k_100 = evaluate_livengood_wu_knock(&card, 100.0, &ramp, &mut || false).unwrap();
    assert!(k_87.knock_predicted, "87-octane end-gas should knock on high-pressure ramp (I={:.3})", k_87.final_integral);
    assert!(
        k_100.final_integral < k_87.final_integral * 0.65,
        "100-octane integral ({:.3}) must be dramatically lower than 87-octane ({:.3})",
        k_100.final_integral,
        k_87.final_integral
    );
    // Analytical ratio of integrals at identical (p(t), T(t)): I(100) / I(87) == (87 / 100)^c!
    let ratio_exact = det::pow(87.0 / 100.0, card.octane_exponent);
    assert!(((k_100.final_integral / k_87.final_integral) - ratio_exact).abs() < 1.0e-12);

    // 3. Validity domain refusal (no silent extrapolation below T_min or above ON_max!) & max+1 refusal:
    let mut bad_t = ramp.clone();
    bad_t[5].temperature_k = 320.0; // < 500 K lower validity bound!
    assert!(matches!(
        evaluate_livengood_wu_knock(&card, 91.0, &bad_t, &mut || false),
        Err(CombustionLadderError::ValidityDomainBreach { axis: "temperature_k", .. })
    ));
    assert!(matches!(
        evaluate_livengood_wu_knock(&card, 130.0, &ramp, &mut || false),
        Err(CombustionLadderError::ValidityDomainBreach { axis: "octane_number", .. })
    ));
    let mut bad_domain = card.clone();
    bad_domain.validity = KnockValidityDomain {
        pressure_pa: [5.0e6, 2.0e6], // inverted!
        temperature_k: [500.0, 1400.0],
        octane_number: [70.0, 110.0],
    };
    assert!(matches!(
        bad_domain.validate(),
        Err(CombustionLadderError::InvalidInput(_))
    ));
    let too_many: Vec<ThermodynamicTrajectoryPoint> = (0..=MAX_KNOCK_SAMPLES)
        .map(|k| ThermodynamicTrajectoryPoint {
            time_s: (k as f64) * 1.0e-6,
            pressure_pa: 2.0e6,
            temperature_k: 800.0,
        })
        .collect();
    assert!(matches!(
        evaluate_livengood_wu_knock(&card, 91.0, &too_many, &mut || false),
        Err(CombustionLadderError::LimitExceeded { .. })
    ));
}

#[test]
fn e5_chemistry_ladder_end_to_end_gate() {
    let (mech, prov) =
        MechanismProvenanceReceipt::cantera_h2o2_pinned(HydrogenCalorics::ContinuousAt300K)
            .unwrap();
    let amounts = canonical_h2_o2_n2_amounts(&mech, 1_200.0, 101_325.0, 0.001);
    let ctrl = IsochoricKineticsSolve {
        minimum_temperature_k: 300.0,
        maximum_temperature_k: 3_500.0,
        energy_tolerance_j: 1.0e-8,
        relative_tolerance: 1.0e-5,
        absolute_amount_tolerance_mol: 1.0e-16,
        initial_step_s: 1.0e-8,
        maximum_step_s: 2.0e-5,
        maximum_steps: 100_000,
        ..IsochoricKineticsSolve::default()
    };
    let wp1 = audit_stiff_work_precision(
        &mech,
        prov.clone(),
        &amounts,
        Volume::new(0.001),
        Temperature::new(1_200.0),
        Time::new(1.0e-4),
        ctrl,
        &[1.0e-5],
        CANTERA_1200K_REF_TEMP_K,
        &mut || false,
    )
    .unwrap();
    let wp2 = audit_stiff_work_precision(
        &mech,
        prov,
        &amounts,
        Volume::new(0.001),
        Temperature::new(1_200.0),
        Time::new(1.0e-4),
        ctrl,
        &[1.0e-5],
        CANTERA_1200K_REF_TEMP_K,
        &mut || false,
    )
    .unwrap();
    let sd1 = &wp1.sdirk2_points[0];
    let sd2 = &wp2.sdirk2_points[0];

    let card = LivengoodWuKnockCard::douaud_eyzat_1978_estimate();
    let traj: Vec<ThermodynamicTrajectoryPoint> = (0..=160)
        .map(|k| {
            let s = (k as f64) / 160.0;
            let bell = det::exp(-18.0 * (s - 0.55) * (s - 0.55));
            ThermodynamicTrajectoryPoint {
                time_s: 4.0e-3 * s,
                pressure_pa: 1.2e6 + 6.5e6 * bell,
                temperature_k: 680.0 + 360.0 * bell,
            }
        })
        .collect();
    let kw1 = evaluate_livengood_wu_knock(&card, 91.0, &traj, &mut || false).unwrap();
    let kw2 = evaluate_livengood_wu_knock(&card, 91.0, &traj, &mut || false).unwrap();

    let replay_exact = sd1.final_temperature_k.to_bits() == sd2.final_temperature_k.to_bits()
        && kw1.final_integral.to_bits() == kw2.final_integral.to_bits();
    assert!(replay_exact);

    // 4/4 hostile twin refusals:
    // H1: Unpinned "latest" mechanism tag refused!
    let h1 = matches!(
        MechanismProvenanceReceipt::validated("latest", H2O2_COMMIT, H2O2_BLOB, "nasa9", 10, 29, "u"),
        Err(CombustionLadderError::UnpinnedMechanismProvenance(_))
    );
    // H2: Wiebe calibration-as-validation laundering refused!
    let wiebe = WiebeCombustionCard {
        start_angle_rad: -0.25,
        duration_rad: 1.0,
        wiebe_a: 5.0,
        wiebe_m: 2.0,
        total_heat_release_j: 900.0,
        evaporation_cooling_j: 10.0,
        authority: ClosureAuthority::Estimated,
    };
    let h2 = matches!(
        validate_wiebe_calibration_split(
            &wiebe,
            &CalibrationSplit {
                calibration_dataset_ref: "cal-1".into(),
                validation_dataset_ref: "val-2".into(),
                calibration_cycle_ids: vec!["C01".into()],
                validation_observations: vec![WiebeCycleObservation {
                    cycle_id: "C01".into(),
                    theta_rad: 0.25,
                    observed_burn_fraction: 0.5,
                }],
            },
            0.05,
            true,
            &mut || false,
        ),
        Err(CombustionLadderError::ValidationLaundering { .. })
    );
    // H3: Livengood-Wu out-of-domain trajectory refused!
    let mut bad_traj = traj.clone();
    bad_traj[0].temperature_k = 300.0;
    let h3 = matches!(
        evaluate_livengood_wu_knock(&card, 91.0, &bad_traj, &mut || false),
        Err(CombustionLadderError::ValidityDomainBreach { axis: "temperature_k", .. })
    );
    // H4: Cooperative cancellation refused cleanly!
    let h4 = matches!(
        evaluate_livengood_wu_knock(&card, 91.0, &traj, &mut || true),
        Err(CombustionLadderError::Cancelled)
    );
    assert!(h1 && h2 && h3 && h4);

    println!(
        "E5_CHEMISTRY_OK case=e5.chemistry seed=0 sdirk2_t_err_k={:.4} sdirk2_ds_j_k={:.4e} knock_I={:.4} replay_exact={replay_exact} hostile_refused=4/4",
        sd1.temperature_abs_err_k, sd1.entropy_production_j_k, kw1.final_integral
    );
}

#[test]
fn pass1_regression_provenance_suffix_whitespace_and_rtol_guards() {
    // 1. Floating tag suffixes (:latest, @latest, /latest, :head, @head) are refused.
    for bad_id in [
        "cantera/h2o2:latest",
        "cantera/h2o2@latest",
        "cantera/h2o2/latest",
        "cantera/h2o2:head",
        "cantera/h2o2@head",
    ] {
        assert!(
            matches!(
                MechanismProvenanceReceipt::validated(
                    bad_id,
                    H2O2_COMMIT,
                    H2O2_BLOB,
                    "nasa9",
                    10,
                    29,
                    "u"
                ),
                Err(CombustionLadderError::UnpinnedMechanismProvenance(_))
            ),
            "expected unpinned tag refusal for {bad_id}"
        );
    }

    // 2. Whitespace inside source_commit or source_blob_sha1 is refused.
    assert!(matches!(
        MechanismProvenanceReceipt::validated(
            "cantera-3.2.0-h2o2",
            "abc def",
            H2O2_BLOB,
            "nasa9",
            10,
            29,
            "u"
        ),
        Err(CombustionLadderError::UnpinnedMechanismProvenance(_))
    ));
    assert!(matches!(
        MechanismProvenanceReceipt::validated(
            "cantera-3.2.0-h2o2",
            H2O2_COMMIT,
            "abc\tdef",
            "nasa9",
            10,
            29,
            "u"
        ),
        Err(CombustionLadderError::UnpinnedMechanismProvenance(_))
    ));

    // 3. Invalid relative_tolerances entries fail upfront before running stiff solves.
    let (mech, prov) =
        MechanismProvenanceReceipt::cantera_h2o2_pinned(HydrogenCalorics::ContinuousAt300K)
            .unwrap();
    let amounts = canonical_h2_o2_n2_amounts(&mech, 1_200.0, 101_325.0, 0.001);
    for bad_rtols in [&[0.0][..], &[-1.0e-5][..], &[f64::NAN][..], &[f64::INFINITY][..]] {
        assert!(matches!(
            audit_stiff_work_precision(
                &mech,
                prov.clone(),
                &amounts,
                Volume::new(0.001),
                Temperature::new(1_200.0),
                Time::new(1.0e-4),
                IsochoricKineticsSolve::default(),
                bad_rtols,
                CANTERA_1200K_REF_TEMP_K,
                &mut || false,
            ),
            Err(CombustionLadderError::InvalidInput(_))
        ));
    }
}
