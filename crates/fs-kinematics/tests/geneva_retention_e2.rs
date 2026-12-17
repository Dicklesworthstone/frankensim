//! Phase E2 canonical contribution gate for `frankensim-ext-kinematics-geneva-retention-48i4`
//! (`e2.geneva_retention`):
//!
//! 1. G1 closed-form ideal Geneva geometry & kinematics (n = 4, 5, 6, 8 stations; shockless zero
//!    velocity at entry/exit; exact FD verification of `dbeta/dalpha` and `d^2 beta / dalpha^2`).
//! 2. Interval-certified engagement (`-alpha_0`) & disengagement (`+alpha_0`) transition events
//!    and fail-closed `TransitionSingularity` refusal inside the transition guard band.
//! 3. **TWO-CASE HONESTY ACCEPTANCE TEST:**
//!    - Ideal zero-clearance fixture (`crescent_clearance_m = 0.0`) earns
//!      `IdealFormClosureCertificate` (Farkas conic duality in outward-rounded intervals +
//!      certified whitened spectral margin `lambda_1(N_V) > 0` from `fs-kinematics::rigidity`),
//!      while degenerate `OneSidedDegenerate` mode is strictly REFUSED.
//!    - Manufactured real-clearance fixture (`crescent_clearance_m > 0.0`) REFUSES form-closure
//!      with `GenevaRefusal::NonzeroClearanceRefusesFormClosure` and produces
//!      `DwellRetentionCertificate` (`play_set`, `nonescape`, `boundary_mode_margins`) instead!
//! 4. Brute-force sampled-motion falsifier over the full uncertainty box (verifying every sampled
//!    admissible angle lies strictly inside `play_set`), wear-box margin sensitivity + escape
//!    detection, flagship index/contact summary, and cancellation.

#![forbid(unsafe_code)]

use core::f64::consts::PI;

use fs_ivl::Interval;
use fs_kinematics::geneva::{
    ActiveBoundaryMode, DwellUncertaintyBox, GenevaRefusal, GenevaSpec, GenevaTransitionKind,
    certify_dwell_retention, certify_ideal_form_closure, is_sampled_dwell_angle_admissible,
};
use fs_kinematics::KinematicsError;

fn base_ideal_4_station() -> GenevaSpec {
    GenevaSpec {
        stations: 4,
        crank_radius_m: 0.050,
        pin_radius_m: 0.005,
        locking_disk_radius_m: 0.036,
        crescent_half_angle_rad: 0.55,
        crescent_clearance_m: 0.0,
        slot_clearance_m: 0.0,
        transition_guard_rad: 0.04,
    }
}

#[test]
fn g1_ideal_geneva_closed_forms_and_certified_transition_events() {
    for n in [4usize, 5, 6, 8] {
        let mut spec = base_ideal_4_station();
        spec.stations = n;
        let geom = spec.ideal_geometry().unwrap();
        assert!((geom.full_index_angle_rad - 2.0 * PI / (n as f64)).abs() < 1.0e-14);
        assert!(
            (geom.half_engagement_angle_rad + geom.half_index_angle_rad - 0.5 * PI).abs() < 1.0e-14
        );
        // Shockless entry/exit: velocity ratio vanishes identically at +-alpha_0!
        let at_entry = spec
            .evaluate_ideal_kinematics(-geom.half_engagement_angle_rad)
            .unwrap();
        let at_exit = spec
            .evaluate_ideal_kinematics(geom.half_engagement_angle_rad)
            .unwrap();
        assert!(at_entry.velocity_ratio.abs() < 1.0e-14);
        assert!(at_exit.velocity_ratio.abs() < 1.0e-14);
        assert!(
            (at_exit.wheel_angle_rad - at_entry.wheel_angle_rad - geom.full_index_angle_rad).abs()
                < 1.0e-13
        );

        // Peak velocity at alpha = 0 matches k / (1 - k) exactly:
        let at_mid = spec.evaluate_ideal_kinematics(0.0).unwrap();
        assert!((at_mid.velocity_ratio - geom.peak_velocity_ratio).abs() < 1.0e-14);
        assert!(at_mid.acceleration_ratio.abs() < 1.0e-14);

        // Finite-difference cross-check of dbeta/dalpha and d^2 beta / dalpha^2 inside engagement:
        let a = 0.22;
        let h = 1.0e-6;
        let s0 = spec.evaluate_ideal_kinematics(a).unwrap();
        let sp = spec.evaluate_ideal_kinematics(a + h).unwrap();
        let sm = spec.evaluate_ideal_kinematics(a - h).unwrap();
        let fd_v = (sp.wheel_angle_rad - sm.wheel_angle_rad) / (2.0 * h);
        let fd_a = (sp.velocity_ratio - sm.velocity_ratio) / (2.0 * h);
        assert!((fd_v - s0.velocity_ratio).abs() < 1.0e-9);
        assert!((fd_a - s0.acceleration_ratio).abs() < 1.0e-8);

        // Interval-certified transition detection finds BOTH exact entry (-alpha_0) and exit (+alpha_0):
        let events = spec
            .detect_geneva_transitions(-PI, PI, 256, 1.0e-12, &mut || false)
            .unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].kind, GenevaTransitionKind::EngagementEntry);
        assert_eq!(events[1].kind, GenevaTransitionKind::DisengagementExit);
        assert!(
            events[0].crank_angle_enclosure_rad.lo() <= -geom.half_engagement_angle_rad
                && -geom.half_engagement_angle_rad <= events[0].crank_angle_enclosure_rad.hi()
        );
        assert!(
            events[1].crank_angle_enclosure_rad.lo() <= geom.half_engagement_angle_rad
                && geom.half_engagement_angle_rad <= events[1].crank_angle_enclosure_rad.hi()
        );
    }
}

#[test]
fn e2_geneva_two_case_honesty_form_closure_vs_clearance_retention() {
    // CASE A — IDEAL ZERO-CLEARANCE FIXTURE:
    // Earns `IdealFormClosureCertificate` with interval Farkas duality witness + certified
    // whitened spectral margin `lambda_1(N_V) > 0` from `rigidity`.
    let ideal = base_ideal_4_station();
    let mid_dwell_alpha = PI; // strictly inside dwell, farthest from +-pi/4 transitions!
    let fc = certify_ideal_form_closure(
        &ideal,
        mid_dwell_alpha,
        ActiveBoundaryMode::BilateralCrescentLock,
        &mut || false,
    )
    .expect("ideal zero-clearance bilateral dwell lock must earn form-closure certificate");
    assert_eq!(fc.certified_zero_clearance_m, 0.0);
    assert!(fc.ideal_zero_clearance_only);
    assert!(fc.contact_moment_arm_intervals_m[0].lo() > 0.0);
    assert!(fc.contact_moment_arm_intervals_m[1].hi() < 0.0);
    assert!(fc.farkas_dual_witness[0] > 0.0 && fc.farkas_dual_witness[1] > 0.0);
    assert!(fc.farkas_balance_enclosure.lo() <= 0.0 && fc.farkas_balance_enclosure.hi() >= 0.0);
    assert!(fc.whitened_spectral_margin_lambda.lo() > 1.0e-4);
    assert!(fc.spectral_margin_gamma_lower > 1.0e-2);
    assert!(fc.transition_margin_rad > 2.0);

    // Degenerate one-sided contact MUST be refused for first-order form-closure:
    assert!(matches!(
        certify_ideal_form_closure(
            &ideal,
            mid_dwell_alpha,
            ActiveBoundaryMode::OneSidedDegenerate,
            &mut || false,
        ),
        Err(GenevaRefusal::DegenerateBoundaryMode(_))
    ));

    // Transition singularity guard MUST fail closed near alpha = +alpha_0 (= pi/4 for n=4):
    let geom = ideal.ideal_geometry().unwrap();
    assert!(matches!(
        certify_ideal_form_closure(
            &ideal,
            geom.half_engagement_angle_rad + 0.01,
            ActiveBoundaryMode::BilateralCrescentLock,
            &mut || false,
        ),
        Err(GenevaRefusal::TransitionSingularity { .. })
    ));

    // CASE B — MANUFACTURED REAL-CLEARANCE FIXTURE (THE TWO-CASE HONESTY ACCEPTANCE TEST!):
    // 1. Asking for ideal form-closure MUST BE REFUSED (cannot claim zero local motion!).
    let mut manufactured = base_ideal_4_station();
    manufactured.crescent_clearance_m = 0.00015; // 150 micron radial clearance
    manufactured.slot_clearance_m = 0.00008;

    assert!(matches!(
        certify_ideal_form_closure(
            &manufactured,
            mid_dwell_alpha,
            ActiveBoundaryMode::BilateralCrescentLock,
            &mut || false,
        ),
        Err(GenevaRefusal::NonzeroClearanceRefusesFormClosure {
            crescent_clearance_m
        }) if (crescent_clearance_m - 0.00015).abs() < 1.0e-15
    ));

    // 2. Instead, global box reachability produces an honest `DwellRetentionCertificate`!
    let ubox = DwellUncertaintyBox {
        crescent_clearance_m: Interval::new(0.00010, 0.00020),
        wear_growth_m: Interval::new(0.0, 0.00010),
        elastic_compliance_m_per_n: Interval::new(1.0e-9, 5.0e-9),
        disturbance_torque_nm: Interval::new(-2.5, 2.5),
        disturbance_impulse_nms: Interval::new(0.0, 0.02),
        impact_duration_s: 0.01,
        friction_coeff: Interval::new(0.08, 0.25),
        active_arc_half_angle_rad: Interval::new(0.45, 0.55),
    };
    let ret = certify_dwell_retention(&manufactured, mid_dwell_alpha, &ubox, &mut || false)
        .expect("real-clearance dwell retention certificate must succeed");
    assert!(!ret.ideal_form_closure_claimed);
    assert!(ret.nonzero_play_measured);
    assert!(ret.nonescape);
    assert!(ret.play_set.lo() < 0.0 && ret.play_set.hi() > 0.0);
    assert!(ret.boundary_mode_margins.nonescape_angle_margin_rad > 0.3);
    assert!(ret.boundary_mode_margins.min_friction_holding_torque_nm > 0.0);

    // 3. Brute-force sampled-motion falsifier across the FULL interior + boundary of `ubox`:
    //    Every geometrically admissible sampled dwell angle MUST lie inside `ret.play_set`!
    let mut max_sampled_admissible = 0.0_f64;
    for ic in 0..=4 {
        let c = ubox.crescent_clearance_m.lo()
            + (ic as f64 / 4.0) * (ubox.crescent_clearance_m.hi() - ubox.crescent_clearance_m.lo());
        for iw in 0..=4 {
            let w = ubox.wear_growth_m.lo()
                + (iw as f64 / 4.0) * (ubox.wear_growth_m.hi() - ubox.wear_growth_m.lo());
            for ip in 0..=4 {
                let psi = ubox.active_arc_half_angle_rad.lo()
                    + (ip as f64 / 4.0)
                        * (ubox.active_arc_half_angle_rad.hi() - ubox.active_arc_half_angle_rad.lo());
                // Sample angular grid spanning slightly beyond `play_set.hi()`:
                let defl = ubox.elastic_compliance_m_per_n.hi()
                    * ret.boundary_mode_margins.peak_contact_normal_force_n
                    * 0.5;
                for k in 0..=200 {
                    let db = -1.25 * ret.play_set.hi()
                        + (k as f64 / 200.0) * (2.5 * ret.play_set.hi());
                    if is_sampled_dwell_angle_admissible(&manufactured, db, c, w, defl, psi) {
                        max_sampled_admissible = max_sampled_admissible.max(db.abs());
                        assert!(
                            db >= ret.play_set.lo() && db <= ret.play_set.hi(),
                            "FALSIFIER VIOLATION: sampled admissible db={db:e} escaped play_set [{:e}, {:e}]!",
                            ret.play_set.lo(),
                            ret.play_set.hi()
                        );
                    }
                }
            }
        }
    }
    assert!(
        max_sampled_admissible > 0.5 * ret.play_set.hi(),
        "play_set should be tight, not trivially loose: sampled={max_sampled_admissible:e} vs bound={:e}",
        ret.play_set.hi()
    );

    // 4. Wear-box sensitivity: increasing wear monotonically enlarges play_set and shrinks
    //    nonescape margin; extreme wear triggers `nonescape = false`!
    let mut worn_box = ubox;
    worn_box.wear_growth_m = Interval::new(0.0, 0.00050);
    let ret_worn = certify_dwell_retention(&manufactured, mid_dwell_alpha, &worn_box, &mut || false)
        .unwrap();
    assert!(ret_worn.play_set.hi() > ret.play_set.hi());
    assert!(
        ret_worn.boundary_mode_margins.nonescape_angle_margin_rad
            < ret.boundary_mode_margins.nonescape_angle_margin_rad
    );

    let mut catastrophic_wear = ubox;
    catastrophic_wear.wear_growth_m = Interval::new(0.0, 0.030); // huge wear -> wheel escapes crescent!
    let ret_esc =
        certify_dwell_retention(&manufactured, mid_dwell_alpha, &catastrophic_wear, &mut || false)
            .unwrap();
    assert!(
        !ret_esc.nonescape,
        "catastrophic wear MUST fail nonescape invariance honestly"
    );

    // 5. Flagship index-accuracy & contact-stress handoff summary + cancellation check:
    let summary = manufactured
        .index_and_contact_summary(ret.play_set.hi(), 10.0, 0.002, 1.15e11, 0.012)
        .unwrap();
    assert!((summary.ideal_index_step_rad - 0.5 * PI).abs() < 1.0e-14);
    assert!(summary.worst_case_index_error_rad > ret.play_set.hi());
    assert!(summary.peak_pin_contact_force_n > 0.0);
    assert!(summary.nominal_hertz_contact_stress_pa > 1.0e6);

    assert!(matches!(
        certify_dwell_retention(&manufactured, mid_dwell_alpha, &ubox, &mut || true),
        Err(GenevaRefusal::Kinematics(KinematicsError::Cancelled))
    ));
    println!(
        "E2_GENEVA_RETENTION_OK case=e2.geneva_retention seed=0 play_hi_rad={:.6e} nonescape={} esc_detected={}",
        ret.play_set.hi(),
        ret.nonescape,
        !ret_esc.nonescape
    );
}
