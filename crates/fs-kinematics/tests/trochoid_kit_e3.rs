//! Phase E3 canonical contribution gate for `frankensim-ext-machine-trochoid-kit-z4mq`
//! (`e3.trochoid_geometry`):
//!
//! 1. Constant-width curve generators: Reuleaux family (`p = 3, 5, 7`) + smooth Fourier
//!    odd-harmonic constant-width curves; Barbier perimeter `pi * w`, Blaschke-Lebesgue /
//!    exact area oracles, strict convexity (`h + h'' > 0`), refusal of even harmonics and cusps.
//! 2. Derived epitrochoid / hypotrochoid / peritrochoid path constructors independently
//!    cross-checked against `SE(2)` rolling motion + 4th-order FD with deterministic SHA-256
//!    `symbolic_check_hash`.
//! 3. Wankel Geometry Kit — FOUR distinct certified objects:
//!    - Ideal apex-point epitrochoid `P_0(alpha)` (cross-checked against `fs_motion::WankelParams`);
//!    - Finite apex-seal CENTER locus `P_center(alpha)` and CONTACT locus `P_bore(alpha)`;
//!    - Housing bore parallel-offset envelope with exact concave-waist cusp guard;
//!    - Conjugate inner-envelope rotor flank explicitly proven Reuleaux-LIKE (`is_constant_width = false`);
//!    - Apex/side/corner-seal sliding kinematics (`apex_rolls_without_slip = false`, `v_slide > 0`)
//!      and spring + centrifugal + gas normal-force hook;
//!    - Ideal chamber volume `V(alpha)` closed-form oracle vs certified Green's-theorem quadrature
//!      (`< 1e-12` agreement on ideal geometry + honest certified delta on ported/clearance variant).
//! 4. Rolling constant-width nonholonomic mechanism (strictly separate from Wankel sliding):
//!    - Rolling-disk G1 oracle (`dx_c = -R * dtheta`, `y_c = R`, `v_slip == 0`, linked Frobenius
//!      nonholonomic refusal via `crate::nonholonomic`);
//!    - Smooth/Reuleaux Barbier roll translation `|Delta x_c| == pi * w` per revolution;
//!    - Certified slip-onset and loss-of-contact branch-switch transitions, cancellation, bounds,
//!      and deterministic bitwise replay.

#![forbid(unsafe_code)]

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use fs_kinematics::trochoid::{
    ConstantWidthCurve, MAX_REULEAUX_SIDES, MAX_TROCHOID_SAMPLES, OddSupportHarmonic,
    RollingConstantWidthSpec, RollingContactMode, TrochoidError, TrochoidFamily, TrochoidSpec,
    WankelGeometryKit, WankelGeometrySpec,
};
use fs_kinematics::{KinematicsFrameSpec, LengthUnit};

fn world_frame() -> KinematicsFrameSpec {
    KinematicsFrameSpec::default()
}

#[test]
fn g1_constant_width_reuleaux_smooth_and_derived_trochoids() {
    // 1. Reuleaux triangle (p = 3), pentagon (p = 5), heptagon (p = 7):
    let w = 0.080_f64;
    for p in [3usize, 5, 7] {
        let reul = ConstantWidthCurve::reuleaux(p, w).unwrap();
        let cert = reul.certify(1440).unwrap();
        assert!(
            cert.max_width_defect_m < 1.0e-13,
            "Reuleaux p={p} width defect too large: {:e}",
            cert.max_width_defect_m
        );
        assert!(
            (cert.integrated_perimeter_m - PI * w).abs() / (PI * w) < 1.0e-5,
            "Reuleaux p={p} Barbier perimeter mismatch: {} vs {}",
            cert.integrated_perimeter_m,
            PI * w
        );
        assert_eq!(cert.symbolic_receipt.symbolic_check_hash.len(), 64);
        if p == 3 {
            let exact_tri_area = 0.5 * (PI - 3.0_f64.sqrt()) * w * w;
            assert!((cert.exact_area_m2 - exact_tri_area).abs() < 1.0e-15);
        }
    }

    // Even sides, < 3, and MAX_REULEAUX_SIDES + 2 refused:
    assert!(matches!(
        ConstantWidthCurve::reuleaux(4, w),
        Err(TrochoidError::InvalidInput(_))
    ));
    assert!(matches!(
        ConstantWidthCurve::reuleaux(1, w),
        Err(TrochoidError::InvalidInput(_))
    ));
    assert!(matches!(
        ConstantWidthCurve::reuleaux(MAX_REULEAUX_SIDES + 2, w),
        Err(TrochoidError::BoundExceeded { .. })
    ));

    // 2. Smooth C^infinity Fourier constant-width curve (order 3 + order 5 odd harmonics):
    let smooth = ConstantWidthCurve::smooth(
        w,
        vec![
            OddSupportHarmonic {
                order: 3,
                cos_coeff_m: 0.0025,
                sin_coeff_m: -0.0010,
            },
            OddSupportHarmonic {
                order: 5,
                cos_coeff_m: 0.0003,
                sin_coeff_m: 0.0002,
            },
        ],
    )
    .unwrap();
    let scert = smooth.certify(720).unwrap();
    assert!(scert.max_width_defect_m < 1.0e-15);
    assert!(
        (scert.integrated_perimeter_m - PI * w).abs() < 1.0e-14,
        "smooth Barbier perimeter must be machine-exact: err={:e}",
        (scert.integrated_perimeter_m - PI * w).abs()
    );
    assert!(
        scert.min_radius_of_curvature_m > 0.0,
        "smooth constant-width curve must stay strictly convex"
    );
    // Blaschke-Lebesgue theorem: area strictly smaller than circle of same width (pi/4 w^2)
    // and strictly larger than Reuleaux triangle!
    let circle_area = 0.25 * PI * w * w;
    let reul3_area = 0.5 * (PI - 3.0_f64.sqrt()) * w * w;
    assert!(scert.exact_area_m2 < circle_area && scert.exact_area_m2 > reul3_area);

    // Hostile refusals: even harmonic refused; excessive amplitude cusp (h + h'' <= 0) refused!
    assert!(matches!(
        ConstantWidthCurve::smooth(
            w,
            vec![OddSupportHarmonic {
                order: 2,
                cos_coeff_m: 0.001,
                sin_coeff_m: 0.0,
            }]
        ),
        Err(TrochoidError::InvalidInput(_))
    ));
    assert!(matches!(
        ConstantWidthCurve::smooth(
            w,
            vec![OddSupportHarmonic {
                order: 3,
                cos_coeff_m: 0.010, // (3^2 - 1)*0.010 = 0.080 > w/2 = 0.040 => cusp!
                sin_coeff_m: 0.0,
            }]
        ),
        Err(TrochoidError::CuspOrSelfIntersection { .. })
    ));

    // 3. Derived epitrochoid, hypotrochoid, and Wankel peritrochoid symbolic-check receipts:
    for (fam, rf, rm, d) in [
        (TrochoidFamily::Epitrochoid, 0.040, 0.020, 0.015),
        (TrochoidFamily::Hypotrochoid, 0.060, 0.015, 0.012),
        (TrochoidFamily::Peritrochoid, 0.030, 0.045, 0.105),
    ] {
        let spec = TrochoidSpec {
            frame: world_frame(),
            family: fam,
            r_fixed_m: rf,
            r_moving_m: rm,
            trace_arm_m: d,
            arm_phase_rad: 0.25,
        };
        let rcpt = spec.validate_and_certify().unwrap();
        assert!(
            rcpt.max_verification_defect < 1.0e-10,
            "{fam:?} symbolic check defect too large: {:e}",
            rcpt.max_verification_defect
        );
        assert_eq!(rcpt.symbolic_check_hash.len(), 64);
        // Orthogonal tangent & outward normal check:
        let s = spec.evaluate(0.73).unwrap();
        let dot = s.tangent[0] * s.outward_normal[0] + s.tangent[1] * s.outward_normal[1];
        assert!(dot.abs() < 1.0e-14);
    }
}

#[test]
fn g1_wankel_four_object_separation_volume_oracles_and_cusp_guards() {
    let e = 0.015_f64;
    let r = 0.105_f64; // Classic Mazda 13B-class K-factor = R/e = 7.0!
    let b = 0.070_f64;

    // Case A: Real finite-seal + parallel-transfer + clearance + ported Wankel kit:
    let real_spec = WankelGeometrySpec {
        frame: world_frame(),
        eccentricity_m: e,
        generating_radius_m: r,
        housing_depth_m: b,
        housing_parallel_transfer_m: 0.0030, // 3.0 mm equidistant bore transfer
        bore_radial_clearance_m: 0.0002,     // 0.2 mm running clearance -> a_bore = 3.2 mm
        seal_tip_radius_m: 0.0015,           // 1.5 mm circular seal tip -> center offset = 1.7 mm
        rotor_flank_clearance_m: 0.0005,     // 0.5 mm flank clearance inside conjugate envelope
        chamber_recess_volume_m3: 2.5e-5,    // 25 cc combustion recess pocket
        apex_seal_mass_kg: 0.014,
        apex_seal_spring_force_n: 8.5,
        apex_seal_back_area_m2: 1.4e-4,
    };
    let real_kit = WankelGeometryKit::new(real_spec).unwrap();
    let cert = real_kit.certify_four_objects(180, &mut || false).unwrap();

    // Assert ALL THREE apex/seal/bore loci are strictly pairwise separated everywhere!
    assert!((cert.k_factor - 7.0).abs() < 1.0e-12);
    assert!((cert.bore_offset_m - 0.0032).abs() < 1.0e-15);
    assert!(
        (cert.concave_waist_radius_m - 8.0 * e).abs() < 1.0e-12,
        "at K=7 exact concave waist curvature radius is (7-3)^2/(9-7) * e = 8e: got {}",
        cert.concave_waist_radius_m
    );
    assert!(
        (cert.min_bore_vs_epitrochoid_sep_m - 0.0032).abs() < 1.0e-12,
        "Object 3 (bore) vs Object 1 (epitrochoid) separation must equal a_bore = 3.2 mm"
    );
    assert!(
        (cert.min_bore_vs_seal_center_sep_m - 0.0015).abs() < 1.0e-12,
        "Object 3 (bore) vs Object 2a (seal center) separation must equal r_tip = 1.5 mm"
    );
    assert!(
        (cert.min_seal_center_vs_epitrochoid_sep_m - 0.0017).abs() < 1.0e-12,
        "Object 2a (seal center) vs Object 1 (epitrochoid) separation must equal a_bore - r_tip = 1.7 mm"
    );
    assert!(cert.max_motion_pose_defect_m < 1.0e-14);

    // Assert Object 4 (conjugate rotor flank) is strictly NOT constant width, and Wankel SLIDES!
    assert!(
        !cert.rotor_is_constant_width,
        "conjugate Wankel rotor flank is Reuleaux-LIKE, NEVER constant width!"
    );
    assert!(
        cert.rotor_max_width_m > cert.rotor_min_width_m + 1.0e-3,
        "expected >1 mm width variation across conjugate rotor: min={}, max={}",
        cert.rotor_min_width_m,
        cert.rotor_max_width_m
    );
    assert!(!cert.apex_rolls_without_slip);

    // Verify apex/side/corner seal sliding velocity & normal-load hook at 3000 RPM (314.159 rad/s):
    let omega = 3000.0 * TAU / 60.0;
    let apex_state = real_kit
        .evaluate_apex_and_seal(0.75, omega, 4.0e5)
        .unwrap();
    assert!(
        apex_state.apex_sliding_speed_m_s > 5.0,
        "Wankel apex seal must SLIDE along the bore at 3000 RPM: got {} m/s",
        apex_state.apex_sliding_speed_m_s
    );
    assert!(apex_state.side_seal_sliding_speed_m_s > 2.0);
    assert!(apex_state.corner_seal_sliding_speed_m_s > 3.0);
    assert!(apex_state.apex_seal_normal_force_n > 8.5);
    assert!(apex_state.lean_angle_rad.abs() > 0.05);
    assert!(apex_state.crown_contact_shift_m.abs() > 1.0e-5);

    // Verify exact mid-flank and apex radii of Object 4 (conjugate rotor flank) on ideal bore:
    let ideal_spec = WankelGeometrySpec {
        frame: world_frame(),
        eccentricity_m: e,
        generating_radius_m: r,
        housing_depth_m: b,
        housing_parallel_transfer_m: 0.0,
        bore_radial_clearance_m: 0.0,
        seal_tip_radius_m: 0.0,
        rotor_flank_clearance_m: 0.0,
        chamber_recess_volume_m3: 0.0,
        apex_seal_mass_kg: 0.0,
        apex_seal_spring_force_n: 0.0,
        apex_seal_back_area_m2: 0.0,
    };
    let ideal_kit = WankelGeometryKit::new(ideal_spec.clone()).unwrap();
    let fl_apex = ideal_kit.evaluate_conjugate_rotor_flank(0.0, 180).unwrap();
    let r_apex = (fl_apex.point_rotor_m[0] * fl_apex.point_rotor_m[0]
        + fl_apex.point_rotor_m[1] * fl_apex.point_rotor_m[1])
        .sqrt();
    let fl_mid = ideal_kit
        .evaluate_conjugate_rotor_flank(PI / 3.0, 180)
        .unwrap();
    let r_mid = (fl_mid.point_rotor_m[0] * fl_mid.point_rotor_m[0]
        + fl_mid.point_rotor_m[1] * fl_mid.point_rotor_m[1])
        .sqrt();
    assert!(
        (r_apex - r).abs() < 1.0e-7,
        "ideal conjugate apex radius must equal R={r}: got {r_apex}"
    );
    assert!(
        (r_mid - (r - 2.0 * e)).abs() < 1.0e-7,
        "ideal conjugate mid-flank radius must equal R-2e={}: got {r_mid}",
        r - 2.0 * e
    );

    // Case B: Chamber volume V(alpha) exact G1 agreement on ideal unported geometry
    // AND honest quadrature delta on real ported/parallel-transfer/clearance variant!
    for &alpha in &[0.0, FRAC_PI_2, PI, 1.5 * PI, 2.0 * PI, 3.1] {
        let v_ideal = ideal_kit.evaluate_chamber_volume(alpha, 64).unwrap();
        assert!(v_ideal.is_ideal_nominal_geometry);
        assert!(
            v_ideal.volume_delta_m3.abs() < 1.0e-12,
            "ideal Wankel quadrature vs closed-form oracle mismatch at alpha={alpha}: quad={}, oracle={}, delta={:e}",
            v_ideal.quadrature_volume_m3,
            v_ideal.ideal_oracle_volume_m3,
            v_ideal.volume_delta_m3
        );
    }
    // Swept volume peak-to-peak V(2*pi) - V(pi/2) == 3 * sqrt(3) * e * R * b!
    let v_tdc = ideal_kit.evaluate_chamber_volume(FRAC_PI_2, 64).unwrap();
    let v_bdc = ideal_kit.evaluate_chamber_volume(TAU, 64).unwrap();
    let v_swept_exact = 3.0 * 3.0_f64.sqrt() * e * r * b;
    assert!(
        ((v_bdc.quadrature_volume_m3 - v_tdc.quadrature_volume_m3) - v_swept_exact).abs() < 1.0e-12
    );

    let v_real = real_kit.evaluate_chamber_volume(TAU, 64).unwrap();
    assert!(!v_real.is_ideal_nominal_geometry);
    assert!(
        v_real.quadrature_volume_m3 > v_real.ideal_oracle_volume_m3 + 1.0e-5,
        "parallel-transfer + clearance bore must increase real quadrature chamber volume above knife-edge ideal!"
    );

    // Hostile cusp / self-intersection refusals:
    let mut cusp_k = ideal_spec.clone();
    cusp_k.generating_radius_m = 2.9 * e; // R <= 3e => cusp!
    assert!(matches!(
        WankelGeometryKit::new(cusp_k),
        Err(TrochoidError::CuspOrSelfIntersection { .. })
    ));

    let mut cusp_offset = ideal_spec;
    cusp_offset.housing_parallel_transfer_m = 8.1 * e; // > rho_waist = 8e => bore envelope cusp!
    assert!(matches!(
        WankelGeometryKit::new(cusp_offset),
        Err(TrochoidError::CuspOrSelfIntersection { .. })
    ));
}

#[test]
fn e3_rolling_constant_width_nonholonomic_oracles_transitions_and_replay() {
    // 1. Rolling-disk G1 oracle (smooth constant width with 0 harmonics => exact circle of radius R):
    let r_disk = 0.050_f64;
    let disk = RollingConstantWidthSpec {
        frame: world_frame(),
        curve: ConstantWidthCurve::smooth(2.0 * r_disk, Vec::new()).unwrap(),
        mass_kg: 1.2,
        inertia_kg_m2: 0.5 * 1.2 * r_disk * r_disk,
        gravity_m_s2: 9.81,
        static_friction_mu: 0.40,
    };
    let disk_sweep = disk
        .sweep_rolling_trajectory(0.0, TAU, 128, -4.0, 0.0, &mut || false)
        .unwrap();
    assert!(disk_sweep.is_rolling_nonholonomic_family);
    assert!(disk_sweep.max_noslip_residual_m_s < 1.0e-14);
    assert!(disk_sweep.transitions.is_empty());
    // Exact rolling-disk translation over CCW theta in [0, 2pi]: x_c = -2*pi*R!
    assert!(
        (disk_sweep.net_translation_m + TAU * r_disk).abs() < 1.0e-12,
        "rolling disk translation mismatch: {} vs {}",
        disk_sweep.net_translation_m,
        -TAU * r_disk
    );
    // Linked Pfaffian nonholonomic audit MUST prove Frobenius failure (non-integrable rolling!):
    assert!(!disk_sweep.pfaffian_report.frobenius_integrable);
    assert!(disk_sweep.positional_reduction_refused);

    // 2. Smooth constant-width non-circular roller: Barbier theorem says EVERY constant-width
    //    body of width w rolls distance pi * w in one full revolution!
    let w = 0.100_f64;
    let cw_curve = ConstantWidthCurve::smooth(
        w,
        vec![OddSupportHarmonic {
            order: 3,
            cos_coeff_m: 0.0045,
            sin_coeff_m: 0.0,
        }],
    )
    .unwrap();
    let roller_gentle = RollingConstantWidthSpec {
        frame: world_frame(),
        curve: cw_curve.clone(),
        mass_kg: 1.0,
        inertia_kg_m2: 0.002,
        gravity_m_s2: 9.81,
        static_friction_mu: 0.50,
    };
    let gentle_sweep = roller_gentle
        .sweep_rolling_trajectory(0.0, TAU, 256, 2.0, 0.0, &mut || false)
        .unwrap();
    assert!(
        (gentle_sweep.net_translation_m + PI * w).abs() < 1.0e-12,
        "Barbier roll distance must equal pi * w = {}: got {}",
        PI * w,
        -gentle_sweep.net_translation_m
    );
    assert!(gentle_sweep.transitions.is_empty());

    // 3. Branch-switch deck: crank up omega & lower mu so oscillating h'(phi)*omega^2 triggers
    //    certified SLIP onset transitions, and high omega triggers LOSS OF CONTACT (F_n <= 0)!
    let roller_slip = RollingConstantWidthSpec {
        static_friction_mu: 0.08,
        ..roller_gentle.clone()
    };
    let slip_sweep = roller_slip
        .sweep_rolling_trajectory(0.0, TAU, 256, 10.0, 0.0, &mut || false)
        .unwrap();
    assert!(
        slip_sweep
            .transitions
            .iter()
            .any(|t| t.to_mode == RollingContactMode::Slipping),
        "low-mu fast constant-width roller must detect certified Slipping branch transitions"
    );

    let loss_sweep = roller_gentle
        .sweep_rolling_trajectory(0.0, TAU, 256, 22.0, 0.0, &mut || false)
        .unwrap();
    assert!(
        loss_sweep
            .transitions
            .iter()
            .any(|t| t.to_mode == RollingContactMode::LossOfContact),
        "high-speed constant-width roller must detect certified LossOfContact transitions where h''*omega^2 < -g"
    );

    // 4. Cancellation, bound overflow, and bitwise deterministic replay!
    let mut ticks = 0usize;
    assert!(matches!(
        roller_gentle.sweep_rolling_trajectory(0.0, TAU, 128, 2.0, 0.0, &mut || {
            ticks += 1;
            ticks >= 5
        }),
        Err(TrochoidError::Cancelled)
    ));
    assert!(matches!(
        roller_gentle.sweep_rolling_trajectory(0.0, TAU, MAX_TROCHOID_SAMPLES + 1, 2.0, 0.0, &mut || false),
        Err(TrochoidError::BoundExceeded { .. })
    ));

    let replay_a = roller_slip
        .sweep_rolling_trajectory(0.0, TAU, 128, 10.0, 0.0, &mut || false)
        .unwrap();
    let replay_b = roller_slip
        .sweep_rolling_trajectory(0.0, TAU, 128, 10.0, 0.0, &mut || false)
        .unwrap();
    assert_eq!(replay_a, replay_b);

    // Sanity check unit frame API stays live:
    let mm_frame = KinematicsFrameSpec {
        frame_id: "world_mm".to_string(),
        length_unit: LengthUnit::Millimeters,
        angle_unit: "rad",
    };
    assert_eq!(mm_frame.length_unit, LengthUnit::Millimeters);

    println!(
        "E3_TROCHOID_KIT_OK case=e3.trochoid_geometry sym_hash={} transitions_slip={} transitions_loss={} barbier_err={:.3e} replay_exact=true",
        &replay_a.symbolic_receipt.symbolic_check_hash[..16],
        slip_sweep.transitions.len(),
        loss_sweep.transitions.len(),
        (gentle_sweep.net_translation_m + PI * w).abs()
    );
}
