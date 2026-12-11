//! Integration and conformance tests for `fs_airfoil::polar::SectionPolar`
//! and the two compiled primary-source airfoil packs (bead `3gc12.11.20.1`):
//! - `examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk`
//! - `examples/assemblies/packs/airfoil-naca2412-naca-tr824.fsmcdpk`

#![deny(unsafe_code)]

use core::f64::consts::PI;
use std::fs;
use std::path::PathBuf;

use fs_airfoil::fit::{BsplineAxis, ResidualSurface};
use fs_airfoil::polar::{
    MeanLine, PolarRegime, ReAlphaSlice, SectionPolar, SeparatedModel, thin_airfoil_mean_line,
    zero_lift_angle_rad,
};
use fs_airfoil::table::{
    ANGLES_ID, AXES_ID, CoefficientTable, ConventionBlock, MOMENT_SIGNS_ID, RegimePatch,
    SurfaceKind,
};
use fs_airfoil::{body_to_wind, flat_plate_separated, thin_airfoil};
use fs_matdb::NormalizedMaterialCardPack;
use fs_matdb::airfoil::{
    AIRFOIL_PROPERTY_SCHEMA, airfoil_property_key, validate_airfoil_property_key,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn deg(d: f64) -> f64 {
    d * (PI / 180.0)
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let err = (actual - expected).abs();
    assert!(
        actual.is_finite() && err <= tol,
        "{label}: actual={actual:.12e}, expected={expected:.12e}, abs_err={err:.3e} > {tol:.3e}"
    );
}

fn derivative_fixture(separated: SeparatedModel) -> SectionPolar {
    let levels = [(1e5, 0.0), (1e6, 1.0), (1e7, 4.0)];
    let slices = |values: [f64; 5], offset: f64| levels.iter().map(|&(re, k)| {
        ReAlphaSlice::new(re, [0.0, 0.1, 0.3, 0.6, 1.5].into_iter()
            .zip(values.map(|y| y + k * offset)).collect()).unwrap()
    }).collect();
    SectionPolar::from_parts(
        "test-fixture:polar-derivatives".into(), None, MeanLine::Symmetric, 0.12, true,
        vec![(1e5, 0.12), (1e6, 0.18), (1e7, 0.24)],
        vec![(1e5, -0.12), (1e6, -0.18), (1e7, -0.24)],
        vec![(1e5, 0.4), (1e6, 0.5), (1e7, 0.6)],
        vec![(1e5, -0.4), (1e6, -0.5), (1e7, -0.6)],
        slices([0.01, 0.03, 0.13, 0.4, 1.8], 0.02),
        slices([0.0, 0.2, 0.4, 0.8, 1.1], 0.01),
        slices([0.0, -0.01, -0.02, -0.05, -0.1], -0.001),
        vec![], separated,
    ).unwrap()
}

#[test]
fn polar_derivatives_follow_table_pieces_without_crossing_knots() {
    let polar = derivative_fixture(SeparatedModel::CardTable);
    let identity = polar.identity_hash();
    for (re, increment) in [(1e5, 0.02), (1e6, 0.02), (1e7, 0.06)] {
        for (alpha, slope) in [(0.1, 0.2), (-0.1, -0.2), (0.11, 0.5)] {
            let sample = polar.eval_with_derivatives(alpha, re).unwrap();
            assert_eq!(sample.coefficients, polar.eval(alpha, re).unwrap());
            assert_close(sample.d_alpha.cd, slope, 2e-15, "one-sided alpha slope");
            assert_close(sample.d_re.cd * re, increment / core::f64::consts::LN_10, 1e-15, "one-sided Re slope");
            assert_eq!(sample.d_alpha.cl, 2.0 * PI);
            assert_eq!(sample.d_re.cl, 0.0);
        }
    }
    for sign in [-1.0, 1.0] {
        let sample = polar.eval_with_derivatives(sign * 0.45, 1e6).unwrap();
        assert_eq!(sample.coefficients, polar.eval(sign * 0.45, 1e6).unwrap());
        assert_close(sample.d_alpha.cl, 4.0 / 3.0, 1e-14, "odd lift derivative");
        assert_close(sample.d_alpha.cd, sign * 0.9, 1e-14, "even drag derivative");
        assert_close(sample.d_alpha.cm_quarter, -0.1, 1e-14, "odd moment derivative");
        assert_close(sample.d_re.cl * 1e6, sign * 0.01 / core::f64::consts::LN_10, 1e-15, "lift Re reflection");
    }
    let at_stall = polar.eval_with_derivatives(0.18, 1e6).unwrap();
    assert_eq!(at_stall.regime, PolarRegime::Attached);
    assert_eq!(at_stall.d_alpha.cl, 2.0 * PI);
    assert_eq!(identity, polar.identity_hash());
    for (alpha, re) in [(f64::NAN, 1e6), (0.0, 9e4), (2.0, 1e6)] {
        assert_eq!(polar.eval_with_derivatives(alpha, re).unwrap_err().code, polar.eval(alpha, re).unwrap_err().code);
    }
}

#[test]
fn polar_derivatives_include_reynolds_dependent_stall_motion() {
    let polar = derivative_fixture(SeparatedModel::FlatPlate { allow_alpha_beyond_card: true });
    for re in [3e5, 3e6] {
        for alpha in [-0.7, -0.28, 0.07, 0.28, 0.7] {
            let sample = polar.eval_with_derivatives(alpha, re).unwrap();
            assert_eq!(sample.coefficients, polar.eval(alpha, re).unwrap());
            let coefficients = |a: f64, r: f64| {
                let c = polar.eval(a, r).unwrap();
                [c.cl, c.cd, c.cm_quarter]
            };
            let ha = 1e-6;
            let hr = re * 1e-5;
            let ap = coefficients(alpha + ha, re);
            let am = coefficients(alpha - ha, re);
            let rp = coefficients(alpha, re + hr);
            let rm = coefficients(alpha, re - hr);
            let da = [sample.d_alpha.cl, sample.d_alpha.cd, sample.d_alpha.cm_quarter];
            let dr = [sample.d_re.cl, sample.d_re.cd, sample.d_re.cm_quarter];
            for i in 0..3 {
                assert_close(da[i], (ap[i] - am[i]) / (2.0 * ha), 2e-8, "flat-plate alpha partial");
                assert_close(re * dr[i], re * (rp[i] - rm[i]) / (2.0 * hr), 2e-8, "moving stall Re partial");
            }
        }
    }
}

#[test]
fn polar_derivatives_resolve_domains_narrower_than_a_difference_stencil() {
    let (r0, r1) = (1e6, 1e6 + 0.001);
    let polar = SectionPolar::from_parts(
        "test-fixture:narrow-polar".into(), None, MeanLine::Symmetric, 0.0, false,
        vec![(r0, 1e-8), (r1, 1e-8)], vec![(r0, -1e-8), (r1, -1e-8)],
        vec![(r0, 2e-8), (r1, 2e-8)], vec![(r0, -2e-8), (r1, -2e-8)],
        vec![ReAlphaSlice::new(r0, vec![(-1e-8, 0.01), (1e-8, 0.02)]).unwrap(),
             ReAlphaSlice::new(r1, vec![(-1e-8, 0.02), (1e-8, 0.03)]).unwrap()],
        vec![], vec![], vec![], SeparatedModel::FlatPlate { allow_alpha_beyond_card: false },
    ).unwrap();
    for re in [r0, f64::midpoint(r0, r1), r1] {
        let s = polar.eval_with_derivatives(0.0, re).unwrap();
        assert_eq!(s.coefficients, polar.eval(0.0, re).unwrap());
        assert_close(s.d_alpha.cd, 5e5, 1e-9, "narrow alpha slope");
        assert_close(s.d_re.cd, 10.0, 1e-4, "narrow Re slope");
        assert!(!polar.in_domain(1e-6, re));
        assert!(!polar.in_domain(0.0, re + 1e-4 * re));
    }
    let fixed_re = SectionPolar::from_parts(
        "test-fixture:single-re-slice".into(), None, MeanLine::Symmetric, 0.0, false,
        vec![(r0, 0.1)], vec![(r0, -0.1)], vec![(r0, 0.4)], vec![(r0, -0.4)],
        vec![ReAlphaSlice::new(r0, vec![(-0.1, 0.01), (0.1, 0.02)]).unwrap()],
        vec![], vec![], vec![], SeparatedModel::FlatPlate { allow_alpha_beyond_card: true },
    ).unwrap();
    let s = fixed_re.eval_with_derivatives(0.2, r0).unwrap();
    assert_eq!(s.coefficients, fixed_re.eval(0.2, r0).unwrap());
    assert_eq!([s.d_re.cl, s.d_re.cd, s.d_re.cm_quarter], [0.0; 3]);
}

#[test]
fn polar_stall_derivative_uses_an_admitted_re_side_or_an_isolated_slice() {
    let build = |last_max: f64| SectionPolar::from_parts(
        "test-fixture:unequal-stall-coverage".into(), None, MeanLine::Symmetric, 0.0, true,
        vec![(1e5, 0.12), (1e6, 0.18), (1e7, 0.27)],
        vec![(1e5, -0.12), (1e6, -0.18), (1e7, -0.27)],
        vec![(1e5, 0.4), (1e6, 0.5), (1e7, 0.7)],
        vec![(1e5, -0.4), (1e6, -0.5), (1e7, -0.7)],
        vec![ReAlphaSlice::new(1e5, vec![(0.0, 0.01), (0.1, 0.11)]).unwrap(),
             ReAlphaSlice::new(1e6, vec![(0.0, 0.01), (0.3, 0.31)]).unwrap(),
             ReAlphaSlice::new(1e7, vec![(0.0, 0.01), (last_max, 0.01 + last_max)]).unwrap()],
        vec![], vec![], vec![], SeparatedModel::FlatPlate { allow_alpha_beyond_card: true },
    ).unwrap();
    let polar = build(0.4);
    let s = polar.eval_with_derivatives(0.25, 1e6).unwrap();
    assert_eq!(s.coefficients, polar.eval(0.25, 1e6).unwrap());
    assert!(!polar.in_domain(0.25, 1e6 - 1.0));
    let next = polar.eval(0.25, 1e6 + 1.0).unwrap();
    assert_close(1e6 * s.d_re.cl, 1e6 * (next.cl - s.coefficients.cl), 2e-7, "upper-side stall lift slope");
    assert_close(1e6 * s.d_re.cd, 1e6 * (next.cd - s.coefficients.cd), 2e-7, "upper-side stall drag slope");
    let isolated = build(0.2);
    assert!(!isolated.in_domain(0.25, 1e6 - 1.0));
    assert!(!isolated.in_domain(0.25, 1e6 + 1.0));
    let at = isolated.eval_with_derivatives(0.25, 1e6).unwrap();
    assert_eq!(at.coefficients, isolated.eval(0.25, 1e6).unwrap());
    assert_eq!([at.d_re.cl, at.d_re.cd, at.d_re.cm_quarter], [0.0; 3]);
}

#[test]
fn polar_stall_derivative_tracks_fallback_angles_outside_stall_curve_coverage() {
    let polar = SectionPolar::from_parts(
        "test-fixture:narrow-stall-re-domain".into(), None, MeanLine::Symmetric, 0.0, true,
        vec![(2e5, 0.12), (8e6, 0.25)], vec![(2e5, -0.12), (8e6, -0.25)],
        vec![(2e5, 0.4), (8e6, 0.6)], vec![(2e5, -0.4), (8e6, -0.6)],
        [1e5, 1e6, 1e7].into_iter().map(|re| ReAlphaSlice::new(re, vec![(0.0, 0.01), (0.5, 0.51)]).unwrap()).collect(),
        vec![], vec![], vec![], SeparatedModel::FlatPlate { allow_alpha_beyond_card: true },
    ).unwrap();
    for re in [4e5, 3e6] {
        let s = polar.eval_with_derivatives(0.3, re).unwrap();
        let h = re * 1e-5;
        let p = polar.eval(0.3, re + h).unwrap();
        let m = polar.eval(0.3, re - h).unwrap();
        assert_close(re * s.d_re.cd, re * (p.cd - m.cd) / (2.0 * h), 2e-8, "moving fallback stall drag");
        assert_close(re * s.d_re.cl, re * (p.cl - m.cl) / (2.0 * h), 2e-8, "moving fallback stall lift");
    }
}

#[test]
fn polar_reproduces_thin_airfoil_exact_classical_results_in_attached_range() {
    let f = 0.05;
    let re = 1.0e6;
    let drag = vec![
        ReAlphaSlice::new(1.0e5, vec![(-0.2, 0.01), (0.2, 0.01)]).unwrap(),
        ReAlphaSlice::new(1.0e7, vec![(-0.2, 0.01), (0.2, 0.01)]).unwrap(),
    ];
    for mean_line in [
        MeanLine::Parabolic { camber_ratio: f },
        MeanLine::NacaFourDigit {
            max_camber: f,
            max_camber_pos: 0.5,
        },
    ] {
        let polar = SectionPolar::from_parts(
            "analytic-parabolic-005".into(),
            None,
            mean_line,
            0.0,
            false,
            vec![(1.0e5, 0.2), (1.0e7, 0.2)],
            vec![(1.0e5, -0.2), (1.0e7, -0.2)],
            vec![(1.0e5, 0.4), (1.0e7, 0.4)],
            vec![(1.0e5, -0.4), (1.0e7, -0.4)],
            drag.clone(),
            vec![],
            vec![],
            vec![],
            SeparatedModel::FlatPlate {
                allow_alpha_beyond_card: false,
            },
        )
        .expect("valid parabolic polar");

        let (at_a0, reg) = polar.eval_with_regime(-2.0 * f, re).unwrap();
        assert_eq!(reg, PolarRegime::Attached);
        assert!(at_a0.cl.abs() < 1e-15, "cl(alpha_0) = {}", at_a0.cl);

        let at_zero = polar.eval(0.0, re).unwrap();
        assert!((at_zero.cl - 4.0 * PI * f).abs() < 1e-15);

        let h = 1e-6;
        let slope = (polar.eval(h, re).unwrap().cl - polar.eval(-h, re).unwrap().cl) / (2.0 * h);
        assert!((slope - 2.0 * PI).abs() < 1e-6);

        for alpha in [-0.1, 0.0, 0.12] {
            let c = polar.eval(alpha, re).unwrap();
            let base = thin_airfoil(alpha, f, 6.0).unwrap();
            assert_eq!(c.cl.to_bits(), base.cl.to_bits());
            assert_eq!(c.cm_quarter.to_bits(), base.cm_quarter.to_bits());
            assert!((c.cm_quarter - (-PI * f)).abs() < 1e-15);
            assert_eq!(c.cd, 0.01);
        }
    }

    // Symmetric polar: cl is bit-exact odd in alpha.
    let sym = SectionPolar::from_parts(
        "analytic-sym".into(),
        None,
        MeanLine::Symmetric,
        0.0,
        true,
        vec![(1.0e5, 0.2), (1.0e7, 0.2)],
        vec![(1.0e5, -0.2), (1.0e7, -0.2)],
        vec![(1.0e5, 0.4), (1.0e7, 0.4)],
        vec![(1.0e5, -0.4), (1.0e7, -0.4)],
        vec![
            ReAlphaSlice::new(1.0e5, vec![(0.0, 0.008), (0.2, 0.012)]).unwrap(),
            ReAlphaSlice::new(1.0e7, vec![(0.0, 0.008), (0.2, 0.012)]).unwrap(),
        ],
        vec![],
        vec![],
        vec![],
        SeparatedModel::FlatPlate {
            allow_alpha_beyond_card: false,
        },
    )
    .unwrap();
    let pos = sym.eval(0.07, re).unwrap();
    let neg = sym.eval(-0.07, re).unwrap();
    assert_eq!(pos.cl.to_bits(), (-neg.cl).to_bits());
    assert_eq!(pos.cd.to_bits(), neg.cd.to_bits());
}

#[test]
fn naca_four_digit_thin_airfoil_matches_high_resolution_glauert_quadrature() {
    let mean = MeanLine::NacaFourDigit {
        max_camber: 0.02,
        max_camber_pos: 0.4,
    };
    let alpha = deg(4.0);
    let c = thin_airfoil_mean_line(alpha, mean, 6.5).unwrap();
    let a0 = zero_lift_angle_rad(mean).unwrap();

    // Independent composite midpoint quadrature over [0, theta_p] and [theta_p, pi].
    let (m, p) = (0.02_f64, 0.4_f64);
    let tp = (1.0 - 2.0 * p).acos();
    let dydx = |t: f64| {
        let x = 0.5 * (1.0 - t.cos());
        if t < tp {
            (2.0 * m / (p * p)) * (p - x)
        } else {
            (2.0 * m / ((1.0 - p) * (1.0 - p))) * (p - x)
        }
    };
    let integ = |f: &dyn Fn(f64) -> f64, lo: f64, hi: f64| -> f64 {
        let n = 16_000usize;
        let h = (hi - lo) / (n as f64);
        (0..n).map(|i| f(lo + (i as f64 + 0.5) * h)).sum::<f64>() * h
    };
    let j0 = integ(&dydx, 0.0, tp) + integ(&dydx, tp, PI);
    let j1 = integ(&|t| dydx(t) * t.cos(), 0.0, tp) + integ(&|t| dydx(t) * t.cos(), tp, PI);
    let j2 =
        integ(&|t| dydx(t) * (2.0 * t).cos(), 0.0, tp) + integ(&|t| dydx(t) * (2.0 * t).cos(), tp, PI);
    let a0_q = alpha - j0 / PI;
    let a1_q = 2.0 * j1 / PI;
    let a2_q = 2.0 * j2 / PI;
    let cl_q = 2.0 * PI * (a0_q + 0.5 * a1_q);
    let cm_q = 0.25 * PI * (a2_q - a1_q);

    assert_close(c.cl, cl_q, 1.0e-10, "NACA 2412 cl(4 deg)");
    assert_close(c.cm_quarter, cm_q, 1.0e-10, "NACA 2412 cm_c/4");
    assert_close(a0.to_degrees(), -2.077_240_3, 1.0e-5, "NACA 2412 alpha_0 [deg]");
    assert_close(
        thin_airfoil_mean_line(a0, mean, 6.5).unwrap().cl,
        0.0,
        1.0e-14,
        "cl(alpha_0) == 0",
    );

    // Invalid camber position rejected.
    assert_eq!(
        thin_airfoil_mean_line(
            0.0,
            MeanLine::NacaFourDigit {
                max_camber: 0.02,
                max_camber_pos: 0.0,
            },
            6.0
        )
        .unwrap_err()
        .code,
        "camber-outside-domain"
    );
}

#[test]
fn airfoil_schema_keys_validate_and_reject_invalid_keys() {
    for spec in AIRFOIL_PROPERTY_SCHEMA {
        let key = airfoil_property_key(spec.name).unwrap();
        validate_airfoil_property_key(&key).unwrap();
    }
    let bad_dims = fs_matdb::PropertyKey::new(
        "section_profile_drag_coefficient",
        fs_qty::Dims([1, 0, 0, 0, 0, 0]),
    );
    assert!(validate_airfoil_property_key(&bad_dims).is_err());
    let unknown = fs_matdb::PropertyKey::new("unknown_airfoil_knob", fs_qty::Dims::NONE);
    assert!(validate_airfoil_property_key(&unknown).is_err());
}

#[test]
fn naca0012_sand80_2114_pack_reproduces_knots_across_all_11_re_and_refuses_outside_domain() {
    let path = repo_root()
        .join("examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk");
    let bytes = fs::read(&path).expect("read NACA 0012 pack");
    let pack = NormalizedMaterialCardPack::from_bytes(&bytes).expect("decode NACA 0012 pack");
    assert_eq!(pack.to_bytes(), bytes, "NACA 0012 pack round-trip byte-identical");

    let polar = SectionPolar::from_material_pack(&pack, SeparatedModel::CardTable)
        .expect("build NACA 0012 polar");
    assert_eq!(polar.mean_line(), MeanLine::Symmetric);
    assert!(polar.is_symmetric());
    assert_eq!(polar.thickness_ratio(), 0.12);
    assert_eq!(polar.reynolds_domain(), (10_000.0, 10_000_000.0));

    // Verify exact monotonic stall angles across all 11 SAND80-2114 Table 2 Reynolds numbers.
    let expected_stall_deg = [
        (10_000.0, 3.0),
        (20_000.0, 5.0),
        (40_000.0, 6.0),
        (80_000.0, 7.0),
        (160_000.0, 9.0),
        (360_000.0, 10.0),
        (700_000.0, 11.0),
        (1_000_000.0, 12.0),
        (2_000_000.0, 13.0),
        (5_000_000.0, 14.0),
        (10_000_000.0, 15.0),
    ];
    for &(re, s_deg) in &expected_stall_deg {
        let (sn, sp) = polar.stall_angles_rad(re).unwrap();
        assert_close(sp, deg(s_deg), 1.0e-12, "NACA 0012 stall_pos");
        assert_close(sn, -deg(s_deg), 1.0e-12, "NACA 0012 stall_neg");
    }

    // Attached range: computed thin-airfoil lift 2*pi*alpha + exact SAND80-2114 card drag.
    let (att, reg) = polar.eval_with_regime(deg(5.0), 360_000.0).unwrap();
    assert_eq!(reg, PolarRegime::Attached);
    assert_close(att.cl, 2.0 * PI * deg(5.0), 1.0e-14, "attached computed cl");
    assert_close(att.cd, 0.0113, 1.0e-12, "Re=360k 5 deg card cd");
    assert_eq!(att.cm_quarter, 0.0);

    // Zero-alpha drag knots verified directly off Table 2 pages.
    for &(re, cd0) in &[
        (10_000.0, 0.0337),
        (20_000.0, 0.0245),
        (40_000.0, 0.0175),
        (80_000.0, 0.0133),
        (160_000.0, 0.0103),
        (360_000.0, 0.0079),
        (700_000.0, 0.0067),
        (1_000_000.0, 0.0065),
        (2_000_000.0, 0.0064),
        (5_000_000.0, 0.0064),
        (10_000_000.0, 0.0064),
    ] {
        let c = polar.eval(0.0, re).unwrap();
        assert_close(c.cd, cd0, 1.0e-12, "NACA 0012 cd0 knot");
        assert_eq!(c.cl, 0.0);
    }

    // Transitional & deep-stall knots reproduced verbatim (0..180 deg).
    let (post, reg_post) = polar.eval_with_regime(deg(12.0), 360_000.0).unwrap();
    assert_eq!(reg_post, PolarRegime::Transitional);
    assert_close(post.cl, 0.4832, 1.0e-12, "Re=360k 12 deg cl");
    assert_close(post.cd, 0.0217, 1.0e-12, "Re=360k 12 deg cd");

    let (a90, reg90) = polar.eval_with_regime(deg(90.0), 1_000_000.0).unwrap();
    assert_eq!(reg90, PolarRegime::Separated);
    assert_close(a90.cl, 0.0700, 1.0e-12, "90 deg SAND80-2114 cl");
    assert_close(a90.cd, 1.8000, 1.0e-12, "90 deg SAND80-2114 cd");

    let (a180, reg180) = polar.eval_with_regime(deg(180.0), 10_000_000.0).unwrap();
    assert_eq!(reg180, PolarRegime::Separated);
    assert_close(a180.cl, 0.0, 1.0e-12, "180 deg cl");
    assert_close(a180.cd, 0.0250, 1.0e-12, "180 deg cd");

    // Symmetric negative-angle reflection reproduces exact odd cl and even cd.
    let neg_post = polar.eval(-deg(45.0), 500_000.0).unwrap();
    let pos_post = polar.eval(deg(45.0), 500_000.0).unwrap();
    assert_close(pos_post.cl, 1.0850, 1.0e-12, "45 deg shared tail cl");
    assert_close(pos_post.cd, 1.0750, 1.0e-12, "45 deg shared tail cd");
    assert_eq!(neg_post.cl.to_bits(), (-pos_post.cl).to_bits());
    assert_eq!(neg_post.cd.to_bits(), pos_post.cd.to_bits());

    // FlatPlate separated model reproduces exact flat_plate_separated at deep stall.
    let fp_polar = SectionPolar::from_material_pack(
        &pack,
        SeparatedModel::FlatPlate {
            allow_alpha_beyond_card: false,
        },
    )
    .unwrap();
    let (fp_c, fp_reg) = fp_polar.eval_with_regime(deg(60.0), 360_000.0).unwrap();
    assert_eq!(fp_reg, PolarRegime::Separated);
    let body = flat_plate_separated(deg(60.0), 360_000.0_f64.log10()).unwrap();
    let (exp_cl, exp_cd) = body_to_wind(body.cn, body.ca, deg(60.0));
    assert_close(fp_c.cl, exp_cl, 1.0e-14, "flat plate cl");
    assert_close(fp_c.cd, exp_cd, 1.0e-14, "flat plate cd");

    // Named refusals outside Re and alpha domains.
    assert_eq!(polar.eval(0.0, 10_000.0_f64.next_down()).unwrap_err().code, "reynolds-outside-domain");
    assert_eq!(polar.eval(0.0, 9_999.0).unwrap_err().code, "reynolds-outside-domain");
    assert_eq!(polar.eval(0.0, 10_000_001.0).unwrap_err().code, "reynolds-outside-domain");
    assert_eq!(polar.eval(0.0, 0.0).unwrap_err().code, "reynolds-outside-domain");
    assert_eq!(polar.eval(3.2, 360_000.0).unwrap_err().code, "alpha-outside-domain");
    assert_eq!(polar.eval(-3.2, 360_000.0).unwrap_err().code, "alpha-outside-domain");
    assert_eq!(polar.eval(f64::NAN, 360_000.0).unwrap_err().code, "non-finite-input");
    assert_eq!(polar.eval(0.0, f64::INFINITY).unwrap_err().code, "non-finite-input");
}

#[test]
fn naca2412_tr824_pack_computes_attached_lift_compares_within_band_and_refuses_model_scale_re() {
    let path = repo_root().join("examples/assemblies/packs/airfoil-naca2412-naca-tr824.fsmcdpk");
    let bytes = fs::read(&path).expect("read NACA 2412 pack");
    let pack = NormalizedMaterialCardPack::from_bytes(&bytes).expect("decode NACA 2412 pack");
    assert_eq!(pack.to_bytes(), bytes, "NACA 2412 pack round-trip byte-identical");

    let polar = SectionPolar::from_material_pack(&pack, SeparatedModel::CardTable)
        .expect("build NACA 2412 polar");
    assert_eq!(
        polar.mean_line(),
        MeanLine::NacaFourDigit {
            max_camber: 0.02,
            max_camber_pos: 0.4,
        }
    );
    assert!(!polar.is_symmetric());
    assert_eq!(polar.reynolds_domain(), (3_100_000.0, 8_900_000.0));

    // Verbatim printed TR-824 p. 136 aerodynamic-center table.
    assert_close(polar.card_aerodynamic_center_x(3_100_000.0).unwrap(), 0.239, 1.0e-12, "a.c. 3.1M");
    assert_close(polar.card_aerodynamic_center_x(5_700_000.0).unwrap(), 0.243, 1.0e-12, "a.c. 5.7M");
    assert_close(polar.card_aerodynamic_center_x(8_900_000.0).unwrap(), 0.247, 1.0e-12, "a.c. 8.9M");

    // Exact drag knots reproduced and minimum drag decreases with increasing Re.
    let cd_3 = polar.eval(deg(2.0), 3_100_000.0).unwrap().cd;
    let cd_5 = polar.eval(deg(2.0), 5_700_000.0).unwrap().cd;
    let cd_8 = polar.eval(deg(0.0), 8_900_000.0).unwrap().cd;
    assert_close(cd_3, 0.00647, 1.0e-5, "TR-824 3.1M cd(2 deg)");
    assert_close(cd_5, 0.00623, 1.0e-5, "TR-824 5.7M cd(2 deg)");
    assert_close(cd_8, 0.00583, 1.0e-5, "TR-824 8.9M cd(0 deg)");
    assert!(cd_8 < cd_5 && cd_5 < cd_3);

    // Attached-range lift is COMPUTED from 4-digit thin-airfoil theory (NOT copied from TR-824),
    // and agrees with measured TR-824 smooth cl within a stated viscous-thickness band:
    // inviscid slope is 2*pi = 0.1097/deg vs TR-824 viscous ~0.103/deg, giving <= 0.06
    // across -4..+6 deg (0.0458 at +6 deg) and <= 0.15 across -8..+12 deg.
    let mut max_diff_core = 0.0_f64;
    let mut max_diff_wide = 0.0_f64;
    let mut any_distinct = false;
    for a_deg in [-8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12] {
        let a = deg(f64::from(a_deg));
        let (eval, reg) = polar.eval_with_regime(a, 5_700_000.0).unwrap();
        assert_eq!(reg, PolarRegime::Attached);
        let thin = thin_airfoil_mean_line(a, polar.mean_line(), 5_700_000.0_f64.log10()).unwrap();
        assert_eq!(eval.cl.to_bits(), thin.cl.to_bits(), "attached lift must be computed");
        let measured = polar.card_lift(a, 5_700_000.0).unwrap();
        let diff = (eval.cl - measured).abs();
        if diff > 1.0e-3 {
            any_distinct = true;
        }
        max_diff_wide = max_diff_wide.max(diff);
        if (-4..=6).contains(&a_deg) {
            max_diff_core = max_diff_core.max(diff);
        }
    }
    assert!(any_distinct, "thin-airfoil cl must differ from viscous measured TR-824 cl");
    assert!(max_diff_core <= 0.06, "core attached band exceeded: {max_diff_core}");
    assert!(max_diff_wide <= 0.15, "wide attached band (-8..+12 deg) exceeded: {max_diff_wide}");

    // Model-scale glider Reynolds numbers MUST be refused by name (A-GLIDER).
    let err_glider = polar.eval(deg(4.0), 200_000.0).unwrap_err();
    assert_eq!(err_glider.code, "reynolds-outside-domain");
    assert!(err_glider.message.contains("3.1e6") || err_glider.message.contains("3100000"));
    assert_eq!(
        polar.eval(deg(4.0), 3_099_999.0).unwrap_err().code,
        "reynolds-outside-domain"
    );
    assert_eq!(
        polar.eval(deg(4.0), 8_900_001.0).unwrap_err().code,
        "reynolds-outside-domain"
    );

    // Alpha outside plotted drag table refuses (including 13.9 deg interpolated between 3.1M [..,13.7] and 5.7M [..,14.0]).
    assert_eq!(
        polar.eval(deg(-9.0), 5_700_000.0).unwrap_err().code,
        "alpha-outside-domain"
    );
    assert_eq!(
        polar.eval(deg(13.9), 4_000_000.0).unwrap_err().code,
        "alpha-outside-domain"
    );
    assert_eq!(
        polar.eval(deg(21.0), 5_700_000.0).unwrap_err().code,
        "alpha-outside-domain"
    );

    // FlatPlate separated mode with allow_alpha_beyond_card=true handles deep stall at high Re,
    // while still refusing model-scale Re!
    let fp2412 = SectionPolar::from_material_pack(
        &pack,
        SeparatedModel::FlatPlate {
            allow_alpha_beyond_card: true,
        },
    )
    .unwrap();
    let (deep, reg) = fp2412.eval_with_regime(deg(45.0), 5_700_000.0).unwrap();
    assert_eq!(reg, PolarRegime::Separated);
    assert!(deep.cl > 0.0 && deep.cd > 0.9);
    // Transitional blend at intermediate Re=4.0e6 (between 3.1M stall=13.7 deg and 5.7M stall=14.0 deg)
    // must interpolate each slice's drag at its own stall angle without spurious alpha-outside-domain.
    let (trans, reg_t) = fp2412.eval_with_regime(deg(16.0), 4_000_000.0).unwrap();
    assert_eq!(reg_t, PolarRegime::Transitional);
    assert!(trans.cl.is_finite() && trans.cd > 0.02 && trans.cd < deep.cd);
    assert_eq!(
        fp2412.eval(deg(45.0), 200_000.0).unwrap_err().code,
        "reynolds-outside-domain"
    );
}

#[test]
fn separated_residual_table_uses_eval_strict_and_refuses_outside_fitted_re() {
    let conv = ConventionBlock {
        axes_id: AXES_ID.into(),
        moment_signs_id: MOMENT_SIGNS_ID.into(),
        angles_id: ANGLES_ID.into(),
        reference_area_convention: "chord-planform-v1".into(),
        wind_reference: "not-applicable".into(),
    };
    let make_tbl = |channel: &'static str, val: f64| -> CoefficientTable {
        let surface = ResidualSurface {
            axes: [
                BsplineAxis { name: "alpha", lo: 0.25, hi: 1.5, n_coef: 4 },
                BsplineAxis { name: "log10_re", lo: 5.5, hi: 6.5, n_coef: 4 },
                BsplineAxis { name: "delta", lo: -0.1, hi: 0.1, n_coef: 1 },
            ],
            coef: vec![val; 16],
            constraints: vec![],
        };
        CoefficientTable {
            kind: SurfaceKind::Wing,
            channel,
            dossier_record: "test-residual-v1".into(),
            conventions: conv.clone(),
            patches: vec![RegimePatch { regime: "separated", surface }],
        }
    };
    let polar = SectionPolar::from_parts(
        "test-residual-polar".into(),
        None,
        MeanLine::Symmetric,
        0.12,
        true,
        vec![(1.0e5, 0.2), (1.0e7, 0.2)],
        vec![(1.0e5, -0.2), (1.0e7, -0.2)],
        vec![(1.0e5, 0.35), (1.0e7, 0.35)],
        vec![(1.0e5, -0.35), (1.0e7, -0.35)],
        vec![
            ReAlphaSlice::new(1.0e5, vec![(0.0, 0.01), (1.5, 1.8)]).unwrap(),
            ReAlphaSlice::new(1.0e7, vec![(0.0, 0.006), (1.5, 1.8)]).unwrap(),
        ],
        vec![],
        vec![],
        vec![],
        SeparatedModel::ResidualTables {
            lift_residual: Box::new(make_tbl("cl-residual", 0.05)),
            drag_residual: Box::new(make_tbl("cd-residual", 0.02)),
            moment_residual: None,
        },
    )
    .unwrap();

    let (ok, reg) = polar.eval_with_regime(0.6, 1.0e6).unwrap();
    assert_eq!(reg, PolarRegime::Separated);
    let body = flat_plate_separated(0.6, 6.0).unwrap();
    let (fp_cl, fp_cd) = body_to_wind(body.cn, body.ca, 0.6);
    assert_close(ok.cl, fp_cl + 0.05, 1.0e-12, "residual cl");
    assert_close(ok.cd, fp_cd + 0.02, 1.0e-12, "residual cd");

    let affine = |channel: &'static str, value: f64, da: f64, dr: f64| {
        let mut table = make_tbl(channel, value);
        let surface = &mut table.patches[0].surface;
        for i in 0..4 {
            for j in 0..4 {
                surface.coef[i * 4 + j] = value + da * surface.axes[0].greville(i)
                    + dr * (surface.axes[1].greville(j) - 6.0);
            }
        }
        table
    };
    let differentiated = derivative_fixture(SeparatedModel::ResidualTables {
        lift_residual: Box::new(affine("cl-residual", 0.05, 0.2, 0.03)),
        drag_residual: Box::new(affine("cd-residual", 0.02, 0.04, -0.01)),
        moment_residual: Some(Box::new(affine("cm-residual", -0.01, -0.05, 0.02))),
    });
    let s = differentiated.eval_with_derivatives(0.6, 1e6).unwrap();
    assert_eq!(s.coefficients, differentiated.eval(0.6, 1e6).unwrap());
    assert_close(s.d_alpha.cl, 1.98 * 1.2_f64.cos() + 0.2, 1e-12, "residual lift slope");
    assert_close(s.d_alpha.cd, 1.98 * 1.2_f64.sin() + 0.04, 1e-12, "residual drag slope");
    assert_close(s.d_alpha.cm_quarter, -0.25 * 1.98 * (0.6_f64.cos() * (1.0 - 0.6_f64.cos()) + 0.6_f64.sin().powi(2)) - 0.05, 1e-12, "residual moment slope");
    for (got, slope) in [(s.d_re.cl, 0.03), (s.d_re.cd, -0.01), (s.d_re.cm_quarter, 0.02)] {
        assert_close(got * 1e6, slope / core::f64::consts::LN_10, 1e-14, "residual log-Re chain rule");
    }

    // Re = 2e5 (log10 = 5.301) is inside drag slices [1e5, 1e7], but outside residual box [5.5, 6.5] -> strict refusal!
    assert!(!polar.in_domain(0.6, 2.0e5));
    assert!(polar.in_domain(0.6, 1.0e6));
    assert_eq!(
        polar.eval(0.6, 2.0e5).unwrap_err().code,
        "query-outside-fitted-domain"
    );
    assert_eq!(polar.eval_with_derivatives(0.6, 2.0e5).unwrap_err().code, "query-outside-fitted-domain");
}

#[test]
fn fresh_eyes_polar_guards_reject_malformed_tables_inverted_interior_stall_and_mixed_symmetry() {
    let conv = ConventionBlock {
        axes_id: AXES_ID.into(),
        moment_signs_id: MOMENT_SIGNS_ID.into(),
        angles_id: ANGLES_ID.into(),
        reference_area_convention: "chord-planform-v1".into(),
        wind_reference: "not-applicable".into(),
    };
    // 1. Truncated ResidualSurface coefficient buffer must refuse cleanly, never panic.
    let bad_tbl = CoefficientTable {
        kind: SurfaceKind::Wing,
        channel: "cl-residual",
        dossier_record: "bad-coef-len".into(),
        conventions: conv.clone(),
        patches: vec![RegimePatch {
            regime: "separated",
            surface: ResidualSurface {
                axes: [
                    BsplineAxis { name: "alpha", lo: 0.25, hi: 1.5, n_coef: 4 },
                    BsplineAxis { name: "log10_re", lo: 5.5, hi: 6.5, n_coef: 4 },
                    BsplineAxis { name: "delta", lo: -0.1, hi: 0.1, n_coef: 1 },
                ],
                coef: vec![0.0; 2], // should be 16!
                constraints: vec![],
            },
        }],
    };
    let ok_drag = vec![
        ReAlphaSlice::new(1.0e5, vec![(0.0, 0.01), (1.5, 1.8)]).unwrap(),
        ReAlphaSlice::new(1.0e7, vec![(0.0, 0.006), (1.5, 1.8)]).unwrap(),
    ];
    assert_eq!(
        SectionPolar::from_parts(
            "bad-residual".into(),
            None,
            MeanLine::Symmetric,
            0.12,
            true,
            vec![(1.0e5, 0.2), (1.0e7, 0.2)],
            vec![(1.0e5, -0.2), (1.0e7, -0.2)],
            vec![(1.0e5, 0.35), (1.0e7, 0.35)],
            vec![(1.0e5, -0.35), (1.0e7, -0.35)],
            ok_drag.clone(),
            vec![],
            vec![],
            vec![],
            SeparatedModel::ResidualTables {
                lift_residual: Box::new(bad_tbl.clone()),
                drag_residual: Box::new(bad_tbl),
                moment_residual: None,
            },
        )
        .unwrap_err()
        .code,
        "polar-card-invalid"
    );

    // 2. Inverted stall_pos < stall_neg at an interior Re knot NOT present in drag_slices refuses.
    assert_eq!(
        SectionPolar::from_parts(
            "bad-interior-stall".into(),
            None,
            MeanLine::Symmetric,
            0.12,
            true,
            vec![(1.0e5, 0.2), (1.0e6, -0.3), (1.0e7, 0.2)],
            vec![(1.0e5, -0.2), (1.0e7, -0.2)],
            vec![(1.0e5, 0.35), (1.0e7, 0.35)],
            vec![(1.0e5, -0.35), (1.0e7, -0.35)],
            ok_drag.clone(),
            vec![],
            vec![],
            vec![],
            SeparatedModel::FlatPlate {
                allow_alpha_beyond_card: true,
            },
        )
        .unwrap_err()
        .code,
        "polar-card-invalid"
    );

    // 3. Mixing half-range [0, hi] and signed [-lo, hi] slices in a symmetric family refuses.
    let mixed = vec![
        ReAlphaSlice::new(1.0e5, vec![(0.0, 0.01), (0.3, 0.02)]).unwrap(),
        ReAlphaSlice::new(1.0e7, vec![(-0.3, 0.02), (0.3, 0.02)]).unwrap(),
    ];
    assert_eq!(
        SectionPolar::from_parts(
            "mixed-sym".into(),
            None,
            MeanLine::Symmetric,
            0.12,
            true,
            vec![(1.0e5, 0.2), (1.0e7, 0.2)],
            vec![(1.0e5, -0.2), (1.0e7, -0.2)],
            vec![(1.0e5, 0.35), (1.0e7, 0.35)],
            vec![(1.0e5, -0.35), (1.0e7, -0.35)],
            mixed,
            vec![],
            vec![],
            vec![],
            SeparatedModel::FlatPlate {
                allow_alpha_beyond_card: true,
            },
        )
        .unwrap_err()
        .code,
        "polar-card-invalid"
    );

    // 4. Global [1e4, 1e8] Re intersection keeps stall_angles_rad() and eval() consistent.
    let wide = SectionPolar::from_parts(
        "wide-re".into(),
        None,
        MeanLine::Symmetric,
        0.12,
        true,
        vec![(5.0e3, 0.2), (2.0e8, 0.2)],
        vec![(5.0e3, -0.2), (2.0e8, -0.2)],
        vec![(5.0e3, 0.35), (2.0e8, 0.35)],
        vec![(5.0e3, -0.35), (2.0e8, -0.35)],
        vec![
            ReAlphaSlice::new(5.0e3, vec![(0.0, 0.02), (0.3, 0.04)]).unwrap(),
            ReAlphaSlice::new(2.0e8, vec![(0.0, 0.005), (0.3, 0.01)]).unwrap(),
        ],
        vec![],
        vec![],
        vec![],
        SeparatedModel::FlatPlate {
            allow_alpha_beyond_card: true,
        },
    )
    .unwrap();
    assert_eq!(wide.reynolds_domain(), (1.0e4, 1.0e8));
    assert_eq!(wide.stall_angles_rad(5.0e3).unwrap_err().code, "reynolds-outside-domain");
    assert!(!wide.in_domain(0.0, 5.0e3));
    assert!(wide.in_domain(0.0, 1.0e4));
    assert!(wide.in_domain(0.0, 1.0e8));
    assert_eq!(wide.eval(0.0, 1.0e8).is_ok(), true);

    // 5. Distinct drag data changes identity_hash deterministically.
    let p_a = SectionPolar::from_parts(
        "same-id".into(),
        None,
        MeanLine::Symmetric,
        0.12,
        true,
        vec![(1.0e5, 0.2), (1.0e7, 0.2)],
        vec![(1.0e5, -0.2), (1.0e7, -0.2)],
        vec![(1.0e5, 0.35), (1.0e7, 0.35)],
        vec![(1.0e5, -0.35), (1.0e7, -0.35)],
        ok_drag,
        vec![],
        vec![],
        vec![],
        SeparatedModel::FlatPlate { allow_alpha_beyond_card: true },
    )
    .unwrap();
    let p_b = SectionPolar::from_parts(
        "same-id".into(),
        None,
        MeanLine::Symmetric,
        0.12,
        true,
        vec![(1.0e5, 0.2), (1.0e7, 0.2)],
        vec![(1.0e5, -0.2), (1.0e7, -0.2)],
        vec![(1.0e5, 0.35), (1.0e7, 0.35)],
        vec![(1.0e5, -0.35), (1.0e7, -0.35)],
        vec![
            ReAlphaSlice::new(1.0e5, vec![(0.0, 0.011), (1.5, 1.8)]).unwrap(),
            ReAlphaSlice::new(1.0e7, vec![(0.0, 0.006), (1.5, 1.8)]).unwrap(),
        ],
        vec![],
        vec![],
        vec![],
        SeparatedModel::FlatPlate { allow_alpha_beyond_card: true },
    )
    .unwrap();
    assert_ne!(p_a.identity_hash(), p_b.identity_hash());
}
