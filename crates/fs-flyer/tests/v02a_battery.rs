//! V-02a GATE battery (bead wf-root-guzez.5.13.3, E4.6a-iii): the
//! open-loop model meets the A4 claims at the dossier-permitted level
//! (unstable mode present, time-to-double inside the order band and
//! REPORTED, derivative signs), the deficient uncoupled-canard baseline
//! scores WORSE (anti-vacuity, executed), the eigensolver is verified on
//! analytic fixtures, Iyy insensitivity of the instability sign is
//! executed across the declared ±25%, determinism, golden.
//! Repro: cargo test -p fs-flyer --test v02a_battery

use fs_flyer::aircraft::wright_openloop_v1;
use fs_flyer::longitudinal::{IYY_KG_M2, T2_BAND_S, eig4, linearize, v02a_gate};

fn jlog(case: &str, payload: &str) {
    println!("{{\"suite\":\"fs-flyer-v02a\",\"case\":\"{case}\",{payload}}}");
}

const RHO: f64 = 1.294;
const START: [f64; 4] = [13.0, 0.06, 0.1, 45.0];

#[test]
fn v02a_gate_passes_on_the_integrated_model() {
    let d = wright_openloop_v1();
    let t = d.trim(RHO, START).unwrap();
    let rep = linearize(&d, &t, RHO).unwrap();
    let poles: Vec<String> = rep
        .poles
        .iter()
        .map(|p| format!("[{},{}]", p.re, p.im))
        .collect();
    jlog(
        "gate-receipt",
        &format!(
            "\"poles\":[{}],\"t2_s\":{},\"m_alpha\":{},\"m_q\":{},\"derivs\":{:?}",
            poles.join(","),
            rep.time_to_double_s,
            rep.m_alpha_nm_per_rad,
            rep.m_q_nm_s_per_rad,
            rep.derivatives
        ),
    );
    let v = v02a_gate(&rep);
    assert!(
        v.unstable_mode_present,
        "A4: an unstable longitudinal mode must exist"
    );
    assert!(
        v.m_alpha_sign_ok,
        "A4: M_alpha must be positive (statically unstable): {}",
        rep.m_alpha_nm_per_rad
    );
    assert!(
        v.m_q_sign_ok,
        "A4: M_q must be negative (pitch damping): {}",
        rep.m_q_nm_s_per_rad
    );
    assert!(
        v.t2_in_band,
        "A4: time-to-double {} s outside the order band {:?}",
        rep.time_to_double_s, T2_BAND_S
    );
    assert!(v.passes());
}

#[test]
fn deficient_uncoupled_canard_scores_worse() {
    // ANTI-VACUITY (executed, plan DONE-WHEN): a model with canard-wing
    // interference effectively removed (canard displaced 8 m below the
    // wing system — same arms, same areas, mutual induction dead) must
    // score WORSE against the A4 claims than the coupled model. If it
    // scored the same, the gate could not distinguish coupling fidelity
    // and would be vacuous.
    let d = wright_openloop_v1();
    let t = d.trim(RHO, START).unwrap();
    let coupled = v02a_gate(&linearize(&d, &t, RHO).unwrap());
    let mut deficient = wright_openloop_v1();
    deficient.canard_z_m = [8.35, 9.05];
    let td = deficient.trim(RHO, START).unwrap();
    let unc = v02a_gate(&linearize(&deficient, &td, RHO).unwrap());
    jlog(
        "anti-vacuity",
        &format!(
            "\"coupled_score\":{},\"deficient_score\":{}",
            coupled.score, unc.score
        ),
    );
    assert!(
        unc.score > coupled.score + 0.05,
        "the deficient baseline must score WORSE: {} vs {}",
        unc.score,
        coupled.score
    );
}

#[test]
fn instability_sign_is_iyy_insensitive_across_declared_uncertainty() {
    // The anchors file declares Iyy Estimated +/-25% and claims the pole
    // SIGN is insensitive to it — execute that claim by rescaling the
    // q-dot row (Iyy enters the A matrix only there).
    let d = wright_openloop_v1();
    let t = d.trim(RHO, START).unwrap();
    let rep = linearize(&d, &t, RHO).unwrap();
    for scale in [0.75, 1.25] {
        let mut a = rep.a;
        for c in 0..4 {
            a[2][c] *= 1.0 / scale; // Iyy' = scale*Iyy => row / scale
        }
        // Rebuild poles through the public path: a scaled-Iyy report is
        // just the same matrix with the q-row rescaled; reuse eig via a
        // fresh linearize call is not possible (Iyy is a const), so we
        // check the DOMINANT sign through the trace/determinant route:
        // an unstable real mode survives iff p(0) = det(-A)... simplest
        // executable check: power iteration on the matrix exponential
        // surrogate (I + h A)^n from a fixed start grows.
        let h = 0.001;
        let mut x = [1.0, 0.5, 0.2, 0.1];
        let mut norm0 = 0.0;
        for step in 0..40_000 {
            let mut y = [0.0f64; 4];
            for (i, yi) in y.iter_mut().enumerate() {
                *yi = x[i] + h * (0..4).map(|j| a[i][j] * x[j]).sum::<f64>();
            }
            x = y;
            if step == 0 {
                norm0 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            }
        }
        let norm1 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            norm1 > norm0 * 10.0,
            "instability must survive Iyy scale {scale}: growth {norm1:.3e} vs {norm0:.3e}"
        );
    }
    jlog("iyy-insensitivity", &format!("\"iyy_nominal\":{IYY_KG_M2}"));
}

#[test]
fn eigensolver_matches_analytic_fixtures() {
    // Diagonal fixture: exact real eigenvalues in canonical order.
    let a = [
        [2.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, -3.0],
    ];
    let p = eig4(&a);
    let expect = [2.0, 0.5, -1.0, -3.0];
    for (pole, e) in p.iter().zip(expect) {
        assert!(
            (pole.re - e).abs() < 1e-8 && pole.im.abs() < 1e-8,
            "diag fixture: {pole:?} vs {e}"
        );
    }
    // Complex-pair fixture: rotation block (sigma +/- i*omega) plus two
    // reals — the classic unstable-oscillation shape.
    let (sg, om) = (0.3, 2.0);
    let b = [
        [sg, om, 0.0, 0.0],
        [-om, sg, 0.0, 0.0],
        [0.0, 0.0, -0.7, 0.0],
        [0.0, 0.0, 0.0, -1.4],
    ];
    let pb = eig4(&b);
    assert!((pb[0].re - sg).abs() < 1e-8 && (pb[0].im.abs() - om).abs() < 1e-8);
    assert!((pb[1].re - sg).abs() < 1e-8);
    assert!((pb[2].re + 0.7).abs() < 1e-8);
    assert!((pb[3].re + 1.4).abs() < 1e-8);
    jlog("eig-fixtures", "\"analytic_match\":true");
}

#[test]
fn poles_are_deterministic() {
    let d = wright_openloop_v1();
    let t = d.trim(RHO, START).unwrap();
    let a = linearize(&d, &t, RHO).unwrap();
    let b = linearize(&d, &t, RHO).unwrap();
    for (pa, pb) in a.poles.iter().zip(b.poles.iter()) {
        assert_eq!(pa.re.to_bits(), pb.re.to_bits());
        assert_eq!(pa.im.to_bits(), pb.im.to_bits());
    }
    jlog("determinism", "\"bitwise\":true");
}

#[test]
fn velocity_force_derivatives_exclude_gravity_at_fixed_attitude() {
    // G3: at a fixed geometry, flow and operating point, changing inertial
    // mass cannot change aerodynamic force derivatives. Gravity varies with
    // attitude, not with air velocity. The old alpha-dependent weight leaked
    // into all four velocity derivatives and violates this mass scaling.
    let design = wright_openloop_v1();
    let trim = design.trim(RHO, START).unwrap();
    let nominal = linearize(&design, &trim, RHO).unwrap();
    let mut heavier = design.clone();
    heavier.gross_mass_kg *= 1.7;
    // Deliberately retain the same operating point instead of re-trimming;
    // only the inertial mass/weight is changed, not aerodynamic state.
    let changed = linearize(&heavier, &trim, RHO).unwrap();
    for index in 0..4 {
        let original_force_derivative = design.gross_mass_kg * nominal.derivatives[index];
        let changed_force_derivative = heavier.gross_mass_kg * changed.derivatives[index];
        assert!(
            (original_force_derivative - changed_force_derivative).abs()
                < 1e-9 * (1.0 + original_force_derivative.abs()),
            "velocity derivative {index} contains mass-dependent gravity: \
             {original_force_derivative} vs {changed_force_derivative}"
        );
    }
    // Gravitational acceleration and its attitude derivative are independent
    // of body mass, while pitch-rate transport retains the same trim velocity.
    for row in 0..2 {
        assert_eq!(nominal.a[row][3], changed.a[row][3]);
    }
    let g = 9.80665;
    assert!((nominal.a[0][3] + g * trim.alpha_rad.cos()).abs() < 1e-13);
    assert!((nominal.a[1][3] + g * trim.alpha_rad.sin()).abs() < 1e-13);
}

#[test]
fn v02a_golden_digest() {
    let d = wright_openloop_v1();
    let t = d.trim(RHO, START).unwrap();
    let rep = linearize(&d, &t, RHO).unwrap();
    let mut payload = Vec::new();
    for p in &rep.poles {
        payload.extend_from_slice(&p.re.to_bits().to_le_bytes());
        payload.extend_from_slice(&p.im.to_bits().to_le_bytes());
    }
    payload.extend_from_slice(&rep.m_alpha_nm_per_rad.to_bits().to_le_bytes());
    payload.extend_from_slice(&rep.m_q_nm_s_per_rad.to_bits().to_le_bytes());
    let digest =
        fs_blake3::hash_domain("org.frankensim.fs-flyer.v02a-golden.v1", &payload).to_hex();
    jlog(
        "golden",
        &format!("\"digest\":\"{digest}\",\"t2\":{}", rep.time_to_double_s),
    );
    // Golden bump 2026-08-21 (bead guzez.7.2.1): det::-routed acos/
    // tanh (lane unification) shifted the trim point by ulps; the
    // pole golden follows the trim it linearizes about.
    // Golden bump 2026-10-28: correcting the extra half factor in ordinary
    // disk-induced wash shifts the native trim and its linearized poles;
    // all physical doubling-time gates remain unchanged.
    // Golden bump 2026-10-31: hold pitch fixed in velocity derivatives;
    // gravity belongs only in the attitude column. The original source
    // reproduces the old digest and fails the mass-scaling regression above.
    // Only x86_64 was measured; other ISA pins await native remeasurement.
    // Golden bump 2026-11-03: full rigid-point velocity replaces clamped
    // pitch incidence, and accepted washed flow supplies both circulation
    // and forces. The prior x86_64 digest was reproduced before correction;
    // only that measured pin changes and all physical gates remain intact.
    // Golden bump 2026-11-03: transverse circulatory lift corrects induced
    // drag and the trim linearization. Only the measured x86_64 pin changes.
    // Golden bump 2026-11-03: accepted-circulation continuation changes trim
    // roundoff and its linearization. Only the measured x86_64 pin changes;
    // doubling-time and derivative checks retain their physical bounds.
    // Golden bump 2026-12-19 (frankensim-bcvgd): native aarch64 remeasurement
    // of the not(x86_64) pin (unbumped since 2026-10-31) after the 2026-11-03
    // coupled-aero fixes, 2026-11-29 det::hypot + post-Nov-3 physics
    // (a067518451), and 2026-12-11 fs-ga det::no_fma::sin_cos / rotate_unit
    // (fe4fe836f8). Verified bit-identical in debug and release on aarch64
    // (t2 = 0.5748879028364831 s; all 6 physical/derivative gates pass);
    // x86_64 pin awaits native x86_64 remeasurement.
    #[cfg(target_arch = "x86_64")]
    const EXPECTED_DIGEST: &str =
        "37ed9c761ca8746db8dfddbdbd973dad73b1061d7c2a9f6aab6922f90ee832d4";
    #[cfg(not(target_arch = "x86_64"))]
    const EXPECTED_DIGEST: &str =
        "5d431ace238647d34ca6c204a09b6b5d070a1920ca418ddab1ad7772c177c427";
    assert_eq!(
        digest, EXPECTED_DIGEST,
        "V-02a pole golden moved — determinism regression or an \
         intentional model change requiring the golden-bump protocol"
    );
}
