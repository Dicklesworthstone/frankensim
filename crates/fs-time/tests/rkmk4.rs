//! Gauntlet G0/G1/G5 tests for the fixed-step SO(3) RKMK integrators.

use core::f64::consts::{PI, TAU};
use fs_ga::{GaError, Quat, So3, So3Tangent, Vec3, so3_right_jacobian, so3_right_jacobian_inverse};
use fs_math::det;
use fs_time::lie::{LieStepError, rkmk4_rigid_body_step, rkmk4_so3_step, so3_dexp_inv};

const INERTIA: Vec3 = Vec3 {
    x: 1.0,
    y: 2.0,
    z: 3.0,
};
const INITIAL_SPIN: Vec3 = Vec3 {
    x: 1.2,
    y: 0.7,
    z: 0.9,
};

#[test]
fn g0_right_dexp_inverse_is_smooth_through_the_switch_and_pi() {
    let axis = Vec3::new(2.0, -3.0, 6.0).scale(1.0 / 7.0);
    let rate = Vec3::new(0.7, -0.4, 0.6);
    for angle in [0.0, 1e-12, 1e-6, 1e-2, 1.0, 1.74, 1.75, 1.76, 2.9, PI] {
        let r = axis.scale(angle);
        let omega = so3_right_jacobian(So3Tangent::new(r)).unwrap().apply(rate);
        let recovered = so3_dexp_inv(r, omega).unwrap();
        assert!((recovered - rate).norm() <= 1e-14, "angle={angle}");
    }

    let z_axis = Vec3::new(0.0, 0.0, 1.0);
    let cutoff = 1.75_f64.to_bits();
    let below = so3_dexp_inv(z_axis.scale(f64::from_bits(cutoff - 1)), rate).unwrap();
    let above = so3_dexp_inv(z_axis.scale(f64::from_bits(cutoff + 1)), rate).unwrap();
    assert!((below - above).norm() < 2e-15);

    let raw = so3_right_jacobian_inverse(So3Tangent::new(z_axis.scale(PI))).unwrap();
    let c_pi = (1.0 - raw.m[0]) / (PI * PI);
    assert!((c_pi - 1.0 / (PI * PI)).abs() <= f64::EPSILON / 8.0);
    assert_eq!(raw.m[3], 0.5 * PI);
}

#[test]
fn g0_principal_dexp_wraps_while_the_raw_inverse_refuses_full_turns() {
    let axis = Vec3::new(0.0, 0.0, 1.0);
    let omega = Vec3::new(0.7, -0.4, 0.6);
    for (raw, principal) in [(TAU + 0.25, 0.25), (PI + 0.25, 0.25 - PI), (3.0 * PI, PI)] {
        assert_eq!(
            so3_dexp_inv(axis.scale(raw), omega).unwrap(),
            so3_dexp_inv(axis.scale(principal), omega).unwrap()
        );
    }
    for full_turn in [TAU, -TAU, 2.0 * TAU] {
        let r = axis.scale(full_turn);
        assert_eq!(so3_dexp_inv(r, omega).unwrap(), omega);
        assert!(matches!(
            so3_right_jacobian_inverse(So3Tangent::new(r)),
            Err(GaError::IllConditioned { .. })
        ));
    }
    assert!(so3_dexp_inv(Vec3::new(f64::NAN, 0.0, 0.0), omega).is_err());
    assert!(so3_dexp_inv(Vec3::default(), Vec3::new(f64::INFINITY, 0.0, 0.0)).is_err());
}

#[test]
fn g0_rkmk4_attitude_supplies_stage_time_and_body_orientation() {
    let base = So3::exp(So3Tangent::new(Vec3::new(0.4, -0.2, 0.7))).unwrap();
    let axis = Vec3::new(1.0, 0.0, 0.0);
    let (time, h) = (1.0, 0.25);
    let mut calls = 0;
    let attitude = rkmk4_so3_step(base, time, h, |t, stage| {
        let elapsed = t - time;
        // A left multiplication about a fixed space axis. The exact
        // integrated angle is (t² - time²)/2.
        assert_eq!(elapsed, [0.0, 0.125, 0.125, 0.25][calls]);
        if calls == 0 {
            assert_eq!(stage, base);
        }
        calls += 1;
        stage.inverse().rotate(axis.scale(t)).unwrap()
    })
    .unwrap();
    let expected = base
        .space_plus(So3Tangent::new(axis.scale(h * (time + 0.5 * h))))
        .unwrap();
    assert_eq!(calls, 4);
    assert!(attitude.body_minus(expected).unwrap().angular.norm() < 1e-14);

    let past_pi = PI + 0.5;
    let attitude = rkmk4_so3_step(base, 0.0, past_pi, |_, _| axis).unwrap();
    let expected = base
        .body_plus(So3Tangent::new(axis.scale(past_pi)))
        .unwrap();
    assert!(attitude.body_minus(expected).unwrap().angular.norm() < 1e-14);
    assert!(matches!(
        rkmk4_so3_step(base, 0.0, TAU, |_, _| axis),
        Err(LieStepError::Group(GaError::IllConditioned { .. }))
    ));
    assert!(rkmk4_so3_step(base, 0.0, 0.0, |_, _| axis).is_err());
    assert!(rkmk4_so3_step(base, f64::MAX, f64::MAX, |_, _| axis).is_err());
    assert!(rkmk4_rigid_body_step(base, axis, Vec3::new(1.0, 0.0, 1.0), h).is_err());
}

fn momentum(w: Vec3) -> Vec3 {
    Vec3::new(w.x, 2.0 * w.y, 3.0 * w.z)
}

fn naive_step(r: So3, w: Vec3, h: f64) -> (So3, Vec3) {
    // Integrate the same Euler equations without the chart differential in
    // the attitude stages. This is the uncorrected exponential update.
    let euler = |w: Vec3| {
        let torque = momentum(w).cross(w);
        Vec3::new(torque.x, torque.y / 2.0, torque.z / 3.0)
    };
    let a = w;
    let b = w + euler(a).scale(h / 2.0);
    let c = w + euler(b).scale(h / 2.0);
    let d = w + euler(c).scale(h);
    let increment = (a + b.scale(2.0) + c.scale(2.0) + d).scale(h / 6.0);
    let w_next =
        w + (euler(a) + euler(b).scale(2.0) + euler(c).scale(2.0) + euler(d)).scale(h / 6.0);
    (r.body_plus(So3Tangent::new(increment)).unwrap(), w_next)
}

#[test]
fn g1_poinsot_orientation_is_fourth_order_and_invariant_drift_refines() {
    // Independent Poinsot reference at t=10. Use w=(A cn(u), A sn(u), C dn(u)),
    // A²=1.93, C²=5.84/6, m=3.86/5.84, u=F(asin(0.7/A)|m)+Ct.
    // Reconstruct a ZXZ attitude in the spatial-momentum frame from
    // cos(theta)=Lz/|L|, psi=atan2(Lx,Ly), and the quadrature of
    // phi'=|L|(Lx²/Ix+Ly²/Iy)/(Lx²+Ly²). Rotate the result back to R(0)=I.
    // SciPy elliptic functions and adaptive quadrature give this endpoint;
    // independent DOP853 integration agreed within 6e-15 per coordinate.
    let reference = So3::try_from_quat(Quat {
        w: 0.850_988_247_677_927_4,
        x: 0.285_841_673_148_560_3,
        y: 0.414_067_509_915_956_9,
        z: 0.150_537_827_265_047_16,
    })
    .unwrap();
    let spatial_momentum = momentum(INITIAL_SPIN);
    let energy = 0.5 * spatial_momentum.dot(INITIAL_SPIN);
    let mut previous: Option<[f64; 4]> = None;
    for steps in [40, 80, 160, 320] {
        let h = 10.0 / f64::from(steps);
        let mut r = So3::identity();
        let mut w = INITIAL_SPIN;
        let (mut naive_r, mut naive_w) = (r, w);
        let (mut energy_drift, mut momentum_drift) = (0.0_f64, 0.0_f64);
        for _ in 0..steps {
            (r, w) = rkmk4_rigid_body_step(r, w, INERTIA, h).unwrap();
            (naive_r, naive_w) = naive_step(naive_r, naive_w, h);
            let body = momentum(w);
            energy_drift = energy_drift.max((0.5 * body.dot(w) - energy).abs());
            momentum_drift =
                momentum_drift.max((r.rotate(body).unwrap() - spatial_momentum).norm());
        }
        let errors = [
            r.body_minus(reference).unwrap().angular.norm(),
            energy_drift,
            momentum_drift,
            naive_r.body_minus(reference).unwrap().angular.norm(),
        ];
        assert!(errors.into_iter().all(|e| e.is_finite() && e > 0.0));
        if let Some(coarse) = previous {
            let orders = core::array::from_fn::<_, 4, _>(|i| {
                det::ln(coarse[i] / errors[i]) / core::f64::consts::LN_2
            });
            assert!(
                orders[..3].iter().all(|&p| p >= 3.95),
                "steps={steps}, orders={orders:?}"
            );
            assert!(
                (1.95..=2.1).contains(&orders[3]),
                "steps={steps}, orders={orders:?}"
            );
        }
        previous = Some(errors);
    }
    let [attitude_error, energy_drift, momentum_drift, _] = previous.unwrap();
    assert!(attitude_error < 1e-7 && energy_drift < 1e-7 && momentum_drift < 1e-6);
}

#[test]
fn g5_rkmk4_fixed_order_quaternion_and_spin_bits() {
    let run = || {
        let (mut r, mut w) = (So3::identity(), INITIAL_SPIN);
        for _ in 0..16 {
            (r, w) = rkmk4_rigid_body_step(r, w, INERTIA, 1.0 / 8_388_608.0).unwrap();
        }
        let q = r.as_quat();
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for value in [q.w, q.x, q.y, q.z, w.x, w.y, w.z] {
            for byte in value.to_bits().to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    };
    assert_eq!(run(), 0x82b8_54d9_a2c0_f4ef);
    assert_eq!(run(), 0x82b8_54d9_a2c0_f4ef);
}
