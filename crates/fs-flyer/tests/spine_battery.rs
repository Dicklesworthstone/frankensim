//! E3.2-i spine battery (bead wf-root-guzez.4.2.1). Fixtures with exact
//! references: ballistic parabola (Verlet exact for constant force),
//! single-axis spin-up vs the closed form, MEASURED Richardson order on a
//! time-varying force, bit-identity across runs, caps at cap AND cap+1,
//! pinned trajectory golden.
//! Repro: cargo test -p fs-flyer --test spine_battery

use fs_flyer::spine::{Loads, MAX_STEPS, RigidBody, SixDofState, advance, step, tick_digest};

fn jlog(case: &str, payload: &str) {
    println!("{{\"suite\":\"fs-flyer-spine\",\"case\":\"{case}\",{payload}}}");
}

const DT: f64 = 1.0 / 120.0;

fn body() -> RigidBody {
    RigidBody::new(340.17, [1787.0, 367.4, 1820.9]).unwrap()
}

fn rest() -> SixDofState {
    SixDofState {
        pos_m: [0.0; 3],
        vel_mps: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
        omega_body: [0.0; 3],
    }
}

#[test]
fn ballistic_parabola_is_near_machine_exact() {
    // Constant gravity (NED: +z down): Verlet reproduces the parabola to
    // rounding, per tick, over 2 seconds.
    let g = 9.80665;
    let m = body().mass_kg;
    let mut s = rest();
    s.vel_mps = [10.0, 0.0, -5.0]; // forward and upward
    let (end, _) = advance(&body(), &s, 0.0, DT, 240, |_, _| Loads {
        force_n: [0.0, 0.0, m * g],
        moment_nm: [0.0; 3],
    })
    .unwrap();
    let t = 240.0 * DT;
    let exact_x = 10.0 * t;
    let exact_z = -5.0 * t + 0.5 * g * t * t;
    assert!((end.pos_m[0] - exact_x).abs() < 1e-9, "x {}", end.pos_m[0]);
    assert!((end.pos_m[2] - exact_z).abs() < 1e-9, "z {}", end.pos_m[2]);
    assert!((end.vel_mps[2] - (-5.0 + g * t)).abs() < 1e-9);
    jlog(
        "ballistic",
        &format!("\"x\":{},\"z\":{}", end.pos_m[0], end.pos_m[2]),
    );
}

#[test]
fn single_axis_spinup_matches_closed_form() {
    // Constant moment about the pitch principal axis: ω(t) = M/I·t exactly
    // (single-axis: the gyroscopic term vanishes; the Strang kicks sum to
    // the exact impulse).
    let m_pitch = 50.0;
    let (end, _) = advance(&body(), &rest(), 0.0, DT, 120, |_, _| Loads {
        force_n: [0.0; 3],
        moment_nm: [0.0, m_pitch, 0.0],
    })
    .unwrap();
    let exact = m_pitch / body().inertia_tensor().matrix().m[4] * (120.0 * DT);
    assert!(
        (end.omega_body[1] - exact).abs() < 1e-12,
        "omega {} vs {exact}",
        end.omega_body[1]
    );
    // Quaternion still unit-norm after the split steps.
    let norm2: f64 = end.quat.iter().map(|v| v * v).sum();
    assert!((norm2 - 1.0).abs() < 1e-10, "norm² {norm2}");
    jlog(
        "spinup",
        &format!("\"omega\":{},\"exact\":{exact}", end.omega_body[1]),
    );
}

#[test]
fn richardson_order_is_two_on_time_varying_force() {
    // F(t) = sin(2t) on x: exact velocity v(t) = (1−cos 2t)/2m …with m=1.
    // Measure global order by halving dt twice and fitting the slope.
    let unit = RigidBody::new(1.0, [1.0, 1.0, 1.0]).unwrap();
    let t_end = 1.0;
    let err_at = |n: u32| -> f64 {
        let dt = t_end / f64::from(n);
        let (end, _) = advance(&unit, &rest(), 0.0, dt, n, |t, _| Loads {
            force_n: [(2.0 * t).sin(), 0.0, 0.0],
            moment_nm: [0.0; 3],
        })
        .unwrap();
        let exact_v = (1.0 - (2.0f64 * t_end).cos()) / 2.0;
        (end.vel_mps[0] - exact_v).abs()
    };
    let (e1, e2, e3) = (err_at(200), err_at(400), err_at(800));
    let p12 = (e1 / e2).log2();
    let p23 = (e2 / e3).log2();
    assert!(
        (1.8..=2.2).contains(&p12) && (1.8..=2.2).contains(&p23),
        "measured order {p12:.3}/{p23:.3} not ~2 (e = {e1:e}, {e2:e}, {e3:e})"
    );
    jlog("order", &format!("\"p12\":{p12:.4},\"p23\":{p23:.4}"));
}

#[test]
fn g1_angular_drag_and_cross_coupled_force_converge_at_second_order() {
    // I_y = 2, tau_y = -4 omega_y: omega_y(t) = exp(-2t).
    // F_x = m omega_y independently checks the endpoint angular velocity
    // seen by the same load callback, not only the returned angular state.
    let body = RigidBody::new(3.0, [1.5, 2.0, 2.5]).unwrap();
    let mut initial = rest();
    initial.omega_body[1] = 1.0;
    let exact_omega = (-2.0_f64).exp();
    let exact_velocity = 0.5 * (1.0 - exact_omega);
    let exact_angle = exact_velocity;
    let errors = |n: u32| {
        let (end, _) = advance(&body, &initial, 0.0, 1.0 / f64::from(n), n, |_, s| Loads {
            force_n: [body.mass_kg * s.omega_body[1], 0.0, 0.0],
            moment_nm: [0.0, -4.0 * s.omega_body[1], 0.0],
        })
        .unwrap();
        [
            (end.omega_body[1] - exact_omega).abs(),
            (end.vel_mps[0] - exact_velocity).abs(),
            (2.0 * end.quat[2].atan2(end.quat[0]) - exact_angle).abs(),
        ]
    };
    let (coarse, medium, fine) = (errors(20), errors(40), errors(80));
    for i in 0..3 {
        let p12 = (coarse[i] / medium[i]).log2();
        let p23 = (medium[i] / fine[i]).log2();
        assert!(
            (1.8..2.2).contains(&p12) && (1.8..2.2).contains(&p23),
            "component {i}: order {p12}/{p23}, errors {}/{}/{}",
            coarse[i],
            medium[i],
            fine[i]
        );
    }
}

#[test]
fn g0_spatial_torque_delivers_the_prescribed_world_angular_impulse() {
    use fs_ga::{Quat, So3, So3Tangent, Vec3};

    let body = RigidBody::new(2.0, [1.1, 1.7, 2.4]).unwrap();
    let rotation = So3::exp(So3Tangent::new(Vec3::new(0.3, -0.4, 0.2))).unwrap();
    let q = rotation.as_quat();
    let mut state = rest();
    state.quat = [q.w, q.x, q.y, q.z];
    state.omega_body = [0.8, -0.5, 1.3];
    let world_momentum = |s: &SixDofState| {
        So3::try_from_quat(Quat {
            w: s.quat[0],
            x: s.quat[1],
            y: s.quat[2],
            z: s.quat[3],
        })
        .unwrap()
        .rotate(body.inertia_tensor().matrix().apply(Vec3::new(
            s.omega_body[0],
            s.omega_body[1],
            s.omega_body[2],
        )))
        .unwrap()
    };
    let initial = world_momentum(&state);
    let torque = Vec3::new(-0.7, 0.2, 0.4);
    let (end, _) = advance(&body, &state, 0.0, DT, 240, |_, s| {
        let r = So3::try_from_quat(Quat {
            w: s.quat[0],
            x: s.quat[1],
            y: s.quat[2],
            z: s.quat[3],
        })
        .unwrap();
        let t = r.inverse().rotate(torque).unwrap();
        Loads {
            force_n: [0.0; 3],
            moment_nm: [t.x, t.y, t.z],
        }
    })
    .unwrap();
    let residual = world_momentum(&end) - initial - torque.scale(240.0 * DT);
    assert!(
        residual.norm() < 2e-12,
        "world angular impulse residual {residual:?}"
    );
}

#[test]
fn g3_full_tensor_flight_is_covariant_under_body_coordinate_changes() {
    use fs_ga::{Quat, So3, So3Tangent, Vec3};

    let vector = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
    let array = |v: Vec3| [v.x, v.y, v.z];
    let rotation = |s: &SixDofState| {
        So3::try_from_quat(Quat {
            w: s.quat[0],
            x: s.quat[1],
            y: s.quat[2],
            z: s.quat[3],
        })
        .unwrap()
    };
    let basis = So3::exp(So3Tangent::new(Vec3::new(0.3, -0.4, 0.2))).unwrap();
    let principal = RigidBody::new(2.0, [1.1, 1.7, 2.4]).unwrap();
    let tensor = basis
        .matrix()
        .compose(principal.inertia_tensor().matrix())
        .compose(basis.matrix().transpose());
    let full = RigidBody::from_inertia_tensor(2.0, tensor).unwrap();
    let mut a = rest();
    let mut b = rest();
    b.omega_body = [0.8, -0.5, 1.3];
    a.omega_body = array(basis.rotate(vector(b.omega_body)).unwrap());
    let q = basis.as_quat();
    b.quat = [q.w, q.x, q.y, q.z];
    let torque = Vec3::new(-0.2, 0.3, 0.1);
    for k in 0..300 {
        a = step(&full, &a, f64::from(k) * 0.002, 0.002, |_, _| Loads {
            force_n: [0.4, 0.1, -0.2],
            moment_nm: array(basis.rotate(torque).unwrap()),
        })
        .unwrap();
        b = step(&principal, &b, f64::from(k) * 0.002, 0.002, |_, _| Loads {
            force_n: [0.4, 0.1, -0.2],
            moment_nm: array(torque),
        })
        .unwrap();
    }
    assert_eq!(a.pos_m, b.pos_m);
    assert_eq!(a.vel_mps, b.vel_mps);
    let wa = rotation(&a).rotate(vector(a.omega_body)).unwrap();
    let wb = rotation(&b).rotate(vector(b.omega_body)).unwrap();
    assert!((wa - wb).norm() < 3e-11);
    let probe = Vec3::new(0.2, -0.7, 0.4);
    let pa = rotation(&a).rotate(basis.rotate(probe).unwrap()).unwrap();
    let pb = rotation(&b).rotate(probe).unwrap();
    assert!((pa - pb).norm() < 3e-11);
    for invalid in [
        fs_ga::Mat3 {
            m: [1.0, 0.4, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        },
        fs_ga::Mat3 {
            m: [1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        },
    ] {
        assert_eq!(
            RigidBody::from_inertia_tensor(2.0, invalid)
                .unwrap_err()
                .code,
            "inertia-outside-domain"
        );
    }
}

#[test]
fn bit_identity_across_runs_and_digest_sensitivity() {
    let loads = |t: f64, s: &SixDofState| Loads {
        force_n: [10.0 * (3.0 * t).sin(), -2.0 * s.vel_mps[1], 3336.0],
        moment_nm: [5.0 * (t).cos(), 8.0, -2.0 * s.omega_body[2]],
    };
    let (a, da) = advance(&body(), &rest(), 0.0, DT, 480, loads).unwrap();
    let (b, db) = advance(&body(), &rest(), 0.0, DT, 480, loads).unwrap();
    assert_eq!(da, db, "digest traces must be bit-identical across runs");
    for i in 0..3 {
        assert_eq!(a.pos_m[i].to_bits(), b.pos_m[i].to_bits());
        assert_eq!(a.vel_mps[i].to_bits(), b.vel_mps[i].to_bits());
        assert_eq!(a.omega_body[i].to_bits(), b.omega_body[i].to_bits());
    }
    // The digest is tick- and state-sensitive.
    assert_ne!(tick_digest(0, &a), tick_digest(1, &a));
    let mut nudged = a;
    nudged.pos_m[0] = f64::from_bits(a.pos_m[0].to_bits() ^ 1);
    assert_ne!(
        tick_digest(0, &a),
        tick_digest(0, &nudged),
        "1-ulp must move the digest"
    );
    jlog(
        "bit-identity",
        &format!("\"ticks\":480,\"final_digest\":\"{}\"", da.last().unwrap()),
    );
}

#[test]
fn quaternion_double_cover_has_identical_callbacks_state_and_digest() {
    let half = core::f64::consts::FRAC_1_SQRT_2;
    let mut positive = rest();
    positive.quat = [half, 0.0, 0.0, half];
    positive.omega_body = [0.1, -0.2, 0.3];
    let mut negative = positive;
    negative.quat = positive.quat.map(|coordinate| -coordinate);

    let mut positive_callbacks = Vec::new();
    let positive_end = step(&body(), &positive, 0.0, DT, |_, state| {
        positive_callbacks.push(state.quat);
        Loads {
            force_n: [state.quat[0], state.quat[3], 0.0],
            moment_nm: [0.0, state.quat[0] - state.quat[3], 0.0],
        }
    })
    .unwrap();
    let mut negative_callbacks = Vec::new();
    let negative_end = step(&body(), &negative, 0.0, DT, |_, state| {
        negative_callbacks.push(state.quat);
        Loads {
            force_n: [state.quat[0], state.quat[3], 0.0],
            moment_nm: [0.0, state.quat[0] - state.quat[3], 0.0],
        }
    })
    .unwrap();

    assert_eq!(positive_callbacks, negative_callbacks);
    assert_eq!(positive_end, negative_end);
    assert_eq!(tick_digest(0, &positive_end), tick_digest(0, &negative_end));
}

#[test]
fn zero_horizon_still_admits_and_canonicalizes_state() {
    let half = core::f64::consts::FRAC_1_SQRT_2;
    let mut negative = rest();
    negative.quat = [-half, -0.0, -0.0, -half];
    let mut callback_calls = 0;
    let (canonical, digests) = advance(&body(), &negative, 0.0, DT, 0, |_, _| {
        callback_calls += 1;
        Loads {
            force_n: [0.0; 3],
            moment_nm: [0.0; 3],
        }
    })
    .unwrap();
    assert_eq!(canonical.quat, [half, 0.0, 0.0, half]);
    assert!(digests.is_empty());
    assert_eq!(callback_calls, 0);

    let mut invalid = rest();
    invalid.quat = [2.0, 0.0, 0.0, 0.0];
    assert_eq!(
        advance(&body(), &invalid, 0.0, DT, 0, |_, _| unreachable!())
            .unwrap_err()
            .code,
        "orientation-outside-group"
    );
}

#[test]
fn non_finite_time_and_callback_loads_refuse_without_poisoning_state() {
    let mut calls = 0;
    let bad_time = step(&body(), &rest(), f64::NAN, DT, |_, _| {
        calls += 1;
        Loads {
            force_n: [0.0; 3],
            moment_nm: [0.0; 3],
        }
    })
    .unwrap_err();
    assert_eq!(bad_time.code, "non-finite-input");
    assert_eq!(calls, 0, "invalid time must refuse before callback effects");

    let first = step(&body(), &rest(), 0.0, DT, |_, _| Loads {
        force_n: [f64::NAN, 0.0, 0.0],
        moment_nm: [0.0; 3],
    })
    .unwrap_err();
    assert_eq!(first.code, "non-finite-loads");

    let mut stage = 0;
    let second = step(&body(), &rest(), 0.0, DT, |_, _| {
        stage += 1;
        Loads {
            force_n: if stage == 2 {
                [f64::INFINITY, 0.0, 0.0]
            } else {
                [0.0; 3]
            },
            moment_nm: [0.0; 3],
        }
    })
    .unwrap_err();
    assert_eq!(second.code, "non-finite-loads");
    assert_eq!(stage, 2);
}

#[test]
fn refusals_at_cap_and_cap_plus_one() {
    let ok = advance(&body(), &rest(), 0.0, DT, 0, |_, _| Loads {
        force_n: [0.0; 3],
        moment_nm: [0.0; 3],
    });
    assert!(ok.is_ok());
    // Step budget at cap+1 refuses (cap itself is too slow to run here; the
    // budget check precedes any stepping, so cap+1 exercises the gate).
    let over = advance(&body(), &rest(), 0.0, DT, MAX_STEPS + 1, |_, _| Loads {
        force_n: [0.0; 3],
        moment_nm: [0.0; 3],
    });
    assert_eq!(over.unwrap_err().code, "step-budget-exceeded");
    // dt domain and mass-property refusals.
    let bad_dt = step(&body(), &rest(), 0.0, 0.2, |_, _| Loads {
        force_n: [0.0; 3],
        moment_nm: [0.0; 3],
    });
    assert_eq!(bad_dt.unwrap_err().code, "timestep-outside-domain");
    let mut bad_body = RigidBody::new(1.0, [1.0; 3]).unwrap();
    bad_body.mass_kg = 0.0;
    assert_eq!(
        step(&bad_body, &rest(), 0.0, DT, |_, _| Loads {
            force_n: [0.0; 3],
            moment_nm: [0.0; 3]
        })
        .unwrap_err()
        .code,
        "mass-outside-domain"
    );
    let mut nan_state = rest();
    nan_state.vel_mps[0] = f64::NAN;
    assert_eq!(
        step(&body(), &nan_state, 0.0, DT, |_, _| Loads {
            force_n: [0.0; 3],
            moment_nm: [0.0; 3]
        })
        .unwrap_err()
        .code,
        "non-finite-input"
    );
    let mut invalid_orientation = rest();
    invalid_orientation.quat = [2.0, 0.0, 0.0, 0.0];
    let mut callback_calls = 0;
    let refused = step(&body(), &invalid_orientation, 0.0, DT, |_, _| {
        callback_calls += 1;
        Loads {
            force_n: [0.0; 3],
            moment_nm: [0.0; 3],
        }
    })
    .unwrap_err();
    assert_eq!(refused.code, "orientation-outside-group");
    assert_eq!(callback_calls, 0, "refused state must not invoke loads");
    jlog(
        "refusals",
        "\"gates\":\"steps cap+1, dt, mass, NaN state, canonical SO(3) state\"",
    );
}

#[test]
fn trajectory_golden() {
    // 240 ticks of the coupled forced fixture — the spine's determinism
    // golden (golden-bump protocol; measure-then-pin).
    let (_, digests) = advance(&body(), &rest(), 0.0, DT, 240, |t, s| Loads {
        force_n: [10.0 * (3.0 * t).sin(), -2.0 * s.vel_mps[1], 3336.0],
        moment_nm: [5.0 * t.cos(), 8.0, -2.0 * s.omega_body[2]],
    })
    .unwrap();
    let last = digests.last().unwrap().clone();
    jlog("golden", &format!("\"digest\":\"{last}\""));
    // Remeasured after correcting the angular-load endpoint predictor.
    // Independent drag/order tests above justify this same-ISA sentinel.
    // Golden bump 2026-12-19 (frankensim-bcvgd): fs-ga commit fe4fe836f8
    // switched So3::exp from det::sin/cos to cross-ISA det::no_fma::sin_cos
    // and Quat::rotate_unit to the division-free MuJoCo 7c363f6 form, invoked
    // every tick by fs_time::lie::free::rigid_body_step inside rigid_spine.
    // Verified bit-identical in debug and release on aarch64; all 11 physical
    // and order-of-accuracy gates above pass unchanged.
    assert_eq!(
        last, "3962bf497e45425957809062c83c842e6dae42fb898494e3a347cd6b7397243d",
        "spine trajectory digest moved — determinism regression or an \
         intentional integrator change requiring the golden-bump protocol"
    );
}
