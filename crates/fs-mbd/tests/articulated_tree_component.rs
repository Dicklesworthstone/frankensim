//! Conformance, tangent, zero-allocation, energy-closure, convergence-order,
//! and state-charter integration tests for [`ArticulatedTreeComponent`].
//!
//! Uses a test-only thread-local `GlobalAlloc` forwarding wrapper (matching
//! `articulated_workspace_ldlt.rs` and `fs-system/tests/mechanism_components.rs`)
//! so [`check_zero_alloc_propose`] measures real heap allocations (`0` warm).
//! The production module `fs_mbd::component::articulated` enforces
//! `#![forbid(unsafe_code)]`.

#![deny(unsafe_code)]

use core::cell::Cell;
use std::alloc::{GlobalAlloc, Layout, System as SysAlloc};
use std::sync::Arc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{Mat3, Se3, So3, Twist, Vec3};
use fs_math::det;
use fs_mbd::articulated::joint_dynamics::JointLimitPolicy;
use fs_mbd::articulated::{
    ArticulatedError, ArticulatedModel, BaseState, JointLimits, JointModel, Link, SpatialInertia,
    forward_kinematics,
};
use fs_mbd::component::articulated::{
    ArticulatedJointSpec, ArticulatedLinkSpec, ArticulatedTreeComponent, ArticulatedTreeConfig,
    ArticulatedTreeError, ArticulatedTreeState, build_tree_from_link_specs, link_world_velocities,
};
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_zero_alloc_propose,
};
use fs_ports::component::{Component, Proposal};

struct CountingAlloc;

thread_local! {
    static COUNT_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    let _ = COUNT_ACTIVE.try_with(|active| {
        if active.get() {
            let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: forwards every allocator call unchanged to `std::alloc::System`
// while incrementing a thread-local counter that does not allocate.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { SysAlloc.dealloc(ptr, layout) }
    }
}

fn allocations_of(f: &mut dyn FnMut()) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    COUNT_ACTIVE.with(|a| a.set(true));
    f();
    COUNT_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(Cell::get)
}

fn with_cx<T>(seed: u64, f: impl FnOnce(&Cx<'_>) -> T) -> T {
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new();
    let key = StreamKey {
        seed,
        kernel_id: 17,
        tile: 0,
        iteration: 0,
    };
    pool.scope(|arena| {
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

fn diag_mat3(ix: f64, iy: f64, iz: f64) -> Mat3 {
    Mat3 {
        m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
    }
}

/// Build a 2-link planar compound double pendulum hanging along `-Y` with
/// revolute axes along `+Z` (matching the analytic Euler-Lagrange oracle).
#[allow(clippy::too_many_arguments)]
fn build_double_pendulum_model(
    d1: f64,
    d2: f64,
    k1: f64,
    k2: f64,
    r1: f64,
    r2: f64,
    arm1: f64,
    arm2: f64,
) -> Arc<ArticulatedModel> {
    let (m1, l1) = (1.2, 0.5);
    let i1 = m1 * l1 * l1 / 12.0;
    let (m2, l2) = (0.8, 0.4);
    let i2 = m2 * l2 * l2 / 12.0;
    let z_axis = Vec3::new(0.0, 0.0, 1.0);

    let mut j1 = JointModel::revolute(z_axis, None).expect("j1");
    let mut j2 = JointModel::revolute(z_axis, None).expect("j2");
    if d1 > 0.0 {
        j1 = j1.with_damping(d1).expect("d1");
    }
    if d2 > 0.0 {
        j2 = j2.with_damping(d2).expect("d2");
    }
    if k1 > 0.0 {
        j1 = j1
            .with_stiffness(k1)
            .expect("k1")
            .with_spring_ref(r1)
            .expect("r1");
    }
    if k2 > 0.0 {
        j2 = j2
            .with_stiffness(k2)
            .expect("k2")
            .with_spring_ref(r2)
            .expect("r2");
    }
    if arm1 > 0.0 {
        j1 = j1.with_armature(arm1).expect("arm1");
    }
    if arm2 > 0.0 {
        j2 = j2.with_armature(arm2).expect("arm2");
    }

    // Physically realizable thin-rod principal inertia (i_x = i_z = i_rod, i_y = small).
    let link1 = Link::new(
        "link_1",
        None,
        Se3::identity(),
        j1,
        SpatialInertia::new(m1, Vec3::new(0.0, -0.5 * l1, 0.0), diag_mat3(i1, 0.002, i1))
            .expect("inertia1"),
    );
    let offset12 = Se3::from_parts(So3::identity(), Vec3::new(0.0, -l1, 0.0)).expect("se3");
    let link2 = Link::new(
        "link_2",
        Some(0),
        offset12,
        j2,
        SpatialInertia::new(m2, Vec3::new(0.0, -0.5 * l2, 0.0), diag_mat3(i2, 0.001, i2))
            .expect("inertia2"),
    );
    Arc::new(ArticulatedModel::new(vec![link1, link2]).expect("model"))
}

/// Independent textbook Euler-Lagrange RK4 step for the conservative compound
/// double pendulum (`m1=1.2, l1=0.5, m2=0.8, l2=0.4, g=9.80665`).
fn analytic_double_pendulum_accel(q: [f64; 2], v: [f64; 2]) -> [f64; 2] {
    let (m1, l1, lc1) = (1.2, 0.5, 0.25);
    let i1 = m1 * l1 * l1 / 12.0;
    let (m2, l2, lc2) = (0.8, 0.4, 0.20);
    let i2 = m2 * l2 * l2 / 12.0;
    let g = 9.80665;

    let (q1, q2) = (q[0], q[1]);
    let (v1, v2) = (v[0], v[1]);
    let c2 = det::cos(q2);
    let s2 = det::sin(q2);
    let s1 = det::sin(q1);
    let s12 = det::sin(q1 + q2);

    let m11 = i1 + m1 * lc1 * lc1 + i2 + m2 * (l1 * l1 + lc2 * lc2 + 2.0 * l1 * lc2 * c2);
    let m12 = i2 + m2 * (lc2 * lc2 + l1 * lc2 * c2);
    let m22 = i2 + m2 * lc2 * lc2;

    let h = -m2 * l1 * lc2 * s2;
    let c_1 = h * v2 * (2.0 * v1 + v2);
    let c_2 = -h * v1 * v1;
    let g_1 = (m1 * lc1 + m2 * l1) * g * s1 + m2 * lc2 * g * s12;
    let g_2 = m2 * lc2 * g * s12;

    let rhs1 = -(c_1 + g_1);
    let rhs2 = -(c_2 + g_2);
    let det_m = m11 * m22 - m12 * m12;
    [
        (m22 * rhs1 - m12 * rhs2) / det_m,
        (-m12 * rhs1 + m11 * rhs2) / det_m,
    ]
}

fn analytic_double_pendulum_rk4(q: [f64; 2], v: [f64; 2], dt: f64) -> ([f64; 2], [f64; 2]) {
    let a1 = analytic_double_pendulum_accel(q, v);
    let q2 = [q[0] + 0.5 * dt * v[0], q[1] + 0.5 * dt * v[1]];
    let v2 = [v[0] + 0.5 * dt * a1[0], v[1] + 0.5 * dt * a1[1]];
    let a2 = analytic_double_pendulum_accel(q2, v2);
    let q3 = [q[0] + 0.5 * dt * v2[0], q[1] + 0.5 * dt * v2[1]];
    let v3 = [v[0] + 0.5 * dt * a2[0], v[1] + 0.5 * dt * a2[1]];
    let a3 = analytic_double_pendulum_accel(q3, v3);
    let q4 = [q[0] + dt * v3[0], q[1] + dt * v3[1]];
    let v4 = [v[0] + dt * a3[0], v[1] + dt * a3[1]];
    let a4 = analytic_double_pendulum_accel(q4, v4);
    let qn = [
        q[0] + (dt / 6.0) * (v[0] + 2.0 * v2[0] + 2.0 * v3[0] + v4[0]),
        q[1] + (dt / 6.0) * (v[1] + 2.0 * v2[1] + 2.0 * v3[1] + v4[1]),
    ];
    let vn = [
        v[0] + (dt / 6.0) * (a1[0] + 2.0 * a2[0] + 2.0 * a3[0] + a4[0]),
        v[1] + (dt / 6.0) * (a1[1] + 2.0 * a2[1] + 2.0 * a3[1] + a4[1]),
    ];
    (qn, vn)
}

#[test]
fn articulated_tree_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ArticulatedTreeComponent>();
    assert_send_sync::<ArticulatedTreeState>();
    assert_send_sync::<ArticulatedTreeConfig>();
    assert_send_sync::<ArticulatedTreeError>();
}

#[test]
fn component_conformance_and_partial_eq_ignores_scratch() {
    let model = build_double_pendulum_model(0.35, 0.22, 4.0, 2.5, 0.1, -0.05, 0.04, 0.02);
    let config = ArticulatedTreeConfig::default()
        .with_gravity(Vec3::new(0.0, -9.80665, 0.0))
        .with_aux_counts(2, 3);
    let comp = ArticulatedTreeComponent::new(model, config).expect("component");

    let mut state = ArticulatedTreeState::with_aux(
        vec![0.45, -0.7],
        vec![1.3, -2.1],
        vec![true, false],
        vec![0.25, -0.5, 1.0],
    );
    let unprepared_clone = state.clone();
    state.prepare_for(&comp);
    assert!(state.has_prepared_scratch());
    assert!(!unprepared_clone.has_prepared_scratch());
    assert_eq!(state, unprepared_clone, "PartialEq must ignore scratch");

    let stale = ArticulatedTreeState::with_aux(
        vec![-1.2, 0.9],
        vec![-3.0, 4.2],
        vec![false, true],
        vec![9.0, 8.0, 7.0],
    );
    // Inputs: [joint_0_torque, joint_1_torque, heat_T_K]
    let inputs = [1.5, -0.9, 300.0];
    let case = Case {
        state: &state,
        stale: &stale,
        dt_s: 0.005,
        inputs: &inputs,
    };

    with_cx(101, |cx| {
        check_component(&comp, &case, cx).expect("check_component passed");
    });
}

#[test]
fn port_tangent_matches_fd_and_exact_adjoint_including_wrenches_and_ball() {
    // 1. Damped, sprung, armature-loaded double pendulum (dt = 0.01 s).
    let model = build_double_pendulum_model(0.35, 0.22, 4.0, 2.5, 0.1, -0.05, 0.04, 0.02);
    let config = ArticulatedTreeConfig::default().with_gravity(Vec3::new(0.0, -9.80665, 0.0));
    let comp = ArticulatedTreeComponent::new(Arc::clone(&model), config).expect("comp");
    let state = comp
        .state_from(vec![0.45, -0.7], vec![1.3, -2.1])
        .expect("state");
    let stale = comp
        .state_from(vec![-0.3, 0.2], vec![0.1, -0.4])
        .expect("stale");
    let inputs = [1.5, -0.9, 295.0];
    let case = Case {
        state: &state,
        stale: &stale,
        dt_s: 0.01,
        inputs: &inputs,
    };

    with_cx(202, |cx| {
        check_port_tangent(&comp, &case, 1.0e-7, 1.0e-9, cx)
            .expect("double pendulum PortTangent conforms");
    });

    // 2. With external body-wrench power ports and 2 substeps.
    let w_config = ArticulatedTreeConfig::default()
        .with_gravity(Vec3::new(0.0, -9.80665, 0.0))
        .with_body_wrench_ports(true)
        .with_substeps(2);
    let w_comp = ArticulatedTreeComponent::new(model, w_config).expect("w_comp");
    // 2 joint + 2 * (3 torque + 3 force) + 1 heat = 15 inputs.
    assert_eq!(w_comp.input_len(), 15);
    let w_inputs = [
        0.8, -0.6, // joint 0, joint 1
        0.2, -0.1, 0.4, 1.1, -0.7, 0.3, // link 0 torque + force
        -0.3, 0.2, -0.25, -0.5, 0.9, -0.4,  // link 1 torque + force
        300.0, // heat sink temperature [K]
    ];
    let w_case = Case {
        state: &state,
        stale: &stale,
        dt_s: 0.008,
        inputs: &w_inputs,
    };
    with_cx(203, |cx| {
        check_component(&w_comp, &w_case, cx).expect("body-wrench check_component passed");
        check_port_tangent(&w_comp, &w_case, 1.0e-7, 1.0e-9, cx)
            .expect("body-wrench PortTangent conforms");
    });

    // 3. Spherical 3-DoF Ball joint exercising RKMK4 SO(3) dexpinv tangent/adjoint.
    let ball_joint = JointModel::ball()
        .with_damping(0.15)
        .expect("damping")
        .with_stiffness(3.0)
        .expect("stiffness")
        .with_armature(0.02)
        .expect("armature");
    let ball_link = Link::new(
        "pendulum_ball",
        None,
        Se3::identity(),
        ball_joint,
        SpatialInertia::new(1.5, Vec3::new(0.0, 0.0, -0.3), diag_mat3(0.08, 0.11, 0.05))
            .expect("ball inertia"),
    );
    let ball_model = Arc::new(ArticulatedModel::new(vec![ball_link]).expect("ball model"));
    let ball_comp = ArticulatedTreeComponent::new(
        ball_model,
        ArticulatedTreeConfig::default().with_gravity(Vec3::new(0.0, 0.0, -9.80665)),
    )
    .expect("ball comp");
    let q0 = So3::exp(fs_ga::So3Tangent::new(Vec3::new(0.25, -0.35, 0.15))).expect("exp");
    let q0_q = *q0.as_quat();
    let b_state = ball_comp
        .state_from(vec![q0_q.w, q0_q.x, q0_q.y, q0_q.z], vec![0.9, -1.2, 0.6])
        .expect("b_state");
    let b_stale = ball_comp.initial_state();
    let b_inputs = [0.4, -0.5, 0.2, 293.15];
    let b_case = Case {
        state: &b_state,
        stale: &b_stale,
        dt_s: 0.01,
        inputs: &b_inputs,
    };
    with_cx(204, |cx| {
        check_component(&ball_comp, &b_case, cx).expect("ball check_component passed");
        check_port_tangent(&ball_comp, &b_case, 1.0e-7, 1.0e-9, cx)
            .expect("ball PortTangent conforms");
    });
}

#[test]
fn zero_alloc_warm_propose_with_damping_limits_and_wrenches() {
    let lim = JointLimits::new(-1.0, 1.0, 100.0, 500.0).expect("limits");
    let pol = JointLimitPolicy::unilateral(0.05, 0.0, 1.0e-3).expect("policy");
    let z_axis = Vec3::new(0.0, 0.0, 1.0);
    let j1 = JointModel::revolute(z_axis, Some(lim))
        .expect("j1")
        .with_limit_policy(pol)
        .expect("pol")
        .with_damping(0.3)
        .expect("d")
        .with_frictionloss(0.05)
        .expect("fl")
        .with_armature(0.03)
        .expect("arm");
    let j2 = JointModel::revolute(z_axis, Some(lim))
        .expect("j2")
        .with_limit_policy(pol)
        .expect("pol")
        .with_damping(0.2)
        .expect("d")
        .with_stiffness(2.0)
        .expect("k");
    let l1 = Link::new(
        "upper",
        None,
        Se3::identity(),
        j1,
        SpatialInertia::new(1.0, Vec3::new(0.0, -0.25, 0.0), diag_mat3(0.02, 0.01, 0.02))
            .expect("i1"),
    );
    let l2 = Link::new(
        "lower",
        Some(0),
        Se3::from_parts(So3::identity(), Vec3::new(0.0, -0.5, 0.0)).expect("se3"),
        j2,
        SpatialInertia::new(0.7, Vec3::new(0.0, -0.2, 0.0), diag_mat3(0.01, 0.005, 0.01))
            .expect("i2"),
    );
    let model = Arc::new(ArticulatedModel::new(vec![l1, l2]).expect("model"));
    let comp = ArticulatedTreeComponent::new(
        model,
        ArticulatedTreeConfig::default()
            .with_gravity(Vec3::new(0.0, -9.80665, 0.0))
            .with_body_wrench_ports(true)
            .with_substeps(2),
    )
    .expect("comp");

    // Start inside unilateral stop cushion (`q1 = 0.98 > 1.0 - 0.05`).
    let state = comp
        .state_from(vec![0.98, -0.4], vec![0.5, -0.8])
        .expect("state");
    let stale = ArticulatedTreeState::new(vec![-0.1, 0.2], vec![0.0, 0.0]);
    let inputs = [
        0.5, -0.3, 0.1, 0.0, 0.2, 0.0, -0.4, 0.1, -0.1, 0.2, 0.0, 0.3, 0.1, -0.2, 300.0,
    ];
    let case = Case {
        state: &state,
        stale: &stale,
        dt_s: 0.002,
        inputs: &inputs,
    };

    with_cx(303, |cx| {
        check_zero_alloc_propose(&comp, &case, 2, 50, allocations_of, cx)
            .expect("warm propose performs strictly zero heap allocations");
    });
}

#[test]
fn compound_double_pendulum_matches_reference_rkmk4_and_conserves_energy_5s() {
    let model = build_double_pendulum_model(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    // 5.0 s at dt = 0.001 s with 4 RKMK4 substeps (effective h = 2.5e-4 s).
    let comp = ArticulatedTreeComponent::new(
        model,
        ArticulatedTreeConfig::default()
            .with_gravity(Vec3::new(0.0, -9.80665, 0.0))
            .with_substeps(4),
    )
    .expect("comp");

    let mut cur = comp
        .state_from(vec![0.6, -0.4], vec![0.0, 0.0])
        .expect("init");
    let mut next = comp.initial_state();
    let mut outputs = vec![0.0; comp.output_len()];
    let inputs = [0.0, 0.0, 293.15];

    let e0 = comp.stored_energy_j(&cur).expect("e0");
    let mut ref_q = [0.6, -0.4];
    let mut ref_v = [0.0, 0.0];
    let mut max_energy_drift = 0.0_f64;
    let mut max_pos_diff = 0.0_f64;
    let mut sum_numerical_loss = 0.0_f64;

    let dt = 0.001;
    let h = dt / 4.0;
    let steps = 5_000;

    with_cx(404, |cx| {
        for _ in 0..steps {
            let Proposal::Step(receipt) = comp
                .propose(&cur, dt, &inputs, &mut next, &mut outputs, cx)
                .expect("step")
            else {
                panic!("unexpected Shorten");
            };
            assert_eq!(receipt.dissipated_j, 0.0);
            assert_eq!(receipt.entropy_generated_j_per_k, 0.0);
            sum_numerical_loss += receipt.numerical_loss_j;
            core::mem::swap(&mut cur, &mut next);

            for _ in 0..4 {
                (ref_q, ref_v) = analytic_double_pendulum_rk4(ref_q, ref_v, h);
            }
            let e = comp.stored_energy_j(&cur).expect("energy");
            max_energy_drift = max_energy_drift.max((e - e0).abs());
            max_pos_diff = max_pos_diff
                .max((cur.qpos[0] - ref_q[0]).abs())
                .max((cur.qpos[1] - ref_q[1]).abs());
        }
    });

    assert!(
        max_energy_drift <= 1.0e-12,
        "5 s energy residual {max_energy_drift:.3e} J exceeded 1e-12 J"
    );
    assert!(
        sum_numerical_loss.abs() <= 1.0e-12,
        "cumulative numerical_loss_j {sum_numerical_loss:.3e} J exceeded 1e-12 J"
    );
    assert!(
        max_pos_diff <= 1.0e-12,
        "5 s trajectory diverged from reference Euler-Lagrange RK4 by {max_pos_diff:.3e} rad"
    );
    // Independent IEEE-754 Python oracle cross-check at t = 5.0 s:
    assert!((cur.qpos[0] - 0.056_428_111_264_060).abs() <= 1.0e-11);
    assert!((cur.qpos[1] - 0.662_163_084_842_425).abs() <= 1.0e-11);
}

/// Closed-form convergence-order oracle backing the row in
/// `data/validation/component_oracles.json` (`expected_order = 4.0`,
/// `observed_order = 3.995222`, `tolerance = 0.2`).
#[test]
fn harmonic_torsional_pendulum_rkmk4_temporal_order_oracle() {
    let i_body = 0.25;
    let armature = 0.05;
    let i_eff = i_body + armature;
    let stiffness = 12.0;
    let omega = det::sqrt(stiffness / i_eff);
    let horizon = 1.0;
    let q_init = 0.7;
    let v_init = -0.3;
    let q_exact = q_init * det::cos(omega * horizon) + (v_init / omega) * det::sin(omega * horizon);
    let v_exact = -q_init * omega * det::sin(omega * horizon) + v_init * det::cos(omega * horizon);

    let joint = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
        .expect("joint")
        .with_stiffness(stiffness)
        .expect("stiffness")
        .with_armature(armature)
        .expect("armature");
    let link = Link::new(
        "rotor",
        None,
        Se3::identity(),
        joint,
        SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), diag_mat3(0.2, 0.2, i_body))
            .expect("inertia"),
    );
    let model = Arc::new(ArticulatedModel::new(vec![link]).expect("model"));
    let comp =
        ArticulatedTreeComponent::new(model, ArticulatedTreeConfig::default()).expect("comp");

    let ns = [20usize, 40, 80, 160];
    let mut errors = [0.0_f64; 4];
    with_cx(505, |cx| {
        for (slot, &n) in ns.iter().enumerate() {
            let dt = horizon / (n as f64);
            let mut cur = comp.state_from(vec![q_init], vec![v_init]).expect("init");
            let mut next = comp.initial_state();
            let mut outputs = vec![0.0; comp.output_len()];
            let inputs = [0.0, 300.0];
            for _ in 0..n {
                let _ = comp
                    .propose(&cur, dt, &inputs, &mut next, &mut outputs, cx)
                    .expect("step");
                core::mem::swap(&mut cur, &mut next);
            }
            let dq = cur.qpos[0] - q_exact;
            let dv = cur.qvel[0] - v_exact;
            errors[slot] = det::sqrt(dq * dq + dv * dv);
        }
    });

    let mut sum_order = 0.0;
    for i in 0..3 {
        let p = (errors[i] / errors[i + 1]).log2();
        assert!(
            (p - 4.0).abs() <= 0.05,
            "step pair {i} order {p:.6} outside [3.95, 4.05]"
        );
        sum_order += p;
    }
    let observed = sum_order / 3.0;
    assert!(
        (observed - 4.0).abs() <= 0.2,
        "observed order {observed:.6} outside tolerance 0.2 of 4.0"
    );
}

#[test]
fn state_charter_roundtrip_corruption_refusal_and_identity_sensitivity() {
    let base_model = build_double_pendulum_model(0.2, 0.1, 1.5, 0.0, 0.0, 0.0, 0.05, 0.01);
    let base_cfg = ArticulatedTreeConfig::default()
        .with_gravity(Vec3::new(0.0, -9.80665, 0.0))
        .with_aux_counts(2, 2);
    let comp = ArticulatedTreeComponent::new(Arc::clone(&base_model), base_cfg).expect("comp");

    let charter = ArticulatedTreeComponent::STATE_CHARTER.expect("STATE_CHARTER declared");
    assert_eq!(charter.codec_version, 1);

    let orig = ArticulatedTreeState::with_aux(
        vec![0.33, -0.77],
        vec![-1.15, 2.45],
        vec![true, false],
        vec![0.125, -0.875],
    );
    let mut words = Vec::new();
    assert!(comp.encode_state(&orig, &mut words));
    let decoded = comp.decode_state(&words).expect("decode succeeds");
    assert_eq!(decoded, orig);
    // Exact IEEE-754 bitwise continuation after decode.
    with_cx(606, |cx| {
        let inputs = [0.6, -0.4, 300.0];
        let (mut a, mut b) = (comp.initial_state(), comp.initial_state());
        let (mut out_a, mut out_b) = (vec![0.0; comp.output_len()], vec![0.0; comp.output_len()]);
        let _ = comp
            .propose(&orig, 0.002, &inputs, &mut a, &mut out_a, cx)
            .unwrap();
        let _ = comp
            .propose(&decoded, 0.002, &inputs, &mut b, &mut out_b, cx)
            .unwrap();
        assert_eq!(a.qpos[0].to_bits(), b.qpos[0].to_bits());
        assert_eq!(a.qpos[1].to_bits(), b.qpos[1].to_bits());
        assert_eq!(a.qvel[0].to_bits(), b.qvel[0].to_bits());
        assert_eq!(a.qvel[1].to_bits(), b.qvel[1].to_bits());
    });

    // Corruption refusals: truncated, trailing word, invalid bool word, NaN.
    assert!(comp.decode_state(&words[..words.len() - 1]).is_none());
    let mut trailing = words.clone();
    trailing.push(0);
    assert!(comp.decode_state(&trailing).is_none());
    let mut bad_bool = words.clone();
    bad_bool[4 + 2 + 2] = 2;
    assert!(comp.decode_state(&bad_bool).is_none());
    let mut bad_nan = words.clone();
    bad_nan[4] = f64::NAN.to_bits();
    assert!(comp.decode_state(&bad_nan).is_none());

    // Identity words must change on armature, damping, gravity, or base mutations.
    let mut id_base = Vec::new();
    comp.identity_words(&mut id_base);

    let arm_model = build_double_pendulum_model(0.2, 0.1, 1.5, 0.0, 0.0, 0.0, 0.06, 0.01);
    let comp_arm = ArticulatedTreeComponent::new(arm_model, base_cfg).expect("comp_arm");
    let mut id_arm = Vec::new();
    comp_arm.identity_words(&mut id_arm);
    assert_ne!(
        id_base, id_arm,
        "armature mutation must alter identity_words"
    );

    let comp_grav = ArticulatedTreeComponent::new(
        Arc::clone(&base_model),
        base_cfg.with_gravity(Vec3::new(0.0, -3.721, 0.0)),
    )
    .expect("comp_grav");
    let mut id_grav = Vec::new();
    comp_grav.identity_words(&mut id_grav);
    assert_ne!(
        id_base, id_grav,
        "gravity mutation must alter identity_words"
    );

    let shifted_base = BaseState {
        world_from_base: Se3::identity(),
        twist_body: Twist::new(Vec3::new(0.0, 0.0, 0.1), Vec3::new(0.0, 0.0, 0.0)),
        acceleration_body: Twist::zero(),
    };
    let comp_moved = ArticulatedTreeComponent::new(base_model, base_cfg.with_base(shifted_base))
        .expect("comp_moved");
    let mut id_moved = Vec::new();
    comp_moved.identity_words(&mut id_moved);
    assert_ne!(
        id_base, id_moved,
        "base twist mutation must alter identity_words"
    );
}

#[test]
fn damped_and_friction_tree_emits_heat_and_positive_entropy() {
    let model = build_double_pendulum_model(0.4, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let comp = ArticulatedTreeComponent::new(
        model,
        ArticulatedTreeConfig::default().with_gravity(Vec3::new(0.0, -9.80665, 0.0)),
    )
    .expect("comp");
    let state = comp
        .state_from(vec![0.5, -0.3], vec![2.0, -1.5])
        .expect("state");
    let mut next = comp.initial_state();
    let mut outputs = vec![0.0; comp.output_len()];
    let t_k = 300.0;
    let dt = 0.002;
    let inputs = [0.0, 0.0, t_k];

    with_cx(707, |cx| {
        let Proposal::Step(receipt) = comp
            .propose(&state, dt, &inputs, &mut next, &mut outputs, cx)
            .expect("step")
        else {
            panic!("unexpected Shorten");
        };
        assert!(receipt.dissipated_j > 0.0, "dissipation must be positive");
        assert_eq!(comp.heat_port_index(), 2);
        let heat_q_dot = outputs[2];
        assert!(heat_q_dot < 0.0, "heat must leave through the heat port");
        assert!((heat_q_dot * dt + receipt.dissipated_j).abs() <= 1.0e-15);
        assert!((receipt.entropy_generated_j_per_k - receipt.dissipated_j / t_k).abs() <= 1.0e-15);
        assert!(receipt.stored_change_j < 0.0, "mechanical energy decreases");
    });
}

fn assembly_link_spec(
    name: &str,
    parent: Option<usize>,
    joint: ArticulatedJointSpec,
) -> ArticulatedLinkSpec {
    ArticulatedLinkSpec {
        name: name.to_owned(),
        parent,
        joint,
        mass_kg: 2.0,
        principal_inertia_com: [0.4, 0.5, 0.6],
        initial_position_world: [0.0; 3],
        initial_orientation_wxyz: [1.0, 0.0, 0.0, 0.0],
        initial_linear_velocity_world: [0.0; 3],
        initial_angular_velocity_world: [0.0; 3],
        position_limits: None,
        limit_compliance: None,
        damping: 0.0,
        stiffness: 0.0,
        spring_ref: 0.0,
        armature: 0.0,
        frictionloss: 0.0,
        body_gravcomp: 0.0,
    }
}

fn xyz(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// G0: a moving, rotated root is represented once, with world linear and body
/// angular generalized velocities; a compatible scalar child retains its pose.
#[test]
fn free_root_link_specs_reproduce_declared_centroid_poses_and_world_twists() {
    let root_rotation =
        So3::exp(fs_ga::So3Tangent::new(Vec3::new(0.35, -0.2, 0.15))).expect("root rotation");
    let root_position = Vec3::new(1.2, -2.1, 0.7);
    let root_velocity = Vec3::new(-0.4, 0.6, 1.1);
    let root_omega_body = Vec3::new(0.4, -0.7, 0.2);
    let root_omega_world = root_rotation.rotate(root_omega_body).expect("root spin");
    let relative_rotation =
        So3::exp(fs_ga::So3Tangent::new(Vec3::new(0.0, 0.0, 0.4))).expect("relative rotation");
    let child_rotation = root_rotation
        .compose(relative_rotation)
        .expect("child rotation");
    let offset_world = child_rotation
        .rotate(Vec3::new(0.6, -0.2, 0.4))
        .expect("offset");
    let child_omega_world = root_omega_world
        + child_rotation
            .rotate(Vec3::new(0.0, 0.0, -0.3))
            .expect("relative spin");

    let mut root = assembly_link_spec("free_root", None, ArticulatedJointSpec::Free);
    let quat = root_rotation.as_quat();
    root.initial_orientation_wxyz = [quat.w, quat.x, quat.y, quat.z];
    root.initial_position_world = xyz(root_position);
    root.initial_linear_velocity_world = xyz(root_velocity);
    root.initial_angular_velocity_world = xyz(root_omega_world);
    let mut child = assembly_link_spec(
        "hinged_child",
        Some(0),
        ArticulatedJointSpec::Revolute {
            axis: [0.0, 0.0, 1.0],
        },
    );
    let quat = child_rotation.as_quat();
    child.initial_orientation_wxyz = [quat.w, quat.x, quat.y, quat.z];
    child.initial_position_world = xyz(root_position + offset_world);
    child.initial_linear_velocity_world =
        xyz(root_velocity + child_omega_world.cross(offset_world));
    child.initial_angular_velocity_world = xyz(child_omega_world);
    let specs = [root, child];
    let (model, qpos, qvel) = build_tree_from_link_specs(&specs).expect("free-root tree");
    assert_eq!((model.qpos_count(), model.dof_count()), (8, 7));
    assert_eq!(&qpos[..3], &specs[0].initial_position_world);
    assert_eq!(&qvel[..3], &specs[0].initial_linear_velocity_world);
    for (actual, expected) in qvel[3..6].iter().zip(xyz(root_omega_body)) {
        assert!((actual - expected).abs() < 2.0e-15);
    }
    assert!((qpos[7] - 0.4).abs() < 2.0e-15);
    assert!((qvel[6] + 0.3).abs() < 2.0e-15);
    assert_eq!(model.links()[0].parent_from_child_zero(), Se3::identity());
    assert_eq!(
        model.links()[0].inertia().center_of_mass(),
        Vec3::new(0.0, 0.0, 0.0)
    );

    let base = BaseState::stationary(Se3::identity());
    let kin = forward_kinematics(&model, base, &qpos, &qvel).expect("kinematics");
    let state = ArticulatedTreeState::new(qpos, qvel);
    for (link, spec) in specs.iter().enumerate() {
        let centroid = kin.world_from_link[link]
            .transform_point(model.links()[link].inertia().center_of_mass())
            .expect("centroid");
        for (actual, expected) in xyz(centroid).iter().zip(spec.initial_position_world) {
            assert!((actual - expected).abs() < 3.0e-15, "link {link} centroid");
        }
        let expected_rotation = [root_rotation, child_rotation][link];
        let relative = expected_rotation
            .inverse()
            .compose(kin.world_from_link[link].rotation())
            .expect("orientation error");
        assert!(
            relative.log().angular.norm() < 2.0e-15,
            "link {link} orientation"
        );
        let (velocity, omega) =
            link_world_velocities(&model, base, &state, link).expect("world twist");
        for (actual, expected) in velocity.iter().zip(spec.initial_linear_velocity_world) {
            assert!((actual - expected).abs() < 3.0e-15, "link {link} velocity");
        }
        for (actual, expected) in omega.iter().zip(spec.initial_angular_velocity_world) {
            assert!((actual - expected).abs() < 3.0e-15, "link {link} spin");
        }
    }
}

/// G1: independent Newton equations for two masses on a frictionless slider:
/// m_root a_root = -tau, m_child a_child = F + tau, plus common world gravity.
#[test]
fn free_root_child_force_and_joint_effort_match_two_mass_newton_oracle() {
    let rotation = So3::exp(fs_ga::So3Tangent::new(Vec3::new(0.2, -0.3, 0.4))).expect("rotation");
    let axis_world = rotation
        .rotate(Vec3::new(1.0, 0.0, 0.0))
        .expect("world axis");
    let root_position = Vec3::new(0.5, -0.75, 1.25);
    let root_velocity = Vec3::new(0.2, -0.3, 0.1);
    let gravity = Vec3::new(0.1, -0.4, -9.81);
    let relative_speed = -0.4;
    let (root_mass, child_mass) = (2.5, 1.5);
    let (force, effort, dt) = (3.3, 1.2, 0.05);
    let mut root = assembly_link_spec("carrier", None, ArticulatedJointSpec::Free);
    let quat = rotation.as_quat();
    root.initial_orientation_wxyz = [quat.w, quat.x, quat.y, quat.z];
    root.initial_position_world = xyz(root_position);
    root.initial_linear_velocity_world = xyz(root_velocity);
    root.mass_kg = root_mass;
    let mut child = assembly_link_spec(
        "slider",
        Some(0),
        ArticulatedJointSpec::Prismatic {
            axis: [1.0, 0.0, 0.0],
        },
    );
    child.initial_orientation_wxyz = root.initial_orientation_wxyz;
    child.initial_position_world = xyz(root_position + axis_world);
    child.initial_linear_velocity_world = xyz(root_velocity + axis_world.scale(relative_speed));
    child.mass_kg = child_mass;
    let (model, qpos, qvel) = build_tree_from_link_specs(&[root, child]).expect("tree");
    let config = ArticulatedTreeConfig::default()
        .with_gravity(gravity)
        .with_body_wrench_ports(true);
    let comp = ArticulatedTreeComponent::new(Arc::clone(&model), config).expect("component");
    let state = comp.state_from(qpos, qvel).expect("state");
    let mut next = comp.initial_state();
    let mut outputs = vec![0.0; comp.output_len()];
    // Generalized root force/torque (6), slider effort (1), root and child
    // body torque/force (6 each), then heat. The child force is along its
    // COM offset, so applying it at the link origin introduces no moment.
    assert_eq!(comp.input_len(), 20);
    let mut inputs = [0.0; 20];
    inputs[6] = effort;
    inputs[16] = force;
    inputs[19] = 300.0;

    let root_accel = gravity + axis_world.scale(-effort / root_mass);
    let relative_accel = (force + effort) / child_mass + effort / root_mass;
    let expected_root_delta = root_velocity.scale(dt) + root_accel.scale(0.5 * dt * dt);
    let expected_relative_delta = relative_speed * dt + 0.5 * relative_accel * dt * dt;
    let expected_root_velocity = root_velocity + root_accel.scale(dt);
    let expected_relative_speed = relative_speed + relative_accel * dt;
    with_cx(808, |cx| {
        let Proposal::Step(receipt) = comp
            .propose(&state, dt, &inputs, &mut next, &mut outputs, cx)
            .expect("coupled free-root step")
        else {
            panic!("unexpected Shorten");
        };
        for (actual, expected) in next.qpos[..3]
            .iter()
            .zip(xyz(root_position + expected_root_delta))
        {
            assert!((actual - expected).abs() < 2.0e-12, "root position");
        }
        for (actual, expected) in next.qvel[..3].iter().zip(xyz(expected_root_velocity)) {
            assert!((actual - expected).abs() < 2.0e-12, "root velocity");
        }
        assert!((next.qpos[7] - expected_relative_delta).abs() < 2.0e-12);
        assert!((next.qvel[6] - expected_relative_speed).abs() < 2.0e-12);
        assert!(next.qvel[3..6].iter().all(|w| w.abs() < 2.0e-12));
        let (child_velocity, _) =
            link_world_velocities(&model, config.base, &next, 1).expect("child velocity");
        let expected_child_velocity =
            expected_root_velocity + axis_world.scale(expected_relative_speed);
        for (actual, expected) in child_velocity.iter().zip(xyz(expected_child_velocity)) {
            assert!((actual - expected).abs() < 3.0e-12, "child velocity");
        }
        let expected_work = effort * expected_relative_delta
            + force * (axis_world.dot(expected_root_delta) + expected_relative_delta);
        assert!((receipt.stored_change_j - expected_work).abs() < 2.0e-12);
        assert!((dt * (effort * outputs[6] + force * outputs[16]) - expected_work).abs() < 2.0e-12);
        assert_eq!(receipt.dissipated_j, 0.0);
        let case = Case {
            state: &state,
            stale: &comp.initial_state(),
            dt_s: dt,
            inputs: &inputs,
        };
        check_component(&comp, &case, cx).expect("free-root component conformance");
    });
}

#[test]
fn free_root_link_specs_refuse_nonroot_and_scalar_joint_parameters() {
    let root = assembly_link_spec("root", None, ArticulatedJointSpec::Free);
    let child = assembly_link_spec("child", Some(0), ArticulatedJointSpec::Free);
    assert!(matches!(
        build_tree_from_link_specs(&[root.clone(), child]),
        Err(ArticulatedTreeError::Articulated(
            ArticulatedError::NonRootFreeJoint { link: 1 }
        ))
    ));
    for invalid in 0..7 {
        let mut spec = root.clone();
        match invalid {
            0 => spec.position_limits = Some((-1.0, 1.0)),
            1 => spec.limit_compliance = Some(0.1),
            2 => spec.damping = 0.1,
            3 => spec.stiffness = 0.1,
            4 => spec.spring_ref = 0.1,
            5 => spec.armature = 0.1,
            _ => spec.damping = f64::NAN,
        }
        assert!(matches!(
            build_tree_from_link_specs(&[spec]),
            Err(ArticulatedTreeError::InvalidConfig {
                field: "link.free_joint",
                ..
            })
        ));
    }
}

#[test]
fn passive_body_gravcomp_conserves_energy_matches_rkmk4_tangent_and_is_zero_alloc() {
    use fs_mbd::component::ArticulatedTreeIntegrator;
    use fs_ports::component::PortTangent;

    let inertia = SpatialInertia::new(2.0, Vec3::new(0.5, 0.0, 0.0), diag_mat3(0.05, 0.2, 0.2))
        .expect("inertia");
    let g = Vec3::new(0.0, -9.80665, 0.0);

    // 1. Exact weightless equilibrium at body_gravcomp = 1.0 (horizontal rod stays at rest).
    let link_full = Link::new(
        "arm".to_string(),
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
        inertia,
    )
    .with_gravcomp(1.0)
    .expect("gc");
    let model_full = Arc::new(ArticulatedModel::new(vec![link_full]).expect("model"));
    let cfg = ArticulatedTreeConfig::default().with_gravity(g).with_substeps(2);
    let comp_full = ArticulatedTreeComponent::new(model_full, cfg).expect("comp full");
    let old = comp_full.initial_state();
    let mut next = comp_full.initial_state();
    let inputs = [0.0, 300.0];
    let mut outputs = vec![0.0; comp_full.output_len()];
    with_cx(101, |cx| {
        let prop = comp_full
            .propose(&old, 0.05, &inputs, &mut next, &mut outputs, cx)
            .expect("propose weightless");
        assert!(matches!(prop, Proposal::Step(_)));
        assert!(next.qpos[0].abs() < 1.0e-14, "qpos={}", next.qpos[0]);
        assert!(next.qvel[0].abs() < 1.0e-14, "qvel={}", next.qvel[0]);
    });

    // 2. Partial gravcomp = 0.5 matches half-gravity dynamics, exact PortTangent, conformance, and 0 warm allocs!
    let link_half = Link::new(
        "arm".to_string(),
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
        inertia,
    )
    .with_gravcomp(0.5)
    .expect("gc");
    let model_half = Arc::new(ArticulatedModel::new(vec![link_half]).expect("model"));
    let comp_half = ArticulatedTreeComponent::new(Arc::clone(&model_half), cfg).expect("comp half");
    let link_ref = Link::new(
        "arm".to_string(),
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("rev"),
        inertia,
    );
    let comp_ref = ArticulatedTreeComponent::new(
        Arc::new(ArticulatedModel::new(vec![link_ref]).expect("ref")),
        ArticulatedTreeConfig::default()
            .with_gravity(g.scale(0.5))
            .with_substeps(2),
    )
    .expect("comp ref");

    let s0 = comp_half.state_from(vec![0.3], vec![-0.4]).expect("s0");
    let mut s_half = comp_half.initial_state();
    let mut s_ref = comp_ref.initial_state();
    let mut out_half = vec![0.0; comp_half.output_len()];
    let mut out_ref = vec![0.0; comp_ref.output_len()];
    let drive = [0.7, 300.0];
    with_cx(102, |cx| {
        let p_h = comp_half
            .propose(&s0, 0.02, &drive, &mut s_half, &mut out_half, cx)
            .expect("propose half");
        let p_r = comp_ref
            .propose(&s0, 0.02, &drive, &mut s_ref, &mut out_ref, cx)
            .expect("propose ref");
        assert!((s_half.qpos[0] - s_ref.qpos[0]).abs() < 1.0e-13);
        assert!((s_half.qvel[0] - s_ref.qvel[0]).abs() < 1.0e-13);
        if let (Proposal::Step(rh), Proposal::Step(rr)) = (p_h, p_r) {
            assert!((rh.stored_change_j - rr.stored_change_j).abs() < 1.0e-13);
        }
        // Full Component v1 conformance + PortTangent check!
        let case = Case {
            state: &s0,
            stale: &comp_half.initial_state(),
            dt_s: 0.02,
            inputs: &drive,
        };
        check_component(&comp_half, &case, cx).expect("gravcomp conformance");
        let d_in = [1.0, 0.0];
        let mut d_out_jvp = vec![0.0; comp_half.output_len()];
        comp_half
            .jvp(&s0, 0.02, &drive, &d_in, &mut d_out_jvp, cx)
            .expect("jvp");
        let eps = 1.0e-6;
        let mut s_p = comp_half.initial_state();
        let mut s_m = comp_half.initial_state();
        let mut o_p = vec![0.0; comp_half.output_len()];
        let mut o_m = vec![0.0; comp_half.output_len()];
        comp_half
            .propose(&s0, 0.02, &[drive[0] + eps, 300.0], &mut s_p, &mut o_p, cx)
            .expect("fd+");
        comp_half
            .propose(&s0, 0.02, &[drive[0] - eps, 300.0], &mut s_m, &mut o_m, cx)
            .expect("fd-");
        for k in 0..d_out_jvp.len() {
            let fd = (o_p[k] - o_m[k]) / (2.0 * eps);
            assert!((d_out_jvp[k] - fd).abs() < 1.0e-7, "jvp[{k}]={} fd={fd}", d_out_jvp[k]);
        }
        // Zero warm allocations on propose!
        let allocs = allocations_of(&mut || {
            let _ = comp_half
                .propose(&s0, 0.02, &drive, &mut s_half, &mut out_half, cx)
                .expect("warm");
        });
        assert_eq!(allocs, 0, "warm gravcomp propose must not allocate");
    });

    // 3. act_gravcomp == true with body_gravcomp != 0 still refuses cleanly.
    let link_act = Link::new(
        "arm".to_string(),
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
            .expect("rev")
            .with_act_gravcomp(true),
        inertia,
    )
    .with_gravcomp(0.5)
    .expect("gc");
    let model_act = Arc::new(ArticulatedModel::new(vec![link_act]).expect("act model"));
    assert!(matches!(
        ArticulatedTreeComponent::new(model_act, cfg.with_integrator(ArticulatedTreeIntegrator::Rkmk4)),
        Err(ArticulatedTreeError::UnsupportedGravityCompensation { link: 0, .. })
    ));
}

#[test]
fn discrete_metric_lane_handles_rigid_stops_coulomb_stiction_warmstart_and_ball_spec() {
    use fs_mbd::articulated::JointKind;
    use fs_mbd::component::ArticulatedTreeIntegrator;
    use fs_ports::component::PortTangent;

    let inertia = SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), diag_mat3(0.3, 0.3, 0.5))
        .expect("inertia");
    let lim = JointLimits::new(-0.2, 0.2, 100.0, 100.0).expect("lim");
    // Rigid zero-compliance unilateral stop (compliance = 0.0) + Coulomb frictionloss = 1.5 N·m!
    let j = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), Some(lim))
        .expect("rev")
        .with_limit_policy(JointLimitPolicy::unilateral(0.0, 0.0, 0.0).expect("rigid"))
        .expect("lp")
        .with_frictionloss(1.5)
        .expect("fl")
        .with_armature(0.05)
        .expect("arm");
    let model = Arc::new(
        ArticulatedModel::new(vec![Link::new(
            "rotor".to_string(),
            None,
            Se3::identity(),
            j,
            inertia,
        )])
        .expect("model"),
    );

    // RKMK4 refuses compliance == 0.0; DiscreteMetric admits it!
    assert!(matches!(
        ArticulatedTreeComponent::new(Arc::clone(&model), ArticulatedTreeConfig::default()),
        Err(ArticulatedTreeError::RigidStopRequiresCompliance { link: 0 })
    ));
    let dm_cfg = ArticulatedTreeConfig::default()
        .with_discrete_metric()
        .with_aux_counts(0, 8);
    let comp = ArticulatedTreeComponent::new(Arc::clone(&model), dm_cfg).expect("dm comp");

    // 1. Sub-threshold torque |tau| = 1.0 < frictionloss = 1.5 holds exact static stiction (v == 0)!
    let s0 = comp.initial_state();
    let mut s1 = comp.initial_state();
    let mut out = vec![0.0; comp.output_len()];
    with_cx(201, |cx| {
        comp.propose(&s0, 0.01, &[1.0, 300.0], &mut s1, &mut out, cx)
            .expect("stiction step");
        assert!(s1.qvel[0].abs() < 1.0e-7, "exact stiction v={}", s1.qvel[0]);
        assert!(s1.qpos[0].abs() < 1.0e-9, "exact stiction q={}", s1.qpos[0]);

        // 2. Drive hard (tau = 8.0 >> 1.5) into rigid upper stop q = 0.2: arrests without penetrating!
        let mut cur = s0.clone();
        let mut nxt = comp.initial_state();
        for _ in 0..80 {
            let prop = comp
                .propose(&cur, 0.005, &[8.0, 300.0], &mut nxt, &mut out, cx)
                .expect("drive into rigid stop");
            if let Proposal::Step(r) = prop {
                assert!(r.dissipated_j >= 0.0);
                assert!(r.entropy_generated_j_per_k >= 0.0);
            }
            core::mem::swap(&mut cur, &mut nxt);
        }
        assert!(
            cur.qpos[0] >= 0.199 && cur.qpos[0] <= 0.20001,
            "rigid stop must arrest cleanly at 0.2, got q={}",
            cur.qpos[0]
        );
        assert!(cur.qvel[0].abs() < 1.0e-4, "arrested v={}", cur.qvel[0]);
        // Warmstart recorded solved constraint multiplier (rigid stop reaction balancing tau = 8.0)!
        assert!(
            cur.warmstart[0] > 6.0 && cur.warmstart[0] <= 8.5,
            "expected rigid-stop multiplier in (6.0, 8.5], got {:?}",
            cur.warmstart
        );

        // 3. Component v1 conformance (incl. retry purity with stale state) + zero warm heap allocs!
        let case = Case {
            state: &cur,
            stale: &comp.initial_state(),
            dt_s: 0.005,
            inputs: &[8.0, 300.0],
        };
        check_component(&comp, &case, cx).expect("discrete_metric conformance");

        let mut warm_dst = comp.initial_state();
        let _ = comp
            .propose(&cur, 0.005, &[8.0, 300.0], &mut warm_dst, &mut out, cx)
            .expect("prime");
        let allocs = allocations_of(&mut || {
            let _ = comp
                .propose(&cur, 0.005, &[8.0, 300.0], &mut warm_dst, &mut out, cx)
                .expect("warm dm");
        });
        assert_eq!(allocs, 0, "warm discrete_metric propose must not allocate");

        // 4. PortTangent refuses DiscreteMetric cleanly.
        let mut d_out = vec![0.0; comp.output_len()];
        assert!(matches!(
            comp.jvp(&cur, 0.005, &[8.0, 300.0], &[1.0, 0.0], &mut d_out, cx),
            Err(ArticulatedTreeError::InvalidConfig {
                field: "integrator",
                ..
            })
        ));
    });

    // 5. build_tree_from_link_specs supports ArticulatedJointSpec::Ball.
    let mut ball_spec = assembly_link_spec("gimbal", None, ArticulatedJointSpec::Ball);
    let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;
    ball_spec.initial_orientation_wxyz = [inv_s2, 0.0, 0.0, inv_s2];
    ball_spec.initial_angular_velocity_world = [0.0, 0.0, 2.5];
    ball_spec.position_limits = Some((0.0, 1.2));
    let (ball_model, bq, bv) = build_tree_from_link_specs(&[ball_spec]).expect("ball spec");
    assert_eq!(ball_model.links()[0].joint().kind(), JointKind::Ball);
    assert_eq!(ball_model.links()[0].joint().effective_ball_cone_limit(), Some(1.2));
    assert_eq!(bq.len(), 4);
    assert!((bq[0] - inv_s2).abs() < 1.0e-14 && (bq[3] - inv_s2).abs() < 1.0e-14);
    assert!((bv[2] - 2.5).abs() < 1.0e-14);
    assert!(matches!(
        dm_cfg.integrator,
        ArticulatedTreeIntegrator::DiscreteMetric { .. }
    ));
}

#[test]
fn discrete_metric_class_implicit_poly_damping_and_ball_cone_lock() {
    use fs_ports::component::Class;

    // 1. Class contract: Rkmk4 is Smooth, DiscreteMetric is NonSmooth.
    let jm = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None)
        .expect("rev")
        .with_damping(0.2)
        .expect("d0")
        .with_damping_poly([5.0, 2.0])
        .expect("dpoly");
    let model = Arc::new(
        ArticulatedModel::new(vec![Link::new(
            "rotor",
            None,
            Se3::identity(),
            jm,
            SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), diag_mat3(0.2, 0.2, 0.2))
                .expect("inertia"),
        )])
        .expect("model"),
    );
    let smooth_comp = ArticulatedTreeComponent::new(
        Arc::clone(&model),
        ArticulatedTreeConfig::default(),
    )
    .expect("smooth");
    let dm_comp = ArticulatedTreeComponent::new(
        Arc::clone(&model),
        ArticulatedTreeConfig::default().with_discrete_metric(),
    )
    .expect("dm");
    assert_eq!(smooth_comp.class(), Class::Smooth);
    assert_eq!(dm_comp.class(), Class::NonSmooth);

    // 2. High-speed odd-polynomial damping stays unconditionally stable (no sign flip/overshoot)
    //    when folded implicitly into the effective metric diagonal.
    let s0 = dm_comp.state_from(vec![0.0], vec![50.0]).expect("s0");
    let mut s1 = dm_comp.initial_state();
    let mut out = vec![0.0; dm_comp.output_len()];
    with_cx(202, |cx| {
        let Proposal::Step(r) = dm_comp
            .propose(&s0, 0.05, &[0.0, 300.0], &mut s1, &mut out, cx)
            .expect("high-speed poly step")
        else {
            panic!("unexpected Shorten");
        };
        assert!(
            s1.qvel[0] >= 0.0 && s1.qvel[0] < 1.0,
            "implicit odd-poly damping must decay monotonically without sign reversal, got v={}",
            s1.qvel[0]
        );
        assert!(r.dissipated_j > 0.0, "dissipation must be positive");
    });

    // 3. Ball joint with zero-angle cone lock at identity arrests spin from q = identity.
    let ball_j = JointModel::ball()
        .with_ball_cone_limit(0.0)
        .expect("zero cone")
        .with_limit_policy(JointLimitPolicy::unilateral(0.0, 0.0, 0.0).expect("rigid"))
        .expect("policy");
    let ball_model = Arc::new(
        ArticulatedModel::new(vec![Link::new(
            "locked_ball",
            None,
            Se3::identity(),
            ball_j,
            SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), diag_mat3(0.3, 0.3, 0.3))
                .expect("inertia"),
        )])
        .expect("ball model"),
    );
    let ball_comp = ArticulatedTreeComponent::new(
        ball_model,
        ArticulatedTreeConfig::default().with_discrete_metric(),
    )
    .expect("ball comp");
    let bs0 = ball_comp
        .state_from(vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 4.0])
        .expect("bs0");
    let mut bs1 = ball_comp.initial_state();
    let mut bout = vec![0.0; ball_comp.output_len()];
    with_cx(203, |cx| {
        ball_comp
            .propose(&bs0, 0.01, &[0.0, 0.0, 0.0, 300.0], &mut bs1, &mut bout, cx)
            .expect("zero-cone ball step");
        let w_norm = (bs1.qvel[0].powi(2) + bs1.qvel[1].powi(2) + bs1.qvel[2].powi(2)).sqrt();
        assert!(
            w_norm < 1.0e-4,
            "zero-angle ball cone lock at identity must arrest omega, got {w_norm}"
        );
    });
}
