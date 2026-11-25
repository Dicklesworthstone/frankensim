//! Closed-form temporal convergence order tests for `fs-mbd` Components
//! (`RigidBody`, `ViscousNetwork`, `RelaxationNetwork`) gated through
//! `fs_ports::component::conformance::check_temporal_order` (`fs_mms::OrderGate`)
//! with JSONL ladder output (bead `frankensim-rc-1109-root-3gc12.14.1`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_mbd::component::network::ViscousNetwork;
use fs_mbd::component::relaxation::{RelaxationNetwork, RelaxationState};
use fs_mbd::component::RigidBody;
use fs_mbd::spatial_loads::internal_impulse::InternalWrenchImpulseControls;
use fs_mbd::spatial_loads::internal_impulse::viscous::network::driven::DrivenViscousNetworkLimits;
use fs_mbd::spatial_loads::internal_impulse::viscous::network::relaxation::{
    RelaxationNetworkLimits, RelaxationNetworkLink, SpatialRelaxationBranch,
};
use fs_mbd::spatial_loads::internal_impulse::viscous::network::{
    ViscousNetworkLimits, ViscousNetworkLink,
};
use fs_mbd::spatial_loads::internal_impulse::viscous::{
    BushingCoordinateScales, PassiveBushingMatrix, ViscousConnectorControls,
};
use fs_mbd::spatial_loads::internal_motion::viscous::network::ViscousNetworkMotionControls;
use fs_mbd::spatial_loads::internal_motion::viscous::network::relaxation::RelaxationNetworkMotionControls;
use fs_mbd::{
    Gravity, MassProperties, Pose, RigidBodyIntegrator, RigidBodyState, UnitQuaternion, Vec3,
};
use fs_ports::component::conformance::{Failure, check_temporal_order};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 141,
            kernel_id: 1,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

fn body_state(
    props: MassProperties,
    pos: Vec3,
    rot: UnitQuaternion,
    vel: Vec3,
    omega_body: Vec3,
) -> RigidBodyState {
    RigidBodyState::new(
        Pose::new(pos, rot).expect("valid pose"),
        vel.scale(props.mass()),
        props
            .angular_momentum_body_checked(omega_body)
            .expect("valid angular momentum"),
    )
    .expect("valid rigid body state")
}

fn vec3_norm(v: Vec3) -> f64 {
    v.x.hypot(v.y).hypot(v.z)
}

fn viscous_controls() -> ViscousNetworkMotionControls {
    ViscousNetworkMotionControls {
        source: ViscousConnectorControls {
            impulse: InternalWrenchImpulseControls {
                angular_origin_world_m: Vec3::ZERO,
                linear_tolerance_ns: 1.0e-11,
                angular_tolerance_nms: 1.0e-11,
                work_tolerance_j: 1.0e-11,
            },
            linear_speed_tolerance_m_s: 1.0e-11,
            angular_speed_tolerance_rad_s: 1.0e-11,
        },
        source_substeps: 1,
        limits: ViscousNetworkLimits {
            maximum_bodies: 8,
            maximum_connectors: 8,
            maximum_pair_relaxations: 100_000,
            maximum_live_bytes: 1_000_000,
        },
    }
}

fn axial_bushing(c_x: f64) -> PassiveBushingMatrix {
    let mut c = [[0.0; 6]; 6];
    c[0][0] = c_x;
    PassiveBushingMatrix::try_new(
        c,
        BushingCoordinateScales {
            translation_m: 1.0,
            rotation_rad: 1.0,
        },
    )
    .expect("valid passive bushing")
}

/// Closed-form axisymmetric torque-free precession oracle for `RigidBody`:
/// `I_x = I_y != I_z`, zero external wrench, exact body-frame precession rate
/// `Omega_p = ((I_z - I_x) / I_x) * omega_z0`, plus machine-precision kinetic
/// energy and world angular-momentum conservation.
#[test]
fn rigid_body_torque_free_precession_passes_order_two_gate() {
    let ix = 1.0;
    let iz = 1.8;
    let props = MassProperties::new(2.0, Vec3::ZERO, Vec3::new(ix, ix, iz)).expect("props");
    let integrator = RigidBodyIntegrator::new(Gravity::ZERO);
    let component = RigidBody::new(integrator, props).expect("rigid body component");

    let omega0 = Vec3::new(1.5, -0.8, 3.0);
    let omega_p = ((iz - ix) / ix) * omega0.z;
    let initial = body_state(props, Vec3::ZERO, UnitQuaternion::IDENTITY, Vec3::ZERO, omega0);
    let diag0 = integrator.diagnostics(initial, props).expect("diag0");

    let exact_omega_body = |t: f64| -> Vec3 {
        let (s, c) = (omega_p * t).sin_cos();
        Vec3::new(
            omega0.x * c - omega0.y * s,
            omega0.x * s + omega0.y * c,
            omega0.z,
        )
    };

    let horizon_s = 0.4;
    let step_counts = [20, 40, 80, 160];
    let report = with_cx(|cx| {
        check_temporal_order(
            &component,
            "fs_mbd::RigidBody::torque_free_precession",
            &initial,
            horizon_s,
            &step_counts,
            2.0,
            |_t, _dt, _inputs| {},
            |state, t| {
                let diag = integrator.diagnostics(*state, props).expect("diag");
                assert!(
                    (diag.mechanical_energy - diag0.mechanical_energy).abs()
                        <= 1.0e-12 * diag0.mechanical_energy,
                    "energy drift: {} vs {}",
                    diag.mechanical_energy,
                    diag0.mechanical_energy
                );
                let l_err = vec3_norm(Vec3::new(
                    diag.angular_momentum_world.x - diag0.angular_momentum_world.x,
                    diag.angular_momentum_world.y - diag0.angular_momentum_world.y,
                    diag.angular_momentum_world.z - diag0.angular_momentum_world.z,
                ));
                assert!(
                    l_err <= 1.0e-12 * vec3_norm(diag0.angular_momentum_world),
                    "world angular momentum drift: {l_err:e}"
                );
                let omega = props.angular_velocity_body(state.angular_momentum_body());
                let target = exact_omega_body(t);
                vec3_norm(Vec3::new(
                    omega.x - target.x,
                    omega.y - target.y,
                    omega.z - target.z,
                ))
            },
            cx,
        )
    })
    .expect("torque-free precession passes 2nd-order fs-mms gate");
    assert!(
        (report.verdict.fit.observed - 2.0).abs() <= 0.05,
        "unexpected precession order: {report:?}"
    );
    let jsonl = report.verdict.json_line(true);
    assert!(jsonl.contains("\"pass\":true"));
    println!("{jsonl}");

    // Negative control: claiming 3rd-order on a 2nd-order midpoint scheme must fail.
    let overclaimed = with_cx(|cx| {
        check_temporal_order(
            &component,
            "fs_mbd::RigidBody::torque_free_precession_overclaimed",
            &initial,
            horizon_s,
            &step_counts,
            3.0,
            |_t, _dt, _inputs| {},
            |state, t| {
                let omega = props.angular_velocity_body(state.angular_momentum_body());
                let target = exact_omega_body(t);
                vec3_norm(Vec3::new(
                    omega.x - target.x,
                    omega.y - target.y,
                    omega.z - target.z,
                ))
            },
            cx,
        )
    })
    .expect_err("3rd-order claim on 2nd-order rigid body must fail");
    assert!(matches!(
        overclaimed,
        Failure::Law {
            law: "temporal order matches theoretical convergence rate",
            ..
        }
    ));
}

/// Closed-form harmonic translational forcing oracle for `RigidBody`:
/// `F(t) = [F_x sin(w t), F_y cos(w t), 0]` sampled at step midpoints converges
/// to the analytic `(x(T), v(T))` at order 2.0.
#[test]
fn rigid_body_harmonic_forcing_passes_order_two_gate() {
    let mass = 2.5;
    let props = MassProperties::new(mass, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).expect("props");
    let component = RigidBody::new(RigidBodyIntegrator::new(Gravity::ZERO), props).expect("rb");
    let v0 = Vec3::new(0.2, -0.1, 0.0);
    let initial = body_state(props, Vec3::ZERO, UnitQuaternion::IDENTITY, v0, Vec3::ZERO);

    let fx = 6.0;
    let fy = -4.0;
    let w = 7.0;
    let exact_pos_vel = |t: f64| -> (Vec3, Vec3) {
        let (s, c) = (w * t).sin_cos();
        let vx = v0.x + (fx / (mass * w)) * (1.0 - c);
        let xx = (v0.x + fx / (mass * w)) * t - (fx / (mass * w * w)) * s;
        let vy = v0.y + (fy / (mass * w)) * s;
        let xy = v0.y * t + (fy / (mass * w * w)) * (1.0 - c);
        (Vec3::new(xx, xy, 0.0), Vec3::new(vx, vy, 0.0))
    };

    let report = with_cx(|cx| {
        check_temporal_order(
            &component,
            "fs_mbd::RigidBody::harmonic_forcing",
            &initial,
            0.5,
            &[20, 40, 80, 160],
            2.0,
            |t, dt, inputs| {
                let tm = t + 0.5 * dt;
                inputs[0] = fx * (w * tm).sin();
                inputs[1] = fy * (w * tm).cos();
            },
            |state, t| {
                let (xe, ve) = exact_pos_vel(t);
                let x = state.pose().position_world();
                let v = state.linear_momentum_world().scale(1.0 / mass);
                let dx = vec3_norm(Vec3::new(x.x - xe.x, x.y - xe.y, x.z - xe.z));
                let dv = vec3_norm(Vec3::new(v.x - ve.x, v.y - ve.y, v.z - ve.z));
                dx.hypot(dv)
            },
            cx,
        )
    })
    .expect("harmonic forcing passes 2nd-order fs-mms gate");
    assert!(
        (report.verdict.fit.observed - 2.0).abs() <= 0.05,
        "unexpected forcing order: {report:?}"
    );
    let jsonl = report.verdict.json_line(true);
    assert!(jsonl.contains("\"pass\":true"));
    println!("{jsonl}");
}

/// Closed-form two-body damped-network oracle for `ViscousNetwork`:
/// two translating bodies linked by an axial viscous damper `c` with smooth
/// harmonic world forcing `F_0(t) = A sin(w t)` on body 0. The relative
/// velocity satisfies `u' + (c/mu) u = (A/m_0) sin(w t)` exactly, and the
/// Component's symmetric Strang split converges at order 2.0.
#[test]
fn viscous_network_harmonic_forcing_passes_order_two_gate() {
    let m0 = 2.0;
    let m1 = 3.0;
    let mu = (m0 * m1) / (m0 + m1);
    let c_damp = 3.0;
    let lambda = c_damp / mu;
    let amp = 10.0;
    let w = 8.0;
    let alpha = amp / m0;
    let v0_init = 0.5;
    let v1_init = -0.2;
    let u0 = v0_init - v1_init;
    let v_cm0 = (m0 * v0_init + m1 * v1_init) / (m0 + m1);

    let p0 = MassProperties::new(m0, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).expect("p0");
    let p1 = MassProperties::new(m1, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).expect("p1");
    let link = ViscousNetworkLink {
        bodies: [0, 1],
        arms_body_m: [Vec3::ZERO; 2],
        damping: axial_bushing(c_damp),
    };
    let network = ViscousNetwork::new(vec![p0, p1], vec![link], Gravity::ZERO, viscous_controls())
        .expect("viscous network");
    let initial = vec![
        body_state(
            p0,
            Vec3::new(-0.5, 0.0, 0.0),
            UnitQuaternion::IDENTITY,
            Vec3::new(v0_init, 0.0, 0.0),
            Vec3::ZERO,
        ),
        body_state(
            p1,
            Vec3::new(0.5, 0.0, 0.0),
            UnitQuaternion::IDENTITY,
            Vec3::new(v1_init, 0.0, 0.0),
            Vec3::ZERO,
        ),
    ];

    let exact_vels = |t: f64| -> (f64, f64) {
        let (s, c) = (w * t).sin_cos();
        let denom = lambda * lambda + w * w;
        let u = (u0 + alpha * w / denom) * (-lambda * t).exp()
            + alpha * (lambda * s - w * c) / denom;
        let v_cm = v_cm0 + (amp / ((m0 + m1) * w)) * (1.0 - c);
        (
            v_cm + (m1 / (m0 + m1)) * u,
            v_cm - (m0 / (m0 + m1)) * u,
        )
    };

    let report = with_cx(|cx| {
        check_temporal_order(
            &network,
            "fs_mbd::ViscousNetwork::harmonic_forcing",
            &initial,
            0.4,
            &[20, 40, 80, 160],
            2.0,
            |t, dt, inputs| {
                // Ports: force0 (0..3), force1 (3..6), heat0 (6)
                inputs[0] = amp * (w * (t + 0.5 * dt)).sin();
                inputs[6] = 300.0;
            },
            |state, t| {
                let (v0e, v1e) = exact_vels(t);
                let v0 = state[0].linear_momentum_world().x / m0;
                let v1 = state[1].linear_momentum_world().x / m1;
                (v0 - v0e).hypot(v1 - v1e)
            },
            cx,
        )
    })
    .expect("viscous network passes 2nd-order fs-mms gate");
    assert!(
        (report.verdict.fit.observed - 2.0).abs() <= 0.05,
        "unexpected viscous network order: {report:?}"
    );
    let jsonl = report.verdict.json_line(true);
    assert!(jsonl.contains("\"pass\":true"));
    println!("{jsonl}");
}

/// Closed-form two-body Maxwell viscoelastic oracle for `RelaxationNetwork`:
/// two translating bodies linked by one axial Maxwell branch (`L[0][0] = l`,
/// `k_m = l^2`, relaxation time `tau`, zero Kelvin viscosity) driven by smooth
/// harmonic forcing `F_0(t) = A sin(w t)`. Eliminating branch force yields the
/// exact 2nd-order ODE `u'' + (1/tau) u' + (k_m/mu) u = alpha (w cos wt + (1/tau) sin wt)`.
#[test]
fn relaxation_network_maxwell_harmonic_passes_order_two_gate() {
    let m0 = 2.0;
    let m1 = 3.0;
    let mu = (m0 * m1) / (m0 + m1);
    let l_gram = 6.0;
    let k_m = l_gram * l_gram;
    let tau = 0.25;
    let amp = 12.0;
    let w = 7.0;
    let alpha = amp / m0;

    let p0 = MassProperties::new(m0, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).expect("p0");
    let p1 = MassProperties::new(m1, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)).expect("p1");
    let mut rows = [[0.0; 6]; 6];
    rows[0][0] = l_gram;
    let branch = SpatialRelaxationBranch::from_gram_rows(rows, tau).expect("maxwell branch");
    let link = RelaxationNetworkLink {
        viscous: ViscousNetworkLink {
            bodies: [0, 1],
            arms_body_m: [Vec3::ZERO; 2],
            damping: axial_bushing(0.0),
        },
        branches: vec![branch],
    };
    let controls = RelaxationNetworkMotionControls {
        source: viscous_controls().source,
        limits: RelaxationNetworkLimits {
            source: DrivenViscousNetworkLimits {
                maximum_bodies: 8,
                maximum_connectors: 8,
                maximum_live_bytes: 128_000_000,
                maximum_preparation_terms: 160_000_000_000,
            },
            maximum_branches: 8,
        },
    };
    let network = RelaxationNetwork::new(vec![p0, p1], vec![link], Gravity::ZERO, controls)
        .expect("relaxation network");
    let initial = RelaxationState {
        bodies: vec![
            body_state(
                p0,
                Vec3::new(-0.5, 0.0, 0.0),
                UnitQuaternion::IDENTITY,
                Vec3::ZERO,
                Vec3::ZERO,
            ),
            body_state(
                p1,
                Vec3::new(0.5, 0.0, 0.0),
                UnitQuaternion::IDENTITY,
                Vec3::ZERO,
                Vec3::ZERO,
            ),
        ],
        memory: vec![vec![[0.0; 6]]],
    };

    // Exact solution of u'' + 2 gamma u' + w0^2 u = alpha * (w cos wt + 2 gamma sin wt)
    // with u(0) = 0, u'(0) = 0.
    let gamma = 0.5 / tau;
    let w0_sq = k_m / mu;
    let wd = (w0_sq - gamma * gamma).sqrt();
    let p_coeff = w0_sq - w * w;
    let q_coeff = 2.0 * gamma * w;
    let denom = p_coeff * p_coeff + q_coeff * q_coeff;
    let r_c = alpha * w;
    let r_s = alpha * (2.0 * gamma);
    let c_c = (p_coeff * r_c - q_coeff * r_s) / denom;
    let c_s = (q_coeff * r_c + p_coeff * r_s) / denom;
    let h_c = -c_c;
    let h_s = (gamma * h_c - w * c_s) / wd;

    let exact_vels = |t: f64| -> (f64, f64) {
        let (sw, cw) = (w * t).sin_cos();
        let (sd, cd) = (wd * t).sin_cos();
        let u = (-gamma * t).exp() * (h_c * cd + h_s * sd) + c_c * cw + c_s * sw;
        let v_cm = (amp / ((m0 + m1) * w)) * (1.0 - cw);
        (
            v_cm + (m1 / (m0 + m1)) * u,
            v_cm - (m0 / (m0 + m1)) * u,
        )
    };

    let report = with_cx(|cx| {
        check_temporal_order(
            &network,
            "fs_mbd::RelaxationNetwork::maxwell_harmonic",
            &initial,
            0.4,
            &[20, 40, 80, 160],
            2.0,
            |t, dt, inputs| {
                // Ports: force0 (0..3), force1 (3..6), heat0 (6)
                inputs[0] = amp * (w * (t + 0.5 * dt)).sin();
                inputs[6] = 300.0;
            },
            |state, t| {
                let (v0e, v1e) = exact_vels(t);
                let v0 = state.bodies[0].linear_momentum_world().x / m0;
                let v1 = state.bodies[1].linear_momentum_world().x / m1;
                (v0 - v0e).hypot(v1 - v1e)
            },
            cx,
        )
    })
    .expect("relaxation network Maxwell branch passes 2nd-order fs-mms gate");
    assert!(
        (report.verdict.fit.observed - 2.0).abs() <= 0.05,
        "unexpected relaxation network order: {report:?}"
    );
    let jsonl = report.verdict.json_line(true);
    assert!(jsonl.contains("\"pass\":true"));
    println!("{jsonl}");
}
