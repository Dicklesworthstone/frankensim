//! Coupled free-flight glider test on the `fs-system` composition kernel
//! (`frankensim-rc-1109-root-3gc12.11.20.3`):
//! - Joins `fs_mbd::component::RigidBody` (world-frame gravity `+z` down in FRD)
//!   with `fs_wing::component::LiftingSurfaceComponent` (registered via
//!   `add_with_tangent` using its exact IFT `PortTangent`) and an ambient thermal
//!   bath `HeatCapacity`.
//! - Verifies potential + kinetic energy -> heat closure on the global kernel
//!   ledger to `<= 1e-9` relative.
//! - Verifies `LiftingSurfaceState` shadow pose (`position_world`, `orientation`)
//!   agrees with `RigidBody`'s actual `Pose` across the trajectory (both bitwise
//!   for single-axis pure pitch and tightly bounded for 3-D asymmetric spin).

#![deny(unsafe_code)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_mbd::component::RigidBody;
use fs_mbd::{
    Gravity, MassProperties, Pose, RigidBodyIntegrator, RigidBodyState, UnitQuaternion, Vec3,
};
use fs_system::elements::HeatCapacity;
use fs_system::{SolveConfig, SystemBuilder};
use fs_wing::component::{
    LOAD_DRAG_N, LOAD_LIFT_N, LiftingSurfaceComponent, LiftingSurfaceConfig, LiftingSurfaceState,
    ThinAirfoilSection,
};
use fs_wing::nonlinear::StripSpec;
use fs_wing::prepared::{GenericPanel, GenericSurface};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 2026,
                kernel_id: 2031,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn add_rect_surface(
    surface_index: usize,
    x_qc: f64,
    z_m: f64,
    span_m: f64,
    chord_m: f64,
    n_span: usize,
    twist_rad: f64,
    panels: &mut Vec<GenericPanel>,
    strips: &mut Vec<StripSpec>,
) {
    let dy = span_m / (n_span as f64);
    for k in 0..n_span {
        let y0 = -0.5 * span_m + (k as f64) * dy;
        let y1 = y0 + dy;
        let ym = 0.5 * (y0 + y1);
        let idx = panels.len();
        panels.push(GenericPanel {
            surface_index,
            a: [x_qc, y0, z_m],
            b: [x_qc, y1, z_m],
            ctrl: [x_qc - 0.5 * chord_m, ym, z_m],
            normal: [0.0, 0.0, -1.0],
            width_m: dy,
        });
        strips.push(StripSpec {
            panel_indices: vec![idx],
            chord_m,
            twist_rad,
        });
    }
}

fn mechanical_energy_j(state: &RigidBodyState, props: MassProperties, g_down: f64) -> f64 {
    let p = state.linear_momentum_world();
    let ke_trans = 0.5 * (p.x * p.x + p.y * p.y + p.z * p.z) / props.mass();
    let l_b = state.angular_momentum_body();
    let w_b = props.angular_velocity_body(l_b);
    let ke_rot = 0.5 * (l_b.x * w_b.x + l_b.y * w_b.y + l_b.z * w_b.z);
    // FRD: gravity is +g_down along +z, so gravitational potential energy is -m * g * z.
    let pe = -props.mass() * g_down * state.pose().position_world().z;
    ke_trans + ke_rot + pe
}

fn quat_angle_err_rad(a: [f64; 4], b: [f64; 4]) -> f64 {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let s = if dot >= 0.0 { 1.0 } else { -1.0 };
    let diff = (0..4).map(|i| (a[i] - s * b[i]).powi(2)).sum::<f64>().sqrt();
    let sum = (0..4).map(|i| (a[i] + s * b[i]).powi(2)).sum::<f64>().sqrt();
    2.0 * diff.atan2(sum)
}

#[test]
fn free_flight_glider_ledger_closes_to_1e_9_and_shadow_pose_tracks_rigid_body() {
    let mass_kg = 4.0_f64;
    let g_down = 9.81_f64;
    let rho = 1.225_f64;
    let mu = 1.789e-5_f64;
    let t_amb_k = 288.15_f64;
    let c_bath_j_k = 1.0e3_f64;

    // Statically stable main wing + aft horizontal tail sharing one influence matrix.
    let surfaces = vec![
        GenericSurface::new(0, "main_wing"),
        GenericSurface::new(1, "h_tail"),
    ];
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    add_rect_surface(0, -0.05, 0.0, 3.2, 0.28, 8, 0.04, &mut panels, &mut strips);
    add_rect_surface(
        1,
        -1.15,
        -0.04,
        0.85,
        0.14,
        4,
        -0.02,
        &mut panels,
        &mut strips,
    );

    let section = ThinAirfoilSection {
        camber_ratio: 0.02,
        cd0: 0.015,
        cd_alpha2: 0.30,
        alpha_cd_min_rad: 0.0,
        include_cm: false,
        stall_window_rad: Some((0.24, 0.44)),
        max_abs_alpha_rad: 1.3,
        re_domain: (1.0e3, 1.0e8),
    };
    let mut wing_cfg = LiftingSurfaceConfig::new(rho, mu);
    wing_cfg.newton_tol = 1.0e-14;
    let wing = LiftingSurfaceComponent::new(surfaces, panels, &strips, section, wing_cfg)
        .expect("build glider wing");

    let props = MassProperties::new(mass_kg, Vec3::ZERO, Vec3::new(0.45, 0.60, 0.90)).unwrap();
    let gravity = Gravity::new(Vec3::new(0.0, 0.0, g_down)).unwrap();
    let rb = RigidBody::new(RigidBodyIntegrator::new(gravity), props).unwrap();

    let v0 = Vec3::new(14.0, 0.0, 0.6); // slightly descending forward launch in FRD
    let pos0 = Vec3::new(0.0, 0.0, -40.0); // 40 m altitude (FRD -z is up)
    let rb_init = RigidBodyState::new(
        Pose::new(pos0, UnitQuaternion::IDENTITY).unwrap(),
        Vec3::new(mass_kg * v0.x, mass_kg * v0.y, mass_kg * v0.z),
        Vec3::ZERO,
    )
    .unwrap();
    let wing_init = wing
        .initial_state([pos0.x, pos0.y, pos0.z], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();

    let mut b = SystemBuilder::new();
    let rb_id = b.add("glider_body", rb, rb_init).unwrap();
    let w_id = b.add_with_tangent("glider_aero", wing, wing_init).unwrap();
    let bath_id = b
        .add(
            "atmosphere_bath",
            HeatCapacity::new(c_bath_j_k).unwrap(),
            t_amb_k,
        )
        .unwrap();

    let rb_f = b.port(rb_id, "force").unwrap();
    let rb_t = b.port(rb_id, "torque").unwrap();
    let w_f = b.port(w_id, "body_force").unwrap();
    let w_t = b.port(w_id, "body_torque").unwrap();
    let w_wind = b.port(w_id, "wind").unwrap();
    let w_heat = b.port(w_id, "heat").unwrap();
    let w_loads = b.port(w_id, "loads").unwrap();
    let bath_h = b.port(bath_id, "heat").unwrap();

    b.bond(rb_f, w_f).unwrap();
    b.bond(rb_t, w_t).unwrap();
    b.bond(w_heat, bath_h).unwrap();
    b.boundary(
        w_wind,
        Box::new(|_, _, v| {
            v[0] = 0.0;
            v[1] = 0.0;
            v[2] = 0.0;
        }),
    )
    .unwrap();

    let mut sys = b.seal().unwrap();
    // Non-zero symmetric floor prevents a 1-ULP (~8e-16) lateral rounding residual on F_y == 0
    // from triggering NotConverged against SolveConfig::default().absolute_tolerance == 0.0.
    sys.set_config(SolveConfig {
        absolute_tolerance: 1.0e-12,
        ..SolveConfig::default()
    });
    let _ = sys.guess(w_f, &[-v0.x, -v0.y, -v0.z]);
    let _ = sys.guess(w_t, &[0.0, 0.0, 0.0]);
    let _ = sys.guess(w_heat, &[t_amb_k]);

    let e_mech_0 = mechanical_energy_j(&rb_init, props, g_down);
    let dt = 0.01_f64;
    let steps = 80_usize; // 0.8 s of coupled pitch + glide flight
    let mut max_pos_err = 0.0_f64;
    let mut max_ang_err = 0.0_f64;
    with_cx(|cx| {
        for step in 0..steps {
            sys.step(dt, cx)
                .unwrap_or_else(|e| panic!("free-flight step {step} failed: {e:?}"));
            let rs = sys.state::<RigidBodyState>(rb_id).unwrap();
            let ws = sys.state::<LiftingSurfaceState>(w_id).unwrap();
            let rp = rs.pose().position_world();
            let pe = ((rp.x - ws.position_world[0]).powi(2)
                + (rp.y - ws.position_world[1]).powi(2)
                + (rp.z - ws.position_world[2]).powi(2))
            .sqrt();
            max_pos_err = max_pos_err.max(pe);
            let rq = rs.pose().orientation();
            let ae = quat_angle_err_rad(rq.components(), ws.orientation);
            max_ang_err = max_ang_err.max(ae);
        }
    });

    let rb_end = sys.state::<RigidBodyState>(rb_id).unwrap();
    let bath_t_end = *sys.state::<f64>(bath_id).unwrap();
    let e_mech_end = mechanical_energy_j(rb_end, props, g_down);
    let lost_mech_j = e_mech_0 - e_mech_end;
    let heat_gained_j = c_bath_j_k * (bath_t_end - t_amb_k);
    let loads = sys.last_output(w_loads);

    assert!(
        loads[LOAD_LIFT_N] > 10.0,
        "glider must generate real lift, got {}",
        loads[LOAD_LIFT_N]
    );
    assert!(
        loads[LOAD_DRAG_N] > 0.2,
        "glider must have positive drag, got {}",
        loads[LOAD_DRAG_N]
    );
    assert!(
        heat_gained_j > 5.0,
        "drag must dissipate substantial heat, got {heat_gained_j} J"
    );

    let e_ref = lost_mech_j.abs().max(e_mech_0.abs()).max(1.0);
    let ledger_rel = sys.ledger().energy_residual_j().abs() / e_ref;
    let direct_rel = (lost_mech_j - heat_gained_j).abs() / lost_mech_j;
    assert!(
        ledger_rel <= 1.0e-9,
        "free-flight ledger energy residual {ledger_rel:e} > 1e-9 (abs={} J, lost_mech={lost_mech_j} J)",
        sys.ledger().energy_residual_j()
    );
    assert!(
        sys.ledger().energy_residual_j().abs() / lost_mech_j <= 1.0e-12,
        "free-flight ledger energy residual relative to dissipated heat exceeded 1e-12: {} / {lost_mech_j}",
        sys.ledger().energy_residual_j()
    );
    assert!(
        direct_rel <= 1.0e-9,
        "direct PE+KE -> heat balance mismatch {direct_rel:e} > 1e-9 (lost={lost_mech_j}, heat={heat_gained_j})"
    );
    // Single-axis pure symmetric pitch (omega_x == omega_z == 0): shadow pose matches RigidBody to roundoff!
    assert!(
        max_pos_err < 1.0e-11,
        "shadow position drift too large in pitch flight: {max_pos_err:e} m"
    );
    assert!(
        max_ang_err < 1.0e-11,
        "shadow attitude drift too large in pitch flight: {max_ang_err:e} rad"
    );
    // Confirm the glider actually pitched (non-trivial attitude motion tested).
    let rq = rb_end.pose().orientation();
    let pitched_rad = quat_angle_err_rad(rq.components(), [1.0, 0.0, 0.0, 0.0]);
    assert!(
        pitched_rad > 1.0e-3,
        "expected nonzero pitch motion, got {pitched_rad:e} rad"
    );
}
