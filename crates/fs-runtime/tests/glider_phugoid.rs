//! End-to-end emergence tests for `examples/assemblies/glider_phugoid.fsim`
//! (bead `frankensim-rc-1109-root-3gc12.11.20.7`):
//! 1. Phugoid period matches Lanchester's `T = pi * sqrt(2) * V_trim / g` within 5%,
//!    where `V_trim` is measured from the run itself.
//! 2. Phugoid damping ratio `zeta` lies within a stated band of `(1 / sqrt(2)) * (D / L)`,
//!    where `D / L` is measured from the run's own `loads` output.
//! 3. Moving nose ballast aft lengthens the short-period oscillation; moving it past the
//!    neutral point produces longitudinal pitch divergence (sign test).
//! 4. Mechanical-to-thermal energy ledger closes: `m * g * dh - dKE` equals heat delivered
//!    to the ambient sink to `<= 1e-9` relative.
//! 5. Replay is bitwise identical (`to_bits()`), and the `Observed::Body` probe observer
//!    matches `RigidBodyState` world velocities.

#![cfg(feature = "aero-slices")]
#![deny(unsafe_code)]

use core::f64::consts::{PI, SQRT_2};
use std::fs;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::{PackCatalog, admit_assembly_source};
use fs_mbd::RigidBodyState;
use fs_scenario::assembly::draft::StepPolicy;
use fs_system::lowering::owners::register_owner_defaults;
use fs_system::lowering::{Observed, ParameterSource};
use fs_system::{LoweredSystem, LoweringRegistry, PortRef};

const G_ACCEL: f64 = 9.806_65;
const FSIM_REL: &str = "examples/assemblies/glider_phugoid.fsim";
const BALSA_PACK_REL: &str = "examples/assemblies/packs/balsa-fpl-gtr282.fsmcdpk";
const ALUM_PACK_REL: &str = "examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk";
const NACA0012_PACK_REL: &str =
    "examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 0x207,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn load_glider(source_override: Option<&str>) -> (LoweredSystem, f64, f64, f64, [f64; 3], PortRef) {
    let root = repo_root();
    let src = match source_override {
        Some(s) => s.to_owned(),
        None => fs::read_to_string(root.join(FSIM_REL)).expect("read glider_phugoid.fsim"),
    };
    let balsa = fs::read(root.join(BALSA_PACK_REL)).expect("read balsa pack");
    let alum = fs::read(root.join(ALUM_PACK_REL)).expect("read aluminum pack");
    let naca0012 = fs::read(root.join(NACA0012_PACK_REL)).expect("read NACA 0012 pack");
    let catalog = PackCatalog::from_raw_bytes(&[&balsa, &alum, &naca0012]).expect("admit packs");
    let admitted =
        admit_assembly_source(src.as_bytes(), &catalog).expect("admit glider_phugoid.fsim");

    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);
    let mut lowered = reg
        .lower(&admitted.draft, &admitted.card_store)
        .expect("lower glider_phugoid.fsim");
    lowered.system.set_config(fs_system::SolveConfig {
        max_iterations: 60,
        ..fs_system::SolveConfig::default()
    });

    let fuse_rec = lowered
        .receipt
        .components
        .iter()
        .find(|c| c.part_name == "fuselage")
        .expect("fuselage receipt");
    let param = |name: &str| {
        fuse_rec
            .parameter_sources
            .iter()
            .find(|p| p.parameter == name)
            .unwrap_or_else(|| panic!("missing parameter `{name}`"))
            .value
    };
    let mass = param("composite_mass");
    let cg_x = param("composite_cg_x");
    let inertia_diag = [
        param("composite_ixx"),
        param("composite_iyy"),
        param("composite_izz"),
    ];
    let _ = cg_x;

    // Provenance sanity: air from moist-air GasState, fuselage/wing/tail density from matdb claim.
    let rho_air = fuse_rec
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "air.density")
        .expect("air.density provenance");
    assert!(matches!(
        &rho_air.source,
        ParameterSource::DeclaredAssemblyField { field, .. } if field.contains("try_new_moist_air")
    ));
    let fuse_rho = fuse_rec
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "density")
        .expect("balsa density provenance");
    assert!(matches!(&fuse_rho.source, ParameterSource::MatDbClaim { .. }));

    let tp = &admitted.draft.input().time_plan;
    let dt = match &tp.step_policy {
        StepPolicy::Fixed { dt } => dt.value,
        other => panic!("expected fixed time step, got {other:?}"),
    };
    let horizon = tp.horizon.value;
    let fuse_entity = admitted
        .draft
        .input()
        .parts
        .iter()
        .find(|p| p.name == "fuselage")
        .expect("fuselage entity")
        .entity;
    let loads_port = *lowered
        .part_ports
        .get(&(fuse_entity, "loads".to_owned()))
        .expect("fuselage loads port");
    (lowered, mass, dt, horizon, inertia_diag, loads_port)
}

fn pitch_angle_rad(st: &RigidBodyState) -> f64 {
    // Z-up (+x forward, +y port, +z up): body +x axis projected onto world +z is sin(theta).
    let bx = st
        .pose()
        .orientation()
        .rotate_body_to_world(fs_mbd::Vec3::new(1.0, 0.0, 0.0));
    bx.z.clamp(-1.0, 1.0).asin()
}

/// Parabolic sub-step extremum interpolation on `(t[i-1], y[i-1]), (t[i], y[i]), (t[i+1], y[i+1])`.
fn refine_extremum(t: &[f64], y: &[f64], i: usize) -> (f64, f64) {
    let ym = y[i - 1];
    let y0 = y[i];
    let yp = y[i + 1];
    let denom = ym - 2.0 * y0 + yp;
    if denom.abs() < 1.0e-18 {
        return (t[i], y0);
    }
    let delta = 0.5 * (ym - yp) / denom;
    let dt = t[i] - t[i - 1];
    let t_star = t[i] + delta * dt;
    let y_star = y0 - 0.25 * (ym - yp) * delta;
    (t_star, y_star)
}

fn find_extrema(t: &[f64], y: &[f64], t_min: f64, maxima: bool) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for i in 1..y.len().saturating_sub(1) {
        if t[i] < t_min {
            continue;
        }
        let is_ext = if maxima {
            y[i] > y[i - 1] && y[i] >= y[i + 1]
        } else {
            y[i] < y[i - 1] && y[i] <= y[i + 1]
        };
        if is_ext {
            out.push(refine_extremum(t, y, i));
        }
    }
    out
}

struct RunTrace {
    times: Vec<f64>,
    speed: Vec<f64>,
    altitude: Vec<f64>,
    pitch_rad: Vec<f64>,
    pitch_rate_rad_s: Vec<f64>,
    lift_n: Vec<f64>,
    drag_n: Vec<f64>,
    alpha_rad: Vec<f64>,
    final_state: RigidBodyState,
    final_loads: [f64; 4],
    init_ke_j: f64,
    final_ke_j: f64,
    init_z_m: f64,
    final_z_m: f64,
    mass_kg: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    sink_heat_j: f64,
    energy_residual_j: f64,
    max_abs_vy: f64,
    max_abs_wx_wz: f64,
}

fn exact_kinetic_energy_j(st: &RigidBodyState, mass: f64, omega_world: [f64; 3]) -> f64 {
    let p = st.linear_momentum_world();
    let trans = 0.5 * (p.x * p.x + p.y * p.y + p.z * p.z) / mass;
    let l_b = st.angular_momentum_body();
    let w_b = st
        .pose()
        .orientation()
        .rotate_world_to_body(fs_mbd::Vec3::new(omega_world[0], omega_world[1], omega_world[2]));
    let rot = 0.5 * (l_b.x * w_b.x + l_b.y * w_b.y + l_b.z * w_b.z);
    trans + rot
}

fn run_glider(source_override: Option<&str>, horizon_override: Option<f64>) -> RunTrace {
    let (mut lowered, mass, dt, default_horizon, _i_diag, loads_port) = load_glider(source_override);
    let horizon = horizon_override.unwrap_or(default_horizon);
    let steps = (horizon / dt).round() as usize;
    let rb_id = *lowered.node_map.get("fuselage").expect("fuselage node");
    let fuse_entity = lowered
        .observers
        .keys()
        .next()
        .copied()
        .expect("Observed::Body registered on fuselage");

    let st0 = *lowered.system.state::<RigidBodyState>(rb_id).unwrap();
    let init_z_m = st0.pose().position_world().z;
    let Observed::Body {
        angular_velocity_rad_s: w0,
        ..
    } = (lowered.observers[&fuse_entity])(&lowered.system).expect("initial Observed::Body")
    else {
        panic!("expected Observed::Body");
    };
    let init_ke_j = exact_kinetic_energy_j(&st0, mass, w0);

    let mut times = Vec::with_capacity(steps + 1);
    let mut speed = Vec::with_capacity(steps + 1);
    let mut altitude = Vec::with_capacity(steps + 1);
    let mut pitch_rad = Vec::with_capacity(steps + 1);
    let mut pitch_rate_rad_s = Vec::with_capacity(steps + 1);
    let mut lift_n = Vec::with_capacity(steps);
    let mut drag_n = Vec::with_capacity(steps);
    let mut alpha_rad = Vec::with_capacity(steps);

    let v0 = st0.linear_momentum_world().scale(1.0 / mass);
    times.push(0.0);
    speed.push((v0.x * v0.x + v0.y * v0.y + v0.z * v0.z).sqrt());
    altitude.push(init_z_m);
    pitch_rad.push(pitch_angle_rad(&st0));
    pitch_rate_rad_s.push(w0[1]);

    let mut max_abs_vy = 0.0_f64;
    let mut max_abs_wx_wz = 0.0_f64;
    let mut final_loads = [0.0_f64; 4];
    let mut final_w = w0;

    with_cx(0x207, |cx| {
        for k in 1..=steps {
            lowered.system.step(dt, cx).unwrap_or_else(|e| {
                let st_p = *lowered.system.state::<RigidBodyState>(rb_id).unwrap();
                let vp = st_p.linear_momentum_world().scale(1.0 / mass);
                let lp = lowered.system.last_output(loads_port);
                let fp = *lowered.part_ports.get(&(fuse_entity, "force".to_owned())).unwrap();
                let tp = *lowered.part_ports.get(&(fuse_entity, "torque".to_owned())).unwrap();
                let fo = lowered.system.last_output(fp);
                let to = lowered.system.last_output(tp);
                panic!(
                    "step {k} (t={:.3}s) refused: {e:?} | prev v=({:.4},{:.4},{:.4}) L_b=({:.4e},{:.4e},{:.4e}) loads={lp:?} rb_force_out={fo:?} rb_torque_out={to:?}",
                    k as f64 * dt, vp.x, vp.y, vp.z,
                    st_p.angular_momentum_body().x, st_p.angular_momentum_body().y, st_p.angular_momentum_body().z
                )
            });
            let st = *lowered.system.state::<RigidBodyState>(rb_id).unwrap();
            let v = st.linear_momentum_world().scale(1.0 / mass);
            let obs = (lowered.observers[&fuse_entity])(&lowered.system)
                .expect("Observed::Body readout");
            let Observed::Body {
                velocity_m_s: obs_v,
                angular_velocity_rad_s: obs_w,
            } = obs
            else {
                panic!("expected Observed::Body");
            };
            assert!(
                (obs_v[0] - v.x).abs() <= 1.0e-13
                    && (obs_v[1] - v.y).abs() <= 1.0e-13
                    && (obs_v[2] - v.z).abs() <= 1.0e-13,
                "observer velocity mismatch at step {k}: obs={obs_v:?} state=({}, {}, {})",
                v.x,
                v.y,
                v.z
            );

            final_w = obs_w;
            max_abs_vy = max_abs_vy.max(v.y.abs());
            max_abs_wx_wz = max_abs_wx_wz.max(obs_w[0].abs()).max(obs_w[2].abs());
            times.push(lowered.system.time_s());
            speed.push((v.x * v.x + v.y * v.y + v.z * v.z).sqrt());
            altitude.push(st.pose().position_world().z);
            pitch_rad.push(pitch_angle_rad(&st));
            // World-frame pitch rate omega_y (symmetric longitudinal motion: world y == body y).
            pitch_rate_rad_s.push(obs_w[1]);

            let loads = lowered.system.last_output(loads_port);
            assert_eq!(loads.len(), 4);
            final_loads = [loads[0], loads[1], loads[2], loads[3]];
            // `LiftingSurfaceComponent` projects `loads[0]` onto NED `-z` and `alpha = atan2(vz, vx)`.
            // In Z-up (`+z` up), upward lift is `-loads[0]` and nose-up angle of attack is `-loads[2]`.
            lift_n.push(-loads[0]);
            drag_n.push(loads[1]);
            alpha_rad.push(-loads[2]);
        }
    });

    let final_state = *lowered.system.state::<RigidBodyState>(rb_id).unwrap();
    let final_z_m = final_state.pose().position_world().z;
    let final_ke_j = exact_kinetic_energy_j(&final_state, mass, final_w);
    let ledger = lowered.system.ledger();
    let stored_change_j = ledger.stored_change_j();
    let dissipated_j = ledger.total_dissipated_j();
    let sink_heat_j = ledger.sink_heat_j();
    let energy_residual_j = ledger.energy_residual_j();

    RunTrace {
        times,
        speed,
        altitude,
        pitch_rad,
        pitch_rate_rad_s,
        lift_n,
        drag_n,
        alpha_rad,
        final_state,
        final_loads,
        init_ke_j,
        final_ke_j,
        init_z_m,
        final_z_m,
        mass_kg: mass,
        stored_change_j,
        dissipated_j,
        sink_heat_j,
        energy_residual_j,
        max_abs_vy,
        max_abs_wx_wz,
    }
}

#[test]
fn glider_phugoid_emergence_period_damping_ledger_and_replay() {
    let run_a = run_glider(None, None);

    // Symmetry: zero lateral drift, roll, or yaw in still air with even spanwise panels.
    assert!(
        run_a.max_abs_vy < 1.0e-11 && run_a.max_abs_wx_wz < 1.0e-11,
        "unexpected lateral asymmetry: max|vy|={:.3e} max|wx,wz|={:.3e}",
        run_a.max_abs_vy,
        run_a.max_abs_wx_wz
    );

    // 1. Phugoid period vs Lanchester T = pi * sqrt(2) * V_trim / g within 5%.
    let maxima = find_extrema(&run_a.times, &run_a.speed, 1.5, true);
    let minima = find_extrema(&run_a.times, &run_a.speed, 1.5, false);
    assert!(
        maxima.len() >= 3 && minima.len() >= 3,
        "expected >= 3 phugoid peaks and troughs after t=1s; got max={maxima:?} min={minima:?}"
    );

    // Average period across consecutive peak-to-peak and trough-to-trough intervals.
    let mut periods = Vec::new();
    for w in maxima.windows(2) {
        periods.push(w[1].0 - w[0].0);
    }
    for w in minima.windows(2) {
        periods.push(w[1].0 - w[0].0);
    }
    let t_meas: f64 = periods.iter().sum::<f64>() / periods.len() as f64;

    // Trim speed and mean D/L measured from the run itself over complete peak-to-peak cycles.
    let t_start = maxima[0].0;
    let t_end = maxima[maxima.len() - 1].0;
    let mut v_sum = 0.0;
    let mut n_v = 0usize;
    let mut l_sum = 0.0;
    let mut d_sum = 0.0;
    let mut n_ld = 0usize;
    for (i, &ti) in run_a.times.iter().enumerate() {
        if ti >= t_start && ti <= t_end {
            v_sum += run_a.speed[i];
            n_v += 1;
            if i > 0 {
                l_sum += run_a.lift_n[i - 1];
                d_sum += run_a.drag_n[i - 1];
                n_ld += 1;
            }
        }
    }
    let v_trim = v_sum / n_v as f64;
    let l_mean = l_sum / n_ld as f64;
    let d_mean = d_sum / n_ld as f64;
    let d_over_l = d_mean / l_mean;
    let l_over_d = l_mean / d_mean;
    let alpha_min_deg = run_a
        .alpha_rad
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .to_degrees();
    let alpha_max_deg = run_a
        .alpha_rad
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .to_degrees();

    let t_lanchester = PI * SQRT_2 * v_trim / G_ACCEL;
    let t_rel_err = (t_meas - t_lanchester).abs() / t_lanchester;

    // 2. Phugoid damping ratio zeta from peak-to-trough swing decay vs (1/sqrt(2)) * (D/L).
    // Pair each local maximum with its adjacent minimum (in chronological order).
    let n_swings = maxima.len().min(minima.len());
    let mut swings: Vec<(f64, f64)> = Vec::with_capacity(n_swings);
    for k in 0..n_swings {
        let t_mid = 0.5 * (maxima[k].0 + minima[k].0);
        let amp = (maxima[k].1 - minima[k].1).abs();
        swings.push((t_mid, amp));
    }
    // Log-linear fit of ln(amp) = a - sigma * t gives omega_n * zeta = sigma.
    let mut st_sum = 0.0;
    let mut sy_sum = 0.0;
    for &(ti, ai) in &swings {
        st_sum += ti;
        sy_sum += ai.ln();
    }
    let n_s = swings.len() as f64;
    let tm = st_sum / n_s;
    let ym = sy_sum / n_s;
    let mut num = 0.0;
    let mut den = 0.0;
    for &(ti, ai) in &swings {
        let dt_i = ti - tm;
        num += dt_i * (ai.ln() - ym);
        den += dt_i * dt_i;
    }
    let sigma = -(num / den);
    let omega_d = 2.0 * PI / t_meas;
    let zeta_meas = sigma / (sigma * sigma + omega_d * omega_d).sqrt();
    let zeta_lanchester = (1.0 / SQRT_2) * d_over_l;
    let zeta_ratio = zeta_meas / zeta_lanchester;

    // 4. Energy ledger closure: m*g*dh - dKE == Q_ambient to <= 1e-9 relative.
    let mech_drop_j =
        run_a.mass_kg * G_ACCEL * (run_a.init_z_m - run_a.final_z_m) - (run_a.final_ke_j - run_a.init_ke_j);
    let heat_rel_err = (mech_drop_j - run_a.sink_heat_j).abs() / mech_drop_j.abs().max(1.0);
    let diss_rel_err = (mech_drop_j - run_a.dissipated_j).abs() / mech_drop_j.abs().max(1.0);
    let res_rel = run_a.energy_residual_j.abs() / mech_drop_j.abs().max(1.0);

    eprintln!(
        "GLIDER_PHUGOID m={:.4}kg V_trim={:.4}m/s L/D={:.3} alpha=[{:.2},{:.2}]deg T_meas={:.4}s T_lanch={:.4}s T_err={:.3}% zeta_meas={:.5} zeta_lanch={:.5} ratio={:.3} dh={:.3}m mech_drop={:.4}J sink_heat={:.4}J heat_rel={:.3e} res_rel={:.3e}",
        run_a.mass_kg,
        v_trim,
        l_over_d,
        alpha_min_deg,
        alpha_max_deg,
        t_meas,
        t_lanchester,
        t_rel_err * 100.0,
        zeta_meas,
        zeta_lanchester,
        zeta_ratio,
        run_a.init_z_m - run_a.final_z_m,
        mech_drop_j,
        run_a.sink_heat_j,
        heat_rel_err,
        res_rel,
    );

    assert!(
        t_rel_err <= 0.05,
        "phugoid period {t_meas:.4}s deviates {:.2}% from Lanchester {t_lanchester:.4}s (> 5%)",
        t_rel_err * 100.0
    );
    // Classical Lanchester damping (1/sqrt(2))*(D/L) neglects finite static-margin / pitch-damping
    // coupling and low-Re profile-drag slope (dCD/dRe < 0 from SAND80-2114); require positive
    // damping within the explicit stated band [0.60, 1.40] * zeta_lanchester.
    assert!(
        zeta_meas > 0.0 && (0.60..=1.40).contains(&zeta_ratio),
        "phugoid damping ratio {zeta_meas:.5} outside [0.60, 1.40] * Lanchester {zeta_lanchester:.5} (ratio={zeta_ratio:.3})"
    );
    assert!(
        mech_drop_j > 10.0,
        "glider must dissipate significant mechanical energy over glide, got {mech_drop_j:.3} J"
    );
    let stored_rel_err = (mech_drop_j + run_a.stored_change_j).abs() / mech_drop_j.abs().max(1.0);
    assert!(
        heat_rel_err <= 1.0e-9
            && diss_rel_err <= 1.0e-9
            && stored_rel_err <= 1.0e-9
            && res_rel <= 1.0e-9,
        "energy ledger closure exceeded 1e-9 rel: mech_drop={mech_drop_j:.12e} stored_change={:.12e} sink_heat={:.12e} diss={:.12e} res={:.3e} rel=({heat_rel_err:.3e}, {diss_rel_err:.3e}, {stored_rel_err:.3e}, {res_rel:.3e})",
        run_a.stored_change_j,
        run_a.sink_heat_j,
        run_a.dissipated_j,
        run_a.energy_residual_j
    );

    // 5. Bitwise-identical replay across two independent loads & runs.
    let run_b = run_glider(None, None);
    let pa = run_a.final_state.pose().position_world();
    let pb = run_b.final_state.pose().position_world();
    assert_eq!(
        [pa.x.to_bits(), pa.y.to_bits(), pa.z.to_bits()],
        [pb.x.to_bits(), pb.y.to_bits(), pb.z.to_bits()],
        "position replay not bitwise identical"
    );
    let qa = run_a.final_state.pose().orientation().components();
    let qb = run_b.final_state.pose().orientation().components();
    assert_eq!(
        qa.map(f64::to_bits),
        qb.map(f64::to_bits),
        "orientation replay not bitwise identical"
    );
    let la = run_a.final_state.linear_momentum_world();
    let lb = run_b.final_state.linear_momentum_world();
    assert_eq!(
        [la.x.to_bits(), la.y.to_bits(), la.z.to_bits()],
        [lb.x.to_bits(), lb.y.to_bits(), lb.z.to_bits()],
        "linear momentum replay not bitwise identical"
    );
    let aa = run_a.final_state.angular_momentum_body();
    let ab = run_b.final_state.angular_momentum_body();
    assert_eq!(
        [aa.x.to_bits(), aa.y.to_bits(), aa.z.to_bits()],
        [ab.x.to_bits(), ab.y.to_bits(), ab.z.to_bits()],
        "angular momentum replay not bitwise identical"
    );
    assert_eq!(
        run_a.final_loads.map(f64::to_bits),
        run_b.final_loads.map(f64::to_bits),
        "aero loads replay not bitwise identical"
    );
    assert_eq!(
        run_a.sink_heat_j.to_bits(),
        run_b.sink_heat_j.to_bits(),
        "ambient heat replay not bitwise identical"
    );
    assert_eq!(
        run_a.energy_residual_j.to_bits(),
        run_b.energy_residual_j.to_bits(),
        "energy residual replay not bitwise identical"
    );
}

#[test]
fn glider_ballast_shift_lengthens_short_period_and_diverges_past_neutral_point() {
    let root = repo_root();
    let base_src = fs::read_to_string(root.join(FSIM_REL)).expect("read glider_phugoid.fsim");

    // Helper: move ballast x-position, refine dt to 0.004 s for crisp short-period zero-crossings,
    // and impart a small nose-up pitch-rate impulse (0.6 rad/s about -y => -0.6 rad/s about +y).
    let make_variant = |ballast_x: f64| -> String {
        let mut s = base_src.replace(
            ":horizon 32.0s :dt 0.04s :sample-rate 25Hz",
            ":horizon 1.2s :dt 0.004s :sample-rate 250Hz",
        );
        let old_pos = ":position (0.060m 0m 100m)";
        let new_pos = format!(":position ({ballast_x:.3}m 0m 100m)");
        assert!(s.contains(old_pos), "expected ballast position marker in .fsim");
        s = s.replace(old_pos, &new_pos);
        // Apply impulse to fuselage (aero lowering reads initial angular_velocity from fuselage).
        let old_w = ":linear-velocity (21.5m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))";
        let new_w = ":linear-velocity (21.5m/s 0m/s 0m/s) :angular-velocity (0rad/s -0.6rad/s 0rad/s)))";
        assert!(s.contains(old_w), "expected fuselage initial angular velocity marker");
        s.replacen(old_w, new_w, 1)
    };

    // Measure short-period period from consecutive turning points of pitch rate `omega_y(t)`
    // (immune to any slow phugoid DC bias caused by shifting CG away from the initial speed's trim).
    let first_short_period = |label: &str, trace: &RunTrace| -> f64 {
        let mut peaks = Vec::new();
        let mut troughs = Vec::new();
        for i in 1..trace.pitch_rate_rad_s.len().saturating_sub(1) {
            let ym = trace.pitch_rate_rad_s[i - 1];
            let y0 = trace.pitch_rate_rad_s[i];
            let yp = trace.pitch_rate_rad_s[i + 1];
            if y0 > ym && y0 >= yp {
                peaks.push(refine_extremum(&trace.times, &trace.pitch_rate_rad_s, i).0);
            } else if y0 < ym && y0 <= yp {
                troughs.push(refine_extremum(&trace.times, &trace.pitch_rate_rad_s, i).0);
            }
        }
        if peaks.len() >= 2 {
            peaks[1] - peaks[0]
        } else if troughs.len() >= 2 {
            troughs[1] - troughs[0]
        } else if !peaks.is_empty() && !troughs.is_empty() {
            2.0 * (peaks[0] - troughs[0]).abs()
        } else {
            panic!(
                "{label}: could not extract short-period extremum (peaks={peaks:?} troughs={troughs:?})"
            );
        }
    };

    let fwd = run_glider(Some(&make_variant(0.090)), Some(0.9));
    let mid = run_glider(Some(&make_variant(0.055)), Some(0.9));
    let t_sp_fwd = first_short_period("fwd(0.090)", &fwd);
    let t_sp_mid = first_short_period("mid(0.055)", &mid);

    // Move ballast well aft of the neutral point (x_bal = -0.100 m => CG behind NP, SM < 0).
    let (mut lowered_aft, _m, dt, _h, _i, loads_port) = load_glider(Some(&make_variant(-0.100)));
    let rb_id = *lowered_aft.node_map.get("fuselage").expect("fuselage node");
    let mut max_pitch_aft_deg = 0.0_f64;
    let mut max_q_aft = 0.0_f64;
    let mut diverged_or_refused = false;
    with_cx(0x208, |cx| {
        for _ in 0..240 {
            if lowered_aft.system.step(dt, cx).is_err() {
                diverged_or_refused = true;
                break;
            }
            let st = *lowered_aft.system.state::<RigidBodyState>(rb_id).unwrap();
            max_pitch_aft_deg = max_pitch_aft_deg.max(pitch_angle_rad(&st).abs().to_degrees());
            let loads = lowered_aft.system.last_output(loads_port);
            let alpha_deg = loads[2].abs().to_degrees();
            let q_abs = st.angular_momentum_body().y.abs();
            max_q_aft = max_q_aft.max(q_abs);
            if max_pitch_aft_deg > 35.0 || alpha_deg > 30.0 {
                diverged_or_refused = true;
                break;
            }
        }
    });
    let max_pitch_fwd_deg = fwd
        .pitch_rad
        .iter()
        .map(|a| a.abs().to_degrees())
        .fold(0.0_f64, f64::max);

    eprintln!(
        "GLIDER_BALLAST T_sp(x=0.090)={t_sp_fwd:.4}s T_sp(x=0.055)={t_sp_mid:.4}s max_theta_fwd={max_pitch_fwd_deg:.2}deg max_theta_aft(x=-0.100)={max_pitch_aft_deg:.2}deg diverged={diverged_or_refused}"
    );

    assert!(
        t_sp_mid > t_sp_fwd * 1.05,
        "moving ballast aft must lengthen short period: T_sp(0.055)={t_sp_mid:.4}s vs T_sp(0.090)={t_sp_fwd:.4}s"
    );
    assert!(
        diverged_or_refused || max_pitch_aft_deg > 3.0 * max_pitch_fwd_deg,
        "ballast past neutral point must cause pitch divergence: max_theta_aft={max_pitch_aft_deg:.2}deg vs fwd={max_pitch_fwd_deg:.2}deg"
    );
}
