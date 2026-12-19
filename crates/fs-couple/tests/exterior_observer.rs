//! Drop-in `ExteriorRadiationComponent` conformance (`Component`, `PortTangent`,
//! `StageResidual`), coupled time-domain acoustic radiation damping inside
//! `fs_system::System`, cached cello-like multi-run operator reuse, and
//! full-vs-reduced order radiation load stepping (bead `frankensim-rc-1109-root-3gc12.12.6`).

use core::f64::consts::TAU;
use core::num::NonZeroUsize;

use fs_bem::exterior_observer::{
    AnalyticSphereMode, ExteriorBackendPreference, ExteriorCacheStatus, ExteriorLoadRealization,
    ExteriorObserverOptions, ExteriorObserverService, ExteriorSurfaceSpec, InMemoryExteriorCache,
    ListenerPoint, ListenerSet, analytic_pulsating_sphere_impedance,
};
use fs_bem::helmholtz::Medium;
use fs_bem::helmholtz::rayleigh_modal::AreaSample;
use fs_bem::modal_loading::{
    LoadingRoute, SurfaceModeTraces, modal_radiation_loading, modal_radiation_loading_reciprocal,
};
use fs_bem::panel3d::SpherePanels;
use fs_bem::reciprocal_radiation::Budget as ReciprocalBudget;
use fs_blake3::hash_bytes;
use fs_couple::cavity_modal::multi_opening::EndInertiaOwner;
use fs_couple::exterior_observer::{ExteriorRadiationComponent, OpenPortBinding};
use fs_exec::{CancelGate, Cx};
use fs_math::c64::C64;
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_stage_residual,
};
use fs_ports::component::{Component, PortRole, PortSpec};
use fs_ports::{PortKind, StableId};
use fs_scenario::NeckEnd;
use fs_system::SystemBuilder;
use fs_system::elements::{
    Force, HeatCapacity, Mass, ModalBank, ModalBankState, Motion, MultiportInertia, SourceAccount,
    Spring, Storage, Waveform,
};

fn with_cx<R>(run: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 126,
                kernel_id: 12,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        run(&cx)
    })
}

fn log_omegas(f_min_hz: f64, f_max_hz: f64, count: usize) -> Vec<f64> {
    let ln_lo = (TAU * f_min_hz).ln();
    let ln_hi = (TAU * f_max_hz).ln();
    (0..count)
        .map(|i| {
            let frac = (i as f64) / ((count - 1) as f64);
            (ln_lo + frac * (ln_hi - ln_lo)).exp()
        })
        .collect()
}

fn flow_port(name: &str) -> PortSpec {
    PortSpec::power(
        StableId::new(name).unwrap(),
        PortKind::MechanicalForceVelocity,
        PortRole::FlowIn,
        NonZeroUsize::MIN,
    )
    .unwrap()
}

#[test]
fn g1_breathing_sphere_and_opposed_pistons_share_one_pressure_state() {
    let medium = Medium::air();
    let radius = 0.17;
    let area = 2.0 * TAU * radius * radius;
    let surface = SpherePanels::new(
        vec![[radius, 0.0, 0.0], [-radius, 0.0, 0.0]],
        vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        vec![area / 2.0; 2],
    )
    .unwrap();
    let traces = SurfaceModeTraces::ClosedBody {
        surface: &surface,
        shapes: &[vec![1.0, 0.0], vec![0.0, 1.0]],
    };
    let modes = [(1.0 / radius, vec![1.0 / area.sqrt(); 2])];
    let load =
        ExteriorLoadRealization::from_exterior_modes(traces, medium, &modes, 2, || false).unwrap();
    for ka in [0.001, 0.1, 1.0, 10.0] {
        let omega = medium.sound_speed * ka / radius;
        let z = load.model.eval_iw(omega);
        let exact =
            fs_bem::exterior_observer::analytic_pulsating_sphere_impedance(radius, omega, medium);
        // Uniform motion. The two hemispheres contribute equal work.
        let total = z[0] + z[1] + z[2] + z[3];
        assert!((total.re - exact.re).abs() < 1e-12 * area * medium.density * medium.sound_speed);
        assert!((total.im + exact.im).abs() < 1e-12 * area * medium.density * medium.sound_speed);
        assert_eq!(z[1], z[2]);
        assert_eq!(z[0], z[1]); // opposite motion cancels in the monopole
    }
    assert_eq!(load.stored_energy_j(&[1.0, -1.0]), 0.0);
    assert_eq!(load.radiated_power_w(&[0.0; 2], &[1.0, -1.0]), 0.0);
    let build = |rows: &[(f64, Vec<f64>)], limit, cancel| {
        ExteriorLoadRealization::from_exterior_modes(traces, medium, rows, limit, || cancel)
    };
    assert!(build(&modes, 1, false).is_err());
    assert!(build(&modes, 2, true).is_err());
    let mut pair = [modes[0].clone(), modes[0].clone()];
    assert!(build(&pair, 4, false).is_err());
    pair[1].1[1] *= -1.0;
    let distinct = build(&pair, 4, false).unwrap();
    assert!(distinct.radiated_power_w(&[0.0; 4], &[1.0, -1.0]) > 0.0);
}

#[test]
fn g3_vented_box_exchanges_work_through_both_ports_without_a_second_outer_end() {
    // Equal areas. Positive piston motion compresses the box, positive
    // vent motion empties it. The spring stores gas compression in x1-x2.
    let air = Medium::air();
    let area = 0.002;
    let volume = 0.015;
    let cells = [
        AreaSample {
            position_m: [-0.04, 0.0],
            area_m2: area,
            mode_shape: vec![-1.0, 0.0],
        },
        AreaSample {
            position_m: [0.04, 0.0],
            area_m2: area,
            mode_shape: vec![0.0, 1.0],
        },
    ];
    // Compact one-trace closure, hemisphere of equal radiating area.
    let radius = (2.0 * area / TAU).sqrt();
    let load = ExteriorLoadRealization::from_exterior_modes(
        SurfaceModeTraces::PlanarBaffled { samples: &cells },
        air,
        &[(1.0 / radius, vec![1.0 / (2.0 * area).sqrt(); 2])],
        2,
        || false,
    )
    .unwrap();
    assert!(load.model.d[1] < 0.0);
    let radiation = ExteriorRadiationComponent::new(
        load.clone(),
        vec![flow_port("wall"), flow_port("vent")],
    )
    .unwrap();
    let mut sys = SystemBuilder::new();
    let mass = 0.02;
    let speed = 0.25;
    let motion = |velocity_m_s| Motion {
        position_m: 0.0,
        velocity_m_s,
    };
    let wall = sys
        .add_with_tangent("wall", Mass::new(mass).unwrap(), motion(speed))
        .unwrap();
    // Air in the duct alone. The exterior already supplies the outer inertia.
    let plug = air.density * area * 0.065;
    let vent = sys
        .add_with_tangent("vent", Mass::new(plug).unwrap(), motion(0.0))
        .unwrap();
    let k = air.density * (air.sound_speed * area).powi(2) / volume;
    let gas = sys
        .add_with_tangent("gas", Spring::new(k, 0.0).unwrap(), 0.0)
        .unwrap();
    let state = radiation.zero_state();
    let rad = sys
        .add_with_tangent_and_stage_residual("outside", radiation, state)
        .unwrap();
    let sink = sys
        .add_with_tangent("room", HeatCapacity::new(500.0).unwrap(), 293.15)
        .unwrap();
    for (id, end, port) in [(wall, "a", "wall"), (vent, "b", "vent")] {
        sys.common_flow(
            sys.port(id, "p").unwrap(),
            &[sys.port(gas, end).unwrap(), sys.port(rad, port).unwrap()],
        )
        .unwrap();
    }
    let heat = sys.port(rad, "heat").unwrap();
    sys.bond(sys.port(sink, "heat").unwrap(), heat).unwrap();
    let mut sys = sys.seal().unwrap();
    sys.guess(heat, &[293.15]);
    with_cx(|cx| {
        let initial = 0.5 * mass * speed * speed;
        let (mut previous, mut memory, mut outgoing) = (-speed, 0.0, 0.0);
        for _ in 0..256 {
            let dt = sys.step(1.0 / 48000.0, cx).unwrap().dt_s;
            let w = sys.state::<Motion>(wall).unwrap();
            let v = sys.state::<Motion>(vent).unwrap();
            // Independent outgoing flux from the actual piston motions.
            // The mean outward speed on the hemisphere is (vent-wall)/2.
            let speed = v.velocity_m_s - w.velocity_m_s;
            let a = air.sound_speed / radius;
            let rate = (0.25 * (previous + speed) - a * memory) / (1.0 + 0.5 * a * dt);
            memory += dt * rate;
            previous = speed;
            outgoing += dt * (2.0 * area) * air.density * air.sound_speed * rate.powi(2);
            let mechanical = 0.5
                * (mass * w.velocity_m_s.powi(2)
                    + plug * v.velocity_m_s.powi(2)
                    + k * (w.position_m - v.position_m).powi(2));
            let stored = load.stored_energy_j(sys.state::<Vec<f64>>(rad).unwrap());
            let emitted = sys.ledger().total_dissipated_j();
            assert!((outgoing - emitted).abs() < 1e-11);
            assert!((initial - mechanical - stored - emitted).abs() < 1e-11);
        }
        assert!(sys.ledger().total_dissipated_j() > 0.0);
        assert!(sys.state::<Motion>(vent).unwrap().velocity_m_s.abs() > 1e-4);
    });
}

#[test]
fn exterior_radiation_component_passes_full_conformance_kit_on_scalar_and_field_ports() {
    let medium = Medium::air();
    let omegas = log_omegas(150.0, 1200.0, 18);
    let spec = ExteriorSurfaceSpec::AnalyticSphere {
        radius_m: 0.10,
        modes: vec![
            AnalyticSphereMode::Monopole,
            AnalyticSphereMode::Dipole {
                axis: [0.0, 0.0, 1.0],
            },
        ],
    };
    let bundle = ExteriorObserverService::prepare(
        &spec,
        medium,
        &omegas,
        &ListenerSet::default(),
        ExteriorObserverOptions {
            backend: ExteriorBackendPreference::Auto,
            fit_order: 4,
            fit_iterations: 15,
            max_matrix_entries: 100_000,
        },
        None,
        || false,
    )
    .unwrap();

    // 1. Two scalar power ports + heat outlet.
    let comp_scalar = ExteriorRadiationComponent::new(
        bundle.load.clone(),
        vec![flow_port("monopole"), flow_port("dipole")],
    )
    .unwrap();
    // 2. Single width-2 field port + heat outlet.
    let comp_field =
        ExteriorRadiationComponent::single_field_port(bundle.load.clone(), "surface_velocity")
            .unwrap();
    // 3. Duplicate or reserved port names are strictly refused.
    assert!(
        ExteriorRadiationComponent::new(
            bundle.load.clone(),
            vec![flow_port("dup"), flow_port("dup")],
        )
        .is_err()
    );
    assert!(
        ExteriorRadiationComponent::new(
            bundle.load.clone(),
            vec![flow_port("heat"), flow_port("other")],
        )
        .is_err()
    );

    with_cx(|cx| {
        for comp in [&comp_scalar, &comp_field] {
            let n = comp.load().state_dim();
            let state: Vec<f64> = (0..n).map(|i| 1.0e-4 * ((i + 1) as f64).sin()).collect();
            let stale: Vec<f64> = state.iter().map(|x| -0.5 * x + 2.0e-5).collect();
            let inputs = [0.25, -0.15, 293.15];
            let dt_s = 2.0e-4;
            let case = Case {
                state: &state,
                stale: &stale,
                dt_s,
                inputs: &inputs,
            };
            check_component(comp, &case, cx).expect("check_component");
            check_port_tangent(comp, &case, 1.0e-5, 1.0e-8, cx).expect("check_port_tangent");
            // Solve exact midpoint stage for check_stage_residual.
            let mut z_sol = vec![0.0; n];
            let mut outs = [0.0; 3];
            comp.propose(&state, dt_s, &inputs, &mut z_sol, &mut outs, cx)
                .unwrap();
            check_stage_residual(comp, &case, &z_sol, 1.0e-5, 1.0e-8, cx)
                .expect("check_stage_residual");

            // State codec + identity words round-trip.
            let mut words = Vec::new();
            assert!(comp.encode_state(&state, &mut words));
            assert_eq!(comp.decode_state(&words), Some(state.clone()));
            let mut id_words = Vec::new();
            comp.identity_words(&mut id_words);
            assert!(!id_words.is_empty());
        }
    });
}

#[test]
fn lossless_vibrating_membrane_radiates_energy_through_cached_and_reduced_exterior_loads() {
    // Timpani-like baffled membrane coupled to a LOSSLESS mechanical oscillator (Mass + Spring,
    // zero internal damping): all mechanical decay MUST emerge purely from acoustic radiation
    // through ExteriorRadiationComponent, audited by fs_system::Ledger!
    let radius_m = 0.25;
    let n_grid = 8;
    let step = (2.0 * radius_m) / (n_grid as f64);
    let cell_area = step * step;
    let mut samples = Vec::new();
    for iy in 0..n_grid {
        let y = -radius_m + (iy as f64 + 0.5) * step;
        for ix in 0..n_grid {
            let x = -radius_m + (ix as f64 + 0.5) * step;
            let r = (x * x + y * y).sqrt();
            if r < radius_m {
                let m0 = (1.0 - (r / radius_m).powi(2)).max(0.0);
                samples.push(AreaSample {
                    position_m: [x, y],
                    area_m2: cell_area,
                    mode_shape: vec![m0],
                });
            }
        }
    }
    let medium = Medium::air();
    let omegas = log_omegas(80.0, 800.0, 20);
    let listeners = ListenerSet {
        points: vec![ListenerPoint {
            id: "audience-2m".into(),
            position_m: [0.0, 0.0, 2.0],
        }],
    };
    let spec = ExteriorSurfaceSpec::PlanarBaffled { samples: &samples };
    let opts = ExteriorObserverOptions {
        backend: ExteriorBackendPreference::Auto,
        fit_order: 6,
        fit_iterations: 15,
        max_matrix_entries: 100_000,
    };
    let cache = InMemoryExteriorCache::new();

    // First note computes; second note reuses the cached operator bit-for-bit!
    let note1 = ExteriorObserverService::prepare_cached(
        &spec,
        medium,
        &omegas,
        &listeners,
        opts,
        &cache,
        || false,
    )
    .unwrap();
    let note2 = ExteriorObserverService::prepare_cached(
        &spec,
        medium,
        &omegas,
        &listeners,
        opts,
        &cache,
        || false,
    )
    .unwrap();
    assert_eq!(note1.cache_status, ExteriorCacheStatus::MissComputed);
    assert_eq!(note2.cache_status, ExteriorCacheStatus::Hit);
    assert_eq!(note1.to_sealed_bytes(), note2.to_sealed_bytes());

    // Build reduced-order passive exterior load with explicit error term & speedup.
    let (reduced_load, red_report) = note2.reduce_load_order(2).expect("reduce to order 2");
    assert!(red_report.passive);
    assert!(red_report.estimated_step_cost_speedup >= 4.0);

    // Step BOTH full-order (6-state) and reduced-order (2-state) exterior loads coupled
    // to the EXACT SAME lossless 200 Hz membrane oscillator inside fs_system::System.
    let m_eff_kg = 0.025;
    let f0_hz = 200.0;
    let k_eff = m_eff_kg * (TAU * f0_hz).powi(2);
    let dt_s = 1.0e-4;
    let steps = 80;

    let run_coupled = |load: fs_bem::exterior_observer::ExteriorLoadRealization| -> (Vec<f64>, f64) {
        let rad = ExteriorRadiationComponent::new(load, vec![flow_port("face")]).unwrap();
        let x0_rad = rad.zero_state();
        let mut builder = SystemBuilder::new();
        let mass_id = builder
            .add_with_tangent(
                "membrane_mass",
                Mass::new(m_eff_kg).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.40, // struck membrane impulse
                },
            )
            .unwrap();
        let spring_id = builder
            .add_with_tangent("membrane_tension", Spring::new(k_eff, 0.0).unwrap(), 0.0_f64)
            .unwrap();
        let rad_id = builder
            .add_with_tangent_and_stage_residual("exterior_air", rad, x0_rad)
            .unwrap();
        let room_id = builder
            .add_with_tangent("room_field_sink", HeatCapacity::new(500.0).unwrap(), 293.15)
            .unwrap();

        let mass_p = builder.port(mass_id, "p").unwrap();
        let spring_a = builder.port(spring_id, "a").unwrap();
        let spring_b = builder.port(spring_id, "b").unwrap();
        let rad_face = builder.port(rad_id, "face").unwrap();
        let rad_heat = builder.port(rad_id, "heat").unwrap();

        builder.common_flow(mass_p, &[spring_a, rad_face]).unwrap();
        builder
            .boundary(spring_b, Box::new(|_t, _dt, v| v[0] = 0.0))
            .unwrap();
        builder
            .bond(builder.port(room_id, "heat").unwrap(), rad_heat)
            .unwrap();
        let mut sys = builder.seal().unwrap();
        sys.guess(rad_heat, &[293.15]);

        with_cx(|cx| {
            let mut vel_trace = Vec::with_capacity(steps);
            for _ in 0..steps {
                sys.step(dt_s, cx).unwrap();
                vel_trace.push(sys.state::<Motion>(mass_id).unwrap().velocity_m_s);
            }
            let ledger = sys.ledger();
            let radiated_j = ledger.total_dissipated_j();
            assert!(
                radiated_j > 0.0,
                "acoustic radiation must carry strictly positive outgoing energy"
            );
            assert!(ledger.entropy_generated_j_per_k() > 0.0);
            assert!(
                ledger.energy_residual_j().abs() < 1.0e-11,
                "First Law residual too large: {}",
                ledger.energy_residual_j()
            );
            (vel_trace, radiated_j)
        })
    };

    let (v_full, rad_j_full) = run_coupled(note2.load.clone());
    let (v_red, rad_j_red) = run_coupled(reduced_load);

    let initial_ke = 0.5 * m_eff_kg * 0.40 * 0.40;
    assert!(rad_j_full > 0.01 * initial_ke && rad_j_full < initial_ke);
    assert!(rad_j_red > 0.01 * initial_ke && rad_j_red < initial_ke);

    let diff_sq: f64 = v_full
        .iter()
        .zip(&v_red)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    let ref_sq: f64 = v_full.iter().map(|a| a * a).sum();
    let rel_vel_disc = (diff_sq / ref_sq).sqrt();
    assert!(rel_vel_disc.is_finite() && rel_vel_disc < 0.05);

    eprintln!(
        "coupled membrane radiation: full_states={}, reduced_states={} ({:.1}x speedup), E_rad_full={:.4e} J, E_rad_red={:.4e} J, time-domain rel_vel_disc={:.3e}, freq_err={:.3e}",
        red_report.state_count_before,
        red_report.state_count_after,
        red_report.estimated_step_cost_speedup,
        rad_j_full,
        rad_j_red,
        rel_vel_disc,
        red_report.max_relative_impedance_error,
    );
}

fn disk_area_samples(
    center: [f64; 2],
    radius_m: f64,
    n_grid: usize,
    mode_count: usize,
    mode_index: usize,
) -> (Vec<AreaSample>, f64) {
    let step = (2.0 * radius_m) / (n_grid as f64);
    let cell_area = step * step;
    let mut cells = Vec::new();
    let mut area_sum = 0.0;
    for iy in 0..n_grid {
        let dy = -radius_m + (iy as f64 + 0.5) * step;
        for ix in 0..n_grid {
            let dx = -radius_m + (ix as f64 + 0.5) * step;
            if dx * dx + dy * dy <= radius_m * radius_m {
                let mut shape = vec![0.0; mode_count];
                shape[mode_index] = 1.0;
                cells.push(AreaSample {
                    position_m: [center[0] + dx, center[1] + dy],
                    area_m2: cell_area,
                    mode_shape: shape,
                });
                area_sum += cell_area;
            }
        }
    }
    // Scale cell areas uniformly so total area matches pi * r^2 exactly.
    let target = core::f64::consts::PI * radius_m * radius_m;
    let scale = target / area_sum;
    for cell in &mut cells {
        cell.area_m2 *= scale;
    }
    (cells, target)
}

fn fibonacci_listeners(radius_m: f64, count: usize, upper_hemisphere_only: bool) -> ListenerSet {
    let golden = core::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut points = Vec::with_capacity(count);
    for i in 0..count {
        let u = (i as f64 + 0.5) / (count as f64);
        let z = if upper_hemisphere_only {
            u
        } else {
            1.0 - 2.0 * u
        };
        let r_xy = (1.0 - z * z).max(0.0).sqrt();
        let theta = golden * (i as f64);
        points.push(ListenerPoint {
            id: format!("far-{i}"),
            position_m: [
                radius_m * r_xy * theta.cos(),
                radius_m * r_xy * theta.sin(),
                radius_m * z,
            ],
        });
    }
    ListenerSet { points }
}

fn net_port_power_w(z_row_major: &[C64], p: usize, u: &[C64]) -> f64 {
    // Time-averaged power P = 1/2 Re(u^H Z u) for e^{-i omega t} phasors.
    let mut acc = C64::ZERO;
    for i in 0..p {
        let mut zu_i = C64::ZERO;
        for j in 0..p {
            zu_i = zu_i + z_row_major[i * p + j] * u[j];
        }
        acc = acc + u[i].conj() * zu_i;
    }
    0.5 * acc.re
}

#[test]
fn modal_loading_opposed_pistons_reciprocity_antisymmetric_limit_and_far_field_power() {
    let air = Medium::air();
    let radius_a = 0.04;
    let half_sep = 0.07;
    let (mut samples, area_0) = disk_area_samples([-half_sep, 0.0], radius_a, 8, 2, 0);
    let (piston_1, area_1) = disk_area_samples([half_sep, 0.0], radius_a, 8, 2, 1);
    assert!((area_0 - area_1).abs() < 1e-14);
    samples.extend(piston_1);

    let omegas = log_omegas(40.0, 900.0, 22);
    let bake = modal_radiation_loading(
        SurfaceModeTraces::PlanarBaffled { samples: &samples },
        LoadingRoute::PlanarBaffledRayleigh,
        &omegas,
        air,
        hash_bytes(b"7v7fs-opposed-pistons"),
        100_000,
        || false,
    )
    .expect("modal_radiation_loading on opposed pistons");

    let load = ExteriorLoadRealization::from_modal_loading_bake(&bake, 4, 18, || false)
        .expect("from_modal_loading_bake");
    let comp = ExteriorRadiationComponent::from_modal_loading_bake(
        &bake,
        4,
        18,
        &["piston_left", "piston_right"],
        &[],
        || false,
    )
    .expect("component from_modal_loading_bake");
    assert_eq!(comp.load().port_dim(), 2);

    // 1. Off-diagonal reciprocity & genuinely nonzero mutual pressure reaction.
    for row in bake.rows() {
        let z = row.impedance();
        let norm = z.iter().map(|v| v.norm_sq()).sum::<f64>().sqrt();
        assert!((z[1] - z[2]).norm_sq().sqrt() <= 1e-11 * norm);
        assert!(z[1].norm_sq().sqrt() > 0.05 * z[0].norm_sq().sqrt());
    }
    let m_low = load.low_frequency_added_mass(omegas[0]).unwrap();
    assert!((m_low[1] - m_low[2]).abs() <= 1e-12 * m_low[0].abs());
    assert!(m_low[0] > 0.0 && m_low[3] > 0.0 && m_low[1] > 0.0);
    assert!(
        m_low[0] > m_low[1],
        "opposed-piston added mass must be SPD (M_00 > M_01)"
    );

    // 2. Passive storage & nonnegative radiated power on fitted state-space load.
    let probe_x: Vec<f64> = (0..load.state_dim())
        .map(|i| 1e-3 * ((i + 1) as f64).cos())
        .collect();
    assert!(load.stored_energy_j(&probe_x) > 0.0);
    assert!(load.radiated_power_w(&probe_x, &[1.0, -1.0]) >= 0.0);
    assert!(load.radiated_power_w(&probe_x, &[1.0, 1.0]) > 0.0);

    // 3. Antisymmetric low-frequency limit: resistance cancels to dipole order O((kd)^2)
    //    while antisymmetric near-field added mass stays strictly positive O(1).
    let w_low = omegas[0];
    let z_low_baked = bake.rows()[0].impedance();
    let z_low_fit = load.model.eval_iw(w_low);
    let r_sym_baked =
        (z_low_baked[0] + z_low_baked[1] + z_low_baked[2] + z_low_baked[3]).re;
    let r_anti_baked =
        (z_low_baked[0] - z_low_baked[1] - z_low_baked[2] + z_low_baked[3]).re;
    let kd = (w_low / air.sound_speed) * (2.0 * half_sep);
    assert!(
        r_anti_baked > 0.0 && r_anti_baked / r_sym_baked < 0.02,
        "low-ka antisymmetric resistance must cancel to dipole order: R_anti={r_anti_baked:.3e}, R_sym={r_sym_baked:.3e}, kd={kd:.3e}"
    );
    let m_anti_fit =
        (z_low_fit[0] - z_low_fit[1] - z_low_fit[2] + z_low_fit[3]).im / w_low;
    let m_sym_fit =
        (z_low_fit[0] + z_low_fit[1] + z_low_fit[2] + z_low_fit[3]).im / w_low;
    assert!(
        m_anti_fit > 0.4 * m_sym_fit && m_anti_fit < m_sym_fit,
        "antisymmetric near-field mass must remain O(1) while smaller than symmetric mass: M_anti={m_anti_fit:.3e}, M_sym={m_sym_fit:.3e}"
    );

    // 4. Compare hemisphere-integrated far-field outgoing acoustic power against net port work.
    let r_far = 50.0;
    let n_far = 160;
    let listeners = fibonacci_listeners(r_far, n_far, true);
    let bundle = ExteriorObserverService::prepare(
        &ExteriorSurfaceSpec::PlanarBaffled { samples: &samples },
        air,
        &omegas,
        &listeners,
        ExteriorObserverOptions {
            backend: ExteriorBackendPreference::PlanarBaffledRayleigh,
            fit_order: 4,
            fit_iterations: 18,
            max_matrix_entries: 100_000,
        },
        None,
        || false,
    )
    .expect("far-field observer bundle");

    let d_omega = TAU / (n_far as f64); // upper hemisphere solid angle = 2*pi
    let drives: [[C64; 2]; 3] = [
        [C64::ONE, C64::ONE],
        [C64::ONE, C64::from_re(-1.0)],
        [C64::ONE, C64::new(-0.4, 0.6)],
    ];
    for freq_idx in [10usize, 16, 21] {
        let z_row = bake.rows()[freq_idx].impedance();
        for u in &drives {
            let p_port = net_port_power_w(z_row, 2, u);
            let p_far_vec = bundle.receiver_pressures_at_freq(freq_idx, u).unwrap();
            let p_far: f64 = p_far_vec
                .iter()
                .map(|p| p.norm_sq())
                .sum::<f64>()
                * (r_far * r_far * d_omega / (2.0 * air.density * air.sound_speed));
            let rel_err = (p_far - p_port).abs() / p_port.max(1e-30);
            assert!(
                rel_err < 0.015,
                "far-field outgoing power must match net port work at idx={freq_idx}: P_far={p_far:.6e}, P_port={p_port:.6e}, rel_err={rel_err:.3e}"
            );
        }
    }
}

#[test]
fn panelized_sphere_bem_recovers_breathing_impedance_dipole_limit_and_far_field_power() {
    let air = Medium::air();
    let radius = 0.12;
    let surface = SpherePanels::icosphere(radius, 2).expect("icosphere level 2 (320 panels)");
    let n_panels = surface.areas().len();
    let total_area: f64 = surface.areas().iter().sum();
    // Effective area-matched radius of the inscribed icosphere mesh for exact analytic comparison.
    let eff_radius = (total_area / (2.0 * TAU)).sqrt();

    let shapes = vec![
        vec![1.0; n_panels],
        surface.normals().iter().map(|n| n[2]).collect::<Vec<f64>>(),
    ];
    let omegas = log_omegas(60.0, 480.0, 12);
    let bake = modal_radiation_loading(
        SurfaceModeTraces::ClosedBody {
            surface: &surface,
            shapes: &shapes,
        },
        LoadingRoute::ClosedBodyGeometryPolicy,
        &omegas,
        air,
        hash_bytes(b"7v7fs-panelized-sphere"),
        100_000,
        || false,
    )
    .expect("closed-body modal_radiation_loading");

    let load = ExteriorLoadRealization::from_modal_loading_bake(&bake, 3, 18, || false)
        .expect("from_modal_loading_bake on panelized sphere");

    // 1. Recover analytical breathing sphere impedance across the band (both baked & fitted).
    for (idx, row) in bake.rows().iter().enumerate() {
        let omega = row.omega();
        let exact = analytic_pulsating_sphere_impedance(eff_radius, omega, air);
        let z_bem = row.impedance()[0];
        let rel_bem = (z_bem - exact).norm_sq().sqrt() / exact.norm_sq().sqrt();
        assert!(
            rel_bem < 0.03,
            "BEM breathing impedance mismatch at idx={idx} (f={:.1} Hz): bem={z_bem:?}, exact={exact:?}, rel={rel_bem:.3e}",
            omega / TAU
        );
        // Laplace fit uses s = +i omega (conjugate of e^{-i omega t}).
        let z_fit_laplace = load.model.eval_iw(omega)[0];
        let rel_fit = (z_fit_laplace.conj() - exact).norm_sq().sqrt() / exact.norm_sq().sqrt();
        assert!(
            rel_fit < 0.04,
            "fitted passive breathing impedance mismatch at idx={idx}: fit={z_fit_laplace:?}, exact={exact:?}, rel={rel_fit:.3e}"
        );
    }

    // 2. Antisymmetric (dipole) low-frequency limit:
    //    - Dipole resistance R_11 << monopole resistance R_00 at low ka.
    //    - Monopole added mass = 3 rho V, dipole added mass = 0.5 rho V (ratio ~ 6).
    let w_low = omegas[0];
    let z0_low = bake.rows()[0].impedance();
    assert!(
        z0_low[3].re > 0.0 && z0_low[3].re / z0_low[0].re < 0.02,
        "dipole low-frequency resistance must vanish relative to monopole: R_11={:.3e}, R_00={:.3e}",
        z0_low[3].re,
        z0_low[0].re
    );
    let m_low = load.low_frequency_added_mass(w_low).unwrap();
    let v_sphere = (4.0 / 3.0) * core::f64::consts::PI * eff_radius.powi(3);
    let m_mono_exact = 3.0 * air.density * v_sphere;
    let m_dipole_exact = 0.5 * air.density * v_sphere;
    assert!(
        (m_low[0] - m_mono_exact).abs() / m_mono_exact < 0.05,
        "monopole added mass mismatch: got {:.4e}, exact {:.4e}",
        m_low[0],
        m_mono_exact
    );
    assert!(
        (m_low[3] - m_dipole_exact).abs() / m_dipole_exact < 0.08,
        "dipole added mass mismatch: got {:.4e}, exact {:.4e}",
        m_low[3],
        m_dipole_exact
    );

    // 3. Compare full 4*pi far-field integrated outgoing power against net port work.
    let r_far = 50.0;
    let n_far = 200;
    let listeners = fibonacci_listeners(r_far, n_far, false);
    let bundle = ExteriorObserverService::prepare(
        &ExteriorSurfaceSpec::ClosedBody {
            surface: &surface,
            mode_shapes: &shapes,
            reciprocal_budget: None,
        },
        air,
        &omegas,
        &listeners,
        ExteriorObserverOptions {
            backend: ExteriorBackendPreference::ClosedBodyBemGeometryPolicy,
            fit_order: 3,
            fit_iterations: 18,
            max_matrix_entries: 100_000,
        },
        None,
        || false,
    )
    .expect("closed-body far-field bundle");

    let d_omega = 2.0 * TAU / (n_far as f64); // full sphere solid angle = 4*pi
    for freq_idx in [4usize, 8, 11] {
        let z_row = bake.rows()[freq_idx].impedance();
        for u in [
            [C64::ONE, C64::ZERO],
            [C64::ZERO, C64::ONE],
            [C64::ONE, C64::new(0.7, -0.5)],
        ] {
            let p_port = net_port_power_w(z_row, 2, &u);
            let p_far_vec = bundle.receiver_pressures_at_freq(freq_idx, &u).unwrap();
            let p_far: f64 = p_far_vec
                .iter()
                .map(|p| p.norm_sq())
                .sum::<f64>()
                * (r_far * r_far * d_omega / (2.0 * air.density * air.sound_speed));
            let rel_err = (p_far - p_port).abs() / p_port.max(1e-30);
            assert!(
                rel_err < 0.025,
                "closed-sphere far-field power must match net port work at idx={freq_idx}: P_far={p_far:.6e}, P_port={p_port:.6e}, rel_err={rel_err:.3e}"
            );
        }
    }
}

#[test]
fn vented_enclosure_modal_loading_bridge_counts_outer_end_once_and_closes_port_work() {
    let air = Medium::air();
    let r_panel = 0.06;
    let r_vent = 0.025;
    let (mut samples, area_panel) = disk_area_samples([-0.08, 0.0], r_panel, 8, 2, 0);
    let (vent_cells, area_vent) = disk_area_samples([0.08, 0.0], r_vent, 8, 2, 1);
    samples.extend(vent_cells);

    let omegas = log_omegas(50.0, 900.0, 20);
    let bake = modal_radiation_loading(
        SurfaceModeTraces::PlanarBaffled { samples: &samples },
        LoadingRoute::PlanarBaffledRayleigh,
        &omegas,
        air,
        hash_bytes(b"7v7fs-vented-enclosure"),
        100_000,
        || false,
    )
    .expect("vented enclosure modal_radiation_loading");

    // 1. Refuse double-counted outer end mass on open ports.
    let raw_load = ExteriorLoadRealization::from_modal_loading_bake(&bake, 4, 18, || false)
        .expect("raw load from modal_loading_bake");
    assert!(
        ExteriorRadiationComponent::panel_and_open_ports(
            raw_load.clone(),
            &["panel"],
            &[OpenPortBinding {
                id: "vent".into(),
                area_m2: area_vent,
                outer_end: EndInertiaOwner::Compact(NeckEnd::Flanged),
            }],
        )
        .is_err(),
        "compact outer end mass must be refused when solved exterior owns it"
    );
    assert!(
        ExteriorRadiationComponent::panel_and_open_ports(
            raw_load.clone(),
            &["panel"],
            &[OpenPortBinding {
                id: "vent".into(),
                area_m2: area_vent,
                outer_end: EndInertiaOwner::Residual {
                    total_inertance_kg_m4: 30.0,
                    resolved_inertance_kg_m4: 20.0,
                },
            }],
        )
        .is_err(),
        "residual outer end mass must be refused when solved exterior owns it"
    );

    // 2. Construct valid mixed-domain component: MechanicalForceVelocity panel + FluidPressureFlux vent.
    let rad_full = ExteriorRadiationComponent::from_modal_loading_bake(
        &bake,
        4,
        18,
        &["panel"],
        &[OpenPortBinding::solved_exterior("vent", area_vent)],
        || false,
    )
    .expect("mixed panel + open-port ExteriorRadiationComponent");

    // Verify off-diagonal panel-vent exterior added mass AND once-only Rayleigh outer end inertance.
    let m_ext = rad_full.load().low_frequency_added_mass(omegas[0]).unwrap();
    let l_outer_rayleigh = 8.0 * air.density / (3.0 * core::f64::consts::PI.powi(2) * r_vent);
    assert!(
        (m_ext[3] - l_outer_rayleigh).abs() / l_outer_rayleigh < 0.06,
        "vent outer inertance should recover flanged circular piston end mass: got {:.3e}, Rayleigh {:.3e}",
        m_ext[3],
        l_outer_rayleigh
    );
    assert!(
        (m_ext[1] - m_ext[2]).abs() <= 1e-12 * m_ext[0].abs().max(m_ext[3].abs())
            && m_ext[1] > 0.0,
        "panel-vent off-diagonal mutual exterior inertia must be symmetric and positive: {:?}",
        m_ext
    );

    // 3. Full fs-ports conformance check on the mixed-domain component.
    with_cx(|cx| {
        let n = rad_full.load().state_dim();
        let state: Vec<f64> = (0..n).map(|i| 1e-4 * ((i + 1) as f64).sin()).collect();
        let stale: Vec<f64> = state.iter().map(|x| -0.4 * x + 1e-5).collect();
        let inputs = [0.2, -3.0e-4, 293.15];
        let dt_s = 1.0 / 48_000.0;
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s,
            inputs: &inputs,
        };
        check_component(&rad_full, &case, cx).expect("mixed check_component");
        check_port_tangent(&rad_full, &case, 1e-5, 1e-8, cx).expect("mixed check_port_tangent");
        let mut z_sol = vec![0.0; n];
        let mut outs = [0.0; 3];
        rad_full
            .propose(&state, dt_s, &inputs, &mut z_sol, &mut outs, cx)
            .unwrap();
        check_stage_residual(&rad_full, &case, &z_sol, 1e-5, 1e-8, cx)
            .expect("mixed check_stage_residual");
    });

    // 4. Build an isolated-diagonal control (zeroing off-diagonal panel-vent impedance entries)
    //    so we prove off-diagonal exterior pressure coupling measurably changes the vented response.
    let (panel_only_cells, _) = disk_area_samples([-0.08, 0.0], r_panel, 8, 1, 0);
    let (vent_only_cells, _) = disk_area_samples([0.08, 0.0], r_vent, 8, 1, 0);
    let bake_p = modal_radiation_loading(
        SurfaceModeTraces::PlanarBaffled {
            samples: &panel_only_cells,
        },
        LoadingRoute::PlanarBaffledRayleigh,
        &omegas,
        air,
        hash_bytes(b"7v7fs-vent-panel-solo"),
        100_000,
        || false,
    )
    .unwrap();
    let bake_v = modal_radiation_loading(
        SurfaceModeTraces::PlanarBaffled {
            samples: &vent_only_cells,
        },
        LoadingRoute::PlanarBaffledRayleigh,
        &omegas,
        air,
        hash_bytes(b"7v7fs-vent-port-solo"),
        100_000,
        || false,
    )
    .unwrap();
    let rad_panel_solo = ExteriorRadiationComponent::from_modal_loading_bake(
        &bake_p,
        4,
        18,
        &["panel"],
        &[],
        || false,
    )
    .unwrap();
    let rad_vent_solo = ExteriorRadiationComponent::from_modal_loading_bake(
        &bake_v,
        4,
        18,
        &[],
        &[OpenPortBinding::solved_exterior("vent", area_vent)],
        || false,
    )
    .unwrap();

    // Shared enclosure physics: panel mass/stiffness, chamber compliance, and vent bore+inner end ONLY.
    let m_panel = 0.025;
    let k_panel = m_panel * (TAU * 180.0).powi(2);
    let v_box = 0.012;
    let k_chamber = air.density * air.sound_speed * air.sound_speed / v_box;
    let duct_len = 0.05;
    let inner_end_len = 0.85 * r_vent; // inner baffle end ONLY; outer end is in ExteriorRadiationComponent!
    let l_vent_inner = air.density * (duct_len + inner_end_len) / area_vent;
    let v0_panel = 0.30;
    let dt_s = 1.0 / 48_000.0;
    let steps = 256;

    // Coupled run with shared off-diagonal exterior storage.
    let run_shared = |rad: ExteriorRadiationComponent| -> (Vec<f64>, f64, f64) {
        let mut sys = SystemBuilder::new();
        let panel = sys
            .add_with_tangent(
                "panel",
                Mass::new(m_panel).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: v0_panel,
                },
            )
            .unwrap();
        let panel_spring = sys
            .add_with_tangent("panel_spring", Spring::new(k_panel, 0.0).unwrap(), 0.0_f64)
            .unwrap();
        let chamber = sys
            .add_with_tangent(
                "chamber",
                Spring::in_domain(PortKind::FluidPressureFlux, k_chamber, 0.0).unwrap(),
                0.0_f64,
            )
            .unwrap();
        let vent = sys
            .add_with_tangent(
                "vent_inner_air",
                Mass::in_domain(PortKind::FluidPressureFlux, l_vent_inner).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let rad_state = rad.zero_state();
        let rad_load = rad.load().clone();
        let rad_id = sys
            .add_with_tangent_and_stage_residual("exterior", rad, rad_state)
            .unwrap();
        let room = sys
            .add_with_tangent("room", HeatCapacity::new(500.0).unwrap(), 293.15)
            .unwrap();

        // Outward panel motion (+v_p) expands chamber (-A_p * v_p into chamber.a)
        // and drives outward velocity (+v_p) into exterior.panel via ratio -1.0.
        sys.common_flow_ratios(
            sys.port(panel, "p").unwrap(),
            &[
                (sys.port(panel_spring, "a").unwrap(), -1.0),
                (sys.port(chamber, "a").unwrap(), area_panel),
                (sys.port(rad_id, "panel").unwrap(), -1.0),
            ],
        )
        .unwrap();
        sys.boundary(
            sys.port(panel_spring, "b").unwrap(),
            Box::new(|_t, _dt, v| v[0] = 0.0),
        )
        .unwrap();
        // Outward vent volume flow (+Q_v) empties chamber (+Q_v at chamber.b -> q' = f_a - f_b = -A_p v_p - Q_v)
        // and drives outward volume flow (+Q_v) into exterior.vent via ratio -1.0.
        sys.common_flow_ratios(
            sys.port(vent, "p").unwrap(),
            &[
                (sys.port(chamber, "b").unwrap(), -1.0),
                (sys.port(rad_id, "vent").unwrap(), -1.0),
            ],
        )
        .unwrap();
        let heat = sys.port(rad_id, "heat").unwrap();
        sys.bond(sys.port(room, "heat").unwrap(), heat).unwrap();
        let mut sys = sys.seal().unwrap();
        sys.guess(heat, &[293.15]);

        with_cx(|cx| {
            let e0 = 0.5 * m_panel * v0_panel * v0_panel;
            let mut q_trace = Vec::with_capacity(steps);
            for _ in 0..steps {
                sys.step(dt_s, cx).unwrap();
                q_trace.push(sys.state::<Motion>(vent).unwrap().velocity_m_s);
            }
            let w_p = sys.state::<Motion>(panel).unwrap();
            let w_v = sys.state::<Motion>(vent).unwrap();
            let q_sp = *sys.state::<f64>(panel_spring).unwrap();
            let q_ch = *sys.state::<f64>(chamber).unwrap();
            let e_mech = 0.5 * m_panel * w_p.velocity_m_s.powi(2)
                + 0.5 * k_panel * q_sp * q_sp
                + 0.5 * l_vent_inner * w_v.velocity_m_s.powi(2)
                + 0.5 * k_chamber * q_ch * q_ch;
            let h_ext = rad_load.stored_energy_j(sys.state::<Vec<f64>>(rad_id).unwrap());
            let e_rad = sys.ledger().total_dissipated_j();
            assert!(
                (e0 - e_mech - h_ext - e_rad).abs() < 1e-11,
                "vented enclosure energy must close: residual={:.3e}",
                e0 - e_mech - h_ext - e_rad
            );
            assert!(sys.ledger().energy_residual_j().abs() < 1e-11);
            assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
            (q_trace, h_ext, e_rad)
        })
    };

    // Uncoupled diagonal exterior control (two separate exterior loads, zero cross-coupling).
    let run_uncoupled = || -> (Vec<f64>, f64) {
        let mut sys = SystemBuilder::new();
        let panel = sys
            .add_with_tangent(
                "panel",
                Mass::new(m_panel).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: v0_panel,
                },
            )
            .unwrap();
        let panel_spring = sys
            .add_with_tangent("panel_spring", Spring::new(k_panel, 0.0).unwrap(), 0.0_f64)
            .unwrap();
        let chamber = sys
            .add_with_tangent(
                "chamber",
                Spring::in_domain(PortKind::FluidPressureFlux, k_chamber, 0.0).unwrap(),
                0.0_f64,
            )
            .unwrap();
        let vent = sys
            .add_with_tangent(
                "vent_inner_air",
                Mass::in_domain(PortKind::FluidPressureFlux, l_vent_inner).unwrap(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let s_p = rad_panel_solo.zero_state();
        let s_v = rad_vent_solo.zero_state();
        let rad_p = sys
            .add_with_tangent_and_stage_residual("ext_p", rad_panel_solo, s_p)
            .unwrap();
        let rad_v = sys
            .add_with_tangent_and_stage_residual("ext_v", rad_vent_solo, s_v)
            .unwrap();
        let room = sys
            .add_with_tangent("room", HeatCapacity::new(500.0).unwrap(), 293.15)
            .unwrap();
        sys.common_flow_ratios(
            sys.port(panel, "p").unwrap(),
            &[
                (sys.port(panel_spring, "a").unwrap(), -1.0),
                (sys.port(chamber, "a").unwrap(), area_panel),
                (sys.port(rad_p, "panel").unwrap(), -1.0),
            ],
        )
        .unwrap();
        sys.boundary(
            sys.port(panel_spring, "b").unwrap(),
            Box::new(|_t, _dt, v| v[0] = 0.0),
        )
        .unwrap();
        sys.common_flow_ratios(
            sys.port(vent, "p").unwrap(),
            &[
                (sys.port(chamber, "b").unwrap(), -1.0),
                (sys.port(rad_v, "vent").unwrap(), -1.0),
            ],
        )
        .unwrap();
        let h_p = sys.port(rad_p, "heat").unwrap();
        let h_v = sys.port(rad_v, "heat").unwrap();
        sys.common_effort(sys.port(room, "heat").unwrap(), &[h_p, h_v])
            .unwrap();
        let mut sys = sys.seal().unwrap();
        sys.guess(h_p, &[293.15]);
        sys.guess(h_v, &[293.15]);
        with_cx(|cx| {
            let mut q_trace = Vec::with_capacity(steps);
            for _ in 0..steps {
                sys.step(dt_s, cx).unwrap();
                q_trace.push(sys.state::<Motion>(vent).unwrap().velocity_m_s);
            }
            (q_trace, sys.ledger().total_dissipated_j())
        })
    };

    let (q_shared, h_ext_shared, e_rad_shared) = run_shared(rad_full);
    let (q_uncoupled, e_rad_uncoupled) = run_uncoupled();
    let q_rms = (q_shared.iter().map(|v| v * v).sum::<f64>() / steps as f64).sqrt();
    let q_diff_rms = (q_shared
        .iter()
        .zip(&q_uncoupled)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / steps as f64)
        .sqrt();
    assert!(q_rms > 1e-4 && e_rad_shared > 0.0 && h_ext_shared >= 0.0);
    assert!(
        q_diff_rms / q_rms > 0.01 || (e_rad_shared - e_rad_uncoupled).abs() / e_rad_shared > 0.02,
        "shared off-diagonal panel-vent exterior storage must measurably alter dynamics vs diagonal-only control: q_diff/q_rms={:.3e}, e_rad_shared={:.4e}, e_rad_uncoupled={:.4e}",
        q_diff_rms / q_rms,
        e_rad_shared,
        e_rad_uncoupled
    );
}

#[test]
fn bowed_shell_with_two_open_ports_shares_exterior_storage_and_closes_work() {
    let air = Medium::air();
    let radius = 0.14;
    let surface = SpherePanels::icosphere(radius, 1).expect("icosphere level 1 (80 panels)");
    let n_panels = surface.areas().len();
    let centroids = surface.centroids();
    let normals = surface.normals();
    let areas = surface.areas();

    // Partition the closed 3D shell into two symmetric open f-hole patches on the upper front
    // face (+y and -y) and two signed moving shell modes (breathing + left-right rocking) on the
    // remaining structural panels.
    let mut left_port = vec![0.0; n_panels];
    let mut right_port = vec![0.0; n_panels];
    let mut breath_shell = vec![0.0; n_panels];
    let mut rock_shell = vec![0.0; n_panels];
    let mut area_left = 0.0;
    let mut area_right = 0.0;
    let mut area_breath = 0.0;
    let mut left_count = 0usize;
    let mut right_count = 0usize;
    for i in 0..n_panels {
        let c = centroids[i];
        let a = areas[i];
        if c[0] > 0.02 && c[2] > 0.01 && c[1] > 0.05 {
            left_port[i] = 1.0;
            area_left += a;
            left_count += 1;
        } else if c[0] > 0.02 && c[2] > 0.01 && c[1] < -0.05 {
            right_port[i] = 1.0;
            area_right += a;
            right_count += 1;
        } else {
            breath_shell[i] = 1.0;
            rock_shell[i] = normals[i][1]; // antisymmetric across y = 0
            area_breath += a;
        }
    }
    assert!(
        left_count >= 2 && right_count >= 2 && (area_left - area_right).abs() < 1e-12,
        "symmetric left/right f-hole patches required: left={left_count} ({area_left:.4e}), right={right_count} ({area_right:.4e})"
    );

    let shapes = vec![breath_shell, rock_shell, left_port, right_port];
    let omegas = log_omegas(100.0, 420.0, 10);
    // Discontinuous panel + localized f-hole aperture traces require the variational P1/P0
    // reciprocal Galerkin BEM owner so off-diagonal reciprocity and outgoing flux hold exactly.
    let reciprocal_bake = modal_radiation_loading_reciprocal(
        &surface,
        &shapes,
        &omegas,
        air,
        ReciprocalBudget {
            maximum_unknowns: 256,
            maximum_cache_bytes: 32 * 1024 * 1024,
            maximum_work: 500_000_000,
            angular_refinement: 0,
        },
        hash_bytes(b"7v7fs-bowed-shell-two-ports"),
        100_000,
        None,
        || false,
    )
    .expect("closed 3D bowed-shell modal_radiation_loading_reciprocal");
    assert!(
        reciprocal_bake.diagnostics.maximum_flux_balance < 1e-10,
        "variational Galerkin BEM must balance outgoing acoustic flux to machine precision: {:?}",
        reciprocal_bake.diagnostics
    );
    let bake = &reciprocal_bake.loading;

    let rad = ExteriorRadiationComponent::from_modal_loading_bake(
        bake,
        3,
        18,
        &["breath", "rock"],
        &[
            OpenPortBinding::solved_exterior("fhole_l", area_left),
            OpenPortBinding::solved_exterior("fhole_r", area_right),
        ],
        || false,
    )
    .expect("bowed-shell 4-port ExteriorRadiationComponent");

    // 1. Check preserved off-diagonal coupling symmetry and sign physics:
    //    - breath couples equally (same sign) to fhole_l and fhole_r.
    //    - rock couples with OPPOSITE signs to fhole_l and fhole_r.
    //    - fhole_l and fhole_r share positive mutual exterior inertia.
    let m_ext = rad.load().low_frequency_added_mass(omegas[0]).unwrap();
    let idx = |r: usize, c: usize| r * 4 + c;
    assert!(m_ext[idx(0, 2)] > 0.0 && m_ext[idx(0, 3)] > 0.0);
    assert!(
        (m_ext[idx(0, 2)] - m_ext[idx(0, 3)]).abs() / m_ext[idx(0, 2)].abs() < 0.05,
        "breathing mode must couple symmetrically to left/right f-holes: {:?}",
        (m_ext[idx(0, 2)], m_ext[idx(0, 3)])
    );
    assert!(
        m_ext[idx(1, 2)] * m_ext[idx(1, 3)] < 0.0,
        "rocking mode must couple oppositely to left/right f-holes: {:?}",
        (m_ext[idx(1, 2)], m_ext[idx(1, 3)])
    );
    assert!(m_ext[idx(2, 3)] > 0.0 && (m_ext[idx(2, 3)] - m_ext[idx(3, 2)]).abs() < 1e-12);

    // 2. Full fs-ports conformance check on the 4-port bowed-shell exterior component.
    with_cx(|cx| {
        let n = rad.load().state_dim();
        let state: Vec<f64> = (0..n).map(|i| 1e-4 * ((i + 1) as f64).cos()).collect();
        let stale: Vec<f64> = state.iter().map(|x| -0.3 * x + 1e-5).collect();
        let inputs = [0.15, -0.10, 2.0e-4, -1.5e-4, 293.15];
        let dt_s = 1.0 / 24_000.0;
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s,
            inputs: &inputs,
        };
        check_component(&rad, &case, cx).expect("bowed shell check_component");
        check_port_tangent(&rad, &case, 1e-5, 1e-8, cx).expect("bowed shell check_port_tangent");
        let mut z_sol = vec![0.0; n];
        let mut outs = [0.0; 5];
        rad.propose(&state, dt_s, &inputs, &mut z_sol, &mut outs, cx)
            .unwrap();
        check_stage_residual(&rad, &case, &z_sol, 1e-5, 1e-8, cx)
            .expect("bowed shell check_stage_residual");
    });

    // 3. Couple the lossless 2-mode bowed shell, cavity compliance, two f-hole inner air plugs
    //    (outer end inertia owned ONLY by `rad`), asymmetric bow-bridge drive, and shared exterior
    //    radiation storage inside `fs_system::System`.
    let m_breath = 0.08;
    let m_rock = 0.05;
    let k_breath = m_breath * (TAU * 220.0).powi(2);
    let k_rock = m_rock * (TAU * 310.0).powi(2);
    // 4 ports x 2 modes:
    //   p0 = breath exterior port [1, 0]
    //   p1 = rock exterior port   [0, 1]
    //   p2 = cavity sweep port    [1, 0]
    //   p3 = bow-bridge drive     [0.7, 0.6] (asymmetric bridge couples into BOTH shell modes!)
    let shell_bank = ModalBank::new(
        PortKind::MechanicalForceVelocity,
        vec![m_breath, m_rock],
        vec![k_breath, k_rock],
        vec![0.0, 0.0],
        vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.7, 0.6],
    )
    .expect("shell ModalBank");

    // Two f-hole air plugs: plate thickness + inner end correction ONLY (no outer end mass!).
    let r_eq = (area_left / core::f64::consts::PI).sqrt();
    let l_inner = air.density * (0.004 + 0.85 * r_eq) / area_left;
    // 2 DOFs (Q_L, Q_R) x 4 ports: p0=ext_L, p1=ext_R, p2=cav_L, p3=cav_R.
    let air_plugs = MultiportInertia::new(
        PortKind::FluidPressureFlux,
        vec![l_inner, 0.0, 0.0, l_inner],
        vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        4,
    )
    .expect("f-hole MultiportInertia");

    let v_cav = (4.0 / 3.0) * core::f64::consts::PI * radius.powi(3);
    let c_cav = v_cav / (air.density * air.sound_speed * air.sound_speed);
    let chamber = Storage::in_domain(PortKind::FluidPressureFlux, c_cav).unwrap();
    let bow_drive = Force::new(Waveform::sine(1.5, 220.0, 0.0, 0.0).unwrap());

    let mut sys = SystemBuilder::new();
    let shell_state = shell_bank.zero_state();
    let shell_id = sys
        .add_with_tangent_and_stage_residual("shell", shell_bank, shell_state)
        .unwrap();
    let plugs_id = sys
        .add_with_tangent("fhole_plugs", air_plugs, vec![0.0, 0.0])
        .unwrap();
    let chamber_id = sys
        .add_with_tangent("cavity", chamber, 0.0_f64)
        .unwrap();
    let bow_id = sys
        .add_with_tangent("bow_drive", bow_drive, SourceAccount::default())
        .unwrap();
    let rad_state = rad.zero_state();
    let rad_load = rad.load().clone();
    let rad_id = sys
        .add_with_tangent_and_stage_residual("exterior", rad, rad_state)
        .unwrap();
    let room_id = sys
        .add_with_tangent("room", HeatCapacity::new(500.0).unwrap(), 293.15)
        .unwrap();

    // Cavity common-effort junction: outward breathing (+A_breath * v_0) and outward f-hole flows
    // (+Q_L, +Q_R) expand the cavity (-A_breath v_0 - Q_L - Q_R enters `chamber`).
    sys.common_effort_ratios(
        sys.port(chamber_id, "p").unwrap(),
        &[
            (sys.port(shell_id, "p2").unwrap(), area_breath),
            (sys.port(plugs_id, "p2").unwrap(), 1.0),
            (sys.port(plugs_id, "p3").unwrap(), 1.0),
        ],
    )
    .unwrap();
    // Shared exterior radiation ports with outward velocity / volume-flow sign (ratio -1.0).
    for (src_id, src_port, rad_port) in [
        (shell_id, "p0", "breath"),
        (shell_id, "p1", "rock"),
        (plugs_id, "p0", "fhole_l"),
        (plugs_id, "p1", "fhole_r"),
    ] {
        sys.common_flow_ratios(
            sys.port(src_id, src_port).unwrap(),
            &[(sys.port(rad_id, rad_port).unwrap(), -1.0)],
        )
        .unwrap();
    }
    sys.common_flow(
        sys.port(shell_id, "p3").unwrap(),
        &[sys.port(bow_id, "p").unwrap()],
    )
    .unwrap();
    let heat = sys.port(rad_id, "heat").unwrap();
    sys.bond(sys.port(room_id, "heat").unwrap(), heat).unwrap();
    let mut sys = sys.seal().unwrap();
    sys.guess(heat, &[293.15]);

    with_cx(|cx| {
        let dt_s = 1.0 / 24_000.0;
        let mut max_q_asym = 0.0_f64;
        let mut max_q_sum = 0.0_f64;
        for _ in 0..240 {
            sys.step(dt_s, cx).unwrap();
            let q = sys.state::<Vec<f64>>(plugs_id).unwrap();
            max_q_asym = max_q_asym.max((q[0] - q[1]).abs());
            max_q_sum = max_q_sum.max((q[0] + q[1]).abs());
        }
        let sh = sys.state::<ModalBankState>(shell_id).unwrap();
        let q = sys.state::<Vec<f64>>(plugs_id).unwrap();
        let v_comp = *sys.state::<f64>(chamber_id).unwrap();
        let bow_acc = *sys.state::<SourceAccount>(bow_id).unwrap();
        let x_ext = sys.state::<Vec<f64>>(rad_id).unwrap();

        let e_shell = 0.5 * m_breath * sh.velocity[0].powi(2)
            + 0.5 * k_breath * sh.displacement[0].powi(2)
            + 0.5 * m_rock * sh.velocity[1].powi(2)
            + 0.5 * k_rock * sh.displacement[1].powi(2);
        let e_plugs = 0.5 * l_inner * (q[0] * q[0] + q[1] * q[1]);
        let e_cav = 0.5 * v_comp * v_comp / c_cav;
        let h_ext = rad_load.stored_energy_j(x_ext);
        let e_rad = sys.ledger().total_dissipated_j();
        let w_bow = -bow_acc.energy_in_j;

        assert!(w_bow > 0.0 && e_rad > 0.0 && h_ext > 0.0);
        assert!(
            max_q_sum > 1e-5 && max_q_asym > 1e-7,
            "bowed shell must excite both symmetric cavity pumping and asymmetric exterior-coupled f-hole flow: max_sum={max_q_sum:.3e}, max_asym={max_q_asym:.3e}"
        );
        let energy_err = (e_shell + e_plugs + e_cav + h_ext + e_rad - w_bow).abs();
        assert!(
            energy_err < 1e-10,
            "bowed shell First Law mismatch: E_shell+E_plugs+E_cav+H_ext+E_rad={:.6e}, W_bow={:.6e}, err={energy_err:.3e}",
            e_shell + e_plugs + e_cav + h_ext + e_rad,
            w_bow
        );
        assert!(sys.ledger().energy_residual_j().abs() < 1e-11);
        assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
    });
}
