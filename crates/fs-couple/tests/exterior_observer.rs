//! Drop-in `ExteriorRadiationComponent` conformance (`Component`, `PortTangent`,
//! `StageResidual`), coupled time-domain acoustic radiation damping inside
//! `fs_system::System`, cached cello-like multi-run operator reuse, and
//! full-vs-reduced order radiation load stepping (bead `frankensim-rc-1109-root-3gc12.12.6`).

use core::f64::consts::TAU;
use core::num::NonZeroUsize;

use fs_bem::exterior_observer::{
    AnalyticSphereMode, ExteriorBackendPreference, ExteriorCacheStatus, ExteriorLoadRealization,
    ExteriorObserverOptions, ExteriorObserverService, ExteriorSurfaceSpec, InMemoryExteriorCache,
    ListenerPoint, ListenerSet,
};
use fs_bem::helmholtz::Medium;
use fs_bem::helmholtz::rayleigh_modal::AreaSample;
use fs_bem::modal_loading::SurfaceModeTraces;
use fs_bem::panel3d::SpherePanels;
use fs_couple::exterior_observer::ExteriorRadiationComponent;
use fs_exec::{CancelGate, Cx};
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_stage_residual,
};
use fs_ports::component::{Component, PortRole, PortSpec};
use fs_ports::{PortKind, StableId};
use fs_system::SystemBuilder;
use fs_system::elements::{HeatCapacity, Mass, Motion, Spring};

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
