//! Drop-in multi-rung solid `Component` conformance, live energy-conserving
//! rung handover inside `fs_system::System`, and acceptance tests running both
//! a watch hairspring and a guitar top at two rungs with measured discrepancies
//! (bead `frankensim-rc-1109-root-3gc12.11.5`).

use core::num::NonZeroUsize;

use fs_couple::solid_fidelity::solid_rung_component;
use fs_exec::{CancelGate, Cx};
use fs_phs::sparse::SparsePhsSolveConfig;
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_stage_residual,
};
use fs_ports::component::{PortRole, PortSpec};
use fs_ports::{PortKind, StableId};
use fs_solid::craig_bampton::{
    FidelityBudget, FidelityVerdict, ProbeBand, SolidFidelityLadder, SolidPartModel, SolidRung,
    SolidThermalDilation, handover_state, measure_rung_discrepancy,
};
use fs_solid::shell::{
    AssemblyBudget, DampingModel, ShellIdentity, ShellMaterial, ShellNode, ShellPlate, ShellSupport,
};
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
                seed: 115,
                kernel_id: 11,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        run(&cx)
    })
}

fn force_port(name: &str) -> PortSpec {
    PortSpec::power(
        StableId::new(name).unwrap(),
        PortKind::MechanicalForceVelocity,
        PortRole::EffortIn,
        NonZeroUsize::MIN,
    )
    .unwrap()
}

fn torque_port(name: &str) -> PortSpec {
    PortSpec::power(
        StableId::new(name).unwrap(),
        PortKind::RotationalTorqueAngularVelocity,
        PortRole::EffortIn,
        NonZeroUsize::MIN,
    )
    .unwrap()
}

/// Restrict a full `(K, M, C)` model by eliminating one clamped DOF index
/// (e.g. pinning the hairspring inner collet translation at the balance staff).
fn pin_single_dof(
    base: &SolidPartModel,
    clamped_dof: usize,
    new_name: &str,
    kept_port_dof_old: usize,
    thermal: Option<SolidThermalDilation>,
) -> SolidPartModel {
    let n_old = base.full_dim();
    let keep: Vec<usize> = (0..n_old).filter(|&d| d != clamped_dof).collect();
    let n_new = keep.len();
    let mut k = vec![0.0; n_new * n_new];
    let mut m = vec![0.0; n_new * n_new];
    let mut c = vec![0.0; n_new * n_new];
    for (ri, &ro) in keep.iter().enumerate() {
        for (ci, &co) in keep.iter().enumerate() {
            k[ri * n_new + ci] = base.stiffness()[ro * n_old + co];
            m[ri * n_new + ci] = base.mass()[ro * n_old + co];
            c[ri * n_new + ci] = base.damping()[ro * n_old + co];
        }
    }
    let new_port_dof = keep
        .iter()
        .position(|&d| d == kept_port_dof_old)
        .expect("port DOF must remain free");
    SolidPartModel::new(new_name, n_new, k, m, c, vec![new_port_dof], thermal)
        .expect("valid pinned solid part")
}

#[test]
fn cantilever_rungs_conform_as_drop_in_components_and_conserve_energy_across_live_handover() {
    let n_elements = 8;
    let length_m: f64 = 0.40;
    let width_m: f64 = 0.020;
    let thickness_m: f64 = 0.004;
    let ei = 200.0e9 * width_m * thickness_m.powi(3) / 12.0;
    let rho_a = 7_850.0 * width_m * thickness_m;
    let n = 2 * n_elements;

    let model = SolidPartModel::from_euler_bernoulli_beam(
        "cantilever-live",
        n_elements,
        length_m,
        ei,
        rho_a,
        0.5,
        2.0e-5,
        vec![n - 2, n - 1],
        None,
    )
    .unwrap();

    let rigid = model.build_rung(SolidRung::Rigid).unwrap();
    let cb2 = model
        .build_rung(SolidRung::Reduced {
            fixed_modes: 2,
            residual_flexibility: true,
        })
        .unwrap();
    let full = model.build_rung(SolidRung::FullFe).unwrap();

    let ports = || vec![force_port("tip_force"), torque_port("tip_torque")];

    let comp_rigid = solid_rung_component(&rigid, ports(), SparsePhsSolveConfig::default()).unwrap();
    let comp_cb2 = solid_rung_component(&cb2, ports(), SparsePhsSolveConfig::default()).unwrap();
    let comp_full = solid_rung_component(&full, ports(), SparsePhsSolveConfig::default()).unwrap();

    with_cx(|cx| {
        // 1. Full conformance kit on Rigid and Reduced rungs (drop-in Components).
        for (block, comp) in [(&rigid, &comp_rigid), (&cb2, &comp_cb2)] {
            let r = block.reduced_dim();
            let q: Vec<f64> = (0..r).map(|i| 1.0e-4 * ((i + 1) as f64).sin()).collect();
            let v: Vec<f64> = (0..r).map(|i| 2.0e-2 * ((i + 1) as f64).cos()).collect();
            let state = block.encode_phs_state(&q, &v).unwrap();
            let stale: Vec<f64> = state.iter().map(|x| -0.6 * x + 1.0e-5).collect();
            let inputs = [0.8, 0.02, 300.0];
            let dt_s = 5.0e-4;
            let case = Case {
                state: &state,
                stale: &stale,
                dt_s,
                inputs: &inputs,
            };
            check_component(comp, &case, cx).expect("check_component");
            check_port_tangent(comp, &case, 1.0e-5, 1.0e-8, cx).expect("check_port_tangent");
            let z_sol = comp.solve_stage(&state, dt_s, &inputs, cx).unwrap();
            check_stage_residual(comp, &case, &z_sol, 1.0e-5, 1.0e-8, cx)
                .expect("check_stage_residual");
        }

        // 2. Step Reduced(2, true) inside fs_system::System, then escalate live to FullFe
        //    via handover_state and continue on the EXACT same system topology.
        let r_cb = cb2.reduced_dim();
        let x0_cb = vec![0.0; 2 * r_cb];
        let mut b1 = SystemBuilder::new();
        let solid1 = b1
            .add_with_tangent_and_stage_residual("cantilever", comp_cb2, x0_cb)
            .unwrap();
        let sink1 = b1
            .add_with_tangent("thermal_sink", HeatCapacity::new(100.0).unwrap(), 300.0)
            .unwrap();
        let heat1 = b1.port(solid1, "heat").unwrap();
        b1.bond(b1.port(sink1, "heat").unwrap(), heat1).unwrap();
        b1.boundary(
            b1.port(solid1, "tip_force").unwrap(),
            Box::new(|t_s, _dt_s, v| v[0] = 2.0 * (40.0 * t_s).sin()),
        )
        .unwrap();
        b1.boundary(
            b1.port(solid1, "tip_torque").unwrap(),
            Box::new(|_t_s, _dt_s, v| v[0] = 0.0),
        )
        .unwrap();
        let mut sys1 = b1.seal().unwrap();
        sys1.guess(heat1, &[300.0]);

        let dt_s = 5.0e-4;
        for _ in 0..20 {
            sys1.step(dt_s, cx).unwrap();
        }
        assert!(sys1.ledger().total_dissipated_j() >= 0.0);
        assert!(sys1.ledger().energy_residual_j().abs() < 1.0e-9);
        let state_before_handover: Vec<f64> = sys1.state::<Vec<f64>>(solid1).unwrap().clone();
        let (e_pot_1, e_kin_1) = cb2.mechanical_energy_j(&state_before_handover).unwrap();
        let e_before = e_pot_1 + e_kin_1;
        assert!(e_before > 0.0);

        // Execute energy-conserving prolongation handover CB(2)+Rubin -> FullFe.
        let (state_full, handover) =
            handover_state(&model, &cb2, &full, &state_before_handover).unwrap();
        assert!(
            handover.omitted_energy_j() < 1.0e-12 * e_before,
            "nested prolongation must conserve energy: {handover:?}"
        );
        assert!(
            (handover.energy_after_j() - e_before).abs() < 1.0e-12 * e_before,
            "energy jump across handover: {handover:?}"
        );

        // Continue stepping on the exact same System wiring at FullFe rung.
        let mut b2 = SystemBuilder::new();
        let solid2 = b2
            .add_with_tangent_and_stage_residual("cantilever", comp_full, state_full)
            .unwrap();
        let sink2 = b2
            .add_with_tangent("thermal_sink", HeatCapacity::new(100.0).unwrap(), 300.0)
            .unwrap();
        let heat2 = b2.port(solid2, "heat").unwrap();
        b2.bond(b2.port(sink2, "heat").unwrap(), heat2).unwrap();
        b2.boundary(
            b2.port(solid2, "tip_force").unwrap(),
            Box::new(|t_s, _dt_s, v| v[0] = 2.0 * (40.0 * (t_s + 0.01)).sin()),
        )
        .unwrap();
        b2.boundary(
            b2.port(solid2, "tip_torque").unwrap(),
            Box::new(|_t_s, _dt_s, v| v[0] = 0.0),
        )
        .unwrap();
        let mut sys2 = b2.seal().unwrap();
        sys2.guess(heat2, &[300.0]);

        for _ in 0..20 {
            sys2.step(dt_s, cx).unwrap();
        }
        let ledger = sys2.ledger();
        assert!(ledger.total_dissipated_j() > 0.0);
        assert!(ledger.entropy_generated_j_per_k() >= -1.0e-15);
        assert!(
            ledger.energy_residual_j().abs() < 1.0e-9,
            "cantilever post-handover First Law residual {}",
            ledger.energy_residual_j()
        );
    });
}

#[test]
fn watch_hairspring_runs_at_two_rungs_with_reported_discrepancy_and_thermal_shift() {
    // Realistic Nivaflex/Elinvar watch hairspring pinned in translation at the
    // balance staff (w_tip = 0), exposing the collet rotational torque/omega port.
    let length_m: f64 = 0.16;
    let width_m: f64 = 0.22e-3;
    let thickness_m: f64 = 0.036e-3;
    let youngs_pa = 200.0e9;
    let density_kg_m3 = 8_100.0;
    let ei = youngs_pa * width_m * thickness_m.powi(3) / 12.0;
    let rho_a = density_kg_m3 * width_m * thickness_m;
    let n_elements = 10;
    let n_raw = 2 * n_elements;

    let raw_beam = SolidPartModel::from_euler_bernoulli_beam(
        "hairspring-raw",
        n_elements,
        length_m,
        ei,
        rho_a,
        0.08,
        2.0e-6,
        vec![n_raw - 1],
        None,
    )
    .unwrap();

    let thermal = SolidThermalDilation {
        alpha_per_k: 11.0e-6,
        reference_temperature_k: 293.15,
        characteristic_length_m: length_m,
        modulus_temp_coeff_per_k: -20.0e-6,
        thermal_load_per_k: None,
    };
    let hairspring = pin_single_dof(
        &raw_beam,
        n_raw - 2, // pin w_tip at balance staff pivot
        "watch-hairspring",
        n_raw - 1, // collet rotation port
        Some(thermal),
    );

    // Check physical hairspring stiffness k_theta = 4 EI / L.
    let full = hairspring.build_rung(SolidRung::FullFe).unwrap();
    let k_theta_fe = 1.0 / full.static_port_compliance().unwrap()[0];
    let k_theta_analytic = 4.0 * ei / length_m;
    assert!((k_theta_fe - k_theta_analytic).abs() / k_theta_analytic < 1.0e-10);

    // Build two-tier ladder covering the 4 Hz balance beat and internal surge modes.
    let band = ProbeBand {
        f_min_hz: 1.0,
        f_max_hz: 25.0,
        samples: 40,
    };
    let ladder = SolidFidelityLadder::build(
        &hairspring,
        &[
            SolidRung::Rigid,
            SolidRung::Reduced {
                fixed_modes: 2,
                residual_flexibility: true,
            },
            SolidRung::FullFe,
        ],
        band,
    )
    .unwrap();

    let rigid_block = ladder.block(SolidRung::Rigid).unwrap();
    let reduced_block = ladder
        .block(SolidRung::Reduced {
            fixed_modes: 2,
            residual_flexibility: true,
        })
        .unwrap();
    let full_block = ladder.block(SolidRung::FullFe).unwrap();

    let disc_rigid_vs_full = measure_rung_discrepancy(rigid_block, full_block, band).unwrap();
    let disc_reduced_vs_full = measure_rung_discrepancy(reduced_block, full_block, band).unwrap();

    // Reduced rung strictly beats Rigid on the surge-mode band while preserving exact static rate.
    assert!(disc_rigid_vs_full.static_compliance_rel_error < 1.0e-11);
    assert!(disc_reduced_vs_full.static_compliance_rel_error < 1.0e-11);
    assert!(
        disc_reduced_vs_full.max_relative_mobility_error
            < disc_rigid_vs_full.max_relative_mobility_error,
        "reduced={} vs rigid={}",
        disc_reduced_vs_full.max_relative_mobility_error,
        disc_rigid_vs_full.max_relative_mobility_error
    );

    // Thermal stiffness shift across +20 K is explicit and physically bounded.
    let k_factor_hot = hairspring
        .thermal()
        .unwrap()
        .flexural_stiffness_factor(313.15);
    assert!((k_factor_hot - (1.0 + (-20.0e-6 + 33.0e-6) * 20.0)).abs() < 1.0e-14);

    // Run BOTH rungs (Rigid and Reduced(2, true)) coupled to the EXACT SAME
    // 4 Hz balance wheel inertia inside fs_system::System!
    let i_balance_kg_m2 = 6.7e-9; // ~4.0 Hz beat with k_theta = 4.28e-6 N m/rad
    let dt_s = 1.0e-3;
    let steps = 40;

    let run_balance_escapement = |block: &fs_solid::craig_bampton::ReducedSolidBlock| -> Vec<f64> {
        let comp = solid_rung_component(
            block,
            vec![torque_port("collet")],
            SparsePhsSolveConfig::default(),
        )
        .unwrap();
        let x0 = vec![0.0; 2 * block.reduced_dim()];
        let balance = Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, i_balance_kg_m2)
            .unwrap();
        // Press-fit brass collet coupling (~100x stiffer than hairspring).
        let collet_coupler =
            Spring::in_domain(PortKind::RotationalTorqueAngularVelocity, 4.0e-4, 0.0).unwrap();
        let mut builder = SystemBuilder::new();
        let spring_id = builder
            .add_with_tangent_and_stage_residual("hairspring", comp, x0)
            .unwrap();
        let wheel_id = builder
            .add_with_tangent(
                "balance_wheel",
                balance,
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 25.0, // initial 25 rad/s impulse
                },
            )
            .unwrap();
        let coupler_id = builder
            .add_with_tangent("collet_coupler", collet_coupler, 0.0_f64)
            .unwrap();
        let sink_id = builder
            .add_with_tangent("case_thermal", HeatCapacity::new(20.0).unwrap(), 293.15)
            .unwrap();
        let collet = builder.port(spring_id, "collet").unwrap();
        let staff = builder.port(wheel_id, "p").unwrap();
        let coupler_a = builder.port(coupler_id, "a").unwrap();
        let coupler_b = builder.port(coupler_id, "b").unwrap();
        let heat = builder.port(spring_id, "heat").unwrap();
        builder.common_flow(staff, &[coupler_a]).unwrap();
        builder.common_flow(collet, &[coupler_b]).unwrap();
        builder
            .bond(builder.port(sink_id, "heat").unwrap(), heat)
            .unwrap();
        let mut sys = builder.seal().unwrap();
        sys.guess(heat, &[293.15]);

        with_cx(|cx| {
            let mut omega_trace = Vec::with_capacity(steps);
            for _ in 0..steps {
                sys.step(dt_s, cx).unwrap();
                let motion: Motion = *sys.state::<Motion>(wheel_id).unwrap();
                omega_trace.push(motion.velocity_m_s);
            }
            let ledger = sys.ledger();
            assert!(ledger.total_dissipated_j() >= 0.0);
            assert!(ledger.entropy_generated_j_per_k() >= -1.0e-15);
            assert!(
                ledger.energy_residual_j().abs() < 1.0e-11,
                "hairspring First Law residual {}",
                ledger.energy_residual_j()
            );
            omega_trace
        })
    };

    let omega_rigid = run_balance_escapement(rigid_block);
    let omega_reduced = run_balance_escapement(reduced_block);
    let omega_full = run_balance_escapement(full_block);

    // Every rung oscillates cleanly under the hairspring restoring torque.
    assert!(omega_rigid.last().unwrap() < &20.0);
    assert!(omega_reduced.last().unwrap() < &20.0);
    assert!(omega_full.last().unwrap() < &20.0);

    let rel_rms = |a: &[f64], reference: &[f64]| -> f64 {
        let diff_sq: f64 = a
            .iter()
            .zip(reference)
            .map(|(x, y)| (x - y) * (x - y))
            .sum();
        let ref_sq: f64 = reference.iter().map(|y| y * y).sum();
        (diff_sq / ref_sq).sqrt()
    };
    let rel_time_rigid_vs_full = rel_rms(&omega_rigid, &omega_full);
    let rel_time_reduced_vs_full = rel_rms(&omega_reduced, &omega_full);
    eprintln!(
        "watch hairspring: rigid vs full max_mob_err={:.3e} (time omega rel_disc={:.3e}), cb(2)+rubin vs full max_mob_err={:.3e} (time omega rel_disc={:.3e})",
        disc_rigid_vs_full.max_relative_mobility_error,
        rel_time_rigid_vs_full,
        disc_reduced_vs_full.max_relative_mobility_error,
        rel_time_reduced_vs_full
    );
    assert!(rel_time_rigid_vs_full.is_finite());
    assert!(rel_time_reduced_vs_full.is_finite());
    assert!(
        rel_time_reduced_vs_full < rel_time_rigid_vs_full,
        "escalating hairspring rung should reduce time-domain discrepancy vs FullFe: cb(2)+rubin={rel_time_reduced_vs_full} vs rigid={rel_time_rigid_vs_full}"
    );
    assert!(
        rel_time_reduced_vs_full < 0.05,
        "cb(2)+rubin hairspring time-domain discrepancy too high: {rel_time_reduced_vs_full}"
    );
}

#[test]
fn guitar_top_runs_at_two_rungs_with_live_cap_and_reported_discrepancy() {
    // Sitka spruce guitar top plate (3x3 mesh, 3 pinned perimeter corners, center bridge z port).
    let (nx, ny) = (3, 3);
    let (lx, ly) = (0.48, 0.36);
    let mut nodes = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let y = ly * (iy as f64) / ((ny - 1) as f64);
        for ix in 0..nx {
            let x = lx * (ix as f64) / ((nx - 1) as f64);
            nodes.push(ShellNode {
                position_m: [x, y, 0.0],
            });
        }
    }
    let mut triangles = Vec::new();
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let n00 = iy * nx + ix;
            let n10 = n00 + 1;
            let n01 = (iy + 1) * nx + ix;
            let n11 = n01 + 1;
            triangles.push([n00, n10, n11]);
            triangles.push([n00, n11, n01]);
        }
    }
    let plate = ShellPlate {
        nodes,
        triangles,
        thickness_m: 0.0028,
        material: ShellMaterial {
            youngs_modulus_pa: 11.0e9,
            poisson_ratio: 0.37,
            density_kg_m3: 430.0,
        },
        identity: ShellIdentity {
            model_id: "guitar-top-spruce".into(),
            source_id: "sitka-spruce-card".into(),
            state_id: "live-vs-ref".into(),
        },
        support: Some(ShellSupport {
            node_indices: [0, nx - 1, (ny - 1) * nx],
            normal: [0.0, 0.0, 1.0],
        }),
        damping: DampingModel::Rayleigh {
            mass_proportional_per_s: 4.0,
            stiffness_proportional_s: 2.5e-5,
        },
        budget: AssemblyBudget {
            max_nodes: 64,
            max_triangles: 128,
            max_matrix_entries: 64 * 6 * 64 * 6,
            max_work_units: 65_536,
            max_conditioning_dofs: 16,
        },
    };
    let assembly = plate.assemble().unwrap();
    let center_z_dof = 6 * ((ny / 2) * nx + (nx / 2)) + 2;
    let bridge_port_dof = assembly
        .free_dofs
        .iter()
        .position(|&d| d == center_z_dof)
        .unwrap();

    let guitar_top = SolidPartModel::from_shell_assembly(
        "guitar-top",
        &assembly,
        vec![bridge_port_dof],
        None,
    )
    .unwrap();
    let full_ref = guitar_top.build_rung(SolidRung::FullFe).unwrap();
    let f1_hz = full_ref.fundamental_frequency_hz().unwrap();

    let band = ProbeBand {
        f_min_hz: 0.3 * f1_hz,
        f_max_hz: 3.0 * f1_hz,
        samples: 35,
    };
    let ladder = SolidFidelityLadder::build(
        &guitar_top,
        &[
            SolidRung::Rigid,
            SolidRung::Reduced {
                fixed_modes: 1,
                residual_flexibility: false,
            },
            SolidRung::Reduced {
                fixed_modes: 4,
                residual_flexibility: true,
            },
            SolidRung::Reduced {
                fixed_modes: 12,
                residual_flexibility: false,
            },
            SolidRung::FullFe,
        ],
        band,
    )
    .unwrap();

    // Live build enforces a strict DOF cap (<= 2 DOFs): runs the exact same
    // Component at the capped rung with the discrepancy explicitly disclosed.
    let live_verdict = ladder
        .select_rung(FidelityBudget {
            max_relative_mobility_error: 1.0e-3,
            max_cost_dofs: Some(2),
        })
        .unwrap();
    let FidelityVerdict::LiveBudgetCapped {
        selected: live_rung,
        disclosed_discrepancy,
        ..
    } = live_verdict
    else {
        panic!("expected LiveBudgetCapped for strict 2-DOF live guitar top, got {live_verdict:?}");
    };
    let live_block = ladder.block(live_rung).unwrap();
    assert!(live_block.reduced_dim() <= 2);
    assert!(live_block.reduced_dim() < full_ref.reduced_dim());

    // Step BOTH the live capped rung AND FullFe inside the exact same fs_system::System
    // under a plucked bridge force pulse.
    let dt_s = 2.0e-4;
    let steps = 25;
    let run_guitar_pluck = |block: &fs_solid::craig_bampton::ReducedSolidBlock| -> Vec<f64> {
        let comp = solid_rung_component(
            block,
            vec![force_port("bridge")],
            SparsePhsSolveConfig::default(),
        )
        .unwrap();
        let x0 = vec![0.0; 2 * block.reduced_dim()];
        let mut builder = SystemBuilder::new();
        let top_id = builder
            .add_with_tangent_and_stage_residual("soundboard", comp, x0)
            .unwrap();
        let air_sink = builder
            .add_with_tangent("room_thermal", HeatCapacity::new(50.0).unwrap(), 293.15)
            .unwrap();
        let heat = builder.port(top_id, "heat").unwrap();
        builder
            .bond(builder.port(air_sink, "heat").unwrap(), heat)
            .unwrap();
        builder
            .boundary(
                builder.port(top_id, "bridge").unwrap(),
                Box::new(|t_s, _dt_s, v| {
                    // 2 ms half-sine string pluck impulse of 1.5 N at bridge.
                    v[0] = if t_s < 2.0e-3 {
                        1.5 * (core::f64::consts::PI * t_s / 2.0e-3).sin()
                    } else {
                        0.0
                    };
                }),
            )
            .unwrap();
        let mut sys = builder.seal().unwrap();
        sys.guess(heat, &[293.15]);

        with_cx(|cx| {
            let mut v_bridge = Vec::with_capacity(steps);
            for _ in 0..steps {
                sys.step(dt_s, cx).unwrap();
                let state = sys.state::<Vec<f64>>(top_id).unwrap();
                let (_q, v) = block.decode_phs_state(state).unwrap();
                v_bridge.push(v[0]);
            }
            let ledger = sys.ledger();
            assert!(ledger.total_dissipated_j() > 0.0);
            assert!(ledger.entropy_generated_j_per_k() >= -1.0e-15);
            assert!(
                ledger.energy_residual_j().abs() < 1.0e-9,
                "guitar top First Law residual {}",
                ledger.energy_residual_j()
            );
            v_bridge
        })
    };

    let v_live = run_guitar_pluck(live_block);
    let v_full = run_guitar_pluck(&full_ref);

    let peak_live = v_live.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let peak_full = v_full.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(peak_live > 1.0e-5, "live guitar top did not respond");
    assert!(peak_full > 1.0e-5, "full guitar top did not respond");

    let rms_diff = (v_live
        .iter()
        .zip(&v_full)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / (steps as f64))
        .sqrt();
    let rms_full = (v_full.iter().map(|v| v * v).sum::<f64>() / (steps as f64)).sqrt();
    let rel_bridge_disc = rms_diff / rms_full;
    assert!(rel_bridge_disc.is_finite());

    eprintln!(
        "guitar top: live_rung={:?} ({} DOFs vs {} full DOFs), disclosed max_mob_err={:.3e}, f1_rel_err={:.3e}, bridge velocity rel_disc={:.3e}",
        live_rung,
        live_block.reduced_dim(),
        full_ref.reduced_dim(),
        disclosed_discrepancy.max_relative_mobility_error,
        disclosed_discrepancy.fundamental_frequency_rel_error,
        rel_bridge_disc
    );
}
