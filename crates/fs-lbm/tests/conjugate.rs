//! Conjugate heat-transfer pipeline (bead frankensim-rc-root-q61wp.34).
//!
//! G1: an exact two-material conduction slab (harmonic face conductance is
//! the exact series resistance), and second-order convergence of the
//! fully developed parallel-plate Nusselt number toward 7.541.
//! G2: canonical laminar duct results — Nu_T = 7.541 (parallel plates,
//! isothermal walls), Nu_H = 8.235 (parallel plates, uniform flux through
//! conducting walls), Nu_T = 3.391 for a rectangular duct of aspect 0.5
//! (Shah & London 1978, Tables 41 and 43) — and an LBM-driven duct whose
//! downstream Nusselt number matches the analytic-profile solve.
//! G3: metamorphic wall-conductivity response.
//! Release-scale (ignored): simultaneously developing LBM duct at Pr = 0.72
//! against the fs-convection Shah-London Table 52 card, on two resolutions:
//! `cargo test -p fs-lbm --release --test conjugate -- --ignored --nocapture`.

use fs_exec::CancelGate;

#[path = "conjugate/nonlinear_contact.rs"]
mod nonlinear_contact;
#[path = "conjugate/nonlinear_compact.rs"]
mod nonlinear_compact;
#[path = "conjugate/compact_transient.rs"]
mod compact_transient;
#[path = "conjugate/compact_coupled.rs"]
mod compact_coupled;
#[path = "conjugate/absolute_temperature.rs"]
mod absolute_temperature;
use fs_lbm::Face3;
use fs_lbm::conjugate::turbulence::{eddy_viscosity_ratio, law_of_the_wall_ratios, wall_distance};
use fs_lbm::conjugate::{
    BuoyancyConfig, ChtError, CompactComponent, Conductor, ContactResistance, ConvectionScheme,
    ElectricSetup, ElectricSolution, Electrode, ElectrodeDrive, ElectrothermalReport, EnergyConfig,
    EnergySolution, FacePatch, FanCurve, FanInlet, FlowFace, FlowField, FlowResistance,
    FluidProperties, FvBoundary, FvBuoyancyConfig, InternalFan, LbmCollisionChoice, LbmFlowConfig,
    RadiationConfig, STEFAN_BOLTZMANN, SimpleConfig, SolidMaterial, ThermalFace, ThermalSetup,
    TimeScheme, TransientConfig, Turbulence, UnsteadyConfig, UnsteadyFlow, Voxel, VoxelDomain,
    escape_factors, fv_natural_convection, lbm_duct_flow, march_conjugate, march_energy,
    natural_convection, simple_flow, simple_unsteady, solve_electric, solve_electrothermal,
    solve_energy, solve_energy_radiating,
};

const OPEN_X: [FlowFace; 6] = [
    FlowFace::Fixed,
    FlowFace::Free,
    FlowFace::Wall,
    FlowFace::Wall,
    FlowFace::Wall,
    FlowFace::Wall,
];

// The analytic benchmark coordinates use a unit temperature difference.
// The physical CHT entry points take Kelvin, so retain an explicit positive
// datum and subtract it only when observing a normalized reference solution.
const BENCHMARK_BASE_K: f64 = 1.0;

fn unit_fluid() -> FluidProperties {
    FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1.0,
        kinematic_viscosity_m2_s: 1.0,
    }
}

#[test]
fn composite_slab_conduction_is_exact() {
    let gate = CancelGate::new();
    let dx = 0.01;
    let domain =
        VoxelDomain::from_fn(20, 1, 1, dx, |p| Voxel::Solid(u16::from(p[0] > 0.1))).unwrap();
    let solids = [
        SolidMaterial::new("k1", 1.0),
        SolidMaterial::new("k10", 10.0),
    ];
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Temperature(400.0);
    faces[1] = ThermalFace::Temperature(300.0);
    let solution = solve_energy(
        &domain,
        &unit_fluid(),
        &solids,
        &FlowField::quiescent(&domain),
        &ThermalSetup::new(faces),
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap();
    let q = 100.0 / (0.1 / 1.0 + 0.1 / 10.0); // W/m^2
    for x in 0..20 {
        let xc = (x as f64 + 0.5) * dx;
        let exact = if xc < 0.1 {
            400.0 - q * xc
        } else {
            400.0 - q * 0.1 - q * (xc - 0.1) / 10.0
        };
        let t = solution.temperature[domain.index(x, 0, 0)];
        assert!((t - exact).abs() < 1e-9, "x={x}: {t} vs {exact}");
    }
    let balance = solution.report.balance;
    assert!(balance.boundary_outflow_w.abs() < 1e-12, "{balance:?}");
    assert!(balance.relative_residual < 1e-12, "{balance:?}");
}

#[test]
fn centered_conduction_resolves_small_heating_in_high_conductivity_solids() {
    // A one-cell slab has the exact conductance G = k A / (dx/2).
    // This rise is representable at both datums, but below the previous
    // relative residual of the absolute-Kelvin right-hand side.
    let rise = 2_f64.powi(-34);
    for datum in [300.0, 1200.0] {
        for conductivity in [0.17, 401.0, 1e9] {
            let domain = VoxelDomain::from_fn(1, 1, 1, 1.0, |_| Voxel::Solid(0)).unwrap();
            let solids = [SolidMaterial::new("conducting slab", conductivity)];
            let mut faces = [ThermalFace::Adiabatic; 6];
            faces[0] = ThermalFace::Temperature(datum);
            let mut setup = ThermalSetup::new(faces);
            let power = 2.0 * conductivity * rise;
            setup.power_w = vec![power];
            let result = solve_energy(
                &domain, &unit_fluid(), &solids, &FlowField::quiescent(&domain),
                &setup, &EnergyConfig::default(), &CancelGate::new(),
            ).unwrap();
            assert_eq!(result.temperature[0], datum + rise);
            assert!(result.report.iterations > 0, "a nonzero heat load needs a solve");
            assert!((result.report.balance.boundary_outflow_w - power).abs()
                <= 4.0 * f64::EPSILON * power);
        }
    }
}

#[test]
fn centered_conduction_uniform_kelvin_has_exactly_zero_heat() {
    let datum = 312.345_678_901;
    let domain = VoxelDomain::from_fn(3, 2, 1, 0.13, |p| {
        Voxel::Solid(u16::from(p[0] > 0.2))
    }).unwrap();
    let solids = [SolidMaterial::new("low k", 0.17), SolidMaterial::new("high k", 401.0)];
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Temperature(datum);
    faces[1] = ThermalFace::Convective { h: 3.7, ambient: datum };
    let mut setup = ThermalSetup::new(faces);
    setup.cell_sinks.push(fs_lbm::conjugate::CellSink {
        cell: 0, conductance_w_k: 0.37, temperature_k: datum,
    });
    setup.fixed_temperature.push((domain.cell_count() - 1, datum));
    let result = solve_energy(
        &domain, &unit_fluid(), &solids, &FlowField::quiescent(&domain),
        &setup, &EnergyConfig::default(), &CancelGate::new(),
    ).unwrap();
    assert!(result.temperature.iter().all(|&t| t == datum));
    assert_eq!(result.report.iterations, 0);
    assert_eq!(result.report.balance.fixed_cell_injection_w, 0.0);
    assert_eq!(result.report.balance.boundary_outflow_w, 0.0);
    assert_eq!(result.report.balance.sink_outflow_w, 0.0);
    assert_eq!(result.report.balance.residual_w, 0.0);
}

#[test]
fn centered_conduction_keeps_tiny_contact_heat_and_fixed_cell_reaction() {
    let domain = VoxelDomain::from_fn(2, 1, 1, 1.0, |p| {
        Voxel::Solid(u16::from(p[0] > 1.0))
    }).unwrap();
    let solids = [SolidMaterial::new("insulator", 1e-4), SolidMaterial::new("metal", 400.0)];
    let contact = 0.37;
    let conductance = 1.0 / (0.5 / 1e-4 + contact + 0.5 / 400.0);
    let rise = 2_f64.powi(-30);
    let power = conductance * rise;
    let mut setup = ThermalSetup::new([ThermalFace::Adiabatic; 6]);
    setup.fixed_temperature.push((0, 300.0));
    setup.power_w = vec![0.0, power];
    setup.contacts.push(ContactResistance { materials: (0, 1), resistance_m2_k_w: contact });
    let result = solve_energy(
        &domain, &unit_fluid(), &solids, &FlowField::quiescent(&domain),
        &setup, &EnergyConfig::default(), &CancelGate::new(),
    ).unwrap();
    assert_eq!(result.temperature, vec![300.0, 300.0 + rise]);
    assert!((result.report.balance.fixed_cell_injection_w + power).abs()
        <= 4.0 * f64::EPSILON * power);
    assert_eq!(result.report.balance.boundary_outflow_w, 0.0);
}

#[test]
fn centered_conduction_keeps_small_neumann_storage_increments() {
    let domain = VoxelDomain::from_fn(1, 1, 1, 1.0, |_| Voxel::Solid(0)).unwrap();
    let capacity = 3.7;
    let rise = 2_f64.powi(-34);
    let solids = [SolidMaterial::new("closed body", 401.0).with_heat_capacity(capacity)];
    let mut setup = ThermalSetup::new([ThermalFace::Adiabatic; 6]);
    setup.power_w = vec![capacity * rise];
    let result = march_energy(
        &domain, &unit_fluid(), &solids, &FlowField::quiescent(&domain),
        &setup, &[300.0], |_| 1.0,
        &TransientConfig { time_step_s: 1.0, steps: 1, energy: EnergyConfig::default() },
        None, &CancelGate::new(),
    ).unwrap();
    assert_eq!(result.temperature[0], 300.0 + rise);
    let record = result.records[0];
    assert!((record.stored_energy_change_j - capacity * rise).abs()
        <= 4.0 * f64::EPSILON * capacity * rise);
    assert_eq!(record.boundary_outflow_j, 0.0);
}

#[test]
fn centered_conduction_preserves_actual_nonzero_advective_divergence() {
    // A prescribed non-solenoidal flow still transports the original Cp*T.
    // For this one-cell upwind equation, (2*k + F_out) T =
    // (2*k + F_in) T_bath + P. Erasing datum*div(F) would give a different T.
    let domain = VoxelDomain::from_fn(1, 1, 1, 1.0, |_| Voxel::Fluid).unwrap();
    let flow = FlowField::from_face_velocity(&domain, OPEN_X, |axis, p| {
        if axis == 0 { 1.0 + p[0] } else { 0.0 }
    }).unwrap();
    assert_eq!(flow.net_outflow(&domain, 0), 1.0);
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Inflow { temperature: 300.0 };
    faces[1] = ThermalFace::Outflow { backflow_temperature: 300.0 };
    let mut setup = ThermalSetup::new(faces);
    setup.power_w = vec![5.0];
    let config = EnergyConfig { scheme: ConvectionScheme::Upwind, ..EnergyConfig::default() };
    let result = solve_energy(
        &domain, &unit_fluid(), &[], &flow, &setup, &config, &CancelGate::new(),
    ).unwrap();
    assert_eq!(result.temperature[0], (3.0 * 300.0 + 5.0) / 4.0);
    assert!((result.report.balance.boundary_outflow_w - 5.0).abs() < 1e-12);
    assert!((result.report.balance.advective_outflow_w - 152.5).abs() < 1e-12);
}

#[test]
fn centered_conduction_resolves_tiny_load_with_backflow_reservoirs_only() {
    let domain = VoxelDomain::from_fn(1, 1, 1, 1.0, |_| Voxel::Fluid).unwrap();
    let flow = FlowField::from_face_velocity(&domain, OPEN_X, |axis, _| {
        if axis == 0 { 1.0 } else { 0.0 }
    }).unwrap();
    let datum = 300.0;
    let rise = 2_f64.powi(-34);
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Outflow { backflow_temperature: datum };
    faces[1] = ThermalFace::Outflow { backflow_temperature: datum };
    let mut setup = ThermalSetup::new(faces);
    setup.power_w = vec![rise]; // rho Cp Q = 1 W/K; no diffusive boundary.
    let config = EnergyConfig { scheme: ConvectionScheme::Upwind, ..EnergyConfig::default() };
    let result = solve_energy(
        &domain, &unit_fluid(), &[], &flow, &setup, &config, &CancelGate::new(),
    ).unwrap();
    assert_eq!(result.temperature[0], datum + rise);
    assert!(result.report.iterations > 0);
    assert_eq!(result.report.balance.boundary_outflow_w, rise);
}

#[test]
fn two_resistor_component_matches_its_network() {
    // A 4 x 4 x 2-cell compact component between two k = 5 slabs (2 cells
    // each) held at 300 K below and 310 K above: the junction sees two paths,
    // R_b = R_jb + 2 dx / (k A) and R_t = R_jc + 2 dx / (k A), exactly.
    let gate = CancelGate::new();
    let dx = 1e-3;
    let domain = VoxelDomain::from_fn(4, 4, 6, dx, |p| {
        Voxel::Solid(u16::from(p[2] > 2.0 * dx && p[2] < 4.0 * dx))
    })
    .unwrap();
    let solids = [
        SolidMaterial::new("slab", 5.0),
        SolidMaterial::new("package", 1.0),
    ];
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[4] = ThermalFace::Temperature(300.0);
    faces[5] = ThermalFace::Temperature(310.0);
    let mut setup = ThermalSetup::new(faces);
    let (power, r_jc, r_jb) = (1.0, 50.0, 20.0);
    setup.compact_components.push(CompactComponent {
        lo: [0, 0, 2],
        hi: [4, 4, 4],
        board_face: Face3::ZMin,
        power_w: power,
        junction_to_case_k_w: r_jc,
        junction_to_board_k_w: r_jb,
        heat_capacity_j_k: None,
    });
    let solve = |setup: &ThermalSetup| {
        solve_energy(
            &domain,
            &unit_fluid(),
            &solids,
            &FlowField::quiescent(&domain),
            setup,
            &EnergyConfig::default(),
            &gate,
        )
    };
    let solution = solve(&setup).unwrap();
    let area = 16.0 * dx * dx;
    let slabs = 2.0 * dx / (5.0 * area);
    let (r_b, r_t) = (r_jb + slabs, r_jc + slabs);
    let exact = (power + 300.0 / r_b + 310.0 / r_t) / (1.0 / r_b + 1.0 / r_t);
    let junction = &solution.junctions[0];
    assert!(
        (junction.temperature_k - exact).abs() < 1e-9,
        "{} vs {exact}",
        junction.temperature_k
    );
    assert!((junction.board_w - (exact - 300.0) / r_b).abs() < 1e-9);
    assert!((junction.case_w - (exact - 310.0) / r_t).abs() < 1e-9);
    assert!((junction.case_w + junction.board_w - power).abs() < 1e-12);
    // The collapsed cells report the junction; the balance closes.
    assert!((solution.temperature[domain.index(2, 2, 3)] - exact).abs() < 1e-9);
    assert!((solution.report.balance.source_w - power).abs() < 1e-15);
    // Solver-limited: the Dirichlet terms dwarf the 1 W source.
    assert!(
        solution.report.balance.relative_residual < 1e-10,
        "{:?}",
        solution.report.balance
    );
    assert_eq!(solution.report.unknowns, domain.cell_count() + 1);
    // Refusals: the board face on the domain boundary, power inside the box,
    // a transient march.
    let mut on_boundary = setup.clone();
    on_boundary.compact_components[0].lo = [0, 0, 0];
    on_boundary.compact_components[0].hi = [4, 4, 2];
    let mut powered = setup.clone();
    powered.add_uniform_power(&domain, 0.5, |p| p[2] > 2.0 * dx && p[2] < 4.0 * dx);
    for bad in [on_boundary, powered] {
        assert!(matches!(
            solve(&bad),
            Err(ChtError::InvalidInput {
                field: "thermal.compact_components",
                ..
            })
        ));
    }
    assert!(matches!(
        march_energy(
            &domain,
            &unit_fluid(),
            &solids,
            &FlowField::quiescent(&domain),
            &setup,
            &vec![300.0; domain.cell_count()],
            |_| 1.0,
            &TransientConfig {
                time_step_s: 1.0,
                steps: 1,
                energy: EnergyConfig::default(),
            },
            None,
            &gate,
        ),
        Err(ChtError::InvalidInput {
            field: "thermal.compact_components",
            ..
        })
    ));
}

/// Cell widths of a smooth wall-clustering map of `[0, h]` into `n` cells:
/// `y = h (xi - a sin(2 pi xi) / (2 pi))` with `a = 0.5` (walls three
/// times finer than the centre).
fn clustered(n: usize, h: f64) -> Vec<f64> {
    let map = |xi: f64| h * (xi - 0.5 * (std::f64::consts::TAU * xi).sin() / std::f64::consts::TAU);
    (0..n)
        .map(|i| map((i + 1) as f64 / n as f64) - map(i as f64 / n as f64))
        .collect()
}

#[test]
fn temperature_dependent_conductivity_follows_the_kirchhoff_transform() {
    // k(T) = 1 + (T - 300) / 100 between 400 K and 300 K faces: the
    // Kirchhoff potential theta = int k dT = (T - 300) + (T - 300)^2 / 200
    // is linear in x. Integrated face/half-cell conductivities reproduce it
    // even on a single cell. Without the table the profile would be linear.
    let gate = CancelGate::new();
    let solve = |n: usize| {
        let dx = 0.1 / n as f64;
        let domain = VoxelDomain::from_fn(n, 1, 1, dx, |_| Voxel::Solid(0)).unwrap();
        let solids =
            [SolidMaterial::new("ramp", 1.0)
                .with_conductivity_table(&[(300.0, 1.0), (400.0, 2.0)])];
        let mut faces = [ThermalFace::Adiabatic; 6];
        faces[0] = ThermalFace::Temperature(400.0);
        faces[1] = ThermalFace::Temperature(300.0);
        let solution = solve_energy(
            &domain,
            &unit_fluid(),
            &solids,
            &FlowField::quiescent(&domain),
            &ThermalSetup::new(faces),
            &EnergyConfig::default(),
            &gate,
        )
        .unwrap();
        let theta_left = 100.0 + 100.0 * 100.0 / 200.0;
        (0..n)
            .map(|x| {
                let xc = (x as f64 + 0.5) * dx;
                let theta = theta_left * (1.0 - xc / 0.1);
                // (T - 300)^2 / 200 + (T - 300) - theta = 0.
                let exact = 300.0 + 100.0 * ((1.0 + theta / 50.0).sqrt() - 1.0);
                (solution.temperature[x] - exact).abs()
            })
            .fold(0.0f64, f64::max)
    };
    for n in [1, 2, 10, 20] {
        let error = solve(n);
        assert!(error < 1e-7, "n={n}, max temperature error {error}");
    }
}

#[test]
fn nonlinear_conduction_integrates_crossed_knots_on_graded_orthotropic_axes() {
    // Independent antiderivative of k=1, then 1->4, then 4->2, then 2.
    // Both constant extensions of the declared table and all internal knots
    // are crossed, with reversed heat flow and each principal direction.
    let potential = |t: f64| {
        if t <= 300.0 {
            t - 300.0
        } else if t <= 350.0 {
            let u = t - 300.0;
            u + 0.03 * u * u
        } else if t <= 400.0 {
            let u = t - 350.0;
            125.0 + 4.0 * u - 0.02 * u * u
        } else {
            275.0 + 2.0 * (t - 400.0)
        }
    };
    let gate = CancelGate::new();
    for axis in 0..3 {
        for (left, right) in [(430.0, 280.0), (280.0, 430.0)] {
            let mut widths = [vec![0.2], vec![0.3], vec![0.4]];
            widths[axis] = vec![0.005, 0.05, 0.015, 0.03];
            let domain = VoxelDomain::graded_from_fn(widths, |_| Voxel::Solid(0)).unwrap();
            let material = SolidMaterial::new("crossed-table", 2.0)
                .with_orthotropic([0.4, 2.0, 6.0])
                .with_conductivity_table(&[(300.0, 1.0), (350.0, 4.0), (400.0, 2.0)]);
            let mut faces = [ThermalFace::Adiabatic; 6];
            // A prescribed flux also checks the magnitude of each principal
            // coefficient, which two temperature anchors alone cannot test.
            let flux = [0.4, 2.0, 6.0][axis] / 2.0 * (potential(left) - potential(right)) / 0.1;
            faces[2 * axis] = ThermalFace::HeatFlux(flux);
            faces[2 * axis + 1] = ThermalFace::Temperature(right);
            let solution = solve_energy(
                &domain,
                &unit_fluid(),
                &[material],
                &FlowField::quiescent(&domain),
                &ThermalSetup::new(faces),
                &EnergyConfig::default(),
                &gate,
            )
            .unwrap();
            for c in 0..domain.cell_count() {
                let [x, y, z] = domain.coords(c);
                let fraction = domain.center(x, y, z)[axis] / 0.1;
                let target = potential(left) + fraction * (potential(right) - potential(left));
                let (mut lo, mut hi) = (280.0, 430.0);
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    if potential(mid) < target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                assert!(
                    (solution.temperature[c] - 0.5 * (lo + hi)).abs() < 1e-7,
                    "axis={axis}, left={left}, cell={c}, actual={}",
                    solution.temperature[c]
                );
            }
            assert!(solution.report.balance.relative_residual < 1e-9);
        }
    }
}

#[test]
fn nonlinear_conduction_keeps_finite_contact_jump_and_equal_temperature_limit() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::from_fn(2, 1, 1, 1.0, |_| Voxel::Solid(0)).unwrap();
    let material = SolidMaterial::new("constant-table", 2.0)
        .with_conductivity_table(&[(300.0, 2.0), (400.0, 2.0)]);
    for left in [300.0, 400.0] {
        let mut faces = [ThermalFace::Adiabatic; 6];
        faces[0] = ThermalFace::Temperature(left);
        faces[1] = ThermalFace::Temperature(300.0);
        let mut setup = ThermalSetup::new(faces);
        setup
            .face_contacts
            .push(fs_lbm::conjugate::FaceContactResistance {
                cells: [1, 0],
                resistance_m2_k_w: 2.0,
            });
        let solution = solve_energy(
            &domain,
            &unit_fluid(),
            std::slice::from_ref(&material),
            &FlowField::quiescent(&domain),
            &setup,
            &EnergyConfig::default(),
            &gate,
        )
        .unwrap();
        let flux = (left - 300.0) / (2.0 / 2.0 + 2.0);
        assert!((solution.temperature[0] - (left - flux * 0.5 / 2.0)).abs() < 1e-9);
        assert!((solution.temperature[1] - (300.0 + flux * 0.5 / 2.0)).abs() < 1e-9);
        assert!(solution.report.balance.residual_w.abs() < 1e-9);
    }
}

#[test]
fn nonlinear_conduction_transient_uses_same_secants_and_conserves_storage() {
    // Two insulated unit-capacity cells. Their mean remains 350 K, so the
    // integrated linear k(T) is exactly 1.5 W/(m K) throughout relaxation.
    // Backward Euler therefore divides the contrast by 1 + 2*dt*1.5/C.
    let domain = VoxelDomain::from_fn(2, 1, 1, 1.0, |_| Voxel::Solid(0)).unwrap();
    let material = SolidMaterial::new("ramp", 1.0)
        .with_conductivity_table(&[(300.0, 1.0), (400.0, 2.0)])
        .with_heat_capacity(1.0);
    let march = march_energy(
        &domain,
        &unit_fluid(),
        &[material],
        &FlowField::quiescent(&domain),
        &ThermalSetup::new([ThermalFace::Adiabatic; 6]),
        &[400.0, 300.0],
        |_| 1.0,
        &TransientConfig {
            time_step_s: 0.1,
            steps: 1,
            energy: EnergyConfig::default(),
        },
        None,
        &CancelGate::new(),
    )
    .unwrap();
    let contrast = 100.0 / 1.3;
    assert!((march.temperature[0] - (350.0 + 0.5 * contrast)).abs() < 1e-8);
    assert!((march.temperature[1] - (350.0 - 0.5 * contrast)).abs() < 1e-8);
    assert!(march.records[0].stored_energy_change_j.abs() < 1e-9);
    assert!(march.records[0].closure_j.abs() < 1e-9);
}

#[test]
fn nonlinear_robin_conduction_matches_the_analytic_surface_drop_in_both_directions() {
    let domain = VoxelDomain::from_fn(1, 1, 1, 1.0, |_| Voxel::Solid(0)).unwrap();
    let material =
        SolidMaterial::new("ramp", 1.0).with_conductivity_table(&[(300.0, 1.0), (400.0, 2.0)]);
    for (ambient, power) in [(300.0, 50.0), (400.0, -50.0)] {
        let mut faces = [ThermalFace::Adiabatic; 6];
        faces[1] = ThermalFace::Convective { h: 2.0, ambient };
        let mut setup = ThermalSetup::new(faces);
        setup.power_w = vec![power];
        let solution = solve_energy(
            &domain,
            &unit_fluid(),
            std::slice::from_ref(&material),
            &FlowField::quiescent(&domain),
            &setup,
            &EnergyConfig::default(),
            &CancelGate::new(),
        )
        .unwrap();
        let surface = ambient + power / 2.0;
        let u = surface - 300.0;
        let potential = u + 0.005 * u * u + 0.5 * power;
        let exact = 300.0 + 100.0 * ((1.0 + 0.02 * potential).sqrt() - 1.0);
        assert!(
            (solution.temperature[0] - exact).abs() < 1e-7,
            "ambient={ambient}, power={power}, actual={}, expected={exact}",
            solution.temperature[0]
        );
        assert!((solution.report.balance.boundary_outflow_w - power).abs() < 1e-8);
    }

    // Both faces convect; the independently chosen film temperatures are
    // 400 K and 300 K, with 150 W crossing the unit slab and zero net supply.
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Convective {
        h: 3.0,
        ambient: 450.0,
    };
    faces[1] = ThermalFace::Convective {
        h: 5.0,
        ambient: 270.0,
    };
    let solution = solve_energy(
        &domain,
        &unit_fluid(),
        &[material],
        &FlowField::quiescent(&domain),
        &ThermalSetup::new(faces),
        &EnergyConfig::default(),
        &CancelGate::new(),
    )
    .unwrap();
    let exact = 300.0 + 100.0 * (2.5f64.sqrt() - 1.0);
    assert!((solution.temperature[0] - exact).abs() < 1e-7);
    assert!(solution.report.balance.residual_w.abs() < 1e-8);
}

#[test]
fn nonlinear_robin_conduction_crosses_table_knots_on_a_graded_slab() {
    let potential = |t: f64| {
        if t <= 300.0 {
            t - 300.0
        } else if t <= 350.0 {
            let u = t - 300.0;
            u + 0.03 * u * u
        } else if t <= 400.0 {
            let u = t - 350.0;
            125.0 + 4.0 * u - 0.02 * u * u
        } else {
            275.0 + 2.0 * (t - 400.0)
        }
    };
    let domain = VoxelDomain::graded_from_fn([vec![0.5, 0.5, 3.0], vec![1.0], vec![1.0]], |_| {
        Voxel::Solid(0)
    })
    .unwrap();
    let material = SolidMaterial::new("crossed-table", 1.0).with_conductivity_table(&[
        (300.0, 1.0),
        (350.0, 4.0),
        (400.0, 2.0),
    ]);
    for (surface, flux) in [(310.0, 100.0), (390.0, -100.0)] {
        let mut faces = [ThermalFace::Adiabatic; 6];
        faces[0] = ThermalFace::HeatFlux(flux);
        faces[1] = ThermalFace::Convective {
            h: 10.0,
            ambient: surface - flux / 10.0,
        };
        let solution = solve_energy(
            &domain,
            &unit_fluid(),
            std::slice::from_ref(&material),
            &FlowField::quiescent(&domain),
            &ThermalSetup::new(faces),
            &EnergyConfig::default(),
            &CancelGate::new(),
        )
        .unwrap();
        for c in 0..3 {
            let target = potential(surface) + flux * (4.0 - domain.center(c, 0, 0)[0]);
            let (mut lo, mut hi) = (100.0, 600.0);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if potential(mid) < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            assert!(
                (solution.temperature[c] - 0.5 * (lo + hi)).abs() < 1e-7,
                "flux={flux}, cell={c}, actual={}",
                solution.temperature[c]
            );
        }
        assert!(solution.report.balance.residual_w.abs() < 1e-7);
    }
}

#[test]
fn nonlinear_robin_conduction_transient_closes_surface_heat_and_storage() {
    let domain = VoxelDomain::from_fn(1, 1, 1, 1.0, |_| Voxel::Solid(0)).unwrap();
    let material = SolidMaterial::new("ramp", 1.0)
        .with_conductivity_table(&[(300.0, 1.0), (400.0, 2.0)])
        .with_heat_capacity(1.0);
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[1] = ThermalFace::Convective {
        h: 2.0,
        ambient: 300.0,
    };
    let march = march_energy(
        &domain,
        &unit_fluid(),
        &[material],
        &FlowField::quiescent(&domain),
        &ThermalSetup::new(faces),
        &[400.0],
        |_| 1.0,
        &TransientConfig {
            time_step_s: 0.1,
            steps: 1,
            energy: EnergyConfig::default(),
        },
        None,
        &CancelGate::new(),
    )
    .unwrap();
    // q=10*(400-T), Ts=300+q/2, and Phi(T)-Phi(Ts)=q/2 give
    // 0.12*(T-300)^2-36*(T-300)+2250=0 on the physical branch.
    let exact = 300.0 + (36.0 - 216.0f64.sqrt()) / 0.24;
    let heat_j = 400.0 - exact;
    assert!((march.temperature[0] - exact).abs() < 1e-7);
    assert!((march.records[0].stored_energy_change_j + heat_j).abs() < 1e-7);
    assert!((march.records[0].boundary_outflow_j - heat_j).abs() < 1e-7);
    assert!(march.records[0].closure_j.abs() < 1e-8);
}

#[test]
fn nonlinear_robin_conduction_refuses_unrepresentable_fixed_cell_reaction() {
    // A fixed row bypasses ordinary matrix face assembly. It must still refuse
    // a film whose half-cell resistance is unrepresentable during heat accounting.
    let domain = VoxelDomain::from_fn(1, 1, 1, 1.0, |_| Voxel::Solid(0)).unwrap();
    let tiny = f64::from_bits(1);
    let material = SolidMaterial::new("unrepresentable-resistance", tiny)
        .with_conductivity_table(&[(300.0, tiny), (400.0, tiny)]);
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[1] = ThermalFace::Convective {
        h: 1.0,
        ambient: 400.0,
    };
    let mut setup = ThermalSetup::new(faces);
    setup.fixed_temperature.push((0, 300.0));
    assert!(matches!(
        solve_energy(
            &domain,
            &unit_fluid(),
            &[material],
            &FlowField::quiescent(&domain),
            &setup,
            &EnergyConfig::default(),
            &CancelGate::new()
        ),
        Err(ChtError::InvalidInput {
            field: "thermal.face_coefficients",
            ..
        })
    ));
}

#[test]
fn projection_refuses_unbalanced_fixed_inflow_without_an_outlet() {
    let gate = CancelGate::new();
    let domains = [
        VoxelDomain::new(4, 1, 1, 0.1).unwrap(),
        VoxelDomain::graded([vec![0.05, 0.2, 0.1, 0.15], vec![0.2], vec![0.3]])
            .unwrap(),
    ];
    for domain in domains {
        for speed in [-0.4, 0.4] {
            let mut faces = [FlowFace::Wall; 6];
            faces[0] = FlowFace::Fixed;
            // Gauge pinning cannot repair an incompatible mass balance.
            assert!(matches!(
                FlowField::from_cell_velocities(
                    &domain,
                    &vec![[speed, 0.0, 0.0]; domain.cell_count()],
                    faces,
                    1e-12,
                    &gate,
                ),
                Err(ChtError::InvalidInput {
                    field: "flow.fixed_boundary_flux",
                    ..
                })
            ));
        }
    }
}

#[test]
fn projection_checks_disconnected_components_even_when_global_flux_balances() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::from_fn(5, 2, 1, 1.0, |p| {
        if p[0] > 2.0 && p[0] < 3.0 {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    })
    .unwrap();
    let mut faces = [FlowFace::Wall; 6];
    faces[0] = FlowFace::Fixed;
    faces[1] = FlowFace::Fixed;
    // Globally balanced, but the solid separates inflow from outflow.
    assert!(matches!(
        FlowField::from_cell_velocities(
            &domain,
            &vec![[1.0, 0.0, 0.0]; domain.cell_count()],
            faces,
            1e-12,
            &gate,
        ),
        Err(ChtError::InvalidInput {
            field: "flow.fixed_boundary_flux",
            ..
        })
    ));
}

#[test]
fn projection_of_balanced_fixed_faces_preserves_isothermal_convection() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::graded([vec![0.05, 0.2, 0.1, 0.15], vec![0.2], vec![0.3]])
        .unwrap();
    let mut faces = [FlowFace::Wall; 6];
    faces[0] = FlowFace::Fixed;
    faces[1] = FlowFace::Fixed;
    let mut thermal = [ThermalFace::Adiabatic; 6];
    thermal[0] = ThermalFace::Outflow { backflow_temperature: 300.0 };
    thermal[1] = ThermalFace::Outflow { backflow_temperature: 300.0 };
    for direction in [-1.0, 1.0] {
        let velocities: Vec<_> = [0.4, -0.7, 1.3, 0.4]
            .into_iter()
            .map(|u| [direction * u, 0.0, 0.0])
            .collect();
        let (flow, report) = FlowField::from_cell_velocities(
            &domain, &velocities, faces, 1e-12, &gate,
        ).unwrap();
        assert_eq!(report.pinned_components, 1);
        for x in 0..=4 {
            assert!((flow.flux_x(x, 0, 0) - direction * 0.024).abs() < 1e-13);
        }
        for scheme in [ConvectionScheme::Upwind, ConvectionScheme::PowerLaw] {
            let solution = solve_energy(
                &domain, &unit_fluid(), &[], &flow, &ThermalSetup::new(thermal),
                &EnergyConfig { scheme, ..EnergyConfig::default() }, &gate,
            ).unwrap();
            assert!(solution.temperature.iter().all(|t| (t - 300.0).abs() < 1e-8));
            assert!(solution.report.balance.residual_w.abs() < 1e-10);
        }
    }
}

// A graded domain stores its uniform spacing as NaN. Equality is still an
// equivalence: a solve that leaves a graded domain untouched compares equal to the
// domain it started from (thermal_face_contacts g1_g3), while spacing, faces and
// occupancy each still tell domains apart.
#[test]
fn graded_domain_equals_its_clone_and_spacing_faces_and_voxels_still_differ() {
    let widths = [vec![0.5, 1.0, 2.0, 0.5], vec![2.0], vec![3.0]];
    let graded = VoxelDomain::graded(widths.clone()).unwrap();
    assert!(graded.dx().is_nan());
    assert_eq!(graded, graded.clone());
    let other_faces = [vec![0.5, 1.0, 2.0, 0.25], vec![2.0], vec![3.0]];
    assert_ne!(graded, VoxelDomain::graded(other_faces).unwrap());
    assert_ne!(
        graded,
        VoxelDomain::graded_from_fn(widths, |_| Voxel::Solid(0)).unwrap()
    );
    assert_ne!(graded, VoxelDomain::new(4, 1, 1, 0.5).unwrap());
    let uniform = VoxelDomain::new(4, 1, 1, 1.0).unwrap();
    assert_eq!(uniform, VoxelDomain::new(4, 1, 1, 1.0).unwrap());
    assert_ne!(uniform, VoxelDomain::new(4, 1, 1, 2.0).unwrap());
}

#[test]
fn graded_cell_projection_preserves_linear_face_interpolation_and_fixed_inflow() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::graded([vec![1.0, 4.0, 2.0, 3.0], vec![0.2], vec![0.5]]).unwrap();
    let velocity: Vec<_> = (0..domain.cell_count())
        .map(|c| {
            let [x, y, z] = domain.coords(c);
            [domain.center(x, y, z)[0], 0.0, 0.0]
        })
        .collect();
    let (field, report) =
        FlowField::from_cell_velocities(&domain, &velocity, OPEN_X, 1e-12, &gate).unwrap();
    // For u=x the interior faces are exactly x=1,5,7. The copied boundary
    // samples are 0.5 and 8.5, so the largest initial volume imbalance is
    // 4*area. An arithmetic cell average gives 2.75*area instead.
    let area = 0.2 * 0.5;
    assert!((report.max_divergence_before_m3_s - 4.0 * area).abs() < 1e-14);
    for x in 0..=4 {
        assert!((field.flux_x(x, 0, 0) - 0.5 * area).abs() < 1e-12);
    }
    assert!(report.max_divergence_after_m3_s < 1e-12);
}

#[test]
fn graded_cell_projection_removes_a_zero_pressure_drop_gradient_on_every_axis() {
    let gate = CancelGate::new();
    for axis in 0..3 {
        let mut widths = [vec![0.25, 0.75], vec![2.0], vec![0.5]];
        widths[axis] = vec![1.0, 4.0, 2.0];
        let domain = VoxelDomain::graded(widths).unwrap();
        let velocity: Vec<_> = (0..domain.cell_count())
            .map(|c| {
                let mut value = [0.0; 3];
                value[axis] = [3.0, -5.0, 0.0][domain.coords(c)[axis]];
                value
            })
            .collect();
        let mut faces = [FlowFace::Wall; 6];
        faces[2 * axis] = FlowFace::Free;
        faces[2 * axis + 1] = FlowFace::Free;
        let (field, report) =
            FlowField::from_cell_velocities(&domain, &velocity, faces, 1e-12, &gate).unwrap();
        // Interior interpolated speeds are 7/5 and -5/3, with distances
        // 5/2 and 3. Including the two boundary half cells gives potential
        // drop 3*(1/2)+(7/5)*(5/2)-(5/3)*3+0*1=0. Therefore this is purely
        // a discrete gradient with equal boundary potentials: no flow remains.
        // Using uniform conductances or arithmetic interpolation fails this.
        assert!(report.max_divergence_before_m3_s > 0.0);
        assert!(field.max_flux() < 1e-11, "axis {axis}: {report:?}");
        assert!(report.max_divergence_after_m3_s < 1e-11);
    }
}

#[test]
fn graded_cell_projection_conserves_each_disconnected_closed_pocket() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::graded_from_fn(
        [vec![1.0, 4.0, 2.0, 3.0, 1.0], vec![0.2, 0.3], vec![0.25]],
        |p| {
            if p[0] > 5.0 && p[0] < 7.0 {
                Voxel::Solid(0)
            } else {
                Voxel::Fluid
            }
        },
    )
    .unwrap();
    let velocity: Vec<_> = (0..domain.cell_count())
        .map(|c| {
            if !domain.is_fluid(c) {
                return [f64::NAN; 3]; // Solid velocity samples are intentionally ignored.
            }
            let [x, y, z] = domain.coords(c);
            let p = domain.center(x, y, z);
            [0.3 * p[0] + 0.2 * p[1], -0.4 * p[0] + 0.1 * p[1], 0.0]
        })
        .collect();
    let (field, report) = FlowField::from_cell_velocities(
        &domain,
        &velocity,
        [FlowFace::Wall; 6],
        1e-12,
        &gate,
    )
    .unwrap();
    assert_eq!(report.pinned_components, 2);
    assert!(report.max_divergence_after_m3_s < 1e-12);
    assert!(
        field.max_flux() > 1e-6,
        "projection removed the solenoidal circulation"
    );
    for c in 0..domain.cell_count() {
        for f in 0..6 {
            if !domain.is_fluid(c) || domain.neighbor(c, f).is_none() {
                assert_eq!(field.outward(&domain, c, f), 0.0);
            }
        }
    }
}

#[test]
fn graded_cell_projection_drives_conservative_heat_advection() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::graded([vec![0.05, 0.2, 0.1, 0.15], vec![0.2], vec![0.3]]).unwrap();
    let (flow, report) = FlowField::from_cell_velocities(
        &domain,
        &vec![[0.4, 0.0, 0.0]; domain.cell_count()],
        OPEN_X,
        1e-12,
        &gate,
    )
    .unwrap();
    assert!(report.max_divergence_after_m3_s < 1e-14);
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Inflow { temperature: 300.0 };
    faces[1] = ThermalFace::Outflow {
        backflow_temperature: 300.0,
    };
    let mut setup = ThermalSetup::new(faces);
    setup.power_w = (0..domain.cell_count())
        .map(|c| 8.0 * domain.volume(c))
        .collect();
    let fluid = FluidProperties {
        conductivity_w_m_k: 1e-8,
        ..unit_fluid()
    };
    let config = EnergyConfig {
        scheme: ConvectionScheme::Upwind,
        ..EnergyConfig::default()
    };
    let result = solve_energy(&domain, &fluid, &[], &flow, &setup, &config, &gate).unwrap();
    // 0.24 W enters a 0.024 kg/s stream with Cp=1, giving 10 K warming.
    // The very small axial conduction perturbs this plug-flow limit by <1e-6 K.
    let outlet = result.bulk_temperature_x(&domain, &flow, 3).unwrap();
    assert!((outlet - 310.0).abs() < 1e-6, "outlet={outlet}");
    assert!((result.report.balance.source_w - 0.24).abs() < 1e-14);
    assert!(result.report.balance.relative_residual < 1e-10);
}

#[test]
fn graded_signed_buoyancy_reverses_convection_with_density_response() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::graded([
        vec![0.1, 0.2, 0.4, 0.2, 0.1],
        vec![0.2, 0.3, 0.3, 0.2],
        vec![0.25],
    ])
    .unwrap();
    let fluid = FluidProperties {
        conductivity_w_m_k: 0.01,
        kinematic_viscosity_m2_s: 0.01,
        ..unit_fluid()
    };
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Temperature(301.0);
    faces[1] = ThermalFace::Temperature(299.0);
    let setup = ThermalSetup::new(faces);
    let solve = |beta: f64, gravity: f64| {
        let mut flow = SimpleConfig::new([
            FvBoundary::wall(),
            FvBoundary::wall(),
            FvBoundary::wall(),
            FvBoundary::wall(),
            FvBoundary::Symmetry,
            FvBoundary::Symmetry,
        ]);
        flow.tolerance = 1e-9;
        let mut config = FvBuoyancyConfig::new([0.0, gravity, 0.0], beta, 300.0, flow);
        config.temperature_tolerance = 1e-9;
        fv_natural_convection(&domain, &fluid, &[], &setup, &config, &gate).unwrap()
    };
    let ordinary = solve(0.001, -9.81);
    let negative = solve(-0.001, -9.81);
    let reversed_gravity = solve(0.001, 9.81);
    let hot = domain.index(0, 1, 0);
    assert!(ordinary.flow.velocity_m_s[hot][1] > 0.0);
    assert!(negative.flow.velocity_m_s[hot][1] < 0.0);
    // Reversing beta is exactly the same physical source as reversing g.
    for (a, b) in negative
        .flow
        .velocity_m_s
        .iter()
        .zip(&reversed_gravity.flow.velocity_m_s)
    {
        for axis in 0..3 {
            assert!((a[axis] - b[axis]).abs() < 1e-10);
        }
    }
    for (a, b) in negative
        .energy
        .temperature
        .iter()
        .zip(&reversed_gravity.energy.temperature)
    {
        assert!((a - b).abs() < 1e-9);
    }
    for run in [&ordinary, &negative, &reversed_gravity] {
        assert!(run.energy.report.balance.relative_residual < 1e-9);
        assert!(run.flow.field.max_divergence(&domain) < 1e-10);
    }
}

#[test]
fn graded_composite_slab_is_exact() {
    // Piecewise-constant k on arbitrary widths: the series profile is exact.
    let gate = CancelGate::new();
    let widths = vec![0.01, 0.03, 0.005, 0.02, 0.012, 0.03, 0.008, 0.015];
    let interface = widths[..4].iter().sum::<f64>();
    let length: f64 = widths.iter().sum();
    let domain = VoxelDomain::graded_from_fn([widths.clone(), vec![0.02], vec![0.02]], |p| {
        Voxel::Solid(u16::from(p[0] > interface))
    })
    .unwrap();
    assert!(!domain.is_uniform());
    let solids = [
        SolidMaterial::new("k1", 1.0),
        SolidMaterial::new("k10", 10.0),
    ];
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Temperature(400.0);
    faces[1] = ThermalFace::Temperature(300.0);
    let solution = solve_energy(
        &domain,
        &unit_fluid(),
        &solids,
        &FlowField::quiescent(&domain),
        &ThermalSetup::new(faces),
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap();
    let q = 100.0 / (interface / 1.0 + (length - interface) / 10.0);
    for x in 0..widths.len() {
        let xc = domain.center(x, 0, 0)[0];
        let exact = if xc < interface {
            400.0 - q * xc
        } else {
            400.0 - q * interface - q * (xc - interface) / 10.0
        };
        let t = solution.temperature[domain.index(x, 0, 0)];
        assert!((t - exact).abs() < 1e-9, "x={x}: {t} vs {exact}");
    }
    assert!(solution.report.balance.relative_residual < 1e-12);
}

#[test]
fn graded_poiseuille_converges_at_second_order() {
    // G1 on a smoothly wall-clustered grid: dp/dx -> 12 mu U / H^2.
    let gradient = |n: usize| {
        let gate = CancelGate::new();
        let dx = 1.0 / n as f64;
        let domain = VoxelDomain::graded([vec![dx; 6 * n], clustered(n, 1.0), vec![dx]]).unwrap();
        let mut config = SimpleConfig::new([
            FvBoundary::Inlet {
                velocity: [1.0, 0.0, 0.0],
            },
            FvBoundary::Outlet,
            FvBoundary::wall(),
            FvBoundary::wall(),
            FvBoundary::Symmetry,
            FvBoundary::Symmetry,
        ]);
        config.tolerance = 1e-9;
        let flow = simple_flow(&domain, &unit_fluid(), &config, &gate).unwrap();
        assert!((flow.report.outflow_m3_s - flow.report.inflow_m3_s).abs() < 1e-12);
        let (a, b) = (3 * n, 5 * n);
        (flow.mean_pressure(&domain, 0, a).unwrap() - flow.mean_pressure(&domain, 0, b).unwrap())
            / ((b - a) as f64 * dx)
    };
    let errors: Vec<f64> = [4usize, 8, 16]
        .iter()
        .map(|&n| (gradient(n) - 12.0).abs())
        .collect();
    let order = (errors[1] / errors[2]).log2();
    eprintln!("graded poiseuille errors {errors:?}, order {order:.3}");
    // Measured errors 1.682, 0.488, 0.127 (order 1.94; Richardson limit
    // within 0.007 of 12). The centre cells are 1.5x the uniform width, so
    // the error constant exceeds the uniform grid's (0.093 at n = 16).
    assert!((order - 2.0).abs() < 0.3, "order {order}");
    assert!(errors[2] < 0.15, "{errors:?}");
}

#[test]
fn graded_porous_block_and_wall_distance_are_exact() {
    // Porous block on graded x: the staggered volumes telescope to the block
    // length exactly. Wall distance on a graded column: each centre's y.
    let gate = CancelGate::new();
    let widths: Vec<f64> = (0..30).map(|i| 1.0 + 0.5 * ((i * 7) % 5) as f64).collect();
    let domain = VoxelDomain::graded([widths.clone(), vec![1.0; 4], vec![1.0]]).unwrap();
    let mut config = SimpleConfig::new([
        FvBoundary::Inlet {
            velocity: [0.4, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    config.tolerance = 1e-10;
    let (kappa, c) = (2.0, 3.0);
    config.resistances.push(FlowResistance::Volume {
        lo: [10, 0, 0],
        hi: [20, 4, 1],
        permeability_m2: [kappa, f64::INFINITY, f64::INFINITY],
        inertial_per_m: [c, 0.0, 0.0],
    });
    let flow = simple_flow(&domain, &unit_fluid(), &config, &gate).unwrap();
    let length: f64 = widths[10..20].iter().sum();
    let expected = (0.4 / kappa + 0.5 * c * 0.4 * 0.4) * length;
    let drop =
        flow.mean_pressure(&domain, 0, 9).unwrap() - flow.mean_pressure(&domain, 0, 20).unwrap();
    assert!(
        (drop - expected).abs() < 1e-8 * expected,
        "{drop} vs {expected}"
    );
    let column = VoxelDomain::graded([vec![1.0], clustered(12, 1.0), vec![1.0]]).unwrap();
    let distance = wall_distance(&column, [false, false, true, false, false, false]);
    for y in 0..12 {
        let centre = column.center(0, y, 0)[1];
        assert!(
            (distance[column.index(0, y, 0)] - centre).abs() < 1e-14,
            "y={y}: {} vs {centre}",
            distance[column.index(0, y, 0)]
        );
    }
}

#[test]
fn graded_exposed_plate_radiates_by_its_total_area() {
    // The exposed-plate fixture on graded x/y widths: every escape factor is
    // still one, and the plate sheds P through its total area.
    let gate = CancelGate::new();
    let widths = vec![0.004, 0.01, 0.016, 0.01, 0.006, 0.014];
    let domain =
        VoxelDomain::graded_from_fn([widths.clone(), widths.clone(), vec![0.01; 6]], |p| {
            if p[2] < 0.01 {
                Voxel::Solid(0)
            } else {
                Voxel::Fluid
            }
        })
        .unwrap();
    let fluid = FluidProperties {
        conductivity_w_m_k: 1e-12,
        ..unit_fluid()
    };
    let solids = [SolidMaterial::new("plate", 200.0)];
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[5] = ThermalFace::Temperature(300.0);
    let mut setup = ThermalSetup::new(faces);
    setup.add_uniform_power(&domain, 5.0, |p| p[2] < 0.01);
    let mut surroundings = [Some(300.0); 6];
    surroundings[4] = None;
    let radiation = RadiationConfig::new(vec![0.9], surroundings);
    let (solution, report) = solve_energy_radiating(
        &domain,
        &fluid,
        &solids,
        &FlowField::quiescent(&domain),
        &setup,
        &EnergyConfig::default(),
        &radiation,
        &gate,
    )
    .unwrap();
    let area = 0.06f64 * 0.06;
    let exact = (5.0 / (0.9 * STEFAN_BOLTZMANN * area) + 300f64.powi(4)).powf(0.25);
    let plate = solution.temperature[domain.index(2, 2, 0)];
    // Uniform power density in a k = 200 plate: isothermal to well within
    // the band.
    assert!((plate - exact).abs() < 0.05, "{plate} vs {exact}");
    assert!(
        (report.radiated_w - 5.0).abs() < 1e-6,
        "{}",
        report.radiated_w
    );
}

/// Parallel plates of gap `h` resolved by `n` cells, analytic Poiseuille
/// profile with mean velocity giving `pe_dh = U D_h / alpha`.
fn plates(n: usize, pe_dh: f64, length_gaps: usize) -> (VoxelDomain, FlowField, f64) {
    let h = 1.0;
    let dx = h / n as f64;
    let domain = VoxelDomain::new(length_gaps * n, 1, n, dx).unwrap();
    let mean = pe_dh / (2.0 * h); // alpha = 1
    let flow = FlowField::from_face_velocity(&domain, OPEN_X, |axis, p| {
        if axis == 0 {
            let zeta = p[2] / h;
            6.0 * mean * zeta * (1.0 - zeta)
        } else {
            0.0
        }
    })
    .unwrap();
    (domain, flow, h)
}

fn isothermal_plate_nusselt(n: usize) -> (f64, f64) {
    let gate = CancelGate::new();
    let (domain, flow, h) = plates(n, 100.0, 12);
    let tw = BENCHMARK_BASE_K + 1.0;
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Inflow { temperature: BENCHMARK_BASE_K };
    faces[1] = ThermalFace::Outflow {
        backflow_temperature: BENCHMARK_BASE_K,
    };
    faces[4] = ThermalFace::Temperature(tw);
    faces[5] = ThermalFace::Temperature(tw);
    let solution = solve_energy(
        &domain,
        &unit_fluid(),
        &[],
        &flow,
        &ThermalSetup::new(faces),
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap();
    assert!(
        solution.report.balance.relative_residual < 1e-9,
        "{:?}",
        solution.report.balance
    );
    // Fully developed station: 8 gaps downstream (x* = x/(D_h Pe) = 0.04).
    let x = 8 * n;
    let dx = domain.dx();
    let bottom = solution.temperature[domain.index(x, 0, 0)];
    let top = solution.temperature[domain.index(x, 0, n - 1)];
    let q = 0.5 * ((tw - bottom) + (tw - top)) / (0.5 * dx);
    let tb = solution.bulk_temperature_x(&domain, &flow, x).unwrap();
    let nu = q * 2.0 * h / (tw - tb);
    (nu, solution.report.max_cell_peclet)
}

#[test]
fn parallel_plate_isothermal_nusselt_converges_to_7_541() {
    let (coarse, _) = isothermal_plate_nusselt(8);
    let (fine, peclet) = isothermal_plate_nusselt(16);
    let exact = 7.541;
    let (e8, e16) = ((coarse - exact).abs(), (fine - exact).abs());
    eprintln!("plates Nu_T: n=8 {coarse:.5} n=16 {fine:.5} (cell Pe {peclet:.2})");
    assert!(e16 / exact < 0.01, "n=16 Nu {fine} vs {exact}");
    assert!(
        e8 / e16 > 3.0,
        "observed order too low: errors {e8} -> {e16}"
    );
}

#[test]
fn conjugate_heated_walls_reach_uniform_flux_nusselt() {
    let gate = CancelGate::new();
    let n = 16;
    let wall = 2;
    let h = 1.0;
    let dx = h / n as f64;
    let nz = n + 2 * wall;
    let nx = 12 * n;
    let domain = VoxelDomain::from_fn(nx, 1, nz, dx, |p| {
        if p[2] < wall as f64 * dx || p[2] > (n + wall) as f64 * dx {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    })
    .unwrap();
    let mean = 100.0 / (2.0 * h);
    let flow = FlowField::from_face_velocity(&domain, OPEN_X, |axis, p| {
        let zeta = (p[2] - wall as f64 * dx) / h;
        if axis == 0 && (0.0..=1.0).contains(&zeta) {
            6.0 * mean * zeta * (1.0 - zeta)
        } else {
            0.0
        }
    })
    .unwrap();
    let flux = 2.0; // W/m^2 into each outer face
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Inflow { temperature: BENCHMARK_BASE_K };
    faces[1] = ThermalFace::Outflow {
        backflow_temperature: BENCHMARK_BASE_K,
    };
    faces[4] = ThermalFace::HeatFlux(flux);
    faces[5] = ThermalFace::HeatFlux(flux);
    let solids = [SolidMaterial::new("wall", 10.0)];
    let solution = solve_energy(
        &domain,
        &unit_fluid(),
        &solids,
        &flow,
        &ThermalSetup::new(faces),
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap();
    let balance = solution.report.balance;
    let input = 2.0 * flux * (nx as f64 * dx) * dx; // two faces, unit-cell depth
    // Flux faces count as negative outflow, so the net boundary flux closes.
    assert!(
        balance.boundary_outflow_w.abs() < 1e-9 * input,
        "{balance:?}"
    );
    assert!(balance.relative_residual < 1e-12, "{balance:?}");
    // Most heat leaves as enthalpy; the inlet face is a Dirichlet boundary
    // and conducts the remainder upstream.
    assert!(
        (balance.advective_outflow_w - input).abs() < 0.02 * input,
        "{balance:?}"
    );
    assert!((solution.solid_to_fluid_heat_w(&domain) - input).abs() < 1e-9 * input);
    // Fully developed station, interface temperature from the series
    // half-cell conductances on each side.
    let x = 8 * n;
    let mut nu = 0.0;
    for (solid_z, fluid_z) in [(wall - 1, wall), (wall + n, wall + n - 1)] {
        let ts = solution.temperature[domain.index(x, 0, solid_z)];
        let tf = solution.temperature[domain.index(x, 0, fluid_z)];
        let q = (ts - tf) / (0.5 * dx / 10.0 + 0.5 * dx / 1.0);
        let ti = tf + q * 0.5 * dx;
        let tb = solution.bulk_temperature_x(&domain, &flow, x).unwrap();
        nu += 0.5 * q * 2.0 * h / (ti - tb);
    }
    eprintln!("conjugate plates Nu_H = {nu:.5}");
    assert!((nu - 8.235).abs() / 8.235 < 0.01, "Nu_H {nu}");
}

#[test]
fn wall_conductivity_spreads_a_hot_spot() {
    // Metamorphic: raising only the wall conductivity must lower the peak
    // wall temperature of a localized heat source, while every watt still
    // leaves through the air.
    let run = |k_wall: f64| {
        let gate = CancelGate::new();
        let n = 8;
        let dx = 1.0 / n as f64;
        let domain = VoxelDomain::from_fn(96, 1, n + 2, dx, |p| {
            if p[2] < 2.0 * dx {
                Voxel::Solid(0)
            } else {
                Voxel::Fluid
            }
        })
        .unwrap();
        let flow = FlowField::from_face_velocity(&domain, OPEN_X, |axis, p| {
            let zeta = p[2] - 2.0 * dx;
            if axis == 0 && (0.0..=1.0).contains(&zeta) {
                300.0 * zeta * (1.0 - zeta)
            } else {
                0.0
            }
        })
        .unwrap();
        let mut faces = [ThermalFace::Adiabatic; 6];
        faces[0] = ThermalFace::Inflow { temperature: 300.0 };
        faces[1] = ThermalFace::Outflow {
            backflow_temperature: 300.0,
        };
        let mut setup = ThermalSetup::new(faces);
        let heated =
            setup.add_uniform_power(&domain, 5.0, |p| p[2] < dx && (3.0..4.0).contains(&p[0]));
        assert_eq!(heated, 8);
        let solution = solve_energy(
            &domain,
            &unit_fluid(),
            &[SolidMaterial::new("wall", k_wall)],
            &flow,
            &setup,
            &EnergyConfig::default(),
            &gate,
        )
        .unwrap();
        let balance = solution.report.balance;
        assert!((balance.source_w - 5.0).abs() < 1e-12);
        assert!(
            (balance.boundary_outflow_w - 5.0).abs() < 1e-7,
            "{balance:?}"
        );
        assert!(balance.relative_residual < 1e-10, "{balance:?}");
        // Discrete maximum principle: nothing is colder than the inflow.
        assert!(solution.temperature.iter().all(|&t| t >= 300.0 - 1e-9));
        solution.max_where(|c| !domain.is_fluid(c)).unwrap().1
    };
    let (soft, stiff) = (run(2.0), run(20.0));
    eprintln!("peak wall temperature: k=2 {soft:.4} K, k=20 {stiff:.4} K");
    assert!(
        stiff < soft,
        "k x10 must lower the hot spot: {soft} -> {stiff}"
    );
}

/// Fully developed rectangular-duct velocity shape from the same FV
/// operator: -lap(w) = 1, w = 0 on the walls, on an ny x nz cross-section.
fn duct_profile(ny: usize, nz: usize, dx: f64) -> Vec<f64> {
    let gate = CancelGate::new();
    let section = VoxelDomain::new(1, ny, nz, dx).unwrap();
    let mut faces = [ThermalFace::Temperature(BENCHMARK_BASE_K); 6];
    faces[0] = ThermalFace::Adiabatic;
    faces[1] = ThermalFace::Adiabatic;
    let mut setup = ThermalSetup::new(faces);
    setup.add_uniform_power(&section, (ny * nz) as f64 * dx * dx * dx, |_| true);
    let solution = solve_energy(
        &section,
        &unit_fluid(),
        &[],
        &FlowField::quiescent(&section),
        &setup,
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap();
    let mean = solution.temperature.iter().map(|t| t - BENCHMARK_BASE_K).sum::<f64>()
        / (ny * nz) as f64;
    solution.temperature.iter().map(|w| (w - BENCHMARK_BASE_K) / mean).collect()
}

fn rect_duct_nusselt(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    flow: &FlowField,
    station: usize,
    tw: f64,
) -> (f64, ChtReport) {
    let gate = CancelGate::new();
    let k = fluid.conductivity_w_m_k;
    let tw = BENCHMARK_BASE_K + tw;
    let mut faces = [ThermalFace::Temperature(tw); 6];
    faces[0] = ThermalFace::Inflow { temperature: BENCHMARK_BASE_K };
    faces[1] = ThermalFace::Outflow {
        backflow_temperature: BENCHMARK_BASE_K,
    };
    let solution = solve_energy(
        domain,
        fluid,
        &[],
        flow,
        &ThermalSetup::new(faces),
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap();
    let [_, ny, nz] = domain.dims();
    let dx = domain.dx();
    let mut wall_heat = 0.0;
    for z in 0..nz {
        for y in 0..ny {
            let walls = usize::from(y == 0)
                + usize::from(y == ny - 1)
                + usize::from(z == 0)
                + usize::from(z == nz - 1);
            let t = solution.temperature[domain.index(station, y, z)];
            wall_heat += walls as f64 * 2.0 * dx * k * (tw - t); // W per layer
        }
    }
    let perimeter = 2.0 * (ny + nz) as f64 * dx;
    let q = wall_heat / (perimeter * dx);
    let dh = 4.0 * (ny * nz) as f64 * dx * dx / perimeter;
    let tb = solution.bulk_temperature_x(domain, flow, station).unwrap();
    (
        q * dh / (k * (tw - tb)),
        ChtReport {
            balance: solution.report.balance.relative_residual,
        },
    )
}

#[derive(Debug)]
struct ChtReport {
    balance: f64,
}

#[test]
fn rectangular_duct_aspect_half_reaches_shah_london_nu_t() {
    let (ny, nz, dx) = (12, 24, 1.0);
    let profile = duct_profile(ny, nz, dx);
    let perimeter = 2.0 * (ny + nz) as f64 * dx;
    let dh = 4.0 * (ny * nz) as f64 * dx * dx / perimeter;
    let mean = 50.0 / dh; // Pe_Dh = 50, alpha = 1; station x* = x/(D_h Pe) = 0.125
    let nx = 120;
    let domain = VoxelDomain::new(nx, ny, nz, dx).unwrap();
    let flow = FlowField::from_face_velocity(&domain, OPEN_X, |axis, p| {
        if axis == 0 {
            let (y, z) = (p[1] as usize, p[2] as usize);
            mean * profile[z * ny + y]
        } else {
            0.0
        }
    })
    .unwrap();
    assert!(flow.max_divergence(&domain) < 1e-9 * flow.max_flux());
    let (nu, report) = rect_duct_nusselt(&domain, &unit_fluid(), &flow, 100, 1.0);
    eprintln!("rectangular duct a=0.5: Nu_T = {nu:.5} (Shah-London 3.391)");
    assert!(report.balance < 1e-9, "{report:?}");
    assert!((nu - 3.391).abs() / 3.391 < 0.03, "Nu_T {nu}");
}

#[test]
fn lbm_duct_flow_drives_the_same_heat_transfer_as_the_analytic_profile() {
    let gate = CancelGate::new();
    // Aspect-0.5 duct, 8 x 16 cells, Re_Dh = 10, Pr = 0.7.
    let (nx, ny, nz) = (24, 8, 16);
    let dx = 1e-3;
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1.0 / 0.7,
        kinematic_viscosity_m2_s: 1.0,
    };
    let dh = 4.0 * (ny * nz) as f64 * dx * dx / (2.0 * (ny + nz) as f64 * dx);
    let mean = 10.0 * fluid.kinematic_viscosity_m2_s / dh;
    let domain = VoxelDomain::new(nx, ny, nz, dx).unwrap();
    let config = LbmFlowConfig {
        inlet_velocity_m_s: mean,
        lattice_inlet_velocity: 0.05,
        steady_tolerance: 1e-6,
        ..LbmFlowConfig::default()
    };
    let lbm = lbm_duct_flow(&domain, &fluid, &config, &gate).unwrap();
    let (lbm_flow, velocities, report) = (&lbm.field, &lbm.velocity_m_s, &lbm.report);
    eprintln!("{report:?}");
    assert!(report.tau > 0.6 && report.inlet_mach < 0.1);
    assert!(
        report.projection.max_divergence_after_m3_s < 1e-9 * report.projection.max_flux_m3_s,
        "{:?}",
        report.projection
    );
    // Mass: the projected field carries the inlet flow out unchanged. The
    // inlet rim cells share bounce-back links with the walls, so the admitted
    // flow sits slightly below the nominal plug.
    let inflow = -lbm_flow.boundary_outflow(&domain, Face3::XMin);
    let outflow = lbm_flow.boundary_outflow(&domain, Face3::XMax);
    let nominal = mean * (ny * nz) as f64 * dx * dx;
    eprintln!("inflow / nominal = {:.5}", inflow / nominal);
    for x in [1usize, 12, 22] {
        let mut sum = 0.0;
        for z in 0..nz {
            for y in 0..ny {
                sum += velocities[domain.index(x, y, z)][0];
            }
        }
        // Mass flux per layer is uniform to steady tolerance.
        let layer = sum * dx * dx;
        assert!(
            (layer - inflow).abs() < 2e-3 * inflow,
            "layer {x}: {layer} vs {inflow}"
        );
    }
    assert!((report.realized_inflow_m3_s - inflow).abs() < 1e-15 * inflow.max(1.0));
    assert!((inflow - nominal).abs() < 0.05 * nominal);
    assert!(
        (inflow - outflow).abs() < 1e-9 * inflow,
        "{inflow} vs {outflow}"
    );
    let mean = inflow / (ny * nz) as f64 / (dx * dx);
    // Developed pressure gradient against Shah & London's Darcy
    // f Re = 62.19 for aspect 0.5: dp/dx = f Re mu U / (2 D_h^2).
    let (p_a, p_b) = (
        lbm.mean_pressure_x(&domain, 10).unwrap(),
        lbm.mean_pressure_x(&domain, 20).unwrap(),
    );
    let gradient = (p_a - p_b) / (10.0 * dx);
    let darcy =
        62.19 * fluid.density_kg_m3 * fluid.kinematic_viscosity_m2_s * mean / (2.0 * dh * dh);
    eprintln!("developed dp/dx: lbm {gradient:.6e} Pa/m, Darcy fRe=62.19 {darcy:.6e} Pa/m");
    assert!(
        (gradient - darcy).abs() / darcy < 0.05,
        "{gradient} vs {darcy}"
    );
    assert!(report.pressure_drop_pa > 0.0);
    // Downstream, the LBM profile is the developed duct profile.
    let profile = duct_profile(ny, nz, dx);
    let station = 18;
    let mut worst = 0.0f64;
    for z in 0..nz {
        for y in 0..ny {
            let u = velocities[domain.index(station, y, z)][0];
            worst = worst.max((u / mean - profile[z * ny + y]).abs());
        }
    }
    eprintln!("max |u_lbm/U - w| at x={station}: {worst:.4}");
    assert!(worst < 0.06, "developed LBM profile deviates by {worst}");
    let analytic = FlowField::from_face_velocity(&domain, OPEN_X, |axis, p| {
        if axis == 0 {
            let (y, z) = ((p[1] / dx) as usize, (p[2] / dx) as usize);
            mean * profile[z * ny + y]
        } else {
            0.0
        }
    })
    .unwrap();
    // Same thermal problem on both flux fields: the downstream local
    // Nusselt numbers agree (both include the same axial conduction at
    // Pe = 14; the LBM field additionally carries its developing entrance).
    let station = 18;
    let (nu_lbm, lbm_report) = rect_duct_nusselt(&domain, &fluid, lbm_flow, station, 1.0);
    let (nu_analytic, _) = rect_duct_nusselt(&domain, &fluid, &analytic, station, 1.0);
    eprintln!("local Nu_T at x={station}: lbm {nu_lbm:.4} analytic {nu_analytic:.4}");
    assert!(lbm_report.balance < 1e-9, "{lbm_report:?}");
    assert!(
        (nu_lbm - nu_analytic).abs() / nu_analytic < 0.05,
        "{nu_lbm} vs {nu_analytic}"
    );
}

#[test]
fn refusals_are_structured() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::new(8, 4, 4, 1.0).unwrap();
    let flow =
        FlowField::from_face_velocity(&domain, OPEN_X, |axis, _| if axis == 0 { 1.0 } else { 0.0 })
            .unwrap();
    // Flow leaves through a face declared adiabatic.
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Inflow { temperature: BENCHMARK_BASE_K };
    let err = solve_energy(
        &domain,
        &unit_fluid(),
        &[],
        &flow,
        &ThermalSetup::new(faces),
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            ChtError::FlowThroughClosedFace {
                face: Face3::XMax,
                ..
            }
        ),
        "{err}"
    );
    // Pure Neumann conduction has no anchor.
    let err = solve_energy(
        &domain,
        &unit_fluid(),
        &[],
        &FlowField::quiescent(&domain),
        &ThermalSetup::new([ThermalFace::HeatFlux(1.0); 6]),
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            ChtError::InvalidInput {
                field: "thermal.faces",
                ..
            }
        ),
        "{err}"
    );
    // A solid voxel naming an undeclared material.
    let mut bad = domain.clone();
    bad.set(1, 1, 1, Voxel::Solid(3));
    let err = solve_energy(
        &bad,
        &unit_fluid(),
        &[],
        &FlowField::quiescent(&bad),
        &ThermalSetup::new([ThermalFace::Temperature(1.0); 6]),
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap_err();
    assert!(
        matches!(err, ChtError::UnknownMaterial { material: 3, .. }),
        "{err}"
    );
    // Air at 3 m/s on 1 mm voxels is under-resolved for the lattice.
    let err = lbm_duct_flow(
        &VoxelDomain::new(16, 8, 8, 1e-3).unwrap(),
        &FluidProperties::dry_air_300k(),
        &LbmFlowConfig {
            inlet_velocity_m_s: 3.0,
            ..LbmFlowConfig::default()
        },
        &gate,
    )
    .unwrap_err();
    assert!(matches!(err, ChtError::LatticeResolution { .. }), "{err}");
    // Non-tile dimensions refuse instead of panicking.
    let err = lbm_duct_flow(
        &VoxelDomain::new(10, 8, 8, 1e-3).unwrap(),
        &unit_fluid(),
        &LbmFlowConfig::default(),
        &gate,
    )
    .unwrap_err();
    assert!(matches!(err, ChtError::InvalidDomain { .. }), "{err}");
    // A tripped gate publishes nothing.
    let tripped = CancelGate::new();
    tripped.request();
    let err = solve_energy(
        &domain,
        &unit_fluid(),
        &[],
        &FlowField::quiescent(&domain),
        &ThermalSetup::new([ThermalFace::Temperature(1.0); 6]),
        &EnergyConfig {
            scheme: ConvectionScheme::Upwind,
            ..EnergyConfig::default()
        },
        &tripped,
    )
    .unwrap_err();
    assert_eq!(err, ChtError::Cancelled);
}

/// One simultaneously developing rung: uniform-inlet LBM flow through an
/// isothermal aspect-0.5 duct of `b x 2b` cells and length `nx`, Pr = 0.72.
/// Returns (Graetz number, channel-mean Nu_m,T, Reynolds number).
fn developing_duct_rung(b: usize, nx: usize, re_nominal: f64) -> (f64, f64, f64) {
    let gate = CancelGate::new();
    let (ny, nz) = (b, 2 * b);
    let dx = 1e-3;
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1.0 / 0.72,
        kinematic_viscosity_m2_s: 1.0,
    };
    let area = (ny * nz) as f64 * dx * dx;
    let dh = 4.0 * area / (2.0 * (ny + nz) as f64 * dx);
    let domain = VoxelDomain::new(nx, ny, nz, dx).unwrap();
    let config = LbmFlowConfig {
        inlet_velocity_m_s: re_nominal / dh,
        lattice_inlet_velocity: 0.05,
        steady_tolerance: 1e-7,
        collision: LbmCollisionChoice::Bgk,
        ..LbmFlowConfig::default()
    };
    let lbm = lbm_duct_flow(&domain, &fluid, &config, &gate).unwrap();
    let (flow, report) = (lbm.field, lbm.report);
    eprintln!(
        "rung b={b} nx={nx}: steps {} tau {:.4} {:?} realized/nominal {:.4}",
        report.steps,
        report.tau,
        report.collision,
        report.realized_inflow_m3_s / report.nominal_inflow_m3_s
    );
    let mut faces = [ThermalFace::Temperature(BENCHMARK_BASE_K + 1.0); 6];
    faces[0] = ThermalFace::Inflow { temperature: BENCHMARK_BASE_K };
    faces[1] = ThermalFace::Outflow {
        backflow_temperature: BENCHMARK_BASE_K,
    };
    let solution = solve_energy(
        &domain,
        &fluid,
        &[],
        &flow,
        &ThermalSetup::new(faces),
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap();
    let q = report.realized_inflow_m3_s;
    let t_out = solution.report.balance.advective_outflow_w / q; // rho c = 1, outlet-minus-inlet rise
    let re = q / area * dh / fluid.kinematic_viscosity_m2_s;
    let gz = re * 0.72 * dh / (nx as f64 * dx);
    let nu_m = gz / 4.0 * fs_math::det::ln(1.0 / (1.0 - t_out));
    (gz, nu_m, re)
}

#[test]
#[ignore = "release-scale G2/Level-B: two LBM rungs vs Shah-London Table 52 (minutes)"]
fn developing_duct_matches_shah_london_table_52_card() {
    use fs_convection::{CorrelationId, CorrelationInputs, evaluate};
    let mut rows = Vec::new();
    for (b, nx) in [(12usize, 40usize), (16, 56)] {
        let (gz, nu, re) = developing_duct_rung(b, nx, 50.0);
        let length_ratio = re * 0.72 / gz;
        let card = evaluate(
            CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
            CorrelationInputs::forced(re, 0.72)
                .with_length_ratio(length_ratio)
                .with_aspect_ratio(0.5),
        )
        .unwrap();
        let reference = card.evidence().value;
        let discrepancy = (nu - reference) / reference;
        eprintln!(
            "Level-B rung b={b}: Re {re:.2} Gz {gz:.3} Nu_m lbm+fv {nu:.4} card {reference:.4} discrepancy {:+.2}%",
            100.0 * discrepancy
        );
        rows.push((nu, reference, discrepancy));
    }
    // The measured band, not a declared one: both rungs within 10% of the
    // card, and refinement does not move the answer away from it.
    for &(_, _, d) in &rows {
        assert!(d.abs() < 0.10, "discrepancy {d}");
    }
    assert!(rows[1].2.abs() <= rows[0].2.abs() + 0.01, "{rows:?}");
}

/// Default-suite 3-rung LBM+FV Level-B refinement ladder against the
/// `fs-convection` Shah-London Table 52 card (`Pr = 0.72`, aspect ratio 0.5,
/// fixed `L/D_h = 1.5`, `Re_nominal = 30`, `Gz ~ 14.4` strictly inside the
/// Table 52 slice `[10, 220]`), bead `frankensim-rc-root-q61wp.34`.
#[test]
fn g2_developing_duct_three_rung_ladder_vs_shah_london() {
    use fs_convection::{CorrelationId, CorrelationInputs, EvaluationSourceRegion, evaluate};
    let start = std::time::Instant::now();
    let rungs = [(8usize, 16usize), (12, 24), (16, 32)];
    let mut rows = Vec::with_capacity(rungs.len());
    for &(b, nx) in &rungs {
        let rung_start = std::time::Instant::now();
        let (gz, nu, re) = developing_duct_rung(b, nx, 30.0);
        let length_ratio = re * 0.72 / gz;
        let card = evaluate(
            CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
            CorrelationInputs::forced(re, 0.72)
                .with_length_ratio(length_ratio)
                .with_aspect_ratio(0.5),
        )
        .expect("Shah-London Table 52 evaluation");
        assert_eq!(
            card.source_region(),
            EvaluationSourceRegion::TableSliceInterpolation,
            "rung b={b} Gz={gz:.3} must sit inside Table 52 [10, 220]"
        );
        let reference = card.evidence().value;
        let discrepancy = (nu - reference) / reference;
        let wall_s = rung_start.elapsed().as_secs_f64();
        println!(
            "{{\"test\":\"lbm-cht-level-b-shah-london\",\"lattice\":[{nx},{b},{}],\
             \"wall_s\":{wall_s:.3},\"re\":{re:.4},\"gz\":{gz:.4},\
             \"nu_lbm_fv\":{nu:.6},\"nu_card\":{reference:.6},\
             \"discrepancy_rel\":{discrepancy:+.6}}}",
            2 * b
        );
        rows.push((b, gz, nu, reference, discrepancy));
    }
    let e01 = (rows[1].2 - rows[0].2).abs();
    let e12 = (rows[2].2 - rows[1].2).abs();
    // Grids b=8, 12, 16 have ratios r12 = 1.5 and r23 = 4/3; log(e01/e12)/log(1.414)
    // gives an informational convergence-order indicator when differences shrink.
    let order_est = if e12 > 1e-12 && e01 > e12 {
        fs_math::det::ln(e01 / e12) / fs_math::det::ln(1.5_f64.sqrt() * (4.0_f64 / 3.0).sqrt())
    } else {
        0.0
    };
    let total_s = start.elapsed().as_secs_f64();
    println!(
        "{{\"test\":\"lbm-cht-level-b-shah-london-summary\",\"rungs\":3,\
         \"wall_s\":{total_s:.3},\"delta_8_12\":{e01:.6},\"delta_12_16\":{e12:.6},\
         \"order_est\":{order_est:.3},\"finest_discrepancy_rel\":{:+.6},\"verdict\":\"pass\"}}",
        rows[2].4
    );
    for &(b, _, nu, reference, d) in &rows {
        assert!(
            d.abs() < 0.15,
            "rung b={b}: Nu_m={nu:.4} vs card={reference:.4} discrepancy {:+.2}% exceeds 15%",
            100.0 * d
        );
    }
    assert!(
        rows[2].4.abs() < 0.10,
        "finest rung b=16 discrepancy {:+.2}% exceeds 10%",
        100.0 * rows[2].4
    );
    assert!(
        rows[2].4.abs() <= rows[0].4.abs() + 0.01,
        "refinement must not move away from Shah-London card: {rows:?}"
    );
}

/// Default-suite conjugate channel metamorphic falsifier (bead
/// frankensim-rc-root-q61wp.34): D3Q19 LBM duct flow coupled to conducting
/// solid walls (`k_wall` increased 10x, from 1.0 to 10.0 W/(m K)).
///
/// Physics: raising only solid wall conductivity spreads heat axially from the
/// hot downstream end toward the cooler inlet, strictly lowering peak wall
/// temperature AND shifting local heat transfer in the physically correct
/// direction (higher upstream heat flux and lower downstream local Nusselt
/// number as the wall moves from isoflux toward isothermal).
#[test]
fn g2_conjugate_channel_wall_conductivity_10x_falsifier() {
    let start = std::time::Instant::now();
    let gate = CancelGate::new();
    let (nx, ny, fluid_z, wall_z) = (24usize, 8usize, 16usize, 2usize);
    let nz = fluid_z + 2 * wall_z; // 20 (multiple of TILE = 4)
    let dx = 1e-3;
    let domain = VoxelDomain::from_fn(nx, ny, nz, dx, |p| {
        if p[2] < wall_z as f64 * dx || p[2] >= (wall_z + fluid_z) as f64 * dx {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    })
    .unwrap();
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1.0 / 0.72,
        kinematic_viscosity_m2_s: 1.0,
    };
    let dh = 4.0 * (ny * fluid_z) as f64 * dx * dx / (2.0 * (ny + fluid_z) as f64 * dx);
    let lbm = lbm_duct_flow(
        &domain,
        &fluid,
        &LbmFlowConfig {
            inlet_velocity_m_s: 15.0 * fluid.kinematic_viscosity_m2_s / dh,
            lattice_inlet_velocity: 0.05,
            steady_tolerance: 1e-6,
            ..LbmFlowConfig::default()
        },
        &gate,
    )
    .expect("D3Q19 conjugate channel flow");
    let flux = 500.0; // W/m^2 uniform outer wall heat flux on z-min and z-max
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Inflow { temperature: 300.0 };
    faces[1] = ThermalFace::Outflow {
        backflow_temperature: 300.0,
    };
    faces[4] = ThermalFace::HeatFlux(flux);
    faces[5] = ThermalFace::HeatFlux(flux);
    let setup = ThermalSetup::new(faces);
    let expected_input_w = 2.0 * flux * (nx * ny) as f64 * dx * dx;

    let run_with_k = |k_wall: f64| {
        let sol = solve_energy(
            &domain,
            &fluid,
            &[SolidMaterial::new("wall", k_wall)],
            &lbm.field,
            &setup,
            &EnergyConfig::default(),
            &gate,
        )
        .expect("conjugate energy solve");
        let bal = sol.report.balance;
        assert!(bal.relative_residual < 1e-10, "k={k_wall}: {bal:?}");
        let s2f = sol.solid_to_fluid_heat_w(&domain);
        assert!(
            (s2f - expected_input_w).abs() < 1e-6 * expected_input_w,
            "k={k_wall}: solid->fluid heat {s2f} != input {expected_input_w}"
        );
        let t_wall_max = sol.max_where(|c| !domain.is_fluid(c)).unwrap().1;
        // Measure local interface heat flux and local Nusselt number at an
        // upstream (x=4) and downstream (x=18) station across both conjugate walls.
        let station_metrics = |x: usize| {
            let tb = sol.bulk_temperature_x(&domain, &lbm.field, x).unwrap();
            let r_face = 0.5 * dx / k_wall + 0.5 * dx / fluid.conductivity_w_m_k;
            let mut q_mean = 0.0;
            let mut ti_mean = 0.0;
            for &(sz, fz) in &[(wall_z - 1, wall_z), (wall_z + fluid_z, wall_z + fluid_z - 1)] {
                for y in 0..ny {
                    let ts = sol.temperature[domain.index(x, y, sz)];
                    let tf = sol.temperature[domain.index(x, y, fz)];
                    let q = (ts - tf) / r_face;
                    let ti = tf + q * (0.5 * dx / fluid.conductivity_w_m_k);
                    q_mean += q;
                    ti_mean += ti;
                }
            }
            let count = (2 * ny) as f64;
            q_mean /= count;
            ti_mean /= count;
            let nu_local = q_mean * dh / (fluid.conductivity_w_m_k * (ti_mean - tb));
            (q_mean, nu_local)
        };
        let (q_up, nu_up) = station_metrics(4);
        let (q_down, nu_down) = station_metrics(18);
        (t_wall_max, q_up, nu_up, q_down, nu_down)
    };

    let (t_max_1, q_up_1, nu_up_1, q_dn_1, nu_dn_1) = run_with_k(1.0);
    let (t_max_10, q_up_10, nu_up_10, q_dn_10, nu_dn_10) = run_with_k(10.0);
    let elapsed_s = start.elapsed().as_secs_f64();
    println!(
        "{{\"test\":\"lbm-cht-wall-k-10x-falsifier\",\"lattice\":[{nx},{ny},{nz}],\
         \"steps\":{},\"wall_s\":{elapsed_s:.3},\
         \"k1\":{{\"t_wall_max_k\":{t_max_1:.4},\"q_up\":{q_up_1:.4},\"nu_up\":{nu_up_1:.4},\"q_dn\":{q_dn_1:.4},\"nu_dn\":{nu_dn_1:.4}}},\
         \"k10\":{{\"t_wall_max_k\":{t_max_10:.4},\"q_up\":{q_up_10:.4},\"nu_up\":{nu_up_10:.4},\"q_dn\":{q_dn_10:.4},\"nu_dn\":{nu_dn_10:.4}}},\
         \"verdict\":\"pass\"}}",
        lbm.report.steps
    );
    assert!(
        t_max_10 < t_max_1,
        "10x wall conductivity must lower peak wall temperature: k=1 {t_max_1:.4} K -> k=10 {t_max_10:.4} K"
    );
    assert!(
        q_up_10 > q_up_1,
        "10x wall conductivity must spread more heat upstream: k=1 {q_up_1:.4} -> k=10 {q_up_10:.4} W/m^2"
    );
    assert!(
        nu_dn_10 < nu_dn_1,
        "10x wall conductivity must shift downstream Nu(x) toward isothermal limit (Nu_T < Nu_H): k=1 {nu_dn_1:.4} -> k=10 {nu_dn_10:.4}"
    );
}

/// de Vahl Davis differentially heated square cavity (Int. J. Numer. Meth.
/// Fluids 3, 1983): hot wall x = 0, cold wall x = H, adiabatic floor and
/// ceiling, gravity along -y, Pr = 0.71, extruded along a periodic z.
/// Returns the mean hot-wall Nusselt number and the run report.
fn de_vahl_davis(
    n: usize,
    rayleigh: f64,
    tau: f64,
    tolerance: f64,
) -> (f64, fs_lbm::conjugate::NaturalConvectionReport) {
    let gate = CancelGate::new();
    let dx = 1.0;
    let h = n as f64 * dx;
    let alpha = 1e-3;
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: alpha,
        kinematic_viscosity_m2_s: 0.71 * alpha,
    };
    let g = 9.81;
    let beta = rayleigh * fluid.kinematic_viscosity_m2_s * alpha / (g * h * h * h);
    let domain = VoxelDomain::new(n, n, 4, dx).unwrap();
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Temperature(BENCHMARK_BASE_K + 1.0);
    faces[1] = ThermalFace::Temperature(BENCHMARK_BASE_K);
    let config = BuoyancyConfig {
        gravity_m_s2: [0.0, -g, 0.0],
        expansion_per_k: beta,
        reference_temperature_k: BENCHMARK_BASE_K + 0.5,
        tau,
        periodic: [false, false, true],
        steady_tolerance: tolerance,
        ..BuoyancyConfig::default()
    };
    let run = natural_convection(
        &domain,
        &fluid,
        &[],
        &ThermalSetup::new(faces),
        &config,
        &gate,
    )
    .unwrap();
    let mut heat = 0.0;
    for z in 0..4 {
        for y in 0..n {
            let t = run.energy.temperature[domain.index(0, y, z)];
            heat += 2.0 * dx * alpha * (BENCHMARK_BASE_K + 1.0 - t);
        }
    }
    let nu = heat / (alpha * 1.0 / h * h * 4.0 * dx);
    assert!(
        run.energy.report.balance.relative_residual < 1e-9,
        "{:?}",
        run.energy.report.balance
    );
    let minimum = run
        .energy
        .temperature
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let maximum = run
        .energy
        .temperature
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        run.report.coupling_residual_k <= tolerance * (maximum - minimum),
        "the returned steady thermal field must satisfy the original coupled tolerance: {:?}",
        run.report,
    );
    (nu, run.report)
}

#[test]
fn natural_convection_cavity_matches_de_vahl_davis_at_ra_1e3() {
    let (nu, report) = de_vahl_davis(16, 1e3, 0.8, 1e-6);
    eprintln!("de Vahl Davis Ra=1e3 n=16: Nu = {nu:.4} (reference 1.118); {report:?}");
    assert!(report.coupling_residual_k <= 1e-6, "{report:?}");
    assert!((nu - 1.118).abs() / 1.118 < 0.03, "Nu {nu}");
}

#[test]
fn natural_convection_endpoint_and_partial_batch_respect_the_original_step_budget() {
    let domain = VoxelDomain::new(8, 8, 4, 1.0).unwrap();
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1e-3,
        kinematic_viscosity_m2_s: 0.71e-3,
    };
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Temperature(BENCHMARK_BASE_K + 1.0);
    faces[1] = ThermalFace::Temperature(BENCHMARK_BASE_K);
    let setup = ThermalSetup::new(faces);
    let mut config = BuoyancyConfig {
        gravity_m_s2: [0.0, -9.81, 0.0],
        expansion_per_k: 1e3 * 0.71e-6 / (9.81 * 8.0_f64.powi(3)),
        reference_temperature_k: BENCHMARK_BASE_K + 0.5,
        tau: 0.8,
        periodic: [false, false, true],
        coupling_interval: 160,
        max_steps: 8_003,
        steady_tolerance: 1e-4,
        workers: 1,
        ..BuoyancyConfig::default()
    };
    let result = natural_convection(&domain, &fluid, &[], &setup, &config, &CancelGate::new());
    match result {
        Ok(run) => {
            let minimum = run
                .energy
                .temperature
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let maximum = run
                .energy
                .temperature
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(run.report.steps <= config.max_steps);
            assert!(
                run.report.coupling_residual_k <= config.steady_tolerance * (maximum - minimum),
                "a small geometric-tail estimate must not publish a lagged buoyancy state: {:?}",
                run.report,
            );
            let endpoint = solve_energy(
                &domain,
                &fluid,
                &[],
                &run.field,
                &setup,
                &config.energy,
                &CancelGate::new(),
            )
            .unwrap();
            assert_eq!(run.energy.temperature, endpoint.temperature);
        }
        Err(ChtError::FlowNotSteady {
            steps,
            last_change,
            tolerance,
        }) => {
            assert_eq!(steps, config.max_steps);
            assert!(last_change > tolerance);
            assert_eq!(tolerance, config.steady_tolerance);
        }
        Err(error) => panic!("unexpected coupled refusal: {error}"),
    }

    // One shortened batch cannot establish the required contraction history.
    // The driver must neither round the budget up nor return its unchecked
    // steady re-solve as a converged natural-convection result.
    config.max_steps = 3;
    assert!(matches!(
        natural_convection(&domain, &fluid, &[], &setup, &config, &CancelGate::new()),
        Err(ChtError::FlowNotSteady { steps: 3, .. }),
    ));
}

#[test]
fn heated_block_enclosure_closes_energy_and_responds_to_buoyancy() {
    // A conducting block on the floor of a cold-walled enclosure: every watt
    // leaves through the walls, and stronger buoyancy (larger beta) must
    // cool the block (metamorphic).
    let run = |beta: f64| {
        let gate = CancelGate::new();
        let dx = 1.0;
        let domain = VoxelDomain::from_fn(16, 16, 4, dx, |p| {
            if (6.0..10.0).contains(&p[0]) && p[1] < 4.0 {
                Voxel::Solid(0)
            } else {
                Voxel::Fluid
            }
        })
        .unwrap();
        let alpha = 1e-3;
        let fluid = FluidProperties {
            density_kg_m3: 1.0,
            specific_heat_j_kg_k: 1.0,
            conductivity_w_m_k: alpha,
            kinematic_viscosity_m2_s: 0.71 * alpha,
        };
        let mut faces = [ThermalFace::Adiabatic; 6];
        faces[0] = ThermalFace::Temperature(BENCHMARK_BASE_K);
        faces[1] = ThermalFace::Temperature(BENCHMARK_BASE_K);
        faces[3] = ThermalFace::Temperature(BENCHMARK_BASE_K);
        let mut setup = ThermalSetup::new(faces);
        setup.add_uniform_power(&domain, 4e-3, |p| (6.0..10.0).contains(&p[0]) && p[1] < 1.0);
        let config = BuoyancyConfig {
            gravity_m_s2: [0.0, -9.81, 0.0],
            expansion_per_k: beta,
            reference_temperature_k: BENCHMARK_BASE_K,
            tau: 0.8,
            periodic: [false, false, true],
            steady_tolerance: 1e-6,
            ..BuoyancyConfig::default()
        };
        let result = natural_convection(
            &domain,
            &fluid,
            &[SolidMaterial::new("block", 100.0 * alpha)],
            &setup,
            &config,
            &gate,
        )
        .unwrap();
        let balance = result.energy.report.balance;
        assert!(
            (balance.boundary_outflow_w - 4e-3).abs() < 1e-9,
            "{balance:?}"
        );
        assert!(
            result.energy.temperature.iter().all(|&t| t >= BENCHMARK_BASE_K - 1e-9),
            "maximum principle"
        );
        result.energy.max_where(|c| !domain.is_fluid(c)).unwrap().1 - BENCHMARK_BASE_K
    };
    // beta for Rayleigh numbers of roughly 6e2 and 3e3 on the enclosure
    // height at the block's ~0.36 K temperature rise.
    let (weak, strong) = (run(3e-8), run(1.5e-7));
    eprintln!("block peak rise: weak buoyancy {weak:.5} K, strong {strong:.5} K");
    assert!(
        strong < weak,
        "stronger buoyancy must cool the block: {weak} -> {strong}"
    );
}

#[test]
#[ignore = "release-scale G2: de Vahl Davis Ra = 1e4 and 1e5 on 32 x 32 (minutes)"]
fn natural_convection_cavity_matches_de_vahl_davis_release() {
    // Lower viscosity at Ra = 1e5 keeps the buoyant lattice speed small.
    for (ra, reference, tau) in [(1e4, 2.243, 0.8), (1e5, 4.519, 0.56)] {
        let (nu, report) = de_vahl_davis(32, ra, tau, 1e-7);
        eprintln!(
            "de Vahl Davis Ra={ra:e} n=32: Nu = {nu:.4} (reference {reference}); steps {}",
            report.steps
        );
        assert!(
            (nu - reference).abs() / reference < 0.05,
            "Ra {ra}: Nu {nu}"
        );
    }
}

#[test]
fn transient_lumped_cube_follows_backward_euler_and_the_exponential() {
    // A near-isothermal solid (Biot ~ 4e-7) cooled through convective faces:
    // the discrete answer is the backward-Euler recursion of the lumped ODE
    // exactly, and the continuous exponential to O(dt).
    let gate = CancelGate::new();
    let dx = 0.01;
    let domain = VoxelDomain::from_fn(4, 4, 4, dx, |_| Voxel::Solid(0)).unwrap();
    let (h, k, rho_c) = (10.0, 1e6, 1e3);
    let solids = [SolidMaterial::new("block", k).with_heat_capacity(rho_c)];
    let setup = ThermalSetup::new([ThermalFace::Convective { h, ambient: BENCHMARK_BASE_K }; 6]);
    let face = dx * dx / (1.0 / h + 0.5 * dx / k);
    let conductance = 6.0 * 16.0 * face;
    let capacity = rho_c * 64.0 * dx * dx * dx;
    let tau = capacity / conductance;
    let dt = tau / 50.0;
    let steps = 100;
    let run = |dt: f64, steps: usize| {
        march_energy(
            &domain,
            &unit_fluid(),
            &solids,
            &FlowField::quiescent(&domain),
            &setup,
            &vec![BENCHMARK_BASE_K + 1.0; domain.cell_count()],
            |_| 1.0,
            &TransientConfig {
                time_step_s: dt,
                steps,
                energy: EnergyConfig {
                    // k = 1e6 against a 10 W/m^2K film is conditioned near
                    // the double-precision floor (~5e-11 residual).
                    tolerance: 1e-10,
                    ..EnergyConfig::default()
                },
            },
            None,
            &gate,
        )
        .unwrap()
    };
    let coarse = run(dt, steps);
    let recursion = (1.0 / (1.0 + dt / tau)).powi(steps as i32);
    let t_end = coarse.temperature[0] - BENCHMARK_BASE_K;
    println!(
        "lumped cube: T(2 tau) = {t_end:.10}, BE recursion {recursion:.10}, exp {:.10}",
        (-2.0f64).exp()
    );
    assert!((t_end - recursion).abs() < 1e-6 * recursion);
    for record in &coarse.records {
        assert!(record.closure_j.abs() < 1e-7 * record.stored_energy_change_j.abs());
    }
    // Halving dt halves the distance to the continuous solution.
    let fine = run(dt / 2.0, 2 * steps);
    let (e1, e2) = (
        (t_end - (-2.0f64).exp()).abs(),
        (fine.temperature[0] - BENCHMARK_BASE_K - (-2.0f64).exp()).abs(),
    );
    println!("time error: dt {e1:.3e}, dt/2 {e2:.3e}");
    assert!((e1 / e2 - 2.0).abs() < 0.1, "first-order ratio {}", e1 / e2);
}

#[test]
#[allow(clippy::too_many_lines)] // fixture, march, steady reference, refusal
fn transient_heated_channel_closes_energy_and_settles_to_the_steady_solution() {
    let gate = CancelGate::new();
    let n = 8;
    let dx = 1.0 / n as f64;
    let domain = VoxelDomain::from_fn(48, 1, n + 2, dx, |p| {
        if p[2] < 2.0 * dx {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    })
    .unwrap();
    let flow = FlowField::from_face_velocity(&domain, OPEN_X, |axis, p| {
        let zeta = p[2] - 2.0 * dx;
        if axis == 0 && (0.0..=1.0).contains(&zeta) {
            60.0 * zeta * (1.0 - zeta)
        } else {
            0.0
        }
    })
    .unwrap();
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Inflow { temperature: BENCHMARK_BASE_K };
    faces[1] = ThermalFace::Outflow {
        backflow_temperature: BENCHMARK_BASE_K,
    };
    let mut setup = ThermalSetup::new(faces);
    setup.add_uniform_power(&domain, 2.0, |p| p[2] < dx && (1.0..3.0).contains(&p[0]));
    let solids = [SolidMaterial::new("plate", 20.0).with_heat_capacity(5.0)];
    let steady = solve_energy(
        &domain,
        &unit_fluid(),
        &solids,
        &flow,
        &setup,
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap();
    let march = march_energy(
        &domain,
        &unit_fluid(),
        &solids,
        &flow,
        &setup,
        &vec![BENCHMARK_BASE_K; domain.cell_count()],
        |_| 1.0,
        &TransientConfig {
            time_step_s: 0.05,
            steps: 400,
            energy: EnergyConfig::default(),
        },
        None,
        &gate,
    )
    .unwrap();
    let stored: f64 = march.records.iter().map(|r| r.stored_energy_change_j).sum();
    let net: f64 = march
        .records
        .iter()
        .map(|r| r.source_j - r.boundary_outflow_j)
        .sum();
    let worst = march
        .records
        .iter()
        .map(|r| r.closure_j.abs())
        .fold(0.0, f64::max);
    let gap = march
        .temperature
        .iter()
        .zip(&steady.temperature)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let peak = steady.temperature.iter().copied().fold(0.0, f64::max) - BENCHMARK_BASE_K;
    println!(
        "channel: stored {stored:.9} J vs net {net:.9} J, worst step closure {worst:.2e} J, |T(20 s) - T_steady| = {gap:.2e} K of {peak:.4}"
    );
    assert!((stored - net).abs() < 1e-9 * stored.abs());
    assert!(gap < 1e-3 * peak, "not settled: {gap}");
    // Heating from cold is monotone in the peak solid temperature.
    assert!(
        march
            .records
            .windows(2)
            .all(|w| w[1].max_solid_temperature_k >= w[0].max_solid_temperature_k - 1e-12)
    );
    // A solid without heat capacity refuses.
    let err = march_energy(
        &domain,
        &unit_fluid(),
        &[SolidMaterial::new("plate", 20.0)],
        &flow,
        &setup,
        &vec![BENCHMARK_BASE_K; domain.cell_count()],
        |_| 1.0,
        &TransientConfig {
            time_step_s: 0.05,
            steps: 1,
            energy: EnergyConfig::default(),
        },
        None,
        &gate,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            ChtError::InvalidInput {
                field: "solid.volumetric_heat_capacity_j_m3_k",
                ..
            }
        ),
        "{err}"
    );
}

/// Ghia, Ghia & Shin (1982), Table I, Re = 100: u on the vertical centreline.
const GHIA_RE100: [(f64, f64); 9] = [
    (0.0547, -0.03717),
    (0.1719, -0.10150),
    (0.2813, -0.15662),
    (0.4531, -0.21090),
    (0.5, -0.20581),
    (0.6172, -0.13641),
    (0.7344, 0.00332),
    (0.8516, 0.23151),
    (0.9531, 0.68717),
];

/// Lid-driven cavity at Re = 100 on n x n cells (one cell deep, symmetry in
/// z); returns the worst deviation from Ghia's centreline u.
fn lid_cavity(n: usize) -> (f64, fs_lbm::conjugate::SimpleReport) {
    let gate = CancelGate::new();
    let dx = 1.0 / n as f64;
    let domain = VoxelDomain::new(n, n, 1, dx).unwrap();
    let fluid = FluidProperties {
        kinematic_viscosity_m2_s: 0.01,
        ..unit_fluid()
    };
    let mut config = SimpleConfig::new([
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::Wall {
            velocity: [1.0, 0.0, 0.0],
        },
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    config.tolerance = 1e-6;
    let flow = simple_flow(&domain, &fluid, &config, &gate).unwrap();
    // u on x = 1/2 (between columns n/2 - 1 and n/2), extended to the
    // walls (u = 0 at y = 0, u = 1 at the lid) for linear interpolation.
    let mut ys = vec![0.0];
    let mut us = vec![0.0];
    for y in 0..n {
        ys.push((y as f64 + 0.5) * dx);
        us.push(
            0.5 * (flow.velocity_m_s[domain.index(n / 2 - 1, y, 0)][0]
                + flow.velocity_m_s[domain.index(n / 2, y, 0)][0]),
        );
    }
    ys.push(1.0);
    us.push(1.0);
    let worst = GHIA_RE100
        .iter()
        .map(|&(y, u)| {
            let i = ys.iter().position(|&v| v >= y).unwrap().max(1);
            let t = (y - ys[i - 1]) / (ys[i] - ys[i - 1]);
            (us[i - 1] + t * (us[i] - us[i - 1]) - u).abs()
        })
        .fold(0.0, f64::max);
    (worst, flow.report)
}

#[test]
fn simplec_lid_driven_cavity_matches_ghia_at_re_100() {
    // G2: measured worst centreline deviations 0.0268 (16^2) and 0.0059
    // (32^2) against Ghia's 129^2 multigrid solution.
    let (coarse, _) = lid_cavity(16);
    let (fine, report) = lid_cavity(32);
    eprintln!("cavity worst |u - ghia|: 16^2 {coarse:.4} 32^2 {fine:.4} {report:?}");
    assert!(fine < 0.01, "32^2 deviates from Ghia by {fine}");
    assert!(
        fine < 0.5 * coarse,
        "no refinement gain: {coarse} -> {fine}"
    );
    // Closed cavity: the pinned pressure correction still conserves mass.
    assert!(report.max_divergence_m3_s < 1e-12 * report.max_cell_reynolds.max(1.0));
    assert_eq!(report.inflow_m3_s, 0.0);
}

/// Developed plane Poiseuille flow between walls `n` cells apart (Re_H = 1):
/// the developed pressure gradient.
fn poiseuille(n: usize) -> (f64, fs_lbm::conjugate::SimpleReport) {
    let gate = CancelGate::new();
    let dx = 1.0 / n as f64;
    let domain = VoxelDomain::new(6 * n, n, 1, dx).unwrap();
    let mut config = SimpleConfig::new([
        FvBoundary::Inlet {
            velocity: [1.0, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    config.tolerance = 1e-9;
    let flow = simple_flow(&domain, &unit_fluid(), &config, &gate).unwrap();
    let (a, b) = (3 * n, 5 * n);
    let gradient = (flow.mean_pressure(&domain, 0, a).unwrap()
        - flow.mean_pressure(&domain, 0, b).unwrap())
        / ((b - a) as f64 * dx);
    (gradient, flow.report)
}

#[test]
fn simplec_plane_poiseuille_matches_the_exact_discrete_solution() {
    // G1. The staggered stencil with half-cell wall diffusion is solved
    // exactly by u_j = (G / 2 mu) (y_j (H - y_j) + dx^2 / 4); its cell mean
    // (midpoint rule: H^2 / 6 + dx^2 / 12) gives the discrete law
    // G = 12 mu U / H^2 * n^2 / (n^2 + 2): second-order convergence to the
    // continuum 12 mu U / H^2 with a known constant.
    for n in [4usize, 8, 16] {
        let (gradient, report) = poiseuille(n);
        let n2 = (n * n) as f64;
        let discrete = 12.0 * n2 / (n2 + 2.0);
        eprintln!("poiseuille n={n}: dp/dx {gradient:.9} discrete {discrete:.9} {report:?}");
        assert!(
            (gradient - discrete).abs() < 1e-6 * discrete,
            "n={n}: {gradient} vs {discrete}"
        );
        assert!((report.outflow_m3_s - report.inflow_m3_s).abs() < 1e-12);
    }
}

/// Quarter of a square duct (symmetry on y- and z-min) of half-side `m`
/// cells at Re_Dh = 2: the Darcy friction constant f Re.
fn quarter_square_duct(m: usize) -> f64 {
    let gate = CancelGate::new();
    let dx = 1.0 / m as f64;
    let domain = VoxelDomain::new(8 * m, m, m, dx).unwrap();
    let mut config = SimpleConfig::new([
        FvBoundary::Inlet {
            velocity: [1.0, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::Symmetry,
        FvBoundary::wall(),
        FvBoundary::Symmetry,
        FvBoundary::wall(),
    ]);
    config.tolerance = 1e-8;
    let flow = simple_flow(&domain, &unit_fluid(), &config, &gate).unwrap();
    let (a, b) = (4 * m, 6 * m);
    let gradient = (flow.mean_pressure(&domain, 0, a).unwrap()
        - flow.mean_pressure(&domain, 0, b).unwrap())
        / ((b - a) as f64 * dx);
    // Full side 2 = D_h: f Re = 2 (dp/dx) D_h^2 / (mu U).
    8.0 * gradient
}

#[test]
fn simplec_square_duct_friction_converges_to_shah_london() {
    // G1/G2: Shah & London (1978) Darcy f Re = 56.91 for the square duct.
    // Measured 53.749 (m = 4) and 56.069 (m = 8): error ratio 3.8, and the
    // Richardson value 56.842 is within 0.12 %.
    let coarse = quarter_square_duct(4);
    let fine = quarter_square_duct(8);
    let richardson = fine + (fine - coarse) / 3.0;
    eprintln!("square duct fRe: {coarse:.4} {fine:.4} richardson {richardson:.4}");
    let reference = 56.91;
    let ratio = (reference - coarse) / (reference - fine);
    assert!((3.0..5.0).contains(&ratio), "order ratio {ratio}");
    assert!((fine - reference).abs() < 0.02 * reference, "{fine}");
    assert!(
        (richardson - reference).abs() < 0.005 * reference,
        "{richardson}"
    );
}

#[test]
fn simplec_flow_drives_the_conjugate_duct_like_the_analytic_profile() {
    // The same aspect-0.5 duct and thermal problem as the LBM rung above:
    // the FV flux field is exactly divergence-free, carries the inlet flow,
    // develops the Shah-London profile and gives the same downstream Nusselt
    // number as the analytic developed profile.
    let gate = CancelGate::new();
    let (nx, ny, nz) = (24, 8, 16);
    let dx = 1e-3;
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1.0 / 0.7,
        kinematic_viscosity_m2_s: 1.0,
    };
    let dh = 4.0 * (ny * nz) as f64 * dx * dx / (2.0 * (ny + nz) as f64 * dx);
    let mean = 10.0 * fluid.kinematic_viscosity_m2_s / dh;
    let domain = VoxelDomain::new(nx, ny, nz, dx).unwrap();
    let mut config = SimpleConfig::new([
        FvBoundary::Inlet {
            velocity: [mean, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
    ]);
    config.tolerance = 1e-8;
    let flow = simple_flow(&domain, &fluid, &config, &gate).unwrap();
    let report = &flow.report;
    eprintln!("{report:?}");
    let nominal = mean * (ny * nz) as f64 * dx * dx;
    assert!((report.inflow_m3_s - nominal).abs() < 1e-12 * nominal);
    assert!((report.outflow_m3_s - nominal).abs() < 1e-7 * nominal);
    assert!(report.max_divergence_m3_s < 1e-7 * nominal);
    let (p_a, p_b) = (
        flow.mean_pressure(&domain, 0, 10).unwrap(),
        flow.mean_pressure(&domain, 0, 20).unwrap(),
    );
    let gradient = (p_a - p_b) / (10.0 * dx);
    let darcy =
        62.19 * fluid.density_kg_m3 * fluid.kinematic_viscosity_m2_s * mean / (2.0 * dh * dh);
    eprintln!("developed dp/dx: fv {gradient:.6e} Pa/m, Darcy fRe=62.19 {darcy:.6e} Pa/m");
    // Measured -2.98 %: the second-order discretization error with 8 cells
    // across the short side (cf. the square-duct rungs above).
    assert!(
        (gradient - darcy).abs() / darcy < 0.04,
        "{gradient} vs {darcy}"
    );
    let profile = duct_profile(ny, nz, dx);
    let station = 18;
    let mut worst = 0.0f64;
    for z in 0..nz {
        for y in 0..ny {
            let u = flow.velocity_m_s[domain.index(station, y, z)][0];
            worst = worst.max((u / mean - profile[z * ny + y]).abs());
        }
    }
    eprintln!("max |u_fv/U - w| at x={station}: {worst:.4}");
    assert!(worst < 0.03, "developed FV profile deviates by {worst}");
    let analytic = FlowField::from_face_velocity(&domain, OPEN_X, |axis, p| {
        if axis == 0 {
            let (y, z) = ((p[1] / dx) as usize, (p[2] / dx) as usize);
            mean * profile[z * ny + y]
        } else {
            0.0
        }
    })
    .unwrap();
    let (nu_fv, fv_report) = rect_duct_nusselt(&domain, &fluid, &flow.field, station, 1.0);
    let (nu_analytic, _) = rect_duct_nusselt(&domain, &fluid, &analytic, station, 1.0);
    eprintln!("local Nu_T at x={station}: fv {nu_fv:.4} analytic {nu_analytic:.4}");
    assert!(fv_report.balance < 1e-9, "{fv_report:?}");
    assert!(
        (nu_fv - nu_analytic).abs() / nu_analytic < 0.03,
        "{nu_fv} vs {nu_analytic}"
    );
}

#[test]
fn simplec_refusals_are_structured() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::new(6, 3, 3, 1.0).unwrap();
    let open = [
        FvBoundary::Inlet {
            velocity: [1.0, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
    ];
    let field_of = |config: &SimpleConfig| match simple_flow(&domain, &unit_fluid(), config, &gate)
    {
        Err(ChtError::InvalidInput { field, .. }) => field,
        other => panic!("expected an input refusal, got {other:?}"),
    };
    let mut outward = open;
    outward[0] = FvBoundary::Inlet {
        velocity: [-1.0, 0.0, 0.0],
    };
    assert_eq!(
        field_of(&SimpleConfig::new(outward)),
        "simple.inlet_velocity"
    );
    let mut piercing = open;
    piercing[2] = FvBoundary::Wall {
        velocity: [0.0, 0.5, 0.0],
    };
    assert_eq!(
        field_of(&SimpleConfig::new(piercing)),
        "simple.wall_velocity"
    );
    let mut relaxed = SimpleConfig::new(open);
    relaxed.velocity_relaxation = 1.0;
    assert_eq!(field_of(&relaxed), "simple.velocity_relaxation");
    // An exhausted budget is a refusal, not a silently unconverged field.
    let mut short = SimpleConfig::new(open);
    short.max_iterations = 1;
    assert!(matches!(
        simple_flow(&domain, &unit_fluid(), &short, &gate),
        Err(ChtError::FlowNotSteady { steps: 1, .. })
    ));
    let solid = VoxelDomain::from_fn(4, 4, 4, 1.0, |_| Voxel::Solid(0)).unwrap();
    assert!(matches!(
        simple_flow(&solid, &unit_fluid(), &SimpleConfig::new(open), &gate),
        Err(ChtError::InvalidDomain { .. })
    ));
    let tripped = CancelGate::new();
    tripped.request();
    assert_eq!(
        simple_flow(&domain, &unit_fluid(), &SimpleConfig::new(open), &tripped),
        Err(ChtError::Cancelled)
    );
}

#[test]
fn simplec_outlet_admits_undeveloped_outflow_at_one_fixed_point() {
    // G3 metamorphic: a block two cells upstream of the outlet sends a
    // recirculating, undeveloped stream through the outlet plane. The
    // ghost-pressure outlet keeps the discrete problem square, so SIMPLEC
    // converges (an extrapolated outlet stalls here) and the converged field
    // does not depend on the under-relaxation factor.
    let gate = CancelGate::new();
    let dx = 1e-3;
    let domain = VoxelDomain::from_fn(24, 10, 1, dx, |p| {
        let (x, y) = (p[0] / dx, p[1] / dx);
        if (18.0..20.0).contains(&x) && y < 6.0 {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    })
    .unwrap();
    let fluid = FluidProperties {
        kinematic_viscosity_m2_s: 1e-4,
        ..unit_fluid()
    };
    let solve = |alpha: f64| {
        let mut config = SimpleConfig::new([
            FvBoundary::Inlet {
                velocity: [0.5, 0.0, 0.0],
            },
            FvBoundary::Outlet,
            FvBoundary::wall(),
            FvBoundary::wall(),
            FvBoundary::Symmetry,
            FvBoundary::Symmetry,
        ]);
        config.velocity_relaxation = alpha;
        config.tolerance = 1e-10;
        simple_flow(&domain, &fluid, &config, &gate).unwrap()
    };
    let slow = solve(0.5);
    let fast = solve(0.8);
    eprintln!("{:?}\n{:?}", slow.report, fast.report);
    for flow in [&slow, &fast] {
        let r = &flow.report;
        assert!((r.outflow_m3_s - r.inflow_m3_s).abs() < 1e-12 * r.inflow_m3_s);
        assert!(r.max_divergence_m3_s < 1e-14 * r.inflow_m3_s);
    }
    // Reversed flow crosses the outlet plane: the outflow is undeveloped.
    let backflow = (0..10)
        .map(|y| slow.velocity_m_s[domain.index(23, y, 0)][0])
        .fold(f64::INFINITY, f64::min);
    eprintln!("min outlet-layer u {backflow:.4e}");
    let worst = (0..domain.cell_count())
        .map(|c| (slow.velocity_m_s[c][0] - fast.velocity_m_s[c][0]).abs())
        .fold(0.0, f64::max);
    eprintln!("relaxation 0.5 vs 0.8: max |du| {worst:.3e}");
    assert!(worst < 1e-7, "fixed point depends on relaxation: {worst}");
}

/// De Vahl Davis square cavity (hot x = 0, cold x = H, adiabatic y walls)
/// on n x n cells, one cell deep with symmetry in z, by FV-SIMPLEC
/// natural convection: the hot-wall mean Nusselt number.
fn fv_de_vahl_davis(
    n: usize,
    rayleigh: f64,
) -> (f64, fs_lbm::conjugate::FvNaturalConvectionReport) {
    let gate = CancelGate::new();
    let dx = 1.0 / n as f64;
    let alpha = 1e-2;
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: alpha,
        kinematic_viscosity_m2_s: 0.71 * alpha,
    };
    let g = 9.81;
    let beta = rayleigh * fluid.kinematic_viscosity_m2_s * alpha / g;
    let domain = VoxelDomain::new(n, n, 1, dx).unwrap();
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Temperature(BENCHMARK_BASE_K + 1.0);
    faces[1] = ThermalFace::Temperature(BENCHMARK_BASE_K);
    let mut flow = SimpleConfig::new([
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    flow.tolerance = 1e-7;
    let config = FvBuoyancyConfig::new([0.0, -g, 0.0], beta, BENCHMARK_BASE_K + 0.5, flow);
    let run = fv_natural_convection(
        &domain,
        &fluid,
        &[],
        &ThermalSetup::new(faces),
        &config,
        &gate,
    )
    .unwrap();
    assert!(run.energy.report.balance.relative_residual < 1e-9);
    // Hot-wall heat over the conduction heat k dT / H through the same wall.
    let heat: f64 = (0..n)
        .map(|y| 2.0 * dx * alpha * (BENCHMARK_BASE_K + 1.0 - run.energy.temperature[domain.index(0, y, 0)]))
        .sum();
    (heat / (alpha * dx), run.report)
}

#[test]
fn fv_natural_convection_cavity_matches_de_vahl_davis() {
    // G2: de Vahl Davis (1983) benchmark Nu = 1.118 (Ra 1e3), 2.243 (Ra 1e4).
    for (rayleigh, reference) in [(1e3, 1.118), (1e4, 2.243)] {
        let (nu, report) = fv_de_vahl_davis(32, rayleigh);
        eprintln!("FV de Vahl Davis Ra {rayleigh:e}: Nu {nu:.4} (ref {reference}) {report:?}");
        assert!(
            (nu - reference).abs() < 0.03 * reference,
            "Ra {rayleigh}: {nu} vs {reference}"
        );
    }
}

#[test]
fn g3_negative_expansion_reverses_cavity_buoyancy_and_zero_expansion_conducts() {
    // Heating a negative-expansion fluid makes it denser. Its hot wall must
    // drive downward flow under downward gravity, exactly like positive
    // expansion under reversed gravity. This exercises actual steady momentum
    // and heat coupling, not just the sign of a force helper.
    let n = 8;
    let domain = VoxelDomain::new(n, n, 1, 1.0 / n as f64).unwrap();
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1e-2,
        kinematic_viscosity_m2_s: 0.71e-2,
    };
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Temperature(301.0);
    faces[1] = ThermalFace::Temperature(300.0);
    let setup = ThermalSetup::new(faces);
    let mut flow = SimpleConfig::new([
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    flow.tolerance = 1e-8;
    let beta = 1e3 * fluid.kinematic_viscosity_m2_s * fluid.conductivity_w_m_k / 9.81;
    let run = |gravity, expansion| {
        let config = FvBuoyancyConfig::new([0.0, gravity, 0.0], expansion, 300.5, flow.clone());
        fv_natural_convection(&domain, &fluid, &[], &setup, &config, &CancelGate::new()).unwrap()
    };
    let negative = run(-9.81, -beta);
    let reversed_gravity = run(9.81, beta);
    assert_eq!(
        negative.flow.velocity_m_s,
        reversed_gravity.flow.velocity_m_s
    );
    assert_eq!(
        negative.energy.temperature,
        reversed_gravity.energy.temperature
    );
    assert!(negative.flow.velocity_m_s[domain.index(1, n / 2, 0)][1] < -1e-5);
    assert!(negative.energy.report.balance.relative_residual < 1e-9);

    let neutral = run(-9.81, 0.0);
    assert!(
        neutral
            .flow
            .velocity_m_s
            .iter()
            .flatten()
            .all(|u| u.abs() < 1e-12)
    );
    for y in 0..n {
        for x in 0..n {
            let expected = 301.0 - (x as f64 + 0.5) / n as f64;
            assert!((neutral.energy.temperature[domain.index(x, y, 0)] - expected).abs() < 1e-8);
        }
    }
}

#[test]
fn g3_radiation_cooled_natural_convection_needs_no_conductive_anchor() {
    // Two vertical conducting plates enclose a fluid gap. Only the left
    // plate generates heat; all thermal boundaries are insulated, while
    // the transparent enclosure lets radiation escape to 300 K surroundings.
    // The cold plate supplies a temperature gradient for buoyant circulation.
    let gate = CancelGate::new();
    let (n, dx) = (8, 0.125);
    let domain = VoxelDomain::from_fn(n, n, 1, dx, |p| {
        if p[0] < dx || p[0] > (n - 1) as f64 * dx {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    })
    .unwrap();
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1e-2,
        kinematic_viscosity_m2_s: 0.71e-2,
    };
    let solids = [SolidMaterial::new("plate", 10.0)];
    let power = 0.5;
    let mut setup = ThermalSetup::new([ThermalFace::Adiabatic; 6]);
    setup.add_uniform_power(&domain, power, |p| p[0] < dx);
    let mut flow = SimpleConfig::new([
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    flow.tolerance = 1e-8;
    let mut config = FvBuoyancyConfig::new([0.0, -9.81, 0.0], 0.0, 300.0, flow);
    config.temperature_tolerance = 1e-8;

    // Without radiation this really is an unanchored, heated Neumann problem.
    assert!(matches!(
        fv_natural_convection(&domain, &fluid, &solids, &setup, &config, &gate),
        Err(ChtError::InvalidInput {
            field: "thermal.faces",
            ..
        })
    ));

    for surface_exchange in [false, true] {
        let mut radiation = RadiationConfig::new(vec![0.9], [Some(300.0); 6]);
        radiation.surface_exchange = surface_exchange;
        radiation.patch_size = 1;
        radiation.tolerance = config.temperature_tolerance;
        // Radiation now shares the declared complete buoyancy pass budget.
        radiation.max_iterations = config.max_couplings;
        let (reference, _) = solve_energy_radiating(
            &domain,
            &fluid,
            &solids,
            &FlowField::quiescent(&domain),
            &setup,
            &config.energy,
            &radiation,
            &gate,
        )
        .unwrap();
        config.radiation = Some(radiation);
        let neutral =
            fv_natural_convection(&domain, &fluid, &solids, &setup, &config, &gate).unwrap();
        assert!(
            neutral
                .flow
                .velocity_m_s
                .iter()
                .flatten()
                .all(|u| u.abs() < 1e-12)
        );
        for (actual, expected) in neutral
            .energy
            .temperature
            .iter()
            .zip(&reference.temperature)
        {
            assert!((actual - expected).abs() < 1e-7, "{actual} vs {expected}");
        }
        assert!((neutral.report.radiated_w.unwrap() - power).abs() < 1e-7 * power);
    }

    // With expansion enabled, the same radiative heat path supports actual
    // natural convection: the hot side rises and the cold side descends.
    config.expansion_per_k = 1.0 / 300.0;
    let buoyant = fv_natural_convection(&domain, &fluid, &solids, &setup, &config, &gate).unwrap();
    assert!(buoyant.flow.velocity_m_s[domain.index(1, n / 2, 0)][1] > 1e-5);
    assert!(buoyant.flow.velocity_m_s[domain.index(n - 2, n / 2, 0)][1] < -1e-5);
    assert!(
        buoyant
            .energy
            .temperature
            .iter()
            .all(|t| (300.0..302.0).contains(t))
    );
    assert!((buoyant.report.radiated_w.unwrap() - power).abs() < 1e-7 * power);
    let balance = &buoyant.energy.report.balance;
    assert!(balance.boundary_outflow_w.abs() < 1e-12, "{balance:?}");
    assert!(
        (balance.sink_outflow_w - power).abs() < 1e-7 * power,
        "{balance:?}"
    );
    assert!(balance.relative_residual < 1e-9, "{balance:?}");
}

#[test]
fn g0_natural_convection_reports_the_accepted_projected_thermal_epoch() {
    // Deliberately leave a loose pressure correction after one SIMPLEC sweep.
    // The reported temperature change must describe the subsequently projected
    // field that the caller receives, not the discarded pre-projection solve.
    let gate = CancelGate::new();
    let n = 8;
    let domain = VoxelDomain::new(n, n, 1, 1.0 / n as f64).unwrap();
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1e-2,
        kinematic_viscosity_m2_s: 0.71e-2,
    };
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Temperature(301.0);
    faces[1] = ThermalFace::Temperature(300.0);
    let setup = ThermalSetup::new(faces);
    let mut flow = SimpleConfig::new([
        FvBoundary::wall(), FvBoundary::wall(),
        FvBoundary::wall(), FvBoundary::wall(),
        FvBoundary::Symmetry, FvBoundary::Symmetry,
    ]);
    flow.tolerance = 10.0;
    flow.pressure_tolerance = 0.5;
    let beta = 1e3 * fluid.kinematic_viscosity_m2_s * fluid.conductivity_w_m_k / 9.81;
    let mut config = FvBuoyancyConfig::new([0.0, -9.81, 0.0], beta, 300.5, flow);
    config.sweeps_per_coupling = 1;
    config.max_couplings = 1;
    config.temperature_tolerance = 10.0;
    let seed = solve_energy(
        &domain, &fluid, &[], &FlowField::quiescent(&domain),
        &setup, &config.energy, &gate,
    ).unwrap();
    let run = fv_natural_convection(
        &domain, &fluid, &[], &setup, &config, &gate,
    ).unwrap();
    assert_eq!(run.report.couplings, 1);
    let (lo, hi) = run.energy.temperature.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY),
        |(lo, hi), &t| (lo.min(t), hi.max(t)),
    );
    let actual_change = run.energy.temperature.iter().zip(&seed.temperature)
        .map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max)
        / (hi - lo);
    assert!(actual_change > 1e-6, "the convection perturbation must be resolved");
    assert!(
        (run.report.temperature_change - actual_change).abs() < 1e-12,
        "reported {} but returned projected pair changed by {actual_change}",
        run.report.temperature_change,
    );
    let replay = solve_energy(
        &domain, &fluid, &[], &run.flow.field, &setup, &config.energy, &gate,
    ).unwrap();
    assert_eq!(run.energy.temperature, replay.temperature);
    assert_eq!(
        run.report.physical_energy_residual_w,
        run.energy.report.balance.residual_w,
    );
    assert!(run.report.radiation_relative_power_defect.is_none());
}

#[test]
fn g1_natural_convection_requires_radiation_closure_with_loose_temperature_tolerance() {
    // The left plate generates heat and both plates radiate to 300 K.
    // No prescribed-temperature bath can conceal an unclosed radiation law.
    let gate = CancelGate::new();
    let (n, dx) = (4, 0.125);
    let domain = VoxelDomain::from_fn(n, n, 1, dx, |p| {
        if p[0] < dx || p[0] > (n - 1) as f64 * dx {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    }).unwrap();
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1e-2,
        kinematic_viscosity_m2_s: 0.71e-2,
    };
    let solids = [SolidMaterial::new("plate", 10.0)];
    let power = 500.0;
    let mut setup = ThermalSetup::new([ThermalFace::Adiabatic; 6]);
    setup.add_uniform_power(&domain, power, |p| p[0] < dx);
    let flow = SimpleConfig::new([
        FvBoundary::wall(), FvBoundary::wall(),
        FvBoundary::wall(), FvBoundary::wall(),
        FvBoundary::Symmetry, FvBoundary::Symmetry,
    ]);
    let mut config = FvBuoyancyConfig::new([0.0, -9.81, 0.0], 0.0, 300.0, flow);
    config.temperature_tolerance = 1e6;
    let mut radiation = RadiationConfig::new(vec![0.9], [Some(300.0); 6]);
    radiation.surface_exchange = false;
    radiation.rays_per_face = 64;
    radiation.tolerance = 1e-9;
    radiation.max_iterations = 50;
    config.radiation = Some(radiation.clone());
    config.max_couplings = 1;
    assert!(matches!(
        fv_natural_convection(&domain, &fluid, &solids, &setup, &config, &gate),
        Err(ChtError::SolverNotConverged {
            system: "natural convection radiation", iterations: 1, ..
        }),
    ));

    config.max_couplings = 50;
    let run = fv_natural_convection(
        &domain, &fluid, &solids, &setup, &config, &gate,
    ).unwrap();
    assert!(run.report.couplings > 1);
    assert!(run.report.temperature_change <= radiation.tolerance);
    assert!(run.report.radiation_relative_power_defect.unwrap() <= radiation.tolerance);
    // Re-evaluate the original nonlinear face law independently of the
    // converged tangent system and its stored energy-balance report.
    let faces = escape_factors(&domain, &solids, &radiation, &gate).unwrap();
    let emitted: f64 = faces.iter().map(|face| {
        face.emissivity * STEFAN_BOLTZMANN * face.escape * dx * dx
            * (run.energy.temperature[face.cell].powi(4) - face.surroundings_k.powi(4))
    }).sum();
    assert!((emitted - power).abs() < 1e-8 * power, "{emitted} vs {power}");
    assert!((run.report.radiated_w.unwrap() - emitted).abs() < 1e-10 * power);
    assert!(run.report.physical_energy_residual_w.abs() < 1e-8 * power);
    assert_eq!(
        run.report.physical_energy_residual_w,
        run.energy.report.balance.residual_w
            - run.report.radiation_net_outflow_correction_w.unwrap(),
    );

    // A larger flow budget cannot waive a caller's smaller radiation budget.
    config.radiation.as_mut().unwrap().max_iterations = 1;
    assert!(matches!(
        fv_natural_convection(&domain, &fluid, &solids, &setup, &config, &gate),
        Err(ChtError::SolverNotConverged {
            system: "natural convection radiation", iterations: 1, ..
        }),
    ));
}

/// Open vertical channel (chimney) between isothermal plates `n` cells
/// apart and `n * aspect` tall, open at the bottom and top: the induced
/// volume flow per unit depth over the Elenbaas fully developed limit
/// g beta dT b^3 / (12 nu) of the discrete stencil.
fn fv_chimney(n: usize, aspect: usize) -> (f64, f64, fs_lbm::conjugate::FvNaturalConvectionReport) {
    let gate = CancelGate::new();
    let dx = 1e-3;
    let b = n as f64 * dx;
    let fluid = FluidProperties {
        density_kg_m3: 1.0,
        specific_heat_j_kg_k: 1.0,
        conductivity_w_m_k: 1e-5,
        kinematic_viscosity_m2_s: 0.71e-5,
    };
    let alpha = fluid.conductivity_w_m_k;
    // Channel Rayleigh number on the gap: g beta dT b^3 / (nu alpha) = 20.
    let g = 9.81;
    let beta = 20.0 * fluid.kinematic_viscosity_m2_s * alpha / (g * b * b * b);
    let domain = VoxelDomain::new(n, n * aspect, 1, dx).unwrap();
    let mut thermal = [ThermalFace::Adiabatic; 6];
    thermal[0] = ThermalFace::Temperature(BENCHMARK_BASE_K + 1.0);
    thermal[1] = ThermalFace::Temperature(BENCHMARK_BASE_K + 1.0);
    thermal[2] = ThermalFace::Outflow {
        backflow_temperature: BENCHMARK_BASE_K,
    };
    thermal[3] = ThermalFace::Outflow {
        backflow_temperature: BENCHMARK_BASE_K,
    };
    let mut flow = SimpleConfig::new([
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::Outlet,
        FvBoundary::Outlet,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    flow.tolerance = 1e-8;
    let config = FvBuoyancyConfig::new([0.0, -g, 0.0], beta, BENCHMARK_BASE_K, flow);
    let run = fv_natural_convection(
        &domain,
        &fluid,
        &[],
        &ThermalSetup::new(thermal),
        &config,
        &gate,
    )
    .unwrap();
    let flow_report = &run.flow.report;
    // The exact discrete Poiseuille law of this stencil (see the plane
    // Poiseuille test) carries (n^2 + 2) / n^2 more flow at a given forcing.
    let n2 = (n * n) as f64;
    let limit =
        g * beta * 1.0 * b * b * b / (12.0 * fluid.kinematic_viscosity_m2_s) * dx * (n2 + 2.0) / n2;
    let q = flow_report.outflow_m3_s;
    // Energy: wall heat leaves as advection through the top opening.
    let balance = &run.energy.report.balance;
    assert!(balance.relative_residual < 1e-9, "{balance:?}");
    assert!((flow_report.outflow_m3_s - flow_report.inflow_m3_s).abs() < 1e-12 * q.max(1e-30));
    (q / limit, flow_report.max_divergence_m3_s / q, run.report)
}

#[test]
fn fv_open_chimney_approaches_the_elenbaas_developed_limit() {
    // G1/G2 for open-boundary buoyancy: at Ra_b = 20 the fluid reaches the
    // wall temperature within a few gaps, so the induced flow tends to the
    // fully developed limit g beta dT b^3 / (12 nu) from below as the
    // channel lengthens (the cool entrance region carries less buoyancy).
    // Measured 0.9795 (L/b = 10) and 0.9931 (L/b = 30) of the discrete
    // limit, which itself is 1.031 x the continuum limit at 8 cells.
    let (short, _, short_report) = fv_chimney(8, 10);
    let (long, divergence, long_report) = fv_chimney(8, 30);
    eprintln!(
        "chimney Q/Q_limit: L/b=10 {short:.4} L/b=30 {long:.4}\n{short_report:?}\n{long_report:?}"
    );
    assert!(divergence < 1e-10);
    assert!(short < long && long < 1.0, "{short} {long}");
    assert!(
        long > 0.98,
        "long channel far from the developed limit: {long}"
    );
}

/// Plug-flow channel along x (symmetry on y and z), `nx` cells long and 4
/// across, unit cells; the given x rules.
fn plug_channel(nx: usize, x_minus: FvBoundary) -> (VoxelDomain, SimpleConfig) {
    let domain = VoxelDomain::new(nx, 4, 1, 1.0).unwrap();
    let mut config = SimpleConfig::new([
        x_minus,
        FvBoundary::Outlet,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    config.tolerance = 1e-10;
    (domain, config)
}

fn full_plane(index: usize) -> FacePatch {
    FacePatch {
        axis: 0,
        index,
        lo: [0, 0, 0],
        hi: [0, 4, 1],
    }
}

#[test]
fn planar_resistance_jumps_the_pressure_by_half_rho_k_u_squared() {
    // Uniform flow through a grille of K = 4 (Idelchik's 50 % perforated
    // plate): the pressure is flat on both sides and drops by 1/2 rho K U^2
    // across the plane.
    let gate = CancelGate::new();
    let speed = 0.5;
    let (domain, mut config) = plug_channel(
        24,
        FvBoundary::Inlet {
            velocity: [speed, 0.0, 0.0],
        },
    );
    let k = FlowResistance::perforated_plate_loss(0.5).unwrap();
    assert!((k - 3.999396).abs() < 1e-6, "{k}");
    config.resistances.push(FlowResistance::Planar {
        patch: full_plane(12),
        loss_coefficient: k,
    });
    let flow = simple_flow(&domain, &unit_fluid(), &config, &gate).unwrap();
    let expected = 0.5 * k * speed * speed;
    let (up, down) = (
        flow.mean_pressure(&domain, 0, 11).unwrap(),
        flow.mean_pressure(&domain, 0, 12).unwrap(),
    );
    assert!(
        (up - down - expected).abs() < 1e-8 * expected,
        "{up} {down}"
    );
    assert!((flow.mean_pressure(&domain, 0, 0).unwrap() - up).abs() < 1e-8 * expected);
    assert!(down.abs() < 1e-8 * expected, "{down}");
    // Refusals: a boundary plane, a negative coefficient.
    for bad in [
        FlowResistance::Planar {
            patch: full_plane(0),
            loss_coefficient: 1.0,
        },
        FlowResistance::Planar {
            patch: full_plane(5),
            loss_coefficient: -1.0,
        },
    ] {
        let mut wrong = config.clone();
        wrong.resistances = vec![bad];
        assert!(matches!(
            simple_flow(&domain, &unit_fluid(), &wrong, &gate),
            Err(ChtError::InvalidInput { .. })
        ));
    }
}

#[test]
fn internal_fan_settles_where_its_curve_meets_the_grille() {
    // A channel open at both ends, an internal fan (linear curve: 10 Pa
    // shut-off, 8 m^3/s free delivery) blowing +x against a K = 6 grille:
    // the operating point solves p0 (1 - Q / Qmax) = 1/2 rho K (Q / A)^2.
    let gate = CancelGate::new();
    let (domain, mut config) = plug_channel(24, FvBoundary::Outlet);
    let (p0, q_max, k, area) = (10.0, 8.0, 6.0, 4.0);
    let curve = FanCurve::new(&[(0.0, p0), (q_max, 0.0)]).unwrap();
    config.internal_fans.push(InternalFan {
        patch: full_plane(8),
        blows_positive: true,
        curve,
    });
    config.resistances.push(FlowResistance::Planar {
        patch: full_plane(16),
        loss_coefficient: k,
    });
    let flow = simple_flow(&domain, &unit_fluid(), &config, &gate).unwrap();
    // (rho K / 2 A^2) Q^2 + (p0 / Qmax) Q - p0 = 0.
    let (qa, qb) = (0.5 * k / (area * area), p0 / q_max);
    let exact = (-qb + qb.mul_add(qb, 4.0 * qa * p0).sqrt()) / (2.0 * qa);
    let (q, rise) = flow.report.internal_fans[0];
    eprintln!(
        "internal fan: Q {q:.9} exact {exact:.9} rise {rise:.6} iterations {}",
        flow.report.iterations
    );
    assert!((q - exact).abs() < 1e-8 * exact, "{q} vs {exact}");
    assert!((rise - curve.pressure(q)).abs() < 1e-12);
    // Ambient at both openings; the fan raises, the grille drops.
    let p = |i| flow.mean_pressure(&domain, 0, i).unwrap();
    assert!(
        p(4).abs() < 1e-7 && p(20).abs() < 1e-7,
        "{} {}",
        p(4),
        p(20)
    );
    assert!((p(12) - rise).abs() < 1e-7 * rise);
    assert!((flow.report.inflow_m3_s - q).abs() < 1e-9 * q);
    // Reversing the fan reverses the flow with the same magnitude.
    let mut reversed = config.clone();
    reversed.internal_fans[0].blows_positive = false;
    let back = simple_flow(&domain, &unit_fluid(), &reversed, &gate).unwrap();
    let (q_back, _) = back.report.internal_fans[0];
    assert!((q_back - exact).abs() < 1e-8 * exact, "{q_back}");
    assert!(back.field.boundary_outflow(&domain, Face3::XMin) > 0.0);
    // A fan on solid-only faces refuses.
    let mut blocked = domain.clone();
    for y in 0..4 {
        blocked.set(8, y, 0, Voxel::Solid(0));
    }
    assert!(matches!(
        simple_flow(&blocked, &unit_fluid(), &config, &gate),
        Err(ChtError::InvalidInput {
            field: "simple.internal_fan.patch",
            ..
        })
    ));
}

#[test]
fn porous_block_follows_darcy_forchheimer() {
    // A 10-cell block across the channel: the pressure falls by
    // (mu U / kappa + rho C U^2 / 2) L between the cells bracketing it, and
    // is flat elsewhere.
    let gate = CancelGate::new();
    let speed = 0.4;
    let (domain, mut config) = plug_channel(
        30,
        FvBoundary::Inlet {
            velocity: [speed, 0.0, 0.0],
        },
    );
    let (kappa, c) = (2.0, 3.0);
    config.resistances.push(FlowResistance::Volume {
        lo: [10, 0, 0],
        hi: [20, 4, 1],
        permeability_m2: [kappa, f64::INFINITY, f64::INFINITY],
        inertial_per_m: [c, 0.0, 0.0],
    });
    let flow = simple_flow(&domain, &unit_fluid(), &config, &gate).unwrap();
    let expected = (speed / kappa + 0.5 * c * speed * speed) * 10.0;
    let drop =
        flow.mean_pressure(&domain, 0, 9).unwrap() - flow.mean_pressure(&domain, 0, 20).unwrap();
    assert!(
        (drop - expected).abs() < 1e-8 * expected,
        "{drop} vs {expected}"
    );
    assert!(flow.mean_pressure(&domain, 0, 25).unwrap().abs() < 1e-8 * expected);
    let mut wrong = config.clone();
    wrong.resistances = vec![FlowResistance::Volume {
        lo: [10, 0, 0],
        hi: [20, 4, 1],
        permeability_m2: [0.0, 1.0, 1.0],
        inertial_per_m: [0.0; 3],
    }];
    assert!(matches!(
        simple_flow(&domain, &unit_fluid(), &wrong, &gate),
        Err(ChtError::InvalidInput { .. })
    ));
}

/// Smoothly started channel (walls at y, symmetry at z), 32 x 8 cells of
/// 1/8, unit fluid, inlet `U(t) = 1 - exp(-t / 0.05)`, marched for `steps`
/// steps of `t_end / steps`.
fn started_channel(scheme: TimeScheme, steps: usize, t_end: f64) -> UnsteadyFlow {
    let gate = CancelGate::new();
    let domain = VoxelDomain::new(32, 8, 1, 1.0 / 8.0).unwrap();
    let mut config = SimpleConfig::new([
        FvBoundary::Inlet {
            velocity: [1.0, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    config.scheme = ConvectionScheme::PowerLaw;
    let mut unsteady = UnsteadyConfig::new(t_end / steps as f64, steps);
    unsteady.scheme = scheme;
    unsteady.inner_tolerance = 1e-10;
    unsteady.inner_iterations = 400;
    unsteady.probe = Some(domain.index(16, 4, 0));
    simple_unsteady(
        &domain,
        &unit_fluid(),
        &config,
        &unsteady,
        |t| 1.0 - (-t / 0.05).exp(),
        &gate,
    )
    .unwrap()
}

#[test]
fn unsteady_bdf2_is_second_order_and_settles_to_the_steady_flow() {
    // G1 temporal order on a smoothly started channel: the probe velocity at
    // t = 0.05 viscous times against a 256-step BDF2 reference. Measured
    // errors halve (backward Euler) and quarter (BDF2) per halved step.
    let probe = |scheme, steps| {
        started_channel(scheme, steps, 0.05)
            .records
            .last()
            .unwrap()
            .probe_velocity_m_s[0]
    };
    let reference = probe(TimeScheme::Bdf2, 256);
    for (scheme, coarse, expected) in [
        (TimeScheme::Bdf2, 32, 2.0),
        (TimeScheme::BackwardEuler, 32, 1.0),
    ] {
        let (a, b) = (
            (probe(scheme, coarse) - reference).abs(),
            (probe(scheme, 2 * coarse) - reference).abs(),
        );
        let order = (a / b).log2();
        eprintln!("{scheme:?}: errors {a:.3e} {b:.3e}, observed order {order:.3}");
        assert!((order - expected).abs() < 0.25, "{scheme:?} order {order}");
    }
    // Steady limit: 40 steps of one viscous time.
    let long = started_channel(TimeScheme::Bdf2, 40, 40.0);
    let gate = CancelGate::new();
    let domain = VoxelDomain::new(32, 8, 1, 1.0 / 8.0).unwrap();
    let mut config = SimpleConfig::new([
        FvBoundary::Inlet {
            velocity: [1.0, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    config.tolerance = 1e-10;
    let steady = simple_flow(&domain, &unit_fluid(), &config, &gate).unwrap();
    let worst = long
        .flow
        .velocity_m_s
        .iter()
        .zip(&steady.velocity_m_s)
        .fold(0.0f64, |m, (a, b)| {
            m.max((a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
        });
    eprintln!("steady limit: largest velocity difference {worst:.3e}");
    assert!(worst < 1e-7, "{worst}");
    // The second half of the march averages to (nearly) the steady flow.
    assert_eq!(long.averaged_steps, 20);
}

#[test]
fn march_conjugate_on_a_plug_flow_reproduces_march_energy() {
    // Symmetry sides make the started flow an exact plug from the first
    // step, so the coupled march must match the frozen-flow march on that
    // plug flow step by step (air heated volumetrically mid-channel).
    let gate = CancelGate::new();
    let dx = 1e-3;
    let domain = VoxelDomain::new(16, 4, 1, dx).unwrap();
    let solids: [SolidMaterial; 0] = [];
    let fluid = FluidProperties::dry_air_300k();
    let config = SimpleConfig::new([
        FvBoundary::Inlet {
            velocity: [0.2, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Inflow { temperature: 300.0 };
    faces[1] = ThermalFace::Outflow {
        backflow_temperature: 300.0,
    };
    let mut setup = ThermalSetup::new(faces);
    setup.add_uniform_power(&domain, 0.05, |p| p[0] > 6e-3 && p[0] < 8e-3 && p[1] < 1e-3);
    let mut unsteady = UnsteadyConfig::new(0.05, 10);
    unsteady.inner_tolerance = 1e-10;
    let initial = vec![300.0; domain.cell_count()];
    let coupled = march_conjugate(
        &domain,
        &fluid,
        &solids,
        &setup,
        &config,
        &unsteady,
        None,
        &initial,
        |_| 1.0,
        |_| 1.0,
        &EnergyConfig::default(),
        None,
        &gate,
    )
    .unwrap();
    let mut steady_config = config.clone();
    steady_config.tolerance = 1e-10;
    let steady = simple_flow(&domain, &fluid, &steady_config, &gate).unwrap();
    let frozen = march_energy(
        &domain,
        &fluid,
        &solids,
        &steady.field,
        &setup,
        &initial,
        |_| 1.0,
        &TransientConfig {
            time_step_s: 0.05,
            steps: 10,
            energy: EnergyConfig::default(),
        },
        None,
        &gate,
    )
    .unwrap();
    let worst = coupled
        .temperature
        .iter()
        .zip(&frozen.temperature)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("coupled vs frozen march: {worst:.3e} K");
    assert!(worst < 1e-6, "{worst}");
    for (a, b) in coupled.energy_records.iter().zip(&frozen.records) {
        assert!((a.max_temperature_k - b.max_temperature_k).abs() < 1e-6);
        assert!(
            a.closure_j.abs() < 1e-9 * a.source_j.abs().max(1e-12),
            "{a:?}"
        );
    }
    // A face fan refuses the unsteady march.
    let mut fanned = config.clone();
    fanned.fan = Some(FanInlet {
        face: Face3::XMin,
        curve: FanCurve::new(&[(0.0, 1.0), (1e-5, 0.0)]).unwrap(),
    });
    assert!(matches!(
        simple_unsteady(&domain, &fluid, &fanned, &unsteady, |_| 1.0, &gate),
        Err(ChtError::InvalidInput {
            field: "simple.fan",
            ..
        })
    ));
}

#[test]
fn simplec_fan_inlet_settles_at_the_fan_and_system_curve_intersection() {
    // A channel driven by a linear fan curve (3 Pa shut-off, free delivery
    // at 2.5e-3 m^3/s) from ambient, operating mid-curve: the solved operating
    // point lies on the fan curve, and a fixed-velocity solve at the solved
    // flow reproduces the same inlet-layer pressure, so it is the
    // intersection with the channel's own system curve.
    let gate = CancelGate::new();
    let n = 8;
    let dx = 1.0 / n as f64;
    let domain = VoxelDomain::new(6 * n, n, 1, dx).unwrap();
    let faces = [
        FvBoundary::Inlet {
            velocity: [0.1, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::wall(),
        FvBoundary::wall(),
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ];
    let curve = FanCurve::new(&[(0.0, 3.0), (2.5e-3, 0.0)]).unwrap();
    let mut config = SimpleConfig::new(faces);
    config.tolerance = 1e-9;
    config.fan = Some(FanInlet {
        face: Face3::XMin,
        curve,
    });
    let fan_run = simple_flow(&domain, &unit_fluid(), &config, &gate).unwrap();
    let (flow, pressure, residual) = fan_run.report.fan.unwrap();
    let inlet_layer = fan_run.mean_pressure(&domain, 0, 0).unwrap();
    eprintln!(
        "fan: Q {flow:.6e} dp {pressure:.6} inlet layer {inlet_layer:.6} residual {residual:.2e} iterations {}",
        fan_run.report.iterations
    );
    assert!(residual < 1e-9);
    assert!((pressure - curve.pressure(flow)).abs() < 1e-12);
    assert!((inlet_layer - pressure).abs() < 1e-8 * pressure);
    assert!((fan_run.report.inflow_m3_s - flow).abs() < 1e-12 * flow);
    // The same channel at the solved flow, prescribed: same inlet pressure.
    let speed = flow / (n as f64 * dx * dx);
    let mut fixed = SimpleConfig::new(faces);
    fixed.faces[0] = FvBoundary::Inlet {
        velocity: [speed, 0.0, 0.0],
    };
    fixed.tolerance = 1e-9;
    let fixed_run = simple_flow(&domain, &unit_fluid(), &fixed, &gate).unwrap();
    let system = fixed_run.mean_pressure(&domain, 0, 0).unwrap();
    eprintln!("system curve at the solved flow: {system:.6} Pa");
    assert!(
        (system - pressure).abs() < 1e-6 * pressure,
        "{system} vs {pressure}"
    );
    // A non-inlet fan face refuses.
    let mut wrong = config;
    wrong.fan = Some(FanInlet {
        face: Face3::XMax,
        curve,
    });
    assert!(matches!(
        simple_flow(&domain, &unit_fluid(), &wrong, &gate),
        Err(ChtError::InvalidInput {
            field: "simple.fan",
            ..
        })
    ));
    assert!(FanCurve::new(&[(0.0, 10.0), (1.0, 20.0)]).is_err());
}

/// Steady conduction along `axis` through a 12-cell bar between faces held
/// one kelvin apart (other faces adiabatic): heat rate and normalized profile.
fn bar_heat(
    solids: &[SolidMaterial],
    material_of: impl Fn(usize) -> u16,
    axis: usize,
    contacts: Vec<ContactResistance>,
) -> (f64, Vec<f64>) {
    let gate = CancelGate::new();
    let dx = 1e-3;
    let mut dims = [2, 2, 2];
    dims[axis] = 12;
    let domain = VoxelDomain::from_fn(dims[0], dims[1], dims[2], dx, |p| {
        Voxel::Solid(material_of((p[axis] / dx) as usize))
    })
    .unwrap();
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[2 * axis] = ThermalFace::Temperature(BENCHMARK_BASE_K + 1.0);
    faces[2 * axis + 1] = ThermalFace::Temperature(BENCHMARK_BASE_K);
    let mut setup = ThermalSetup::new(faces);
    setup.contacts = contacts;
    let solution = solve_energy(
        &domain,
        &unit_fluid(),
        solids,
        &FlowField::quiescent(&domain),
        &setup,
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap();
    let heat = solution.report.balance.boundary_outflow_w;
    let profile = (0..12)
        .map(|i| {
            let mut at = [0usize; 3];
            at[axis] = i;
            solution.temperature[domain.index(at[0], at[1], at[2])] - BENCHMARK_BASE_K
        })
        .collect();
    (heat, profile)
}

#[test]
fn orthotropic_conductivity_and_contact_resistance_are_exact_in_series() {
    // G1: piecewise-constant conductivity and interface resistances are
    // exact series resistances in this finite-volume operator, so a bar's
    // heat rate is the closed form to round-off.
    let dx = 1e-3;
    // A laminate with k = (30, 30, 0.3) in series with an isotropic k = 3
    // solid, six cells each: the interface temperature depends on the
    // laminate's conductivity ALONG the bar, in-plane (x) or through the
    // board (z).
    let half = 6.0 * dx;
    let stack = [
        SolidMaterial::new("pcb", 1.0).with_orthotropic([30.0, 30.0, 0.3]),
        SolidMaterial::new("iso", 3.0),
    ];
    for (axis, k_axis) in [(0usize, 30.0), (2, 0.3)] {
        let (heat, profile) = bar_heat(&stack, |i| u16::from(i >= 6), axis, Vec::new());
        assert!(heat.abs() < 1e-12, "net heat must vanish: {heat}");
        let q = 1.0 / (half / k_axis + half / 3.0);
        for (i, t) in profile.iter().enumerate() {
            let x = (i as f64 + 0.5) * dx;
            let r = if i < 6 {
                x / k_axis
            } else {
                half / k_axis + (x - half) / 3.0
            };
            assert!(
                (t - (1.0 - q * r)).abs() < 1e-9,
                "axis {axis} cell {i}: {t}"
            );
        }
    }
    // Two materials (k 10 | k 2, six cells each) with a 1e-4 m^2K/W joint.
    let pair = [SolidMaterial::new("a", 10.0), SolidMaterial::new("b", 2.0)];
    let split = |i: usize| u16::from(i >= 6);
    let resistance = 1e-4;
    let (_, profile) = bar_heat(
        &pair,
        split,
        0,
        vec![ContactResistance {
            materials: (0, 1),
            resistance_m2_k_w: resistance,
        }],
    );
    let total = half / 10.0 + resistance + half / 2.0;
    let q = 1.0 / total; // W/m^2
    // Cell centres: T(x) on each side of the joint is linear in the series
    // resistance from the hot face.
    for (i, t) in profile.iter().enumerate() {
        let x = (i as f64 + 0.5) * dx;
        let r = if i < 6 {
            x / 10.0
        } else {
            half / 10.0 + resistance + (x - half) / 2.0
        };
        let exact = 1.0 - q * r;
        assert!((t - exact).abs() < 1e-9, "cell {i}: {t} vs {exact}");
    }
    // The joint's temperature step is q R'' (cells 5 | 6 straddle it).
    let jump = (profile[5] - profile[6]) - q * (0.5 * dx / 10.0 + 0.5 * dx / 2.0);
    assert!(
        (jump - q * resistance).abs() < 1e-9,
        "{jump} vs {}",
        q * resistance
    );
}

#[test]
fn exposed_plate_radiates_by_the_stefan_boltzmann_law() {
    // A slab filling the floor of a box whose other five faces are
    // surroundings at 300 K sees them with escape factor exactly one, so
    // with air made non-conducting its steady temperature is
    // (P / (eps sigma A) + T_amb^4)^(1/4) in closed form.
    let gate = CancelGate::new();
    let (n, dx) = (6usize, 1e-2);
    let domain = VoxelDomain::from_fn(n, n, n, dx, |p| {
        if p[2] < dx {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    })
    .unwrap();
    let fluid = FluidProperties {
        conductivity_w_m_k: 1e-12,
        ..unit_fluid()
    };
    let solids = [SolidMaterial::new("plate", 200.0)];
    // Only the top face anchors the (non-conducting) air; the plate's edges
    // touch the side faces, which must not conduct its heat away.
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[5] = ThermalFace::Temperature(300.0);
    let mut setup = ThermalSetup::new(faces);
    let power = 5.0;
    setup.add_uniform_power(&domain, power, |p| p[2] < dx);
    let mut surroundings = [Some(300.0); 6];
    surroundings[4] = None;
    let radiation = RadiationConfig::new(vec![0.9], surroundings);
    let exposed = escape_factors(&domain, &solids, &radiation, &gate).unwrap();
    assert_eq!(exposed.len(), n * n);
    assert!(
        exposed
            .iter()
            .all(|f| f.escape == 1.0 && f.surroundings_k == 300.0)
    );
    let (solution, report) = solve_energy_radiating(
        &domain,
        &fluid,
        &solids,
        &FlowField::quiescent(&domain),
        &setup,
        &EnergyConfig::default(),
        &radiation,
        &gate,
    )
    .unwrap();
    let area = (n * n) as f64 * dx * dx;
    let exact = (power / (0.9 * STEFAN_BOLTZMANN * area) + 300f64.powi(4)).powf(0.25);
    let plate = solution.temperature[domain.index(2, 3, 0)];
    eprintln!("plate {plate:.9} K exact {exact:.9} K, {report:?}");
    assert!((plate - exact).abs() < 1e-6, "{plate} vs {exact}");
    assert!((report.radiated_w - power).abs() < 1e-6 * power);
    assert!(solution.report.balance.relative_residual < 1e-9);
    assert!((solution.report.balance.sink_outflow_w - power).abs() < 1e-6 * power);
}

/// Independent scalar oracle: bracket the unique root of the monotone
/// backward-Euler energy equation between the old and steady temperatures.
fn radiating_plate_backward_euler(
    previous: f64,
    dt: f64,
    capacity: f64,
    power: f64,
    k4: f64,
    ambient: f64,
) -> f64 {
    let steady = (power / k4 + ambient.powi(4)).powf(0.25);
    let (mut lo, mut hi) = (previous.min(steady), previous.max(steady));
    for _ in 0..80 {
        let t = 0.5 * (lo + hi);
        let residual = capacity * (t - previous)
            - dt * (power - k4 * (t.powi(4) - ambient.powi(4)));
        if residual > 0.0 {
            hi = t;
        } else {
            lo = t;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn radiating_plate_march_matches_nonlinear_backward_euler() {
    // The exposed plate of the Stefan-Boltzmann test, now with heat
    // capacity, marched from the surroundings' temperature. Uniform power,
    // uniform emission and adiabatic edges keep the plate exactly
    // isothermal, so the march is the scalar ODE
    // C dT/dt = P - eps sigma A (T^4 - T_amb^4). Each backward-Euler
    // endpoint is independently bracketed by bisection of the full T^4
    // law. The march matches this discrete oracle, converges to the ODE
    // at first order, and settles at the closed-form steady temperature.
    let gate = CancelGate::new();
    let (n, dx) = (6usize, 1e-2);
    let domain = VoxelDomain::from_fn(n, n, n, dx, |p| {
        if p[2] < dx {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    })
    .unwrap();
    let fluid = FluidProperties {
        conductivity_w_m_k: 1e-12,
        ..unit_fluid()
    };
    let rho_c = 2.4e6;
    let solids = [SolidMaterial::new("plate", 200.0).with_heat_capacity(rho_c)];
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[5] = ThermalFace::Temperature(300.0);
    let mut setup = ThermalSetup::new(faces);
    let power = 5.0;
    setup.add_uniform_power(&domain, power, |p| p[2] < dx);
    let mut surroundings = [Some(300.0); 6];
    surroundings[4] = None;
    let radiation = RadiationConfig::new(vec![0.9], surroundings);
    let area = (n * n) as f64 * dx * dx;
    let capacity = rho_c * area * dx;
    let k4 = 0.9 * STEFAN_BOLTZMANN * area;
    let q = |t: f64| k4 * (t.powi(4) - 300f64.powi(4));
    let plate = domain.index(2, 3, 0);
    let run = |dt: f64, steps: usize| {
        march_energy(
            &domain,
            &fluid,
            &solids,
            &FlowField::quiescent(&domain),
            &setup,
            &vec![300.0; domain.cell_count()],
            |_| 1.0,
            &TransientConfig {
                time_step_s: dt,
                steps,
                energy: EnergyConfig::default(),
            },
            Some(&radiation),
            &gate,
        )
        .unwrap()
    };
    // One linearized time constant at the steady state is ~1800 s.
    let t_end = 1800.0;
    let rk4 = {
        let (mut t, h) = (300.0f64, 0.5);
        let f = |t: f64| (power - q(t)) / capacity;
        for _ in 0..(t_end / h) as usize {
            let k1 = f(t);
            let k2 = f(t + 0.5 * h * k1);
            let k3 = f(t + 0.5 * h * k2);
            let k4 = f(h.mul_add(k3, t));
            t += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        t
    };
    let mut errors = Vec::new();
    for steps in [15usize, 30] {
        let dt = t_end / steps as f64;
        let march = run(dt, steps);
        let mut recursion = 300.0f64;
        for record in &march.records {
            recursion = radiating_plate_backward_euler(recursion, dt, capacity, power, k4, 300.0);
            assert!(
                record.closure_j.abs() < 1e-8 * record.source_j,
                "closure {} J of {} J",
                record.closure_j,
                record.source_j
            );
        }
        let marched = march.temperature[plate];
        let last = march.records.last().unwrap();
        eprintln!(
            "dt {dt}: plate {marched:.9} K, recursion {recursion:.9} K, ODE {rk4:.9} K, radiated {:.6} W",
            last.radiated_w
        );
        assert!(
            (marched - recursion).abs() < 1e-7,
            "{marched} vs {recursion}"
        );
        assert!((last.radiated_w - q(marched)).abs() < 1e-9 * power);
        errors.push((marched - rk4).abs());
    }
    let ratio = errors[0] / errors[1];
    eprintln!("time errors {errors:?}, ratio {ratio:.4}");
    assert!((ratio - 2.0).abs() < 0.15, "first-order ratio {ratio}");
    // Long steps are stable and settle at the closed-form steady state.
    let settled = run(600.0, 200);
    let exact = (power / k4 + 300f64.powi(4)).powf(0.25);
    let last = settled.records.last().unwrap();
    eprintln!(
        "settled {:.9} K, exact {exact:.9} K, radiated {} W",
        settled.temperature[plate], last.radiated_w
    );
    assert!((settled.temperature[plate] - exact).abs() < 1e-5);
    assert!((last.radiated_w - power).abs() < 1e-6 * power);
}

#[test]
fn radiating_plate_large_steps_follow_the_physical_heating_and_cooling_law() {
    let gate = CancelGate::new();
    let (n, dx) = (3usize, 1e-2);
    let domain = VoxelDomain::from_fn(n, n, n, dx, |p| {
        if p[2] < dx { Voxel::Solid(0) } else { Voxel::Fluid }
    }).unwrap();
    let fluid = FluidProperties { conductivity_w_m_k: 1e-12, ..unit_fluid() };
    let rho_c = 2.4e6;
    let solids = [SolidMaterial::new("plate", 200.0).with_heat_capacity(rho_c)];
    let area = (n * n) as f64 * dx * dx;
    let capacity = rho_c * area * dx;
    let k4 = 0.9 * STEFAN_BOLTZMANN * area;
    let dt = 10_000.0;
    let plate = domain.index(1, 1, 0);
    let mut surroundings = [Some(300.0); 6];
    surroundings[4] = None;
    for surface_exchange in [false, true] {
        let mut radiation = RadiationConfig::new(vec![0.9], surroundings);
        radiation.surface_exchange = surface_exchange;
        for (initial_k, power) in [(300.0, 5.0), (900.0, 0.0)] {
            let mut faces = [ThermalFace::Adiabatic; 6];
            faces[5] = ThermalFace::Temperature(300.0);
            let mut setup = ThermalSetup::new(faces);
            setup.add_uniform_power(&domain, power, |p| p[2] < dx);
            let initial = vec![initial_k; domain.cell_count()];
            let config = TransientConfig {
                time_step_s: dt, steps: 1, energy: EnergyConfig::default(),
            };
            let march = march_energy(
                &domain, &fluid, &solids, &FlowField::quiescent(&domain),
                &setup, &initial, |_| 1.0, &config, Some(&radiation), &gate,
            ).unwrap();
            let expected = radiating_plate_backward_euler(initial_k, dt, capacity, power, k4, 300.0);
            let actual = march.temperature[plate];
            let q = k4 * (actual.powi(4) - 300f64.powi(4));
            let record = &march.records[0];
            assert!(
                (actual - expected).abs() < 2e-7,
                "exchange={surface_exchange}, initial={initial_k}: {actual} vs {expected}"
            );
            assert!((record.radiated_w - q).abs() < 1e-8);
            assert!((record.boundary_outflow_j - dt * q).abs() < 1e-5);
            assert!(record.closure_j.abs() < 1e-5, "{record:?}");
            assert!(actual >= 300.0);
            if power == 0.0 { assert!(actual < initial_k); }
            if surface_exchange && power > 0.0 {
                // A zero-velocity coupled march must use the same endpoint
                // radiation solve as the frozen-flow entry point.
                let coupled = march_conjugate(
                    &domain, &fluid, &solids, &setup,
                    &SimpleConfig::new([FvBoundary::wall(); 6]),
                    &UnsteadyConfig::new(dt, 1), None, &initial,
                    |_| 1.0, |_| 1.0, &EnergyConfig::default(), Some(&radiation), &gate,
                ).unwrap();
                assert!((coupled.temperature[plate] - expected).abs() < 2e-7);
                assert!(coupled.energy_records[0].closure_j.abs() < 1e-5);
                let mut insufficient = radiation.clone();
                insufficient.max_iterations = 1;
                let refused = march_energy(
                    &domain, &fluid, &solids, &FlowField::quiescent(&domain),
                    &setup, &initial, |_| 1.0, &config, Some(&insufficient), &gate,
                );
                assert!(matches!(refused, Err(ChtError::SolverNotConverged {
                    system: "transient radiation", iterations: 1, ..
                })));
            }
        }
    }
}

#[test]
fn radiating_sealed_transient_conserves_stored_heat() {
    // Two plates exchange heat across a sealed vacuum-like gap. There is
    // no external sink or source: all lost hot-plate energy must appear
    // in the other cells even on a step with substantial radiative cooling.
    let gate = CancelGate::new();
    let (n, dx) = (4usize, 1e-2);
    let domain = VoxelDomain::from_fn(n, n, n, dx, |p| {
        if p[2] < dx { Voxel::Solid(0) }
        else if p[2] > (n - 1) as f64 * dx { Voxel::Solid(1) }
        else { Voxel::Fluid }
    }).unwrap();
    let fluid = FluidProperties { conductivity_w_m_k: 1e-12, ..unit_fluid() };
    let solids = [
        SolidMaterial::new("hot", 1e3).with_heat_capacity(1e4),
        SolidMaterial::new("cold", 1e3).with_heat_capacity(2e4),
    ];
    let initial: Vec<f64> = (0..domain.cell_count())
        .map(|cell| if domain.coords(cell)[2] == 0 { 800.0 } else { 300.0 })
        .collect();
    let mut radiation = RadiationConfig::new(vec![0.8, 0.6], [None; 6]);
    radiation.rays_per_face = 128;
    let march = march_energy(
        &domain, &fluid, &solids, &FlowField::quiescent(&domain),
        &ThermalSetup::new([ThermalFace::Adiabatic; 6]), &initial, |_| 1.0,
        &TransientConfig { time_step_s: 0.2, steps: 4, energy: EnergyConfig::default() },
        Some(&radiation), &gate,
    ).unwrap();
    let mut stored = 0.0;
    for (cell, (&before, &after)) in initial.iter().zip(&march.temperature).enumerate() {
        let rho_c = match domain.voxel_at(cell) {
            Voxel::Fluid => fluid.volumetric_heat_capacity(),
            Voxel::Solid(material) => solids[usize::from(material)]
                .volumetric_heat_capacity_j_m3_k.unwrap(),
        };
        stored += rho_c * domain.volume(cell) * (after - before);
        assert!((300.0 - 1e-8..=800.0 + 1e-8).contains(&after), "{cell}: {after}");
    }
    assert!(stored.abs() < 1e-7, "sealed enclosure changed energy by {stored} J");
    assert!(march.temperature[domain.index(1, 1, 0)] < 790.0);
    assert!(march.temperature[domain.index(1, 1, n - 1)] > 310.0);
    for record in &march.records {
        assert!(record.radiated_w.abs() < 1e-12, "{record:?}");
        assert!(record.stored_energy_change_j.abs() < 1e-7, "{record:?}");
        assert!(record.boundary_outflow_j.abs() < 1e-7, "{record:?}");
        assert!(record.closure_j.abs() < 1e-7, "{record:?}");
    }
}

#[test]
fn radiating_fixed_temperature_reservoir_supplies_the_prescribed_storage_jump() {
    let gate = CancelGate::new();
    let dx = 1e-2;
    let domain = VoxelDomain::from_fn(1, 1, 2, dx, |p| {
        if p[2] < dx { Voxel::Solid(0) } else { Voxel::Fluid }
    }).unwrap();
    let fluid = FluidProperties { conductivity_w_m_k: 1e-12, ..unit_fluid() };
    let rho_c = 2.4e6;
    let solids = [SolidMaterial::new("held plate", 200.0).with_heat_capacity(rho_c)];
    let mut setup = ThermalSetup::new([ThermalFace::Adiabatic; 6]);
    let held = domain.index(0, 0, 0);
    // The energy solver permits repeated declarations: the last wins.
    // Their storage contribution must still be counted only once.
    setup.fixed_temperature = vec![(held, 400.0), (held, 450.0)];
    let mut surroundings = [Some(300.0); 6];
    surroundings[4] = None;
    let radiation = RadiationConfig::new(vec![0.9], surroundings);
    for with_radiation in [false, true] {
        for initial_k in [300.0, 700.0] {
            let march = march_energy(
                &domain, &fluid, &solids, &FlowField::quiescent(&domain),
                &setup, &vec![initial_k; domain.cell_count()], |_| 1.0,
                &TransientConfig { time_step_s: 10.0, steps: 1, energy: EnergyConfig::default() },
                with_radiation.then_some(&radiation), &gate,
            ).unwrap();
            let record = &march.records[0];
            let fixed_storage = rho_c * domain.volume(held) * (450.0 - initial_k);
            assert_eq!(march.temperature[held], 450.0);
            assert!((record.stored_energy_change_j - fixed_storage).abs() < 1e-6);
            assert!((record.boundary_outflow_j + fixed_storage).abs() < 1e-6);
            assert!(record.closure_j.abs() < 1e-7, "{record:?}");
            if with_radiation {
                let q = 0.9 * STEFAN_BOLTZMANN * dx * dx * (450f64.powi(4) - 300f64.powi(4));
                assert!((record.radiated_w - q).abs() < 1e-10);
            } else { assert_eq!(record.radiated_w, 0.0); }
        }
    }
}


#[test]
fn transient_insulated_heating_uses_storage_as_its_temperature_anchor() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::new(1, 1, 1, 0.01).unwrap();
    let fluid = FluidProperties {
        density_kg_m3: 2.0,
        specific_heat_j_kg_k: 500.0,
        conductivity_w_m_k: 0.1,
        kinematic_viscosity_m2_s: 1e-5,
    };
    let mut setup = ThermalSetup::new([ThermalFace::Adiabatic; 6]);
    setup.power_w = vec![0.25];
    let dt = 0.2;
    let steps = 4;
    let run = march_energy(
        &domain, &fluid, &[], &FlowField::quiescent(&domain), &setup,
        &[300.0], |_| 1.0,
        &TransientConfig { time_step_s: dt, steps, energy: EnergyConfig::default() },
        None, &gate,
    ).unwrap();
    let capacity = fluid.volumetric_heat_capacity() * domain.volume(0);
    let expected = 300.0 + setup.power_w[0] * dt * steps as f64 / capacity;
    assert!((run.temperature[0] - expected).abs() < 1e-10);
    for record in &run.records {
        assert!((record.stored_energy_change_j - setup.power_w[0] * dt).abs() < 1e-12);
        assert!(record.boundary_outflow_j.abs() < 1e-12);
        assert!(record.closure_j.abs() < 1e-12);
    }
    assert!(matches!(
        solve_energy(&domain, &fluid, &[], &FlowField::quiescent(&domain),
            &setup, &EnergyConfig::default(), &gate),
        Err(ChtError::InvalidInput { field: "thermal.faces", .. })
    ));
}

/// A 10 mm bar of `n` conductor cells (1 mm^2 section, `rho_0` 1e-6 ohm m, k 10)
/// between two one-cell copper electrodes (k 1e9: the bar ends sit at the
/// 300 K held on the domain's x faces), with `drive` on the x- electrode
/// and 0 V on the x+ one.
fn joule_bar(
    n: usize,
    alpha: f64,
    drive: ElectrodeDrive,
) -> Result<
    (
        VoxelDomain,
        EnergySolution,
        ElectricSolution,
        ElectrothermalReport,
    ),
    ChtError,
> {
    let gate = CancelGate::new();
    let dx = 1e-3 * 10.0 / n as f64;
    // Refined along the bar only: the 1 mm^2 cross-section stays.
    let domain = VoxelDomain::graded_from_fn([vec![dx; n + 2], vec![1e-3], vec![1e-3]], |p| {
        Voxel::Solid(u16::from(p[0] < dx || p[0] > (n as f64 + 1.0) * dx))
    })
    .unwrap();
    let solids = [
        SolidMaterial::new("bar", 10.0),
        SolidMaterial::new("copper", 1e9),
    ];
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Temperature(300.0);
    faces[1] = ThermalFace::Temperature(300.0);
    let electric = ElectricSetup {
        conductors: vec![Some(
            Conductor::new(1e-6).with_temperature_coefficient(alpha, 300.0),
        )],
        electrodes: vec![
            Electrode {
                lo: [0, 0, 0],
                hi: [1, 1, 1],
                drive,
            },
            Electrode {
                lo: [n + 1, 0, 0],
                hi: [n + 2, 1, 1],
                drive: ElectrodeDrive::Voltage(0.0),
            },
        ],
    };
    let flow = FlowField::quiescent(&domain);
    let (energy, field, report) = solve_electrothermal(
        &domain,
        &electric,
        &ThermalSetup::new(faces),
        |setup| {
            solve_energy(
                &domain,
                &unit_fluid(),
                &solids,
                &flow,
                setup,
                &EnergyConfig {
                    tolerance: 1e-12,
                    ..EnergyConfig::default()
                },
                &gate,
            )
        },
        &gate,
    )?;
    Ok((domain, energy, field, report))
}

#[test]
fn joule_heated_bar_obeys_ohm_tellegen_and_the_exact_parabola() {
    // 10 mm of 1 mm^2 bar at 1e-6 ohm m: R = 0.01 ohm, so 10 mV drives 1 A
    // and dissipates 10 mW uniformly (1e6 W/m^3). Held at 300 K at both
    // ends, the peak is 300 + q L^2 / (8 k) = 301.25 K; the cell-centred
    // scheme reproduces that peak exactly for an even cell count (its
    // half-cell end defect shifts every cell by q h^2 / (8 k), which the
    // peak cells' own offset from the centre cancels).
    let (domain, energy, field, report) =
        joule_bar(10, 0.0, ElectrodeDrive::Voltage(0.01)).unwrap();
    assert_eq!(report.passes, 1);
    let current = field.electrodes[0].current_a;
    eprintln!(
        "I {current:.15} A, joule {:.15} W, delivered {:.15} W",
        field.total_joule_w, field.delivered_w
    );
    assert!((current - 1.0).abs() < 1e-12, "{current}");
    assert!((field.electrodes[1].current_a + 1.0).abs() < 1e-12);
    assert!((field.total_joule_w - 0.01).abs() < 1e-14);
    assert!((field.delivered_w - field.total_joule_w).abs() < 1e-15);
    for x in 1..=10 {
        let c = domain.index(x, 0, 0);
        assert!((field.joule_w[c] - 1e-3).abs() < 1e-15, "{x}");
        let linear = 0.01 * (10.5 - x as f64) / 10.0;
        assert!((field.potential_v[c] - linear).abs() < 1e-15, "{x}");
    }
    let peak = energy.temperature[domain.index(5, 0, 0)];
    eprintln!("peak {peak:.12} K");
    assert!((peak - 301.25).abs() < 1e-7, "{peak}");
    assert!((energy.report.balance.source_w - 0.01).abs() < 1e-15);
}

#[test]
fn temperature_dependent_resistivity_follows_the_cosine_solution() {
    // Current-driven, rho = rho_0 (1 + alpha (T - 300)): with theta = T -
    // 300 the bar obeys k theta'' + J^2 rho_0 (1 + alpha theta) = 0, so
    // theta = (cos(m (x - L/2)) / cos(m L / 2) - 1) / alpha with
    // m^2 = J^2 rho_0 alpha / k. m L / 2 = 0.5 heats the middle by
    // (1 / cos 0.5 - 1) / alpha; the fixed point converges at second order
    // in the grid, and the electrodes deliver exactly the Joule heat.
    let alpha = 3.9e-3;
    let (length, area, k, rho0): (f64, f64, f64, f64) = (1e-2, 1e-6, 10.0, 1e-6);
    let m = 1.0 / length;
    let current = area * (m * m * k / (rho0 * alpha)).sqrt();
    let exact = 300.0 + (1.0 / 0.5f64.cos() - 1.0) / alpha;
    let mut errors = Vec::new();
    for n in [10usize, 20, 40] {
        let (domain, energy, field, report) =
            joule_bar(n, alpha, ElectrodeDrive::Current(current)).unwrap();
        // Even n: the two middle cells straddle the centre.
        let peak = energy.temperature[domain.index(n / 2, 0, 0)];
        eprintln!(
            "n {n}: peak {peak:.9} K (exact {exact:.9}), passes {}, joule {:.12} W, delivered {:.12} W",
            report.passes, field.total_joule_w, field.delivered_w
        );
        assert!(report.passes > 2);
        assert!((field.electrodes[0].current_a - current).abs() < 1e-9 * current);
        assert!(
            (field.delivered_w - field.total_joule_w).abs() < 1e-9 * field.total_joule_w,
            "{} vs {}",
            field.delivered_w,
            field.total_joule_w
        );
        // The thermal solve must release the lagged Joule heat it was given
        // (`balance.source_w`), while `field` is re-evaluated at the accepted
        // `energy.temperature` (commit 6ab1ffeaaf, documented on
        // `solve_electrothermal` and checked in `electrothermal_tests.rs`).
        // Because the two copper end cells (k = 1e9 W/(m K), face conductance
        // G = 2*k*A/dx) store T ~ 300 K in f64 (ulp(300) = 2^-44 K = 5.68e-14 K),
        // the exact outflow closure floor from f64 rounding of T[0] and T[n+1]
        // is `2 * G * ulp(300 K)` (~2.3e-7 W at n=10 up to ~9.1e-7 W at n=40).
        // Check closure against that exact f64 floor, and check the re-evaluated
        // `field.total_joule_w` against the fixed-point gate
        // |old - new| <= 1e-12 + 1e-9 * max(|old|, |new|).
        let balance = energy.report.balance;
        let dx = 1e-3 * 10.0 / n as f64;
        let electrode_g_w_k = 2.0 * 1e9 * area / dx;
        let ulp_300_k = 300.0_f64.next_up() - 300.0_f64;
        let outflow_floor_w = 2.0 * electrode_g_w_k * ulp_300_k;
        assert_eq!(balance.fixed_cell_injection_w, 0.0);
        assert_eq!(balance.sink_outflow_w, 0.0);
        assert!(
            (balance.boundary_outflow_w - balance.source_w).abs() <= outflow_floor_w
                && balance.residual_w.abs() <= outflow_floor_w,
            "thermal solve did not close its lagged Joule source within f64 copper-end floor ({outflow_floor_w:e} W): {balance:?}"
        );
        let mismatch = (balance.source_w - field.total_joule_w).abs();
        let contract_limit = n as f64 * 1e-12 + 1e-9 * field.total_joule_w;
        assert!(
            mismatch <= contract_limit && mismatch <= n as f64 * report.joule_source_change_w + 1e-14,
            "source_w={} total_joule_w={} mismatch={mismatch:e} limit={contract_limit:e} report={report:?}",
            balance.source_w,
            field.total_joule_w
        );
        errors.push((peak - exact).abs());
    }
    let orders: Vec<f64> = errors.windows(2).map(|e| (e[0] / e[1]).log2()).collect();
    eprintln!("errors {errors:?}, orders {orders:?}");
    assert!(orders.iter().all(|p| (p - 2.0).abs() < 0.2), "{orders:?}");
    // Past m L / 2 = pi / 2 there is no steady state: refused.
    let runaway = joule_bar(10, alpha, ElectrodeDrive::Current(3.5 * current));
    assert!(
        matches!(
            runaway,
            Err(ChtError::SolverNotConverged { system, .. }) if system.starts_with("electrothermal")
        ),
        "{runaway:?}"
    );
}

#[test]
fn electric_refusals_are_structured() {
    let gate = CancelGate::new();
    let domain = VoxelDomain::from_fn(6, 1, 1, 1e-3, |_| Voxel::Solid(0)).unwrap();
    let box_at = |x: usize, drive| Electrode {
        lo: [x, 0, 0],
        hi: [x + 1, 1, 1],
        drive,
    };
    let setup = |electrodes| ElectricSetup {
        conductors: vec![Some(Conductor::new(1e-6))],
        electrodes,
    };
    let refused = |electrodes: Vec<Electrode>| {
        matches!(
            solve_electric(&domain, &setup(electrodes), None, &gate),
            Err(ChtError::InvalidInput { .. })
        )
    };
    // No voltage reference.
    assert!(refused(vec![box_at(0, ElectrodeDrive::Current(1.0))]));
    // Touching electrodes short.
    assert!(refused(vec![
        box_at(0, ElectrodeDrive::Voltage(1.0)),
        box_at(1, ElectrodeDrive::Voltage(0.0)),
    ]));
    // Overlap, and a box leaving the domain.
    assert!(refused(vec![
        box_at(0, ElectrodeDrive::Voltage(1.0)),
        box_at(0, ElectrodeDrive::Voltage(0.0)),
    ]));
    assert!(refused(vec![box_at(6, ElectrodeDrive::Voltage(0.0))]));
    // A current electrode cut off from the reference by an insulator.
    let split = VoxelDomain::from_fn(6, 1, 1, 1e-3, |p| {
        Voxel::Solid(u16::from(p[0] > 2e-3 && p[0] < 3e-3))
    })
    .unwrap();
    let insulated = ElectricSetup {
        conductors: vec![Some(Conductor::new(1e-6)), None],
        electrodes: vec![
            box_at(0, ElectrodeDrive::Voltage(0.0)),
            box_at(5, ElectrodeDrive::Current(1.0)),
        ],
    };
    assert!(matches!(
        solve_electric(&split, &insulated, None, &gate),
        Err(ChtError::InvalidInput { .. })
    ));
    // Negative resistivity at the given temperature.
    let cold = ElectricSetup {
        conductors: vec![Some(
            Conductor::new(1e-6).with_temperature_coefficient(0.01, 300.0),
        )],
        electrodes: vec![
            box_at(0, ElectrodeDrive::Voltage(1.0)),
            box_at(5, ElectrodeDrive::Voltage(0.0)),
        ],
    };
    assert!(matches!(
        solve_electric(&domain, &cold, Some(&[100.0; 6]), &gate),
        Err(ChtError::InvalidInput { .. })
    ));
}

#[test]
fn sealed_enclosure_exchanges_by_the_two_surface_formula() {
    // A convex 2 x 2 x 2-cell cube (eps 0.8, 1 W) inside a sealed shell
    // (eps 0.5) held near 300 K, air made non-conducting: every ray from the
    // cube is absorbed or reflected by the shell, so the gray two-surface
    // enclosure law holds,
    // P = sigma A1 (T1^4 - T2^4) / (1/eps1 + (A1/A2) (1/eps2 - 1)),
    // exactly for a black shell and up to the shell's radiosity
    // non-uniformity otherwise. Measured: black shell 1.5e-11, eps2 0.5
    // 2.3e-6 (relative, in T1). The escape-only model sees no surroundings
    // and radiates nothing.
    let gate = CancelGate::new();
    let (n, dx) = (8usize, 1e-2);
    let domain = VoxelDomain::from_fn(n, n, n, dx, |p| {
        let cell = p.map(|v| (v / dx).floor() as usize);
        if cell.iter().any(|&c| c == 0 || c == n - 1) {
            Voxel::Solid(0)
        } else if cell.iter().all(|&c| (3..5).contains(&c)) {
            Voxel::Solid(1)
        } else {
            Voxel::Fluid
        }
    })
    .unwrap();
    let fluid = FluidProperties {
        conductivity_w_m_k: 1e-12,
        ..unit_fluid()
    };
    let solids = [
        SolidMaterial::new("shell", 1e3),
        SolidMaterial::new("cube", 1e4),
    ];
    let mut setup = ThermalSetup::new([ThermalFace::Temperature(300.0); 6]);
    let power = 1.0;
    setup.add_uniform_power(&domain, power, |p| {
        p.iter().all(|&v| v > 3.0 * dx && v < 5.0 * dx)
    });
    let (eps1, eps2) = (0.8, 0.5);
    let mut radiation = RadiationConfig::new(vec![eps2, eps1], [None; 6]);
    radiation.rays_per_face = 1024;
    let (solution, report) = solve_energy_radiating(
        &domain,
        &fluid,
        &solids,
        &FlowField::quiescent(&domain),
        &setup,
        &EnergyConfig::default(),
        &radiation,
        &gate,
    )
    .unwrap();
    let cube = solution.temperature[domain.index(3, 3, 3)];
    let shell = solution.temperature[domain.index(1, 0, 1)];
    let (a1, a2) = (24.0 * dx * dx, 216.0 * dx * dx);
    let resistance = 1.0 / eps1 + (a1 / a2) * (1.0 / eps2 - 1.0);
    let exact = (power * resistance / (STEFAN_BOLTZMANN * a1) + shell.powi(4)).powf(0.25);
    eprintln!(
        "sealed enclosure: cube {cube:.6} K exact {exact:.6} K ({:+.2e}), shell {shell:.6}, patches {}, iterations {}",
        cube / exact - 1.0,
        report.patches,
        report.iterations
    );
    assert!((cube / exact - 1.0).abs() < 1e-5, "{cube} vs {exact}");
    assert!(
        report.radiated_w.abs() < 1e-12,
        "sealed: {}",
        report.radiated_w
    );
    // The heat crosses the gap by radiation and leaves through the shell.
    let balance = solution.report.balance;
    assert!(
        (balance.boundary_outflow_w - power).abs() < 1e-6 * power,
        "{balance:?}"
    );
    assert!(balance.sink_outflow_w.abs() < 1e-6 * power, "{balance:?}");
    // Without exchange there is no radiative path: the cube can only heat up
    // until the (refused) Picard budget, or radiate nothing.
    let mut escape_only = radiation.clone();
    escape_only.surface_exchange = false;
    assert!(
        escape_factors(&domain, &solids, &escape_only, &gate)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn parallel_plate_escape_matches_the_analytic_view_factor() {
    // Two directly opposed 8 x 8 plates four cells apart, open on all four
    // sides: the lower plate's mean escape factor is 1 - F_12, with F_12 the
    // closed-form view factor between aligned parallel rectangles
    // (Incropera, Table 13.2; X = Y = a / c = 2 gives 0.4152).
    let gate = CancelGate::new();
    let dx = 1e-3;
    let domain = VoxelDomain::from_fn(8, 8, 6, dx, |p| {
        if p[2] < dx || p[2] > 5.0 * dx {
            Voxel::Solid(0)
        } else {
            Voxel::Fluid
        }
    })
    .unwrap();
    let mut surroundings = [Some(300.0); 6];
    surroundings[4] = None;
    surroundings[5] = None;
    let mut radiation = RadiationConfig::new(vec![1.0], surroundings);
    radiation.rays_per_face = 4096;
    let exposed = escape_factors(
        &domain,
        &[SolidMaterial::new("plate", 1.0)],
        &radiation,
        &gate,
    )
    .unwrap();
    let lower: Vec<f64> = exposed
        .iter()
        .filter(|f| domain.coords(f.cell)[2] == 0)
        .map(|f| f.escape)
        .collect();
    assert_eq!(lower.len(), 64);
    let mean = lower.iter().sum::<f64>() / 64.0;
    let x: f64 = 2.0;
    let (x2, y) = (x * x, x);
    let f12 = 2.0 / (std::f64::consts::PI * x * y)
        * ((((1.0 + x2) * (1.0 + y * y)) / (1.0 + x2 + y * y))
            .sqrt()
            .ln()
            + x * (1.0 + y * y).sqrt() * (x / (1.0 + y * y).sqrt()).atan()
            + y * (1.0 + x2).sqrt() * (y / (1.0 + x2).sqrt()).atan()
            - x * x.atan()
            - y * y.atan());
    eprintln!(
        "mean escape {mean:.5}, analytic 1 - F12 = {:.5} (F12 {f12:.5})",
        1.0 - f12
    );
    // 64 x 4096 rays: standard error ~1e-3.
    assert!((mean - (1.0 - f12)).abs() < 5e-3, "{mean} vs {}", 1.0 - f12);
    // Deterministic streams: a rerun is bit-identical.
    let again = escape_factors(
        &domain,
        &[SolidMaterial::new("plate", 1.0)],
        &radiation,
        &gate,
    )
    .unwrap();
    assert_eq!(exposed, again);
}
/// Fully developed half-channel of the continuum LVEL model: the shear
/// `tau = rho u_tau^2 (1 - y/h)` carried by `rho nu (1 + nu_t/nu) du/dy`, with
/// `nu_t` from the local `Re = u y / nu`; returns the Darcy factor at bulk
/// speed `mean` (bisection on `u_tau`, midpoint rule over 4000 steps). This is
/// the model's own answer, the reference that verifies the discretization.
fn lvel_continuum_darcy(h: f64, nu: f64, mean: f64) -> f64 {
    let bulk = |u_tau: f64| {
        let steps = 4000;
        let dy = h / steps as f64;
        let (mut u, mut integral) = (0.0f64, 0.0);
        for i in 0..steps {
            let y = (i as f64 + 0.5) * dy;
            let tau = u_tau * u_tau * (1.0 - y / h);
            let slope = |u: f64| tau / (nu * (1.0 + eddy_viscosity_ratio(u * y / nu)));
            let half = 0.5f64.mul_add(dy * slope(u), u);
            let next = dy.mul_add(slope(half), u);
            integral += 0.5 * (u + next) * dy;
            u = next;
        }
        integral / h
    };
    let (mut lo, mut hi) = (0.01 * mean, 0.2 * mean);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if bulk(mid) > mean {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let u_tau = 0.5 * (lo + hi);
    8.0 * u_tau * u_tau / (mean * mean)
}

/// Half-channel (wall at y-, symmetry at y+, height `h` = 10 mm, `n` cells
/// across, 120 h long) at `Re_Dh` with LVEL: the developed Darcy factor over
/// 80..110 h, the local Nu at 100 h for a 301 K wall and 300 K inflow, and
/// the bulk speed.
fn lvel_channel(n: usize, re_dh: f64) -> (f64, f64, f64, fs_lbm::conjugate::SimpleReport) {
    let gate = CancelGate::new();
    let h = 0.01;
    let dx = h / n as f64;
    let nx = 120 * n;
    let domain = VoxelDomain::new(nx, n, 1, dx).unwrap();
    let fluid = FluidProperties::dry_air_300k();
    let dh = 4.0 * h;
    let mean = re_dh * fluid.kinematic_viscosity_m2_s / dh;
    let mut config = SimpleConfig::new([
        FvBoundary::Inlet {
            velocity: [mean, 0.0, 0.0],
        },
        FvBoundary::Outlet,
        FvBoundary::wall(),
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
        FvBoundary::Symmetry,
    ]);
    config.turbulence = Turbulence::Lvel;
    config.tolerance = 1e-6;
    config.max_iterations = 6000;
    let flow = simple_flow(&domain, &fluid, &config, &gate).unwrap();
    let (a, b) = (80 * n, 110 * n);
    let gradient = (flow.mean_pressure(&domain, 0, a).unwrap()
        - flow.mean_pressure(&domain, 0, b).unwrap())
        / ((b - a) as f64 * dx);
    let darcy = gradient * dh / (0.5 * fluid.density_kg_m3 * mean * mean);
    let mut faces = [ThermalFace::Adiabatic; 6];
    faces[0] = ThermalFace::Inflow { temperature: 300.0 };
    faces[1] = ThermalFace::Outflow {
        backflow_temperature: 300.0,
    };
    faces[2] = ThermalFace::Temperature(301.0);
    let mut setup = ThermalSetup::new(faces);
    setup.eddy_conductivity_w_m_k = flow.eddy_conductivity(&fluid);
    let energy = solve_energy(
        &domain,
        &fluid,
        &[],
        &flow.field,
        &setup,
        &EnergyConfig::default(),
        &gate,
    )
    .unwrap();
    // Local Nu at x = 100 h from the wall flux through the first cell.
    let station = 100 * n;
    let wall_cell = domain.index(station, 0, 0);
    let k_wall = fluid.conductivity_w_m_k + setup.eddy_conductivity_w_m_k[wall_cell];
    let q = 2.0 * k_wall * (301.0 - energy.temperature[wall_cell]) / dx;
    let tb = energy
        .bulk_temperature_x(&domain, &flow.field, station)
        .unwrap();
    let nu = q * dh / (fluid.conductivity_w_m_k * (301.0 - tb));
    (darcy, nu, mean, flow.report)
}

/// Dean's developed channel friction (Darcy on `D_h = 4h`, `Re_m` on the
/// full height `2h`) and Gnielinski's Nu with Petukhov's f (a pipe
/// correlation applied on `D_h`), at `Re_Dh`, Pr 0.71.
fn turbulent_channel_references(re_dh: f64) -> (f64, f64) {
    let dean = 4.0 * 0.073 * (re_dh / 2.0).powf(-0.25);
    let fp = 0.790f64.mul_add(re_dh.ln(), -1.64).powi(-2);
    let pr: f64 = 0.71;
    let gnielinski = (fp / 8.0) * (re_dh - 1000.0) * pr
        / (12.7 * (fp / 8.0).sqrt()).mul_add(pr.powf(2.0 / 3.0) - 1.0, 1.0);
    (dean, gnielinski)
}

#[test]
fn lvel_ratios_invert_spaldings_profile() {
    // At chosen u+, Re_L = u+ y+(u+) must return the profile's slope - 1 and
    // y+/u+; both vanish to laminar as Re_L -> 0.
    let (kappa, e) = (0.41f64, 8.6f64);
    for u in [0.5f64, 3.0, 11.0, 20.0, 30.0] {
        let ku = kappa * u;
        let y = u + (ku.exp() - 1.0 - ku - 0.5 * ku * ku - ku * ku * ku / 6.0) / e;
        let slope = 1.0 + kappa * (ku.exp() - 1.0 - ku - 0.5 * ku * ku) / e;
        let (tangent, secant) = law_of_the_wall_ratios(u * y);
        assert!(
            (tangent - (slope - 1.0)).abs() < 1e-9 * slope,
            "u+ {u}: {tangent}"
        );
        assert!((secant - y / u).abs() < 1e-9 * (y / u), "u+ {u}: {secant}");
    }
    assert_eq!(law_of_the_wall_ratios(0.0), (0.0, 1.0));
    let (tangent, secant) = law_of_the_wall_ratios(1e-3);
    assert!(tangent < 1e-6 && (secant - 1.0).abs() < 1e-6);
    // Log region: the tangent (interior) exceeds the secant (wall) ratio.
    let (tangent, secant) = law_of_the_wall_ratios(2000.0);
    assert!(tangent > 2.0 * secant, "{tangent} {secant}");
}

#[test]
fn wall_distance_measures_to_walls_and_solids_only() {
    // 6 x 4 x 1 with a solid voxel at (5, 3): wall at y- only.
    let dx = 0.002;
    let mut domain = VoxelDomain::new(6, 4, 1, dx).unwrap();
    domain.set(5, 3, 0, Voxel::Solid(0));
    let wall = [false, false, true, false, false, false];
    let distance = wall_distance(&domain, wall);
    // Bottom row half a cell from the wall; the symmetry/opening faces do
    // not seed.
    assert!((distance[domain.index(0, 0, 0)] - 0.5 * dx).abs() < 1e-15);
    assert!((distance[domain.index(0, 3, 0)] - 3.5 * dx).abs() < 1e-15);
    // Next to the solid voxel: half a cell from its face.
    assert!((distance[domain.index(4, 3, 0)] - 0.5 * dx).abs() < 1e-15);
    assert_eq!(distance[domain.index(5, 3, 0)], 0.0);
    // Diagonal neighbour of the solid: to its corner, sqrt(1/2) dx.
    let diagonal = 0.5f64.sqrt() * dx;
    assert!((distance[domain.index(4, 2, 0)] - diagonal).abs() < 1e-15);
}

#[test]
fn lvel_channel_reproduces_its_continuum_model() {
    // G1-style verification of the discretization against the model's own
    // developed answer, plus validation bands against turbulent channel
    // correlations, at 6 cells across a 10 mm half-channel, Re_Dh = 2e4
    // (first cell at y+ ~ 25).
    let re = 2e4;
    let (f, nu, mean, report) = lvel_channel(6, re);
    let fluid = FluidProperties::dry_air_300k();
    let model = lvel_continuum_darcy(0.01, fluid.kinematic_viscosity_m2_s, mean);
    let (dean, gnielinski) = turbulent_channel_references(re);
    eprintln!(
        "LVEL n 6 Re_Dh {re:e}: f {f:.5} model {model:.5} ({:+.1}%) Dean {dean:.5} ({:+.1}%), Nu {nu:.2} Gnielinski {gnielinski:.2} ({:+.1}%), iters {}",
        100.0 * (f / model - 1.0),
        100.0 * (f / dean - 1.0),
        100.0 * (nu / gnielinski - 1.0),
        report.iterations
    );
    assert!(report.mass_residual <= 1e-6 && report.momentum_residual <= 1e-6);
    // Measured: -1.6 % on the model, +14.4 % on Dean; Nu -10.8 % (first
    // cell at y+ ~ 25 with the momentum secant as thermal wall law).
    assert!((f / model - 1.0).abs() < 0.03, "f {f} vs model {model}");
    // LVEL's own error: the continuum model is +16 % on Dean here.
    assert!(
        (model / dean - 1.0 - 0.163).abs() < 0.01,
        "model {model} vs Dean {dean}"
    );
    assert!(
        (nu / gnielinski - 1.0).abs() < 0.13,
        "Nu {nu} vs {gnielinski}"
    );
}

#[test]
#[ignore = "release lane: a 17 280-cell LVEL channel (about 35 min in debug)"]
fn lvel_channel_twelve_cells_across() {
    // First cell at y+ ~ 13 (buffer layer). Measured: f +2.9 % on the
    // continuum model, +19.6 % on Dean; Nu +1.4 % on Gnielinski.
    let re = 2e4;
    let (f, nu, mean, report) = lvel_channel(12, re);
    let fluid = FluidProperties::dry_air_300k();
    let model = lvel_continuum_darcy(0.01, fluid.kinematic_viscosity_m2_s, mean);
    let (dean, gnielinski) = turbulent_channel_references(re);
    eprintln!(
        "LVEL n 12 Re_Dh {re:e}: f {f:.5} model {model:.5} ({:+.1}%) Dean {dean:.5} ({:+.1}%), Nu {nu:.2} Gnielinski {gnielinski:.2} ({:+.1}%), iters {}",
        100.0 * (f / model - 1.0),
        100.0 * (f / dean - 1.0),
        100.0 * (nu / gnielinski - 1.0),
        report.iterations
    );
    assert!((f / model - 1.0).abs() < 0.04, "f {f} vs model {model}");
    assert!(
        (nu / gnielinski - 1.0).abs() < 0.05,
        "Nu {nu} vs {gnielinski}"
    );
}
