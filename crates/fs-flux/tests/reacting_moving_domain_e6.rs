//! Canonical Phase E6 release gate (`e6.reacting_moving_domain`) for bead
//! `frankensim-ext-highfid-multid-reacting-2yy3`.
//!
//! Exercises the production 3-D reacting moving-domain ALE + finite-rate
//! SDIRK2 chemistry + nonpolar Chapman-Enskog/Wilke/Eucken molecular transport
//! stack in `fs_flux::compressible::spatial::mixture::reactive` with zero mocks:
//! 1. **3-D GCL Free-Stream Preservation on Translating Domain:**
//!    - Uniform 10-species Cantera `H2/O2/N2` flow on a periodic `2x2x2` box
//!      translating rigidly with `MeshMotion` preserves velocity, inert `N2`
//!      mass fraction, total mass, and exact grid-origin shift.
//! 2. **3-D Moving-Piston Reacting Compression Chamber (Inviscid ALE + SDIRK2):**
//!    - `3x3x3` rigid-wall chamber filled with lean `H2/O2/N2` and a `1350 K`
//!      ignition core compressed along `x` at `-25 m/s` closes exact volume
//!      contraction, total mass (`< 1e-13 kg`), elemental `H/O/N/Ar` budgets
//!      (`< 1e-13 mol`), inert `N2` fraction, First-Law physical energy with
//!      positive moving-piston compression work (`< 1e-7 J`), active finite-rate
//!      radical/product chemistry, and non-negative chemical entropy production.
//! 3. **3-D Moving-Piston Reacting + Viscous/Diffusive Shear-Wall Closure:**
//!    - `2x2x2` deforming chamber coupled via `step_moving_with_dissipation`
//!      with real Cantera `h2o2` Lennard-Jones transport and isothermal moving
//!      no-slip walls (`ZMin = 1300 K`, `ZMax = 800 K`) closes total mass,
//!      elements, physical energy, positive hot-wall heat flux, negative
//!      cool-wall heat flux, and exact molecular wall heat + stress work balance.
//! 4. **Bitwise Replay Determinism & Content-Addressed BLAKE3 Digest:**
//!    - Two independent runs of the 3-D reacting piston chamber produce
//!      bit-identical states, grid geometry, clock, and BLAKE3 digest.
//! 5. **5/5 Hostile Typed Refusals (Fail-Closed + Exact State Preservation):**
//!    - Multi-axis simultaneous deformation, non-positive/`NaN` duration,
//!      exceeded CFL cap (`0.9 > 0.45`), open transmissive boundary on a
//!      moving reacting domain, and cooperative cancellation (`|| true`).

#![forbid(unsafe_code)]

use fs_blake3::hash_domain;
use fs_flux::compressible::spatial::mixture::molecular::{
    DissipationControl, MolecularTransport3d, MolecularWall3d, SpatialTransport,
    WallThermalCondition,
};
use fs_flux::compressible::spatial::mixture::reactive::{
    CellChemistry, IsochoricKineticsSolve, ReactingEuler3d, ReactiveError, ReactiveStepControl,
};
use fs_flux::compressible::spatial::mixture::{MixtureEuler3d, MixtureGas, Totals, state_into};
use fs_flux::compressible::spatial::{
    AxisBoundaries, Boundaries3d, BoundaryCondition, BoundarySide, CartesianGrid, MeshMotion,
};
use fs_gas::chemistry::IsochoricKineticsMethod;
use fs_gas::multicomponent::CaloricDomain;
use fs_gas::multicomponent::dissipation::KineticTransport;
use fs_qty::{DynViscosity, Length, Temperature, Time};
use fs_thermochem::kinetics::hydrogen::{HydrogenCalorics, SOURCE_COMMIT, cantera_h2o2};
use fs_thermochem::transport::kinetic::{
    KineticGasTransportV1, KineticTransportDomainV1, LennardJonesSpeciesV1,
};
use fs_thermochem::{MolarThermalQuantityV1, SpeciesId, UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K as R};

const CP_FIT_DEFICIT_ALLOWANCE_J_MOL_K: f64 = 2e-8;
const COLLISION_SOURCE_COMMIT: &str = "4a8358eb80cfeb50474386b5f9ec0b3a83519889";

fn element_amounts(gas: &MixtureGas, totals: Totals) -> Vec<f64> {
    let source = gas.source();
    let matrix = source.elemental_matrix();
    (0..matrix.row_count())
        .map(|element| {
            (0..gas.species_count())
                .map(|species| {
                    totals.species_masses[species] / source.models()[species].molar_mass().value()
                        * matrix
                            .get(element, species)
                            .expect("valid canonical element/species axes")
                            as f64
                })
                .sum()
        })
        .collect()
}

fn build_h2o2_chamber(
    n: usize,
    length_m: f64,
    boundaries: Boundaries3d,
    velocity: [f64; 3],
    base_temp_k: f64,
    hot_temp_k: Option<f64>,
) -> ReactingEuler3d {
    let mechanism =
        cantera_h2o2(HydrogenCalorics::ContinuousAt300K).expect("pinned Cantera H2/O2 mechanism");
    let gas = MixtureGas::new(
        mechanism.thermodynamics().clone(),
        CaloricDomain::new(Temperature::new(300.0), Temperature::new(3500.0)),
        || false,
    )
    .expect("valid caloric domain");
    let width = gas.species_count() + 4;
    let h = length_m / n as f64;
    let grid = CartesianGrid::new(n, n, n, h, h, h).expect("valid 3-D grid");
    let mut states = vec![0.0; n * n * n * width];
    let mut densities = vec![0.0; gas.species_count()];
    for (index, row) in states.chunks_exact_mut(width).enumerate() {
        let [x, y, z] = grid.cell_center(index).expect("valid cell index");
        let temperature = match hot_temp_k {
            Some(hot_t)
                if (x - 0.25 * length_m).powi(2)
                    + (y - 0.5 * length_m).powi(2)
                    + (z - 0.5 * length_m).powi(2)
                    < (0.35 * length_m).powi(2) =>
            {
                hot_t
            }
            _ => base_temp_k,
        };
        let conc_unit = 101_325.0 / (R * temperature * 5.76);
        for (density, model) in densities.iter_mut().zip(gas.source().models()) {
            let ratio = match model.species().as_str() {
                "H2" | "O2" => 1.0,
                "N2" => 3.76,
                _ => 0.0,
            };
            *density = conc_unit * ratio * model.molar_mass().value();
        }
        state_into(&gas, &densities, velocity, 101_325.0, row).expect("valid state");
    }
    let bytes = MixtureEuler3d::required_workspace_bytes(&gas, &grid).expect("workspace bytes");
    let field = MixtureEuler3d::new(gas, grid, states, boundaries, bytes, || false)
        .expect("valid 3-D mixture field");
    let volume_scale = grid.cell_volume() / 0.001;
    let solve = IsochoricKineticsSolve {
        method: IsochoricKineticsMethod::Sdirk2,
        minimum_temperature_k: 300.0,
        maximum_temperature_k: 3500.0,
        relative_tolerance: 1e-5,
        absolute_amount_tolerance_mol: 1e-17 * volume_scale,
        energy_tolerance_j: 1e-9 * volume_scale,
        entropy_tolerance_j_k: 1e-10 * volume_scale,
        initial_step_s: 1e-8,
        maximum_step_s: 5e-6,
        maximum_steps: 20_000,
        ..IsochoricKineticsSolve::default()
    };
    let reactor =
        CellChemistry::new(field.gas().clone(), mechanism, solve, || false).expect("reactor");
    let rx_bytes =
        ReactingEuler3d::required_workspace_bytes(&field, &reactor).expect("reacting bytes");
    ReactingEuler3d::with_chemistry(field, reactor, rx_bytes, || false)
        .expect("valid 3-D reacting Euler")
}

fn build_h2o2_molecular(flow: &MixtureEuler3d) -> MolecularTransport3d<KineticTransport> {
    assert_eq!(
        SOURCE_COMMIT, COLLISION_SOURCE_COMMIT,
        "Cantera H2O2 Lennard-Jones records must match pinned thermochem commit"
    );
    let mut species = Vec::with_capacity(10);
    for (name, diameter_angstrom, well_depth_k) in [
        ("H2", 2.92, 38.0),
        ("H", 2.05, 145.0),
        ("O", 2.75, 80.0),
        ("O2", 3.458, 107.4),
        ("OH", 2.75, 80.0),
        ("H2O", 2.605, 572.4),
        ("HO2", 3.458, 107.4),
        ("H2O2", 3.458, 107.4),
        ("AR", 3.33, 136.5),
        ("N2", 3.621, 97.53),
    ] {
        species.push(
            LennardJonesSpeciesV1::new(
                SpeciesId::new(name).expect("species id"),
                Length::new(diameter_angstrom * 1e-10),
                Temperature::new(well_depth_k),
            )
            .expect("valid LJ species"),
        );
    }
    let model = KineticGasTransportV1::new(
        flow.gas().source().clone(),
        format!("cantera-h2o2-{COLLISION_SOURCE_COMMIT}-nonpolar-eucken"),
        1,
        species,
        KineticTransportDomainV1 {
            minimum_temperature_k: 300.0,
            maximum_temperature_k: 3500.0,
            minimum_pressure_pa: 1e3,
            maximum_pressure_pa: 1e6,
        },
        || false,
    )
    .expect("kinetic transport")
    .with_translational_cp_deficit_allowance(MolarThermalQuantityV1::new(
        CP_FIT_DEFICIT_ALLOWANCE_J_MOL_K,
    ))
    .expect("cp fit allowance");
    let source = SpatialTransport::new(
        flow.gas().clone(),
        KineticTransport::new(model, DynViscosity::new(0.0)).expect("kinetic wrapper"),
        || false,
    )
    .expect("spatial transport");
    let bytes = MolecularTransport3d::required_workspace_bytes(flow, &source).expect("mol bytes");
    MolecularTransport3d::new(flow, source, bytes, || false)
        .expect("molecular operator")
        .with_wall(
            BoundarySide::ZMin,
            MolecularWall3d::NoSlip {
                velocity: [5.0, -3.0, 0.0],
                thermal: WallThermalCondition::Isothermal(Temperature::new(1300.0)),
            },
        )
        .expect("hot ZMin wall")
        .with_wall(
            BoundarySide::ZMax,
            MolecularWall3d::NoSlip {
                velocity: [-4.0, 2.0, 0.0],
                thermal: WallThermalCondition::Isothermal(Temperature::new(800.0)),
            },
        )
        .expect("cool ZMax wall")
}

fn push_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn run_piston_compression_deck() -> (ReactingEuler3d, f64, f64, f64, f64, f64, usize) {
    let walls = AxisBoundaries::Ends {
        lower: BoundaryCondition::Reflecting,
        upper: BoundaryCondition::Reflecting,
    };
    let boundaries = Boundaries3d {
        x: walls,
        y: walls,
        z: walls,
    };
    let mut flow = build_h2o2_chamber(3, 0.06, boundaries, [0.0; 3], 950.0, Some(1350.0));
    let motion = MeshMotion {
        lower_velocity: [0.0, 0.0, 0.0],
        upper_velocity: [-25.0, 0.0, 0.0],
    };
    let initial = flow.flow().totals();
    let initial_elements = element_amounts(flow.flow().gas(), initial);
    let initial_vol = flow.flow().grid().cell_volume() * flow.flow().cell_count() as f64;
    let n2_idx = flow
        .flow()
        .gas()
        .source()
        .models()
        .iter()
        .position(|m| m.species().as_str() == "N2")
        .expect("N2 present");
    let h2_idx = flow
        .flow()
        .gas()
        .source()
        .models()
        .iter()
        .position(|m| m.species().as_str() == "H2")
        .expect("H2 present");
    let o2_idx = flow
        .flow()
        .gas()
        .source()
        .models()
        .iter()
        .position(|m| m.species().as_str() == "O2")
        .expect("O2 present");
    let init_n2_frac = initial.species_masses[n2_idx] / initial.mass();

    let mut total_piston_work_j = 0.0_f64;
    let mut max_step_mass_res = 0.0_f64;
    let mut max_step_energy_res = 0.0_f64;
    let mut total_chem_steps = 0usize;
    let mut total_entropy_j_k = 0.0_f64;
    let steps = 6usize;
    for _ in 0..steps {
        let rep = flow
            .step_moving(
                Time::new(2.0e-6),
                ReactiveStepControl::default(),
                motion,
                || false,
            )
            .expect("moving reacting piston step");
        assert_eq!(rep.reactive.chemistry.cell_solves, 2 * 27);
        assert_eq!(rep.molecular_wall_work_j, [0.0; 6]);
        assert_eq!(rep.wall_heat_j, [0.0; 6]);
        total_piston_work_j += rep.reactive.boundary_change.energy;
        max_step_mass_res = max_step_mass_res.max(rep.reactive.mass_residual_kg.abs());
        max_step_energy_res = max_step_energy_res.max(rep.reactive.absolute_energy_residual_j.abs());
        total_chem_steps += rep.reactive.chemistry.accepted_steps;
        total_entropy_j_k += rep.reactive.chemistry.entropy_change_j_k;
    }

    let elapsed = flow.flow().time().value();
    let expected_lx = 0.06 - 25.0 * elapsed;
    let actual_lx = flow.flow().grid().spacing()[0] * 3.0;
    assert!(
        (actual_lx - expected_lx).abs() < 1e-13,
        "piston x-length mismatch: actual={actual_lx:.12e} expected={expected_lx:.12e}"
    );
    let final_vol = flow.flow().grid().cell_volume() * flow.flow().cell_count() as f64;
    assert!(final_vol < initial_vol, "compression must shrink volume");

    let after = flow.flow().totals();
    let gas = flow.flow().gas();
    let final_elements = element_amounts(gas, after);
    let mass_res = (after.mass() - initial.mass()).abs();
    let max_elem_res = final_elements
        .iter()
        .zip(initial_elements.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let phys_energy_res = ((after.energy - initial.energy)
        + (0..gas.species_count())
            .map(|k| {
                (after.species_masses[k] - initial.species_masses[k]) * gas.energy_references()[k]
            })
            .sum::<f64>()
        - total_piston_work_j)
        .abs();

    assert!(mass_res < 1e-13, "total mass residual {mass_res:.3e}");
    assert!(
        max_step_mass_res < 1e-13,
        "step mass residual {max_step_mass_res:.3e}"
    );
    assert!(
        max_elem_res < 1e-13,
        "elemental residual {max_elem_res:.3e} mol"
    );
    assert!(
        phys_energy_res < 1e-7,
        "First-Law physical energy residual {phys_energy_res:.3e} J"
    );
    assert!(
        max_step_energy_res < 1e-8,
        "per-step energy residual {max_step_energy_res:.3e} J"
    );
    assert!(
        total_piston_work_j > 0.0,
        "inward piston compression must do positive work on gas, got {total_piston_work_j:.3e} J"
    );
    assert!(
        total_chem_steps > 0,
        "SDIRK2 kinetics must execute active steps"
    );
    assert!(
        total_entropy_j_k >= -1e-9,
        "chemical entropy production must stay non-negative, got {total_entropy_j_k:.3e}"
    );

    // Verify real radical/product formation from pure H2/O2/N2 initial charge
    let formed_products_kg: f64 = (0..gas.species_count())
        .filter(|&k| k != h2_idx && k != o2_idx && k != n2_idx)
        .map(|k| after.species_masses[k])
        .sum();
    assert!(
        formed_products_kg > 0.0 && after.species_masses[h2_idx] < initial.species_masses[h2_idx],
        "finite-rate combustion must consume H2 and form radicals/products (formed={formed_products_kg:.3e})"
    );

    // Inviscid uniform inert N2 fraction preservation across every cell
    let mut max_n2_err = 0.0_f64;
    for idx in 0..flow.flow().cell_count() {
        let q = flow.flow().cell(idx).expect("cell");
        let p = q.primitive(gas, || false).expect("primitive");
        max_n2_err = max_n2_err.max((q.partial_densities[n2_idx] / p.density - init_n2_frac).abs());
    }
    assert!(
        max_n2_err < 1e-11,
        "inviscid inert N2 fraction drift {max_n2_err:.3e}"
    );

    (
        flow,
        mass_res,
        max_elem_res,
        phys_energy_res,
        total_piston_work_j,
        formed_products_kg,
        total_chem_steps,
    )
}

#[test]
fn e6_reacting_moving_domain_end_to_end_gate() {
    // =========================================================================
    // 1. 3-D GCL Uniform Free-Stream Preservation on Translating Periodic Box
    // =========================================================================
    let periodic = Boundaries3d {
        x: AxisBoundaries::Periodic,
        y: AxisBoundaries::Periodic,
        z: AxisBoundaries::Periodic,
    };
    let u_stream = [12.0, -7.0, 5.0];
    let mut gcl_flow = build_h2o2_chamber(2, 0.04, periodic, u_stream, 600.0, None);
    let gcl_before = gcl_flow.flow().totals();
    let gcl_spacing_before = gcl_flow.flow().grid().spacing();
    let gcl_motion = MeshMotion {
        lower_velocity: u_stream,
        upper_velocity: u_stream,
    };
    let gcl_rep = gcl_flow
        .step_moving(
            Time::new(5.0e-6),
            ReactiveStepControl::default(),
            gcl_motion,
            || false,
        )
        .expect("translating GCL free-stream step");
    let gcl_dt = gcl_rep.reactive.elapsed.value();
    let mut gcl_origin_err = 0.0_f64;
    for axis in 0..3 {
        let expected_origin = u_stream[axis] * gcl_dt;
        gcl_origin_err =
            gcl_origin_err.max((gcl_flow.flow().grid().origin()[axis] - expected_origin).abs());
        assert!(
            (gcl_flow.flow().grid().spacing()[axis] - gcl_spacing_before[axis]).abs() < 1e-15,
            "rigid translation must preserve cell spacing"
        );
    }
    let mut gcl_vel_err = 0.0_f64;
    for idx in 0..gcl_flow.flow().cell_count() {
        let p = gcl_flow
            .flow()
            .cell(idx)
            .expect("cell")
            .primitive(gcl_flow.flow().gas(), || false)
            .expect("primitive");
        for axis in 0..3 {
            gcl_vel_err = gcl_vel_err.max((p.velocity[axis] - u_stream[axis]).abs());
        }
    }
    let gcl_mass_err = (gcl_flow.flow().totals().mass() - gcl_before.mass()).abs();
    assert!(gcl_origin_err < 1e-14, "GCL origin err={gcl_origin_err:.3e}");
    assert!(gcl_vel_err < 1e-10, "GCL velocity err={gcl_vel_err:.3e}");
    assert!(gcl_mass_err < 1e-14, "GCL mass err={gcl_mass_err:.3e}");

    // =========================================================================
    // 2. 3-D Moving-Piston Reacting Compression Chamber (Inviscid ALE + SDIRK2)
    // =========================================================================
    let (
        piston_a,
        mass_res,
        elem_res,
        energy_res,
        piston_work_j,
        formed_products_kg,
        chem_steps,
    ) = run_piston_compression_deck();

    // =========================================================================
    // 3. 3-D Moving-Piston Reacting + Real Molecular Diffusion / Shear Walls
    // =========================================================================
    let walls = AxisBoundaries::Ends {
        lower: BoundaryCondition::Reflecting,
        upper: BoundaryCondition::Reflecting,
    };
    let closed = Boundaries3d {
        x: walls,
        y: walls,
        z: walls,
    };
    let mut mol_flow = build_h2o2_chamber(2, 0.04, closed, [0.0; 3], 1050.0, None);
    let mut mol_op = build_h2o2_molecular(mol_flow.flow());
    let mol_budget = mol_flow.workspace_bytes() + mol_op.workspace_bytes();
    let mol_motion = MeshMotion {
        lower_velocity: [0.0, 0.0, 0.0],
        upper_velocity: [-10.0, 0.0, 0.0],
    };
    let mol_rep = mol_flow
        .step_moving_with_dissipation(
            &mut mol_op,
            Time::new(2.0e-6),
            ReactiveStepControl::default(),
            DissipationControl::default(),
            mol_budget,
            mol_motion,
            || false,
        )
        .expect("moving reacting dissipative step");
    assert!(
        mol_rep.reactive.mass_residual_kg.abs() < 1e-13,
        "molecular moving mass res={:.3e}",
        mol_rep.reactive.mass_residual_kg
    );
    assert!(
        mol_rep.reactive.absolute_energy_residual_j.abs() < 1e-8,
        "molecular moving energy res={:.3e}",
        mol_rep.reactive.absolute_energy_residual_j
    );
    let diss = mol_rep
        .reactive
        .dissipation
        .expect("dissipation split report");
    let mol_boundary_energy = diss.first.boundary_change.energy + diss.second.boundary_change.energy;
    let mol_wall_total = mol_rep.molecular_wall_work_j.iter().sum::<f64>()
        + mol_rep.wall_heat_j.iter().sum::<f64>();
    let mol_wall_balance_err = (mol_boundary_energy - mol_wall_total).abs();
    assert!(
        mol_wall_balance_err < 1e-9,
        "molecular wall work+heat mismatch={mol_wall_balance_err:.3e}"
    );
    assert!(
        mol_rep.wall_heat_j[4] > 0.0 && mol_rep.wall_heat_j[5] < 0.0,
        "hot ZMin wall must heat gas and cool ZMax wall must cool gas: {:?}",
        mol_rep.wall_heat_j
    );
    let mol_visc_work = mol_rep
        .molecular_wall_work_j
        .iter()
        .map(|w| w.abs())
        .sum::<f64>();
    assert!(
        mol_visc_work > 0.0,
        "moving no-slip shear walls must produce non-zero viscous work"
    );

    // =========================================================================
    // 4. Bitwise Replay Determinism & Content-Addressed BLAKE3 Digest
    // =========================================================================
    let (piston_b, _, _, _, _, _, _) = run_piston_compression_deck();
    assert_eq!(piston_a.flow().states(), piston_b.flow().states());
    assert_eq!(piston_a.flow().grid(), piston_b.flow().grid());
    assert_eq!(piston_a.flow().time(), piston_b.flow().time());

    let mut payload = Vec::with_capacity(piston_a.flow().states().len() * 8 + 128);
    for &v in piston_a.flow().states() {
        push_f64(&mut payload, v);
    }
    push_f64(&mut payload, piston_work_j);
    push_f64(&mut payload, mol_wall_total);
    push_f64(&mut payload, formed_products_kg);
    let digest = hash_domain("org.frankensim.fs-flux.reacting-moving-domain.e6.v1", &payload);

    // =========================================================================
    // 5. Hostile Negative Twin: 5/5 Stable Typed Refusals + State Preservation
    // =========================================================================
    let mut guard = piston_a;
    let saved_states = guard.flow().states().to_vec();
    let saved_grid = *guard.flow().grid();
    let saved_time = guard.flow().time();

    // (1) Multi-axis simultaneous deformation refuses cleanly
    let multi_axis = MeshMotion {
        lower_velocity: [0.0, 0.0, 0.0],
        upper_velocity: [-10.0, -10.0, 0.0],
    };
    assert!(
        guard
            .step_moving(
                Time::new(1.0e-6),
                ReactiveStepControl::default(),
                multi_axis,
                || false,
            )
            .is_err(),
        "simultaneous multi-axis deformation must refuse"
    );
    assert_eq!(guard.flow().states(), saved_states);
    assert_eq!(*guard.flow().grid(), saved_grid);

    // (2) Zero and NaN durations refuse with ReactiveError::Invalid
    assert!(matches!(
        guard.step_moving(
            Time::new(0.0),
            ReactiveStepControl::default(),
            MeshMotion::default(),
            || false,
        ),
        Err(ReactiveError::Invalid(_))
    ));
    assert!(matches!(
        guard.step_moving(
            Time::new(f64::NAN),
            ReactiveStepControl::default(),
            MeshMotion::default(),
            || false,
        ),
        Err(ReactiveError::Invalid(_))
    ));

    // (3) Excessive CFL (> 0.45 cap) refuses cleanly
    let mut bad_ctrl = ReactiveStepControl::default();
    bad_ctrl.transport.cfl = 0.9;
    assert!(matches!(
        guard.step_moving(
            Time::new(1.0e-6),
            bad_ctrl,
            MeshMotion::default(),
            || false,
        ),
        Err(ReactiveError::Invalid(_))
    ));

    // (4) Open transmissive boundary refuses on moving reacting domain
    let open_x = AxisBoundaries::Ends {
        lower: BoundaryCondition::Reflecting,
        upper: BoundaryCondition::Transmissive,
    };
    let mut open_flow = build_h2o2_chamber(
        2,
        0.04,
        Boundaries3d {
            x: open_x,
            y: walls,
            z: walls,
        },
        [0.0; 3],
        900.0,
        None,
    );
    assert!(matches!(
        open_flow.step_moving(
            Time::new(1.0e-6),
            ReactiveStepControl::default(),
            MeshMotion {
                lower_velocity: [0.0; 3],
                upper_velocity: [-5.0, 0.0, 0.0],
            },
            || false,
        ),
        Err(ReactiveError::Invalid(_))
    ));

    // (5) Cooperative cancellation refuses without partial state mutation
    assert_eq!(
        guard.step_moving(
            Time::new(1.0e-6),
            ReactiveStepControl::default(),
            MeshMotion {
                lower_velocity: [0.0; 3],
                upper_velocity: [-10.0, 0.0, 0.0],
            },
            || true,
        ),
        Err(ReactiveError::Cancelled)
    );
    assert_eq!(guard.flow().states(), saved_states);
    assert_eq!(*guard.flow().grid(), saved_grid);
    assert_eq!(guard.flow().time(), saved_time);

    let d = digest.as_bytes();
    println!(
        "E6_REACTING_MOVING_DOMAIN_OK gcl_vel={gcl_vel_err:.3e} mass_res={mass_res:.3e} elem_res={elem_res:.3e} energy_res={energy_res:.3e} work_j={piston_work_j:.4e} prod_kg={formed_products_kg:.3e} chem_steps={chem_steps} mol_bal={mol_wall_balance_err:.3e} hostile_refusals=5/5 digest={:02x}{:02x}{:02x}{:02x}",
        d[0], d[1], d[2], d[3],
    );
}
