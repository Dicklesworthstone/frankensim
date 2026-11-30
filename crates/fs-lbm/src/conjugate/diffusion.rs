//! Lattice / voxel hybrid finite-volume discretisation of the canonical
//! [`ScalarDiffusionOperator`] defined in `fs-thermal::diffusion`.
//!
//! Boundary and source sign semantics are owned by `fs-thermal/CONTRACT.md`
//! (outward normal flux `(-K grad u) . n = q_n`, positive leaving `Omega`).
//! Because `fs-lbm`'s native [`ThermalFace::HeatFlux`] uses **inward** flux
//! (positive entering `Omega`), this adapter explicitly negates
//! `BoundaryTerm::Flux { outward_flux }` to `ThermalFace::HeatFlux(-outward_flux)`.
//!
//! Because `fs-lbm`'s native thermal tensor solvers enforce positive Kelvin
//! fields, non-thermal carriers (`Moisture`, `Species`, `Charge`) or potentials
//! near or below zero are solved via an exact affine translation
//! `u_shifted = u + offset` (which leaves `grad u`, `u - u_ref`, `u_new - u_old`,
//! fluxes, and conservation ledgers algebraically invariant for linear operators)
//! and shifted back before returning.

use fs_conduction::diffusion::finite_cell::CartesianGrid;
use fs_conduction::diffusion::{
    BoundaryTerm, BoxFace, FluxLaw, ScalarDiffusionOperator, StorageLaw, VolumetricSource,
};
use fs_exec::CancelGate;

use super::energy::{CellSink, FaceContactResistance};
use super::{
    ChtError, ConductivityTensor, EnergyBalance, EnergyConfig, SolidMaterial,
    TensorConductionReport, ThermalFace, ThermalSetup, Voxel, VoxelDomain,
    advance_tensor_conduction, advance_tensor_conduction_sdirk2, solve_tensor_conduction,
};

/// Result of solving a [`ScalarDiffusionOperator`] on `fs-lbm`'s rectilinear
/// voxel hybrid finite-volume operator.
#[derive(Debug, Clone, PartialEq)]
pub struct LatticeDiffusionSolution {
    /// Cell-center potentials in canonical `(z * ny + y) * nx + x` order.
    pub potential: Vec<f64>,
    /// Face-plane potentials on each side of each cell (`BoxFace::ALL` order).
    pub face_potential: Vec<[f64; 6]>,
    /// Integrated **OUTWARD** extensive rate per box face (`BoxFace::ALL` order).
    pub face_outward: [f64; 6],
    /// Global extensive conservation ledger (`[extensive]/s`).
    pub balance: EnergyBalance,
    /// Underlying hybrid tensor solver report.
    pub report: TensorConductionReport,
}

fn affine_shift_for(op: &ScalarDiffusionOperator, previous: Option<&[f64]>) -> f64 {
    let mut min_val = f64::INFINITY;
    for face in op.faces {
        match face {
            BoundaryTerm::Dirichlet { potential } => min_val = min_val.min(potential),
            BoundaryTerm::Robin {
                coefficient,
                reference_potential,
            } if coefficient > 0.0 => min_val = min_val.min(reference_potential),
            BoundaryTerm::Contact {
                conductance,
                partner_potential,
            } if conductance > 0.0 => min_val = min_val.min(partner_potential),
            _ => {}
        }
    }
    if let VolumetricSource::LinearFeedback {
        slope,
        reference_potential,
        ..
    } = op.source
    {
        if slope < 0.0 {
            min_val = min_val.min(reference_potential);
        }
    }
    if let Some(prev) = previous {
        for &u in prev {
            min_val = min_val.min(u);
        }
    }
    // Keep all shifted values comfortably positive so `fs-lbm`'s positive-Kelvin
    // admission accepts moisture/species/charge fields near or below zero.
    if !min_val.is_finite() || min_val > 10.0 {
        0.0
    } else {
        (100.0 - min_val).max(100.0)
    }
}

struct PreparedVoxelProblem {
    domain: VoxelDomain,
    solids: Vec<SolidMaterial>,
    setup: ThermalSetup,
    tensors: Vec<ConductivityTensor>,
    shift: f64,
}

fn prepare_problem(
    grid: &CartesianGrid,
    op: &ScalarDiffusionOperator,
    previous: Option<&[f64]>,
) -> Result<PreparedVoxelProblem, ChtError> {
    op.validate().map_err(|e| ChtError::InvalidInput {
        field: "diffusion.operator",
        reason: e.to_string(),
    })?;

    let tensor_arr = match &op.flux {
        FluxLaw::IsotropicConstant(k) => [[*k, 0.0, 0.0], [0.0, *k, 0.0], [0.0, 0.0, *k]],
        FluxLaw::TensorConstant(k) => {
            // op.validate() already enforced symmetry to 1e-12 * scale; force exact
            // bitwise symmetry required by `ConductivityTensor::new`.
            let s01 = 0.5 * (k[0][1] + k[1][0]);
            let s02 = 0.5 * (k[0][2] + k[2][0]);
            let s12 = 0.5 * (k[1][2] + k[2][1]);
            [[k[0][0], s01, s02], [s01, k[1][1], s12], [s02, s12, k[2][2]]]
        }
        FluxLaw::IsotropicTabulated { .. } | FluxLaw::TensorScaled { .. } => {
            return Err(ChtError::InvalidInput {
                field: "diffusion.flux",
                reason: "state-dependent conductivity on the voxel diffusion adapter requires \
                         a constant isotropic or full SPD tensor; use finite_cell or native \
                         fs_lbm::conjugate::solve_nonlinear_tensor_conduction"
                    .into(),
            });
        }
    };
    let tensor = ConductivityTensor::new(tensor_arr)?;

    let mut domain = VoxelDomain::graded(grid.axis_widths().clone())?;
    let cells = domain.cell_count();
    for c in 0..cells {
        let [x, y, z] = domain.coords(c);
        domain.set(x, y, z, Voxel::Solid(0));
    }

    let k_ref = tensor_arr[0][0].max(tensor_arr[1][1]).max(tensor_arr[2][2]);
    let solids = vec![SolidMaterial::new(op.units().name, k_ref)];
    let shift = affine_shift_for(op, previous);

    let mut thermal_faces = [ThermalFace::Adiabatic; 6];
    for face in BoxFace::ALL {
        let idx = face.index();
        thermal_faces[idx] = match op.faces[idx] {
            BoundaryTerm::Dirichlet { potential } => ThermalFace::Temperature(potential + shift),
            BoundaryTerm::Flux { outward_flux } => {
                if outward_flux == 0.0 {
                    ThermalFace::Adiabatic
                } else {
                    // Explicit sign conversion: canonical OUTWARD flux -> fs-lbm INWARD HeatFlux.
                    ThermalFace::HeatFlux(-outward_flux)
                }
            }
            BoundaryTerm::Robin {
                coefficient,
                reference_potential,
            } => {
                if coefficient == 0.0 {
                    ThermalFace::Adiabatic
                } else {
                    ThermalFace::Convective {
                        h: coefficient,
                        ambient: reference_potential + shift,
                    }
                }
            }
            BoundaryTerm::Contact {
                conductance,
                partner_potential,
            } => {
                if conductance == 0.0 {
                    ThermalFace::Adiabatic
                } else {
                    ThermalFace::Convective {
                        h: conductance,
                        ambient: partner_potential + shift,
                    }
                }
            }
            BoundaryTerm::Radiation { .. } => {
                return Err(ChtError::InvalidInput {
                    field: "diffusion.boundary",
                    reason: "nonlinear surface radiation requires fs_lbm::conjugate::solve_energy_radiating or finite_cell".into(),
                });
            }
        };
    }

    let mut setup = ThermalSetup::new(thermal_faces);
    match &op.source {
        VolumetricSource::Zero => {}
        VolumetricSource::Uniform(q) => {
            setup.power_w = (0..cells).map(|c| q * domain.volume(c)).collect();
        }
        VolumetricSource::CellValues(vals) => {
            if vals.len() != cells {
                return Err(ChtError::InvalidInput {
                    field: "diffusion.source.cell_values",
                    reason: format!("expected {cells} source entries, got {}", vals.len()),
                });
            }
            setup.power_w = (0..cells).map(|c| vals[c] * domain.volume(c)).collect();
        }
        VolumetricSource::LinearFeedback {
            constant,
            slope,
            reference_potential,
        } => {
            if *slope > 0.0 {
                return Err(ChtError::InvalidInput {
                    field: "diffusion.source.linear_feedback",
                    reason: "voxel tensor conduction only admits passive (slope <= 0) cell sinks"
                        .into(),
                });
            }
            if *constant != 0.0 {
                setup.power_w = (0..cells).map(|c| constant * domain.volume(c)).collect();
            }
            if *slope < 0.0 {
                setup.cell_sinks = (0..cells)
                    .map(|c| CellSink {
                        cell: c,
                        conductance_w_k: (-slope) * domain.volume(c),
                        temperature_k: reference_potential + shift,
                    })
                    .collect();
            }
        }
    }

    setup.face_contacts = op
        .face_contacts
        .iter()
        .map(|fc| FaceContactResistance {
            cells: [fc.cell_a, fc.cell_b],
            resistance_m2_k_w: fc.area_resistance,
        })
        .collect();

    Ok(PreparedVoxelProblem {
        domain,
        solids,
        setup,
        tensors: vec![tensor; cells],
        shift,
    })
}

fn boundary_face_outward(
    domain: &VoxelDomain,
    outward_heat_w: &[[f64; 6]],
) -> [f64; 6] {
    let mut totals = [0.0; 6];
    for c in 0..domain.cell_count() {
        for f in 0..6 {
            if domain.neighbor(c, f).is_none() {
                totals[f] += outward_heat_w[c][f];
            }
        }
    }
    totals
}

/// Solve a stationary [`ScalarDiffusionOperator`] on `fs-lbm`'s voxel hybrid
/// full-tensor finite-volume solver ([`solve_tensor_conduction`]).
///
/// # Errors
/// Propagates validation and [`solve_tensor_conduction`] refusals.
pub fn solve_steady(
    grid: &CartesianGrid,
    op: &ScalarDiffusionOperator,
    config: &EnergyConfig,
    gate: &CancelGate,
) -> Result<LatticeDiffusionSolution, ChtError> {
    let prep = prepare_problem(grid, op, None)?;
    let sol = solve_tensor_conduction(
        &prep.domain,
        &prep.solids,
        &prep.setup,
        &prep.tensors,
        config,
        gate,
    )?;
    let face_outward = boundary_face_outward(&prep.domain, &sol.outward_heat_w);
    let potential = sol.temperature.into_iter().map(|v| v - prep.shift).collect();
    let face_potential = sol
        .face_temperature_k
        .into_iter()
        .map(|arr| arr.map(|v| v - prep.shift))
        .collect();
    Ok(LatticeDiffusionSolution {
        potential,
        face_potential,
        face_outward,
        balance: sol.report.balance,
        report: sol.report,
    })
}

/// Advance one backward-Euler step of a linear [`ScalarDiffusionOperator`] on
/// `fs-lbm`'s voxel hybrid full-tensor transient solver ([`advance_tensor_conduction`]).
///
/// # Errors
/// Refuses non-`Linear` storage, mismatched field length, or underlying solver refusals.
pub fn advance_backward_euler(
    grid: &CartesianGrid,
    op: &ScalarDiffusionOperator,
    previous_potential: &[f64],
    start_time_s: f64,
    dt_s: f64,
    config: &EnergyConfig,
    gate: &CancelGate,
) -> Result<LatticeDiffusionSolution, ChtError> {
    let capacity_per_m3 = match op.storage {
        StorageLaw::Linear {
            capacity_per_m3, ..
        } => capacity_per_m3,
        _ => {
            return Err(ChtError::InvalidInput {
                field: "diffusion.storage",
                reason: "voxel tensor transient requires StorageLaw::Linear".into(),
            });
        }
    };
    if previous_potential.len() != grid.cell_count() {
        return Err(ChtError::InvalidInput {
            field: "diffusion.previous_potential",
            reason: format!(
                "expected {} cells, got {}",
                grid.cell_count(),
                previous_potential.len()
            ),
        });
    }
    let prep = prepare_problem(grid, op, Some(previous_potential))?;
    let cap_per_cell: Vec<f64> = (0..prep.domain.cell_count())
        .map(|c| capacity_per_m3 * prep.domain.volume(c))
        .collect();
    let prev_shifted: Vec<f64> = previous_potential.iter().map(|&u| u + prep.shift).collect();
    let step = advance_tensor_conduction(
        &prep.domain,
        &prep.solids,
        &prep.setup,
        &prep.tensors,
        &cap_per_cell,
        &prev_shifted,
        start_time_s,
        dt_s,
        config,
        gate,
    )?;
    let face_outward = boundary_face_outward(&prep.domain, &step.solution.outward_heat_w);
    let potential = step
        .solution
        .temperature
        .into_iter()
        .map(|v| v - prep.shift)
        .collect();
    let face_potential = step
        .solution
        .face_temperature_k
        .into_iter()
        .map(|arr| arr.map(|v| v - prep.shift))
        .collect();
    Ok(LatticeDiffusionSolution {
        potential,
        face_potential,
        face_outward,
        balance: step.solution.report.balance,
        report: step.solution.report,
    })
}

/// Advance one L-stable 2-stage SDIRK2 step of a linear [`ScalarDiffusionOperator`]
/// on `fs-lbm`'s voxel hybrid full-tensor solver ([`advance_tensor_conduction_sdirk2`]).
///
/// # Errors
/// Refuses non-`Linear` storage, mismatched field length, or underlying solver refusals.
pub fn advance_sdirk2(
    grid: &CartesianGrid,
    op: &ScalarDiffusionOperator,
    previous_potential: &[f64],
    start_time_s: f64,
    dt_s: f64,
    config: &EnergyConfig,
    gate: &CancelGate,
) -> Result<LatticeDiffusionSolution, ChtError> {
    let capacity_per_m3 = match op.storage {
        StorageLaw::Linear {
            capacity_per_m3, ..
        } => capacity_per_m3,
        _ => {
            return Err(ChtError::InvalidInput {
                field: "diffusion.storage",
                reason: "voxel tensor SDIRK2 transient requires StorageLaw::Linear".into(),
            });
        }
    };
    if previous_potential.len() != grid.cell_count() {
        return Err(ChtError::InvalidInput {
            field: "diffusion.previous_potential",
            reason: format!(
                "expected {} cells, got {}",
                grid.cell_count(),
                previous_potential.len()
            ),
        });
    }
    let prep = prepare_problem(grid, op, Some(previous_potential))?;
    let cap_per_cell: Vec<f64> = (0..prep.domain.cell_count())
        .map(|c| capacity_per_m3 * prep.domain.volume(c))
        .collect();
    let prev_shifted: Vec<f64> = previous_potential.iter().map(|&u| u + prep.shift).collect();
    let step = advance_tensor_conduction_sdirk2(
        &prep.domain,
        &prep.solids,
        [&prep.setup, &prep.setup],
        &prep.tensors,
        &cap_per_cell,
        &prev_shifted,
        start_time_s,
        dt_s,
        config,
        gate,
    )?;
    let [stage1, stage2] = step.stages;
    let out1 = boundary_face_outward(&prep.domain, &stage1.outward_heat_w);
    let out2 = boundary_face_outward(&prep.domain, &stage2.outward_heat_w);
    let g = super::TENSOR_SDIRK2_GAMMA;
    let mut face_outward = [0.0; 6];
    for f in 0..6 {
        face_outward[f] = (1.0 - g) * out1[f] + g * out2[f];
    }
    let potential = stage2
        .temperature
        .into_iter()
        .map(|v| v - prep.shift)
        .collect();
    let face_potential = stage2
        .face_temperature_k
        .into_iter()
        .map(|arr| arr.map(|v| v - prep.shift))
        .collect();
    Ok(LatticeDiffusionSolution {
        potential,
        face_potential,
        face_outward,
        balance: stage2.report.balance,
        report: stage2.report,
    })
}
