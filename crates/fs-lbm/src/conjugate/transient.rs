//! Transient conjugate heat transfer over a frozen steady flow field.
//!
//! The energy equation `C dT/dt + A T = b(t)` (the steady conservative
//! operator of [`super::solve_energy`] plus storage) is advanced by backward
//! Euler, which is unconditionally stable for the M-matrix `A` and so admits
//! the ~10^4 conductivity contrast and the large solid heat capacities of
//! electronics without a stability limit on the step:
//!
//! ```text
//! (C / dt + A) T^(n+1) = (C / dt) T^n + b(t_(n+1))
//! ```
//!
//! `C_c = (rho c)_c V_c` uses the fluid's volumetric heat capacity in fluid
//! cells and each solid's declared `volumetric_heat_capacity_j_m3_k` (a
//! non-collapsed solid without one refuses). A compact component declares
//! its own total junction capacity; its voxel aliases carry no extra storage.
//! Ordinary and compact sources are `power_w` scaled by `power_schedule(t)`.
//! Each step independently audits stored energy against
//! `dt (source - boundary outflow)`. Ordinary constant-capacity cells use
//! `C (T^(n+1) - T^n)`; bound junction C(T) laws use their exact sensible
//! energy integral. The difference is a solver residual, never a modelling term.
//!
//! Radiation, when declared, is converged at the backward-Euler endpoint:
//! both emission and surface irradiation use the new temperature. Every
//! nonlinear trial retains the original step's storage state. The closure
//! uses the physical face law, and an unconverged endpoint refuses.
//!
//! No-claims: the flow is frozen (forced convection whose velocity does not
//! depend on temperature; buoyant transients march through
//! `march_conjugate`); first-order in time (the step size is the caller's
//! accuracy decision; halving it is the convergence evidence).

use fs_exec::CancelGate;

use super::compact_storage::{CompactStorageIteration, bindings};

use super::domain::{FluidProperties, SolidMaterial, Voxel, VoxelDomain};
use super::energy::{AdvectiveEnthalpyField, EnergyConfig, EnergySolution, PseudoStep, ThermalSetup, check_ordinary_materials, compact_owners, solve_energy_inner};
use super::flow::FlowField;
use super::radiation::{RadiationConfig, Radiators};
use super::{ChtError, finite, finite_positive, poll};

/// Time-march configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientConfig {
    /// Backward-Euler step, s.
    pub time_step_s: f64,
    /// Number of steps.
    pub steps: usize,
    /// Energy solver settings.
    pub energy: EnergyConfig,
}

/// Evidence of one time step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientRecord {
    /// Time at the end of the step, s.
    pub time_s: f64,
    /// Largest cell temperature, K.
    pub max_temperature_k: f64,
    /// Largest solid-cell temperature, K (NaN without solids).
    pub max_solid_temperature_k: f64,
    /// Actual stored-energy change, J: `sum C delta(T)` for ordinary cells
    /// and compact junctions, or `sum rho0 V delta(h)` for explicitly coupled
    /// fluid or solid calorics. Collapsed aliases add no duplicate capacity.
    pub stored_energy_change_j: f64,
    /// `dt * sources`, J.
    pub source_j: f64,
    /// `dt * net boundary outflow`, J.
    pub boundary_outflow_j: f64,
    /// `stored - (source - outflow)`, J: the step's solver residual.
    pub closure_j: f64,
    /// Net heat radiated to the surroundings at the step's end temperature,
    /// W (zero without radiation; radiation's share of the outflow).
    pub radiated_w: f64,
    /// Total Krylov iterations over all nonlinear solves of the step.
    pub iterations: usize,
}

/// Final temperature, accepted energy state, and the step records.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientSolution {
    /// Temperature per cell at the final time, K.
    pub temperature: Vec<f64>,
    /// Complete accepted final step, including compact junction heat flows and
    /// the physical operator report. Absent only for a zero-step march.
    /// `temperature` remains available to callers that only consume the field.
    pub final_energy: Option<EnergySolution>,
    /// One record per step.
    pub records: Vec<TransientRecord>,
}

/// March the conjugate energy equation from `initial_temperature`.
///
/// # Errors
/// Input refusals (including a solid without heat capacity), solver
/// refusals, or [`ChtError::Cancelled`].
#[allow(clippy::too_many_arguments)] // physics inputs + schedule + controls
pub fn march_energy(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    initial_temperature: &[f64],
    power_schedule: impl Fn(f64) -> f64,
    config: &TransientConfig,
    radiation: Option<&RadiationConfig>,
    gate: &CancelGate,
) -> Result<TransientSolution, ChtError> {
    fluid.validate()?;
    finite_positive("transient.time_step_s", config.time_step_s)?;
    let cells = domain.cell_count();
    if initial_temperature.len() != cells {
        return Err(ChtError::InvalidInput {
            field: "transient.initial_temperature",
            reason: format!(
                "expected {cells} entries, got {}",
                initial_temperature.len()
            ),
        });
    }
    for (cell, &t) in initial_temperature.iter().enumerate() {
        if cell.is_multiple_of(4096) {
            poll(gate)?;
        }
        finite_positive("transient.initial_temperature", t)?;
    }
    domain.check_materials(solids.len())?;
    let capacity = heat_capacity(domain, fluid, solids, setup, initial_temperature, gate)?;
    let storage: Vec<f64> = capacity.iter().map(|c| c / config.time_step_s).collect();
    let solids_present = (0..cells).any(|c| !domain.is_fluid(c));
    let mut temperature = initial_temperature.to_vec();
    let mut final_energy = None;
    let mut records = Vec::with_capacity(config.steps);
    let radiators = match radiation {
        Some(r) => Some(Radiators::build(domain, solids, r, gate)?),
        None => None,
    };
    let mut stepped = setup.clone();
    for step in 1..=config.steps {
        poll(gate)?;
        let time_s = step as f64 * config.time_step_s;
        let scale = power_schedule(time_s);
        finite("transient.power_schedule", scale)?;
        scale_power(&mut stepped, setup, scale);
        let (next, record) = energy_step(
            domain,
            fluid,
            solids,
            flow,
            &stepped,
            &config.energy,
            (&capacity, &storage),
            &temperature,
            (time_s, config.time_step_s, solids_present),
            radiators.as_ref().zip(radiation),
            None,
            gate,
        )?;
        records.push(record);
        if step == config.steps {
            temperature.clone_from(&next.temperature);
            final_energy = Some(next);
        } else {
            temperature = next.temperature;
        }
    }
    Ok(TransientSolution {
        temperature,
        final_energy,
        records,
    })
}

/// Scale from authored powers every step, never from a previous scaled value.
pub(super) fn scale_power(stepped: &mut ThermalSetup, authored: &ThermalSetup, scale: f64) {
    for (out, base) in stepped.power_w.iter_mut().zip(&authored.power_w) {
        *out = base * scale;
    }
    for (out, base) in stepped.compact_components.iter_mut().zip(&authored.compact_components) {
        out.power_w = base.power_w * scale;
    }
}

/// Capacity in the solver's unknown order: cells, then compact junctions.
/// Collapsed aliases carry zero; each authored junction capacity appears once.
/// Ordinary solids require volumetric capacity. Compact material capacity is
/// irrelevant because the component declares the complete lumped storage law.
pub(crate) fn heat_capacity(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    setup: &ThermalSetup,
    initial: &[f64],
    gate: &CancelGate,
) -> Result<Vec<f64>, ChtError> {
    let owners = compact_owners(domain, &setup.compact_components, gate)?;
    check_ordinary_materials(domain, solids.len(), &owners, gate)?;
    let junctions = junction_capacity(domain, setup, &owners, initial, gate)?;
    let cells = domain.cell_count();
    let mut capacity = Vec::with_capacity(cells + junctions.len());
    for c in 0..cells {
        if c.is_multiple_of(4096) { poll(gate)?; }
        if owners.get(c).is_some_and(|&j| j != usize::MAX) {
            capacity.push(0.0);
            continue;
        }
        let rho_c = match domain.voxel_at(c) {
            Voxel::Fluid => fluid.volumetric_heat_capacity(),
            Voxel::Solid(m) => {
                let solid = &solids[usize::from(m)];
                solid.validate_heat_capacity_ownership()?;
                if let Some(law) = &solid.volumetric_heat_capacity_table_j_m3_k {
                    law.heat_capacity_j_m3_k(initial[c]).map_err(|error| ChtError::InvalidInput {
                        field: "solid.volumetric_heat_capacity_table_j_m3_k",
                        reason: error.to_string(),
                    })?
                } else {
                let value = solid.volumetric_heat_capacity_j_m3_k.ok_or_else(|| {
                    ChtError::InvalidInput {
                        field: "solid.volumetric_heat_capacity_j_m3_k",
                        reason: format!("solid `{}` declares no heat capacity", solid.label),
                    }
                })?;
                finite_positive("solid.volumetric_heat_capacity_j_m3_k", value)?;
                value
                }
            }
        };
        let value = rho_c * domain.volume(c);
        finite_positive("thermal.storage.capacity_j_k", value)?;
        capacity.push(value);
    }
    capacity.extend(junctions);
    Ok(capacity)
}

/// Physical junction storage and a single consistent old temperature for each
/// alias box. Shared by native and explicitly resolved material storage paths.
pub(super) fn junction_capacity(
    domain: &VoxelDomain,
    setup: &ThermalSetup,
    owners: &[usize],
    initial: &[f64],
    gate: &CancelGate,
) -> Result<Vec<f64>, ChtError> {
    let laws = bindings(setup, gate)?;
    let mut capacities = Vec::with_capacity(setup.compact_components.len());
    for (j, part) in setup.compact_components.iter().enumerate() {
        if j.is_multiple_of(256) { poll(gate)?; }
        let cell = domain.index(part.lo[0], part.lo[1], part.lo[2]);
        let capacity = if let Some(law) = laws.get(j).and_then(|law| *law) {
            law.heat_capacity_j_k(initial[cell])?
        } else {
            part.heat_capacity_j_k.ok_or_else(|| ChtError::InvalidInput {
                field: "thermal.compact_components",
                reason: format!("component {j}: a physical transient requires heat_capacity_j_k or a compact heat-storage law"),
            })?
        };
        finite_positive("thermal.compact_components.heat_capacity_j_k", capacity)?;
        capacities.push(capacity);
    }
    for (c, &j) in owners.iter().enumerate() {
        if c.is_multiple_of(4096) { poll(gate)?; }
        if j != usize::MAX {
            let part = &setup.compact_components[j];
            let representative = domain.index(part.lo[0], part.lo[1], part.lo[2]);
            if initial[c] != initial[representative] {
                return Err(ChtError::InvalidInput {
                    field: "thermal.compact_components.initial_temperature",
                    reason: format!("component {j}: collapsed cells must share one initial junction temperature"),
                });
            }
        }
    }
    Ok(capacities)
}

/// One energy step returning the cell field, with an optional admitted
/// source-material conductivity field frozen at the preceding temperature.
#[allow(clippy::too_many_arguments)]
pub(crate) fn energy_step_with_conductivity(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    energy: &EnergyConfig,
    (capacity, storage): (&[f64], &[f64]),
    previous: &[f64],
    (time_s, dt, solids_present): (f64, f64, bool),
    radiation: Option<(&Radiators, &RadiationConfig)>,
    molecular_w_m_k: Option<&[[f64; 3]]>,
    gate: &CancelGate,
) -> Result<(Vec<f64>, TransientRecord), ChtError> {
    let (next, record) = energy_step(
        domain, fluid, solids, flow, setup, energy, (capacity, storage), previous,
        (time_s, dt, solids_present), radiation, molecular_w_m_k, gate,
    )?;
    Ok((next.temperature, record))
}

/// Preserve the accepted endpoint for consumers of junctions, contacts and
/// balance diagnostics; all marches share this same solve and storage ledger.
#[allow(clippy::too_many_arguments)]
pub(super) fn energy_step(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    energy: &EnergyConfig,
    (capacity, storage): (&[f64], &[f64]),
    previous: &[f64],
    (time_s, dt, solids_present): (f64, f64, bool),
    radiation: Option<(&Radiators, &RadiationConfig)>,
    molecular_w_m_k: Option<&[[f64; 3]]>,
    gate: &CancelGate,
) -> Result<(EnergySolution, TransientRecord), ChtError> {
    let (next, radiated_w, radiation_outflow_correction_w) = solve_step(
        domain, fluid, solids, flow, setup, energy, storage, previous, dt, radiation,
        molecular_w_m_k, gate,
    )?;
    next.admit_kelvin(gate)?;
    let record = storage_record(domain, solids, setup, capacity, previous, &next,
        (time_s, dt, solids_present), (radiated_w, radiation_outflow_correction_w), gate)?;
    Ok((next, record))
}

/// One contribution per authored compact junction, in the common
/// cell-then-junction capacity layout. Collapsed voxel temperatures are aliases
/// of these same unknowns; they must never contribute a bulk storage term.
pub(super) fn junction_stored_energy_change_j(
    domain: &VoxelDomain,
    setup: &ThermalSetup,
    capacity: &[f64],
    previous: &[f64],
    temperature: &[f64],
    gate: &CancelGate,
) -> Result<f64, ChtError> {
    let cells = domain.cell_count();
    if capacity.len() != cells + setup.compact_components.len()
        || previous.len() != cells || temperature.len() != cells
    {
        return Err(ChtError::InvalidInput {
            field: "thermal.storage",
            reason: "storage needs cell capacities followed by one capacity per junction".into(),
        });
    }
    let laws = bindings(setup, gate)?;
    let mut stored = 0.0;
    for (j, part) in setup.compact_components.iter().enumerate() {
        if j.is_multiple_of(256) { poll(gate)?; }
        let cell = domain.index(part.lo[0], part.lo[1], part.lo[2]);
        let change = if let Some(law) = laws.get(j).and_then(|law| *law) {
            law.energy_change_j(previous[cell], temperature[cell])?
        } else {
            capacity[cells + j] * (temperature[cell] - previous[cell])
        };
        finite("thermal.storage.junction_energy_j", change)?;
        stored += change;
    }
    finite("thermal.storage.junction_energy_j", stored)?;
    Ok(stored)
}

/// Exact native cell sensible-energy change. Compact aliases have zero cell
/// capacity and never query their material's unrelated bulk storage law.
pub(super) fn native_cell_stored_energy_change_j(
    domain: &VoxelDomain,
    solids: &[SolidMaterial],
    capacity: &[f64],
    previous: &[f64],
    cell: usize,
    temperature_k: f64,
) -> Result<f64, ChtError> {
    let change = if capacity[cell] == 0.0 {
        0.0
    } else if let Voxel::Solid(material) = domain.voxel_at(cell)
        && let Some(law) = &solids[usize::from(material)].volumetric_heat_capacity_table_j_m3_k
    {
        domain.volume(cell) * law.energy_change_j_m3(previous[cell], temperature_k)
            .map_err(|error| ChtError::InvalidInput {
                field: "solid.volumetric_heat_capacity_table_j_m3_k",
                reason: error.to_string(),
            })?
    } else {
        capacity[cell] * (temperature_k - previous[cell])
    };
    finite("thermal.storage.cell_energy_j", change)?;
    Ok(change)
}

/// Ordinary native sensible storage plus each junction's actual sensible
/// energy change, composed with the shared physical boundary ledger.
#[allow(clippy::too_many_arguments)]
pub(super) fn storage_record(
    domain: &VoxelDomain,
    solids: &[SolidMaterial],
    setup: &ThermalSetup,
    capacity: &[f64],
    previous: &[f64],
    next: &EnergySolution,
    (time_s, dt, solids_present): (f64, f64, bool),
    (radiated_w, outflow_correction_w): (f64, f64),
    gate: &CancelGate,
) -> Result<TransientRecord, ChtError> {
    poll(gate)?;
    let junction_storage = junction_stored_energy_change_j(
        domain, setup, capacity, previous, &next.temperature, gate,
    )?;
    let mut record = if solids.iter().any(|material|
        material.volumetric_heat_capacity_table_j_m3_k.is_some())
    {
        let mut stored = Vec::with_capacity(domain.cell_count());
        for (cell, &temperature) in next.temperature.iter().enumerate() {
            if cell.is_multiple_of(4096) { poll(gate)?; }
            stored.push(native_cell_stored_energy_change_j(
                domain, solids, capacity, previous, cell, temperature,
            )?);
        }
        record_energy_step(domain, setup, next, |cell| stored[cell],
            (time_s, dt, solids_present), radiated_w, outflow_correction_w)?
    } else {
        record_energy_step(domain, setup, next,
            |cell| capacity[cell] * (next.temperature[cell] - previous[cell]),
            (time_s, dt, solids_present), radiated_w, outflow_correction_w)?
    };
    record.stored_energy_change_j += junction_storage;
    record.closure_j = record.stored_energy_change_j - (record.source_j - record.boundary_outflow_j);
    finite("thermal.storage.energy_j", record.stored_energy_change_j)?;
    finite("thermal.storage.energy_j", record.closure_j)?;
    Ok(record)
}

/// One physical heat ledger for constant-Cp and source-caloric steps. Storage
/// is evaluated by its constitutive owner, while fixed reservoirs, sinks and
/// boundary/radiative transport retain the native accounting and signs.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_energy_step(
    domain: &VoxelDomain,
    setup: &ThermalSetup,
    next: &EnergySolution,
    stored_by_cell: impl Fn(usize) -> f64,
    (time_s, dt, solids_present): (f64, f64, bool),
    radiated_w: f64,
    outflow_correction_w: f64,
) -> Result<TransientRecord, ChtError> {
    record_conduction_step(
        domain,
        setup,
        &next.temperature,
        next.report.balance,
        next.report.iterations,
        stored_by_cell,
        (time_s, dt, solids_present),
        radiated_w,
        outflow_correction_w,
    )
}

/// Shared physical heat ledger for native cell/trace conduction operators.
/// Only their actual temperature and face-energy evidence are consumed; no
/// scalar two-point conductance is inferred for a full tensor discretization.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_conduction_step(
    domain: &VoxelDomain,
    setup: &ThermalSetup,
    temperature: &[f64],
    balance: super::energy::EnergyBalance,
    iterations: usize,
    stored_by_cell: impl Fn(usize) -> f64,
    (time_s, dt, solids_present): (f64, f64, bool),
    radiated_w: f64,
    outflow_correction_w: f64,
) -> Result<TransientRecord, ChtError> {
    let stored: f64 = (0..domain.cell_count()).map(&stored_by_cell).sum();
    let source_j = balance.source_w * dt;
    // Prescribed cells may jump from the initial state. Their reservoir
    // supplies that storage change as well as the steady face/sink reaction.
    // Repeated declarations use the solver's last value and count only once.
    let mut fixed_cells: Vec<usize> = setup.fixed_temperature.iter().map(|&(cell, _)| cell).collect();
    fixed_cells.sort_unstable();
    fixed_cells.dedup();
    let fixed_storage_j: f64 = fixed_cells
        .iter()
        .map(|&cell| stored_by_cell(cell))
        .sum();
    let boundary_outflow_j = (balance.boundary_outflow_w + balance.sink_outflow_w
        - balance.fixed_cell_injection_w
        + outflow_correction_w)
        * dt
        - fixed_storage_j;
    let max_temperature_k = temperature
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let max_solid_temperature_k = if solids_present {
        temperature.iter().enumerate()
            .filter_map(|(cell, &value)| (!domain.is_fluid(cell)).then_some(value))
            .fold(f64::NEG_INFINITY, f64::max)
    } else {
        f64::NAN
    };
    let record = TransientRecord {
        time_s,
        max_temperature_k,
        max_solid_temperature_k,
        stored_energy_change_j: stored,
        source_j,
        boundary_outflow_j,
        closure_j: stored - (source_j - boundary_outflow_j),
        radiated_w,
        iterations,
    };
    for value in [record.stored_energy_change_j, record.source_j,
        record.boundary_outflow_j, record.closure_j] {
        finite("transient.energy_record", value)?;
    }
    Ok(record)
}

/// Solve one endpoint, returning its external radiation and the correction
/// from tangent sinks to the physical radiation law in the net boundary
/// balance. Constant storage without radiation retains one energy solve.
#[allow(clippy::too_many_arguments)]
fn solve_step(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    energy: &EnergyConfig,
    storage: &[f64],
    previous: &[f64],
    time_step_s: f64,
    radiation: Option<(&Radiators, &RadiationConfig)>,
    molecular_w_m_k: Option<&[[f64; 3]]>,
    gate: &CancelGate,
) -> Result<(EnergySolution, f64, f64), ChtError> {
    solve_step_with_fields(domain, fluid, solids, flow, setup, energy, storage,
        previous, time_step_s, radiation, molecular_w_m_k, None, None, gate)
}

/// Shared endpoint iteration for native sensible storage and radiation, with
/// optional source h(T) faces and a whole-march count of actual energy solves.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn solve_step_with_fields(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    energy: &EnergyConfig,
    storage: &[f64],
    previous: &[f64],
    time_step_s: f64,
    radiation: Option<(&Radiators, &RadiationConfig)>,
    molecular_w_m_k: Option<&[[f64; 3]]>,
    enthalpy: Option<AdvectiveEnthalpyField<'_>>,
    mut remaining_solves: Option<&mut usize>,
    gate: &CancelGate,
) -> Result<(EnergySolution, f64, f64), ChtError> {
    let cells = domain.cell_count();
    if previous.len() != cells || storage.len() != cells + setup.compact_components.len() {
        return Err(ChtError::InvalidInput {
            field: "thermal.storage",
            reason: "storage needs cell rates followed by one rate per junction, and one old temperature per cell".into(),
        });
    }
    finite_positive("thermal.time_step_s", time_step_s)?;
    let mut compact = CompactStorageIteration::new(domain, solids, setup, previous, time_step_s, gate)?;
    let mut solve = |setup: &ThermalSetup, rates: &[f64], config: &EnergyConfig| {
        poll(gate)?;
        if let Some(remaining) = remaining_solves.as_deref_mut() {
            *remaining = remaining.checked_sub(1).ok_or_else(|| ChtError::InvalidInput {
                field: "unsteady.material_energy_solves",
                reason: "whole-march source-caloric energy-solve budget exhausted".into(),
            })?;
        }
        // Always the original physical time level, never a constitutive trial.
        let step = PseudoStep {
            coefficient_w_k: &rates[..cells],
            previous,
            junction_coefficient_w_k: &rates[cells..],
        };
        match (molecular_w_m_k, enthalpy) {
            (Some(field), Some(caloric)) => config.solve_step_with_enthalpy(
                domain, fluid, solids, flow, setup, field, caloric, &step, gate,
            ),
            (Some(field), None) => config.solve_step_with_conductivity(
                domain, fluid, solids, flow, setup, field, &step, gate,
            ),
            (None, None) => solve_energy_inner(
                domain, fluid, solids, flow, setup, config, Some(&step), gate,
            ),
            (None, Some(_)) => Err(ChtError::InvalidInput {
                field: "unsteady.material_enthalpy",
                reason: "source-caloric transport requires its original material conductivity".into(),
            }),
        }
    };
    if radiation.is_none() && compact.is_none() {
        return Ok((solve(setup, storage, energy)?, 0.0, 0.0));
    }
    if let Some((_, controls)) = radiation {
        finite_positive("radiation.tolerance", controls.tolerance)?;
        if controls.max_iterations == 0 {
            return Err(ChtError::InvalidInput {
                field: "radiation.max_iterations",
                reason: "must be at least one".into(),
            });
        }
    }
    let maximum_iterations = compact.as_ref().map_or(usize::MAX, |c| c.maximum_iterations())
        .min(radiation.map_or(usize::MAX, |(_, controls)| controls.max_iterations));
    // Source-caloric coefficients stay with their outer owner. Native cell
    // tables and the junction tail refresh their own exact enthalpy secants.
    let mut rates = compact.as_ref().map(|_| storage.to_vec());
    let mut iterate = previous.to_vec();
    let mut endpoint = match radiation {
        Some((radiators, _)) => Some(radiators.endpoint(domain, &iterate, gate)?),
        None => None,
    };
    // The storage-only path needs no radiation arrays or setup clone.
    let radiation_cells = if radiation.is_some() { cells } else { 0 };
    let mut fixed = vec![false; radiation_cells];
    for &(cell, _) in &setup.fixed_temperature {
        if let Some(value) = fixed.get_mut(cell) { *value = true; }
    }
    let mut step = radiation.map(|_| setup.clone());
    let base_sinks = setup.cell_sinks.len();
    let mut tangent_power = vec![0.0; radiation_cells];
    let mut tangent_scale = vec![0.0; radiation_cells];
    let mut linear = *energy;
    let mut total_iterations = 0usize;
    let mut relative_residual = f64::INFINITY;
    let mut last_radiation_residual = f64::INFINITY;
    for _ in 0..maximum_iterations {
        poll(gate)?;
        if let (Some(compact), Some(rates)) = (&mut compact, &mut rates) {
            compact.write_rates(&iterate, rates, gate)?;
        }
        if let (Some(step), Some(endpoint)) = (&mut step, &endpoint) {
            step.cell_sinks.truncate(base_sinks);
            step.cell_sinks.extend_from_slice(&endpoint.sinks);
        }
        let coefficients = rates.as_deref().unwrap_or(storage);
        let mut next = solve(step.as_ref().unwrap_or(setup), coefficients, &linear)?;
        total_iterations = total_iterations.saturating_add(next.report.iterations);
        let supported = match &compact {
            Some(c) => c.supports(&next.temperature, gate)?,
            None => true,
        };
        let storage_residual = if supported {
            compact.as_ref().map(|c| c.residual(setup, &iterate, &next, gate)).transpose()?
        } else {
            None
        };
        let compact_residual = if supported {
            storage_residual.map_or(0.0, |r| r.normalized)
        } else {
            f64::INFINITY
        };
        let mut radiated_w = 0.0;
        let mut correction_w = 0.0;
        let mut radiation_residual = 0.0;
        let mut physical_endpoint = None;
        if let (Some((radiators, _)), Some(endpoint)) = (radiation, endpoint.as_ref()) {
            // Reject an unsupported algebraic predictor before dependent
            // constitutive evaluations; the next trial may still be supported.
            if supported {
                let physical = radiators.endpoint(domain, &next.temperature, gate)?;
                endpoint.write_tangent_power(
                    &next.temperature, &mut tangent_power, &mut tangent_scale, gate,
                )?;
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                let mut change = 0.0f64;
                let mut power_residual = 0.0f64;
                for cell in 0..cells {
                    if cell.is_multiple_of(1024) { poll(gate)?; }
                    let t = next.temperature[cell];
                    lo = lo.min(t);
                    hi = hi.max(t);
                    change = change.max((t - iterate[cell]).abs());
                    let scale = (coefficients[cell] * (t - previous[cell]).abs())
                        .max(setup.power_w.get(cell).copied().unwrap_or(0.0).abs());
                    let defect = physical.power_defect(
                        cell, tangent_power[cell], tangent_scale[cell], scale,
                    )?;
                    power_residual = power_residual.max(defect.relative);
                    if !fixed[cell] { correction_w += defect.difference_w; }
                }
                finite("radiation.outflow_correction_w", correction_w)?;
                let temperature_residual =
                    (change - 64.0 * f64::EPSILON * hi.abs()).max(0.0) / (hi - lo).max(1.0);
                radiation_residual = temperature_residual.max(power_residual);
                radiated_w = physical.radiated_w;
                physical_endpoint = Some(physical);
            } else {
                radiation_residual = f64::INFINITY;
            }
        }
        last_radiation_residual = radiation_residual;
        let radiation_normalized = radiation.map_or(0.0, |(_, c)| radiation_residual / c.tolerance);
        relative_residual = compact_residual.max(radiation_normalized);
        if relative_residual <= 1.0 {
            // Fixed-cell radiation corrections also change reservoir heat;
            // only free-cell corrections enter the net boundary ledger.
            next.report.iterations = total_iterations;
            return Ok((next, radiated_w, correction_w));
        }
        if let Some(residual) = storage_residual
            && residual.physical > 1.0 && residual.constitutive <= 1.0
        {
            // Scaled absolute-temperature residuals can miss small physical
            // heat changes. Tighten the same solve, within the same budget;
            // never waive a junction's local energy gate.
            linear.tolerance = linear.tolerance.min(
                (linear.tolerance * 0.1).max(4.0 * f64::EPSILON),
            );
        }
        let exact_candidate = match &compact {
            Some(c) => c.advance_trial(domain, &mut iterate, &next.temperature, gate)?,
            None => {
                iterate.copy_from_slice(&next.temperature);
                true
            }
        };
        if let Some((radiators, _)) = radiation {
            endpoint = if exact_candidate {
                physical_endpoint
            } else {
                Some(radiators.endpoint(domain, &iterate, gate)?)
            };
        }
    }
    if compact.is_none() {
        return Err(ChtError::SolverNotConverged {
            system: "transient radiation",
            iterations: maximum_iterations,
            relative_residual: last_radiation_residual,
            tolerance: radiation.expect("radiation-only endpoint").1.tolerance,
        });
    }
    Err(ChtError::SolverNotConverged {
        system: "transient compact storage",
        iterations: maximum_iterations,
        relative_residual,
        tolerance: 1.0,
    })
}
