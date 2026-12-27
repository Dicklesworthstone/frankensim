//! Steady Boussinesq natural convection with the finite-volume SIMPLEC flow
//! ([`super::simple_flow`]) and the conservative conjugate energy equation
//! ([`super::solve_energy`]), including OPEN boundaries: `FvBoundary::Outlet`
//! faces are pressure openings that pass flow in either direction (pair them
//! with `ThermalFace::Outflow { backflow_temperature }` for the ambient).
//!
//! # Coupling
//!
//! The momentum equations carry the Boussinesq body force
//! `f = -rho beta (T - T_ref) g` on fluid cells, with pressure measured from
//! the reference hydrostatic state, so an opening at pressure zero is ambient
//! at `T_ref`. The coupling starts from conduction through still fluid with
//! the openings held at their ambient temperature and any radiative heat
//! path included. Each coupling runs `sweeps_per_coupling` SIMPLEC iterations
//! under the current force, then re-solves the energy equation on the
//! current fluxes. Convergence requires, at the same coupling, the SIMPLEC
//! mass and momentum residuals below `flow.tolerance` and the largest
//! temperature change of the energy re-solve below `temperature_tolerance`
//! times the temperature span. A candidate flow is projected BEFORE its
//! thermal acceptance test; the accepted pair is returned without another
//! projection or energy solve. Radiation additionally closes its physical
//! endpoint powers against the solved tangent, using its own relative
//! tolerance and nonlinear iteration budget.
//!
//! # No-claim boundaries
//!
//! Steady laminar Boussinesq flow (`beta |T - T_ref|` small); a configuration
//! above the transition to unsteady convection refuses as `FlowNotSteady`
//! rather than returning a time average. Radiation only as the optional
//! emission to the surroundings; turbulence only through the optional LVEL
//! closure. The SIMPLEC no-claims apply (staircase walls, power-law
//! momentum convection).

use fs_exec::CancelGate;

use super::domain::{FluidProperties, SolidMaterial, VoxelDomain};
use super::energy::{
    EnergyConfig, EnergySolution, ThermalFace, ThermalSetup, solve_energy_inner,
};
use super::flow::FlowField;
use super::radiation::{RadiationConfig, RadiationEndpoint, Radiators, reference_temperature};
use super::simple::{FvFlow, SimpleConfig, Solver, Turbulence, admit};
use super::{ChtError, finite, finite_positive, poll};

/// Boussinesq coupling controls.
#[derive(Debug, Clone, PartialEq)]
pub struct FvBuoyancyConfig {
    /// Gravitational acceleration vector, m/s^2.
    pub gravity_m_s2: [f64; 3],
    /// Signed volumetric expansion coefficient `beta`, 1/K. Negative values
    /// represent fluids that become denser when heated in the admitted range;
    /// zero disables thermal buoyancy. This remains a local linearization.
    pub expansion_per_k: f64,
    /// Temperature of the reference (ambient) state, K.
    pub reference_temperature_k: f64,
    /// Flow rules and SIMPLEC controls; `tolerance` is the flow criterion.
    pub flow: SimpleConfig,
    /// Energy solver controls.
    pub energy: EnergyConfig,
    /// SIMPLEC iterations between energy re-solves.
    pub sweeps_per_coupling: usize,
    /// Coupling budget; radiation, when declared, also bounds these passes
    /// through its own `max_iterations`.
    pub max_couplings: usize,
    /// Largest temperature change of one energy re-solve over the
    /// temperature span, at convergence.
    pub temperature_tolerance: f64,
    /// Optional surface radiation. The same coupled endpoint must satisfy
    /// its relative temperature and physical-power tolerances. The smaller
    /// of `max_couplings` and its `max_iterations` bounds the shared loop.
    pub radiation: Option<RadiationConfig>,
}

impl FvBuoyancyConfig {
    /// Defaults for gravity `gravity_m_s2`, expansion `beta` about
    /// `reference_temperature_k`, with the given flow rules.
    #[must_use]
    pub fn new(
        gravity_m_s2: [f64; 3],
        expansion_per_k: f64,
        reference_temperature_k: f64,
        flow: SimpleConfig,
    ) -> Self {
        Self {
            gravity_m_s2,
            expansion_per_k,
            reference_temperature_k,
            flow,
            energy: EnergyConfig::default(),
            sweeps_per_coupling: 5,
            max_couplings: 4000,
            temperature_tolerance: 1e-7,
            radiation: None,
        }
    }
}

/// Run evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct FvNaturalConvectionReport {
    /// Coupled energy re-solves, excluding the initial conduction seed.
    pub couplings: usize,
    /// SIMPLEC iterations in total.
    pub sweeps: usize,
    /// Mass residual of the last sweep.
    pub mass_residual: f64,
    /// Momentum residual of the last sweep.
    pub momentum_residual: f64,
    /// Largest temperature change of the last energy re-solve over the
    /// temperature span.
    pub temperature_change: f64,
    /// Net heat radiated to the surroundings at the returned temperatures,
    /// W, when radiation is declared.
    pub radiated_w: Option<f64>,
    /// Maximum cellwise physical-minus-tangent radiation defect, normalized
    /// by the original radiation owner's heat scale and roundoff allowance.
    /// Bounded by `radiation.tolerance` when radiation is declared.
    pub radiation_relative_power_defect: Option<f64>,
    /// Add to the solved balance's net outward heat to obtain physical
    /// radiation heat [W]. Fixed-temperature cells' corrections belong to
    /// their thermostats and cancel from this net value.
    pub radiation_net_outflow_correction_w: Option<f64>,
    /// Solved energy residual minus the radiation correction [W]. Without
    /// radiation this is exactly `energy.report.balance.residual_w`.
    pub physical_energy_residual_w: f64,
}

/// Steady natural convection: flow, temperature and evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct FvNaturalConvection {
    /// The converged flow (its report covers the final projection).
    pub flow: FvFlow,
    /// Temperature on exactly `flow.field`.
    pub energy: EnergySolution,
    /// Coupling evidence.
    pub report: FvNaturalConvectionReport,
}

fn body_force(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    config: &FvBuoyancyConfig,
    temperature: &[f64],
) -> Vec<[f64; 3]> {
    (0..domain.cell_count())
        .map(|c| {
            if !domain.is_fluid(c) {
                return [0.0; 3];
            }
            let scale = -fluid.density_kg_m3
                * config.expansion_per_k
                * (temperature[c] - config.reference_temperature_k);
            config.gravity_m_s2.map(|g| scale * g)
        })
        .collect()
}

/// Solve steady Boussinesq natural (or mixed) convection by alternating
/// SIMPLEC sweeps and conjugate energy solves.
///
/// # Errors
/// Input refusals, [`ChtError::FlowNotSteady`] when the coupling budget ends
/// first, [`ChtError::FlowDiverged`], [`ChtError::SolverNotConverged`] when
/// radiation misses its endpoint tolerance, energy-solver refusals (for
/// example flow through a closed thermal face), or [`ChtError::Cancelled`].
pub fn fv_natural_convection(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    setup: &ThermalSetup,
    config: &FvBuoyancyConfig,
    gate: &CancelGate,
) -> Result<FvNaturalConvection, ChtError> {
    admit(domain, fluid, &config.flow)?;
    for g in config.gravity_m_s2 {
        finite("buoyancy.gravity_m_s2", g)?;
    }
    finite("buoyancy.expansion_per_k", config.expansion_per_k)?;
    finite(
        "buoyancy.reference_temperature_k",
        config.reference_temperature_k,
    )?;
    finite_positive(
        "buoyancy.temperature_tolerance",
        config.temperature_tolerance,
    )?;
    if config.sweeps_per_coupling == 0 {
        return Err(ChtError::InvalidInput {
            field: "buoyancy.sweeps_per_coupling",
            reason: "must be at least one".into(),
        });
    }
    let maximum_couplings = if let Some(radiation) = &config.radiation {
        finite_positive("radiation.tolerance", radiation.tolerance)?;
        if radiation.max_iterations == 0 {
            return Err(ChtError::InvalidInput {
                field: "radiation.max_iterations",
                reason: "must be at least one".into(),
            });
        }
        config.max_couplings.min(radiation.max_iterations)
    } else {
        config.max_couplings
    };
    let exposed = match &config.radiation {
        Some(radiation) => Some(Radiators::build(domain, solids, radiation, gate)?),
        None => None,
    };
    // Each energy solve carries the current radiative sinks and, with a
    // turbulence closure, the current eddy conductivity.
    let energy_setup = |radiation: Option<&RadiationEndpoint>, eddy_viscosity: &[f64]| {
        let mut step = setup.clone();
        if let Some(endpoint) = radiation {
            step.cell_sinks.extend_from_slice(&endpoint.sinks);
        }
        if config.flow.turbulence != Turbulence::Laminar {
            step.eddy_conductivity_w_m_k = eddy_viscosity
                .iter()
                .map(|nu_t| fluid.volumetric_heat_capacity() * nu_t / config.flow.turbulent_prandtl)
                .collect();
        }
        step
    };
    let evaluate_radiation = |temperature: &[f64]| -> Result<Option<RadiationEndpoint>, ChtError> {
        exposed.as_ref().map(|radiators| radiators.endpoint(domain, temperature, gate)).transpose()
    };
    let mut solver = Solver::new(domain, fluid, &config.flow);
    // Seed the coupling with conduction through still fluid, the openings
    // held at their ambient temperature: a uniform reference field would
    // carry no buoyancy, hence no flow, and openings without flow anchor no
    // temperature.
    let mut seed = setup.clone();
    for face in &mut seed.faces {
        if let ThermalFace::Outflow {
            backflow_temperature,
        } = *face
        {
            *face = ThermalFace::Temperature(backflow_temperature);
        }
    }
    if let (Some(radiators), Some(radiation)) = (&exposed, &config.radiation) {
        // Radiation may be the only heat-removal path. Use the same first
        // linearization as the prescribed-flow radiation solver so the seed
        // does not require an artificial conductive temperature anchor.
        let reference = radiators.reference(reference_temperature(setup, radiation));
        seed.cell_sinks.extend(
            radiators
                .endpoint(domain, &vec![reference; domain.cell_count()], gate)?
                .sinks,
        );
    }
    let mut temperature = solve_energy_inner(
        domain,
        fluid,
        solids,
        &FlowField::quiescent(domain),
        &seed,
        &config.energy,
        None,
        gate,
    )?
    .temperature;
    let mut radiation_endpoint = evaluate_radiation(&temperature)?;
    // Reuse one pair of radiation work arrays. The seed solve has already
    // admitted the fixed-temperature indices; those thermostats own their
    // own heat corrections rather than the body's net energy residual.
    let radiation_cells = if exposed.is_some() { domain.cell_count() } else { 0 };
    let mut tangent_power = vec![0.0; radiation_cells];
    let mut tangent_scale = vec![0.0; radiation_cells];
    let mut fixed = vec![false; radiation_cells];
    if exposed.is_some() {
        for (index, &(cell, _)) in setup.fixed_temperature.iter().enumerate() {
            if index.is_multiple_of(1024) {
                poll(gate)?;
            }
            fixed[cell] = true;
        }
    }
    let mut residuals = (f64::INFINITY, f64::INFINITY);
    let mut temperature_change = f64::INFINITY;
    let mut radiation_relative_power_defect = 0.0_f64;
    let (mut couplings, mut sweeps) = (0usize, 0usize);
    let tolerance = config.flow.tolerance;
    while couplings < maximum_couplings {
        poll(gate)?;
        couplings += 1;
        solver.set_force(body_force(domain, fluid, config, &temperature));
        for _ in 0..config.sweeps_per_coupling {
            sweeps += 1;
            residuals = solver.sweep(gate)?;
            if !(residuals.0.is_finite() && residuals.1.is_finite()) {
                return Err(ChtError::FlowDiverged { step: sweeps });
            }
        }
        let flow_converged = residuals.0 <= tolerance && residuals.1 <= tolerance;
        if flow_converged {
            // This is the flux field a successful call will actually return.
            // Its thermal response must pass the coupling gate; polishing
            // pressure after that gate could otherwise invalidate the pair.
            let coupled = solver.project(gate)?;
            residuals.1 = residuals.1.max(coupled);
        }
        let energy = solve_energy_inner(
            domain,
            fluid,
            solids,
            &solver.field(),
            &energy_setup(radiation_endpoint.as_ref(), &solver.heat_eddy_viscosity()),
            &config.energy,
            None,
            gate,
        )?;
        let next_radiation = evaluate_radiation(&energy.temperature)?;
        let (lo, hi) = energy
            .temperature
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| {
                (lo.min(*t), hi.max(*t))
            });
        let change = energy
            .temperature
            .iter()
            .zip(&temperature)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        temperature_change = change / (hi - lo).max(f64::MIN_POSITIVE);
        radiation_relative_power_defect = 0.0;
        let mut radiation_correction_w = 0.0;
        if let (Some(applied), Some(endpoint)) = (&radiation_endpoint, &next_radiation) {
            applied.write_tangent_power(
                &energy.temperature, &mut tangent_power, &mut tangent_scale, gate,
            )?;
            for cell in 0..radiation_cells {
                if cell.is_multiple_of(1024) {
                    poll(gate)?;
                }
                let defect = endpoint.power_defect(
                    cell,
                    tangent_power[cell],
                    tangent_scale[cell],
                    setup.power_w.get(cell).copied().unwrap_or(0.0).abs(),
                )?;
                radiation_relative_power_defect =
                    radiation_relative_power_defect.max(defect.relative);
                if !fixed[cell] {
                    radiation_correction_w += defect.difference_w;
                }
            }
        }
        let physical_energy_residual_w =
            energy.report.balance.residual_w - radiation_correction_w;
        finite("radiation.net_outflow_correction_w", radiation_correction_w)?;
        finite("radiation.physical_energy_residual_w", physical_energy_residual_w)?;
        let radiation_converged = config.radiation.as_ref().is_none_or(|radiation| {
            temperature_change <= radiation.tolerance
                && radiation_relative_power_defect <= radiation.tolerance
        });
        if flow_converged
            && temperature_change <= config.temperature_tolerance
            && radiation_converged
        {
            poll(gate)?;
            let radiated_w = next_radiation.as_ref().map(|endpoint| endpoint.radiated_w);
            // The accepted flow and heat already share one projected epoch.
            // Reporting it must not launch another pressure or energy solve.
            energy.admit_kelvin(gate)?;
            let flow = solver.finish_projected(fluid, sweeps, residuals);
            return Ok(FvNaturalConvection {
                flow,
                energy,
                report: FvNaturalConvectionReport {
                    couplings,
                    sweeps,
                    mass_residual: residuals.0,
                    momentum_residual: residuals.1,
                    temperature_change,
                    radiated_w,
                    radiation_relative_power_defect:
                        radiated_w.map(|_| radiation_relative_power_defect),
                    radiation_net_outflow_correction_w:
                        radiated_w.map(|_| radiation_correction_w),
                    physical_energy_residual_w,
                },
            });
        }
        temperature = energy.temperature;
        radiation_endpoint = next_radiation;
    }
    if residuals.0 <= tolerance
        && residuals.1 <= tolerance
        && temperature_change <= config.temperature_tolerance
        && let Some(radiation) = &config.radiation
        && (temperature_change > radiation.tolerance
            || radiation_relative_power_defect > radiation.tolerance)
    {
        return Err(ChtError::SolverNotConverged {
            system: "natural convection radiation",
            iterations: couplings,
            relative_residual: temperature_change.max(radiation_relative_power_defect),
            tolerance: radiation.tolerance,
        });
    }
    Err(ChtError::FlowNotSteady {
        steps: sweeps,
        last_change: residuals.0.max(residuals.1).max(temperature_change),
        tolerance,
    })
}
