//! Converged limited convection for the native constant-Cp energy equation.
//!
//! The existing upwind matrix carries a deferred minmod face correction.
//! Refreshing that correction is part of the solve, including at the accepted
//! endpoint; a single frozen correction is not a converged transport solution.
//! The same shared face sampler is used for source enthalpy. See Thakur & Shyy,
//! Numerical Heat Transfer B 24 (1993), for deferred correction and consistent
//! interior face treatment: <https://ntrs.nasa.gov/citations/19930071174>.
//!
//! This changes spatial convection only. Boundary stencils remain donor-cell;
//! no general multidimensional maximum principle or temporal-order claim follows.

use super::{
    ChtError, ConvectionScheme, EnergyConfig, EnergySolution, FlowField, FluidProperties,
    PseudoStep, SolidMaterial, ThermalSetup, VoxelDomain, solve_energy_field_once,
};
use fs_exec::CancelGate;

const MAX_RECONSTRUCTION_ITERATIONS: usize = 200;

fn span(temperature: &[f64]) -> (f64, f64) {
    temperature.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY),
        |(lo, hi), &t| (lo.min(t), hi.max(t)),
    )
}

/// Native temperature transport needs no inferred material chart: constant Cp
/// factors out of minmod. Molecular coefficients, old-time storage, sources,
/// compact components and contact laws retain their original owners.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve(
    domain: &VoxelDomain,
    fluid: &FluidProperties,
    solids: &[SolidMaterial],
    flow: &FlowField,
    setup: &ThermalSetup,
    config: &EnergyConfig,
    step: Option<&PseudoStep<'_>>,
    nonlinear: Option<(&[f64], Option<&[f64]>)>,
    molecular_conductivity: Option<&[[f64; 3]]>,
    evaluate_only: bool,
    gate: &CancelGate,
) -> Result<EnergySolution, ChtError> {
    super::super::poll(gate)?;
    if evaluate_only {
        // An outer conductivity/material owner asks about this unchanged
        // candidate. Reconstruct from it and evaluate; never solve it away.
        return solve_energy_field_once(
            domain, fluid, solids, flow, setup, config, step, nonlinear,
            molecular_conductivity, None, true, gate,
        );
    }

    // A native upwind solve admits all original inputs and gives a robust
    // starting field without inventing a temperature or altering the history.
    let seed_config = EnergyConfig { scheme: ConvectionScheme::Upwind, ..*config };
    let mut solution = solve_energy_field_once(
        domain, fluid, solids, flow, setup, &seed_config, step, nonlinear,
        molecular_conductivity, None, false, gate,
    )?;
    let mut iterations = solution.report.iterations;
    let mut linear_config = *config;
    let mut endpoint_residual = f64::INFINITY;
    // Whether the inner solve still reaches the tolerances it is asked for.
    let mut resolvable = true;
    // While the correction still moves, a step is solved only this well: a
    // hundredth of the last relative change. Solving each one to the caller's
    // tolerance costs most of the work and is undone by the next correction.
    let mut step_tolerance = {
        let (lo, hi) = span(&solution.temperature);
        1e-4 * (hi - lo) / hi.abs().max(lo.abs())
    };

    for _ in 0..MAX_RECONSTRUCTION_ITERATIONS {
        super::super::poll(gate)?;
        let step_config = EnergyConfig {
            tolerance: step_tolerance.max(linear_config.tolerance),
            ..linear_config
        };
        let next = solve_energy_field_once(
            domain, fluid, solids, flow, setup, &step_config, step,
            Some((&solution.temperature, Some(&solution.temperature))), molecular_conductivity,
            None, false, gate,
        )?;
        iterations = iterations.saturating_add(next.report.iterations);
        let (lo, hi) = span(&next.temperature);
        let change = next.temperature.iter().zip(&solution.temperature)
            .fold(0.0_f64, |maximum, (a, b)| maximum.max((a - b).abs()));
        // An accepted solve reports a residual above its tolerance only at
        // its rounding floor.
        let attained = next.report.relative_residual <= step_config.tolerance;
        solution = next;
        // At a nearly uniform Kelvin field the span can be smaller than an
        // ULP. This allowance only proposes an endpoint check; it does not
        // relax either of the original acceptance residuals below.
        let proposal_roundoff = 32.0 * f64::EPSILON * lo.abs().max(hi.abs());
        if change > 1e-10 * (hi - lo).max(1e-12) + proposal_roundoff {
            step_tolerance = step_tolerance.min(0.01 * change / hi.abs().max(lo.abs()));
            continue;
        }
        // This rebuilds the same conservative face law at the UNCHANGED new
        // temperature. Both algebraic and local physical heat residuals must
        // satisfy the caller's tolerance; small iterate changes alone do not.
        match solve_energy_field_once(
            domain, fluid, solids, flow, setup, config, step,
            Some((&solution.temperature, Some(&solution.temperature))), molecular_conductivity,
            None, true, gate,
        ) {
            Ok(mut accepted) => {
                accepted.report.iterations = iterations;
                super::super::poll(gate)?;
                return Ok(accepted);
            }
            Err(ChtError::SolverNotConverged {
                system: "energy conductivity endpoint" | "energy conductivity heat",
                relative_residual,
                ..
            }) => {
                endpoint_residual = relative_residual;
                if step_tolerance > linear_config.tolerance {
                    step_tolerance = 0.0;
                    continue;
                }
                // Tighten only the inner solve; the physical acceptance
                // tolerance and the original accounting window stay fixed.
                // Below its rounding floor a tighter inner solve cannot help:
                // return to the last tolerance it reached and let further
                // corrections settle.
                if !attained {
                    linear_config.tolerance = config.tolerance.min(10.0 * linear_config.tolerance);
                    resolvable = false;
                } else if resolvable && 0.1 * linear_config.tolerance > 0.0 {
                    linear_config.tolerance *= 0.1;
                }
            }
            Err(error) => return Err(error),
        }
    }
    Err(ChtError::SolverNotConverged {
        system: "energy limited convection",
        iterations: MAX_RECONSTRUCTION_ITERATIONS,
        relative_residual: endpoint_residual,
        tolerance: config.tolerance,
    })
}
