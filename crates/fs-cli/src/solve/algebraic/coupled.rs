//! Product projection of the actual solid/air residual, not a frozen-solid
//! solve. This path assesses the published field without changing its physical
//! temperature, fluxes, air march, mesh-ladder row or energy balance.

use fs_airflow::conjugate::{AirPath, goal::CoupledGoalError};
use fs_conduction::adjoint::{LinearGoalAnalysisConfig, RobinFeedbackAnalysisConfig};
use fs_conduction::{ConductionProblem, LinearConfig, ThermalInterfaces};
use fs_exec::Cx;
use fs_solver::goal::feedback::{FeedbackResidualLimits, FeedbackResidualReport};
use fs_solver::goal::inverse::spectral::SpectralInverseLimits;

pub(super) mod publication;

use super::{
    MaximumEvidence, PropagatedTerm, SolveRefusal, conduction_error, json_string, number,
    optional_number, reported_interval, reported_value,
};

const SCHEMA: &str = "frankensim.cli.coupled-maximum-evidence.v1";
const METHOD: &str = "outward-coupled-linear-maximum-enclosure";
const SCOPE: &str = "assessment of the published stored linear solid/air system; all downstream air references vary with the walls, while geometry, flow, material coefficients and transport properties are fixed; residual and response-solve rounding are included; no correction, coefficient-assembly, continuum, nonlinear/radiation or physical-validation claim; Estimated";

/// These caps cover the additional coupled analysis, not total allocator peak.
/// Response iterations are shared by every port, never multiplied per branch.
fn policy(
    memory_bytes: u64,
    solid: LinearGoalAnalysisConfig,
    linear: LinearConfig,
) -> RobinFeedbackAnalysisConfig {
    let count = |divisor| usize::try_from(memory_bytes / divisor).unwrap_or(usize::MAX);
    RobinFeedbackAnalysisConfig {
        residual: FeedbackResidualLimits {
            solid: solid.residual_limits,
            max_ports: 64,
            max_transfer_nonzeros: count(128),
            max_response_entries: count(64),
            max_verification_entries: count(8),
        },
        max_response_iterations: linear.max_iterations,
        max_lowering_entries: count(16),
    }
}

/// The fallback proves the SAME stored coupled equation, without changing the
/// field or its physical solve. Existing successful evidence stays byte-for-byte
/// unchanged; new witnesses carry their own schema inside solver_control.
/// Export/resume continue to read old sealed evidence without upgrading it.
fn spectral_policy(
    memory_bytes: u64,
    config: RobinFeedbackAnalysisConfig,
) -> SpectralInverseLimits {
    SpectralInverseLimits {
        system: config.residual.solid,
        // Sparse maps, factors, Gram residuals and an owned CSR share this
        // logical-record cap. Leave room for the existing solid/air analysis;
        // this is conservative storage admission, not measured peak RSS.
        max_storage_entries: usize::try_from(memory_bytes / 128).unwrap_or(usize::MAX),
        // NOT a second allowance: the lower-layer wrapper deducts ordinary
        // residual passes and the proposal scan, then shares the remainder
        // across every shift attempt and the optional port-Schur check.
        max_work_entries: config.residual.max_verification_entries,
        max_shift_attempts: 16,
    }
}

fn spectral_fields(
    report: &FeedbackResidualReport,
    limits: SpectralInverseLimits,
) -> Result<String, SolveRefusal> {
    let Some(proof) = report.solid_spectral() else {
        return Ok(String::new());
    };
    Ok(format!(
        ",\"solid_spectral\":{{\"schema\":\"frankensim.cli.spectral-inverse-evidence.v1\",\"method\":\"outward-shifted-gram\",\"stop\":{},\"shift\":{},\"defect_upper\":{},\"coercivity_lower\":{},\"work_entries\":{},\"peak_storage_entries\":{},\"shift_attempts\":{},\"max_shared_verification_entries\":{},\"max_storage_entries\":{},\"max_shift_attempts\":{},\"scope\":\"stored-matrix inverse proof; logical storage, not peak RSS\"}}",
        json_string(&format!("{:?}", proof.stop())),
        optional_number(proof.shift())?,
        optional_number(proof.defect_upper())?,
        optional_number(proof.coercivity_lower())?,
        proof.work_entries(),
        proof.peak_storage_entries(),
        proof.shift_attempts(),
        limits.max_work_entries,
        limits.max_storage_entries,
        limits.max_shift_attempts,
    ))
}

fn cancelled() -> SolveRefusal {
    conduction_error(
        "cli-solve-cancelled",
        "coupled maximum analysis was cancelled",
        "rerun the solve; no partial coupled evidence was published",
    )
}

// The QoI uncertainty reason has a bounded size. Keep the complete diagnostic
// in solver_control and give the budget a short, stable explanation.
fn gap(
    stage: &str,
    diagnostic: String,
    requested: Option<f64>,
    response_iterations: Option<usize>,
) -> Result<MaximumEvidence, SolveRefusal> {
    Ok(MaximumEvidence {
        term: Some(PropagatedTerm::Unmeasured {
            reason: format!(
                "full solid/air maximum {stage} unavailable; see coupled solver_control reason; no frozen-solid or tolerance fallback"
            ),
        }),
        control_json: Some(format!(
            "{{\"schema\":{},\"status\":\"coupled-analysis-unavailable\",\"mode\":\"assessment-only\",\"goal_met\":false,\"correction_supported\":false,\"candidate_accepted\":false,\"requested_tolerance_k\":{},\"primal_iterations\":0,\"response_iterations\":{},\"reason\":{},\"scope\":{}}}",
            json_string(SCHEMA),
            optional_number(requested)?,
            response_iterations.map_or_else(|| "null".to_string(), |count| count.to_string()),
            json_string(&diagnostic),
            json_string(SCOPE),
        )),
        primal_iterations: 0,
        linear_work: None,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn maximum_evidence(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    paths: &[AirPath],
    linear: LinearConfig,
    temperature: &[f64],
    vertices: &[usize],
    memory_bytes: u64,
    solid_config: LinearGoalAnalysisConfig,
    requested_k: f64,
) -> Result<MaximumEvidence, SolveRefusal> {
    cx.checkpoint().map_err(|_| cancelled())?;
    let config = policy(memory_bytes, solid_config, linear);
    let requested = (requested_k.is_finite() && requested_k > 0.0).then_some(requested_k);
    let analyzer = match fs_airflow::conjugate::goal::maximum::prepare_linear_maximum(
        cx,
        problem,
        interfaces,
        paths,
        linear,
        temperature,
        solid_config,
        config,
    ) {
        Ok(analyzer) => analyzer,
        Err(
            CoupledGoalError::Interrupted
            | CoupledGoalError::Solid(fs_conduction::ConductionError::Cancelled { .. })
            | CoupledGoalError::Air(fs_airflow::AirflowError::Cancelled { .. }),
        ) => {
            return Err(cancelled());
        }
        Err(error) => {
            // Preparation may have spent response work before refusing. An
            // ordinary input/range/limit refusal is not a zero-work success.
            // It is a typed gap, never a frozen-solid or tolerance fallback.
            cx.checkpoint().map_err(|_| cancelled())?;
            return gap(
                "preparation",
                format!(
                    "full solid/air maximum preparation refused: {error}; preparation work is unavailable"
                ),
                requested,
                None,
            );
        }
    };
    let spectral_limits = spectral_policy(memory_bytes, config);
    // Comparison/dense inverse evidence is still preferred. Only a missing
    // solid inverse invokes the bounded sparse verifier, including n > 256.
    let analysis = match analyzer.analyze_maximum_with_spectral_fallback(
        cx,
        temperature,
        vertices,
        spectral_limits,
    ) {
        Ok(analysis) => analysis,
        Err(fs_conduction::ConductionError::Cancelled { .. }) => return Err(cancelled()),
        Err(error) => {
            cx.checkpoint().map_err(|_| cancelled())?;
            return gap(
                "evaluation",
                format!("full solid/air maximum evaluation refused: {error}"),
                requested,
                Some(analyzer.response_iterations()),
            );
        }
    };
    let coupled = analysis.coupled();
    let response_defect = coupled
        .response_residual_infinity_upper()
        .iter()
        .copied()
        .reduce(f64::max);
    let goal_met = requested.is_some_and(|tolerance| analysis.meets_absolute_tolerance(tolerance));
    let bound = analysis.algebraic_half_width_k();
    let interval = match analysis.interval_k() {
        Some([lo, hi]) => format!("[{},{}]", number(lo)?, number(hi)?),
        None => "null".to_string(),
    };
    let status = if bound.is_none() {
        "coupled-bound-unavailable"
    } else if goal_met {
        "coupled-goal-tolerance"
    } else {
        "coupled-goal-unresolved"
    };
    let mut detail = format!(
        "{SCHEMA}; published mesh and temperature field; {} independent air paths, {} ordered Robin ports, {} selected vertices ({} free); nominal {:e} K, interval {}; full coupled residual infinity upper {:e}, solid inverse {}, feedback gain {}, coupled inverse {}, inverse route {}, port Schur inverse {}, disposition {:?}; {} response iterations shared across all ports (cap {}); {} response residuals checked; no new primal solve or field mutation; requested allowance {}, goal met {}; {SCOPE}",
        paths.len(),
        analyzer.ports().len(),
        vertices.len(),
        analysis.free_vertices(),
        analysis.nominal_k(),
        reported_interval(analysis.interval_k()),
        coupled.residual_infinity_upper(),
        reported_value(coupled.solid_inverse_infinity_upper()),
        reported_value(coupled.gain_infinity_upper()),
        reported_value(coupled.coupled_inverse_infinity_upper()),
        coupled
            .inverse_method()
            .map_or("unavailable", |method| method.tag()),
        reported_value(coupled.schur_inverse_infinity_upper()),
        coupled.status(),
        analysis.response_iterations(),
        config.max_response_iterations,
        coupled.response_residual_infinity_upper().len(),
        requested.map_or_else(|| "unspecified".to_string(), |k| format!("{k} K")),
        goal_met,
    );
    let spectral_evidence = spectral_fields(coupled, spectral_limits)?;
    if !spectral_evidence.is_empty() {
        detail.push_str("; sparse inverse witness: ");
        detail.push_str(&spectral_evidence[1..]);
    }
    let term = match bound {
        Some(half_width_k) => PropagatedTerm::Measured {
            half_width_k,
            method: METHOD,
            detail,
            vertices: Vec::new(),
        },
        None => PropagatedTerm::Unmeasured {
            reason: format!(
                "no finite coupled maximum bound: {:?}; a failed sufficient check is not a singularity claim; see coupled solver_control for residual, inverse and response diagnostics; no frozen-solid or tolerance fallback",
                coupled.status()
            ),
        },
    };
    let inverse_method = coupled
        .inverse_method()
        .map(|method| json_string(method.tag()))
        .unwrap_or_else(|| "null".to_string());
    let control_json = format!(
        "{{\"schema\":{},\"status\":{},\"mode\":\"assessment-only\",\"goal_met\":{},\"correction_supported\":false,\"candidate_accepted\":false,\"requested_tolerance_k\":{},\"initial_bound_k\":{},\"final_bound_k\":{},\"maximum_interval_k\":{},\"primal_iterations\":0,\"response_iterations\":{},\"max_response_iterations\":{},\"max_stability_iterations\":{},\"air_paths\":{},\"ports\":{},\"coupled_residual_infinity_upper\":{},\"solid_inverse_infinity_upper\":{},\"feedback_gain_infinity_upper\":{},\"coupled_inverse_infinity_upper\":{},\"maximum_response_residual_upper\":{},\"inverse_method\":{},\"schur_inverse_infinity_upper\":{},\"bound_status\":{},\"scope\":{}{spectral_evidence}}}",
        json_string(SCHEMA),
        json_string(status),
        goal_met,
        optional_number(requested)?,
        optional_number(bound)?,
        optional_number(bound)?,
        interval,
        analysis.response_iterations(),
        config.max_response_iterations,
        solid_config.max_stability_iterations,
        paths.len(),
        analyzer.ports().len(),
        number(coupled.residual_infinity_upper())?,
        optional_number(coupled.solid_inverse_infinity_upper())?,
        optional_number(coupled.gain_infinity_upper())?,
        optional_number(coupled.coupled_inverse_infinity_upper())?,
        optional_number(response_defect)?,
        inverse_method,
        optional_number(coupled.schur_inverse_infinity_upper())?,
        json_string(&format!("{:?}", coupled.status())),
        json_string(SCOPE),
    );
    cx.checkpoint().map_err(|_| cancelled())?;
    Ok(MaximumEvidence {
        term: Some(term),
        control_json: Some(control_json),
        primal_iterations: 0,
        linear_work: None,
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod spectral_tests;
