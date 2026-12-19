//! Fan-speed chain rule for the admitted single-fan quadratic-loss network.
//!
//! Fan affinity gives p(q,s)=s^2 p(q/s,1); every passive edge has drop R q|q|.
//! Thus q_e(s)=s q_e(1) and p_v(s)=s^2 p_v(1), including reverse-oriented
//! edges. Mixing fractions remain fixed, capacity rates and Reynolds numbers
//! scale with s, and dln(h)/dln(s)=dln(Nu)/dln(Re) at fixed fluid/geometry.
//! This is NOT a derivative for arbitrary pressure controls, flow-dependent
//! resistance, fan heating, multiple independent fans or topology switches.

use super::*;
use fs_airflow::graph::thermal::coupled_transport::sensitivity::CoupledObjective;
use fs_convection::NusseltEvaluation;

mod hydraulics;

/// Retain old conditional controls together with the new total speed control.
/// Deref preserves existing internal consumers of the conditional gradient.
#[derive(Debug)]
pub(super) struct CoolingGradient {
    thermal: CoupledGradient,
    speed: Option<SpeedGradient>,
    hydraulic: Option<hydraulics::HydraulicGradient>,
}

impl std::ops::Deref for CoolingGradient {
    type Target = CoupledGradient;
    fn deref(&self) -> &Self::Target {
        &self.thermal
    }
}

#[derive(Debug)]
enum SpeedGradient {
    Available {
        flow: f64,
        convection: f64,
        total: f64,
    },
    Unavailable,
}

impl CoolingGradient {
    /// Local derivative at this evaluation, never a feasibility prediction.
    pub(super) fn log_speed(&self) -> Option<f64> {
        match &self.speed {
            Some(SpeedGradient::Available { total, .. }) => Some(*total),
            _ => None,
        }
    }

    pub(super) fn hydraulic_json(&self) -> Result<String> {
        match &self.hydraulic {
            Some(gradient) => gradient.render(),
            None => Ok("{\"status\":\"unavailable\",\"reason\":\"individual hydraulic controls require a once-through steady evaluation, nonzero flows and reservoir exchanges, and admitted smooth fan/convection derivatives; conditional gradients are retained\"}".into()),
        }
    }

    pub(super) fn speed_json(&self) -> Result<String> {
        match &self.speed {
            None => Ok("null".into()),
            Some(SpeedGradient::Unavailable) => Ok(
                "{\"status\":\"unavailable\",\"reason\":\"a convection card has no admitted Reynolds derivative here; conditional thermal gradients are retained\"}".into(),
            ),
            Some(SpeedGradient::Available { flow, convection, total }) => Ok(format!(
                "{{\"status\":\"available\",\"method\":\"fan-affinity-coupled-adjoint\",\"dobjective_dlog_speed_ratio_k\":{},\"capacity_contribution_k\":{},\"convection_contribution_k\":{},\"scope\":\"steady selected temperature objective; single affinity-scaled fan bank and fixed quadratic losses; full solid/air feedback and smooth-card Reynolds response; fixed geometry, material laws, source loads and fluid properties; local derivative only, not a finite speed-change or safety bound\"}}",
                num(*total)?, num(*flow)?, num(*convection)?,
            )),
        }
    }
}

/// Complete the SAME fan-affinity chain rule for a checked total thermal
/// gradient supplied by the radiation wall-feedback solve. The capacity term
/// must already include that feedback. No frozen-radiation reconstruction or
/// second solid adjoint is performed here.
pub(super) fn from_flow_response(
    request: &Request,
    cx: &Cx<'_>,
    names: &[&str],
    derivations: &[convection::Derived],
    thermal: CoupledGradient,
    log_flow_scale: f64,
) -> Result<CoolingGradient> {
    poll(cx)?;
    if request.fan.is_none() {
        return Ok(CoolingGradient {
            thermal,
            speed: None,
            hydraulic: None,
        });
    }
    let Some(convection) = convection_contribution(cx, names, derivations, &thermal.log_htc)?
    else {
        return Ok(CoolingGradient {
            thermal,
            speed: Some(SpeedGradient::Unavailable),
            hydraulic: None,
        });
    };
    let total = checked(log_flow_scale + convection)?;
    Ok(CoolingGradient {
        thermal,
        speed: Some(SpeedGradient::Available {
            flow: log_flow_scale,
            convection,
            total,
        }),
        hydraulic: None,
    })
}

/// Complete fan affinity for a physical endpoint/history gradient without
/// changing its storage coordinate. The supplied capacity and HTC gradients
/// must already include every solid/air/radiation feedback path and direct h
/// carry. This contraction neither reconstructs nor solves a solid endpoint.
pub(super) fn log_speed_from_flow_response(
    cx: &Cx<'_>,
    names: &[&str],
    derivations: &[convection::Derived],
    log_htc: &[f64],
    log_flow_scale: f64,
) -> Result<Option<f64>> {
    convection_contribution(cx, names, derivations, log_htc)?
        .map(|convection| checked(log_flow_scale + convection))
        .transpose()
}

fn convection_contribution(
    cx: &Cx<'_>,
    names: &[&str],
    derivations: &[convection::Derived],
    log_htc: &[f64],
) -> Result<Option<f64>> {
    poll(cx)?;
    if names.len() != log_htc.len() {
        return Err(bad(
            "fan derivative requires the exact coupled region ordering",
        ));
    }
    let mut slopes = BTreeMap::new();
    for derived in derivations {
        poll(cx)?;
        let Some(slope) = reynolds_elasticity(&derived.nu)? else {
            return Ok(None);
        };
        slopes.insert(derived.surface.as_str(), slope);
    }
    let mut contribution = 0.0;
    for (name, gradient) in names.iter().zip(log_htc) {
        poll(cx)?;
        // A declared scalar HTC stays constant as the fan speed changes.
        contribution =
            checked(contribution + checked(gradient * slopes.get(name).copied().unwrap_or(0.0))?)?;
    }
    Ok(Some(contribution))
}

/// Use exactly one coupled adjoint. The common-flow extension needs one extra
/// air-only reverse sweep, not additional perturbed hydraulic or solid solves.
#[allow(clippy::too_many_arguments)]
pub(super) fn pullback(
    request: &Request,
    cx: &Cx<'_>,
    binding: &CoupledLinearization<'_, '_>,
    objective: &CoupledObjective,
    names: &[&str],
    derivations: &[convection::Derived],
) -> Result<CoolingGradient> {
    if let Some(gradient) =
        hydraulics::try_pullback(request, cx, binding, objective, names, derivations)?
    {
        return Ok(gradient);
    }
    let config = InterfaceSolveConfig {
        max_iterations: request.limits.derivative,
        absolute_tolerance: request.limits.relative,
        relative_tolerance: request.limits.relative,
        relaxation: request.limits.relaxation,
    };
    if request.fan.is_none() {
        return Ok(CoolingGradient {
            thermal: binding
                .pullback_iqn(cx, objective, config, acceleration::POLICY)
                .map_err(producer)?,
            speed: None,
            hydraulic: None,
        });
    }
    let mut slopes = BTreeMap::new();
    for derived in derivations {
        poll(cx)?;
        let Some(slope) = reynolds_elasticity(&derived.nu)? else {
            return Ok(CoolingGradient {
                thermal: binding
                    .pullback_iqn(cx, objective, config, acceleration::POLICY)
                    .map_err(producer)?,
                speed: Some(SpeedGradient::Unavailable),
                hydraulic: None,
            });
        };
        slopes.insert(derived.surface.as_str(), slope);
    }
    let result = binding
        .pullback_flow_scale_iqn(cx, objective, config, acceleration::POLICY)
        .map_err(producer)?;
    if names.len() != result.thermal.log_htc.len() {
        return Err(bad(
            "fan derivative requires the exact coupled region ordering",
        ));
    }
    let mut convection = 0.0;
    for (name, gradient) in names.iter().zip(&result.thermal.log_htc) {
        poll(cx)?;
        // Declared scalar h is independent of speed, not an unknown slope.
        let slope = slopes.get(name).copied().unwrap_or(0.0);
        convection = checked(convection + checked(gradient * slope)?)?;
    }
    let total = checked(result.log_flow_scale + convection)?;
    poll(cx)?;
    Ok(CoolingGradient {
        thermal: result.thermal,
        speed: Some(SpeedGradient::Available {
            flow: result.log_flow_scale,
            convection,
            total,
        }),
        hydraulic: None,
    })
}

/// The admitted card owns both the formula derivative and its validity limits.
/// Missing smooth derivatives stay unavailable, never silently zero.
fn reynolds_elasticity(evaluation: &NusseltEvaluation) -> Result<Option<f64>> {
    evaluation.reynolds_elasticity().map_err(producer)
}

fn checked(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(producer("nonfinite fan-speed sensitivity"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_convection::{CorrelationId, CorrelationInputs, ThermalDirection, evaluate};

    #[test]
    fn analytic_reynolds_slopes_match_the_real_card_evaluator() {
        let eps = 1e-5_f64;
        for (card, re, pr) in [
            (CorrelationId::CircularDuctLaminarCwt, 1000.0, 0.72),
            (CorrelationId::RectangularDuctLaminarCwt, 1000.0, 0.72),
            (CorrelationId::CircularDuctHausen, 100.0, 0.72),
            (CorrelationId::CircularDuctHausen, 1000.0, 0.72),
            (CorrelationId::DittusBoelter, 50_000.0, 0.72),
            (CorrelationId::Gnielinski, 20_000.0, 0.72),
            (CorrelationId::Gnielinski, 20_000.0, 7.0),
        ] {
            let run = |r| {
                evaluate(
                    card,
                    CorrelationInputs::forced(r, pr)
                        .with_length_ratio(1000.0)
                        .with_aspect_ratio(0.5)
                        .with_direction(ThermalDirection::HeatingFluid),
                )
                .unwrap()
            };
            let nominal = run(re);
            let plus = run(re * eps.exp()).evidence().value;
            let minus = run(re * (-eps).exp()).evidence().value;
            let expected = (plus.ln() - minus.ln()) / (2.0 * eps);
            let actual = reynolds_elasticity(&nominal).unwrap().unwrap();
            assert!(
                (actual - expected).abs() < 1e-8,
                "{card:?}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn source_table_does_not_acquire_a_fabricated_smooth_derivative() {
        let table = evaluate(
            CorrelationId::RectangularDuctLaminarCwtDevelopingPr072,
            CorrelationInputs::forced(1000.0, 0.72)
                .with_length_ratio(24.0)
                .with_aspect_ratio(0.5),
        )
        .unwrap();
        assert_eq!(reynolds_elasticity(&table).unwrap(), None);
    }
}
