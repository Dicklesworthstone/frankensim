//! The `stability` question of `thermal` (FE bead B-W1-THERM-01S): what the
//! conductors do at the full current, from their energy balance and not from
//! how the iteration behaves. `fs_acnet_thermal::stability` answers it; this
//! module reads the question and writes the answer.
//!
//! An equilibrium goes into the receipt. Everything else means that the network
//! has no steady state to report, so it goes into the refusal.

use fs_acnet::NetworkSpec;
use fs_acnet_thermal::stability::{
    ConductorBalance, Equilibrium, Outcome, Question, StabilityControls, StabilityError,
    TrajectoryPoint, Transient, TransientEnd, classify,
};
use fs_acnet_thermal::{ElectrothermalState, Installation};

use super::{Refusal, Thermal, cancelled, items, stated};
use crate::acnet_command::nonlinear::{count, number};
use crate::acnet_command::{Failure, bad, in_cx, num, object, quote, refused, string};
use crate::json_read::JsonValue as J;

/// How far the temperatures of the two solutions may lie apart, K. Equilibria
/// of one installation differ by far more.
const SAME_STATE_K: f64 = 0.1;

/// The parsed question. Every list is in the order of the conductors: by
/// installation, and by cable or part within it.
pub(super) struct Asked {
    controls: StabilityControls,
    /// The installation and the cable or part of each.
    names: Vec<(String, String)>,
    limits_k: Vec<f64>,
    capacity: Vec<f64>,
    start_k: Option<Vec<f64>>,
}

/// An equilibrium, and its member of the `thermal` object with the comma before.
pub(super) struct Answer {
    temperatures_k: Vec<f64>,
    pub(super) fields: String,
}

pub(super) fn parse(value: &J, installations: &[Installation]) -> Result<Asked, Failure> {
    let path = "thermal.stability";
    let keys = [
        "temperature_tolerance_k",
        "newton_max_iterations",
        "least_current_step",
        "largest_jump_k",
        "transient_tolerance_k",
        "end_time_s",
        "max_time_steps",
        "conductors",
    ];
    object(value, &keys, path)?;
    let names: Vec<(String, String)> = installations
        .iter()
        .flat_map(|installation| {
            let conductors = installation.cables.conductors().into_iter();
            conductors.map(|(name, _)| (installation.id.clone(), name.to_string()))
        })
        .collect();
    let mut rows: Vec<Option<[Option<f64>; 3]>> = vec![None; names.len()];
    for (i, row) in items(value, "conductors", path)?.iter().enumerate() {
        let path = format!("{path}.conductors[{i}]");
        let keys = [
            "installation",
            "cable",
            "limit_k",
            "heat_capacity_j_per_m_k",
            "start_k",
        ];
        object(row, &keys, &path)?;
        let name = (
            string(row, "installation", &path)?,
            string(row, "cable", &path)?,
        );
        let at = names.iter().position(|known| *known == name);
        let Some(slot) = at.map(|at| &mut rows[at]).filter(|slot| slot.is_none()) else {
            return Err(bad(format!(
                "{path} names cable {:?} of installation {:?}, which the block does not have or names twice",
                name.1, name.0
            )));
        };
        *slot = Some([
            Some(number(row, "limit_k", &path)?),
            Some(number(row, "heat_capacity_j_per_m_k", &path)?),
            stated(row, "start_k", &path)?,
        ]);
    }
    if let Some(missing) = rows.iter().position(Option::is_none) {
        let (installation, cable) = &names[missing];
        return Err(bad(format!(
            "{path}.conductors leaves out cable {cable:?} of installation {installation:?}"
        )));
    }
    let column =
        |k: usize| -> Vec<f64> { rows.iter().flatten().filter_map(|row| row[k]).collect() };
    let start_k = column(2);
    if !start_k.is_empty() && start_k.len() != names.len() {
        return Err(bad(format!(
            "{path}.conductors states start_k for some conductors only"
        )));
    }
    Ok(Asked {
        controls: StabilityControls {
            temperature_tolerance_k: number(value, "temperature_tolerance_k", path)?,
            newton_max_iterations: count(value, "newton_max_iterations", path)?,
            least_current_step: number(value, "least_current_step", path)?,
            largest_jump_k: number(value, "largest_jump_k", path)?,
            transient_tolerance_k: number(value, "transient_tolerance_k", path)?,
            end_time_s: number(value, "end_time_s", path)?,
            max_time_steps: count(value, "max_time_steps", path)?,
        },
        limits_k: column(0),
        capacity: column(1),
        start_k: Some(start_k).filter(|start| !start.is_empty()),
        names,
    })
}

impl Asked {
    /// Ask the crate. An outcome without an operating point is a refusal.
    #[allow(clippy::result_large_err)] // The refusal of the verb, met once.
    pub(super) fn answer(&self, spec: &NetworkSpec, thermal: &Thermal) -> Result<Answer, Refusal> {
        let outcome = in_cx(|cx| {
            let balance = ConductorBalance::new(
                spec,
                &thermal.installations,
                &thermal.controls,
                self.capacity.clone(),
                cx,
            )?;
            let question = Question {
                limits_k: &self.limits_k,
                start_k: self.start_k.as_deref(),
                near_k: None,
            };
            classify(&balance, &question, &self.controls, cx)
        })
        .map_err(|e| refusal(&e))?;
        let (name, details) = match &outcome {
            Outcome::EquilibriumWithinLimit(state) => {
                return Ok(Answer {
                    temperatures_k: state.temperatures_k.clone(),
                    fields: member("equilibrium_within_limit", &self.equilibrium(state)?),
                });
            }
            Outcome::EquilibriumAboveLimit {
                equilibrium,
                conductors,
            } => {
                let above: Vec<String> = conductors.iter().map(|&i| self.name(i)).collect();
                let details = format!(
                    "{},\"above\":[{}]",
                    self.equilibrium(equilibrium)?,
                    above.join(",")
                );
                return Ok(Answer {
                    temperatures_k: equilibrium.temperatures_k.clone(),
                    fields: member("equilibrium_above_limit", &details),
                });
            }
            Outcome::UnstableEquilibrium {
                equilibrium,
                transient,
            } => (
                "unstable_equilibrium",
                format!(
                    "{},\"transient\":{}",
                    self.equilibrium(equilibrium)?,
                    self.transient(transient)?
                ),
            ),
            Outcome::CardDomainExhausted { end, trajectory } => (
                "card_domain_exhausted",
                format!(
                    "\"end\":{},{}",
                    quote(&end.to_string()),
                    travelled(trajectory)?
                ),
            ),
            Outcome::RunawayDemonstrated {
                conductor,
                rising_since_s,
                least_rate_k_per_s,
                trajectory,
            } => (
                "runaway_demonstrated",
                format!(
                    "{},{}",
                    self.crossing(*conductor, *rising_since_s, *least_rate_k_per_s)?,
                    travelled(trajectory)?
                ),
            ),
        };
        Err(Refusal {
            failure: refused(
                "acnet.thermal_no_operating_point",
                format!("the conductors have no steady state to report the network at: {name}"),
            ),
            fields: member(name, &details),
        })
    }

    fn name(&self, conductor: usize) -> String {
        let (installation, cable) = &self.names[conductor];
        format!(
            "{{\"installation\":{},\"cable\":{}}}",
            quote(installation),
            quote(cable)
        )
    }

    fn equilibrium(&self, state: &Equilibrium) -> Result<String, Failure> {
        let conductors = state
            .temperatures_k
            .iter()
            .zip(&state.heat_w_per_m)
            .zip(self.names.iter().zip(&self.limits_k))
            .map(|((t, q), ((installation, cable), limit))| {
                Ok(format!(
                    "{{\"installation\":{},\"cable\":{},\"temperature_k\":{},\"heat_w_per_m\":{},\"limit_k\":{}}}",
                    quote(installation),
                    quote(cable),
                    shown(*t)?,
                    shown(*q)?,
                    shown(*limit)?
                ))
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        let stability = &state.stability;
        let definite = match stability.negative_definite {
            None => "null".to_string(),
            Some(definite) => definite.to_string(),
        };
        Ok(format!(
            "\"conductors\":[{}],\"largest_real_part_per_s\":{},\"negative_definite\":{definite},\"stable\":{}",
            conductors.join(","),
            shown(stability.largest_real_part_per_s)?,
            stability.stable
        ))
    }

    fn crossing(&self, conductor: usize, since_s: f64, rate: f64) -> Result<String, Failure> {
        Ok(format!(
            "\"crossed\":{},\"limit_k\":{},\"rising_since_s\":{},\"least_rate_k_per_s\":{}",
            self.name(conductor),
            shown(self.limits_k[conductor])?,
            shown(since_s)?,
            shown(rate)?
        ))
    }

    fn transient(&self, transient: &Transient) -> Result<String, Failure> {
        let end = match &transient.end {
            TransientEnd::Settled(state) => {
                format!("\"settled\":{{{}}}", self.equilibrium(state)?)
            }
            TransientEnd::Crossed {
                conductor,
                rising_since_s,
                least_rate_k_per_s,
            } => self.crossing(*conductor, *rising_since_s, *least_rate_k_per_s)?,
            TransientEnd::OutsideTables(end) => format!("\"end\":{}", quote(&end.to_string())),
        };
        Ok(format!("{{{end},{}}}", travelled(&transient.trajectory)?))
    }
}

fn refusal(e: &StabilityError) -> Refusal {
    let because = |code: &str, fields: String| Refusal {
        failure: refused(code, format!("thermal.stability: {e}")),
        fields,
    };
    match e {
        StabilityError::Cancelled => cancelled(),
        StabilityError::Balance(source) => super::refusal(source),
        StabilityError::Invalid { .. } => because("acnet.bad_thermal_request", String::new()),
        StabilityError::NumericalNonconvergence { stage } => because(
            "acnet.numerical_nonconvergence",
            format!(
                ",\"numerical_nonconvergence\":{{\"stage\":{}}}",
                quote(stage)
            ),
        ),
        StabilityError::Undecided {
            time_s,
            temperatures_k,
        } => {
            let last = TrajectoryPoint {
                time_s: *time_s,
                temperatures_k: temperatures_k.clone(),
            };
            match travelled(&[last]) {
                Ok(point) => because(
                    "acnet.thermal_undecided",
                    format!(",\"thermal_undecided\":{{{point}}}"),
                ),
                Err(failure) => failure.into(),
            }
        }
    }
}

impl Answer {
    /// Refuse a settled state that is not the equilibrium of this answer.
    pub(super) fn is_of(&self, state: &ElectrothermalState) -> Result<(), Refusal> {
        let apart = state
            .conductors
            .iter()
            .zip(&self.temperatures_k)
            .map(|(conductor, t)| (conductor.temperature_k - t).abs())
            .fold(0.0, f64::max);
        if apart <= SAME_STATE_K {
            return Ok(());
        }
        Err(Refusal {
            failure: refused(
                "acnet.numerical_nonconvergence",
                format!(
                    "the iteration settled {apart} K away from the equilibrium that the unloaded state becomes"
                ),
            ),
            fields: self.fields.clone(),
        })
    }
}

fn member(outcome: &str, details: &str) -> String {
    format!(",\"stability\":{{\"outcome\":\"{outcome}\",{details}}}")
}

/// Times and temperatures, in the order of the conductors.
fn travelled(trajectory: &[TrajectoryPoint]) -> Result<String, Failure> {
    let points = trajectory
        .iter()
        .map(|point| {
            let temperatures = point
                .temperatures_k
                .iter()
                .map(|t| shown(*t))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(format!(
                "[{},[{}]]",
                shown(point.time_s)?,
                temperatures.join(",")
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(format!("\"trajectory\":[{}]", points.join(",")))
}

fn shown(x: f64) -> Result<String, Failure> {
    num(x, "thermal.stability")
}
