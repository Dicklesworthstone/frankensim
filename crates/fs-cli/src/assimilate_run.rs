//! Predictions for `assimilate` out of a stored `kitchen-run`.
//!
//! An assimilation compares each reading with what the model said it would be, and needs to know how
//! much that prediction moves with the parameter in question. The prediction is the number the stored
//! report holds. The slope comes from running the same room's day again with the parameter a little
//! lower and a little higher. The report must be the one its request gives: the room's day is run once
//! unchanged, and a report that says something else is refused.

use std::collections::BTreeMap;
use std::path::Path;

use fs_assimilate::kitchen::EquipmentParameterKind as Kind;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json};

use crate::kitchen_run::{ColdParts, cold_parts, read_bounded_utf8, report_metrics};

/// How far a parameter is moved to each side for its slope, over its value.
const STEP: f64 = 0.1;

/// What a stored run says of one reading.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Prediction {
    /// The report's number, in the metric's unit.
    pub(crate) value: f64,
    /// Its change for one unit of the parameter.
    pub(crate) slope: f64,
    /// The parameter's value in the run.
    pub(crate) baseline: f64,
}

/// A kitchen's request and the report `kitchen-run` stored for it.
pub(crate) struct StoredRun {
    request: BTreeMap<String, JsonValue>,
    parts: ColdParts,
    dir: std::path::PathBuf,
    report: BTreeMap<String, f64>,
    known: Vec<(String, Kind, Prediction)>,
}

/// The day a run's room has with one parameter changed.
#[derive(Clone, Copy)]
struct Changed {
    envelope: f64,
    capacity: f64,
    fouling: Option<f64>,
}

const AS_RUN: Changed = Changed {
    envelope: 1.0,
    capacity: 1.0,
    fouling: None,
};

impl StoredRun {
    /// Read the request and its report.
    pub(crate) fn read(request: &Path, report: &Path) -> Result<Self, String> {
        let json = |path: &Path| {
            parse_canonical_json(&read_bounded_utf8(path)?)
                .map_err(|e| format!("`{}`: {e}", path.display()))
        };
        let JsonValue::Object(top) = json(request)? else {
            return Err(format!("`{}` must be a JSON object", request.display()));
        };
        let dir = request.parent().unwrap_or(Path::new("")).to_path_buf();
        let parts = cold_parts(&top, &dir).map_err(|e| format!("`{}`: {e}", request.display()))?;
        let metrics = report_metrics(&json(report)?);
        Ok(Self {
            request: top,
            parts,
            dir,
            report: metrics.into_iter().map(|m| (m.path, m.value)).collect(),
            known: Vec::new(),
        })
    }

    /// What the run says of `metric`, and how that moves with `parameter`.
    pub(crate) fn predict(&mut self, metric: &str, parameter: Kind) -> Result<Prediction, String> {
        if let Some((_, _, p)) = self
            .known
            .iter()
            .find(|(m, k, _)| m == metric && *k == parameter)
        {
            return Ok(*p);
        }
        let value = *self
            .report
            .get(metric)
            .ok_or_else(|| format!("the stored report has no `{metric}`"))?;
        let (room, quantity) = metric
            .strip_prefix("cold_rooms.rooms[")
            .and_then(|rest| rest.split_once("].door_discipline[as_planned]."))
            .filter(|(_, quantity)| matches!(*quantity, "kwh" | "box_peak_k"))
            .ok_or_else(|| {
                format!(
                    "`{metric}` cannot be predicted from a run yet. The day of a cold room can: \
                     cold_rooms.rooms[<id>].door_discipline[as_planned].box_peak_k (its warmest \
                     air) and .kwh. For an oven, fryer or griddle, `kitchen-checkup` turns \
                     readings into an assimilate file"
                )
            })?;
        let of = |day: (f64, f64)| if quantity == "kwh" { day.0 } else { day.1 };
        let (leak, capacity, again) = self.day(room, AS_RUN)?;
        // The report rounds to three decimals.
        if (of(again) - value).abs() > 0.501e-3 {
            return Err(format!(
                "the stored report is not this request's: it has {metric} = {value}, the request gives \
                 {:.3}. Run `kitchen-run` again and use its report",
                of(again)
            ));
        }
        let (baseline, low, high) = match parameter {
            Kind::WalkInUaWPerK => (
                leak,
                self.day(
                    room,
                    Changed {
                        envelope: 1.0 - STEP,
                        ..AS_RUN
                    },
                )?,
                self.day(
                    room,
                    Changed {
                        envelope: 1.0 + STEP,
                        ..AS_RUN
                    },
                )?,
            ),
            Kind::EvaporatorCapacityFraction => (
                capacity,
                self.day(
                    room,
                    Changed {
                        capacity: 1.0 - STEP,
                        ..AS_RUN
                    },
                )?,
                self.day(
                    room,
                    Changed {
                        capacity: 1.0 + STEP,
                        ..AS_RUN
                    },
                )?,
            ),
            Kind::CondenserFoulingFactor => {
                let JsonValue::Number(dirt) = *condenser_fouling(&mut self.request.clone(), room)?
                else {
                    return Err(format!(
                        "cold room {room}: condenser_fouling must be a number"
                    ));
                };
                // A condenser cannot be cleaner than clean.
                let low = (dirt - STEP).max(0.0);
                let high = dirt + STEP;
                let day = |f| {
                    self.day(
                        room,
                        Changed {
                            fouling: Some(f),
                            ..AS_RUN
                        },
                    )
                };
                let slope = (of(day(high)?.2) - of(day(low)?.2)) / (high - low);
                return self.keep(metric, parameter, value, slope, 1.0 + dirt);
            }
            other => {
                return Err(format!(
                    "a cold room's day says nothing of `{}`; it depends on {}, {} and {}",
                    other.as_str(),
                    Kind::WalkInUaWPerK.as_str(),
                    Kind::EvaporatorCapacityFraction.as_str(),
                    Kind::CondenserFoulingFactor.as_str()
                ));
            }
        };
        let slope = (of(high.2) - of(low.2)) / (2.0 * STEP * baseline);
        self.keep(metric, parameter, value, slope, baseline)
    }

    fn keep(
        &mut self,
        metric: &str,
        parameter: Kind,
        value: f64,
        slope: f64,
        baseline: f64,
    ) -> Result<Prediction, String> {
        // A slope smaller than the report's last digit over the step says nothing.
        if slope.abs() * STEP * baseline < 0.5e-3 {
            return Err(format!(
                "`{metric}` does not move when {} changes by a tenth, so readings of it say nothing \
                 about that",
                parameter.as_str()
            ));
        }
        let p = Prediction {
            value,
            slope,
            baseline,
        };
        self.known.push((metric.to_owned(), parameter, p));
        Ok(p)
    }

    /// The leak from the kitchen [W/K], the capacity fraction, and the planned day (kWh, warmest air
    /// [K]) of `room` with a parameter changed.
    fn day(&self, room: &str, changed: Changed) -> Result<(f64, f64, (f64, f64)), String> {
        let mut top = self.request.clone();
        if let Some(fouling) = changed.fouling {
            *condenser_fouling(&mut top, room)? = JsonValue::Number(fouling);
        }
        let (assembly, doors, month) = &self.parts;
        let model = crate::kitchen_cold::room_model(
            top.get("operation"),
            assembly,
            doors,
            month.as_ref(),
            &self.dir,
            room,
        )?;
        let ambient = model.planned_ambient_k()?;
        let (kwh, _, peak_k) = model.planned_day(&ambient, changed.envelope, changed.capacity)?;
        Ok((
            model.physics().ua_kitchen_w_k,
            model.capacity_fraction(),
            (kwh, peak_k),
        ))
    }
}

/// The condenser fouling of `room`'s cycle in a request.
fn condenser_fouling<'a>(
    top: &'a mut BTreeMap<String, JsonValue>,
    room: &str,
) -> Result<&'a mut JsonValue, String> {
    let mut at = top.get_mut("operation");
    for key in [
        "cold_rooms",
        "rooms",
        room,
        "refrigeration",
        "cycle",
        "condenser_fouling",
    ] {
        at = match at {
            Some(JsonValue::Object(m)) => m.get_mut(key),
            _ => None,
        };
    }
    at.ok_or_else(|| {
        format!("cold room {room} has a rated capacity, not a cycle with a condenser to foul")
    })
}
