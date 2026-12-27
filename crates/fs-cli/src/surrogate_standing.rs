//! What a walk-in surrogate was compiled with, and whether the kitchen's readings still agree with it.
//!
//! `surrogate compile` keeps the request of a pack beside it, and `assimilate` leaves what it found in
//! the same folder. When a value the pack was compiled with lies further from the readings than the
//! stated threshold, the pack is out of date. Every command that answers from it says so until it has
//! been compiled with the new values. Only values are compared: a later date alone clears nothing.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use fs_assimilate::kitchen::{
    EquipmentParameterKind as Kind, KITCHEN_PARAM_COUNT, surrogate_shift,
};
use fs_multiphase::{CycleOperatingPointV1, RefrigerantModelV1};
use fs_ports::component::RefrigerantSpecies;
use fs_surrogate::walkin_spread::WalkInRoom;

use crate::for_shell;
use crate::json_read::JsonValue;
use crate::kitchen_opt_command::only;
use crate::kitchen_run::read_bounded_utf8;
use crate::push_json_string;

/// The calibrated values a walk-in pack takes, and what stands for one nobody measured.
const TAKEN: [(Kind, f64); 4] = [
    (
        Kind::EvaporatorCapacityFraction,
        WalkInRoom::REFERENCE.evaporator_capacity_fraction,
    ),
    (
        Kind::WalkInUaWPerK,
        WalkInRoom::REFERENCE.envelope_ua_w_per_k,
    ),
    (
        Kind::GasketInfiltrationCd,
        WalkInRoom::REFERENCE.door_discharge_coefficient,
    ),
    (Kind::CondenserFoulingFactor, 1.0),
];

/// The threshold of a receipt written before receipts stated theirs.
const DEFAULT_THRESHOLD: f64 = 0.05;

/// A calibrated value and its standard deviation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reading {
    pub(crate) value: f64,
    pub(crate) std: f64,
}

/// The `measured` block of a compile request: what the kitchen's readings say of the walk-in.
#[derive(Clone, Debug)]
pub(crate) struct Measured([Option<Reading>; TAKEN.len()]);

impl Measured {
    /// Read the block, `{"walkin_ua_w_per_k": {"value": 36.2, "std": 1.1}, ...}`. All are optional.
    pub(crate) fn parse(request: &JsonValue) -> Result<Self, String> {
        let mut out = [None; TAKEN.len()];
        let Some(block) = request.get("measured") else {
            return Ok(Self(out));
        };
        let fields = block
            .as_object()
            .ok_or("field `measured` must be an object")?;
        for (name, v) in fields {
            let i = TAKEN
                .iter()
                .position(|(kind, _)| kind.as_str() == name)
                .ok_or_else(|| {
                    format!(
                        "`measured.{name}` is not a value this pack takes; it takes {}",
                        TAKEN.map(|(kind, _)| kind.as_str()).join(", ")
                    )
                })?;
            only(v, &["value", "std"], &format!("`measured.{name}`"))?;
            let std = match v.get("std") {
                None => Some(0.0),
                Some(std) => std.as_f64(),
            };
            let (Some(value), Some(std)) = (v.f64_field("value"), std) else {
                return Err(format!(
                    "`measured.{name}` must read {{\"value\": <number>, \"std\": <number>}}"
                ));
            };
            out[i] = Some(Reading { value, std });
        }
        let fouling = out[TAKEN.len() - 1];
        if fouling
            .is_some_and(|f| !((0.5..=6.0).contains(&f.value) && (0.0..=1.0).contains(&f.std)))
        {
            return Err(
                "`measured.condenser_fouling_factor` is 1 for a clean condenser and at most 6, with a \
                 standard deviation of at most 1"
                    .to_owned(),
            );
        }
        Ok(Self(out))
    }

    fn get(&self, kind: Kind) -> Option<Reading> {
        let i = TAKEN.iter().position(|(k, _)| *k == kind)?;
        self.0[i]
    }

    /// The room to compile for, the standard deviations of its values, and what was assumed.
    ///
    /// The capacity a room was found to have contains everything that lowers it, the condenser's dirt
    /// included. So a stated `evaporator_capacity_fraction` is the whole loss, and a stated
    /// `condenser_fouling_factor` becomes one only when no fraction was measured.
    pub(crate) fn room(&self) -> Result<(WalkInRoom, WalkInRoom, Option<String>), String> {
        let or = |kind, reference| {
            self.get(kind).unwrap_or(Reading {
                value: reference,
                std: 0.0,
            })
        };
        let reference = WalkInRoom::REFERENCE;
        let ua = or(Kind::WalkInUaWPerK, reference.envelope_ua_w_per_k);
        let door = or(
            Kind::GasketInfiltrationCd,
            reference.door_discharge_coefficient,
        );
        let fouling = self.get(Kind::CondenserFoulingFactor);
        let (capacity, note) = match (self.get(Kind::EvaporatorCapacityFraction), fouling) {
            (Some(capacity), Some(_)) => (
                capacity,
                Some(
                    "evaporator_capacity_fraction already contains the dirty condenser, so \
                     condenser_fouling_factor is not applied a second time"
                        .to_owned(),
                ),
            ),
            (Some(capacity), None) => (capacity, None),
            (None, Some(f)) => {
                let capacity = capacity_after_fouling(f)?;
                let note = format!(
                    "condenser_fouling_factor {} leaves {:.3} of the capacity, by the cycle of an \
                     R448A condensing unit evaporating at 19.4 F in 95 F air",
                    f.value, capacity.value
                );
                (capacity, Some(note))
            }
            (None, None) => (
                or(
                    Kind::EvaporatorCapacityFraction,
                    reference.evaporator_capacity_fraction,
                ),
                None,
            ),
        };
        let of = |pick: fn(Reading) -> f64| WalkInRoom {
            envelope_ua_w_per_k: pick(ua),
            door_discharge_coefficient: pick(door),
            evaporator_capacity_fraction: pick(capacity),
        };
        Ok((of(|r| r.value), of(|r| r.std), note))
    }
}

/// The capacity a condensing unit keeps with its condenser fouled: the closed cycle of the shipped
/// walk-in cooler example, solved clean and fouled.
fn capacity_after_fouling(factor: Reading) -> Result<Reading, String> {
    let model =
        RefrigerantModelV1::for_species(RefrigerantSpecies::R448A).map_err(|e| e.to_string())?;
    let capacity_w = |factor: f64| {
        model
            .solve_closed_cycle(CycleOperatingPointV1 {
                t_evap_k: 266.15,
                suction_superheat_k: 6.0,
                t_ambient_k: 308.15,
                ua_cond_clean_w_k: 550.0,
                condenser_fouling_factor: (factor - 1.0).max(0.0),
                subcooling_k: 4.0,
                swept_volume_m3_s: 0.002,
                eta_isentropic: 0.68,
                eta_motor: 0.88,
                shell_loss_fraction: 0.5,
                clearance_ratio: 0.045,
                supercritical_pressure_pa: None,
            })
            .map(|s| s.q_evap_w)
            .map_err(|e| format!("condenser_fouling_factor {factor}: {e}"))
    };
    let clean = capacity_w(1.0)?;
    let (low, high) = (factor.value - factor.std, factor.value + factor.std);
    Ok(Reading {
        value: capacity_w(factor.value)? / clean,
        std: (capacity_w(low)? - capacity_w(high)?).abs() / (2.0 * clean),
    })
}

/// The files a pack's folder holds under the pack's name.
fn request_path(dir: &Path, slug: &str) -> PathBuf {
    dir.join(format!("{slug}.surrogate_request.v1.json"))
}

fn read_json(path: &Path) -> Result<Option<JsonValue>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let text = read_bounded_utf8(path)?;
    JsonValue::parse(&text)
        .map(Some)
        .map_err(|e| format!("`{}`: {e}", path.display()))
}

/// Keep the request a pack was compiled from beside it. Returns where.
pub(crate) fn keep_request(dir: &Path, slug: &str, text: &str) -> Result<PathBuf, String> {
    let path = request_path(dir, slug);
    std::fs::write(&path, text).map_err(|e| format!("cannot write `{}`: {e}", path.display()))?;
    Ok(path)
}

/// The surrogate a kitchen's readings are held against: the request beside its pack.
pub(crate) struct InUse {
    request: JsonValue,
    /// The value of each parameter it was compiled with; `None` for one it does not take.
    pub(crate) mean: [Option<f64>; KITCHEN_PARAM_COUNT],
}

/// The surrogate `slug` in `dir`, when one was compiled there.
pub(crate) fn in_use(dir: &Path, slug: &str) -> Result<Option<InUse>, String> {
    let Some(request) = read_json(&request_path(dir, slug))? else {
        return Ok(None);
    };
    let mut mean = [None; KITCHEN_PARAM_COUNT];
    let walk_in = request
        .str_field("scenario")
        .is_none_or(|s| s == "walkin_stage1_btu_wall");
    if walk_in {
        let measured = Measured::parse(&request)?;
        for (kind, reference) in TAKEN {
            mean[kind.index()] = Some(measured.get(kind).map_or(reference, |r| r.value));
        }
    }
    Ok(Some(InUse { request, mean }))
}

/// A parameter the readings speak of, as they put it at the time the result is for.
pub(crate) struct Found {
    pub(crate) kind: Kind,
    pub(crate) reading: Reading,
}

/// The dates of a recompile request.
pub(crate) struct Dates<'a> {
    pub(crate) last_reading_utc: &'a str,
    pub(crate) as_of_utc: &'a str,
    /// Whether the assimilation was asked for that time, or simply ran then.
    pub(crate) as_of_stated: bool,
    pub(crate) expiry_utc: Option<&'a str>,
}

impl InUse {
    /// Write the request that compiles this surrogate again with what the readings found. Returns the
    /// command to run, and what the operator still has to state.
    pub(crate) fn recompile(
        &self,
        dir: &Path,
        slug: &str,
        ledger: &Path,
        found: &[Found],
        dates: &Dates<'_>,
    ) -> Result<(String, Option<String>), String> {
        let old = self.request.as_object().unwrap_or_default();
        let mut fields: Vec<(String, JsonValue)> = Vec::new();
        for (key, v) in old {
            let replaced = [
                "measured",
                "calibration_window_utc",
                "calibration_expiry_utc",
                "as_of_utc",
                "output_dir",
            ];
            if !replaced.contains(&key.as_str()) {
                fields.push((key.clone(), v.clone()));
            }
        }
        let mut text = |key: &str, v: &str| {
            fields.push((key.to_owned(), JsonValue::Str(v.to_owned())));
        };
        text("output_dir", &dir.to_string_lossy());
        text("calibration_window_utc", dates.last_reading_utc);
        if dates.as_of_stated {
            text("as_of_utc", dates.as_of_utc);
        }
        // Dates of this form order as text. An old expiry still ahead was the operator's choice.
        let expiry = dates.expiry_utc.or_else(|| {
            self.request
                .str_field("calibration_expiry_utc")
                .filter(|expiry| *expiry > dates.as_of_utc)
        });
        if let Some(expiry) = expiry {
            text("calibration_expiry_utc", expiry);
        }
        let measured = Measured::parse(&self.request)?;
        let number = |value: f64| JsonValue::Number {
            value,
            raw: format!("{value:.6}"),
        };
        let block: Vec<(String, JsonValue)> = TAKEN
            .iter()
            .filter_map(|(kind, _)| {
                let newest = found.iter().find(|f| f.kind == *kind);
                let r = newest.map(|f| f.reading).or_else(|| measured.get(*kind))?;
                let pair = vec![
                    ("value".to_owned(), number(r.value)),
                    ("std".to_owned(), number(r.std)),
                ];
                Some((kind.as_str().to_owned(), JsonValue::Object(pair)))
            })
            .collect();
        fields.push(("measured".to_owned(), JsonValue::Object(block)));
        let mut out = String::new();
        push_json(&JsonValue::Object(fields), &mut out);
        out.push('\n');
        let path = dir.join(format!("{slug}.recompile.json"));
        std::fs::write(&path, out)
            .map_err(|e| format!("cannot write `{}`: {e}", path.display()))?;
        let command = format!(
            "frankensim surrogate compile {} {}",
            for_shell(&path.to_string_lossy()),
            for_shell(&ledger.to_string_lossy())
        );
        let missing = expiry.is_none().then(|| {
            format!(
                "first add `calibration_expiry_utc`, when the pack should stop answering, to {}",
                path.display()
            )
        });
        Ok((command, missing))
    }
}

/// Why the pack `slug` in `dir` no longer describes the kitchen, when the last assimilation there says
/// so, with the command that compiles it again.
pub(crate) fn out_of_date(dir: &Path, slug: &str) -> Result<Option<String>, String> {
    let Some(pack) = in_use(dir, slug)? else {
        return Ok(None);
    };
    let path = dir.join(format!("{slug}.assimilation.v1.json"));
    let Some(receipt) = read_json(&path)? else {
        return Ok(None);
    };
    let threshold = receipt
        .f64_field("surrogate_recompile_shift_threshold")
        .unwrap_or(DEFAULT_THRESHOLD);
    let mut why = String::new();
    for p in receipt
        .get("parameters")
        .and_then(JsonValue::as_array)
        .unwrap_or_default()
    {
        let (Some(name), Some(measured)) =
            (p.str_field("parameter"), p.f64_field("posterior_mean"))
        else {
            return Err(format!(
                "`{}` is not an assimilation receipt",
                path.display()
            ));
        };
        let compiled = Kind::ALL
            .into_iter()
            .find(|kind| kind.as_str() == name)
            .and_then(|kind| pack.mean[kind.index()]);
        let Some(compiled) = compiled.filter(|_| p.f64_field("observation_count") > Some(0.0))
        else {
            continue;
        };
        if surrogate_shift(measured, compiled) > threshold {
            let sep = if why.is_empty() { "" } else { ", " };
            let _ = write!(why, "{sep}{name} is {measured:.4}, not {compiled:.4}");
        }
    }
    if why.is_empty() {
        return Ok(None);
    }
    let next = match receipt.str_field("recompile_command") {
        Some(command) => format!("Run: {command}"),
        None => "Compile it again with these under `measured`".to_owned(),
    };
    Ok(Some(format!(
        "out of date: by the kitchen's readings {why}. {next}"
    )))
}

/// Append the value's JSON, numbers as they were spelled.
fn push_json(v: &JsonValue, out: &mut String) {
    match v {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number { raw, .. } => out.push_str(raw),
        JsonValue::Str(s) => push_json_string(out, s),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_json(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(fields) => {
            out.push('{');
            for (i, (key, value)) in fields.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_json_string(out, key);
                out.push(':');
                push_json(value, out);
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measured(block: &str) -> Measured {
        let request = JsonValue::parse(&format!("{{\"measured\":{block}}}")).expect("json");
        Measured::parse(&request).expect("measured")
    }

    #[test]
    fn a_dirty_condenser_counts_once() {
        let fouled = r#""condenser_fouling_factor":{"value":1.25,"std":0.02}"#;
        let (room, std, note) = measured(&format!("{{{fouled}}}")).room().expect("room");
        println!("a condenser fouled by a quarter leaves {room:?} ± {std:?}: {note:?}");
        // A quarter less conductance costs a few percent of the capacity, not a quarter of it.
        assert!((0.9..0.99).contains(&room.evaporator_capacity_fraction));
        assert!((1e-4..0.02).contains(&std.evaporator_capacity_fraction));
        assert!(
            note.expect("note")
                .contains("condenser_fouling_factor 1.25")
        );

        let both = format!(r#"{{{fouled},"evaporator_capacity_fraction":{{"value":0.8}}}}"#);
        let (room, _, note) = measured(&both).room().expect("room");
        assert_eq!(
            room.evaporator_capacity_fraction.to_bits(),
            0.8_f64.to_bits()
        );
        assert!(note.expect("note").contains("not applied a second time"));

        assert_eq!(
            measured("{}").room().expect("room").0,
            WalkInRoom::REFERENCE
        );
    }

    #[test]
    fn a_value_the_pack_does_not_take_is_refused_and_paths_survive_the_shell() {
        let request = JsonValue::parse(r#"{"measured":{"burner_derating_factor":{"value":0.9}}}"#)
            .expect("json");
        let why = Measured::parse(&request).expect_err("refused");
        assert!(
            why.contains("it takes evaporator_capacity_fraction"),
            "{why}"
        );
        assert_eq!(for_shell("a/b-1.json"), "a/b-1.json");
        assert_eq!(for_shell("Joe's kitchen.db"), "'Joe'\\''s kitchen.db'");
    }
}
