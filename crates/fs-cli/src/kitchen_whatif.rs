//! `frankensim [--json] kitchen-whatif [--rush <tickets.csv> <menu_routes.json>] <request.json>
//! <changes.json> <out_dir>` (`frankensim-hzfis.3`).
//!
//! An operator decides on changes: move the fryer, add a combi, swap the range
//! for induction, hang a strip curtain. This command applies each named option
//! in `changes.json` to a `kitchen-run` request, screens the base and every
//! option with kitchen-run's own [`screen_request_in`], and writes:
//!
//! - `kitchen_whatif.json`: for every option, each metric that changed (before,
//!   after, delta, relative delta, whether it got better), the flags gained and
//!   cleared, and the analyses that became or stopped being computable;
//! - `report.html`: the same, self-contained (inline CSS, no scripts, no
//!   network), readable on a phone, with the base's start-up card when its
//!   request asks for one (`operation.startup`);
//! - `base.request.json` and `option-NN.request.json`: the exact canonical
//!   request screened for each, with its BLAKE3 digest in the JSON, plus the
//!   matching `*.kitchen_run.json` reports, and `option-NN.menu_routes.json`
//!   for an option whose `set_routes` ops changed the `--rush` routes.
//!
//! The change set (`frankensim.kitchen_changes.v1`):
//!
//! ```json
//! {"schema": "frankensim.kitchen_changes.v1",
//!  "objective": {"metric": "circuits[ckt-hot-1ph-50a].utilization"},
//!  "options": [{"name": "Move the fryer", "ops": [
//!    {"op": "move_fixture", "fixture_id": "fryer-twin-1", "x_mm": 762, "y_mm": 6000}]}]}
//! ```
//!
//! | op | fields |
//! |---|---|
//! | `add_fixture` | `fixture` (a whole fixture object) |
//! | `remove_fixture` | `fixture_id` |
//! | `move_fixture` | `fixture_id`, `x_mm`, `y_mm`, optional `front_facing` (`null` removes it) |
//! | `swap_fixture` | `fixture_id`, `fixture` (fields replaced whole), optional `remove` (fields dropped); the id and the anchor `x_mm`, `y_mm` stay |
//! | `set_circuit` | `circuit_id`, optional `circuit` (fields to set; a new id adds the circuit), optional `fixtures` (put on it) |
//! | `set_gas_header` | `header_id`, optional `gas_header`, optional `fixtures` |
//! | `set_hood` | `hood_id`, optional `hood` (add or resize), optional `operation` (fields of `operation.hoods.<id>`, e.g. `side_panel_fraction`) |
//! | `set_operation` | `patch`: an RFC 7396 JSON merge patch on the request's `operation` |
//! | `set_routes` | `patch`: an RFC 7396 JSON merge patch on the `--rush` menu routes |
//! | `electrify` | `voltage_v`, `phases` (the new branch circuits'), `fixtures`: `{id: counterpart}` |
//!
//! `electrify` (`frankensim-hzfis.8`) swaps each named gas appliance for an electric or
//! induction counterpart of the same production capacity. A counterpart gives its
//! `heating_source` (`ElectricResistance` or `InductionCoil`) and `archetype_id`, and either
//! `references` (`{gas, electric}`: two committed records of one ASTM test, whose measured
//! production capacity per input scales the gas appliance's input to the counterpart's) or
//! `rated_power_w` (typed by the operator, and labelled so). The counterpart leaves its gas
//! header and gets its own branch circuit, `ckt-electrify-<id>`, on the smallest NEC 240.6(A)
//! standard breaker whose 80 % continuous rating carries it. A `gas_hob` model in
//! `operation.schedule.models` becomes an `induction_hob` model of the same units and pot, each
//! unit's input scaled as the appliance's, with the counterpart's `band_k` and, when it gives
//! one, its own `pot` (induction needs a magnetic one); its days keep their burner settings as
//! power settings. A gas hob's setback setting becomes the counterpart's
//! `setback_k`, and a typed duty's heat release the counterpart's `heat_release`. The code duty
//! class the hood is sized to is the operator's call: a `set_operation` op beside it changes the
//! ventilation code floor. The option's `electrified` rows give each swap's input, its basis and
//! the circuit added; the service (`operation.service`), bill, carbon (`operation.carbon`),
//! ventilation and heat deltas come from kitchen-run's own sections.
//!
//! With `--rush <tickets.csv> <menu_routes.json>` (`frankensim-hzfis.5.3`), the base and every
//! option are also replayed through [`kitchen-rush`](crate::kitchen_rush) on the same tickets:
//! each report gains a `rush` section, so the diff and the ranking carry the p90 ticket time,
//! the binding station of each 15 minutes and the bill when the request has a tariff.
//! Rank by `rush.achievable.completed_covers_per_hour` to include the time to finish every
//! check at the p90 target. `rush.achievable.covers_per_hour` measures the arrival burst.
//! `rush.tickets.completed_covers_per_hour` uses the original service. A second fryer is an
//! `add_fixture`, its model under `operation.rush.models` and a `set_routes` putting it in the
//! fry station's `fixtures`; a higher-input fryer is a `swap_fixture` and its model; one more
//! cook is a `set_operation` on `rush.cooks`; a staggering rule or a griddle section is a
//! `set_routes` on the station's `stagger_s` or `slots`.
//!
//! Refusals name the option, the op index and the reason: an unknown id, a
//! duplicate fixture id, a malformed op, or a result kitchen-run itself refuses
//! (its message is passed through unchanged; nothing is repaired). Overlaps and
//! fixtures outside the room are results, not refusals: the diff shows them.
//!
//! Options are ranked by the objective metric (its registry direction decides
//! whether lower or higher wins), or by a weighted dollar sum of currency metrics,
//! `"objective": {"dollars": [{"metric": "bill.month.total_cost", "weight": 12},
//! {"metric": "oil.fryers[fryer-1].oil_cost_per_month", "weight": 12}]}`, where lower
//! wins and a saving (a metric whose better direction is higher) counts against the
//! sum; ties by name; without an objective they are
//! listed by name. An option is marked `clears_all` only when the base had at
//! least one flag and the option has none left; nothing is called recommended.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::json_read::{SmallMap, SmallSet, sort_slice_by, sort_strings, sort_usize_by};

use fs_blake3::hash_bytes;
use fs_scenario::kitchen::{
    ElectricalPhase, JsonValue, parse_canonical_json, write_canonical_json,
};

use crate::kitchen_cook_yield::{find_reference_record, rec_num, rec_value};
use crate::kitchen_ops::{FoodLookup, Session};
use crate::kitchen_run::{
    Better, Flag, KITCHEN_RUN_AUTHORITY, Metric, branch_breaker_a, foresee, read_bounded_utf8,
    report_flags, report_metrics, screen_in_session, with_registry,
};
use crate::kitchen_rush::rush_in;
use crate::live::{Live, time_limit};
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string,
    refusal,
};

/// Change-set schema accepted by `kitchen-whatif`.
pub const KITCHEN_CHANGES_SCHEMA: &str = "frankensim.kitchen_changes.v1";
/// Schema of `kitchen_whatif.json`.
pub const KITCHEN_WHATIF_SCHEMA: &str = "frankensim.kitchen_whatif.v1";
/// Schema of `kitchen_whatif.json` when a time limit left options out (named in `not_run`). It is
/// not [`KITCHEN_WHATIF_SCHEMA`], so nothing that reads a finished comparison takes it for one.
pub const KITCHEN_WHATIF_PARTIAL_SCHEMA: &str = "frankensim.kitchen_whatif.partial.v1";
/// The JSON result inside the output directory.
pub const KITCHEN_WHATIF_FILE: &str = "kitchen_whatif.json";
/// The HTML report inside the output directory.
pub const KITCHEN_WHATIF_HTML: &str = "report.html";
/// Most options one change set may name.
pub const MAX_OPTIONS: usize = 64;
/// Most ops one option may apply.
pub const MAX_OPS: usize = 256;
/// Longest option name, in characters.
const MAX_NAME_CHARS: usize = 120;

const KITCHEN_WHATIF_USAGE: &str = "frankensim [--json] kitchen-whatif [--rush <tickets.csv> \
                                    <menu_routes.json>] [--time-limit <seconds>] \
                                    <request.json> <changes.json> <out_dir>";

type Obj = BTreeMap<String, JsonValue>;

// ---------------------------------------------------------------------------
// Change sets (`frankensim-hzfis.3.1`)
// ---------------------------------------------------------------------------

/// One change to a kitchen-run request.
#[derive(Clone, Debug, PartialEq)]
pub enum ChangeOp {
    /// Add a whole fixture object.
    AddFixture {
        /// The fixture, including its `fixture_id`.
        fixture: Obj,
    },
    /// Remove a fixture.
    RemoveFixture {
        /// The fixture to remove.
        fixture_id: String,
    },
    /// Move a fixture's anchor and, optionally, turn it.
    MoveFixture {
        /// The fixture to move.
        fixture_id: String,
        /// New anchor x [mm].
        x_mm: f64,
        /// New anchor y [mm].
        y_mm: f64,
        /// `None` keeps the facing, `Some(None)` removes it, `Some(Some(t))` sets it.
        front_facing: Option<Option<String>>,
    },
    /// Replace a fixture's spec in place: same id, same anchor.
    SwapFixture {
        /// The fixture to change.
        fixture_id: String,
        /// Fields replaced whole.
        fixture: Obj,
        /// Fields dropped.
        remove: Vec<String>,
    },
    /// Add or change a branch circuit and put fixtures on it.
    SetCircuit {
        /// The circuit.
        circuit_id: String,
        /// Fields to set; a new id adds the circuit.
        circuit: Option<Obj>,
        /// Fixtures to put on the circuit.
        fixtures: Vec<String>,
    },
    /// Add or change a gas header and put fixtures on it.
    SetGasHeader {
        /// The header.
        header_id: String,
        /// Fields to set; a new id adds the header.
        gas_header: Option<Obj>,
        /// Fixtures to put on the header.
        fixtures: Vec<String>,
    },
    /// Add or resize a hood, or change how it runs (side panels, cross-draft).
    SetHood {
        /// The hood.
        hood_id: String,
        /// Fields to set; a new id adds the hood.
        hood: Option<Obj>,
        /// Fields of `operation.hoods.<hood_id>` to set.
        operation: Option<Obj>,
    },
    /// RFC 7396 JSON merge patch on the request's `operation`.
    SetOperation {
        /// The patch (an object; `null` members delete).
        patch: JsonValue,
    },
    /// RFC 7396 JSON merge patch on the rush's menu routes (`--rush`): a station's basket,
    /// stagger or slots, a fixture added to a station's bank, an item's steps.
    SetRoutes {
        /// The patch (an object; `null` members delete).
        patch: JsonValue,
    },
    /// Swap gas appliances for electric or induction counterparts of the same production
    /// capacity, each on a new branch circuit sized for it (see the module docs).
    Electrify {
        /// Voltage of the new branch circuits [V].
        voltage_v: f64,
        /// Phases of the new branch circuits.
        phases: ElectricalPhase,
        /// The counterparts, by the id of the gas appliance they replace (in ascending id order).
        fixtures: Vec<(String, Counterpart)>,
    },
}

/// The electric or induction counterpart of one gas appliance in an `electrify` op.
#[derive(Clone, Debug, PartialEq)]
pub struct Counterpart {
    /// `ElectricResistance` or `InductionCoil`.
    pub heating_source: String,
    /// The counterpart's archetype id.
    pub archetype_id: String,
    /// Where its input comes from.
    pub input: CounterpartInput,
    /// Induction control band [K], for an appliance whose `gas_hob` model becomes an
    /// `induction_hob` model.
    pub band_k: Option<f64>,
    /// The pot the induction model heats, when the gas hob's will not do (induction needs a
    /// magnetic one); absent, the gas hob's pot is kept.
    pub pot: Option<Obj>,
    /// The counterpart's typed-duty heat release (`operation.heat_release.<id>`).
    pub heat_release: Option<Obj>,
    /// The induction set point [K] that replaces a gas hob's setback setting.
    pub setback_k: Option<f64>,
}

/// How an `electrify` counterpart's input is found.
#[derive(Clone, Debug, PartialEq)]
pub enum CounterpartInput {
    /// Two committed records of one ASTM test, a gas appliance's and an electric one's: the
    /// counterpart's input is the gas appliance's times the gas record's measured production
    /// capacity per input over the electric record's.
    References {
        /// `<standard>/<record>` of the gas appliance's record.
        gas: String,
        /// `<standard>/<record>` of the electric appliance's record.
        electric: String,
    },
    /// The operator's rated input [W], labelled typed.
    Typed {
        /// Rated input [W].
        rated_power_w: f64,
    },
}

impl Counterpart {
    fn parse(v: &JsonValue) -> Result<Self, String> {
        let m = obj_of(v, "a counterpart")?;
        only(
            m,
            &[
                "heating_source",
                "archetype_id",
                "references",
                "rated_power_w",
                "band_k",
                "pot",
                "heat_release",
                "setback_k",
            ],
        )?;
        let heating_source = get_str(m, "heating_source")?;
        if !["ElectricResistance", "InductionCoil"].contains(&heating_source.as_str()) {
            return Err(format!(
                "heating_source {heating_source:?} is not ElectricResistance or InductionCoil"
            ));
        }
        let input = match (get_obj(m, "references")?, m.get("rated_power_w")) {
            (Some(r), None) => {
                only(&r, &["gas", "electric"]).map_err(|e| format!("references: {e}"))?;
                CounterpartInput::References {
                    gas: get_str(&r, "gas").map_err(|e| format!("references.{e}"))?,
                    electric: get_str(&r, "electric").map_err(|e| format!("references.{e}"))?,
                }
            }
            (None, Some(_)) => {
                let rated_power_w = get_num(m, "rated_power_w")?;
                if !(rated_power_w > 0.0 && rated_power_w <= 1.0e6) {
                    return Err("rated_power_w must lie in (0, 1e6] W".to_owned());
                }
                CounterpartInput::Typed { rated_power_w }
            }
            _ => {
                return Err(
                    "needs exactly one of references ({gas, electric}: two records of \
                            one ASTM test) and rated_power_w (typed)"
                        .to_owned(),
                );
            }
        };
        let opt_num = |k: &str, lo: f64, hi: f64| -> Result<Option<f64>, String> {
            match m.get(k) {
                None | Some(JsonValue::Null) => Ok(None),
                Some(JsonValue::Number(x)) if (lo..=hi).contains(x) => Ok(Some(*x)),
                Some(_) => Err(format!("{k} must be a number in [{lo}, {hi}]")),
            }
        };
        Ok(Self {
            heating_source,
            archetype_id: get_str(m, "archetype_id")?,
            input,
            band_k: opt_num("band_k", 0.1, 50.0)?,
            pot: get_obj(m, "pot")?,
            heat_release: get_obj(m, "heat_release")?,
            setback_k: opt_num("setback_k", 280.0, 600.0)?,
        })
    }
}

const OP_NAMES: [&str; 10] = [
    "add_fixture",
    "remove_fixture",
    "move_fixture",
    "swap_fixture",
    "set_circuit",
    "set_gas_header",
    "set_hood",
    "set_operation",
    "set_routes",
    "electrify",
];

/// Fields a swap keeps: the fixture's identity and its anchor.
const ANCHOR: [&str; 3] = ["fixture_id", "x_mm", "y_mm"];

impl ChangeOp {
    /// The op's wire name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::AddFixture { .. } => OP_NAMES[0],
            Self::RemoveFixture { .. } => OP_NAMES[1],
            Self::MoveFixture { .. } => OP_NAMES[2],
            Self::SwapFixture { .. } => OP_NAMES[3],
            Self::SetCircuit { .. } => OP_NAMES[4],
            Self::SetGasHeader { .. } => OP_NAMES[5],
            Self::SetHood { .. } => OP_NAMES[6],
            Self::SetOperation { .. } => OP_NAMES[7],
            Self::SetRoutes { .. } => OP_NAMES[8],
            Self::Electrify { .. } => OP_NAMES[9],
        }
    }

    /// Parse one op object.
    ///
    /// # Errors
    /// Names the field that is missing, mistyped or not taken by the op.
    pub fn parse(v: &JsonValue) -> Result<Self, String> {
        let m = obj_of(v, "an op")?;
        let op = get_str(m, "op")?;
        match op.as_str() {
            "add_fixture" => {
                only(m, &["op", "fixture"])?;
                let fixture = get_obj(m, "fixture")?.ok_or("fixture is required")?;
                get_str(&fixture, "fixture_id").map_err(|e| format!("fixture.{e}"))?;
                Ok(Self::AddFixture { fixture })
            }
            "remove_fixture" => {
                only(m, &["op", "fixture_id"])?;
                Ok(Self::RemoveFixture {
                    fixture_id: get_str(m, "fixture_id")?,
                })
            }
            "move_fixture" => {
                only(m, &["op", "fixture_id", "x_mm", "y_mm", "front_facing"])?;
                let front_facing = match m.get("front_facing") {
                    None => None,
                    Some(JsonValue::Null) => Some(None),
                    Some(JsonValue::String(t))
                        if ["+x", "-x", "+y", "-y"].contains(&t.as_str()) =>
                    {
                        Some(Some(t.clone()))
                    }
                    Some(_) => return Err("front_facing must be +x, -x, +y, -y or null".to_owned()),
                };
                Ok(Self::MoveFixture {
                    fixture_id: get_str(m, "fixture_id")?,
                    x_mm: get_num(m, "x_mm")?,
                    y_mm: get_num(m, "y_mm")?,
                    front_facing,
                })
            }
            "swap_fixture" => {
                only(m, &["op", "fixture_id", "fixture", "remove"])?;
                let fixture = get_obj(m, "fixture")?.unwrap_or_default();
                let remove = get_strs(m, "remove")?;
                if fixture.is_empty() && remove.is_empty() {
                    return Err("swap_fixture needs fixture fields to set or remove".to_owned());
                }
                if ANCHOR
                    .iter()
                    .any(|k| fixture.contains_key(*k) || remove.iter().any(|r| r == k))
                {
                    return Err(
                        "swap_fixture keeps fixture_id, x_mm and y_mm; use move_fixture to move it"
                            .to_owned(),
                    );
                }
                if let Some(k) = remove.iter().find(|k| fixture.contains_key(k.as_str())) {
                    return Err(format!("swap_fixture both sets and removes {k:?}"));
                }
                Ok(Self::SwapFixture {
                    fixture_id: get_str(m, "fixture_id")?,
                    fixture,
                    remove,
                })
            }
            "set_circuit" => {
                only(m, &["op", "circuit_id", "circuit", "fixtures"])?;
                let (circuit_id, circuit, fixtures) =
                    upsert_fields(m, "circuit_id", "circuit", true)?;
                Ok(Self::SetCircuit {
                    circuit_id,
                    circuit,
                    fixtures,
                })
            }
            "set_gas_header" => {
                only(m, &["op", "header_id", "gas_header", "fixtures"])?;
                let (header_id, gas_header, fixtures) =
                    upsert_fields(m, "header_id", "gas_header", true)?;
                Ok(Self::SetGasHeader {
                    header_id,
                    gas_header,
                    fixtures,
                })
            }
            "set_hood" => {
                only(m, &["op", "hood_id", "hood", "operation"])?;
                let (hood_id, hood, _) = upsert_fields(m, "hood_id", "hood", false)?;
                let operation = get_obj(m, "operation")?;
                if hood.is_none() && operation.is_none() {
                    return Err("set_hood needs hood or operation".to_owned());
                }
                Ok(Self::SetHood {
                    hood_id,
                    hood,
                    operation,
                })
            }
            "set_operation" | "set_routes" => {
                only(m, &["op", "patch"])?;
                match m.get("patch") {
                    Some(patch @ JsonValue::Object(_)) if op == "set_operation" => {
                        Ok(Self::SetOperation {
                            patch: patch.clone(),
                        })
                    }
                    Some(patch @ JsonValue::Object(_)) => Ok(Self::SetRoutes {
                        patch: patch.clone(),
                    }),
                    _ => Err("patch must be an object (an RFC 7396 merge patch)".to_owned()),
                }
            }
            "electrify" => {
                only(m, &["op", "voltage_v", "phases", "fixtures"])?;
                let voltage_v = get_num(m, "voltage_v")?;
                if !(100.0..=1_000.0).contains(&voltage_v) {
                    return Err("voltage_v must lie in [100, 1000] V".to_owned());
                }
                let phases = match get_num(m, "phases")? {
                    n if (n - 1.0).abs() < 1.0e-9 => ElectricalPhase::SinglePhase,
                    n if (n - 3.0).abs() < 1.0e-9 => ElectricalPhase::ThreePhase,
                    _ => return Err("phases must be 1 or 3".to_owned()),
                };
                let raw = get_obj(m, "fixtures")?.ok_or("fixtures is required")?;
                if raw.is_empty() {
                    return Err("fixtures must name at least one gas appliance".to_owned());
                }
                let mut fixtures = Vec::with_capacity(raw.len());
                for (id, v) in &raw {
                    let c = Counterpart::parse(v).map_err(|e| format!("fixtures.{id}: {e}"))?;
                    fixtures.push((id.clone(), c));
                }
                Ok(Self::Electrify {
                    voltage_v,
                    phases,
                    fixtures,
                })
            }
            "set_schedule" => {
                Err("set_schedule is not available yet: it needs the operating-day bill".to_owned())
            }
            other => Err(format!(
                "unknown op {other:?}; expected one of {}",
                OP_NAMES.join(", ")
            )),
        }
    }

    /// Apply the op to a kitchen-run request in place.
    ///
    /// # Errors
    /// An unknown fixture, circuit, header or hood id, or a duplicate fixture
    /// id. Whether the result is a valid request is kitchen-run's call.
    pub fn apply(&self, request: &mut JsonValue) -> Result<(), String> {
        match self {
            Self::AddFixture { fixture } => {
                let id = get_str(fixture, "fixture_id")?;
                let fixtures = list(assembly(request)?, "fixtures")?;
                if position(fixtures, "fixture_id", &id).is_some() {
                    return Err(format!("duplicate fixture id {id:?}"));
                }
                fixtures.push(JsonValue::Object(fixture.clone()));
            }
            Self::RemoveFixture { fixture_id } => {
                let fixtures = list(assembly(request)?, "fixtures")?;
                let i = position(fixtures, "fixture_id", fixture_id)
                    .ok_or_else(|| format!("unknown fixture id {fixture_id:?}"))?;
                fixtures.remove(i);
            }
            Self::MoveFixture {
                fixture_id,
                x_mm,
                y_mm,
                front_facing,
            } => {
                let fixtures = list(assembly(request)?, "fixtures")?;
                let f = entry_mut(fixtures, "fixture_id", fixture_id, "fixture")?;
                f.insert("x_mm".to_owned(), JsonValue::Number(*x_mm));
                f.insert("y_mm".to_owned(), JsonValue::Number(*y_mm));
                match front_facing {
                    None => {}
                    Some(None) => {
                        f.remove("front_facing");
                    }
                    Some(Some(t)) => {
                        f.insert("front_facing".to_owned(), JsonValue::String(t.clone()));
                    }
                }
            }
            Self::SwapFixture {
                fixture_id,
                fixture,
                remove,
            } => {
                let fixtures = list(assembly(request)?, "fixtures")?;
                let f = entry_mut(fixtures, "fixture_id", fixture_id, "fixture")?;
                for k in remove {
                    f.remove(k);
                }
                for (k, v) in fixture {
                    f.insert(k.clone(), v.clone());
                }
            }
            Self::SetCircuit {
                circuit_id,
                circuit,
                fixtures,
            } => {
                upsert(
                    request,
                    "circuits",
                    "circuit_id",
                    circuit_id,
                    circuit.as_ref(),
                    "circuit",
                )?;
                assign(request, fixtures, "circuit_id", circuit_id)?;
            }
            Self::SetGasHeader {
                header_id,
                gas_header,
                fixtures,
            } => {
                upsert(
                    request,
                    "gas_headers",
                    "header_id",
                    header_id,
                    gas_header.as_ref(),
                    "gas header",
                )?;
                assign(request, fixtures, "gas_header_id", header_id)?;
            }
            Self::SetHood {
                hood_id,
                hood,
                operation,
            } => {
                upsert(request, "hoods", "hood_id", hood_id, hood.as_ref(), "hood")?;
                if let Some(fields) = operation {
                    let entry = object_at(
                        object_at(object_at(root(request)?, "operation")?, "hoods")?,
                        hood_id,
                    )?;
                    for (k, v) in fields {
                        entry.insert(k.clone(), v.clone());
                    }
                }
            }
            Self::SetOperation { patch } => {
                let root = root(request)?;
                let current = root.remove("operation");
                root.insert("operation".to_owned(), merge_patch(current, patch));
            }
            Self::SetRoutes { .. } => {
                return Err(
                    "set_routes changes the menu routes, not the request; pass --rush".to_owned(),
                );
            }
            Self::Electrify { .. } => {
                self.apply_in(request, Path::new("."))?;
            }
        }
        Ok(())
    }

    /// [`Self::apply`], reading the reference records an `electrify` op names from
    /// `data/kitchens/references` above `dir` or the working directory. Returns one row per
    /// appliance an `electrify` op swapped (none for any other op).
    ///
    /// # Errors
    /// As [`Self::apply`]; for `electrify`, an appliance that is not on gas, a record that is
    /// missing or of another test, or a model, setback or heat release the counterpart does not
    /// say how to carry over.
    pub fn apply_in(&self, request: &mut JsonValue, dir: &Path) -> Result<Vec<JsonValue>, String> {
        let Self::Electrify {
            voltage_v,
            phases,
            fixtures,
        } = self
        else {
            self.apply(request)?;
            return Ok(Vec::new());
        };
        fixtures
            .iter()
            .map(|(id, c)| {
                electrify_one(request, id, c, (*voltage_v, *phases), dir)
                    .map_err(|e| format!("{id}: {e}"))
            })
            .collect()
    }

    /// Apply a `set_routes` op to the rush's menu routes in place.
    ///
    /// # Errors
    /// Any other op.
    pub fn apply_routes(&self, routes: &mut JsonValue) -> Result<(), String> {
        let Self::SetRoutes { patch } = self else {
            return Err(format!(
                "{} changes the request, not the routes",
                self.name()
            ));
        };
        *routes = merge_patch(Some(std::mem::replace(routes, JsonValue::Null)), patch);
        Ok(())
    }

    /// The op that undoes this one exactly, computed from the request as it
    /// was before this op: applying both restores the canonical bytes.
    ///
    /// # Errors
    /// Only `move_fixture` and `swap_fixture` have an exact inverse (removing
    /// and re-adding a fixture would change its place in the array).
    pub fn inverse(&self, before: &JsonValue) -> Result<Self, String> {
        let fixture = |id: &str| -> Result<&Obj, String> {
            let fixtures = match before {
                JsonValue::Object(m) => match m.get("assembly") {
                    Some(JsonValue::Object(a)) => match a.get("fixtures") {
                        Some(JsonValue::Array(f)) => f,
                        _ => return Err("request.assembly.fixtures must be an array".to_owned()),
                    },
                    _ => return Err("request.assembly must be an object".to_owned()),
                },
                _ => return Err("the request must be a JSON object".to_owned()),
            };
            match position(fixtures, "fixture_id", id).map(|i| &fixtures[i]) {
                Some(JsonValue::Object(f)) => Ok(f),
                _ => Err(format!("unknown fixture id {id:?}")),
            }
        };
        match self {
            Self::MoveFixture {
                fixture_id,
                front_facing,
                ..
            } => {
                let f = fixture(fixture_id)?;
                let x_mm = get_num(f, "x_mm")?;
                let y_mm = get_num(f, "y_mm")?;
                let front_facing = front_facing.as_ref().map(|_| match f.get("front_facing") {
                    Some(JsonValue::String(t)) => Some(t.clone()),
                    _ => None,
                });
                Ok(Self::MoveFixture {
                    fixture_id: fixture_id.clone(),
                    x_mm,
                    y_mm,
                    front_facing,
                })
            }
            Self::SwapFixture {
                fixture_id,
                fixture: set,
                remove,
            } => {
                let f = fixture(fixture_id)?;
                let mut restore = Obj::new();
                let mut drop = Vec::new();
                for k in set.keys().chain(remove.iter()) {
                    match f.get(k) {
                        Some(v) => {
                            restore.insert(k.clone(), v.clone());
                        }
                        None => drop.push(k.clone()),
                    }
                }
                sort_strings(&mut drop);
                drop.dedup();
                Ok(Self::SwapFixture {
                    fixture_id: fixture_id.clone(),
                    fixture: restore,
                    remove: drop,
                })
            }
            other => Err(format!(
                "{} has no exact inverse; only move_fixture and swap_fixture do",
                other.name()
            )),
        }
    }
}

/// `(id, fields, fixtures)` of an upsert op (`set_circuit`, `set_gas_header`, `set_hood`).
fn upsert_fields(
    m: &Obj,
    id_key: &str,
    fields_key: &str,
    with_fixtures: bool,
) -> Result<(String, Option<Obj>, Vec<String>), String> {
    let id = get_str(m, id_key)?;
    let fields = get_obj(m, fields_key)?;
    if let Some(f) = &fields {
        match f.get(id_key) {
            None => {}
            Some(JsonValue::String(s)) if *s == id => {}
            Some(_) => {
                return Err(format!(
                    "{fields_key}.{id_key} must match {id_key}; renaming is a remove and an add"
                ));
            }
        }
    }
    let fixtures = if with_fixtures {
        get_strs(m, "fixtures")?
    } else {
        Vec::new()
    };
    if fields.is_none() && fixtures.is_empty() && with_fixtures {
        return Err(format!("needs {fields_key} or fixtures"));
    }
    Ok((id, fields, fixtures))
}

fn root(request: &mut JsonValue) -> Result<&mut Obj, String> {
    match request {
        JsonValue::Object(m) => Ok(m),
        _ => Err("the request must be a JSON object".to_owned()),
    }
}

fn assembly(request: &mut JsonValue) -> Result<&mut Obj, String> {
    match root(request)?.get_mut("assembly") {
        Some(JsonValue::Object(m)) => Ok(m),
        _ => Err("request.assembly must be an object".to_owned()),
    }
}

/// `assembly[key]` as an array; an absent list starts empty.
fn list<'a>(assembly: &'a mut Obj, key: &str) -> Result<&'a mut Vec<JsonValue>, String> {
    match assembly
        .entry(key.to_owned())
        .or_insert_with(|| JsonValue::Array(Vec::new()))
    {
        JsonValue::Array(a) => Ok(a),
        _ => Err(format!("assembly.{key} must be an array")),
    }
}

/// `m[key]` as an object; an absent or null member starts empty.
fn object_at<'a>(m: &'a mut Obj, key: &str) -> Result<&'a mut Obj, String> {
    let slot = m
        .entry(key.to_owned())
        .or_insert_with(|| JsonValue::Object(Obj::new()));
    if matches!(slot, JsonValue::Null) {
        *slot = JsonValue::Object(Obj::new());
    }
    match slot {
        JsonValue::Object(o) => Ok(o),
        _ => Err(format!("{key} must be an object")),
    }
}

fn position(items: &[JsonValue], id_key: &str, id: &str) -> Option<usize> {
    items.iter().position(|v| match v {
        JsonValue::Object(m) => matches!(m.get(id_key), Some(JsonValue::String(s)) if s == id),
        _ => false,
    })
}

fn entry_mut<'a>(
    items: &'a mut [JsonValue],
    id_key: &str,
    id: &str,
    what: &str,
) -> Result<&'a mut Obj, String> {
    let i = position(items, id_key, id).ok_or_else(|| format!("unknown {what} id {id:?}"))?;
    match &mut items[i] {
        JsonValue::Object(m) => Ok(m),
        _ => Err(format!("{what} {id:?} is not an object")),
    }
}

/// Set `fields` on the entry `id` of `assembly[list_key]`, adding the entry
/// when the id is new.
fn upsert(
    request: &mut JsonValue,
    list_key: &str,
    id_key: &str,
    id: &str,
    fields: Option<&Obj>,
    what: &str,
) -> Result<(), String> {
    let items = list(assembly(request)?, list_key)?;
    match (position(items, id_key, id), fields) {
        (Some(i), Some(fields)) => {
            if let JsonValue::Object(m) = &mut items[i] {
                for (k, v) in fields {
                    m.insert(k.clone(), v.clone());
                }
            }
        }
        (None, Some(fields)) => {
            let mut m = fields.clone();
            m.insert(id_key.to_owned(), JsonValue::String(id.to_owned()));
            items.push(JsonValue::Object(m));
        }
        (Some(_), None) => {}
        (None, None) => return Err(format!("unknown {what} id {id:?}")),
    }
    Ok(())
}

fn assign(
    request: &mut JsonValue,
    fixtures: &[String],
    key: &str,
    value: &str,
) -> Result<(), String> {
    let items = list(assembly(request)?, "fixtures")?;
    for id in fixtures {
        entry_mut(items, "fixture_id", id, "fixture")?
            .insert(key.to_owned(), JsonValue::String(value.to_owned()));
    }
    Ok(())
}

/// RFC 7396: objects merge member by member, `null` deletes, anything else replaces.
fn merge_patch(target: Option<JsonValue>, patch: &JsonValue) -> JsonValue {
    let JsonValue::Object(p) = patch else {
        return patch.clone();
    };
    let mut t = match target {
        Some(JsonValue::Object(m)) => m,
        _ => Obj::new(),
    };
    for (k, v) in p {
        if matches!(v, JsonValue::Null) {
            t.remove(k);
        } else {
            let current = t.remove(k);
            t.insert(k.clone(), merge_patch(current, v));
        }
    }
    JsonValue::Object(t)
}

/// Watts per Btu/h (international table Btu).
const BTU_H_W: f64 = 1_055.055_852_62 / 3_600.0;

/// The object at `path` below `m`, if every step is an object.
fn member_mut<'a>(m: &'a mut Obj, path: &[&str]) -> Option<&'a mut Obj> {
    path.iter().try_fold(m, |cur, k| match cur.get_mut(*k) {
        Some(JsonValue::Object(o)) => Some(o),
        _ => None,
    })
}

fn record_text(record: &JsonValue, path: &str) -> String {
    match rec_value(record, path) {
        Ok(JsonValue::String(s)) => s.clone(),
        _ => String::new(),
    }
}

/// A reference record's measured production capacity [lb/h] and measured input [W].
fn capacity_and_input(record: &JsonValue, id: &str) -> Result<(f64, f64), String> {
    let capacity = rec_num(record, "reported.production_capacity_lb_h")
        .or_else(|_| rec_num(record, "heavy_load.production_capacity_lb_h"))
        .map_err(|_| format!("reference {id} reports no production capacity"))?;
    let input_w = match (
        rec_num(record, "appliance.measured_input_btu_h"),
        rec_num(record, "appliance.measured_input_kw"),
    ) {
        (Ok(btu_h), _) => btu_h * BTU_H_W,
        (_, Ok(kw)) => kw * 1_000.0,
        _ => return Err(format!("reference {id} gives no measured input")),
    };
    if !(capacity > 0.0 && input_w > 0.0) {
        return Err(format!(
            "reference {id}: capacity and input must be positive"
        ));
    }
    Ok((capacity, input_w))
}

/// The input [W] of the counterpart of a gas appliance of `gas_w`, and its basis.
fn counterpart_input(
    input: &CounterpartInput,
    gas_w: f64,
    dir: &Path,
) -> Result<(f64, String), String> {
    let (gas, electric) = match input {
        CounterpartInput::Typed { rated_power_w } => {
            return Ok((
                *rated_power_w,
                "typed: the operator's rated input".to_owned(),
            ));
        }
        CounterpartInput::References { gas, electric } => (gas, electric),
    };
    // The working directory as an absolute path: a relative "." has no parent to climb to.
    let cwd = std::env::current_dir().unwrap_or_default();
    let starts = [dir, cwd.as_path()];
    let read = |id: &str, field: &str| -> Result<JsonValue, String> {
        let (path, text) = find_reference_record(&starts, id, field)?;
        parse_canonical_json(&text).map_err(|e| format!("{}: {e}", path.display()))
    };
    let (g, e) = (
        read(gas, "references.gas")?,
        read(electric, "references.electric")?,
    );
    let test = |r: &JsonValue| {
        record_text(r, "standard")
            .split(',')
            .next()
            .unwrap_or("")
            .trim()
            .to_owned()
    };
    let standard = test(&g);
    if standard.is_empty() || standard != test(&e) {
        return Err(format!(
            "references {gas} and {electric} are not records of one ASTM test"
        ));
    }
    if rec_num(&g, "appliance.measured_input_btu_h").is_err() {
        return Err(format!(
            "reference {gas} is not a gas appliance's (no measured input in Btu/h)"
        ));
    }
    if rec_num(&e, "appliance.measured_input_kw").is_err() {
        return Err(format!(
            "reference {electric} is not an electric appliance's (no measured input in kW)"
        ));
    }
    let (pc_g, in_g) = capacity_and_input(&g, gas)?;
    let (pc_e, in_e) = capacity_and_input(&e, electric)?;
    let basis = format!(
        "{standard} production capacity per input: {gas} (report {}) {pc_g:.1} lb/h at {in_g:.0} \
         W, {electric} (report {}) {pc_e:.1} lb/h at {in_e:.0} W",
        record_text(&g, "source.report"),
        record_text(&e, "source.report"),
    );
    Ok((gas_w * (pc_g / in_g) / (pc_e / in_e), basis))
}

/// Swap the gas appliance `id` for counterpart `c` on a new branch circuit fed at `supply`
/// (voltage, phases), and carry the swap into the request's operation.
fn electrify_one(
    request: &mut JsonValue,
    id: &str,
    c: &Counterpart,
    supply: (f64, ElectricalPhase),
    dir: &Path,
) -> Result<JsonValue, String> {
    let (voltage_v, phases) = supply;
    let (gas_w, header) = {
        let fixtures = list(assembly(request)?, "fixtures")?;
        let f = entry_mut(fixtures, "fixture_id", id, "fixture")?;
        match f.get("heating_source") {
            Some(JsonValue::String(s)) if s == "GasBurner" => {}
            other => {
                return Err(format!("is not a gas appliance (heating_source {other:?})"));
            }
        }
        (
            get_num(f, "rated_power_w")?,
            f.get("gas_header_id").cloned(),
        )
    };
    let (input_w, basis) = counterpart_input(&c.input, gas_w, dir)?;
    let input_w = input_w.round();
    let breaker_amps = branch_breaker_a(input_w, voltage_v, phases).ok_or_else(|| {
        format!("{input_w} W needs more than the largest standard breaker at {voltage_v} V")
    })?;
    let circuit_id = format!("ckt-electrify-{id}");
    let circuits = list(assembly(request)?, "circuits")?;
    if position(circuits, "circuit_id", &circuit_id).is_some() {
        return Err(format!("circuit {circuit_id:?} already exists"));
    }
    let circuit = jo(vec![
        ("circuit_id", js(&circuit_id)),
        ("voltage_v", JsonValue::Number(voltage_v)),
        ("breaker_amps", JsonValue::Number(breaker_amps)),
        ("phases", JsonValue::Number(f64::from(phases.count()))),
    ]);
    circuits.push(circuit.clone());
    let fixtures = list(assembly(request)?, "fixtures")?;
    let f = entry_mut(fixtures, "fixture_id", id, "fixture")?;
    f.remove("gas_header_id");
    f.insert("heating_source".to_owned(), js(&c.heating_source));
    f.insert("archetype_id".to_owned(), js(&c.archetype_id));
    f.insert("rated_power_w".to_owned(), JsonValue::Number(input_w));
    f.insert("circuit_id".to_owned(), js(&circuit_id));
    let model = electrify_operation(root(request)?, id, c, input_w / gas_w, voltage_v)?;
    Ok(jo(vec![
        ("fixture_id", js(id)),
        ("gas_input_w", JsonValue::Number(gas_w)),
        ("gas_header_id", header.unwrap_or(JsonValue::Null)),
        ("heating_source", js(&c.heating_source)),
        ("archetype_id", js(&c.archetype_id)),
        ("input_w", JsonValue::Number(input_w)),
        ("input_basis", js(&basis)),
        ("circuit", circuit),
        ("model", model.map_or(JsonValue::Null, js)),
    ]))
}

/// Carry the swap of `id` into the request's `operation`: a `gas_hob` model becomes an
/// `induction_hob` model of the same units and pot, each unit's input times `ratio` (the
/// counterpart's input over the gas appliance's), fed at `voltage_v`; a gas hob's setback setting
/// becomes the counterpart's `setback_k`; a typed duty's heat release becomes the counterpart's.
/// Returns the model change, if any.
fn electrify_operation(
    root: &mut Obj,
    id: &str,
    c: &Counterpart,
    ratio: f64,
    voltage_v: f64,
) -> Result<Option<&'static str>, String> {
    let mut changed = None;
    if let Some(model) = member_mut(root, &["operation", "schedule", "models", id]) {
        match model.get("kind") {
            Some(JsonValue::String(k)) if k == "gas_hob" => {}
            other => {
                return Err(format!(
                    "operation.schedule.models.{id} is a {other:?} model; electrify carries \
                     over gas_hob models"
                ));
            }
        }
        if c.heating_source != "InductionCoil" {
            return Err(format!(
                "operation.schedule.models.{id} is a gas hob, whose counterpart is an induction \
                 hob: heating_source must be InductionCoil"
            ));
        }
        let band_k = c.band_k.ok_or_else(|| {
            format!("operation.schedule.models.{id} is a gas hob: band_k (the induction control band) is required")
        })?;
        let input_hhv_w = get_num(model, "input_hhv_w")?;
        let mut next = Obj::new();
        next.insert("kind".to_owned(), js("induction_hob"));
        for k in ["units", "pot"] {
            if let Some(v) = model.get(k) {
                next.insert(k.to_owned(), v.clone());
            }
        }
        if let Some(pot) = &c.pot {
            next.insert("pot".to_owned(), JsonValue::Object(pot.clone()));
        }
        next.insert("input_w".to_owned(), JsonValue::Number(input_hhv_w * ratio));
        next.insert("supply_v".to_owned(), JsonValue::Number(voltage_v));
        next.insert("band_k".to_owned(), JsonValue::Number(band_k));
        *model = next;
        changed = Some("gas_hob to induction_hob");
    } else if c.band_k.is_some() || c.pot.is_some() {
        return Err(
            "band_k and pot are for an appliance with a gas_hob model in \
             operation.schedule.models"
                .to_owned(),
        );
    }
    let setback = &["operation", "setback", "appliances"];
    let has_setback = member_mut(root, setback).is_some_and(|a| a.contains_key(id));
    match (has_setback, c.setback_k) {
        (true, Some(k)) => {
            if let Some(a) = member_mut(root, setback) {
                a.insert(id.to_owned(), jo(vec![("setback_k", JsonValue::Number(k))]));
            }
        }
        (true, None) => {
            return Err(format!(
                "operation.setback.appliances.{id} sets a burner setting: give the \
                 counterpart's setback_k"
            ));
        }
        (false, Some(_)) => {
            return Err(format!(
                "setback_k replaces a setback in operation.setback.appliances.{id}, which has none"
            ));
        }
        (false, None) => {}
    }
    let had_release =
        member_mut(root, &["operation", "heat_release"]).is_some_and(|h| h.contains_key(id));
    match &c.heat_release {
        Some(h) => {
            object_at(object_at(root, "operation")?, "heat_release")?
                .insert(id.to_owned(), JsonValue::Object(h.clone()));
        }
        None if had_release => {
            return Err(format!(
                "operation.heat_release.{id} is the gas appliance's: give the counterpart's \
                 heat_release"
            ));
        }
        None => {}
    }
    Ok(changed)
}

#[inline(never)]
fn obj_of<'a>(v: &'a JsonValue, what: &str) -> Result<&'a Obj, String> {
    match v {
        JsonValue::Object(m) => Ok(m),
        _ => Err(format!("{what} must be a JSON object")),
    }
}

#[inline(never)]
fn get_str(m: &Obj, k: &str) -> Result<String, String> {
    match m.get(k) {
        Some(JsonValue::String(s)) if !s.is_empty() => Ok(s.clone()),
        _ => Err(format!("{k} must be a non-empty string")),
    }
}

#[inline(never)]
fn get_num(m: &Obj, k: &str) -> Result<f64, String> {
    match m.get(k) {
        Some(JsonValue::Number(n)) => Ok(*n),
        _ => Err(format!("{k} must be a number")),
    }
}

#[inline(never)]
fn get_obj(m: &Obj, k: &str) -> Result<Option<Obj>, String> {
    match m.get(k) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Object(o)) => Ok(Some(o.clone())),
        Some(_) => Err(format!("{k} must be an object")),
    }
}

#[inline(never)]
fn get_strs(m: &Obj, k: &str) -> Result<Vec<String>, String> {
    match m.get(k) {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                JsonValue::String(s) if !s.is_empty() => Ok(s.clone()),
                _ => Err(format!("{k} must be an array of non-empty strings")),
            })
            .collect(),
        Some(_) => Err(format!("{k} must be an array of strings")),
    }
}

#[inline(never)]
fn only(m: &Obj, allowed: &[&str]) -> Result<(), String> {
    match m.keys().find(|k| !allowed.contains(&k.as_str())) {
        Some(k) => Err(format!(
            "unknown field {k:?} (allowed: {})",
            allowed.join(", ")
        )),
        None => Ok(()),
    }
}

/// One named option of a change set.
#[derive(Clone, Debug, PartialEq)]
pub struct ChangeOption {
    /// The operator's name for the option.
    pub name: String,
    /// The ops, applied in order.
    pub ops: Vec<ChangeOp>,
}

/// What a change set ranks its options by.
#[derive(Clone, Debug, PartialEq)]
pub enum ObjectiveSpec {
    /// One registry metric (`{"metric": path}`), ranked in its own better direction.
    Metric(String),
    /// A weighted sum of currency metrics (`{"dollars": [{"metric": path, "weight": w}, ...]}`),
    /// lower wins. The weights put the terms on one footing (12 for a monthly cost beside yearly
    /// ones); a metric whose better direction is higher, a saving, counts against the sum.
    Dollars(Vec<(String, f64)>),
}

/// The most terms a `dollars` objective may sum.
const MAX_DOLLAR_TERMS: usize = 32;

impl ObjectiveSpec {
    fn parse(o: &Obj) -> Result<Self, String> {
        only(o, &["metric", "dollars"]).map_err(|e| format!("objective: {e}"))?;
        match (o.get("metric"), o.get("dollars")) {
            (Some(_), None) => Ok(Self::Metric(
                get_str(o, "metric").map_err(|e| format!("objective.{e}"))?,
            )),
            (None, Some(JsonValue::Array(terms))) => {
                if terms.is_empty() || terms.len() > MAX_DOLLAR_TERMS {
                    return Err(format!(
                        "objective.dollars must name 1 to {MAX_DOLLAR_TERMS} metrics"
                    ));
                }
                let mut out: Vec<(String, f64)> = Vec::with_capacity(terms.len());
                for (i, t) in terms.iter().enumerate() {
                    let p = format!("objective.dollars[{i}]");
                    let m = obj_of(t, &p)?;
                    only(m, &["metric", "weight"]).map_err(|e| format!("{p}: {e}"))?;
                    let metric = get_str(m, "metric").map_err(|e| format!("{p}.{e}"))?;
                    let weight = get_num(m, "weight").map_err(|e| format!("{p}.{e}"))?;
                    if !(weight.is_finite() && weight > 0.0) {
                        return Err(format!(
                            "{p}.weight must be a positive number (a saving's sign comes from its \
                             better direction)"
                        ));
                    }
                    if out.iter().any(|(seen, _)| *seen == metric) {
                        return Err(format!("{p}: metric {metric:?} is named twice"));
                    }
                    out.push((metric, weight));
                }
                Ok(Self::Dollars(out))
            }
            (None, Some(_)) => Err("objective.dollars must be an array".to_owned()),
            (Some(_), Some(_)) => Err("objective names a metric or dollars, not both".to_owned()),
            (None, None) => Err("objective needs metric or dollars".to_owned()),
        }
    }
}

/// A parsed `frankensim.kitchen_changes.v1` document.
#[derive(Clone, Debug, PartialEq)]
pub struct ChangeSet {
    /// What options are ranked by, if anything.
    pub objective: Option<ObjectiveSpec>,
    /// The options, in the order given.
    pub options: Vec<ChangeOption>,
}

impl ChangeSet {
    /// Parse a change set.
    ///
    /// # Errors
    /// The schema, a missing or duplicate option name, or the first malformed
    /// op of each option, with its index.
    pub fn parse(text: &str) -> Result<Self, String> {
        let root = parse_canonical_json(text).map_err(|e| format!("changes JSON: {e}"))?;
        let m = obj_of(&root, "the change set")?;
        only(m, &["schema", "objective", "options"])?;
        if get_str(m, "schema").ok().as_deref() != Some(KITCHEN_CHANGES_SCHEMA) {
            return Err(format!("changes schema must be {KITCHEN_CHANGES_SCHEMA:?}"));
        }
        let objective = match get_obj(m, "objective")? {
            None => None,
            Some(o) => Some(ObjectiveSpec::parse(&o)?),
        };
        let Some(JsonValue::Array(raw)) = m.get("options") else {
            return Err("options must be an array".to_owned());
        };
        if raw.is_empty() || raw.len() > MAX_OPTIONS {
            return Err(format!("options must name 1 to {MAX_OPTIONS} options"));
        }
        let mut names = SmallSet::new();
        let mut options = Vec::with_capacity(raw.len());
        let mut refusals = Vec::new();
        for (i, v) in raw.iter().enumerate() {
            match parse_option(i, v, &mut names) {
                Ok(o) => options.push(o),
                Err(e) => refusals.push(e),
            }
        }
        if !refusals.is_empty() {
            return Err(refusals.join("; "));
        }
        Ok(Self { objective, options })
    }
}

fn parse_option(
    i: usize,
    v: &JsonValue,
    names: &mut SmallSet<String>,
) -> Result<ChangeOption, String> {
    let o = obj_of(v, "an option").map_err(|e| format!("options[{i}]: {e}"))?;
    only(o, &["name", "ops"]).map_err(|e| format!("options[{i}]: {e}"))?;
    let name = get_str(o, "name").map_err(|e| format!("options[{i}]: {e}"))?;
    if name.chars().count() > MAX_NAME_CHARS || name.chars().any(char::is_control) {
        return Err(format!(
            "options[{i}]: name must be at most {MAX_NAME_CHARS} characters with no control characters"
        ));
    }
    if !names.insert(name.clone()) {
        return Err(format!("options[{i}]: duplicate option name {name:?}"));
    }
    let raw = match o.get("ops") {
        None | Some(JsonValue::Null) => &[][..],
        Some(JsonValue::Array(a)) if a.len() <= MAX_OPS => a.as_slice(),
        Some(_) => {
            return Err(format!(
                "option {name:?}: ops must be an array of at most {MAX_OPS} ops"
            ));
        }
    };
    let ops = raw
        .iter()
        .enumerate()
        .map(|(k, op)| ChangeOp::parse(op).map_err(|e| format!("option {name:?} op {k}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ChangeOption { name, ops })
}

/// Set every fixture's `front_facing` from a scene3d document's fixture yaw
/// (0 faces -y, +pi/2 faces +x, pi faces +y). The exemplar kitchens carry
/// their orientation only in scene3d.
///
/// # Errors
/// A fixture with no pose, or a yaw that is not a quarter turn.
pub fn facings_from_scene3d(assembly: &mut JsonValue, scene3d: &JsonValue) -> Result<(), String> {
    let mut yaw = SmallMap::new();
    let JsonValue::Object(scene) = scene3d else {
        return Err("scene3d must be an object".to_owned());
    };
    let Some(JsonValue::Array(poses)) = scene.get("fixtures") else {
        return Err("scene3d.fixtures must be an array".to_owned());
    };
    for f in poses {
        let JsonValue::Object(f) = f else { continue };
        let (Some(JsonValue::String(id)), Some(JsonValue::Object(pose))) =
            (f.get("fixture_id"), f.get("pose"))
        else {
            continue;
        };
        if let Some(JsonValue::Number(y)) = pose.get("yaw_rad") {
            yaw.insert(id.clone(), *y);
        }
    }
    let fixtures = list(
        match assembly {
            JsonValue::Object(m) => m,
            _ => return Err("the assembly must be an object".to_owned()),
        },
        "fixtures",
    )?;
    for f in fixtures {
        let JsonValue::Object(f) = f else { continue };
        let id = get_str(f, "fixture_id")?;
        let y = *yaw
            .get(&id)
            .ok_or_else(|| format!("scene3d has no pose for fixture {id:?}"))?;
        let quarter = (y / FRAC_PI_2).round();
        if (y - quarter * FRAC_PI_2).abs() > 1.0e-6 {
            return Err(format!("fixture {id:?}: yaw {y} is not a quarter turn"));
        }
        let facing = match (quarter as i64).rem_euclid(4) {
            0 => "-y",
            1 => "+x",
            2 => "+y",
            _ => "-x",
        };
        f.insert(
            "front_facing".to_owned(),
            JsonValue::String(facing.to_owned()),
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Diff and ranking (`frankensim-hzfis.3.2`)
// ---------------------------------------------------------------------------

/// One metric that differs between the base and an option.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricChange {
    /// Registry path.
    pub path: String,
    /// Unit.
    pub unit: &'static str,
    /// Which direction is an improvement.
    pub better: Better,
    /// Basis label from the registry.
    pub basis: String,
    /// Evidence color.
    pub color: &'static str,
    /// Base value; `None` when the base does not compute it.
    pub before: Option<f64>,
    /// Option value; `None` when the option does not compute it.
    pub after: Option<f64>,
}

impl MetricChange {
    /// `after - before` when both exist.
    #[must_use]
    pub fn delta(&self) -> Option<f64> {
        Some(self.after? - self.before?)
    }

    /// `delta / |before|` when both exist and `before` is not zero.
    #[must_use]
    pub fn rel_delta(&self) -> Option<f64> {
        let before = self.before?;
        (before != 0.0).then(|| self.delta().map(|d| d / before.abs()))?
    }

    /// `better`, `worse`, `changed` (no better direction), `new` or `gone`.
    #[must_use]
    pub fn direction(&self) -> &'static str {
        match (self.before, self.after) {
            (None, _) => "new",
            (_, None) => "gone",
            (Some(b), Some(a)) => match self.better {
                Better::None => "changed",
                Better::Lower if a < b => "better",
                Better::Higher if a > b => "better",
                _ => "worse",
            },
        }
    }
}

/// Everything that differs between a base report and an option's report.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Diff {
    /// Metrics whose value changed, appeared or disappeared, in registry order.
    pub metrics: Vec<MetricChange>,
    /// Flags the option has and the base did not.
    pub flags_gained: Vec<Flag>,
    /// Flags the base had and the option does not.
    pub flags_cleared: Vec<Flag>,
    /// `not_computed` entries of the base that the option computes.
    pub became_computable: Vec<String>,
    /// `not_computed` entries of the option that the base computed.
    pub stopped_being_computable: Vec<String>,
}

impl Diff {
    /// Whether nothing differs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.metrics.is_empty()
            && self.flags_gained.is_empty()
            && self.flags_cleared.is_empty()
            && self.became_computable.is_empty()
            && self.stopped_being_computable.is_empty()
    }
}

/// `not_computed` entries keyed by the analysis they name (the text before `: `).
fn not_computed(report: &JsonValue) -> SmallMap<String, String> {
    let JsonValue::Object(m) = report else {
        return SmallMap::new();
    };
    let Some(JsonValue::Array(items)) = m.get("not_computed") else {
        return SmallMap::new();
    };
    items
        .iter()
        .filter_map(|v| match v {
            JsonValue::String(s) => Some((s.split(": ").next().unwrap_or(s).to_owned(), s.clone())),
            _ => None,
        })
        .collect()
}

/// Diff two kitchen-run reports through the metric registry.
#[must_use]
pub fn diff_reports(base: &JsonValue, option: &JsonValue) -> Diff {
    let (before, after) = (report_metrics(base), report_metrics(option));
    let after_by_path: SmallMap<&str, &Metric> =
        after.iter().map(|m| (m.path.as_str(), m)).collect();
    let before_paths: SmallSet<&str> = before.iter().map(|m| m.path.as_str()).collect();
    let change = |m: &Metric, before: Option<f64>, after: Option<f64>| MetricChange {
        path: m.path.clone(),
        unit: m.unit,
        better: m.better,
        basis: m.basis.clone(),
        color: m.color,
        before,
        after,
    };
    let mut metrics = Vec::new();
    let mut seen = SmallSet::new();
    for b in &before {
        if !seen.insert(b.path.as_str()) {
            continue;
        }
        match after_by_path.get(b.path.as_str()) {
            Some(a) if a.value.to_bits() == b.value.to_bits() => {}
            Some(a) => metrics.push(change(a, Some(b.value), Some(a.value))),
            None => metrics.push(change(b, Some(b.value), None)),
        }
    }
    for a in &after {
        if !before_paths.contains(a.path.as_str()) && seen.insert(a.path.as_str()) {
            metrics.push(change(a, None, Some(a.value)));
        }
    }
    let (fb, fa): (SmallSet<Flag>, SmallSet<Flag>) = (
        report_flags(base).into_iter().collect(),
        report_flags(option).into_iter().collect(),
    );
    let (nb, na) = (not_computed(base), not_computed(option));
    Diff {
        metrics,
        flags_gained: fa.difference(&fb).cloned().collect(),
        flags_cleared: fb.difference(&fa).cloned().collect(),
        became_computable: nb
            .iter()
            .filter(|(k, _)| !na.contains_key(*k))
            .map(|(_, v)| v.clone())
            .collect(),
        stopped_being_computable: na
            .iter()
            .filter(|(k, _)| !nb.contains_key(*k))
            .map(|(_, v)| v.clone())
            .collect(),
    }
}

/// One screened option.
#[derive(Clone, Debug, PartialEq)]
pub struct OptionRun {
    /// The operator's name.
    pub name: String,
    /// Number of ops applied.
    pub op_count: usize,
    /// The canonical request that was screened.
    pub request: String,
    /// kitchen-run's report on it, with the `rush` section under `--rush`.
    pub report: JsonValue,
    /// Under `--rush`, the menu routes it was replayed along.
    pub routes: Option<String>,
    /// One row per appliance its `electrify` ops swapped.
    pub electrified: Vec<JsonValue>,
    /// What differs from the base.
    pub diff: Diff,
    /// The option's own flags.
    pub flags: Vec<Flag>,
    /// The base had flags and the option has none.
    pub clears_all: bool,
    /// Objective metric in the base and in the option.
    pub objective: Option<(Option<f64>, Option<f64>)>,
    /// 1-based rank.
    pub rank: usize,
}

/// The ranking objective: a registry metric and its better direction, or a weighted dollar sum.
#[derive(Clone, Debug, PartialEq)]
pub struct Objective {
    /// Registry path; `dollars` for a weighted dollar sum.
    pub metric: String,
    /// Which direction wins (lower for a dollar sum).
    pub better: Better,
    /// Unit.
    pub unit: &'static str,
    /// A dollar sum's terms: each metric with its signed weight, a saving's negative; empty for
    /// one metric.
    pub terms: Vec<(String, f64)>,
}

impl Objective {
    /// The objective in `report`, or `None` when a metric it needs is not computed there.
    #[must_use]
    pub fn value_in(&self, report: &JsonValue) -> Option<f64> {
        let metrics = report_metrics(report);
        let find = |path: &str| metrics.iter().find(|m| m.path == path).map(|m| m.value);
        if self.terms.is_empty() {
            return find(&self.metric);
        }
        self.terms
            .iter()
            .try_fold(0.0, |sum, (path, w)| find(path).map(|v| sum + w * v))
    }
}

/// `spec` checked against the metrics `reports` (the base's and every option's) compute.
fn resolve_objective(spec: &ObjectiveSpec, reports: &[&JsonValue]) -> Result<Objective, String> {
    let find = |path: &str| {
        reports
            .iter()
            .flat_map(|r| report_metrics(r))
            .find(|m| m.path == path)
            .ok_or_else(|| {
                format!("objective metric {path:?} is not computed for the base or any option")
            })
    };
    match spec {
        ObjectiveSpec::Metric(path) => {
            let found = find(path)?;
            if found.better == Better::None {
                return Err(format!(
                    "objective metric {path:?} has no better direction; pick a metric marked lower or higher"
                ));
            }
            Ok(Objective {
                metric: path.clone(),
                better: found.better,
                unit: found.unit,
                terms: Vec::new(),
            })
        }
        ObjectiveSpec::Dollars(terms) => {
            let mut signed = Vec::with_capacity(terms.len());
            for (path, weight) in terms {
                let found = find(path)?;
                if found.unit != "currency" {
                    return Err(format!(
                        "objective.dollars: metric {path:?} is in {}, not currency",
                        found.unit
                    ));
                }
                let sign = match found.better {
                    Better::Lower => 1.0,
                    Better::Higher => -1.0,
                    Better::None => {
                        return Err(format!(
                            "objective.dollars: metric {path:?} has no better direction, so it \
                             is neither a cost nor a saving"
                        ));
                    }
                };
                signed.push((path.clone(), sign * weight));
            }
            Ok(Objective {
                metric: "dollars".to_owned(),
                better: Better::Lower,
                unit: "currency",
                terms: signed,
            })
        }
    }
}

/// A finished what-if.
#[derive(Clone, Debug, PartialEq)]
pub struct WhatIf {
    /// The canonical base request.
    pub base_request: String,
    /// kitchen-run's report on the base.
    pub base_report: JsonValue,
    /// The objective, if the change set named one.
    pub objective: Option<Objective>,
    /// Every option screened, in the order the change set gave them.
    pub options: Vec<OptionRun>,
    /// The options a time limit left out.
    pub not_run: Vec<String>,
    /// `kitchen_whatif.json`.
    pub json: JsonValue,
    /// `report.html`.
    pub html: String,
}

impl WhatIf {
    /// Option indices in rank order.
    #[must_use]
    pub fn ranking(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.options.len()).collect();
        sort_usize_by(&mut order, &mut |a, b| {
            self.options[a].rank.cmp(&self.options[b].rank)
        });
        order
    }
}

fn canonical(v: &JsonValue) -> Result<String, String> {
    write_canonical_json(v).map_err(|e| format!("encode: {e}"))
}

fn blake3(text: &str) -> String {
    hash_bytes(text.as_bytes()).to_string()
}

/// Output file stem of option `i` (0-based): `option-01`, `option-02`, ...
#[must_use]
pub fn option_stem(i: usize) -> String {
    format!("option-{:02}", i + 1)
}

/// Apply and screen every option of `changes_text` against `request_text`.
///
/// # Errors
/// The base request refused by kitchen-run, a malformed change set, or every
/// option whose ops cannot be applied or whose result kitchen-run refuses,
/// each with the option name and op index.
pub fn whatif(request_text: &str, changes_text: &str) -> Result<WhatIf, String> {
    whatif_in(request_text, changes_text, Path::new("."))
}

/// [`whatif`] for a request read from `dir` (food cards a schedule names are found from there;
/// see [`screen_request_in`]).
///
/// # Errors
/// As [`whatif`].
pub fn whatif_in(request_text: &str, changes_text: &str, dir: &Path) -> Result<WhatIf, String> {
    whatif_rush(
        request_text,
        changes_text,
        dir,
        None,
        &mut Session::default(),
    )
}

/// The `--rush` inputs: the POS export and the menu routes every option is replayed on.
#[derive(Clone, Copy, Debug)]
pub struct RushInput<'a> {
    /// `tickets.csv`.
    pub tickets: &'a str,
    /// `menu_routes.json` of the base.
    pub routes: &'a str,
    /// Where the routes' food cards are found from (the routes file's directory).
    pub card_dir: &'a Path,
}

/// [`whatif_in`], with every report also carrying a `kitchen-rush` replay of `rush` as its
/// `rush` section (`frankensim-hzfis.5.3`); `set_routes` ops change the routes per option.
///
/// # Errors
/// As [`whatif`], plus kitchen-rush's refusal of the base or of an option, a `set_routes` op
/// without `rush`, and `session` stopping the base (an option it stops goes to `not_run`).
pub fn whatif_rush(
    request_text: &str,
    changes_text: &str,
    dir: &Path,
    rush: Option<RushInput<'_>>,
    session: &mut Session<'_>,
) -> Result<WhatIf, String> {
    let base = parse_canonical_json(request_text).map_err(|e| format!("request JSON: {e}"))?;
    let base_request = canonical(&base)?;
    if session.is_watched() {
        foresee(&kitchens_ahead(&base, changes_text, dir), dir, session);
    }
    let mut base_report = screen_in_session(&base_request, dir, session)
        .map_err(|e| format!("base request: kitchen-run refused it: {e}"))?;
    let base_routes = match rush {
        None => None,
        Some(r) => {
            let routes =
                parse_canonical_json(r.routes).map_err(|e| format!("menu routes JSON: {e}"))?;
            base_report = with_rush(base_report, &base_request, r, r.routes)
                .map_err(|e| format!("base request: kitchen-rush refused it: {e}"))?;
            Some(routes)
        }
    };
    let changes = ChangeSet::parse(changes_text)?;
    let mut screened = Vec::with_capacity(changes.options.len());
    let mut refusals = Vec::new();
    let mut not_run = Vec::new();
    let start = Screened {
        request: &base,
        text: &base_request,
        report: &base_report,
        routes: base_routes.as_ref(),
    };
    for option in &changes.options {
        match screen_option(&start, option, dir, rush, session) {
            Ok(r) => screened.push((option, r)),
            // An option that needs no new day is still answered after this one.
            Err(_) if session.take_stop() => not_run.push(option.name.clone()),
            Err(e) => refusals.push(e),
        }
    }
    if !refusals.is_empty() {
        return Err(refusals.join("; "));
    }
    let objective = match &changes.objective {
        None => None,
        Some(spec) => {
            let reports: Vec<&JsonValue> = std::iter::once(&base_report)
                .chain(screened.iter().map(|(_, (_, report, _, _))| report))
                .collect();
            Some(resolve_objective(spec, &reports)?)
        }
    };
    let value_of = |report: &JsonValue| objective.as_ref().and_then(|o| o.value_in(report));
    let base_flags = report_flags(&base_report);
    let base_value = value_of(&base_report);
    let mut options: Vec<OptionRun> = screened
        .into_iter()
        .map(|(option, (request, report, routes, electrified))| {
            let flags = report_flags(&report);
            OptionRun {
                name: option.name.clone(),
                op_count: option.ops.len(),
                diff: diff_reports(&base_report, &report),
                clears_all: !base_flags.is_empty() && flags.is_empty(),
                objective: objective.as_ref().map(|_| (base_value, value_of(&report))),
                flags,
                request,
                report,
                routes,
                electrified,
                rank: 0,
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..options.len()).collect();
    sort_usize_by(&mut order, &mut |a, b| {
        let key = |i: usize| options[i].objective.and_then(|(_, after)| after);
        let by_value = match (key(a), key(b)) {
            (Some(x), Some(y)) => {
                let c = x.total_cmp(&y);
                if objective
                    .as_ref()
                    .is_some_and(|o| o.better == Better::Higher)
                {
                    c.reverse()
                } else {
                    c
                }
            }
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        };
        by_value.then_with(|| options[a].name.cmp(&options[b].name))
    });
    for (rank, &i) in order.iter().enumerate() {
        options[i].rank = rank + 1;
    }
    let assembly_id = match &base_report {
        JsonValue::Object(m) => match m.get("assembly_id") {
            Some(JsonValue::String(s)) => s.clone(),
            _ => String::new(),
        },
        _ => String::new(),
    };
    let base_not_computed: Vec<String> = not_computed(&base_report).into_values().collect();
    let mut json = whatif_json(
        &assembly_id,
        &base_request,
        &base_flags,
        &base_not_computed,
        objective.as_ref(),
        &options,
        &order,
    );
    if !not_run.is_empty()
        && let JsonValue::Object(m) = &mut json
    {
        m.insert("schema".to_owned(), js(KITCHEN_WHATIF_PARTIAL_SCHEMA));
        m.insert("not_run".to_owned(), strings_json(&not_run));
    }
    let html = render_html(&Page {
        assembly_id: &assembly_id,
        base_digest: &blake3(&base_request),
        base_flags: &base_flags,
        base_not_computed: &base_not_computed,
        objective: objective.as_ref(),
        options: &options,
        not_run: &not_run,
        order: &order,
        bill: match &base_report {
            JsonValue::Object(m) => m.get("bill"),
            _ => None,
        },
    });
    Ok(WhatIf {
        base_request,
        base_report,
        objective,
        options,
        not_run,
        json,
        html,
    })
}

/// The base and what it becomes after each op of each option: every kitchen a what-if screens.
/// What cannot be read or applied is left for the what-if itself to refuse.
fn kitchens_ahead(base: &JsonValue, changes_text: &str, dir: &Path) -> Vec<JsonValue> {
    let mut kitchens = vec![base.clone()];
    let Ok(changes) = ChangeSet::parse(changes_text) else {
        return kitchens;
    };
    for option in &changes.options {
        let mut request = base.clone();
        for op in &option.ops {
            if matches!(op, ChangeOp::SetRoutes { .. }) {
                continue;
            }
            if op.apply_in(&mut request, dir).is_err() {
                break;
            }
            kitchens.push(request.clone());
        }
    }
    kitchens
}

/// The base every option starts from.
struct Screened<'a> {
    request: &'a JsonValue,
    text: &'a str,
    report: &'a JsonValue,
    /// The `--rush` routes, parsed.
    routes: Option<&'a JsonValue>,
}

/// `report` with `rush`'s replay of `request` along `routes` as its `rush` section, and its
/// registry arrays recomputed.
fn with_rush(
    mut report: JsonValue,
    request: &str,
    rush: RushInput<'_>,
    routes: &str,
) -> Result<JsonValue, String> {
    let section = rush_in(request, rush.tickets, routes, rush.card_dir)?;
    if let JsonValue::Object(m) = &mut report {
        m.insert("rush".to_owned(), section);
    }
    Ok(with_registry(report))
}

/// `(canonical request, report, routes, electrified rows)` of one option, or its refusal:
/// kitchen-run screens the request after every op (so a refusal names its op), kitchen-rush
/// replays the result once.
fn screen_option(
    base: &Screened<'_>,
    option: &ChangeOption,
    dir: &Path,
    rush: Option<RushInput<'_>>,
    session: &mut Session<'_>,
) -> Result<(String, JsonValue, Option<String>, Vec<JsonValue>), String> {
    let mut request = base.request.clone();
    let mut routes = base.routes.cloned();
    let mut routes_changed = false;
    let (mut text, mut report) = (base.text.to_owned(), base.report.clone());
    let mut request_changed = false;
    let mut electrified = Vec::new();
    for (k, op) in option.ops.iter().enumerate() {
        let at = |e: String| format!("option {:?} op {k} ({}): {e}", option.name, op.name());
        if let ChangeOp::SetRoutes { .. } = op {
            let r = routes.as_mut().ok_or_else(|| {
                at("set_routes needs --rush <tickets.csv> <menu_routes.json>".to_owned())
            })?;
            op.apply_routes(r).map_err(at)?;
            routes_changed = true;
            continue;
        }
        electrified.extend(op.apply_in(&mut request, dir).map_err(at)?);
        text = canonical(&request).map_err(at)?;
        report = screen_in_session(&text, dir, session)
            .map_err(|e| at(format!("kitchen-run refused the result: {e}")))?;
        request_changed = true;
    }
    let Some(r) = rush else {
        return Ok((text, report, None, electrified));
    };
    let routes_text = match (&routes, routes_changed) {
        (Some(v), true) => canonical(v)?,
        _ => r.routes.to_owned(),
    };
    if request_changed || routes_changed {
        report = with_rush(report, &text, r, &routes_text).map_err(|e| {
            format!(
                "option {:?}: kitchen-rush refused the result: {e}",
                option.name
            )
        })?;
    }
    Ok((text, report, Some(routes_text), electrified))
}

#[inline(never)]
fn jn(v: Option<f64>) -> JsonValue {
    v.filter(|x| x.is_finite())
        .map_or(JsonValue::Null, JsonValue::Number)
}

fn js(s: &str) -> JsonValue {
    crate::kitchen_run::text(s)
}

fn jo(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    crate::kitchen_run::object(pairs)
}

fn flags_json(flags: &[Flag]) -> JsonValue {
    JsonValue::Array(
        flags
            .iter()
            .map(|f| jo(vec![("code", js(f.code)), ("subject", js(&f.subject))]))
            .collect(),
    )
}

fn strings_json(items: &[String]) -> JsonValue {
    JsonValue::Array(items.iter().map(|s| js(s)).collect())
}

fn change_json(c: &MetricChange) -> JsonValue {
    jo(vec![
        ("path", js(&c.path)),
        ("unit", js(c.unit)),
        ("better", js(c.better.as_str())),
        ("basis", js(&c.basis)),
        ("color", js(c.color)),
        ("before", jn(c.before)),
        ("after", jn(c.after)),
        ("delta", jn(c.delta())),
        ("rel_delta", jn(c.rel_delta())),
        ("direction", js(c.direction())),
    ])
}

fn whatif_json(
    assembly_id: &str,
    base_request: &str,
    base_flags: &[Flag],
    base_not_computed: &[String],
    objective: Option<&Objective>,
    options: &[OptionRun],
    order: &[usize],
) -> JsonValue {
    let option_rows = options
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let stem = option_stem(i);
            let mut row = vec![
                ("name", js(&o.name)),
                ("rank", JsonValue::Number(o.rank as f64)),
                ("op_count", JsonValue::Number(o.op_count as f64)),
                ("request_file", js(&format!("{stem}.request.json"))),
                ("request_blake3", js(&blake3(&o.request))),
                ("report_file", js(&format!("{stem}.kitchen_run.json"))),
                (
                    "objective",
                    o.objective.map_or(JsonValue::Null, |(before, after)| {
                        jo(vec![
                            ("before", jn(before)),
                            ("after", jn(after)),
                            ("delta", jn(after.zip(before).map(|(a, b)| a - b))),
                        ])
                    }),
                ),
                ("clears_all", JsonValue::Bool(o.clears_all)),
                ("flags", flags_json(&o.flags)),
                ("flags_gained", flags_json(&o.diff.flags_gained)),
                ("flags_cleared", flags_json(&o.diff.flags_cleared)),
                ("became_computable", strings_json(&o.diff.became_computable)),
                (
                    "stopped_being_computable",
                    strings_json(&o.diff.stopped_being_computable),
                ),
                (
                    "metric_changes",
                    JsonValue::Array(o.diff.metrics.iter().map(change_json).collect()),
                ),
            ];
            if let Some(routes) = &o.routes {
                row.push(("routes_blake3", js(&blake3(routes))));
            }
            if !o.electrified.is_empty() {
                row.push(("electrified", JsonValue::Array(o.electrified.clone())));
            }
            jo(row)
        })
        .collect();
    jo(vec![
        ("schema", js(KITCHEN_WHATIF_SCHEMA)),
        ("authority", js(KITCHEN_RUN_AUTHORITY)),
        ("evidence_color", js("Estimated")),
        ("is_commitment", JsonValue::Bool(false)),
        ("assembly_id", js(assembly_id)),
        (
            "base",
            jo(vec![
                ("request_file", js("base.request.json")),
                ("request_blake3", js(&blake3(base_request))),
                ("report_file", js("base.kitchen_run.json")),
                ("flags", flags_json(base_flags)),
                ("not_computed", strings_json(base_not_computed)),
            ]),
        ),
        (
            "objective",
            objective.map_or(JsonValue::Null, |o| {
                let mut row = vec![
                    ("metric", js(&o.metric)),
                    ("better", js(o.better.as_str())),
                    ("unit", js(o.unit)),
                ];
                if !o.terms.is_empty() {
                    let terms = o
                        .terms
                        .iter()
                        .map(|(path, w)| {
                            jo(vec![
                                ("metric", js(path)),
                                ("weight", JsonValue::Number(*w)),
                            ])
                        })
                        .collect();
                    row.push(("terms", JsonValue::Array(terms)));
                }
                jo(row)
            }),
        ),
        (
            "ranking",
            JsonValue::Array(order.iter().map(|&i| js(&options[i].name)).collect()),
        ),
        ("options", JsonValue::Array(option_rows)),
    ])
}

// ---------------------------------------------------------------------------
// report.html (`frankensim-hzfis.3.3`)
// ---------------------------------------------------------------------------

struct Page<'a> {
    assembly_id: &'a str,
    base_digest: &'a str,
    base_flags: &'a [Flag],
    base_not_computed: &'a [String],
    objective: Option<&'a Objective>,
    options: &'a [OptionRun],
    not_run: &'a [String],
    order: &'a [usize],
    /// The base report's `bill`, when its request has a schedule.
    bill: Option<&'a JsonValue>,
}

pub(crate) const CSS: &str = ":root{--bg:#fbfaf7;--ink:#1d1f23;--muted:#62666d;--line:#e2dfd7;--soft:#efede7;\
--in:#1d7043;--in-bg:#dcf1e4;--near:#7d5300;--near-bg:#f9ecc9;--out:#a12d2a;--out-bg:#f9dfdd}\
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--ink:#ece8e1;--muted:#9a958c;--line:#2b313a;\
--soft:#20262f;--in:#5ccf8a;--in-bg:#173324;--near:#e7b84c;--near-bg:#3a2f14;--out:#f07a77;--out-bg:#3d1c1b}}\
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}\
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,\"Segoe UI\",Roboto,sans-serif}\
main{max-width:980px;margin:0 auto;padding:20px 16px 48px}\
h1{font-size:1.4rem;margin:0 0 4px;overflow-wrap:anywhere}h2{font-size:1.12rem;margin:30px 0 8px;overflow-wrap:anywhere}\
h3{font-size:.95rem;margin:20px 0 6px}p{margin:6px 0}.authority,.meta{color:var(--muted);font-size:.82rem}\
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;border:1px solid var(--line);border-radius:8px}\
table{border-collapse:collapse;width:100%;font-size:.86rem}\
th,td{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);vertical-align:top}\
tr:last-child td{border-bottom:0}th{font-weight:600;background:var(--soft);white-space:nowrap}\
td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}\
.badge{display:inline-block;padding:1px 8px;border-radius:999px;font-size:.72rem;font-weight:600;\
background:var(--soft);color:var(--muted);white-space:nowrap;vertical-align:1px}\
.badge.inside{background:var(--in-bg);color:var(--in)}.badge.mixed{background:var(--near-bg);color:var(--near)}\
.badge.off{background:var(--out-bg);color:var(--out)}.better{color:var(--in)}.worse{color:var(--out)}\
code{font-size:.8em;overflow-wrap:anywhere}ul{padding-left:20px;margin:6px 0}li{margin:2px 0;overflow-wrap:anywhere}\
@media (max-width:480px){main{padding:14px 12px 40px}table{font-size:.8rem}th,td{padding:6px 7px}}";

/// HTML-escape text from the request (ids, names) and the report.
#[must_use]
pub fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

fn fmt_num(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".to_owned()
    } else if a >= 1_000.0 {
        format!("{v:.0}")
    } else if a >= 100.0 {
        format!("{v:.1}")
    } else if a >= 1.0 {
        format!("{v:.2}")
    } else if a >= 1.0e-3 {
        format!("{v:.3}")
    } else {
        format!("{v:.2e}")
    }
}

fn fmt_opt(v: Option<f64>) -> String {
    v.map_or_else(|| "not computed".to_owned(), fmt_num)
}

fn fmt_delta(c: &MetricChange) -> String {
    match c.delta() {
        None => c.direction().to_owned(),
        Some(d) => {
            let sign = if d > 0.0 { "+" } else { "" };
            match c.rel_delta() {
                Some(r) => format!("{sign}{} ({:+.1}%)", fmt_num(d), r * 100.0),
                None => format!("{sign}{}", fmt_num(d)),
            }
        }
    }
}

/// The badge a basis label earns in kitchen-explorer's vocabulary.
fn grade_badge(basis: &str) -> &'static str {
    let Some(grades) = basis.strip_prefix("graded (") else {
        return "ungraded";
    };
    if grades.contains("outside") || grades.contains("failed") {
        "off"
    } else if grades.contains("loose-only") || grades.contains("mixed") {
        "mixed"
    } else {
        "inside"
    }
}

/// The worst badge among an analysis's metrics; `ungraded` when none is graded.
fn analysis_badge<'a>(bases: impl Iterator<Item = &'a str>) -> &'static str {
    let mut best = "ungraded";
    for b in bases.map(grade_badge) {
        best = match (best, b) {
            (_, "off") | ("off", _) => "off",
            (_, "mixed") | ("mixed", _) => "mixed",
            (_, "inside") | ("inside", _) => "inside",
            _ => best,
        };
    }
    best
}

fn analysis_of(path: &str) -> &str {
    path.find(['[', '.']).map_or(path, |i| &path[..i])
}

fn analysis_title(analysis: &str) -> &str {
    match analysis {
        "layout" => "Layout",
        "circuits" => "Electrical circuits",
        "service" => "Electrical service",
        "gas_headers" => "Gas headers",
        "hoods" => "Hoods",
        "walk_ins" => "Walk-in doors",
        "demand" => "Electric demand",
        "bill" => "Operating month",
        "rush" => "Ticket times",
        other => other,
    }
}

/// `subject · field` for a registry path, e.g. `ckt-hot-1ph-50a · utilization`.
fn metric_label(path: &str) -> String {
    let rest = &path[analysis_of(path).len()..];
    let (subject, field) = match rest
        .strip_prefix('[')
        .and_then(|r| r.find("].").map(|i| (&r[..i], &r[i + 2..])))
    {
        Some((subject, field)) => (subject, field),
        None => ("", rest.trim_start_matches('.')),
    };
    let field = field.replace('_', " ").replace('.', " · ");
    if subject.is_empty() {
        field
    } else {
        format!("{subject} · {field}")
    }
}

fn flag_text(f: &Flag) -> String {
    format!("{} {}", f.code, f.subject)
}

fn push_list(h: &mut String, items: &[String], empty: &str) {
    if items.is_empty() {
        let _ = writeln!(h, "<p class=\"meta\">{}</p>", html_escape(empty));
        return;
    }
    h.push_str("<ul>");
    for item in items {
        let _ = write!(h, "<li>{}</li>", html_escape(item));
    }
    h.push_str("</ul>\n");
}

/// The option's `electrify` swaps: appliance, counterpart, input and its basis, circuit added.
fn push_electrified(h: &mut String, rows: &[JsonValue]) {
    if rows.is_empty() {
        return;
    }
    let field = |r: &JsonValue, path: &[&str]| -> Option<JsonValue> {
        path.iter()
            .try_fold(r, |cur, k| match cur {
                JsonValue::Object(m) => m.get(*k),
                _ => None,
            })
            .cloned()
    };
    let txt = |r: &JsonValue, path: &[&str]| match field(r, path) {
        Some(JsonValue::String(s)) => html_escape(&s),
        _ => String::new(),
    };
    let watts = |r: &JsonValue, path: &[&str]| match field(r, path) {
        Some(JsonValue::Number(w)) => format!("{} kW", fmt_num(w / 1_000.0)),
        _ => String::new(),
    };
    let amps = |r: &JsonValue| match field(r, &["circuit", "breaker_amps"]) {
        Some(JsonValue::Number(a)) => fmt_num(a),
        _ => String::new(),
    };
    h.push_str("<h3>Electrified</h3>\n<div class=\"scroll\"><table>\n");
    h.push_str("<thead><tr><th>Appliance</th><th>Gas input</th><th>Counterpart</th><th>Input</th><th>Basis</th><th>Circuit added</th></tr></thead>\n<tbody>\n");
    for r in rows {
        let _ = writeln!(
            h,
            "<tr><td>{}</td><td>{}</td><td>{} {}</td><td>{}</td><td>{}</td><td>{} &middot; {} A</td></tr>",
            txt(r, &["fixture_id"]),
            watts(r, &["gas_input_w"]),
            txt(r, &["heating_source"]),
            txt(r, &["archetype_id"]),
            watts(r, &["input_w"]),
            txt(r, &["input_basis"]),
            txt(r, &["circuit", "circuit_id"]),
            amps(r),
        );
    }
    h.push_str("</tbody>\n</table></div>\n");
}

/// The three numbers with a better direction that changed most for their size, each with its
/// relative change.
fn strongest(o: &OptionRun) -> Vec<(&MetricChange, f64)> {
    let mut scored: Vec<(&MetricChange, f64)> = o
        .diff
        .metrics
        .iter()
        .filter(|c| c.better != Better::None)
        .filter_map(|c| c.rel_delta().map(|r| (c, r)))
        .collect();
    sort_slice_by(&mut scored, |a, b| {
        b.1.abs()
            .total_cmp(&a.1.abs())
            .then_with(|| a.0.path.cmp(&b.0.path))
    });
    scored.truncate(3);
    scored
}

fn headline(o: &OptionRun) -> String {
    let scored = strongest(o);
    if scored.is_empty() {
        return "none".to_owned();
    }
    scored
        .iter()
        .map(|(c, r)| {
            format!(
                "<span class=\"{}\">{} {:+.1}%</span>",
                c.direction(),
                html_escape(&metric_label(&c.path)),
                r * 100.0
            )
        })
        .collect::<Vec<_>>()
        .join("<br>")
}

/// The base's start-up card (`bill.startup_card`, `frankensim-hzfis.4.3`): when to switch each
/// appliance on, and what that does to the 15-minute peak.
fn push_startup_card(h: &mut String, bill: &JsonValue) {
    fn member<'a>(v: &'a JsonValue, k: &str) -> Option<&'a JsonValue> {
        match v {
            JsonValue::Object(m) => m.get(k),
            _ => None,
        }
    }
    let text = |v: &JsonValue, k: &str| match member(v, k) {
        Some(JsonValue::String(s)) => html_escape(s),
        _ => "&ndash;".to_owned(),
    };
    let number = |v: &JsonValue, k: &str| match member(v, k) {
        Some(JsonValue::Number(x)) => Some(*x),
        _ => None,
    };
    let fixed = |x: Option<f64>, places: usize| {
        x.map_or_else(|| "&ndash;".to_owned(), |v| format!("{v:.places$}"))
    };
    let Some(card) = member(bill, "startup_card") else {
        return;
    };
    let _ = writeln!(
        h,
        "<h3>Start-up card</h3>\n<p class=\"meta\">{}, staff in at {}: switch each appliance on at \
         its time and every one is ready by its ready-by time, at the lowest 15-minute peak.</p>",
        text(card, "day_type"),
        text(card, "staff_arrive")
    );
    h.push_str("<div class=\"scroll\"><table>\n<thead><tr><th>Appliance</th><th>Switch on</th><th>Ready</th><th>Ready by</th><th>Preheat</th></tr></thead>\n<tbody>\n");
    if let Some(JsonValue::Array(rows)) = member(card, "rows") {
        for r in rows {
            let _ = writeln!(
                h,
                "<tr><td>{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n\">{} min</td></tr>",
                text(r, "fixture_id"),
                text(r, "switch_on"),
                text(r, "ready"),
                text(r, "ready_by"),
                fixed(number(r, "preheat_s").map(|s| s / 60.0), 0)
            );
        }
    }
    h.push_str("</tbody>\n</table></div>\n");
    let peak = |side: &str| {
        fixed(
            member(card, side).and_then(|s| number(s, "peak_15min_kw")),
            1,
        )
    };
    let _ = writeln!(
        h,
        "<p>15-minute peak that day: {} kW with everything on at {}, {} kW with the card. Month peak \
         {} kW &rarr; {} kW.</p>",
        peak("all_on_at_arrival"),
        text(card, "staff_arrive"),
        peak("card"),
        fixed(number(card, "month_peak_kw_all_on"), 1),
        fixed(number(card, "month_peak_kw_card"), 1)
    );
    if let Some(saved) = number(card, "saved_per_month") {
        let _ = writeln!(
            h,
            "<p>Saves {saved:.0} {} a month in demand and energy charges.</p>",
            text(bill, "currency")
        );
    }
}

fn render_html(p: &Page<'_>) -> String {
    let mut h = String::with_capacity(32 * 1024);
    let title = html_escape(p.assembly_id);
    h.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    h.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    let _ = writeln!(h, "<title>What-if: {title}</title>");
    let _ = writeln!(h, "<style>{CSS}</style>\n</head>\n<body>\n<main>");
    let _ = writeln!(h, "<header>\n<h1>What-if: {title}</h1>");
    let _ = writeln!(
        h,
        "<p class=\"authority\">{} &middot; Estimated &middot; not a commitment</p>",
        html_escape(KITCHEN_RUN_AUTHORITY)
    );
    let _ = writeln!(
        h,
        "<p class=\"meta\">Base request <code>{}</code>; {} option{} screened with kitchen-run.</p>",
        html_escape(p.base_digest),
        p.options.len(),
        if p.options.len() == 1 { "" } else { "s" }
    );
    if !p.not_run.is_empty() {
        let _ = writeln!(
            h,
            "<p class=\"authority\">Not finished: the time limit was reached. Not compared: {}.</p>",
            html_escape(&p.not_run.join(", "))
        );
    }
    match p.objective {
        Some(o) if !o.terms.is_empty() => {
            let mut sum = String::new();
            for (i, (path, w)) in o.terms.iter().enumerate() {
                let sign = match (i, *w < 0.0) {
                    (0, false) => "",
                    (0, true) => "&minus;",
                    (_, false) => " + ",
                    (_, true) => " &minus; ",
                };
                let _ = write!(
                    sum,
                    "{sign}{} &times; <code>{}</code>",
                    w.abs(),
                    html_escape(path)
                );
            }
            let _ = writeln!(
                h,
                "<p class=\"meta\">Ranked by a weighted dollar sum, {sum}; lower is better; ties by name.</p>"
            );
        }
        Some(o) => {
            let _ = writeln!(
                h,
                "<p class=\"meta\">Ranked by <code>{}</code> ({}), {} is better; ties by name.</p>",
                html_escape(&o.metric),
                html_escape(o.unit),
                o.better.as_str()
            );
        }
        None => {
            h.push_str("<p class=\"meta\">No objective given: options are listed by name.</p>\n")
        }
    }
    h.push_str("</header>\n<section>\n<h2>Base</h2>\n<h3>Flags</h3>\n");
    let base_flags: Vec<String> = p.base_flags.iter().map(flag_text).collect();
    push_list(&mut h, &base_flags, "No flags.");
    h.push_str("<h3>Not computed</h3>\n");
    push_list(&mut h, p.base_not_computed, "Every analysis was computed.");
    if let Some(bill) = p.bill {
        push_startup_card(&mut h, bill);
    }
    h.push_str("</section>\n<section>\n<h2>Options</h2>\n<div class=\"scroll\"><table>\n");
    h.push_str("<thead><tr><th>Rank</th><th>Option</th><th>Objective</th><th>Flags gained</th><th>Flags cleared</th><th>Largest scored changes</th></tr></thead>\n<tbody>\n");
    for &i in p.order {
        let o = &p.options[i];
        let objective = match o.objective {
            Some((before, after)) => format!("{} &rarr; {}", fmt_opt(before), fmt_opt(after)),
            None => "&ndash;".to_owned(),
        };
        let list = |flags: &[Flag]| {
            if flags.is_empty() {
                "none".to_owned()
            } else {
                flags
                    .iter()
                    .map(|f| html_escape(&flag_text(f)))
                    .collect::<Vec<_>>()
                    .join("<br>")
            }
        };
        let _ = writeln!(
            h,
            "<tr><td class=\"n\">{}</td><td><a href=\"#{}\">{}</a>{}</td><td class=\"n\">{objective}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            o.rank,
            option_stem(i),
            html_escape(&o.name),
            if o.clears_all {
                " <span class=\"badge inside\">clears all flags</span>"
            } else {
                ""
            },
            list(&o.diff.flags_gained),
            list(&o.diff.flags_cleared),
            headline(o)
        );
    }
    h.push_str("</tbody>\n</table></div>\n</section>\n");
    for &i in p.order {
        let o = &p.options[i];
        let _ = writeln!(
            h,
            "<section id=\"{}\">\n<h2>{}. {}</h2>",
            option_stem(i),
            o.rank,
            html_escape(&o.name)
        );
        let _ = writeln!(
            h,
            "<p class=\"meta\">Request <code>{}</code> &middot; {} op{}</p>",
            blake3(&o.request),
            o.op_count,
            if o.op_count == 1 { "" } else { "s" }
        );
        push_electrified(&mut h, &o.electrified);
        h.push_str("<h3>Flags gained</h3>\n");
        let gained: Vec<String> = o.diff.flags_gained.iter().map(flag_text).collect();
        push_list(&mut h, &gained, "None.");
        h.push_str("<h3>Flags cleared</h3>\n");
        let cleared: Vec<String> = o.diff.flags_cleared.iter().map(flag_text).collect();
        push_list(&mut h, &cleared, "None.");
        if !o.diff.became_computable.is_empty() {
            h.push_str("<h3>Now computed</h3>\n");
            push_list(&mut h, &o.diff.became_computable, "");
        }
        if !o.diff.stopped_being_computable.is_empty() {
            h.push_str("<h3>No longer computed</h3>\n");
            push_list(&mut h, &o.diff.stopped_being_computable, "");
        }
        if o.diff.metrics.is_empty() {
            h.push_str("<p>No computed number changed.</p>\n");
        }
        let mut analyses: Vec<&str> = Vec::new();
        for c in &o.diff.metrics {
            let a = analysis_of(&c.path);
            if !analyses.contains(&a) {
                analyses.push(a);
            }
        }
        for a in analyses {
            let rows: Vec<&MetricChange> = o
                .diff
                .metrics
                .iter()
                .filter(|c| analysis_of(&c.path) == a)
                .collect();
            let badge = analysis_badge(rows.iter().map(|c| c.basis.as_str()));
            let _ = writeln!(
                h,
                "<h3>{} <span class=\"badge {badge}\">{badge}</span></h3>",
                html_escape(analysis_title(a))
            );
            h.push_str("<div class=\"scroll\"><table>\n<thead><tr><th>Metric</th><th>Before</th><th>After</th><th>Change</th><th>Unit</th></tr></thead>\n<tbody>\n");
            for c in rows {
                let dir = c.direction();
                let _ = writeln!(
                    h,
                    "<tr><td>{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"n {dir}\">{}</td><td>{}</td></tr>",
                    html_escape(&metric_label(&c.path)),
                    fmt_opt(c.before),
                    fmt_opt(c.after),
                    html_escape(&fmt_delta(c)),
                    html_escape(c.unit)
                );
            }
            h.push_str("</tbody>\n</table></div>\n");
        }
        h.push_str("</section>\n");
    }
    h.push_str("</main>\n</body>\n</html>\n");
    h
}

// ---------------------------------------------------------------------------
// The text output
// ---------------------------------------------------------------------------

/// What a change does to the objective.
fn worth(better: Better, before: Option<f64>, after: Option<f64>) -> String {
    let Some(after) = after else {
        return "not computed with this change".to_owned();
    };
    let Some(before) = before else {
        return format!("{}; not computed for the kitchen as it is", fmt_num(after));
    };
    let more = after - before;
    if more.abs() <= 1.0e-9 * before.abs() {
        return format!("{}, no difference", fmt_num(after));
    }
    let improves = (more > 0.0) == (better == Better::Higher);
    format!(
        "{}, {} {}, {}",
        fmt_num(after),
        fmt_num(more.abs()),
        if more > 0.0 { "more" } else { "less" },
        if improves { "better" } else { "worse" }
    )
}

/// A few flags in one line; the files have all of them.
fn some_flags(flags: &[Flag]) -> String {
    const MOST: usize = 4;
    let mut said: Vec<String> = flags
        .iter()
        .take(MOST)
        .map(|flag| escape_text(&flag_text(flag)))
        .collect();
    if flags.len() > MOST {
        said.push(format!("{} more", flags.len() - MOST));
    }
    said.join(", ")
}

/// What the comparison says to the person who started it: each change in its order, what it is
/// worth, and the problems it brings or ends.
fn words(result: &WhatIf) -> String {
    let mut out = String::from("result\n");
    if let Some(objective) = &result.objective {
        let now = result
            .options
            .iter()
            .find_map(|option| option.objective.and_then(|(before, _)| before));
        let sum = objective
            .terms
            .iter()
            .map(|(path, weight)| format!("{} x {path}", fmt_num(*weight)))
            .collect::<Vec<_>>()
            .join(" + ");
        let _ = writeln!(
            out,
            "  ordered by {}{} ({}), {} is better; the kitchen as it is: {}",
            escape_text(&objective.metric),
            if sum.is_empty() {
                sum
            } else {
                format!(" = {}", escape_text(&sum))
            },
            objective.unit,
            objective.better.as_str(),
            fmt_opt(now)
        );
    } else {
        out.push_str("  in order of name, because the changes file names no objective\n");
    }
    for index in result.ranking() {
        let option = &result.options[index];
        let value = match (&result.objective, option.objective) {
            (Some(objective), Some((before, after))) => worth(objective.better, before, after),
            _ => {
                let changed = strongest(option)
                    .iter()
                    .map(|(change, part)| {
                        format!(
                            "{} {:+.1} % ({})",
                            escape_text(&change.path),
                            part * 100.0,
                            change.direction()
                        )
                    })
                    .collect::<Vec<_>>();
                if changed.is_empty() {
                    "no number that could be better or worse changes".to_owned()
                } else {
                    changed.join(", ")
                }
            }
        };
        let _ = writeln!(
            out,
            "  {}. {}: {value}",
            option.rank,
            escape_text(&option.name)
        );
        if !option.diff.flags_gained.is_empty() {
            let _ = writeln!(out, "     adds {}", some_flags(&option.diff.flags_gained));
        }
        if !option.diff.flags_cleared.is_empty() {
            let _ = writeln!(
                out,
                "     clears {}",
                some_flags(&option.diff.flags_cleared)
            );
        }
    }
    let _ = writeln!(
        out,
        "  estimates, not a recommendation; {KITCHEN_WHATIF_HTML} has every difference"
    );
    out
}

// ---------------------------------------------------------------------------
// The verb
// ---------------------------------------------------------------------------

/// Run the CLI `frankensim kitchen-whatif ...` subcommand.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    run_beside(args, json, None, Live::on_stderr)
}

/// The native CLI can supply the same food library to the base and each option.
pub(crate) fn run_beside(
    args: &[OsString],
    json: bool,
    lookup_food: Option<FoodLookup>,
    live: impl FnOnce(Option<f64>) -> Live,
) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: format!(
                "Usage:\n  {KITCHEN_WHATIF_USAGE}\n\nApplies each option in a {KITCHEN_CHANGES_SCHEMA} change set to a kitchen-run request, screens the base and every option, and writes {KITCHEN_WHATIF_FILE} and {KITCHEN_WHATIF_HTML} with every computed difference.\nWith --time-limit it stops in time, compares the options it finished, names the rest in not_run and exits 6.\n"
            ),
            stderr: String::new(),
        };
    }
    let (limit, args) = match time_limit(args) {
        Ok(found) => found,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-whatif",
                "cli-kitchen-whatif-usage",
                e,
                KITCHEN_WHATIF_USAGE,
            );
            return refusal(mode, exit::USAGE, &diag, None);
        }
    };
    let args = args.as_slice();
    let (rush_paths, rest) = match args {
        [flag, tickets, routes, rest @ ..] if flag == "--rush" => (Some((tickets, routes)), rest),
        _ => (None, args),
    };
    let [request_path, changes_path, out_dir] = rest else {
        let diag = Diagnostic::new(
            "kitchen-whatif",
            "cli-kitchen-whatif-usage",
            "arguments do not match `kitchen-whatif [--rush <tickets.csv> <menu_routes.json>] \
             <request.json> <changes.json> <out_dir>`",
            KITCHEN_WHATIF_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };
    let read = |p: &OsString| read_bounded_utf8(Path::new(p));
    let dir_of = |p: &OsString| {
        Path::new(p)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    };
    let inputs = || -> Result<_, String> {
        let rush = match rush_paths {
            None => None,
            Some((t, r)) => Some((read(t)?, read(r)?, dir_of(r))),
        };
        Ok((read(request_path)?, read(changes_path)?, rush))
    };
    let (request, changes, rush_text) = match inputs() {
        Ok(x) => x,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-whatif",
                "cli-kitchen-whatif-input",
                e,
                "pass readable UTF-8 files",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let rush = rush_text
        .as_ref()
        .map(|(tickets, routes, card_dir)| RushInput {
            tickets,
            routes,
            card_dir,
        });
    let mut live = live(limit);
    let mut session = Session::watched(&mut live);
    session.lookup_food = lookup_food;
    let result = whatif_rush(
        &request,
        &changes,
        &dir_of(request_path),
        rush,
        &mut session,
    );
    let stopped = session.take_stop();
    drop(session);
    live.finish();
    let result = match result {
        Ok(r) => r,
        Err(_) if stopped => {
            let diag = Diagnostic::new(
                "kitchen-whatif",
                "kitchen-whatif-time-limit",
                live.too_short("the unchanged kitchen"),
                "give a longer `--time-limit`, or none",
            );
            return refusal(
                mode,
                exit::BUDGET,
                &diag,
                Some(("kitchen-whatif", "budget_exceeded", "changes", None, 1)),
            );
        }
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-whatif",
                "kitchen-whatif-refused",
                e,
                "fix the named option and op; kitchen-run's own refusals are passed through unchanged",
            );
            return refusal(
                mode,
                exit::REFUSED,
                &diag,
                Some(("kitchen-whatif", "refused", "changes", None, 1)),
            );
        }
    };
    let encode = |v: &JsonValue| write_canonical_json(v).map_err(|e| e.to_string());
    let mut files: Vec<(String, String)> = Vec::new();
    let mut encoded = || -> Result<String, String> {
        let payload = encode(&result.json)?;
        files.push((KITCHEN_WHATIF_FILE.to_owned(), payload.clone()));
        files.push((KITCHEN_WHATIF_HTML.to_owned(), result.html.clone()));
        files.push(("base.request.json".to_owned(), result.base_request.clone()));
        files.push((
            "base.kitchen_run.json".to_owned(),
            encode(&result.base_report)?,
        ));
        for (i, o) in result.options.iter().enumerate() {
            let stem = option_stem(i);
            files.push((format!("{stem}.request.json"), o.request.clone()));
            files.push((format!("{stem}.kitchen_run.json"), encode(&o.report)?));
            if let (Some(routes), Some(r)) = (&o.routes, rush) {
                if routes != r.routes {
                    files.push((format!("{stem}.menu_routes.json"), routes.clone()));
                }
            }
        }
        Ok(payload)
    };
    let payload = match encoded() {
        Ok(p) => p,
        Err(e) => {
            let diag =
                Diagnostic::new("kitchen-whatif", "kitchen-whatif-encode", e, "report a bug");
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let out_dir = Path::new(out_dir);
    for (name, body) in &files {
        let path = out_dir.join(name);
        let part = out_dir.join(format!("{name}.part"));
        let written = fs::create_dir_all(out_dir)
            .and_then(|()| fs::write(&part, body.as_bytes()))
            .and_then(|()| fs::rename(&part, &path));
        if let Err(e) = written {
            let diag = Diagnostic::new(
                "kitchen-whatif",
                "cli-kitchen-whatif-io",
                format!("cannot write `{}`: {e}", path.display()),
                "check output directory permissions",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    }
    let complete = result.not_run.is_empty();
    let status = if complete { "ok" } else { "partial" };
    let json_path = out_dir.join(KITCHEN_WHATIF_FILE);
    let html_path = out_dir.join(KITCHEN_WHATIF_HTML);
    let digest = blake3(&payload);
    let ranking: Vec<&str> = result
        .ranking()
        .into_iter()
        .map(|i| result.options[i].name.as_str())
        .collect();
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(payload.len() + 512);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-whatif\",\"status\":\"");
            s.push_str(status);
            s.push_str("\",\"authority\":");
            push_json_string(&mut s, KITCHEN_RUN_AUTHORITY);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &json_path.to_string_lossy());
            s.push_str(",\"html_path\":");
            push_json_string(&mut s, &html_path.to_string_lossy());
            s.push_str(",\"whatif_blake3\":");
            push_json_string(&mut s, &digest);
            s.push_str(",\"whatif\":");
            s.push_str(&payload);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => {
            let mut s = format!(
                "status={status}\ncommand=kitchen-whatif\nauthority={KITCHEN_RUN_AUTHORITY}\nartifact={}\nhtml={}\nwhatif_blake3={digest}\n",
                escape_text(&json_path.to_string_lossy()),
                escape_text(&html_path.to_string_lossy())
            );
            for (rank, name) in ranking.iter().enumerate() {
                let _ = writeln!(s, "rank_{}={}", rank + 1, escape_text(name));
            }
            for name in &result.not_run {
                let _ = writeln!(s, "not_run={}", escape_text(name));
            }
            s.push_str(&words(&result));
            s
        }
    };
    CommandOutput {
        exit_code: if complete {
            exit::SUCCESS
        } else {
            exit::BUDGET
        },
        stdout,
        stderr: if complete {
            String::new()
        } else {
            format!(
                "Stopped at the time limit: {} of {} options compared.\n",
                result.options.len(),
                result.options.len() + result.not_run.len()
            )
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kitchen_run::{KITCHEN_RUN_REQUEST_SCHEMA, screen_request};

    const MALL: &str =
        include_str!("../../../assets/kitchens/exemplars/mall_qsr_400/mall_qsr_400.fsim.json");
    const MALL_SCENE: &str = include_str!(
        "../../../assets/kitchens/exemplars/mall_qsr_400/mall_qsr_400.scene3d.v1.json"
    );
    /// BLAKE3 of the golden fixture's `report.html` (layout and circuit arithmetic only, so
    /// the bytes do not depend on a platform's transcendental functions).
    const GOLDEN_HTML_BLAKE3: &str =
        "79fc5fa3fe5165cacf374d9612ad0cb82522e572840615e24299499bc5a52444";

    fn mall() -> JsonValue {
        let mut assembly = parse_canonical_json(MALL).expect("mall assembly");
        facings_from_scene3d(
            &mut assembly,
            &parse_canonical_json(MALL_SCENE).expect("scene"),
        )
        .expect("facings");
        jo(vec![
            ("schema", js(KITCHEN_RUN_REQUEST_SCHEMA)),
            ("assembly", assembly),
        ])
    }

    /// Counts the appliance days a command runs.
    #[derive(Default)]
    struct Count {
        expected: usize,
        ran: Vec<String>,
    }

    impl crate::kitchen_ops::Watch for Count {
        fn expect(
            &mut self,
            days: &[(
                crate::kitchen_appliance::DayAppliance,
                crate::kitchen_appliance::OperatingDay,
            )],
        ) {
            self.expected += days.len();
        }
        fn before(
            &mut self,
            _: &crate::kitchen_appliance::DayAppliance,
            _: &crate::kitchen_appliance::OperatingDay,
            what: &str,
        ) -> bool {
            self.ran.push(what.to_owned());
            true
        }
        fn after(&mut self) {}
    }

    const OPTIONS: &str = r#"{"schema":"frankensim.kitchen_changes.v1","options":[
        {"name":"Dearer power","ops":[{"op":"set_operation","patch":{"tariff":{"demand_per_kw_month":25.0}}}]},
        {"name":"Cooler fryer","ops":[{"op":"set_operation","patch":{"schedule":{"models":{"fryer-twin-1":{"setpoint_k":444.0}}}}}]},
        {"name":"Smaller range","ops":[{"op":"set_operation","patch":{"schedule":{"models":{"range-6b-1":{"input_w":2400.0}}}}}]}]}"#;

    fn commissary() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/kitchen_wasm_parity/commissary_induction_3200.request.json")
    }

    /// Fewer kilowatts are better and a wider overhang is better; a value that is missing on
    /// either side is not turned into a difference.
    #[test]
    fn what_a_change_is_worth_follows_the_better_direction() {
        for (better, before, after, says) in [
            (
                Better::Lower,
                Some(1009.6),
                Some(960.9),
                "960.9, 48.70 less, better",
            ),
            (
                Better::Lower,
                Some(1009.6),
                Some(1091.851),
                "1092, 82.25 more, worse",
            ),
            (
                Better::Higher,
                Some(2.0),
                Some(3.5),
                "3.50, 1.50 more, better",
            ),
            (
                Better::Higher,
                Some(2.0),
                Some(1.5),
                "1.50, 0.500 less, worse",
            ),
            (
                Better::Lower,
                Some(0.709),
                Some(0.709),
                "0.709, no difference",
            ),
            (Better::Lower, Some(0.0), Some(0.0), "0, no difference"),
            (
                Better::Lower,
                Some(1.0),
                None,
                "not computed with this change",
            ),
            (
                Better::Lower,
                None,
                Some(2.0),
                "2.00; not computed for the kitchen as it is",
            ),
        ] {
            assert_eq!(worth(better, before, after), says);
        }
    }

    /// A what-if runs the kitchen's two appliances on its two day types, and then only the
    /// appliance an option changes: 4 + 0 + 2 + 2 days, foreseen exactly, with every number the
    /// one a kitchen-run of that option alone gives.
    #[test]
    fn an_option_runs_only_the_appliance_it_changes() {
        let path = commissary();
        let dir = path.parent().expect("folder");
        let request = fs::read_to_string(&path).expect("request");
        let mut count = Count::default();
        let w = whatif_rush(
            &request,
            OPTIONS,
            dir,
            None,
            &mut Session::watched(&mut count),
        )
        .expect("what-if");
        println!("expected={} ran={:?}", count.expected, count.ran);
        assert_eq!(count.ran.len(), 8);
        assert_eq!(count.expected, 8);
        assert!(
            count.ran[4..6]
                .iter()
                .all(|r| r.starts_with("fryer-twin-1"))
        );
        assert!(count.ran[6..].iter().all(|r| r.starts_with("range-6b-1")));
        assert!(w.not_run.is_empty());
        for o in &w.options {
            let alone = crate::kitchen_run::screen_request_in(&o.request, dir).expect("alone");
            assert_eq!(canonical(&o.report), canonical(&alone), "{}", o.name);
        }
    }

    /// Stopped after the base, the command keeps the option that needed no new day, names the two
    /// that did, and marks every output as unfinished.
    #[test]
    fn a_limit_reached_among_the_options_leaves_a_comparison_marked_partial() {
        let out =
            std::env::temp_dir().join(format!("fs-kitchen-whatif-limit-{}", std::process::id()));
        fs::create_dir_all(&out).expect("folder");
        let changes = out.join("changes.json");
        fs::write(&changes, OPTIONS).expect("changes");
        // Every look at this clock is a second later, and a day takes three looks: the base's
        // four days end at 12 s.
        let at = |limit: &str, json: bool| {
            let args = [
                commissary().into_os_string(),
                OsString::from("--time-limit"),
                OsString::from(limit),
                changes.clone().into_os_string(),
                out.join("result").into_os_string(),
            ];
            run_beside(&args, json, None, |limit| {
                let now = std::cell::Cell::new(0.0);
                Live::new(
                    Box::new(std::io::sink()),
                    false,
                    Box::new(move || {
                        now.set(now.get() + 1.0);
                        now.get()
                    }),
                    limit,
                )
            })
        };
        let run = at("12.5", false);
        assert_eq!(run.exit_code, exit::BUDGET, "{}", run.stderr);
        assert_eq!(
            run.stderr,
            "Stopped at the time limit: 1 of 3 options compared.\n"
        );
        assert!(run.stdout.starts_with("status=partial\n"), "{}", run.stdout);
        assert!(
            run.stdout.contains(
                "\nrank_1=Dearer power\nnot_run=Cooler fryer\nnot_run=Smaller range\nresult\n"
            ),
            "{}",
            run.stdout
        );
        // The file names no objective, so the text gives the numbers that change most.
        assert!(
            run.stdout.contains(
                "\n  in order of name, because the changes file names no objective\n  1. Dearer power: bill."
            ) && run.stdout.contains(" % (worse)"),
            "{}",
            run.stdout
        );
        let read = |name: &str| fs::read_to_string(out.join("result").join(name)).expect("file");
        let JsonValue::Object(m) = parse_canonical_json(&read(KITCHEN_WHATIF_FILE)).expect("json")
        else {
            panic!("an object");
        };
        assert_eq!(m["schema"], js(KITCHEN_WHATIF_PARTIAL_SCHEMA));
        assert_eq!(
            m["not_run"],
            JsonValue::Array(vec![js("Cooler fryer"), js("Smaller range")])
        );
        assert!(read(KITCHEN_WHATIF_HTML).contains("Not finished: the time limit was reached."));

        // Stopped before the base is known there is nothing to compare with.
        let run = at("5", true);
        assert_eq!(run.exit_code, exit::BUDGET);
        assert!(
            run.stderr.contains("kitchen-whatif-time-limit")
                && run.stderr.contains(
                    "before the unchanged kitchen was computed: 2 appliance days were run; the whole \
                     command needs about 15 s here"
                ),
            "{}",
            run.stderr
        );

        let run = at("1000", false);
        assert_eq!(run.exit_code, exit::SUCCESS, "{}", run.stderr);
        assert!(run.stdout.starts_with("status=ok\n") && run.stderr.is_empty());
        assert!(!read(KITCHEN_WHATIF_FILE).contains("not_run"));
    }

    fn mall_text() -> String {
        canonical(&mall()).expect("encode")
    }

    fn op(text: &str) -> ChangeOp {
        ChangeOp::parse(&parse_canonical_json(text).expect("op json")).expect("op")
    }

    fn fixture<'a>(request: &'a JsonValue, id: &str) -> &'a Obj {
        let JsonValue::Object(r) = request else {
            panic!()
        };
        let Some(JsonValue::Object(a)) = r.get("assembly") else {
            panic!()
        };
        let Some(JsonValue::Array(f)) = a.get("fixtures") else {
            panic!()
        };
        match position(f, "fixture_id", id).map(|i| &f[i]) {
            Some(JsonValue::Object(m)) => m,
            _ => panic!("no fixture {id}"),
        }
    }

    fn fixture_count(request: &JsonValue) -> usize {
        let JsonValue::Object(r) = request else {
            panic!()
        };
        let Some(JsonValue::Object(a)) = r.get("assembly") else {
            panic!()
        };
        let Some(JsonValue::Array(f)) = a.get("fixtures") else {
            panic!()
        };
        f.len()
    }

    fn applied(ops: &[&str]) -> (JsonValue, JsonValue) {
        let mut request = mall();
        for o in ops {
            op(o).apply(&mut request).expect("apply");
        }
        let report = screen_request(&canonical(&request).expect("encode")).expect("screen");
        (request, report)
    }

    fn metric(report: &JsonValue, path: &str) -> f64 {
        report_metrics(report)
            .into_iter()
            .find(|m| m.path == path)
            .unwrap_or_else(|| panic!("no metric {path}"))
            .value
    }

    /// The mall combi copied onto the hot circuit, out from under the hood.
    fn second_combi() -> String {
        let mut f = fixture(&mall(), "combi-6pan-1").clone();
        f.insert("fixture_id".to_owned(), js("combi-6pan-2"));
        f.insert("circuit_id".to_owned(), js("ckt-hot-1ph-50a"));
        f.insert("x_mm".to_owned(), JsonValue::Number(2_900.0));
        f.insert("y_mm".to_owned(), JsonValue::Number(4_300.0));
        let op = jo(vec![
            ("op", js("add_fixture")),
            ("fixture", JsonValue::Object(f)),
        ]);
        canonical(&op).expect("encode")
    }

    #[test]
    fn each_op_applies() {
        let base = mall();
        let combi = second_combi();
        let (r, _) = applied(&[combi.as_str()]);
        assert_eq!(fixture_count(&r), fixture_count(&base) + 1);

        let (r, _) = applied(&[r#"{"op":"remove_fixture","fixture_id":"microwave-1"}"#]);
        assert_eq!(fixture_count(&r), fixture_count(&base) - 1);

        let (r, _) = applied(&[
            r#"{"op":"move_fixture","fixture_id":"toaster-1","x_mm":2900,"y_mm":4300,"front_facing":"-y"}"#,
        ]);
        let t = fixture(&r, "toaster-1");
        assert_eq!(t.get("x_mm"), Some(&JsonValue::Number(2_900.0)));
        assert_eq!(t.get("front_facing"), Some(&js("-y")));

        let (r, report) = applied(&[
            r#"{"op":"swap_fixture","fixture_id":"microwave-1","fixture":{"rated_power_w":1000}}"#,
        ]);
        let m = fixture(&r, "microwave-1");
        assert_eq!(m.get("rated_power_w"), Some(&JsonValue::Number(1_000.0)));
        assert_eq!(m.get("x_mm"), fixture(&base, "microwave-1").get("x_mm"));
        assert_eq!(
            metric(&report, "circuits[ckt-hot-1ph-50a].connected_w"),
            3_700.0
        );

        let (_, report) = applied(&[
            r#"{"op":"set_circuit","circuit_id":"ckt-mw-1ph-20a","circuit":{"breaker_amps":20,"phases":1,"voltage_v":208},"fixtures":["microwave-1"]}"#,
        ]);
        assert_eq!(
            metric(&report, "circuits[ckt-mw-1ph-20a].connected_w"),
            3_200.0
        );
        assert_eq!(
            metric(&report, "circuits[ckt-hot-1ph-50a].connected_w"),
            2_700.0
        );

        let (_, report) = applied(&[
            r#"{"op":"set_gas_header","header_id":"gas-ng-1in","gas_header":{"max_thermal_watts":90000}}"#,
        ]);
        assert_eq!(
            metric(&report, "gas_headers[gas-ng-1in].capacity_w"),
            90_000.0
        );

        let (r, report) = applied(&[
            r#"{"op":"set_hood","hood_id":"hood-type1-1","hood":{"exhaust_cfm":2600},"operation":{"crossdraft_m_s":0.2,"side_panel_fraction":0.5}}"#,
        ]);
        assert_eq!(metric(&report, "hoods[hood-type1-1].exhaust_cfm"), 2_600.0);
        let JsonValue::Object(root) = &r else {
            panic!()
        };
        let Some(JsonValue::Object(operation)) = root.get("operation") else {
            panic!()
        };
        let Some(JsonValue::Object(hoods)) = operation.get("hoods") else {
            panic!()
        };
        let Some(JsonValue::Object(hood)) = hoods.get("hood-type1-1") else {
            panic!()
        };
        assert_eq!(
            hood.get("side_panel_fraction"),
            Some(&JsonValue::Number(0.5))
        );

        let (_, report) = applied(&[r#"{"op":"set_operation","patch":{"min_aisle_mm":1067}}"#]);
        assert!(
            report_flags(&report)
                .iter()
                .any(|f| f.code == "AISLE_BELOW_MINIMUM"),
            "the 1002 mm combi aisle is under a 1067 mm minimum"
        );
    }

    #[test]
    fn move_and_swap_inverses_restore_the_digest() {
        let base = mall();
        let JsonValue::Object(root) = &base else {
            panic!()
        };
        let Some(JsonValue::Object(a)) = root.get("assembly") else {
            panic!()
        };
        let Some(JsonValue::Array(fixtures)) = a.get("fixtures") else {
            panic!()
        };
        let ids: Vec<String> = fixtures
            .iter()
            .map(|f| match f {
                JsonValue::Object(m) => get_str(m, "fixture_id").expect("id"),
                _ => panic!(),
            })
            .collect();
        let digest = |r: &JsonValue| blake3(&canonical(r).expect("encode"));
        let start = digest(&base);
        let mut cases = 0;
        for id in &ids {
            let moves = [
                (137.5, -42.0, None),
                (-1_000.0, 2_500.25, Some(Some("+x".to_owned()))),
                (0.5, 0.25, Some(None)),
            ];
            let swaps = [
                (
                    vec![("rated_power_w", JsonValue::Number(1_234.5))],
                    vec!["hob_diameter_mm"],
                ),
                (
                    vec![
                        ("archetype_id", js("ARCH-WHATIF-TEST")),
                        ("brand_new", JsonValue::Bool(true)),
                    ],
                    vec!["cavity_class", "si_parameters"],
                ),
            ];
            let mut ops: Vec<ChangeOp> = moves
                .into_iter()
                .map(|(dx, dy, front_facing)| {
                    let f = fixture(&base, id);
                    ChangeOp::MoveFixture {
                        fixture_id: id.clone(),
                        x_mm: get_num(f, "x_mm").expect("x") + dx,
                        y_mm: get_num(f, "y_mm").expect("y") + dy,
                        front_facing,
                    }
                })
                .collect();
            ops.extend(
                swaps
                    .into_iter()
                    .map(|(set, remove)| ChangeOp::SwapFixture {
                        fixture_id: id.clone(),
                        fixture: set.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
                        remove: remove.into_iter().map(str::to_owned).collect(),
                    }),
            );
            for op in ops {
                let inverse = op.inverse(&base).expect("inverse");
                let mut r = base.clone();
                op.apply(&mut r).expect("apply");
                assert_ne!(digest(&r), start, "{id}: {op:?} changed nothing");
                inverse.apply(&mut r).expect("apply inverse");
                assert_eq!(digest(&r), start, "{id}: {op:?} then {inverse:?}");
                cases += 1;
            }
        }
        assert_eq!(cases, ids.len() * 5);
        assert!(
            op(r#"{"op":"remove_fixture","fixture_id":"toaster-1"}"#)
                .inverse(&base)
                .is_err()
        );
    }

    fn refused(changes: &str) -> String {
        whatif(&mall_text(), changes).expect_err("must refuse")
    }

    fn one_option(ops: &str) -> String {
        format!(
            r#"{{"schema":"{KITCHEN_CHANGES_SCHEMA}","options":[{{"name":"o","ops":[{ops}]}}]}}"#
        )
    }

    #[test]
    fn refusals_name_the_option_and_op() {
        let e = refused(&one_option(
            r#"{"op":"set_operation","patch":{}},{"op":"move_fixture","fixture_id":"nope","x_mm":1,"y_mm":2}"#,
        ));
        assert!(
            e.contains("option \"o\" op 1 (move_fixture)")
                && e.contains("unknown fixture id \"nope\""),
            "{e}"
        );
        let combi = second_combi().replace("combi-6pan-2", "toaster-1");
        let e = refused(&one_option(&combi));
        assert!(
            e.contains("op 0 (add_fixture)") && e.contains("duplicate fixture id \"toaster-1\""),
            "{e}"
        );
        let e = refused(&one_option(
            r#"{"op":"swap_fixture","fixture_id":"microwave-1","remove":["archetype_id"]}"#,
        ));
        assert!(
            e.contains("op 0 (swap_fixture): kitchen-run refused the result: assembly"),
            "{e}"
        );
        let e = refused(&one_option(
            r#"{"op":"swap_fixture","fixture_id":"microwave-1","fixture":{"x_mm":5}}"#,
        ));
        assert!(e.contains("op 0") && e.contains("use move_fixture"), "{e}");
        let e = refused(&one_option(
            r#"{"op":"set_circuit","circuit_id":"nope","fixtures":[]}"#,
        ));
        assert!(e.contains("needs circuit or fixtures"), "{e}");
        let e = refused(&one_option(
            r#"{"op":"set_hood","hood_id":"nope","operation":{"crossdraft_m_s":0.1}}"#,
        ));
        assert!(e.contains("unknown hood id \"nope\""), "{e}");
        let e = refused(&one_option(r#"{"op":"paint_walls"}"#));
        assert!(e.contains("op 0: unknown op \"paint_walls\""), "{e}");
        let e = refused(r#"{"schema":"frankensim.kitchen_changes.v0","options":[]}"#);
        assert!(e.contains("schema"), "{e}");
        let e = refused(&format!(
            r#"{{"schema":"{KITCHEN_CHANGES_SCHEMA}","options":[{{"name":"a"}},{{"name":"a"}}]}}"#
        ));
        assert!(e.contains("duplicate option name"), "{e}");
    }

    fn three_options(objective: &str) -> String {
        format!(
            r#"{{"schema":"{KITCHEN_CHANGES_SCHEMA}",{objective}"options":[
              {{"name":"b-combi-on-hot-circuit","ops":[{}]}},
              {{"name":"c-move-fryer","ops":[{{"op":"move_fixture","fixture_id":"fryer-twin-1","x_mm":762,"y_mm":6000}}]}},
              {{"name":"a-lighter-microwave","ops":[{{"op":"swap_fixture","fixture_id":"microwave-1","fixture":{{"rated_power_w":1000}}}}]}}]}}"#,
            second_combi()
        )
    }

    #[test]
    fn identical_requests_diff_empty_and_the_planted_winner_ranks_first() {
        let same = whatif(
            &mall_text(),
            &format!(
                r#"{{"schema":"{KITCHEN_CHANGES_SCHEMA}","options":[{{"name":"as-is","ops":[]}}]}}"#
            ),
        )
        .expect("whatif");
        assert!(
            same.options[0].diff.is_empty(),
            "{:?}",
            same.options[0].diff
        );
        assert!(diff_reports(&same.base_report, &same.base_report).is_empty());

        let changes =
            three_options(r#""objective":{"metric":"circuits[ckt-hot-1ph-50a].utilization"},"#);
        let w = whatif(&mall_text(), &changes).expect("whatif");
        let names: Vec<&str> = w
            .ranking()
            .iter()
            .map(|&i| w.options[i].name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "a-lighter-microwave",
                "c-move-fryer",
                "b-combi-on-hot-circuit"
            ]
        );
        let combi = &w.options[0];
        assert!(combi.diff.flags_gained.contains(&Flag {
            code: "NEC_CONTINUOUS_LOAD_EXCEEDED",
            subject: "ckt-hot-1ph-50a".to_owned(),
        }));
        let fryer = &w.options[1];
        assert!(fryer.diff.flags_gained.contains(&Flag {
            code: "TYPE1_APPLIANCE_UNHOODED",
            subject: "fryer-twin-1".to_owned(),
        }));
        let util = w.options[2]
            .diff
            .metrics
            .iter()
            .find(|c| c.path == "circuits[ckt-hot-1ph-50a].utilization")
            .expect("utilization changed");
        assert_eq!(util.direction(), "better");
        assert!(
            !w.options.iter().any(|o| o.clears_all),
            "no option clears every flag"
        );

        // Ordering and bytes are deterministic; without an objective the order is by name.
        let again = whatif(&mall_text(), &changes).expect("whatif");
        assert_eq!(canonical(&again.json), canonical(&w.json));
        assert_eq!(again.html, w.html);
        let unranked = whatif(&mall_text(), &three_options("")).expect("whatif");
        let names: Vec<&str> = unranked
            .ranking()
            .iter()
            .map(|&i| unranked.options[i].name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "a-lighter-microwave",
                "b-combi-on-hot-circuit",
                "c-move-fryer"
            ]
        );

        let e = whatif(
            &mall_text(),
            &three_options(r#""objective":{"metric":"circuits[ckt-hot-1ph-50a].voltage_v"},"#),
        )
        .expect_err("no better direction");
        assert!(e.contains("no better direction"), "{e}");
    }

    #[test]
    fn a_report_without_the_registry_arrays_diffs_the_same() {
        let w = whatif(&mall_text(), &three_options("")).expect("whatif");
        let strip = |r: &JsonValue| {
            let JsonValue::Object(m) = r else { panic!() };
            let mut m = m.clone();
            assert!(m.remove("metrics").is_some() && m.remove("flags").is_some());
            JsonValue::Object(m)
        };
        let base_v1 = strip(&w.base_report);
        assert_eq!(report_metrics(&base_v1), report_metrics(&w.base_report));
        for o in &w.options {
            assert_eq!(diff_reports(&base_v1, &strip(&o.report)), o.diff);
        }
        // The embedded arrays carry the same metrics the registry derives.
        let JsonValue::Object(m) = &w.base_report else {
            panic!()
        };
        let Some(JsonValue::Array(embedded)) = m.get("metrics") else {
            panic!()
        };
        assert_eq!(embedded.len(), report_metrics(&w.base_report).len());
    }

    #[test]
    fn a_dollar_objective_sums_weighted_costs_and_counts_savings_against_them() {
        // A month's bill and its start-up card: twelve months of cost less twelve of saving.
        let report = parse_canonical_json(
            r#"{"bill":{"month":{"total_cost":1000,"fixed_cost":45,"electric_kwh":4000},
            "startup_card":{"saved_per_month":50}}}"#,
        )
        .expect("report");
        let spec = |objective: &str| {
            ChangeSet::parse(&format!(
                r#"{{"schema":"{KITCHEN_CHANGES_SCHEMA}","objective":{objective},"options":[{{"name":"a","ops":[]}}]}}"#
            ))
            .map(|c| c.objective.expect("objective"))
        };
        let dollars = |terms: &str| spec(&format!(r#"{{"dollars":{terms}}}"#));
        let year = dollars(
            r#"[{"metric":"bill.month.total_cost","weight":12},
                {"metric":"bill.startup_card.saved_per_month","weight":12}]"#,
        )
        .expect("parse");
        let o = resolve_objective(&year, &[&report]).expect("resolve");
        assert_eq!(
            (o.metric.as_str(), o.better, o.unit),
            ("dollars", Better::Lower, "currency")
        );
        assert!((o.terms[0].1 - 12.0).abs() < 1e-12 && (o.terms[1].1 + 12.0).abs() < 1e-12);
        let v = o.value_in(&report).expect("value");
        assert!((v - (12.0 * 1_000.0 - 12.0 * 50.0)).abs() < 1e-9, "{v}");
        // A report without one of the terms is not scored (it ranks after every scored one).
        let no_card = parse_canonical_json(r#"{"bill":{"month":{"total_cost":900}}}"#).expect("r");
        assert_eq!(o.value_in(&no_card), None);

        let refused = |terms: &str| {
            resolve_objective(&dollars(terms).expect("parse"), &[&report]).expect_err("refused")
        };
        let e = refused(r#"[{"metric":"bill.month.electric_kwh","weight":1}]"#);
        assert!(e.contains("is in kWh, not currency"), "{e}");
        let e = refused(r#"[{"metric":"bill.month.fixed_cost","weight":1}]"#);
        assert!(e.contains("neither a cost nor a saving"), "{e}");
        let e = refused(r#"[{"metric":"oil.fryers[f].oil_cost_per_month","weight":1}]"#);
        assert!(
            e.contains("is not computed for the base or any option"),
            "{e}"
        );
        for (bad, want) in [
            (
                r#"[{"metric":"bill.month.total_cost","weight":0}]"#,
                "positive number",
            ),
            (
                r#"[{"metric":"bill.month.total_cost","weight":-1}]"#,
                "positive number",
            ),
            (r#"[]"#, "1 to 32 metrics"),
            (
                r#"[{"metric":"bill.month.total_cost","weight":1},{"metric":"bill.month.total_cost","weight":2}]"#,
                "named twice",
            ),
            (
                r#"[{"metric":"bill.month.total_cost"}]"#,
                "weight must be a number",
            ),
        ] {
            let e = dollars(bad).expect_err(bad);
            assert!(e.contains(want), "{bad}: {e}");
        }
        let e = spec(r#"{"metric":"bill.month.total_cost","dollars":[]}"#).expect_err("both");
        assert!(e.contains("not both"), "{e}");
        let e = spec("{}").expect_err("neither");
        assert!(e.contains("needs metric or dollars"), "{e}");
        let e = spec(r#"{"metrics":"x"}"#).expect_err("unknown");
        assert!(e.contains("unknown field \"metrics\""), "{e}");
    }

    #[test]
    fn request_strings_are_escaped_in_the_html() {
        let evil = second_combi().replace("combi-6pan-2", "<script>alert(\\\"x\\\")</script>");
        let changes = format!(
            r#"{{"schema":"{KITCHEN_CHANGES_SCHEMA}","options":[{{"name":"<script>alert('o')</script> & \"q\"","ops":[{evil}]}}]}}"#
        );
        let w = whatif(&mall_text(), &changes).expect("whatif");
        assert!(!w.html.contains("<script"), "raw script tag in the report");
        assert!(
            w.html
                .contains("&lt;script&gt;alert(&#39;o&#39;)&lt;/script&gt; &amp; &quot;q&quot;")
        );
        assert!(
            w.html
                .contains("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;")
        );
    }

    #[test]
    fn golden_report_html_is_byte_stable() {
        let w = whatif(&mall_text(), &three_options("")).expect("whatif");
        let digest = blake3(&w.html);
        println!("golden_html_blake3={digest} bytes={}", w.html.len());
        assert_eq!(digest, GOLDEN_HTML_BLAKE3, "report.html bytes changed");
    }

    #[test]
    fn set_routes_patches_the_routes_and_needs_rush() {
        let o = op(
            r#"{"op":"set_routes","patch":{"stations":{"fryer-1":{"stagger_s":0,"slots":null}}}}"#,
        );
        assert_eq!(o.name(), "set_routes");
        let mut routes = parse_canonical_json(
            r#"{"stations":{"fryer-1":{"group":"fry","slots":4,"stagger_s":20}}}"#,
        )
        .expect("routes");
        o.apply_routes(&mut routes).expect("patch");
        let want =
            parse_canonical_json(r#"{"stations":{"fryer-1":{"group":"fry","stagger_s":0}}}"#)
                .expect("want");
        assert_eq!(routes, want);
        let mut request = mall();
        let e = o.apply(&mut request).expect_err("not a request op");
        assert!(e.contains("--rush"), "{e}");
        let e = op(r#"{"op":"set_operation","patch":{}}"#)
            .apply_routes(&mut routes)
            .expect_err("not a routes op");
        assert!(e.contains("set_operation"), "{e}");
        assert!(
            ChangeOp::parse(
                &parse_canonical_json(r#"{"op":"set_routes","patch":[]}"#).expect("json")
            )
            .is_err()
        );
        let changes = format!(
            r#"{{"schema":"{KITCHEN_CHANGES_SCHEMA}","options":[{{"name":"No stagger","ops":[{{"op":"set_routes","patch":{{}}}}]}}]}}"#
        );
        let e = whatif(&mall_text(), &changes).expect_err("needs --rush");
        assert!(
            e.contains("option \"No stagger\" op 0 (set_routes)") && e.contains("--rush"),
            "{e}"
        );
    }

    #[test]
    fn startup_card_renders_its_rows_and_savings() {
        let bill = parse_canonical_json(
            r#"{"currency":"USD","startup_card":{"day_type":"weekday","staff_arrive":"13:00",
            "rows":[{"fixture_id":"induction-<1>","switch_on":"16:41","ready":"16:58",
            "ready_by":"17:00","preheat_s":1020}],
            "all_on_at_arrival":{"peak_15min_kw":35.2},"card":{"peak_15min_kw":23.9},
            "month_peak_kw_all_on":35.2,"month_peak_kw_card":23.9,"saved_per_month":209.05}}"#,
        )
        .expect("bill");
        let mut h = String::new();
        push_startup_card(&mut h, &bill);
        println!("{h}");
        assert!(h.contains("<h3>Start-up card</h3>"));
        assert!(h.contains("<td>induction-&lt;1&gt;</td><td class=\"n\">16:41</td>"));
        assert!(h.contains("<td class=\"n\">17 min</td>"));
        assert!(h.contains("35.2 kW with everything on at 13:00, 23.9 kW with the card"));
        assert!(h.contains("Saves 209 USD a month"));
        let mut none = String::new();
        push_startup_card(&mut none, &parse_canonical_json("{}").expect("empty"));
        assert!(none.is_empty(), "no card, no section");
    }

    /// `set_operation` giving the mall a 208 V three-phase service of `amps`, with 20 kW of
    /// demand for the rest of the building.
    fn service(amps: u32) -> String {
        format!(
            r#"{{"op":"set_operation","patch":{{"service":{{"rating_a":{amps},"voltage_v":208,"phases":3,"other_demand_w":20000}}}}}}"#
        )
    }

    const ELECTRIFY_FRYER: &str = r#"{"op":"electrify","voltage_v":208,"phases":3,"fixtures":{"fryer-twin-1":{"heating_source":"ElectricResistance","archetype_id":"NSF-FRYER-ELEC-TWIN-50LB","rated_power_w":28000}}}"#;

    fn has_flag(report: &JsonValue, code: &str) -> bool {
        report_flags(report).iter().any(|f| f.code == code)
    }

    #[test]
    fn a_service_too_small_is_flagged_and_an_electric_fryer_needs_a_bigger_one() {
        // The mall's eight electric units, 21.09 kW connected: 65 % is 13.71 kW, below the two
        // largest (the 10.8 kW combi and the 3.2 kW microwave), so the kitchen's demand is
        // 14.0 kW and the service carries 34.0 kW.
        let (_, report) = applied(&[service(100).as_str()]);
        println!(
            "case=service-100a demand_w={} utilization={}",
            metric(&report, "service.demand_w"),
            metric(&report, "service.utilization")
        );
        assert!((metric(&report, "service.kitchen_demand_w") - 14_000.0).abs() < 1e-6);
        assert!((metric(&report, "service.demand_w") - 34_000.0).abs() < 1e-6);
        assert!(!has_flag(&report, "SERVICE_CAPACITY_EXCEEDED"));
        // Planted: a 60 A service (21.6 kW) is too small for it.
        let (_, small) = applied(&[service(60).as_str()]);
        assert!(has_flag(&small, "SERVICE_CAPACITY_EXCEEDED"));
        // The twin gas fryer swapped for a typed 28 kW electric one on its own circuit: nine
        // units, and the two largest (28 kW and 10.8 kW) now set the demand, 38.8 kW.
        let (r, after) = applied(&[service(100).as_str(), ELECTRIFY_FRYER]);
        let f = fixture(&r, "fryer-twin-1");
        assert_eq!(f.get("heating_source"), Some(&js("ElectricResistance")));
        assert_eq!(f.get("circuit_id"), Some(&js("ckt-electrify-fryer-twin-1")));
        assert!(f.get("gas_header_id").is_none());
        // 28 kW at 208 V three-phase: a 90 A breaker carries 25.9 kW continuous, 100 A 28.8 kW.
        assert!(
            (metric(&after, "circuits[ckt-electrify-fryer-twin-1].breaker_amps") - 100.0).abs()
                < 1e-9
        );
        assert!((metric(&after, "service.kitchen_demand_w") - 38_800.0).abs() < 1e-6);
        assert!(
            (metric(&after, "gas_headers[gas-ng-1in].connected_firing_w") - 17_600.0).abs() < 1e-9
        );
        assert!(has_flag(&after, "SERVICE_CAPACITY_EXCEEDED"));
        println!(
            "case=electrify-fryer demand_w={} breaker_poles={} flags={:?}",
            metric(&after, "service.demand_w"),
            metric(&after, "service.breaker_poles"),
            report_flags(&after)
                .iter()
                .map(|f| f.code)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_counterpart_from_two_f1521_records_has_the_gas_burners_capacity() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let input = CounterpartInput::References {
            gas: "astm-f1521/f1521-gas-open-top-28k".to_owned(),
            electric: "astm-f1521/f1521-induction-hob-2p6kw".to_owned(),
        };
        let (w, basis) = counterpart_input(&input, 61_500.0, dir).expect("records");
        // 93.9 lb/h at 29,296 Btu/h against 59.0 lb/h at 2.71 kW: half the input.
        let ratio = (93.9 / (29_296.0 * BTU_H_W)) / (59.0 / 2_710.0);
        println!("case=f1521-pair input_w={w:.1} ratio={ratio:.5} basis={basis}");
        assert!((w - 61_500.0 * ratio).abs() < 1e-6);
        assert!((0.49..0.51).contains(&ratio), "{ratio}");
        assert!(basis.contains("ASTM F1521-22") && basis.contains("501324020.02-R0"));
        assert!(basis.contains("501325013.12-R0"), "{basis}");
        let fryer = CounterpartInput::References {
            gas: "astm-f1521/f1521-gas-open-top-28k".to_owned(),
            electric: "astm-f1361/f1361-electric-fryer-17kw-50lb".to_owned(),
        };
        let e = counterpart_input(&fryer, 1.0, dir).expect_err("two tests");
        assert!(e.contains("not records of one ASTM test"), "{e}");
        let backwards = CounterpartInput::References {
            gas: "astm-f1521/f1521-induction-hob-2p6kw".to_owned(),
            electric: "astm-f1521/f1521-gas-open-top-28k".to_owned(),
        };
        let e = counterpart_input(&backwards, 1.0, dir).expect_err("not gas");
        assert!(e.contains("is not a gas appliance's"), "{e}");
    }

    #[test]
    fn electrify_refuses_what_it_cannot_carry_over() {
        let refused = |ops: &[&str]| -> String {
            let mut request = mall();
            let mut last = Ok(());
            for o in ops {
                last = op(o).apply(&mut request);
                if last.is_err() {
                    break;
                }
            }
            last.expect_err("refused")
        };
        let e = refused(&[
            r#"{"op":"electrify","voltage_v":208,"phases":3,"fixtures":{"combi-6pan-1":{"heating_source":"ElectricResistance","archetype_id":"NSF-COMBI-6PAN","rated_power_w":10800}}}"#,
        ]);
        assert!(e.contains("combi-6pan-1: is not a gas appliance"), "{e}");
        let e = refused(&[
            r#"{"op":"set_operation","patch":{"heat_release":{"fryer-twin-1":{"plume_fraction":0.45,"radiant_fraction":0.1}}}}"#,
            ELECTRIFY_FRYER,
        ]);
        assert!(e.contains("give the counterpart's heat_release"), "{e}");
        let e = refused(&[
            r#"{"op":"electrify","voltage_v":208,"phases":3,"fixtures":{"fryer-twin-1":{"heating_source":"ElectricResistance","archetype_id":"NSF-FRYER-ELEC","rated_power_w":28000,"band_k":3}}}"#,
        ]);
        assert!(
            e.contains("band_k and pot are for an appliance with a gas_hob model"),
            "{e}"
        );
        for (bad, why) in [
            (
                r#"{"op":"electrify","voltage_v":208,"phases":2,"fixtures":{"fryer-twin-1":{"heating_source":"ElectricResistance","archetype_id":"NSF-F","rated_power_w":1}}}"#,
                "phases must be 1 or 3",
            ),
            (
                r#"{"op":"electrify","voltage_v":208,"phases":3,"fixtures":{"fryer-twin-1":{"heating_source":"GasBurner","archetype_id":"NSF-F","rated_power_w":1}}}"#,
                "is not ElectricResistance or InductionCoil",
            ),
            (
                r#"{"op":"electrify","voltage_v":208,"phases":3,"fixtures":{"fryer-twin-1":{"heating_source":"InductionCoil","archetype_id":"NSF-F","rated_power_w":1,"references":{"gas":"a/b","electric":"c/d"}}}}"#,
                "exactly one of references",
            ),
            (
                r#"{"op":"electrify","voltage_v":208,"phases":3,"fixtures":{}}"#,
                "at least one gas appliance",
            ),
        ] {
            let e = ChangeOp::parse(&parse_canonical_json(bad).expect("json")).expect_err(why);
            assert!(e.contains(why), "{e}");
        }
    }

    #[test]
    fn a_gas_hob_model_becomes_an_induction_model_of_the_same_pot() {
        // A request whose six-burner range (the mall's griddle, standing in) runs a gas hob day.
        let mut request = mall();
        let schedule = r#"{"op":"set_operation","patch":{"schedule":{"models":{"griddle-24-1":{"kind":"gas_hob","units":2,"input_hhv_w":8800,"pilot_hhv_w":150,"pot":{"water_kg":9}}}},"setback":{"appliances":{"griddle-24-1":{"setback_setting":0.1}}}}}"#;
        op(schedule).apply(&mut request).expect("schedule");
        let electrify = r#"{"op":"electrify","voltage_v":208,"phases":3,"fixtures":{"griddle-24-1":{"heating_source":"InductionCoil","archetype_id":"NSF-INDUCTION-2Z","rated_power_w":8800,"band_k":3,"setback_k":330}}}"#;
        let rows = op(electrify)
            .apply_in(&mut request, Path::new("."))
            .expect("electrify");
        assert_eq!(rows.len(), 1);
        let JsonValue::Object(root) = &mut request else {
            panic!()
        };
        let model = member_mut(root, &["operation", "schedule", "models", "griddle-24-1"])
            .expect("model")
            .clone();
        assert_eq!(model.get("kind"), Some(&js("induction_hob")));
        // Typed at half the gas input: each unit's input halves too.
        assert_eq!(model.get("input_w"), Some(&JsonValue::Number(4_400.0)));
        assert_eq!(
            model.get("pot"),
            Some(&parse_canonical_json(r#"{"water_kg":9}"#).expect("pot"))
        );
        assert!(model.get("pilot_hhv_w").is_none());
        let setback = member_mut(
            root,
            &["operation", "setback", "appliances", "griddle-24-1"],
        )
        .expect("setback")
        .clone();
        assert_eq!(setback.get("setback_k"), Some(&JsonValue::Number(330.0)));
        let e = {
            let mut again = mall();
            op(schedule).apply(&mut again).expect("schedule");
            op(&electrify.replace(r#","setback_k":330"#, ""))
                .apply(&mut again)
                .expect_err("setback")
        };
        assert!(e.contains("give the counterpart's setback_k"), "{e}");
    }
}
