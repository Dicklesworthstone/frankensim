//! Hood and make-up-air optimizer (beads `frankensim-hzfis.7.1` and `.7.2`): what each hood must
//! exhaust to capture its appliances' plumes over the operating day, the appliance order, end
//! panels and canopy size that need the least, and what the exhaust costs a year in make-up-air
//! conditioning and fan power at the site's climate, with and without demand control.
//! `kitchen-run` adds the result as its `ventilation` section when the request has an
//! `operation.ventilation`; without one the report is unchanged.
//!
//! - **Heat release** from the operating month ([`OperatingMonth`]): a modelled appliance's
//!   plume, radiant and vapour series ([`crate::kitchen_appliance::DayTrace`]) times its units;
//!   a fixture on a typed duty gives `rated x fraction` split by its `operation.heat_release`
//!   plume and radiant fractions (`typed_duty`, ungraded). Water vapour joins the plume as the
//!   convective heat with the same buoyancy flux, `m_v (c_p T (M_air / M_water - 1) + c_p,v
//!   (T_sat - T))`. A powered fixture resting on another adds its heat to its host's plume.
//! - **Capture** per appliance: the Heskestad plume over its footprint at the canopy lip and the
//!   flow at which `fs-airflow`'s [`evaluate_hood_capture`] reaches its capture ratio of 1, where
//!   its smooth capture efficiency is `2^(-1/k)` (84 % at the default `k = 4`): a plume-heat
//!   capture point, not a capture-and-containment (no-spill) rate (see [`capture_point_pct`]),
//!   with the side
//!   enclosure and overhang of the appliance's own place in its row. A side is closed when the
//!   next appliance of the row stands within `kitchen-run`'s cook-line gap
//!   ([`LINE_GAP_MM`]); a row end is closed by a wall or by the hood's end panels (the panel
//!   fraction). The overhang is the least of the front lip and the open row ends. A hood's rate is
//!   the sum over its appliances; its design rate is the worst 900 s window of the day types, and
//!   its idle rate has each appliance at its idle heat (modelled: the mean over its idle steps;
//!   typed: its least non-zero duty). Fixtures that release no heat (work tables, cookware) are
//!   not part of the line; the space they take counts as a gap.
//! - **Arrangements**: each row keeps its slots (the gaps between appliances and the row's
//!   extent); appliances move among the slots of their row, except those the request marks fixed
//!   (utility drops), which keep their place, and pairs the request keeps apart never stand side
//!   by side. Every end-panel and canopy option is searched by depth-first branch and bound over
//!   the slots: identical appliances are placed in one order (symmetry pruning), only windows no
//!   other window dominates are kept, and the bound is the worst kept window of the placed costs
//!   plus each unplaced appliance's cheapest slot.
//! - **Code floor**: the jurisdiction's minimum is a request input (an IMC table rate per foot
//!   of hood, or a listed hood's rated exhaust). No recommended rate is below it; when physics
//!   needs less, the report says the saving needs a listed hood or a different duty class.
//! - **Make-up air and fans** (`ventilation.climate`): for each hour of an operator-supplied
//!   climate file, the exhausted dry air is replaced by outdoor air tempered to the supply set
//!   points (heating at constant humidity ratio; cooling to the set point at no more than its
//!   relative humidity), divided by the plant's efficiency, plus the exhaust and supply fans on a
//!   fixed duct system (power as the cube of flow, anchored at the installed exhaust). Electricity
//!   is priced at the tariff's time-of-use energy rates and gas per therm; demand charges are not
//!   apportioned. Scenarios: the installed exhaust, the current arrangement's recommended rate,
//!   the best arrangement's, and the best under demand control (exhaust following the capture rate
//!   step by step, between the idle floor and the design rate; the floor is the idle capture rate
//!   or the hood listing's minimum, whichever is higher).
//!
//! - **Fan curve** (`operation.ventilation.hoods.<id>.exhaust_fan`, optional):
//!   static pressure samples and quadratic duct and filter losses share a reference density.
//!   One fan at full speed, equal endpoint pressures and a fixed exhaust temperature. The
//!   inlet is sensibly heated room air with unchanged composition. Capture and make-up use
//!   room-equivalent volume. The curve overrides the plant's exhaust fan estimate.
//!   A speed-controlled operating point scales exactly along this system curve, bounded by
//!   the declared minimum speed and full speed. No wind head or dynamic filter loading.
//!   See `tests/kitchen_wasm_parity/mall_fan_400.request.json` for a complete example.
//!
//! The capture model's base case closes the back with a wall (a wall canopy) or a back-to-back
//! row. Open-back capture is not modelled: a row whose back is open under an island canopy is
//! computed with a back panel, and the report names the rows that need one for the rates to hold.
//!
//! Authority `PreOperationalDesignScreen/NoRegulatoryCertification`; every number is an estimate.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;

use crate::json_read::{SmallMap, SmallSet, sort_slice_by, sort_usize_asc, sort_usize_by};

use fs_airflow::compartment::mechanical::MAX_FAN_POINTS;
use fs_airflow::component::{
    AirflowComponentError, FanDuctComponent, FanDuctConfig, FanDuctState, fan_duct_ports as port,
    kitchen_gas_stream_effort, kitchen_moist_air_wire_fractions,
};
use fs_airflow::hood_plume::{
    HeskestadPlumeInputs, HeskestadPlumeState, HoodCaptureSolution, HoodGeometry,
    HoodOperatingPoint, evaluate_heskestad_plume, evaluate_hood_capture,
};
use fs_airflow::opening::{
    MoistAirState, evaluate_moist_air, saturation_vapor_pressure_moist_air_pa,
};
use fs_airflow::{
    FanArrangement, FanCurve, FanPoint, LossElement, LossNetwork, LossResistance, SourceProvenance,
    ToleranceBasis,
};
use fs_math::det;
use fs_ports::component::{Component, PortLayout, Proposal};
use fs_qty::{Pressure, VolumetricFlowRate};
use fs_scenario::kitchen::JsonValue;

use crate::kitchen_appliance::{DayPhase, EnvelopePoint, THERM_J, basis_at_all};
use crate::kitchen_ops::{OperatingMonth, Tariff, clock, req, str_in};
use crate::kitchen_run::{
    CFM_TO_M3_S, LINE_GAP_MM, TOL_MM, field, num, num_in, obj_of, object, read_bounded_utf8,
    round3, text,
};

/// The design window [s]: the worst 15 minutes of the operating days.
pub const WINDOW_S: f64 = 900.0;
/// Arrangements a hood's report lists, best first.
pub const TOP_ARRANGEMENTS: usize = 5;
/// Scenarios priced, in report order.
pub const SCENARIOS: [&str; 4] = ["installed", "current", "best", "best_dckv"];
const MM_PER_FT: f64 = 304.8;
/// Molar masses of dry air and water [kg/mol] (the values `fs-airflow` uses).
pub(crate) const M_AIR_KG_MOL: f64 = 0.028_964_7;
pub(crate) const M_WATER_KG_MOL: f64 = 0.018_015_28;
/// Specific heat of water vapour [J/(kg K)] (ASHRAE psychrometrics, as `fs-airflow`).
pub(crate) const CP_VAPOUR_J_KG_K: f64 = 1_860.0;
/// The kitchen family whose committed grades label the capture flow.
pub const VENT_FAMILY: &str = "exhaust-hoods-makeup-air-and-hvac";
/// Standard air [kg/m3] (0.075 lb/ft3), the density a hood test's scfm is reported at.
pub const STANDARD_AIR_KG_M3: f64 = 0.075 * 0.453_592_37 / (0.3048 * 0.3048 * 0.3048);

/// The band, at one decimal, of measured capture-and-containment flow over this module's capture
/// flow (the plume over the appliance footprint, as `kitchen-run` computes it, driven by the
/// grade's input-based heat split) across the three graded F1704 appliances
/// (frankensim-jm0o9.1.8). `tests/kitchen_f1704_grade.rs` checks it is those appliances' band.
pub const MEASURED_CC_OVER_CAPTURE_FLOW: (f64, f64) = (1.6, 2.2);

/// The capture efficiency [%] at the flow the reports call `capture_cfm`: `2^(-1/k)` of the
/// hood geometry's smooth capture transition (84 % at `fs-airflow`'s default `k = 4`).
#[must_use]
pub fn capture_point_pct() -> f64 {
    let k = HoodGeometry::standard_type_i(1.0, 1.0, 1.0, 0.0, 0.0).capture_transition_sharpness;
    100.0 * det::pow(2.0, -1.0 / k)
}

/// Map a hood and the fixtures standing under it to its ASTM F1704 grade-envelope
/// point (bead `frankensim-jm0o9.2.5`).
fn hood_envelope_point(h: &HoodLine, sources: &[SourceRow]) -> EnvelopePoint {
    let length_m = (h.rect[2] - h.rect[0]).max(h.rect[3] - h.rect[1]) / 1_000.0;
    let total_input_w: f64 = h.members.iter().map(|m| m.rated_w).sum();
    let hood_kind = if h.island {
        "island canopy"
    } else if h.makeup_air_fraction > 0.0 {
        "makeup-air wall canopy"
    } else {
        "exhaust-only wall canopy"
    };
    let (appliance, fuel) = if h.members.len() == 1 && h.members[0].riders.is_empty() {
        let m = &h.members[0];
        let arch = m.archetype_id.to_ascii_lowercase();
        let app = if arch.contains("hot_top") || arch.contains("hot-top") {
            "hot_top"
        } else if arch.contains("underfired") || arch.contains("charbroil") {
            "underfired_broiler"
        } else if arch.contains("fryer") {
            "fryer"
        } else if arch.contains("griddle") {
            "griddle"
        } else if arch.contains("oven") || arch.contains("combi") {
            "oven"
        } else {
            "other"
        };
        let fuel = if m.gas_fuel { "gas" } else { "electric" };
        (app, fuel)
    } else {
        let any_gas = h.members.iter().any(|m| m.gas_fuel);
        let any_elec = h.members.iter().any(|m| !m.gas_fuel);
        let fuel = match (any_gas, any_elec) {
            (true, true) => "mixed",
            (true, false) => "gas",
            (false, true) => "electric",
            (false, false) => "none",
        };
        ("multi_appliance_line", fuel)
    };
    let all_idle = !sources.is_empty()
        && sources.iter().all(|s| {
            s.idle_plume_w
                .is_some_and(|idle| (s.peak_plume_w - idle).abs() <= 1.0e-6 * idle.max(1.0))
        });
    let state = if all_idle { "idle" } else { "cooking" };
    EnvelopePoint::default()
        .axis("appliance_input_w", total_input_w)
        .axis("hood_length_m", length_m)
        .axis("side_panel_fraction", h.side_panel_fraction.unwrap_or(0.0))
        .axis("crossdraft_m_s", h.crossdraft_m_s.unwrap_or(0.0))
        .category("appliance", appliance)
        .category("fuel", fuel)
        .category("hood", hood_kind)
        .category("appliance_state", state)
}

/// The capture flow's `basis` at the given hood envelope points (bead
/// `frankensim-jm0o9.2.5`): only hoods inside a declared F1704 reference envelope
/// carry the F1704 grade text; multi-appliance lines, island canopies, side panels,
/// and high crossdrafts demote to `ungraded`, followed by what the capture flow is.
fn basis_capture_at(points: &[EnvelopePoint]) -> String {
    let (lo, hi) = MEASURED_CC_OVER_CAPTURE_FLOW;
    format!(
        "{}; the flow at {:.0} % plume-heat capture, not a capture-and-containment (no-spill) \
         rate: Heskestad plume per appliance over its footprint at the canopy lip and the \
         fs-airflow hood_plume flow at which the smooth capture efficiency reaches that share, \
         summed over the hood. Measured capture-and-containment flows of the three graded F1704 \
         appliances were {lo:.1} to {hi:.1} times this flow computed the same way",
        basis_at_all("hood-capture", VENT_FAMILY, points),
        capture_point_pct()
    )
}
const BASIS_COST: &str = "ungraded; exhausted dry air replaced by outdoor air tempered to the \
     supply set points each climate hour, fans on a fixed duct system, the tariff's energy rates \
     (no demand-charge share)";

// ---------------------------------------------------------------------------------------------
// What kitchen-run hands over
// ---------------------------------------------------------------------------------------------

/// The side of its footprint an appliance's working front faces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    XMin,
    XMax,
    YMin,
    YMax,
}

/// A fixture standing on the floor under a hood.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Member {
    pub(crate) fixture_id: String,
    pub(crate) archetype_id: String,
    pub(crate) gas_fuel: bool,
    /// Footprint `[x_min, y_min, x_max, y_max]` [mm].
    pub(crate) rect: [f64; 4],
    pub(crate) height_mm: f64,
    pub(crate) rated_w: f64,
    pub(crate) front: Side,
    /// Powered fixtures resting on it; their heat rises in its plume.
    pub(crate) riders: Vec<String>,
}

/// A hood and what stands under it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HoodLine {
    pub(crate) hood_id: String,
    pub(crate) type_i: bool,
    /// The hood's own fixture is an island canopy (no back wall).
    pub(crate) island: bool,
    /// Canopy `[x_min, y_min, x_max, y_max]` [mm].
    pub(crate) rect: [f64; 4],
    pub(crate) canopy_height_mm: f64,
    pub(crate) exhaust_cfm: f64,
    /// The supply fan's pressure is specified at the original assembly flow.
    pub(crate) rated_exhaust_cfm: f64,
    pub(crate) makeup_air_fraction: f64,
    pub(crate) members: Vec<Member>,
    /// `operation.hoods` entry: cross-draft [m/s] and end-panel fraction.
    pub(crate) crossdraft_m_s: Option<f64>,
    pub(crate) side_panel_fraction: Option<f64>,
}

/// The kitchen around the hoods.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Site {
    /// Room `[x_min, y_min, x_max, y_max]` [mm].
    pub(crate) room: [f64; 4],
    /// Kitchen relative humidity (the assembly's ambient).
    pub(crate) rh: f64,
}

// ---------------------------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------------------------

/// The jurisdiction's exhaust minimum.
#[derive(Clone, Debug, PartialEq)]
enum Floor {
    /// An IMC table rate per foot of hood (unlisted hoods).
    PerFoot { cfm_per_ft: f64, basis: String },
    /// A listed hood's rated exhaust.
    Listed { cfm: f64, basis: String },
}

impl Floor {
    fn cfm(&self, hood_length_mm: f64) -> f64 {
        match self {
            Self::PerFoot { cfm_per_ft, .. } => cfm_per_ft * hood_length_mm / MM_PER_FT,
            Self::Listed { cfm, .. } => *cfm,
        }
    }

    fn basis(&self) -> &str {
        match self {
            Self::PerFoot { basis, .. } | Self::Listed { basis, .. } => basis,
        }
    }

    const fn kind(&self) -> &'static str {
        match self {
            Self::PerFoot { .. } => "cfm_per_ft",
            Self::Listed { .. } => "listed_cfm",
        }
    }
}

/// A canopy enlargement: the front lip moved out and each end extended [mm].
#[derive(Clone, Copy, Debug, PartialEq)]
struct Canopy {
    front_mm: f64,
    ends_mm: f64,
}

const NO_CHANGE: Canopy = Canopy {
    front_mm: 0.0,
    ends_mm: 0.0,
};

#[derive(Clone, Debug, PartialEq)]
struct HoodRequest {
    fan: Option<ExhaustFan>,
    floor: Floor,
    fixed: SmallSet<String>,
    apart: Vec<(String, String)>,
    panels: Vec<f64>,
    canopies: Vec<Canopy>,
    dckv_min_cfm: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Heating {
    setpoint_k: f64,
    gas: bool,
    efficiency: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Cooling {
    setpoint_k: f64,
    max_rh: f64,
    cop: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Fan {
    static_pa: f64,
    efficiency: f64,
}

/// One installed exhaust fan. The existing plant fan remains the fallback for other hoods.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ExhaustFan {
    state: FanDuctState,
    room_m3_s: f64,
    min_speed: f64,
    total_pa: f64,
    rejected_w: f64,
}

impl ExhaustFan {
    /// Even when the appliance heat inputs are incomplete the fan itself is solvable.
    fn json(self, rated_m3_s: f64, needs: Option<(f64, f64)>) -> JsonValue {
        let mut fields = vec![
            ("basis", text("ungraded")),
            (
                "method",
                text(
                    "full speed, equal endpoint pressures, fixed quadratic losses, \
                             installed cfm at room conditions",
                ),
            ),
            ("rated_exhaust_cfm", cfm(rated_m3_s)),
            ("volume_flow_m3_s", num(self.state.volume_flow_m3_s)),
            ("mass_flow_kg_s", num(self.state.mass_flow_kg_s)),
            ("total_pressure_pa", num(self.total_pa)),
            ("electrical_power_w", num(self.state.electrical_power_w)),
            ("gas_heat_w", num(self.state.gas_heat_w)),
            ("rejected_heat_w", num(self.rejected_w)),
            ("min_speed_ratio", num(self.min_speed)),
        ];
        if let Some((current, best)) = needs {
            let shortfall = |q: f64| cfm((q - self.room_m3_s).max(0.0));
            fields.push(("current_shortfall_cfm", shortfall(current)));
            fields.push(("best_shortfall_cfm", shortfall(best)));
        }
        object(fields)
    }

    /// At equal endpoint pressures, both total rise and duct loss scale with density and
    /// speed squared. Their intersection scales with speed and electrical power with its cube.
    fn deliver(self, requested: f64) -> f64 {
        if requested > 0.0 {
            requested.clamp(self.min_speed * self.room_m3_s, self.room_m3_s)
        } else {
            0.0
        }
    }

    fn solve(v: &JsonValue, p: &str, air: Air, rh: f64) -> Result<Self, String> {
        let m = obj_of(v, p)?;
        let read = |key, lo, hi| num_in(m, key, p, lo, hi);
        let citation = str_in(m, "source", p)?.trim();
        if citation.is_empty() {
            return Err(format!("{p}.source must identify the curve and losses"));
        }
        let source = SourceProvenance::new(citation, p);
        let tolerance = ToleranceBasis::EngineeringAllowance;
        let min_speed = read("min_speed_ratio", 0.001, 1.0)?;
        let rows = array(Some(req(m, "curve", p)?), &format!("{p}.curve"))?;
        if !(2..=MAX_FAN_POINTS).contains(&rows.len()) {
            return Err(format!(
                "{p}.curve needs 2 to {MAX_FAN_POINTS} static-pressure samples"
            ));
        }
        let mut points = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let path = format!("{p}.curve[{i}]");
            let point = obj_of(row, &path)?;
            points.push(FanPoint::new(
                VolumetricFlowRate::new(num_in(point, "flow_m3_s", &path, 0.0, 1_000.0)?),
                Pressure::new(num_in(point, "static_pa", &path, 0.0, 100_000.0)?),
            ));
        }
        let curve = FanCurve::new(
            p,
            points,
            source.clone(),
            0.0,
            tolerance,
            VolumetricFlowRate::new(read("stall_flow_m3_s", 0.0, 1_000.0)?),
            (min_speed, 1.0),
        )
        .map_err(|e| format!("{p}.curve: {e:?}"))?;
        let loss = |key| {
            let k = read(key, 0.0, 1.0e12)?;
            if k == 0.0 {
                return Err(format!("{p}.{key} must be positive"));
            }
            LossElement::new(key, LossResistance::new(k), 0.0, source.clone(), tolerance)
                .map(LossNetwork::Element)
                .map_err(|e| format!("{p}.{key}: {e:?}"))
        };
        let losses = LossNetwork::series(vec![loss("duct_pa_s2_m6")?, loss("filter_pa_s2_m6")?])
            .map_err(|e| format!("{p}: {e:?}"))?;
        let JsonValue::Bool(in_air) = req(m, "motor_in_airstream", p)? else {
            return Err(format!("{p}.motor_in_airstream must be boolean"));
        };
        // Unwrap `Fan(fe)` explicitly so `-Zfmt-debug=shallow` in WASM still preserves
        // `Fan(NoOperatingPoint...)` for the browser fan-editor refusal matcher.
        let err = |e: AirflowComponentError| match e {
            AirflowComponentError::Fan(fe) => format!("{p}: Fan({fe:?})"),
            other => format!("{p}: {other:?}"),
        };
        let mut cfg = FanDuctConfig::new(
            curve,
            1,
            FanArrangement::Parallel,
            losses,
            read("reference_density_kg_m3", 0.1, 5.0)?,
            read("outlet_area_m2", 1.0e-6, 100.0)?,
            read("total_efficiency", 0.001, 1.0)?,
            read("motor_efficiency", 0.001, 1.0)?,
            *in_air,
            source,
        )
        .map_err(err)?;
        cfg.energy.rejected_loss_fraction = read("rejected_loss_fraction", 0.0, 1.0)?;
        let fan = FanDuctComponent::new(cfg).map_err(err)?;
        let layout = PortLayout::new(fan.ports()).map_err(|e| format!("{p}: {e:?}"))?;
        let t_k = read("exhaust_k", air.room_k, 600.0)?;
        let y = kitchen_moist_air_wire_fractions(air.room_k, rh, air.p_pa).map_err(err)?;
        let inlet = kitchen_gas_stream_effort(air.p_pa, t_k, &y).map_err(err)?;
        let mut inputs = vec![0.0; layout.input_len()];
        for i in [port::AIR_IN, port::AIR_OUT] {
            inputs[layout.input_range(i)].copy_from_slice(&inlet);
        }
        inputs[layout.input_range(port::ELECTRICAL_POWER)][0] = read("supply_v", 1.0, 1_000.0)?;
        inputs[layout.input_range(port::MOTOR_HEAT)][0] = air.room_k;
        inputs[layout.input_range(port::SPEED_COMMAND)][0] = 1.0;
        let mut outputs = vec![0.0; layout.output_len()];
        let mut state = FanDuctState::off();
        // Algebraic component. A one-second proposal reads the steady power and flow ports.
        let proposal = crate::kitchen_appliance::with_cx(0, |cx| {
            fan.propose(
                &FanDuctState::off(),
                1.0,
                &inputs,
                &mut state,
                &mut outputs,
                cx,
            )
        })
        .map_err(err)?;
        let Proposal::Step(_) = proposal else {
            return Err(format!(
                "{p}: fan did not accept its steady operating point"
            ));
        };
        Ok(Self {
            room_m3_s: state.volume_flow_m3_s * air.room_k / t_k,
            state,
            min_speed,
            total_pa: outputs[layout.output_range(port::DIAGNOSTICS)][2],
            rejected_w: -outputs[layout.output_range(port::MOTOR_HEAT)][0],
        })
    }
}

/// One day of the climate file: dry bulb [K] and relative humidity [0, 1] each hour.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ClimateDay {
    pub(crate) month: u32,
    pub(crate) day: u32,
    pub(crate) t_k: [f64; 24],
    pub(crate) rh: [f64; 24],
}

/// The climate file `{p}.climate.csv` names, read from `dir`: the file name and its days.
pub(crate) fn read_climate(
    m: &BTreeMap<String, JsonValue>,
    dir: &Path,
    p: &str,
) -> Result<(String, Vec<ClimateDay>), String> {
    let cp = format!("{p}.climate");
    let file = str_in(obj_of(req(m, "climate", p)?, &cp)?, "csv", &cp)?.to_owned();
    let days = parse_climate(&read_bounded_utf8(&dir.join(&file))?, &file)?;
    Ok((file, days))
}

/// The make-up-air plant and the site's climate.
#[derive(Clone, Debug, PartialEq)]
struct Plant {
    file: String,
    days: Vec<ClimateDay>,
    heating: Option<Heating>,
    cooling: Option<Cooling>,
    exhaust_fan: Option<Fan>,
    supply_fan: Option<Fan>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VentRequest {
    air: Air,
    hoods: SmallMap<String, HoodRequest>,
    plant: Option<Plant>,
}

impl VentRequest {
    pub(crate) fn delivered_cfm(&self, id: &str) -> Option<f64> {
        self.hoods.get(id)?.fan.map(|f| f.room_m3_s / CFM_TO_M3_S)
    }
}

fn id_list(v: Option<&JsonValue>, p: &str) -> Result<Vec<String>, String> {
    match v {
        None => Ok(Vec::new()),
        Some(JsonValue::Array(a)) => a
            .iter()
            .map(|x| match x {
                JsonValue::String(s) => Ok(s.clone()),
                _ => Err(format!("{p} must hold fixture ids")),
            })
            .collect(),
        Some(_) => Err(format!("{p} must be an array of fixture ids")),
    }
}

fn array<'a>(v: Option<&'a JsonValue>, p: &str) -> Result<&'a [JsonValue], String> {
    match v {
        None => Ok(&[]),
        Some(JsonValue::Array(a)) => Ok(a),
        Some(_) => Err(format!("{p} must be an array")),
    }
}

fn parse_hood(v: &JsonValue, p: &str, air: Air, rh: f64) -> Result<HoodRequest, String> {
    let m = obj_of(v, p)?;
    let fp = format!("{p}.code_floor");
    let fm = obj_of(req(m, "code_floor", p)?, &fp)?;
    let basis = str_in(fm, "basis", &fp)?.trim().to_owned();
    if basis.is_empty() {
        return Err(format!("{fp}.basis must name the code section or listing"));
    }
    let floor = match (field(fm, "cfm_per_ft"), field(fm, "listed_cfm")) {
        (Some(_), None) => Floor::PerFoot {
            cfm_per_ft: num_in(fm, "cfm_per_ft", &fp, 1.0, 5_000.0)?,
            basis,
        },
        (None, Some(_)) => Floor::Listed {
            cfm: num_in(fm, "listed_cfm", &fp, 1.0, 100_000.0)?,
            basis,
        },
        _ => {
            return Err(format!(
                "{fp} needs exactly one of cfm_per_ft (an IMC table rate) and listed_cfm (a \
                 listed hood's rated exhaust)"
            ));
        }
    };
    let fixed = id_list(field(m, "fixed"), &format!("{p}.fixed"))?
        .into_iter()
        .collect();
    let mut apart = Vec::new();
    for (k, pair) in array(field(m, "not_adjacent"), &format!("{p}.not_adjacent"))?
        .iter()
        .enumerate()
    {
        let pp = format!("{p}.not_adjacent[{k}]");
        match id_list(Some(pair), &pp)?.as_slice() {
            [a, b] if a != b => apart.push((a.clone(), b.clone())),
            _ => return Err(format!("{pp} must be two different fixture ids")),
        }
    }
    let panels: Vec<f64> = array(field(m, "panel_options"), &format!("{p}.panel_options"))?
        .iter()
        .map(|x| match x {
            JsonValue::Number(f) if (0.0..=1.0).contains(f) => Ok(*f),
            _ => Err(format!(
                "{p}.panel_options entries must be end-panel fractions in [0, 1]"
            )),
        })
        .collect::<Result<_, _>>()?;
    let mut canopies = Vec::new();
    for (k, c) in array(field(m, "canopy_options"), &format!("{p}.canopy_options"))?
        .iter()
        .enumerate()
    {
        let cp = format!("{p}.canopy_options[{k}]");
        let cm = obj_of(c, &cp)?;
        canopies.push(Canopy {
            front_mm: num_in(cm, "front_mm", &cp, 0.0, 1_000.0)?,
            ends_mm: num_in(cm, "ends_mm", &cp, 0.0, 1_000.0)?,
        });
    }
    let dckv_min_cfm = match field(m, "dckv") {
        None => None,
        Some(d) => {
            let dp = format!("{p}.dckv");
            Some(num_in(
                obj_of(d, &dp)?,
                "listing_min_cfm",
                &dp,
                0.0,
                100_000.0,
            )?)
        }
    };
    Ok(HoodRequest {
        fan: field(m, "exhaust_fan")
            .map(|v| ExhaustFan::solve(v, &format!("{p}.exhaust_fan"), air, rh))
            .transpose()?,
        floor,
        fixed,
        apart,
        panels,
        canopies,
        dckv_min_cfm,
    })
}

fn parse_fan(m: &BTreeMap<String, JsonValue>, prefix: &str, p: &str) -> Result<Fan, String> {
    Ok(Fan {
        static_pa: num_in(m, &format!("{prefix}_static_pa"), p, 1.0, 5_000.0)?,
        efficiency: num_in(m, &format!("{prefix}_efficiency"), p, 0.05, 1.0)?,
    })
}

fn parse_plant(m: &BTreeMap<String, JsonValue>, dir: &Path, p: &str) -> Result<Plant, String> {
    let (file, days) = read_climate(m, dir, p)?;
    let tp = format!("{p}.tempering");
    let tm = obj_of(req(m, "tempering", p)?, &tp)?;
    let heating = match field(tm, "heating") {
        None => None,
        Some(h) => {
            let hp = format!("{tp}.heating");
            let hm = obj_of(h, &hp)?;
            let gas = match str_in(hm, "fuel", &hp)? {
                "gas" => true,
                "electric" => false,
                other => return Err(format!("{hp}.fuel must be gas or electric, not {other:?}")),
            };
            Some(Heating {
                setpoint_k: num_in(hm, "setpoint_k", &hp, 250.0, 320.0)?,
                gas,
                efficiency: num_in(hm, "efficiency", &hp, 0.05, 8.0)?,
            })
        }
    };
    let cooling = match field(tm, "cooling") {
        None => None,
        Some(c) => {
            let cp = format!("{tp}.cooling");
            let cm = obj_of(c, &cp)?;
            Some(Cooling {
                setpoint_k: num_in(cm, "setpoint_k", &cp, 275.0, 320.0)?,
                max_rh: num_in(cm, "max_rh", &cp, 0.05, 1.0)?,
                cop: num_in(cm, "cop", &cp, 0.5, 15.0)?,
            })
        }
    };
    if let (Some(h), Some(c)) = (heating, cooling)
        && h.setpoint_k > c.setpoint_k
    {
        return Err(format!(
            "{tp}: the heating set point {} K is above the cooling set point {} K",
            h.setpoint_k, c.setpoint_k
        ));
    }
    let fp = format!("{p}.fans");
    let empty = BTreeMap::new();
    let fm = field(m, "fans")
        .map(|v| obj_of(v, &fp))
        .transpose()?
        .unwrap_or(&empty);
    let exhaust_fan = match (
        field(fm, "exhaust_static_pa"),
        field(fm, "exhaust_efficiency"),
    ) {
        (None, None) => None,
        _ => Some(parse_fan(fm, "exhaust", &fp)?),
    };
    let supply_fan = match (
        field(fm, "supply_static_pa"),
        field(fm, "supply_efficiency"),
    ) {
        (None, None) => None,
        _ => Some(parse_fan(fm, "supply", &fp)?),
    };
    Ok(Plant {
        file,
        days,
        heating,
        cooling,
        exhaust_fan,
        supply_fan,
    })
}

/// A climate CSV: a header naming `month`, `day`, `hour` (0-23), `dry_bulb_c` and `rh_percent`
/// (other columns are ignored), then whole days of 24 hours in order.
fn parse_climate(text: &str, file: &str) -> Result<Vec<ClimateDay>, String> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let header: Vec<&str> = lines
        .next()
        .ok_or_else(|| format!("{file}: empty climate file"))?
        .split(',')
        .map(str::trim)
        .collect();
    let col = |name: &str| {
        header.iter().position(|h| *h == name).ok_or_else(|| {
            format!("{file}: no {name} column (needs month, day, hour, dry_bulb_c, rh_percent)")
        })
    };
    let cols = [
        col("month")?,
        col("day")?,
        col("hour")?,
        col("dry_bulb_c")?,
        col("rh_percent")?,
    ];
    let mut days: Vec<ClimateDay> = Vec::new();
    let mut filled = 24usize;
    for (n, line) in lines.enumerate() {
        let row = n + 2;
        let cells: Vec<&str> = line.split(',').map(str::trim).collect();
        let mut v = [0.0; 5];
        for (slot, &c) in v.iter_mut().zip(&cols) {
            *slot = cells
                .get(c)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("{file} row {row}: {} is not a number", header[c]))?;
        }
        let [month, day, hour, t_c, rh] = v;
        let whole = |x: f64, lo: f64, hi: f64| x.fract() == 0.0 && (lo..=hi).contains(&x);
        if !(whole(month, 1.0, 12.0) && whole(day, 1.0, 31.0) && whole(hour, 0.0, 23.0)) {
            return Err(format!(
                "{file} row {row}: month 1-12, day 1-31 and hour 0-23 must be whole numbers"
            ));
        }
        if !(-70.0..=60.0).contains(&t_c) || !(0.0..=100.0).contains(&rh) {
            return Err(format!(
                "{file} row {row}: dry_bulb_c must lie in [-70, 60] and rh_percent in [0, 100]"
            ));
        }
        let (month, day, hour) = (month as u32, day as u32, hour as usize);
        if hour == 0 {
            if filled != 24 {
                return Err(format!(
                    "{file} row {row}: the previous day has {filled} hours"
                ));
            }
            if days.iter().any(|d| (d.month, d.day) == (month, day)) {
                return Err(format!("{file} row {row}: day {month}-{day} appears twice"));
            }
            days.push(ClimateDay {
                month,
                day,
                t_k: [0.0; 24],
                rh: [0.0; 24],
            });
            filled = 0;
        }
        let d = days
            .last_mut()
            .filter(|d| (d.month, d.day) == (month, day) && hour == filled)
            .ok_or_else(|| {
                format!("{file} row {row}: each day's hours must run 0 to 23 in order")
            })?;
        d.t_k[hour] = t_c + 273.15;
        d.rh[hour] = rh / 100.0;
        filled += 1;
    }
    if days.is_empty() || filled != 24 {
        return Err(format!("{file}: needs whole days of 24 hourly rows"));
    }
    Ok(days)
}

fn parse_request(v: &JsonValue, dir: &Path, air: Air, rh: f64) -> Result<VentRequest, String> {
    let p = "operation.ventilation";
    let m = obj_of(v, p)?;
    let hp = format!("{p}.hoods");
    let mut hoods = SmallMap::new();
    for (id, e) in obj_of(req(m, "hoods", p)?, &hp)? {
        hoods.insert(id.clone(), parse_hood(e, &format!("{hp}.{id}"), air, rh)?);
    }
    if hoods.is_empty() {
        return Err(format!("{hp} must name at least one hood"));
    }
    let plant = if field(m, "climate").is_some() {
        let plant = parse_plant(m, dir, p)?;
        if plant.exhaust_fan.is_none()
            && let Some((id, _)) = hoods.iter().find(|(_, h)| h.fan.is_none())
        {
            return Err(format!(
                "{hp}.{id} needs exhaust_fan or {p}.fans.exhaust_static_pa and exhaust_efficiency"
            ));
        }
        Some(plant)
    } else {
        for key in ["tempering", "fans"] {
            if field(m, key).is_some() {
                return Err(format!("{p}.{key} needs {p}.climate"));
            }
        }
        None
    };
    Ok(VentRequest { air, hoods, plant })
}

// ---------------------------------------------------------------------------------------------
// Heat release from the operating month
// ---------------------------------------------------------------------------------------------

/// The kitchen air the plumes rise through and the exhaust leaves as.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Air {
    room_k: f64,
    p_pa: f64,
    /// Plume heat with the buoyancy flux of 1 kg/s of water vapour [W per kg/s].
    vapour_w_per_kg_s: f64,
    /// Dry air in a cubic metre of kitchen air [kg/m3].
    dry_air_kg_m3: f64,
    /// Specific heat of the dry air [J/(kg K)] and the boiling point of water at the site [K].
    cp_air_j_kg_k: f64,
    boil_k: f64,
}

pub(crate) fn psat_pa(t_k: f64) -> Result<f64, String> {
    saturation_vapor_pressure_moist_air_pa(t_k).map_err(|e| format!("saturation pressure: {e}"))
}

/// Boiling point of water at `p_pa` [K], by bisection on the saturation curve.
fn saturation_k(p_pa: f64) -> Result<f64, String> {
    let (mut lo, mut hi) = (273.16_f64, 473.15_f64);
    if !(psat_pa(lo)? < p_pa && psat_pa(hi)? > p_pa) {
        return Err(format!(
            "site pressure {p_pa} Pa has no boiling point in [{lo}, {hi}] K"
        ));
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if psat_pa(mid)? < p_pa {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

impl Air {
    fn new(room_k: f64, p_pa: f64, rh: f64) -> Result<Self, String> {
        let cp_air =
            HeskestadPlumeInputs::cooking_surface(0.0, 0.0, 1.0, 1.0, room_k).ambient_cp_j_kg_k;
        let boil_k = saturation_k(p_pa)?;
        let vapour_w_per_kg_s = cp_air * room_k * (M_AIR_KG_MOL / M_WATER_KG_MOL - 1.0)
            + CP_VAPOUR_J_KG_K * (boil_k - room_k);
        let air = evaluate_moist_air("kitchen", MoistAirState::new(room_k, rh), p_pa)
            .map_err(|e| format!("kitchen air: {e}"))?;
        Ok(Self {
            room_k,
            p_pa,
            vapour_w_per_kg_s,
            dry_air_kg_m3: air.density_kg_m3 / (1.0 + air.humidity_ratio_kg_kg_da),
            cp_air_j_kg_k: cp_air,
            boil_k,
        })
    }
}

/// One powered fixture's heat over the operating month's day types (run order).
#[derive(Clone, Debug, PartialEq)]
struct Source {
    basis: String,
    plume_w: Vec<Vec<f64>>,
    radiant_w: Vec<Vec<f64>>,
    vapour_kg_s: Vec<Vec<f64>>,
    on: Vec<Vec<bool>>,
    /// Mean plume, radiant and vapour at idle.
    idle: Option<(f64, f64, f64)>,
}

/// `Err` names what is missing (the hood is then not computed).
fn source(
    id: &str,
    month: &OperatingMonth,
    typed: &SmallMap<String, (f64, f64)>,
) -> Result<Source, String> {
    let modelled = month.schedule.models.contains_key(id);
    let mut s = Source {
        basis: String::new(),
        plume_w: Vec::new(),
        radiant_w: Vec::new(),
        vapour_kg_s: Vec::new(),
        on: Vec::new(),
        idle: None,
    };
    let (mut idle_sum, mut idle_n) = ((0.0, 0.0, 0.0), 0usize);
    let mut least_input: Option<f64> = None;
    let mut fractions = None;
    for run in &month.runs {
        let n = run.total_kw.len();
        match run.fixtures.iter().find(|f| f.fixture_id == id) {
            Some(f) if modelled => {
                let tr = f
                    .trace
                    .as_ref()
                    .ok_or_else(|| format!("{id}: its modelled day has no trace"))?;
                let u = f.units;
                let scaled = |series: &[f64]| series.iter().map(|w| w * u).collect::<Vec<_>>();
                s.plume_w.push(scaled(&tr.plume_w));
                s.radiant_w.push(scaled(&tr.radiant_w));
                s.vapour_kg_s.push(scaled(&tr.vapour_kg_s));
                s.on.push(tr.phase.iter().map(|p| *p != DayPhase::Off).collect());
                for (k, p) in tr.phase.iter().enumerate() {
                    if *p == DayPhase::Idle {
                        idle_sum.0 += tr.plume_w[k] * u;
                        idle_sum.1 += tr.radiant_w[k] * u;
                        idle_sum.2 += tr.vapour_kg_s[k] * u;
                        idle_n += 1;
                    }
                }
                s.basis.clone_from(&f.basis);
            }
            Some(f) => {
                let (pf, rf) = *typed.get(id).ok_or_else(|| {
                    format!(
                        "{id}: its typed duty needs operation.heat_release (plume_fraction, \
                         radiant_fraction)"
                    )
                })?;
                fractions = Some((pf, rf));
                let input: Vec<f64> = f
                    .electric_w
                    .iter()
                    .zip(&f.gas_w)
                    .map(|(e, g)| e + g)
                    .collect();
                for &w in &input {
                    if w > 0.0 {
                        least_input = Some(least_input.map_or(w, |l: f64| l.min(w)));
                    }
                }
                s.plume_w.push(input.iter().map(|w| w * pf).collect());
                s.radiant_w.push(input.iter().map(|w| w * rf).collect());
                s.vapour_kg_s.push(vec![0.0; n]);
                s.on.push(input.iter().map(|w| *w > 0.0).collect());
                s.basis.clone_from(&f.basis);
            }
            None => {
                s.plume_w.push(vec![0.0; n]);
                s.radiant_w.push(vec![0.0; n]);
                s.vapour_kg_s.push(vec![0.0; n]);
                s.on.push(vec![false; n]);
            }
        }
    }
    if s.basis.is_empty() {
        return Err(format!("{id}: no appliance model and no typed duty"));
    }
    s.idle = if modelled {
        (idle_n > 0).then(|| {
            let n = idle_n as f64;
            (idle_sum.0 / n, idle_sum.1 / n, idle_sum.2 / n)
        })
    } else {
        fractions.map(|(pf, rf)| {
            let w = least_input.unwrap_or(0.0);
            (w * pf, w * rf, 0.0)
        })
    };
    Ok(s)
}

/// What the report lists for each powered fixture under a hood.
#[derive(Clone, Debug, PartialEq)]
struct SourceRow {
    fixture_id: String,
    host: String,
    basis: String,
    peak_plume_w: f64,
    peak_radiant_w: f64,
    peak_vapour_g_s: f64,
    idle_plume_w: Option<f64>,
}

// ---------------------------------------------------------------------------------------------
// A hood line
// ---------------------------------------------------------------------------------------------

/// One floor fixture of a hood line, with its heat over the operating days.
#[derive(Clone, Debug, PartialEq)]
struct Unit {
    id: String,
    movable: bool,
    /// Extent along the hood and across it [mm].
    u: (f64, f64),
    v: (f64, f64),
    /// The front faces the low-`v` side.
    front_low: bool,
    /// Hydraulic diameter of the footprint and plume rise to the canopy lip [m].
    d_h_m: f64,
    rise_m: f64,
    /// Front overhang of the canopy over it [mm].
    front_overhang_mm: f64,
    /// Plume (vapour included) and radiant heat [W], per day type per step.
    qc: Vec<Vec<f64>>,
    qr: Vec<Vec<f64>>,
    on: Vec<Vec<bool>>,
    /// Plume and radiant heat at idle [W], when every source under it idles.
    idle: Option<(f64, f64)>,
}

/// A hood line ready to search.
#[derive(Clone, Debug, PartialEq)]
struct Line {
    hood_id: String,
    type_i: bool,
    island: bool,
    hood_u: (f64, f64),
    hood_v: (f64, f64),
    room_u: (f64, f64),
    room_v: (f64, f64),
    air: Air,
    crossdraft_m_s: f64,
    panel_now: f64,
    step_s: f64,
    day_types: Vec<String>,
    days_per_month: Vec<f64>,
    units: Vec<Unit>,
    apart: SmallSet<(usize, usize)>,
    exhaust_m3_s: f64,
    makeup_air_fraction: f64,
}

/// The reason a hood is skipped (listed under `not_computed`) or the run is refused.
enum Why {
    Skip(String),
    Fail(String),
}

impl From<String> for Why {
    fn from(e: String) -> Self {
        Self::Fail(e)
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_line(
    h: &HoodLine,
    (fixed, kept_apart): (&SmallSet<String>, &[(String, String)]),
    crossdraft_m_s: f64,
    panel_now: f64,
    month: &OperatingMonth,
    typed: &SmallMap<String, (f64, f64)>,
    site: &Site,
    air: Air,
) -> Result<(Line, Vec<SourceRow>), Why> {
    let [hx0, hy0, hx1, hy1] = h.rect;
    let along_x = hx1 - hx0 >= hy1 - hy0;
    let uv = |r: [f64; 4]| {
        if along_x {
            ((r[0], r[2]), (r[1], r[3]))
        } else {
            ((r[1], r[3]), (r[0], r[2]))
        }
    };
    let (hood_u, hood_v) = uv(h.rect);
    let (room_u, room_v) = uv(site.room);
    let n_days = month.runs.len();
    let mut missing = Vec::new();
    let mut rows = Vec::new();
    let mut units = Vec::new();
    for m in &h.members {
        let sources = sources_of(m, month, typed, &mut missing);
        if sources.is_empty() {
            // No heat rises from it: not part of the line; its space counts as a gap.
            continue;
        }
        let front_low = match (along_x, m.front) {
            (true, Side::YMin) | (false, Side::XMin) => true,
            (true, Side::YMax) | (false, Side::XMax) => false,
            _ => {
                return Err(Why::Skip(format!(
                    "{} faces along the hood, not out from it",
                    m.fixture_id
                )));
            }
        };
        let rise_m = (h.canopy_height_mm - m.height_mm) / 1_000.0;
        if rise_m <= 0.0 {
            return Err(Why::Fail(format!(
                "hood {}: canopy at {} mm is not above {} ({} mm tall)",
                h.hood_id, h.canopy_height_mm, m.fixture_id, m.height_mm
            )));
        }
        let (u, v) = uv(m.rect);
        let (w, d) = (
            (m.rect[2] - m.rect[0]) / 1_000.0,
            (m.rect[3] - m.rect[1]) / 1_000.0,
        );
        let steps: Vec<usize> = month.runs.iter().map(|r| r.total_kw.len()).collect();
        let mut qc: Vec<Vec<f64>> = steps.iter().map(|&n| vec![0.0; n]).collect();
        let mut qr = qc.clone();
        let mut on: Vec<Vec<bool>> = steps.iter().map(|&n| vec![false; n]).collect();
        let mut idle = Some((0.0, 0.0));
        for (id, s) in &sources {
            for day in 0..n_days {
                for k in 0..steps[day] {
                    qc[day][k] +=
                        s.plume_w[day][k].max(0.0) + s.vapour_kg_s[day][k] * air.vapour_w_per_kg_s;
                    qr[day][k] += s.radiant_w[day][k].max(0.0);
                    on[day][k] |= s.on[day][k];
                }
            }
            idle = match (idle, s.idle) {
                (Some((c, r)), Some((p, rad, vap))) => Some((
                    c + p.max(0.0) + vap * air.vapour_w_per_kg_s,
                    r + rad.max(0.0),
                )),
                _ => None,
            };
            let peak =
                |series: &[Vec<f64>]| series.iter().flatten().fold(0.0_f64, |a, &b| a.max(b));
            rows.push(SourceRow {
                fixture_id: id.clone(),
                host: m.fixture_id.clone(),
                basis: s.basis.clone(),
                peak_plume_w: peak(&s.plume_w),
                peak_radiant_w: peak(&s.radiant_w),
                peak_vapour_g_s: 1_000.0 * peak(&s.vapour_kg_s),
                idle_plume_w: s.idle.map(|i| i.0),
            });
        }
        units.push(Unit {
            id: m.fixture_id.clone(),
            movable: !fixed.contains(&m.fixture_id),
            u,
            v,
            front_low,
            d_h_m: 4.0 * w * d / (2.0 * (w + d)),
            rise_m,
            front_overhang_mm: if front_low {
                v.0 - hood_v.0
            } else {
                hood_v.1 - v.1
            },
            qc,
            qr,
            on,
            idle,
        });
    }
    if !missing.is_empty() {
        return Err(Why::Skip(missing.join("; ")));
    }
    if units.is_empty() {
        return Err(Why::Skip("no powered appliance under the hood".to_owned()));
    }
    for g in rows_of(&units) {
        if g.iter()
            .any(|&i| units[i].front_low != units[g[0]].front_low)
        {
            let ids: Vec<&str> = g.iter().map(|&i| units[i].id.as_str()).collect();
            return Err(Why::Skip(format!(
                "a row mixes appliances facing opposite ways: {}",
                ids.join(", ")
            )));
        }
    }
    let index = |id: &str| units.iter().position(|u| u.id == id);
    let mut apart = SmallSet::new();
    for (a, b) in kept_apart {
        if let (Some(i), Some(j)) = (index(a), index(b)) {
            apart.insert((i.min(j), i.max(j)));
        }
    }
    let line = Line {
        hood_id: h.hood_id.clone(),
        type_i: h.type_i,
        island: h.island,
        hood_u,
        hood_v,
        room_u,
        room_v,
        air,
        crossdraft_m_s,
        panel_now,
        step_s: month.schedule.step_s,
        day_types: month.runs.iter().map(|r| r.day_type.clone()).collect(),
        days_per_month: month.runs.iter().map(|r| r.days_per_month).collect(),
        units,
        apart,
        exhaust_m3_s: h.exhaust_cfm * CFM_TO_M3_S,
        makeup_air_fraction: h.makeup_air_fraction,
    };
    Ok((line, rows))
}

// ---------------------------------------------------------------------------------------------
// The capture model over a line
// ---------------------------------------------------------------------------------------------

/// A place in a row.
#[derive(Clone, Debug, PartialEq)]
struct Slot {
    row: usize,
    k: usize,
    last: bool,
    /// Its occupant now.
    unit: usize,
    /// Clear gap to the previous slot in the row [mm].
    gap_before_mm: f64,
    /// Widths of the slots before it in the row, as laid out now [mm].
    width_before_mm: f64,
    /// Its occupant cannot move.
    fixed: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct Row {
    start_u: f64,
    end_u: f64,
    back_closed: bool,
}

/// End-panel fraction and canopy of one search option.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Variant {
    panel: f64,
    canopy: Canopy,
}

/// A line's slots, windows and per-window heat.
struct Model<'a> {
    line: &'a Line,
    rows: Vec<Row>,
    slots: Vec<Slot>,
    /// Every 900 s window: (day type, last step).
    windows: Vec<(usize, usize)>,
    /// Mean plume and radiant heat over each window [W], per unit.
    wqc: Vec<Vec<f64>>,
    wqr: Vec<Vec<f64>>,
}

/// Rows of a line: units whose cross-hood extents overlap, each in along-hood order.
fn rows_of(units: &[Unit]) -> Vec<Vec<usize>> {
    let mut by_v: Vec<usize> = (0..units.len()).collect();
    sort_usize_by(&mut by_v, &mut |a, b| {
        units[a].v.0.total_cmp(&units[b].v.0).then(a.cmp(&b))
    });
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut reach = f64::NEG_INFINITY;
    for i in by_v {
        let v = units[i].v;
        match groups.last_mut() {
            Some(g) if v.0 < reach - TOL_MM => {
                g.push(i);
                reach = reach.max(v.1);
            }
            _ => {
                groups.push(vec![i]);
                reach = v.1;
            }
        }
    }
    for g in &mut groups {
        sort_usize_by(g, &mut |a, b| {
            units[a].u.0.total_cmp(&units[b].u.0).then(a.cmp(&b))
        });
    }
    groups
}

fn plume_inputs(line: &Line, u: &Unit, qc: f64, qr: f64) -> HeskestadPlumeInputs {
    HeskestadPlumeInputs::cooking_surface(
        qc.max(0.0),
        qr.max(0.0),
        u.d_h_m,
        u.rise_m,
        line.air.room_k,
    )
    .with_barometric_pressure_pa(line.air.p_pa)
}

fn plume(line: &Line, u: &Unit, qc: f64, qr: f64) -> Result<HeskestadPlumeState, String> {
    evaluate_heskestad_plume(plume_inputs(line, u, qc, qr))
        .map_err(|e| format!("hood {} plume over {}: {e}", line.hood_id, u.id))
}

impl<'a> Model<'a> {
    fn new(line: &'a Line) -> Result<Self, String> {
        let n_units = line.units.len();
        let mut rows = Vec::new();
        let mut slots = Vec::new();
        for (r, g) in rows_of(&line.units).iter().enumerate() {
            let front_low = line.units[g[0]].front_low;
            if g.iter().any(|&i| line.units[i].front_low != front_low) {
                return Err(format!(
                    "hood {}: a row mixes appliances facing opposite ways",
                    line.hood_id
                ));
            }
            let mut width_before = 0.0;
            for (k, &i) in g.iter().enumerate() {
                let u = &line.units[i];
                let gap = if k == 0 {
                    0.0
                } else {
                    (u.u.0 - line.units[g[k - 1]].u.1).max(0.0)
                };
                slots.push(Slot {
                    row: r,
                    k,
                    last: k + 1 == g.len(),
                    unit: i,
                    gap_before_mm: gap,
                    width_before_mm: width_before,
                    fixed: !u.movable,
                });
                width_before += u.u.1 - u.u.0;
            }
            rows.push(Row {
                start_u: line.units[g[0]].u.0,
                end_u: line.units[g[g.len() - 1]].u.1,
                back_closed: false,
            });
        }
        let mut windows = Vec::new();
        let n_days = line.day_types.len();
        let per = ((WINDOW_S / line.step_s).round() as usize).max(1);
        let mut wqc = vec![Vec::new(); n_units];
        let mut wqr = vec![Vec::new(); n_units];
        for day in 0..n_days {
            let n = line.units[0].qc[day].len();
            let prefix = |s: &[f64]| {
                let mut p = vec![0.0; s.len() + 1];
                for (k, x) in s.iter().enumerate() {
                    p[k + 1] = p[k] + x;
                }
                p
            };
            let sums: Vec<(Vec<f64>, Vec<f64>)> = line
                .units
                .iter()
                .map(|u| (prefix(&u.qc[day]), prefix(&u.qr[day])))
                .collect();
            for k in per.saturating_sub(1)..n {
                windows.push((day, k));
                let a = k + 1 - per;
                for (i, (pc, pr)) in sums.iter().enumerate() {
                    wqc[i].push((pc[k + 1] - pc[a]) / per as f64);
                    wqr[i].push((pr[k + 1] - pr[a]) / per as f64);
                }
            }
        }
        if windows.is_empty() {
            return Err(format!(
                "hood {}: the day is shorter than {WINDOW_S} s",
                line.hood_id
            ));
        }
        let mut model = Self {
            line,
            rows,
            slots,
            windows,
            wqc,
            wqr,
        };
        model.close_backs();
        Ok(model)
    }

    /// A row's back is closed by a wall canopy, a room wall, or a row standing back to back with
    /// it within the cook-line gap.
    fn close_backs(&mut self) {
        let line = self.line;
        let backs: Vec<(bool, f64)> = (0..self.rows.len())
            .map(|r| {
                let members: Vec<&Unit> = self
                    .slots
                    .iter()
                    .filter(|s| s.row == r)
                    .map(|s| &line.units[s.unit])
                    .collect();
                let front_low = members[0].front_low;
                let edge = if front_low {
                    members
                        .iter()
                        .map(|u| u.v.1)
                        .fold(f64::NEG_INFINITY, f64::max)
                } else {
                    members.iter().map(|u| u.v.0).fold(f64::INFINITY, f64::min)
                };
                (front_low, edge)
            })
            .collect();
        for r in 0..self.rows.len() {
            let (front_low, edge) = backs[r];
            let wall = if front_low {
                (line.room_v.1 - edge).abs() <= TOL_MM
            } else {
                (edge - line.room_v.0).abs() <= TOL_MM
            };
            let paired = (0..self.rows.len()).any(|o| {
                let (o_low, o_edge) = backs[o];
                let gap = if front_low {
                    o_edge - edge
                } else {
                    edge - o_edge
                };
                let overlap = self.rows[r].start_u.max(self.rows[o].start_u)
                    < self.rows[r].end_u.min(self.rows[o].end_u);
                o != r && o_low != front_low && overlap && gap >= -TOL_MM && gap <= LINE_GAP_MM
            });
            self.rows[r].back_closed = !line.island || wall || paired;
        }
    }

    /// Closure of the left or right side of slot `s` (every slot holds an appliance).
    fn closure(&self, s: usize, left: bool, panel: f64) -> f64 {
        let slot = &self.slots[s];
        let row = &self.rows[slot.row];
        let line = self.line;
        let end = if left { slot.k == 0 } else { slot.last };
        if end {
            let wall = if left {
                (row.start_u - line.room_u.0).abs() <= TOL_MM
            } else {
                (line.room_u.1 - row.end_u).abs() <= TOL_MM
            };
            return if wall { 1.0 } else { panel };
        }
        let gap = if left {
            slot.gap_before_mm
        } else {
            self.slots[s + 1].gap_before_mm
        };
        if gap <= LINE_GAP_MM { 1.0 } else { 0.0 }
    }

    /// Side enclosure and overhang [mm] of `unit` in slot `s` under variant `v`.
    fn place(&self, unit: usize, s: usize, v: Variant) -> (f64, f64) {
        let slot = &self.slots[s];
        let row = &self.rows[slot.row];
        let line = self.line;
        let (left, right) = (
            self.closure(s, true, v.panel),
            self.closure(s, false, v.panel),
        );
        let mut overhang = line.units[unit].front_overhang_mm + v.canopy.front_mm;
        if slot.k == 0 && left < 1.0 {
            overhang = overhang.min(row.start_u - (line.hood_u.0 - v.canopy.ends_mm));
        }
        if slot.last && right < 1.0 {
            overhang = overhang.min(line.hood_u.1 + v.canopy.ends_mm - row.end_u);
        }
        (0.5 * (left + right), overhang.max(0.0))
    }

    fn geometry(&self, unit: usize, spf: f64, overhang_mm: f64, v: Variant) -> HoodGeometry {
        let line = self.line;
        let w = (line.hood_u.1 - line.hood_u.0 + 2.0 * v.canopy.ends_mm) / 1_000.0;
        let d = (line.hood_v.1 - line.hood_v.0 + v.canopy.front_mm) / 1_000.0;
        let (cw, cd) = if w >= d { (w, d) } else { (d, w) };
        let rise = line.units[unit].rise_m;
        let o = overhang_mm / 1_000.0;
        if line.type_i {
            HoodGeometry::standard_type_i(rise, cw, cd, o, spf)
        } else {
            HoodGeometry::standard_type_ii(rise, cw, cd, o, spf)
        }
    }

    /// The `fs-airflow` capture solution of `unit` in slot `s` at heat `(qc, qr)` with
    /// `exhaust_m3_s` of exhaust given to it.
    fn solution(
        &self,
        unit: usize,
        s: usize,
        v: Variant,
        qc: f64,
        qr: f64,
        exhaust_m3_s: f64,
    ) -> Result<HoodCaptureSolution, String> {
        let line = self.line;
        let u = &line.units[unit];
        let (spf, overhang) = self.place(unit, s, v);
        let op = HoodOperatingPoint {
            exhaust_volume_flow_m3_s: exhaust_m3_s,
            mua_volume_flow_m3_s: 0.0,
            crossdraft_velocity_m_s: line.crossdraft_m_s,
            envelope_leakage_area_m2: None,
        };
        evaluate_hood_capture(
            plume_inputs(line, u, qc, qr),
            self.geometry(unit, spf, overhang, v),
            op,
        )
        .map_err(|e| format!("hood {} capture over {}: {e}", line.hood_id, u.id))
    }

    /// Capture flow [m3/s] (the plume-heat capture point, [`capture_point_pct`]) of `unit` in
    /// slot `s` at heat `(qc, qr)`, and the
    /// capture efficiency at `exhaust_m3_s` of exhaust given to it.
    fn capture(
        &self,
        unit: usize,
        s: usize,
        v: Variant,
        qc: f64,
        qr: f64,
        exhaust_m3_s: f64,
    ) -> Result<(f64, f64), String> {
        let sol = self.solution(unit, s, v, qc, qr, exhaust_m3_s)?;
        Ok((
            sol.required_exhaust_volume_flow_m3_s,
            sol.capture_efficiency,
        ))
    }

    fn required(&self, unit: usize, s: usize, v: Variant, w: usize) -> Result<f64, String> {
        Ok(self
            .capture(unit, s, v, self.wqc[unit][w], self.wqr[unit][w], 0.0)?
            .0)
    }

    /// Windows no other window dominates in every unit's plume flow and cross-draft term; the
    /// worst window of any arrangement is among them.
    fn kept_windows(&self) -> Result<Vec<usize>, String> {
        let line = self.line;
        let mut keys: Vec<(usize, Vec<f64>)> = Vec::with_capacity(self.windows.len());
        for w in 0..self.windows.len() {
            let mut key = Vec::new();
            for (i, u) in line.units.iter().enumerate() {
                let p = plume(line, u, self.wqc[i][w], self.wqr[i][w])?;
                let c = p.centerline_velocity_m_s;
                key.push(p.volume_flow_m3_s);
                key.push(if c > 0.0 {
                    p.volume_flow_m3_s / (c * c)
                } else {
                    0.0
                });
            }
            keys.push((w, key));
        }
        sort_slice_by(&mut keys, |a, b| {
            let sa: f64 = a.1.iter().sum();
            let sb: f64 = b.1.iter().sum();
            sb.total_cmp(&sa).then(a.0.cmp(&b.0))
        });
        let mut kept: Vec<(usize, Vec<f64>)> = Vec::new();
        for (w, key) in keys {
            let dominated = kept
                .iter()
                .any(|(_, k)| k.iter().zip(&key).all(|(a, b)| a >= b));
            if !dominated {
                kept.push((w, key));
            }
        }
        let mut out: Vec<usize> = kept.into_iter().map(|(w, _)| w).collect();
        sort_usize_asc(&mut out);
        Ok(out)
    }

    /// Units each slot may take.
    fn candidates(&self) -> Vec<Vec<usize>> {
        self.slots
            .iter()
            .map(|slot| {
                if slot.fixed {
                    vec![slot.unit]
                } else {
                    self.slots
                        .iter()
                        .filter(|o| o.row == slot.row && !o.fixed)
                        .map(|o| o.unit)
                        .collect()
                }
            })
            .collect()
    }

    /// For each unit, the earlier unit it is interchangeable with (same row, both movable,
    /// identical footprint, plume geometry and heat).
    fn twins(&self) -> Vec<Option<usize>> {
        let units = &self.line.units;
        let row_of: Vec<usize> = {
            let mut r = vec![0; units.len()];
            for s in &self.slots {
                r[s.unit] = s.row;
            }
            r
        };
        (0..units.len())
            .map(|i| {
                (0..i).rev().find(|&j| {
                    let (a, b) = (&units[i], &units[j]);
                    a.movable
                        && b.movable
                        && row_of[i] == row_of[j]
                        && (a.u.1 - a.u.0 - (b.u.1 - b.u.0)).abs() < 1.0e-9
                        && a.d_h_m == b.d_h_m
                        && a.rise_m == b.rise_m
                        && a.front_overhang_mm == b.front_overhang_mm
                        && a.qc == b.qc
                        && a.qr == b.qr
                        && a.idle == b.idle
                })
            })
            .collect()
    }

    /// Hood capture [m3/s] of an arrangement in each window, and its worst window.
    fn over_windows(&self, assign: &[usize], v: Variant) -> Result<(f64, usize), String> {
        let mut worst = (f64::NEG_INFINITY, 0);
        for w in 0..self.windows.len() {
            let mut total = 0.0;
            for (s, &i) in assign.iter().enumerate() {
                total += self.required(i, s, v, w)?;
            }
            if total > worst.0 {
                worst = (total, w);
            }
        }
        Ok(worst)
    }

    /// Idle capture [m3/s] of an arrangement, when every unit has an idle.
    fn idle(&self, assign: &[usize], v: Variant) -> Result<Option<f64>, String> {
        let mut total = 0.0;
        for (s, &i) in assign.iter().enumerate() {
            match self.line.units[i].idle {
                Some((qc, qr)) => total += self.capture(i, s, v, qc, qr, 0.0)?.0,
                None => return Ok(None),
            }
        }
        Ok(Some(total))
    }

    /// Capture [m3/s] of an arrangement at every step of every day type.
    fn per_step(&self, assign: &[usize], v: Variant) -> Result<Vec<Vec<f64>>, String> {
        let line = self.line;
        (0..line.day_types.len())
            .map(|day| {
                (0..line.units[0].qc[day].len())
                    .map(|k| -> Result<f64, String> {
                        let mut total = 0.0;
                        for (s, &i) in assign.iter().enumerate() {
                            let u = &line.units[i];
                            total += self.capture(i, s, v, u.qc[day][k], u.qr[day][k], 0.0)?.0;
                        }
                        Ok(total)
                    })
                    .collect::<Result<Vec<f64>, String>>()
            })
            .collect()
    }

    /// Whether any appliance of the line is on at each step.
    fn running(&self) -> Vec<Vec<bool>> {
        let line = self.line;
        (0..line.day_types.len())
            .map(|day| {
                (0..line.units[0].qc[day].len())
                    .map(|k| line.units.iter().any(|u| u.on[day][k]))
                    .collect()
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// The search
// ---------------------------------------------------------------------------------------------

/// One searched arrangement: worst-window capture [m3/s], its variant and occupant per slot.
#[derive(Clone, Debug, PartialEq)]
struct Ranked {
    capture_m3_s: f64,
    variant: usize,
    assign: Vec<usize>,
}

struct Bnb<'a> {
    slots: &'a [Slot],
    widths: Vec<f64>,
    cand: Vec<Vec<usize>>,
    twin: Vec<Option<usize>>,
    apart: &'a SmallSet<(usize, usize)>,
    /// `cost[unit][slot][kept window]`; empty where the unit cannot take the slot.
    cost: Vec<Vec<Vec<f64>>>,
    /// `lb[unit][kept window]`: the unit's cheapest slot.
    lb: Vec<Vec<f64>>,
    variant: usize,
    best: &'a mut Vec<Ranked>,
    nodes: usize,
}

impl Bnb<'_> {
    fn pruned(&self, bound: f64) -> bool {
        self.best.len() == TOP_ARRANGEMENTS
            && self.best.last().is_some_and(|b| bound >= b.capture_m3_s)
    }

    fn offer(&mut self, value: f64, assign: &[usize]) {
        let same = |b: &Ranked| (b.capture_m3_s - value).abs() <= 1.0e-9 * value.abs().max(1.0e-12);
        if self.best.iter().any(same) {
            return;
        }
        let at = self
            .best
            .iter()
            .position(|b| b.capture_m3_s > value)
            .unwrap_or(self.best.len());
        self.best.insert(
            at,
            Ranked {
                capture_m3_s: value,
                variant: self.variant,
                assign: assign.to_vec(),
            },
        );
        self.best.truncate(TOP_ARRANGEMENTS);
    }

    fn run(&mut self, n_kept: usize) {
        let mut rem = vec![0.0; n_kept];
        let mut placed: SmallSet<usize> = SmallSet::new();
        for c in &self.cand {
            placed.extend(c.iter().copied());
        }
        for &i in &placed {
            for (r, l) in rem.iter_mut().zip(&self.lb[i]) {
                *r += l;
            }
        }
        let mut used = vec![false; self.widths.len()];
        let mut assign = Vec::with_capacity(self.slots.len());
        self.dfs(0, &mut assign, &mut used, &vec![0.0; n_kept], &mut rem, 0.0);
    }

    fn dfs(
        &mut self,
        s: usize,
        assign: &mut Vec<usize>,
        used: &mut [bool],
        partial: &[f64],
        rem: &mut [f64],
        width_before: f64,
    ) {
        self.nodes += 1;
        if s == self.slots.len() {
            let value = partial.iter().fold(0.0_f64, |a, &b| a.max(b));
            let snapshot = assign.clone();
            self.offer(value, &snapshot);
            return;
        }
        let (k, fixed, wanted) = {
            let slot = &self.slots[s];
            (slot.k, slot.fixed, slot.width_before_mm)
        };
        let wb = if k == 0 { 0.0 } else { width_before };
        if fixed && (wb - wanted).abs() > TOL_MM {
            return;
        }
        for c in 0..self.cand[s].len() {
            let i = self.cand[s][c];
            if used[i] || self.twin[i].is_some_and(|t| !used[t]) {
                continue;
            }
            if k > 0 {
                let prev = assign[s - 1];
                if self.apart.contains(&(prev.min(i), prev.max(i))) {
                    continue;
                }
            }
            let cost = &self.cost[i][s];
            let mut next = Vec::with_capacity(partial.len());
            let mut bound = 0.0_f64;
            for w in 0..partial.len() {
                let p = partial[w] + cost[w];
                next.push(p);
                bound = bound.max(p + rem[w] - self.lb[i][w]);
            }
            if self.pruned(bound) {
                continue;
            }
            for (r, l) in rem.iter_mut().zip(&self.lb[i]) {
                *r -= l;
            }
            used[i] = true;
            assign.push(i);
            self.dfs(s + 1, assign, used, &next, rem, wb + self.widths[i]);
            assign.pop();
            used[i] = false;
            for (r, l) in rem.iter_mut().zip(&self.lb[i]) {
                *r += l;
            }
        }
    }
}

/// The search's result for one hood.
struct Searched {
    variants: Vec<Variant>,
    ranked: Vec<Ranked>,
    kept_windows: usize,
    nodes: usize,
}

fn search(model: &Model<'_>, hr: &HoodRequest) -> Result<Searched, String> {
    let line = model.line;
    let mut panels = vec![line.panel_now];
    for &p in &hr.panels {
        if !panels.iter().any(|q| (q - p).abs() < 1.0e-12) {
            panels.push(p);
        }
    }
    let mut canopies = vec![NO_CHANGE];
    for &c in &hr.canopies {
        if !canopies.contains(&c) {
            canopies.push(c);
        }
    }
    let variants: Vec<Variant> = panels
        .iter()
        .flat_map(|&panel| {
            canopies
                .iter()
                .map(move |&canopy| Variant { panel, canopy })
        })
        .collect();
    let kept = model.kept_windows()?;
    let cand = model.candidates();
    let twin = model.twins();
    let widths: Vec<f64> = line.units.iter().map(|u| u.u.1 - u.u.0).collect();
    let mut ranked = Vec::new();
    let mut nodes = 0;
    for (vi, &v) in variants.iter().enumerate() {
        let n_units = line.units.len();
        let mut cost = vec![vec![Vec::new(); model.slots.len()]; n_units];
        let mut lb = vec![vec![f64::INFINITY; kept.len()]; n_units];
        for (s, c) in cand.iter().enumerate() {
            for &i in c {
                let row: Vec<f64> = kept
                    .iter()
                    .map(|&w| model.required(i, s, v, w))
                    .collect::<Result<_, _>>()?;
                for (l, x) in lb[i].iter_mut().zip(&row) {
                    *l = l.min(*x);
                }
                cost[i][s] = row;
            }
        }
        for l in lb.iter_mut().flatten() {
            if !l.is_finite() {
                *l = 0.0;
            }
        }
        let mut bnb = Bnb {
            slots: &model.slots,
            widths: widths.clone(),
            cand: cand.clone(),
            twin: twin.clone(),
            apart: &line.apart,
            cost,
            lb,
            variant: vi,
            best: &mut ranked,
            nodes: 0,
        };
        bnb.run(kept.len());
        nodes += bnb.nodes;
    }
    if ranked.is_empty() {
        return Err(format!(
            "hood {}: no arrangement keeps the fixed appliances in place and the kept-apart \
             pairs apart",
            line.hood_id
        ));
    }
    Ok(Searched {
        variants,
        ranked,
        kept_windows: kept.len(),
        nodes,
    })
}

// ---------------------------------------------------------------------------------------------
// Make-up air and fans
// ---------------------------------------------------------------------------------------------

/// Tempering [W] per m3/s of kitchen exhaust replaced by outdoor air at `(t_k, rh)`: heating,
/// cooling (thermal, before the plant's efficiency).
fn tempering_w_per_m3_s(plant: &Plant, air: Air, t_k: f64, rh: f64) -> Result<(f64, f64), String> {
    let p = air.p_pa;
    let moist = |side: &'static str, t: f64, rh: f64| {
        evaluate_moist_air(side, MoistAirState::new(t, rh.clamp(0.0, 1.0)), p)
            .map(|m| m.enthalpy_j_kg_dry_air)
            .map_err(|e| format!("{side} air: {e}"))
    };
    let pv = rh * psat_pa(t_k)?;
    let Some((ts, pvs)) = delivered(plant, t_k, pv)? else {
        return Ok((0.0, 0.0));
    };
    let h_out = moist("outdoor", t_k, rh)?;
    let h_supply = moist("supply", ts, pvs / psat_pa(ts)?)?;
    Ok(if ts > t_k {
        (air.dry_air_kg_m3 * (h_supply - h_out).max(0.0), 0.0)
    } else {
        (0.0, air.dry_air_kg_m3 * (h_out - h_supply).max(0.0))
    })
}

/// What the plant makes of outdoor air at `t_k` with vapour pressure `pv_pa`: heated to the
/// heating set point (same moisture), or cooled to the cooling set point and dried to its
/// humidity cap; `None` lets it through untouched between the set points.
fn delivered(plant: &Plant, t_k: f64, pv_pa: f64) -> Result<Option<(f64, f64)>, String> {
    if let Some(h) = plant.heating
        && t_k < h.setpoint_k
    {
        return Ok(Some((h.setpoint_k, pv_pa)));
    }
    if let Some(c) = plant.cooling
        && t_k > c.setpoint_k
    {
        return Ok(Some((
            c.setpoint_k,
            pv_pa.min(c.max_rh * psat_pa(c.setpoint_k)?),
        )));
    }
    Ok(None)
}

/// The make-up air over the climate file's hottest day (highest hourly dry bulb; the first such
/// day on a tie): the outdoor air and what the plant delivers each hour.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MakeupDay {
    pub(crate) file: String,
    pub(crate) month: u32,
    pub(crate) day: u32,
    pub(crate) outdoor_k: [f64; 24],
    pub(crate) supply_k: [f64; 24],
    pub(crate) supply_pv_pa: [f64; 24],
}

/// `operation.ventilation`'s plant on its hottest climate day; `None` without a climate file.
///
/// # Errors
/// The ventilation block, its climate file or its tempering does not parse.
pub(crate) fn makeup_day(
    operation: Option<&JsonValue>,
    dir: &Path,
) -> Result<Option<MakeupDay>, String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Ok(None);
    };
    let Some(v) = field(op, "ventilation") else {
        return Ok(None);
    };
    let p = "operation.ventilation";
    let m = obj_of(v, p)?;
    if field(m, "climate").is_none() {
        return Ok(None);
    }
    let plant = parse_plant(m, dir, p)?;
    let peak = |d: &ClimateDay| d.t_k.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut hottest = plant
        .days
        .first()
        .ok_or_else(|| format!("{}: no days", plant.file))?;
    for d in &plant.days {
        if peak(d) > peak(hottest) {
            hottest = d;
        }
    }
    let mut out = MakeupDay {
        file: plant.file.clone(),
        month: hottest.month,
        day: hottest.day,
        outdoor_k: hottest.t_k,
        supply_k: hottest.t_k,
        supply_pv_pa: [0.0; 24],
    };
    for h in 0..24 {
        let t = hottest.t_k[h];
        let pv = hottest.rh[h] * psat_pa(t)?;
        (out.supply_k[h], out.supply_pv_pa[h]) = delivered(&plant, t, pv)?.unwrap_or((t, pv));
    }
    Ok(Some(out))
}

/// A scenario's exhaust over one day type, by hour.
#[derive(Clone, Debug, PartialEq)]
struct Hourly {
    /// Mean flow [m3/s] and mean cube of flow [m9/s3] over each hour.
    mean: [f64; 24],
    cube: [f64; 24],
    running_s: f64,
}

fn hourly(flow: &[f64], step_s: f64) -> Hourly {
    let per_hour = ((3_600.0 / step_s).round() as usize).max(1);
    let mut h = Hourly {
        mean: [0.0; 24],
        cube: [0.0; 24],
        running_s: 0.0,
    };
    for (k, &v) in flow.iter().enumerate() {
        let hour = (k / per_hour).min(23);
        h.mean[hour] += v / per_hour as f64;
        h.cube[hour] += v * v * v / per_hour as f64;
        if v > 0.0 {
            h.running_s += step_s;
        }
    }
    h
}

/// One day's tempering and fan cost: heating, cooling, fans [currency].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Cost {
    heating: f64,
    cooling: f64,
    fans: f64,
}

impl Cost {
    fn total(self) -> f64 {
        self.heating + self.cooling + self.fans
    }

    fn add(&mut self, o: Self, weight: f64) {
        self.heating += weight * o.heating;
        self.cooling += weight * o.cooling;
        self.fans += weight * o.fans;
    }
}

/// `tempering[h]` is [`tempering_w_per_m3_s`] for hour `h` of the climate day.
fn day_cost(
    plant: &Plant,
    tariff: &Tariff,
    day_type: &str,
    h: &Hourly,
    tempering: &[(f64, f64); 24],
    cube_coef: f64,
) -> Cost {
    let (mut fan_kw, mut cool_kw, mut heat_kw) = ([0.0; 24], [0.0; 24], [0.0; 24]);
    let mut therms = 0.0;
    for hour in 0..24 {
        let (heat_w, cool_w) = (
            h.mean[hour] * tempering[hour].0,
            h.mean[hour] * tempering[hour].1,
        );
        if let Some(heating) = plant.heating {
            let input_w = heat_w / heating.efficiency;
            if heating.gas {
                therms += input_w * 3_600.0 / THERM_J;
            } else {
                heat_kw[hour] = input_w / 1_000.0;
            }
        }
        if let Some(c) = plant.cooling {
            cool_kw[hour] = cool_w / c.cop / 1_000.0;
        }
        fan_kw[hour] = cube_coef * h.cube[hour] / 1_000.0;
    }
    Cost {
        heating: tariff.energy_cost(day_type, &heat_kw, 3_600.0) + therms * tariff.gas_per_therm,
        cooling: tariff.energy_cost(day_type, &cool_kw, 3_600.0),
        fans: tariff.energy_cost(day_type, &fan_kw, 3_600.0),
    }
}

/// A month of the climate file priced for every scenario.
#[derive(Clone, Debug, PartialEq)]
struct MonthCost {
    month: u32,
    climate_days: usize,
    /// Per scenario: cfm-hours exhausted and the month's cost.
    rows: Vec<(f64, Cost)>,
}

/// Exhaust flows per scenario (per day type per step [m3/s]) priced month by month.
fn price(
    line: &Line,
    plant: &Plant,
    tariff: &Tariff,
    flows: &[Vec<Vec<f64>>],
    fan: Option<ExhaustFan>,
    rated_m3_s: f64,
) -> Result<Vec<MonthCost>, String> {
    // The supply fan is rated at the assembly flow, even with a loaded exhaust filter.
    let rated_w_per_cube =
        |f: Fan, share: f64| f.static_pa * share / (rated_m3_s * rated_m3_s * f.efficiency);
    let mut cube_coef = match fan {
        Some(f) => f.state.electrical_power_w / (f.room_m3_s * f.room_m3_s * f.room_m3_s),
        None => rated_w_per_cube(plant.exhaust_fan.ok_or("missing exhaust fan")?, 1.0),
    };
    if let Some(f) = plant.supply_fan {
        cube_coef += rated_w_per_cube(f, line.makeup_air_fraction);
    }
    if !cube_coef.is_finite() || cube_coef <= 0.0 || rated_m3_s <= 0.0 {
        return Err(format!(
            "hood {} needs a positive rated exhaust_cfm for fan pricing",
            line.hood_id
        ));
    }
    let air = line.air;
    let hours: Vec<Vec<Hourly>> = flows
        .iter()
        .map(|days| days.iter().map(|f| hourly(f, line.step_s)).collect())
        .collect();
    let mut months: SmallMap<u32, Vec<&ClimateDay>> = SmallMap::new();
    for d in &plant.days {
        months.entry(d.month).or_default().push(d);
    }
    let mut out = Vec::new();
    for (month, days) in months {
        let mut rows = vec![(0.0, Cost::default()); flows.len()];
        for d in &days {
            let mut tempering = [(0.0, 0.0); 24];
            for (hour, t) in tempering.iter_mut().enumerate() {
                *t = tempering_w_per_m3_s(plant, air, d.t_k[hour], d.rh[hour])?;
            }
            for (sc, per_day) in hours.iter().enumerate() {
                for (day, h) in per_day.iter().enumerate() {
                    let c = day_cost(
                        plant,
                        tariff,
                        &line.day_types[day],
                        h,
                        &tempering,
                        cube_coef,
                    );
                    rows[sc]
                        .1
                        .add(c, line.days_per_month[day] / days.len() as f64);
                }
            }
        }
        for (sc, per_day) in hours.iter().enumerate() {
            rows[sc].0 = per_day
                .iter()
                .zip(&line.days_per_month)
                .map(|(h, dpm)| dpm * h.mean.iter().sum::<f64>() / CFM_TO_M3_S)
                .sum();
        }
        out.push(MonthCost {
            month,
            climate_days: days.len(),
            rows,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------------------------

fn cfm(m3_s: f64) -> JsonValue {
    num(round3(m3_s / CFM_TO_M3_S))
}

fn opt_cfm(m3_s: Option<f64>) -> JsonValue {
    m3_s.map_or(JsonValue::Null, cfm)
}

fn rows_json(model: &Model<'_>, assign: &[usize]) -> JsonValue {
    let mut rows: Vec<Vec<JsonValue>> = vec![Vec::new(); model.rows.len()];
    for (s, &i) in assign.iter().enumerate() {
        rows[model.slots[s].row].push(text(&model.line.units[i].id));
    }
    JsonValue::Array(rows.into_iter().map(JsonValue::Array).collect())
}

fn variant_fields(v: Variant) -> Vec<(&'static str, JsonValue)> {
    vec![
        ("end_panel_fraction", num(v.panel)),
        ("canopy_front_mm", num(round3(v.canopy.front_mm))),
        ("canopy_ends_mm", num(round3(v.canopy.ends_mm))),
    ]
}

/// An arrangement in full: its worst window, idle, floor, recommended rate and each slot.
struct Full {
    json: JsonValue,
    capture_m3_s: f64,
    idle_m3_s: Option<f64>,
    recommended_m3_s: f64,
}

fn full(model: &Model<'_>, assign: &[usize], v: Variant, floor: &Floor) -> Result<Full, String> {
    let line = model.line;
    let (capture, worst) = model.over_windows(assign, v)?;
    let idle = model.idle(assign, v)?;
    let length_mm = line.hood_u.1 - line.hood_u.0 + 2.0 * v.canopy.ends_mm;
    let floor_m3_s = floor.cfm(length_mm) * CFM_TO_M3_S;
    let recommended = capture.max(floor_m3_s);
    let (day, k) = model.windows[worst];
    let end_s = (k + 1) as f64 * line.step_s;
    let mut efficiency = 1.0;
    let mut slots = Vec::new();
    for (s, &i) in assign.iter().enumerate() {
        let need = model.required(i, s, v, worst)?;
        if need > 0.0 && capture > 0.0 {
            let given = line.exhaust_m3_s * need / capture;
            efficiency = model
                .capture(i, s, v, model.wqc[i][worst], model.wqr[i][worst], given)?
                .1;
        }
        let (spf, overhang) = model.place(i, s, v);
        slots.push(object(vec![
            ("fixture_id", text(&line.units[i].id)),
            ("row", num(model.slots[s].row as f64)),
            ("slot", num(model.slots[s].k as f64)),
            ("side_enclosure", num(round3(spf))),
            ("overhang_mm", num(round3(overhang))),
            ("capture_cfm", cfm(need)),
        ]));
    }
    let mut pairs = vec![("rows", rows_json(model, assign))];
    pairs.extend(variant_fields(v));
    pairs.extend([
        ("capture_cfm", cfm(capture)),
        (
            "worst_window",
            object(vec![
                ("day_type", text(&line.day_types[day])),
                ("end", text(&clock(end_s))),
                ("end_s", num(end_s)),
            ]),
        ),
        ("idle_capture_cfm", opt_cfm(idle)),
        ("code_floor_cfm", cfm(floor_m3_s)),
        ("recommended_cfm", cfm(recommended)),
        ("capture_efficiency_at_installed", num(round3(efficiency))),
        ("appliances", JsonValue::Array(slots)),
    ]);
    Ok(Full {
        json: object(pairs),
        capture_m3_s: capture,
        idle_m3_s: idle,
        recommended_m3_s: recommended,
    })
}

#[allow(clippy::too_many_lines)]
fn hood_json(
    line: &Line,
    envelope_point: &EnvelopePoint,
    rated_m3_s: f64,
    hr: &HoodRequest,
    sources: &[SourceRow],
    plant: Option<&Plant>,
    tariff: Option<&Tariff>,
    not_computed: &mut Vec<String>,
) -> Result<JsonValue, String> {
    let model = Model::new(line)?;
    let searched = search(&model, hr)?;
    let now = Variant {
        panel: line.panel_now,
        canopy: NO_CHANGE,
    };
    let current_assign: Vec<usize> = model.slots.iter().map(|s| s.unit).collect();
    let current = full(&model, &current_assign, now, &hr.floor)?;
    let top = &searched.ranked[0];
    let best_v = searched.variants[top.variant];
    let best = full(&model, &top.assign, best_v, &hr.floor)?;
    let arrangements: Vec<JsonValue> = searched
        .ranked
        .iter()
        .enumerate()
        .map(|(rank, r)| {
            let v = searched.variants[r.variant];
            let length_mm = line.hood_u.1 - line.hood_u.0 + 2.0 * v.canopy.ends_mm;
            let floor_m3_s = hr.floor.cfm(length_mm) * CFM_TO_M3_S;
            let mut pairs = vec![
                ("rank", num((rank + 1) as f64)),
                ("rows", rows_json(&model, &r.assign)),
            ];
            pairs.extend(variant_fields(v));
            pairs.extend([
                ("capture_cfm", cfm(r.capture_m3_s)),
                ("code_floor_cfm", cfm(floor_m3_s)),
                ("recommended_cfm", cfm(r.capture_m3_s.max(floor_m3_s))),
            ]);
            object(pairs)
        })
        .collect();
    let floor_above_capture = best.capture_m3_s < best.recommended_m3_s;
    let back_panel_rows: Vec<usize> = (0..model.rows.len())
        .filter(|&r| !model.rows[r].back_closed)
        .collect();
    let installed_below_capture = line.exhaust_m3_s < current.capture_m3_s;
    let source_rows: Vec<JsonValue> = sources
        .iter()
        .map(|s| {
            object(vec![
                ("fixture_id", text(&s.fixture_id)),
                ("under", text(&s.host)),
                ("basis", text(&s.basis)),
                ("peak_plume_w", num(round3(s.peak_plume_w))),
                ("peak_radiant_w", num(round3(s.peak_radiant_w))),
                ("peak_vapour_g_s", num(round3(s.peak_vapour_g_s))),
                (
                    "idle_plume_w",
                    s.idle_plume_w.map_or(JsonValue::Null, |w| num(round3(w))),
                ),
            ])
        })
        .collect();
    let mut pairs = vec![
        ("hood_id", text(&line.hood_id)),
        ("computed", JsonValue::Bool(true)),
        (
            "basis",
            if hr.fan.is_some() {
                text("ungraded")
            } else {
                text(&basis_capture_at(std::slice::from_ref(envelope_point)))
            },
        ),
        ("installed_exhaust_cfm", cfm(line.exhaust_m3_s)),
        ("code_floor_kind", text(hr.floor.kind())),
        ("code_floor_basis", text(hr.floor.basis())),
        ("current", current.json),
        ("best", best.json),
        ("arrangements", JsonValue::Array(arrangements)),
        (
            "capture_below_code_floor",
            JsonValue::Bool(floor_above_capture),
        ),
        (
            "installed_below_capture",
            JsonValue::Bool(installed_below_capture),
        ),
        (
            "back_panel_rows",
            JsonValue::Array(back_panel_rows.iter().map(|&r| num(r as f64)).collect()),
        ),
        ("sources", JsonValue::Array(source_rows)),
        (
            "search",
            object(vec![
                ("variants", num(searched.variants.len() as f64)),
                ("windows", num(model.windows.len() as f64)),
                ("kept_windows", num(searched.kept_windows as f64)),
                ("nodes", num(searched.nodes as f64)),
            ]),
        ),
    ];
    if let Some(fan) = hr.fan {
        pairs.push((
            "fan_below_requirement",
            JsonValue::Bool(fan.room_m3_s < current.recommended_m3_s),
        ));
        let needs = (current.recommended_m3_s, best.recommended_m3_s);
        pairs.push(("exhaust_fan", fan.json(rated_m3_s, Some(needs))));
    }
    if floor_above_capture {
        pairs.push((
            "floor_note",
            text(&format!(
                "physics captures the best arrangement at {:.0} cfm, under the {} floor of {:.0} \
                 cfm; the saving needs a listed hood or a different duty class",
                best.capture_m3_s / CFM_TO_M3_S,
                hr.floor.kind(),
                best.recommended_m3_s / CFM_TO_M3_S
            )),
        ));
    }
    if !back_panel_rows.is_empty() {
        let rows: Vec<String> = back_panel_rows.iter().map(usize::to_string).collect();
        not_computed.push(format!(
            "ventilation[{}].open_back: capture with an open back under an island canopy is not \
             modelled; the rates hold with a back panel on rows {}",
            line.hood_id,
            rows.join(", ")
        ));
    }
    if current.idle_m3_s.is_none() || best.idle_m3_s.is_none() {
        not_computed.push(format!(
            "ventilation[{}].idle_capture: an appliance under the hood never idles in the schedule",
            line.hood_id
        ));
    }
    // Demand control on the best arrangement.
    let deliver = |q| hr.fan.map_or(q, |fan| fan.deliver(q));
    let dckv = match (hr.dckv_min_cfm, best.idle_m3_s) {
        (Some(min_cfm), Some(idle)) => {
            let floor = idle.max(min_cfm * CFM_TO_M3_S);
            let need = model.per_step(&top.assign, best_v)?;
            let running = model.running();
            let flow: Vec<Vec<f64>> = need
                .iter()
                .zip(&running)
                .map(|(n, r)| {
                    n.iter()
                        .zip(r)
                        .map(|(&q, &on)| {
                            if on {
                                deliver(q.clamp(floor, best.recommended_m3_s.max(floor)))
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect();
            Some((floor, idle, min_cfm, flow))
        }
        (None, _) => {
            not_computed.push(format!(
                "ventilation[{}].dckv: needs operation.ventilation.hoods.{}.dckv.listing_min_cfm",
                line.hood_id, line.hood_id
            ));
            None
        }
        (Some(_), None) => None,
    };
    if let Some((floor, idle, min_cfm, flow)) = &dckv {
        let running: Vec<f64> = flow
            .iter()
            .flatten()
            .copied()
            .filter(|q| *q > 0.0)
            .collect();
        let least = running.iter().copied().fold(f64::INFINITY, f64::min);
        let mean = running.iter().sum::<f64>() / running.len().max(1) as f64;
        let mut control = vec![
            ("idle_capture_cfm", cfm(*idle)),
            ("listing_min_cfm", num(*min_cfm)),
            ("floor_cfm", cfm(*floor)),
            ("design_cfm", cfm(best.recommended_m3_s.max(*floor))),
            (
                "least_running_cfm",
                cfm(if least.is_finite() { least } else { 0.0 }),
            ),
            ("mean_running_cfm", cfm(mean)),
        ];
        if let Some(fan) = hr.fan {
            let meets = fan.room_m3_s >= best.recommended_m3_s.max(*floor);
            control.push(("meets_design", JsonValue::Bool(meets)));
            pairs.push(("fan_below_dckv_requirement", JsonValue::Bool(!meets)));
        }
        pairs.push(("dckv", object(control)));
    }
    if let (Some(plant), Some(tariff)) = (plant, tariff) {
        let model_running = model.running();
        let constant = |q: f64| -> Vec<Vec<f64>> {
            let q = deliver(q);
            model_running
                .iter()
                .map(|r| r.iter().map(|&on| if on { q } else { 0.0 }).collect())
                .collect()
        };
        let mut names: Vec<&str> = SCENARIOS[..3].to_vec();
        let mut flows = vec![
            constant(line.exhaust_m3_s),
            constant(current.recommended_m3_s),
            constant(best.recommended_m3_s),
        ];
        let mut required = [
            current.recommended_m3_s,
            current.recommended_m3_s,
            best.recommended_m3_s,
            best.recommended_m3_s,
        ];
        if let Some((floor, _, _, flow)) = dckv {
            required[3] = best.recommended_m3_s.max(floor);
            names.push(SCENARIOS[3]);
            flows.push(flow);
        }
        let design = [
            Some(line.exhaust_m3_s),
            Some(current.recommended_m3_s),
            Some(best.recommended_m3_s),
            None,
        ];
        let months = price(line, plant, tariff, &flows, hr.fan, rated_m3_s)?;
        let covered = months.len();
        if covered < 12 {
            not_computed.push(format!(
                "ventilation[{}].annual: the climate file covers {covered} of 12 months; monthly \
                 costs only",
                line.hood_id
            ));
        }
        let money = |x: f64| num((x * 100.0).round() / 100.0);
        let scenario_json =
            |name: &str, cfm_h: f64, c: Cost, extra: Vec<(&'static str, JsonValue)>| {
                let mut p = vec![("scenario", text(name))];
                p.extend(extra);
                p.extend([
                    ("cfm_h", num(round3(cfm_h))),
                    ("heating", money(c.heating)),
                    ("cooling", money(c.cooling)),
                    ("fans", money(c.fans)),
                    ("total", money(c.total())),
                ]);
                object(p)
            };
        let month_rows: Vec<JsonValue> = months
            .iter()
            .map(|m| {
                object(vec![
                    ("month", num(f64::from(m.month))),
                    ("climate_days", num(m.climate_days as f64)),
                    (
                        "scenarios",
                        JsonValue::Array(
                            names
                                .iter()
                                .zip(&m.rows)
                                .map(|(n, (cfm_h, c))| scenario_json(n, *cfm_h, *c, Vec::new()))
                                .collect(),
                        ),
                    ),
                ])
            })
            .collect();
        let annual: Vec<JsonValue> = names
            .iter()
            .enumerate()
            .map(|(sc, n)| {
                let mut c = Cost::default();
                let mut cfm_h = 0.0;
                for m in &months {
                    c.add(m.rows[sc].1, 1.0);
                    cfm_h += m.rows[sc].0;
                }
                let running_h: f64 = flows[sc]
                    .iter()
                    .zip(&line.days_per_month)
                    .map(|(f, dpm)| dpm * hourly(f, line.step_s).running_s / 3_600.0)
                    .sum();
                let mut extra = vec![
                    ("design_cfm", design[sc].map_or(JsonValue::Null, cfm)),
                    ("running_h_per_month", num(round3(running_h))),
                ];
                if let Some(fan) = hr.fan {
                    extra.push(("required_cfm", cfm(required[sc])));
                    extra.push((
                        "meets_design",
                        JsonValue::Bool(fan.room_m3_s >= required[sc]),
                    ));
                    extra.push((
                        "delivered_cfm",
                        design[sc].map_or_else(
                            || {
                                num(if running_h > 0.0 {
                                    round3(cfm_h / (running_h * covered as f64))
                                } else {
                                    0.0
                                })
                            },
                            |q| cfm(deliver(q)),
                        ),
                    ));
                }
                if covered == 12 {
                    scenario_json(n, cfm_h, c, extra)
                } else {
                    let mut p = vec![("scenario", text(n))];
                    p.extend(extra);
                    p.extend([
                        ("cfm_h", JsonValue::Null),
                        ("heating", JsonValue::Null),
                        ("cooling", JsonValue::Null),
                        ("fans", JsonValue::Null),
                        ("total", JsonValue::Null),
                    ]);
                    object(p)
                }
            })
            .collect();
        pairs.push((
            "annual",
            object(vec![
                ("basis", text(BASIS_COST)),
                ("currency", text(&tariff.currency)),
                ("climate_file", text(&plant.file)),
                ("climate_days", num(plant.days.len() as f64)),
                ("months_covered", num(covered as f64)),
                ("scenarios", JsonValue::Array(annual)),
                ("months", JsonValue::Array(month_rows)),
            ]),
        ));
    }
    Ok(object(pairs))
}

// ---------------------------------------------------------------------------------------------
// A hood test rig
// ---------------------------------------------------------------------------------------------

/// One appliance centred under a wall canopy in a hood test lab (ASTM F1704), steady at one
/// heat release. Its capture flow is the hood line's, computed by the same line model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoodRig {
    /// Canopy width along the wall [mm].
    pub canopy_w_mm: f64,
    /// Canopy depth out from the wall [mm].
    pub canopy_d_mm: f64,
    /// Canopy lower edge above the floor [mm].
    pub canopy_height_mm: f64,
    /// Appliance footprint width along the canopy [mm].
    pub appliance_w_mm: f64,
    /// Appliance footprint depth [mm].
    pub appliance_d_mm: f64,
    /// Width of the heated cooking surface the plume rises from (a plate or a grate) [mm]: it
    /// sets the plume's hydraulic diameter. The footprint keeps the fit and the overhangs.
    pub source_w_mm: f64,
    /// Depth of the heated cooking surface [mm].
    pub source_d_mm: f64,
    /// Cooking surface above the floor [mm].
    pub cook_height_mm: f64,
    /// The appliance's front set back behind the canopy's front lip [mm].
    pub setback_mm: f64,
    /// End-panel fraction (0: open ends).
    pub side_panel_fraction: f64,
    /// Cross-draft at the canopy [m/s].
    pub crossdraft_m_s: f64,
    /// Heat the plume carries up [W].
    pub plume_w: f64,
    /// Heat radiated to the room [W].
    pub radiant_w: f64,
    /// Lab air temperature [K].
    pub room_k: f64,
    /// Lab air pressure [Pa].
    pub pressure_pa: f64,
}

/// What the line model computes for a [`HoodRig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigCapture {
    /// Capture flow (the plume-heat capture point, [`capture_point_pct`]) at the plume's bulk
    /// temperature [m3/s]. Not a capture-and-containment (no-spill) rate.
    pub required_m3_s: f64,
    /// The same mass flow as standard air ([`STANDARD_AIR_KG_M3`]) [m3/s]: a test's scfm.
    pub required_standard_m3_s: f64,
    /// Plume mass flow at the canopy lip [kg/s].
    pub plume_mass_flow_kg_s: f64,
    /// Plume bulk temperature rise at the canopy lip [K].
    pub plume_rise_k: f64,
    /// Side enclosure of the appliance's place (0 open, 1 closed both sides).
    pub side_enclosure: f64,
    /// Overhang the capture flow uses: the least of the front lip and the open ends [mm].
    pub overhang_mm: f64,
    /// Hydraulic diameter of the heated cooking surface [m].
    pub hydraulic_diameter_m: f64,
    /// Plume rise from the cooking surface to the canopy lip [m].
    pub rise_m: f64,
    /// Geometry factor on the plume flow.
    pub geometry_factor: f64,
    /// Cross-draft factor on the plume flow.
    pub crossdraft_factor: f64,
    /// `|captured + spilled + radiated - (plume + radiant)| / (plume + radiant)` at the capture
    /// flow: the heat split's conservation defect.
    pub energy_residual_rel: f64,
}

/// The capture flow of one appliance in a hood test rig, through the hood-line model a
/// `kitchen-run` hood goes through (its place in a one-appliance row, the canopy's end and front
/// overhang), with one difference (frankensim-jm0o9.1.8, scope b): the rig's plume rises over
/// the heated cooking surface, as the test sets the appliance up, where `kitchen-run`'s rises
/// over the footprint, since kitchen fixtures carry footprints only (a larger plume flow, so the
/// product's figure errs toward more exhaust). Give the footprint as the source to reproduce the
/// product path.
///
/// # Errors
/// A rig that does not fit (the appliance wider than the canopy, deeper than its set-back
/// allows, or not below the lip; a heated surface larger than the footprint), or a plume or
/// capture model refusal.
pub fn rig_capture(rig: &HoodRig) -> Result<RigCapture, String> {
    let inputs = [
        rig.canopy_w_mm,
        rig.canopy_d_mm,
        rig.canopy_height_mm,
        rig.appliance_w_mm,
        rig.appliance_d_mm,
        rig.source_w_mm,
        rig.source_d_mm,
        rig.cook_height_mm,
        rig.setback_mm,
        rig.side_panel_fraction,
        rig.crossdraft_m_s,
        rig.plume_w,
        rig.radiant_w,
        rig.room_k,
        rig.pressure_pa,
    ];
    if inputs.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(format!("hood rig inputs must be finite and >= 0: {rig:?}"));
    }
    if rig.appliance_w_mm <= 0.0 || rig.appliance_w_mm > rig.canopy_w_mm {
        return Err("the rig's appliance must fit along the canopy".to_owned());
    }
    if rig.appliance_d_mm <= 0.0 || rig.setback_mm + rig.appliance_d_mm > rig.canopy_d_mm {
        return Err("the rig's appliance must fit under the canopy behind its set-back".to_owned());
    }
    if rig.source_w_mm <= 0.0
        || rig.source_d_mm <= 0.0
        || rig.source_w_mm > rig.appliance_w_mm
        || rig.source_d_mm > rig.appliance_d_mm
    {
        return Err("the rig's heated surface must lie within its footprint".to_owned());
    }
    if rig.side_panel_fraction > 1.0 {
        return Err("the rig's side-panel fraction must be in [0, 1]".to_owned());
    }
    let rise_m = (rig.canopy_height_mm - rig.cook_height_mm) / 1_000.0;
    if rise_m <= 0.0 {
        return Err("the rig's cooking surface must be below the canopy lip".to_owned());
    }
    let (w, d) = (rig.source_w_mm / 1_000.0, rig.source_d_mm / 1_000.0);
    let u0 = 0.5 * (rig.canopy_w_mm - rig.appliance_w_mm);
    // Humidity does not enter a heat-only plume's capture flow: dry lab air.
    let air = Air::new(rig.room_k, rig.pressure_pa, 0.0)?;
    // The lab's walls are far from the canopy's ends; its back wall is the canopy's.
    let far_mm = 1.0e5;
    let unit = Unit {
        id: "rig-appliance".to_owned(),
        movable: false,
        u: (u0, u0 + rig.appliance_w_mm),
        v: (rig.setback_mm, rig.setback_mm + rig.appliance_d_mm),
        front_low: true,
        d_h_m: 4.0 * w * d / (2.0 * (w + d)),
        rise_m,
        front_overhang_mm: rig.setback_mm,
        qc: vec![vec![rig.plume_w]],
        qr: vec![vec![rig.radiant_w]],
        on: vec![vec![true]],
        idle: Some((rig.plume_w, rig.radiant_w)),
    };
    let line = Line {
        hood_id: "rig".to_owned(),
        type_i: true,
        island: false,
        hood_u: (0.0, rig.canopy_w_mm),
        hood_v: (0.0, rig.canopy_d_mm),
        room_u: (-far_mm, rig.canopy_w_mm + far_mm),
        room_v: (-far_mm, rig.canopy_d_mm),
        air,
        crossdraft_m_s: rig.crossdraft_m_s,
        panel_now: rig.side_panel_fraction,
        step_s: WINDOW_S,
        day_types: vec!["test".to_owned()],
        days_per_month: vec![1.0],
        units: vec![unit],
        apart: SmallSet::new(),
        exhaust_m3_s: 0.0,
        makeup_air_fraction: 0.0,
    };
    let model = Model::new(&line)?;
    let v = Variant {
        panel: line.panel_now,
        canopy: NO_CHANGE,
    };
    let required_m3_s = model.required(0, 0, v, 0)?;
    let sol = model.solution(0, 0, v, rig.plume_w, rig.radiant_w, required_m3_s)?;
    let (side_enclosure, overhang_mm) = model.place(0, 0, v);
    let heat_w = rig.plume_w + rig.radiant_w;
    let accounted_w =
        sol.captured_convective_power_w + sol.spilled_convective_power_w + sol.room_radiant_power_w;
    Ok(RigCapture {
        required_m3_s,
        required_standard_m3_s: required_m3_s * sol.plume.plume_bulk_density_kg_m3
            / STANDARD_AIR_KG_M3,
        plume_mass_flow_kg_s: sol.plume.mass_flow_kg_s,
        plume_rise_k: sol.plume.bulk_temperature_rise_k,
        side_enclosure,
        overhang_mm,
        hydraulic_diameter_m: line.units[0].d_h_m,
        rise_m,
        geometry_factor: sol.geometry_factor,
        crossdraft_factor: sol.crossdraft_factor,
        energy_residual_rel: if heat_w > 0.0 {
            (accounted_w - heat_w).abs() / heat_w
        } else {
            0.0
        },
    })
}

/// The `ventilation` section of a kitchen-run report: `None` when the request has no
/// `operation.ventilation`.
///
/// # Errors
/// A malformed ventilation request, a hood it names that the assembly lacks or that has no
/// `operation.hoods` entry, a climate file without a tariff, or a plume or air model refusal.
// ---------------------------------------------------------------------------------------------
// Heat into the room, for the station heat map (`kitchen_heat`)
// ---------------------------------------------------------------------------------------------

/// One floor fixture's heat (its riders' included) and where it stands.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ApplianceHeat {
    pub(crate) fixture_id: String,
    /// Footprint `[x_min, y_min, x_max, y_max]` [mm].
    pub(crate) rect: [f64; 4],
    pub(crate) height_mm: f64,
    pub(crate) front: Side,
    /// Per step of the day type: radiant heat [W], the plume heat the hood does not capture [W]
    /// and the water vapour it does not capture [kg/s].
    pub(crate) radiant_w: Vec<f64>,
    pub(crate) room_plume_w: Vec<f64>,
    pub(crate) room_vapour_kg_s: Vec<f64>,
    /// The hood over it, if any.
    pub(crate) hood_id: Option<String>,
}

/// The heat the powered fixtures give the kitchen over one day type.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RoomHeat {
    /// Steps in the day.
    pub(crate) steps: usize,
    /// Site pressure [Pa], dry-air specific heat [J/(kg K)] and the boiling point of water [K].
    pub(crate) p_pa: f64,
    pub(crate) cp_air_j_kg_k: f64,
    pub(crate) boil_k: f64,
    /// Dry air the hoods exhaust at their installed rates [kg/s], and the part their make-up air
    /// units replace (the rest is transfer air from the building).
    pub(crate) exhaust_dry_kg_s: f64,
    pub(crate) makeup_dry_kg_s: f64,
    pub(crate) appliances: Vec<ApplianceHeat>,
    /// Bases of the sources, distinct, in order.
    pub(crate) bases: Vec<String>,
    /// Powered fixtures whose heat is not counted, with the reason.
    pub(crate) missing: Vec<String>,
}

/// A member's counted sources (its own heat first, then its riders'); the uncounted are named in
/// `missing`.
fn sources_of(
    m: &Member,
    month: &OperatingMonth,
    typed: &SmallMap<String, (f64, f64)>,
    missing: &mut Vec<String>,
) -> Vec<(String, Source)> {
    let mut ids: Vec<&str> = m.riders.iter().map(String::as_str).collect();
    if m.rated_w > 0.0 {
        ids.insert(0, &m.fixture_id);
    }
    let mut out = Vec::new();
    for id in ids {
        match source(id, month, typed) {
            Ok(s) => out.push((id.to_owned(), s)),
            Err(e) => missing.push(e),
        }
    }
    out
}

/// Plume, radiant [W] and vapour [kg/s] of `sources` summed per step of day type `day`.
fn summed(sources: &[(String, Source)], day: usize, n: usize) -> [Vec<f64>; 3] {
    let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for (_, s) in sources {
        for (sum, series) in
            out.iter_mut()
                .zip([&s.plume_w[day], &s.radiant_w[day], &s.vapour_kg_s[day]])
        {
            for (o, x) in sum.iter_mut().zip(series) {
                *o += x.max(0.0);
            }
        }
    }
    out
}

fn appliance_heat(
    m: &Member,
    sources: &[(String, Source)],
    (day, n): (usize, usize),
    captured: &[f64],
    hood_id: Option<&str>,
) -> ApplianceHeat {
    let [plume, radiant, vapour] = summed(sources, day, n);
    ApplianceHeat {
        fixture_id: m.fixture_id.clone(),
        rect: m.rect,
        height_mm: m.height_mm,
        front: m.front,
        radiant_w: radiant,
        room_plume_w: plume
            .iter()
            .zip(captured)
            .map(|(p, e)| p * (1.0 - e))
            .collect(),
        room_vapour_kg_s: vapour
            .iter()
            .zip(captured)
            .map(|(v, e)| v * (1.0 - e))
            .collect(),
        hood_id: hood_id.map(str::to_owned),
    }
}

/// What every powered floor fixture gives the kitchen on day type `day` (an index into the
/// operating month's runs): under a hood, its plume at the hood's installed exhaust and present
/// end panels, the exhaust shared among the hood's appliances by their capture flows (the
/// plume-heat capture points, as `capture_efficiency_at_installed`); a `free` fixture (under no
/// hood) gives the room
/// its whole plume. Radiant heat always reaches the room.
///
/// # Errors
/// A hood with powered appliances lacks `operation.hoods` (cross-draft and end panels), its line
/// cannot be built, or a plume or capture evaluation refuses.
#[allow(clippy::too_many_lines)]
pub(crate) fn room_heat(
    lines: &[HoodLine],
    free: &[Member],
    typed: &SmallMap<String, (f64, f64)>,
    month: &OperatingMonth,
    site: &Site,
    day: usize,
) -> Result<RoomHeat, String> {
    let air = Air::new(month.schedule.room_k, month.schedule.p_pa, site.rh)?;
    let n = month.runs[day].total_kw.len();
    let mut out = RoomHeat {
        steps: n,
        p_pa: air.p_pa,
        cp_air_j_kg_k: air.cp_air_j_kg_k,
        boil_k: air.boil_k,
        exhaust_dry_kg_s: 0.0,
        makeup_dry_kg_s: 0.0,
        appliances: Vec::new(),
        bases: Vec::new(),
        missing: Vec::new(),
    };
    for h in lines {
        let dry = h.exhaust_cfm * CFM_TO_M3_S * air.dry_air_kg_m3;
        out.exhaust_dry_kg_s += dry;
        out.makeup_dry_kg_s += dry * h.makeup_air_fraction;
        // The line of members with counted heat; a member's uncounted rider leaves it.
        let mut kept = h.clone();
        kept.members.clear();
        let mut counted = Vec::new();
        for m in &h.members {
            let sources = sources_of(m, month, typed, &mut out.missing);
            if sources.is_empty() {
                continue;
            }
            let mut member = m.clone();
            member
                .riders
                .retain(|r| sources.iter().any(|(id, _)| id == r));
            if !sources.iter().any(|(id, _)| *id == m.fixture_id) {
                member.rated_w = 0.0;
            }
            kept.members.push(member);
            counted.push((m, sources));
        }
        if counted.is_empty() {
            continue;
        }
        let (Some(crossdraft), Some(panel)) = (h.crossdraft_m_s, h.side_panel_fraction) else {
            return Err(format!(
                "operation.heat needs operation.hoods.{} (crossdraft_m_s, side_panel_fraction) to \
                 split its appliances' plumes between the hood and the room",
                h.hood_id
            ));
        };
        let none = SmallSet::new();
        let line = match build_line(
            &kept,
            (&none, &[]),
            crossdraft,
            panel,
            month,
            typed,
            site,
            air,
        ) {
            Ok((line, _)) => line,
            Err(Why::Skip(reason) | Why::Fail(reason)) => {
                return Err(format!("hood {}: {reason}", h.hood_id));
            }
        };
        let model = Model::new(&line)?;
        let v = Variant {
            panel: line.panel_now,
            canopy: NO_CHANGE,
        };
        let assign: Vec<usize> = model.slots.iter().map(|s| s.unit).collect();
        let mut captured = vec![vec![1.0; n]; line.units.len()];
        let mut needs = vec![0.0; assign.len()];
        for k in 0..n {
            for (s, &i) in assign.iter().enumerate() {
                let u = &line.units[i];
                needs[s] = model.capture(i, s, v, u.qc[day][k], u.qr[day][k], 0.0)?.0;
            }
            let total: f64 = needs.iter().sum();
            for (s, &i) in assign.iter().enumerate() {
                if needs[s] > 0.0 {
                    let u = &line.units[i];
                    let given = line.exhaust_m3_s * needs[s] / total;
                    captured[i][k] = model.capture(i, s, v, u.qc[day][k], u.qr[day][k], given)?.1;
                }
            }
        }
        for (m, sources) in &counted {
            let i = line
                .units
                .iter()
                .position(|u| u.id == m.fixture_id)
                .ok_or_else(|| format!("hood {}: {} left its line", h.hood_id, m.fixture_id))?;
            out.appliances.push(appliance_heat(
                m,
                sources,
                (day, n),
                &captured[i],
                Some(&h.hood_id),
            ));
            for (_, s) in sources {
                if !out.bases.contains(&s.basis) {
                    out.bases.push(s.basis.clone());
                }
            }
        }
    }
    let nothing = vec![0.0; n];
    for m in free {
        let sources = sources_of(m, month, typed, &mut out.missing);
        if sources.is_empty() {
            continue;
        }
        out.appliances
            .push(appliance_heat(m, &sources, (day, n), &nothing, None));
        for (_, s) in &sources {
            if !out.bases.contains(&s.basis) {
                out.bases.push(s.basis.clone());
            }
        }
    }
    Ok(out)
}

pub(crate) fn prepare(
    operation: Option<&JsonValue>,
    month: Option<&OperatingMonth>,
    site: &Site,
    dir: &Path,
) -> Result<Option<VentRequest>, String> {
    let Some(JsonValue::Object(op)) = operation else {
        return Ok(None);
    };
    let Some(v) = field(op, "ventilation") else {
        return Ok(None);
    };
    let month = month.ok_or("operation.ventilation needs operation.schedule")?;
    let air = Air::new(month.schedule.room_k, month.schedule.p_pa, site.rh)?;
    let request = parse_request(v, dir, air, site.rh)?;
    if request.plant.is_some() && month.tariff.is_none() {
        return Err(
            "operation.ventilation.climate needs operation.tariff to price the energy".to_owned(),
        );
    }
    Ok(Some(request))
}

pub(crate) fn section(
    request: Option<&VentRequest>,
    lines: &[HoodLine],
    typed: &SmallMap<String, (f64, f64)>,
    month: Option<&OperatingMonth>,
    site: &Site,
) -> Result<Option<JsonValue>, String> {
    let Some(request) = request else {
        return Ok(None);
    };
    let month = month.ok_or("operation.ventilation needs operation.schedule")?;
    let air = request.air;
    let mut rows = Vec::new();
    let mut envelope_points = Vec::new();
    let mut not_computed = Vec::new();
    for (id, hr) in &request.hoods {
        let h = lines.iter().find(|l| &l.hood_id == id).ok_or_else(|| {
            format!("operation.ventilation.hoods names {id}, which is not a hood of the assembly")
        })?;
        let (Some(crossdraft), Some(panel)) = (h.crossdraft_m_s, h.side_panel_fraction) else {
            return Err(format!(
                "operation.ventilation.hoods.{id} needs operation.hoods.{id} (crossdraft_m_s, \
                 side_panel_fraction)"
            ));
        };
        for f in hr
            .fixed
            .iter()
            .chain(hr.apart.iter().flat_map(|(a, b)| [a, b]))
        {
            if !h.members.iter().any(|m| &m.fixture_id == f) {
                return Err(format!(
                    "operation.ventilation.hoods.{id} names {f}, which does not stand under the \
                     hood"
                ));
            }
        }
        let request_of = (&hr.fixed, hr.apart.as_slice());
        match build_line(h, request_of, crossdraft, panel, month, typed, site, air) {
            Ok((line, sources)) => {
                let pt = hood_envelope_point(h, &sources);
                rows.push(hood_json(
                    &line,
                    &pt,
                    h.rated_exhaust_cfm * CFM_TO_M3_S,
                    hr,
                    &sources,
                    request.plant.as_ref(),
                    month.tariff.as_ref(),
                    &mut not_computed,
                )?);
                envelope_points.push(pt);
            }
            Err(Why::Skip(reason)) => {
                not_computed.push(format!("ventilation[{id}]: {reason}"));
                let mut row = vec![
                    ("hood_id", text(id)),
                    ("computed", JsonValue::Bool(false)),
                    ("reason", text(&reason)),
                ];
                if let Some(fan) = hr.fan {
                    row.push(("basis", text("ungraded")));
                    row.push(("installed_exhaust_cfm", cfm(fan.room_m3_s)));
                    row.push((
                        "exhaust_fan",
                        fan.json(h.rated_exhaust_cfm * CFM_TO_M3_S, None),
                    ));
                }
                rows.push(object(row));
            }
            Err(Why::Fail(e)) => return Err(e),
        }
    }
    let modeled = request.hoods.values().any(|h| h.fan.is_some());
    not_computed.push(if modeled {
        "ventilation.room_effect: fixed exhaust temperature and filter resistance. Fan heat is \
         reported separately. No motor location in the room or two-zone feedback is modeled."
            .to_owned()
    } else {
        "ventilation.room_effect: kitchen-run has no room model; the make-up-air balance and the \
         two-zone room are not run"
            .to_owned()
    });
    Ok(Some(object(vec![
        (
            "basis",
            if modeled {
                text("ungraded")
            } else {
                text(&basis_capture_at(&envelope_points))
            },
        ),
        ("window_s", num(WINDOW_S)),
        ("room_k", num(round3(air.room_k))),
        ("site_pressure_pa", num(round3(air.p_pa))),
        ("hoods", JsonValue::Array(rows)),
        (
            "not_computed",
            JsonValue::Array(not_computed.iter().map(|s| text(s)).collect()),
        ),
    ])))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: f64 = 3_600.0;

    /// frankensim-jm0o9.1.8: the capture flow is labelled as the 84 % plume-heat capture point,
    /// with the figure computed from fs-airflow's sharpness, never as a capture-and-containment
    /// flow.
    #[test]
    fn the_capture_flow_is_labelled_the_plume_heat_capture_point() {
        let pct = capture_point_pct();
        assert!((pct - 100.0 * 2_f64.powf(-0.25)).abs() < 1e-12, "{pct}");
        assert_eq!(format!("{pct:.0} %"), "84 %");
        let in_env = EnvelopePoint::default()
            .axis("appliance_input_w", 22_000.0)
            .axis("hood_length_m", 1.524)
            .axis("side_panel_fraction", 0.0)
            .axis("crossdraft_m_s", 0.0)
            .category("appliance", "hot_top")
            .category("fuel", "electric")
            .category("hood", "exhaust-only wall canopy")
            .category("appliance_state", "idle");
        let basis = basis_capture_at(&[in_env]);
        assert!(
            basis.starts_with("graded (astm-f1704-capture-exhaust: outside);"),
            "{basis}"
        );
        assert!(
            basis.contains("the flow at 84 % plume-heat capture, not a capture-and-containment"),
            "{basis}"
        );
        assert!(!basis.contains("capture-and-containment flow,"), "{basis}");
        let (lo, hi) = MEASURED_CC_OVER_CAPTURE_FLOW;
        assert!(1.0 < lo && lo <= hi, "{lo} {hi}");
        assert!(
            basis.contains(&format!("{lo:.1} to {hi:.1} times this flow")),
            "{basis}"
        );
    }

    /// Bead `frankensim-jm0o9.2.5`: hood capture demotes multi-appliance cooklines,
    /// island canopies, side panels, and crossdrafts outside the F1704 reference
    /// envelopes while keeping in-envelope single idle units labelled with their
    /// committed `outside` verdict.
    #[test]
    fn hood_capture_basis_lends_f1704_only_inside_declared_envelope() {
        let base_hood =
            |island: bool, panel: f64, crossdraft: f64, members: Vec<Member>| HoodLine {
                hood_id: "h1".to_owned(),
                type_i: true,
                island,
                rect: [0.0, 0.0, 1_524.0, 1_219.2],
                canopy_height_mm: 2_032.0,
                exhaust_cfm: 1_500.0,
                rated_exhaust_cfm: 1_500.0,
                makeup_air_fraction: 0.0,
                members,
                crossdraft_m_s: Some(crossdraft),
                side_panel_fraction: Some(panel),
            };
        let hot_top = Member {
            fixture_id: "ht1".to_owned(),
            archetype_id: "ARCH-RANGE-HOT-TOP-ELEC".to_owned(),
            gas_fuel: false,
            rect: [200.0, 100.0, 1_100.0, 900.0],
            height_mm: 900.0,
            rated_w: 22_000.0,
            front: Side::YMin,
            riders: Vec::new(),
        };
        let idle_src = vec![SourceRow {
            fixture_id: "ht1".to_owned(),
            host: "ht1".to_owned(),
            basis: "ungraded".to_owned(),
            peak_plume_w: 6_000.0,
            peak_radiant_w: 2_000.0,
            peak_vapour_g_s: 0.0,
            idle_plume_w: Some(6_000.0),
        }];
        let inside = hood_envelope_point(
            &base_hood(false, 0.0, 0.0, vec![hot_top.clone()]),
            &idle_src,
        );
        let b_in = basis_capture_at(&[inside]);
        assert!(
            b_in.starts_with("graded (astm-f1704-capture-exhaust: outside);"),
            "in-envelope idle 22 kW hot-top must carry outside verdict: {b_in}"
        );

        let with_panels = hood_envelope_point(
            &base_hood(false, 0.5, 0.0, vec![hot_top.clone()]),
            &idle_src,
        );
        let b_panels = basis_capture_at(&[with_panels]);
        assert!(
            b_panels.starts_with("ungraded (outside every graded envelope:"),
            "side panels must demote: {b_panels}"
        );

        let island =
            hood_envelope_point(&base_hood(true, 0.0, 0.0, vec![hot_top.clone()]), &idle_src);
        let b_island = basis_capture_at(&[island]);
        assert!(
            b_island.starts_with("ungraded (outside every graded envelope:"),
            "island hood must demote: {b_island}"
        );

        let mut fryer = hot_top.clone();
        fryer.fixture_id = "f1".to_owned();
        fryer.archetype_id = "ARCH-FRYER-ELEC".to_owned();
        let multi =
            hood_envelope_point(&base_hood(false, 0.0, 0.0, vec![hot_top, fryer]), &idle_src);
        let b_multi = basis_capture_at(&[multi]);
        assert!(
            b_multi.starts_with("ungraded (outside every graded envelope:"),
            "multi-appliance cookline must demote: {b_multi}"
        );
    }

    fn air() -> Air {
        Air::new(297.15, 101_325.0, 0.5).expect("air")
    }

    /// A unit of `width` mm at `u0` facing low-v, 813 mm deep, 381 mm tall, under a 2032 mm lip,
    /// with plume heat `qc` W during `on` hours of one 900 s-step day.
    fn unit(id: &str, u0: f64, width: f64, qc: f64, on: (f64, f64)) -> Unit {
        let steps = 96;
        let series: Vec<f64> = (0..steps)
            .map(|k| {
                let t = k as f64 * 900.0;
                if t >= on.0 * HOUR && t < on.1 * HOUR {
                    qc
                } else {
                    0.25 * qc
                }
            })
            .collect();
        let w = width / 1_000.0;
        Unit {
            id: id.to_owned(),
            movable: true,
            u: (u0, u0 + width),
            v: (100.0, 913.0),
            front_low: false,
            d_h_m: 4.0 * w * 0.813 / (2.0 * (w + 0.813)),
            rise_m: (2_032.0 - 381.0) / 1_000.0,
            front_overhang_mm: 1_219.0 - 913.0,
            qr: vec![series.iter().map(|q| 0.2 * q).collect()],
            qc: vec![series],
            on: vec![vec![true; steps]],
            idle: Some((0.25 * qc, 0.05 * qc)),
        }
    }

    /// A wall-canopy line of `units` (left to right) under a hood `hood_len` mm long starting
    /// 100 mm before the first unit, in a room whose walls are far away.
    fn line(units: Vec<Unit>, panel: f64, crossdraft: f64) -> Line {
        let start = units[0].u.0 - 100.0;
        let end = units.iter().map(|u| u.u.1).fold(0.0, f64::max) + 100.0;
        Line {
            hood_id: "hood".to_owned(),
            type_i: true,
            island: false,
            hood_u: (start, end),
            hood_v: (0.0, 1_219.0),
            room_u: (start - 2_000.0, end + 2_000.0),
            room_v: (-500.0, 5_000.0),
            air: air(),
            crossdraft_m_s: crossdraft,
            panel_now: panel,
            step_s: 900.0,
            day_types: vec!["weekday".to_owned()],
            days_per_month: vec![30.0],
            units,
            apart: SmallSet::new(),
            exhaust_m3_s: 3_000.0 * CFM_TO_M3_S,
            makeup_air_fraction: 0.85,
        }
    }

    fn request(floor_cfm: f64) -> HoodRequest {
        HoodRequest {
            fan: None,
            floor: Floor::Listed {
                cfm: floor_cfm,
                basis: "test listing".to_owned(),
            },
            fixed: SmallSet::new(),
            apart: Vec::new(),
            panels: Vec::new(),
            canopies: Vec::new(),
            dckv_min_cfm: None,
        }
    }

    fn capture_cfm(model: &Model<'_>, assign: &[usize], panel: f64) -> f64 {
        let v = Variant {
            panel,
            canopy: NO_CHANGE,
        };
        model.over_windows(assign, v).expect("windows").0 / CFM_TO_M3_S
    }

    /// Three 914 mm appliances 60 mm apart (one cook line): a heavy plume and two light ones.
    fn three(panel: f64) -> Line {
        line(
            vec![
                unit("heavy", 0.0, 914.0, 20_000.0, (11.0, 14.0)),
                unit("light-a", 974.0, 914.0, 600.0, (11.0, 14.0)),
                unit("light-b", 1_948.0, 914.0, 600.0, (11.0, 14.0)),
            ],
            panel,
            0.3,
        )
    }

    #[test]
    fn a_heavy_plume_at_the_end_needs_more_exhaust_than_in_the_middle() {
        let l = three(0.0);
        let model = Model::new(&l).expect("model");
        let end = capture_cfm(&model, &[0, 1, 2], 0.0);
        let middle = capture_cfm(&model, &[1, 0, 2], 0.0);
        println!("case=end-vs-middle end_cfm={end:.1} middle_cfm={middle:.1}");
        assert!(
            end > middle * 1.01,
            "heavy at the end {end:.1} cfm must need more than in the middle {middle:.1} cfm"
        );
        let found = search(&model, &request(0.0)).expect("search");
        let best = &found.ranked[0];
        assert_eq!(model.slots[1].k, 1);
        assert_eq!(
            best.assign[1], 0,
            "the search puts the heavy plume in the middle"
        );
        assert!((best.capture_m3_s / CFM_TO_M3_S - middle).abs() < 1.0e-6 * middle);
    }

    #[test]
    fn end_panels_lower_the_exhaust_and_make_the_order_matter_less() {
        let open = three(0.0);
        let closed = three(1.0);
        let (mo, mc) = (
            Model::new(&open).expect("open"),
            Model::new(&closed).expect("closed"),
        );
        let (o_end, o_mid) = (
            capture_cfm(&mo, &[0, 1, 2], 0.0),
            capture_cfm(&mo, &[1, 0, 2], 0.0),
        );
        let (c_end, c_mid) = (
            capture_cfm(&mc, &[0, 1, 2], 1.0),
            capture_cfm(&mc, &[1, 0, 2], 1.0),
        );
        println!(
            "case=panels open_end={o_end:.1} open_mid={o_mid:.1} panel_end={c_end:.1} \
             panel_mid={c_mid:.1}"
        );
        assert!(c_end < o_end && c_mid < o_mid, "panels lower the exhaust");
        assert!(
            (c_end - c_mid).abs() < 1.0e-9 * c_mid,
            "with both ends panelled every slot is enclosed alike"
        );
        // Offered as an option, the panelled variant wins the search.
        let mut hr = request(0.0);
        hr.panels = vec![1.0];
        let found = search(&mo, &hr).expect("search");
        assert_eq!(found.variants[found.ranked[0].variant].panel, 1.0);
    }

    #[test]
    fn the_code_floor_is_never_undercut() {
        let l = three(0.0);
        let model = Model::new(&l).expect("model");
        let assign = [1, 0, 2];
        let v = Variant {
            panel: 0.0,
            canopy: NO_CHANGE,
        };
        let physics = model.over_windows(&assign, v).expect("windows").0 / CFM_TO_M3_S;
        for floor in [0.5 * physics, 2.0 * physics] {
            let f = full(&model, &assign, v, &request(floor).floor).expect("full");
            let rec = f.recommended_m3_s / CFM_TO_M3_S;
            println!(
                "case=floor floor_cfm={floor:.1} physics_cfm={physics:.1} recommended_cfm={rec:.1}"
            );
            assert!(rec >= floor - 1.0e-9 && rec >= physics - 1.0e-9);
            assert!((rec - floor.max(physics)).abs() < 1.0e-6);
        }
        // A per-foot floor scales with the hood length.
        let per_ft = Floor::PerFoot {
            cfm_per_ft: 300.0,
            basis: "IMC table".to_owned(),
        };
        let len = l.hood_u.1 - l.hood_u.0;
        assert!((per_ft.cfm(len) - 300.0 * len / MM_PER_FT).abs() < 1.0e-9);
    }

    #[test]
    fn the_search_is_deterministic_and_matches_every_order_of_eight() {
        let heats = [
            7_000.0, 1_200.0, 4_000.0, 800.0, 2_500.0, 5_500.0, 1_200.0, 3_000.0,
        ];
        let units: Vec<Unit> = heats
            .iter()
            .enumerate()
            .map(|(k, &q)| {
                unit(
                    &format!("a{k}"),
                    k as f64 * 700.0,
                    650.0,
                    q,
                    (10.0 + k as f64 * 0.5, 15.0),
                )
            })
            .collect();
        let l = line(units, 0.0, 0.4);
        let model = Model::new(&l).expect("model");
        let start = std::time::Instant::now();
        let a = search(&model, &request(0.0)).expect("search a");
        let ms = start.elapsed().as_millis();
        let b = search(&model, &request(0.0)).expect("search b");
        assert_eq!(
            a.ranked, b.ranked,
            "the same request gives the same arrangements"
        );
        // Every order, by brute force, over every window (not only the kept ones), summed in slot
        // order as the search sums.
        let v = Variant {
            panel: 0.0,
            canopy: NO_CHANGE,
        };
        let n_w = model.windows.len();
        let table: Vec<Vec<Vec<f64>>> = (0..8)
            .map(|i| {
                (0..8)
                    .map(|s| {
                        (0..n_w)
                            .map(|w| model.required(i, s, v, w).expect("required"))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let mut order: Vec<usize> = (0..8).collect();
        let mut least = f64::INFINITY;
        let mut count = 0usize;
        loop {
            let worst = (0..n_w)
                .map(|w| {
                    order
                        .iter()
                        .enumerate()
                        .fold(0.0, |acc, (s, &i)| acc + table[i][s][w])
                })
                .fold(f64::NEG_INFINITY, f64::max);
            least = least.min(worst);
            count += 1;
            // Next permutation in lexicographic order.
            let Some(i) = (0..7).rev().find(|&i| order[i] < order[i + 1]) else {
                break;
            };
            let j = (i + 1..8)
                .rev()
                .find(|&j| order[j] > order[i])
                .expect("successor");
            order.swap(i, j);
            order[i + 1..].reverse();
        }
        println!(
            "case=search-8 orders={count} kept_windows={} nodes={} best_cfm={:.3} brute_cfm={:.3} \
             wall_ms={ms}",
            a.kept_windows,
            a.nodes,
            a.ranked[0].capture_m3_s / CFM_TO_M3_S,
            least / CFM_TO_M3_S
        );
        assert_eq!(count, 40_320);
        assert!(
            (a.ranked[0].capture_m3_s - least).abs() <= 1.0e-9 * least,
            "branch and bound {} against brute force {least}",
            a.ranked[0].capture_m3_s
        );
        // The full tree of 8 slots has sum over k of 8!/(8-k)! = 109,601 nodes.
        assert!(a.nodes < 109_601, "the bound prunes ({} nodes)", a.nodes);
        assert!(
            a.ranked
                .windows(2)
                .all(|w| w[0].capture_m3_s < w[1].capture_m3_s)
        );
    }

    #[test]
    fn fixed_appliances_stay_and_kept_apart_pairs_never_touch() {
        let mut l = three(0.0);
        l.units[0].movable = false;
        let model = Model::new(&l).expect("model");
        let found = search(&model, &request(0.0)).expect("search");
        assert!(
            found.ranked.iter().all(|r| r.assign[0] == 0),
            "the fixed unit keeps its slot"
        );
        let mut l = three(0.0);
        l.apart.insert((0, 1));
        l.apart.insert((0, 2));
        let model = Model::new(&l).expect("model");
        assert!(
            search(&model, &request(0.0)).is_err(),
            "a unit kept apart from both others has no place in a row of three"
        );
    }

    #[test]
    fn tempering_matches_the_hand_computed_enthalpy_and_is_zero_at_the_set_point() {
        let plant = Plant {
            file: "test".to_owned(),
            days: Vec::new(),
            heating: Some(Heating {
                setpoint_k: 291.15,
                gas: true,
                efficiency: 0.9,
            }),
            cooling: Some(Cooling {
                setpoint_k: 297.15,
                max_rh: 0.5,
                cop: 3.0,
            }),
            exhaust_fan: Some(Fan {
                static_pa: 400.0,
                efficiency: 0.5,
            }),
            supply_fan: None,
        };
        let a = air();
        let p = a.p_pa;
        let w_of = |pv: f64| (18.015_28 / 28.964_7) * pv / (p - pv);
        let h_of = |t_k: f64, w: f64| {
            let t = t_k - 273.15;
            1_006.0 * t + w * (2_501_000.0 + 1_860.0 * t)
        };
        // Winter: -10 C at 60 % heated to 18 C at constant humidity ratio.
        let pv = 0.6 * psat_pa(263.15).expect("psat");
        let w = w_of(pv);
        let hand = a.dry_air_kg_m3 * (h_of(291.15, w) - h_of(263.15, w));
        let (heat, cool) = tempering_w_per_m3_s(&plant, a, 263.15, 0.6).expect("winter");
        println!("case=enthalpy-winter heat_w_per_m3s={heat:.3} hand={hand:.3}");
        assert!((heat - hand).abs() < 1.0e-6 * hand && cool == 0.0);
        // Summer: 35 C at 50 % cooled to 24 C and dried to 50 %.
        let pv_o = 0.5 * psat_pa(308.15).expect("psat");
        let pv_s = pv_o.min(0.5 * psat_pa(297.15).expect("psat"));
        let hand = a.dry_air_kg_m3 * (h_of(308.15, w_of(pv_o)) - h_of(297.15, w_of(pv_s)));
        let (heat, cool) = tempering_w_per_m3_s(&plant, a, 308.15, 0.5).expect("summer");
        println!("case=enthalpy-summer cool_w_per_m3s={cool:.3} hand={hand:.3}");
        assert!((cool - hand).abs() < 1.0e-6 * hand && heat == 0.0);
        // At either set point, and between them, nothing is tempered.
        for t in [291.15, 294.0, 297.15] {
            assert_eq!(
                tempering_w_per_m3_s(&plant, a, t, 0.4).expect("mild"),
                (0.0, 0.0)
            );
        }
    }

    #[test]
    fn demand_control_never_drops_below_idle_capture() {
        let l = three(0.0);
        let model = Model::new(&l).expect("model");
        let v = Variant {
            panel: 0.0,
            canopy: NO_CHANGE,
        };
        let assign = [1, 0, 2];
        let idle = model
            .idle(&assign, v)
            .expect("idle")
            .expect("every unit idles");
        let design = model.over_windows(&assign, v).expect("design").0;
        let need = model.per_step(&assign, v).expect("steps");
        let flow: Vec<f64> = need[0].iter().map(|q| q.clamp(idle, design)).collect();
        let least = flow.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "case=dckv idle_cfm={:.1} least_cfm={:.1} design_cfm={:.1}",
            idle / CFM_TO_M3_S,
            least / CFM_TO_M3_S,
            design / CFM_TO_M3_S
        );
        assert!(least >= idle && idle < design);
        assert!(need[0].iter().all(|q| *q <= design * (1.0 + 1.0e-12)));
    }

    #[test]
    fn climate_files_refuse_broken_days_by_row() {
        let head = "month,day,hour,dry_bulb_c,rh_percent\n";
        let day = |m: u32, d: u32, skip: Option<usize>| {
            (0..24)
                .filter(|h| Some(*h) != skip)
                .map(|h| format!("{m},{d},{h},5,50\n"))
                .collect::<String>()
        };
        let ok = format!("{head}{}{}", day(1, 1, None), day(7, 1, None));
        let days = parse_climate(&ok, "c.csv").expect("two days");
        assert_eq!(days.len(), 2);
        assert!((days[1].t_k[0] - 278.15).abs() < 1.0e-12 && (days[0].rh[3] - 0.5).abs() < 1.0e-12);
        let err = parse_climate(&format!("{head}{}", day(1, 1, Some(5))), "c.csv").unwrap_err();
        assert!(err.contains("row 7"), "{err}");
        let err = parse_climate("month,day,hour,dry_bulb_c\n1,1,0,5\n", "c.csv").unwrap_err();
        assert!(err.contains("rh_percent"), "{err}");
    }

    /// frankensim-jm0o9.3.6 (Item 2): `ExhaustFan` backed by `fs-airflow`'s `FanDuctComponent`
    /// captures grease-filter loading (higher resistance lowers flow), hot-exhaust density (higher
    /// exhaust temperature lowers mass flow), and motor heat split with exact power conservation.
    #[test]
    fn hood_fan_operating_point_tracks_filter_loading_hot_density_and_motor_heat() {
        let mk_fan = |filter_k: f64, exhaust_k: f64, motor_in_airstream: bool| {
            let json = object(vec![
                ("source", text("AMCA-210 curve + ASHRAE duct/filter loss")),
                ("min_speed_ratio", num(0.35)),
                ("stall_flow_m3_s", num(0.20)),
                (
                    "curve",
                    JsonValue::Array(vec![
                        object(vec![("flow_m3_s", num(0.0)), ("static_pa", num(900.0))]),
                        object(vec![("flow_m3_s", num(0.8)), ("static_pa", num(760.0))]),
                        object(vec![("flow_m3_s", num(1.6)), ("static_pa", num(460.0))]),
                        object(vec![("flow_m3_s", num(2.2)), ("static_pa", num(120.0))]),
                    ]),
                ),
                ("duct_pa_s2_m6", num(120.0)),
                ("filter_pa_s2_m6", num(filter_k)),
                ("motor_in_airstream", JsonValue::Bool(motor_in_airstream)),
                ("reference_density_kg_m3", num(1.20)),
                ("outlet_area_m2", num(0.25)),
                ("total_efficiency", num(0.68)),
                ("motor_efficiency", num(0.85)),
                ("rejected_loss_fraction", num(0.95)),
                ("exhaust_k", num(exhaust_k)),
                ("supply_v", num(208.0)),
            ]);
            ExhaustFan::solve(&json, "test.exhaust_fan", air(), 0.45).expect("exhaust fan solve")
        };

        let clean = mk_fan(80.0, 310.0, false);
        let loaded = mk_fan(320.0, 310.0, false);
        let hot = mk_fan(80.0, 355.0, false);
        let in_stream = mk_fan(80.0, 310.0, true);

        // Loaded grease filter cuts volumetric and mass flow strictly.
        assert!(
            loaded.state.volume_flow_m3_s < clean.state.volume_flow_m3_s,
            "loaded filter must cut volume flow ({:.4} vs {:.4} m3/s)",
            loaded.state.volume_flow_m3_s,
            clean.state.volume_flow_m3_s
        );
        assert!(loaded.state.mass_flow_kg_s < clean.state.mass_flow_kg_s);
        assert!(loaded.total_pa > clean.total_pa);

        // Hotter exhaust reduces density and therefore mass flow rate.
        assert!(
            hot.state.mass_flow_kg_s < clean.state.mass_flow_kg_s,
            "hotter exhaust must reduce mass flow ({:.4} vs {:.4} kg/s)",
            hot.state.mass_flow_kg_s,
            clean.state.mass_flow_kg_s
        );

        // Motor in airstream puts motor heat into exhaust gas rather than rejecting it to room.
        assert!(in_stream.state.gas_heat_w > clean.state.gas_heat_w);
        assert!(clean.rejected_w > 0.0);

        // Power book: total electrical power exceeds both airstream heat and room-rejected heat,
        // and the JSON payload explicitly carries `basis: "ungraded"`.
        for f in [clean, loaded, hot, in_stream] {
            assert!(f.state.electrical_power_w > 0.0);
            assert!(
                f.state.gas_heat_w + f.rejected_w <= f.state.electrical_power_w * (1.0 + 1.0e-9)
            );
        }
        let JsonValue::Object(rep) = clean.json(clean.room_m3_s, None) else {
            panic!("exhaust fan json");
        };
        assert_eq!(rep.get("basis"), Some(&text("ungraded")));
    }
}
