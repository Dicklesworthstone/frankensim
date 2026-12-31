//! Appliance-day engine for the kitchen twin (beads `frankensim-hzfis.1`, `.1.1`-`.1.3`).
//!
//! The ASTM F1361 fryer and ASTM F1521 range-top grades (`tests/kitchen_f1361_grade.rs`,
//! `tests/kitchen_f1521_grade.rs`) drive the `fs-multiphase` fryer vat, the `fs-gas` open-top
//! burner and the `fs-em` induction coil. This module holds those drivers, so the grades and the
//! operator features run the same physics:
//!
//! - [`FryerVat`]: the deep-fryer vat (fry zone over a stratified cold zone) with the heat it
//!   loses to room air from its free surface and frypot walls;
//! - [`GasHob`] and [`InductionHob`] with a lidded [`PotLoad`] (IF97 water plus pot) and the pot's
//!   lid and side-wall losses, integrated by [`heat_up`];
//! - [`HoldingCabinet`]: an electric hot-food holding cabinet (ASTM F2140): the air, liner and
//!   fittings inside as one blower-mixed node, conduction through the insulated walls cell by
//!   cell to the skin, natural convection and radiation from the skin, conductance around the door
//!   edges, Gosney-Olama exchange through an open door (`fs-airflow`) and a humidity pan whose
//!   own element holds a relative-humidity setting while its water lasts; [`run_cabinet`] drives
//!   it through door openings and logs each recovery;
//! - [`Griddle`]: a thermostatic electric griddle (ASTM F1275): the steel plate in cells across
//!   its width and depth and two layers through its thickness, one element and thermostat per
//!   zone beneath it, natural convection and radiation from the cooking surface, and food on the
//!   plate through a griddle face of the F1 food body; [`run_griddle_cook`] preheats it and
//!   cooks back-to-back loads of frozen patties the way F1275's heavy-load test does, logging
//!   each load's cook time and the plate's recovery;
//! - [`Oven`]: an electric convection or combination oven (ASTM F1496, F2861): one fan-stirred
//!   cavity node with a wall conductance and a thermostat, and in steam mode a generator and the
//!   saturated cavity's held, condensing, leaked, vented and drained steam by IF97;
//!   [`run_oven_cook`] preheats it and cooks a full load of pans the way the heavy-load tests do,
//!   the food an F1 food body at the cavity's apparent coefficient;
//! - [`run_day`]: one appliance through an [`OperatingDay`]: switch-on intervals, a setpoint
//!   schedule (setback), an on/off thermostat with a lagged sensor (fryer), proportional power
//!   (induction) or a burner setting (gas), and food loads. Every step reports the electric power
//!   at the meter, the gas input (higher heating value), the medium temperature and the heat the
//!   appliance gives to the room; the totals split preheat, idle and cooking energy.
//!
//! The arithmetic of the lifted parts is the grade tests' arithmetic, step for step, so their
//! committed requests and receipts re-grade unchanged.
//!
//! [`GRADED`] lists the (family, metric) pairs that have a committed measured grade under
//! `data/kitchens/grades/`; outputs take their `basis` from it (a test keeps it in step with the
//! receipts).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::json_read::{SmallSet, sort_usize_by};

use fs_airflow::opening::{
    DoorwaySpec, MoistAirState, evaluate_moist_air, saturation_vapor_pressure_moist_air_pa,
    solve_gosney_olama_infiltration,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::component::radiosity::{
    EnclosureRadiosityComponent, RadiosityEvaluation, heat_lamp_enclosure_view_factors,
    parallel_rectangles_view_factor,
};
use fs_conduction::radiation::{ViewFactorEvidence, ViewFactorMatrix, ViewFactorTolerance};
use fs_convection::{
    CorrelationError, CorrelationId, CorrelationInputs, DomainViolation,
    evaluate as evaluate_convection,
};
use fs_em::dielectric_component::{
    AttenuationModel, DielectricCellSpec, DielectricHeating1dComponent, DielectricHeating1dConfig,
    DielectricHeating1dState, DielectricHeatingError, DielectricLayerProperties,
    FoodDielectricComposition, LayerDielectricSpec, MICROWAVE_2450_MHZ_HZ, PowerModulationMode,
    attenuation_and_penetration_depth, diffuse_half_space_transmission,
    evaluate_diffuse_dielectric_stack,
};
use fs_em::induction_component::{
    CookwareBaseSpec, InductionCoilComponent, InductionCoilConfig, InductionCoilState,
    InductionDiagnosticStatus,
};
use fs_em::reverberant_oven::{ReverberantOven, body_absorption_m2};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_gas::burner::{
    BurnerConfig, BurnerThermochemBank, KITCHEN_GAS_SPECIES_COUNT, SEA_LEVEL_PRESSURE_PA,
    SLOT_C3H8, SLOT_CH4, SLOT_CO2, SLOT_H2O, dry_air_mass_fractions,
};
/// The burner heads and fuels a [`HobBurner`] names.
pub use fs_gas::burner::{BurnerFuel, BurnerStyle};
use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
use fs_material::gas::{GasSpec, GasState};
use fs_math::det;
use fs_multiphase::{
    BoilingCurveV1, BoilingEvaluationV1, BoilingFluidKindV1, BoilingRegimeV1, BoilingSurfaceCardV1,
    COOKING_OIL_LAW_ID_V1, LIENHARD_DHIR_FLAT_PLATE_C_CHF_V1, LIQUID_STREAM_WIDTH,
    MOLAR_MASS_H2O_KG_MOL, MultiphaseVesselComponent, MultiphaseVesselConfig,
    MultiphaseVesselState, OilCardV1, OpenVentSpecV1, ROHSENOW_SURFACE_LAW_ID_V1,
    VAPOR_STREAM_WIDTH, VesselInitialStateV1, VesselSafetyFlagsV1,
};
use fs_porous::solver1d::saturation_vapor_pressure_water_pa;
use fs_ports::component::{
    Component, PortLayout, Proposal, STREAM_CARRIED, STREAM_ENTHALPY_RATE, STREAM_MASS_RATE,
    audit_carried_reactions, audit_carried_step_with_production, audit_mass_step, audit_step,
};
use fs_qty::{Dims, Pressure, Temperature};
use fs_thermal::facility::{
    DishBoosterTankComponent, DishBoosterTankConfig, DishBoosterTankState, DryBoilCutoff,
    DryBoilState, GasFuel, GasManifoldComponent, GasManifoldState, HighLimitState,
    HighLimitThermostat, INCHES_WC_TO_PA, PanSurfaceSafetyGate, PanSurfaceSafetyMode,
    UL197_FRYER_HIGH_LIMIT_K,
};
use fs_thermochem::UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K;
use fs_thermochem::water::if97::regions::If97FluidState;
use fs_thermochem::water::if97::{If97Region, If97SaturationPair, If97State};
use fs_thermochem::water::transport::If97TransportState;

use crate::kitchen_food::{
    Boundary, FoodBody, FoodGeometry, FoodSpec, FoodStep, R_VAPOR_J_KG_K, Surface,
    chilton_colburn_h_m, spheroid_surface_m2,
};

/// Result type of this module: errors are plain messages naming the quantity that failed.
pub type ApplianceResult<T> = Result<T, String>;

/// International avoirdupois pound [kg] (exact).
pub const LB_KG: f64 = 0.453_592_37;
/// International Table British thermal unit [J] (exact).
pub const BTU_J: f64 = 1_055.055_852_62;
/// Inch [m] (exact).
pub const INCH_M: f64 = 0.0254;
/// One therm [J] (100 000 Btu, International Table).
pub const THERM_J: f64 = 1.0e5 * BTU_J;
/// Standard gravity [m/s^2] (exact, CGPM 1901).
pub const G0_M_S2: f64 = 9.806_65;
/// Stefan-Boltzmann constant [W/(m^2 K^4)] (CODATA 2018, exact in the 2019 SI).
pub const SIGMA_W_M2_K4: f64 = 5.670_374_419e-8;
/// Molar masses [kg/mol], IUPAC 2021 standard atomic weights (H 1.008, C 12.011, O 15.999).
pub const M_H2O_KG_MOL: f64 = 18.015e-3;
/// Methane molar mass [kg/mol].
pub const M_CH4_KG_MOL: f64 = 16.043e-3;
/// Propane molar mass [kg/mol] (the value `fs-gas` builds its LPG streams from).
pub const M_C3H8_KG_MOL: f64 = 44.097e-3;
/// Carbon dioxide molar mass [kg/mol].
pub const M_CO2_KG_MOL: f64 = 44.009e-3;
/// Total hemispherical emissivity near 300 K, Incropera et al., Fundamentals of Heat and Mass
/// Transfer, 6th ed., Table A.11: water 0.96 (a thick layer of a non-metallic liquid such as
/// cooking oil radiates about as water does).
pub const EMISSIVITY_WATER: f64 = 0.96;
/// Stainless steel, typical polished (Incropera Table A.11).
pub const EMISSIVITY_STAINLESS_POLISHED: f64 = 0.17;
/// Aluminium foil, bright (Incropera Table A.11); stands for a cleaned spun-aluminium pot.
pub const EMISSIVITY_ALUMINIUM_BRIGHT: f64 = 0.07;
/// AISI 304 stainless density [kg/m^3] (Incropera Table A.1).
pub const RHO_SS304_KG_M3: f64 = 7_900.0;
/// AISI 304 specific heat at 300 K [J/(kg K)] (Incropera Table A.1).
pub const CP_SS304_300K_J_KG_K: f64 = 477.0;
/// AISI 304 specific heat at 400 K [J/(kg K)] (Incropera Table A.1).
pub const CP_SS304_400K_J_KG_K: f64 = 515.0;
/// 14-gauge stainless sheet, 0.0781 in (manufacturers' standard gauge for stainless steel).
pub const FRYPOT_SHEET_14GA_M: f64 = 0.0781 * INCH_M;
/// Radial rings on the induction coil's pan-heat port.
pub const INDUCTION_RINGS: usize = 4;
/// Inverter drive frequency [Hz] fed to the coil component.
pub const INDUCTION_FREQUENCY_HZ: f64 = 25_000.0;
/// Coil-to-pot gap [m] (glass top plus air) fed to the coil component.
pub const INDUCTION_GAP_M: f64 = 0.004;

/// One committed measured grade: the family, the metric graded, the reference graded against,
/// the verdict its receipt carries and the model's measured error on its primary metric.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradedMetric {
    /// Kitchen family id (`kitchen-claims.json` subsystem).
    pub family: &'static str,
    /// What was graded.
    pub metric: &'static str,
    /// The receipt's `scenario_id`: the reference id (`data/kitchens/references/**/<id>.json`),
    /// with `-idle` appended for the grade of the same report's idle test.
    pub reference: &'static str,
    /// The receipt's verdict.
    pub verdict: &'static str,
    /// The receipt's first metric's `candidate_error`: the model's error against the reference.
    pub error: f64,
    /// Its unit.
    pub error_unit: &'static str,
}

/// Every committed measured grade (`data/kitchens/grades/<family>/receipt.jsonl`). The test
/// `graded_table_matches_the_committed_receipts` keeps this in step with the receipts, so built
/// binaries (WASM included) need no repository access to label their outputs.
pub const GRADED: &[GradedMetric] = &[
    GradedMetric {
        family: "commercial-deep-fryers",
        metric: "astm-f1361-preheat",
        reference: "f1361-electric-fryer-17kw-50lb",
        verdict: "verified-loose-only",
        error: 1.591_364_889,
        error_unit: "K",
    },
    GradedMetric {
        family: "electric-and-induction-ranges",
        metric: "astm-f1521-water-heat-up",
        reference: "f1521-induction-hob-2p6kw",
        verdict: "failed-null-baseline",
        error: 1.654_586_908,
        error_unit: "K",
    },
    GradedMetric {
        family: "gas-ranges-and-woks",
        metric: "astm-f1521-water-heat-up",
        reference: "f1521-gas-open-top-28k",
        verdict: "verified-inside",
        error: 1.647_924_146e-1,
        error_unit: "K",
    },
    GradedMetric {
        family: "cold-chain-walkins-blast-chillers-and-ice-machines",
        metric: "fpt-2013-pan-cooling",
        reference: "fpt2013-tomato-sauce-3in-ice-bath",
        verdict: "verified-inside",
        error: 3.702_238_151e-1,
        error_unit: "K",
    },
    GradedMetric {
        family: "cold-chain-walkins-blast-chillers-and-ice-machines",
        metric: "fpt-2013-pan-cooling",
        reference: "fpt2013-tomato-sauce-3in-walkin-freezer",
        verdict: "failed-null-baseline",
        error: 8.237_101_153e-1,
        error_unit: "K",
    },
    GradedMetric {
        family: "cold-chain-walkins-blast-chillers-and-ice-machines",
        metric: "fpt-2013-pan-cooling",
        reference: "fpt2013-tomato-sauce-3in-walkin-refrigerator",
        verdict: "verified-inside",
        error: 2.565_334_232e-1,
        error_unit: "K",
    },
    GradedMetric {
        family: "commercial-deep-fryers",
        metric: "astm-f1361-heavy-load",
        reference: "f1361-electric-fryer-17kw-50lb-heavy-load",
        verdict: "outside",
        error: 1.734_525_541e1,
        error_unit: "kg/h",
    },
    GradedMetric {
        family: "commercial-deep-fryers",
        metric: "astm-f1361-idle-energy-rate",
        reference: "f1361-electric-fryer-17kw-50lb-idle",
        verdict: "outside",
        error: 1.439_814_815e-2,
        error_unit: "kWh",
    },
    GradedMetric {
        family: "commercial-ovens-and-steamers",
        metric: "astm-f1496-heavy-load",
        reference: "f1496-electric-convection-oven-15kw-5-pan-heavy-load",
        verdict: "outside",
        error: 1.195_078_443e1,
        error_unit: "kg/h",
    },
    GradedMetric {
        family: "commercial-ovens-and-steamers",
        metric: "astm-f2861-heavy-load",
        reference: "f2861-electric-combi-22kw-12-pan-convection-heavy-load",
        verdict: "outside",
        error: 1.751_846_789e1,
        error_unit: "kg/h",
    },
    GradedMetric {
        family: "commercial-ovens-and-steamers",
        metric: "astm-f2861-heavy-load",
        reference: "f2861-electric-combi-22kw-12-pan-steam-heavy-load",
        verdict: "outside",
        error: 2.513_407_823e1,
        error_unit: "kg/h",
    },
    GradedMetric {
        family: "exhaust-hoods-makeup-air-and-hvac",
        metric: "astm-f1704-capture-exhaust",
        reference: "f1704-electric-hot-top-22kw-idle",
        verdict: "outside",
        error: 5.161_154_825e2,
        error_unit: "cfm",
    },
    GradedMetric {
        family: "exhaust-hoods-makeup-air-and-hvac",
        metric: "astm-f1704-capture-exhaust",
        reference: "f1704-gas-hot-top-80k-idle",
        verdict: "outside",
        error: 9.577_725_732e2,
        error_unit: "cfm",
    },
    GradedMetric {
        family: "exhaust-hoods-makeup-air-and-hvac",
        metric: "astm-f1704-capture-exhaust",
        reference: "f1704-gas-underfired-broiler-96k-idle",
        verdict: "outside",
        error: 9.815_537_044e2,
        error_unit: "cfm",
    },
    GradedMetric {
        family: "griddles-charbroilers-and-salamanders",
        metric: "astm-f1275-heavy-load",
        reference: "f1275-electric-griddle-11kw-36in-heavy-load",
        verdict: "outside",
        error: 8.627_138_261,
        error_unit: "kg/h",
    },
    GradedMetric {
        family: "hot-holding-cabinets-and-cambros",
        metric: "astm-f2140-idle-energy-rate",
        reference: "f2140-electric-cabinet-1650w-22ft3-idle",
        verdict: "verified-loose-only",
        error: 4.171_625_137e-3,
        error_unit: "kWh",
    },
    GradedMetric {
        family: "hot-holding-cabinets-and-cambros",
        metric: "astm-f2140-idle-energy-rate",
        reference: "f2140-electric-cabinet-2192w-12ft3-idle",
        verdict: "outside",
        error: 2.100_738_169e-2,
        error_unit: "kWh",
    },
    GradedMetric {
        family: "hot-holding-cabinets-and-cambros",
        metric: "astm-f2140-preheat",
        reference: "f2140-electric-cabinet-1650w-22ft3",
        verdict: "outside",
        error: 4.318_261_607,
        error_unit: "K",
    },
    GradedMetric {
        family: "hot-holding-cabinets-and-cambros",
        metric: "astm-f2140-preheat",
        reference: "f2140-electric-cabinet-2192w-12ft3",
        verdict: "outside",
        error: 3.046_025_244e1,
        error_unit: "K",
    },
];

/// The outputs whose physics a family's committed grades measured: `(output, family)`. Only these
/// carry the family's grade text (`basis_for`); every other output is `ungraded`, whatever its
/// family. A new appliance model, burner style, pan, emission or result shares a family with a
/// graded model without sharing its grade (a salamander is not the F1275 griddle), so it starts
/// out unlisted and is listed here only once a grade measures it.
pub const GRADED_OUTPUTS: &[(&str, &str)] = &[
    // The appliance-day models (fryer, gas hob, induction hob, convection oven, electric
    // griddle, holding cabinet): preheat, idle and load energy.
    ("appliance-day", "commercial-deep-fryers"),
    ("appliance-day", "gas-ranges-and-woks"),
    ("appliance-day", "electric-and-induction-ranges"),
    ("appliance-day", "commercial-ovens-and-steamers"),
    ("appliance-day", "griddles-charbroilers-and-salamanders"),
    ("appliance-day", "hot-holding-cabinets-and-cambros"),
    // Idle energy and what a setback saves: the fryer's idle-energy-rate grade.
    ("idle-energy", "commercial-deep-fryers"),
    // A checkup reads the test the family's grade measured (cold-oil preheat, water heat-up).
    ("checkup", "commercial-deep-fryers"),
    ("checkup", "gas-ranges-and-woks"),
    ("checkup", "electric-and-induction-ranges"),
    // A rush station's cook and recovery times come from the same appliance-day models.
    ("rush-station", "commercial-deep-fryers"),
    ("rush-station", "gas-ranges-and-woks"),
    ("rush-station", "electric-and-induction-ranges"),
    // Pans cooling in walk-ins, blast chillers and ice baths.
    (
        "pan-cooling",
        "cold-chain-walkins-blast-chillers-and-ice-machines",
    ),
    // Pans held hot: the cabinet that holds them (its preheat and idle) is what F2140 graded.
    ("hot-holding", "hot-holding-cabinets-and-cambros"),
    // A hood's capture flow (its plume-heat capture point), graded against F1704's measured
    // capture-and-containment flows.
    ("hood-capture", "exhaust-hoods-makeup-air-and-hvac"),
];

/// `basis` label for `output`, computed by a model of `family`: the family's grades (`basis`)
/// when `GRADED_OUTPUTS` lists the pair, else `ungraded`. Every report's `basis` goes through
/// here; a test fails if a kitchen module calls `basis` directly.
#[must_use]
pub fn basis_for(output: &str, family: &str) -> String {
    if GRADED_OUTPUTS.contains(&(output, family)) {
        basis(family)
    } else {
        "ungraded".to_owned()
    }
}

/// The grade text of `family`: `graded (<metric>: <verdict>)` for each distinct metric and verdict
/// among its committed grades, else `ungraded`. Reports label their outputs with `basis_for`.
#[must_use]
pub fn basis(family: &str) -> String {
    // Several references may grade one metric; each "metric: verdict" is named once.
    let mut grades: Vec<String> = Vec::new();
    for g in GRADED.iter().filter(|g| g.family == family) {
        let label = format!("{}: {}", g.metric, g.verdict);
        if !grades.contains(&label) {
            grades.push(label);
        }
    }
    if grades.is_empty() {
        "ungraded".to_owned()
    } else {
        format!("graded ({})", grades.join("; "))
    }
}

/// Where one appliance sits, for the grade-envelope label: numeric axes in SI units and
/// categories, named as in `data/kitchens/references/grade_envelopes.json`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EnvelopePoint {
    /// Numeric axes (`input_w`, `oil_kg`, `setpoint_k`, `water_kg`, ...).
    pub axes: BTreeMap<String, f64>,
    /// Categories (`heating`, `burner`, `fuel`, `pan`, ...).
    pub categories: BTreeMap<String, String>,
}

impl EnvelopePoint {
    /// This point with numeric axis `name` at `value`.
    #[must_use]
    pub fn axis(mut self, name: &str, value: f64) -> Self {
        self.axes.insert(name.to_owned(), value);
        self
    }

    /// This point with category `name` at `value`.
    #[must_use]
    pub fn category(mut self, name: &str, value: &str) -> Self {
        self.categories.insert(name.to_owned(), value.to_owned());
        self
    }
}

/// One graded reference's envelope: its numeric box and the categories its test covered.
#[derive(Debug, Clone, Copy, PartialEq)]
struct GradeEnvelope {
    reference: &'static str,
    family: &'static str,
    metric: &'static str,
    bounds: &'static [(&'static str, f64, f64)],
    categories: &'static [(&'static str, &'static [&'static str])],
}

// The grade-envelope declaration (frankensim-jm0o9.1.6), extracted at build time from
// `data/kitchens/references/grade_envelopes.json` so built binaries (WASM included) label their
// outputs without repository access or embedding the full annotated JSON prose.
include!(concat!(env!("OUT_DIR"), "/kitchen_grade_envelopes.rs"));

/// The compiled-in envelopes.
fn grade_envelopes() -> Result<&'static [GradeEnvelope], &'static str> {
    Ok(KITCHEN_GRADE_ENVELOPES)
}

/// Why `point` is outside `envelope`, or `None` when it is inside. Axes and categories every
/// envelope of the family names (`common_*`) must be given; the others (a load axis only the
/// heavy-load test has) are checked when given. The box is an `fs_evidence::ValidityDomain`, so a
/// missing or non-finite coordinate fails closed.
fn envelope_miss(
    envelope: &GradeEnvelope,
    point: &EnvelopePoint,
    common_axes: &SmallSet<&str>,
    common_categories: &SmallSet<&str>,
) -> Option<String> {
    let checked: Vec<&(&'static str, f64, f64)> = envelope
        .bounds
        .iter()
        .filter(|(name, ..)| common_axes.contains(*name) || point.axes.contains_key(*name))
        .collect();
    if checked.is_empty() {
        // An empty domain holds no point; say why rather than "outside".
        return Some("none of its axes given".to_owned());
    }
    let domain = checked
        .iter()
        .fold(ValidityDomain::unconstrained(), |d, (name, lo, hi)| {
            d.with((*name).to_owned(), *lo, *hi)
        });
    if !domain.contains(&point.axes) {
        for (name, lo, hi) in &checked {
            match point.axes.get(*name) {
                None => return Some(format!("{name} not given")),
                Some(v) if !(*lo..=*hi).contains(v) => {
                    return Some(format!("{name} {v:.3} not in [{lo:.3}, {hi:.3}]"));
                }
                Some(_) => {}
            }
        }
        return Some("outside its box".to_owned());
    }
    for (name, values) in envelope.categories {
        if !common_categories.contains(*name) && !point.categories.contains_key(*name) {
            continue;
        }
        match point.categories.get(*name) {
            None => return Some(format!("{name} not given")),
            Some(v) if !values.iter().any(|allowed| *allowed == v.as_str()) => {
                return Some(format!("{name} {v} is not {}", values.join(" or ")));
            }
            Some(_) => {}
        }
    }
    None
}

/// The label from `envelopes` (the family's, in any order) for appliances at `points`: the
/// `metric: verdict` of every committed grade whose reference's envelope holds every point, in
/// `GRADED` order, so no card order or precedence promotes a favourable verdict; else `ungraded`
/// with why each envelope missed.
fn envelope_label(family: &str, envelopes: &[&GradeEnvelope], points: &[EnvelopePoint]) -> String {
    fn common<'a>(
        envelopes: &[&'a GradeEnvelope],
        names: impl Fn(&'a GradeEnvelope) -> Vec<&'a str>,
    ) -> SmallSet<&'a str> {
        let mut sets = envelopes
            .iter()
            .map(|&e| names(e).into_iter().collect::<SmallSet<_>>());
        let first = sets.next().unwrap_or_default();
        sets.fold(first, |a, b| a.intersection(&b).copied().collect())
    }
    if points.is_empty() || envelopes.is_empty() {
        return "ungraded (no appliance inside a graded envelope)".to_owned();
    }
    let common_axes = common(envelopes, |e| {
        e.bounds.iter().map(|(n, ..)| *n).collect()
    });
    let common_categories = common(envelopes, |e| {
        e.categories.iter().map(|(n, _)| *n).collect()
    });
    // Each (reference, metric) envelope is its own card: inside any one lends that grade.
    let mut inside = SmallSet::new();
    let mut misses = SmallSet::new();
    for e in envelopes {
        match points
            .iter()
            .find_map(|p| envelope_miss(e, p, &common_axes, &common_categories))
        {
            None => {
                inside.insert((e.reference, e.metric));
            }
            Some(why) => {
                misses.insert(format!("{}: {why}", e.reference));
            }
        }
    }
    let mut grades: Vec<String> = Vec::new();
    for g in GRADED
        .iter()
        .filter(|g| g.family == family && inside.contains(&(g.reference, g.metric)))
    {
        let label = format!("{}: {}", g.metric, g.verdict);
        if !grades.contains(&label) {
            grades.push(label);
        }
    }
    if grades.is_empty() {
        let why: Vec<&str> = misses.iter().map(String::as_str).collect();
        format!(
            "ungraded (outside every graded envelope: {})",
            why.join("; ")
        )
    } else {
        format!("graded ({})", grades.join("; "))
    }
}

/// `basis` label for `output`, computed by a model of `family` for the appliances at `points`
/// (frankensim-jm0o9.2.5): `ungraded` unless `GRADED_OUTPUTS` lists the pair; then the grades of
/// the family's references whose declared envelope holds every point. A grade is lent only to
/// appliances inside its reference's envelope: a 30 kW fryer does not carry the 17 kW F1361 grade.
/// Alternative references combine by union, each lending its own verdict, `outside` included.
#[must_use]
pub fn basis_at_all(output: &str, family: &str, points: &[EnvelopePoint]) -> String {
    if !GRADED_OUTPUTS.contains(&(output, family)) {
        return "ungraded".to_owned();
    }
    match grade_envelopes() {
        Ok(all) => {
            let of_family: Vec<&GradeEnvelope> =
                all.iter().filter(|e| e.family == family).collect();
            envelope_label(family, &of_family, points)
        }
        Err(e) => format!("ungraded (the grade envelopes do not parse: {e})"),
    }
}

/// [`basis_at_all`] for one appliance.
#[must_use]
pub fn basis_at(output: &str, family: &str, point: &EnvelopePoint) -> String {
    basis_at_all(output, family, std::slice::from_ref(point))
}

/// An electric fryer's envelope point: full input at its supply (the element's rating scaled by
/// the supply voltage squared), all its oil, its set point.
#[must_use]
pub fn fryer_envelope_point(spec: &FryerSpec) -> EnvelopePoint {
    let v = spec.supply_v / spec.element_rated_v;
    EnvelopePoint::default()
        .axis("input_w", spec.rated_w * v * v)
        .axis("oil_kg", spec.active_oil_kg + spec.coldzone_oil_kg)
        .axis("setpoint_k", spec.setpoint_k)
        .category("heating", "electric resistance")
}

/// A gas hob burner's envelope point: its HHV input, the water in its pot, its head and fuel.
#[must_use]
pub fn gas_hob_envelope_point(burner: HobBurner, input_hhv_w: f64, pot: &PotSpec) -> EnvelopePoint {
    let style = match burner.style {
        BurnerStyle::OpenTop => "open_top",
        BurnerStyle::Sealed => "sealed",
        BurnerStyle::Infrared => "infrared",
    };
    let fuel = match burner.fuel {
        BurnerFuel::Methane => "natural_gas",
        BurnerFuel::Propane => "propane",
        BurnerFuel::MethanePropaneBlend { .. } => "methane_propane_blend",
    };
    EnvelopePoint::default()
        .axis("input_hhv_w", input_hhv_w)
        .axis("water_kg", pot.water_kg)
        .category("burner", style)
        .category("fuel", fuel)
}

/// An induction zone's envelope point: its input, the water in its pot, its pan.
#[must_use]
pub fn induction_envelope_point(input_w: f64, pot: &PotSpec, pan: PanBase) -> EnvelopePoint {
    let material = match pan.material {
        PanMaterial::TriPlyStainless => "tri_ply_stainless",
        PanMaterial::CastIron => "cast_iron",
        PanMaterial::PureAluminum => "pure_aluminum",
    };
    let base = pan.diameter_m.map_or_else(
        || "the pot's own".to_owned(),
        |d| format!("a {:.0} mm base", d * 1_000.0),
    );
    EnvelopePoint::default()
        .axis("input_w", input_w)
        .axis("water_kg", pot.water_kg)
        .category("pan", material)
        .category("pan_base_diameter", &base)
}

/// A convection oven's envelope point: its measured element input, the full-size pans it holds,
/// its cavity volume, and the mode it runs in (a kitchen-run oven heats by convection). When the
/// opt-in out-of-domain convective+radiative split (`frankensim-jm0o9.2.6`) is active, the mode
/// category explicitly marks the run outside the graded envelope (`convection-split-ungraded`).
#[must_use]
pub fn oven_envelope_point(spec: &OvenSpec, pan_capacity: f64) -> EnvelopePoint {
    let mode = if spec.food_face_split.is_some() {
        "convection-split-ungraded"
    } else {
        "convection"
    };
    EnvelopePoint::default()
        .axis("input_w", spec.element_w)
        .axis("pan_capacity", pan_capacity)
        .axis("cavity_m3", spec.volume_m3())
        .category("mode", mode)
}

/// An electric griddle's envelope point: its input (every zone's element), its cooking-surface
/// area and the set point it holds.
#[must_use]
pub fn griddle_envelope_point(spec: &GriddleSpec, setpoint_k: f64) -> EnvelopePoint {
    EnvelopePoint::default()
        .axis("input_w", spec.zone_w * spec.zones as f64)
        .axis("surface_m2", spec.area_m2())
        .axis("setpoint_k", setpoint_k)
}

/// A holding cabinet's envelope point, as the cooling validator places a cabinet holder: its
/// input (element and humidity element), its interior volume and whether it has humidity
/// hardware. The F2140 envelopes also need its mean draw while holding over that input, which
/// its day decides ([`DayAppliance::day_envelope_point`]).
#[must_use]
pub fn cabinet_envelope_point(spec: &CabinetSpec, rh_set: Option<f64>) -> EnvelopePoint {
    let humidity = if rh_set.is_some() || spec.humidity_w > 0.0 {
        "humidified"
    } else {
        "dry"
    };
    EnvelopePoint::default()
        .axis("input_w", spec.element_w + spec.humidity_w)
        .axis("volume_m3", spec.interior_volume_m3())
        .category("humidity_hardware", humidity)
}

/// What the F1275 envelope's `food` category reads for a griddle day's loads: `1/4 lb 80/20 beef
/// patties` when every load is the 80/20 ground-beef patty card in quarter-pound pieces (within
/// 1 %, a piece's mass from its slab and the card's reference density), else each card and piece
/// mass the day cooks; `None` on a day with no loads, which cooks no food a grade measured.
#[must_use]
pub fn griddle_food(loads: &[FoodLoad]) -> Option<String> {
    const QUARTER_POUND_KG: f64 = 0.25 * LB_KG;
    let foods: SmallSet<String> = loads
        .iter()
        .map(|l| {
            let piece_kg = match l.food.geometry {
                FoodGeometry::Slab {
                    thickness_m,
                    area_m2,
                    ..
                } => l
                    .food
                    .card
                    .get("proximate", "rho_ref_20c")
                    .ok()
                    .map(|rho| rho * thickness_m * area_m2),
                _ => None,
            };
            match piece_kg {
                Some(kg)
                    if l.food.card.id == "beef-ground-80-20-patty"
                        && (kg / QUARTER_POUND_KG - 1.0).abs() <= 0.01 =>
                {
                    "1/4 lb 80/20 beef patties".to_owned()
                }
                Some(kg) => format!("{} in {:.0} g pieces", l.food.card.id, kg * 1.0e3),
                None => l.food.card.id.clone(),
            }
        })
        .collect();
    (!foods.is_empty()).then(|| foods.into_iter().collect::<Vec<_>>().join(", "))
}

/// Fahrenheit to kelvin.
#[must_use]
pub fn f_to_k(f: f64) -> f64 {
    (f - 32.0) / 1.8 + 273.15
}

/// Kelvin to Fahrenheit.
#[must_use]
pub fn k_to_f(k: f64) -> f64 {
    (k - 273.15) * 1.8 + 32.0
}

/// Deterministic execution context for one appliance computation.
pub fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: 2_083,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

// ---------------------------------------------------------------------------------------------
// Natural convection and radiation to room air
// ---------------------------------------------------------------------------------------------

/// Natural-convection heat-transfer coefficient from the first correlation that admits the
/// Rayleigh number. `Ok(None)` when every card refuses it as below its range, where the
/// temperature difference is a fraction of a kelvin, and at `ra == 0`, where equal temperatures
/// drive no buoyant flow at all.
///
/// # Errors
/// Any other refusal, or a Rayleigh number above every admitted card.
pub fn natural_h(
    ids: &[CorrelationId],
    ra: f64,
    pr: f64,
    k: f64,
    l: f64,
) -> ApplianceResult<Option<f64>> {
    if ra == 0.0 {
        return Ok(None);
    }
    let on_ra = |violations: &[DomainViolation], below: bool| {
        violations.iter().all(|v| {
            v.axis == "Ra"
                && v.value
                    .is_some_and(|x| if below { x < v.low } else { x > v.high })
        })
    };
    let mut all_below = true;
    for &id in ids {
        match evaluate_convection(id, CorrelationInputs::natural(ra, pr)) {
            Ok(nu) => return Ok(Some(nu.evidence().value * k / l)),
            Err(CorrelationError::OutOfDomain { violations, .. }) if on_ra(&violations, true) => {}
            Err(CorrelationError::OutOfDomain { violations, .. }) if on_ra(&violations, false) => {
                all_below = false;
            }
            Err(e) => return Err(format!("{id:?} refused Ra={ra:e}, Pr={pr}: {e:?}")),
        }
    }
    if all_below {
        Ok(None)
    } else {
        Err(format!(
            "Ra={ra:e} lies above every admitted correlation {ids:?}"
        ))
    }
}

/// Room-air film properties at the mean of surface and room (US Standard Atmosphere 1976 dry
/// air).
pub struct AirFilm {
    /// Thermal conductivity [W/(m K)].
    pub k: f64,
    /// Prandtl number.
    pub pr: f64,
    /// `g beta / (nu alpha)` [1/(K m^3)]; `beta = 1/T` for this ideal gas.
    pub buoyancy: f64,
}

/// Air film properties between a surface at `t_wall_k` and room air at `t_room_k`.
///
/// # Errors
/// The air model refuses the state.
pub fn air_film(t_wall_k: f64, t_room_k: f64, p_pa: f64) -> ApplianceResult<AirFilm> {
    let t_film = 0.5 * (t_wall_k + t_room_k);
    let air = GasState::try_new(&GasSpec::dry_air_ussa1976(), t_film, p_pa)
        .map_err(|e| format!("USSA 1976 dry air at {t_film} K: {e:?}"))?;
    let nu = air.dynamic_viscosity / air.density;
    let alpha = air.thermal_conductivity / (air.density * air.specific_heat_cp);
    Ok(AirFilm {
        k: air.thermal_conductivity,
        pr: air.prandtl,
        buoyancy: G0_M_S2 / t_film / (nu * alpha),
    })
}

/// The fryer vat's exposed surfaces: the oil's free surface and the frypot side walls beside the
/// active oil.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VatGeometry {
    /// Vat width [m].
    pub width_m: f64,
    /// Vat depth (front to back) [m].
    pub depth_m: f64,
    /// Height of the active oil column, which wets the side walls the loss is counted on [m].
    pub wetted_h_m: f64,
}

/// Heat lost [W] by the vat at oil temperature `t_k`: the free surface by natural convection
/// (ASHRAE horizontal-plate cards, `L = A/P`) and radiation; the frypot side walls beside the
/// active oil, at the oil temperature, by natural convection (Churchill-Chu vertical plate,
/// `L` = wetted height) and radiation. `below` counts evaluations where a surface sat below every
/// card's Rayleigh range. At or below room temperature only radiation is counted.
///
/// # Errors
/// A correlation refuses its inputs, or the air model refuses the film state.
pub fn vat_loss_w(
    t_k: f64,
    room_k: f64,
    g: VatGeometry,
    p_pa: f64,
    below: &mut usize,
) -> ApplianceResult<f64> {
    let top = g.width_m * g.depth_m;
    let perimeter = 2.0 * (g.width_m + g.depth_m);
    let walls = perimeter * g.wetted_h_m;
    let mut loss = vat_radiant_w(t_k, room_k, g);
    let dt = t_k - room_k;
    if dt <= 0.0 {
        return Ok(loss);
    }
    let air = air_film(t_k, room_k, p_pa)?;
    let l_top = top / perimeter;
    let cards = [
        CorrelationId::HorizontalPlateUnstableLaminar,
        CorrelationId::HorizontalPlateUnstableTurbulent,
    ];
    match natural_h(
        &cards,
        air.buoyancy * dt * l_top.powi(3),
        air.pr,
        air.k,
        l_top,
    )? {
        Some(h) => loss += h * top * dt,
        None => *below += 1,
    }
    let l_wall = g.wetted_h_m;
    match natural_h(
        &[CorrelationId::ChurchillChuVerticalPlate],
        air.buoyancy * dt * l_wall.powi(3),
        air.pr,
        air.k,
        l_wall,
    )? {
        Some(h) => loss += h * walls * dt,
        None => *below += 1,
    }
    Ok(loss)
}

/// Grey-body radiation [W] from `area` at `t_k` to a room at `room_k`.
fn grey_radiation_w(eps: f64, area: f64, t_k: f64, room_k: f64) -> f64 {
    eps * SIGMA_W_M2_K4 * (t_k.powi(4) - room_k.powi(4)) * area
}

/// The radiative part [W] of [`vat_loss_w`]: the oil's free surface and the wetted frypot walls
/// at the oil temperature, grey bodies facing the room. It leaves as radiation, so a hood does
/// not capture it.
#[must_use]
pub fn vat_radiant_w(t_k: f64, room_k: f64, g: VatGeometry) -> f64 {
    let top = g.width_m * g.depth_m;
    let walls = 2.0 * (g.width_m + g.depth_m) * g.wetted_h_m;
    grey_radiation_w(EMISSIVITY_WATER, top, t_k, room_k)
        + grey_radiation_w(EMISSIVITY_STAINLESS_POLISHED, walls, t_k, room_k)
}

/// The radiative part [W] of [`lid_loss_w`] plus [`side_loss_w`] for a pot at `t_k`.
#[must_use]
pub fn pot_radiant_w(t_k: f64, room_k: f64, pot: &PotSpec) -> f64 {
    grey_radiation_w(
        pot.emissivity,
        PI * pot.diameter_m * pot.height_m,
        t_k,
        room_k,
    ) + grey_radiation_w(
        pot.emissivity,
        PI * pot.diameter_m * pot.diameter_m / 4.0,
        t_k,
        room_k,
    )
}

/// Heat lost [W] by a horizontal upward-facing disc (a pot lid) to room air: natural convection
/// by the ASHRAE/Lloyd-Moran plate cards (`L = A/P`) plus grey radiation to the room.
///
/// # Errors
/// A correlation refuses its inputs, or the air model refuses the film state.
pub fn lid_loss_w(
    t_k: f64,
    room_k: f64,
    d_m: f64,
    eps: f64,
    p_pa: f64,
    below: &mut usize,
) -> ApplianceResult<f64> {
    let area = PI * d_m * d_m / 4.0;
    let radiation = grey_radiation_w(eps, area, t_k, room_k);
    let dt = t_k - room_k;
    if dt == 0.0 {
        return Ok(radiation);
    }
    let l = d_m / 4.0;
    let air = air_film(t_k, room_k, p_pa)?;
    let ra = air.buoyancy * dt.abs() * l.powi(3);
    let cards: &[CorrelationId] = if dt > 0.0 {
        &[
            CorrelationId::HorizontalPlateUnstableLaminar,
            CorrelationId::HorizontalPlateUnstableTurbulent,
        ]
    } else {
        &[CorrelationId::HorizontalPlateStable]
    };
    Ok(match natural_h(cards, ra, air.pr, air.k, l)? {
        Some(h) => radiation + h * area * dt,
        None => {
            *below += 1;
            radiation
        }
    })
}

/// Heat lost [W] by a pot's vertical side wall to room air: Churchill-Chu plate (`L` = height,
/// valid while the diameter is large against the boundary layer) plus grey radiation.
///
/// # Errors
/// A correlation refuses its inputs, or the air model refuses the film state.
pub fn side_loss_w(
    t_k: f64,
    room_k: f64,
    d_m: f64,
    h_m: f64,
    eps: f64,
    p_pa: f64,
    below: &mut usize,
) -> ApplianceResult<f64> {
    let area = PI * d_m * h_m;
    let radiation = grey_radiation_w(eps, area, t_k, room_k);
    let dt = t_k - room_k;
    if dt == 0.0 {
        return Ok(radiation);
    }
    let air = air_film(t_k, room_k, p_pa)?;
    let ra = air.buoyancy * dt.abs() * h_m.powi(3);
    Ok(
        match natural_h(
            &[CorrelationId::ChurchillChuVerticalPlate],
            ra,
            air.pr,
            air.k,
            h_m,
        )? {
            Some(h) => radiation + h * area * dt,
            None => {
                *below += 1;
                radiation
            }
        },
    )
}

// ---------------------------------------------------------------------------------------------
// Fryer vat (F0.1)
// ---------------------------------------------------------------------------------------------

/// An electric open deep-fat fryer, as the vat model needs it.
#[derive(Debug, Clone, PartialEq)]
pub struct FryerSpec {
    /// Nameplate input [W] at the element rating voltage.
    pub rated_w: f64,
    /// Voltage the elements are rated at [V].
    pub element_rated_v: f64,
    /// Supply voltage at the fryer [V].
    pub supply_v: f64,
    /// Oil in the fry zone above the elements [kg].
    pub active_oil_kg: f64,
    /// Oil in the cold zone below the elements [kg].
    pub coldzone_oil_kg: f64,
    /// Vat inside width [m].
    pub vat_width_m: f64,
    /// Vat inside depth, front to back [m].
    pub vat_depth_m: f64,
    /// Vat height [m].
    pub vat_height_m: f64,
    /// Oil temperature the thermostat holds [K] (also sets the frypot steel's specific heat, at
    /// the middle of the span from the start temperature to it).
    pub setpoint_k: f64,
    /// Frypot stainless sheet thickness [m].
    pub frypot_sheet_m: f64,
    /// Thermostat switching differential [K] (on below `setpoint - d/2`, off above
    /// `setpoint + d/2`, on the sensor temperature).
    pub thermostat_differential_k: f64,
    /// Thermostat sensor time constant [s] (first-order lag behind the fry-zone oil).
    pub sensor_tau_s: f64,
    /// The frying oil: its card sets density, heat capacity, smoke point and aging rates.
    pub oil: OilCardV1,
}

impl FryerSpec {
    /// Power the elements deliver at full input [W]: resistive elements scale with the square of
    /// the voltage, so a 240 V element on a 208 V supply gives `(208/240)^2 = 75.1 %`.
    #[must_use]
    pub fn full_input_w(&self) -> f64 {
        self.rated_w * (self.supply_v / self.element_rated_v).powi(2)
    }

    /// Refuse a spec the vat model cannot represent.
    ///
    /// # Errors
    /// A non-finite or non-positive quantity, or a setpoint at or above the fresh oil's smoke
    /// point (the oil card's `t_smoke_fresh_k`).
    pub fn validate(&self) -> ApplianceResult<()> {
        for (name, v) in [
            ("rated_w", self.rated_w),
            ("element_rated_v", self.element_rated_v),
            ("supply_v", self.supply_v),
            ("active_oil_kg", self.active_oil_kg),
            ("coldzone_oil_kg", self.coldzone_oil_kg),
            ("vat_width_m", self.vat_width_m),
            ("vat_depth_m", self.vat_depth_m),
            ("vat_height_m", self.vat_height_m),
            ("setpoint_k", self.setpoint_k),
            ("frypot_sheet_m", self.frypot_sheet_m),
            ("thermostat_differential_k", self.thermostat_differential_k),
            ("sensor_tau_s", self.sensor_tau_s),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("fryer {name} must be finite and positive, got {v}"));
            }
        }
        if self.setpoint_k >= self.oil.t_smoke_fresh_k {
            return Err(format!(
                "fryer setpoint {:.1} F is at or above the oil's smoke point {:.1} F",
                k_to_f(self.setpoint_k),
                k_to_f(self.oil.t_smoke_fresh_k)
            ));
        }
        Ok(())
    }
}

/// One committed vat step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VatStep {
    /// Step length the vat took [s] (it may shorten the requested step).
    pub dt_s: f64,
    /// Fry-zone oil temperature at the start and end of the step [K].
    pub t_liq_before_k: f64,
    /// Fry-zone oil temperature at the end of the step [K].
    pub t_liq_after_k: f64,
    /// Cold-zone oil temperature at the start of the step [K].
    pub t_coldzone_before_k: f64,
    /// Cold-zone oil temperature at the end of the step [K].
    pub t_coldzone_after_k: f64,
    /// Heat lost to the room during the committed step [W].
    pub loss_w: f64,
    /// The part of `loss_w` that leaves as radiation [W] ([`vat_radiant_w`] at the same oil
    /// temperature, scaled the same way); the rest is natural convection into the air above.
    pub radiant_w: f64,
    /// Energy that entered through the ports [J] (first-law audit).
    pub port_energy_in_j: f64,
    /// First-law balance defect of the step [J].
    pub balance_defect_j: f64,
    /// Mass that entered through the ports [kg] (mass audit).
    pub port_mass_in_kg: f64,
    /// Requested steps the vat shortened before committing this one.
    pub shortened: usize,
    /// Loss evaluations below every correlation's Rayleigh range (attempts included).
    pub below: usize,
}

/// The matter the food in a vat exchanges with its oil over a step, as rates
/// (frankensim-jm0o9.2.8).
///
/// The water the food gives off enters through the vessel's liquid port, carrying exactly the
/// enthalpy the food booked for it leaving: fs-porous and fs-multiphase put water vapour on one
/// formation datum, so the food's joules are the vat's, and nothing is counted twice. The vessel
/// flashes that water within the step (the oil is far above its bubble point), so the oil pays
/// its superheat to the oil's temperature, and the open vent takes it out in the next step. The
/// liquid port, not the vapour port, because the vessel's hydrolysis reads the port's gross
/// inflow, which the vent's outflow would offset on the vapour port. The oil the food carries
/// off leaves at the vat's own oil enthalpy: the two crates' oil formation enthalpies differ,
/// and the vat's oil must not change temperature by leaving.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VatFoodStreams {
    /// Water (with any pore gas) the food gives off into the oil [kg/s].
    pub water_kg_s: f64,
    /// The enthalpy that water carries, as the food booked it leaving [W]
    /// (janaf-298.15K-formation).
    pub water_enthalpy_w: f64,
    /// Oil the food takes out of the vat [kg/s].
    pub oil_kg_s: f64,
}

impl VatFoodStreams {
    /// The vessel's liquid-port wire for these streams, the oil leaving at `oil_k` on the vat's
    /// own oil card.
    fn liquid_wire(&self, oil: Option<&OilCardV1>, oil_k: f64) -> [f64; LIQUID_STREAM_WIDTH] {
        let mut wire = MultiphaseVesselComponent::liquid_stream_for_pure_species(
            2,
            -self.oil_kg_s,
            oil_k,
            oil,
        );
        wire[STREAM_MASS_RATE] += self.water_kg_s;
        wire[STREAM_ENTHALPY_RATE] += self.water_enthalpy_w;
        wire[STREAM_CARRIED] += self.water_kg_s;
        wire
    }
}

/// The `fs-multiphase` deep-fryer vat set up from a [`FryerSpec`].
pub struct FryerVat {
    vat: MultiphaseVesselComponent,
    /// Current vat state.
    pub state: MultiphaseVesselState,
    outputs: Vec<f64>,
    geometry: VatGeometry,
    /// Number of immersed food batch channels (baskets).
    pub baskets: usize,
    /// Stratified fry-zone to cold-zone conductance [W/K].
    pub cold_zone_ua_w_k: f64,
    /// Frypot steel beside the active oil [kg].
    pub frypot_kg: f64,
    /// Its heat capacity [J/K].
    pub frypot_c_j_k: f64,
    /// Its specific heat [J/(kg K)].
    pub cp_steel_j_kg_k: f64,
    /// Temperature the steel's specific heat is taken at [K].
    pub t_mid_k: f64,
    /// Multiplier on the modelled heat loss to the room (1 for the model as graded; a checkup
    /// fits it to a vat losing more, from a missing lid or damaged insulation).
    pub loss_scale: f64,
}

impl FryerVat {
    /// Build the vat, the spec's oil at `t0_k` in both zones, the frypot steel beside the active
    /// oil following the oil temperature.
    ///
    /// # Errors
    /// The vessel component refuses the configuration or the initial state.
    pub fn new(spec: &FryerSpec, t0_k: f64) -> ApplianceResult<Self> {
        let oil = spec.oil.clone();
        let top = spec.vat_width_m * spec.vat_depth_m;
        let perimeter = 2.0 * (spec.vat_width_m + spec.vat_depth_m);
        let t0 = t0_k;
        let rho0 = oil.rho_ref_kg_m3 + oil.drho_dt_kg_m3_k * (t0 - oil.t_ref_k);
        let geometry = VatGeometry {
            width_m: spec.vat_width_m,
            depth_m: spec.vat_depth_m,
            wetted_h_m: spec.active_oil_kg / (rho0 * top),
        };
        // Frypot steel beside the active oil follows the oil (thin sheet, oil-side film far
        // stronger than the air side); specific heat at the middle of the span from the start
        // temperature to the set point.
        let t_mid = 0.5 * (t0 + spec.setpoint_k);
        let cp_steel = CP_SS304_300K_J_KG_K
            + (CP_SS304_400K_J_KG_K - CP_SS304_300K_J_KG_K) * (t_mid - 300.0) / 100.0;
        let frypot_kg = RHO_SS304_KG_M3 * spec.frypot_sheet_m * perimeter * geometry.wetted_h_m;
        let frypot_c = frypot_kg * cp_steel;

        let mut config = MultiphaseVesselConfig::deep_fryer_default(oil.clone());
        config.base_area_m2 = top;
        config.free_surface_area_m2 = top;
        config.fond_area_m2 = top;
        config.vessel_height_m = spec.vat_height_m;
        config.dry_vessel_heat_capacity_j_k = frypot_c;
        let (baskets, cz_ua) = (config.immersed_batch_count, config.cold_zone_ua_w_k);
        let vat =
            MultiphaseVesselComponent::new(config).map_err(|e| format!("fryer vat: {e:?}"))?;
        let state = vat
            .initial_state(VesselInitialStateV1::oil_fryer(
                &oil,
                spec.active_oil_kg,
                spec.coldzone_oil_kg,
                t0,
                t0,
            ))
            .map_err(|e| format!("fryer vat initial state: {e:?}"))?;
        let outputs = vec![0.0; vat.layout().output_len()];
        Ok(Self {
            vat,
            state,
            outputs,
            geometry,
            baskets,
            cold_zone_ua_w_k: cz_ua,
            frypot_kg,
            frypot_c_j_k: frypot_c,
            cp_steel_j_kg_k: cp_steel,
            t_mid_k: t_mid,
            loss_scale: 1.0,
        })
    }

    /// The vessel component.
    #[must_use]
    pub const fn vat(&self) -> &MultiphaseVesselComponent {
        &self.vat
    }

    /// The exposed-surface geometry the loss is computed on.
    #[must_use]
    pub const fn geometry(&self) -> VatGeometry {
        self.geometry
    }

    /// Heat lost to the room [W] at oil temperature `t_k`.
    ///
    /// # Errors
    /// See [`vat_loss_w`].
    pub fn loss_w(
        &self,
        t_k: f64,
        room_k: f64,
        p_pa: f64,
        below: &mut usize,
    ) -> ApplianceResult<f64> {
        Ok(self.loss_scale * vat_loss_w(t_k, room_k, self.geometry, p_pa, below)?)
    }

    /// Commit one step of at most `dt_max_s`: the elements put `heater_w` into the fry-zone oil,
    /// the vat loses heat to the room at its current temperature, `q_food_w` (one entry per
    /// basket, positive into the oil; empty for no food) exchanges heat with immersed food, and
    /// `streams` brings the food's water in and takes the oil it carries off out (zero for no
    /// food; the oil at the vat's temperature at the start of the step). The first law, mass,
    /// carried species and hydrolysis stoichiometry of the committed step are audited.
    ///
    /// # Errors
    /// The vessel refuses the inputs or the step, an audit fails, or the food slice has the wrong
    /// length.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt_max_s: f64,
        heater_w: f64,
        q_food_w: &[f64],
        streams: VatFoodStreams,
        room_k: f64,
        p_pa: f64,
        cx: &Cx<'_>,
    ) -> ApplianceResult<VatStep> {
        let no_food;
        let food: &[f64] = if q_food_w.is_empty() {
            no_food = vec![0.0; self.baskets];
            &no_food
        } else if q_food_w.len() == self.baskets {
            q_food_w
        } else {
            return Err(format!(
                "fryer food heat has {} entries, the vat has {} baskets",
                q_food_w.len(),
                self.baskets
            ));
        };
        let (mut dt, mut shortened, mut below) = (dt_max_s, 0usize, 0usize);
        loop {
            let temp = self.state.t_liq_k;
            let loss = self.loss_scale * vat_loss_w(temp, room_k, self.geometry, p_pa, &mut below)?;
            let radiant = self.loss_scale * vat_radiant_w(temp, room_k, self.geometry);
            let liquid = streams.liquid_wire(self.vat.config().oil.as_ref(), temp);
            let inputs = self
                .vat
                .open_vent_inputs(
                    &self.state,
                    dt,
                    heater_w - loss,
                    food,
                    liquid,
                    [0.0; VAPOR_STREAM_WIDTH],
                    0.0,
                    p_pa,
                    OpenVentSpecV1::open_fryer(),
                )
                .map_err(|e| format!("vat inputs: {e:?}"))?;
            let mut next = self.state.clone();
            let receipt = match self
                .vat
                .propose(&self.state, dt, &inputs, &mut next, &mut self.outputs, cx)
                .map_err(|e| format!("vat step: {e:?}"))?
            {
                Proposal::Step(receipt) => receipt,
                Proposal::Shorten { dt_s } => {
                    if !(dt_s > 0.0 && dt_s < dt) {
                        return Err(format!("the vat asked for a step of {dt_s} s from {dt} s"));
                    }
                    dt = dt_s;
                    shortened += 1;
                    continue;
                }
            };
            let vat = &self.vat;
            let (e_old, e_new) = (
                vat.stored_energy_j(&self.state)
                    .map_err(|e| format!("stored energy: {e:?}"))?,
                vat.stored_energy_j(&next)
                    .map_err(|e| format!("stored energy: {e:?}"))?,
            );
            let audit = audit_step(
                vat.ports(),
                vat.layout(),
                dt,
                &inputs,
                &self.outputs,
                &receipt,
                e_old,
                e_new,
            )
            .map_err(|e| format!("vat first-law audit: {e:?}"))?;
            let mass = audit_mass_step(
                vat.ports(),
                vat.layout(),
                dt,
                &inputs,
                &self.outputs,
                vat.stored_mass_kg(&self.state)
                    .map_err(|e| format!("stored mass: {e:?}"))?,
                vat.stored_mass_kg(&next)
                    .map_err(|e| format!("stored mass: {e:?}"))?,
            )
            .map_err(|e| format!("vat mass audit: {e:?}"))?
            .ok_or("the vat must expose its mass")?;
            let mut productions = Vec::with_capacity(vat.layout().carried_len());
            for carried in 0..vat.layout().carried_len() {
                let production = vat
                    .carried_production(&self.state, &next, dt, carried)
                    .map_err(|e| format!("carried production: {e:?}"))?;
                audit_carried_step_with_production(
                    vat.ports(),
                    vat.layout(),
                    dt,
                    &inputs,
                    &self.outputs,
                    carried,
                    vat.stored_carried_quantity(&self.state, carried)
                        .map_err(|e| format!("carried inventory: {e:?}"))?,
                    vat.stored_carried_quantity(&next, carried)
                        .map_err(|e| format!("carried inventory: {e:?}"))?,
                    production,
                )
                .map_err(|e| format!("carried slot {carried}: {e:?}"))?;
                productions.push(production);
            }
            audit_carried_reactions(vat.layout(), &productions, vat.reaction_basis())
                .map_err(|e| format!("hydrolysis must close mass and C/H/O: {e:?}"))?;
            let step = VatStep {
                dt_s: dt,
                t_liq_before_k: self.state.t_liq_k,
                t_liq_after_k: next.t_liq_k,
                t_coldzone_before_k: self.state.t_coldzone_k,
                t_coldzone_after_k: next.t_coldzone_k,
                loss_w: loss,
                radiant_w: radiant,
                port_energy_in_j: audit.port_energy_in_j,
                balance_defect_j: audit.balance_defect_j,
                port_mass_in_kg: mass.port_mass_in_kg,
                shortened,
                below,
            };
            self.state = next;
            return Ok(step);
        }
    }

    /// Total polar materials of the oil [%] (the vessel's oil-aging state).
    #[must_use]
    pub fn tpm_pct(&self) -> f64 {
        self.outputs
            .get(self.probe_offset() + fs_multiphase::PROBE_TPM_PCT)
            .copied()
            .unwrap_or(f64::NAN)
    }

    /// Free fatty acids of the oil [%].
    #[must_use]
    pub fn ffa_pct(&self) -> f64 {
        self.outputs
            .get(self.probe_offset() + fs_multiphase::PROBE_FFA_PCT)
            .copied()
            .unwrap_or(f64::NAN)
    }

    fn probe_offset(&self) -> usize {
        self.outputs.len() - fs_multiphase::VESSEL_PROBE_COUNT
    }
}

// ---------------------------------------------------------------------------------------------
// Range tops (F0.2): lumped pot load, heat-up integrator, gas burner, induction coil
// ---------------------------------------------------------------------------------------------

/// IF97 liquid water at `(p, T)`.
///
/// # Errors
/// IF97 refuses the state.
pub fn water_liquid(p_pa: f64, t_k: f64) -> ApplianceResult<If97State> {
    If97State::at_pressure_temperature(
        Pressure::new(p_pa),
        Temperature::new(t_k),
        If97Region::Region1,
    )
    .map_err(|e| format!("IF97 liquid water at {t_k} K, {p_pa} Pa: {e:?}"))
}

/// `(id, card text)` for each cooking-oil/fat card compiled into the build (`frankensim-jm0o9.3.7`).
macro_rules! oil_cards {
    ($($id:literal),* $(,)?) => {
        &[$((
            $id,
            include_str!(concat!(
                "../../../data/matdb/kitchen-v1/oils/",
                $id,
                "/constitutive.tsv"
            )),
        )),*]
    };
}

/// All 8 cooking-oil and fat cards under `data/matdb/kitchen-v1/oils/`, compiled in so native and
/// browser builds load the same bytes via [`OilCardV1::from_cooking_oil_card`].
pub const EMBEDDED_OIL_CARDS: &[(&str, &str)] = oil_cards![
    "butter-salted",
    "butter-unsalted",
    "clarified-butter-ghee",
    "fat-pork-lard-tallow",
    "oil-canola-refined",
    "oil-olive-extra-virgin",
    "oil-peanut-refined",
    "oil-soybean-refined",
];

/// `(id, card text)` for each cookware boiling-surface card compiled into the build.
macro_rules! cookware_surface_cards {
    ($($id:literal),* $(,)?) => {
        &[$((
            $id,
            include_str!(concat!(
                "../../../data/matdb/kitchen-v1/surfaces/",
                $id,
                "/constitutive.tsv"
            )),
        )),*]
    };
}

/// Cookware surface cards under `data/matdb/kitchen-v1/surfaces/`, sorted for binary search.
pub const EMBEDDED_COOKWARE_SURFACE_CARDS: &[(&str, &str)] = cookware_surface_cards![
    "cookware-aluminum-anodized",
    "cookware-aluminum-bare",
    "cookware-borosilicate-glass",
    "cookware-brass",
    "cookware-carbon-steel",
    "cookware-cast-iron-bare",
    "cookware-cast-iron-seasoned",
    "cookware-chrome-griddle",
    "cookware-copper",
    "cookware-cordierite-hearth",
    "cookware-enamel-porcelain",
    "cookware-ptfe-nonstick",
    "cookware-ss304",
    "cookware-ss304-ground-polished",
    "cookware-ss316-etched",
    "cookware-tin-lined-copper",
];

fn parse_card_dims(unit: &str) -> ApplianceResult<Dims> {
    match unit {
        "1" | "deg" => Ok(Dims::NONE),
        "m" => Ok(Dims([1, 0, 0, 0, 0, 0])),
        "K" => Ok(Dims([0, 0, 0, 1, 0, 0])),
        "s^-1" => Ok(Dims([0, 0, -1, 0, 0, 0])),
        "Pa" => Ok(Dims([-1, 1, -2, 0, 0, 0])),
        "Pa*s" => Ok(Dims([-1, 1, -1, 0, 0, 0])),
        "kg/m^3" => Ok(Dims([-3, 1, 0, 0, 0, 0])),
        "kg/m^3/K" => Ok(Dims([-3, 1, 0, -1, 0, 0])),
        "J/kg/K" => Ok(Dims([2, 0, -2, -1, 0, 0])),
        "J/kg/K^2" => Ok(Dims([2, 0, -2, -2, 0, 0])),
        "W/m/K" => Ok(Dims([1, 1, -3, -1, 0, 0])),
        "W/m/K^2" => Ok(Dims([1, 1, -3, -2, 0, 0])),
        "W/m^2/K" => Ok(Dims([0, 1, -3, -1, 0, 0])),
        "m^2*K/W" => Ok(Dims([0, -1, 3, 1, 0, 0])),
        "J/mol" => Ok(Dims([2, 1, -2, 0, 0, -1])),
        "N/m" | "J/m^2" => Ok(Dims([0, 1, -2, 0, 0, 0])),
        "N/m/K" => Ok(Dims([0, 1, -2, -1, 0, 0])),
        other => Err(format!("unsupported constitutive card unit {other:?}")),
    }
}

fn parse_constitutive_tsv_card(
    card_id: &str,
    text: &str,
    model_key: &str,
) -> ApplianceResult<ConstitutiveModelCard> {
    let mut lines = text.lines();
    if lines.next() != Some("frankensim.constitutive-source.v1") {
        return Err(format!(
            "card {card_id}: not a frankensim.constitutive-source.v1 file"
        ));
    }
    let mut law_id: Option<String> = None;
    let mut law_version = 1_u32;
    let mut state_schema_version = 0_u32;
    let mut initial_state = InitialStatePolicy::ZeroInternalState;
    let mut parameters = BTreeMap::new();
    let mut validity = ValidityDomain::unconstrained();
    for (idx, line) in lines.enumerate() {
        let ln = idx + 2;
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        match f.first().copied() {
            Some("model") if f.len() == 7 && f[1] == model_key => {
                law_id = Some(f[2].to_owned());
                law_version = f[3]
                    .parse::<u32>()
                    .map_err(|e| format!("card {card_id}:{ln} law_version: {e}"))?;
                state_schema_version = f[4]
                    .parse::<u32>()
                    .map_err(|e| format!("card {card_id}:{ln} state_schema_version: {e}"))?;
                initial_state = match f[5] {
                    "zero" => InitialStatePolicy::ZeroInternalState,
                    "declared" => InitialStatePolicy::RequiresDeclaredState,
                    other => {
                        return Err(format!(
                            "card {card_id}:{ln}: unknown initial state policy {other:?}"
                        ));
                    }
                };
            }
            Some("parameter") if f.len() == 5 && f[1] == model_key => {
                let value = f[3]
                    .parse::<f64>()
                    .map_err(|e| format!("card {card_id}:{ln} param {}: {e}", f[2]))?;
                let dims = parse_card_dims(f[4])?;
                parameters.insert(f[2].to_owned(), LawParameter { value, dims });
            }
            Some("validity") if f.len() == 6 && f[1] == model_key => {
                let lo = f[3]
                    .parse::<f64>()
                    .map_err(|e| format!("card {card_id}:{ln} validity lo: {e}"))?;
                let hi = f[4]
                    .parse::<f64>()
                    .map_err(|e| format!("card {card_id}:{ln} validity hi: {e}"))?;
                let _ = parse_card_dims(f[5])?;
                validity = validity.with(f[2], lo, hi);
            }
            _ => {}
        }
    }
    let law = law_id.ok_or_else(|| format!("card {card_id}: missing model `{model_key}`"))?;
    let card = ConstitutiveModelCard {
        law: LawId(law),
        law_version,
        parameters,
        state_schema_version,
        initial_state,
        validity,
        sources: Vec::new(),
        provenance: Provenance {
            source: format!("data/matdb/kitchen-v1/{card_id}"),
            license: "CC0-1.0".to_owned(),
            artifact: None,
        },
    };
    card.validate()
        .map_err(|e| format!("card {card_id} failed validation: {e:?}"))?;
    Ok(card)
}

/// Resolve a cooking-oil or fat name (either its `data/matdb/kitchen-v1/oils/<id>` pack name or
/// a short alias such as `"soybean-refined"`) and construct an [`OilCardV1`] through
/// [`OilCardV1::from_cooking_oil_card`] (`frankensim-jm0o9.3.7`).
///
/// # Errors
/// The name is not one of the 8 embedded oil/fat cards, or the card fails validation.
pub fn load_cooking_oil_card(id: &str) -> ApplianceResult<OilCardV1> {
    let canonical = match id {
        "canola-refined" => "oil-canola-refined",
        "peanut-refined" => "oil-peanut-refined",
        "soybean-refined" => "oil-soybean-refined",
        "olive-extra-virgin" => "oil-olive-extra-virgin",
        other => other,
    };
    let text = EMBEDDED_OIL_CARDS
        .binary_search_by(|(k, _)| (*k).cmp(canonical))
        .ok()
        .map(|i| EMBEDDED_OIL_CARDS[i].1)
        .ok_or_else(|| {
            format!(
                "unknown cooking oil card {id:?}; supported cards are {}",
                EMBEDDED_OIL_CARDS
                    .iter()
                    .map(|(k, _)| *k)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    let card = parse_constitutive_tsv_card(canonical, text, "oil_thermophysics")?;
    if card.law.0 != COOKING_OIL_LAW_ID_V1 {
        return Err(format!(
            "oil card {canonical}: unexpected law {:?}",
            card.law.0
        ));
    }
    OilCardV1::from_cooking_oil_card(&card).map_err(|e| format!("oil card {canonical}: {e:?}"))
}

/// Read total hemispherical emissivity (`emissivity_clean` or `emissivity_seasoned_oxidized`)
/// from an embedded `kitchen-cookware-surface-v1` card compiled into both native and browser
/// builds (`frankensim-jm0o9.2.6`).
///
/// # Errors
/// The card ID is unknown, fails parsing, or carries an emissivity outside `(0, 1]`.
pub fn cookware_surface_emissivity(card_id: &str, seasoned: bool) -> ApplianceResult<f64> {
    let src = cookware_surface_card(card_id)?;
    let key = if seasoned {
        "emissivity_seasoned_oxidized"
    } else {
        "emissivity_clean"
    };
    let eps = src
        .parameters
        .get(key)
        .map(|p| p.value)
        .ok_or_else(|| format!("cookware card {card_id}: missing parameter `{key}`"))?;
    if !(eps.is_finite() && eps > 0.0 && eps <= 1.0) {
        return Err(format!(
            "cookware card {card_id}: {key} = {eps} outside (0, 1]"
        ));
    }
    Ok(eps)
}

/// An embedded cookware surface card.
fn cookware_surface_card(card_id: &str) -> ApplianceResult<ConstitutiveModelCard> {
    let text = EMBEDDED_COOKWARE_SURFACE_CARDS
        .binary_search_by(|(k, _)| (*k).cmp(card_id))
        .ok()
        .map(|i| EMBEDDED_COOKWARE_SURFACE_CARDS[i].1)
        .ok_or_else(|| {
            format!(
                "unknown cookware surface card {card_id:?}; supported cards are {}",
                EMBEDDED_COOKWARE_SURFACE_CARDS
                    .iter()
                    .map(|(k, _)| *k)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    let src = parse_constitutive_tsv_card(card_id, text, "surface")?;
    if src.law.0 != "kitchen-cookware-surface-v1" {
        return Err(format!(
            "cookware card {card_id}: expected law `kitchen-cookware-surface-v1`, got {:?}",
            src.law.0
        ));
    }
    Ok(src)
}

/// Upper temperature [K] on the selected cookware card, including any lining.
///
/// # Errors
/// The card ID is unknown, or its card fails parsing or gives no limit.
pub fn cookware_max_safe_k(card_id: &str) -> ApplianceResult<f64> {
    let card = cookware_surface_card(card_id)?;
    card.parameters
        .get("max_safe_temp_k")
        .map(|p| p.value)
        .ok_or_else(|| format!("cookware card {card_id}: missing parameter `max_safe_temp_k`"))
}

fn surface_gate(name: &str, max_k: f64) -> ApplianceResult<PanSurfaceSafetyGate> {
    PanSurfaceSafetyGate::new(name, max_k, PanSurfaceSafetyMode::HardRefusal)
        .map_err(|e| format!("cookware surface {name}: {e}"))
}

fn surface_limit_c(max_k: f64) -> String {
    format!("{:.2}", max_k - 273.15)
        .trim_end_matches(".00")
        .to_owned()
}

/// Adapt a `kitchen-cookware-surface-v1` card (`data/matdb/kitchen-v1/surfaces/cookware-*`) to
/// `fs-multiphase`'s `rohsenow-boiling-surface` law and construct a validated
/// [`BoilingSurfaceCardV1`] via [`BoilingSurfaceCardV1::from_card`] (`frankensim-jm0o9.3.7`).
///
/// # Errors
/// The cookware card is unknown, lacks required boiling parameters, or fails validation.
pub fn adapt_cookware_surface_for_boiling(
    card_id: &str,
    seasoned: bool,
    characteristic_length_m: f64,
    wall_k_w_m_k: f64,
    wall_rho_kg_m3: f64,
    wall_cp_j_kg_k: f64,
) -> ApplianceResult<BoilingSurfaceCardV1> {
    let src = cookware_surface_card(card_id)?;
    let get = |name: &str| -> ApplianceResult<f64> {
        src.parameters
            .get(name)
            .map(|p| p.value)
            .ok_or_else(|| format!("cookware card {card_id}: missing parameter `{name}`"))
    };
    let c_sf = get("rohsenow_csf_water")?;
    let prandtl_n = get("rohsenow_n_water")?;
    let contact_angle_rad = get("contact_angle_water")? * (PI / 180.0);
    let emissivity = if seasoned {
        get("emissivity_seasoned_oxidized")?
    } else {
        get("emissivity_clean")?
    };

    let mut params = BTreeMap::new();
    let mut ins = |k: &str, value: f64, dims: Dims| {
        params.insert(k.to_owned(), LawParameter { value, dims });
    };
    ins("c_sf", c_sf, Dims::NONE);
    ins("prandtl_n", prandtl_n, Dims::NONE);
    ins("c_chf", LIENHARD_DHIR_FLAT_PLATE_C_CHF_V1, Dims::NONE);
    ins("contact_angle_rad", contact_angle_rad, Dims::NONE);
    ins("emissivity", emissivity, Dims::NONE);
    ins(
        "characteristic_length_m",
        characteristic_length_m,
        Dims([1, 0, 0, 0, 0, 0]),
    );
    ins("wall_k", wall_k_w_m_k, Dims([1, 1, -3, -1, 0, 0]));
    ins("wall_rho", wall_rho_kg_m3, Dims([-3, 1, 0, 0, 0, 0]));
    ins("wall_cp", wall_cp_j_kg_k, Dims([2, 0, -2, -1, 0, 0]));

    let adapted = ConstitutiveModelCard {
        law: LawId(ROHSENOW_SURFACE_LAW_ID_V1.to_owned()),
        law_version: 1,
        parameters: params,
        state_schema_version: 0,
        initial_state: InitialStatePolicy::ZeroInternalState,
        validity: src.validity,
        sources: Vec::new(),
        provenance: Provenance {
            source: format!("adapted:{card_id}->rohsenow-boiling-surface"),
            license: "CC0-1.0".to_owned(),
            artifact: None,
        },
    };
    BoilingSurfaceCardV1::from_card(&adapted)
        .map_err(|e| format!("cookware boiling card {card_id}: {e:?}"))
}

/// Representative bulk (k [W/(m K)], rho [kg/m^3], cp [J/(kg K)]) for Henry wall
/// effusivity only. Thin finishes change surface properties and limits via the card.
/// The underlying wall supplies the bulk properties. See CONTRACT.md for sources.
fn cookware_wall_properties(card_id: &str) -> ApplianceResult<(f64, f64, f64)> {
    match card_id {
        "cookware-ss304" | "cookware-ss304-ground-polished" => {
            Ok((16.2, RHO_SS304_KG_M3, CP_SS304_400K_J_KG_K))
        }
        "cookware-ss316-etched" => Ok((15.62, 7_909.6, 512.1)),
        "cookware-carbon-steel" | "cookware-chrome-griddle" => Ok((51.9, 7_850.0, 486.0)),
        "cookware-cast-iron-bare" | "cookware-cast-iron-seasoned" | "cookware-enamel-porcelain" => {
            Ok((52.0, 7_200.0, 460.0))
        }
        "cookware-copper" | "cookware-tin-lined-copper" => Ok((398.0, 8_960.0, 385.0)),
        "cookware-aluminum-anodized" | "cookware-aluminum-bare" | "cookware-ptfe-nonstick" => {
            Ok((205.0, 2_700.0, 900.0))
        }
        "cookware-brass" => Ok((122.0, 8_550.0, 376.812)),
        "cookware-borosilicate-glass" => Ok((1.2, 2_230.0, 830.0)),
        "cookware-cordierite-hearth" => Ok((4.0, 2_500.0, 710.0)),
        other => Err(format!("no wall properties for cookware card {other:?}")),
    }
}

/// Build a five-regime Nukiyama [`BoilingCurveV1`] for `fluid` on one of the embedded cookware
/// surface cards at `pressure_pa` (`frankensim-jm0o9.3.7`).
///
/// # Errors
/// Pure triglyceride oil is refused (`NonBoilingLipidPhase`), or the cookware card / pressure is invalid.
pub fn cookware_boiling_curve(
    card_id: &str,
    seasoned: bool,
    characteristic_length_m: f64,
    fluid: BoilingFluidKindV1,
    pressure_pa: f64,
) -> ApplianceResult<BoilingCurveV1> {
    let (wall_k, wall_rho, wall_cp) = cookware_wall_properties(card_id)?;
    let surface = adapt_cookware_surface_for_boiling(
        card_id,
        seasoned,
        characteristic_length_m,
        wall_k,
        wall_rho,
        wall_cp,
    )?;
    BoilingCurveV1::prepare(fluid, surface, Pressure::new(pressure_pa))
        .map_err(|e| format!("boiling curve for {card_id}: {e:?}"))
}

/// Standard `fs-multiphase` commercial cooking vessel geometry preset (`frankensim-jm0o9.3.7`).
/// Kept separate from F1521's lumped [`PotLoad`] so existing graded range receipts stay unaffected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VesselPreset {
    /// Commercial pasta/stockpot (`MultiphaseVesselConfig::stockpot_default()`, D=26 cm, H=22 cm).
    Stockpot,
    /// Commercial saucepan (`MultiphaseVesselConfig::saucepan_default()`, D=20 cm, H=12 cm).
    Saucepan,
}

impl VesselPreset {
    /// Construct the underlying [`MultiphaseVesselConfig`].
    #[must_use]
    pub const fn config(self) -> MultiphaseVesselConfig {
        match self {
            Self::Stockpot => MultiphaseVesselConfig::stockpot_default(),
            Self::Saucepan => MultiphaseVesselConfig::saucepan_default(),
        }
    }

    /// Characteristic base diameter [m] (`sqrt(4 A / pi)`).
    #[must_use]
    pub fn diameter_m(self) -> f64 {
        (4.0 * self.config().base_area_m2 / PI).sqrt()
    }
}

/// One committed step of [`BoilingVesselRun`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoilingVesselStep {
    /// Committed step duration [s].
    pub dt_s: f64,
    /// Evaluated wall temperature [K].
    pub wall_temp_k: f64,
    /// Active five-regime Nukiyama boiling regime.
    pub boiling_regime: BoilingRegimeV1,
    /// Boiling-curve evaluation at `wall_temp_k`.
    pub boiling: BoilingEvaluationV1,
    /// Net wall heat rate delivered into the vessel after the [`DryBoilCutoff`] interlock [W].
    pub wall_heat_w: f64,
    /// Active liquid mass after the step [kg].
    pub liquid_mass_kg: f64,
    /// Active liquid temperature after the step [K].
    pub t_liq_k: f64,
    /// Bikerman foam height after the step [m].
    pub foam_height_m: f64,
    /// Structured safety, boil-over, and scorching flags.
    pub safety_flags: VesselSafetyFlagsV1,
    /// Whether [`DryBoilCutoff`] is tripped (power cut to zero).
    pub dry_boil_tripped: bool,
    /// [`DryBoilCutoff`] diagnostic bitmask (`0=healthy`, `1=low_mass`, `2=over_temp`, `3=both`).
    pub dry_boil_diagnostic_code: u64,
    /// First-law energy balance defect over the step [J].
    pub balance_defect_j: f64,
}

/// What one committed step did to a [`BoilingVesselRun`]'s liquid.
struct VesselMove {
    /// Committed step [s].
    dt_s: f64,
    /// Steam that left [kg].
    steam_out_kg: f64,
    /// Energy the steam and the liquid streams carried in [J] (negative out), on the vessel's
    /// datum.
    streams_in_j: f64,
    /// First-law defect of the step [J].
    balance_defect_j: f64,
}

/// Multiphase boiling vessel driver (`stockpot_default` / `saucepan_default`) coupling
/// [`BoilingCurveV1`] (via the cookware surface adapter), Bikerman foam-stability boil-over, and
/// [`DryBoilCutoff`] safety interlock (`frankensim-jm0o9.3.7`).
///
/// Ungraded capability (`basis: ungraded`): F1521's lumped [`PotLoad`] stays unchanged on the
/// graded range path.
pub struct BoilingVesselRun {
    vessel: MultiphaseVesselComponent,
    /// Current multiphase vessel state.
    pub state: MultiphaseVesselState,
    boiling: BoilingCurveV1,
    // A stand-alone curve passed to of() has no card identity or service limit.
    surface_gate: Option<PanSurfaceSafetyGate>,
    dry_boil: DryBoilCutoff,
    /// Current [`DryBoilCutoff`] interlock state.
    pub dry_boil_state: DryBoilState,
    outputs: Vec<f64>,
}

impl BoilingVesselRun {
    /// Construct a multiphase boiling vessel with a cookware surface card and latching
    /// [`DryBoilCutoff`] interlock.
    ///
    /// # Errors
    /// Invalid vessel configuration, initial state, cookware card, boiling curve, or interlock limits.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        preset: VesselPreset,
        cookware_card_id: &str,
        seasoned: bool,
        fluid: BoilingFluidKindV1,
        initial: VesselInitialStateV1,
        p_pa: f64,
        min_mass_kg: f64,
        max_vessel_temp_k: f64,
    ) -> ApplianceResult<Self> {
        let diameter_m = preset.diameter_m();
        let boiling = cookware_boiling_curve(cookware_card_id, seasoned, diameter_m, fluid, p_pa)?;
        let mut run = Self::of(
            preset.config(),
            boiling,
            initial,
            min_mass_kg,
            max_vessel_temp_k,
        )?;
        run.surface_gate = Some(surface_gate(
            cookware_card_id,
            cookware_max_safe_k(cookware_card_id)?,
        )?);
        Ok(run)
    }

    /// A vessel of any dimensions, its liquid heated by the surface of `boiling`.
    ///
    /// # Errors
    /// Invalid vessel configuration, initial state or interlock limits.
    pub fn of(
        cfg: MultiphaseVesselConfig,
        boiling: BoilingCurveV1,
        initial: VesselInitialStateV1,
        min_mass_kg: f64,
        max_vessel_temp_k: f64,
    ) -> ApplianceResult<Self> {
        let vessel =
            MultiphaseVesselComponent::new(cfg).map_err(|e| format!("boiling vessel: {e:?}"))?;
        let state = vessel
            .initial_state(initial)
            .map_err(|e| format!("boiling vessel initial state: {e:?}"))?;
        let dry_boil = DryBoilCutoff::new(
            min_mass_kg,
            min_mass_kg,
            max_vessel_temp_k,
            max_vessel_temp_k,
            true,
        )
        .map_err(|e| format!("dry-boil cutoff: {e:?}"))?;
        let dry_boil_state = DryBoilState::healthy(state.active_liquid_mass_kg(), state.t_liq_k)
            .map_err(|e| format!("dry-boil state: {e:?}"))?;
        let outputs = vec![0.0; vessel.layout().output_len()];
        Ok(Self {
            vessel,
            state,
            boiling,
            surface_gate: None,
            dry_boil,
            dry_boil_state,
            outputs,
        })
    }

    /// Borrow the underlying five-regime Nukiyama boiling curve.
    #[must_use]
    pub const fn boiling_curve(&self) -> &BoilingCurveV1 {
        &self.boiling
    }

    /// Borrow the underlying [`MultiphaseVesselComponent`].
    #[must_use]
    pub const fn vessel(&self) -> &MultiphaseVesselComponent {
        &self.vessel
    }

    /// Advance the vessel by up to `dt_s` at heated base temperature `wall_temp_k`, enforcing the
    /// [`DryBoilCutoff`] interlock and Bikerman open-pot boil-over venting.
    ///
    /// # Errors
    /// Invalid step duration, wall temperature, interlock evaluation, or vessel solver refusal.
    pub fn step(
        &mut self,
        dt_s: f64,
        wall_temp_k: f64,
        stir_rpm: f64,
        p_pa: f64,
        cx: &Cx<'_>,
    ) -> ApplianceResult<BoilingVesselStep> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(format!("boiling vessel dt_s must be positive, got {dt_s}"));
        }
        if let Some(gate) = &self.surface_gate {
            gate.check_temperature_k(wall_temp_k)
                .map_err(|e| e.to_string())?;
        }
        let mut next_db = self.dry_boil_state.clone();
        let mut db_out = [0.0; 2];
        let _ = self
            .dry_boil
            .propose(
                &self.dry_boil_state,
                dt_s,
                &[self.state.active_liquid_mass_kg(), wall_temp_k],
                &mut next_db,
                &mut db_out,
                cx,
            )
            .map_err(|e| format!("dry-boil propose: {e:?}"))?;
        self.dry_boil_state = next_db;
        let enable = if self.dry_boil_state.tripped || db_out[0] <= 0.0 {
            0.0
        } else {
            1.0
        };

        let h_wall = self.vessel.config().natural_wall_htc_w_m2_k;
        let (eval, flux) = self.wall_flux_w_m2(wall_temp_k, h_wall)?;
        let wall_heat_w = enable * flux * self.vessel.config().base_area_m2;
        let moved = self.commit(
            dt_s,
            wall_heat_w,
            [0.0; LIQUID_STREAM_WIDTH],
            stir_rpm,
            p_pa,
            cx,
        )?;
        Ok(BoilingVesselStep {
            dt_s: moved.dt_s,
            wall_temp_k,
            boiling_regime: eval.regime,
            boiling: eval,
            wall_heat_w,
            liquid_mass_kg: self.state.active_liquid_mass_kg(),
            t_liq_k: self.state.t_liq_k,
            foam_height_m: self.state.foam_height_m,
            safety_flags: self.vessel.safety_flags(&self.state, wall_heat_w, stir_rpm),
            dry_boil_tripped: self.dry_boil_state.tripped,
            dry_boil_diagnostic_code: self.dry_boil_state.diagnostic_code,
            balance_defect_j: moved.balance_defect_j,
        })
    }

    /// The boiling curve at a surface at `wall_k`, and the heat flux [W/m^2] from that surface
    /// into the liquid (negative from the liquid into a colder surface).
    ///
    /// Up to the critical heat flux the surface gives whichever is more: convection at
    /// `h_w_m2_k` across its whole difference to the liquid, or the boiling curve, which counts
    /// only its excess over the boil. Without the first, a wall that passes the boil while the
    /// liquid is still cold would all but stop heating it. Past the critical flux a vapour film
    /// keeps the liquid off the surface and the curve stands alone.
    fn wall_flux_w_m2(
        &self,
        wall_k: f64,
        h_w_m2_k: f64,
    ) -> ApplianceResult<(BoilingEvaluationV1, f64)> {
        let eval = self
            .boiling
            .evaluate(Temperature::new(wall_k))
            .map_err(|e| format!("boiling curve evaluate: {e:?}"))?;
        let convection = h_w_m2_k * (wall_k - self.state.t_liq_k);
        let flux = match eval.regime {
            BoilingRegimeV1::BelowSaturation => convection,
            BoilingRegimeV1::NaturalConvection | BoilingRegimeV1::NucleateBoiling => {
                eval.heat_flux_w_m2.max(convection)
            }
            _ => eval.heat_flux_w_m2,
        };
        Ok((eval, flux))
    }

    /// Enthalpy [J/kg] of liquid water at `t_k` on the vessel's datum: what a stream of it
    /// carries in.
    fn water_enthalpy_j_kg(&self, t_k: f64) -> ApplianceResult<f64> {
        let kilogram = self
            .vessel
            .initial_state(VesselInitialStateV1::water(1.0, t_k))
            .map_err(|e| format!("water at {t_k} K: {e:?}"))?;
        self.vessel
            .stored_energy_j(&kilogram)
            .map_err(|e| format!("water at {t_k} K: {e:?}"))
    }

    /// Advance the liquid by up to `dt_s` with `heat_w` into it and `liquid_in` across its
    /// surface, its steam leaving as it forms.
    fn commit(
        &mut self,
        dt_s: f64,
        heat_w: f64,
        liquid_in: [f64; LIQUID_STREAM_WIDTH],
        stir_rpm: f64,
        p_pa: f64,
        cx: &Cx<'_>,
    ) -> ApplianceResult<VesselMove> {
        let mut try_dt = dt_s;
        for _ in 0..8 {
            let inputs = self
                .vessel
                .open_vent_inputs(
                    &self.state,
                    try_dt,
                    heat_w,
                    &[0.0],
                    liquid_in,
                    [0.0; VAPOR_STREAM_WIDTH],
                    stir_rpm,
                    p_pa,
                    OpenVentSpecV1::open_pot(),
                )
                .map_err(|e| format!("boiling vessel inputs: {e:?}"))?;
            let mut next = self.state.clone();
            match self
                .vessel
                .propose(
                    &self.state,
                    try_dt,
                    &inputs,
                    &mut next,
                    &mut self.outputs,
                    cx,
                )
                .map_err(|e| format!("boiling vessel propose: {e:?}"))?
            {
                Proposal::Step(receipt) => {
                    let (e_old, e_new) = (
                        self.vessel
                            .stored_energy_j(&self.state)
                            .map_err(|e| format!("boiling vessel stored energy: {e:?}"))?,
                        self.vessel
                            .stored_energy_j(&next)
                            .map_err(|e| format!("boiling vessel stored energy: {e:?}"))?,
                    );
                    let audit = audit_step(
                        self.vessel.ports(),
                        self.vessel.layout(),
                        try_dt,
                        &inputs,
                        &self.outputs,
                        &receipt,
                        e_old,
                        e_new,
                    )
                    .map_err(|e| format!("boiling vessel energy audit: {e:?}"))?;
                    let layout = self.vessel.layout();
                    let steam = &inputs[layout.input_range(self.vessel.vapor_stream_port())];
                    let liquid = &inputs[layout.input_range(self.vessel.liquid_stream_port())];
                    let moved = VesselMove {
                        dt_s: try_dt,
                        steam_out_kg: -steam[STREAM_MASS_RATE] * try_dt,
                        streams_in_j: (steam[STREAM_ENTHALPY_RATE] + liquid[STREAM_ENTHALPY_RATE])
                            * try_dt,
                        balance_defect_j: audit.balance_defect_j,
                    };
                    self.state = next;
                    return Ok(moved);
                }
                Proposal::Shorten { dt_s: short_dt } => {
                    try_dt = short_dt.min(0.5 * try_dt);
                }
            }
        }
        Err("boiling vessel did not accept a step after 8 shortenings".to_owned())
    }
}

/// Configuration for an overhead IR heat lamp or top-browning salamander coupled to a food pan
/// through a 3-surface, 2-band kitchen IR enclosure (`EnclosureRadiosityComponent::two_band_kitchen_ir`,
/// `frankensim-jm0o9.3.5`). Always ungraded (`basis: "ungraded"`).
#[derive(Debug, Clone, PartialEq)]
pub struct HeatLampSpec {
    /// Width of aligned lamp and food pan footprint [m].
    pub width_m: f64,
    /// Length of aligned lamp and food pan footprint [m].
    pub length_m: f64,
    /// Vertical mounting height from food pan face to emitter [m].
    pub mounting_height_m: f64,
    /// Enclosing pass/hood cavity surface area [m^2].
    pub cavity_area_m2: f64,
    /// Emitter surface temperature [K].
    pub lamp_temp_k: f64,
    /// Surrounding pass/hood cavity temperature [K].
    pub cavity_temp_k: f64,
    /// Near-IR (`0.2..3.0 um`) emissivities `[lamp, food_pan, cavity]`.
    pub near_ir_emissivities: [f64; 3],
    /// Far-IR (`3.0..150.0 um`) emissivities `[lamp, food_pan, cavity]`.
    pub far_ir_emissivities: [f64; 3],
    /// True ambient room air temperature around the food [K].
    pub room_k: f64,
    /// True ambient room relative humidity in `[0, 1]`.
    pub room_rh: f64,
    /// Convective film coefficient at the food face [W/(m^2 K)] (Chilton-Colburn vapour transfer
    /// uses this convective film alone, never modified by radiative flux).
    pub h_conv_w_m2_k: f64,
    /// Ambient total pressure [Pa].
    pub p_pa: f64,
}

impl HeatLampSpec {
    /// Standard overhead pass IR heat lamp (`0.30 m x 0.60 m` footprint, `1050 K` emitter) at
    /// `mounting_height_m` above the food pan.
    #[must_use]
    pub const fn pass_heat_lamp(mounting_height_m: f64) -> Self {
        Self {
            width_m: 0.30,
            length_m: 0.60,
            mounting_height_m,
            cavity_area_m2: 2.0,
            lamp_temp_k: 1_050.0,
            cavity_temp_k: 300.15,
            near_ir_emissivities: [0.90, 0.85, 0.30],
            far_ir_emissivities: [0.90, 0.92, 0.25],
            room_k: 300.15,
            room_rh: 0.45,
            h_conv_w_m2_k: 12.0,
            p_pa: SEA_LEVEL_PRESSURE_PA,
        }
    }

    /// Overhead top-browning salamander (`0.30 m x 0.60 m` footprint, `1250 K` ceramic IR emitter)
    /// at `mounting_height_m` above the food pan.
    #[must_use]
    pub const fn salamander(mounting_height_m: f64) -> Self {
        Self {
            width_m: 0.30,
            length_m: 0.60,
            mounting_height_m,
            cavity_area_m2: 1.5,
            lamp_temp_k: 1_250.0,
            cavity_temp_k: 340.15,
            near_ir_emissivities: [0.92, 0.85, 0.35],
            far_ir_emissivities: [0.92, 0.92, 0.30],
            room_k: 325.15,
            room_rh: 0.35,
            h_conv_w_m2_k: 14.0,
            p_pa: SEA_LEVEL_PRESSURE_PA,
        }
    }
}

/// Instantaneous 2-band kitchen IR enclosure solution for [`HeatLampRun`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatLampIrradiance {
    /// Analytical diffuse view factor from lamp to food pan (`F_{12}`).
    pub view_factor_lamp_to_food: f64,
    /// Net absorbed radiative sensible heat flux at the food face [W/m^2] (positive into food).
    pub absorbed_flux_w_m2: f64,
    /// Net absorbed radiative power across the food pan footprint [W] (positive into food).
    pub absorbed_power_w: f64,
    /// Net outward radiative heat leaving the emitter [W].
    pub lamp_net_heat_w: f64,
    /// Net outward radiative heat leaving the cavity shell [W].
    pub cavity_net_heat_w: f64,
    /// Enclosure total heat closure residual `sum_i Q_i` [W].
    pub enclosure_closure_w: f64,
}

/// One coupled step of [`HeatLampRun`] over a [`FoodBody`].
#[derive(Debug, Clone, PartialEq)]
pub struct HeatLampStep {
    /// Grade basis label (`"ungraded"`).
    pub basis: &'static str,
    /// Resolved 2-band kitchen IR enclosure irradiance for this step.
    pub irradiance: HeatLampIrradiance,
    /// Porous food step driven by `Surface::AirWithIrradiance`.
    pub food_step: FoodStep,
    /// True ambient air temperature seen by convective and vapour transfer [K].
    pub room_k: f64,
    /// True ambient relative humidity seen by vapour transfer.
    pub room_rh: f64,
    /// Convective film coefficient driving both convection and Chilton-Colburn `h_m` [W/(m^2 K)].
    pub h_conv_w_m2_k: f64,
}

/// Overhead IR heat lamp or salamander backed by `fs-conduction`'s 3-surface 2-band
/// [`EnclosureRadiosityComponent`] (`frankensim-jm0o9.3.5`).
///
/// Couples absorbed radiative sensible heat flux directly to `fs-porous` via
/// [`Surface::AirWithIrradiance`] (`FaceFluxMode::Convective::q_rad_w_m2`) so true air
/// temperature, ambient vapour pressure, and Chilton-Colburn `h_m` remain unchanged.
pub struct HeatLampRun {
    spec: HeatLampSpec,
    view_factor_lamp_to_food: f64,
    enclosure: EnclosureRadiosityComponent,
}

impl HeatLampRun {
    /// Construct a validated 3-surface, 2-band kitchen IR heat-lamp / salamander enclosure.
    ///
    /// # Errors
    /// Invalid geometry, mounting height, emissivities, or ambient air state.
    pub fn new(spec: HeatLampSpec) -> ApplianceResult<Self> {
        if !(spec.room_k.is_finite() && spec.room_k > 0.0) {
            return Err(format!(
                "heat lamp room_k must be positive, got {}",
                spec.room_k
            ));
        }
        if !(spec.room_rh.is_finite() && (0.0..=1.0).contains(&spec.room_rh)) {
            return Err(format!(
                "heat lamp room_rh must be in [0, 1], got {}",
                spec.room_rh
            ));
        }
        if !(spec.h_conv_w_m2_k.is_finite() && spec.h_conv_w_m2_k >= 0.0) {
            return Err(format!(
                "heat lamp h_conv_w_m2_k must be non-negative, got {}",
                spec.h_conv_w_m2_k
            ));
        }
        if !(spec.p_pa.is_finite() && spec.p_pa > 0.0) {
            return Err(format!(
                "heat lamp p_pa must be positive, got {}",
                spec.p_pa
            ));
        }
        let f12 =
            parallel_rectangles_view_factor(spec.width_m, spec.length_m, spec.mounting_height_m)
                .map_err(|e| format!("heat lamp view factor: {e:?}"))?;
        let vf = heat_lamp_enclosure_view_factors(
            spec.width_m,
            spec.length_m,
            spec.mounting_height_m,
            spec.cavity_area_m2,
        )
        .map_err(|e| format!("heat lamp enclosure view factors: {e:?}"))?;
        let enclosure = EnclosureRadiosityComponent::two_band_kitchen_ir(
            vf,
            &["lamp", "food_pan", "cavity"],
            spec.near_ir_emissivities.to_vec(),
            spec.far_ir_emissivities.to_vec(),
            false,
        )
        .map_err(|e| format!("heat lamp radiosity component: {e:?}"))?;
        Ok(Self {
            spec,
            view_factor_lamp_to_food: f12,
            enclosure,
        })
    }

    /// Always `"ungraded"` (`basis: ungraded`, `frankensim-jm0o9.3.5`).
    #[must_use]
    pub const fn basis(&self) -> &'static str {
        "ungraded"
    }

    /// Borrow the underlying spec.
    #[must_use]
    pub const fn spec(&self) -> &HeatLampSpec {
        &self.spec
    }

    /// Analytical view factor from lamp to food pan (`F_{12}`).
    #[must_use]
    pub const fn view_factor_lamp_to_food(&self) -> f64 {
        self.view_factor_lamp_to_food
    }

    /// Evaluate the 2-band radiosity enclosure at food surface temperature `food_surface_k` [K].
    ///
    /// # Errors
    /// Radiosity solver refusal or non-positive temperature.
    pub fn irradiance_at_surface_k(
        &self,
        food_surface_k: f64,
        cx: &Cx<'_>,
    ) -> ApplianceResult<HeatLampIrradiance> {
        self.irradiance(self.spec.lamp_temp_k, food_surface_k, cx)
    }

    /// The enclosure with its emitter at `lamp_k` and the surface below at `food_surface_k`.
    fn irradiance(
        &self,
        lamp_k: f64,
        food_surface_k: f64,
        cx: &Cx<'_>,
    ) -> ApplianceResult<HeatLampIrradiance> {
        self.irradiance_in(lamp_k, food_surface_k, self.spec.cavity_temp_k, cx)
    }

    /// [`Self::irradiance`] with the cavity around both at `cavity_k`.
    fn irradiance_in(
        &self,
        lamp_k: f64,
        food_surface_k: f64,
        cavity_k: f64,
        cx: &Cx<'_>,
    ) -> ApplianceResult<HeatLampIrradiance> {
        let temps = [lamp_k, food_surface_k, cavity_k];
        match self
            .enclosure
            .evaluate_direct(cx, &temps, false)
            .map_err(|e| format!("heat lamp radiosity solve: {e:?}"))?
        {
            RadiosityEvaluation::Spectral(sol) => Ok(HeatLampIrradiance {
                view_factor_lamp_to_food: self.view_factor_lamp_to_food,
                absorbed_flux_w_m2: -sol.net_outward_flux_w_m2[1],
                absorbed_power_w: -sol.net_outward_heat_w[1],
                lamp_net_heat_w: sol.net_outward_heat_w[0],
                cavity_net_heat_w: sol.net_outward_heat_w[2],
                enclosure_closure_w: sol.enclosure_energy_closure_w,
            }),
            RadiosityEvaluation::Gray(_) => {
                Err("heat lamp radiosity returned unexpected gray evaluation".to_owned())
            }
        }
    }

    /// Advance `food` by `dt_s` under the heat lamp or salamander, coupling absorbed radiative
    /// flux through [`Surface::AirWithIrradiance`] while leaving ambient air temperature, ambient
    /// vapour partial pressure, and convective mass-transfer coefficient untouched.
    ///
    /// # Errors
    /// Radiosity or porous food step refusal.
    pub fn step_food(
        &self,
        food: &mut FoodBody,
        dt_s: f64,
        inner_surface: Surface,
        cx: &Cx<'_>,
    ) -> ApplianceResult<HeatLampStep> {
        let irradiance = self.irradiance_at_surface_k(food.surface_k(), cx)?;
        let boundary = Boundary {
            inner: inner_surface,
            outer: Surface::AirWithIrradiance {
                t_k: self.spec.room_k,
                rh: self.spec.room_rh,
                h_w_m2_k: self.spec.h_conv_w_m2_k,
                q_rad_w_m2: irradiance.absorbed_flux_w_m2,
            },
            p_pa: self.spec.p_pa,
        };
        let food_step = food.step(dt_s, boundary, cx)?;
        Ok(HeatLampStep {
            basis: self.basis(),
            irradiance,
            food_step,
            room_k: self.spec.room_k,
            room_rh: self.spec.room_rh,
            h_conv_w_m2_k: self.spec.h_conv_w_m2_k,
        })
    }
}

/// Solve station mean radiant temperature `T_mrt` [K] at a standing cookline workstation using a
/// strictly reciprocal 3-surface gray diffuse [`EnclosureRadiosityComponent`] (`[cookline_source,
/// worker_globe, room_walls]`, `frankensim-jm0o9.3.5`).
///
/// The hot cooking surface carries `radiant_power_w` over `source_area_m2` above the room shell at
/// `air_k`; the worker globe (`150 mm` ISO 7243 sphere, area `pi * 0.15^2`) views the hot source
/// with diffuse view factor `view_factor_worker_to_source`. Returns
/// `T_mrt = (G_worker / sigma)^(1/4)` directly from the solved enclosure irradiation `G_worker`
/// (`T_mrt == air_k` identically when `radiant_power_w == 0`).
///
/// # Errors
/// Refuses invalid geometry, view factors violating enclosure closure, or non-physical inputs.
#[allow(clippy::too_many_arguments)]
pub fn station_mrt_from_radiosity_k(
    air_k: f64,
    radiant_power_w: f64,
    source_area_m2: f64,
    view_factor_worker_to_source: f64,
    source_emissivity: f64,
    wall_area_m2: f64,
    wall_emissivity: f64,
    cx: &Cx<'_>,
) -> ApplianceResult<f64> {
    if !(air_k.is_finite() && air_k > 0.0) {
        return Err(format!("station MRT air_k must be positive, got {air_k}"));
    }
    if !(radiant_power_w.is_finite() && radiant_power_w >= 0.0) {
        return Err(format!(
            "station MRT radiant_power_w must be non-negative, got {radiant_power_w}"
        ));
    }
    if !(source_area_m2.is_finite() && source_area_m2 > 0.0) {
        return Err(format!(
            "station MRT source_area_m2 must be positive, got {source_area_m2}"
        ));
    }
    if !(view_factor_worker_to_source.is_finite()
        && (0.0..1.0).contains(&view_factor_worker_to_source))
    {
        return Err(format!(
            "station MRT view_factor_worker_to_source must be in [0, 1), got {view_factor_worker_to_source}"
        ));
    }
    if !(source_emissivity.is_finite() && source_emissivity > 0.0 && source_emissivity <= 1.0) {
        return Err(format!(
            "station MRT source_emissivity must be in (0, 1], got {source_emissivity}"
        ));
    }
    if !(wall_area_m2.is_finite() && wall_area_m2 > 0.0) {
        return Err(format!(
            "station MRT wall_area_m2 must be positive, got {wall_area_m2}"
        ));
    }
    if !(wall_emissivity.is_finite() && wall_emissivity > 0.0 && wall_emissivity <= 1.0) {
        return Err(format!(
            "station MRT wall_emissivity must be in (0, 1], got {wall_emissivity}"
        ));
    }

    // ISO 7243 standard 150 mm black globe probe (matte black emissivity 0.95).
    let a_worker = PI * 0.15 * 0.15;
    let worker_emissivity = 0.95_f64;
    let f10 = view_factor_worker_to_source;
    let f01 = (a_worker / source_area_m2) * f10;
    if f01 >= 1.0 {
        return Err(format!(
            "station MRT reciprocal view factor F_01 = {f01:.4} >= 1.0"
        ));
    }
    let f02 = 1.0 - f01;
    let f12 = 1.0 - f10;
    let f20 = (source_area_m2 / wall_area_m2) * f02;
    let f21 = (a_worker / wall_area_m2) * f12;
    let f22 = 1.0 - f20 - f21;
    if f22 < 0.0 {
        return Err(format!(
            "station MRT wall_area_m2 ({wall_area_m2}) too small to close 3-surface enclosure (F_22 = {f22:.4})"
        ));
    }

    let vf = ViewFactorMatrix::admit(
        vec![source_area_m2, a_worker, wall_area_m2],
        vec![
            vec![0.0, f01, f02],
            vec![f10, 0.0, f12],
            vec![f20, f21, f22],
        ],
        ViewFactorEvidence::Analytic {
            geometry: "cookline-station-3-surface-mrt-v1".to_owned(),
        },
        ViewFactorTolerance::default(),
    )
    .map_err(|e| format!("station MRT view factor admission: {e:?}"))?;

    let comp = EnclosureRadiosityComponent::gray(
        vf,
        &["cookline", "worker_globe", "room_walls"],
        vec![source_emissivity, worker_emissivity, wall_emissivity],
        false,
    )
    .map_err(|e| format!("station MRT radiosity component: {e:?}"))?;

    let air2 = air_k * air_k;
    let t_source_k = if radiant_power_w == 0.0 {
        air_k
    } else {
        let excess_eb = radiant_power_w / (source_emissivity * source_area_m2);
        let t4 = air2 * air2 + excess_eb / SIGMA_W_M2_K4;
        det::sqrt(det::sqrt(t4))
    };

    match comp
        .evaluate_direct(cx, &[t_source_k, air_k, air_k], false)
        .map_err(|e| format!("station MRT radiosity solve: {e:?}"))?
    {
        RadiosityEvaluation::Gray(sol) => {
            let g_worker = sol.report.irradiation_w_m2[1];
            if !(g_worker.is_finite() && g_worker > 0.0) {
                return Err(format!(
                    "station MRT non-positive worker irradiation {g_worker}"
                ));
            }
            Ok(det::sqrt(det::sqrt(g_worker / SIGMA_W_M2_K4)))
        }
        RadiosityEvaluation::Spectral(_) => {
            Err("station MRT radiosity returned unexpected spectral evaluation".to_owned())
        }
    }
}

/// Structured error from [`MicrowaveRun`], preserving fail-closed 1D model-form
/// [`DielectricHeatingError::EdgeFocusRefusal`] for native 3D cavity escalation.
#[derive(Debug, Clone, PartialEq)]
pub enum MicrowaveError {
    /// 1D plane-wave / Lambert-Beer model-form refusal (`L_edge / D_p < 4.0`): escalate to
    /// native 3D cavity EM solve (`KM3.2`).
    EdgeFocusRefusal {
        /// Minimum lateral tray dimension `L_edge` [m].
        edge_length_m: f64,
        /// Effective 1D power penetration depth `D_p` [m].
        penetration_depth_m: f64,
        /// Observed ratio `L_edge / D_p`.
        ratio: f64,
        /// Minimum required ratio (`4.0`).
        min_required_ratio: f64,
    },
    /// Any other configuration, EM solver, or porous food refusal.
    Message(String),
}

impl std::fmt::Display for MicrowaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EdgeFocusRefusal {
                edge_length_m,
                penetration_depth_m,
                ratio,
                min_required_ratio,
            } => write!(
                f,
                "1D microwave edge-focus refusal: L_edge={edge_length_m:.4} m, \
                 D_p={penetration_depth_m:.4} m, L_edge/D_p={ratio:.3} < {min_required_ratio:.1}; \
                 escalate to native 3D cavity solve"
            ),
            Self::Message(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for MicrowaveError {}

/// Commercial microwave oven configuration backed by [`DielectricHeating1dComponent`]
/// (`frankensim-jm0o9.3.5`). Always ungraded (`basis: "ungraded"`).
#[derive(Debug, Clone, PartialEq)]
pub struct MicrowaveSpec {
    /// Rated maximum electrical input power [W].
    pub rated_power_w: f64,
    /// RMS electrical supply voltage [V].
    pub supply_v: f64,
    /// Operating microwave ISM frequency [Hz] (default `2.45e9`).
    pub frequency_hz: f64,
    /// Magnetron + power-supply RF conversion efficiency in `(0, 1]`.
    pub magnetron_efficiency: f64,
    /// Inverter continuous vs periodic magnetron duty-cycle modulation.
    pub modulation: PowerModulationMode,
    /// 1D electromagnetic attenuation model.
    pub attenuation_model: AttenuationModel,
    /// Lateral food tray length `L_x` [m].
    pub tray_length_m: f64,
    /// Lateral food tray width `L_y` [m].
    pub tray_width_m: f64,
    /// Temperature- and composition-dependent food dielectric law.
    pub composition: FoodDielectricComposition,
    /// Microwave cavity air temperature [K].
    pub cavity_air_k: f64,
    /// Microwave cavity relative humidity in `[0, 1]`.
    pub cavity_rh: f64,
    /// Cavity air convective heat-transfer coefficient [W/(m^2 K)].
    pub cavity_h_w_m2_k: f64,
    /// Ambient total pressure [Pa].
    pub p_pa: f64,
}

impl MicrowaveSpec {
    /// Commercial `1800 W`, `2.45 GHz` inverter microwave with a `0.24 m x 0.18 m` tray.
    #[must_use]
    pub const fn commercial_1800w(composition: FoodDielectricComposition) -> Self {
        Self {
            rated_power_w: 1_800.0,
            supply_v: 208.0,
            frequency_hz: MICROWAVE_2450_MHZ_HZ,
            magnetron_efficiency: 0.65,
            modulation: PowerModulationMode::InverterContinuous,
            attenuation_model: AttenuationModel::CoherentPlaneWave,
            tray_length_m: 0.24,
            tray_width_m: 0.18,
            composition,
            cavity_air_k: 300.15,
            cavity_rh: 0.50,
            cavity_h_w_m2_k: 10.0,
            p_pa: SEA_LEVEL_PRESSURE_PA,
        }
    }
}

/// One coupled dielectric-EM + porous-food step of [`MicrowaveRun`].
#[derive(Debug, Clone, PartialEq)]
pub struct MicrowaveStep {
    /// Grade basis label (`"ungraded"`).
    pub basis: &'static str,
    /// Electrical input power drawn from supply [W].
    pub electric_power_w: f64,
    /// Total RF power absorbed across all food cells [W].
    pub food_absorbed_w: f64,
    /// Magnetron + unabsorbed cavity waste heat rejected to kitchen room air [W].
    pub ambient_loss_w: f64,
    /// Step-averaged RF active fraction in `[0, 1]`.
    pub rf_active_fraction: f64,
    /// Effective 1D power penetration depth `D_p,eff` [m].
    pub effective_penetration_depth_m: f64,
    /// Relative EM energy closure `|P_elec - (P_food + P_amb)| / max(P_elec, 1)`.
    pub em_energy_closure_rel: f64,
    /// Relative coupled system energy closure `(E_elec - (dH_food - Q_face - H_stream + E_amb)) / max(E_elec, 1)`.
    pub coupled_energy_closure_rel: f64,
    /// Underlying porous food step with `volumetric_heat_w` populated from EM layer absorption.
    pub food_step: FoodStep,
}

/// Commercial microwave oven coupling `fs-em`'s [`DielectricHeating1dComponent`] into
/// `fs-porous`'s per-cell `volumetric_heat_w` (`frankensim-jm0o9.3.5`).
///
/// Ungraded capability (`basis: "ungraded"`). Refuses narrow trays (`L_edge / D_p < 4.0`)
/// fail-closed via [`MicrowaveError::EdgeFocusRefusal`].
pub struct MicrowaveRun {
    spec: MicrowaveSpec,
    component: DielectricHeating1dComponent,
    /// Current dielectric component state.
    pub state: DielectricHeating1dState,
    inputs: Vec<f64>,
    outputs: Vec<f64>,
}

impl MicrowaveRun {
    /// Construct a 1D microwave oven coupled to `food`'s depth discretization (mapping `food`'s
    /// outer incident cell `n - 1` to EM layer `0` down to inner cell `0` at EM layer `n - 1`).
    ///
    /// # Errors
    /// Invalid configuration, non-positive supply voltage, or incompatible food discretization.
    pub fn new(spec: MicrowaveSpec, food: &FoodBody) -> Result<Self, MicrowaveError> {
        if !(spec.supply_v.is_finite() && spec.supply_v > 0.0) {
            return Err(MicrowaveError::Message(format!(
                "microwave supply_v must be positive, got {}",
                spec.supply_v
            )));
        }
        let volumes: Vec<f64> = food.state().cells.iter().map(|c| c.volume_m3).collect();
        let faces = food.solver().geometry().face_coords_from_volumes(&volumes);
        let n = volumes.len();
        if faces.len() != n + 1 || n == 0 {
            return Err(MicrowaveError::Message(
                "microwave food body has invalid depth discretization".to_owned(),
            ));
        }
        // DielectricHeating1dComponent orders layers from top incident face (0) downward (n - 1);
        // FoodBody orders cells from floor/centre (0) outward to the exposed top face (n - 1).
        let mut cells = Vec::with_capacity(n);
        for k in 0..n {
            let food_idx = n - 1 - k;
            let dz = faces[food_idx + 1] - faces[food_idx];
            cells.push(DielectricCellSpec {
                thickness_m: dz,
                dielectric: LayerDielectricSpec::FoodComposition(spec.composition),
            });
        }
        let cfg = DielectricHeating1dConfig {
            rated_power_w: spec.rated_power_w,
            frequency_hz: spec.frequency_hz,
            magnetron_efficiency: spec.magnetron_efficiency,
            modulation: spec.modulation,
            attenuation_model: spec.attenuation_model,
            tray_length_m: spec.tray_length_m,
            tray_width_m: spec.tray_width_m,
            cells,
        };
        let component = DielectricHeating1dComponent::new(cfg)
            .map_err(|e| MicrowaveError::Message(format!("microwave component: {e}")))?;
        Ok(Self {
            spec,
            component,
            state: DielectricHeating1dState::new(),
            inputs: vec![0.0; n + 4],
            outputs: vec![0.0; n + 3],
        })
    }

    /// Always `"ungraded"` (`basis: ungraded`, `frankensim-jm0o9.3.5`).
    #[must_use]
    pub const fn basis(&self) -> &'static str {
        "ungraded"
    }

    /// Borrow the underlying [`DielectricHeating1dComponent`].
    #[must_use]
    pub const fn component(&self) -> &DielectricHeating1dComponent {
        &self.component
    }

    /// Advance the microwave and `food` by `dt_s`, feeding per-layer absorbed EM power into
    /// `fs-porous`'s `volumetric_heat_w` and reporting magnetron + unabsorbed cavity waste heat
    /// to room air.
    ///
    /// # Errors
    /// [`MicrowaveError::EdgeFocusRefusal`] when `L_edge / D_p < 4.0`, or [`MicrowaveError::Message`]
    /// on invalid inputs or food solver refusal.
    pub fn step(
        &mut self,
        food: &mut FoodBody,
        dt_s: f64,
        power_command_w: f64,
        duty_fraction: f64,
        inner_surface: Surface,
        cx: &Cx<'_>,
    ) -> Result<MicrowaveStep, MicrowaveError> {
        let n = self.component.config().cells.len();
        if food.state().cells.len() != n {
            return Err(MicrowaveError::Message(format!(
                "microwave cell count ({n}) != food cell count ({})",
                food.state().cells.len()
            )));
        }
        self.inputs[0] = self.spec.supply_v;
        self.inputs[1] = power_command_w;
        self.inputs[2] = duty_fraction;
        for k in 0..n {
            self.inputs[3 + k] = food.state().cells[n - 1 - k].temperature_k;
        }
        self.inputs[3 + n] = self.spec.cavity_air_k;

        let mut next_state = self.state.clone();
        self.component
            .propose(
                &self.state,
                dt_s,
                &self.inputs,
                &mut next_state,
                &mut self.outputs,
                cx,
            )
            .map_err(|e| match e {
                DielectricHeatingError::EdgeFocusRefusal {
                    edge_length_m,
                    penetration_depth_m,
                    ratio,
                    min_required_ratio,
                } => MicrowaveError::EdgeFocusRefusal {
                    edge_length_m,
                    penetration_depth_m,
                    ratio,
                    min_required_ratio,
                },
                other => MicrowaveError::Message(format!("microwave propose: {other}")),
            })?;

        let electric_power_w = self.spec.supply_v * self.outputs[0];
        let ambient_loss_w = -self.outputs[1 + n];
        let rf_active_fraction = self.outputs[2 + n];
        let scale = food.scale();
        let mut piece_vol_w = vec![0.0_f64; n];
        for (i, slot) in piece_vol_w.iter_mut().enumerate() {
            let em_layer = n - 1 - i;
            *slot = (-self.outputs[1 + em_layer]) / scale;
        }
        let food_absorbed_w = next_state.last_food_power_w;
        let h_before_j = food.enthalpy_j();
        let boundary = Boundary {
            inner: inner_surface,
            outer: Surface::Air {
                t_k: self.spec.cavity_air_k,
                rh: self.spec.cavity_rh,
                h_w_m2_k: self.spec.cavity_h_w_m2_k,
            },
            p_pa: self.spec.p_pa,
        };
        let food_step = food
            .step_with_volumetric_heat(dt_s, boundary, Some(&piece_vol_w), cx)
            .map_err(MicrowaveError::Message)?;
        let h_after_j = food.enthalpy_j();
        self.state = next_state;

        let e_elec_j = electric_power_w * dt_s;
        let e_food_j = food_absorbed_w * dt_s;
        let e_amb_j = ambient_loss_w * dt_s;
        let denom = e_elec_j.abs().max(1.0);
        let em_energy_closure_rel = (e_elec_j - (e_food_j + e_amb_j)).abs() / denom;
        let dh_food_j = h_after_j - h_before_j;
        let coupled_residual_j =
            e_elec_j + food_step.heat_in_j + food_step.stream_enthalpy_in_j - (dh_food_j + e_amb_j);
        let coupled_energy_closure_rel = coupled_residual_j.abs() / denom;

        Ok(MicrowaveStep {
            basis: self.basis(),
            electric_power_w,
            food_absorbed_w,
            ambient_loss_w,
            rf_active_fraction,
            effective_penetration_depth_m: self.state.last_effective_dp_m,
            em_energy_closure_rel,
            coupled_energy_closure_rel,
            food_step,
        })
    }
}

/// Configuration for a multi-burner commercial gas header and appliance regulator feeding parallel
/// [`GasHob`] burners via `fs-thermal`'s [`GasManifoldComponent`] (`frankensim-jm0o9.3.6`).
///
/// Always ungraded (`basis: "ungraded"`). At a single burner below regulator droop capacity,
/// `btu_droop_fraction == 0.0` so the committed F1521 single-burner operating point stays
/// bit-identical.
#[derive(Debug, Clone, PartialEq)]
pub struct GasManifoldSpec {
    /// Fuel gas supplied by the building header (`NaturalGas` or `PropaneLpg`).
    pub fuel: GasFuel,
    /// Upstream gas supply gauge pressure [inches W.C.].
    pub supply_pressure_wc: f64,
    /// Appliance manifold regulator setpoint [inches W.C.].
    pub regulator_setpoint_wc: f64,
    /// Supply header inner diameter [m].
    pub header_diameter_m: f64,
    /// Supply header equivalent length [m].
    pub header_length_m: f64,
    /// Pipe internal roughness [m] (e.g. `4.5e-5` m for commercial Schedule 40 steel).
    pub roughness_m: f64,
    /// Rated full-input higher heating value [W] per burner branch at `regulator_setpoint_wc`.
    pub branch_rated_hhv_w: Vec<f64>,
}

impl GasManifoldSpec {
    /// Standard commercial Schedule 40 steel header at default supply and regulator pressures
    /// (`7 -> 4 in W.C.` natural gas, `11 -> 10 in W.C.` propane) feeding `n_burners` equal
    /// branches each rated at `burner_rated_hhv_w` [W].
    #[must_use]
    pub fn standard_range(
        fuel: GasFuel,
        header_diameter_m: f64,
        header_length_m: f64,
        n_burners: usize,
        burner_rated_hhv_w: f64,
    ) -> Self {
        Self {
            fuel,
            supply_pressure_wc: fuel.default_supply_wc(),
            regulator_setpoint_wc: fuel.default_regulator_wc(),
            header_diameter_m,
            header_length_m,
            roughness_m: 4.5e-5,
            branch_rated_hhv_w: vec![burner_rated_hhv_w; n_burners],
        }
    }
}

/// One step of [`GasManifoldHobRun`]: header hydraulics, regulator droop, and coupled [`GasHob`]
/// burner operating points.
#[derive(Debug, Clone, PartialEq)]
pub struct GasManifoldHobStep {
    /// Grade basis label (`"ungraded"`).
    pub basis: &'static str,
    /// Regulated manifold gauge pressure delivered to the burners [inches W.C.].
    pub manifold_pressure_wc: f64,
    /// Darcy-Weisbach friction drop along the supply header [inches W.C.].
    pub header_drop_wc: f64,
    /// Total volumetric fuel gas flow across all open branches [m^3/s].
    pub total_flow_m3_s: f64,
    /// Total HHV thermal power supplied by the manifold [W].
    pub total_thermal_power_w: f64,
    /// Fractional firing-rate droop `1 - sqrt(P_manifold / P_reg)` in `[0, 1]`.
    pub btu_droop_fraction: f64,
    /// Per-branch HHV thermal power delivered by the manifold [W].
    pub branch_power_w: Vec<f64>,
    /// Per-branch effective firing fraction `u_i * (1 - btu_droop_fraction)` fed to [`GasHob`].
    pub branch_effective_u: Vec<f64>,
    /// Coupled [`GasHob`] operating point for each open branch (`None` when valve `u_i == 0`).
    pub burner_points: Vec<Option<GasOperatingPoint>>,
    /// Relative branch-to-total power conservation defect.
    pub power_conservation_rel: f64,
}

/// Multi-burner commercial gas header + regulator ([`GasManifoldComponent`]) coupled in front of
/// [`GasHob`] burners (`frankensim-jm0o9.3.6`). Ungraded (`basis: "ungraded"`).
pub struct GasManifoldHobRun {
    manifold: GasManifoldComponent,
    /// Current manifold hydraulic state.
    pub state: GasManifoldState,
    hobs: Vec<GasHob>,
    outputs: Vec<f64>,
}

impl GasManifoldHobRun {
    /// Build a validated gas manifold feeding one [`GasHob`] per branch.
    ///
    /// # Errors
    /// Invalid header geometry, fuel mismatch, zero branches, or burner initialization refusal.
    pub fn new(
        spec: &GasManifoldSpec,
        burner: HobBurner,
        vessel_d_m: f64,
        t_start_k: f64,
        p_pa: f64,
        wetted_wall_m: f64,
    ) -> ApplianceResult<Self> {
        if spec.branch_rated_hhv_w.is_empty() {
            return Err("gas manifold requires at least one burner branch".to_owned());
        }
        let p_reg_pa = spec.regulator_setpoint_wc * INCHES_WC_TO_PA;
        if !(p_reg_pa.is_finite() && p_reg_pa > 0.0) {
            return Err(format!(
                "gas manifold regulator_setpoint_wc must be positive, got {}",
                spec.regulator_setpoint_wc
            ));
        }
        let hhv_j_m3 = spec.fuel.hhv_j_m3();
        let sqrt_p_reg = det::sqrt(p_reg_pa);
        let mut kvs = Vec::with_capacity(spec.branch_rated_hhv_w.len());
        let mut hobs = Vec::with_capacity(spec.branch_rated_hhv_w.len());
        for &rated_w in &spec.branch_rated_hhv_w {
            if !(rated_w.is_finite() && rated_w > 0.0) {
                return Err(format!(
                    "gas manifold branch_rated_hhv_w must be positive, got {rated_w}"
                ));
            }
            let q_rated_m3_s = rated_w / hhv_j_m3;
            kvs.push(q_rated_m3_s / sqrt_p_reg);
            let hob = GasHob::new(burner, vessel_d_m, rated_w, t_start_k, p_pa)?
                .with_wetted_wall(wetted_wall_m)?;
            hobs.push(hob);
        }
        let manifold = GasManifoldComponent::new(
            spec.fuel,
            spec.supply_pressure_wc,
            spec.regulator_setpoint_wc,
            spec.header_diameter_m,
            spec.header_length_m,
            spec.roughness_m,
            kvs,
        )
        .map_err(|e| format!("gas manifold component: {e:?}"))?;
        let state = GasManifoldState::quiescent(spec.regulator_setpoint_wc)
            .map_err(|e| format!("gas manifold state: {e:?}"))?;
        let n = hobs.len();
        Ok(Self {
            manifold,
            state,
            hobs,
            outputs: vec![0.0; 4 + n],
        })
    }

    /// Always `"ungraded"` (`basis: ungraded`, `frankensim-jm0o9.3.6`).
    #[must_use]
    pub const fn basis(&self) -> &'static str {
        "ungraded"
    }

    /// Advance the gas header for `dt_s` at valve settings `valves` (`u_i in [0, 1]`), applying the
    /// resolved header pressure droop to each open [`GasHob`] under a pot at `t_pot_k`.
    ///
    /// # Errors
    /// Invalid valve vector length/range, manifold refusal, or burner operating-point refusal.
    pub fn step(
        &mut self,
        dt_s: f64,
        valves: &[f64],
        t_pot_k: f64,
        p_pa: f64,
        cx: &Cx<'_>,
    ) -> ApplianceResult<GasManifoldHobStep> {
        let n = self.hobs.len();
        if valves.len() != n {
            return Err(format!(
                "gas manifold valves length ({}) != branch count ({n})",
                valves.len()
            ));
        }
        let mut next_state = self.state.clone();
        self.manifold
            .propose(
                &self.state,
                dt_s,
                valves,
                &mut next_state,
                &mut self.outputs,
                cx,
            )
            .map_err(|e| format!("gas manifold propose: {e:?}"))?;
        self.state = next_state;

        let manifold_pressure_wc = self.outputs[0];
        let header_drop_wc = self.outputs[1];
        let total_flow_m3_s = self.outputs[2];
        let total_thermal_power_w = self.outputs[3];
        let branch_power_w = self.outputs[4..4 + n].to_vec();
        let sum_branch_w: f64 = branch_power_w.iter().sum();
        let power_conservation_rel =
            (sum_branch_w - total_thermal_power_w).abs() / total_thermal_power_w.abs().max(1.0);
        let droop = self.state.btu_droop_fraction;

        let mut branch_effective_u = Vec::with_capacity(n);
        let mut burner_points = Vec::with_capacity(n);
        for (hob, &u) in self.hobs.iter().zip(valves) {
            let u_eff = if droop == 0.0 { u } else { u * (1.0 - droop) };
            branch_effective_u.push(u_eff);
            if u_eff > 0.0 {
                burner_points.push(Some(hob.operating_point(t_pot_k, u_eff, p_pa)?));
            } else {
                burner_points.push(None);
            }
        }
        Ok(GasManifoldHobStep {
            basis: self.basis(),
            manifold_pressure_wc,
            header_drop_wc,
            total_flow_m3_s,
            total_thermal_power_w,
            btu_droop_fraction: droop,
            branch_power_w,
            branch_effective_u,
            burner_points,
            power_conservation_rel,
        })
    }
}

/// Water and pot at one temperature (F1521's lumped pot). Enthalpy is measured from the start.
#[derive(Debug, Clone, PartialEq)]
pub struct PotLoad {
    /// Site pressure [Pa].
    pub p_pa: f64,
    /// Water [kg].
    pub water_kg: f64,
    /// Pot [kg].
    pub vessel_kg: f64,
    /// Pot specific heat [J/(kg K)].
    pub vessel_cp: f64,
    /// Start temperature [K].
    pub t_start_k: f64,
    /// IF97 specific enthalpy of the water at the start [J/kg].
    pub h_start_j_kg: f64,
    /// IF97 saturation temperature at the site pressure [K].
    pub t_boil_k: f64,
}

impl PotLoad {
    /// A pot of water at `t_start_k` at site pressure `p_pa`.
    ///
    /// # Errors
    /// IF97 refuses the start state or the saturation pressure.
    pub fn new(
        p_pa: f64,
        water_kg: f64,
        vessel_kg: f64,
        vessel_cp: f64,
        t_start_k: f64,
    ) -> ApplianceResult<Self> {
        let h_start_j_kg = water_liquid(p_pa, t_start_k)?.specific_enthalpy().value();
        let t_boil_k = If97SaturationPair::at_pressure(Pressure::new(p_pa))
            .map_err(|e| format!("IF97 saturation at {p_pa} Pa: {e:?}"))?
            .temperature()
            .value();
        Ok(Self {
            p_pa,
            water_kg,
            vessel_kg,
            vessel_cp,
            t_start_k,
            h_start_j_kg,
            t_boil_k,
        })
    }

    /// Enthalpy above the start state at temperature `t_k` [J].
    ///
    /// # Errors
    /// IF97 refuses the state.
    pub fn enthalpy_j(&self, t_k: f64) -> ApplianceResult<f64> {
        Ok(self.water_kg
            * (water_liquid(self.p_pa, t_k)?.specific_enthalpy().value() - self.h_start_j_kg)
            + self.vessel_kg * self.vessel_cp * (t_k - self.t_start_k))
    }

    /// Heat capacity [J/K] at `t_k`.
    ///
    /// # Errors
    /// IF97 refuses the state.
    pub fn capacity_j_k(&self, t_k: f64) -> ApplianceResult<f64> {
        Ok(self.water_kg * water_liquid(self.p_pa, t_k)?.cp().value()
            + self.vessel_kg * self.vessel_cp)
    }

    /// Wetted wall height [m] of the water charge in a straight-sided pot of diameter
    /// `diameter_m` and height `height_m`, from IF97 liquid density at the start state, capped at
    /// `height_m`.
    ///
    /// # Errors
    /// IF97 refuses the start state, or the pot dimensions are not positive.
    pub fn wetted_wall_m(&self, diameter_m: f64, height_m: f64) -> ApplianceResult<f64> {
        if !(diameter_m.is_finite() && diameter_m > 0.0 && height_m.is_finite() && height_m > 0.0) {
            return Err(format!(
                "pot diameter {diameter_m} m and height {height_m} m must be positive"
            ));
        }
        let rho = water_liquid(self.p_pa, self.t_start_k)?.density().value();
        let area = 0.25 * PI * diameter_m * diameter_m;
        Ok((self.water_kg / (rho * area)).min(height_m))
    }

    /// Temperature holding enthalpy `h_j` (Newton on IF97 `h(T)`; converges to 1e-11 K). The
    /// iterates stay at or below the boil, where IF97's liquid region holds: a step that would
    /// land a hair past the saturation temperature (at the boil, rounding does) is held there.
    ///
    /// # Errors
    /// IF97 refuses a state or Newton does not converge in 60 iterations.
    pub fn temperature_k(&self, h_j: f64, guess_k: f64) -> ApplianceResult<f64> {
        let mut t = guess_k.min(self.t_boil_k);
        for _ in 0..60 {
            let dt = (self.enthalpy_j(t)? - h_j) / self.capacity_j_k(t)?;
            t = (t - dt).min(self.t_boil_k);
            if dt.abs() < 1.0e-11 {
                return Ok(t);
            }
        }
        Err(format!(
            "load temperature inversion did not converge at h = {h_j} J"
        ))
    }
}

/// Result of one simulated heat-up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatUp {
    /// Time at which the load reaches the target temperature [s].
    pub time_to_target_s: f64,
    /// Load temperature at the sample time [K].
    pub temp_at_sample_k: f64,
    /// `|H(T_end) - sum(Q dt)| / sum(Q dt)`: the load's final temperature against the heat its
    /// books received.
    pub energy_residual_rel: f64,
}

/// Heat-up integration step [s] (Heun / explicit trapezoid on the load enthalpy).
pub const HEAT_UP_STEP_S: f64 = 1.0;

/// Heat the load from its start temperature until it has passed both `target_k` and `sample_s`.
/// Each step takes the appliance's heat into the load, `source(T)` [W], once, at the step's
/// starting temperature, so a component with state commits exactly one step per step; the
/// passive losses `loss(T)` [W] use Heun's rule. The crossing time interpolates enthalpy linearly
/// inside the crossing step. A load that reaches the boil before the sample time holds at the
/// saturation temperature, and the loop stops there.
///
/// # Errors
/// The target is not below the boil, the net heat is not positive, six hours pass, or a closure
/// or IF97 fails.
pub fn heat_up(
    load: &PotLoad,
    target_k: f64,
    sample_s: f64,
    mut source: impl FnMut(f64) -> ApplianceResult<f64>,
    mut loss: impl FnMut(f64) -> ApplianceResult<f64>,
) -> ApplianceResult<HeatUp> {
    let h_target = load.enthalpy_j(target_k)?;
    let h_boil = load.enthalpy_j(load.t_boil_k)?;
    if h_target >= h_boil {
        return Err(format!(
            "target {target_k} K is not below the boil {} K",
            load.t_boil_k
        ));
    }
    let (mut t_s, mut h, mut temp) = (0.0_f64, 0.0_f64, load.t_start_k);
    let (mut crossing, mut sample) = (None, None);
    while crossing.is_none() || sample.is_none() {
        if t_s >= 6.0 * 3_600.0 {
            return Err(format!(
                "heat-up did not reach {target_k} K within six hours"
            ));
        }
        let s = source(temp)?;
        let dh = pot_step_dh(load, h, temp, h_boil, s, &mut loss)?;
        if dh <= 0.0 {
            return Err(format!(
                "net heat must be positive while heating (got {dh} J at {temp} K)"
            ));
        }
        if crossing.is_none() && h + dh >= h_target {
            crossing = Some(t_s + HEAT_UP_STEP_S * (h_target - h) / dh);
        }
        if h + dh >= h_boil {
            let boil_s = t_s + HEAT_UP_STEP_S * (h_boil - h) / dh;
            let held = if sample_s <= boil_s {
                load.temperature_k(h + dh * (sample_s - t_s) / HEAT_UP_STEP_S, temp)?
            } else {
                load.t_boil_k
            };
            sample.get_or_insert(held);
            break;
        }
        if sample.is_none() && t_s + HEAT_UP_STEP_S >= sample_s {
            sample = Some(load.temperature_k(h + dh * (sample_s - t_s) / HEAT_UP_STEP_S, temp)?);
        }
        h += dh;
        t_s += HEAT_UP_STEP_S;
        temp = load.temperature_k(h, temp)?;
    }
    let (Some(time_to_target_s), Some(temp_at_sample_k)) = (crossing, sample) else {
        return Err("heat-up ended without a crossing".to_owned());
    };
    Ok(HeatUp {
        time_to_target_s,
        temp_at_sample_k,
        energy_residual_rel: (load.enthalpy_j(temp)? - h).abs() / h,
    })
}

/// One [`HEAT_UP_STEP_S`] from enthalpy `h` at `temp` with the source at `s` [W]: the enthalpy
/// gained [J] (negative when the load cools), the losses by Heun's rule.
fn pot_step_dh(
    load: &PotLoad,
    h: f64,
    temp: f64,
    h_boil: f64,
    s: f64,
    loss: &mut impl FnMut(f64) -> ApplianceResult<f64>,
) -> ApplianceResult<f64> {
    let l1 = loss(temp)?;
    let l2 = loss(load.temperature_k((h + HEAT_UP_STEP_S * (s - l1)).min(h_boil), temp)?)?;
    Ok(HEAT_UP_STEP_S * (s - 0.5 * (l1 + l2)))
}

/// The load's temperature at every whole [`HEAT_UP_STEP_S`] from the start through `until_s`
/// [K], integrated as [`heat_up`] does: `source(t, T)` [W] once at each step's start (it may
/// fall to zero, and the load then cools), the losses `loss(T)` [W] by Heun's rule. Heat past the
/// boil leaves as steam, so the load holds at the saturation temperature.
///
/// # Errors
/// `until_s` is not within six hours, or a closure or IF97 fails.
pub fn pot_trace(
    load: &PotLoad,
    until_s: f64,
    mut source: impl FnMut(f64, f64) -> ApplianceResult<f64>,
    mut loss: impl FnMut(f64) -> ApplianceResult<f64>,
) -> ApplianceResult<Vec<f64>> {
    if !(until_s.is_finite() && (0.0..=6.0 * 3_600.0).contains(&until_s)) {
        return Err(format!(
            "a pot trace runs from 0 to at most six hours, got {until_s} s"
        ));
    }
    let h_boil = load.enthalpy_j(load.t_boil_k)?;
    let n = (until_s / HEAT_UP_STEP_S).ceil() as usize;
    let (mut h, mut temp) = (0.0_f64, load.t_start_k);
    let mut out = Vec::with_capacity(n + 1);
    out.push(temp);
    for k in 0..n {
        let s = source(k as f64 * HEAT_UP_STEP_S, temp)?;
        h = (h + pot_step_dh(load, h, temp, h_boil, s, &mut loss)?).min(h_boil);
        temp = load.temperature_k(h, temp)?;
        out.push(temp);
    }
    Ok(out)
}

/// One burner operating point, at a pot temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GasOperatingPoint {
    /// Firing rate at the lower heating value [W].
    pub firing_rate_lhv_w: f64,
    /// Heat into the pot bottom [W] (impinging-jet convection, gas radiation, and plaque radiation).
    pub bottom_heat_w: f64,
    /// Heat into the wetted pot side wall from the rising exhaust film [W] (`0.0` when film is off).
    pub side_wall_heat_w: f64,
    /// Total heat into the pot (`bottom_heat_w + side_wall_heat_w`) [W].
    pub pan_heat_w: f64,
    /// Exhaust temperature leaving the pot bottom rim before any side-wall heat transfer [K].
    pub rim_exhaust_temp_k: f64,
    /// Exhaust temperature leaving the pot after any wetted side-wall debit [K].
    pub exhaust_temp_k: f64,
    /// Worst elemental residual of the equilibrium flame.
    pub elemental_residual_rel: f64,
    /// Enthalpy residual of the operating point (flame + bottom + side-wall debit).
    pub enthalpy_residual_rel: f64,
    /// Carbon monoxide mole fraction of the exhaust leaving the pot bottom (wet).
    pub y_co_exhaust: f64,
    /// Exhaust leaving the pot [kg/s].
    pub exhaust_kg_s: f64,
    /// Exhaust mass fractions in `fs-gas`'s `kitchen_gas_v1` slot order.
    pub exhaust_mass_fractions: [f64; KITCHEN_GAS_SPECIES_COUNT],
}

/// The burner head and fuel of a gas hob (`fs-gas`'s commercial presets). The default, an open
/// top on natural gas, is the burner the graded F1521 gas range runs; any other is ungraded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HobBurner {
    /// Burner head: open top (star or ring grate), sealed, or porous-ceramic infrared.
    pub style: BurnerStyle,
    /// Fuel: natural gas (as methane) or LPG (as propane).
    pub fuel: BurnerFuel,
}

impl Default for HobBurner {
    fn default() -> Self {
        Self {
            style: BurnerStyle::OpenTop,
            fuel: BurnerFuel::Methane,
        }
    }
}

impl HobBurner {
    /// Whether this is the graded reference burner (open top on natural gas).
    #[must_use]
    pub fn is_reference(&self) -> bool {
        *self == Self::default()
    }

    /// Words for reports and refusals, for example `infrared burner on propane`.
    #[must_use]
    pub fn describe(&self) -> String {
        let style = match self.style {
            BurnerStyle::OpenTop => "open-top burner",
            BurnerStyle::Sealed => "sealed burner",
            BurnerStyle::Infrared => "infrared burner",
        };
        let fuel = match self.fuel {
            BurnerFuel::Methane => "natural gas".to_owned(),
            BurnerFuel::Propane => "propane".to_owned(),
            BurnerFuel::MethanePropaneBlend { ch4_mole_fraction } => {
                format!("a methane-propane blend ({ch4_mole_fraction} methane)")
            }
        };
        format!("{style} on {fuel}")
    }

    /// Water formed per kg of fuel burned [kg/kg]: two moles per mole of methane, four per mole
    /// of propane, weighted by the fuel's mass fractions.
    fn water_per_fuel_kg(fuel_y: &[f64; KITCHEN_GAS_SPECIES_COUNT]) -> f64 {
        fuel_y[SLOT_CH4] * (2.0 * M_H2O_KG_MOL / M_CH4_KG_MOL)
            + fuel_y[SLOT_C3H8] * (4.0 * M_H2O_KG_MOL / M_C3H8_KG_MOL)
    }

    /// Carbon dioxide formed per kg of fuel burned to completion [kg/kg]: one mole per mole of
    /// methane, three per mole of propane, weighted by the fuel's mass fractions.
    fn carbon_dioxide_per_fuel_kg(fuel_y: &[f64; KITCHEN_GAS_SPECIES_COUNT]) -> f64 {
        fuel_y[SLOT_CH4] * (M_CO2_KG_MOL / M_CH4_KG_MOL)
            + fuel_y[SLOT_C3H8] * (3.0 * M_CO2_KG_MOL / M_C3H8_KG_MOL)
    }
}

/// A commercial gas burner (`fs-gas`, GRI-Mech 3.0 equilibrium flame, impinging-jet convection,
/// gas radiation and, for the infrared head, plaque radiation into the pot bottom): by default an
/// open top firing natural gas as methane.
pub struct GasHob {
    bank: BurnerThermochemBank,
    /// Burner configuration (the head's preset on its fuel, rated so it fires at the requested
    /// input at the site pressure).
    pub cfg: BurnerConfig,
    /// The burner head and fuel.
    pub burner: HobBurner,
    /// Lower heating value of the fuel [J/kg].
    pub lhv_j_kg: f64,
    fuel_y: [f64; KITCHEN_GAS_SPECIES_COUNT],
    air_y: [f64; KITCHEN_GAS_SPECIES_COUNT],
    fuel_h: f64,
    air_h: f64,
    /// HHV/LHV of the fuel: the water its combustion forms per kg (two moles per mole of
    /// methane, four per mole of propane) times IF97's latent heat at 25 C, over the LHV.
    pub hhv_over_lhv: f64,
    /// Firing rate at full input, LHV [W].
    pub firing_lhv_w: f64,
    /// Firing rate at full input, HHV [W].
    pub input_hhv_w: f64,
    /// Wetted pot side-wall height swept by the rising exhaust film [m] (`0.0` = bottom heat only).
    pub wetted_wall_m: f64,
}

impl GasHob {
    /// An open-top burner on natural gas: [`GasHob::new`] with the graded reference burner.
    ///
    /// # Errors
    /// The burner bank or a probe operating point fails.
    pub fn open_top(
        vessel_d_m: f64,
        input_hhv_w: f64,
        t_start_k: f64,
        p_pa: f64,
    ) -> ApplianceResult<Self> {
        Self::new(
            HobBurner::default(),
            vessel_d_m,
            input_hhv_w,
            t_start_k,
            p_pa,
        )
    }

    /// The `burner` head on its fuel under a pot of diameter `vessel_d_m`, firing `input_hhv_w`
    /// (higher heating value) at full input at site pressure `p_pa`. The fixed-orifice law scales
    /// the sea-level rating by `sqrt((p + dp_reg) / (p_sea + dp_reg))`, with the fuel's own
    /// regulator pressure; the rating is inverted from it. How much of the fire reaches the pot
    /// (and so the efficiency) comes from the head's flame and heat transfer, never a typed number.
    ///
    /// # Errors
    /// The burner bank or a probe operating point fails.
    pub fn new(
        burner: HobBurner,
        vessel_d_m: f64,
        input_hhv_w: f64,
        t_start_k: f64,
        p_pa: f64,
    ) -> ApplianceResult<Self> {
        let p = p_pa;
        let bank =
            BurnerThermochemBank::new().map_err(|e| format!("GRI-Mech 3.0 burner bank: {e:?}"))?;
        let fuel_y = burner.fuel.mass_fractions();
        let air_y = dry_air_mass_fractions();
        let fuel_h = bank
            .specific_enthalpy_janaf_j_kg(300.0, &fuel_y)
            .map_err(|e| format!("fuel enthalpy: {e:?}"))?;
        let air_h = bank
            .specific_enthalpy_janaf_j_kg(300.0, &air_y)
            .map_err(|e| format!("air enthalpy: {e:?}"))?;
        let mut cfg = match burner.style {
            BurnerStyle::OpenTop => BurnerConfig::commercial_open_top(vessel_d_m),
            BurnerStyle::Sealed => BurnerConfig::commercial_sealed(vessel_d_m),
            BurnerStyle::Infrared => BurnerConfig::commercial_infrared(vessel_d_m),
        }
        .with_fuel(burner.fuel);
        let probe = bank
            .evaluate_operating_point(
                &cfg,
                fuel_h,
                &fuel_y,
                air_h,
                &air_y,
                t_start_k,
                1.0,
                p,
                || false,
            )
            .map_err(|e| format!("{} probe operating point: {e:?}", burner.describe()))?;
        let lhv_j_kg = probe.firing_rate_lhv_w / probe.fuel_mass_rate_kg_s;
        let sat25 = If97SaturationPair::at_temperature(Temperature::new(298.15))
            .map_err(|e| format!("IF97 at 25 C: {e:?}"))?;
        let h_fg_25 =
            sat25.vapor().specific_enthalpy().value() - sat25.liquid().specific_enthalpy().value();
        let hhv_over_lhv = 1.0 + HobBurner::water_per_fuel_kg(&fuel_y) * h_fg_25 / lhv_j_kg;
        let firing_lhv_w = input_hhv_w / hhv_over_lhv;
        let dp = cfg.regulator_gauge_pressure_pa;
        cfg.rated_input_w = firing_lhv_w / ((p + dp) / (SEA_LEVEL_PRESSURE_PA + dp)).sqrt();
        Ok(Self {
            bank,
            cfg,
            burner,
            lhv_j_kg,
            fuel_y,
            air_y,
            fuel_h,
            air_h,
            hhv_over_lhv,
            firing_lhv_w,
            input_hhv_w,
            wetted_wall_m: 0.0,
        })
    }

    /// Attach a wetted pot side-wall height [m] (`0.0` leaves the burner bottom-only, bit for bit).
    ///
    /// # Errors
    /// `wetted_wall_m` is negative or non-finite.
    pub fn with_wetted_wall(mut self, wetted_wall_m: f64) -> ApplianceResult<Self> {
        if !(wetted_wall_m.is_finite() && wetted_wall_m >= 0.0) {
            return Err(format!(
                "wetted pot side-wall height must be non-negative and finite, got {wetted_wall_m} m"
            ));
        }
        self.wetted_wall_m = wetted_wall_m;
        Ok(self)
    }

    /// JANAF specific enthalpy [J/kg] of an exhaust mixture at `t_k` on the burner's own bank.
    ///
    /// # Errors
    /// The thermochemistry bank refuses the temperature or mixture.
    pub fn exhaust_enthalpy_j_kg(
        &self,
        t_k: f64,
        mass_fractions: &[f64; KITCHEN_GAS_SPECIES_COUNT],
    ) -> ApplianceResult<f64> {
        self.bank
            .specific_enthalpy_janaf_j_kg(t_k, mass_fractions)
            .map_err(|e| format!("exhaust JANAF enthalpy at {t_k} K: {e:?}"))
    }

    /// Mean forced-convection film coefficient [W/(m^2 K)] and dry-air specific heat [J/(kg K)]
    /// for exhaust leaving the burner-to-pot gap at `t_rim_k` and sweeping a wetted vertical pot
    /// wall of diameter `d_m` and height `wetted_wall_m` at `t_pot_k` (flat-plate laminar average,
    /// Z. Angew. Math. Mech. 1921, via `fs-convection`; USSA 1976 dry air at the film temperature).
    ///
    /// # Errors
    /// The air model or convection correlation refuses the state.
    pub fn side_wall_film_h_w_m2_k(
        t_rim_k: f64,
        t_pot_k: f64,
        exhaust_kg_s: f64,
        d_m: f64,
        wetted_wall_m: f64,
        gap_m: f64,
        p_pa: f64,
    ) -> ApplianceResult<(f64, f64)> {
        let t_film = 0.5 * (t_rim_k + t_pot_k);
        let g = GasState::try_new(&GasSpec::dry_air_ussa1976(), t_film, p_pa)
            .map_err(|e| format!("USSA 1976 dry air at {t_film} K: {e:?}"))?;
        let u = exhaust_kg_s / (g.density * PI * d_m * gap_m);
        let re = g.density * u * wetted_wall_m / g.dynamic_viscosity;
        if re < 1.0 {
            return Ok((0.0, g.specific_heat_cp));
        }
        let id = if re < 5.0e5 {
            CorrelationId::FlatPlateLaminarAverage
        } else {
            CorrelationId::FlatPlateTurbulentAverage
        };
        let n = evaluate_convection(id, CorrelationInputs::forced(re, g.prandtl))
            .map_err(|e| format!("{id:?} refused Re={re:e}, Pr={}: {e:?}", g.prandtl))?;
        Ok((
            n.evidence().value * g.thermal_conductivity / wetted_wall_m,
            g.specific_heat_cp,
        ))
    }

    /// The burner at setting `turndown_u` (1 = full input) under a pot at `t_pot_k`.
    ///
    /// When `self.wetted_wall_m > 0.0`, exhaust leaving the pot bottom rim sweeps the wetted side
    /// wall through [`Self::side_wall_film_h_w_m2_k`], adding `side_wall_heat_w` to `pan_heat_w`
    /// and debiting the exact JANAF exhaust enthalpy so First-Law energy closure holds.
    ///
    /// # Errors
    /// The burner or exhaust enthalpy model refuses the operating point.
    pub fn operating_point(
        &self,
        t_pot_k: f64,
        turndown_u: f64,
        p_pa: f64,
    ) -> ApplianceResult<GasOperatingPoint> {
        let op = self
            .bank
            .evaluate_operating_point(
                &self.cfg,
                self.fuel_h,
                &self.fuel_y,
                self.air_h,
                &self.air_y,
                t_pot_k,
                turndown_u,
                p_pa,
                || false,
            )
            .map_err(|e| format!("burner operating point at {t_pot_k} K: {e:?}"))?;
        let bottom_heat_w = op.pan_total_heat_w;
        let rim_exhaust_temp_k = op.exhaust_temp_k;
        let (side_wall_heat_w, exhaust_temp_k, enthalpy_residual_rel) = if self.wetted_wall_m > 0.0
            && rim_exhaust_temp_k > t_pot_k
            && op.exhaust_mass_rate_kg_s > 0.0
        {
            let m_exh = op.exhaust_mass_rate_kg_s;
            let (h_side, cp_film) = Self::side_wall_film_h_w_m2_k(
                rim_exhaust_temp_k,
                t_pot_k,
                m_exh,
                self.cfg.pan_diameter_m,
                self.wetted_wall_m,
                self.cfg.standoff_gap_m,
                p_pa,
            )?;
            let c_dot = m_exh * cp_film;
            let area = PI * self.cfg.pan_diameter_m * self.wetted_wall_m;
            let q_raw = if h_side > 0.0 && c_dot > 0.0 {
                c_dot
                    * (rim_exhaust_temp_k - t_pot_k)
                    * (1.0 - fs_math::det::exp(-(h_side * area) / c_dot))
            } else {
                0.0
            };
            let h_rim =
                self.exhaust_enthalpy_j_kg(rim_exhaust_temp_k, &op.exhaust_mass_fractions)?;
            let t_floor = t_pot_k.max(200.0);
            let h_floor = self.exhaust_enthalpy_j_kg(t_floor, &op.exhaust_mass_fractions)?;
            let max_debit_w = (m_exh * (h_rim - h_floor)).max(0.0);
            let q_side = q_raw.clamp(0.0, max_debit_w);
            let h_target = h_rim - q_side / m_exh;
            let mut lo = t_floor;
            let mut hi = rim_exhaust_temp_k;
            for _ in 0..64 {
                let mid = 0.5 * (lo + hi);
                let h_mid = self.exhaust_enthalpy_j_kg(mid, &op.exhaust_mass_fractions)?;
                if h_mid < h_target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let t_out = 0.5 * (lo + hi);
            let h_out = self.exhaust_enthalpy_j_kg(t_out, &op.exhaust_mass_fractions)?;
            let debit_w = m_exh * (h_rim - h_out);
            let side_res = (debit_w - q_side).abs() / op.firing_rate_lhv_w.max(1.0);
            (q_side, t_out, op.relative_enthalpy_residual.max(side_res))
        } else {
            (0.0, rim_exhaust_temp_k, op.relative_enthalpy_residual)
        };
        Ok(GasOperatingPoint {
            firing_rate_lhv_w: op.firing_rate_lhv_w,
            bottom_heat_w,
            side_wall_heat_w,
            pan_heat_w: bottom_heat_w + side_wall_heat_w,
            rim_exhaust_temp_k,
            exhaust_temp_k,
            elemental_residual_rel: op.max_relative_elemental_residual,
            enthalpy_residual_rel,
            y_co_exhaust: op.y_co_exhaust,
            exhaust_kg_s: op.exhaust_mass_rate_kg_s,
            exhaust_mass_fractions: op.exhaust_mass_fractions,
        })
    }
}

/// The induction coil preset the F1521 induction grade uses: the component's 3.5 kW commercial
/// coil under a tri-ply stainless pot base of diameter `vessel_d_m`.
#[must_use]
pub fn commercial_induction_config(vessel_d_m: f64) -> InductionCoilConfig {
    induction_config(PanBase::default(), vessel_d_m)
}

/// The component's 3.5 kW commercial coil under `pan`, whose base has the pot's diameter
/// `vessel_d_m` unless the pan names its own. The coil's gap and frequency stay fixed
/// ([`INDUCTION_GAP_M`], [`INDUCTION_FREQUENCY_HZ`]): a pan is the operator's, the coil is not.
#[must_use]
pub fn induction_config(pan: PanBase, vessel_d_m: f64) -> InductionCoilConfig {
    let d = pan.diameter_m.unwrap_or(vessel_d_m);
    let base = match pan.material {
        PanMaterial::TriPlyStainless => CookwareBaseSpec::tri_ply_stainless(d),
        PanMaterial::CastIron => CookwareBaseSpec::cast_iron(d),
        PanMaterial::PureAluminum => CookwareBaseSpec::pure_aluminum(d),
    };
    InductionCoilConfig::commercial_3500w(base, INDUCTION_RINGS)
}

/// What a pan's base is made of (`fs-em`'s cookware presets).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PanMaterial {
    /// Induction-ready tri-ply: 0.6 mm ferritic 430 stainless under a 1.8 mm aluminium core and a
    /// 0.5 mm 304 stainless inner wall. The pan the graded F1521 induction hob runs.
    #[default]
    TriPlyStainless,
    /// 4 mm cast iron.
    CastIron,
    /// 3 mm pure aluminium: too little impedance for the inverter, which cuts out.
    PureAluminum,
}

/// The pan on an induction hob: its base's material and, when it differs from the pot's, its
/// conducting diameter. The default (tri-ply at the pot's diameter) is the graded F1521 pan; any
/// other is ungraded.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PanBase {
    /// Base material.
    pub material: PanMaterial,
    /// Conducting base diameter [m], when not the pot's.
    pub diameter_m: Option<f64>,
}

impl PanBase {
    /// Whether this is the graded reference pan (tri-ply at the pot's diameter).
    #[must_use]
    pub fn is_reference(&self) -> bool {
        *self == Self::default()
    }

    /// Words for reports and refusals, for example `cast-iron pan`.
    #[must_use]
    pub fn describe(&self) -> String {
        let material = match self.material {
            PanMaterial::TriPlyStainless => "tri-ply stainless",
            PanMaterial::CastIron => "cast-iron",
            PanMaterial::PureAluminum => "pure aluminium",
        };
        match self.diameter_m {
            Some(d) => format!("{material} pan with a {:.0} mm base", d * 1_000.0),
            None => format!("{material} pan"),
        }
    }
}

/// One committed induction-coil step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InductionStep {
    /// Electrical input [W].
    pub elec_w: f64,
    /// Heat into the pot [W].
    pub pan_w: f64,
    /// Heat the coil gives to the ambient [W].
    pub ambient_w: f64,
    /// Coil stored-energy change over the step [J].
    pub stored_change_j: f64,
    /// Coupling efficiency at the end of the step.
    pub coupling: f64,
}

/// The `fs-em` induction coil (2-D planar eddy-current solve with multilayer skin-depth surface
/// impedance) with its own thermal state.
pub struct InductionHob {
    coil: InductionCoilComponent,
    /// Coil state.
    pub state: InductionCoilState,
    outputs: Vec<f64>,
    /// Supply voltage [V].
    pub supply_v: f64,
}

impl InductionHob {
    /// A hob built from `config`, coil at room temperature.
    ///
    /// # Errors
    /// The coil component refuses the configuration.
    pub fn new(config: InductionCoilConfig, room_k: f64, supply_v: f64) -> ApplianceResult<Self> {
        let coil =
            InductionCoilComponent::new(config).map_err(|e| format!("induction coil: {e:?}"))?;
        Ok(Self {
            coil,
            state: InductionCoilState::new(room_k),
            outputs: vec![0.0; INDUCTION_RINGS + 3],
            supply_v,
        })
    }

    /// Commit `dt_s` commanding `commanded_w` with the pot base at `t_pot_k`. When the coil
    /// takes the whole interval in one step the powers are that step's outputs; when it asks
    /// for shorter steps the interval is covered by several and the powers are their means.
    ///
    /// # Errors
    /// The coil refuses a step or leaves nominal operation.
    pub fn step(
        &mut self,
        dt_s: f64,
        t_pot_k: f64,
        commanded_w: f64,
        room_k: f64,
        cx: &Cx<'_>,
    ) -> ApplianceResult<InductionStep> {
        let mut inputs = vec![
            self.supply_v,
            commanded_w,
            INDUCTION_FREQUENCY_HZ,
            INDUCTION_GAP_M,
        ];
        inputs.extend([t_pot_k; INDUCTION_RINGS]);
        inputs.push(room_k);
        let (mut done, mut h) = (0.0_f64, dt_s);
        let (mut elec_j, mut pan_j, mut ambient_j, mut stored_j) = (0.0, 0.0, 0.0, 0.0);
        let mut single = None;
        while done < dt_s {
            let step = h.min(dt_s - done);
            let mut next = self.state.clone();
            let proposal = self
                .coil
                .propose(&self.state, step, &inputs, &mut next, &mut self.outputs, cx)
                .map_err(|e| format!("induction coil step: {e:?}"))?;
            let receipt = match proposal {
                Proposal::Step(receipt) => receipt,
                Proposal::Shorten { dt_s: shorter } => {
                    if !(shorter > 0.0 && shorter < step) {
                        return Err(format!(
                            "the coil asked for a step of {shorter} s from {step} s"
                        ));
                    }
                    h = shorter;
                    continue;
                }
            };
            if !matches!(next.status, InductionDiagnosticStatus::Nominal) {
                return Err(format!(
                    "the coil left nominal operation ({:?}) at pot temperature {t_pot_k} K",
                    next.status
                ));
            }
            let elec_w = self.supply_v * self.outputs[0];
            let pan_w: f64 = self.outputs[1..=INDUCTION_RINGS].iter().map(|q| -q).sum();
            let ambient_w = -self.outputs[1 + INDUCTION_RINGS];
            let coupling = next.last_coupling_efficiency;
            self.state = next;
            if step == dt_s {
                single = Some(InductionStep {
                    elec_w,
                    pan_w,
                    ambient_w,
                    stored_change_j: receipt.stored_change_j,
                    coupling,
                });
                break;
            }
            elec_j += elec_w * step;
            pan_j += pan_w * step;
            ambient_j += ambient_w * step;
            stored_j += receipt.stored_change_j;
            done += step;
            single = Some(InductionStep {
                elec_w: elec_j / done,
                pan_w: pan_j / done,
                ambient_w: ambient_j / done,
                stored_change_j: stored_j,
                coupling,
            });
        }
        single.ok_or_else(|| "the coil took no step".to_owned())
    }
}

// ---------------------------------------------------------------------------------------------
// Hot-food holding cabinet (F0.4, ASTM F2140)
// ---------------------------------------------------------------------------------------------

/// Manufacturers' standard gauge for stainless steel sheet, 20 gauge [m].
pub const SHEET_20GA_M: f64 = 0.0375 * INCH_M;
/// Manufacturers' standard gauge for stainless steel sheet, 22 gauge [m].
pub const SHEET_22GA_M: f64 = 0.0312 * INCH_M;
/// Insulation cells through a cabinet wall.
pub const CABINET_WALL_CELLS: usize = 8;
/// Molar mass of water over that of dry air: the ratio `fs-airflow`'s psychrometrics use.
const WATER_AIR_MOLAR_MASS_RATIO: f64 = 18.015_28 / 28.964_7;
/// Specific heat of dry air [J/(kg K)]: `fs-airflow`'s psychrometric value.
const CP_DRY_AIR_J_KG_K: f64 = 1_006.0;
/// Specific gas constant of dry air [J/(kg K)].
const R_DRY_AIR_J_KG_K: f64 = 8.314_462_618 / 0.028_964_7;

/// An electric hot-food holding cabinet (ASTM F2140): a stainless box insulated all round, whose
/// element and blower heat the air inside.
#[derive(Debug, Clone, PartialEq)]
pub struct CabinetSpec {
    /// Interior width, depth and height [m].
    pub interior_m: [f64; 3],
    /// Insulation between the liner and the skin, all round [m].
    pub wall_m: f64,
    /// Interior liner sheet [m].
    pub liner_m: f64,
    /// Exterior skin sheet [m].
    pub skin_m: f64,
    /// Insulation thermal conductivity [W/(m K)].
    pub insulation_k_w_m_k: f64,
    /// Insulation density [kg/m^3].
    pub insulation_rho_kg_m3: f64,
    /// Insulation specific heat [J/(kg K)].
    pub insulation_cp_j_kg_k: f64,
    /// Heat capacity of what sits inside besides the liner and the air (slides, racks, the
    /// element's housing, the blower), per unit interior volume [J/(K m^3)].
    pub fittings_j_k_m3: f64,
    /// Doors.
    pub doors: usize,
    /// Each door's clear opening, width and height [m].
    pub door_m: [f64; 2],
    /// Conductance from the inside to the room around each door's edge (seal, breaker strip,
    /// hinges and latch), per metre of door perimeter [W/(m K)].
    pub door_edge_w_m_k: f64,
    /// Element and blower input while the thermostat calls for heat [W].
    pub element_w: f64,
    /// Thermostat switching differential [K]: off at the setpoint, on again this far below it.
    pub differential_k: f64,
    /// Exterior skin emissivity.
    pub skin_emissivity: f64,
    /// Water in the humidity pan at the start [kg]; zero without one.
    pub pan_water_kg: f64,
    /// Humidity element [W]: boils the pan's water off while the inside is drier than the
    /// humidity setting, so it bounds how fast the pan restores the humidity; zero without one.
    pub humidity_w: f64,
    /// Dry air the closed cabinet exchanges with the room through its door seals [kg/s]. It
    /// carries vapour out; its sensible heat is part of the door-edge conductance.
    pub seal_air_kg_s: f64,
    /// Holding temperature the pan water's latent heat and the steel's specific heat are taken
    /// at [K].
    pub hold_k: f64,
}

impl CabinetSpec {
    /// Outer dimensions of the box `x` metres out from the liner [m].
    fn box_at(&self, x: f64) -> [f64; 3] {
        let [w, d, h] = self.interior_m;
        [w + 2.0 * x, d + 2.0 * x, h + 2.0 * x]
    }

    /// Surface of the box `x` metres out from the liner [m^2]: the liner at 0, the skin at
    /// [`wall_m`](Self::wall_m).
    #[must_use]
    pub fn area_at_m2(&self, x: f64) -> f64 {
        let [w, d, h] = self.box_at(x);
        2.0 * (w * d + w * h + d * h)
    }

    fn volume_at_m3(&self, x: f64) -> f64 {
        let [w, d, h] = self.box_at(x);
        w * d * h
    }

    /// Interior volume [m^3].
    #[must_use]
    pub fn interior_volume_m3(&self) -> f64 {
        self.volume_at_m3(0.0)
    }

    /// Door edge, all doors [m].
    #[must_use]
    pub fn door_perimeter_m(&self) -> f64 {
        self.doors as f64 * 2.0 * (self.door_m[0] + self.door_m[1])
    }

    /// Liner [kg] (AISI 304).
    #[must_use]
    pub fn liner_kg(&self) -> f64 {
        RHO_SS304_KG_M3 * self.liner_m * self.area_at_m2(0.0)
    }

    /// Skin [kg] (AISI 304).
    #[must_use]
    pub fn skin_kg(&self) -> f64 {
        RHO_SS304_KG_M3 * self.skin_m * self.area_at_m2(self.wall_m)
    }

    /// Insulation [kg].
    #[must_use]
    pub fn insulation_kg(&self) -> f64 {
        self.insulation_rho_kg_m3 * (self.volume_at_m3(self.wall_m) - self.volume_at_m3(0.0))
    }

    /// AISI 304 specific heat at the holding temperature [J/(kg K)], linear between its 300 K
    /// and 400 K values.
    #[must_use]
    pub fn steel_cp_j_kg_k(&self) -> f64 {
        CP_SS304_300K_J_KG_K
            + (CP_SS304_400K_J_KG_K - CP_SS304_300K_J_KG_K) * (self.hold_k - 300.0) / 100.0
    }

    /// Checks every number against its physical range.
    ///
    /// # Errors
    /// The first number outside its range, by name.
    pub fn validate(&self) -> ApplianceResult<()> {
        let checks = [
            ("interior width", self.interior_m[0], 0.05, 5.0),
            ("interior depth", self.interior_m[1], 0.05, 5.0),
            ("interior height", self.interior_m[2], 0.05, 5.0),
            ("wall_m", self.wall_m, 1.0e-3, 0.5),
            ("liner_m", self.liner_m, 1.0e-4, 0.01),
            ("skin_m", self.skin_m, 1.0e-4, 0.01),
            ("insulation_k_w_m_k", self.insulation_k_w_m_k, 1.0e-3, 5.0),
            (
                "insulation_rho_kg_m3",
                self.insulation_rho_kg_m3,
                1.0,
                3_000.0,
            ),
            (
                "insulation_cp_j_kg_k",
                self.insulation_cp_j_kg_k,
                100.0,
                5_000.0,
            ),
            ("fittings_j_k_m3", self.fittings_j_k_m3, 0.0, 1.0e7),
            ("door width", self.door_m[0], 0.05, 5.0),
            ("door height", self.door_m[1], 0.05, 5.0),
            ("door_edge_w_m_k", self.door_edge_w_m_k, 0.0, 100.0),
            ("element_w", self.element_w, 0.0, 1.0e5),
            ("differential_k", self.differential_k, 1.0e-3, 50.0),
            ("skin_emissivity", self.skin_emissivity, 1.0e-3, 1.0),
            ("pan_water_kg", self.pan_water_kg, 0.0, 100.0),
            ("humidity_w", self.humidity_w, 0.0, 1.0e5),
            ("seal_air_kg_s", self.seal_air_kg_s, 0.0, 1.0),
            ("hold_k", self.hold_k, 280.0, 400.0),
        ];
        for (name, v, lo, hi) in checks {
            if !v.is_finite() || v < lo || v > hi {
                return Err(format!("cabinet {name} = {v} outside [{lo}, {hi}]"));
            }
        }
        if self.doors == 0 {
            return Err("a cabinet has at least one door".to_owned());
        }
        Ok(())
    }
}

/// What one cabinet step did: powers are means over the step, temperatures at its end.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CabinetStep {
    /// Element input [W].
    pub element_w: f64,
    /// Humidity element input [W]: the latent heat of the water it boiled off.
    pub humidity_w: f64,
    /// Inside temperature [K].
    pub inside_k: f64,
    /// Skin temperature [K].
    pub skin_k: f64,
    /// Heat to the room through the walls and around the door edges [W].
    pub envelope_w: f64,
    /// Heat leaving through an open door, sensible and latent [W].
    pub door_w: f64,
    /// Latent heat leaving with the vapour the closed door seals pass [W].
    pub seal_latent_w: f64,
    /// Water the humidity pan gave up [kg].
    pub evaporated_kg: f64,
    /// Relative humidity inside.
    pub rh: f64,
    /// `|stored-energy change - port energy|` over the largest of the energy in, the energy out
    /// and the stored change.
    pub defect_rel: f64,
}

/// An electric hot-food holding cabinet in a room.
///
/// Nodes, liner outward: the inside (air, liner, fittings and pan water at one temperature,
/// mixed by the blower), [`CABINET_WALL_CELLS`] insulation cells whose areas grow with the box
/// from liner to skin, and the skin. Each step is backward Euler on that chain, with the skin's
/// natural-convection and radiation film, the door's counterflow and the door-edge conductance
/// as conductances to the room, so a step of any length is stable and its first-law books close
/// to rounding. The vapour inside carries the pan water's latent heat at the holding temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct HoldingCabinet {
    spec: CabinetSpec,
    p_pa: f64,
    /// Node temperatures [K]: inside, insulation cells, skin.
    t: Vec<f64>,
    /// Node heat capacities [J/K].
    c: Vec<f64>,
    /// Conductances between consecutive nodes [W/K].
    g: Vec<f64>,
    /// Dry air inside [kg], fixed at the room temperature's density.
    air_kg: f64,
    /// Humidity ratio inside [kg water / kg dry air].
    omega: f64,
    /// Water left in the pan [kg].
    pan_kg: f64,
    /// Latent heat of the pan's water at the holding temperature [J/kg].
    latent_j_kg: f64,
    /// The thermostat calls for heat.
    heating: bool,
}

/// Solves `lower[i] x[i-1] + diag[i] x[i] + upper[i] x[i+1] = rhs[i]` (Thomas algorithm).
fn tridiagonal(lower: &[f64], diag: &[f64], upper: &[f64], rhs: &[f64]) -> Vec<f64> {
    let n = diag.len();
    let mut up = vec![0.0; n];
    let mut x = vec![0.0; n];
    up[0] = upper[0] / diag[0];
    x[0] = rhs[0] / diag[0];
    for i in 1..n {
        let m = diag[i] - lower[i] * up[i - 1];
        up[i] = upper[i] / m;
        x[i] = (rhs[i] - lower[i] * x[i - 1]) / m;
    }
    for i in (0..n - 1).rev() {
        x[i] -= up[i] * x[i + 1];
    }
    x
}

impl HoldingCabinet {
    /// The cabinet cold: every node at the room's temperature, the air inside at its humidity.
    ///
    /// # Errors
    /// The spec fails [`CabinetSpec::validate`], or the air or water models refuse the state.
    pub fn new(spec: &CabinetSpec, room: MoistAirState, p_pa: f64) -> ApplianceResult<Self> {
        spec.validate()?;
        let n = CABINET_WALL_CELLS;
        let dx = spec.wall_m / n as f64;
        let cp_steel = spec.steel_cp_j_kg_k();
        let volume = spec.interior_volume_m3();
        let air_kg = p_pa * volume / (R_DRY_AIR_J_KG_K * room.temperature_k);
        let cp_water = water_liquid(p_pa, spec.hold_k)?.cp().value();
        let sat = If97SaturationPair::at_temperature(Temperature::new(spec.hold_k))
            .map_err(|e| format!("IF97 saturation at {} K: {e:?}", spec.hold_k))?;
        let latent_j_kg =
            sat.vapor().specific_enthalpy().value() - sat.liquid().specific_enthalpy().value();
        let mut c = Vec::with_capacity(n + 2);
        c.push(
            spec.liner_kg() * cp_steel
                + spec.fittings_j_k_m3 * volume
                + air_kg * CP_DRY_AIR_J_KG_K
                + spec.pan_water_kg * cp_water,
        );
        for i in 0..n {
            let shell = spec.volume_at_m3((i + 1) as f64 * dx) - spec.volume_at_m3(i as f64 * dx);
            c.push(spec.insulation_rho_kg_m3 * spec.insulation_cp_j_kg_k * shell);
        }
        c.push(spec.skin_kg() * cp_steel);
        // Node positions out from the liner: the inside at the liner, each cell at its centre,
        // the skin at the wall's outer face. The liner and skin sheets add no resistance.
        let x: Vec<f64> = std::iter::once(0.0)
            .chain((0..n).map(|i| (i as f64 + 0.5) * dx))
            .chain(std::iter::once(spec.wall_m))
            .collect();
        let g = x
            .windows(2)
            .map(|p| spec.insulation_k_w_m_k * spec.area_at_m2(0.5 * (p[0] + p[1])) / (p[1] - p[0]))
            .collect();
        let omega = evaluate_moist_air("room", room, p_pa)
            .map_err(|e| format!("room air: {e}"))?
            .humidity_ratio_kg_kg_da;
        Ok(Self {
            spec: spec.clone(),
            p_pa,
            t: vec![room.temperature_k; n + 2],
            c,
            g,
            air_kg,
            omega,
            pan_kg: spec.pan_water_kg,
            latent_j_kg,
            heating: false,
        })
    }

    /// The cabinet's spec.
    #[must_use]
    pub fn spec(&self) -> &CabinetSpec {
        &self.spec
    }

    /// Inside temperature [K].
    #[must_use]
    pub fn inside_k(&self) -> f64 {
        self.t[0]
    }

    /// Water left in the humidity pan [kg].
    #[must_use]
    pub fn pan_kg(&self) -> f64 {
        self.pan_kg
    }

    /// Latent heat of the pan's water at the holding temperature, the vapour inside's [J/kg].
    #[must_use]
    pub fn latent_j_kg(&self) -> f64 {
        self.latent_j_kg
    }

    /// Heat capacity of the inside node: liner, fittings, air and pan water [J/K].
    #[must_use]
    pub fn inside_capacity_j_k(&self) -> f64 {
        self.c[0]
    }

    /// Heat capacity of the whole cabinet: inside, insulation and skin [J/K].
    #[must_use]
    pub fn heat_capacity_j_k(&self) -> f64 {
        self.c.iter().sum()
    }

    /// Energy stored [J]: each node's heat capacity times its temperature, plus the latent heat
    /// of the vapour inside.
    #[must_use]
    pub fn stored_energy_j(&self) -> f64 {
        self.c.iter().zip(&self.t).map(|(c, t)| c * t).sum::<f64>()
            + self.latent_j_kg * self.air_kg * self.omega
    }

    /// Relative humidity inside.
    ///
    /// # Errors
    /// The saturation model refuses the inside temperature.
    pub fn rh(&self) -> ApplianceResult<f64> {
        let vapour_pa = self.omega * self.p_pa / (WATER_AIR_MOLAR_MASS_RATIO + self.omega);
        let sat_pa = saturation_vapor_pressure_moist_air_pa(self.t[0])
            .map_err(|e| format!("saturation at {} K: {e}", self.t[0]))?;
        Ok(vapour_pa / sat_pa)
    }

    /// Take up what food inside gave off over a step: `heat_j` of heat and `vapour_kg` of water
    /// vapour at the cabinet's latent heat (either negative when the food drew it). Vapour the
    /// air cannot hold condenses on the liner, which keeps its latent heat; returns the kilograms
    /// that condensed. The stored energy changes by `heat_j + latent * vapour_kg`.
    ///
    /// # Errors
    /// The food drew more vapour than the air held, or the moist-air model refuses the state.
    pub fn take_from_food(&mut self, heat_j: f64, vapour_kg: f64) -> ApplianceResult<f64> {
        self.t[0] += heat_j / self.c[0];
        self.omega += vapour_kg / self.air_kg;
        if self.omega < 0.0 {
            return Err(format!(
                "the food drew {} kg more vapour than the cabinet's air held",
                -self.omega * self.air_kg
            ));
        }
        if self.rh()? <= 1.0 {
            return Ok(0.0);
        }
        // The liner warms as the vapour condenses on it, so the balance is met by halving.
        let (t0, omega0) = (self.t[0], self.omega);
        let warming_k = self.latent_j_kg * self.air_kg / self.c[0];
        let (mut low, mut high) = (0.0_f64, omega0);
        for _ in 0..60 {
            let mid = 0.5 * (low + high);
            self.omega = omega0 - mid;
            self.t[0] = t0 + warming_k * mid;
            if self.rh()? > 1.0 {
                low = mid;
            } else {
                high = mid;
            }
        }
        self.omega = omega0 - high;
        self.t[0] = t0 + warming_k * high;
        Ok(self.air_kg * high)
    }

    /// Conductance around the door edges [W/K].
    fn edge_w_k(&self) -> f64 {
        self.spec.door_edge_w_m_k * self.spec.door_perimeter_m()
    }

    /// The skin's film conductance to the room [W/K] with the skin at `skin_k`: natural
    /// convection from the four sides (Churchill-Chu vertical plate over the outer height), the
    /// top and the underside (horizontal-plate cards, `L = A/P`, unstable on the side the warm
    /// air rises from), and grey radiation, as heat over the temperature difference. A face
    /// whose Rayleigh number sits below every card's range convects nothing.
    ///
    /// # Errors
    /// A correlation or the air model refuses the state.
    pub fn skin_conductance_w_k(&self, skin_k: f64, room_k: f64) -> ApplianceResult<f64> {
        const UNSTABLE: [CorrelationId; 2] = [
            CorrelationId::HorizontalPlateUnstableLaminar,
            CorrelationId::HorizontalPlateUnstableTurbulent,
        ];
        const STABLE: [CorrelationId; 1] = [CorrelationId::HorizontalPlateStable];
        const VERTICAL: [CorrelationId; 1] = [CorrelationId::ChurchillChuVerticalPlate];
        let [w, d, h] = self.spec.box_at(self.spec.wall_m);
        let area = self.spec.area_at_m2(self.spec.wall_m);
        let eps = self.spec.skin_emissivity;
        let dt = skin_k - room_k;
        if dt.abs() < 1.0e-6 {
            return Ok(4.0 * eps * SIGMA_W_M2_K4 * room_k.powi(3) * area);
        }
        let mut q = grey_radiation_w(eps, area, skin_k, room_k);
        let air = air_film(skin_k, room_k, self.p_pa)?;
        let plan = w * d;
        let l_plan = plan / (2.0 * (w + d));
        let (top, under): (&[CorrelationId], &[CorrelationId]) = if dt > 0.0 {
            (&UNSTABLE, &STABLE)
        } else {
            (&STABLE, &UNSTABLE)
        };
        let faces: [(&[CorrelationId], f64, f64); 3] = [
            (&VERTICAL, h, 2.0 * (w + d) * h),
            (top, l_plan, plan),
            (under, l_plan, plan),
        ];
        for (cards, l, a) in faces {
            let ra = air.buoyancy * dt.abs() * l.powi(3);
            if let Some(hc) = natural_h(cards, ra, air.pr, air.k, l)? {
                q += hc * a * dt;
            }
        }
        Ok(q / dt)
    }

    /// Steady heat loss holding the inside at `inside_k` in a room at `room_k`, as (through the
    /// insulated walls, around the door edges) [W]. The skin temperature is iterated until
    /// conduction through the insulation and the skin's films agree.
    ///
    /// # Errors
    /// The films refuse a state, or the skin temperature does not settle.
    pub fn steady_loss_w(&self, inside_k: f64, room_k: f64) -> ApplianceResult<(f64, f64)> {
        let r_wall: f64 = self.g.iter().map(|g| 1.0 / g).sum();
        let edge = self.edge_w_k() * (inside_k - room_k);
        let mut skin = room_k;
        for _ in 0..500 {
            let g_out = self.skin_conductance_w_k(skin, room_k)?;
            let next = (inside_k / r_wall + g_out * room_k) / (1.0 / r_wall + g_out);
            if (next - skin).abs() < 1.0e-9 {
                return Ok(((inside_k - next) / r_wall, edge));
            }
            skin = next;
        }
        Err(format!(
            "the cabinet's skin temperature did not settle holding {inside_k} K in {room_k} K"
        ))
    }

    /// Advances `dt_s` with the thermostat holding `setpoint_k`, the room at `room`, a door open
    /// over `door_open` of the step (0 to 1), and the humidity pan holding `rh_set` while its
    /// water lasts (`None`: no humidity control). The open door's counterflow is Gosney-Olama
    /// (`fs-airflow`) at the step's start; dry air in equals dry air out, its sensible heat
    /// leaves through a conductance to the room, and the door and seal exchange relax the inside's
    /// humidity ratio toward the room's exactly over the step. The humidity element then boils
    /// off what brings the air back to `rh_set` at the step's starting temperature, at most its
    /// power's worth of latent heat over the step.
    ///
    /// # Errors
    /// A bad argument, or the air, door or film models refuse the state.
    pub fn step(
        &mut self,
        dt_s: f64,
        setpoint_k: f64,
        room: MoistAirState,
        door_open: f64,
        rh_set: Option<f64>,
    ) -> ApplianceResult<CabinetStep> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(format!("cabinet step {dt_s} s must be positive"));
        }
        if !(0.0..=1.0).contains(&door_open) {
            return Err(format!("door open fraction {door_open} outside [0, 1]"));
        }
        if let Some(rh) = rh_set
            && !(rh > 0.0 && rh < 1.0)
        {
            return Err(format!("humidity setting {rh} outside (0, 1)"));
        }
        let room_k = room.temperature_k;
        let inside0 = self.t[0];
        if inside0 >= setpoint_k {
            self.heating = false;
        } else if inside0 <= setpoint_k - self.spec.differential_k {
            self.heating = true;
        }
        let element_w = if self.heating {
            self.spec.element_w
        } else {
            0.0
        };
        let e0 = self.stored_energy_j();
        let room_omega = evaluate_moist_air("room", room, self.p_pa)
            .map_err(|e| format!("room air: {e}"))?
            .humidity_ratio_kg_kg_da;

        let door_kg_s = if door_open > 0.0 {
            let doorway = DoorwaySpec::gosney_olama(self.spec.door_m[0], self.spec.door_m[1])
                .with_open_fraction(door_open)
                .with_barometric_pressure_pa(self.p_pa);
            let inside = MoistAirState::new(inside0, self.rh()?.min(1.0));
            let s = solve_gosney_olama_infiltration(doorway, room, inside)
                .map_err(|e| format!("cabinet door: {e}"))?;
            s.mass_flow_in_kg_s / (1.0 + room_omega)
        } else {
            0.0
        };
        let exchange_kg_s = door_kg_s + self.spec.seal_air_kg_s;
        let relaxed =
            room_omega + (self.omega - room_omega) * (-exchange_kg_s / self.air_kg * dt_s).exp();
        // Vapour gained from the room over the step [kg] (negative: lost to it).
        let exchanged_kg = self.air_kg * (relaxed - self.omega);
        let door_share = if exchange_kg_s > 0.0 {
            door_kg_s / exchange_kg_s
        } else {
            0.0
        };
        let mut omega = relaxed;
        let mut evaporated_kg = 0.0;
        if let Some(rh) = rh_set
            && self.pan_kg > 0.0
        {
            let target = evaluate_moist_air("cabinet", MoistAirState::new(inside0, rh), self.p_pa)
                .map_err(|e| format!("cabinet air: {e}"))?
                .humidity_ratio_kg_kg_da;
            if target > omega {
                evaporated_kg = (self.air_kg * (target - omega))
                    .min(self.spec.humidity_w * dt_s / self.latent_j_kg)
                    .min(self.pan_kg);
                omega += evaporated_kg / self.air_kg;
                self.pan_kg -= evaporated_kg;
            }
        }
        let humidity_w = self.latent_j_kg * evaporated_kg / dt_s;

        let n = self.t.len();
        let g_skin = self.skin_conductance_w_k(self.t[n - 1], room_k)?;
        let g_edge = self.edge_w_k();
        let g_door = door_kg_s * CP_DRY_AIR_J_KG_K;
        let mut lower = vec![0.0; n];
        let mut diag = vec![0.0; n];
        let mut upper = vec![0.0; n];
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            diag[i] = self.c[i] / dt_s;
            rhs[i] = self.c[i] / dt_s * self.t[i];
            if i > 0 {
                lower[i] = -self.g[i - 1];
                diag[i] += self.g[i - 1];
            }
            if i + 1 < n {
                upper[i] = -self.g[i];
                diag[i] += self.g[i];
            }
        }
        diag[0] += g_edge + g_door;
        rhs[0] += (g_edge + g_door) * room_k + element_w;
        diag[n - 1] += g_skin;
        rhs[n - 1] += g_skin * room_k;
        let t1 = tridiagonal(&lower, &diag, &upper, &rhs);

        let envelope_w = g_edge * (t1[0] - room_k) + g_skin * (t1[n - 1] - room_k);
        let door_sensible_w = g_door * (t1[0] - room_k);
        let latent_in_j = self.latent_j_kg * exchanged_kg;
        self.t = t1;
        self.omega = omega;
        let e1 = self.stored_energy_j();
        let out_j = (envelope_w + door_sensible_w) * dt_s - latent_in_j;
        let in_j = (element_w + humidity_w) * dt_s;
        let port_j = in_j - out_j;
        let scale = in_j
            .max(out_j.abs())
            .max((e1 - e0).abs())
            .max(f64::MIN_POSITIVE);
        Ok(CabinetStep {
            element_w,
            humidity_w,
            inside_k: self.t[0],
            skin_k: self.t[n - 1],
            envelope_w,
            door_w: door_sensible_w - door_share * latent_in_j / dt_s,
            seal_latent_w: -(1.0 - door_share) * latent_in_j / dt_s,
            evaporated_kg,
            rh: self.rh()?,
            defect_rel: ((e1 - e0) - port_j).abs() / scale,
        })
    }
}

/// What a cabinet does over a run.
#[derive(Debug, Clone, PartialEq)]
pub struct CabinetDay {
    /// Room air.
    pub room: MoistAirState,
    /// Site pressure [Pa].
    pub p_pa: f64,
    /// Length of the run [s].
    pub horizon_s: f64,
    /// Step [s]; the last one is shortened to end on the horizon.
    pub step_s: f64,
    /// Thermostat setpoint [K].
    pub setpoint_k: f64,
    /// Door openings `(at_s, for_s)`, in order, inside the horizon and apart.
    pub openings: Vec<(f64, f64)>,
    /// Relative humidity the pan holds while its water lasts; `None` for a dry cabinet.
    pub rh_set: Option<f64>,
}

/// A door opening and what it cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CabinetRecovery {
    /// Door opened [s].
    pub opened_s: f64,
    /// Door closed [s].
    pub closed_s: f64,
    /// Lowest inside temperature from the opening until the recovery or the next opening [K].
    pub low_k: f64,
    /// Seconds from the door closing until the inside is back at the setpoint; `None` when the
    /// next opening or the end of the run came first.
    pub recovery_s: Option<f64>,
}

/// A cabinet driven through a [`CabinetDay`].
#[derive(Debug, Clone, PartialEq)]
pub struct CabinetRun {
    /// End of each step [s].
    pub t_s: Vec<f64>,
    /// Inside temperature at the end of each step [K].
    pub inside_k: Vec<f64>,
    /// Element input over each step [W].
    pub element_w: Vec<f64>,
    /// Inside relative humidity at the end of each step.
    pub rh: Vec<f64>,
    /// Seconds from switch-on until the inside first reached the setpoint.
    pub ready_s: Option<f64>,
    /// Each door opening, in order.
    pub recoveries: Vec<CabinetRecovery>,
    /// Electricity [kWh].
    pub electric_kwh: f64,
    /// Water the pan gave up [kg].
    pub evaporated_kg: f64,
    /// Largest step defect.
    pub max_step_defect_rel: f64,
    /// `|stored-energy change - port energy|` over the energy in, whole run.
    pub energy_residual_rel: f64,
}

/// Where a quantity going from `x0` at `t0` to `x1` at `t1` crosses `level` (linear).
fn crossing_s(t0: f64, t1: f64, x0: f64, x1: f64, level: f64) -> f64 {
    if x1 > x0 {
        t0 + (t1 - t0) * ((level - x0) / (x1 - x0)).clamp(0.0, 1.0)
    } else {
        t1
    }
}

/// Runs a cabinet from cold through `day`: the thermostat holds the setpoint, the door opens
/// over each opening (a step's open fraction is the share of it the door is open), and each
/// opening's low and recovery are logged.
///
/// # Errors
/// Bad run numbers, openings out of order or outside the horizon, or a model refusal.
pub fn run_cabinet(spec: &CabinetSpec, day: &CabinetDay) -> ApplianceResult<CabinetRun> {
    if !(day.horizon_s.is_finite() && day.horizon_s > 0.0) {
        return Err(format!(
            "cabinet horizon {} s must be positive",
            day.horizon_s
        ));
    }
    if !(day.step_s.is_finite() && day.step_s > 0.0) {
        return Err(format!("cabinet step {} s must be positive", day.step_s));
    }
    if !(day.setpoint_k > day.room.temperature_k && day.setpoint_k < 400.0) {
        return Err(format!(
            "cabinet setpoint {} K must lie above the room and below 400 K",
            day.setpoint_k
        ));
    }
    let mut last_end = 0.0;
    for &(at, open_for) in &day.openings {
        if !(at >= last_end && open_for > 0.0 && at + open_for <= day.horizon_s) {
            return Err(format!(
                "door opening at {at} s for {open_for} s must follow the last one and end inside \
                 the run"
            ));
        }
        last_end = at + open_for;
    }
    let mut cab = HoldingCabinet::new(spec, day.room, day.p_pa)?;
    let e_start = cab.stored_energy_j();
    let mut run = CabinetRun {
        t_s: Vec::new(),
        inside_k: Vec::new(),
        element_w: Vec::new(),
        rh: Vec::new(),
        ready_s: None,
        recoveries: day
            .openings
            .iter()
            .map(|&(at, open_for)| CabinetRecovery {
                opened_s: at,
                closed_s: at + open_for,
                low_k: f64::INFINITY,
                recovery_s: None,
            })
            .collect(),
        electric_kwh: 0.0,
        evaporated_kg: 0.0,
        max_step_defect_rel: 0.0,
        energy_residual_rel: 0.0,
    };
    let next_opening: Vec<f64> = day.openings.iter().skip(1).map(|&(at, _)| at).collect();
    let (mut t, mut in_j, mut port_j) = (0.0_f64, 0.0_f64, 0.0_f64);
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let t1 = t + dt;
        let open: f64 = day
            .openings
            .iter()
            .map(|&(at, open_for)| (t1.min(at + open_for) - t.max(at)).max(0.0))
            .sum();
        let before = cab.inside_k();
        let st = cab.step(
            dt,
            day.setpoint_k,
            day.room,
            (open / dt).min(1.0),
            day.rh_set,
        )?;
        in_j += (st.element_w + st.humidity_w) * dt;
        port_j +=
            (st.element_w + st.humidity_w - st.envelope_w - st.door_w - st.seal_latent_w) * dt;
        run.max_step_defect_rel = run.max_step_defect_rel.max(st.defect_rel);
        run.evaporated_kg += st.evaporated_kg;
        if run.ready_s.is_none() && st.inside_k >= day.setpoint_k {
            run.ready_s = Some(crossing_s(t, t1, before, st.inside_k, day.setpoint_k));
        }
        for (k, r) in run.recoveries.iter_mut().enumerate() {
            let until = next_opening.get(k).copied().unwrap_or(f64::INFINITY);
            if r.recovery_s.is_some() || t1 <= r.opened_s || t >= until {
                continue;
            }
            r.low_k = r.low_k.min(st.inside_k);
            if t1 > r.closed_s && st.inside_k >= day.setpoint_k {
                let at = crossing_s(t, t1, before, st.inside_k, day.setpoint_k);
                r.recovery_s = Some((at - r.closed_s).max(0.0));
            }
        }
        run.t_s.push(t1);
        run.inside_k.push(st.inside_k);
        run.element_w.push(st.element_w);
        run.rh.push(st.rh);
        t = t1;
    }
    run.electric_kwh = in_j / 3.6e6;
    run.energy_residual_rel =
        ((cab.stored_energy_j() - e_start) - port_j).abs() / in_j.max(f64::MIN_POSITIVE);
    Ok(run)
}

/// A published dry idle and preheat of a holding cabinet, as an ASTM F2140 report gives them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CabinetCalibration {
    /// Room temperature during the idle test [K].
    pub idle_room_k: f64,
    /// Inside temperature the idle test held [K].
    pub idle_k: f64,
    /// Dry idle energy rate [W].
    pub idle_w: f64,
    /// Room temperature during the preheat [K].
    pub preheat_room_k: f64,
    /// Inside temperature at which the preheat ended [K].
    pub final_k: f64,
    /// Preheat duration [s].
    pub preheat_s: f64,
    /// Preheat energy [J].
    pub preheat_j: f64,
}

/// The two numbers of `spec` that no sheet gives, from a published dry idle and preheat at site
/// pressure `p_pa`, the room air at relative humidity `room_rh`: `(door_edge_w_m_k,
/// fittings_j_k_m3)`. Its own values of the two are ignored.
///
/// - The door-edge conductance per metre of door perimeter is what the idle rate leaves after
///   steady conduction through the walls at the idle's inside temperature.
/// - The fittings' heat capacity per unit interior volume is what makes the model's preheat, the
///   element driven at the preheat's mean power, reach the final temperature at the measured time
///   (fifty bisections over [0, 2e5] J/(K m^3), preheats stepped at `step_s`).
///
/// # Errors
/// The walls alone lose more than the idle rate, the cabinet with no fittings already preheats
/// slower than measured, the bracket does not hold the measured time, or a model refusal.
pub fn calibrate_cabinet(
    spec: &CabinetSpec,
    p_pa: f64,
    room_rh: f64,
    c: &CabinetCalibration,
    step_s: f64,
) -> ApplianceResult<(f64, f64)> {
    let bare = CabinetSpec {
        door_edge_w_m_k: 0.0,
        fittings_j_k_m3: 0.0,
        ..spec.clone()
    };
    let probe = HoldingCabinet::new(&bare, MoistAirState::new(c.idle_room_k, room_rh), p_pa)?;
    let (wall_w, _) = probe.steady_loss_w(c.idle_k, c.idle_room_k)?;
    let perimeter = probe.spec().door_perimeter_m();
    let door_edge_w_m_k = (c.idle_w - wall_w) / ((c.idle_k - c.idle_room_k) * perimeter);
    if !(door_edge_w_m_k > 0.0) {
        return Err(format!(
            "the walls alone lose {wall_w:.1} W at idle, more than the measured {} W",
            c.idle_w
        ));
    }
    let time = |fittings_j_k_m3: f64, horizon_s: f64| -> ApplianceResult<f64> {
        let heated = CabinetSpec {
            element_w: c.preheat_j / c.preheat_s,
            door_edge_w_m_k,
            fittings_j_k_m3,
            ..spec.clone()
        };
        let day = CabinetDay {
            room: MoistAirState::new(c.preheat_room_k, room_rh),
            p_pa,
            horizon_s,
            step_s,
            setpoint_k: c.final_k,
            openings: Vec::new(),
            rh_set: None,
        };
        Ok(run_cabinet(&heated, &day)?.ready_s.unwrap_or(f64::INFINITY))
    };
    // Whether a preheat beats the measured time is settled one step past that time.
    let settled_s = (c.preheat_s + step_s).min(4.0 * c.preheat_s);
    let (mut lo, mut hi) = (0.0_f64, 2.0e5_f64);
    let bare_s = time(lo, 4.0 * c.preheat_s)?;
    if !(bare_s < c.preheat_s) {
        return Err(format!(
            "with no fittings the cabinet already takes {bare_s:.1} s to preheat, past the \
             measured {} s",
            c.preheat_s
        ));
    }
    if !(time(hi, settled_s)? > c.preheat_s) {
        return Err(
            "no fittings' heat capacity up to 2e5 J/(K m^3) slows the preheat to the measured time"
                .to_owned(),
        );
    }
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if time(mid, settled_s)? < c.preheat_s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok((door_edge_w_m_k, 0.5 * (lo + hi)))
}

// ---------------------------------------------------------------------------------------------
// Griddle (F0.5, ASTM F1275)
// ---------------------------------------------------------------------------------------------

/// Plate cells across one heating zone's width.
pub const GRIDDLE_CELLS_PER_ZONE: usize = 4;
/// Plate cells across the depth.
pub const GRIDDLE_CELLS_DEEP: usize = 8;

/// A thermostatic electric griddle (ASTM F1275): a steel plate heated from beneath by one
/// element and one thermostat per zone across its width.
#[derive(Debug, Clone, PartialEq)]
pub struct GriddleSpec {
    /// Cooking-surface width (across the zones) and depth [m].
    pub plate_m: [f64; 2],
    /// Plate thickness [m].
    pub thickness_m: f64,
    /// Plate thermal conductivity [W/(m K)].
    pub plate_k_w_m_k: f64,
    /// Plate density [kg/m^3].
    pub plate_rho_kg_m3: f64,
    /// Plate specific heat [J/(kg K)].
    pub plate_cp_j_kg_k: f64,
    /// Cooking-surface emissivity.
    pub emissivity: f64,
    /// Heating zones across the width: each an element under its share of the plate and a
    /// thermostat whose bulb sits under the zone's centre.
    pub zones: usize,
    /// Each zone's element input while its thermostat calls for heat [W].
    pub zone_w: f64,
    /// Thermostat switching differential [K]: off at the setpoint, on again this far below it.
    pub differential_k: f64,
    /// Heat capacity heated with the plate besides the plate itself (the elements, their covers
    /// and clamps), per unit cooking-surface area [J/(K m^2)]; it sits in the plate's lower layer.
    pub attached_j_k_m2: f64,
    /// Conductance from the plate to the room other than through its cooking surface (the
    /// elements' insulation and the chassis below, the splash guards, the grease trough), per
    /// unit cooking-surface area [W/(K m^2)]; it draws on the plate's lower layer.
    pub chassis_w_m2_k: f64,
}

impl GriddleSpec {
    /// Cooking-surface area [m^2].
    #[must_use]
    pub fn area_m2(&self) -> f64 {
        self.plate_m[0] * self.plate_m[1]
    }

    /// Area of one zone's share of the cooking surface [m^2].
    #[must_use]
    pub fn zone_area_m2(&self) -> f64 {
        self.area_m2() / self.zones as f64
    }

    /// Plate [kg].
    #[must_use]
    pub fn plate_kg(&self) -> f64 {
        self.plate_rho_kg_m3 * self.area_m2() * self.thickness_m
    }

    /// Heat capacity of the plate and what is attached to it [J/K].
    #[must_use]
    pub fn heat_capacity_j_k(&self) -> f64 {
        self.plate_kg() * self.plate_cp_j_kg_k + self.attached_j_k_m2 * self.area_m2()
    }

    /// Checks every number against its physical range.
    ///
    /// # Errors
    /// The first number outside its range, by name.
    pub fn validate(&self) -> ApplianceResult<()> {
        let checks = [
            ("plate width", self.plate_m[0], 0.1, 5.0),
            ("plate depth", self.plate_m[1], 0.1, 5.0),
            ("thickness_m", self.thickness_m, 1.0e-3, 0.1),
            ("plate_k_w_m_k", self.plate_k_w_m_k, 1.0, 500.0),
            ("plate_rho_kg_m3", self.plate_rho_kg_m3, 1_000.0, 20_000.0),
            ("plate_cp_j_kg_k", self.plate_cp_j_kg_k, 100.0, 2_000.0),
            ("emissivity", self.emissivity, 1.0e-3, 1.0),
            ("zone_w", self.zone_w, 0.0, 1.0e5),
            ("differential_k", self.differential_k, 1.0e-3, 50.0),
            ("attached_j_k_m2", self.attached_j_k_m2, 0.0, 1.0e7),
            ("chassis_w_m2_k", self.chassis_w_m2_k, 0.0, 1.0e3),
        ];
        for (name, v, lo, hi) in checks {
            if !v.is_finite() || v < lo || v > hi {
                return Err(format!("griddle {name} = {v} outside [{lo}, {hi}]"));
            }
        }
        if !(1..=12).contains(&self.zones) {
            return Err(format!("a griddle has 1 to 12 zones, got {}", self.zones));
        }
        Ok(())
    }
}

/// What one griddle step did: energies over the step [J].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GriddleStep {
    /// Element input.
    pub element_j: f64,
    /// Heat to the room from the uncovered cooking surface (convection and radiation).
    pub surface_j: f64,
    /// The part of [`surface_j`](Self::surface_j) the uncovered surface radiated.
    pub radiant_j: f64,
    /// Heat to the room through the chassis.
    pub chassis_j: f64,
    /// Heat into the food on the plate.
    pub food_j: f64,
    /// `|stored-energy change - port energy|` over the largest of the energy in, the energy out
    /// and the stored change.
    pub defect_rel: f64,
}

/// An electric griddle in a room.
///
/// The plate is `zones x GRIDDLE_CELLS_PER_ZONE` cells across its width, [`GRIDDLE_CELLS_DEEP`]
/// deep and two layers thick. A zone's element heats the lower layer under the zone evenly and
/// the attached capacity sits there; the cooking surface and the food take from the upper
/// layer. The cooking surface loses heat by natural convection (the horizontal-plate cards over
/// `L = A/P`, from the mean surface temperature) and grey radiation, both from the part no food
/// covers; the chassis conductance draws on the lower layer. Each step is explicit in sub-steps
/// short enough to be stable, with every flux taken at the sub-step's start, so the first-law
/// books close to rounding. Food heat is imposed per zone over the step, spread evenly across
/// the zone's upper cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Griddle {
    spec: GriddleSpec,
    p_pa: f64,
    nx: usize,
    ny: usize,
    /// Cell temperatures [K]: the lower layer row by row (x fastest), then the upper.
    t: Vec<f64>,
    c_lower: f64,
    c_upper: f64,
    g_x: f64,
    g_y: f64,
    g_z: f64,
    cell_m2: f64,
    heating: Vec<bool>,
}

impl Griddle {
    /// The griddle cold: every cell at `room_k`.
    ///
    /// # Errors
    /// The spec fails [`GriddleSpec::validate`], or the room or pressure is not physical.
    pub fn new(spec: &GriddleSpec, room_k: f64, p_pa: f64) -> ApplianceResult<Self> {
        spec.validate()?;
        if !(room_k > 250.0 && room_k < 330.0 && p_pa > 5.0e4 && p_pa < 1.2e5) {
            return Err(format!(
                "griddle room {room_k} K at {p_pa} Pa is not a kitchen"
            ));
        }
        let nx = spec.zones * GRIDDLE_CELLS_PER_ZONE;
        let ny = GRIDDLE_CELLS_DEEP;
        let dx = spec.plate_m[0] / nx as f64;
        let dy = spec.plate_m[1] / ny as f64;
        let half = 0.5 * spec.thickness_m;
        let cell_m2 = dx * dy;
        let rho_cp = spec.plate_rho_kg_m3 * spec.plate_cp_j_kg_k;
        let k = spec.plate_k_w_m_k;
        Ok(Self {
            spec: spec.clone(),
            p_pa,
            nx,
            ny,
            t: vec![room_k; 2 * nx * ny],
            c_lower: rho_cp * cell_m2 * half + spec.attached_j_k_m2 * cell_m2,
            c_upper: rho_cp * cell_m2 * half,
            g_x: k * dy * half / dx,
            g_y: k * dx * half / dy,
            g_z: k * cell_m2 / half,
            cell_m2,
            heating: vec![false; spec.zones],
        })
    }

    /// The griddle's spec.
    #[must_use]
    pub fn spec(&self) -> &GriddleSpec {
        &self.spec
    }

    fn layer(&self, upper: bool) -> &[f64] {
        let n = self.nx * self.ny;
        if upper { &self.t[n..] } else { &self.t[..n] }
    }

    /// Mean of the four cells at the centre of zone `z`'s share of a layer [K]: where its
    /// thermostat bulb sits (lower) or a surface thermocouple at the centre of its linear foot
    /// (upper).
    #[must_use]
    pub fn zone_centre_k(&self, z: usize, upper: bool) -> f64 {
        let l = self.layer(upper);
        let x0 = z * GRIDDLE_CELLS_PER_ZONE + GRIDDLE_CELLS_PER_ZONE / 2 - 1;
        let y0 = self.ny / 2 - 1;
        let mut sum = 0.0;
        for y in y0..y0 + 2 {
            for x in x0..x0 + 2 {
                sum += l[y * self.nx + x];
            }
        }
        0.25 * sum
    }

    /// Mean temperature of zone `z`'s share of the cooking surface [K].
    #[must_use]
    pub fn zone_surface_k(&self, z: usize) -> f64 {
        let l = self.layer(true);
        let x0 = z * GRIDDLE_CELLS_PER_ZONE;
        let mut sum = 0.0;
        for y in 0..self.ny {
            for x in x0..x0 + GRIDDLE_CELLS_PER_ZONE {
                sum += l[y * self.nx + x];
            }
        }
        sum / (self.ny * GRIDDLE_CELLS_PER_ZONE) as f64
    }

    /// The coolest zone-centre surface temperature [K]: what F1275's recovery waits on.
    #[must_use]
    pub fn coolest_centre_k(&self) -> f64 {
        (0..self.spec.zones)
            .map(|z| self.zone_centre_k(z, true))
            .fold(f64::INFINITY, f64::min)
    }

    /// Whether zone `z`'s element ran over the last step (its thermostat's call at the step's
    /// start holds for the whole step).
    #[must_use]
    pub fn zone_heating(&self, z: usize) -> bool {
        self.heating[z]
    }

    /// Energy stored [J]: each cell's heat capacity times its temperature.
    #[must_use]
    pub fn stored_energy_j(&self) -> f64 {
        let n = self.nx * self.ny;
        self.t[..n].iter().sum::<f64>() * self.c_lower
            + self.t[n..].iter().sum::<f64>() * self.c_upper
    }

    /// Natural-convection coefficient of the cooking surface with its mean at `surface_k` in a
    /// room at `room_k` [W/(m^2 K)]: hot face up is the unstable horizontal plate, cold face up
    /// the stable one, over `L = A/P`. Below the cards' Rayleigh range (within a few kelvin of the
    /// room) it is zero.
    ///
    /// # Errors
    /// A correlation or the air model refuses the state.
    pub fn surface_h_w_m2_k(&self, surface_k: f64, room_k: f64) -> ApplianceResult<f64> {
        const UNSTABLE: [CorrelationId; 2] = [
            CorrelationId::HorizontalPlateUnstableLaminar,
            CorrelationId::HorizontalPlateUnstableTurbulent,
        ];
        const STABLE: [CorrelationId; 1] = [CorrelationId::HorizontalPlateStable];
        let dt = surface_k - room_k;
        if dt.abs() < 1.0e-6 {
            return Ok(0.0);
        }
        let [w, d] = self.spec.plate_m;
        let l = w * d / (2.0 * (w + d));
        let air = air_film(surface_k, room_k, self.p_pa)?;
        let cards: &[CorrelationId] = if dt > 0.0 { &UNSTABLE } else { &STABLE };
        let ra = air.buoyancy * dt.abs() * l.powi(3);
        Ok(natural_h(cards, ra, air.pr, air.k, l)?.unwrap_or(0.0))
    }

    /// Steady heat loss with the whole plate at `plate_k` in a room at `room_k`, as (from the
    /// cooking surface, through the chassis) [W].
    ///
    /// # Errors
    /// The surface film refuses the state.
    pub fn steady_loss_w(&self, plate_k: f64, room_k: f64) -> ApplianceResult<(f64, f64)> {
        let a = self.spec.area_m2();
        let h = self.surface_h_w_m2_k(plate_k, room_k)?;
        let surface =
            h * a * (plate_k - room_k) + grey_radiation_w(self.spec.emissivity, a, plate_k, room_k);
        Ok((surface, self.spec.chassis_w_m2_k * a * (plate_k - room_k)))
    }

    /// Advances `dt_s` with every thermostat holding `setpoint_k` in a room at `room_k`.
    /// `food_w[z]` is the heat the food on zone `z` takes over the step [W] and `covered[z]` the
    /// share of the zone's cooking surface it covers. With `forced_on` every element runs
    /// regardless of its thermostat (a preheat driven at a fixed input).
    ///
    /// # Errors
    /// A bad argument, or the surface film refuses the state.
    pub fn step(
        &mut self,
        dt_s: f64,
        setpoint_k: f64,
        room_k: f64,
        food_w: &[f64],
        covered: &[f64],
        forced_on: bool,
    ) -> ApplianceResult<GriddleStep> {
        let zones = self.spec.zones;
        if !(dt_s.is_finite() && dt_s > 0.0 && dt_s <= 60.0) {
            return Err(format!("griddle step must lie in (0, 60] s, got {dt_s} s"));
        }
        if food_w.len() != zones || covered.len() != zones {
            return Err(format!(
                "griddle step needs food and cover for each of {zones} zones"
            ));
        }
        if covered.iter().any(|c| !(0.0..1.0).contains(c)) || food_w.iter().any(|w| !w.is_finite())
        {
            return Err("griddle food cover must lie in [0, 1) and food heat be finite".to_owned());
        }
        for z in 0..zones {
            let bulb = self.zone_centre_k(z, false);
            if forced_on || bulb <= setpoint_k - self.spec.differential_k {
                self.heating[z] = true;
            } else if bulb >= setpoint_k {
                self.heating[z] = false;
            }
        }
        let (nx, ny) = (self.nx, self.ny);
        let n = nx * ny;
        let mean_surface = self.t[n..].iter().sum::<f64>() / n as f64;
        let h = self.surface_h_w_m2_k(mean_surface, room_k)?;
        let cpz = GRIDDLE_CELLS_PER_ZONE;
        let cells_per_zone = (cpz * ny) as f64;
        let element_cell_w: Vec<f64> = (0..zones)
            .map(|z| {
                if self.heating[z] {
                    self.spec.zone_w / cells_per_zone
                } else {
                    0.0
                }
            })
            .collect();
        let food_cell_w: Vec<f64> = food_w.iter().map(|w| w / cells_per_zone).collect();
        let g_chassis = self.spec.chassis_w_m2_k * self.cell_m2;
        // Stable explicit step: the stiffest cell's capacity over its conductances, halved.
        let g_lat = 2.0 * (self.g_x + self.g_y);
        let g_film = h * self.cell_m2
            + 4.0
                * self.spec.emissivity
                * SIGMA_W_M2_K4
                * self.t.iter().fold(0.0_f64, |m, &t| m.max(t)).powi(3)
                * self.cell_m2;
        let stable = 0.5
            * (self.c_upper / (g_lat + self.g_z + g_film))
                .min(self.c_lower / (g_lat + self.g_z + g_chassis));
        let subs = (dt_s / stable).ceil().max(1.0) as usize;
        let dt = dt_s / subs as f64;
        let e0 = self.stored_energy_j();
        let mut out = GriddleStep {
            element_j: 0.0,
            surface_j: 0.0,
            radiant_j: 0.0,
            chassis_j: 0.0,
            food_j: 0.0,
            defect_rel: 0.0,
        };
        let mut q = vec![0.0; 2 * n];
        for _ in 0..subs {
            q.iter_mut().for_each(|v| *v = 0.0);
            for layer in 0..2 {
                let base = layer * n;
                for y in 0..ny {
                    for x in 0..nx {
                        let i = base + y * nx + x;
                        let ti = self.t[i];
                        if x + 1 < nx {
                            let f = self.g_x * (self.t[i + 1] - ti);
                            q[i] += f;
                            q[i + 1] -= f;
                        }
                        if y + 1 < ny {
                            let f = self.g_y * (self.t[i + nx] - ti);
                            q[i] += f;
                            q[i + nx] -= f;
                        }
                    }
                }
            }
            for i in 0..n {
                let f = self.g_z * (self.t[n + i] - self.t[i]);
                q[i] += f;
                q[n + i] -= f;
                let z = (i % nx) / cpz;
                let chassis = g_chassis * (self.t[i] - room_k);
                q[i] += element_cell_w[z] - chassis;
                let tu = self.t[n + i];
                let open = (1.0 - covered[z]) * self.cell_m2;
                let radiant = grey_radiation_w(self.spec.emissivity, open, tu, room_k);
                let surface = h * open * (tu - room_k) + radiant;
                q[n + i] -= surface + food_cell_w[z];
                out.element_j += element_cell_w[z] * dt;
                out.chassis_j += chassis * dt;
                out.surface_j += surface * dt;
                out.radiant_j += radiant * dt;
                out.food_j += food_cell_w[z] * dt;
            }
            for i in 0..n {
                self.t[i] += dt * q[i] / self.c_lower;
                self.t[n + i] += dt * q[n + i] / self.c_upper;
            }
        }
        let e1 = self.stored_energy_j();
        let port = out.element_j - out.surface_j - out.chassis_j - out.food_j;
        let scale = out
            .element_j
            .max((out.surface_j + out.chassis_j + out.food_j).abs())
            .max((e1 - e0).abs())
            .max(f64::MIN_POSITIVE);
        out.defect_rel = ((e1 - e0) - port).abs() / scale;
        Ok(out)
    }
}

/// A griddle cooking test in the manner of ASTM F1275's heavy load: preheat from cold, idle,
/// then back-to-back loads of frozen patties ("barreling"). A load goes on once the previous one
/// has been off for the turnaround and every zone's surface centre is back at the ready
/// temperature; it is turned once and comes off when it has lost the given share of its water.
#[derive(Debug, Clone, PartialEq)]
pub struct GriddleCookTest {
    /// Room air temperature [K].
    pub room_k: f64,
    /// Room relative humidity.
    pub room_rh: f64,
    /// Site pressure [Pa].
    pub p_pa: f64,
    /// Thermostat setpoint [K].
    pub setpoint_k: f64,
    /// Every zone's surface centre at or above this before a load goes on [K].
    pub ready_k: f64,
    /// Idle after the preheat before the first load [s].
    pub settle_s: f64,
    /// One piece of food: a one-sided slab whose inner face goes onto the plate first.
    pub food: FoodSpec,
    /// One piece [kg].
    pub piece_kg: f64,
    /// Pieces per load, spread evenly over the zones.
    pub pieces: usize,
    /// Food temperature when it goes on [K].
    pub food_t0_k: f64,
    /// Contact conductance between the plate and the food [W/(m^2 K)].
    pub contact_w_m2_k: f64,
    /// Water lost over the water a load started with at which it comes off.
    pub water_loss_end: f64,
    /// Least time from one load coming off to the next going on [s].
    pub turnaround_s: f64,
    /// Loads cooked to settle the griddle before the measured ones.
    pub warmup_loads: usize,
    /// Measured loads.
    pub loads: usize,
    /// Step [s].
    pub step_s: f64,
    /// Longest a load may cook before the test is refused [s].
    pub max_cook_s: f64,
}

/// One load of a griddle cooking test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GriddleLoad {
    /// Load went on [s].
    pub placed_s: f64,
    /// Load turned [s].
    pub turned_s: f64,
    /// Load came off [s].
    pub removed_s: f64,
    /// Seconds from the load coming off until every zone's surface centre was back at the ready
    /// temperature.
    pub recovery_s: f64,
    /// Coolest zone-centre surface temperature while the load cooked [K].
    pub low_k: f64,
    /// Water the load lost over the water it started with.
    pub water_loss: f64,
    /// Heat the plate gave the load [J].
    pub food_j: f64,
    /// At removal, the mid-depth temperature of the coolest and the warmest zone's patty [K]
    /// (frankensim-jm0o9.1.12.3).
    pub removal_mid_k: [f64; 2],
    /// At removal, the volume-mean temperature of the coolest and the warmest zone's patty [K].
    pub removal_mean_k: [f64; 2],
    /// At removal, the first cell (`core_k`) of the coolest and the warmest zone's patty [K]: on
    /// this one-sided slab it is the face that started on the plate and faces the air after
    /// the turn, not the centre.
    pub removal_first_cell_k: [f64; 2],
}

/// The lowest and highest of `f` over `bodies`.
fn body_span(bodies: &[FoodBody], f: impl Fn(&FoodBody) -> f64) -> [f64; 2] {
    bodies
        .iter()
        .map(f)
        .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], v| {
            [lo.min(v), hi.max(v)]
        })
}

/// A griddle driven through a [`GriddleCookTest`].
#[derive(Debug, Clone, PartialEq)]
pub struct GriddleCookRun {
    /// Seconds from switch-on until every zone's surface centre first reached the ready
    /// temperature.
    pub preheat_s: f64,
    /// Every load, the warm-up loads first.
    pub loads: Vec<GriddleLoad>,
    /// The measured period: from the first measured load going on until the griddle, after the
    /// last came off, could take another [s].
    pub test_s: [f64; 2],
    /// Electricity over the measured period [J].
    pub test_electric_j: f64,
    /// Food cooked in the measured period [kg].
    pub test_food_kg: f64,
    /// Heat the plate gave the measured loads [J].
    pub test_food_j: f64,
    /// Largest plate step defect.
    pub max_step_defect_rel: f64,
    /// `|stored-energy change - port energy|` over the energy in, whole run.
    pub energy_residual_rel: f64,
    /// Largest food-solver enthalpy defect of any step.
    pub max_food_enthalpy_defect: f64,
}

/// Natural convection plus linearized grey radiation from the top of a food piece of face area
/// `area_m2` at `top_k` in a room at `room_k` [W/(m^2 K)]: the horizontal-plate cards over
/// `L = A/P` of a disc (zero below the cards' Rayleigh range), radiation at a wet surface's
/// emissivity.
fn food_top_h_w_m2_k(area_m2: f64, top_k: f64, room_k: f64, p_pa: f64) -> ApplianceResult<f64> {
    let mean = 0.5 * (top_k + room_k);
    let radiative = 4.0 * EMISSIVITY_WATER * SIGMA_W_M2_K4 * mean.powi(3);
    let l = 0.5 * (area_m2 / PI).sqrt();
    Ok(plate_h_w_m2_k(l, true, top_k, room_k, p_pa)? + radiative)
}

/// The horizontal-plate natural-convection cards for a face the lighter fluid rises from
/// (`unstable`) or is held against.
pub(crate) const fn plate_cards(unstable: bool) -> &'static [CorrelationId] {
    if unstable {
        &[
            CorrelationId::HorizontalPlateUnstableLaminar,
            CorrelationId::HorizontalPlateUnstableTurbulent,
        ]
    } else {
        &[CorrelationId::HorizontalPlateStable]
    }
}

/// Natural-convection coefficient [W/(m^2 K)] between room air and a horizontal face at
/// `face_k` whose area over its perimeter is `l_m`, facing `up` or down: zero below every
/// card's range.
///
/// # Errors
/// A correlation or the air model refuses the state.
fn plate_h_w_m2_k(l_m: f64, up: bool, face_k: f64, room_k: f64, p_pa: f64) -> ApplianceResult<f64> {
    let dt = face_k - room_k;
    if dt.abs() < 1.0e-6 {
        return Ok(0.0);
    }
    let air = air_film(face_k, room_k, p_pa)?;
    let ra = air.buoyancy * dt.abs() * l_m.powi(3);
    Ok(natural_h(plate_cards((dt > 0.0) == up), ra, air.pr, air.k, l_m)?.unwrap_or(0.0))
}

/// Still water between a surface and the bulk: what its natural convection needs.
pub(crate) struct WaterFilm {
    /// Thermal conductivity [W/(m K)].
    pub k: f64,
    /// Kinematic viscosity [m^2/s].
    pub nu: f64,
    /// Thermal diffusivity [m^2/s].
    pub alpha: f64,
    /// Density at the film temperature [kg/m^3].
    pub rho: f64,
    /// Density of the bulk less that of the water at the surface [kg/m^3].
    pub drho: f64,
}

impl WaterFilm {
    /// Rayleigh number over the length `l_m`.
    pub fn rayleigh(&self, l_m: f64) -> f64 {
        G0_M_S2 * self.drho.abs() / self.rho * l_m.powi(3) / (self.nu * self.alpha)
    }
}

/// Liquid water between a surface at `surface_k` and a bulk at `bulk_k`, both liquid at `p_pa`:
/// IF97 densities, and the IAPWS industrial viscosity and conductivity at the mean temperature.
///
/// # Errors
/// IF97 or its transport properties refuse a temperature.
pub(crate) fn water_film(surface_k: f64, bulk_k: f64, p_pa: f64) -> ApplianceResult<WaterFilm> {
    let mean = 0.5 * (surface_k + bulk_k);
    let film = water_liquid(p_pa, mean)?;
    let tr = If97TransportState::from_state(If97FluidState::Gibbs(film))
        .map_err(|e| format!("IAPWS water transport at {mean} K: {e}"))?;
    let rho = film.density().value();
    let k = tr.thermal_conductivity().value();
    Ok(WaterFilm {
        k,
        nu: tr.dynamic_viscosity().value() / rho,
        alpha: k / (rho * film.cp().value()),
        rho,
        drho: water_liquid(p_pa, bulk_k)?.density().value()
            - water_liquid(p_pa, surface_k)?.density().value(),
    })
}

/// Preheats `spec` from cold with every element on at its input until every zone's surface
/// centre reaches `ready_k`, returning that time [s], or `None` within `horizon_s`, and the run's
/// energy residual.
///
/// # Errors
/// Bad run numbers, or a model refusal.
pub fn griddle_preheat_s(
    spec: &GriddleSpec,
    room_k: f64,
    p_pa: f64,
    ready_k: f64,
    horizon_s: f64,
    step_s: f64,
) -> ApplianceResult<(Option<f64>, f64)> {
    if !(ready_k > room_k && horizon_s > 0.0 && step_s > 0.0) {
        return Err(
            "griddle preheat needs a ready temperature above the room, a horizon and a step"
                .to_owned(),
        );
    }
    let mut g = Griddle::new(spec, room_k, p_pa)?;
    let none = vec![0.0; spec.zones];
    let e0 = g.stored_energy_j();
    let (mut t, mut port, mut input) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut ready = None;
    while t < horizon_s - 1.0e-9 {
        let dt = step_s.min(horizon_s - t);
        let before = g.coolest_centre_k();
        let st = g.step(dt, ready_k, room_k, &none, &none, true)?;
        input += st.element_j;
        port += st.element_j - st.surface_j - st.chassis_j;
        let after = g.coolest_centre_k();
        t += dt;
        if after >= ready_k {
            ready = Some(crossing_s(t - dt, t, before, after, ready_k));
            break;
        }
    }
    let residual = ((g.stored_energy_j() - e0) - port).abs() / input.max(f64::MIN_POSITIVE);
    Ok((ready, residual))
}

/// A published idle and preheat of an electric griddle, as an ASTM F1275 report gives them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GriddleCalibration {
    /// Room temperature during the idle test [K].
    pub idle_room_k: f64,
    /// Cooking-surface temperature the idle test held [K].
    pub idle_surface_k: f64,
    /// Idle energy rate [W].
    pub idle_w: f64,
    /// Room temperature during the preheat [K].
    pub preheat_room_k: f64,
    /// Surface temperature at which the preheat ended [K].
    pub ready_k: f64,
    /// Preheat duration [s].
    pub preheat_s: f64,
    /// Preheat energy [J].
    pub preheat_j: f64,
}

/// The two numbers of `spec` that no sheet gives, from a published idle and preheat at site
/// pressure `p_pa`: `(chassis_w_m2_k, attached_j_k_m2)`. Its own values of the two are ignored.
///
/// - The chassis conductance per unit plate area is what the idle rate leaves after the model's
///   cooking-surface loss (natural convection and radiation) at the idle surface temperature.
/// - The attached heat capacity per unit plate area is what makes the model's preheat, every
///   element driven at the preheat's mean power, reach the ready temperature at every zone's
///   surface centre at the measured time (fifty bisections over [0, 1e6] J/(K m^2), preheats
///   stepped at `step_s`).
///
/// # Errors
/// The cooking surface alone loses more than the idle rate, the bare plate already preheats
/// slower than measured, the bracket does not hold the measured time, or a model refusal.
pub fn calibrate_griddle(
    spec: &GriddleSpec,
    p_pa: f64,
    c: &GriddleCalibration,
    step_s: f64,
) -> ApplianceResult<(f64, f64)> {
    let bare = GriddleSpec {
        chassis_w_m2_k: 0.0,
        attached_j_k_m2: 0.0,
        ..spec.clone()
    };
    let probe = Griddle::new(&bare, c.idle_room_k, p_pa)?;
    let (surface_w, _) = probe.steady_loss_w(c.idle_surface_k, c.idle_room_k)?;
    let area = spec.plate_m[0] * spec.plate_m[1];
    let chassis_w_m2_k = (c.idle_w - surface_w) / (area * (c.idle_surface_k - c.idle_room_k));
    if !(chassis_w_m2_k > 0.0) {
        return Err(format!(
            "the cooking surface alone loses {surface_w:.1} W at idle, more than the measured {} W",
            c.idle_w
        ));
    }
    let time = |attached_j_k_m2: f64| -> ApplianceResult<f64> {
        let heated = GriddleSpec {
            zone_w: c.preheat_j / c.preheat_s / spec.zones as f64,
            chassis_w_m2_k,
            attached_j_k_m2,
            ..spec.clone()
        };
        let (time, _) = griddle_preheat_s(
            &heated,
            c.preheat_room_k,
            p_pa,
            c.ready_k,
            4.0 * c.preheat_s,
            step_s,
        )?;
        Ok(time.unwrap_or(f64::INFINITY))
    };
    let (mut lo, mut hi) = (0.0_f64, 1.0e6_f64);
    let bare_s = time(lo)?;
    if !(bare_s < c.preheat_s) {
        return Err(format!(
            "the bare plate already takes {bare_s:.1} s to preheat, past the measured {} s",
            c.preheat_s
        ));
    }
    if !(time(hi)? > c.preheat_s) {
        return Err(
            "no attached heat capacity up to 1e6 J/(K m^2) slows the preheat to the \
                    measured time"
                .to_owned(),
        );
    }
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if time(mid)? < c.preheat_s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok((chassis_w_m2_k, 0.5 * (lo + hi)))
}

/// Runs `spec` through `test`: switch-on from cold, the preheat, the settling idle, then the
/// warm-up and measured loads back to back. Each zone carries one F1 food body standing for its
/// share of a load's pieces, on the zone's mean surface temperature through the contact
/// conductance (a [`Surface::Griddle`] face: steam boiling there vents along the plate), its top
/// face to the room air. A load is turned when it has cooked half as long
/// as the load before it (the first, when it has lost half the water it will lose) and comes
/// off when the zones' mean water loss reaches the end point.
///
/// # Errors
/// Bad test numbers, a load that does not finish within `max_cook_s`, or a model refusal.
#[allow(clippy::too_many_lines)]
pub fn run_griddle_cook(
    spec: &GriddleSpec,
    test: &GriddleCookTest,
    cx: &Cx<'_>,
) -> ApplianceResult<GriddleCookRun> {
    let zones = spec.zones;
    let FoodGeometry::Slab {
        area_m2,
        both_faces: false,
        ..
    } = test.food.geometry
    else {
        return Err("griddle food must be a one-sided slab (its floor on the plate)".to_owned());
    };
    if test.pieces == 0 || test.pieces % zones != 0 {
        return Err(format!(
            "a load of {} pieces does not spread evenly over {zones} zones",
            test.pieces
        ));
    }
    let per_zone = test.pieces / zones;
    let covered = per_zone as f64 * area_m2 / spec.zone_area_m2();
    if !(covered > 0.0 && covered < 1.0) {
        return Err(format!(
            "{per_zone} pieces of {area_m2} m^2 cover {covered} of a zone's surface"
        ));
    }
    let checks = [
        (
            "setpoint",
            test.setpoint_k > test.ready_k && test.setpoint_k < 600.0,
        ),
        ("ready temperature", test.ready_k > test.room_k),
        ("room humidity", (0.0..=1.0).contains(&test.room_rh)),
        ("piece mass", test.piece_kg > 0.0),
        ("contact conductance", test.contact_w_m2_k > 0.0),
        (
            "water-loss end",
            test.water_loss_end > 0.0 && test.water_loss_end < 1.0,
        ),
        (
            "turnaround",
            test.turnaround_s >= 0.0 && test.settle_s >= 0.0,
        ),
        ("loads", test.loads > 0),
        ("step", test.step_s > 0.0 && test.step_s <= 10.0),
        ("cook limit", test.max_cook_s > 0.0),
    ];
    if let Some((name, _)) = checks.iter().find(|(_, ok)| !ok) {
        return Err(format!("griddle cook test: bad {name}"));
    }
    let (room_k, p_pa, dt) = (test.room_k, test.p_pa, test.step_s);
    let mut g = Griddle::new(spec, room_k, p_pa)?;
    let e_start = g.stored_energy_j();
    let mut run = GriddleCookRun {
        preheat_s: f64::NAN,
        loads: Vec::new(),
        test_s: [f64::NAN; 2],
        test_electric_j: 0.0,
        test_food_kg: 0.0,
        test_food_j: 0.0,
        max_step_defect_rel: 0.0,
        energy_residual_rel: 0.0,
        max_food_enthalpy_defect: 0.0,
    };
    let bare = vec![0.0; zones];
    let cover = vec![covered; zones];
    let (mut t, mut input, mut port) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut measuring = false;
    // Preheat: the thermostats run from switch-on.
    let limit = 4.0 * 3_600.0;
    while g.coolest_centre_k() < test.ready_k {
        if t > limit {
            return Err("the griddle did not preheat within four hours".to_owned());
        }
        let before = g.coolest_centre_k();
        let st = g.step(dt, test.setpoint_k, room_k, &bare, &bare, false)?;
        run.max_step_defect_rel = run.max_step_defect_rel.max(st.defect_rel);
        input += st.element_j;
        port += st.element_j - st.surface_j - st.chassis_j;
        t += dt;
        let after = g.coolest_centre_k();
        if after >= test.ready_k {
            run.preheat_s = crossing_s(t - dt, t, before, after, test.ready_k);
        }
    }
    let settle_end = t + test.settle_s;
    while t < settle_end - 1.0e-9 {
        let st = g.step(dt, test.setpoint_k, room_k, &bare, &bare, false)?;
        run.max_step_defect_rel = run.max_step_defect_rel.max(st.defect_rel);
        input += st.element_j;
        port += st.element_j - st.surface_j - st.chassis_j;
        t += dt;
    }
    let total = test.warmup_loads + test.loads;
    let mut last_cook_s: Option<f64> = None;
    let mut ready_at = t;
    for k in 0..total {
        // Wait for the turnaround and the recovery.
        while t < ready_at - 1.0e-9 || g.coolest_centre_k() < test.ready_k {
            let st = g.step(dt, test.setpoint_k, room_k, &bare, &bare, false)?;
            run.max_step_defect_rel = run.max_step_defect_rel.max(st.defect_rel);
            input += st.element_j;
            port += st.element_j - st.surface_j - st.chassis_j;
            if measuring {
                run.test_electric_j += st.element_j;
            }
            t += dt;
            if let Some(prev) = run.loads.last_mut()
                && prev.recovery_s.is_nan()
                && g.coolest_centre_k() >= test.ready_k
            {
                prev.recovery_s = t - prev.removed_s;
            }
        }
        if k == test.warmup_loads {
            measuring = true;
            run.test_s[0] = t;
        }
        let mut bodies = (0..zones)
            .map(|_| FoodBody::new(&test.food, test.food_t0_k, per_zone as f64 * test.piece_kg))
            .collect::<ApplianceResult<Vec<_>>>()?;
        let water0: f64 = bodies.iter().map(FoodBody::initial_water_kg).sum();
        let mut load = GriddleLoad {
            placed_s: t,
            turned_s: f64::NAN,
            removed_s: f64::NAN,
            recovery_s: f64::NAN,
            low_k: g.coolest_centre_k(),
            water_loss: 0.0,
            food_j: 0.0,
            removal_mid_k: [f64::NAN; 2],
            removal_mean_k: [f64::NAN; 2],
            removal_first_cell_k: [f64::NAN; 2],
        };
        let mut turned = false;
        loop {
            let cooked = t - load.placed_s;
            if cooked > test.max_cook_s {
                return Err(format!(
                    "load {k} lost {:.3} of its water in {cooked:.0} s, short of the {} end point",
                    load.water_loss, test.water_loss_end
                ));
            }
            let turn_due = match last_cook_s {
                Some(prev) => cooked >= 0.5 * prev,
                None => load.water_loss >= 0.5 * test.water_loss_end,
            };
            if !turned && turn_due {
                turned = true;
                load.turned_s = t;
            }
            let mut food_w = vec![0.0; zones];
            for (z, body) in bodies.iter_mut().enumerate() {
                let plate = Surface::Griddle {
                    t_k: g.zone_surface_k(z),
                    h_c_w_m2_k: test.contact_w_m2_k,
                };
                let top_k = if turned {
                    body.core_k()
                } else {
                    body.surface_k()
                };
                let air = Surface::Air {
                    t_k: room_k,
                    rh: test.room_rh,
                    h_w_m2_k: food_top_h_w_m2_k(area_m2, top_k, room_k, p_pa)?,
                };
                let boundary = if turned {
                    Boundary {
                        inner: air,
                        outer: plate,
                        p_pa,
                    }
                } else {
                    Boundary {
                        inner: plate,
                        outer: air,
                        p_pa,
                    }
                };
                let fs = body.step(dt, boundary, cx)?;
                run.max_food_enthalpy_defect = run.max_food_enthalpy_defect.max(fs.enthalpy_defect);
                let contact_j = if turned {
                    fs.outer_heat_in_j
                } else {
                    fs.inner_heat_in_j
                };
                food_w[z] = contact_j / dt;
            }
            let st = g.step(dt, test.setpoint_k, room_k, &food_w, &cover, false)?;
            run.max_step_defect_rel = run.max_step_defect_rel.max(st.defect_rel);
            input += st.element_j;
            port += st.element_j - st.surface_j - st.chassis_j - st.food_j;
            load.food_j += st.food_j;
            if measuring {
                run.test_electric_j += st.element_j;
            }
            t += dt;
            load.low_k = load.low_k.min(g.coolest_centre_k());
            load.water_loss = bodies.iter().map(FoodBody::water_out_kg).sum::<f64>() / water0;
            if load.water_loss >= test.water_loss_end {
                break;
            }
        }
        load.removed_s = t;
        load.removal_mid_k = body_span(&bodies, |b| b.slab_temperature_at_k(0.5));
        load.removal_mean_k = body_span(&bodies, FoodBody::volume_mean_k);
        load.removal_first_cell_k = body_span(&bodies, FoodBody::core_k);
        if g.coolest_centre_k() >= test.ready_k {
            load.recovery_s = 0.0;
        }
        last_cook_s = Some(t - load.placed_s);
        if measuring {
            run.test_food_kg += test.pieces as f64 * test.piece_kg;
            run.test_food_j += load.food_j;
        }
        ready_at = t + test.turnaround_s;
        run.loads.push(load);
    }
    // After the last load: until the griddle could take another.
    while t < ready_at - 1.0e-9 || g.coolest_centre_k() < test.ready_k {
        let st = g.step(dt, test.setpoint_k, room_k, &bare, &bare, false)?;
        run.max_step_defect_rel = run.max_step_defect_rel.max(st.defect_rel);
        input += st.element_j;
        port += st.element_j - st.surface_j - st.chassis_j;
        run.test_electric_j += st.element_j;
        t += dt;
        if let Some(prev) = run.loads.last_mut()
            && prev.recovery_s.is_nan()
            && g.coolest_centre_k() >= test.ready_k
        {
            prev.recovery_s = t - prev.removed_s;
        }
    }
    run.test_s[1] = t;
    run.energy_residual_rel =
        ((g.stored_energy_j() - e_start) - port).abs() / input.max(f64::MIN_POSITIVE);
    Ok(run)
}

// ---------------------------------------------------------------------------------------------
// Convection and combination ovens (F0.6, ASTM F1496 and F2861)
// ---------------------------------------------------------------------------------------------

/// Physical steam-generator, load-control, loading-door, and drain-quench losses
/// for a boiler-based combination oven in steam mode (`frankensim-jm0o9.3.2`).
///
/// Every parameter comes from standard commercial combi-oven engineering references
/// and plumbing codes (cited by journal/handbook and year only, never fitted to a
/// locked holdout):
/// - `generator_efficiency`: insulated electric steam-generator tank thermal efficiency
///   accounting for boiler jacket and blowdown losses (*ASHRAE Handbook — HVAC Systems
///   and Equipment*, 2020);
/// - `load_bypass_fraction`: fraction of generated steam swept uncondensed out the
///   open atmospheric condensate-box drain vent while the boiler fires under active
///   load to purge non-condensable air (*ASHRAE Transactions*, 2003; *Energy and
///   Buildings*, 2010);
/// - `load_door_open_s`: front door opening duration while loading pans into the
///   preheated cavity (boiler safety-interlocked off; buoyant exchange across
///   `cavity_m[0] x cavity_m[2]` via `fs_airflow::solve_gosney_olama_infiltration`);
/// - `non_negative_drain`: enforces physical non-negative condensate drainage
///   (`drained_kg >= 0`, preventing negative-drain steps when the boiler pauses under
///   active condensation demand);
/// - `drain_quench_target_k`: maximum drain discharge temperature (e.g. `333.15 K` /
///   `140 F` per IPC/UPC plumbing code) held by mixing cold quench water into the
///   drain box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteamLossModel {
    /// Steam-generator tank thermal efficiency in `(0.1, 1.0]`.
    pub generator_efficiency: f64,
    /// Atmospheric open-vent bypass fraction in `[0.0, 0.5)` during active load steps.
    pub load_bypass_fraction: f64,
    /// Door-open duration while loading pans into the preheated cavity [s].
    pub load_door_open_s: f64,
    /// Enforce non-negative condensate drainage (`drained_kg >= 0`) and load-following
    /// boiler switching while food is condensing.
    pub non_negative_drain: bool,
    /// Optional drain-quench discharge temperature limit [K] (`Some(333.15)` = 140 F).
    pub drain_quench_target_k: Option<f64>,
    /// Optional cold quench supply water temperature [K] (`None` uses generator `water_in_k`).
    pub quench_water_in_k: Option<f64>,
}

impl SteamLossModel {
    /// Pre-registered first-principles boiler-combi loss model (zero holdout tuning):
    /// `generator_efficiency = 0.92`, `load_bypass_fraction = 0.08`,
    /// `load_door_open_s = 25.0 s`, `non_negative_drain = true`,
    /// `drain_quench_target_k = Some(333.15 K)` (`140 F`).
    #[must_use]
    pub const fn commercial_boiler_default() -> Self {
        Self {
            generator_efficiency: 0.92,
            load_bypass_fraction: 0.08,
            load_door_open_s: 25.0,
            non_negative_drain: true,
            drain_quench_target_k: Some(333.15),
            quench_water_in_k: None,
        }
    }

    /// Validate all fields against physical domains.
    ///
    /// # Errors
    /// Returns the first out-of-range field by name.
    pub fn validate(&self, water_in_k: f64) -> ApplianceResult<()> {
        if !self.generator_efficiency.is_finite()
            || self.generator_efficiency <= 0.1
            || self.generator_efficiency > 1.0
        {
            return Err(format!(
                "steam generator_efficiency = {} outside (0.1, 1.0]",
                self.generator_efficiency
            ));
        }
        if !self.load_bypass_fraction.is_finite()
            || self.load_bypass_fraction < 0.0
            || self.load_bypass_fraction >= 0.5
        {
            return Err(format!(
                "steam load_bypass_fraction = {} outside [0.0, 0.5)",
                self.load_bypass_fraction
            ));
        }
        if !self.load_door_open_s.is_finite()
            || self.load_door_open_s < 0.0
            || self.load_door_open_s > 120.0
        {
            return Err(format!(
                "steam load_door_open_s = {} outside [0.0, 120.0] s",
                self.load_door_open_s
            ));
        }
        let q_in = self.quench_water_in_k.unwrap_or(water_in_k);
        if !q_in.is_finite() || q_in < 274.0 || q_in > 330.0 {
            return Err(format!(
                "steam quench_water_in_k = {q_in} outside [274.0, 330.0] K"
            ));
        }
        if let Some(t_q) = self.drain_quench_target_k {
            if !t_q.is_finite() || t_q <= q_in || t_q >= 370.0 {
                return Err(format!(
                    "steam drain_quench_target_k = {t_q} outside ({q_in}, 370.0) K"
                ));
            }
        }
        Ok(())
    }
}

/// A combination oven's steam generator: a boiler that turns supply water into saturated steam
/// at the site pressure and blows it into the cavity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteamGenerator {
    /// Generator element input while it runs [W].
    pub element_w: f64,
    /// Supply water temperature [K].
    pub water_in_k: f64,
    /// Steam the saturated cavity loses through its drain and door seal with no food in it
    /// [kg/s]; it scales with the steam's share of the cavity gas.
    pub leak_kg_s: f64,
    /// Optional boiler efficiency, atmospheric load bypass, loading-door opening, non-negative
    /// drain, and drain-quench water model (`frankensim-jm0o9.3.2`). `None` retains the
    /// legacy lossless generator equations bit-for-bit.
    pub losses: Option<SteamLossModel>,
}

/// Separated forced-convection (`fs-convection` `WidePrandtlSphere`) plus two-surface
/// finite-area diffuse gray radiative transfer at an oven food face (`frankensim-jm0o9.2.6`).
///
/// Per `frankensim-jm0o9.1.5` (`crates/fs-convection/CONTRACT.md`), `WidePrandtlSphere` is
/// declared OUT OF DOMAIN for packed, nonspherical, evaporating oven loads; this split is an
/// ungraded operator sensitivity capability (fan speed and liner emissivity what-ifs) and never
/// claims an oven-grade improvement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OvenFoodFaceSplit {
    /// Near-food cavity air speed [m/s] (e.g. 1.0–1.5 m/s screening proxy from jm0o9.1.5).
    pub air_speed_m_s: f64,
    /// Food surface hemispherical emissivity in `(0, 1]` (default [`EMISSIVITY_WATER`] = 0.96).
    pub food_emissivity: f64,
    /// Cavity liner hemispherical emissivity in `(0, 1]` (e.g. `cookware-ss304` clean 0.20 or
    /// oxidized 0.58; clean 304 screening range 0.12–0.17).
    pub liner_emissivity: f64,
    /// Unshaded view-factor fraction in `(0, 1]` scaling the maximum geometrically admissible
    /// two-surface food-to-liner view factor `min(1, A_liner / A_food)` (`1.0` = unshaded).
    pub view_factor_scale: f64,
    /// Highest temperature the liner is safe at [K]: its card's, or infinity for a liner given
    /// by its emissivity alone.
    pub liner_max_k: f64,
}

impl OvenFoodFaceSplit {
    /// Construct a validated [`OvenFoodFaceSplit`] reading `liner_emissivity` from an embedded
    /// `kitchen-cookware-surface-v1` card (`cookware-ss304`, etc.).
    ///
    /// # Errors
    /// The surface card is unknown or any parameter lies outside its valid physical domain.
    pub fn from_liner_card(
        air_speed_m_s: f64,
        food_emissivity: f64,
        liner_card_id: &str,
        seasoned: bool,
        view_factor_scale: f64,
    ) -> ApplianceResult<Self> {
        let liner_emissivity = cookware_surface_emissivity(liner_card_id, seasoned)?;
        let split = Self {
            air_speed_m_s,
            food_emissivity,
            liner_emissivity,
            view_factor_scale,
            liner_max_k: cookware_max_safe_k(liner_card_id)?,
        };
        split.validate()?;
        Ok(split)
    }

    /// Validate all split parameters against their physical bounds (refusing zero emissivity).
    ///
    /// # Errors
    /// Names the first parameter outside its physical domain.
    pub fn validate(&self) -> ApplianceResult<()> {
        if !(self.air_speed_m_s.is_finite()
            && self.air_speed_m_s >= 0.05
            && self.air_speed_m_s <= 30.0)
        {
            return Err(format!(
                "oven food_face_split air_speed_m_s = {} outside [0.05, 30.0]",
                self.air_speed_m_s
            ));
        }
        if !(self.food_emissivity.is_finite()
            && self.food_emissivity > 0.0
            && self.food_emissivity <= 1.0)
        {
            return Err(format!(
                "oven food_face_split food_emissivity = {} outside (0, 1]",
                self.food_emissivity
            ));
        }
        if !(self.liner_emissivity.is_finite()
            && self.liner_emissivity > 0.0
            && self.liner_emissivity <= 1.0)
        {
            return Err(format!(
                "oven food_face_split liner_emissivity = {} outside (0, 1]",
                self.liner_emissivity
            ));
        }
        if !(self.view_factor_scale.is_finite()
            && self.view_factor_scale > 0.0
            && self.view_factor_scale <= 1.0)
        {
            return Err(format!(
                "oven food_face_split view_factor_scale = {} outside (0, 1]",
                self.view_factor_scale
            ));
        }
        Ok(())
    }
}

/// Instantaneous separated convective and radiative coefficients evaluated at an oven food face
/// (`frankensim-jm0o9.2.6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OvenFoodFaceCoefficients {
    /// Forced-convection film coefficient `h_c` [W/(m^2 K)] from `fs-convection`
    /// (`WidePrandtlSphere`), driving both convective heat transfer and Chilton-Colburn mass
    /// transfer.
    pub h_conv_w_m2_k: f64,
    /// Linearized two-surface finite-area diffuse gray radiative coefficient `h_r` [W/(m^2 K)],
    /// driving sensible heat transfer only (never vapour mass transfer).
    pub h_rad_w_m2_k: f64,
    /// Combined sensible coefficient `h_c + h_r` [W/(m^2 K)].
    pub h_total_w_m2_k: f64,
    /// Characteristic equal-volume sphere diameter [m].
    pub characteristic_diameter_m: f64,
    /// Reynolds number evaluated at the film air state.
    pub reynolds: f64,
    /// Prandtl number evaluated at the film air state.
    pub prandtl: f64,
    /// Nusselt number returned by `fs-convection` `WidePrandtlSphere`.
    pub nusselt: f64,
    /// Admitted two-surface food-to-liner view factor `F_{food->liner}`.
    pub food_to_liner_view_factor: f64,
}

/// Linearized two-surface finite-area diffuse gray radiative coefficient
/// `h_r = q_rad / (T_liner - T_food)` [W/(m^2 K)] per unit food surface area `food_area_m2`
/// together with the reciprocal food-to-liner view factor `F_12` (`frankensim-jm0o9.2.6`).
///
/// Exact closed form for a closed two-surface diffuse gray enclosure `(A_food, eps_food)` <->
/// `(A_liner, eps_liner)` with `F_12 = view_factor_scale * min(1, A_liner / A_food)` and
/// `F_21 = (A_food / A_liner) * F_12 <= 1`, matching [`EnclosureRadiosityComponent::gray`] to
/// `< 1e-12` relative across both `A_food <= A_liner` and `A_food > A_liner`.
///
/// # Errors
/// Any temperature or area is non-positive/non-finite, or any emissivity or view-factor scale is
/// outside `(0, 1]`.
pub fn oven_two_surface_gray_rad_h_w_m2_k(
    food_k: f64,
    liner_k: f64,
    food_area_m2: f64,
    liner_area_m2: f64,
    food_emissivity: f64,
    liner_emissivity: f64,
    view_factor_scale: f64,
) -> ApplianceResult<(f64, f64)> {
    if !(food_k.is_finite() && food_k > 0.0 && liner_k.is_finite() && liner_k > 0.0) {
        return Err(format!(
            "oven gray radiation requires positive finite temperatures, got food={food_k} K, liner={liner_k} K"
        ));
    }
    if !(food_area_m2.is_finite()
        && food_area_m2 > 0.0
        && liner_area_m2.is_finite()
        && liner_area_m2 > 0.0)
    {
        return Err(format!(
            "oven gray radiation requires positive finite areas, got food={food_area_m2} m^2, liner={liner_area_m2} m^2"
        ));
    }
    if !(food_emissivity.is_finite() && food_emissivity > 0.0 && food_emissivity <= 1.0) {
        return Err(format!(
            "oven gray radiation food_emissivity = {food_emissivity} outside (0, 1]"
        ));
    }
    if !(liner_emissivity.is_finite() && liner_emissivity > 0.0 && liner_emissivity <= 1.0) {
        return Err(format!(
            "oven gray radiation liner_emissivity = {liner_emissivity} outside (0, 1]"
        ));
    }
    if !(view_factor_scale.is_finite() && view_factor_scale > 0.0 && view_factor_scale <= 1.0) {
        return Err(format!(
            "oven gray radiation view_factor_scale = {view_factor_scale} outside (0, 1]"
        ));
    }
    let area_ratio = food_area_m2 / liner_area_m2;
    let f_food_liner = view_factor_scale * (liner_area_m2 / food_area_m2).min(1.0);
    let resistance = (1.0 - food_emissivity) / food_emissivity
        + 1.0 / f_food_liner
        + area_ratio * (1.0 - liner_emissivity) / liner_emissivity;
    let h_rad =
        SIGMA_W_M2_K4 * (liner_k * liner_k + food_k * food_k) * (liner_k + food_k) / resistance;
    Ok((h_rad, f_food_liner))
}

/// Equal-volume sphere diameter `D_eq` [m] of one food piece for `WidePrandtlSphere` evaluation.
fn food_equivalent_sphere_diameter_m(geometry: FoodGeometry) -> ApplianceResult<f64> {
    let d_m = match geometry {
        FoodGeometry::Sphere { radius_m } | FoodGeometry::Spheroid { radius_m, .. } => {
            2.0 * radius_m
        }
        FoodGeometry::Cylinder { radius_m, length_m } => {
            let vol = PI * radius_m * radius_m * length_m;
            if !(vol.is_finite() && vol > 0.0) {
                return Err("oven food cylinder geometry has non-positive volume".to_owned());
            }
            2.0 * det::exp(det::ln(3.0 * vol / (4.0 * PI)) / 3.0)
        }
        FoodGeometry::Slab {
            thickness_m,
            area_m2,
            ..
        } => {
            let vol = thickness_m * area_m2;
            if !(vol.is_finite() && vol > 0.0) {
                return Err("oven food slab geometry has non-positive volume".to_owned());
            }
            2.0 * det::exp(det::ln(3.0 * vol / (4.0 * PI)) / 3.0)
        }
    };
    if !(d_m.is_finite() && d_m > 0.0) {
        return Err(format!("non-positive food equivalent diameter {d_m}"));
    }
    Ok(d_m)
}

/// Evaluate separated convective (`fs-convection` `WidePrandtlSphere` at USSA 1976 dry air film
/// state `0.5 * (cavity_k + food_surface_k)`) and finite-area two-surface gray radiative
/// coefficients at an oven food face (`frankensim-jm0o9.2.6`).
///
/// # Errors
/// Split validation, dry-air state evaluation, `WidePrandtlSphere` validity bounds
/// (`100 <= Re <= 50000`, `0.003 <= Pr <= 10`), or two-surface gray radiation refuses the inputs.
pub fn oven_food_face_coefficients(
    split: OvenFoodFaceSplit,
    geometry: FoodGeometry,
    cavity_k: f64,
    food_surface_k: f64,
    food_area_m2: f64,
    liner_area_m2: f64,
    p_pa: f64,
) -> ApplianceResult<OvenFoodFaceCoefficients> {
    split.validate()?;
    let d_m = food_equivalent_sphere_diameter_m(geometry)?;
    let t_film_k = 0.5 * (cavity_k + food_surface_k);
    let air = GasState::try_new(&GasSpec::dry_air_ussa1976(), t_film_k, p_pa)
        .map_err(|e| format!("USSA 1976 dry air at film {t_film_k:.2} K: {e:?}"))?;
    let re = air.density * split.air_speed_m_s * d_m / air.dynamic_viscosity;
    let eval = evaluate_convection(
        CorrelationId::WidePrandtlSphere,
        CorrelationInputs::forced(re, air.prandtl),
    )
    .map_err(|e| {
        format!(
            "WidePrandtlSphere refused Re={re:.3e}, Pr={:.4} (u={} m/s, D={d_m:.4} m): {e:?}",
            air.prandtl, split.air_speed_m_s
        )
    })?;
    let nu = eval.evidence().value;
    let h_conv = nu * air.thermal_conductivity / d_m;
    let (h_rad, f_food_liner) = oven_two_surface_gray_rad_h_w_m2_k(
        food_surface_k,
        cavity_k,
        food_area_m2,
        liner_area_m2,
        split.food_emissivity,
        split.liner_emissivity,
        split.view_factor_scale,
    )?;
    Ok(OvenFoodFaceCoefficients {
        h_conv_w_m2_k: h_conv,
        h_rad_w_m2_k: h_rad,
        h_total_w_m2_k: h_conv + h_rad,
        characteristic_diameter_m: d_m,
        reynolds: re,
        prandtl: air.prandtl,
        nusselt: nu,
        food_to_liner_view_factor: f_food_liner,
    })
}

/// A convection or combination oven as lumped capacities (ASTM F1496, F2861).
#[derive(Debug, Clone, PartialEq)]
pub struct OvenSpec {
    /// Cavity width, depth and height [m].
    pub cavity_m: [f64; 3],
    /// Convection-heating element input while the thermostat calls for heat [W].
    pub element_w: f64,
    /// Thermostat switching differential [K]: off at the setpoint, on again this far below it.
    pub differential_k: f64,
    /// Heat capacity heated with the cavity air: liner, racks, fan, elements and the hot face of
    /// the insulation [J/K].
    pub cavity_j_k: f64,
    /// Conductance from the cavity to the room through the walls, door and vent [W/K].
    pub ua_w_k: f64,
    /// Fastest the oven lets its cavity warm by convection [K/s]: while the thermostat calls for
    /// heat the elements give what this rise, the walls, the food and the pans take, and at most
    /// `element_w`. `None` runs them at `element_w` throughout. Steam mode is not limited. A
    /// fitted number: [`calibrate_combi_oven`] says from what, and what it cannot tell apart.
    pub heat_up_k_s: Option<f64>,
    /// Apparent (convective plus radiative) coefficient from the fan-stirred cavity to the food
    /// and pans [W/(m^2 K)] used when [`Self::food_face_split`] is `None`.
    pub food_h_w_m2_k: f64,
    /// Optional separated forced-convection plus two-surface gray radiation face model
    /// (`frankensim-jm0o9.2.6`). When `None`, `food_h_w_m2_k` is used unchanged so all existing
    /// requests and grades reproduce bit-for-bit.
    pub food_face_split: Option<OvenFoodFaceSplit>,
    /// The steam generator of a combination oven.
    pub steam: Option<SteamGenerator>,
}

impl OvenSpec {
    /// Refuse a set point above the limit on the liner's card (PTFE: 260 C).
    pub(crate) fn check_liner(&self, setpoint_k: f64) -> ApplianceResult<()> {
        if let Some(s) = self
            .food_face_split
            .filter(|s| s.liner_max_k != f64::INFINITY)
        {
            surface_gate("oven liner", s.liner_max_k)?
                .check_temperature_k(setpoint_k)
                .map_err(|e| {
                    format!(
                        "oven set point {:.2} C is above the {} C limit of its liner's card: {e}",
                        setpoint_k - 273.15,
                        surface_limit_c(s.liner_max_k)
                    )
                })?;
        }
        Ok(())
    }

    /// Cavity volume [m^3].
    #[must_use]
    pub fn volume_m3(&self) -> f64 {
        self.cavity_m.iter().product()
    }

    /// Interior cavity liner surface area `2 (w d + w h + d h)` [m^2].
    #[must_use]
    pub fn cavity_liner_area_m2(&self) -> f64 {
        let [w, d, h] = self.cavity_m;
        2.0 * (w * d + w * h + d * h)
    }

    /// Checks every number against its physical range.
    ///
    /// # Errors
    /// The first number outside its range, by name.
    pub fn validate(&self) -> ApplianceResult<()> {
        let mut checks = vec![
            ("cavity width", self.cavity_m[0], 0.1, 3.0),
            ("cavity depth", self.cavity_m[1], 0.1, 3.0),
            ("cavity height", self.cavity_m[2], 0.1, 3.0),
            ("element_w", self.element_w, 0.0, 2.0e5),
            ("differential_k", self.differential_k, 1.0e-3, 50.0),
            ("cavity_j_k", self.cavity_j_k, 1.0, 1.0e8),
            ("ua_w_k", self.ua_w_k, 0.0, 1.0e3),
            ("food_h_w_m2_k", self.food_h_w_m2_k, 1.0, 1.0e3),
        ];
        if let Some(rate) = self.heat_up_k_s {
            checks.push(("heat_up_k_s", rate, 1.0e-3, 100.0));
        }
        if let Some(g) = self.steam {
            checks.extend([
                ("steam element_w", g.element_w, 0.0, 2.0e5),
                ("steam water_in_k", g.water_in_k, 274.0, 330.0),
                ("steam leak_kg_s", g.leak_kg_s, 0.0, 0.1),
            ]);
            if let Some(losses) = g.losses {
                losses.validate(g.water_in_k)?;
            }
        }
        for (name, v, lo, hi) in checks {
            if !v.is_finite() || v < lo || v > hi {
                return Err(format!("oven {name} = {v} outside [{lo}, {hi}]"));
            }
        }
        if let Some(split) = self.food_face_split {
            split.validate()?;
        }
        Ok(())
    }
}

/// An oven's two hidden numbers from a convection idle and preheat: `(ua_w_k, cavity_j_k)`.
/// The conductance to the room is the idle rate `idle_w` over the cavity's rise above the room
/// (`idle_cavity_k` over `idle_room_k`); the heat capacity heated with the cavity air is the one
/// that brings a lumped node, driven at the preheat's mean power (`preheat_j` over `preheat_s`),
/// from `preheat_room_k` to `preheat_final_k` in the preheat's time.
///
/// # Errors
/// A number is not finite and positive, or the preheat's mean power cannot hold its final
/// temperature against the idle's wall loss.
pub fn calibrate_convection_oven(
    idle_w: f64,
    idle_cavity_k: f64,
    idle_room_k: f64,
    preheat_j: f64,
    preheat_s: f64,
    preheat_final_k: f64,
    preheat_room_k: f64,
) -> Result<(f64, f64), String> {
    let given = [
        idle_w,
        idle_cavity_k,
        idle_room_k,
        preheat_j,
        preheat_s,
        preheat_final_k,
        preheat_room_k,
    ];
    if !given.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err("an oven's idle and preheat numbers must be finite and positive".to_owned());
    }
    let ua_w_k = idle_w / (idle_cavity_k - idle_room_k);
    let power_w = preheat_j / preheat_s;
    let rise_k = preheat_final_k - preheat_room_k;
    if !(ua_w_k > 0.0 && rise_k > 0.0 && ua_w_k * rise_k < power_w) {
        return Err(
            "the convection preheat's mean power cannot hold its final temperature against the \
             idle's wall loss"
                .to_owned(),
        );
    }
    let cavity_j_k = -preheat_s * ua_w_k / fs_math::det::ln(1.0 - ua_w_k * rise_k / power_w);
    Ok((ua_w_k, cavity_j_k))
}

/// A combination oven's three hidden numbers from a convection idle and preheat: `(ua_w_k,
/// cavity_j_k, heat_up_k_s)`. Three readings fix them, one each, with none left over to check
/// them:
/// - the idle rate gives the conductance to the room, as in [`calibrate_convection_oven`];
/// - the preheat's time `preheat_s` gives the heat-up rate, `(preheat_final_k - preheat_room_k)
///   / preheat_s`;
/// - the preheat's energy gives the heat capacity: a cavity warmed at that steady rate takes
///   `preheat_j = cavity_j_k rise + ua_w_k rise preheat_s / 2`.
///
/// The heat-up limit is needed because such an oven's empty preheat draws far less than its
/// elements can give. The F2861 reference takes 0.45 kWh in 310 s, a mean 5.2 kW from elements
/// measured at 21.6 kW; run at that input they would give the same energy in 75 s, whatever they
/// heated. A second mass behind the cavity air does not close that gap: it would bring the air the
/// thermostat reads to its set point sooner, not later.
///
/// What an idle and a preheat do not tell:
/// - why the cavity warms slowly. A controller that ramps it, and elements held at a fixed share
///   of their input until the set point, end the preheat at the same time on the same energy. The
///   ramp is used because the same record's heavy loads draw a mean 11.3 to 11.6 kW through the
///   same elements, so no fixed share of 5.2 kW holds once food is in, and because a ramp needs
///   no rule for when a preheat begins again. The two differ in an oven scaled from the record
///   (a ramp keeps the preheat's time, a share scales it by capacity over input) and in how fast
///   the cavity recovers after its door shuts;
/// - how the capacity divides between the air and the liner, racks and insulation, nor what
///   couples them. Those are two more numbers with no reading left to fix them.
///
/// # Errors
/// What [`calibrate_convection_oven`] refuses, or elements too small for the fitted preheat:
/// `element_w` must hold the heat-up rate up to the final temperature.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_combi_oven(
    idle_w: f64,
    idle_cavity_k: f64,
    idle_room_k: f64,
    preheat_j: f64,
    preheat_s: f64,
    preheat_final_k: f64,
    preheat_room_k: f64,
    element_w: f64,
) -> Result<(f64, f64, f64), String> {
    let (ua_w_k, _) = calibrate_convection_oven(
        idle_w,
        idle_cavity_k,
        idle_room_k,
        preheat_j,
        preheat_s,
        preheat_final_k,
        preheat_room_k,
    )?;
    let rise_k = preheat_final_k - preheat_room_k;
    let heat_up_k_s = rise_k / preheat_s;
    // Positive: the mean power holds the final temperature, so the walls take under half of it.
    let cavity_j_k = preheat_j / rise_k - 0.5 * ua_w_k * preheat_s;
    let last_w = cavity_j_k * heat_up_k_s + ua_w_k * rise_k;
    if !(last_w <= element_w) {
        return Err(format!(
            "the convection preheat ends at {last_w:.0} W, more than the elements' {element_w:.0} \
             W: they run at full input, so calibrate_convection_oven fits this oven"
        ));
    }
    Ok((ua_w_k, cavity_j_k, heat_up_k_s))
}

/// A combination oven's steam leak [kg/s] from a published steam idle rate `steam_idle_w`, the
/// room at `room_k` and the site at `p_pa`: the model's steady steam idle draw
/// ([`Oven::steady_idle_w`]) is affine in the leak, so the leak is read off its value with no
/// leak and its slope. `spec` carries the calibrated cavity and the generator; its leak is
/// ignored.
///
/// # Errors
/// The oven has no steam generator, the steam idle draws less than its walls lose, or a model
/// refusal.
pub fn calibrate_steam_leak(
    spec: &OvenSpec,
    p_pa: f64,
    room_k: f64,
    steam_idle_w: f64,
) -> ApplianceResult<f64> {
    let Some(generator) = spec.steam else {
        return Err("a steam leak needs an oven with a steam generator".to_owned());
    };
    let draw = |leak_kg_s: f64| -> ApplianceResult<f64> {
        let leaky = OvenSpec {
            steam: Some(SteamGenerator {
                leak_kg_s,
                ..generator
            }),
            ..spec.clone()
        };
        Oven::new(&leaky, room_k, p_pa)?.steady_idle_w(OvenMode::Steam, 0.0, room_k)
    };
    let a = draw(0.0)?;
    let b = draw(1.0e-4)? - a;
    let leak_kg_s = (steam_idle_w - a) / b * 1.0e-4;
    if !(leak_kg_s > 0.0) {
        return Err(format!(
            "the steam idle's {steam_idle_w} W is less than the {a:.1} W its walls alone take"
        ));
    }
    Ok(leak_kg_s)
}

/// The share of an oven's room heat that reaches the kitchen space with its exhaust hood
/// capturing the rest: the heat gain to the space of a full-size electric convection oven idling
/// at 350 F under a wall-mounted canopy hood, at and above its idle capture-and-containment
/// exhaust rate, over its energy input in the same tests (EPRI report TR-106493-V7, 1997, Table
/// 1: twelve tests at 575 to 2,000 scfm, 22.47 of 79.86 kBtu/h in all). The report gives that
/// heat gain as primarily radiation, so a day's trace books it as the oven's radiant heat, which
/// no hood captures. MEASURED at idle; while cooking, the same report finds a larger share (6.44
/// of the 11.68 kBtu/h that did not go into the food), through walls warmed by longer element
/// on-time, which one lumped cavity node does not resolve.
pub const OVEN_SPACE_HEAT_SHARE: f64 = 22.47 / 79.86;

/// How an oven heats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OvenMode {
    /// Elements and fan; the cavity's vapour leaves through the vent.
    Convection,
    /// The steam generator alone; the cavity holds steam at the saturation temperature.
    Steam,
}

/// What one oven step did: energies [J] and water [kg] over the step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OvenStep {
    /// Electricity into the convection elements and the steam generator.
    pub electric_j: f64,
    /// Heat through the walls, door and vent to the room.
    pub wall_j: f64,
    /// Steam-generator boiler jacket and blowdown thermal loss `(1 - eta) * electric_j` [J].
    pub generator_loss_j: f64,
    /// Open-door buoyant exchange heat loss to the room while loading [J].
    pub door_j: f64,
    /// Heat and steam enthalpy into the food (steam counted from supply water).
    pub food_j: f64,
    /// Heat into the pans.
    pub pans_j: f64,
    /// Steam enthalpy (from supply water) out through the leak and the vent, and condensate
    /// enthalpy out through the drain.
    pub steam_out_j: f64,
    /// Supply water the generator boiled.
    pub water_in_kg: f64,
    /// Cold tempering water mixed in the drain box to cool drained condensate and vent steam
    /// to `drain_quench_target_k` [kg].
    pub quench_water_kg: f64,
    /// Steam that condensed on the food (negative when the food gave off vapour).
    pub food_condensed_kg: f64,
    /// Steam lost through the leak (and open-door steam purge during loading).
    pub leaked_kg: f64,
    /// Steam vented because the saturated cavity could hold no more (plus atmospheric load bypass).
    pub vented_kg: f64,
    /// Condensate drained off the walls.
    pub drained_kg: f64,
    /// Change of the steam held in the cavity gas.
    pub held_change_kg: f64,
    /// `|stored-energy change - port energy|` over the largest port energy.
    pub defect_rel: f64,
}

/// An oven in a room: one cavity node (gas, liner, racks, fan), the steam its gas holds in
/// steam mode, and the pans as a second node.
///
/// In convection mode the cavity node takes the elements' heat, at most what
/// [`OvenSpec::heat_up_k_s`] lets the cavity warm by, and gives heat to the walls, the food and
/// the pans. In steam mode the generator's steam enters at the saturation temperature;
/// the cavity gas is saturated at the node temperature, so it holds `p_sat(T) V / (R_v T)` of
/// steam, at most a cavity of pure steam. Steam the food draws condenses on it, the leak takes
/// its share, and the rest condenses on the walls (heating the node; the condensate drains at
/// the node temperature) or, once the node reaches saturation, is vented. Every stream is
/// counted from supply water by IF97, so the books close to rounding.
#[derive(Debug, Clone, PartialEq)]
pub struct Oven {
    spec: OvenSpec,
    p_pa: f64,
    t_sat_k: f64,
    t_k: f64,
    heating: bool,
}

impl Oven {
    /// The oven cold: the cavity at `room_k`.
    ///
    /// # Errors
    /// The spec fails [`OvenSpec::validate`], or the room, pressure or saturation is refused.
    pub fn new(spec: &OvenSpec, room_k: f64, p_pa: f64) -> ApplianceResult<Self> {
        spec.validate()?;
        if !(room_k > 274.0 && room_k < 330.0 && p_pa > 5.0e4 && p_pa < 1.2e5) {
            return Err(format!(
                "oven room {room_k} K at {p_pa} Pa is not a kitchen"
            ));
        }
        let t_sat_k = If97SaturationPair::at_pressure(Pressure::new(p_pa))
            .map_err(|e| format!("IF97 saturation at {p_pa} Pa: {e:?}"))?
            .temperature()
            .value();
        Ok(Self {
            spec: spec.clone(),
            p_pa,
            t_sat_k,
            t_k: room_k,
            heating: false,
        })
    }

    /// Cavity temperature [K].
    #[must_use]
    pub const fn cavity_k(&self) -> f64 {
        self.t_k
    }

    /// Saturation temperature at the site pressure [K].
    #[must_use]
    pub const fn saturation_k(&self) -> f64 {
        self.t_sat_k
    }

    /// The oven's spec.
    #[must_use]
    pub const fn spec(&self) -> &OvenSpec {
        &self.spec
    }

    /// Supply-water enthalpy [J/kg].
    fn h_in(&self) -> ApplianceResult<f64> {
        let t = self.spec.steam.map_or(293.15, |g| g.water_in_k);
        Ok(water_liquid(self.p_pa, t)?.specific_enthalpy().value())
    }

    /// Saturated vapour and liquid enthalpies [J/kg] and the vapour pressure [Pa] at `t_k`
    /// (at most the site pressure).
    fn sat(&self, t_k: f64) -> ApplianceResult<(f64, f64, f64)> {
        let s = If97SaturationPair::at_temperature(Temperature::new(t_k.min(self.t_sat_k)))
            .map_err(|e| format!("IF97 saturation at {t_k} K: {e:?}"))?;
        Ok((
            s.vapor().specific_enthalpy().value(),
            s.liquid().specific_enthalpy().value(),
            s.pressure().value().min(self.p_pa),
        ))
    }

    /// Steam the cavity gas holds at `t_k` in steam mode [kg].
    fn held_kg(&self, t_k: f64) -> ApplianceResult<f64> {
        let (_, _, p_v) = self.sat(t_k)?;
        Ok(p_v * self.spec.volume_m3() / (R_VAPOR_J_KG_K * t_k))
    }

    /// Steam the cavity gas holds at its present temperature in steam mode [kg]: what a switch
    /// into steam fills it with, and a switch out of steam vents.
    ///
    /// # Errors
    /// IF97 refuses the state.
    pub fn held_steam_kg(&self) -> ApplianceResult<f64> {
        self.held_kg(self.t_k)
    }

    /// Energy stored [J], counted from supply water for the held steam: the node's capacity
    /// times its temperature, plus in steam mode the held steam's enthalpy over supply water.
    ///
    /// # Errors
    /// IF97 refuses the state.
    pub fn stored_energy_j(&self, mode: OvenMode) -> ApplianceResult<f64> {
        let node = self.spec.cavity_j_k * self.t_k;
        if mode == OvenMode::Convection {
            return Ok(node);
        }
        let (h_g, _, _) = self.sat(self.t_k)?;
        Ok(node + self.held_kg(self.t_k)? * (h_g - self.h_in()?))
    }

    /// The long-run draw [W] of the empty oven idling in `mode` at `setpoint_k` (steam mode holds
    /// the saturation temperature) in a room at `room_k`. The thermostat saws the cavity between
    /// its target and the differential below, so the idle holds the sawtooth's mean `T_m`. In
    /// convection that draw is the walls' loss. In steam, each kilogram of steam costs `h_g_sat -
    /// h_in`; it leaks at `h_g(T_m)` or condenses on the walls and drains at `h_f(T_m)`, so
    /// `P (h_g_sat - h_f) / (h_g_sat - h_in) = UA (T_m - T_room) + leak (h_g - h_f)`.
    ///
    /// # Errors
    /// A steam idle on an oven without a generator, or an IF97 refusal.
    pub fn steady_idle_w(
        &self,
        mode: OvenMode,
        setpoint_k: f64,
        room_k: f64,
    ) -> ApplianceResult<f64> {
        let target = match mode {
            OvenMode::Convection => setpoint_k,
            OvenMode::Steam => self.t_sat_k,
        };
        let t_m = target - 0.5 * self.spec.differential_k;
        let wall_w = self.spec.ua_w_k * (t_m - room_k);
        if mode == OvenMode::Convection {
            return Ok(wall_w);
        }
        let Some(generator) = self.spec.steam else {
            return Err("a steam idle needs an oven with a steam generator".to_owned());
        };
        let eta = generator
            .losses
            .map_or(1.0, |losses| losses.generator_efficiency);
        let h_in = self.h_in()?;
        let (h_g_sat, _, _) = self.sat(self.t_sat_k)?;
        let (h_g, h_f, p_v) = self.sat(t_m)?;
        let leak_kg_s = generator.leak_kg_s * p_v / self.p_pa;
        Ok((wall_w + leak_kg_s * (h_g - h_f)) * (h_g_sat - h_in) / (eta * (h_g_sat - h_f)))
    }

    /// Advances `dt_s` with the oven front door open during loading (`frankensim-jm0o9.3.2`).
    ///
    /// Safety interlock switches the elements and steam generator off (`electric_j = 0`).
    /// Hot cavity gas exchanges buoyantly with kitchen air across the front aperture
    /// (`cavity_m[0] x cavity_m[2]`) via `fs_airflow::solve_gosney_olama_infiltration`.
    /// Both energy and steam-water books close to floating-point rounding.
    ///
    /// # Errors
    /// Bad step or room humidity, or a psychrometric/IF97 refusal.
    pub fn step_door_open(
        &mut self,
        mode: OvenMode,
        dt_s: f64,
        room_k: f64,
        room_rh: f64,
    ) -> ApplianceResult<OvenStep> {
        if !(dt_s.is_finite() && dt_s > 0.0 && dt_s <= 60.0) {
            return Err(format!(
                "oven door step must lie in (0, 60] s, got {dt_s} s"
            ));
        }
        if !(room_rh.is_finite() && (0.0..=1.0).contains(&room_rh)) {
            return Err(format!("oven room humidity {room_rh} outside [0, 1]"));
        }
        // Safety interlock: heater and steam generator cut off while door is open.
        self.heating = false;
        let c = self.spec.cavity_j_k;
        let t0 = self.t_k;
        let wall_j = self.spec.ua_w_k * (t0 - room_k) * dt_s;
        let mut out = OvenStep {
            electric_j: 0.0,
            wall_j,
            generator_loss_j: 0.0,
            door_j: 0.0,
            food_j: 0.0,
            pans_j: 0.0,
            steam_out_j: 0.0,
            water_in_kg: 0.0,
            quench_water_kg: 0.0,
            food_condensed_kg: 0.0,
            leaked_kg: 0.0,
            vented_kg: 0.0,
            drained_kg: 0.0,
            held_change_kg: 0.0,
            defect_rel: 0.0,
        };
        if t0 <= room_k {
            return Ok(out);
        }
        let cav_rh = match mode {
            OvenMode::Steam => 1.0,
            OvenMode::Convection => (room_rh * saturation_vapor_pressure_water_pa(room_k)
                / saturation_vapor_pressure_water_pa(t0))
            .clamp(0.0, 1.0),
        };
        let door = DoorwaySpec::gosney_olama(self.spec.cavity_m[0], self.spec.cavity_m[2])
            .with_barometric_pressure_pa(self.p_pa);
        let infil = solve_gosney_olama_infiltration(
            door,
            MoistAirState::new(room_k, room_rh),
            MoistAirState::new(t0, cav_rh),
        )
        .map_err(|e| format!("oven loading door infiltration: {e}"))?;
        let raw_door_j = (-infil.total_refrigeration_load_w).max(0.0) * dt_s;
        if mode == OvenMode::Convection {
            let max_drop_j = c * (t0 - room_k);
            let actual_loss_j = (wall_j + raw_door_j).min(max_drop_j);
            out.door_j = (actual_loss_j - wall_j).max(0.0);
            out.wall_j = actual_loss_j - out.door_j;
            self.t_k = (t0 - actual_loss_j / c).max(room_k);
            let port = -(out.wall_j + out.door_j);
            let stored = c * (self.t_k - t0);
            out.defect_rel = (stored - port).abs() / actual_loss_j.max(f64::MIN_POSITIVE);
            return Ok(out);
        }
        let h_in = self.h_in()?;
        let held0 = self.held_kg(t0)?;
        let e0 = self.stored_energy_j(mode)?;
        let e_at = |t: f64| -> ApplianceResult<f64> {
            let (h_g, _, _) = self.sat(t)?;
            Ok(c * t + self.held_kg(t)? * (h_g - h_in))
        };
        let e_room = e_at(room_k)?;
        let target_e = (e0 - wall_j - raw_door_j).max(e_room);
        let t_new = if target_e <= e_room {
            room_k
        } else {
            let (mut lo, mut hi) = (room_k, t0);
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if e_at(mid)? > target_e {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            0.5 * (lo + hi)
        };
        self.t_k = t_new;
        let held1 = self.held_kg(t_new)?;
        let (h_g0, _, _) = self.sat(t0)?;
        let (h_g1, _, _) = self.sat(t_new)?;
        let e1 = self.stored_energy_j(mode)?;
        let purged_kg = (held0 - held1).max(0.0);
        let steam_energy_lost_j = held0 * (h_g0 - h_in) - held1 * (h_g1 - h_in);
        let node_cooled_j = c * (t0 - t_new);
        out.leaked_kg = purged_kg;
        out.held_change_kg = held1 - held0;
        out.steam_out_j = steam_energy_lost_j;
        if node_cooled_j >= wall_j {
            out.door_j = node_cooled_j - wall_j;
        } else {
            out.wall_j = node_cooled_j;
            out.door_j = 0.0;
        }
        let port = -(out.wall_j + out.door_j + out.steam_out_j);
        out.defect_rel = ((e1 - e0) - port).abs()
            / (out.wall_j.abs() + out.door_j.abs() + out.steam_out_j.abs()).max(f64::MIN_POSITIVE);
        Ok(out)
    }

    /// Advances `dt_s` in `mode` with the thermostat at `setpoint_k` (steam mode holds the
    /// saturation temperature) in a room at `room_k`. Over the step the food takes
    /// `food_heat_j` of heat and `food_condensed_kg` of steam (negative: it gives off vapour,
    /// which the convection vent carries away), and the pans `pans_j`. With `forced_on` every
    /// heater runs regardless of the thermostat (the spec's heat-up limit still holds).
    ///
    /// # Errors
    /// A bad argument, a steam step on an oven without a generator, or an IF97 refusal.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step(
        &mut self,
        mode: OvenMode,
        dt_s: f64,
        setpoint_k: f64,
        room_k: f64,
        food_heat_j: f64,
        food_condensed_kg: f64,
        pans_j: f64,
        forced_on: bool,
    ) -> ApplianceResult<OvenStep> {
        if !(dt_s.is_finite() && dt_s > 0.0 && dt_s <= 60.0) {
            return Err(format!("oven step must lie in (0, 60] s, got {dt_s} s"));
        }
        if ![food_heat_j, food_condensed_kg, pans_j]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err("oven food and pan exchanges must be finite".to_owned());
        }
        let target = match mode {
            OvenMode::Convection => setpoint_k,
            OvenMode::Steam => self.t_sat_k,
        };
        if forced_on || self.t_k <= target - self.spec.differential_k {
            self.heating = true;
        } else if self.t_k >= target {
            self.heating = false;
        }
        let c = self.spec.cavity_j_k;
        let t0 = self.t_k;
        let wall_j = self.spec.ua_w_k * (t0 - room_k) * dt_s;
        let mut out = OvenStep {
            electric_j: 0.0,
            wall_j,
            generator_loss_j: 0.0,
            door_j: 0.0,
            food_j: food_heat_j,
            pans_j,
            steam_out_j: 0.0,
            water_in_kg: 0.0,
            quench_water_kg: 0.0,
            food_condensed_kg,
            leaked_kg: 0.0,
            vented_kg: 0.0,
            drained_kg: 0.0,
            held_change_kg: 0.0,
            defect_rel: 0.0,
        };
        if mode == OvenMode::Convection {
            let mut reached = false;
            if self.heating {
                out.electric_j = self.spec.element_w * dt_s;
                // The heat-up limit: what the loads take and the rise allowed, up to full input.
                if let Some(rate) = self.spec.heat_up_k_s {
                    let ramp_j = c * rate * dt_s + wall_j + food_heat_j + pans_j;
                    out.electric_j = out.electric_j.min(ramp_j.max(0.0));
                }
                // The thermostat opens within the step at the moment the cavity reaches the
                // setpoint.
                let reach = c * (target - t0) + wall_j + food_heat_j + pans_j;
                if !forced_on && reach <= out.electric_j {
                    out.electric_j = reach.max(0.0);
                    self.heating = false;
                    reached = reach >= 0.0;
                }
            }
            self.t_k = if reached {
                target
            } else {
                t0 + (out.electric_j - wall_j - food_heat_j - pans_j) / c
            };
            let port = out.electric_j - wall_j - food_heat_j - pans_j;
            let stored = c * (self.t_k - t0);
            out.defect_rel = (stored - port).abs()
                / out
                    .electric_j
                    .max(wall_j.abs() + food_heat_j.abs() + pans_j.abs())
                    .max(f64::MIN_POSITIVE);
            return Ok(out);
        }
        let Some(generator) = self.spec.steam else {
            return Err("a steam step needs an oven with a steam generator".to_owned());
        };
        let losses = generator.losses;
        let eta = losses.map_or(1.0, |l| l.generator_efficiency);
        let has_load =
            food_heat_j.abs() > 0.0 || food_condensed_kg.abs() > 0.0 || pans_j.abs() > 0.0;
        let f_bypass = match losses {
            Some(l) if has_load => l.load_bypass_fraction,
            _ => 0.0,
        };
        let alpha = 1.0 - f_bypass;
        let h_in = self.h_in()?;
        let (h_g_sat, _, _) = self.sat(self.t_sat_k)?;
        let (h_g0, h_f0, p_v0) = self.sat(t0)?;
        let held0 = self.held_kg(t0)?;
        let e0 = self.stored_energy_j(mode)?;
        let steam_j_kg = h_g_sat - h_in;
        out.leaked_kg = generator.leak_kg_s * dt_s * p_v0 / self.p_pa;
        out.food_j = food_heat_j + food_condensed_kg * (h_g0 - h_in);
        // Under load with non-negative drain control, keep the boiler active whenever food
        // condensation + cavity leak draw positive steam so the cavity never draws negative
        // condensate back from the floor drain during deadband pauses.
        if losses.is_some_and(|l| l.non_negative_drain)
            && has_load
            && food_condensed_kg + out.leaked_kg > 0.0
        {
            self.heating = true;
        }
        // Condensate leaves the walls at the start temperature; what drains is the net cavity
        // steam not held, condensed on the food, leaked or vented.
        let drain_j_kg = h_f0 - h_in;
        // The energy the node and its held steam would end the step with at generator input
        // `e`, were nothing vented beyond active load bypass.
        let known_at = |e: f64| {
            let cav_e = alpha * eta * e;
            e0 + cav_e
                - wall_j
                - out.food_j
                - pans_j
                - out.leaked_kg * (h_g0 - h_in)
                - (cav_e / steam_j_kg - food_condensed_kg - out.leaked_kg + held0) * drain_j_kg
        };
        // Stored energy less the drain credit for steam held: increasing in the temperature.
        let f = |t: f64| -> ApplianceResult<f64> {
            let (h_g, _, _) = self.sat(t)?;
            let held = self.held_kg(t)?;
            Ok(c * t + held * (h_g - h_in) - held * drain_j_kg)
        };
        let f_sat = f(self.t_sat_k)?;
        // Whether the generator switches off this step (applied once `f` is done with `self`).
        let mut switch_off = false;
        let mut bypass_kg = 0.0;
        if self.heating {
            out.electric_j = generator.element_w * dt_s;
            // The generator switches off within the step at the moment the cavity saturates:
            // the input falls by what would otherwise have been vented.
            if !forced_on && f_sat <= known_at(out.electric_j) {
                let cut = (known_at(out.electric_j) - f_sat)
                    / (alpha * eta * (1.0 - drain_j_kg / steam_j_kg));
                out.electric_j = (out.electric_j - cut).max(0.0);
                switch_off = true;
            }
            out.generator_loss_j = (1.0 - eta) * out.electric_j;
            out.water_in_kg = eta * out.electric_j / steam_j_kg;
            bypass_kg = f_bypass * out.water_in_kg;
        }
        let known = known_at(out.electric_j);
        let t_new = if f_sat <= known {
            let surplus = known - f_sat;
            out.vented_kg = bypass_kg + surplus / (h_g_sat - h_in - drain_j_kg);
            self.t_sat_k
        } else {
            out.vented_kg = bypass_kg;
            // IF97 saturation starts at the triple point.
            let (mut lo, mut hi) = ((room_k.min(t0) - 50.0).max(273.2), self.t_sat_k);
            if f(lo)? > known {
                return Err(format!("oven steam step cannot balance below {lo} K"));
            }
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if f(mid)? > known {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            0.5 * (lo + hi)
        };
        if switch_off {
            self.heating = false;
        }
        self.t_k = t_new;
        let held1 = self.held_kg(t_new)?;
        out.held_change_kg = held1 - held0;
        out.drained_kg = out.water_in_kg
            - food_condensed_kg
            - out.leaked_kg
            - out.vented_kg
            - out.held_change_kg;
        out.steam_out_j = out.leaked_kg * (h_g0 - h_in)
            + out.vented_kg * (h_g_sat - h_in)
            + out.drained_kg * drain_j_kg;
        if let Some(losses) = losses {
            if let Some(t_q) = losses.drain_quench_target_k {
                let q_in_k = losses.quench_water_in_k.unwrap_or(generator.water_in_k);
                let (_, h_f_q, _) = self.sat(t_q)?;
                let (_, h_q_in, _) = self.sat(q_in_k)?;
                let q_excess_j = out.drained_kg.max(0.0) * (h_f0 - h_f_q).max(0.0)
                    + out.vented_kg.max(0.0) * (h_g_sat - h_f_q).max(0.0);
                out.quench_water_kg = q_excess_j / (h_f_q - h_q_in);
            }
        }
        let e1 = self.stored_energy_j(mode)?;
        let port =
            out.electric_j - wall_j - out.generator_loss_j - out.food_j - pans_j - out.steam_out_j;
        out.defect_rel = ((e1 - e0) - port).abs()
            / out
                .electric_j
                .max(
                    wall_j.abs()
                        + out.generator_loss_j.abs()
                        + out.food_j.abs()
                        + pans_j.abs()
                        + out.steam_out_j.abs(),
                )
                .max(f64::MIN_POSITIVE);
        Ok(out)
    }
}

/// An oven cooking test in the manner of ASTM F1496 and F2861's heavy load: the oven preheats
/// from cold, idles, and takes a full load of pans of food at once; the cook ends when the
/// food's centre reaches the done temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct OvenCookTest {
    /// How the oven heats.
    pub mode: OvenMode,
    /// Room air temperature [K].
    pub room_k: f64,
    /// Room relative humidity.
    pub room_rh: f64,
    /// Site pressure [Pa].
    pub p_pa: f64,
    /// Thermostat setpoint in convection mode [K].
    pub setpoint_k: f64,
    /// Idle at the setpoint between the preheat and the load [s].
    pub settle_s: f64,
    /// One piece of food (a sphere, or a spheroid for an elongated tuber).
    pub food: FoodSpec,
    /// One piece [kg].
    pub piece_kg: f64,
    /// Pieces in the load.
    pub pieces: usize,
    /// Food temperature when it goes in [K].
    pub food_t0_k: f64,
    /// The food's centre at which the cook ends [K].
    pub done_k: f64,
    /// The pans [kg].
    pub pans_kg: f64,
    /// Pan specific heat [J/(kg K)].
    pub pans_cp_j_kg_k: f64,
    /// Pan area the cavity reaches, both faces less what the food covers [m^2].
    pub pans_m2: f64,
    /// Step [s].
    pub step_s: f64,
    /// Longest a cook may run before the test is refused [s].
    pub max_cook_s: f64,
}

/// An oven driven through an [`OvenCookTest`].
#[derive(Debug, Clone, PartialEq)]
pub struct OvenCookRun {
    /// Seconds from switch-on until the cavity first reached its setpoint.
    pub preheat_s: f64,
    /// Seconds from the load going in until its centre reached the done temperature.
    pub cook_s: f64,
    /// Electricity over the cook [J].
    pub cook_electric_j: f64,
    /// Coolest cavity temperature during the cook [K].
    pub cavity_low_k: f64,
    /// Heat and steam into the food over the cook, steam counted from supply water [J].
    pub food_j: f64,
    /// Heat into the pans over the cook [J].
    pub pans_j: f64,
    /// Food mass change over the cook over its start mass (condensate retained less water
    /// and gas given off).
    pub food_mass_change: f64,
    /// Air that left the food's pores over the cook [kg].
    pub food_gas_out_kg: f64,
    /// Supply water the generator boiled over the cook [kg].
    pub water_in_kg: f64,
    /// Cold drain-quench tempering water mixed over the cook [kg].
    pub quench_water_kg: f64,
    /// Steam-generator boiler jacket and blowdown thermal loss over the cook [J].
    pub generator_loss_j: f64,
    /// Open-door buoyant exchange heat loss while loading the rack [J].
    pub door_loss_j: f64,
    /// Over the cook (and loading door opening): steam condensed on the food, leaked/purged,
    /// vented, drained off the walls and the change of steam held, each [kg].
    pub water_out_kg: [f64; 5],
    /// Count of cook steps where `drained_kg < -1e-12`.
    pub negative_drained_steps: usize,
    /// Largest oven step defect.
    pub max_step_defect_rel: f64,
    /// `|stored-energy change - port energy|` over the energy in, whole run.
    pub energy_residual_rel: f64,
    /// `|water in - water out|` over the water in, over the cook.
    pub water_residual_rel: f64,
    /// Largest food-solver enthalpy defect of any step.
    pub max_food_enthalpy_defect: f64,
}

/// Preheats `spec` from cold in convection mode with the elements on, within its heat-up limit,
/// until the cavity reaches `ready_k`, returning that time [s] (`None` within `horizon_s`) and
/// the energy residual.
///
/// # Errors
/// Bad run numbers, or a model refusal.
pub fn oven_preheat_s(
    spec: &OvenSpec,
    room_k: f64,
    p_pa: f64,
    ready_k: f64,
    horizon_s: f64,
    step_s: f64,
) -> ApplianceResult<(Option<f64>, f64)> {
    if !(ready_k > room_k && horizon_s > 0.0 && step_s > 0.0) {
        return Err(
            "oven preheat needs a ready temperature above the room, a horizon and a step"
                .to_owned(),
        );
    }
    let mut oven = Oven::new(spec, room_k, p_pa)?;
    let mode = OvenMode::Convection;
    let e0 = oven.stored_energy_j(mode)?;
    let (mut t, mut port, mut input) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut ready = None;
    while t < horizon_s - 1.0e-9 {
        let dt = step_s.min(horizon_s - t);
        let before = oven.cavity_k();
        let st = oven.step(mode, dt, ready_k, room_k, 0.0, 0.0, 0.0, true)?;
        input += st.electric_j;
        port += st.electric_j - st.wall_j;
        t += dt;
        let after = oven.cavity_k();
        if after >= ready_k {
            ready = Some(crossing_s(t - dt, t, before, after, ready_k));
            break;
        }
    }
    let residual = ((oven.stored_energy_j(mode)? - e0) - port).abs() / input.max(f64::MIN_POSITIVE);
    Ok((ready, residual))
}

/// Runs `spec` through `test`: switch-on from cold in the test's mode, the preheat, the
/// settling idle, then the load at once. The load is one F1 food body standing for every piece,
/// its face in the cavity at the oven's apparent coefficient: room-humidity air at the cavity
/// temperature in convection mode (the vent clears what the food gives off), saturated steam-air
/// at the cavity temperature in steam mode. The pans are one lumped node at the same
/// coefficient.
///
/// # Errors
/// Bad test numbers, a cook that does not finish within `max_cook_s`, or a model refusal.
#[allow(clippy::too_many_lines)]
pub fn run_oven_cook(
    spec: &OvenSpec,
    test: &OvenCookTest,
    cx: &Cx<'_>,
) -> ApplianceResult<OvenCookRun> {
    if !matches!(
        test.food.geometry,
        FoodGeometry::Sphere { .. } | FoodGeometry::Spheroid { .. }
    ) {
        return Err("oven food must be a sphere or a spheroid".to_owned());
    }
    let checks = [
        ("room humidity", (0.0..=1.0).contains(&test.room_rh)),
        ("piece mass", test.piece_kg > 0.0 && test.pieces > 0),
        ("done temperature", test.done_k > test.food_t0_k),
        (
            "pans",
            test.pans_kg >= 0.0 && test.pans_cp_j_kg_k > 0.0 && test.pans_m2 >= 0.0,
        ),
        ("settle", test.settle_s >= 0.0),
        ("step", test.step_s > 0.0 && test.step_s <= 10.0),
        ("cook limit", test.max_cook_s > 0.0),
        (
            "mode",
            test.mode == OvenMode::Convection || spec.steam.is_some(),
        ),
        (
            "setpoint",
            test.mode == OvenMode::Steam || test.setpoint_k > test.done_k,
        ),
    ];
    if let Some((name, _)) = checks.iter().find(|(_, ok)| !ok) {
        return Err(format!("oven cook test: bad {name}"));
    }
    let (room_k, p_pa, dt, mode) = (test.room_k, test.p_pa, test.step_s, test.mode);
    if mode == OvenMode::Convection {
        spec.check_liner(test.setpoint_k)?;
    }
    let mut oven = Oven::new(spec, room_k, p_pa)?;
    let target = match mode {
        OvenMode::Convection => test.setpoint_k,
        OvenMode::Steam => oven.saturation_k() - spec.differential_k,
    };
    let e_start = oven.stored_energy_j(mode)?;
    let (mut t, mut input, mut port) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut run = OvenCookRun {
        preheat_s: f64::NAN,
        cook_s: f64::NAN,
        cook_electric_j: 0.0,
        cavity_low_k: f64::INFINITY,
        food_j: 0.0,
        pans_j: 0.0,
        food_mass_change: 0.0,
        food_gas_out_kg: 0.0,
        water_in_kg: 0.0,
        quench_water_kg: 0.0,
        generator_loss_j: 0.0,
        door_loss_j: 0.0,
        water_out_kg: [0.0; 5],
        negative_drained_steps: 0,
        max_step_defect_rel: 0.0,
        energy_residual_rel: 0.0,
        water_residual_rel: 0.0,
        max_food_enthalpy_defect: 0.0,
    };
    let limit = 4.0 * 3_600.0;
    while oven.cavity_k() < target {
        if t > limit {
            return Err("the oven did not preheat within four hours".to_owned());
        }
        let before = oven.cavity_k();
        let st = oven.step(mode, dt, test.setpoint_k, room_k, 0.0, 0.0, 0.0, false)?;
        run.max_step_defect_rel = run.max_step_defect_rel.max(st.defect_rel);
        input += st.electric_j;
        port += st.electric_j - st.wall_j - st.generator_loss_j - st.steam_out_j;
        t += dt;
        let after = oven.cavity_k();
        if after >= target {
            run.preheat_s = crossing_s(t - dt, t, before, after, target);
        }
    }
    let settle_end = t + test.settle_s;
    while t < settle_end - 1.0e-9 {
        let st = oven.step(mode, dt, test.setpoint_k, room_k, 0.0, 0.0, 0.0, false)?;
        run.max_step_defect_rel = run.max_step_defect_rel.max(st.defect_rel);
        input += st.electric_j;
        port += st.electric_j - st.wall_j - st.generator_loss_j - st.steam_out_j;
        t += dt;
    }
    let load_door_open_s = if mode == OvenMode::Steam {
        spec.steam
            .and_then(|g| g.losses)
            .map_or(0.0, |l| l.load_door_open_s)
    } else {
        0.0
    };
    if load_door_open_s > 0.0 {
        let mut rem = load_door_open_s;
        while rem > 1.0e-9 {
            let sub = dt.min(rem);
            let st = oven.step_door_open(mode, sub, room_k, test.room_rh)?;
            run.max_step_defect_rel = run.max_step_defect_rel.max(st.defect_rel);
            port -= st.wall_j + st.door_j + st.steam_out_j;
            run.door_loss_j += st.door_j + st.steam_out_j;
            run.water_out_kg[1] += st.leaked_kg;
            run.water_out_kg[4] += st.held_change_kg;
            run.cavity_low_k = run.cavity_low_k.min(oven.cavity_k());
            t += sub;
            rem -= sub;
        }
    }
    let load_kg = test.piece_kg * test.pieces as f64;
    let mut body = FoodBody::new(&test.food, test.food_t0_k, load_kg)?;
    let h_override = spec.food_h_w_m2_k;
    let liner_area_m2 = spec.cavity_liner_area_m2();
    let pans_c = test.pans_kg * test.pans_cp_j_kg_k;
    let mut pans_k = room_k;
    let placed = t;
    loop {
        let cooked = t - placed;
        if cooked > test.max_cook_s {
            return Err(format!(
                "the load's centre reached {:.2} K of {:.2} K in {cooked:.0} s",
                body.core_k(),
                test.done_k
            ));
        }
        let cavity_k = oven.cavity_k();
        let (surface, pan_h) = if let Some(split) = spec.food_face_split {
            let coeffs = oven_food_face_coefficients(
                split,
                test.food.geometry,
                cavity_k,
                body.surface_k(),
                body.outer_area_m2(),
                liner_area_m2,
                p_pa,
            )?;
            let surf = match mode {
                // Separate convective film (heat + Chilton-Colburn vapour transfer) from
                // two-surface finite-area gray radiation (sensible heat only).
                OvenMode::Convection => Surface::AirWithRadiation {
                    t_k: cavity_k,
                    rh: (test.room_rh * saturation_vapor_pressure_water_pa(room_k)
                        / saturation_vapor_pressure_water_pa(cavity_k))
                    .min(1.0),
                    h_conv_w_m2_k: coeffs.h_conv_w_m2_k,
                    h_rad_w_m2_k: coeffs.h_rad_w_m2_k,
                },
                // Convective-only mass transfer coefficient for steam condensation.
                OvenMode::Steam => Surface::Steam {
                    t_k: cavity_k,
                    h_w_m2_k: coeffs.h_conv_w_m2_k,
                },
            };
            (surf, coeffs.h_total_w_m2_k)
        } else {
            let surf = match mode {
                // The vent keeps the cavity air at the room's vapour pressure (the food solver's own
                // saturation curve, so its face sees exactly that).
                OvenMode::Convection => Surface::Air {
                    t_k: cavity_k,
                    rh: (test.room_rh * saturation_vapor_pressure_water_pa(room_k)
                        / saturation_vapor_pressure_water_pa(cavity_k))
                    .min(1.0),
                    h_w_m2_k: h_override,
                },
                OvenMode::Steam => Surface::Steam {
                    t_k: cavity_k,
                    h_w_m2_k: h_override,
                },
            };
            (surf, h_override)
        };
        let fs = body.step(dt, Boundary::all(surface, p_pa), cx)?;
        run.max_food_enthalpy_defect = run.max_food_enthalpy_defect.max(fs.enthalpy_defect);
        run.food_gas_out_kg += fs.gas_out_kg;
        let condensed = match mode {
            OvenMode::Convection => 0.0,
            OvenMode::Steam => -fs.water_out_kg,
        };
        let pans_j = if pans_c > 0.0 {
            // Exact exchange of a lumped node with a fixed-temperature cavity over the step.
            let tau = pans_c / (pan_h * test.pans_m2).max(f64::MIN_POSITIVE);
            let next = cavity_k + (pans_k - cavity_k) * (-dt / tau).exp();
            let j = pans_c * (next - pans_k);
            pans_k = next;
            j
        } else {
            0.0
        };
        let st = oven.step(
            mode,
            dt,
            test.setpoint_k,
            room_k,
            fs.heat_in_j,
            condensed,
            pans_j,
            false,
        )?;
        run.max_step_defect_rel = run.max_step_defect_rel.max(st.defect_rel);
        input += st.electric_j;
        port += st.electric_j
            - st.wall_j
            - st.generator_loss_j
            - st.food_j
            - st.pans_j
            - st.steam_out_j;
        run.cook_electric_j += st.electric_j;
        run.generator_loss_j += st.generator_loss_j;
        run.food_j += st.food_j;
        run.pans_j += st.pans_j;
        run.water_in_kg += st.water_in_kg;
        run.quench_water_kg += st.quench_water_kg;
        if st.drained_kg < -1.0e-12 {
            run.negative_drained_steps += 1;
        }
        for (slot, v) in run.water_out_kg.iter_mut().zip([
            st.food_condensed_kg,
            st.leaked_kg,
            st.vented_kg,
            st.drained_kg,
            st.held_change_kg,
        ]) {
            *slot += v;
        }
        t += dt;
        run.cavity_low_k = run.cavity_low_k.min(oven.cavity_k());
        if body.core_k() >= test.done_k {
            break;
        }
    }
    run.cook_s = t - placed;
    run.food_mass_change = -body.mass_loss_fraction();
    let out_kg: f64 = run.water_out_kg.iter().sum();
    run.water_residual_rel = if run.water_in_kg > 0.0 {
        (run.water_in_kg - out_kg).abs() / run.water_in_kg
    } else {
        out_kg.abs()
    };
    run.energy_residual_rel =
        ((oven.stored_energy_j(mode)? - e_start) - port).abs() / input.max(f64::MIN_POSITIVE);
    Ok(run)
}

// ---------------------------------------------------------------------------------------------
// The operating day (F0.3)
// ---------------------------------------------------------------------------------------------

/// A food load dropped into a fryer's oil. Its oil-side coefficient is not an input: the fryer
/// computes it every step from its vat and the food's own steam ([`FryerRun::step`]).
#[derive(Debug, Clone, PartialEq)]
pub struct FoodLoad {
    /// Time the load goes in, from the start of the day [s].
    pub at_s: f64,
    /// How long it stays in [s].
    pub duration_s: f64,
    /// Basket it goes into.
    pub basket: usize,
    /// The food: one representative piece, scaled to the load's mass.
    pub food: FoodSpec,
    /// Mass of the load [kg].
    pub mass_kg: f64,
    /// Food temperature when it goes in [K].
    pub t0_k: f64,
}

/// What an appliance does over a day.
#[derive(Debug, Clone, PartialEq)]
pub struct OperatingDay {
    /// Length of the day simulated [s].
    pub horizon_s: f64,
    /// Step [s].
    pub step_s: f64,
    /// Room air temperature [K].
    pub room_k: f64,
    /// Site pressure [Pa].
    pub p_pa: f64,
    /// Intervals `(on_s, off_s)` the appliance is switched on, in order.
    pub on: Vec<(f64, f64)>,
    /// Setpoint schedule `(from_s, setpoint_k)`, piecewise constant (setback); empty = the
    /// appliance's own setpoint (fryer) or the boil (hob) all day.
    pub setpoints: Vec<(f64, f64)>,
    /// Burner or hob setting schedule `(from_s, fraction of full input)`; empty = full input
    /// while on. Fryers ignore it (their thermostat decides).
    pub settings: Vec<(f64, f64)>,
    /// Food loads (fryers, ovens, griddles).
    pub loads: Vec<FoodLoad>,
    /// Door openings `(at_s, for_s)`, in order and apart (holding cabinets); empty for every
    /// other appliance.
    pub door_openings: Vec<(f64, f64)>,
    /// Intervals `(from_s, to_s)`, in order and apart, an oven runs on its steam generator alone
    /// while switched on; convection otherwise. Empty for every other appliance.
    pub steam: Vec<(f64, f64)>,
    /// A kettle's batches or a dish booster's draws, in order and apart. Empty for every other
    /// appliance.
    pub water: Vec<WaterUse>,
}

/// A lidded pot of water.
#[derive(Debug, Clone, PartialEq)]
pub struct PotSpec {
    /// Water [kg].
    pub water_kg: f64,
    /// Pot [kg].
    pub vessel_kg: f64,
    /// Pot specific heat [J/(kg K)].
    pub vessel_cp: f64,
    /// Pot diameter [m].
    pub diameter_m: f64,
    /// Pot height [m].
    pub height_m: f64,
    /// Wall and lid emissivity.
    pub emissivity: f64,
}

/// The appliance an [`OperatingDay`] runs.
#[derive(Debug, Clone, PartialEq)]
pub enum DayAppliance {
    /// Electric open fryer with an on/off thermostat.
    Fryer(FryerSpec),
    /// Gas burner under a lidded pot of water, fired at the day's settings.
    GasHob {
        /// Full input, higher heating value [W].
        input_hhv_w: f64,
        /// Standing pilot, higher heating value [W] (burns all day, on or off).
        pilot_hhv_w: f64,
        /// The pot on the burner.
        pot: PotSpec,
        /// Burner head and fuel (open top on natural gas unless the request names another).
        burner: HobBurner,
    },
    /// Induction hob under a lidded pot of water, holding the setpoint by proportional power.
    InductionHob {
        /// Full commanded input [W].
        input_w: f64,
        /// Supply voltage [V].
        supply_v: f64,
        /// Proportional band [K] below the setpoint over which power falls from full to zero.
        band_k: f64,
        /// The pot on the hob.
        pot: PotSpec,
        /// The pot's base over the coil (tri-ply at the pot's diameter unless the request names
        /// another).
        pan: PanBase,
    },
    /// Electric convection or combination oven: the [`Oven`] model in convection mode, its
    /// thermostat at the day's set point, food loads on its racks in the fan-stirred cavity air;
    /// a combination oven runs on its steam generator alone inside the day's steam intervals.
    Oven {
        /// The calibrated oven (a combination oven's generator runs only in steam intervals).
        spec: OvenSpec,
        /// Set point when the day gives none [K].
        setpoint_k: f64,
        /// Full-size pans the cavity holds (where it sits for the grade-envelope label).
        pan_capacity: f64,
        /// Relative humidity of the kitchen air, which the vent keeps in the cavity air at the
        /// kitchen's vapour pressure.
        room_rh: f64,
    },
    /// Electric griddle: the [`Griddle`] model, a thermostat per zone at the day's set point,
    /// food loads of one-sided slabs spread over its zones.
    Griddle {
        /// The calibrated griddle.
        spec: GriddleSpec,
        /// Set point when the day gives none [K].
        setpoint_k: f64,
        /// Contact conductance between the plate and the food [W/(m^2 K)].
        contact_w_m2_k: f64,
        /// Relative humidity of the kitchen air over the plate.
        room_rh: f64,
    },
    /// Electric hot-food holding cabinet: the [`HoldingCabinet`] model, its thermostat at the
    /// day's set point, its doors opened as the day schedules.
    Cabinet {
        /// The calibrated cabinet.
        spec: CabinetSpec,
        /// Set point when the day gives none [K].
        setpoint_k: f64,
        /// Relative humidity the humidity pan holds while its water lasts; `None` for a dry
        /// cabinet.
        rh_set: Option<f64>,
        /// Relative humidity of the kitchen air.
        room_rh: f64,
    },
    /// Electric boiling kettle, its batches of water the day's.
    Kettle {
        /// The kettle.
        spec: KettleSpec,
        /// Water temperature it heats to and holds when the day gives none [K].
        setpoint_k: f64,
        /// Relative humidity of the kitchen air over an open kettle.
        room_rh: f64,
    },
    /// Dish machine's booster heater, its rinse draws the day's water uses.
    Booster {
        /// The booster.
        spec: BoosterSpec,
        /// Tank temperature when the day gives none [K].
        setpoint_k: f64,
    },
    /// Electric strip lamp over a pass shelf, its food loads one-sided slabs on plates.
    HeatLamp {
        /// The lamp and its shelf.
        spec: StripLampSpec,
        /// Relative humidity of the kitchen air over the food.
        room_rh: f64,
    },
    /// Sous vide water bath under a circulator, its food loads sealed bags in the water.
    WaterBath {
        /// The tub, its water and its circulator.
        spec: WaterBathSpec,
        /// Water temperature it holds when the day gives none [K].
        setpoint_k: f64,
        /// Relative humidity of the kitchen air over open water.
        room_rh: f64,
    },
    /// Toaster, pop-up or conveyor, its food loads slices heated on both faces.
    Toaster {
        /// The toaster.
        spec: ToasterSpec,
        /// Relative humidity of the kitchen air.
        room_rh: f64,
    },
    /// Air fryer: a small [`Oven`] with a fast fan, its food loads in the basket.
    AirFryer {
        /// The fryer.
        spec: AirFryerSpec,
        /// Air temperature it holds when the day gives none [K].
        setpoint_k: f64,
        /// Relative humidity of the kitchen air it draws in.
        room_rh: f64,
    },
    /// Microwave oven, its food loads on its shelf or turntable.
    Microwave {
        /// The oven.
        spec: MicrowaveOvenSpec,
        /// Relative humidity of the kitchen air blown through it.
        room_rh: f64,
    },
}

impl DayAppliance {
    /// Label a completed operating day. F1361 specifies the total food dropped
    /// together into one vat, including both baskets. Use the actual drop times
    /// on the solver clock, not the sum of a day's food or a per-basket mean.
    pub(crate) fn day_basis(&self, family: &str, day: &OperatingDay, trace: &DayTrace) -> String {
        let point = self.day_envelope_point(day, Some(trace));
        let Self::Fryer(spec) = self else {
            return basis_at("appliance-day", family, &point);
        };
        let drops: Vec<_> = trace
            .events
            .iter()
            .filter_map(|event| match event {
                DayEvent::LoadIn { at_s, load } => Some((*at_s, &day.loads[*load])),
                _ => None,
            })
            .collect();
        if drops.is_empty() {
            // An idle day can still carry the preheat and idle references.
            return basis_at("appliance-day", family, &point.axis("load_over_oil", 0.0));
        }
        let oil_kg = spec.active_oil_kg + spec.coldzone_oil_kg;
        let batches: Vec<_> = drops
            .chunk_by(|a, b| a.0 == b.0)
            .map(|batch| {
                let kg: f64 = batch.iter().map(|(_, load)| load.mass_kg).sum();
                let frozen_fries = batch.iter().all(|(_, load)| {
                    let card = &load.food.card;
                    card.id == "potato-fry-shoestring-frozen"
                        && card.get("proximate", "t_f_k").is_ok_and(|t| load.t0_k < t)
                });
                let food = if frozen_fries {
                    "frozen french fries"
                } else {
                    "other"
                };
                point
                    .clone()
                    .axis("load_over_oil", kg / oil_kg)
                    .category("food", food)
            })
            .collect();
        basis_at_all("appliance-day", family, &batches)
    }

    /// Where one unit of this appliance sits for the grade-envelope label
    /// (frankensim-jm0o9.2.5).
    #[must_use]
    pub fn envelope_point(&self) -> EnvelopePoint {
        match self {
            Self::Fryer(spec) => fryer_envelope_point(spec),
            Self::GasHob {
                input_hhv_w,
                pot,
                burner,
                ..
            } => gas_hob_envelope_point(*burner, *input_hhv_w, pot),
            Self::InductionHob {
                input_w, pot, pan, ..
            } => induction_envelope_point(*input_w, pot, *pan),
            Self::Oven {
                spec, pan_capacity, ..
            } => oven_envelope_point(spec, *pan_capacity),
            Self::Griddle {
                spec, setpoint_k, ..
            } => griddle_envelope_point(spec, *setpoint_k),
            Self::Cabinet { spec, rh_set, .. } => cabinet_envelope_point(spec, *rh_set),
            // No measured reference covers these, so no axis places them in an envelope.
            Self::Kettle { .. }
            | Self::Booster { .. }
            | Self::HeatLamp { .. }
            | Self::WaterBath { .. }
            | Self::Toaster { .. }
            | Self::AirFryer { .. }
            | Self::Microwave { .. } => EnvelopePoint::default(),
        }
    }

    /// [`Self::envelope_point`] on `day`, whose run is `trace` when it has run: a griddle's also
    /// names the food its loads are ([`griddle_food`]), which the F1275 envelope requires (a day
    /// with no loads names none); a cabinet's also gives its day's mean draw while held over its
    /// input ([`DayTrace::held_mean_w`]), the F2140 envelopes' `holding_draw_fraction` (a day it
    /// was never held, or not yet run, gives none); an oven with steam intervals is at the steam
    /// mode when every switch-on interval lies inside one, else at neither tested mode.
    #[must_use]
    pub fn day_envelope_point(
        &self,
        day: &OperatingDay,
        trace: Option<&DayTrace>,
    ) -> EnvelopePoint {
        let point = self.envelope_point();
        match self {
            // A day wholly on the steam generator is at the steam mode; one that switches is at
            // neither tested mode.
            Self::Oven { .. } if !day.steam.is_empty() => {
                let all_steam = !day.on.is_empty()
                    && day
                        .on
                        .iter()
                        .all(|&(a, b)| day.steam.iter().any(|&(c, d)| c <= a && b <= d));
                point.category(
                    "mode",
                    if all_steam {
                        "steam"
                    } else {
                        "convection and steam"
                    },
                )
            }
            Self::Griddle { .. } => match griddle_food(&day.loads) {
                Some(food) => point.category("food", &food),
                None => point,
            },
            Self::Cabinet { spec, .. } => {
                let input_w = spec.element_w + spec.humidity_w;
                match trace.and_then(DayTrace::held_mean_w) {
                    Some(draw_w) if input_w > 0.0 => {
                        point.axis("holding_draw_fraction", draw_w / input_w)
                    }
                    _ => point,
                }
            }
            _ => point,
        }
    }
}

/// An event in a day.
#[derive(Debug, Clone, PartialEq)]
pub enum DayEvent {
    /// The appliance switched on.
    SwitchedOn {
        /// Time [s].
        at_s: f64,
    },
    /// The medium reached the ready band after a switch-on.
    Ready {
        /// Time [s].
        at_s: f64,
        /// Seconds from the switch-on.
        preheat_s: f64,
    },
    /// A food load went in, a kettle was filled or a booster's draw began.
    LoadIn {
        /// Time [s].
        at_s: f64,
        /// Index into the day's loads (a kettle's or a booster's: into its water).
        load: usize,
    },
    /// A food load came out, a kettle was emptied or a booster's draw ended.
    LoadOut {
        /// Time [s].
        at_s: f64,
        /// Index into the day's loads (a kettle's or a booster's: into its water).
        load: usize,
        /// Centre temperature when it came out [K]; the water's in a kettle, the draw's mean out
        /// of a booster.
        core_k: f64,
        /// Water lost over water at the start.
        water_loss_fraction: f64,
        /// Dry crust depth [mm].
        crust_mm: f64,
    },
    /// The medium recovered to the ready band after a load went in.
    Recovered {
        /// Time [s].
        at_s: f64,
        /// Index of the load it recovered from.
        load: usize,
        /// Seconds from the load going in.
        recovery_s: f64,
        /// Lowest medium temperature while recovering [K].
        low_k: f64,
    },
    /// The centre of a load in a water bath came within half a kelvin of the bath's set point.
    Through {
        /// Time [s].
        at_s: f64,
        /// Index into the day's loads.
        load: usize,
        /// Seconds from the load going in.
        after_s: f64,
    },
    /// What a microwave oven did to a load, as it comes out ([`DayEvent::LoadOut`] follows).
    Heated {
        /// Time [s].
        at_s: f64,
        /// Index into the day's loads.
        load: usize,
        /// Mean temperature of the load [K].
        mean_k: f64,
        /// Its coldest cell [K]; `None` for a load whose spots are not computed.
        coldest_k: Option<f64>,
        /// Its hottest cell [K]; `None` likewise, and once part of the load has boiled dry.
        hottest_k: Option<f64>,
        /// Seconds from going in until part of it had boiled dry; `None` when none had, or its spots
        /// are not computed. How hot a dry part gets, and whether it burns, is not computed.
        dry_after_s: Option<f64>,
        /// Microwaves it took [J].
        absorbed_j: f64,
        /// Seconds from going in until its coldest cell reached [`REHEATED_K`]; `None` when it did
        /// not, or its spots are not computed.
        safe_after_s: Option<f64>,
    },
    /// The appliance switched off.
    SwitchedOff {
        /// Time [s].
        at_s: f64,
    },
}

/// Energy totals of a day.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DayTotals {
    /// Electricity at the meter [kWh].
    pub electric_kwh: f64,
    /// Gas, higher heating value [therm].
    pub gas_therm: f64,
    /// Gas burned while switched off (standing pilots) [therm].
    pub standby_gas_therm: f64,
    /// Energy (electric plus gas, kWh) from switch-on to ready.
    pub preheat_kwh: f64,
    /// Energy while ready with no food in and not recovering.
    pub idle_kwh: f64,
    /// Energy while food is in or the medium is recovering from a load.
    pub cooking_kwh: f64,
    /// Energy while switched off.
    pub standby_kwh: f64,
    /// Heat into food or the pot's water [kWh].
    pub food_kwh: f64,
    /// Flue products' share of fired gas (fired HHV less the heat into the pot) [kWh].
    pub flue_kwh: f64,
    /// Heat given to the kitchen (surface losses, flue, pilot, steam, coil losses) [kWh].
    pub room_heat_kwh: f64,
    /// Seconds ready with nothing in and not recovering.
    pub idle_s: f64,
    /// Thermostat or burner on-transitions.
    pub cycles: usize,
    /// Largest relative first-law defect of a committed step.
    pub max_step_defect_rel: f64,
    /// `|stored-energy change - port energy| / energy in` over the whole day.
    pub energy_residual_rel: f64,
    /// `|stored-mass change - port mass| / starting mass` of the fryer vat over the whole day;
    /// `None` on a range top, whose pot is not a mass-audited component.
    pub mass_residual_rel: Option<f64>,
    /// Water boiled off a pot, or evaporated and boiled off a kettle [kg].
    pub boiled_off_kg: f64,
    /// Supply water a combination oven's steam generator boiled, the fill of its cavity at each
    /// switch into steam included [kg].
    pub steam_water_kg: f64,
    /// Water the food gave off [kg] (negative when steam condensed on it).
    pub food_water_out_kg: f64,
    /// Total oil removed by food, including the surface film [kg].
    pub oil_uptake_kg: f64,
    /// The part of `oil_uptake_kg` still on the surface after draining [kg].
    pub oil_film_kg: f64,
    /// Total polar materials of a fryer's oil at the end of the day, from fresh oil at its start
    /// [%]: the vat's thermo-oxidative and polymerisation aging at every step's oil temperature.
    /// `None` on a range top.
    pub oil_tpm_pct: Option<f64>,
    /// Free fatty acids the day added to a fryer's oil, from fresh oil at its start [percentage
    /// points of the vat's lipid]: the vat's hydrolysis of its oil by the frying steam
    /// (frankensim-jm0o9.2.9). The change, not the level: the vessel's fresh fill puts the card's
    /// fresh FFA in the fry-zone oil alone, so its level over the whole vat's lipid starts below
    /// the card's value. `None` on a range top.
    pub oil_ffa_gain_pct: Option<f64>,
    /// What a gas hob's burners put into the kitchen or its hood over the day: the main burner
    /// from its equilibrium flame at every firing step, and the standing pilot's carbon dioxide
    /// and water from its fuel burned to completion, on or off. `None` off a gas hob.
    pub burner_exhaust: Option<BurnerExhaust>,
}

/// A gas burner's exhaust over a day: the masses it put out.
///
/// Carbon monoxide is not booked. The operating point's exhaust is the equilibrium at the
/// post-pan exhaust temperature, which holds essentially none (under 0.05 ppm for every burner
/// head and fuel), while a range burner's carbon monoxide is formed in its rich inner cone and
/// frozen in as the gases cool: crates/fs-cli/tests/kitchen_burner_co.rs prints that cone's CO
/// beside the exhaust's. A carbon monoxide output needs that quench modelled first.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BurnerExhaust {
    /// The main burner's exhaust [kg]. A pilot's air, and so its exhaust's mass, is not
    /// modelled.
    pub exhaust_kg: f64,
    /// Carbon dioxide, main burner and pilot [kg].
    pub co2_kg: f64,
    /// Water vapour formed by combustion, main burner and pilot [kg].
    pub h2o_kg: f64,
}

impl BurnerExhaust {
    /// Book `dt` seconds of the operating point `op`.
    fn add(&mut self, op: &GasOperatingPoint, dt: f64) {
        let kg = op.exhaust_kg_s * dt;
        let y = &op.exhaust_mass_fractions;
        self.exhaust_kg += kg;
        self.co2_kg += kg * y[SLOT_CO2];
        // The exhaust's water is all combustion water: the burner draws dry air.
        self.h2o_kg += kg * y[SLOT_H2O];
    }

    /// Book `dt` seconds of a standing pilot burning `pilot_hhv_w` (HHV) of `hob`'s fuel to
    /// completion: its carbon dioxide and water follow from the fuel alone, whatever its air.
    fn add_pilot(&mut self, hob: &GasHob, pilot_hhv_w: f64, dt: f64) {
        let fuel_kg = pilot_hhv_w * dt / (hob.lhv_j_kg * hob.hhv_over_lhv);
        let fuel_y = hob.burner.fuel.mass_fractions();
        self.co2_kg += fuel_kg * HobBurner::carbon_dioxide_per_fuel_kg(&fuel_y);
        self.h2o_kg += fuel_kg * HobBurner::water_per_fuel_kg(&fuel_y);
    }
}

/// A computed day.
#[derive(Debug, Clone, PartialEq)]
pub struct DayTrace {
    /// Time at the end of each step [s].
    pub t_s: Vec<f64>,
    /// Mean electric power over each step [W].
    pub electric_w: Vec<f64>,
    /// Mean gas input over each step, HHV [W].
    pub gas_w: Vec<f64>,
    /// Medium temperature at the end of each step [K]: fry-zone oil, pot water, oven cavity air,
    /// a griddle's coolest zone-centre surface.
    pub medium_k: Vec<f64>,
    /// Mean heat given to the kitchen over each step [W].
    pub room_heat_w: Vec<f64>,
    /// The sensible heat of `room_heat_w` carried off by the air over the appliance [W]: surface
    /// convection, flue gas, pilots and coil losses. It drives the plume a hood must capture.
    pub plume_w: Vec<f64>,
    /// The part of `room_heat_w` that leaves hot surfaces as radiation [W]; no hood captures it.
    pub radiant_w: Vec<f64>,
    /// Water vapour released into the kitchen air over each step [kg/s]: steam from frying food,
    /// a pot's boil-off, the water an oven's food gives off, which its vent carries out, and the
    /// steam off a griddle's food. On a hob, an oven and a griddle,
    /// `room_heat_w = plume_w + radiant_w + vapour_kg_s * h_fg` (the vapour's latent heat is room
    /// heat); on a fryer `room_heat_w = plume_w + radiant_w` and the frying steam's heat is
    /// counted in the food's.
    pub vapour_kg_s: Vec<f64>,
    /// Where the appliance was in its day over each step.
    pub phase: Vec<DayPhase>,
    /// Events in time order.
    pub events: Vec<DayEvent>,
    /// Totals.
    pub totals: DayTotals,
}

impl DayTrace {
    fn new() -> Self {
        Self {
            t_s: Vec::new(),
            electric_w: Vec::new(),
            gas_w: Vec::new(),
            medium_k: Vec::new(),
            room_heat_w: Vec::new(),
            plume_w: Vec::new(),
            radiant_w: Vec::new(),
            vapour_kg_s: Vec::new(),
            phase: Vec::new(),
            events: Vec::new(),
            totals: DayTotals::default(),
        }
    }

    /// Mean of `series` (one value per step) over `[t0, t1)`, partial steps weighted.
    #[must_use]
    pub fn mean_over(&self, series: &[f64], t0: f64, t1: f64) -> f64 {
        let (mut acc, mut span, mut start) = (0.0, 0.0, 0.0);
        for (i, &end) in self.t_s.iter().enumerate() {
            let (a, b) = (f64::max(start, t0), f64::min(end, t1));
            if b > a {
                acc += series[i] * (b - a);
                span += b - a;
            }
            start = end;
        }
        if span > 0.0 { acc / span } else { 0.0 }
    }

    /// The whole thermostat or burner cycles of `series` (one input value per step) that start
    /// in `[t0, t1]`: `(start, end, cycles)`, from the first on-switch at or after `t0` to the
    /// last on-switch at or before `t1`. A mean over that window has no partial cycle at either
    /// end. `None` with fewer than two on-switches in the span.
    #[must_use]
    pub fn whole_cycles(&self, series: &[f64], t0: f64, t1: f64) -> Option<(f64, f64, usize)> {
        let mut on_at = Vec::new();
        let mut start = 0.0;
        for (i, &end) in self.t_s.iter().enumerate() {
            let was_off = i == 0 || series[i - 1] <= 0.0;
            if series[i] > 0.0 && was_off && start >= t0 && start <= t1 {
                on_at.push(start);
            }
            start = end;
        }
        match (on_at.first(), on_at.last()) {
            (Some(&a), Some(&b)) if on_at.len() >= 2 => Some((a, b, on_at.len() - 1)),
            _ => None,
        }
    }

    /// Recovery events.
    pub fn recoveries(&self) -> impl Iterator<Item = (usize, f64, f64)> + '_ {
        self.events.iter().filter_map(|e| match *e {
            DayEvent::Recovered {
                load,
                recovery_s,
                low_k,
                ..
            } => Some((load, recovery_s, low_k)),
            _ => None,
        })
    }

    /// Preheat durations, one per switch-on that reached ready.
    pub fn preheats(&self) -> impl Iterator<Item = f64> + '_ {
        self.events.iter().filter_map(|e| match *e {
            DayEvent::Ready { preheat_s, .. } => Some(preheat_s),
            _ => None,
        })
    }

    /// Mean electric power over the steps the appliance was held ready (idle or in use) [W];
    /// `None` when it never was.
    #[must_use]
    pub fn held_mean_w(&self) -> Option<f64> {
        let (mut j, mut s, mut start) = (0.0, 0.0, 0.0);
        for (i, &end) in self.t_s.iter().enumerate() {
            if matches!(self.phase[i], DayPhase::Idle | DayPhase::Cooking) {
                j += self.electric_w[i] * (end - start);
                s += end - start;
            }
            start = end;
        }
        (s > 0.0).then(|| j / s)
    }
}

fn piecewise(schedule: &[(f64, f64)], t_s: f64, default: f64) -> f64 {
    let mut value = default;
    for &(from, v) in schedule {
        if t_s >= from {
            value = v;
        }
    }
    value
}

fn validate_day(day: &OperatingDay) -> ApplianceResult<()> {
    if !(day.horizon_s.is_finite() && day.horizon_s > 0.0 && day.horizon_s <= 7.0 * 86_400.0) {
        return Err(format!(
            "day horizon must lie in (0, 7 days], got {} s",
            day.horizon_s
        ));
    }
    if !(day.step_s.is_finite() && day.step_s > 0.0 && day.step_s <= 60.0) {
        return Err(format!(
            "day step must lie in (0, 60] s, got {} s",
            day.step_s
        ));
    }
    if !(day.room_k.is_finite() && day.room_k > 250.0 && day.room_k < 330.0) {
        return Err(format!(
            "room temperature {} K is not a kitchen's",
            day.room_k
        ));
    }
    if !(day.p_pa.is_finite() && day.p_pa > 50_000.0 && day.p_pa < 110_000.0) {
        return Err(format!("site pressure {} Pa is out of range", day.p_pa));
    }
    for &(a, b) in &day.on {
        if !(a.is_finite() && b.is_finite() && a >= 0.0 && b > a) {
            return Err(format!("switch-on interval ({a}, {b}) must be increasing"));
        }
    }
    if day.on.windows(2).any(|w| w[1].0 < w[0].1) {
        return Err("switch-on intervals overlap or are out of order".to_owned());
    }
    for (i, l) in day.loads.iter().enumerate() {
        if !(l.mass_kg.is_finite() && l.mass_kg > 0.0) {
            return Err(format!("load {i}: mass must be positive"));
        }
        if !(l.at_s.is_finite() && l.at_s >= 0.0 && l.duration_s.is_finite() && l.duration_s > 0.0)
        {
            return Err(format!("load {i}: time and duration must be positive"));
        }
    }
    for &(_, u) in &day.settings {
        if !(0.0..=1.0).contains(&u) {
            return Err(format!("setting {u} is not a fraction of full input"));
        }
    }
    Ok(())
}

/// Step `appliance` through `day`.
///
/// # Errors
/// The spec or day is refused (each with its reason), a load is heavier than the oil, or a
/// component fails.
pub fn run_day(
    appliance: &DayAppliance,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    validate_day(day)?;
    if !day.door_openings.is_empty() && !matches!(appliance, DayAppliance::Cabinet { .. }) {
        return Err("door openings are scheduled for a holding cabinet's day only".to_owned());
    }
    if !day.steam.is_empty() && !matches!(appliance, DayAppliance::Oven { .. }) {
        return Err("steam intervals are scheduled for an oven's day only".to_owned());
    }
    let takes_water = matches!(
        appliance,
        DayAppliance::Kettle { .. } | DayAppliance::Booster { .. }
    );
    if !day.water.is_empty() && !takes_water {
        return Err("water is scheduled for a kettle's or a dish booster's day only".to_owned());
    }
    match appliance {
        DayAppliance::Fryer(spec) => run_fryer_day(spec, day, cx),
        DayAppliance::GasHob {
            input_hhv_w,
            pilot_hhv_w,
            pot,
            burner,
        } => run_hob_day(
            HobKind::Gas {
                input_hhv_w: *input_hhv_w,
                pilot_hhv_w: *pilot_hhv_w,
                burner: *burner,
            },
            pot,
            day,
            cx,
        ),
        DayAppliance::InductionHob {
            input_w,
            supply_v,
            band_k,
            pot,
            pan,
        } => run_hob_day(
            HobKind::Induction {
                input_w: *input_w,
                supply_v: *supply_v,
                band_k: *band_k,
                pan: *pan,
            },
            pot,
            day,
            cx,
        ),
        DayAppliance::Oven {
            spec,
            setpoint_k,
            room_rh,
            ..
        } => run_oven_day(spec, *setpoint_k, *room_rh, None, day, cx),
        DayAppliance::Griddle {
            spec,
            setpoint_k,
            contact_w_m2_k,
            room_rh,
        } => run_griddle_day(spec, *setpoint_k, *contact_w_m2_k, *room_rh, day, cx),
        DayAppliance::Cabinet {
            spec,
            setpoint_k,
            rh_set,
            room_rh,
        } => run_cabinet_day(spec, *setpoint_k, *rh_set, *room_rh, day),
        DayAppliance::Kettle {
            spec,
            setpoint_k,
            room_rh,
        } => run_kettle_day(spec, *setpoint_k, *room_rh, day, cx),
        DayAppliance::Booster { spec, setpoint_k } => run_booster_day(spec, *setpoint_k, day, cx),
        DayAppliance::HeatLamp { spec, room_rh } => run_strip_lamp_day(spec, *room_rh, day, cx),
        DayAppliance::WaterBath {
            spec,
            setpoint_k,
            room_rh,
        } => run_water_bath_day(spec, *setpoint_k, *room_rh, day, cx),
        DayAppliance::Toaster { spec, room_rh } => run_toaster_day(spec, *room_rh, day, cx),
        DayAppliance::AirFryer {
            spec,
            setpoint_k,
            room_rh,
        } => run_air_fryer_day(spec, *setpoint_k, *room_rh, day, cx),
        DayAppliance::Microwave { spec, room_rh } => run_microwave_day(spec, *room_rh, day, cx),
    }
}

/// Where the appliance is in its day over one step, for splitting energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DayPhase {
    /// Switched off (a gas pilot may still burn).
    Off,
    /// Switched on and not yet in the ready band.
    Preheat,
    /// Ready, with no food in and not recovering from a load.
    Idle,
    /// Food in, or recovering from a load.
    Cooking,
}

struct Recovery {
    load: usize,
    at_s: f64,
    low_k: f64,
}

struct Switch {
    on_at: Option<f64>,
    ready: bool,
}

impl Switch {
    /// Apply the on/off schedule at `t`, recording events. Returns whether the appliance is on.
    fn update(&mut self, day: &OperatingDay, t: f64, events: &mut Vec<DayEvent>) -> bool {
        let on = day.on.iter().any(|&(a, b)| t >= a && t < b);
        self.set(on, t, events);
        on
    }

    /// Switch on or off at `t`, recording the event when the state changes.
    fn set(&mut self, on: bool, t: f64, events: &mut Vec<DayEvent>) {
        if on && self.on_at.is_none() {
            self.on_at = Some(t);
            self.ready = false;
            events.push(DayEvent::SwitchedOn { at_s: t });
        } else if !on && self.on_at.is_some() {
            self.on_at = None;
            self.ready = false;
            events.push(DayEvent::SwitchedOff { at_s: t });
        }
    }

    fn phase(&self, busy: bool) -> DayPhase {
        match (self.on_at, self.ready, busy) {
            (None, _, _) => DayPhase::Off,
            (Some(_), false, _) => DayPhase::Preheat,
            (Some(_), true, false) => DayPhase::Idle,
            (Some(_), true, true) => DayPhase::Cooking,
        }
    }

    fn mark_ready(&mut self, t: f64, events: &mut Vec<DayEvent>) {
        if let (Some(on_at), false) = (self.on_at, self.ready) {
            self.ready = true;
            events.push(DayEvent::Ready {
                at_s: t,
                preheat_s: t - on_at,
            });
        }
    }
}

fn add_energy(totals: &mut DayTotals, phase: DayPhase, kwh: f64, dt: f64) {
    match phase {
        DayPhase::Off => totals.standby_kwh += kwh,
        DayPhase::Preheat => totals.preheat_kwh += kwh,
        DayPhase::Idle => {
            totals.idle_kwh += kwh;
            totals.idle_s += dt;
        }
        DayPhase::Cooking => totals.cooking_kwh += kwh,
    }
}

/// When a load comes out of the oil.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadEnd {
    /// At this time from the start of the run [s].
    At(f64),
    /// Once it has lost this fraction of its mass, water out less oil in: a cook to a weight-loss
    /// end point (ASTM F1361 cooks its french fries to 30 % weight loss).
    MassLoss(f64),
    /// Once its coldest point has reached this temperature [K]: a cook to a doneness end point.
    CoreAtLeast(f64),
}

/// A load in the oil.
struct InOil {
    load: usize,
    basket: usize,
    body: FoodBody,
    end: LoadEnd,
    at_s: f64,
    account: FoodAccount,
}

/// The energy and mass account of a load through immersion and draining.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FoodAccount {
    /// Load enthalpy when it went in, on the solver's formation datum [J].
    pub enthalpy_in_j: f64,
    /// Heat into the load through its faces [J].
    pub heat_in_j: f64,
    /// Enthalpy carried in by matter crossing its faces (steam leaving counts negative, oil
    /// taken up positive) [J].
    pub stream_enthalpy_in_j: f64,
    /// Water the load gave off [kg].
    pub water_out_kg: f64,
    /// Air and other gases that the load gave off [kg].
    pub gas_out_kg: f64,
    /// Oil that entered the food body, including uptake during draining [kg].
    pub oil_in_kg: f64,
    /// Residual oil on the surface after draining [kg]. It leaves the vat but stays
    /// outside the food body's mass and enthalpy balances.
    pub oil_film_kg: f64,
    /// Worst relative solver mass defect of a step.
    pub max_mass_defect: f64,
    /// Worst relative solver enthalpy defect of a step.
    pub max_enthalpy_defect: f64,
}

/// A load that came out of the oil: its food, when it went in, and its account.
pub struct Lifted {
    /// The id it went in with.
    pub load: usize,
    /// Its food now.
    pub body: FoodBody,
    /// When it went in, from the start of the run [s].
    pub in_at_s: f64,
    /// Its energy and mass account through the end of draining.
    pub account: FoodAccount,
}

impl Lifted {
    /// `|enthalpy change - heat in - stream enthalpy in| / heat in`: the food side of the first
    /// law over immersion and draining.
    #[must_use]
    pub fn energy_residual_rel(&self) -> f64 {
        let a = &self.account;
        ((self.body.enthalpy_j() - a.enthalpy_in_j) - a.heat_in_j - a.stream_enthalpy_in_j).abs()
            / a.heat_in_j.abs().max(1.0)
    }
}

/// How long a lifted basket hangs over the vat before its food goes to holding [s]: the usual
/// shake and hang. The food steps through it after the lift; the fryer's clock and the basket
/// move on at the lift, so a ticket's time does not include the hang.
pub const FRY_DRAIN_S: f64 = 20.0;

/// Coefficient over a hot, draining load in the kitchen's air [W/(m^2 K)]: natural convection
/// plus radiation.
const FRY_DRAIN_H_W_M2_K: f64 = 15.0;

/// Relative humidity of the kitchen air the draining load meets.
const FRY_DRAIN_RH: f64 = 0.5;

/// Standard gravity [m/s^2].
const G_M_S2: f64 = 9.806_65;

/// Drain a lifted load for [`FRY_DRAIN_S`] in the kitchen's air with its oil film, adding each
/// step to its account; returns the oil it drew in and the film it carries off [kg]. Frying
/// steam keeps the crust's pores above the room's pressure while the food is in the oil, so
/// little oil goes in there; once it is lifted the crust cools, its steam condenses and the
/// pores draw the film in (fs-porous's post-lift imbibition). The film gravity leaves on the
/// load after the hang goes with it too, drawn in later or eaten on the surface: a wall the
/// height of a piece draining from its top keeps a mean film `(2/3) sqrt(mu H / (rho g t))`
/// (the gravity-drainage solution for a vertical plate), at the oil card's viscosity and density
/// at the food's surface temperature and the vat's polar materials. The oil the pores draw in
/// enters the food's account at its face's ambient temperature, the room's here, a little under
/// the film's own heat (a few kJ a basket).
fn drain_lifted(
    body: &mut FoodBody,
    account: &mut FoodAccount,
    oil: &OilCardV1,
    tpm_fraction: f64,
    room_k: f64,
    p_pa: f64,
    cx: &Cx<'_>,
) -> ApplianceResult<(f64, f64)> {
    const STEPS: u32 = 20;
    let surface = Surface::Drain {
        t_k: room_k,
        rh: FRY_DRAIN_RH,
        h_w_m2_k: FRY_DRAIN_H_W_M2_K,
    };
    let mut oil_kg = 0.0;
    for _ in 0..STEPS {
        let st = body.step(
            FRY_DRAIN_S / f64::from(STEPS),
            Boundary::all(surface, p_pa),
            cx,
        )?;
        account.heat_in_j += st.heat_in_j;
        account.stream_enthalpy_in_j += st.stream_enthalpy_in_j;
        account.water_out_kg += st.water_out_kg;
        account.gas_out_kg += st.gas_out_kg;
        account.oil_in_kg += st.oil_in_kg;
        account.max_mass_defect = account.max_mass_defect.max(st.mass_defect);
        account.max_enthalpy_defect = account.max_enthalpy_defect.max(st.enthalpy_defect);
        oil_kg += st.oil_in_kg;
    }
    let t_film_k = body.surface_k();
    let mu = oil.viscosity_pa_s(t_film_k, tpm_fraction);
    let rho = oil.density_kg_m3(t_film_k);
    let film_m = (2.0 / 3.0) * (mu * body.piece_extent_m() / (rho * G_M_S2 * FRY_DRAIN_S)).sqrt();
    Ok((oil_kg, film_m * body.outer_area_m2() * rho))
}

fn vat_stored_energy_j(v: &FryerVat) -> ApplianceResult<f64> {
    v.vat()
        .stored_energy_j(&v.state)
        .map_err(|e| format!("stored energy: {e:?}"))
}

fn vat_stored_mass_kg(v: &FryerVat) -> ApplianceResult<f64> {
    v.vat()
        .stored_mass_kg(&v.state)
        .map_err(|e| format!("stored mass: {e:?}"))?
        .ok_or_else(|| "the vat must expose its mass".to_owned())
}

/// An electric fryer stepped in time by its caller: the vat, its on/off thermostat with a lagged
/// bulb, and the food in its baskets, each load a food body exchanging heat with the fry-zone oil.
///
/// [`run_day`] drives one from an [`OperatingDay`]'s fixed schedule. A caller that decides as it
/// goes drives it directly: a test procedure that drops the next load once the oil has recovered,
/// or a service whose drops wait on tickets and free baskets. Each step returns the loads that
/// came out, with their food, and [`FryerRun::finish`] closes the vat's energy and mass audit.
pub struct FryerRun {
    spec: FryerSpec,
    vat: FryerVat,
    room_k: f64,
    p_pa: f64,
    trace: DayTrace,
    switch: Switch,
    on: bool,
    sensor_k: f64,
    heater_on: bool,
    /// UL 197 450 F latching high-limit safety thermostat (`frankensim-jm0o9.3.7`).
    high_limit: HighLimitThermostat,
    high_limit_state: HighLimitState,
    recovery: Option<Recovery>,
    in_oil: Vec<InOil>,
    /// The food's in-oil steam over the last step [kg/s]: the bubbling the next step's oil-side
    /// coefficient sees (the declared one-step lag of frankensim-jm0o9.2.8).
    lagged_steam_kg_s: f64,
    /// Oil the loads lifted in the last step carried off [kg], taken out of the vat in the next.
    lifted_oil_kg: f64,
    /// The oil-side coefficient immersed food saw in the last step [W/(m^2 K)] and the
    /// superficial vapour velocity it was taken at [m/s].
    food_h: (f64, f64),
    /// The vat's free fatty acids when the run started [% of the vat's lipid].
    ffa_start_pct: f64,
    /// What the food streams put through the vat so far: water [kg], the enthalpy it carried
    /// [J], oil taken out [kg].
    streams_total: [f64; 3],
    e_start: f64,
    m_start: f64,
    port_energy_j: f64,
    port_mass_kg: f64,
    heater_j: f64,
    /// The last set point checked against the spec's limits.
    checked_setpoint_k: f64,
    t: f64,
}

impl FryerRun {
    /// A cold fryer, switched off, its oil at `room_k`.
    ///
    /// # Errors
    /// The spec is refused, or the vat cannot be built.
    pub fn new(spec: &FryerSpec, room_k: f64, p_pa: f64) -> ApplianceResult<Self> {
        Self::new_at(spec, room_k, room_k, p_pa)
    }

    /// A fryer, switched off, its oil (and the thermostat bulb) at `t0_k` in a room at `room_k`.
    ///
    /// # Errors
    /// The spec is refused, or the vat cannot be built.
    pub fn new_at(spec: &FryerSpec, room_k: f64, t0_k: f64, p_pa: f64) -> ApplianceResult<Self> {
        spec.validate()?;
        let vat = FryerVat::new(spec, t0_k)?;
        let (e_start, m_start) = (vat_stored_energy_j(&vat)?, vat_stored_mass_kg(&vat)?);
        let ffa_start_pct = 100.0 * vat.state.ffa_fraction();
        let high_limit = HighLimitThermostat::ul197_fryer_latching()
            .map_err(|e| format!("UL 197 high-limit thermostat: {e:?}"))?;
        let high_limit_state =
            HighLimitState::healthy(t0_k).map_err(|e| format!("UL 197 high-limit state: {e:?}"))?;
        Ok(Self {
            spec: spec.clone(),
            vat,
            room_k,
            p_pa,
            trace: DayTrace::new(),
            switch: Switch {
                on_at: None,
                ready: false,
            },
            on: false,
            sensor_k: t0_k,
            heater_on: false,
            high_limit,
            high_limit_state,
            recovery: None,
            in_oil: Vec::new(),
            lagged_steam_kg_s: 0.0,
            lifted_oil_kg: 0.0,
            food_h: (f64::NAN, f64::NAN),
            ffa_start_pct,
            streams_total: [0.0; 3],
            e_start,
            m_start,
            port_energy_j: 0.0,
            port_mass_kg: 0.0,
            heater_j: 0.0,
            checked_setpoint_k: spec.setpoint_k,
            t: 0.0,
        })
    }

    /// Time from the start of the run [s].
    #[must_use]
    pub const fn t_s(&self) -> f64 {
        self.t
    }

    /// Fry-zone oil temperature now [K].
    #[must_use]
    pub const fn oil_k(&self) -> f64 {
        self.vat.state.t_liq_k
    }

    /// Baskets the vat holds.
    #[must_use]
    pub const fn baskets(&self) -> usize {
        self.vat.baskets
    }

    /// Loads in the oil now.
    #[must_use]
    pub fn loads_in(&self) -> usize {
        self.in_oil.len()
    }

    /// Whether `basket` holds a load now.
    #[must_use]
    pub fn basket_busy(&self, basket: usize) -> bool {
        self.in_oil.iter().any(|f| f.basket == basket)
    }

    /// The run so far: per-step series, events and running totals (the whole-run audit is
    /// filled in by [`FryerRun::finish`]).
    #[must_use]
    pub const fn trace(&self) -> &DayTrace {
        &self.trace
    }

    /// The oil-side coefficient immersed food saw in the last step [W/(m^2 K)], with the
    /// superficial vapour velocity j_g [m/s] the vat's bubbling was taken at (`NaN` before the
    /// first step).
    #[must_use]
    pub const fn food_oil_h(&self) -> (f64, f64) {
        self.food_h
    }

    /// The vat (its oil inventory and state).
    #[must_use]
    pub const fn vat(&self) -> &FryerVat {
        &self.vat
    }

    /// Whether the UL 197 latching high-limit thermostat (`450 F / 505.37 K`) has tripped.
    #[must_use]
    pub const fn high_limit_tripped(&self) -> bool {
        self.high_limit_state.tripped
    }

    /// Manually reset the UL 197 latching high-limit thermostat once oil has cooled below the trip
    /// temperature.
    ///
    /// # Errors
    /// Oil is still at or above the UL 197 trip limit (`450 F`).
    pub fn reset_high_limit(&mut self) -> ApplianceResult<()> {
        if self.vat.state.t_liq_k >= UL197_FRYER_HIGH_LIMIT_K {
            return Err(format!(
                "cannot reset UL 197 high limit while oil is {:.1} F (>= 450.0 F)",
                k_to_f(self.vat.state.t_liq_k)
            ));
        }
        self.high_limit_state = HighLimitState::healthy(self.vat.state.t_liq_k)
            .map_err(|e| format!("UL 197 reset: {e:?}"))?;
        Ok(())
    }

    /// What the food streams have put through the vat so far: water in [kg], the enthalpy it
    /// carried [J] (janaf-298.15K-formation), oil out [kg]. Oil on a load lifted in the last
    /// step has not left yet.
    #[must_use]
    pub const fn vat_streams_total(&self) -> [f64; 3] {
        self.streams_total
    }

    /// Enthalpy of the loads in the oil now, on their solver's formation datum [J].
    #[must_use]
    pub fn loads_enthalpy_j(&self) -> f64 {
        self.in_oil.iter().map(|f| f.body.enthalpy_j()).sum()
    }

    /// Check that `l` fits this fryer: its mass and basket.
    ///
    /// # Errors
    /// The load is heavier than the oil, its basket does not exist, or its mass is not positive.
    pub fn check_load(&self, i: usize, l: &FoodLoad) -> ApplianceResult<()> {
        if !(l.mass_kg.is_finite() && l.mass_kg > 0.0) {
            return Err(format!("load {i}: mass must be positive"));
        }
        let oil_kg = self.spec.active_oil_kg + self.spec.coldzone_oil_kg;
        if l.mass_kg > oil_kg {
            return Err(format!(
                "load {i}: {} kg is heavier than the vat's {oil_kg} kg of oil",
                l.mass_kg
            ));
        }
        if l.basket >= self.vat.baskets {
            return Err(format!(
                "load {i}: basket {} does not exist (the vat has {})",
                l.basket, self.vat.baskets
            ));
        }
        Ok(())
    }

    /// Scale the vat's modelled heat loss to the room by `m` from now on (see
    /// [`FryerVat::loss_scale`]).
    pub fn set_loss_scale(&mut self, m: f64) {
        self.vat.loss_scale = m;
    }

    /// Switch the fryer on or off now.
    pub fn switch(&mut self, on: bool) {
        self.on = on;
        self.switch.set(on, self.t, &mut self.trace.events);
    }

    /// Drop `l` into its basket now; it comes out at `end`. The events report it as `load`;
    /// `l.at_s` and `l.duration_s` (a schedule's) play no part.
    ///
    /// # Errors
    /// [`FryerRun::check_load`] refuses it, the end point is not a fraction of its mass, or the
    /// food body cannot be built.
    pub fn drop_in(&mut self, load: usize, l: &FoodLoad, end: LoadEnd) -> ApplianceResult<()> {
        self.check_load(load, l)?;
        match end {
            LoadEnd::At(t) if !t.is_finite() => {
                return Err(format!("load {load}: its end time must be finite"));
            }
            LoadEnd::MassLoss(f) if !(f > 0.0 && f < 1.0) => {
                return Err(format!(
                    "load {load}: a weight-loss end point must lie in (0, 1), got {f}"
                ));
            }
            LoadEnd::CoreAtLeast(k) if !(k > l.t0_k && k < self.spec.setpoint_k) => {
                return Err(format!(
                    "load {load}: a core end point must lie between the food's {} K and the oil's \
                     {} K set point, got {k} K",
                    l.t0_k, self.spec.setpoint_k
                ));
            }
            _ => {}
        }
        let body = FoodBody::new(&l.food, l.t0_k, l.mass_kg)?;
        self.immerse(load, l.basket, body, end);
        Ok(())
    }

    /// Lower `body` into the first free basket now, whatever was done to it before; it stays
    /// until [`FryerRun::lift`] takes it out. The events report it as `load`.
    ///
    /// # Errors
    /// Every basket is taken, or the food is heavier than the oil.
    pub fn drop_body(&mut self, load: usize, body: FoodBody) -> ApplianceResult<()> {
        let basket = (0..self.baskets())
            .find(|&b| !self.basket_busy(b))
            .ok_or_else(|| format!("all {} of the fryer's baskets are taken", self.baskets()))?;
        let oil_kg = self.spec.active_oil_kg + self.spec.coldzone_oil_kg;
        let kg = body.mass_kg();
        if kg > oil_kg {
            return Err(format!(
                "{kg} kg of food is heavier than the vat's {oil_kg} kg of oil"
            ));
        }
        self.immerse(load, basket, body, LoadEnd::At(f64::INFINITY));
        Ok(())
    }

    fn immerse(&mut self, load: usize, basket: usize, body: FoodBody, end: LoadEnd) {
        let account = FoodAccount {
            enthalpy_in_j: body.enthalpy_j(),
            ..FoodAccount::default()
        };
        self.in_oil.push(InOil {
            load,
            basket,
            body,
            end,
            at_s: self.t,
            account,
        });
        self.recovery = Some(Recovery {
            load,
            at_s: self.t,
            low_k: self.vat.state.t_liq_k,
        });
        self.trace
            .events
            .push(DayEvent::LoadIn { at_s: self.t, load });
    }

    /// The food of `load` while it is in the oil.
    #[must_use]
    pub fn body(&self, load: usize) -> Option<&FoodBody> {
        self.in_oil.iter().find(|f| f.load == load).map(|f| &f.body)
    }

    /// Lift `load` out of the oil now and drain it, as [`FryerRun::step`] does with a load whose
    /// end has come; `None` when it is not in the oil.
    ///
    /// # Errors
    /// The food body fails while it drains.
    pub fn lift(&mut self, load: usize, cx: &Cx<'_>) -> ApplianceResult<Option<Lifted>> {
        self.in_oil
            .iter()
            .position(|f| f.load == load)
            .map(|k| self.lift_at(k, cx))
            .transpose()
    }

    /// Take the `k`-th load out of the oil and drain it. What it carries off leaves the vat in
    /// the next step.
    fn lift_at(&mut self, k: usize, cx: &Cx<'_>) -> ApplianceResult<Lifted> {
        let mut f = self.in_oil.remove(k);
        self.trace.events.push(DayEvent::LoadOut {
            at_s: self.t,
            load: f.load,
            core_k: f.body.core_k(),
            water_loss_fraction: f.body.water_loss_fraction(),
            crust_mm: f.body.crust_mm(),
        });
        let tpm = self.vat.tpm_pct();
        let (drawn_kg, film_kg) = drain_lifted(
            &mut f.body,
            &mut f.account,
            &self.spec.oil,
            if tpm.is_finite() { 0.01 * tpm } else { 0.0 },
            self.room_k,
            self.p_pa,
            cx,
        )?;
        f.account.oil_film_kg = film_kg;
        self.trace.totals.oil_film_kg += film_kg;
        self.trace.totals.oil_uptake_kg += drawn_kg + film_kg;
        // The film and what the drain drew in left the vat with the load.
        self.lifted_oil_kg += drawn_kg + film_kg;
        Ok(Lifted {
            load: f.load,
            body: f.body,
            in_at_s: f.at_s,
            account: f.account,
        })
    }

    /// Step `dt` with the thermostat at `setpoint_k`. Returns the loads that came out at the end
    /// of the step, each with its food and its account.
    ///
    /// # Errors
    /// The step or set point is refused, or the vat or a food body fails.
    pub fn step(&mut self, dt: f64, setpoint_k: f64, cx: &Cx<'_>) -> ApplianceResult<Vec<Lifted>> {
        if !(dt.is_finite() && dt > 0.0 && dt <= 60.0) {
            return Err(format!("fryer step must lie in (0, 60] s, got {dt} s"));
        }
        if setpoint_k.to_bits() != self.checked_setpoint_k.to_bits() {
            let mut probe = self.spec.clone();
            probe.setpoint_k = setpoint_k;
            probe.validate()?;
            self.checked_setpoint_k = setpoint_k;
        }
        let full_w = self.spec.full_input_w();
        let mut next_hl = self.high_limit_state.clone();
        let mut hl_out = [0.0; 2];
        let _ = self
            .high_limit
            .propose(
                &self.high_limit_state,
                dt,
                &[self.vat.state.t_liq_k],
                &mut next_hl,
                &mut hl_out,
                cx,
            )
            .map_err(|e| format!("UL 197 high-limit propose: {e:?}"))?;
        self.high_limit_state = next_hl;
        let hl_cut = self.high_limit_state.tripped || hl_out[0] <= 0.0;

        let half_diff = 0.5 * self.spec.thermostat_differential_k;
        if !self.on || hl_cut {
            self.heater_on = false;
        } else if self.sensor_k <= setpoint_k - half_diff {
            if !self.heater_on {
                self.trace.totals.cycles += 1;
            }
            self.heater_on = true;
        } else if self.sensor_k >= setpoint_k + half_diff {
            self.heater_on = false;
        }
        let heater_w = if self.heater_on { full_w } else { 0.0 };
        // Food takes its heat at the oil temperature at the start of the step, through the vat's
        // immersed coefficient as the food's steam of the step before agitates it
        // (frankensim-jm0o9.2.8's declared convention): j_g = steam / (rho_v A), with rho_v of
        // water vapour at the oil's temperature as the vessel computes it and A the vat's free
        // surface.
        let t_oil = self.vat.state.t_liq_k;
        let vessel = self.vat.vat();
        let rho_v = (self.p_pa * MOLAR_MASS_H2O_KG_MOL
            / (UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * t_oil))
            .max(0.05);
        let j_g = self.lagged_steam_kg_s / (rho_v * vessel.config().free_surface_area_m2);
        let h_oil = vessel.effective_immersed_htc_w_m2_k(&self.vat.state, 0.0, j_g);
        self.food_h = (h_oil, j_g);
        let oil = Surface::Oil {
            t_k: t_oil,
            h_w_m2_k: h_oil,
        };
        let mut q_food = vec![0.0; self.vat.baskets];
        let (mut food_heat_j, mut steam_kg, mut steam_j, mut oil_in_kg) = (0.0, 0.0, 0.0, 0.0);
        for f in &mut self.in_oil {
            let st = f.body.step(dt, Boundary::all(oil, self.p_pa), cx)?;
            q_food[f.basket] -= st.heat_in_j / dt;
            food_heat_j += st.heat_in_j;
            steam_kg += st.water_out_kg;
            // The food's stream enthalpy is net: the oil it took up came in from the bath on the
            // food's own oil datum; the rest is what the water carried out.
            steam_j -= st.stream_enthalpy_in_j
                - st.oil_in_kg * f.body.solver().oil_enthalpy_janaf_j_kg(t_oil);
            oil_in_kg += st.oil_in_kg;
            self.trace.totals.food_water_out_kg += st.water_out_kg;
            self.trace.totals.oil_uptake_kg += st.oil_in_kg;
            let a = &mut f.account;
            a.heat_in_j += st.heat_in_j;
            a.stream_enthalpy_in_j += st.stream_enthalpy_in_j;
            a.water_out_kg += st.water_out_kg;
            a.gas_out_kg += st.gas_out_kg;
            a.oil_in_kg += st.oil_in_kg;
            a.max_mass_defect = a.max_mass_defect.max(st.mass_defect);
            a.max_enthalpy_defect = a.max_enthalpy_defect.max(st.enthalpy_defect);
        }
        // The food's water goes into the oil, and the oil the food took (in the oil this step,
        // and on the loads lifted last step) comes out of it. Before a load steams, its net water
        // out can dip below zero by the solver's rounding (about 1e-21 kg at a frozen load's first
        // step); the oil holds no water to give it, so the vat takes none.
        let into_oil = steam_kg > 0.0;
        let streams = VatFoodStreams {
            water_kg_s: if into_oil { steam_kg / dt } else { 0.0 },
            water_enthalpy_w: if into_oil { steam_j / dt } else { 0.0 },
            oil_kg_s: (oil_in_kg + self.lifted_oil_kg) / dt,
        };
        let st = self
            .vat
            .step(dt, heater_w, &q_food, streams, self.room_k, self.p_pa, cx)?;
        if (st.dt_s - dt).abs() > 1.0e-12 {
            return Err(format!(
                "the vat shortened a day step to {} s while food was coupled at {dt} s",
                st.dt_s
            ));
        }
        self.lagged_steam_kg_s = steam_kg / dt;
        self.streams_total[0] += streams.water_kg_s * dt;
        self.streams_total[1] += streams.water_enthalpy_w * dt;
        self.streams_total[2] += streams.oil_kg_s * dt;
        self.lifted_oil_kg = 0.0;
        self.port_energy_j += st.port_energy_in_j;
        self.port_mass_kg += st.port_mass_in_kg;
        self.heater_j += heater_w * dt;
        let totals = &mut self.trace.totals;
        totals.max_step_defect_rel = totals
            .max_step_defect_rel
            .max(st.balance_defect_j.abs() / (dt * full_w));
        let phase = self
            .switch
            .phase(!self.in_oil.is_empty() || self.recovery.is_some());
        let kwh = heater_w * dt / 3.6e6;
        add_energy(totals, phase, kwh, dt);
        totals.electric_kwh += kwh;
        totals.food_kwh += food_heat_j / 3.6e6;
        totals.room_heat_kwh += st.loss_w * dt / 3.6e6;
        totals.oil_tpm_pct = Some(self.vat.tpm_pct());
        totals.oil_ffa_gain_pct = Some(100.0 * self.vat.state.ffa_fraction() - self.ffa_start_pct);
        self.t += dt;
        let t = self.t;
        // First-order sensor lag, exact over the step for a step-held oil temperature.
        self.sensor_k = st.t_liq_after_k
            + (self.sensor_k - st.t_liq_after_k) * (-dt / self.spec.sensor_tau_s).exp();
        let trace = &mut self.trace;
        trace.t_s.push(t);
        trace.electric_w.push(heater_w);
        trace.gas_w.push(0.0);
        trace.medium_k.push(st.t_liq_after_k);
        trace.room_heat_w.push(st.loss_w);
        trace.plume_w.push(st.loss_w - st.radiant_w);
        trace.radiant_w.push(st.radiant_w);
        trace.vapour_kg_s.push(steam_kg / dt);
        trace.phase.push(phase);
        if let Some(r) = &mut self.recovery {
            r.low_k = r.low_k.min(st.t_liq_after_k);
        }
        let mut out = Vec::new();
        let mut k = 0;
        while k < self.in_oil.len() {
            let done = match self.in_oil[k].end {
                LoadEnd::At(end_s) => end_s <= t + 1.0e-9,
                LoadEnd::MassLoss(f) => self.in_oil[k].body.mass_loss_fraction() >= f,
                LoadEnd::CoreAtLeast(c) => self.in_oil[k].body.coldest_k() >= c,
            };
            if done {
                out.push(self.lift_at(k, cx)?);
            } else {
                k += 1;
            }
        }
        let trace = &mut self.trace;
        let in_band = st.t_liq_after_k >= setpoint_k - half_diff;
        if in_band {
            self.switch.mark_ready(t, &mut trace.events);
        }
        if self
            .recovery
            .as_ref()
            .is_some_and(|r| self.in_oil.is_empty() && in_band && t > r.at_s)
        {
            if let Some(r) = self.recovery.take() {
                trace.events.push(DayEvent::Recovered {
                    at_s: t,
                    load: r.load,
                    recovery_s: t - r.at_s,
                    low_k: r.low_k,
                });
            }
        }
        Ok(out)
    }

    /// End the run: the trace, with the vat's energy and mass audit over the whole run.
    ///
    /// # Errors
    /// The vat cannot report its stored energy or mass.
    pub fn finish(mut self) -> ApplianceResult<DayTrace> {
        let (e_end, m_end) = (
            vat_stored_energy_j(&self.vat)?,
            vat_stored_mass_kg(&self.vat)?,
        );
        let totals = &mut self.trace.totals;
        totals.energy_residual_rel =
            ((e_end - self.e_start) - self.port_energy_j).abs() / self.heater_j.max(1.0);
        totals.mass_residual_rel =
            Some(((m_end - self.m_start) - self.port_mass_kg).abs() / self.m_start);
        Ok(self.trace)
    }
}

fn run_fryer_day(spec: &FryerSpec, day: &OperatingDay, cx: &Cx<'_>) -> ApplianceResult<DayTrace> {
    spec.validate()?;
    for &(_, sp) in &day.setpoints {
        let mut probe = spec.clone();
        probe.setpoint_k = sp;
        probe.validate()?;
    }
    let mut run = FryerRun::new(spec, day.room_k, day.p_pa)?;
    for (i, l) in day.loads.iter().enumerate() {
        run.check_load(i, l)?;
    }
    let mut order: Vec<usize> = (0..day.loads.len()).collect();
    sort_usize_by(&mut order, &mut |a, b| {
        day.loads[a].at_s.total_cmp(&day.loads[b].at_s)
    });
    let mut next_load = 0usize;
    while run.t_s() < day.horizon_s - 1.0e-9 {
        let t = run.t_s();
        let dt = day.step_s.min(day.horizon_s - t);
        run.switch(day.on.iter().any(|&(a, b)| t >= a && t < b));
        while next_load < order.len() && day.loads[order[next_load]].at_s <= t + 1.0e-9 {
            let i = order[next_load];
            let l = &day.loads[i];
            run.drop_in(i, l, LoadEnd::At(l.at_s + l.duration_s))?;
            next_load += 1;
        }
        run.step(dt, piecewise(&day.setpoints, t, spec.setpoint_k), cx)?;
    }
    run.finish()
}

#[derive(Clone, Copy)]
enum HobKind {
    Gas {
        input_hhv_w: f64,
        pilot_hhv_w: f64,
        burner: HobBurner,
    },
    Induction {
        input_w: f64,
        supply_v: f64,
        band_k: f64,
        pan: PanBase,
    },
}

#[allow(clippy::too_many_lines)]
fn run_hob_day(
    kind: HobKind,
    pot: &PotSpec,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    if !day.loads.is_empty() {
        return Err("a hob day takes no food loads; give the pot's water instead".to_owned());
    }
    for (name, v) in [
        ("water_kg", pot.water_kg),
        ("vessel_kg", pot.vessel_kg),
        ("vessel_cp", pot.vessel_cp),
        ("diameter_m", pot.diameter_m),
        ("height_m", pot.height_m),
        ("emissivity", pot.emissivity),
    ] {
        if !(v.is_finite() && v > 0.0) {
            return Err(format!("pot {name} must be finite and positive, got {v}"));
        }
    }
    let mut load = PotLoad::new(
        day.p_pa,
        pot.water_kg,
        pot.vessel_kg,
        pot.vessel_cp,
        day.room_k,
    )?;
    let (gas, mut induction, ready_band_k) = match kind {
        HobKind::Gas {
            input_hhv_w,
            burner,
            ..
        } => {
            let wetted_m = load.wetted_wall_m(pot.diameter_m, pot.height_m)?;
            (
                Some(
                    GasHob::new(burner, pot.diameter_m, input_hhv_w, day.room_k, day.p_pa)?
                        .with_wetted_wall(wetted_m)?,
                ),
                None,
                0.5,
            )
        }
        HobKind::Induction {
            supply_v,
            band_k,
            pan,
            ..
        } => {
            if !(band_k.is_finite() && band_k > 0.0) {
                return Err(format!("induction band must be positive, got {band_k} K"));
            }
            (
                None,
                Some(
                    InductionHob::new(induction_config(pan, pot.diameter_m), day.room_k, supply_v)
                        .map_err(|e| format!("{}: {e}", pan.describe()))?,
                ),
                band_k.max(0.5),
            )
        }
    };
    let h_fg = {
        let sat = If97SaturationPair::at_pressure(Pressure::new(day.p_pa))
            .map_err(|e| format!("IF97 saturation: {e:?}"))?;
        sat.vapor().specific_enthalpy().value() - sat.liquid().specific_enthalpy().value()
    };
    let mut trace = DayTrace::new();
    if gas.is_some() {
        // A gas hob that never fires still reports its (empty) exhaust.
        trace.totals.burner_exhaust = Some(BurnerExhaust::default());
    }
    let mut switch = Switch {
        on_at: None,
        ready: false,
    };
    let (mut h, mut temp) = (0.0_f64, day.room_k);
    let mut was_firing = false;
    // The last burner point, by the pot temperature and the setting it was computed at. Nothing
    // else it depends on changes over the day, and a boiling pot repeats both to the bit for
    // hours: its flame need not be solved again.
    let mut burning: Option<([u64; 2], GasOperatingPoint)> = None;
    let mut t = 0.0_f64;
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let on = switch.update(day, t, &mut trace.events);
        let setting = if on {
            piecewise(&day.settings, t, 1.0)
        } else {
            0.0
        };
        let setpoint = piecewise(&day.setpoints, t, load.t_boil_k).min(load.t_boil_k);
        let (mut elec_w, mut gas_w, mut pot_w, mut room_w) = (0.0, 0.0, 0.0, 0.0);
        match (kind, &gas, &mut induction) {
            (HobKind::Gas { pilot_hhv_w, .. }, Some(g), _) => {
                gas_w = pilot_hhv_w;
                room_w += pilot_hhv_w;
                if pilot_hhv_w > 0.0
                    && let Some(x) = trace.totals.burner_exhaust.as_mut()
                {
                    x.add_pilot(g, pilot_hhv_w, dt);
                }
                if setting > 0.0 {
                    let at = [temp.to_bits(), setting.to_bits()];
                    let op = match burning {
                        Some((was, op)) if was == at => op,
                        _ => g.operating_point(temp, setting, day.p_pa)?,
                    };
                    burning = Some((at, op));
                    let fired_hhv = op.firing_rate_lhv_w * g.hhv_over_lhv;
                    gas_w += fired_hhv;
                    pot_w = op.pan_heat_w;
                    room_w += fired_hhv - op.pan_heat_w;
                    trace.totals.flue_kwh += (fired_hhv - op.pan_heat_w) * dt / 3.6e6;
                    trace.totals.max_step_defect_rel = trace
                        .totals
                        .max_step_defect_rel
                        .max(op.enthalpy_residual_rel);
                    if let Some(x) = trace.totals.burner_exhaust.as_mut() {
                        x.add(&op, dt);
                    }
                }
                if !on {
                    trace.totals.standby_gas_therm += pilot_hhv_w * dt / THERM_J;
                }
            }
            (
                HobKind::Induction {
                    input_w,
                    band_k,
                    pan,
                    ..
                },
                _,
                Some(hob),
            ) => {
                let u = ((setpoint - temp) / band_k).clamp(0.0, 1.0) * setting;
                if u > 0.0 {
                    // A pan the coil cannot drive (pure aluminium, too small a base) trips the
                    // inverter's cutout: the day is refused, naming the pan.
                    let st = hob
                        .step(dt, temp, u * input_w, day.room_k, cx)
                        .map_err(|e| format!("{}: {e}", pan.describe()))?;
                    elec_w = st.elec_w;
                    pot_w = st.pan_w;
                    room_w += st.ambient_w;
                    let scale = (dt * st.elec_w).max(1.0);
                    trace.totals.max_step_defect_rel = trace.totals.max_step_defect_rel.max(
                        (dt * st.elec_w - (dt * (st.pan_w + st.ambient_w) + st.stored_change_j))
                            .abs()
                            / scale,
                    );
                }
            }
            _ => return Err("hob kind and component disagree".to_owned()),
        }
        let firing = pot_w > 0.0;
        if firing && !was_firing {
            trace.totals.cycles += 1;
        }
        was_firing = firing;
        let (mut below_side, mut below_lid) = (0usize, 0usize);
        let side_w = if matches!(kind, HobKind::Gas { .. }) && firing {
            0.0
        } else {
            side_loss_w(
                temp,
                day.room_k,
                pot.diameter_m,
                pot.height_m,
                pot.emissivity,
                day.p_pa,
                &mut below_side,
            )?
        };
        let loss = side_w
            + lid_loss_w(
                temp,
                day.room_k,
                pot.diameter_m,
                pot.emissivity,
                day.p_pa,
                &mut below_lid,
            )?;
        room_w += loss;
        let radiant_w = pot_radiant_w(temp, day.room_k, pot);
        let plume_w = room_w - radiant_w;
        let mut vapour_kg_s = 0.0;
        let dh = dt * (pot_w - loss);
        let h_boil = load.enthalpy_j(load.t_boil_k)?;
        if h + dh > h_boil {
            // Heat past saturation leaves as steam: the water mass falls and the pot stays at
            // the boil; the steam's latent heat goes to the kitchen (or its hood).
            let boiled = ((h + dh - h_boil) / h_fg).min(load.water_kg);
            load.water_kg -= boiled;
            trace.totals.boiled_off_kg += boiled;
            room_w += boiled * h_fg / dt;
            vapour_kg_s = boiled / dt;
            h = load.enthalpy_j(load.t_boil_k)?;
            temp = load.t_boil_k;
        } else {
            h += dh;
            temp = load.temperature_k(h, temp)?;
        }
        if load.water_kg <= 1.0e-3 * pot.water_kg {
            return Err(format!("the pot boiled dry at {:.0} s", t + dt));
        }
        let phase = switch.phase(false);
        let kwh = (elec_w + gas_w) * dt / 3.6e6;
        add_energy(&mut trace.totals, phase, kwh, dt);
        trace.totals.electric_kwh += elec_w * dt / 3.6e6;
        trace.totals.gas_therm += gas_w * dt / THERM_J;
        trace.totals.food_kwh += pot_w * dt / 3.6e6;
        trace.totals.room_heat_kwh += room_w * dt / 3.6e6;
        t += dt;
        trace.t_s.push(t);
        trace.electric_w.push(elec_w);
        trace.gas_w.push(gas_w);
        trace.medium_k.push(temp);
        trace.room_heat_w.push(room_w);
        trace.plume_w.push(plume_w);
        trace.radiant_w.push(radiant_w);
        trace.vapour_kg_s.push(vapour_kg_s);
        trace.phase.push(phase);
        if on && temp >= setpoint - ready_band_k {
            switch.mark_ready(t, &mut trace.events);
        }
    }
    Ok(trace)
}

/// A food load on an oven's racks: its index in the day, its body, and when it comes out [s].
struct OnRack {
    load: usize,
    body: FoodBody,
    out_at_s: f64,
}

/// A load's pull on an oven's cavity or a griddle's plate: the load, when it went in [s], the
/// lowest medium temperature since [K], and whether the load has drawn more than an element gives
/// (the medium fell over a step the element ran throughout).
#[derive(Clone, Copy)]
struct LoadPull {
    load: usize,
    at_s: f64,
    low_k: f64,
    dipped: bool,
}

/// What a food of `geometry` meets on the racks of an oven in `mode`, `(surface_k, cavity_k)` its
/// surface and the cavity: the vent keeps the air of convection mode at the kitchen's vapour
/// pressure `room_pv_pa`; steam mode is saturated steam. All the food in the oven has
/// `total_food_area_m2` of surface.
///
/// # Errors
/// The split of the oven's coefficient into convection and radiation refuses the state.
pub(crate) fn oven_food_surface(
    spec: &OvenSpec,
    mode: OvenMode,
    geometry: FoodGeometry,
    (surface_k, cavity_k): (f64, f64),
    total_food_area_m2: f64,
    room_pv_pa: f64,
    p_pa: f64,
) -> ApplianceResult<Surface> {
    let rh = (room_pv_pa / saturation_vapor_pressure_water_pa(cavity_k)).min(1.0);
    let Some(split) = spec.food_face_split else {
        return Ok(match mode {
            OvenMode::Convection => Surface::Air {
                t_k: cavity_k,
                rh,
                h_w_m2_k: spec.food_h_w_m2_k,
            },
            OvenMode::Steam => Surface::Steam {
                t_k: cavity_k,
                h_w_m2_k: spec.food_h_w_m2_k,
            },
        });
    };
    let coeffs = oven_food_face_coefficients(
        split,
        geometry,
        cavity_k,
        surface_k,
        total_food_area_m2,
        spec.cavity_liner_area_m2(),
        p_pa,
    )?;
    Ok(match mode {
        OvenMode::Convection => Surface::AirWithRadiation {
            t_k: cavity_k,
            rh,
            h_conv_w_m2_k: coeffs.h_conv_w_m2_k,
            h_rad_w_m2_k: coeffs.h_rad_w_m2_k,
        },
        OvenMode::Steam => Surface::Steam {
            t_k: cavity_k,
            h_w_m2_k: coeffs.h_conv_w_m2_k,
        },
    })
}

/// Step an electric convection oven through `day`, its thermostat at the day's set point (else
/// `setpoint_k`). Each food load sits on the racks from its time in for its duration, its faces
/// in the fan-stirred cavity air at the spec's coefficient and at the kitchen's vapour pressure,
/// which the vent keeps in the cavity (as [`run_oven_cook`] runs the heavy-load test); pans are
/// not modelled. Switched off, the elements never run and the cavity cools to the room.
///
/// The medium is the cavity air. The oven is ready once the cavity is inside the thermostat's
/// band (at most its differential below the set point). A load that draws more heat than the
/// elements give (the cavity falls over a step they run throughout) has recovered once the
/// cavity is back in the band; the thermostat's own cycling, which can end a step just below
/// the band with the elements off, is not a recovery. Room heat is the walls', door's and vent's loss plus
/// the latent heat of the water the food gives off, which the vent carries into the kitchen; of
/// the loss, [`OVEN_SPACE_HEAT_SHARE`] is booked radiant and the rest plume.
///
/// Outside steam mode the cavity's air holds the kitchen's vapour, as an oven with a wide vent
/// does. With `vent_m3_s` of kitchen air drawn in, it holds what the food gives off as well: the
/// moles of a cavity at the kitchen's pressure, well mixed, let out as fast as they come in.
///
/// Inside the day's steam intervals, while switched on, the oven runs on its steam generator
/// alone (frankensim-hzfis.4.8): the cavity holds the saturation temperature, and the food loads
/// see a condensing steam face at the spec's coefficient and take up condensate (as the F2861
/// steam heavy load runs them). The model's cavity gas holds saturated steam from the moment
/// steam mode starts, so the energy and supply water of that fill are booked to the generator in
/// the switch's step; at a switch out of steam the steam the cavity held vents into the kitchen.
/// In steam the room takes the walls' loss and the latent heat of the steam leaked and vented
/// into the kitchen; the drained condensate leaves down the drain. Ready and recovery read the
/// band below the saturation temperature, the generator's full input standing for the elements'.
///
/// # Errors
/// The oven, its set points or the room humidity are refused, the day carries burner settings,
/// steam intervals for an oven without a generator or out of order, or a food body or IF97
/// fails.
#[allow(clippy::too_many_lines)]
fn run_oven_day(
    spec: &OvenSpec,
    setpoint_k: f64,
    room_rh: f64,
    vent_m3_s: Option<f64>,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    if !(0.0..=1.0).contains(&room_rh) {
        return Err(format!("oven room humidity {room_rh} is not a fraction"));
    }
    for sp in std::iter::once(setpoint_k).chain(day.setpoints.iter().map(|&(_, s)| s)) {
        if !(sp.is_finite() && sp > day.room_k + spec.differential_k && sp <= 600.0) {
            return Err(format!(
                "oven set point {sp} K must lie more than the thermostat's differential above \
                 the room and at most 600 K"
            ));
        }
        spec.check_liner(sp)?;
    }
    if !day.settings.is_empty() {
        return Err("an oven day takes no burner settings: its thermostat decides".to_owned());
    }
    let generator_w = match (spec.steam, day.steam.is_empty()) {
        (Some(g), _) => g.element_w,
        (None, true) => 0.0,
        (None, false) => {
            return Err("steam intervals need an oven with a steam generator".to_owned());
        }
    };
    let mut last_end = 0.0_f64;
    for &(a, b) in &day.steam {
        if !(a.is_finite() && b.is_finite() && a >= last_end && b > a) {
            return Err(format!(
                "steam interval ({a}, {b}) must be increasing and follow the last one"
            ));
        }
        last_end = b;
    }
    let in_steam = |t: f64| day.steam.iter().any(|&(a, b)| t >= a && t < b);
    let mut oven = Oven::new(spec, day.room_k, day.p_pa)?;
    let h_fg = {
        let sat = If97SaturationPair::at_pressure(Pressure::new(day.p_pa))
            .map_err(|e| format!("IF97 saturation: {e:?}"))?;
        sat.vapor().specific_enthalpy().value() - sat.liquid().specific_enthalpy().value()
    };
    let room_pv_pa = room_rh * saturation_vapor_pressure_water_pa(day.room_k);
    let mut cavity_pv_pa = room_pv_pa;
    let mut order: Vec<usize> = (0..day.loads.len()).collect();
    sort_usize_by(&mut order, &mut |a, b| {
        day.loads[a].at_s.total_cmp(&day.loads[b].at_s)
    });
    let mut next_load = 0usize;
    let mut racks: Vec<OnRack> = Vec::new();
    let mut recovery: Option<LoadPull> = None;
    let mut trace = DayTrace::new();
    let mut switch = Switch {
        on_at: None,
        ready: false,
    };
    let e_start = oven.stored_energy_j(OvenMode::Convection)?;
    let (mut input_j, mut port_j) = (0.0_f64, 0.0_f64);
    let mut was_heating = false;
    let mut mode = OvenMode::Convection;
    let mut t = 0.0_f64;
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let on = switch.update(day, t, &mut trace.events);
        let step_mode = if on && in_steam(t) {
            OvenMode::Steam
        } else {
            OvenMode::Convection
        };
        // A switch changes what the cavity gas holds: the steam's enthalpy over supply water.
        let (mut fill_j, mut fill_kg, mut vent_j, mut vent_kg) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0);
        if step_mode != mode {
            let held_j = oven.stored_energy_j(OvenMode::Steam)?
                - oven.stored_energy_j(OvenMode::Convection)?;
            let held_kg = oven.held_steam_kg()?;
            if step_mode == OvenMode::Steam {
                (fill_j, fill_kg) = (held_j, held_kg);
            } else {
                (vent_j, vent_kg) = (held_j, held_kg);
            }
            mode = step_mode;
        }
        while next_load < order.len() && day.loads[order[next_load]].at_s <= t + 1.0e-9 {
            let i = order[next_load];
            let l = &day.loads[i];
            racks.push(OnRack {
                load: i,
                body: FoodBody::new(&l.food, l.t0_k, l.mass_kg)?,
                out_at_s: l.at_s + l.duration_s,
            });
            recovery = Some(LoadPull {
                load: i,
                at_s: t,
                low_k: oven.cavity_k(),
                dipped: false,
            });
            trace.events.push(DayEvent::LoadIn { at_s: t, load: i });
            next_load += 1;
        }
        let cavity_k = oven.cavity_k();
        let total_food_area_m2: f64 = racks.iter().map(|r| r.body.outer_area_m2()).sum();
        let (mut food_j, mut water_kg) = (0.0_f64, 0.0_f64);
        for r in &mut racks {
            let surface = oven_food_surface(
                spec,
                mode,
                day.loads[r.load].food.geometry,
                (r.body.surface_k(), cavity_k),
                total_food_area_m2,
                cavity_pv_pa,
                day.p_pa,
            )?;
            let fs = r.body.step(dt, Boundary::all(surface, day.p_pa), cx)?;
            food_j += fs.heat_in_j;
            water_kg += fs.water_out_kg;
        }
        if let Some(vent) = vent_m3_s {
            // Moles over R: held by the cavity, drawn in, and given off by the food (R_v = R / M).
            let held = day.p_pa * spec.cavity_m.iter().product::<f64>() / cavity_k;
            let drawn = day.p_pa * vent * dt / day.room_k;
            let given = water_kg * R_VAPOR_J_KG_K;
            let vapour = cavity_pv_pa / day.p_pa * held + room_pv_pa / day.p_pa * drawn + given;
            cavity_pv_pa = day.p_pa * (vapour / (held + drawn + given)).clamp(0.0, 1.0);
        }
        let setpoint = piecewise(&day.setpoints, t, setpoint_k);
        // Switched off, the thermostat never calls for heat.
        let target = if on { setpoint } else { f64::NEG_INFINITY };
        let (condensed, full_w, band_k) = match mode {
            OvenMode::Convection => (0.0, spec.element_w, setpoint),
            OvenMode::Steam => (-water_kg, generator_w, oven.saturation_k()),
        };
        let st = oven.step(mode, dt, target, day.room_k, food_j, condensed, 0.0, false)?;
        let wall_w = st.wall_j / dt;
        let (mut elec_j, mut vapour_kg_s) = match mode {
            OvenMode::Convection => {
                port_j += st.electric_j - st.wall_j - st.food_j - st.pans_j;
                (st.electric_j, water_kg / dt)
            }
            OvenMode::Steam => {
                port_j += st.electric_j
                    - st.wall_j
                    - st.generator_loss_j
                    - st.food_j
                    - st.pans_j
                    - st.steam_out_j;
                trace.totals.steam_water_kg += st.water_in_kg + st.quench_water_kg;
                (st.electric_j, (st.leaked_kg + st.vented_kg) / dt)
            }
        };
        let mut room_w = wall_w + st.generator_loss_j / dt + vapour_kg_s * h_fg;
        let radiant_w = OVEN_SPACE_HEAT_SHARE * wall_w;
        let mut plume_w = wall_w - radiant_w;
        if fill_kg > 0.0 {
            // The generator fills the cavity with the steam steam mode holds at once.
            elec_j += fill_j;
            port_j += fill_j;
            trace.totals.steam_water_kg += fill_kg;
        }
        if vent_kg > 0.0 {
            // The steam held vents into the kitchen: its latent heat as vapour, the rest plume.
            port_j -= vent_j;
            room_w += vent_j / dt;
            plume_w += (vent_j - vent_kg * h_fg) / dt;
            vapour_kg_s += vent_kg / dt;
        }
        input_j += elec_j;
        let elec_w = elec_j / dt;
        if elec_w > 0.0 && !was_heating {
            trace.totals.cycles += 1;
        }
        was_heating = elec_w > 0.0;
        let phase = switch.phase(!racks.is_empty() || recovery.is_some());
        let totals = &mut trace.totals;
        totals.max_step_defect_rel = totals.max_step_defect_rel.max(st.defect_rel);
        let kwh = elec_j / 3.6e6;
        add_energy(totals, phase, kwh, dt);
        totals.electric_kwh += kwh;
        totals.food_kwh += food_j / 3.6e6;
        totals.room_heat_kwh += room_w * dt / 3.6e6;
        totals.food_water_out_kg += water_kg;
        t += dt;
        let cavity_after = oven.cavity_k();
        // The heaters ran the whole step and the cavity still fell: the load outdraws them.
        let outdrawn = st.electric_j >= full_w * dt * (1.0 - 1.0e-12) && cavity_after < cavity_k;
        trace.t_s.push(t);
        trace.electric_w.push(elec_w);
        trace.gas_w.push(0.0);
        trace.medium_k.push(cavity_after);
        trace.room_heat_w.push(room_w);
        trace.plume_w.push(plume_w);
        trace.radiant_w.push(radiant_w);
        trace.vapour_kg_s.push(vapour_kg_s);
        trace.phase.push(phase);
        let mut k = 0;
        while k < racks.len() {
            if racks[k].out_at_s <= t + 1.0e-9 {
                let r = racks.remove(k);
                trace.events.push(DayEvent::LoadOut {
                    at_s: t,
                    load: r.load,
                    core_k: r.body.core_k(),
                    water_loss_fraction: r.body.water_loss_fraction(),
                    crust_mm: r.body.crust_mm(),
                });
            } else {
                k += 1;
            }
        }
        let in_band = on && cavity_after >= band_k - spec.differential_k;
        if in_band {
            switch.mark_ready(t, &mut trace.events);
        }
        if let Some(r) = recovery.as_mut() {
            r.low_k = r.low_k.min(cavity_after);
            r.dipped |= outdrawn;
        }
        if let Some(r) = recovery {
            if r.dipped && in_band {
                trace.events.push(DayEvent::Recovered {
                    at_s: t,
                    load: r.load,
                    recovery_s: t - r.at_s,
                    low_k: r.low_k,
                });
                recovery = None;
            } else if !r.dipped && racks.is_empty() {
                // The loads came out without ever drawing more than the elements gave.
                recovery = None;
            }
        }
    }
    let e_end = oven.stored_energy_j(mode)?;
    trace.totals.energy_residual_rel = ((e_end - e_start) - port_j).abs() / input_j.max(1.0);
    Ok(trace)
}

/// A food load on a griddle: its index in the day, one body per zone (the zone's share of its
/// pieces), one piece's face area [m^2], when it is turned and comes off [s], and whether it has
/// been turned.
struct OnPlate {
    load: usize,
    bodies: Vec<FoodBody>,
    face_m2: f64,
    turn_at_s: f64,
    out_at_s: f64,
    turned: bool,
}

/// Step an electric griddle through `day`, every zone's thermostat at the day's set point (else
/// `setpoint_k`). A food load is one-sided slabs spread evenly over the zones, as ASTM F1275
/// loads a griddle: each zone carries one food body for its share, its floor on the zone's mean
/// surface temperature through the contact conductance (a [`Surface::Griddle`] face), its top in
/// the room air (natural convection and radiation, as [`run_griddle_cook`] runs it). A load is
/// turned at half its duration and comes off at its end; the loads on the plate together must
/// leave part of every zone uncovered. Switched off, the elements never run and the plate cools.
///
/// The medium is the coolest zone-centre surface temperature, which F1275's recovery waits on.
/// The griddle is ready once every zone's thermostat bulb is inside its band (at most the
/// differential below the set point). A load that draws more heat than a zone's element gives
/// (the zone's bulb falls over a step its element runs throughout) has recovered once every bulb
/// is back in its band. Room heat is the uncovered surface's convection and radiation, the
/// chassis loss, the food tops' exchange with the room air and the latent heat of the water the
/// food gives off; its radiant part is the plate's grey radiation and the food tops' linearized
/// radiation.
///
/// # Errors
/// The griddle, its set points, the contact conductance or the room humidity are refused, the
/// day carries burner settings, a load is not a one-sided slab, the loads cover a zone, or a
/// food body or IF97 fails.
#[allow(clippy::too_many_lines)]
fn run_griddle_day(
    spec: &GriddleSpec,
    setpoint_k: f64,
    contact_w_m2_k: f64,
    room_rh: f64,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    if !(0.0..=1.0).contains(&room_rh) {
        return Err(format!("griddle room humidity {room_rh} is not a fraction"));
    }
    if !(contact_w_m2_k.is_finite() && contact_w_m2_k > 0.0) {
        return Err(format!(
            "griddle contact conductance {contact_w_m2_k} W/(m^2 K) must be positive"
        ));
    }
    for sp in std::iter::once(setpoint_k).chain(day.setpoints.iter().map(|&(_, s)| s)) {
        if !(sp.is_finite() && sp > day.room_k + spec.differential_k && sp <= 600.0) {
            return Err(format!(
                "griddle set point {sp} K must lie more than the thermostat's differential above \
                 the room and at most 600 K"
            ));
        }
    }
    if !day.settings.is_empty() {
        return Err("a griddle day takes no burner settings: its thermostats decide".to_owned());
    }
    for (i, l) in day.loads.iter().enumerate() {
        if !matches!(
            l.food.geometry,
            FoodGeometry::Slab {
                both_faces: false,
                ..
            }
        ) {
            return Err(format!(
                "griddle load {i}: the food must be a one-sided slab (its floor on the plate)"
            ));
        }
    }
    let mut g = Griddle::new(spec, day.room_k, day.p_pa)?;
    let zones = spec.zones;
    let zone_m2 = spec.zone_area_m2();
    let h_fg = {
        let sat = If97SaturationPair::at_pressure(Pressure::new(day.p_pa))
            .map_err(|e| format!("IF97 saturation: {e:?}"))?;
        sat.vapor().specific_enthalpy().value() - sat.liquid().specific_enthalpy().value()
    };
    let mut order: Vec<usize> = (0..day.loads.len()).collect();
    sort_usize_by(&mut order, &mut |a, b| {
        day.loads[a].at_s.total_cmp(&day.loads[b].at_s)
    });
    let mut next_load = 0usize;
    let mut plate: Vec<OnPlate> = Vec::new();
    let mut recovery: Option<LoadPull> = None;
    let mut trace = DayTrace::new();
    let mut switch = Switch {
        on_at: None,
        ready: false,
    };
    let e_start = g.stored_energy_j();
    let (mut input_j, mut port_j) = (0.0_f64, 0.0_f64);
    let mut was_heating = false;
    let mut bulbs = vec![0.0_f64; zones];
    let mut t = 0.0_f64;
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let on = switch.update(day, t, &mut trace.events);
        while next_load < order.len() && day.loads[order[next_load]].at_s <= t + 1.0e-9 {
            let i = order[next_load];
            let l = &day.loads[i];
            let FoodGeometry::Slab { area_m2, .. } = l.food.geometry else {
                return Err(format!(
                    "griddle load {i}: the food must be a one-sided slab"
                ));
            };
            let bodies = (0..zones)
                .map(|_| FoodBody::new(&l.food, l.t0_k, l.mass_kg / zones as f64))
                .collect::<ApplianceResult<Vec<_>>>()?;
            plate.push(OnPlate {
                load: i,
                bodies,
                face_m2: area_m2,
                turn_at_s: l.at_s + 0.5 * l.duration_s,
                out_at_s: l.at_s + l.duration_s,
                turned: false,
            });
            recovery = Some(LoadPull {
                load: i,
                at_s: t,
                low_k: g.coolest_centre_k(),
                dipped: false,
            });
            trace.events.push(DayEvent::LoadIn { at_s: t, load: i });
            next_load += 1;
        }
        // Each zone body's outer area is the floor its share of the pieces covers.
        let covered = plate
            .iter()
            .map(|o| o.bodies[0].outer_area_m2())
            .sum::<f64>()
            / zone_m2;
        if covered >= 1.0 {
            return Err(format!(
                "at {t:.0} s the loads on the griddle cover {covered:.2} of each zone's surface"
            ));
        }
        let cover = vec![covered; zones];
        let mut food_w = vec![0.0_f64; zones];
        let (mut top_w, mut top_radiant_w, mut water_kg) = (0.0_f64, 0.0_f64, 0.0_f64);
        for o in &mut plate {
            if !o.turned && t >= o.turn_at_s - 1.0e-9 {
                o.turned = true;
            }
            for (z, body) in o.bodies.iter_mut().enumerate() {
                let on_plate = Surface::Griddle {
                    t_k: g.zone_surface_k(z),
                    h_c_w_m2_k: contact_w_m2_k,
                };
                // The face up: the outer face until the turn, the inner after it.
                let top_k = if o.turned {
                    body.core_k()
                } else {
                    body.surface_k()
                };
                let h = food_top_h_w_m2_k(o.face_m2, top_k, day.room_k, day.p_pa)?;
                let air = Surface::Air {
                    t_k: day.room_k,
                    rh: room_rh,
                    h_w_m2_k: h,
                };
                let boundary = if o.turned {
                    Boundary {
                        inner: air,
                        outer: on_plate,
                        p_pa: day.p_pa,
                    }
                } else {
                    Boundary {
                        inner: on_plate,
                        outer: air,
                        p_pa: day.p_pa,
                    }
                };
                let fs = body.step(dt, boundary, cx)?;
                let (contact_j, air_j) = if o.turned {
                    (fs.outer_heat_in_j, fs.inner_heat_in_j)
                } else {
                    (fs.inner_heat_in_j, fs.outer_heat_in_j)
                };
                food_w[z] += contact_j / dt;
                // The top's coefficient is natural convection plus linearized radiation; the
                // radiation's share of the top's exchange is its share of the coefficient.
                let mean = 0.5 * (top_k + day.room_k);
                let h_rad = 4.0 * EMISSIVITY_WATER * SIGMA_W_M2_K4 * mean * mean * mean;
                top_w -= air_j / dt;
                top_radiant_w -= air_j / dt * (h_rad / h);
                water_kg += fs.water_out_kg;
            }
        }
        let setpoint = piecewise(&day.setpoints, t, setpoint_k);
        // Switched off, no thermostat calls for heat.
        let target = if on { setpoint } else { f64::NEG_INFINITY };
        for (z, b) in bulbs.iter_mut().enumerate() {
            *b = g.zone_centre_k(z, false);
        }
        let st = g.step(dt, target, day.room_k, &food_w, &cover, false)?;
        input_j += st.element_j;
        port_j += st.element_j - st.surface_j - st.chassis_j - st.food_j;
        let elec_w = st.element_j / dt;
        if elec_w > 0.0 && !was_heating {
            trace.totals.cycles += 1;
        }
        was_heating = elec_w > 0.0;
        let vapour_kg_s = water_kg / dt;
        let radiant_w = st.radiant_j / dt + top_radiant_w;
        let plume_w = (st.surface_j - st.radiant_j + st.chassis_j) / dt + (top_w - top_radiant_w);
        let room_w = (st.surface_j + st.chassis_j) / dt + top_w + vapour_kg_s * h_fg;
        let phase = switch.phase(!plate.is_empty() || recovery.is_some());
        let totals = &mut trace.totals;
        totals.max_step_defect_rel = totals.max_step_defect_rel.max(st.defect_rel);
        let kwh = st.element_j / 3.6e6;
        add_energy(totals, phase, kwh, dt);
        totals.electric_kwh += kwh;
        totals.food_kwh += st.food_j / 3.6e6;
        totals.room_heat_kwh += room_w * dt / 3.6e6;
        totals.food_water_out_kg += water_kg;
        t += dt;
        let medium_k = g.coolest_centre_k();
        // A zone's element ran the whole step and its bulb still fell: the load outdraws it.
        let outdrawn =
            (0..zones).any(|z| g.zone_heating(z) && g.zone_centre_k(z, false) < bulbs[z]);
        trace.t_s.push(t);
        trace.electric_w.push(elec_w);
        trace.gas_w.push(0.0);
        trace.medium_k.push(medium_k);
        trace.room_heat_w.push(room_w);
        trace.plume_w.push(plume_w);
        trace.radiant_w.push(radiant_w);
        trace.vapour_kg_s.push(vapour_kg_s);
        trace.phase.push(phase);
        let mut k = 0;
        while k < plate.len() {
            if plate[k].out_at_s <= t + 1.0e-9 {
                let o = plate.remove(k);
                let water0: f64 = o.bodies.iter().map(FoodBody::initial_water_kg).sum();
                let water_out: f64 = o.bodies.iter().map(FoodBody::water_out_kg).sum();
                trace.events.push(DayEvent::LoadOut {
                    at_s: t,
                    load: o.load,
                    // A slab's centre is its mid-depth; the coolest zone's share is reported.
                    core_k: o
                        .bodies
                        .iter()
                        .map(|b| b.slab_temperature_at_k(0.5))
                        .fold(f64::INFINITY, f64::min),
                    water_loss_fraction: water_out / water0,
                    crust_mm: o.bodies.iter().map(FoodBody::crust_mm).sum::<f64>() / zones as f64,
                });
            } else {
                k += 1;
            }
        }
        let in_band =
            on && (0..zones).all(|z| g.zone_centre_k(z, false) >= setpoint - spec.differential_k);
        if in_band {
            switch.mark_ready(t, &mut trace.events);
        }
        if let Some(r) = recovery.as_mut() {
            r.low_k = r.low_k.min(medium_k);
            r.dipped |= outdrawn;
        }
        if let Some(r) = recovery {
            if r.dipped && in_band {
                trace.events.push(DayEvent::Recovered {
                    at_s: t,
                    load: r.load,
                    recovery_s: t - r.at_s,
                    low_k: r.low_k,
                });
                recovery = None;
            } else if !r.dipped && plate.is_empty() {
                // The loads came off without ever drawing more than an element gave.
                recovery = None;
            }
        }
    }
    trace.totals.energy_residual_rel =
        ((g.stored_energy_j() - e_start) - port_j).abs() / input_j.max(1.0);
    Ok(trace)
}

/// Step an electric hot-food holding cabinet through `day`, its thermostat at the day's set point
/// (else `setpoint_k`), its humidity pan holding `rh_set` while switched on, and its doors open
/// over the day's door openings (a step's open fraction is the share of it a door is open), in
/// kitchen air at `room_rh`. Switched off, neither element runs and the cabinet cools.
///
/// The medium is the inside air. The cabinet is ready once the inside is in the thermostat's band
/// (at most its differential below the set point). It is idle while ready with its doors shut and
/// the inside in the band, and in use (the cooking phase) while a door is open and until the
/// inside is back in the band after the door shuts. Room heat is the walls', door edges' and open
/// door's loss plus the latent heat of the vapour the closed door seals pass. Its radiant part is
/// the skin's grey radiation (at most the skin's film heat); the open door's exchange, sensible
/// and latent, is booked with the plume, as the air it carries out.
///
/// # Errors
/// The cabinet, its set points, the humidity settings or the door openings are refused, the day
/// carries food loads or burner settings, or the air, door or film models refuse a state.
#[allow(clippy::too_many_lines)]
fn run_cabinet_day(
    spec: &CabinetSpec,
    setpoint_k: f64,
    rh_set: Option<f64>,
    room_rh: f64,
    day: &OperatingDay,
) -> ApplianceResult<DayTrace> {
    if !(0.0..=1.0).contains(&room_rh) {
        return Err(format!("cabinet room humidity {room_rh} is not a fraction"));
    }
    for sp in std::iter::once(setpoint_k).chain(day.setpoints.iter().map(|&(_, s)| s)) {
        if !(sp.is_finite() && sp > day.room_k + spec.differential_k && sp < 400.0) {
            return Err(format!(
                "cabinet set point {sp} K must lie more than the thermostat's differential above \
                 the room and below 400 K"
            ));
        }
    }
    if !day.settings.is_empty() {
        return Err("a cabinet day takes no burner settings: its thermostat decides".to_owned());
    }
    if !day.loads.is_empty() {
        return Err(
            "a cabinet day takes no food loads: the cooling validator holds pans in a cabinet"
                .to_owned(),
        );
    }
    let mut last_end = 0.0_f64;
    for &(at, open_for) in &day.door_openings {
        if !(at.is_finite()
            && open_for.is_finite()
            && at >= last_end
            && open_for > 0.0
            && at + open_for <= day.horizon_s)
        {
            return Err(format!(
                "door opening at {at} s for {open_for} s must follow the last one and end inside \
                 the day"
            ));
        }
        last_end = at + open_for;
    }
    let room = MoistAirState::new(day.room_k, room_rh);
    let mut cab = HoldingCabinet::new(spec, room, day.p_pa)?;
    let latent = cab.latent_j_kg();
    let edge_w_k = spec.door_edge_w_m_k * spec.door_perimeter_m();
    let skin_m2 = spec.area_at_m2(spec.wall_m);
    let mut trace = DayTrace::new();
    let mut switch = Switch {
        on_at: None,
        ready: false,
    };
    let e_start = cab.stored_energy_j();
    let (mut input_j, mut port_j) = (0.0_f64, 0.0_f64);
    let mut was_heating = false;
    let mut in_use = false;
    let mut t = 0.0_f64;
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let t1 = t + dt;
        let on = switch.update(day, t, &mut trace.events);
        let open: f64 = day
            .door_openings
            .iter()
            .map(|&(at, open_for)| (t1.min(at + open_for) - t.max(at)).max(0.0))
            .sum();
        let door_open = (open / dt).min(1.0);
        let setpoint = piecewise(&day.setpoints, t, setpoint_k);
        // Switched off, the thermostat never calls for heat and the pan is not tended.
        let (target, humidity) = if on {
            (setpoint, rh_set)
        } else {
            (f64::NEG_INFINITY, None)
        };
        let st = cab.step(dt, target, room, door_open, humidity)?;
        let elec_w = st.element_w + st.humidity_w;
        input_j += elec_w * dt;
        port_j += (elec_w - st.envelope_w - st.door_w - st.seal_latent_w) * dt;
        if st.element_w > 0.0 && !was_heating {
            trace.totals.cycles += 1;
        }
        was_heating = st.element_w > 0.0;
        let skin_film_w = st.envelope_w - edge_w_k * (st.inside_k - day.room_k);
        let radiant_w = grey_radiation_w(spec.skin_emissivity, skin_m2, st.skin_k, day.room_k)
            .min(skin_film_w)
            .max(0.0);
        let room_w = st.envelope_w + st.door_w + st.seal_latent_w;
        let plume_w = st.envelope_w + st.door_w - radiant_w;
        let vapour_kg_s = st.seal_latent_w / latent;
        in_use |= door_open > 0.0;
        let phase = switch.phase(in_use);
        let totals = &mut trace.totals;
        totals.max_step_defect_rel = totals.max_step_defect_rel.max(st.defect_rel);
        let kwh = elec_w * dt / 3.6e6;
        add_energy(totals, phase, kwh, dt);
        totals.electric_kwh += kwh;
        totals.room_heat_kwh += room_w * dt / 3.6e6;
        t = t1;
        trace.t_s.push(t);
        trace.electric_w.push(elec_w);
        trace.gas_w.push(0.0);
        trace.medium_k.push(st.inside_k);
        trace.room_heat_w.push(room_w);
        trace.plume_w.push(plume_w);
        trace.radiant_w.push(radiant_w);
        trace.vapour_kg_s.push(vapour_kg_s);
        trace.phase.push(phase);
        let in_band = on && st.inside_k >= setpoint - spec.differential_k;
        if in_band {
            switch.mark_ready(t, &mut trace.events);
        }
        // In use until the door has shut and the inside is back in the band.
        if in_use && door_open <= 0.0 && in_band {
            in_use = false;
        }
    }
    trace.totals.energy_residual_rel =
        ((cab.stored_energy_j() - e_start) - port_j).abs() / input_j.max(1.0);
    Ok(trace)
}

// ---------------------------------------------------------------------------------------------
// Kettles, dish boosters and heat lamps
// ---------------------------------------------------------------------------------------------

/// Water a kettle is filled with, or a dish machine draws from its booster.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterUse {
    /// When it goes in, from the start of the day [s].
    pub at_s: f64,
    /// A kettle's batch stays in this long; a booster's draw runs this long [s].
    pub for_s: f64,
    /// Water [kg].
    pub kg: f64,
    /// Its temperature going in: a kettle's fill, a booster's supply [K].
    pub in_k: f64,
}

/// An electric boiling kettle: a round flat-floored bowl whose floor and lower wall are heated
/// by a jacket (its elements boil water in it; `jacket_water_kg = 0` puts the elements straight
/// on the bowl), inside an insulated shell.
///
/// Bowl, jacket water and elements are one body at one temperature: the steam's film and the
/// steel's thickness carry no resistance of their own. A real bowl's rounded floor wets less
/// surface at the same fill.
#[derive(Debug, Clone, PartialEq)]
pub struct KettleSpec {
    /// Elements' input [W].
    pub element_w: f64,
    /// Bowl's inside diameter [m].
    pub diameter_m: f64,
    /// Bowl's inside depth [m].
    pub depth_m: f64,
    /// Water the maker rates it for [m^3]; at most the bowl's volume.
    pub capacity_m3: f64,
    /// Height of the heated wall above the floor [m].
    pub jacket_height_m: f64,
    /// Steel of the bowl and jacket [kg].
    pub metal_kg: f64,
    /// Water in the jacket [kg].
    pub jacket_water_kg: f64,
    /// The jacket's own thermostat cuts the elements here [K].
    pub jacket_max_k: f64,
    /// Insulation between jacket and shell [m].
    pub insulation_m: f64,
    /// Its conductivity [W/(m K)].
    pub insulation_w_m_k: f64,
    /// Emissivity of the shell and of the lid.
    pub skin_emissivity: f64,
    /// Whether the lid is shut.
    pub lid: bool,
    /// Cookware surface card of the bowl's inside, which sets where and how it boils.
    pub surface_card: String,
    /// The water thermostat calls for heat this far below the set point [K].
    pub differential_k: f64,
}

/// How near a temperature water counts as being at it: a kettle's set point, or the bottom of a
/// booster's thermostat band, which every thermostat undershoots a little [K].
const WATER_AT_K: f64 = 0.5;

/// Inside the turbulent unstable-plate card's measured range, which ends at 1.5e9.
const PLATE_TOP_RA: f64 = 1.4e9;

impl KettleSpec {
    fn floor_m2(&self) -> f64 {
        PI * self.diameter_m * self.diameter_m / 4.0
    }

    /// Heat capacity of bowl, jacket and jacket water [J/K], the water at its own temperature's
    /// specific heat near the boil.
    fn wall_j_k(&self, p_pa: f64) -> ApplianceResult<f64> {
        let sat = If97SaturationPair::at_pressure(Pressure::new(p_pa))
            .map_err(|e| format!("IF97 saturation: {e:?}"))?;
        Ok(self.metal_kg * CP_SS304_400K_J_KG_K + self.jacket_water_kg * sat.liquid().cp().value())
    }

    /// Refuse a kettle the model cannot represent.
    ///
    /// # Errors
    /// A quantity out of range, a capacity beyond the bowl's volume, or a jacket that may pass
    /// the bowl's surface card's highest safe temperature.
    pub fn validate(&self) -> ApplianceResult<()> {
        self.validated_surface().map(drop)
    }

    fn validated_surface(&self) -> ApplianceResult<PanSurfaceSafetyGate> {
        for (name, v) in [
            ("element_w", self.element_w),
            ("diameter_m", self.diameter_m),
            ("depth_m", self.depth_m),
            ("capacity_m3", self.capacity_m3),
            ("metal_kg", self.metal_kg),
            ("jacket_max_k", self.jacket_max_k),
            ("insulation_m", self.insulation_m),
            ("insulation_w_m_k", self.insulation_w_m_k),
            ("skin_emissivity", self.skin_emissivity),
            ("differential_k", self.differential_k),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!(
                    "kettle {name} must be finite and positive, got {v}"
                ));
            }
        }
        if !(self.jacket_water_kg.is_finite() && self.jacket_water_kg >= 0.0) {
            return Err(format!(
                "kettle jacket_water_kg must be zero or more, got {}",
                self.jacket_water_kg
            ));
        }
        if !(0.0..=self.depth_m).contains(&self.jacket_height_m) {
            return Err(format!(
                "kettle jacket_height_m {} must lie between 0 and the bowl's depth {}",
                self.jacket_height_m, self.depth_m
            ));
        }
        if self.skin_emissivity > 1.0 {
            return Err(format!(
                "kettle skin_emissivity {} is above 1",
                self.skin_emissivity
            ));
        }
        let bowl = self.floor_m2() * self.depth_m;
        if self.capacity_m3 > bowl {
            return Err(format!(
                "a kettle rated for {:.0} L does not fit a bowl {:.3} m across and {:.3} m deep, \
                 which holds {:.0} L",
                self.capacity_m3 * 1.0e3,
                self.diameter_m,
                self.depth_m,
                bowl * 1.0e3
            ));
        }
        let safe_k = cookware_max_safe_k(&self.surface_card)?;
        let gate = surface_gate(&self.surface_card, safe_k)?;
        gate.check_temperature_k(self.jacket_max_k).map_err(|e| {
            format!(
                "kettle jacket exceeds the {} C limit for {}: {e}",
                surface_limit_c(safe_k),
                self.surface_card
            )
        })?;
        Ok(gate)
    }
}

/// An on/off thermostat: calls for heat from `on_k` down until the temperature reaches `off_k`.
struct OnOff {
    element: HighLimitThermostat,
    state: HighLimitState,
}

impl OnOff {
    fn new(off_k: f64, on_k: f64, at_k: f64) -> ApplianceResult<Self> {
        Ok(Self {
            element: HighLimitThermostat::deadband(off_k, on_k)
                .map_err(|e| format!("thermostat off at {off_k} K, on at {on_k} K: {e}"))?,
            state: HighLimitState::healthy(at_k).map_err(|e| format!("thermostat: {e}"))?,
        })
    }

    /// Move the band, keeping whether it calls for heat now.
    fn retune(&mut self, off_k: f64, on_k: f64) -> ApplianceResult<()> {
        if off_k != self.element.trip_temp_k() || on_k != self.element.reset_temp_k() {
            self.element = HighLimitThermostat::deadband(off_k, on_k)
                .map_err(|e| format!("thermostat off at {off_k} K, on at {on_k} K: {e}"))?;
        }
        Ok(())
    }

    /// Whether it calls for heat with its bulb at `bulb_k`.
    fn calls(&mut self, dt_s: f64, bulb_k: f64, cx: &Cx<'_>) -> ApplianceResult<bool> {
        let mut next = self.state.clone();
        let mut out = [0.0; 2];
        self.element
            .propose(&self.state, dt_s, &[bulb_k], &mut next, &mut out, cx)
            .map_err(|e| format!("thermostat: {e}"))?;
        self.state = next;
        Ok(out[0] > 0.0)
    }
}

/// Heat leaving a surface for the room [W]: into the air beside it, and as radiation.
#[derive(Clone, Copy, Default)]
struct RoomLoss {
    air_w: f64,
    radiant_w: f64,
}

impl RoomLoss {
    fn total(self) -> f64 {
        self.air_w + self.radiant_w
    }
}

/// Still room air over an open water surface of `area_m2` at `surface_k`: its convection
/// coefficient [W/(m^2 K)] and the water it takes up [kg/(m^2 s)] (negative when the room's
/// vapour condenses on the surface).
///
/// The air rises because it is warm and because its vapour is light: the horizontal-plate cards
/// at the Rayleigh number of the two mixtures' densities. The vapour film is the convection's by
/// Chilton and Colburn, and the vapour's own flow away from the surface (Stefan) thins it as the
/// surface nears the boil. Not checked against measured evaporation.
fn air_over_water(
    area_m2: f64,
    surface_k: f64,
    room_k: f64,
    room_rh: f64,
    p_pa: f64,
) -> ApplianceResult<(f64, f64)> {
    let film_k = 0.5 * (surface_k + room_k);
    let air = |t_k: f64| {
        GasState::try_new(&GasSpec::dry_air_ussa1976(), t_k, p_pa)
            .map_err(|e| format!("USSA 1976 dry air at {t_k} K: {e:?}"))
    };
    let film = air(film_k)?;
    // At the boil the film would pass any amount; the heat supplied then decides.
    let pv_water = saturation_vapor_pressure_water_pa(surface_k).min(0.999 * p_pa);
    let pv_room = room_rh * saturation_vapor_pressure_water_pa(room_k);
    let moist = |t_k: f64, pv: f64| -> ApplianceResult<f64> {
        Ok(air(t_k)?.density * (p_pa - pv) / p_pa + pv / (R_VAPOR_J_KG_K * t_k))
    };
    let (rho_water, rho_room) = (moist(surface_k, pv_water)?, moist(room_k, pv_room)?);
    let l = 0.5 * (area_m2 / PI).sqrt();
    let nu = film.dynamic_viscosity / film.density;
    let alpha = film.thermal_conductivity / (film.density * film.specific_heat_cp);
    let ra = G0_M_S2 * (rho_room - rho_water).abs() / (0.5 * (rho_room + rho_water)) * l.powi(3)
        / (nu * alpha);
    let k = film.thermal_conductivity;
    let h = natural_h(plate_cards(rho_water < rho_room), ra, film.prandtl, k, l)?.unwrap_or(k / l);
    let h_m = chilton_colburn_h_m(h, film_k, p_pa)?;
    let flux = h_m * p_pa / (R_VAPOR_J_KG_K * film_k) * ((p_pa - pv_room) / (p_pa - pv_water)).ln();
    Ok((h, flux))
}

/// A level face of water, of `area_m2` with `l_m` its area over its perimeter, in a room.
#[derive(Clone, Copy)]
struct WaterSurface {
    area_m2: f64,
    l_m: f64,
    room_k: f64,
    room_rh: f64,
    p_pa: f64,
    t_boil_k: f64,
}

impl WaterSurface {
    /// Convection coefficient [W/(m^2 K)] between the water at `water_k` and a floor (`up`) or a
    /// free surface over it at `face_k`, and the film's properties. A turbulent film (Nu as the
    /// cube root of Ra) does not depend on the face's size, so one past the card's measured range
    /// is taken as the largest one inside it.
    fn level_face_h(
        &self,
        face_k: f64,
        water_k: f64,
        up: bool,
    ) -> ApplianceResult<(f64, WaterFilm)> {
        // Water against a face past the boil is at the boil.
        let top = self.t_boil_k - 1.0e-3;
        let film = water_film(face_k.min(top), water_k.min(top), self.p_pa)?;
        // `drho > 0`: the water at the face is the lighter, so it leaves a floor and stays under
        // a free surface.
        let leaves = (film.drho > 0.0) == up;
        let mut l = self.l_m;
        if leaves {
            l = l.min((PLATE_TOP_RA / film.rayleigh(1.0)).cbrt());
        }
        let pr = film.nu / film.alpha;
        let h =
            natural_h(plate_cards(leaves), film.rayleigh(l), pr, film.k, l)?.unwrap_or(film.k / l);
        Ok((h, film))
    }

    /// What an open surface over water at `water_k` gives the room, the vapour off it [kg/s], and
    /// how fast that loss can follow the water's temperature [W/K].
    ///
    /// An open surface is cooler than the water under it: it is where the film below, which
    /// sinks as it cools, brings just the heat that evaporation, convection and radiation take.
    fn open_loss(&self, water_k: f64) -> ApplianceResult<(RoomLoss, f64, f64)> {
        let area = self.area_m2;
        let bulk = water_k.min(self.t_boil_k - 1.0e-3);
        let h_fg = latent_j_kg(bulk)?;
        // Heat the water's film brings beyond what the air takes, with the surface at `k` [W].
        let spare = |k: f64| -> ApplianceResult<(f64, RoomLoss, f64, f64)> {
            let (h_air, flux) = air_over_water(area, k, self.room_k, self.room_rh, self.p_pa)?;
            let loss = RoomLoss {
                air_w: h_air * area * (k - self.room_k),
                radiant_w: grey_radiation_w(EMISSIVITY_WATER, area, k, self.room_k),
            };
            let h_water = self.level_face_h(k, bulk, false)?.0;
            let brought = h_water * area * (bulk - k);
            Ok((
                brought - loss.total() - flux * area * h_fg,
                loss,
                flux * area,
                h_water * area,
            ))
        };
        // Colder than any wet bulb and warmer than both sides, the balance has opposite signs.
        let mut low = (bulk.min(self.room_k) - 40.0).max(273.16);
        let mut high = bulk.max(self.room_k).min(self.t_boil_k - 1.0e-3);
        let (mut at_low, mut at_high) = (spare(low)?.0, spare(high)?.0);
        if at_low <= 0.0 {
            let (_, loss, vapour, slope) = spare(low)?;
            return Ok((loss, vapour, slope));
        }
        if at_high >= 0.0 {
            let (_, loss, vapour, slope) = spare(high)?;
            return Ok((loss, vapour, slope));
        }
        // False position, halving the stale end's value (Illinois).
        let mut last = 0i8;
        for _ in 0..100 {
            let k = (low * at_high - high * at_low) / (at_high - at_low);
            let (miss, loss, vapour, slope) = spare(k)?;
            if miss.abs() <= 1.0e-6 * (loss.total().abs() + (vapour * h_fg).abs()).max(1.0)
                || high - low < 1.0e-9
            {
                return Ok((loss, vapour, slope));
            }
            if miss > 0.0 {
                (low, at_low) = (k, miss);
                if last == 1 {
                    at_high *= 0.5;
                }
                last = 1;
            } else {
                (high, at_high) = (k, miss);
                if last == -1 {
                    at_low *= 0.5;
                }
                last = -1;
            }
        }
        Err(format!(
            "the surface of water at {water_k} K found no temperature"
        ))
    }
}

/// The outer skin's temperature of a wall that passes `g_in` [W/K] between a body and a room at
/// `between` [K], and what that skin gives the room, by `out` at a trial temperature. `grey` is
/// the skin's emissivity and area; the search starts at `skin_k`.
///
/// # Errors
/// `out` refuses a temperature, or none balances.
fn through_wall(
    between: (f64, f64),
    g_in: f64,
    grey: (f64, f64),
    skin_k: f64,
    out: impl Fn(f64) -> ApplianceResult<RoomLoss>,
) -> ApplianceResult<(f64, RoomLoss)> {
    let ((inside_k, room_k), (eps, area)) = (between, grey);
    let mut skin = skin_k;
    for _ in 0..200 {
        let lost = out(skin)?;
        let dt = skin - room_k;
        // The films' conductance at this skin temperature; radiation's slope at no difference.
        let g_out = if dt.abs() < 1.0e-6 {
            4.0 * eps * SIGMA_W_M2_K4 * room_k.powi(3) * area
        } else {
            lost.total() / dt
        };
        let next = (g_in * inside_k + g_out * room_k) / (g_in + g_out);
        if (next - skin).abs() < 1.0e-7 {
            // What the wall passes is what leaves, so the account inside closes.
            let q = g_in * (inside_k - next);
            let share = if lost.total() == 0.0 {
                0.0
            } else {
                q / lost.total()
            };
            return Ok((
                next,
                RoomLoss {
                    air_w: lost.air_w * share,
                    radiant_w: lost.radiant_w * share,
                },
            ));
        }
        skin = next;
    }
    Err(format!(
        "the outside of a wall around {inside_k} K found no temperature"
    ))
}

/// A kettle through its day: the wall (bowl, jacket and jacket water), and its batch of water.
struct Kettle<'a> {
    spec: &'a KettleSpec,
    surface_gate: PanSurfaceSafetyGate,
    boiling: BoilingCurveV1,
    room_k: f64,
    room_rh: f64,
    p_pa: f64,
    t_boil_k: f64,
    wall_j_k: f64,
    wall_k: f64,
    skin_k: f64,
    water: Option<BoilingVesselRun>,
}

/// One committed step of a [`Kettle`].
struct KettleStep {
    dt_s: f64,
    /// Heat from the wall into the water [W].
    into_water_w: f64,
    /// Heat from shell and water surface (or lid) into the room [W], vapour apart.
    loss: RoomLoss,
    /// Water that left as vapour [kg], and what it took from the water beyond the liquid's own
    /// enthalpy [J].
    vapour_kg: f64,
    latent_j: f64,
    /// Energy all streams carried into the water [J] (negative out).
    streams_in_j: f64,
    balance_defect_j: f64,
}

impl<'a> Kettle<'a> {
    fn new(spec: &'a KettleSpec, room_k: f64, room_rh: f64, p_pa: f64) -> ApplianceResult<Self> {
        let water = BoilingFluidKindV1::PureWater;
        Ok(Self {
            spec,
            surface_gate: spec.validated_surface()?,
            boiling: cookware_boiling_curve(
                &spec.surface_card,
                false,
                spec.diameter_m,
                water,
                p_pa,
            )?,
            room_k,
            room_rh,
            p_pa,
            t_boil_k: boiling_k(p_pa)?,
            wall_j_k: spec.wall_j_k(p_pa)?,
            wall_k: room_k,
            skin_k: room_k,
            water: None,
        })
    }

    /// Fill the empty kettle.
    fn fill(&mut self, kg: f64, at_k: f64) -> ApplianceResult<()> {
        let spec = self.spec;
        let m3 = kg / water_liquid(self.p_pa, at_k)?.density().value();
        if m3 > spec.capacity_m3 * (1.0 + 1.0e-9) {
            return Err(format!(
                "{kg:.1} kg of water overfills the kettle: it is rated for {:.0} L",
                spec.capacity_m3 * 1.0e3
            ));
        }
        self.water = Some(BoilingVesselRun::of(
            MultiphaseVesselConfig {
                base_area_m2: spec.floor_m2(),
                free_surface_area_m2: spec.floor_m2(),
                fond_area_m2: spec.floor_m2(),
                vessel_height_m: spec.depth_m,
                ..MultiphaseVesselConfig::stockpot_default()
            },
            self.boiling,
            VesselInitialStateV1::water(kg, at_k),
            1.0e-3 * kg,
            spec.jacket_max_k,
        )?);
        Ok(())
    }

    /// The shell's loss with the wall at its present temperature: conduction through the
    /// insulation (on the shell's own area) meets natural convection and grey radiation from
    /// its side and underside.
    fn shell_loss(&mut self) -> ApplianceResult<RoomLoss> {
        let s = self.spec;
        let d = s.diameter_m + 2.0 * s.insulation_m;
        let h = s.depth_m + s.insulation_m;
        let floor = PI * d * d / 4.0;
        let area = floor + PI * d * h;
        let g_in = s.insulation_w_m_k / s.insulation_m * area;
        let at = |skin_k: f64| -> ApplianceResult<RoomLoss> {
            let side = side_loss_w(
                skin_k,
                self.room_k,
                d,
                h,
                s.skin_emissivity,
                self.p_pa,
                &mut 0,
            )?;
            let under = plate_h_w_m2_k(d / 4.0, false, skin_k, self.room_k, self.p_pa)?;
            let radiant_w = grey_radiation_w(s.skin_emissivity, area, skin_k, self.room_k);
            let side_air =
                side - grey_radiation_w(s.skin_emissivity, PI * d * h, skin_k, self.room_k);
            Ok(RoomLoss {
                air_w: side_air + under * floor * (skin_k - self.room_k),
                radiant_w,
            })
        };
        let (skin, loss) = through_wall(
            (self.wall_k, self.room_k),
            g_in,
            (s.skin_emissivity, area),
            self.skin_k,
            at,
        )?;
        self.skin_k = skin;
        Ok(loss)
    }

    /// What the water's surface or the lid over it gives the room, the vapour off it [kg/s], and
    /// how fast that loss can follow the water's temperature [W/K].
    fn top_loss(&self, water_k: f64) -> ApplianceResult<(RoomLoss, f64, f64)> {
        let area = self.spec.floor_m2();
        if self.spec.lid {
            // A shut lid at the water's temperature: what condenses on it runs back.
            let eps = self.spec.skin_emissivity;
            let d = self.spec.diameter_m;
            let radiant_w = grey_radiation_w(eps, area, water_k, self.room_k);
            let all = lid_loss_w(water_k, self.room_k, d, eps, self.p_pa, &mut 0)?;
            let loss = RoomLoss {
                air_w: all - radiant_w,
                radiant_w,
            };
            return Ok((loss, 0.0, all / (water_k - self.room_k).abs().max(1.0)));
        }
        self.surface().open_loss(water_k)
    }

    /// The kettle's level faces of water: its floor and its open top.
    fn surface(&self) -> WaterSurface {
        WaterSurface {
            area_m2: self.spec.floor_m2(),
            l_m: self.spec.diameter_m / 4.0,
            room_k: self.room_k,
            room_rh: self.room_rh,
            p_pa: self.p_pa,
            t_boil_k: self.t_boil_k,
        }
    }

    /// Advance by up to `dt_s` with the elements giving `element_w`.
    fn step(&mut self, dt_s: f64, element_w: f64, cx: &Cx<'_>) -> ApplianceResult<KettleStep> {
        let shell = self.shell_loss()?;
        let Some(mut run) = self.water.take() else {
            self.wall_k += (element_w - shell.total()) * dt_s / self.wall_j_k;
            return Ok(KettleStep {
                dt_s,
                into_water_w: 0.0,
                loss: shell,
                vapour_kg: 0.0,
                latent_j: 0.0,
                streams_in_j: 0.0,
                balance_defect_j: 0.0,
            });
        };
        let water_k = run.state.t_liq_k;
        let (top, vapour_kg_s, top_w_k) = self.top_loss(water_k)?;
        let h_liquid = run.water_enthalpy_j_kg(water_k)?;
        let cp = run.water_enthalpy_j_kg(water_k + 1.0)? - h_liquid;
        // The surface follows the water: little water, small steps.
        let dt_s = dt_s.min(0.2 * run.state.active_liquid_mass_kg() * cp / top_w_k.max(1.0e-9));
        let q = self.wall_into_water_w(&run, dt_s, element_w - shell.total())?;
        let h_fg = latent_j_kg(water_k.min(self.t_boil_k))?;
        let mut stream = [0.0; LIQUID_STREAM_WIDTH];
        stream[STREAM_MASS_RATE] = -vapour_kg_s;
        stream[STREAM_ENTHALPY_RATE] = -vapour_kg_s * (h_liquid + h_fg);
        stream[STREAM_CARRIED] = -vapour_kg_s;
        let moved = run.commit(dt_s, q - top.total(), stream, 0.0, self.p_pa, cx)?;
        self.water = Some(run);
        self.wall_k += (element_w - shell.total() - q) * moved.dt_s / self.wall_j_k;
        let vapour_kg = vapour_kg_s * moved.dt_s + moved.steam_out_kg;
        Ok(KettleStep {
            dt_s: moved.dt_s,
            into_water_w: q,
            loss: RoomLoss {
                air_w: shell.air_w + top.air_w,
                radiant_w: shell.radiant_w + top.radiant_w,
            },
            vapour_kg,
            latent_j: -moved.streams_in_j - vapour_kg * h_liquid,
            streams_in_j: moved.streams_in_j,
            balance_defect_j: moved.balance_defect_j,
        })
    }

    /// Heat [W] from the wall into the water over the next `dt_s`, the wall also taking
    /// `net_w`: the wall's temperature at the step's end solves its own balance against
    /// convection from the floor and the wetted heated wall, or boiling where that gives more.
    /// Convection counts on the water warming within the step, so a small batch is not
    /// overshot.
    fn wall_into_water_w(
        &self,
        run: &BoilingVesselRun,
        dt_s: f64,
        net_w: f64,
    ) -> ApplianceResult<f64> {
        let s = self.spec;
        let water_k = run.state.t_liq_k;
        let level = run.vessel().liquid_height_m(&run.state);
        let wet_h = level.min(s.jacket_height_m);
        let (h_floor, film) = self.surface().level_face_h(self.wall_k, water_k, true)?;
        let pr = film.nu / film.alpha;
        let mut faces = vec![(s.floor_m2(), h_floor)];
        if wet_h > 1.0e-3 {
            let vertical = [CorrelationId::ChurchillChuVerticalPlate];
            let h = natural_h(&vertical, film.rayleigh(wet_h), pr, film.k, wet_h)?
                .unwrap_or(film.k / wet_h);
            faces.push((PI * s.diameter_m * wet_h, h));
        }
        let cp = run.water_enthalpy_j_kg(water_k + 1.0)? - run.water_enthalpy_j_kg(water_k)?;
        let ha: f64 = faces.iter().map(|&(a, h)| a * h).sum();
        let warming = 1.0 + ha * dt_s / (run.state.active_liquid_mass_kg() * cp);
        let heat = |wall_k: f64| -> ApplianceResult<f64> {
            let mut q = 0.0;
            for &(a, h) in &faces {
                q += a * run.wall_flux_w_m2(wall_k, h / warming)?.1;
            }
            Ok(q)
        };
        let gain = self.wall_j_k / dt_s;
        // Heat in only warms the wall, so its balance changes sign between these two.
        let mut low = self.wall_k.min(water_k) - (-net_w).max(0.0) / gain - 1.0;
        let mut high = self.wall_k.max(water_k) + net_w.max(0.0) / gain + 1.0;
        for _ in 0..100 {
            let mid = 0.5 * (low + high);
            if mid <= low || mid >= high {
                break;
            }
            if gain * (mid - self.wall_k) + heat(mid)? > net_w {
                high = mid;
            } else {
                low = mid;
            }
        }
        heat(0.5 * (low + high))
    }
}

/// Boiling point of water at `p_pa` [K] (IF97).
fn boiling_k(p_pa: f64) -> ApplianceResult<f64> {
    Ok(If97SaturationPair::at_pressure(Pressure::new(p_pa))
        .map_err(|e| format!("IF97 saturation at {p_pa} Pa: {e:?}"))?
        .liquid()
        .temperature()
        .value())
}

/// Latent heat of water at `t_k` [J/kg] (IF97).
fn latent_j_kg(t_k: f64) -> ApplianceResult<f64> {
    let sat = If97SaturationPair::at_temperature(Temperature::new(t_k))
        .map_err(|e| format!("IF97 saturation at {t_k} K: {e:?}"))?;
    Ok(sat.vapor().specific_enthalpy().value() - sat.liquid().specific_enthalpy().value())
}

/// Refuse water uses that are out of range, out of order or overlap.
fn check_water(day: &OperatingDay, what: &str) -> ApplianceResult<()> {
    let mut free_from = 0.0_f64;
    for (i, w) in day.water.iter().enumerate() {
        if !(w.at_s.is_finite() && w.for_s.is_finite() && w.at_s >= free_from && w.for_s > 0.0) {
            return Err(format!(
                "{what} {i} at {} s for {} s must follow the one before it",
                w.at_s, w.for_s
            ));
        }
        if !(w.kg.is_finite() && w.kg > 0.0) {
            return Err(format!(
                "{what} {i}: its water must be positive, got {} kg",
                w.kg
            ));
        }
        if !(w.in_k.is_finite() && w.in_k >= 273.16) {
            return Err(format!(
                "{what} {i}: its water at {} K is not liquid",
                w.in_k
            ));
        }
        free_from = w.at_s + w.for_s;
    }
    Ok(())
}

/// Refuse what a day of water or a lamp's day cannot use.
fn no_settings_or_loads(day: &OperatingDay, what: &str) -> ApplianceResult<()> {
    if !day.settings.is_empty() {
        return Err(format!(
            "a {what} day takes no burner settings: its thermostat decides"
        ));
    }
    if !day.loads.is_empty() {
        return Err(format!(
            "a {what} day takes no food loads; give its water instead"
        ));
    }
    Ok(())
}

/// Step an electric kettle through `day`: each of its water uses is a batch, filled at its time
/// if the kettle stands empty, heated to the day's set point (else `setpoint_k`) and held there
/// until it is emptied. The elements run only with a batch in, on two thermostats: the water's
/// (off at the set point, on its differential below) and the jacket's own limit. Between
/// batches the wall keeps its heat, losing it through the shell alone.
///
/// The medium is the water, or the wall while the kettle is empty. A batch's heat-up time is its
/// recovery: from the fill until the water is within half a kelvin of the set point (which, at
/// the boil, a thermostat never quite reaches). Room heat is the shell's and the water surface's
/// convection and radiation plus the latent heat of the vapour, at the water's temperature.
///
/// # Errors
/// The kettle, its set points or batches are refused, the day carries food or settings, the
/// kettle boils dry, or a water, air or boiling model refuses a state.
#[allow(clippy::too_many_lines)]
fn run_kettle_day(
    spec: &KettleSpec,
    setpoint_k: f64,
    room_rh: f64,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    no_settings_or_loads(day, "kettle")?;
    check_water(day, "kettle batch")?;
    if !(0.0..=1.0).contains(&room_rh) {
        return Err(format!("kettle room humidity {room_rh} is not a fraction"));
    }
    let mut kettle = Kettle::new(spec, day.room_k, room_rh, day.p_pa)?;
    for sp in std::iter::once(setpoint_k).chain(day.setpoints.iter().map(|&(_, s)| s)) {
        if !(sp.is_finite() && sp > day.room_k + spec.differential_k) {
            return Err(format!(
                "kettle set point {sp} K must lie more than the thermostat's differential above \
                 the room"
            ));
        }
        if sp > kettle.t_boil_k + 1.0e-6 {
            return Err(format!(
                "kettle set point {:.1} C is above the boil at this site, {:.1} C",
                sp - 273.15,
                kettle.t_boil_k - 273.15
            ));
        }
    }
    let mut jacket = OnOff::new(
        spec.jacket_max_k,
        spec.jacket_max_k - spec.differential_k,
        day.room_k,
    )?;
    let mut trace = DayTrace::new();
    let mut switch = Switch {
        on_at: None,
        ready: false,
    };
    // The batch in the kettle: its index, its thermostat, when it was filled, its coldest since.
    let mut batch: Option<(usize, OnOff, LoadPull)> = None;
    let mut next_batch = 0usize;
    let (mut input_j, mut port_j, mut stored_j) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut was_heating = false;
    let mut t = 0.0_f64;
    let stored = |k: &Kettle<'_>| -> ApplianceResult<f64> {
        let water = match &k.water {
            Some(w) => w
                .vessel()
                .stored_energy_j(&w.state)
                .map_err(|e| format!("kettle water: {e:?}"))?,
            None => 0.0,
        };
        Ok(water + k.wall_j_k * k.wall_k)
    };
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let on = switch.update(day, t, &mut trace.events);
        if on {
            switch.mark_ready(t, &mut trace.events);
        }
        let setpoint = piecewise(&day.setpoints, t, setpoint_k);
        if let Some((i, ..)) = &batch
            && day.water[*i].at_s + day.water[*i].for_s <= t + 1.0e-9
        {
            let i = *i;
            batch = None;
            if let Some(w) = kettle.water.take() {
                trace.events.push(DayEvent::LoadOut {
                    at_s: t,
                    load: i,
                    core_k: w.state.t_liq_k,
                    water_loss_fraction: 1.0 - w.state.active_liquid_mass_kg() / day.water[i].kg,
                    crust_mm: 0.0,
                });
            }
        }
        if batch.is_none()
            && next_batch < day.water.len()
            && day.water[next_batch].at_s <= t + 1.0e-9
        {
            let w = day.water[next_batch];
            kettle
                .fill(w.kg, w.in_k)
                .map_err(|e| format!("kettle batch {next_batch}: {e}"))?;
            trace.events.push(DayEvent::LoadIn {
                at_s: t,
                load: next_batch,
            });
            batch = Some((
                next_batch,
                OnOff::new(setpoint, setpoint - spec.differential_k, w.in_k)?,
                LoadPull {
                    load: next_batch,
                    at_s: t,
                    low_k: w.in_k,
                    dipped: true,
                },
            ));
            next_batch += 1;
        }
        let before = stored(&kettle)?;
        let (mut elec_j, mut water_j, mut vapour_kg, mut latent_j) = (0.0, 0.0, 0.0, 0.0);
        let (mut air_j, mut radiant_j) = (0.0, 0.0);
        let phase = switch.phase(batch.is_some());
        let mut done = 0.0_f64;
        while done < dt - 1.0e-9 {
            let sub = (dt - done).min(5.0);
            let water_k = kettle.water.as_ref().map(|w| w.state.t_liq_k);
            let jacket_calls = jacket.calls(sub, kettle.wall_k, cx)?;
            let water_calls = match (&mut batch, water_k) {
                (Some((_, thermostat, _)), Some(k)) => {
                    thermostat.retune(setpoint, setpoint - spec.differential_k)?;
                    thermostat.calls(sub, k, cx)?
                }
                _ => false,
            };
            let element_w = if on && jacket_calls && water_calls {
                spec.element_w
            } else {
                0.0
            };
            if element_w > 0.0 && !was_heating {
                trace.totals.cycles += 1;
            }
            was_heating = element_w > 0.0;
            let st = kettle.step(sub, element_w, cx)?;
            kettle
                .surface_gate
                .check_temperature_k(kettle.wall_k)
                .map_err(|e| format!("kettle wall at {:.2} s: {e}", t + done + st.dt_s))?;
            done += st.dt_s;
            elec_j += element_w * st.dt_s;
            water_j += st.into_water_w * st.dt_s;
            air_j += st.loss.air_w * st.dt_s;
            radiant_j += st.loss.radiant_w * st.dt_s;
            vapour_kg += st.vapour_kg;
            latent_j += st.latent_j;
            port_j += (element_w - st.loss.total()) * st.dt_s + st.streams_in_j;
            trace.totals.max_step_defect_rel = trace
                .totals
                .max_step_defect_rel
                .max(st.balance_defect_j.abs() / (st.into_water_w.abs() * st.dt_s).max(1.0));
            if let (Some(w), Some((i, _, heating))) = (&kettle.water, &mut batch) {
                if w.state.active_liquid_mass_kg() <= 1.0e-3 * day.water[*i].kg {
                    return Err(format!("the kettle boiled dry at {:.0} s", t + done));
                }
                heating.low_k = heating.low_k.min(w.state.t_liq_k);
                if on && heating.dipped && w.state.t_liq_k >= setpoint - WATER_AT_K {
                    heating.dipped = false;
                    trace.events.push(DayEvent::Recovered {
                        at_s: t + done,
                        load: *i,
                        recovery_s: t + done - heating.at_s,
                        low_k: heating.low_k,
                    });
                }
            }
        }
        // Filling and emptying carry water's own energy; the account runs over each step.
        stored_j += stored(&kettle)? - before;
        input_j += elec_j;
        let room_j = air_j + radiant_j + latent_j;
        let totals = &mut trace.totals;
        let kwh = elec_j / 3.6e6;
        add_energy(totals, phase, kwh, dt);
        totals.electric_kwh += kwh;
        totals.food_kwh += water_j / 3.6e6;
        totals.room_heat_kwh += room_j / 3.6e6;
        totals.boiled_off_kg += vapour_kg;
        t += dt;
        trace.t_s.push(t);
        trace.electric_w.push(elec_j / dt);
        trace.gas_w.push(0.0);
        trace.medium_k.push(
            kettle
                .water
                .as_ref()
                .map_or(kettle.wall_k, |w| w.state.t_liq_k),
        );
        trace.room_heat_w.push(room_j / dt);
        trace.plume_w.push(air_j / dt);
        trace.radiant_w.push(radiant_j / dt);
        trace.vapour_kg_s.push(vapour_kg / dt);
        trace.phase.push(phase);
    }
    trace.totals.energy_residual_rel = (stored_j - port_j).abs() / input_j.max(1.0);
    Ok(trace)
}

/// A dish machine's booster heater: a small electric tank, well stirred, that brings the hot
/// supply up to the final rinse's temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct BoosterSpec {
    /// Element input [W].
    pub element_w: f64,
    /// Water in the tank [kg].
    pub tank_kg: f64,
    /// The tank's standing loss over its difference to the room [W/K].
    pub standing_w_k: f64,
    /// The thermostat calls for heat this far below the set point [K].
    pub differential_k: f64,
}

/// Step a booster through `day`: each of its water uses is a rinse drawing water off at the
/// tank's temperature while as much supply flows in, evenly over the draw. The element runs on
/// the tank's thermostat (off at the day's set point, else `setpoint_k`; on its differential
/// below). The tank starts at the room's temperature.
///
/// The medium is the tank's water, which is what the rinse gets. The booster is ready once it is
/// in the thermostat's band. A draw comes out at its mean outlet temperature; one that pulled
/// the tank half a kelvin or more below the band has recovered once the tank is back in it. The
/// booster is in use from a draw until the element that reheats after it stops.
///
/// # Errors
/// The booster, its set points or draws are refused, the day carries food or settings, or the
/// tank's model refuses a step.
#[allow(clippy::too_many_lines)]
fn run_booster_day(
    spec: &BoosterSpec,
    setpoint_k: f64,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    no_settings_or_loads(day, "dish booster")?;
    check_water(day, "booster draw")?;
    for (name, v, low) in [
        ("element_w", spec.element_w, f64::MIN_POSITIVE),
        ("tank_kg", spec.tank_kg, f64::MIN_POSITIVE),
        ("standing_w_k", spec.standing_w_k, 0.0),
        ("differential_k", spec.differential_k, f64::MIN_POSITIVE),
    ] {
        if !(v.is_finite() && v >= low) {
            return Err(format!("dish booster {name} is out of range, got {v}"));
        }
    }
    let t_boil_k = boiling_k(day.p_pa)?;
    for sp in std::iter::once(setpoint_k).chain(day.setpoints.iter().map(|&(_, s)| s)) {
        if !(sp.is_finite() && sp > day.room_k + spec.differential_k && sp < t_boil_k - 1.0) {
            return Err(format!(
                "booster set point {:.1} C must lie more than the thermostat's differential above \
                 the room and below the boil",
                sp - 273.15
            ));
        }
    }
    let tank = DishBoosterTankComponent::new(DishBoosterTankConfig {
        standing_loss_w_k: spec.standing_w_k,
        thermostat_differential_k: spec.differential_k,
        max_safe_temp_k: t_boil_k - 1.0,
        ..DishBoosterTankConfig::commercial_electric(spec.element_w, spec.tank_kg)
    })
    .map_err(|e| format!("dish booster: {e}"))?;
    let layout = PortLayout::new(tank.ports()).map_err(|e| format!("booster ports: {e:?}"))?;
    let mut state = DishBoosterTankState::at_temperature(day.room_k)
        .map_err(|e| format!("booster tank: {e}"))?;
    let cp = tank.config().water_cp_j_kg_k;
    let mut trace = DayTrace::new();
    let mut switch = Switch {
        on_at: None,
        ready: false,
    };
    let stored = |s: &DishBoosterTankState| {
        tank.stored_energy_j(s)
            .map_err(|e| format!("booster tank: {e}"))
    };
    let e_start = stored(&state)?;
    let mut energy_j = e_start;
    let (mut input_j, mut port_j) = (0.0_f64, 0.0_f64);
    let mut was_heating = false;
    // The draw running now or next, the kelvin-kilograms it has taken, and the last to pull.
    let (mut draw, mut drawn_k_kg) = (0usize, 0.0_f64);
    let mut recovery: Option<LoadPull> = None;
    let mut in_use = false;
    let mut t = 0.0_f64;
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let on = switch.update(day, t, &mut trace.events);
        let setpoint = piecewise(&day.setpoints, t, setpoint_k);
        let band_k = setpoint - spec.differential_k;
        let (mut elec_j, mut food_j, mut loss_j) = (0.0, 0.0, 0.0);
        let mut busy = in_use;
        let end = t + dt;
        let mut now = t;
        while now < end - 1.0e-9 {
            let mut sub = (end - now).min(5.0);
            let mut flow_kg_s = 0.0;
            let tank_k = state.tank_temp_k;
            let mut supply_k = tank_k;
            if let Some(w) = day.water.get(draw) {
                if now >= w.at_s - 1.0e-9 {
                    if drawn_k_kg == 0.0 {
                        trace.events.push(DayEvent::LoadIn {
                            at_s: now,
                            load: draw,
                        });
                        recovery = Some(LoadPull {
                            load: draw,
                            at_s: now,
                            low_k: tank_k,
                            dipped: false,
                        });
                    }
                    (busy, in_use) = (true, true);
                    flow_kg_s = w.kg / w.for_s;
                    supply_k = w.in_k;
                    sub = sub.min(w.at_s + w.for_s - now);
                } else {
                    sub = sub.min(w.at_s - now);
                }
            }
            // This schedule supplies rated watts. Unit effort on the electrical port
            // gives exactly that power when on, without assuming a branch voltage.
            let inputs = [
                1.0,
                supply_k,
                day.room_k,
                f64::from(on),
                flow_kg_s,
                setpoint,
            ];
            let mut next = state.clone();
            let mut out = [0.0; 8];
            let receipt = loop {
                if !(sub > 0.0 && now + sub > now) {
                    return Err(format!("booster step cannot advance at {now} s"));
                }
                match tank
                    .propose(&state, sub, &inputs, &mut next, &mut out, cx)
                    .map_err(|e| format!("booster at {now} s: {e}"))?
                {
                    Proposal::Shorten { dt_s } if dt_s < sub => sub = dt_s,
                    Proposal::Shorten { dt_s } => {
                        return Err(format!("booster requested {dt_s} s from {sub} s"));
                    }
                    Proposal::Step(receipt) => {
                        // Resolve the thermostat band to a tenth without duplicating the relay.
                        let moving_w = out[4].max(flow_kg_s * cp * (tank_k - supply_k).abs());
                        let band_j = spec.differential_k * spec.tank_kg * cp;
                        if moving_w > 0.0 && sub > 0.1 * band_j / moving_w {
                            sub = 0.1 * band_j / moving_w;
                        } else {
                            break receipt;
                        }
                    }
                }
            };
            let next_j = stored(&next)?;
            let audit = audit_step(
                tank.ports(),
                &layout,
                sub,
                &inputs,
                &out,
                &receipt,
                energy_j,
                next_j,
            )
            .map_err(|e| format!("booster energy at {now} s: {e:?}"))?;
            let mean_out_k = 0.5 * (tank_k + next.tank_temp_k);
            state = next;
            energy_j = next_j;
            let [_, _, _, tank_k, element_w, rinse_w, loss_w, _] = out;
            if element_w > 0.0 && !was_heating {
                trace.totals.cycles += 1;
            }
            was_heating = element_w > 0.0;
            in_use &= was_heating || flow_kg_s > 0.0;
            now += sub;
            elec_j += element_w * sub;
            loss_j += loss_w * sub;
            food_j += rinse_w * sub;
            port_j += audit.port_energy_in_j;
            trace.totals.max_step_defect_rel = trace
                .totals
                .max_step_defect_rel
                .max(audit.balance_defect_j.abs() / (spec.element_w * sub).max(1.0));
            if on && tank_k >= band_k {
                switch.mark_ready(now, &mut trace.events);
            }
            if let Some(r) = recovery.as_mut() {
                r.low_k = r.low_k.min(tank_k);
                r.dipped |= tank_k < band_k - WATER_AT_K;
            }
            if flow_kg_s > 0.0 {
                let w = &day.water[draw];
                drawn_k_kg += flow_kg_s * sub * mean_out_k;
                if now >= w.at_s + w.for_s - 1.0e-9 {
                    trace.events.push(DayEvent::LoadOut {
                        at_s: now,
                        load: draw,
                        core_k: drawn_k_kg / w.kg,
                        water_loss_fraction: 0.0,
                        crust_mm: 0.0,
                    });
                    (draw, drawn_k_kg) = (draw + 1, 0.0);
                }
            }
            if drawn_k_kg == 0.0
                && let Some(r) = &recovery
                && (!r.dipped || (on && tank_k >= band_k))
            {
                if r.dipped {
                    trace.events.push(DayEvent::Recovered {
                        at_s: now,
                        load: r.load,
                        recovery_s: now - r.at_s,
                        low_k: r.low_k,
                    });
                }
                recovery = None;
            }
        }
        input_j += elec_j;
        let phase = switch.phase(busy);
        let totals = &mut trace.totals;
        let kwh = elec_j / 3.6e6;
        add_energy(totals, phase, kwh, dt);
        totals.electric_kwh += kwh;
        totals.food_kwh += food_j / 3.6e6;
        totals.room_heat_kwh += loss_j / 3.6e6;
        t = end;
        trace.t_s.push(t);
        trace.electric_w.push(elec_j / dt);
        trace.gas_w.push(0.0);
        trace.medium_k.push(state.tank_temp_k);
        trace.room_heat_w.push(loss_j / dt);
        trace.plume_w.push(loss_j / dt);
        trace.radiant_w.push(0.0);
        trace.vapour_kg_s.push(0.0);
        trace.phase.push(phase);
    }
    trace.totals.energy_residual_rel = ((energy_j - e_start) - port_j).abs() / input_j.max(1.0);
    Ok(trace)
}

/// An electric strip lamp over a pass shelf: a round element of a given input under a reflector,
/// facing the shelf below it.
#[derive(Debug, Clone, PartialEq)]
pub struct StripLampSpec {
    /// Element input [W].
    pub element_w: f64,
    /// Element diameter (a sheathed rod's or a quartz tube's) [m].
    pub element_diameter_m: f64,
    /// Its heated length, all elements together [m].
    pub element_length_m: f64,
    /// Its emissivity.
    pub element_emissivity: f64,
    /// Share of the radiation striking the reflector that it absorbs.
    pub reflector_absorptivity: f64,
    /// Width and length of the reflector's opening and of the shelf under it [m].
    pub width_m: f64,
    /// See `width_m`.
    pub length_m: f64,
    /// Opening to shelf [m].
    pub height_m: f64,
    /// Thickness of the shelf's stainless sheet [m].
    pub shelf_sheet_m: f64,
}

impl StripLampSpec {
    fn element_m2(&self) -> f64 {
        PI * self.element_diameter_m * self.element_length_m
    }

    fn opening_m2(&self) -> f64 {
        self.width_m * self.length_m
    }

    /// The opening's emissivity at the element's temperature: half the element's radiation
    /// leaves through it directly and half after the reflector has taken its share.
    fn opening_emissivity(&self) -> f64 {
        self.element_emissivity * self.element_m2() * (1.0 - 0.5 * self.reflector_absorptivity)
            / self.opening_m2()
    }

    /// Refuse a lamp the model cannot represent.
    ///
    /// # Errors
    /// A quantity out of range, or an element with more surface than the opening can pass.
    pub fn validate(&self) -> ApplianceResult<()> {
        for (name, v, high) in [
            ("element_w", self.element_w, 1.0e5),
            ("element_diameter_m", self.element_diameter_m, 0.2),
            ("element_length_m", self.element_length_m, 100.0),
            ("element_emissivity", self.element_emissivity, 1.0),
            ("width_m", self.width_m, 10.0),
            ("length_m", self.length_m, 20.0),
            ("height_m", self.height_m, 5.0),
            ("shelf_sheet_m", self.shelf_sheet_m, 0.05),
        ] {
            if !(v.is_finite() && v > 0.0 && v <= high) {
                return Err(format!(
                    "heat lamp {name} must be positive and at most {high}, got {v}"
                ));
            }
        }
        if self.shelf_sheet_m < 5.0e-4 {
            return Err(format!(
                "heat lamp shelf_sheet_m must be at least 0.0005, got {}",
                self.shelf_sheet_m
            ));
        }
        if !(0.0..=1.0).contains(&self.reflector_absorptivity) {
            return Err(format!(
                "heat lamp reflector_absorptivity {} is not a fraction",
                self.reflector_absorptivity
            ));
        }
        let eps = self.opening_emissivity();
        if eps > 1.0 {
            return Err(format!(
                "the lamp's elements have more surface than its {:.3} m2 opening can pass",
                self.opening_m2()
            ));
        }
        Ok(())
    }
}

/// A strip lamp, its shelf and the room it hangs in.
struct StripLamp<'a> {
    spec: &'a StripLampSpec,
    over_food: HeatLampRun,
    over_shelf: HeatLampRun,
    room_k: f64,
    p_pa: f64,
    shelf_k: f64,
}

/// What a [`StripLamp`]'s element does with its input at one temperature [W].
struct LampBalance {
    element_k: f64,
    /// Radiation the room takes from lamp, shelf and food together.
    to_room_w: f64,
    /// Heat into the reflector and into the air around the element.
    reflector_w: f64,
    air_w: f64,
    /// Radiation the bare shelf takes [W], and each load's food per area [W/m^2].
    shelf_w: f64,
    food_w_m2: Vec<f64>,
}

impl<'a> StripLamp<'a> {
    fn new(spec: &'a StripLampSpec, room_k: f64, room_rh: f64, p_pa: f64) -> ApplianceResult<Self> {
        spec.validate()?;
        let food = HeatLampSpec::pass_heat_lamp(spec.height_m);
        let eps = spec.opening_emissivity();
        // The kitchen around it takes all that reaches it and is large beside the lamp.
        let over = |near: f64, far: f64| {
            HeatLampRun::new(HeatLampSpec {
                width_m: spec.width_m,
                length_m: spec.length_m,
                mounting_height_m: spec.height_m,
                cavity_area_m2: 100.0 * spec.opening_m2(),
                lamp_temp_k: room_k,
                cavity_temp_k: room_k,
                near_ir_emissivities: [eps, near, 1.0],
                far_ir_emissivities: [eps, far, 1.0],
                room_k,
                room_rh,
                h_conv_w_m2_k: 0.0,
                p_pa,
            })
        };
        Ok(Self {
            spec,
            over_food: over(food.near_ir_emissivities[1], food.far_ir_emissivities[1])?,
            over_shelf: over(EMISSIVITY_STAINLESS_POLISHED, EMISSIVITY_STAINLESS_POLISHED)?,
            room_k,
            p_pa,
            shelf_k: room_k,
        })
    }

    /// The element at `element_k` over food covering `cover` (share of the shelf, surface
    /// temperature) and the bare shelf between, and what that takes in all [W].
    fn at(
        &self,
        element_k: f64,
        cover: &[(f64, f64)],
        cx: &Cx<'_>,
    ) -> ApplianceResult<(f64, LampBalance)> {
        let s = self.spec;
        let bare = 1.0 - cover.iter().map(|c| c.0).sum::<f64>();
        let shelf = self.over_shelf.irradiance(element_k, self.shelf_k, cx)?;
        let mut out_w = bare * shelf.lamp_net_heat_w;
        let mut to_room_w = -bare * shelf.cavity_net_heat_w;
        let mut food_w_m2 = Vec::with_capacity(cover.len());
        for &(share, food_k) in cover {
            let food = self.over_food.irradiance(element_k, food_k, cx)?;
            out_w += share * food.lamp_net_heat_w;
            to_room_w -= share * food.cavity_net_heat_w;
            food_w_m2.push(food.absorbed_flux_w_m2);
        }
        let reflector_w = 0.5
            * s.reflector_absorptivity
            * grey_radiation_w(s.element_emissivity, s.element_m2(), element_k, self.room_k);
        // Closer to the room than this the film is the one at it, so that what an unlit element
        // gives off passes through zero without a jump.
        let least_k = 1.0e-6;
        let dt = element_k - self.room_k;
        let film_k = self.room_k + if dt.abs() < least_k { least_k } else { dt };
        let air = air_film(film_k, self.room_k, self.p_pa)?;
        let d = s.element_diameter_m;
        let ra = air.buoyancy * dt.abs().max(least_k) * d.powi(3);
        let round = [CorrelationId::ChurchillChuHorizontalCylinder];
        let h = natural_h(&round, ra, air.pr, air.k, d)?.unwrap_or(0.0);
        let air_w = h * s.element_m2() * dt;
        Ok((
            out_w + reflector_w + air_w,
            LampBalance {
                element_k,
                to_room_w,
                reflector_w,
                air_w,
                shelf_w: bare * shelf.absorbed_power_w,
                food_w_m2,
            },
        ))
    }

    /// The element's temperature giving off exactly `input_w`. Its own heat capacity is left
    /// out: it follows the input at once, where a sheathed rod takes minutes.
    fn balance(
        &self,
        input_w: f64,
        cover: &[(f64, f64)],
        cx: &Cx<'_>,
    ) -> ApplianceResult<LampBalance> {
        let s = self.spec;
        let warmest = cover
            .iter()
            .map(|c| c.1)
            .fold(self.room_k.max(self.shelf_k), f64::max);
        // Start from all its input radiated and none sent back. What it gives off rises ever
        // faster with temperature, so Newton's steps reach the root from either side.
        let radiating = s.opening_emissivity() * s.opening_m2();
        let start_k = (warmest.powi(4) + input_w / (radiating * SIGMA_W_M2_K4))
            .sqrt()
            .sqrt();
        element_giving(input_w, start_k, |k| self.at(k, cover, cx))
    }
}

/// The temperature at which an element gives off exactly `input_w`, from `start_k` by Newton's
/// steps, and what else `at` says of it there.
///
/// # Errors
/// `at` refuses a temperature, or none gives off the input.
fn element_giving<T>(
    input_w: f64,
    start_k: f64,
    at: impl Fn(f64) -> ApplianceResult<(f64, T)>,
) -> ApplianceResult<T> {
    let mut element_k = start_k;
    for _ in 0..200 {
        let (given, b) = at(element_k)?;
        let over = given - input_w;
        if over.abs() <= 1.0e-9 * input_w.max(1.0) {
            return Ok(b);
        }
        let h = 1.0e-4 * element_k;
        let slope = (at(element_k + h)?.0 - given) / h;
        element_k -= over / slope;
    }
    Err(format!("no element temperature gives off its {input_w} W"))
}

/// A food load on the shelf: its index in the day, its body, one piece's face, the shelf it
/// covers, and when it is taken.
struct OnShelf {
    load: usize,
    body: FoodBody,
    face_m2: f64,
    area_m2: f64,
    out_at_s: f64,
}

/// Step a strip lamp through `day`: food loads are one-sided slabs on plates on the shelf under
/// it (the plate passes no heat), taken off at the end of their time. The element runs at the
/// day's setting (full input unless it says otherwise) while switched on, at the temperature
/// that gives off its input as radiation through the opening, into the reflector and into the
/// air. Food takes the lamp's radiation on its top, less what it radiates back, and convects and
/// evaporates into still room air; between the plates the bare shelf does the same without the
/// water. The food shades the shelf under it.
///
/// The medium is the element's temperature. The lamp is ready at once. Room heat is all the
/// input that neither the food nor the shelf holds: reflector and convection to the air,
/// radiation past the shelf to the kitchen, and the latent heat of the food's water.
///
/// # Errors
/// The lamp is refused, the day carries set points or water, a load is not a one-sided slab,
/// the plates do not fit the shelf, or a food, air or radiation model refuses a state.
#[allow(clippy::too_many_lines)]
fn run_strip_lamp_day(
    spec: &StripLampSpec,
    room_rh: f64,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    if !day.setpoints.is_empty() {
        return Err("a heat lamp has no thermostat: give settings, not set points".to_owned());
    }
    for (i, l) in day.loads.iter().enumerate() {
        if !matches!(
            l.food.geometry,
            FoodGeometry::Slab {
                both_faces: false,
                ..
            }
        ) {
            return Err(format!(
                "heat lamp load {i}: the food must be a one-sided slab (its floor on a plate)"
            ));
        }
    }
    let mut lamp = StripLamp::new(spec, day.room_k, room_rh, day.p_pa)?;
    let shelf_m2 = spec.opening_m2();
    let shelf_l = shelf_m2 / (2.0 * (spec.width_m + spec.length_m));
    let shelf_j_k = RHO_SS304_KG_M3 * CP_SS304_300K_J_KG_K * spec.shelf_sheet_m * shelf_m2;
    let h_fg = latent_j_kg(boiling_k(day.p_pa)?)?;
    let mut order: Vec<usize> = (0..day.loads.len()).collect();
    sort_usize_by(&mut order, &mut |a, b| {
        day.loads[a].at_s.total_cmp(&day.loads[b].at_s)
    });
    let mut next_load = 0usize;
    let mut shelf: Vec<OnShelf> = Vec::new();
    let mut trace = DayTrace::new();
    let mut switch = Switch {
        on_at: None,
        ready: false,
    };
    let (mut input_j, mut held_j) = (0.0_f64, 0.0_f64);
    let mut was_lit = false;
    let mut t = 0.0_f64;
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let on = switch.update(day, t, &mut trace.events);
        if on {
            switch.mark_ready(t, &mut trace.events);
        }
        while next_load < order.len() && day.loads[order[next_load]].at_s <= t + 1.0e-9 {
            let i = order[next_load];
            let l = &day.loads[i];
            let FoodGeometry::Slab { area_m2, .. } = l.food.geometry else {
                return Err(format!("heat lamp load {i}: the food must be a slab"));
            };
            let body = FoodBody::new(&l.food, l.t0_k, l.mass_kg)?;
            shelf.push(OnShelf {
                load: i,
                face_m2: area_m2,
                area_m2: body.outer_area_m2(),
                body,
                out_at_s: l.at_s + l.duration_s,
            });
            trace.events.push(DayEvent::LoadIn { at_s: t, load: i });
            next_load += 1;
        }
        let cover: Vec<(f64, f64)> = shelf
            .iter()
            .map(|o| (o.area_m2 / shelf_m2, o.body.surface_k()))
            .collect();
        let covered: f64 = cover.iter().map(|c| c.0).sum();
        if covered > 1.0 {
            return Err(format!(
                "at {t:.0} s the food under the lamp covers {covered:.2} of its shelf"
            ));
        }
        let elec_w = if on {
            piecewise(&day.settings, t, 1.0) * spec.element_w
        } else {
            0.0
        };
        if elec_w > 0.0 && !was_lit {
            trace.totals.cycles += 1;
        }
        was_lit = elec_w > 0.0;
        let b = lamp.balance(elec_w, &cover, cx)?;
        let (mut food_j, mut water_kg) = (0.0_f64, 0.0_f64);
        let mut plume_w = b.air_w + b.reflector_w;
        for (o, &q_rad) in shelf.iter_mut().zip(&b.food_w_m2) {
            let l = 0.5 * (o.face_m2 / PI).sqrt();
            let top_k = o.body.surface_k();
            let boundary = Boundary {
                inner: Surface::Insulated,
                outer: Surface::AirWithIrradiance {
                    t_k: day.room_k,
                    rh: room_rh,
                    h_w_m2_k: plate_h_w_m2_k(l, true, top_k, day.room_k, day.p_pa)?,
                    q_rad_w_m2: q_rad,
                },
                p_pa: day.p_pa,
            };
            let fs = o.body.step(dt, boundary, cx)?;
            food_j += fs.heat_in_j;
            water_kg += fs.water_out_kg;
            // What the lamp gave the food and the food did not keep went into the air over it.
            plume_w += q_rad * o.area_m2 - fs.heat_in_j / dt;
        }
        // The bare shelf's top and all its underside meet the room.
        let bare_m2 = shelf_m2 * (1.0 - covered);
        let warm = lamp.shelf_k - day.room_k;
        let top_w =
            plate_h_w_m2_k(shelf_l, true, lamp.shelf_k, day.room_k, day.p_pa)? * bare_m2 * warm;
        let under_w =
            plate_h_w_m2_k(shelf_l, false, lamp.shelf_k, day.room_k, day.p_pa)? * shelf_m2 * warm;
        let eps = EMISSIVITY_STAINLESS_POLISHED;
        let under_radiant_w = grey_radiation_w(eps, shelf_m2, lamp.shelf_k, day.room_k);
        let shelf_w = b.shelf_w - top_w - under_w - under_radiant_w;
        let shelf_was_k = lamp.shelf_k;
        lamp.shelf_k += shelf_w * dt / shelf_j_k;
        plume_w += top_w + under_w;
        let radiant_w = b.to_room_w + under_radiant_w;
        let vapour_kg_s = water_kg / dt;
        let room_w = plume_w + radiant_w + vapour_kg_s * h_fg;
        input_j += elec_w * dt;
        held_j += food_j + (lamp.shelf_k - shelf_was_k) * shelf_j_k + (plume_w + radiant_w) * dt;
        let phase = switch.phase(!shelf.is_empty());
        let totals = &mut trace.totals;
        let kwh = elec_w * dt / 3.6e6;
        add_energy(totals, phase, kwh, dt);
        totals.electric_kwh += kwh;
        totals.food_kwh += food_j / 3.6e6;
        totals.room_heat_kwh += room_w * dt / 3.6e6;
        totals.food_water_out_kg += water_kg;
        t += dt;
        trace.t_s.push(t);
        trace.electric_w.push(elec_w);
        trace.gas_w.push(0.0);
        trace.medium_k.push(b.element_k);
        trace.room_heat_w.push(room_w);
        trace.plume_w.push(plume_w);
        trace.radiant_w.push(radiant_w);
        trace.vapour_kg_s.push(vapour_kg_s);
        trace.phase.push(phase);
        let mut k = 0;
        while k < shelf.len() {
            if shelf[k].out_at_s <= t + 1.0e-9 {
                let o = shelf.remove(k);
                trace.events.push(DayEvent::LoadOut {
                    at_s: t,
                    load: o.load,
                    core_k: o.body.slab_temperature_at_k(0.5),
                    water_loss_fraction: o.body.water_out_kg() / o.body.initial_water_kg(),
                    crust_mm: o.body.crust_mm(),
                });
            } else {
                k += 1;
            }
        }
    }
    trace.totals.energy_residual_rel = (held_j - input_j).abs() / input_j.max(1.0);
    Ok(trace)
}

// ---------------------------------------------------------------------------------------------
// Water baths, toasters and air fryers
// ---------------------------------------------------------------------------------------------

/// A sous vide water bath: a rectangular tub of water on a counter, its circulator holding the
/// water at the set point with just the power that takes. The tub's floor loses nothing: it
/// stands on the counter.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterBathSpec {
    /// Circulator's most input [W].
    pub element_w: f64,
    /// Tub's inside width, length and height [m].
    pub tub_m: [f64; 3],
    /// Water it is filled with [kg].
    pub water_kg: f64,
    /// Thickness of the tub's wall and of its lid [m].
    pub wall_m: f64,
    /// Their conductivity [W/(m K)].
    pub wall_w_m_k: f64,
    /// Their emissivity.
    pub skin_emissivity: f64,
    /// Heat capacity of tub, lid and circulator, which follow the water [J/K].
    pub tub_j_k: f64,
    /// Share of the water's surface left open to the room; the rest is under a lid or floating
    /// balls, which let no vapour out.
    pub open_share: f64,
}

impl WaterBathSpec {
    /// Refuse a bath the model cannot represent.
    ///
    /// # Errors
    /// A quantity out of range, or more water than the tub holds.
    pub fn validate(&self) -> ApplianceResult<()> {
        let [w, l, h] = self.tub_m;
        for (name, v, high) in [
            ("element_w", self.element_w, 1.0e5),
            ("tub width", w, 3.0),
            ("tub length", l, 3.0),
            ("tub height", h, 2.0),
            ("water_kg", self.water_kg, 2_000.0),
            ("wall_m", self.wall_m, 0.2),
            ("wall_w_m_k", self.wall_w_m_k, 400.0),
            ("skin_emissivity", self.skin_emissivity, 1.0),
            ("tub_j_k", self.tub_j_k, 1.0e7),
        ] {
            if !(v.is_finite() && v > 0.0 && v <= high) {
                return Err(format!(
                    "water bath {name} must be positive and at most {high}, got {v}"
                ));
            }
        }
        if !(0.0..=1.0).contains(&self.open_share) {
            return Err(format!(
                "water bath open_share {} is not a fraction",
                self.open_share
            ));
        }
        self.holds(0.0)
    }

    /// Refuse the water with `food_kg` of food in it, taken as dense as water, if it runs over.
    fn holds(&self, food_kg: f64) -> ApplianceResult<()> {
        let litres = self.tub_m.iter().product::<f64>() * 1.0e3;
        let kg = self.water_kg + food_kg;
        if kg > litres {
            return Err(format!(
                "{kg:.1} kg of water and food run over a tub of {litres:.1} L"
            ));
        }
        Ok(())
    }
}

/// A bath through its day: its water, the tub that follows it, and the room around it.
struct WaterBath<'a> {
    spec: &'a WaterBathSpec,
    surface: WaterSurface,
    water: BoilingVesselRun,
    tub_k: f64,
    /// Outside of the wall and of the lid [K].
    skin_k: [f64; 2],
}

impl<'a> WaterBath<'a> {
    fn new(spec: &'a WaterBathSpec, room_k: f64, room_rh: f64, p_pa: f64) -> ApplianceResult<Self> {
        spec.validate()?;
        let [w, l, h] = spec.tub_m;
        let area = w * l;
        let boiling = cookware_boiling_curve(
            "cookware-ss304",
            false,
            2.0 * (area / PI).sqrt(),
            BoilingFluidKindV1::PureWater,
            p_pa,
        )?;
        let water = BoilingVesselRun::of(
            MultiphaseVesselConfig {
                base_area_m2: area,
                free_surface_area_m2: area,
                fond_area_m2: area,
                vessel_height_m: h,
                ..MultiphaseVesselConfig::stockpot_default()
            },
            boiling,
            VesselInitialStateV1::water(spec.water_kg, room_k),
            1.0e-3 * spec.water_kg,
            1.0e3,
        )?;
        Ok(Self {
            spec,
            surface: WaterSurface {
                area_m2: area,
                l_m: area / (2.0 * (w + l)),
                room_k,
                room_rh,
                p_pa,
                t_boil_k: boiling_k(p_pa)?,
            },
            water,
            tub_k: room_k,
            skin_k: [room_k; 2],
        })
    }

    fn stored_j(&self) -> ApplianceResult<f64> {
        let water = self
            .water
            .vessel()
            .stored_energy_j(&self.water.state)
            .map_err(|e| format!("bath water: {e:?}"))?;
        Ok(water + self.spec.tub_j_k * self.tub_k)
    }

    /// What wall, lid and open water give the room, and the vapour off the open water [kg/s].
    ///
    /// The wall beside the water is at the water's temperature inside; so are, under a cover, the
    /// wall above it and the cover itself, where vapour condenses and runs back.
    fn loss(&mut self) -> ApplianceResult<(RoomLoss, f64)> {
        let s = self.spec;
        let WaterSurface { room_k, p_pa, .. } = self.surface;
        let water_k = self.water.state.t_liq_k;
        let g = s.wall_w_m_k / s.wall_m;
        let eps = s.skin_emissivity;
        let round = 2.0 * (s.tub_m[0] + s.tub_m[1]);
        let level = self.water.vessel().liquid_height_m(&self.water.state);
        let warm_h = level + (1.0 - s.open_share) * (s.tub_m[2] - level).max(0.0);
        let side_m2 = round * warm_h;
        let (skin, side) = through_wall(
            (water_k, room_k),
            g * side_m2,
            (eps, side_m2),
            self.skin_k[0],
            |k| {
                let all = side_loss_w(k, room_k, round / PI, warm_h, eps, p_pa, &mut 0)?;
                let radiant_w = grey_radiation_w(eps, side_m2, k, room_k);
                Ok(RoomLoss {
                    air_w: all - radiant_w,
                    radiant_w,
                })
            },
        )?;
        self.skin_k[0] = skin;
        let mut loss = side;
        let lid_m2 = (1.0 - s.open_share) * self.surface.area_m2;
        if lid_m2 > 0.0 {
            let (skin, lid) = through_wall(
                (water_k, room_k),
                g * lid_m2,
                (eps, lid_m2),
                self.skin_k[1],
                |k| {
                    let h = plate_h_w_m2_k(self.surface.l_m, true, k, room_k, p_pa)?;
                    Ok(RoomLoss {
                        air_w: h * lid_m2 * (k - room_k),
                        radiant_w: grey_radiation_w(eps, lid_m2, k, room_k),
                    })
                },
            )?;
            self.skin_k[1] = skin;
            loss.air_w += lid.air_w;
            loss.radiant_w += lid.radiant_w;
        }
        let mut vapour_kg_s = 0.0;
        if s.open_share > 0.0 {
            let (open, vapour, _) = self.surface.open_loss(water_k)?;
            loss.air_w += s.open_share * open.air_w;
            loss.radiant_w += s.open_share * open.radiant_w;
            vapour_kg_s = s.open_share * vapour;
        }
        Ok((loss, vapour_kg_s))
    }

    /// Coefficient [W/(m^2 K)] from the water to a bag of `piece_m` across at `face_k`: natural
    /// convection beside an upright plate. The circulator's own stream is left out; the food's
    /// inside holds back many times more.
    fn bag_h_w_m2_k(&self, face_k: f64, piece_m: f64) -> ApplianceResult<f64> {
        let water_k = self.water.state.t_liq_k;
        let film = water_film(face_k.max(273.16), water_k, self.surface.p_pa)?;
        let upright = [CorrelationId::ChurchillChuVerticalPlate];
        let pr = film.nu / film.alpha;
        Ok(
            natural_h(&upright, film.rayleigh(piece_m), pr, film.k, piece_m)?
                .unwrap_or(film.k / piece_m),
        )
    }
}

/// One piece of `geometry`, its longest side or diameter [m].
fn piece_across_m(geometry: FoodGeometry) -> f64 {
    match geometry {
        FoodGeometry::Slab { area_m2, .. } => area_m2.sqrt(),
        FoodGeometry::Cylinder { length_m, .. } => length_m,
        FoodGeometry::Sphere { radius_m } | FoodGeometry::Spheroid { radius_m, .. } => {
            2.0 * radius_m
        }
    }
}

/// A bag in a water bath: its index in the day, its food, how wide a piece is, when it went in
/// and comes out, and whether its centre has arrived.
struct InBath {
    load: usize,
    body: FoodBody,
    piece_m: f64,
    in_at_s: f64,
    out_at_s: f64,
    through: bool,
}

/// Step a water bath through `day`. The water starts at the room's temperature. While switched on
/// the circulator gives what brings the water to the day's set point (else `setpoint_k`), at most
/// `element_w`; it never overshoots. Food loads are sealed in bags without air: heat crosses
/// their faces, water does not, so what the food loses stays in the bag.
///
/// The medium is the water. The bath is ready within half a kelvin of its set point, and a load
/// that pulled it below that has recovered when it is back. A load is through when its centre
/// comes within half a kelvin of the set point ([`DayEvent::Through`]). Room heat is the wall's
/// and the cover's convection and radiation and, off open water, that and the latent heat.
///
/// # Errors
/// The bath, its set points or humidity are refused, the day carries burner settings, the food
/// makes the tub run over, more than half the water has evaporated, or a water, air or food
/// model refuses a state.
#[allow(clippy::too_many_lines)]
fn run_water_bath_day(
    spec: &WaterBathSpec,
    setpoint_k: f64,
    room_rh: f64,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    if !day.settings.is_empty() {
        return Err("a water bath day takes no burner settings: its thermostat decides".to_owned());
    }
    if !(0.0..=1.0).contains(&room_rh) {
        return Err(format!(
            "water bath room humidity {room_rh} is not a fraction"
        ));
    }
    let mut bath = WaterBath::new(spec, day.room_k, room_rh, day.p_pa)?;
    for sp in std::iter::once(setpoint_k).chain(day.setpoints.iter().map(|&(_, s)| s)) {
        if !(sp.is_finite() && sp > day.room_k && sp < bath.surface.t_boil_k - 2.0) {
            return Err(format!(
                "water bath set point {sp} K must lie above the room and 2 K under the boil"
            ));
        }
    }
    let mut order: Vec<usize> = (0..day.loads.len()).collect();
    sort_usize_by(&mut order, &mut |a, b| {
        day.loads[a].at_s.total_cmp(&day.loads[b].at_s)
    });
    let mut next_load = 0usize;
    let mut bags: Vec<InBath> = Vec::new();
    let mut recovery: Option<LoadPull> = None;
    let mut trace = DayTrace::new();
    let mut switch = Switch {
        on_at: None,
        ready: false,
    };
    let e_start = bath.stored_j()?;
    let (mut input_j, mut port_j) = (0.0_f64, 0.0_f64);
    let mut was_heating = false;
    let mut t = 0.0_f64;
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let on = switch.update(day, t, &mut trace.events);
        while next_load < order.len() && day.loads[order[next_load]].at_s <= t + 1.0e-9 {
            let i = order[next_load];
            let l = &day.loads[i];
            bags.push(InBath {
                load: i,
                body: FoodBody::new(&l.food, l.t0_k, l.mass_kg)?,
                piece_m: piece_across_m(l.food.geometry),
                in_at_s: t,
                out_at_s: l.at_s + l.duration_s,
                through: false,
            });
            spec.holds(bags.iter().map(|b| day.loads[b.load].mass_kg).sum())?;
            recovery = Some(LoadPull {
                load: i,
                at_s: t,
                low_k: bath.water.state.t_liq_k,
                dipped: false,
            });
            trace.events.push(DayEvent::LoadIn { at_s: t, load: i });
            next_load += 1;
        }
        let setpoint = piecewise(&day.setpoints, t, setpoint_k);
        let phase = switch.phase(!bags.is_empty() || recovery.is_some());
        let (mut elec_j, mut food_j, mut vapour_kg, mut latent_j) = (0.0, 0.0, 0.0, 0.0);
        let (mut air_j, mut radiant_j) = (0.0, 0.0);
        let mut done = 0.0_f64;
        while done < dt - 1.0e-9 {
            let sub = (dt - done).min(10.0);
            let water_k = bath.water.state.t_liq_k;
            let (loss, vapour_kg_s) = bath.loss()?;
            let mut into_food_j = 0.0;
            for b in &mut bags {
                let h_c_w_m2_k = bath.bag_h_w_m2_k(b.body.surface_k(), b.piece_m)?;
                let bag = Surface::Contact {
                    t_k: water_k,
                    h_c_w_m2_k,
                };
                into_food_j += b
                    .body
                    .step(sub, Boundary::all(bag, day.p_pa), cx)?
                    .heat_in_j;
                if !b.through && b.body.core_k() >= setpoint - WATER_AT_K {
                    b.through = true;
                    trace.events.push(DayEvent::Through {
                        at_s: t + done + sub,
                        load: b.load,
                        after_s: t + done + sub - b.in_at_s,
                    });
                }
            }
            let h_liquid = bath.water.water_enthalpy_j_kg(water_k)?;
            let h_fg = latent_j_kg(water_k)?;
            let water_j_k = bath.water.state.active_liquid_mass_kg()
                * (bath.water.water_enthalpy_j_kg(water_k + 1.0)? - h_liquid);
            let all_j_k = water_j_k + spec.tub_j_k;
            let out_w = loss.total() + into_food_j / sub + vapour_kg_s * h_fg;
            let element_w = if on {
                (all_j_k * (setpoint - water_k) / sub + out_w).clamp(0.0, spec.element_w)
            } else {
                0.0
            };
            // The tub ends the step where the water does.
            let end_k = water_k + (element_w - out_w) * sub / all_j_k;
            let tub_w = spec.tub_j_k * (end_k - bath.tub_k) / sub;
            let water_w = element_w - loss.total() - into_food_j / sub - tub_w;
            let mut stream = [0.0; LIQUID_STREAM_WIDTH];
            stream[STREAM_MASS_RATE] = -vapour_kg_s;
            stream[STREAM_ENTHALPY_RATE] = -vapour_kg_s * (h_liquid + h_fg);
            stream[STREAM_CARRIED] = -vapour_kg_s;
            let mut left = sub;
            let mut streams_in_j = 0.0;
            while left > 1.0e-9 {
                let moved = bath
                    .water
                    .commit(left, water_w, stream, 0.0, day.p_pa, cx)?;
                left -= moved.dt_s;
                streams_in_j += moved.streams_in_j;
                vapour_kg += moved.steam_out_kg;
                let scale = (element_w.abs() * sub).max(1.0);
                let defect = moved.balance_defect_j.abs() / scale;
                trace.totals.max_step_defect_rel = trace.totals.max_step_defect_rel.max(defect);
            }
            bath.tub_k = end_k;
            done += sub;
            if element_w > 0.0 && !was_heating {
                trace.totals.cycles += 1;
            }
            was_heating = element_w > 0.0;
            elec_j += element_w * sub;
            food_j += into_food_j;
            air_j += loss.air_w * sub;
            radiant_j += loss.radiant_w * sub;
            vapour_kg += vapour_kg_s * sub;
            latent_j += vapour_kg_s * h_fg * sub;
            port_j += (element_w - loss.total()) * sub - into_food_j + streams_in_j;
        }
        if bath.water.state.active_liquid_mass_kg() < 0.5 * spec.water_kg {
            return Err(format!(
                "half the water bath's water has evaporated by {:.0} s: cover it or use a \
                 larger one",
                t + dt
            ));
        }
        t += dt;
        let water_k = bath.water.state.t_liq_k;
        input_j += elec_j;
        let room_j = air_j + radiant_j + latent_j;
        let totals = &mut trace.totals;
        let kwh = elec_j / 3.6e6;
        add_energy(totals, phase, kwh, dt);
        totals.electric_kwh += kwh;
        totals.food_kwh += food_j / 3.6e6;
        totals.room_heat_kwh += room_j / 3.6e6;
        totals.boiled_off_kg += vapour_kg;
        trace.t_s.push(t);
        trace.electric_w.push(elec_j / dt);
        trace.gas_w.push(0.0);
        trace.medium_k.push(water_k);
        trace.room_heat_w.push(room_j / dt);
        trace.plume_w.push(air_j / dt);
        trace.radiant_w.push(radiant_j / dt);
        trace.vapour_kg_s.push(vapour_kg / dt);
        trace.phase.push(phase);
        let mut k = 0;
        while k < bags.len() {
            if bags[k].out_at_s <= t + 1.0e-9 {
                let b = bags.remove(k);
                trace.events.push(DayEvent::LoadOut {
                    at_s: t,
                    load: b.load,
                    core_k: b.body.core_k(),
                    water_loss_fraction: b.body.water_loss_fraction(),
                    crust_mm: b.body.crust_mm(),
                });
            } else {
                k += 1;
            }
        }
        let in_band = on && water_k >= setpoint - WATER_AT_K;
        if in_band {
            switch.mark_ready(t, &mut trace.events);
        }
        if let Some(r) = recovery.as_mut() {
            r.low_k = r.low_k.min(water_k);
            r.dipped |= !in_band;
        }
        if let Some(r) = recovery
            && (in_band || bags.is_empty())
        {
            if r.dipped && in_band {
                trace.events.push(DayEvent::Recovered {
                    at_s: t,
                    load: r.load,
                    recovery_s: t - r.at_s,
                    low_k: r.low_k,
                });
            }
            if r.dipped || bags.is_empty() {
                recovery = None;
            }
        }
    }
    trace.totals.energy_residual_rel =
        ((bath.stored_j()? - e_start) - port_j).abs() / input_j.max(1.0);
    Ok(trace)
}

/// A toaster: planes of round elements before a reflector, one on each side of every slice, in a
/// sheet-metal case. A slice hangs in a slot or lies on a conveyor's belt; the model is the same.
#[derive(Debug, Clone, PartialEq)]
pub struct ToasterSpec {
    /// Input of all elements together [W].
    pub element_w: f64,
    /// Slices it toasts at once, each between two planes of elements.
    pub slices: usize,
    /// Width and height of the plane of elements that faces one side of a slice [m].
    pub plane_m: [f64; 2],
    /// Plane of elements to the slice's face [m].
    pub gap_m: f64,
    /// Element diameter [m].
    pub element_diameter_m: f64,
    /// Heated length of all elements together [m].
    pub element_length_m: f64,
    /// Element emissivity.
    pub element_emissivity: f64,
    /// Share of the radiation striking the reflectors that they absorb.
    pub reflector_absorptivity: f64,
    /// Mass of the case and the works that warm with it, as stainless steel [kg].
    pub case_kg: f64,
    /// Outside surface of the case [m^2].
    pub case_m2: f64,
    /// Emissivity of the case outside.
    pub case_emissivity: f64,
    /// Whether the elements run whenever it is switched on (a conveyor) or only with bread in.
    pub always_on: bool,
}

/// Loss of a slot's air stream in dynamic heads of the stream: entry (half a head) and exit (one).
const SLOT_LOSS_HEADS: f64 = 1.5;

impl ToasterSpec {
    /// Area of all planes of elements together [m^2].
    fn planes_m2(&self) -> f64 {
        2.0 * self.slices as f64 * self.plane_m[0] * self.plane_m[1]
    }

    fn element_m2(&self) -> f64 {
        PI * self.element_diameter_m * self.element_length_m
    }

    /// A plane's emissivity at the elements' temperature, as [`StripLampSpec`]'s opening: half
    /// the elements' radiation leaves directly and half after the reflector has taken its share.
    fn plane_emissivity(&self) -> f64 {
        self.element_emissivity * self.element_m2() * (1.0 - 0.5 * self.reflector_absorptivity)
            / self.planes_m2()
    }

    /// Refuse a toaster the model cannot represent.
    ///
    /// # Errors
    /// A quantity out of range, or elements with more surface than their planes can pass.
    pub fn validate(&self) -> ApplianceResult<()> {
        for (name, v, high) in [
            ("element_w", self.element_w, 1.0e5),
            ("slices", self.slices as f64, 100.0),
            ("plane width", self.plane_m[0], 1.0),
            ("plane height", self.plane_m[1], 1.0),
            ("gap_m", self.gap_m, 0.5),
            ("element_diameter_m", self.element_diameter_m, 0.05),
            ("element_length_m", self.element_length_m, 200.0),
            ("element_emissivity", self.element_emissivity, 1.0),
            ("case_kg", self.case_kg, 500.0),
            ("case_m2", self.case_m2, 20.0),
            ("case_emissivity", self.case_emissivity, 1.0),
        ] {
            if !(v.is_finite() && v > 0.0 && v <= high) {
                return Err(format!(
                    "toaster {name} must be positive and at most {high}, got {v}"
                ));
            }
        }
        if !(0.0..=1.0).contains(&self.reflector_absorptivity) {
            return Err(format!(
                "toaster reflector_absorptivity {} is not a fraction",
                self.reflector_absorptivity
            ));
        }
        if self.plane_emissivity() > 1.0 {
            return Err(format!(
                "the toaster's elements have more surface than their {:.3} m2 of planes can pass",
                self.planes_m2()
            ));
        }
        Ok(())
    }
}

/// A toaster at one moment: its enclosure of a plane, a slice's face and the slot's sides, the
/// room, its case and the air that rises through its slots.
struct Toaster<'a> {
    spec: &'a ToasterSpec,
    slot: HeatLampRun,
    room_k: f64,
    p_pa: f64,
    case_k: f64,
    /// Warming of the air on its way through the slots [K].
    air_rise_k: f64,
}

/// What a [`Toaster`]'s elements do with their input [W].
struct ToasterBalance {
    /// Radiation the case takes, the reflectors' share included.
    case_w: f64,
    /// Convection from the elements to the slots' air.
    air_w: f64,
    /// Radiation each load's faces take per area [W/m^2].
    food_w_m2: Vec<f64>,
}

impl<'a> Toaster<'a> {
    fn new(spec: &'a ToasterSpec, room_k: f64, room_rh: f64, p_pa: f64) -> ApplianceResult<Self> {
        spec.validate()?;
        let lamp = HeatLampSpec::pass_heat_lamp(spec.gap_m);
        let eps = spec.plane_emissivity();
        let [w, h] = spec.plane_m;
        // Of the slot's four narrow sides, the top is open and passes all that reaches it. What
        // goes out there is counted with the case, whose steel the other three are.
        let open = w / (2.0 * (w + h));
        let side = |steel: f64| open + (1.0 - open) * steel;
        let slot = HeatLampRun::new(HeatLampSpec {
            width_m: w,
            length_m: h,
            mounting_height_m: spec.gap_m,
            cavity_area_m2: 2.0 * (w + h) * spec.gap_m,
            lamp_temp_k: room_k,
            cavity_temp_k: room_k,
            near_ir_emissivities: [
                eps,
                lamp.near_ir_emissivities[1],
                side(lamp.near_ir_emissivities[2]),
            ],
            far_ir_emissivities: [
                eps,
                lamp.far_ir_emissivities[1],
                side(lamp.far_ir_emissivities[2]),
            ],
            room_k,
            room_rh,
            h_conv_w_m2_k: 0.0,
            p_pa,
        })?;
        Ok(Self {
            spec,
            slot,
            room_k,
            p_pa,
            case_k: room_k,
            air_rise_k: 0.0,
        })
    }

    /// The air beside a slice [K]: halfway up, it has warmed by half its rise.
    fn air_k(&self) -> f64 {
        self.room_k + 0.5 * self.air_rise_k
    }

    /// The elements at `element_k` before slices that take `cover` (share of the planes, surface
    /// temperature) of them, and what that takes in all [W]. An empty stretch of plane faces the
    /// one across the slot, as hot as itself, so both together lose just what the sides take.
    fn at(
        &self,
        element_k: f64,
        cover: &[(f64, f64)],
        cx: &Cx<'_>,
    ) -> ApplianceResult<(f64, ToasterBalance)> {
        let s = self.spec;
        let [w, h] = s.plane_m;
        let planes = s.planes_m2() / (w * h);
        let bare = 1.0 - cover.iter().map(|c| c.0).sum::<f64>();
        let empty = self
            .slot
            .irradiance_in(element_k, element_k, self.case_k, cx)?;
        let to_sides_w = -0.5 * planes * bare * empty.cavity_net_heat_w;
        let (mut out_w, mut case_w) = (to_sides_w, to_sides_w);
        let mut food_w_m2 = Vec::with_capacity(cover.len());
        for &(share, food_k) in cover {
            let r = self
                .slot
                .irradiance_in(element_k, food_k, self.case_k, cx)?;
            out_w += planes * share * r.lamp_net_heat_w;
            case_w -= planes * share * r.cavity_net_heat_w;
            food_w_m2.push(r.absorbed_flux_w_m2);
        }
        let reflector_w = 0.5
            * s.reflector_absorptivity
            * grey_radiation_w(s.element_emissivity, s.element_m2(), element_k, self.case_k);
        let air_k = self.air_k();
        // As the strip lamp's: closer than this the film is the one at it.
        let least_k = 1.0e-6;
        let dt = element_k - air_k;
        let film_k = air_k + if dt.abs() < least_k { least_k } else { dt };
        let air = air_film(film_k, air_k, self.p_pa)?;
        let d = s.element_diameter_m;
        let ra = air.buoyancy * dt.abs().max(least_k) * d.powi(3);
        let round = [CorrelationId::ChurchillChuHorizontalCylinder];
        let film_h = natural_h(&round, ra, air.pr, air.k, d)?.unwrap_or(air.k / d);
        let air_w = film_h * s.element_m2() * dt;
        Ok((
            out_w + reflector_w + air_w,
            ToasterBalance {
                case_w: case_w + reflector_w,
                air_w,
                food_w_m2,
            },
        ))
    }

    /// The elements' balance at `input_w`: the temperature that gives it off. Their own heat
    /// capacity is left out.
    fn balance(
        &self,
        input_w: f64,
        cover: &[(f64, f64)],
        cx: &Cx<'_>,
    ) -> ApplianceResult<ToasterBalance> {
        let warmest = cover
            .iter()
            .map(|c| c.1)
            .fold(self.room_k.max(self.case_k), f64::max);
        let radiating = self.spec.plane_emissivity() * self.spec.planes_m2();
        let start_k = (warmest.powi(4) + input_w / (radiating * SIGMA_W_M2_K4))
            .sqrt()
            .sqrt();
        element_giving(input_w, start_k, |k| self.at(k, cover, cx))
    }

    /// How much the slots' air warms when it takes `air_w`: it rises through the slots' free
    /// section by its own buoyancy against the entry and exit losses.
    fn rise_k(&self, air_w: f64) -> ApplianceResult<f64> {
        if air_w <= 0.0 {
            return Ok(0.0);
        }
        let s = self.spec;
        let air = GasState::try_new(&GasSpec::dry_air_ussa1976(), self.room_k, self.p_pa)
            .map_err(|e| format!("USSA 1976 dry air at {} K: {e:?}", self.room_k))?;
        let section = 2.0 * s.gap_m * s.plane_m[0] * s.slices as f64;
        let speed_per_root_k =
            (2.0 * G0_M_S2 * s.plane_m[1] / (SLOT_LOSS_HEADS * self.room_k)).sqrt();
        let per = air.density * air.specific_heat_cp * section * speed_per_root_k;
        Ok((air_w / per).powf(2.0 / 3.0))
    }

    /// What the case gives the room [W]: an upright wall of its area.
    fn case_loss(&self) -> ApplianceResult<RoomLoss> {
        let s = self.spec;
        // A box as high as each of its five free sides is wide.
        let h = (s.case_m2 / 5.0).sqrt();
        let (eps, room_k) = (s.case_emissivity, self.room_k);
        let all = side_loss_w(
            self.case_k,
            room_k,
            s.case_m2 / (PI * h),
            h,
            eps,
            self.p_pa,
            &mut 0,
        )?;
        let radiant_w = grey_radiation_w(eps, s.case_m2, self.case_k, room_k);
        Ok(RoomLoss {
            air_w: all - radiant_w,
            radiant_w,
        })
    }
}

/// Step a toaster through `day`. Food loads are slices (two-faced slabs), in for their time. The
/// elements run at the day's setting (full input unless it says otherwise) while it is switched
/// on and, unless it is [`always_on`](ToasterSpec::always_on), only with bread in, at the
/// temperature that gives off their input: as radiation to the bread and the case, and to the air
/// that rises through the slots. The case warms with its share and gives it to the room.
///
/// The medium is the case. The toaster is ready at once. Room heat is all the input neither the
/// bread nor the case holds, and the latent heat of the bread's water.
///
/// # Errors
/// The toaster is refused, the day carries set points, a load is not a two-faced slab or larger
/// than its plane, more slices are in than fit, or a food, air or radiation model refuses a
/// state.
#[allow(clippy::too_many_lines)]
fn run_toaster_day(
    spec: &ToasterSpec,
    room_rh: f64,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    if !day.setpoints.is_empty() {
        return Err("a toaster has no thermostat: give settings, not set points".to_owned());
    }
    if !(0.0..=1.0).contains(&room_rh) {
        return Err(format!("toaster room humidity {room_rh} is not a fraction"));
    }
    let plane_m2 = spec.plane_m[0] * spec.plane_m[1];
    for (i, l) in day.loads.iter().enumerate() {
        match l.food.geometry {
            FoodGeometry::Slab {
                both_faces: true,
                area_m2,
                ..
            } if area_m2 <= plane_m2 * (1.0 + 1.0e-9) => {}
            FoodGeometry::Slab {
                both_faces: true, ..
            } => {
                return Err(format!(
                    "toaster load {i}: a slice is larger than the {plane_m2:.4} m2 of elements \
                     facing it"
                ));
            }
            _ => {
                return Err(format!(
                    "toaster load {i}: the food must be slices heated on both faces"
                ));
            }
        }
    }
    let mut toaster = Toaster::new(spec, day.room_k, room_rh, day.p_pa)?;
    let case_j_k = spec.case_kg * CP_SS304_400K_J_KG_K;
    let h_fg = latent_j_kg(boiling_k(day.p_pa)?)?;
    let vapour_pa = room_rh * saturation_vapor_pressure_water_pa(day.room_k);
    let mut order: Vec<usize> = (0..day.loads.len()).collect();
    sort_usize_by(&mut order, &mut |a, b| {
        day.loads[a].at_s.total_cmp(&day.loads[b].at_s)
    });
    let mut next_load = 0usize;
    let mut slots: Vec<OnShelf> = Vec::new();
    let mut trace = DayTrace::new();
    let mut switch = Switch {
        on_at: None,
        ready: false,
    };
    let (mut input_j, mut held_j) = (0.0_f64, 0.0_f64);
    let mut was_lit = false;
    let mut t = 0.0_f64;
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let on = switch.update(day, t, &mut trace.events);
        if on {
            switch.mark_ready(t, &mut trace.events);
        }
        while next_load < order.len() && day.loads[order[next_load]].at_s <= t + 1.0e-9 {
            let i = order[next_load];
            let l = &day.loads[i];
            let body = FoodBody::new(&l.food, l.t0_k, l.mass_kg)?;
            slots.push(OnShelf {
                load: i,
                face_m2: 0.5 * body.outer_area_m2(),
                area_m2: body.outer_area_m2(),
                body,
                out_at_s: l.at_s + l.duration_s,
            });
            trace.events.push(DayEvent::LoadIn { at_s: t, load: i });
            next_load += 1;
        }
        let covered: f64 = slots.iter().map(|o| o.area_m2).sum::<f64>() / spec.planes_m2();
        if covered > 1.0 + 1.0e-9 {
            return Err(format!(
                "at {t:.0} s the slices in the toaster take {covered:.2} of its {} places",
                spec.slices
            ));
        }
        let elec_w = if on && (spec.always_on || !slots.is_empty()) {
            piecewise(&day.settings, t, 1.0) * spec.element_w
        } else {
            0.0
        };
        if elec_w > 0.0 && !was_lit {
            trace.totals.cycles += 1;
        }
        was_lit = elec_w > 0.0;
        let phase = switch.phase(!slots.is_empty());
        let (mut food_j, mut water_kg, mut air_j, mut radiant_j) = (0.0, 0.0, 0.0, 0.0);
        let case_was_k = toaster.case_k;
        let longest = if slots.is_empty() { 5.0 } else { 1.0 };
        let mut done = 0.0_f64;
        while done < dt - 1.0e-9 {
            let sub = (dt - done).min(longest);
            let cover: Vec<(f64, f64)> = slots
                .iter()
                .map(|o| (o.area_m2 / spec.planes_m2(), o.body.surface_k()))
                .collect();
            let b = toaster.balance(elec_w, &cover, cx)?;
            let air_k = toaster.air_k();
            let mut stream_w = b.air_w;
            for (o, &q_rad) in slots.iter_mut().zip(&b.food_w_m2) {
                let face_k = o.body.surface_k();
                let air = air_film(face_k, air_k, day.p_pa)?;
                let h_m = spec.plane_m[1];
                let ra = air.buoyancy * (face_k - air_k).abs() * h_m.powi(3);
                let upright = [CorrelationId::ChurchillChuVerticalPlate];
                let surface = Surface::AirWithIrradiance {
                    t_k: air_k,
                    rh: (vapour_pa / saturation_vapor_pressure_water_pa(air_k)).min(1.0),
                    h_w_m2_k: natural_h(&upright, ra, air.pr, air.k, h_m)?.unwrap_or(air.k / h_m),
                    q_rad_w_m2: q_rad,
                };
                let fs = o.body.step(sub, Boundary::all(surface, day.p_pa), cx)?;
                food_j += fs.heat_in_j;
                water_kg += fs.water_out_kg;
                // Radiation the bread did not keep went into the air beside it.
                stream_w += q_rad * o.area_m2 - fs.heat_in_j / sub;
            }
            let loss = toaster.case_loss()?;
            toaster.case_k += (b.case_w - loss.total()) * sub / case_j_k;
            toaster.air_rise_k = toaster.rise_k(stream_w)?;
            air_j += (stream_w + loss.air_w) * sub;
            radiant_j += loss.radiant_w * sub;
            done += sub;
        }
        let room_j = air_j + radiant_j + water_kg * h_fg;
        input_j += elec_w * dt;
        held_j += food_j + (toaster.case_k - case_was_k) * case_j_k + air_j + radiant_j;
        let totals = &mut trace.totals;
        let kwh = elec_w * dt / 3.6e6;
        add_energy(totals, phase, kwh, dt);
        totals.electric_kwh += kwh;
        totals.food_kwh += food_j / 3.6e6;
        totals.room_heat_kwh += room_j / 3.6e6;
        totals.food_water_out_kg += water_kg;
        t += dt;
        trace.t_s.push(t);
        trace.electric_w.push(elec_w);
        trace.gas_w.push(0.0);
        trace.medium_k.push(toaster.case_k);
        trace.room_heat_w.push(room_j / dt);
        trace.plume_w.push(air_j / dt);
        trace.radiant_w.push(radiant_j / dt);
        trace.vapour_kg_s.push(water_kg / dt);
        trace.phase.push(phase);
        let mut k = 0;
        while k < slots.len() {
            if slots[k].out_at_s <= t + 1.0e-9 {
                let o = slots.remove(k);
                trace.events.push(DayEvent::LoadOut {
                    at_s: t,
                    load: o.load,
                    core_k: o.body.core_k(),
                    water_loss_fraction: o.body.water_loss_fraction(),
                    crust_mm: o.body.crust_mm(),
                });
            } else {
                k += 1;
            }
        }
    }
    trace.totals.energy_residual_rel = (held_j - input_j).abs() / input_j.max(1.0);
    Ok(trace)
}

/// An air fryer: a small insulated cavity whose fan blows heated air through a basket and draws a
/// little kitchen air through it. It runs as an [`Oven`] in convection mode whose air also holds
/// the steam the vent has not yet carried off.
#[derive(Debug, Clone, PartialEq)]
pub struct AirFryerSpec {
    /// Element input [W].
    pub element_w: f64,
    /// Inside width, depth and height of the cavity [m].
    pub cavity_m: [f64; 3],
    /// Metal that warms with the air, as stainless steel: basket, liner, elements, fan [kg].
    pub metal_kg: f64,
    /// Insulation of the wall [m].
    pub insulation_m: f64,
    /// Its conductivity [W/(m K)].
    pub insulation_w_m_k: f64,
    /// Kitchen air drawn through the cavity [m^3/s].
    pub vent_m3_s: f64,
    /// Coefficient from the air stream and the hot walls to the food [W/(m^2 K)]: 66 to 76
    /// identified on French fries in one 2.1 kW fryer (Journal of Food Engineering 2021).
    pub food_h_w_m2_k: f64,
    /// The thermostat calls for heat this far below the set point [K].
    pub differential_k: f64,
}

/// Convection and radiation together off a warm wall in still room air [W/(m^2 K)].
const WARM_WALL_H_W_M2_K: f64 = 10.0;

impl AirFryerSpec {
    /// The oven this fryer is, in a kitchen at `room_k` and `p_pa`.
    fn oven(&self, room_k: f64, p_pa: f64) -> ApplianceResult<OvenSpec> {
        for (name, v, high) in [
            ("metal_kg", self.metal_kg, 200.0),
            ("insulation_m", self.insulation_m, 0.3),
            ("insulation_w_m_k", self.insulation_w_m_k, 10.0),
        ] {
            if !(v.is_finite() && v > 0.0 && v <= high) {
                return Err(format!(
                    "air fryer {name} must be positive and at most {high}, got {v}"
                ));
            }
        }
        if !(0.0..=0.1).contains(&self.vent_m3_s) {
            return Err(format!(
                "air fryer vent {} m3/s is not between 0 and 0.1",
                self.vent_m3_s
            ));
        }
        let air = GasState::try_new(&GasSpec::dry_air_ussa1976(), room_k, p_pa)
            .map_err(|e| format!("USSA 1976 dry air at {room_k} K: {e:?}"))?;
        let mut spec = OvenSpec {
            cavity_m: self.cavity_m,
            element_w: self.element_w,
            differential_k: self.differential_k,
            cavity_j_k: self.metal_kg * CP_SS304_400K_J_KG_K,
            ua_w_k: 0.0,
            heat_up_k_s: None,
            food_h_w_m2_k: self.food_h_w_m2_k,
            food_face_split: None,
            steam: None,
        };
        let wall_m2_k_w = self.insulation_m / self.insulation_w_m_k + 1.0 / WARM_WALL_H_W_M2_K;
        spec.ua_w_k = spec.cavity_liner_area_m2() / wall_m2_k_w
            + air.density * air.specific_heat_cp * self.vent_m3_s;
        spec.validate()
            .map_err(|e| e.replace("oven ", "air fryer "))?;
        Ok(spec)
    }

    /// Refuse a fryer the model cannot represent.
    ///
    /// # Errors
    /// A quantity out of range.
    pub fn validate(&self) -> ApplianceResult<()> {
        self.oven(295.0, SEA_LEVEL_PRESSURE_PA).map(|_| ())
    }
}

/// Step an air fryer through `day` as [`run_oven_day`] steps an oven, but at 2 s or less: so
/// little metal follows the food's pull within seconds.
///
/// # Errors
/// As an oven's day, and steam intervals.
fn run_air_fryer_day(
    spec: &AirFryerSpec,
    setpoint_k: f64,
    room_rh: f64,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    let oven = spec.oven(day.room_k, day.p_pa)?;
    let parts = (day.step_s / 2.0).ceil().max(1.0);
    let fine = OperatingDay {
        step_s: day.step_s / parts,
        ..day.clone()
    };
    let trace =
        run_oven_day(&oven, setpoint_k, room_rh, Some(spec.vent_m3_s), &fine, cx).map_err(|e| {
            e.replace("an oven", "an air fryer")
                .replace("oven set", "air fryer set")
        })?;
    Ok(trace.every(parts as usize))
}

impl DayTrace {
    /// The same day told in steps `parts` times as long: powers and flows averaged, states taken
    /// at the longer step's end.
    fn every(self, parts: usize) -> Self {
        if parts < 2 {
            return self;
        }
        let mean = |v: &[f64]| -> Vec<f64> {
            v.chunks(parts)
                .map(|c| c.iter().sum::<f64>() / c.len() as f64)
                .collect()
        };
        let last =
            |v: &[f64]| -> Vec<f64> { v.chunks(parts).filter_map(|c| c.last().copied()).collect() };
        Self {
            t_s: last(&self.t_s),
            electric_w: mean(&self.electric_w),
            gas_w: mean(&self.gas_w),
            medium_k: last(&self.medium_k),
            room_heat_w: mean(&self.room_heat_w),
            plume_w: mean(&self.plume_w),
            radiant_w: mean(&self.radiant_w),
            vapour_kg_s: mean(&self.vapour_kg_s),
            phase: self
                .phase
                .chunks(parts)
                .filter_map(|c| c.last().copied())
                .collect(),
            events: self.events,
            totals: self.totals,
        }
    }
}

/// A microwave oven as its data sheet gives it. Its output is shared between the food, the walls
/// and the feed by the power balance of a mixed cavity ([`ReverberantOven`]). ([`MicrowaveSpec`]
/// describes the older single pass of one plane wave, which counts as lost what bounces off the
/// food and so cannot give a load the power the litre test finds.)
#[derive(Debug, Clone, PartialEq)]
pub struct MicrowaveOvenSpec {
    /// Output: what a litre of water takes in it (IEC 60705) [W].
    pub output_w: f64,
    /// Electrical input at full power [W].
    pub input_w: f64,
    /// Inside width, height and depth [m].
    pub cavity_m: [f64; 3],
    /// Waves striking the underside of a dish in it over those striking the top: 0 for a dish on
    /// a shelf close over the metal floor, 1 for one hung free.
    pub underside_share: f64,
}

/// Resistivity of a microwave oven's inside, austenitic stainless steel at 20 C [ohm m].
const MICROWAVE_WALL_OHM_M: f64 = 7.2e-7;
/// A slab is resolved into its middle, edge and corners when its side is at least this many
/// penetration depths: what enters at the four sides has then fallen to `4 exp(-4)`, 7 %, of its
/// strength in the middle, where the columns leave it out.
const MICROWAVE_WIDE_DEPTHS: f64 = 8.0;
/// Every part of food reheated in a microwave oven for hot holding must reach this: 165 F (FDA
/// Food Code 3-403.11) [K].
pub const REHEATED_K: f64 = 347.039;
/// A part of a load this far above the boiling point has no free water left [K]: at 105 C what
/// holds on against the air's pressure is bound, its activity below 0.84.
const MICROWAVE_DRY_K: f64 = 5.0;
/// Salt a kilogram of water holds (NaCl at 20 C) [kg]. More of it is crystals, which conduct
/// nothing.
const SALT_PER_WATER: f64 = 0.36;

impl MicrowaveOvenSpec {
    /// Refuse an oven the power balance cannot take.
    ///
    /// # Errors
    /// A power that is not positive, an inside dimension shorter than a wavelength, an underside
    /// share outside 0 to 1, or an output the input cannot give in this cavity.
    pub fn validate(&self) -> ApplianceResult<()> {
        self.cavity().map(|_| ())
    }

    /// The mixed cavity and the microwave power its source gives at full power [W].
    fn cavity(&self) -> ApplianceResult<(ReverberantOven, f64)> {
        for (name, v) in [("output_w", self.output_w), ("input_w", self.input_w)] {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("microwave oven {name} must be positive, got {v}"));
            }
        }
        let refused = |e: DielectricHeatingError| format!("microwave oven: {e}");
        let oven =
            ReverberantOven::try_new(MICROWAVE_2450_MHZ_HZ, self.cavity_m, MICROWAVE_WALL_OHM_M)
                .map_err(refused)?;
        let source_w = oven
            .source_w(self.output_w, self.underside_share)
            .map_err(refused)?;
        if source_w > self.input_w {
            return Err(format!(
                "microwave oven: an output of {} W takes {source_w:.0} W of microwaves in this \
                 cavity, more than its input of {} W",
                self.output_w, self.input_w
            ));
        }
        Ok((oven, source_w))
    }
}

/// One column of a load in a microwave oven, floor to top.
struct HeatedColumn {
    body: FoodBody,
    /// Sides of the load whose waves reach it besides the top's: none in the middle, one along
    /// an edge, two in a corner.
    lit_sides: f64,
    /// Power each cell of its representative body takes per unit of diffuse irradiance [m^2].
    taken_m2: Vec<f64>,
    /// Temperature [K] and water [kg] of each cell when `taken_m2` was computed.
    lit_at: Vec<(f64, f64)>,
}

/// A load in a microwave oven.
struct Heated {
    load: usize,
    geometry: FoodGeometry,
    /// Its middle, edge and corners, or one body for a load heated evenly.
    columns: Vec<HeatedColumn>,
    /// Width of the band along its sides those light [m]: one penetration depth of the food as it
    /// went in, so the band holds the sides' whole power at the strength it has at their face.
    /// `None` for a load heated evenly.
    band_m: Option<f64>,
    /// Solver bodies in one whole piece (two for a slab with both faces alike).
    bodies_per_piece: f64,
    salt_per_dry_kg: f64,
    freezing_k: f64,
    in_at_s: f64,
    out_at_s: f64,
    absorbed_j: f64,
    safe_after_s: Option<f64>,
    dry_after_s: Option<f64>,
}

/// Surface waves reach [m^2], volume [m^3] and footprint [m^2] of one whole piece of food, waves
/// striking the underside of a dish `underside` as strongly as its top.
fn lit_piece(geometry: FoodGeometry, underside: f64) -> (f64, f64, f64) {
    match geometry {
        FoodGeometry::Slab {
            thickness_m: h,
            area_m2: a,
            both_faces,
        } => {
            let below = if both_faces { 1.0 } else { underside };
            (a * (1.0 + below) + 4.0 * det::sqrt(a) * h, a * h, a)
        }
        FoodGeometry::Cylinder {
            radius_m: r,
            length_m: l,
        } => (
            2.0 * PI * r * (r + l),
            PI * r * r * l,
            f64::min(PI * r * r, 2.0 * r * l),
        ),
        FoodGeometry::Sphere { radius_m: r } => {
            (4.0 * PI * r * r, 4.0 / 3.0 * PI * r.powi(3), PI * r * r)
        }
        FoodGeometry::Spheroid {
            radius_m: r,
            aspect,
        } => (
            spheroid_surface_m2(r, aspect),
            4.0 / 3.0 * PI * r.powi(3),
            PI * r * r,
        ),
    }
}

impl Heated {
    /// Load `load` of the day, put in at `t`.
    fn new(load: usize, l: &FoodLoad, t: f64) -> ApplianceResult<Self> {
        let of_card = |name| l.food.card.get("proximate", name);
        let (water, ash, freezing_k) = (of_card("water")?, of_card("ash")?, of_card("t_f_k")?);
        let fresh = food_dielectric(water, ash, freezing_k, l.t0_k)?;
        let (_, depth_m) = attenuation_and_penetration_depth(
            MICROWAVE_2450_MHZ_HZ,
            fresh.eps_prime,
            fresh.total_eps_double_prime(MICROWAVE_2450_MHZ_HZ),
        )
        .map_err(|e| format!("microwave load {load}: {e}"))?;
        let wide = match l.food.geometry {
            FoodGeometry::Slab {
                area_m2,
                both_faces: false,
                ..
            } => Some(det::sqrt(area_m2)).filter(|side| *side >= MICROWAVE_WIDE_DEPTHS * depth_m),
            _ => None,
        };
        if wide.is_some() && l.food.n_cells > 64 {
            return Err(format!(
                "microwave load {load}: the wave through a slab is computed in at most 64 cells, \
                 not {}",
                l.food.n_cells
            ));
        }
        // Middle, edge and corner by their share of the load and the sides that light them.
        let parts = match wide {
            Some(side) => {
                let band = depth_m / side;
                let middle = 1.0 - 2.0 * band;
                vec![
                    (middle * middle, 0.0),
                    (4.0 * band * middle, 1.0),
                    (4.0 * band * band, 2.0),
                ]
            }
            None => vec![(1.0, 0.0)],
        };
        let columns = parts
            .into_iter()
            .map(|(share, lit_sides)| {
                Ok(HeatedColumn {
                    body: FoodBody::new_vented(&l.food, l.t0_k, l.mass_kg * share)?,
                    lit_sides,
                    taken_m2: Vec::new(),
                    lit_at: Vec::new(),
                })
            })
            .collect::<ApplianceResult<Vec<_>>>()?;
        let solved_m3: f64 = columns[0]
            .body
            .state()
            .cells
            .iter()
            .map(|c| c.volume_m3)
            .sum();
        Ok(Self {
            load,
            geometry: l.food.geometry,
            columns,
            band_m: wide.map(|_| depth_m),
            bodies_per_piece: lit_piece(l.food.geometry, 0.0).1 / solved_m3,
            salt_per_dry_kg: ash / (1.0 - water).max(1.0e-9),
            freezing_k,
            in_at_s: t,
            out_at_s: l.at_s + l.duration_s,
            absorbed_j: 0.0,
            safe_after_s: None,
            dry_after_s: None,
        })
    }

    /// Floor of the oven it stands on [m^2].
    fn footprint_m2(&self) -> f64 {
        let bodies: f64 = self.columns.iter().map(|c| c.body.scale()).sum();
        bodies / self.bodies_per_piece * lit_piece(self.geometry, 0.0).2
    }

    /// Absorption area of the load [m^2].
    fn absorption_m2(&self) -> f64 {
        0.25 * self
            .columns
            .iter()
            .map(|c| c.body.scale() * c.taken_m2.iter().sum::<f64>())
            .sum::<f64>()
    }

    /// Recompute what each cell of a column takes, once one has warmed by a kelvin or lost a
    /// hundredth of its water since it was last computed.
    fn light(&mut self, underside: f64) -> ApplianceResult<()> {
        let refused = |e: DielectricHeatingError| format!("microwave load: {e}");
        for column in &mut self.columns {
            let cells = &column.body.state().cells;
            let same = column.lit_at.len() == cells.len()
                && column.lit_at.iter().zip(cells).all(|(&(t, w), c)| {
                    (c.temperature_k - t).abs() < 1.0 && (c.m_w + c.m_ice - w).abs() <= 0.01 * w
                });
            if same {
                continue;
            }
            let mut props = Vec::with_capacity(cells.len());
            for c in cells {
                let (dry, water) = (c.m_s + c.m_sugar, c.m_w + c.m_ice);
                let all = dry + water + c.m_o;
                props.push(food_dielectric(
                    water / all,
                    self.salt_per_dry_kg * dry / all,
                    self.freezing_k,
                    c.temperature_k,
                )?);
            }
            let volume_m3: f64 = cells.iter().map(|c| c.volume_m3).sum();
            let mean = |of: fn(&DielectricLayerProperties) -> f64| {
                let sum: f64 = props
                    .iter()
                    .zip(cells)
                    .map(|(p, c)| of(p) * c.volume_m3)
                    .sum();
                sum / volume_m3
            };
            let whole = DielectricLayerProperties {
                eps_prime: mean(|p| p.eps_prime),
                eps_double_prime_dipolar: mean(|p| p.eps_double_prime_dipolar),
                sigma_ionic_s_m: mean(|p| p.sigma_ionic_s_m),
            };
            column.taken_m2 = match (self.geometry, self.band_m) {
                (FoodGeometry::Slab { area_m2, .. }, Some(band_m)) => {
                    let deep: Vec<f64> = cells.iter().map(|c| c.volume_m3 / area_m2).collect();
                    let from = |down: bool| -> ApplianceResult<Vec<f64>> {
                        let (mut depths, mut layers) = (deep.clone(), props.clone());
                        if down {
                            depths.reverse();
                            layers.reverse();
                        }
                        let mut taken = evaluate_diffuse_dielectric_stack(
                            MICROWAVE_2450_MHZ_HZ,
                            &depths,
                            &layers,
                        )
                        .map_err(refused)?
                        .layer_absorbed_fractions;
                        if down {
                            taken.reverse();
                        }
                        Ok(taken)
                    };
                    let mut taken = from(true)?;
                    if underside > 0.0 {
                        for (t, up) in taken.iter_mut().zip(from(false)?) {
                            *t += underside * up;
                        }
                    }
                    if column.lit_sides > 0.0 {
                        for ((t, d), p) in taken.iter_mut().zip(&deep).zip(&props) {
                            let side = side_absorbed(*p, band_m).map_err(refused)?;
                            *t += column.lit_sides * side * d / band_m;
                        }
                    }
                    taken.iter().map(|t| area_m2 * t).collect()
                }
                (geometry, _) => {
                    let (lit_m2, piece_m3, _) = lit_piece(geometry, underside);
                    let piece_m2 =
                        body_absorption_m2(MICROWAVE_2450_MHZ_HZ, whole, lit_m2, piece_m3)
                            .map_err(refused)?;
                    let per_m3 = 4.0 * piece_m2 / self.bodies_per_piece / volume_m3;
                    cells.iter().map(|c| per_m3 * c.volume_m3).collect()
                }
            };
            column.lit_at = cells
                .iter()
                .map(|c| (c.temperature_k, c.m_w + c.m_ice))
                .collect();
        }
        Ok(())
    }

    /// Temperature the load would have if it were stirred [K]: its cells' mean by heat capacity.
    fn mean_k(&self) -> f64 {
        let (mut heat, mut capacity) = (0.0, 0.0);
        for column in &self.columns {
            for cell in &column.body.state().cells {
                let t_k = cell.temperature_k;
                let j_k =
                    column.body.scale() * column.body.solver().cell_heat_capacity_j_k(cell, t_k);
                heat += j_k * t_k;
                capacity += j_k;
            }
        }
        heat / capacity
    }

    /// Its coldest and hottest cells [K]; `None` for a load heated evenly, whose spots the
    /// balance does not know.
    fn spots_k(&self) -> Option<(f64, f64)> {
        self.band_m?;
        let bodies = || self.columns.iter().map(|c| &c.body);
        Some((
            bodies()
                .map(FoodBody::coldest_k)
                .fold(f64::INFINITY, f64::min),
            bodies()
                .map(FoodBody::warmest_k)
                .fold(f64::NEG_INFINITY, f64::max),
        ))
    }
}

/// Fraction of a diffuse field on the side of a layer of `food` that a band `band_m` wide along
/// that side absorbs. A band one penetration depth wide holds all that enters, as in
/// [`Heated::band_m`]; in a layer that has dried the waves reach deeper than the band and pass on
/// in proportion.
fn side_absorbed(
    food: DielectricLayerProperties,
    band_m: f64,
) -> Result<f64, DielectricHeatingError> {
    let (_, depth_m) = attenuation_and_penetration_depth(
        MICROWAVE_2450_MHZ_HZ,
        food.eps_prime,
        food.total_eps_double_prime(MICROWAVE_2450_MHZ_HZ),
    )?;
    let held = (1.0 - det::exp(-band_m / depth_m)) / (1.0 - det::exp(-1.0));
    Ok(held.min(1.0) * diffuse_half_space_transmission(MICROWAVE_2450_MHZ_HZ, food)?)
}

/// Dielectric properties at 2.45 GHz of food holding `water` and `salt` by mass, freezing at
/// `freezing_k`, at `t_k`. A food card gives its ash; the salt is taken to be all of it, as much
/// as its water holds dissolved.
fn food_dielectric(
    water: f64,
    salt: f64,
    freezing_k: f64,
    t_k: f64,
) -> ApplianceResult<DielectricLayerProperties> {
    FoodDielectricComposition {
        water_mass_fraction: water.clamp(1.0e-6, 1.0),
        salt_mass_fraction: salt.clamp(0.0, 0.25).min(SALT_PER_WATER * water),
        freezing_temp_k: freezing_k,
        mushy_half_width_k: 1.5,
    }
    .evaluate(t_k, MICROWAVE_2450_MHZ_HZ)
    .map_err(|e| format!("microwave food: {e}"))
}

/// Step a microwave oven through `day`. It runs while it is switched on with food in, at the
/// day's setting (a power level: the mean of a magnetron that cycles) of its full power, and
/// stops in between. The food takes its share of the microwaves ([`ReverberantOven`]), several
/// loads by their absorption areas; the rest of the input is heat in the kitchen at once.
///
/// A wide slab (a tray of food, its side at least [`MICROWAVE_WIDE_DEPTHS`] penetration depths)
/// runs as three columns, its middle, its edge and its corners, each with the wave computed
/// through its own cells as they warm and dry; no heat passes sideways between them. Any other
/// load is heated evenly through: its mean temperature and its water are computed, its hot and
/// cold spots are not. The food's surface loses heat and water to still air at room temperature.
/// Once a part has boiled dry its temperature is no prediction, and the day says when that was
/// instead of how hot it got.
///
/// The medium is the mean temperature of the food in it, the room's when it is empty.
///
/// # Errors
/// The oven is refused, the day carries set points, the food in at once is larger than the
/// oven's floor, or a food, air or wave model refuses a state.
#[allow(clippy::too_many_lines)]
fn run_microwave_day(
    spec: &MicrowaveOvenSpec,
    room_rh: f64,
    day: &OperatingDay,
    cx: &Cx<'_>,
) -> ApplianceResult<DayTrace> {
    if !day.setpoints.is_empty() {
        return Err(
            "a microwave oven has no thermostat: give settings (power levels), not set points"
                .to_owned(),
        );
    }
    if !(0.0..=1.0).contains(&room_rh) {
        return Err(format!(
            "microwave oven room humidity {room_rh} is not a fraction"
        ));
    }
    let (oven, source_w) = spec.cavity()?;
    let floor_m2 = spec.cavity_m[0] * spec.cavity_m[2];
    let boils_k = boiling_k(day.p_pa)?;
    let h_fg = latent_j_kg(boils_k)?;
    let mut order: Vec<usize> = (0..day.loads.len()).collect();
    sort_usize_by(&mut order, &mut |a, b| {
        day.loads[a].at_s.total_cmp(&day.loads[b].at_s)
    });
    let mut next_load = 0usize;
    let mut inside: Vec<Heated> = Vec::new();
    let mut trace = DayTrace::new();
    let mut switch = Switch {
        on_at: None,
        ready: false,
    };
    let (mut input_j, mut gap_j) = (0.0_f64, 0.0_f64);
    let mut was_running = false;
    let mut t = 0.0_f64;
    while t < day.horizon_s - 1.0e-9 {
        let dt = day.step_s.min(day.horizon_s - t);
        let on = switch.update(day, t, &mut trace.events);
        if on {
            switch.mark_ready(t, &mut trace.events);
        }
        while next_load < order.len() && day.loads[order[next_load]].at_s <= t + 1.0e-9 {
            let i = order[next_load];
            inside.push(Heated::new(i, &day.loads[i], t)?);
            trace.events.push(DayEvent::LoadIn { at_s: t, load: i });
            next_load += 1;
        }
        let covered_m2: f64 = inside.iter().map(Heated::footprint_m2).sum();
        if covered_m2 > floor_m2 {
            return Err(format!(
                "at {t:.0} s the food in the microwave oven covers {covered_m2:.3} m2, more than \
                 its floor of {floor_m2:.3} m2"
            ));
        }
        let level = if on && !inside.is_empty() {
            piecewise(&day.settings, t, 1.0)
        } else {
            0.0
        };
        let elec_w = level * spec.input_w;
        if elec_w > 0.0 && !was_running {
            trace.totals.cycles += 1;
        }
        was_running = elec_w > 0.0;
        let phase = switch.phase(!inside.is_empty());
        let (mut absorbed_j, mut faces_j, mut radiant_j, mut water_kg) = (0.0, 0.0, 0.0, 0.0);
        let longest = if inside.is_empty() { dt } else { 1.0 };
        let mut done = 0.0_f64;
        while done < dt - 1.0e-9 {
            let sub = (dt - done).min(longest);
            for load in &mut inside {
                load.light(spec.underside_share)?;
            }
            let loads_m2: f64 = inside.iter().map(Heated::absorption_m2).sum();
            let irradiance = oven.irradiance_w_m2(level * source_w, loads_m2);
            done += sub;
            for load in &mut inside {
                for column in &mut load.columns {
                    let body = &mut column.body;
                    let heat_w: Vec<f64> =
                        column.taken_m2.iter().map(|m2| m2 * irradiance).collect();
                    let took_j = body.scale() * heat_w.iter().sum::<f64>() * sub;
                    let face_k = body.surface_k();
                    let l = 0.25 * body.piece_extent_m();
                    let h_rad = EMISSIVITY_WATER
                        * SIGMA_W_M2_K4
                        * (face_k * face_k + day.room_k * day.room_k)
                        * (face_k + day.room_k);
                    let h_conv = plate_h_w_m2_k(l, true, face_k, day.room_k, day.p_pa)?;
                    let boundary = Boundary {
                        inner: Surface::Insulated,
                        outer: Surface::AirWithRadiation {
                            t_k: day.room_k,
                            rh: room_rh,
                            h_conv_w_m2_k: h_conv,
                            h_rad_w_m2_k: h_rad,
                        },
                        p_pa: day.p_pa,
                    };
                    let was_j = body.enthalpy_j();
                    let fs = body.step_with_volumetric_heat(sub, boundary, Some(&heat_w), cx)?;
                    gap_j +=
                        body.enthalpy_j() - was_j - took_j - fs.heat_in_j - fs.stream_enthalpy_in_j;
                    load.absorbed_j += took_j;
                    absorbed_j += took_j;
                    faces_j += fs.heat_in_j;
                    if h_conv + h_rad > 0.0 {
                        radiant_j -= fs.heat_in_j * h_rad / (h_conv + h_rad);
                    }
                    water_kg += fs.water_out_kg;
                }
                if let Some((cold_k, hot_k)) = load.spots_k() {
                    let after_s = t + done - load.in_at_s;
                    if cold_k >= REHEATED_K {
                        load.safe_after_s.get_or_insert(after_s);
                    }
                    if hot_k > boils_k + MICROWAVE_DRY_K {
                        load.dry_after_s.get_or_insert(after_s);
                    }
                }
            }
        }
        // All the input the food did not take, and what it gave back through its surface.
        let sensible_j = elec_w * dt - absorbed_j - faces_j;
        let room_j = sensible_j + water_kg * h_fg;
        input_j += elec_w * dt;
        let totals = &mut trace.totals;
        let kwh = elec_w * dt / 3.6e6;
        add_energy(totals, phase, kwh, dt);
        totals.electric_kwh += kwh;
        totals.food_kwh += (absorbed_j + faces_j) / 3.6e6;
        totals.room_heat_kwh += room_j / 3.6e6;
        totals.food_water_out_kg += water_kg;
        t += dt;
        trace.t_s.push(t);
        trace.electric_w.push(elec_w);
        trace.gas_w.push(0.0);
        trace.medium_k.push(if inside.is_empty() {
            day.room_k
        } else {
            inside.iter().map(Heated::mean_k).sum::<f64>() / inside.len() as f64
        });
        trace.room_heat_w.push(room_j / dt);
        trace.plume_w.push((sensible_j - radiant_j) / dt);
        trace.radiant_w.push(radiant_j / dt);
        trace.vapour_kg_s.push(water_kg / dt);
        trace.phase.push(phase);
        let mut k = 0;
        while k < inside.len() {
            if inside[k].out_at_s <= t + 1.0e-9 {
                let h = inside.remove(k);
                let spots = h.spots_k();
                let mean_k = h.mean_k();
                trace.events.push(DayEvent::Heated {
                    at_s: t,
                    load: h.load,
                    mean_k,
                    coldest_k: spots.map(|s| s.0),
                    hottest_k: spots.map(|s| s.1).filter(|_| h.dry_after_s.is_none()),
                    dry_after_s: h.dry_after_s,
                    absorbed_j: h.absorbed_j,
                    safe_after_s: h.safe_after_s,
                });
                let of =
                    |f: fn(&FoodBody) -> f64| h.columns.iter().map(|c| f(&c.body)).sum::<f64>();
                trace.events.push(DayEvent::LoadOut {
                    at_s: t,
                    load: h.load,
                    core_k: match h.band_m {
                        Some(_) => h.columns[0].body.slab_temperature_at_k(0.5),
                        None => mean_k,
                    },
                    water_loss_fraction: of(FoodBody::water_out_kg)
                        / of(FoodBody::initial_water_kg),
                    crust_mm: h
                        .columns
                        .iter()
                        .map(|c| c.body.crust_mm())
                        .fold(0.0, f64::max),
                });
            } else {
                k += 1;
            }
        }
    }
    trace.totals.energy_residual_rel = gap_j.abs() / input_j.max(1.0);
    Ok(trace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_gas::burner::SLOT_CO;

    fn fryer() -> FryerSpec {
        FryerSpec {
            rated_w: 17_000.0,
            element_rated_v: 208.0,
            supply_v: 208.0,
            active_oil_kg: 17.9,
            coldzone_oil_kg: 4.78,
            vat_width_m: 14.0 * INCH_M,
            vat_depth_m: 18.0 * INCH_M,
            vat_height_m: 7.5 * INCH_M,
            setpoint_k: f_to_k(350.0),
            frypot_sheet_m: FRYPOT_SHEET_14GA_M,
            thermostat_differential_k: 4.0 / 1.8,
            sensor_tau_s: 20.0,
            oil: OilCardV1::canola_refined(),
        }
    }

    fn day(horizon_s: f64) -> OperatingDay {
        OperatingDay {
            horizon_s,
            step_s: 2.0,
            room_k: 297.0,
            p_pa: 101_325.0,
            on: vec![(0.0, horizon_s)],
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads: Vec::new(),
            door_openings: Vec::new(),
            steam: Vec::new(),
            water: Vec::new(),
        }
    }

    #[test]
    fn element_power_scales_with_the_square_of_the_voltage() {
        let mut s = fryer();
        s.element_rated_v = 240.0;
        s.supply_v = 208.0;
        let fraction = s.full_input_w() / s.rated_w;
        assert!((fraction - (208.0_f64 / 240.0).powi(2)).abs() < 1.0e-15);
        assert!((fraction - 0.751).abs() < 5.0e-4, "{fraction}");
    }

    #[test]
    fn fryer_spec_refuses_smoke_point_setpoints_and_bad_numbers() {
        let mut s = fryer();
        // Refined canola's fresh smoke point is 505.15 K (450.0 F) on its card.
        s.setpoint_k = s.oil.t_smoke_fresh_k + 1.0;
        assert!(s.validate().unwrap_err().contains("smoke point"));
        let mut s = fryer();
        s.active_oil_kg = -1.0;
        assert!(s.validate().unwrap_err().contains("active_oil_kg"));
    }

    #[test]
    fn days_refuse_planted_negatives_by_name() {
        let fry = DayAppliance::Fryer(fryer());
        let mut d = day(600.0);
        d.step_s = -1.0;
        let err = with_cx(1, |cx| run_day(&fry, &d, cx)).unwrap_err();
        assert!(err.contains("day step"), "{err}");

        let mut d = day(600.0);
        d.setpoints = vec![(0.0, f_to_k(470.0))];
        let err = with_cx(1, |cx| run_day(&fry, &d, cx)).unwrap_err();
        assert!(err.contains("smoke point"), "{err}");

        let card = crate::kitchen_food::FoodCard::parse(
            "potato-russet-fry-cut",
            include_str!(
                "../../../data/matdb/kitchen-v1/foods/potato-russet-fry-cut/constitutive.tsv"
            ),
        )
        .expect("card");
        let mut d = day(600.0);
        d.loads = vec![FoodLoad {
            at_s: 60.0,
            duration_s: 180.0,
            basket: 0,
            food: FoodSpec {
                card,
                family: crate::kitchen_food::ClosureFamily::PlantTissue,
                geometry: crate::kitchen_food::FoodGeometry::Slab {
                    thickness_m: 0.0095,
                    area_m2: 0.0095 * 0.076,
                    both_faces: true,
                },
                n_cells: 8,
            },
            mass_kg: 40.0,
            t0_k: f_to_k(0.0),
        }];
        let err = with_cx(1, |cx| run_day(&fry, &d, cx)).unwrap_err();
        assert!(err.contains("heavier than the vat"), "{err}");

        let mut d = day(600.0);
        d.on = vec![(0.0, 300.0), (200.0, 600.0)];
        let err = with_cx(1, |cx| run_day(&fry, &d, cx)).unwrap_err();
        assert!(err.contains("overlap"), "{err}");
    }

    #[test]
    fn a_fryer_run_lifts_a_load_at_its_weight_loss_end_point() {
        let card = crate::kitchen_food::FoodCard::parse(
            "potato-russet-fry-cut",
            include_str!(
                "../../../data/matdb/kitchen-v1/foods/potato-russet-fry-cut/constitutive.tsv"
            ),
        )
        .expect("card");
        let load = FoodLoad {
            at_s: 0.0,
            duration_s: 1.0,
            basket: 1,
            food: FoodSpec {
                card,
                family: crate::kitchen_food::ClosureFamily::PlantTissue,
                geometry: crate::kitchen_food::FoodGeometry::Slab {
                    thickness_m: 0.0095,
                    area_m2: 0.0095 * 0.076,
                    both_faces: true,
                },
                n_cells: 8,
            },
            mass_kg: 0.68,
            t0_k: f_to_k(0.0),
        };
        let spec = fryer();
        let (out, at_s, trace) = with_cx(7, |cx| {
            let mut run = FryerRun::new(&spec, 297.0, 101_325.0).expect("fryer run");
            run.switch(true);
            while run.oil_k() < spec.setpoint_k - 1.0 {
                run.step(2.0, spec.setpoint_k, cx).expect("preheat");
                assert!(
                    run.t_s() < 1_800.0,
                    "the fryer never came up to temperature"
                );
            }
            let err = run.drop_in(0, &load, LoadEnd::MassLoss(1.5)).unwrap_err();
            assert!(err.contains("weight-loss end point"), "{err}");
            run.drop_in(0, &load, LoadEnd::MassLoss(0.2)).expect("drop");
            assert!(run.basket_busy(1) && !run.basket_busy(0));
            let dropped_at = run.t_s();
            loop {
                let out = run.step(1.0, spec.setpoint_k, cx).expect("fry");
                if !out.is_empty() {
                    let at_s = run.t_s() - dropped_at;
                    assert_eq!(run.loads_in(), 0);
                    return (out, at_s, run.finish().expect("finish"));
                }
                assert!(run.t_s() - dropped_at < 1_200.0, "the load never lost 20 %");
            }
        });
        let [lifted] = <[_; 1]>::try_from(out).ok().expect("one load came out");
        assert_eq!(lifted.load, 0);
        let loss = lifted.body.mass_loss_fraction();
        let a = lifted.account;
        // It comes out at the first step whose end has it past the end point, within a step; the
        // 20 s drain then draws oil in (and lets a little more water go), so the end point shows
        // once that oil is added back.
        let oil = a.oil_in_kg / lifted.body.initial_mass_kg();
        assert!(oil > 0.0, "the drain draws oil in: {a:?}");
        assert!(
            (0.2..0.22).contains(&(loss + oil)),
            "mass loss {loss} plus drained oil {oil} at {at_s} s"
        );
        assert!(a.heat_in_j > 0.0 && a.water_out_kg > 0.0, "{a:?}");
        assert!(
            lifted.energy_residual_rel() < 1.0e-9
                && a.max_mass_defect < 1.0e-9
                && a.max_enthalpy_defect < 1.0e-9,
            "food audit {:.2e}, {a:?}",
            lifted.energy_residual_rel()
        );
        assert!(
            trace
                .events
                .iter()
                .any(|e| matches!(e, DayEvent::LoadIn { load: 0, .. }))
                && trace
                    .events
                    .iter()
                    .any(|e| matches!(e, DayEvent::LoadOut { load: 0, .. })),
            "{:?}",
            trace.events
        );
        assert!(trace.totals.food_kwh > 0.0 && trace.totals.food_water_out_kg > 0.0);
        let t = trace.totals;
        assert!(
            t.energy_residual_rel.max(t.max_step_defect_rel) < 1.0e-9,
            "vat audit {:.2e}, step defect {:.2e}",
            t.energy_residual_rel,
            t.max_step_defect_rel
        );
    }

    /// A 0.68 kg load of frozen russet fries, two-faced slabs, to its 20 % weight-loss end point.
    fn russet_fries() -> FoodLoad {
        let card = crate::kitchen_food::FoodCard::parse(
            "potato-russet-fry-cut",
            include_str!(
                "../../../data/matdb/kitchen-v1/foods/potato-russet-fry-cut/constitutive.tsv"
            ),
        )
        .expect("card");
        FoodLoad {
            at_s: 0.0,
            duration_s: 1.0,
            basket: 0,
            food: FoodSpec {
                card,
                family: crate::kitchen_food::ClosureFamily::PlantTissue,
                geometry: crate::kitchen_food::FoodGeometry::Slab {
                    thickness_m: 0.0095,
                    area_m2: 0.0095 * 0.076,
                    both_faces: true,
                },
                n_cells: 8,
            },
            mass_kg: 0.68,
            t0_k: f_to_k(0.0),
        }
    }

    /// A fryer switched on and brought to its set point.
    fn hot_fryer(spec: &FryerSpec, cx: &Cx<'_>) -> FryerRun {
        let mut run = FryerRun::new(spec, 297.0, 101_325.0).expect("fryer run");
        run.switch(true);
        while run.oil_k() < spec.setpoint_k - 1.0 {
            run.step(2.0, spec.setpoint_k, cx).expect("preheat");
            assert!(
                run.t_s() < 1_800.0,
                "the fryer never came up to temperature"
            );
        }
        run
    }

    /// frankensim-jm0o9.2.8: a fried load's water and the oil it takes go through the vat, once,
    /// at any step. One load in a hot vat at 1, 5 and 30 s steps, run one step past its lift so
    /// the oil on it leaves too:
    /// - the vat's water closes on the vat's own state: what the food gave off is what the open
    ///   vent took (each step's starting headspace), what the vat still holds and what
    ///   hydrolysis bound, and it is the food's in-oil water;
    /// - the vat's lipids fell by the oil the load took, less the water hydrolysis bound into
    ///   them;
    /// - the water's enthalpy puts its entry temperature as steam between 25 K below its boiling
    ///   point and the oil's highest at 1 and 5 s steps, and within 100 K of that at 30 s. Latent
    ///   heat counted twice, or a joule on another datum, would put it a thousand kelvin or more
    ///   outside. At 30 s the food solver is not converged: the cook runs half again as long and
    ///   the steam leaves the food about 10 K hotter than the hottest oil;
    /// - the cook converges as the step shrinks.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_fried_loads_water_and_oil_go_through_the_vat_once_at_any_step() {
        let (spec, load) = (fryer(), russet_fries());
        let lipids = |s: &MultiphaseVesselState| {
            s.m_triglyceride_kg + s.m_ffa_kg + s.m_glycerol_kg + s.m_oil_coldzone_kg
        };
        let held = |s: &MultiphaseVesselState| s.m_h2o_liq_kg + s.m_h2o_vap_kg;
        let bound =
            |s: &MultiphaseVesselState| 3.0 * s.cumulative_hydrolysis_mol * MOLAR_MASS_H2O_KG_MOL;
        let mut cooks = Vec::new();
        for dt in [1.0, 5.0, 30.0] {
            with_cx(7, |cx| {
                let mut run = hot_fryer(&spec, cx);
                let v0 = run.vat().state.clone();
                run.drop_in(0, &load, LoadEnd::MassLoss(0.2)).expect("drop");
                let dropped = run.t_s();
                let (mut vented_kg, mut t_oil_max) = (0.0, run.oil_k());
                let (mut cook_s, mut lifted) = (None, None);
                loop {
                    // The open vent takes the whole headspace the step starts with.
                    vented_kg += run.vat().state.m_h2o_vap_kg;
                    let out = run.step(dt, spec.setpoint_k, cx).expect("fry");
                    t_oil_max = t_oil_max.max(run.oil_k());
                    if cook_s.is_some() {
                        break;
                    }
                    if let Some(l) = out.into_iter().next() {
                        cook_s = Some(run.t_s() - dropped);
                        lifted = Some(l);
                    }
                    assert!(
                        run.t_s() - dropped < 1_200.0,
                        "dt {dt}: the load never lost 20 %"
                    );
                }
                let (cook_s, lifted) = (cook_s.expect("cooked"), lifted.expect("lifted"));
                let v1 = run.vat().state.clone();
                let [water_kg, water_j, oil_kg] = run.vat_streams_total();
                let totals = run.trace().totals;
                // G0. The surface film leaves the vat once, outside the food's pores.
                let a = lifted.account;
                assert!(a.oil_film_kg > 0.0 && a.oil_in_kg > 0.0);
                assert_eq!(totals.oil_film_kg, a.oil_film_kg);
                assert!((oil_kg - a.oil_in_kg - a.oil_film_kg).abs() < 1.0e-9 * oil_kg);

                let water_gap =
                    (water_kg + held(&v0) + bound(&v0)) - (vented_kg + held(&v1) + bound(&v1));
                let food_gap = water_kg - totals.food_water_out_kg;
                let reacted = bound(&v1) - bound(&v0);
                let lipid_gap = (lipids(&v1) - lipids(&v0)) - (reacted - oil_kg);
                // Invert the food's own vapour datum (linear in temperature) at the water's mean
                // enthalpy.
                let solver = lifted.body.solver();
                let h_300 = solver.vapor_enthalpy_janaf_j_kg(300.0);
                let cp = solver.vapor_enthalpy_janaf_j_kg(301.0) - h_300;
                let entry_k = 300.0 + (water_j / water_kg - h_300) / cp;
                println!(
                    "case=fry-streams dt={dt} cook_s={cook_s:.1} water_kg={water_kg:.6} \
                     vented_kg={vented_kg:.6} water_gap={water_gap:.3e} food_gap={food_gap:.3e} \
                     oil_out_kg={oil_kg:.6} uptake_kg={:.6} lipid_gap={lipid_gap:.3e} \
                     bound_kg={reacted:.3e} entry_k={entry_k:.2} oil_max_k={t_oil_max:.2}",
                    totals.oil_uptake_kg
                );
                assert!(
                    water_kg > 0.0 && oil_kg > 0.0,
                    "dt {dt}: nothing went through the vat"
                );
                assert!(
                    water_gap.abs() <= 1.0e-9 * water_kg,
                    "dt {dt}: water {water_gap:e} kg"
                );
                assert!(
                    food_gap.abs() <= 1.0e-9 * water_kg,
                    "dt {dt}: food {food_gap:e} kg"
                );
                assert!(
                    (oil_kg - totals.oil_uptake_kg).abs() <= 1.0e-9 * oil_kg,
                    "dt {dt}: the vat lost {oil_kg} kg of oil, the load took {}",
                    totals.oil_uptake_kg
                );
                assert!(
                    lipid_gap.abs() <= 1.0e-9 * oil_kg + 1.0e-12 * lipids(&v0),
                    "dt {dt}: lipids {lipid_gap:e} kg"
                );
                // Within 100 K of the physical band at any step: a latent heat counted twice is
                // about 1,200 K off, a joule on another datum several thousand.
                assert!(
                    entry_k > 248.0 && entry_k < t_oil_max + 100.0,
                    "dt {dt}: the water came in as steam at {entry_k} K"
                );
                // Inside it at the steps the cook converges at (a 30 s step does not: its cook
                // runs half again as long, and its steam leaves the food hotter than the oil).
                if dt <= 5.0 {
                    assert!(
                        entry_k > 348.0 && entry_k < t_oil_max,
                        "dt {dt}: the water came in as steam at {entry_k} K"
                    );
                }
                cooks.push((dt, cook_s));
            });
        }
        let (c1, c5, c30) = (cooks[0].1, cooks[1].1, cooks[2].1);
        assert!(
            (c1 - c5).abs() <= (c5 - c30).abs(),
            "the cook does not converge with the step: {cooks:?}"
        );
    }

    /// frankensim-jm0o9.2.9: the free fatty acids a load's steam forms in the vat go with the
    /// steam, not the step: one load at 1 and 5 s steps agrees within 2 %, and two loads (twice
    /// the steam) form 1.8-2.2 times one load's.
    #[test]
    fn a_loads_free_fatty_acids_go_with_its_steam_not_the_step() {
        let spec = fryer();
        // The FFA gain [percentage points of lipid] and the steam into the oil [kg] from dropping
        // `loads` loads into a hot vat until they are all out.
        let fry = |dt: f64, loads: usize| {
            with_cx(7, |cx| {
                let mut run = hot_fryer(&spec, cx);
                let (ffa0, water0) = (run.vat().ffa_pct(), run.trace().totals.food_water_out_kg);
                for basket in 0..loads {
                    let mut load = russet_fries();
                    load.basket = basket;
                    run.drop_in(basket, &load, LoadEnd::MassLoss(0.2))
                        .expect("drop");
                }
                let (start, mut out) = (run.t_s(), 0);
                while out < loads {
                    out += run.step(dt, spec.setpoint_k, cx).expect("fry").len();
                    assert!(run.t_s() - start < 1_200.0, "the loads never lost 20 %");
                }
                (
                    run.vat().ffa_pct() - ffa0,
                    run.trace().totals.food_water_out_kg - water0,
                )
            })
        };
        let (one_1s, one_5s, two_1s) = (fry(1.0, 1), fry(5.0, 1), fry(1.0, 2));
        println!(
            "case=fry-ffa one_1s_pct={:.6} one_5s_pct={:.6} two_1s_pct={:.6} \
             steam_kg={:.4}/{:.4}/{:.4}",
            one_1s.0, one_5s.0, two_1s.0, one_1s.1, one_5s.1, two_1s.1
        );
        assert!(
            one_1s.0 > 0.0,
            "the load's steam formed no free fatty acids"
        );
        assert!(
            (one_5s.0 / one_1s.0 - 1.0).abs() < 0.02,
            "the step moves the FFA: {} at 1 s, {} at 5 s",
            one_1s.0,
            one_5s.0
        );
        let ratio = two_1s.0 / one_1s.0;
        assert!(
            (1.8..=2.2).contains(&ratio),
            "two loads form {ratio} times one's FFA"
        );
    }

    /// frankensim-jm0o9.2.8: the vat and the food in it close their energy together, every step a
    /// load is in the oil. The vat's stored energy and the load's enthalpy change by the elements'
    /// input, less the vat's loss to the room, less what the open vent carries out (the headspace
    /// the step starts with, at the oil's temperature), plus the oil the load took up valued on
    /// the food's datum less the vat's: the two crates' oil formation enthalpies differ, so that
    /// term is explicit and printed. The heat into the food and the water's joules pass between
    /// the two inside the system. The step the load comes out on is left out: its enthalpy leaves.
    #[test]
    fn the_vat_and_its_food_close_their_energy_together_each_step() {
        let (spec, load) = (fryer(), russet_fries());
        // Any food body carries its solver's oil datum (it depends on the temperature alone).
        let food_oil_j_kg = |t_k: f64| {
            FoodBody::new(&load.food, load.t0_k, load.mass_kg)
                .expect("body")
                .solver()
                .oil_enthalpy_janaf_j_kg(t_k)
        };
        with_cx(7, |cx| {
            let mut run = hot_fryer(&spec, cx);
            let vat_oil_j_kg = |t_k: f64| {
                MultiphaseVesselComponent::liquid_stream_for_pure_species(
                    2,
                    1.0,
                    t_k,
                    Some(&spec.oil),
                )[STREAM_ENTHALPY_RATE]
            };
            run.drop_in(0, &load, LoadEnd::MassLoss(0.2)).expect("drop");
            let stored = |run: &FryerRun| {
                run.vat()
                    .vat()
                    .stored_energy_j(&run.vat().state)
                    .expect("vat energy")
            };
            let (mut steps, mut worst, mut basis_j, mut vented_total_j) = (0, 0.0_f64, 0.0, 0.0);
            loop {
                let before = run.vat().state.clone();
                let (e0, h0, oil0) = (
                    stored(&run),
                    run.loads_enthalpy_j(),
                    run.vat_streams_total()[2],
                );
                let vented_j = before.total_vapor_mass_kg()
                    * run.vat().vat().specific_enthalpy_janaf_vapor(&before);
                let out = run.step(1.0, spec.setpoint_k, cx).expect("fry");
                if !out.is_empty() {
                    break;
                }
                let (e1, h1) = (stored(&run), run.loads_enthalpy_j());
                let heater_j = run.trace().electric_w.last().copied().expect("heater");
                let loss_j = run.trace().room_heat_w.last().copied().expect("loss");
                let oil_kg = run.vat_streams_total()[2] - oil0;
                let basis = oil_kg * (food_oil_j_kg(before.t_liq_k) - vat_oil_j_kg(before.t_liq_k));
                let residual = (e1 - e0) + (h1 - h0) - (heater_j - loss_j - vented_j + basis);
                let scale = heater_j + loss_j + vented_j.abs() + (e1 - e0).abs() + (h1 - h0).abs();
                worst = worst.max(residual.abs() / scale);
                basis_j += basis;
                vented_total_j += vented_j;
                steps += 1;
                assert!(steps < 600, "the load never lost 20 %");
            }
            println!(
                "case=fry-energy steps={steps} worst_rel={worst:.3e} oil_basis_j={basis_j:.3} \
                 vented_j={vented_total_j:.1}"
            );
            assert!(
                steps > 0 && worst < 1.0e-9,
                "vat plus food energy: {worst:e}"
            );
        });
    }

    /// frankensim-jm0o9.2.8's wiring identity: every step, the oil-side coefficient is the
    /// vessel's immersed coefficient at the step's starting oil state, driven by j_g = the summed
    /// food steam of the step before over the vapour's density at the oil temperature and the
    /// vat's free surface (the declared convention). j_g is above zero whenever there was steam;
    /// the coefficient lies between still oil's and the saturated bubbling one's, and rises above
    /// still oil's once the steam is more than a wisp.
    #[test]
    fn the_fryers_oil_side_coefficient_follows_the_foods_own_steam() {
        let (spec, load) = (fryer(), russet_fries());
        with_cx(7, |cx| {
            let mut run = hot_fryer(&spec, cx);
            run.drop_in(0, &load, LoadEnd::MassLoss(0.2)).expect("drop");
            let (mut steps, mut agitated) = (0, 0);
            loop {
                let before = run.vat().state.clone();
                let lagged = run.trace().vapour_kg_s.last().copied().unwrap_or(0.0);
                let out = run.step(2.0, spec.setpoint_k, cx).expect("fry");
                let (h, j_g) = run.food_oil_h();
                let vessel = run.vat().vat();
                let rho_v = (101_325.0 * MOLAR_MASS_H2O_KG_MOL
                    / (UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * before.t_liq_k))
                    .max(0.05);
                let want_jg = lagged / (rho_v * vessel.config().free_surface_area_m2);
                let want_h = vessel.effective_immersed_htc_w_m2_k(&before, 0.0, want_jg);
                assert_eq!(j_g.to_bits(), want_jg.to_bits(), "step {steps}: j_g {j_g}");
                assert_eq!(h.to_bits(), want_h.to_bits(), "step {steps}: h {h}");
                let (still, saturated) = (
                    vessel.effective_immersed_htc_w_m2_k(&before, 0.0, 0.0),
                    vessel.effective_immersed_htc_w_m2_k(&before, 0.0, 1.0e3),
                );
                assert!(
                    still <= h && h <= saturated,
                    "step {steps}: {h} outside [{still}, {saturated}]"
                );
                if lagged > 0.0 {
                    // A wisp of steam (1e-22 kg at a frozen load's first steps) gives a j_g too
                    // small to lift the coefficient in double precision; any steam gives j_g > 0.
                    assert!(j_g > 0.0, "step {steps}: steam {lagged} left j_g {j_g}");
                }
                if h > still {
                    agitated += 1;
                }
                steps += 1;
                if !out.is_empty() {
                    break;
                }
                assert!(steps < 600, "the load never lost 20 %");
            }
            println!("case=fry-coefficient steps={steps} agitated={agitated}");
            assert!(agitated > 0, "no step of the cook saw the load's steam");
        });
    }

    #[test]
    fn graded_table_names_each_family_once_per_metric() {
        let mut seen = std::collections::BTreeSet::new();
        for g in GRADED {
            assert!(seen.insert((g.family, g.metric, g.reference)), "{g:?}");
        }
        assert!(basis("commercial-deep-fryers").starts_with("graded ("));
        assert_eq!(
            basis("knives-slicers-graters-and-food-processors"),
            "ungraded"
        );
    }

    /// The verdict tally of the deep-physics work, counted from GRADED. Its before-baseline
    /// (frankensim-jm0o9.1.1) was 2 failed-null-baseline, 14 outside, 1 verified-inside and 2
    /// verified-loose-only. A model change that moves a verdict, or a new grade, has to restate it
    /// here. Moves since:
    /// - FPT 3 in walk-in refrigerator, outside to failed-null-baseline (per-room air speed,
    ///   frankensim-jm0o9.2.12): its error fell from 1.75 K to 0.55 K, inside the strict ruler,
    ///   and the lumped constant-h null, at 0.39 K, still beats it.
    /// - FPT 3 in walk-in refrigerator, failed-null-baseline to verified-inside (3-D quarter-pan
    ///   lateral conduction + split convective/radiative air face, 3gc12.28.5): its error fell
    ///   from 0.547 K to 0.257 K, beating the 0.393 K lumped constant-h null by 35%.
    /// - F1521 gas open-top 28 kBtu/h, outside to verified-inside (exhaust-heated wetted pot
    ///   side-wall film via flat-plate laminar average + exact JANAF debit,
    ///   frankensim-jm0o9.2.16): its error fell from 6.140 K to 0.165 K (strict ruler 0.923 K,
    ///   37x reduction, zero fitted parameters).
    #[test]
    fn graded_table_tallies_its_verdicts() {
        let mut tally = std::collections::BTreeMap::new();
        for g in GRADED {
            *tally.entry(g.verdict).or_insert(0_usize) += 1;
        }
        println!("case=graded-tally rows={} verdicts={tally:?}", GRADED.len());
        assert_eq!(GRADED.len(), 19);
        assert_eq!(
            tally.into_iter().collect::<Vec<_>>(),
            [
                ("failed-null-baseline", 2),
                ("outside", 12),
                ("verified-inside", 3),
                ("verified-loose-only", 2),
            ]
        );
    }

    /// The pan sets the induction coupling (frankensim-jm0o9.2.10). On the F1521 coil at its
    /// 3.5 kW rated input from 240 V, a 0.25 m base over a pot at 350 K: tri-ply and cast iron
    /// couple inside fs-em's own 0.84-0.90 band; a thin ferritic sheet (the tri-ply's 430
    /// stainless bottom alone, cut to 0.25 mm) couples and is printed, not ordered against them;
    /// and pure aluminium trips the inverter's cutout, refused by name. The default pan builds
    /// exactly the coil the F1521 induction grade runs.
    #[test]
    fn the_pan_base_sets_the_induction_coupling() {
        assert_eq!(
            induction_config(PanBase::default(), 0.25),
            InductionCoilConfig::commercial_3500w(
                CookwareBaseSpec::tri_ply_stainless(0.25),
                INDUCTION_RINGS
            )
        );
        let couple = |config: InductionCoilConfig, name: &str| -> ApplianceResult<f64> {
            let mut hob = InductionHob::new(config, 298.15, 240.0)?;
            let st = with_cx(3, |cx| hob.step(1.0, 350.0, 3_500.0, 298.15, cx))
                .map_err(|e| format!("{name}: {e}"))?;
            println!(
                "case=induction-pan pan={name} coupling={:.4} pan_w={:.0} elec_w={:.0} \
                 ambient_w={:.0}",
                st.coupling, st.pan_w, st.elec_w, st.ambient_w
            );
            Ok(st.coupling)
        };
        let pan = |material| PanBase {
            material,
            diameter_m: None,
        };
        let tri = couple(
            induction_config(pan(PanMaterial::TriPlyStainless), 0.25),
            "tri-ply",
        )
        .expect("tri-ply couples");
        let iron = couple(
            induction_config(pan(PanMaterial::CastIron), 0.25),
            "cast-iron",
        )
        .expect("cast iron couples");
        let mut sheet = CookwareBaseSpec::tri_ply_stainless(0.25);
        sheet.layers.truncate(1);
        sheet.layers[0].thickness_m = 0.000_25;
        let thin = couple(
            InductionCoilConfig::commercial_3500w(sheet, INDUCTION_RINGS),
            "thin-ferritic",
        )
        .expect("a thin ferritic sheet couples");
        // Tri-ply and cast iron couple inside fs-em's own 0.84-0.90 band. The thin sheet (the
        // tri-ply's ferritic bottom alone, 0.25 mm) is printed, not ordered against them; fs-em
        // couples it slightly above tri-ply. Its eddy currents are confined to about one skin
        // depth, which raises its resistance, while some of the field reaches the tri-ply's
        // aluminium core under 0.6 mm of ferritic steel and lowers that base's resistance.
        for (name, c) in [("tri-ply", tri), ("cast iron", iron)] {
            assert!((0.84..=0.90).contains(&c), "{name} coupling {c}");
        }
        assert!(thin > 0.0 && thin < 1.0, "thin ferritic coupling {thin}");
        let err = couple(
            induction_config(pan(PanMaterial::PureAluminum), 0.25),
            "pure-aluminium",
        )
        .expect_err("a pure aluminium base trips the cutout");
        println!("case=induction-pan-refused error={err}");
        assert!(err.contains("left nominal operation"), "{err}");
    }

    /// Every burner head `fs-gas` models, on each fuel, firing 28,000 Btu/h (HHV) at sea level
    /// under a 13 in pot of water heated from 70 F to 200 F (frankensim-jm0o9.2.11). The fuel's
    /// HHV per kg (its LHV from the GRI-Mech 3.0 enthalpies plus the latent heat of the water it
    /// forms) is its standard gross heat of combustion at 25 C within 0.5 % (methane 890.6 kJ/mol,
    /// propane 2219.2 kJ/mol); the exhaust carries the fuel's carbon at every pot temperature, and
    /// under 0.05 ppm of carbon monoxide (the post-pan equilibrium [`BurnerExhaust`] relies on);
    /// the open top on natural gas heats the pot at an efficiency inside the 35-45 % band of ASTM
    /// F1521 tests of open-top range burners. That efficiency is the heat into the pot's bottom
    /// over the fire, with no pot losses, so it is an upper bound on the water's gain F1521
    /// measures. The other heads' efficiencies are printed only: nothing measured holds them.
    #[test]
    fn burner_heads_and_fuels_burn_their_own_chemistry() {
        const M_C: f64 = 12.011e-3;
        let input_hhv_w = 28_000.0 * BTU_J / 3_600.0;
        let (t0, t1, n) = (f_to_k(70.0), f_to_k(200.0), 16_u32);
        let p = SEA_LEVEL_PRESSURE_PA;
        let mut reference_efficiency = None;
        for style in [
            BurnerStyle::OpenTop,
            BurnerStyle::Sealed,
            BurnerStyle::Infrared,
        ] {
            for fuel in [BurnerFuel::Methane, BurnerFuel::Propane] {
                let burner = HobBurner { style, fuel };
                let hob = GasHob::new(burner, 13.0 * INCH_M, input_hhv_w, t0, p).expect("burner");
                let (m_fuel, gross_j_mol, carbons) = match fuel {
                    BurnerFuel::Methane => (M_CH4_KG_MOL, 890.6e3, 1.0),
                    _ => (M_C3H8_KG_MOL, 2_219.2e3, 3.0),
                };
                let hhv_j_kg = hob.lhv_j_kg * hob.hhv_over_lhv;
                let gross_j_kg = gross_j_mol / m_fuel;
                assert!(
                    (hhv_j_kg / gross_j_kg - 1.0).abs() < 0.005,
                    "{}: HHV {hhv_j_kg} J/kg against {gross_j_kg} J/kg",
                    burner.describe()
                );
                // The heat-up's fire over its heat into the pot: each kelvin takes the pot's heat
                // capacity over the pan heat, at the fire's HHV rate.
                let dt_k = (t1 - t0) / f64::from(n);
                let mut fire_per_kelvin = 0.0;
                let mut co_ppm_max = 0.0_f64;
                for k in 0..n {
                    let t = t0 + (f64::from(k) + 0.5) * dt_k;
                    let op = hob.operating_point(t, 1.0, p).expect("operating point");
                    let fire_w = op.firing_rate_lhv_w * hob.hhv_over_lhv;
                    fire_per_kelvin += fire_w / op.pan_heat_w * dt_k;
                    let y = op.exhaust_mass_fractions;
                    let carbon_out = op.exhaust_kg_s
                        * (y[SLOT_CO2] * M_C / 44.009e-3
                            + y[SLOT_CO] * M_C / 28.010e-3
                            + y[SLOT_CH4] * M_C / M_CH4_KG_MOL
                            + y[SLOT_C3H8] * 3.0 * M_C / M_C3H8_KG_MOL);
                    let carbon_in = op.firing_rate_lhv_w / hob.lhv_j_kg * carbons * M_C / m_fuel;
                    assert!(
                        (carbon_out / carbon_in - 1.0).abs() < 1.0e-3,
                        "{} at {t} K: carbon {carbon_out} kg/s out of {carbon_in} kg/s in",
                        burner.describe()
                    );
                    assert!(op.y_co_exhaust.is_finite() && op.y_co_exhaust >= 0.0);
                    co_ppm_max = co_ppm_max.max(op.y_co_exhaust * 1.0e6);
                }
                let efficiency = (t1 - t0) / fire_per_kelvin;
                println!(
                    "case=burner-head burner={:?} hhv_mj_kg={:.3} gross_mj_kg={:.3} \
                     hhv_over_lhv={:.4} heat_up_efficiency={efficiency:.4} co_ppm_max={co_ppm_max:.3e}",
                    burner.describe(),
                    hhv_j_kg / 1.0e6,
                    gross_j_kg / 1.0e6,
                    hob.hhv_over_lhv
                );
                assert!(
                    co_ppm_max < 0.05,
                    "{}: the post-pan exhaust holds {co_ppm_max} ppm CO",
                    burner.describe()
                );
                if burner.is_reference() {
                    reference_efficiency = Some(efficiency);
                }
            }
        }
        let e = reference_efficiency.expect("the open top on natural gas ran");
        assert!(
            (0.35..=0.45).contains(&e),
            "open-top natural gas heat-up efficiency {e}"
        );
    }

    /// frankensim-jm0o9.2.16: carrying `fs-gas` exhaust along the wetted pot side wall keeps
    /// firing, bottom heat, rim temperature, CO and composition bit-identical to film-off, debits
    /// exact JANAF exhaust enthalpy to `< 1e-9`, and matches the laminar flat-plate similarity
    /// solution (Z. Angew. Math. Mech. 1921) integrated independently via RK4 shooting.
    #[test]
    fn gas_side_wall_film_conserves_enthalpy_keeps_bottom_unchanged_and_matches_similarity() {
        let input_hhv_w = 29_296.0 * BTU_J / 3_600.0;
        let d_m = 13.0 * INCH_M;
        let h_m = 9.0 * INCH_M;
        let t0 = f_to_k(70.0);
        let p = SEA_LEVEL_PRESSURE_PA;
        let load = PotLoad::new(p, 20.0 * LB_KG, 6.38 * LB_KG, 921.1, t0).expect("pot load");
        let wetted_m = load.wetted_wall_m(d_m, h_m).expect("wetted height");
        assert!(wetted_m > 0.09 && wetted_m < 0.12, "wetted_m={wetted_m}");

        let off = GasHob::open_top(d_m, input_hhv_w, t0, p).expect("film off");
        let on = GasHob::open_top(d_m, input_hhv_w, t0, p)
            .expect("film on")
            .with_wetted_wall(wetted_m)
            .expect("wetted wall");
        for t_pot in [f_to_k(70.0), f_to_k(135.0), f_to_k(200.0)] {
            let op_off = off.operating_point(t_pot, 1.0, p).expect("op off");
            let op_on = on.operating_point(t_pot, 1.0, p).expect("op on");
            assert_eq!(op_off.side_wall_heat_w, 0.0);
            assert_eq!(op_off.pan_heat_w.to_bits(), op_off.bottom_heat_w.to_bits());
            assert_eq!(
                op_off.exhaust_temp_k.to_bits(),
                op_off.rim_exhaust_temp_k.to_bits()
            );
            // Film-on leaves firing, bottom heat, rim temperature, CO and composition bit-identical.
            assert_eq!(
                op_on.firing_rate_lhv_w.to_bits(),
                op_off.firing_rate_lhv_w.to_bits()
            );
            assert_eq!(
                op_on.bottom_heat_w.to_bits(),
                op_off.bottom_heat_w.to_bits()
            );
            assert_eq!(
                op_on.rim_exhaust_temp_k.to_bits(),
                op_off.rim_exhaust_temp_k.to_bits()
            );
            assert_eq!(op_on.exhaust_kg_s.to_bits(), op_off.exhaust_kg_s.to_bits());
            assert_eq!(op_on.y_co_exhaust.to_bits(), op_off.y_co_exhaust.to_bits());
            assert_eq!(op_on.exhaust_mass_fractions, op_off.exhaust_mass_fractions);
            assert!(
                op_on.side_wall_heat_w > 170.0,
                "expected nonzero side-wall film heat > 170 W, got {}",
                op_on.side_wall_heat_w
            );
            assert!(
                (op_on.pan_heat_w - (op_on.bottom_heat_w + op_on.side_wall_heat_w)).abs() < 1.0e-12
            );
            assert!(op_on.exhaust_temp_k < op_on.rim_exhaust_temp_k);
            // Exact JANAF enthalpy debit closure to 1e-9.
            let h_rim = on
                .exhaust_enthalpy_j_kg(op_on.rim_exhaust_temp_k, &op_on.exhaust_mass_fractions)
                .expect("h_rim");
            let h_out = on
                .exhaust_enthalpy_j_kg(op_on.exhaust_temp_k, &op_on.exhaust_mass_fractions)
                .expect("h_out");
            let debit_w = op_on.exhaust_kg_s * (h_rim - h_out);
            let rel_err = (debit_w - op_on.side_wall_heat_w).abs() / op_on.firing_rate_lhv_w;
            assert!(
                rel_err < 1.0e-9,
                "exhaust debit {debit_w} W vs side_wall_heat_w {} W (rel {rel_err:e})",
                op_on.side_wall_heat_w
            );
            assert!(op_on.enthalpy_residual_rel < 1.0e-9);
        }

        // Independent RK4 shooting solution of the laminar flat-plate similarity ODE
        // f''' + 0.5 f f'' = 0, f(0)=0, f'(0)=0, f'(inf)=1 -> mean Nu = 2 f''(0) Re^(1/2) Pr^(1/3).
        let shoot = |fpp0: f64| -> f64 {
            let (mut f, mut fp, mut fpp) = (0.0_f64, 0.0_f64, fpp0);
            let h = 0.01;
            for _ in 0..1000 {
                let k1 = (fp, fpp, -0.5 * f * fpp);
                let k2 = (
                    fp + 0.5 * h * k1.1,
                    fpp + 0.5 * h * k1.2,
                    -0.5 * (f + 0.5 * h * k1.0) * (fpp + 0.5 * h * k1.2),
                );
                let k3 = (
                    fp + 0.5 * h * k2.1,
                    fpp + 0.5 * h * k2.2,
                    -0.5 * (f + 0.5 * h * k2.0) * (fpp + 0.5 * h * k2.2),
                );
                let k4 = (
                    fp + h * k3.1,
                    fpp + h * k3.2,
                    -0.5 * (f + h * k3.0) * (fpp + h * k3.2),
                );
                f += h / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0);
                fp += h / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1);
                fpp += h / 6.0 * (k1.2 + 2.0 * k2.2 + 2.0 * k3.2 + k4.2);
            }
            fp
        };
        let (mut lo, mut hi) = (0.2_f64, 0.5_f64);
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if shoot(mid) < 1.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let fpp0 = 0.5 * (lo + hi);
        let op_mid = on.operating_point(f_to_k(135.0), 1.0, p).expect("op mid");
        let (h_card, _) = GasHob::side_wall_film_h_w_m2_k(
            op_mid.rim_exhaust_temp_k,
            f_to_k(135.0),
            op_mid.exhaust_kg_s,
            d_m,
            wetted_m,
            on.cfg.standoff_gap_m,
            p,
        )
        .expect("side film");
        let t_film = 0.5 * (op_mid.rim_exhaust_temp_k + f_to_k(135.0));
        let g = GasState::try_new(&GasSpec::dry_air_ussa1976(), t_film, p).expect("air");
        let u = op_mid.exhaust_kg_s / (g.density * PI * d_m * on.cfg.standoff_gap_m);
        let re = g.density * u * wetted_m / g.dynamic_viscosity;
        let nu_sim = 2.0 * fpp0 * re.sqrt() * g.prandtl.cbrt();
        let h_sim = nu_sim * g.thermal_conductivity / wetted_m;
        assert!(
            (h_card / h_sim - 1.0).abs() < 2.0e-3,
            "card h={h_card} vs similarity h={h_sim} (f''(0)={fpp0:.6})"
        );
    }

    /// A new output, or a new model in a graded family, is `ungraded` until `GRADED_OUTPUTS`
    /// lists it: a salamander shares the griddle family's id, not its F1275 grade.
    #[test]
    fn new_outputs_and_models_default_to_ungraded() {
        let griddles = "griddles-charbroilers-and-salamanders";
        assert!(basis(griddles).starts_with("graded (astm-f1275-heavy-load"));
        assert_eq!(
            basis_for(
                "appliance-day",
                "cold-chain-walkins-blast-chillers-and-ice-machines"
            ),
            "ungraded"
        );
        assert_eq!(basis_for("salamander-top-browning", griddles), "ungraded");
        assert_eq!(
            basis_for("burner-co-emission", "gas-ranges-and-woks"),
            "ungraded"
        );
        assert_eq!(
            basis_for("appliance-day", "commercial-deep-fryers"),
            basis("commercial-deep-fryers")
        );
        for (output, family) in GRADED_OUTPUTS {
            assert!(
                GRADED.iter().any(|g| g.family == *family),
                "{output}: {family} has no committed grade to carry"
            );
            assert_eq!(basis_for(output, family), basis(family));
        }
    }

    /// G0/G3: two baskets per F1361 load, independent of their event order.
    #[test]
    fn f1361_day_requires_every_drop_to_match_the_food_and_load_ratio() {
        let fryer = DayAppliance::Fryer(fryer());
        let mut fries = russet_fries();
        let id = "potato-fry-shoestring-frozen";
        fries.food.card = crate::kitchen_food::FoodCard::parse(
            id,
            crate::kitchen_food::embedded_food_card(id).expect("F1361 food"),
        )
        .expect("frozen shoestring card");
        fries.mass_kg = 3.0 * LB_KG;
        let mut d = day(600.0);
        d.loads = vec![fries.clone(), fries.clone(), fries];
        d.loads[1].basket = 1;
        let label = |day: &OperatingDay, events: &[(f64, usize)]| {
            let mut trace = DayTrace::new();
            trace.events = events
                .iter()
                .map(|&(at_s, load)| DayEvent::LoadIn { at_s, load })
                .collect();
            let basis = fryer.day_basis("commercial-deep-fryers", day, &trace);
            assert!(basis.contains("astm-f1361-preheat: verified-loose-only"));
            assert!(basis.contains("astm-f1361-idle-energy-rate: outside"));
            basis
        };
        let pair = [(100.0, 0), (100.0, 1)];
        let full = label(&d, &pair);
        assert!(full.contains("astm-f1361-heavy-load: outside"), "{full}");
        assert_eq!(label(&d, &[pair[1], pair[0]]), full);
        let idle = label(&d, &[]);
        assert!(!idle.contains("astm-f1361-heavy-load"), "{idle}");
        assert_eq!(label(&d, &[(100.0, 0), (300.0, 1)]), idle);
        assert_eq!(label(&d, &[pair[0], pair[1], (300.0, 2)]), idle);
        d.loads[1].t0_k = 280.0;
        assert_eq!(label(&d, &pair), idle);
        d.loads[1].food = russet_fries().food;
        d.loads[1].t0_k = d.loads[0].t0_k;
        assert_eq!(label(&d, &pair), idle);
    }

    /// A grade is lent only inside its reference's envelope (frankensim-jm0o9.2.5): the 17 kW,
    /// 50 lb F1361 fryer carries the family's grades; a 30 kW fryer, a 120 lb vat, a fryer with no
    /// oil given and one with a non-finite input do not, and each label says what missed.
    #[test]
    fn a_fryer_outside_the_f1361_envelopes_is_ungraded() {
        let envelopes = grade_envelopes().expect("the committed envelopes parse");
        assert_eq!(envelopes.len(), GRADED.len());
        let family = "commercial-deep-fryers";
        let graded = basis_at("appliance-day", family, &fryer_envelope_point(&fryer()));
        assert_eq!(graded, basis(family));
        println!("case=grade-envelope fryer=17kW basis={graded}");

        let big = FryerSpec {
            rated_w: 30_000.0,
            ..fryer()
        };
        let label = basis_at("appliance-day", family, &fryer_envelope_point(&big));
        println!("case=grade-envelope fryer=30kW basis={label}");
        assert!(label.starts_with("ungraded (outside every graded envelope: "));
        assert!(label.contains("input_w 30000.000 not in [11600.000, 26100.000]"));
        // Three fryer envelopes, three reasons, none of them a verdict.
        assert_eq!(label.matches("f1361-electric-fryer").count(), 3);
        for g in GRADED.iter().filter(|g| g.family == family) {
            assert!(
                !label.contains(&format!("{}: {}", g.metric, g.verdict)),
                "{label}"
            );
        }

        let deep = FryerSpec {
            active_oil_kg: 50.0,
            ..fryer()
        };
        let label = basis_at("idle-energy", family, &fryer_envelope_point(&deep));
        assert!(label.contains("oil_kg"), "{label}");

        let mut no_oil = fryer_envelope_point(&fryer());
        no_oil.axes.remove("oil_kg");
        let label = basis_at("appliance-day", family, &no_oil);
        assert!(label.contains("oil_kg not given"), "{label}");

        let nan = fryer_envelope_point(&fryer()).axis("input_w", f64::NAN);
        let label = basis_at("appliance-day", family, &nan);
        assert!(label.starts_with("ungraded (outside"), "{label}");

        // The heavy-load envelope's load axis, given, is checked; absent, it is not.
        let heavy = fryer_envelope_point(&fryer()).axis("load_over_oil", 0.5);
        let label = basis_at("appliance-day", family, &heavy);
        assert!(!label.contains("astm-f1361-heavy-load"), "{label}");
        assert!(label.contains("astm-f1361-preheat"), "{label}");

        // A pair `GRADED_OUTPUTS` does not list is ungraded whatever the point.
        let label = basis_at("oil-aging", family, &fryer_envelope_point(&fryer()));
        assert_eq!(label, "ungraded");

        // A gas hob is the F1521 open top's only at its input and water; an induction zone only
        // with the graded tri-ply pan.
        let pot = PotSpec {
            water_kg: 9.07,
            vessel_kg: 2.9,
            vessel_cp: 460.0,
            diameter_m: 0.32,
            height_m: 0.19,
            emissivity: 0.17,
        };
        let open_top = HobBurner::default();
        let gas = "gas-ranges-and-woks";
        let hob = |w: f64| basis_at("checkup", gas, &gas_hob_envelope_point(open_top, w, &pot));
        assert_eq!(hob(10_250.0), basis(gas));
        assert!(hob(20_000.0).starts_with("ungraded (outside"));
        let electric = "electric-and-induction-ranges";
        let zone = |pan| {
            basis_at(
                "checkup",
                electric,
                &induction_envelope_point(2_600.0, &pot, pan),
            )
        };
        assert_eq!(zone(PanBase::default()), basis(electric));
        let wide = PanBase {
            diameter_m: Some(0.28),
            ..PanBase::default()
        };
        assert!(zone(wide).contains("pan_base_diameter a 280 mm base is not"));
    }

    fn envelope(
        reference: &'static str,
        bounds: &'static [(&'static str, f64, f64)],
    ) -> GradeEnvelope {
        GradeEnvelope {
            reference,
            family: "cold-chain-walkins-blast-chillers-and-ice-machines",
            metric: "fpt-2013-pan-cooling",
            bounds,
            categories: &[("medium", &["any"])],
        }
    }

    /// Alternative references combine by union, each lending its own verdict: two disjoint
    /// envelopes, an output inside one, the other, neither; two overlapping envelopes whose
    /// verdicts disagree report both, in `GRADED` order, whatever the card order.
    #[test]
    fn alternative_envelopes_union_and_carry_their_own_verdicts() {
        let family = "cold-chain-walkins-blast-chillers-and-ice-machines";
        // The committed verdicts these references carry.
        let freezer = "fpt2013-tomato-sauce-3in-walkin-freezer"; // failed-null-baseline
        let bath = "fpt2013-tomato-sauce-3in-ice-bath"; // verified-inside
        let at = |x: f64| {
            EnvelopePoint::default()
                .axis("x", x)
                .category("medium", "any")
        };
        let label = |cards: &[GradeEnvelope], x: f64| {
            let refs: Vec<&GradeEnvelope> = cards.iter().collect();
            envelope_label(family, &refs, &[at(x)])
        };

        let disjoint = [
            envelope(freezer, &[("x", 0.0, 1.0)]),
            envelope(bath, &[("x", 2.0, 3.0)]),
        ];
        let first = label(&disjoint, 0.5);
        let second = label(&disjoint, 2.5);
        let neither = label(&disjoint, 1.5);
        println!("case=grade-envelope-union first={first} second={second} neither={neither}");
        // Inside the reference whose verdict is failed-null-baseline: it says so, not a bare
        // graded.
        assert_eq!(first, "graded (fpt-2013-pan-cooling: failed-null-baseline)");
        assert_eq!(second, "graded (fpt-2013-pan-cooling: verified-inside)");
        assert!(neither.starts_with("ungraded (outside every graded envelope: "));
        assert!(neither.contains(&format!("{freezer}: x 1.500 not in [0.000, 1.000]")));
        assert!(neither.contains(&format!("{bath}: x 1.500 not in [2.000, 3.000]")));
        // An output whose pair no grade measured.
        assert_eq!(
            basis_at_all("no-such-output", family, &[at(0.5)]),
            "ungraded"
        );
        // Several appliances: inside only when every one is.
        let refs: Vec<&GradeEnvelope> = disjoint.iter().collect();
        assert!(envelope_label(family, &refs, &[at(0.5), at(2.5)]).starts_with("ungraded"));
        assert!(envelope_label(family, &refs, &[]).starts_with("ungraded"));

        let overlap = [
            envelope(freezer, &[("x", 0.0, 2.0)]),
            envelope(bath, &[("x", 1.0, 3.0)]),
        ];
        let both = label(&overlap, 1.5);
        let reversed = label(&[overlap[1].clone(), overlap[0].clone()], 1.5);
        println!("case=grade-envelope-overlap both={both}");
        assert_eq!(
            both,
            "graded (fpt-2013-pan-cooling: verified-inside; fpt-2013-pan-cooling: \
             failed-null-baseline)"
        );
        assert_eq!(both.as_bytes(), reversed.as_bytes());
        // A category the point gives must be one the reference measured.
        let wrong = EnvelopePoint::default()
            .axis("x", 1.5)
            .category("medium", "other");
        let refs: Vec<&GradeEnvelope> = overlap.iter().collect();
        assert!(envelope_label(family, &refs, &[wrong]).contains("medium other is not any"));
    }

    /// Every `basis` a kitchen report writes goes through `basis_for` (or the envelope-aware
    /// `basis_at`) with a literal output key, so what may carry a family's grade is the
    /// `GRADED_OUTPUTS` list and nothing else: a direct `basis(...)` call in another kitchen
    /// module fails here, naming its file and line.
    #[test]
    fn kitchen_reports_label_their_outputs_through_basis_for() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files: Vec<_> = std::fs::read_dir(&src)
            .expect("fs-cli src")
            .map(|e| e.expect("dir entry").path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("kitchen_"))
                    && p.extension().is_some_and(|x| x == "rs")
                    && !p.ends_with("kitchen_appliance.rs")
            })
            .collect();
        files.sort();
        let mut direct = Vec::new();
        let mut keys = std::collections::BTreeSet::new();
        for path in &files {
            let text = std::fs::read_to_string(path).expect("kitchen module");
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("?");
            // Comments may name `basis(family)`; only code counts.
            let code: Vec<&str> = text
                .lines()
                .map(|l| l.find("//").map_or(l, |i| &l[..i]))
                .collect();
            for (i, line) in code.iter().enumerate() {
                for (at, _) in line.match_indices("basis(") {
                    let before = &line[..at];
                    let prev = before.chars().next_back();
                    let ident = prev.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
                    if !ident && prev != Some('.') && !before.trim_end().ends_with("fn") {
                        direct.push(format!("{name}:{}", i + 1));
                    }
                }
            }
            let joined = code.join("\n");
            for call in ["basis_for(", "basis_at(", "basis_at_all("] {
                for (at, _) in joined.match_indices(call) {
                    let before = joined[..at].chars().next_back();
                    if before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
                        || joined[..at].trim_end().ends_with("fn")
                    {
                        continue;
                    }
                    let rest = joined[at + call.len()..].trim_start();
                    let key = rest
                        .strip_prefix('"')
                        .and_then(|r| r.split_once('"'))
                        .map(|(k, _)| k);
                    match key {
                        Some(k) => {
                            keys.insert(k.to_owned());
                        }
                        None => direct.push(format!("{name}: {call} without a literal output key")),
                    }
                }
            }
        }
        println!(
            "case=basis-lint files={} output_keys={keys:?} listed={}",
            files.len(),
            GRADED_OUTPUTS.len()
        );
        assert!(
            direct.is_empty(),
            "label outputs with basis_for(\"<output>\", family): {direct:?}"
        );
        for (output, _) in GRADED_OUTPUTS {
            assert!(
                keys.contains(*output),
                "GRADED_OUTPUTS lists {output}, which no kitchen report writes"
            );
        }
    }

    #[test]
    fn graded_table_matches_the_committed_receipts() {
        use fs_scenario::kitchen::{JsonValue, parse_canonical_json};
        let grades =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/kitchens/grades");
        let mut committed = std::collections::BTreeSet::new();
        for entry in std::fs::read_dir(&grades).expect("grades directory") {
            let ledger = entry.expect("dir entry").path().join("receipt.jsonl");
            let Ok(text) = std::fs::read_to_string(&ledger) else {
                continue;
            };
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let Ok(JsonValue::Object(r)) = parse_canonical_json(line) else {
                    panic!("{}: a receipt line must be a JSON object", ledger.display());
                };
                let field = |k: &str| match r.get(k) {
                    Some(JsonValue::String(s)) => s.clone(),
                    _ => panic!("{}: no string {k}", ledger.display()),
                };
                let Some(JsonValue::Array(metrics)) = r.get("metrics") else {
                    panic!("{}: a receipt line carries its metrics", ledger.display());
                };
                let Some(JsonValue::Object(first)) = metrics.first() else {
                    panic!(
                        "{}: a receipt line has at least one metric",
                        ledger.display()
                    );
                };
                let (Some(JsonValue::Number(error)), Some(JsonValue::String(unit))) =
                    (first.get("candidate_error"), first.get("unit"))
                else {
                    panic!(
                        "{}: a metric has its candidate_error and unit",
                        ledger.display()
                    );
                };
                committed.insert((
                    field("family"),
                    field("scenario_id"),
                    field("verdict"),
                    format!("{error:.9e}"),
                    unit.clone(),
                ));
            }
        }
        let table: std::collections::BTreeSet<_> = GRADED
            .iter()
            .map(|g| {
                (
                    g.family.to_owned(),
                    g.reference.to_owned(),
                    g.verdict.to_owned(),
                    format!("{:.9e}", g.error),
                    g.error_unit.to_owned(),
                )
            })
            .collect();
        assert_eq!(
            table, committed,
            "GRADED lists every committed receipt, and only those"
        );
    }

    #[test]
    fn whole_cycles_span_on_switch_to_on_switch() {
        let mut trace = DayTrace::new();
        trace.t_s = (1..=10).map(f64::from).collect();
        // Step i runs from i s to i + 1 s. On in steps 0-1, 4 and 7: on-switches at 0, 4 and 7 s.
        let series = [5.0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0];
        assert_eq!(trace.whole_cycles(&series, 0.0, 10.0), Some((0.0, 7.0, 2)));
        assert_eq!(trace.whole_cycles(&series, 1.0, 10.0), Some((4.0, 7.0, 1)));
        assert_eq!(trace.whole_cycles(&series, 5.0, 10.0), None);
        assert_eq!(trace.whole_cycles(&series, 0.0, 2.0), None);
    }

    #[test]
    fn piecewise_schedules_take_the_latest_entry() {
        let s = [(0.0, 1.0), (10.0, 2.0), (20.0, 3.0)];
        assert_eq!(piecewise(&s, -1.0, 9.0), 9.0);
        assert_eq!(piecewise(&s, 0.0, 9.0), 1.0);
        assert_eq!(piecewise(&s, 15.0, 9.0), 2.0);
        assert_eq!(piecewise(&s, 25.0, 9.0), 3.0);
    }

    /// A full-height cabinet: interior 23 x 25.5 x 58.5 in, 3 in of insulation, one door.
    fn cabinet() -> CabinetSpec {
        CabinetSpec {
            interior_m: [23.0 * INCH_M, 25.5 * INCH_M, 58.5 * INCH_M],
            wall_m: 3.0 * INCH_M,
            liner_m: SHEET_22GA_M,
            skin_m: SHEET_20GA_M,
            insulation_k_w_m_k: 0.04,
            insulation_rho_kg_m3: 105.0,
            insulation_cp_j_kg_k: 720.0,
            fittings_j_k_m3: 15_000.0,
            doors: 1,
            door_m: [23.0 * INCH_M, 58.5 * INCH_M],
            door_edge_w_m_k: 1.0,
            element_w: 1_200.0,
            differential_k: 2.0,
            skin_emissivity: EMISSIVITY_STAINLESS_POLISHED,
            pan_water_kg: 0.0,
            humidity_w: 0.0,
            seal_air_kg_s: 0.0,
            hold_k: f_to_k(150.0),
        }
    }

    fn cabinet_day(horizon_s: f64) -> CabinetDay {
        CabinetDay {
            room: MoistAirState::new(f_to_k(75.0), 0.4),
            p_pa: 101_325.0,
            horizon_s,
            step_s: 2.0,
            setpoint_k: f_to_k(150.0),
            openings: Vec::new(),
            rh_set: None,
        }
    }

    #[test]
    fn cabinet_books_close_through_preheat_idle_doors_and_humidity() {
        let mut spec = cabinet();
        spec.pan_water_kg = 2.0;
        spec.humidity_w = 500.0;
        spec.seal_air_kg_s = 2.0e-4;
        let mut day = cabinet_day(4.0 * 3_600.0);
        day.openings = vec![(3_600.0, 20.0), (5_400.0, 45.0), (9_000.0, 10.0)];
        day.rh_set = Some(0.6);
        let run = run_cabinet(&spec, &day).expect("cabinet run");
        println!(
            "case=cabinet-books ready_s={:?} kwh={:.4} evaporated_kg={:.4} max_step_defect={:.2e} \
             residual={:.2e}",
            run.ready_s,
            run.electric_kwh,
            run.evaporated_kg,
            run.max_step_defect_rel,
            run.energy_residual_rel
        );
        assert!(
            run.max_step_defect_rel < 1.0e-9,
            "{}",
            run.max_step_defect_rel
        );
        assert!(
            run.energy_residual_rel < 1.0e-9,
            "{}",
            run.energy_residual_rel
        );
        assert!(run.ready_s.is_some_and(|s| s > 0.0 && s < 3_600.0));
        assert!(run.evaporated_kg > 0.0 && run.evaporated_kg < 2.0);
        let last_rh = *run.rh.last().expect("steps");
        // The pan only adds vapour, so as the thermostat lets the inside fall through its 2 K
        // differential the humidity rises above the setting by the saturation pressure's slope,
        // about 4.4 %/K at 150 F.
        assert!((0.58..0.67).contains(&last_rh), "{last_rh}");
        assert_eq!(
            run,
            run_cabinet(&spec, &day).expect("again"),
            "deterministic"
        );
    }

    #[test]
    fn cabinet_idle_is_its_steady_loss_and_walls_and_fittings_shape_it() {
        let spec = cabinet();
        let day = cabinet_day(12.0 * 3_600.0);
        let run = run_cabinet(&spec, &day).expect("cabinet run");
        // Whole thermostat cycles over the last two hours: on-switch to on-switch.
        let on: Vec<usize> = (1..run.element_w.len())
            .filter(|&i| {
                run.t_s[i] > 10.0 * 3_600.0 && run.element_w[i] > 0.0 && run.element_w[i - 1] <= 0.0
            })
            .collect();
        assert!(
            on.len() >= 3,
            "the thermostat cycles at idle: {} on-switches",
            on.len()
        );
        let (a, b) = (on[0], on[on.len() - 1]);
        let span = (b - a) as f64;
        let mean_w = run.element_w[a..b].iter().sum::<f64>() / span;
        let mean_k = run.inside_k[a..b].iter().sum::<f64>() / span;
        let cab = HoldingCabinet::new(&spec, day.room, day.p_pa).expect("cabinet");
        let (wall, edge) = cab
            .steady_loss_w(mean_k, day.room.temperature_k)
            .expect("steady loss");
        println!(
            "case=cabinet-idle cycles={} mean_w={mean_w:.1} steady_w={:.1} (walls {wall:.1}, \
             edges {edge:.1}) mean_inside_f={:.2}",
            on.len() - 1,
            wall + edge,
            k_to_f(mean_k)
        );
        assert!(
            ((wall + edge) - mean_w).abs() < 0.02 * mean_w,
            "{mean_w} vs {}",
            wall + edge
        );

        let mut thick = spec.clone();
        thick.wall_m *= 2.0;
        let thick_cab = HoldingCabinet::new(&thick, day.room, day.p_pa).expect("cabinet");
        let (thick_wall, _) = thick_cab
            .steady_loss_w(mean_k, day.room.temperature_k)
            .expect("steady loss");
        // Twice the insulation: the conduction roughly halves, less the larger mean area, and
        // the skin film stays in series.
        assert!(thick_wall < 0.75 * wall, "{thick_wall} vs {wall}");

        let mut heavy = spec.clone();
        heavy.fittings_j_k_m3 *= 2.0;
        let short = cabinet_day(3_600.0);
        let light = run_cabinet(&spec, &short)
            .expect("run")
            .ready_s
            .expect("ready");
        let slow = run_cabinet(&heavy, &short)
            .expect("run")
            .ready_s
            .expect("ready");
        println!("case=cabinet-fittings ready_s={light:.1} heavier_ready_s={slow:.1}");
        assert!(slow > light);
    }

    #[test]
    fn a_door_opening_drops_the_inside_and_its_recovery_is_logged() {
        let spec = cabinet();
        let mut day = cabinet_day(3.0 * 3_600.0);
        day.openings = vec![(2.0 * 3_600.0, 15.0), (2.5 * 3_600.0, 60.0)];
        let run = run_cabinet(&spec, &day).expect("cabinet run");
        for r in &run.recoveries {
            println!(
                "case=cabinet-door opened_s={} open_s={} low_f={:.2} recovery_s={:?}",
                r.opened_s,
                r.closed_s - r.opened_s,
                k_to_f(r.low_k),
                r.recovery_s
            );
        }
        let [short, long] = run.recoveries[..] else {
            panic!("two openings")
        };
        assert!(short.low_k < day.setpoint_k - 1.0, "{}", short.low_k);
        assert!(long.low_k < short.low_k);
        let (Some(short_s), Some(long_s)) = (short.recovery_s, long.recovery_s) else {
            panic!("both openings recover: {short:?} {long:?}")
        };
        assert!(long_s > short_s, "{long_s} vs {short_s}");

        // With the humidity pan holding 60 %, the openings cost water.
        let mut wet = spec.clone();
        wet.pan_water_kg = 3.0;
        wet.humidity_w = 500.0;
        let mut closed = day.clone();
        closed.openings.clear();
        closed.rh_set = Some(0.6);
        let mut opened = day.clone();
        opened.rh_set = Some(0.6);
        let shut = run_cabinet(&wet, &closed).expect("run").evaporated_kg;
        let used = run_cabinet(&wet, &opened).expect("run").evaporated_kg;
        println!("case=cabinet-door-water closed_kg={shut:.4} with_openings_kg={used:.4}");
        assert!(used > shut);
    }

    /// A 36 x 24 in, 3/4 in steel griddle with three 3.6 kW zones.
    fn griddle() -> GriddleSpec {
        GriddleSpec {
            plate_m: [36.0 * INCH_M, 24.0 * INCH_M],
            thickness_m: 0.75 * INCH_M,
            plate_k_w_m_k: 51.9,
            plate_rho_kg_m3: 7_861.0,
            plate_cp_j_kg_k: 460.5,
            emissivity: 0.3,
            zones: 3,
            zone_w: 3_600.0,
            differential_k: 2.0,
            attached_j_k_m2: 20_000.0,
            chassis_w_m2_k: 4.0,
        }
    }

    fn patty_test(warmup_loads: usize, loads: usize) -> GriddleCookTest {
        let card = crate::kitchen_food::FoodCard::parse(
            "beef-ground-80-20-patty",
            include_str!(
                "../../../data/matdb/kitchen-v1/foods/beef-ground-80-20-patty/constitutive.tsv"
            ),
        )
        .expect("card");
        let area = PI * (0.5 * 4.75 * INCH_M).powi(2);
        GriddleCookTest {
            room_k: f_to_k(77.0),
            room_rh: 0.5,
            p_pa: 101_325.0,
            setpoint_k: f_to_k(375.0),
            ready_k: f_to_k(350.0),
            settle_s: 600.0,
            food: FoodSpec {
                card,
                family: crate::kitchen_food::ClosureFamily::Muscle,
                geometry: FoodGeometry::Slab {
                    thickness_m: 0.1134 / (976.0 * area),
                    area_m2: area,
                    both_faces: false,
                },
                n_cells: 10,
            },
            piece_kg: 0.1134,
            pieces: 24,
            food_t0_k: f_to_k(0.0),
            contact_w_m2_k: 300.0,
            water_loss_end: 0.3,
            turnaround_s: 30.0,
            warmup_loads,
            loads,
            step_s: 1.0,
            max_cook_s: 3_600.0,
        }
    }

    #[test]
    fn griddle_books_close_and_each_patty_load_logs_its_recovery() {
        let spec = griddle();
        let test = patty_test(1, 2);
        let run = with_cx(5, |cx| run_griddle_cook(&spec, &test, cx)).expect("griddle run");
        for (k, l) in run.loads.iter().enumerate() {
            println!(
                "case=griddle-load load={k} placed_s={:.0} turned_s={:.0} cook_s={:.0} \
                 recovery_s={:.0} low_f={:.1} water_loss={:.3} food_kj={:.1}",
                l.placed_s,
                l.turned_s,
                l.removed_s - l.placed_s,
                l.recovery_s,
                k_to_f(l.low_k),
                l.water_loss,
                l.food_j / 1e3
            );
            assert!(l.placed_s < l.turned_s && l.turned_s < l.removed_s, "{l:?}");
            assert!(l.recovery_s >= 0.0 && l.recovery_s.is_finite(), "{l:?}");
            assert!(
                l.low_k < test.setpoint_k - 1.0,
                "frozen patties pull the surface below its setpoint: {l:?}"
            );
            assert!(
                l.water_loss >= test.water_loss_end && l.food_j > 0.0,
                "{l:?}"
            );
            // frankensim-jm0o9.1.12.3: the patty's mid-depth and volume-mean temperatures at
            // removal, beside the first cell `core_k` reports (the face that started on the
            // plate, in the air since the turn). Coolest and warmest zone.
            println!(
                "case=griddle-removal load={k} mid_f={:.1}..{:.1} mean_f={:.1}..{:.1} \
                 first_cell_f={:.1}..{:.1}",
                k_to_f(l.removal_mid_k[0]),
                k_to_f(l.removal_mid_k[1]),
                k_to_f(l.removal_mean_k[0]),
                k_to_f(l.removal_mean_k[1]),
                k_to_f(l.removal_first_cell_k[0]),
                k_to_f(l.removal_first_cell_k[1]),
            );
            for t in [l.removal_mid_k, l.removal_mean_k, l.removal_first_cell_k] {
                assert!(t[0] <= t[1], "{l:?}");
                assert!(
                    t[0] > test.food_t0_k && t[1] < test.setpoint_k + 10.0,
                    "{l:?}"
                );
            }
        }
        let [start, end] = run.test_s;
        println!(
            "case=griddle-books preheat_s={:.0} test_s={:.0} kwh={:.3} food_kg={:.3} \
             food_kwh={:.3} defect={:.2e} residual={:.2e} food_defect={:.2e}",
            run.preheat_s,
            end - start,
            run.test_electric_j / 3.6e6,
            run.test_food_kg,
            run.test_food_j / 3.6e6,
            run.max_step_defect_rel,
            run.energy_residual_rel,
            run.max_food_enthalpy_defect
        );
        assert_eq!(run.loads.len(), 3);
        assert!(
            run.max_step_defect_rel < 1.0e-9,
            "{}",
            run.max_step_defect_rel
        );
        assert!(
            run.energy_residual_rel < 1.0e-9,
            "{}",
            run.energy_residual_rel
        );
        assert!((run.test_food_kg - 2.0 * 24.0 * 0.1134).abs() < 1.0e-12);
        assert!(run.test_food_j > 0.0 && run.test_food_j < run.test_electric_j);
        assert!(run.preheat_s > 0.0 && start > run.preheat_s && end > start);
    }

    #[test]
    fn griddle_idle_is_its_steady_loss_and_attached_mass_slows_the_preheat() {
        let spec = griddle();
        let (room_k, p) = (f_to_k(77.0), 101_325.0);
        let mut g = Griddle::new(&spec, room_k, p).expect("griddle");
        let setpoint = f_to_k(375.0);
        let none = vec![0.0; spec.zones];
        let (mut t, mut on_j, mut window_s, mut plate_k_s) = (0.0, 0.0, 0.0, 0.0);
        while t < 3.0 * 3_600.0 {
            let st = g
                .step(1.0, setpoint, room_k, &none, &none, false)
                .expect("step");
            assert!(st.defect_rel < 1.0e-9, "{}", st.defect_rel);
            t += 1.0;
            if t > 2.0 * 3_600.0 {
                on_j += st.element_j;
                window_s += 1.0;
                let n = g.nx * g.ny;
                plate_k_s += g.t.iter().sum::<f64>() / (2 * n) as f64;
            }
        }
        let mean_w = on_j / window_s;
        let mean_k = plate_k_s / window_s;
        let (surface, chassis) = g.steady_loss_w(mean_k, room_k).expect("steady loss");
        println!(
            "case=griddle-idle mean_w={mean_w:.1} steady_w={:.1} (surface {surface:.1}, chassis \
             {chassis:.1}) plate_f={:.1}",
            surface + chassis,
            k_to_f(mean_k)
        );
        assert!(((surface + chassis) - mean_w).abs() < 0.03 * mean_w);

        let ready = f_to_k(350.0);
        let (light, light_res) =
            griddle_preheat_s(&spec, room_k, p, ready, 3_600.0, 1.0).expect("preheat");
        let mut heavy = spec.clone();
        heavy.attached_j_k_m2 *= 2.0;
        let (slow, _) = griddle_preheat_s(&heavy, room_k, p, ready, 3_600.0, 1.0).expect("preheat");
        let (light, slow) = (light.expect("preheats"), slow.expect("preheats"));
        println!(
            "case=griddle-preheat ready_s={light:.1} heavier_s={slow:.1} residual={light_res:.2e}"
        );
        assert!(slow > light && light_res < 1.0e-9);
    }

    /// A 12-pan electric combination oven: 21.6 kW convection, an 18 kW steam generator.
    fn combi() -> OvenSpec {
        OvenSpec {
            cavity_m: [26.5 * INCH_M, 33.5 * INCH_M, 22.0 * INCH_M],
            element_w: 21_600.0,
            differential_k: 2.0,
            cavity_j_k: 30_000.0,
            ua_w_k: 7.0,
            heat_up_k_s: None,
            food_h_w_m2_k: 27.5,
            food_face_split: None,
            steam: Some(SteamGenerator {
                element_w: 18_000.0,
                water_in_k: f_to_k(60.0),
                leak_kg_s: 1.0e-4,
                losses: None,
            }),
        }
    }

    /// `pieces` 217 g whole russet potatoes as spheres, room-temperature, on 4 kg of pans.
    fn potato_test(mode: OvenMode, pieces: usize) -> OvenCookTest {
        let card = crate::kitchen_food::FoodCard::parse(
            "potato-russet-whole",
            include_str!(
                "../../../data/matdb/kitchen-v1/foods/potato-russet-whole/constitutive.tsv"
            ),
        )
        .expect("card");
        let piece_kg = 0.217;
        let radius_m = (3.0 * piece_kg / (4.0 * PI * 1_047.15)).cbrt();
        OvenCookTest {
            mode,
            room_k: f_to_k(75.0),
            room_rh: 0.5,
            p_pa: 101_325.0,
            setpoint_k: f_to_k(350.0),
            settle_s: 300.0,
            food: FoodSpec {
                card,
                family: crate::kitchen_food::ClosureFamily::PlantTissue,
                geometry: FoodGeometry::Sphere { radius_m },
                n_cells: 8,
            },
            piece_kg,
            pieces,
            food_t0_k: f_to_k(75.0),
            done_k: f_to_k(if mode == OvenMode::Steam {
                195.0
            } else {
                205.0
            }),
            pans_kg: 4.0,
            pans_cp_j_kg_k: 500.0,
            pans_m2: 1.0,
            step_s: 1.0,
            max_cook_s: 3.0 * 3_600.0,
        }
    }

    /// The combination oven as a kitchen-run convection oven at 350 F in a 75 F, 50 % kitchen.
    fn oven_day_appliance() -> DayAppliance {
        DayAppliance::Oven {
            spec: combi(),
            setpoint_k: f_to_k(350.0),
            pan_capacity: 12.0,
            room_rh: 0.5,
        }
    }

    /// An oven day switched on from 06:00 to 22:00 with `loads`, in 5 s steps.
    fn oven_day(loads: Vec<FoodLoad>) -> OperatingDay {
        OperatingDay {
            horizon_s: 86_400.0,
            step_s: 5.0,
            room_k: f_to_k(75.0),
            p_pa: 101_325.0,
            on: vec![(6.0 * 3_600.0, 22.0 * 3_600.0)],
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads,
            door_openings: Vec::new(),
            steam: Vec::new(),
            water: Vec::new(),
        }
    }

    /// `mass_kg` of whole russets (217 g spheres, room temperature) in at 08:00 for an hour.
    fn potato_load(mass_kg: f64) -> FoodLoad {
        FoodLoad {
            at_s: 8.0 * 3_600.0,
            duration_s: 3_600.0,
            basket: 0,
            food: potato_test(OvenMode::Convection, 1).food,
            mass_kg,
            t0_k: f_to_k(75.0),
        }
    }

    #[test]
    fn oven_day_idles_at_the_models_steady_rate_and_books_close() {
        let day = oven_day(Vec::new());
        let trace = with_cx(31, |cx| run_day(&oven_day_appliance(), &day, cx)).expect("oven day");
        let preheat_s: Vec<f64> = trace.preheats().collect();
        assert_eq!(preheat_s.len(), 1, "one switch-on, one ready");
        assert!(
            preheat_s[0] > 60.0 && preheat_s[0] < 3_600.0,
            "{preheat_s:?}"
        );
        // Off before 06:00 and after 22:00: no electricity, and the cavity cools.
        let at = |s: f64| trace.t_s.iter().position(|&t| t >= s).expect("in the day");
        assert!(
            trace.electric_w[..at(6.0 * 3_600.0)]
                .iter()
                .all(|&w| w == 0.0)
        );
        assert!(
            trace.electric_w[at(22.0 * 3_600.0) + 1..]
                .iter()
                .all(|&w| w == 0.0)
        );
        let (off_k, end_k) = (
            trace.medium_k[at(22.0 * 3_600.0)],
            trace.medium_k[trace.t_s.len() - 1],
        );
        assert!(
            end_k < off_k - 50.0,
            "cools after switch-off: {off_k} -> {end_k}"
        );
        // The idle over whole thermostat cycles draws the model's steady idle rate.
        let (a, b, cycles) = trace
            .whole_cycles(&trace.electric_w, 10.0 * 3_600.0, 20.0 * 3_600.0)
            .expect("cycles");
        let idle_w = trace.mean_over(&trace.electric_w, a, b);
        let oven = Oven::new(&combi(), day.room_k, day.p_pa).expect("oven");
        let steady_w = oven
            .steady_idle_w(OvenMode::Convection, f_to_k(350.0), day.room_k)
            .expect("steady idle");
        let rel = (idle_w - steady_w).abs() / steady_w;
        println!(
            "case=oven-day-idle preheat_s={:.0} idle_w={idle_w:.1} steady_w={steady_w:.1} \
             cycles={cycles} rel={rel:.2e} residual={:.2e} kwh={:.3}",
            preheat_s[0], trace.totals.energy_residual_rel, trace.totals.electric_kwh
        );
        assert!(
            cycles > 10 && rel < 0.01,
            "idle {idle_w} W against {steady_w} W"
        );
        assert!(trace.totals.energy_residual_rel < 1.0e-9);
        assert!(trace.totals.cooking_kwh.abs() <= 0.0);
        assert!(trace.totals.preheat_kwh > 0.0 && trace.totals.idle_kwh > 0.0);
        // The measured space share of the loss is radiant; nothing is vapour with no food in.
        for k in 0..trace.t_s.len() {
            let loss = trace.plume_w[k] + trace.radiant_w[k];
            assert!(trace.vapour_kg_s[k].abs() <= 0.0);
            assert!((trace.room_heat_w[k] - loss).abs() <= 1.0e-9 * loss.abs().max(1.0));
            assert!(
                (trace.radiant_w[k] - OVEN_SPACE_HEAT_SHARE * loss).abs()
                    <= 1.0e-12 * loss.abs().max(1.0)
            );
        }
    }

    #[test]
    fn an_oven_load_takes_heat_pulls_the_cavity_down_and_comes_out_cooked() {
        // An 8 kW oven: 10 kg of potatoes draw less than its elements give (the cavity holds its
        // band), 40 kg more (it falls out of the band and recovers).
        let mut spec = combi();
        spec.element_w = 8_000.0;
        let oven = DayAppliance::Oven {
            spec,
            setpoint_k: f_to_k(350.0),
            pan_capacity: 12.0,
            room_rh: 0.5,
        };
        let empty = with_cx(32, |cx| run_day(&oven, &oven_day(Vec::new()), cx)).expect("empty day");
        let run = |kg: f64| {
            with_cx(32, |cx| {
                run_day(&oven, &oven_day(vec![potato_load(kg)]), cx)
            })
            .expect("loaded day")
        };
        let (light, heavy) = (run(10.0), run(40.0));
        assert_eq!(
            light.recoveries().count(),
            0,
            "10 kg keeps the cavity in its band"
        );
        assert!(
            light
                .phase
                .iter()
                .zip(&light.t_s)
                .all(|(p, &t)| *p != DayPhase::Cooking
                    || (8.0 * 3_600.0..=9.0 * 3_600.0).contains(&t)),
            "cooking only while the load is in"
        );
        for (kg, d) in [(10.0, &light), (40.0, &heavy)] {
            let out = d
                .events
                .iter()
                .find_map(|e| match *e {
                    DayEvent::LoadOut {
                        at_s,
                        core_k,
                        water_loss_fraction,
                        ..
                    } => Some((at_s, core_k, water_loss_fraction)),
                    _ => None,
                })
                .expect("the load came out");
            let recovered = d.recoveries().next().unwrap_or((0, 0.0, f64::NAN));
            println!(
                "case=oven-day-load kg={kg} out_s={:.0} core_c={:.1} water_loss={:.4} \
                 recovery_s={:.0} low_c={:.1} extra_kwh={:.3} food_kwh={:.3} residual={:.2e}",
                out.0,
                out.1 - 273.15,
                out.2,
                recovered.1,
                recovered.2 - 273.15,
                d.totals.electric_kwh - empty.totals.electric_kwh,
                d.totals.food_kwh,
                d.totals.energy_residual_rel
            );
            assert!(
                d.events
                    .iter()
                    .any(|e| matches!(e, DayEvent::LoadIn { load: 0, .. }))
            );
            assert!((out.0 - 9.0 * 3_600.0).abs() < 1.0e-6, "out at 09:00");
            assert!(
                out.1 > f_to_k(150.0) && out.2 > 0.0,
                "an hour at 350 F cooks it"
            );
            assert!(d.totals.energy_residual_rel < 1.0e-9);
            assert!(d.totals.cooking_kwh > 0.0 && d.totals.food_water_out_kg > 0.0);
            // The extra electricity over the empty day is the food's heat, give or take the
            // walls' smaller loss from a cooler cavity while it recovers.
            let extra = d.totals.electric_kwh - empty.totals.electric_kwh;
            assert!(
                extra > 0.9 * d.totals.food_kwh && extra < 1.05 * d.totals.food_kwh,
                "extra {extra} kWh for {} kWh into the food",
                d.totals.food_kwh
            );
        }
        assert!(
            heavy.totals.food_kwh > 3.0 * light.totals.food_kwh,
            "four times the load"
        );
        let (_, recovery_s, low_k) = heavy.recoveries().next().expect("40 kg: recovered");
        assert!(
            recovery_s > 60.0 && low_k < f_to_k(350.0) - 2.0,
            "40 kg pulls the cavity out of its band: {recovery_s} s, low {low_k} K"
        );
    }

    #[test]
    fn an_oven_refuses_burner_settings_a_cold_set_point_and_a_bad_humidity() {
        let mut day = oven_day(Vec::new());
        day.settings = vec![(0.0, 0.5)];
        let e = with_cx(33, |cx| run_day(&oven_day_appliance(), &day, cx)).expect_err("settings");
        assert!(e.contains("thermostat decides"), "{e}");
        let mut day = oven_day(Vec::new());
        day.setpoints = vec![(0.0, f_to_k(76.0))];
        let e = with_cx(33, |cx| run_day(&oven_day_appliance(), &day, cx)).expect_err("cold");
        assert!(e.contains("set point"), "{e}");
        let wet = DayAppliance::Oven {
            spec: combi(),
            setpoint_k: f_to_k(350.0),
            pan_capacity: 12.0,
            room_rh: 1.5,
        };
        let e = with_cx(33, |cx| run_day(&wet, &oven_day(Vec::new()), cx)).expect_err("rh");
        assert!(e.contains("humidity"), "{e}");
    }

    #[test]
    fn the_shared_oven_calibration_inverts_its_own_preheat_and_idle() {
        let (ua, c) = calibrate_convection_oven(
            1_500.0,
            f_to_k(350.0),
            f_to_k(75.0),
            2.0 * 3.6e6,
            15.0 * 60.0,
            f_to_k(340.0),
            f_to_k(75.0),
        )
        .expect("calibrates");
        // The idle: ua times the rise is the idle rate.
        assert!((ua * (f_to_k(350.0) - f_to_k(75.0)) - 1_500.0).abs() < 1.0e-9);
        // The preheat: a node of capacity c at the mean power reaches 340 F in 15 minutes.
        let p = 2.0 * 3.6e6 / (15.0 * 60.0);
        let rise = p / ua * (1.0 - (-ua * 15.0 * 60.0 / c).exp());
        assert!(
            (rise - (f_to_k(340.0) - f_to_k(75.0))).abs() < 1.0e-9,
            "{rise}"
        );
        // A preheat too weak to hold its final temperature is refused.
        assert!(
            calibrate_convection_oven(
                1_500.0,
                f_to_k(350.0),
                f_to_k(75.0),
                0.3 * 3.6e6,
                15.0 * 60.0,
                f_to_k(340.0),
                f_to_k(75.0),
            )
            .is_err()
        );
    }

    /// The combi fit inverts its own preheat and idle, and refuses elements that could not have
    /// driven the preheat.
    #[test]
    fn the_combi_calibration_inverts_its_own_preheat_time_energy_and_idle() {
        let (room_k, ready_k) = (f_to_k(75.0), f_to_k(350.0));
        let fit = |element_w: f64| {
            calibrate_combi_oven(
                1_100.0,
                ready_k,
                room_k,
                0.9 * 3.6e6,
                300.0,
                ready_k,
                room_k,
                element_w,
            )
        };
        let (ua_w_k, cavity_j_k, rate) = fit(21_600.0).expect("calibrates");
        let spec = OvenSpec {
            cavity_j_k,
            ua_w_k,
            heat_up_k_s: Some(rate),
            ..combi()
        };
        let mut oven = Oven::new(&spec, room_k, 101_325.0).expect("oven");
        let (mut t, mut input_j) = (0.0, 0.0);
        let dt = 0.1;
        while oven.cavity_k() < ready_k && t < 3_600.0 {
            let st = oven
                .step(
                    OvenMode::Convection,
                    dt,
                    ready_k,
                    room_k,
                    0.0,
                    0.0,
                    0.0,
                    false,
                )
                .expect("step");
            assert!(st.defect_rel < 1.0e-12, "{}", st.defect_rel);
            input_j += st.electric_j;
            t += dt;
        }
        let (forced_s, residual) =
            oven_preheat_s(&spec, room_k, 101_325.0, ready_k, 3_600.0, dt).expect("preheat");
        let forced_s = forced_s.expect("preheats");
        println!(
            "case=combi-calibration ua_w_k={ua_w_k:.4} cavity_j_k={cavity_j_k:.1} \
             heat_up_k_s={rate:.5} preheat_s={t:.1} forced_s={forced_s:.2} kwh={:.4}",
            input_j / 3.6e6
        );
        assert!((t - 300.0).abs() < 0.2 && (forced_s - 300.0).abs() < 0.2);
        assert!((input_j / (0.9 * 3.6e6) - 1.0).abs() < 1.0e-3);
        assert!(residual < 1.0e-12);
        assert!((ua_w_k * (ready_k - room_k) - 1_100.0).abs() < 1.0e-9);
        let e = fit(11_000.0).expect_err("the preheat ends above 11 kW");
        assert!(e.contains("full input"), "{e}");
    }

    /// The heat-up limit holds the empty cavity's rise, never the heat a load takes: a load that
    /// outdraws the ramp gets the elements' full input, one that does not gets its heat besides
    /// the rise, and a limit the elements cannot reach changes nothing.
    #[test]
    fn a_heat_up_limit_holds_the_rise_and_leaves_a_load_the_full_input() {
        let (room_k, setpoint, rate) = (f_to_k(75.0), f_to_k(350.0), 0.2);
        let limited = |limit: Option<f64>| {
            let spec = OvenSpec {
                heat_up_k_s: limit,
                ..combi()
            };
            Oven::new(&spec, room_k, 101_325.0).expect("oven")
        };
        let heat = |oven: &mut Oven, food_j: f64| {
            let before = oven.cavity_k();
            let st = oven
                .step(
                    OvenMode::Convection,
                    1.0,
                    setpoint,
                    room_k,
                    food_j,
                    0.0,
                    0.0,
                    false,
                )
                .expect("step");
            assert!(st.defect_rel < 1.0e-12, "{}", st.defect_rel);
            (oven.cavity_k() - before, st)
        };
        let mut oven = limited(Some(rate));
        for _ in 0..60 {
            let (rise, st) = heat(&mut oven, 0.0);
            assert!((rise - rate).abs() < 1.0e-9, "{rise}");
            assert!((st.electric_j - 30_000.0 * rate - st.wall_j).abs() < 1.0e-6);
        }
        let (rise, st) = heat(&mut oven, 5_000.0);
        assert!((rise - rate).abs() < 1.0e-9, "a light load: {rise}");
        assert!((st.electric_j - 30_000.0 * rate - st.wall_j - 5_000.0).abs() < 1.0e-6);
        let (rise, st) = heat(&mut oven, 40_000.0);
        assert_eq!(st.electric_j, 21_600.0);
        assert!(rise < 0.0, "a load past the elements: {rise}");
        // A load that gives the cavity more heat than the rise allows needs none from the
        // elements.
        let (rise, st) = heat(&mut oven, -10_000.0);
        assert_eq!(st.electric_j, 0.0);
        assert!(rise > rate);
        // 21.6 kW cannot warm 30 kJ/K at 1 K/s: that limit never binds.
        let (mut free, mut loose) = (limited(None), limited(Some(1.0)));
        for _ in 0..400 {
            let (a, b) = (heat(&mut free, 0.0), heat(&mut loose, 0.0));
            assert_eq!(a, b);
        }
        assert!(
            Oven::new(
                &OvenSpec {
                    heat_up_k_s: Some(0.0),
                    ..combi()
                },
                room_k,
                101_325.0
            )
            .expect_err("no rise")
            .contains("heat_up_k_s")
        );
    }

    fn griddle_day_appliance() -> DayAppliance {
        DayAppliance::Griddle {
            spec: griddle(),
            setpoint_k: f_to_k(375.0),
            contact_w_m2_k: 300.0,
            room_rh: 0.5,
        }
    }

    /// A griddle day switched on from 06:00 to 14:00 with `loads`, in 2 s steps; the plate cools
    /// to the room by the day's end.
    fn griddle_day(loads: Vec<FoodLoad>) -> OperatingDay {
        OperatingDay {
            horizon_s: 86_400.0,
            step_s: 2.0,
            room_k: f_to_k(77.0),
            p_pa: 101_325.0,
            on: vec![(6.0 * 3_600.0, 14.0 * 3_600.0)],
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads,
            door_openings: Vec::new(),
            steam: Vec::new(),
            water: Vec::new(),
        }
    }

    /// `pieces` frozen quarter-pound patties on at 09:00 for `duration_s`.
    fn patty_load(pieces: usize, duration_s: f64) -> FoodLoad {
        FoodLoad {
            at_s: 9.0 * 3_600.0,
            duration_s,
            basket: 0,
            food: patty_test(0, 1).food,
            mass_kg: pieces as f64 * 0.1134,
            t0_k: f_to_k(0.0),
        }
    }

    #[test]
    fn griddle_day_idles_near_its_steady_loss_and_books_close() {
        let day = griddle_day(Vec::new());
        let trace =
            with_cx(41, |cx| run_day(&griddle_day_appliance(), &day, cx)).expect("griddle day");
        let preheat_s: Vec<f64> = trace.preheats().collect();
        assert_eq!(preheat_s.len(), 1, "one switch-on, one ready");
        assert!(
            preheat_s[0] > 60.0 && preheat_s[0] < 3_600.0,
            "{preheat_s:?}"
        );
        // Off before 06:00 and after 14:00: no electricity, and the plate cools.
        let at = |s: f64| trace.t_s.iter().position(|&t| t >= s).expect("in the day");
        assert!(
            trace.electric_w[..at(6.0 * 3_600.0)]
                .iter()
                .all(|&w| w == 0.0)
        );
        assert!(
            trace.electric_w[at(14.0 * 3_600.0) + 1..]
                .iter()
                .all(|&w| w == 0.0)
        );
        let (off_k, later_k) = (
            trace.medium_k[at(14.0 * 3_600.0)],
            trace.medium_k[at(16.0 * 3_600.0)],
        );
        assert!(
            later_k < off_k - 30.0,
            "cools after switch-off: {off_k} -> {later_k}"
        );
        // Over whole thermostat cycles the electricity is the plate's loss to the room, and the
        // loss sits just under the steady loss of a plate at the set point: the bulbs cycle in
        // the band below it and the surface runs a little under the bulbs.
        let (a, b, cycles) = trace
            .whole_cycles(&trace.electric_w, 8.0 * 3_600.0, 13.0 * 3_600.0)
            .expect("cycles");
        let idle_w = trace.mean_over(&trace.electric_w, a, b);
        let loss_w = trace.mean_over(&trace.room_heat_w, a, b);
        let g = Griddle::new(&griddle(), day.room_k, day.p_pa).expect("griddle");
        let (surface_w, chassis_w) = g
            .steady_loss_w(f_to_k(375.0), day.room_k)
            .expect("steady loss");
        let ratio = idle_w / (surface_w + chassis_w);
        println!(
            "case=griddle-day-idle preheat_s={:.0} idle_w={idle_w:.1} loss_w={loss_w:.1} \
             steady_at_setpoint_w={:.1} ratio={ratio:.4} cycles={cycles} residual={:.2e} \
             kwh={:.3}",
            preheat_s[0],
            surface_w + chassis_w,
            trace.totals.energy_residual_rel,
            trace.totals.electric_kwh
        );
        assert!(cycles > 10, "{cycles} cycles");
        assert!(
            (idle_w - loss_w).abs() < 0.01 * loss_w,
            "{idle_w} W in, {loss_w} W out"
        );
        assert!(ratio > 0.95 && ratio < 1.01, "{ratio}");
        assert!(trace.totals.energy_residual_rel < 1.0e-9);
        assert!(trace.totals.cooking_kwh.abs() <= 0.0);
        assert!(trace.totals.preheat_kwh > 0.0 && trace.totals.idle_kwh > 0.0);
        // With no food, the room heat is the plate's convection and radiation and its chassis
        // loss; the radiation is the plate's own grey radiation, a part of it.
        for k in 0..trace.t_s.len() {
            let loss = trace.plume_w[k] + trace.radiant_w[k];
            assert!(trace.vapour_kg_s[k].abs() <= 0.0);
            assert!((trace.room_heat_w[k] - loss).abs() <= 1.0e-9 * loss.abs().max(1.0));
            assert!(trace.radiant_w[k] >= 0.0 && trace.radiant_w[k] <= loss.max(0.0) + 1.0e-9);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_griddle_load_is_turned_takes_heat_and_one_that_outdraws_the_elements_recovers() {
        // On three 3.6 kW zones neither one frozen patty a zone nor eight outdraws an element (as
        // in the F1275 run, whose loads go on with the plate ready); eight pull the plate further
        // down. On three 1 kW zones eight do outdraw them, and the plate recovers.
        let empty = with_cx(42, |cx| {
            run_day(&griddle_day_appliance(), &griddle_day(Vec::new()), cx)
        })
        .expect("empty day");
        let run = |pieces: usize| {
            with_cx(42, |cx| {
                run_day(
                    &griddle_day_appliance(),
                    &griddle_day(vec![patty_load(pieces, 360.0)]),
                    cx,
                )
            })
            .expect("loaded day")
        };
        let (light, heavy) = (run(3), run(24));
        for d in [&light, &heavy] {
            assert_eq!(d.recoveries().count(), 0, "no load outdraws a 3.6 kW zone");
        }
        let low = |d: &DayTrace| {
            d.t_s
                .iter()
                .zip(&d.medium_k)
                .filter(|&(&t, _)| t > 9.0 * 3_600.0 && t <= 9.0 * 3_600.0 + 360.0)
                .map(|(_, &k)| k)
                .fold(f64::INFINITY, f64::min)
        };
        println!(
            "case=griddle-day-dip light_low_c={:.2} heavy_low_c={:.2}",
            low(&light) - 273.15,
            low(&heavy) - 273.15
        );
        assert!(
            low(&heavy) < low(&light) - 1.0,
            "eight a zone pull it further"
        );
        for (pieces, d) in [(3, &light), (24, &heavy)] {
            let out = d
                .events
                .iter()
                .find_map(|e| match *e {
                    DayEvent::LoadOut {
                        at_s,
                        core_k,
                        water_loss_fraction,
                        crust_mm,
                        ..
                    } => Some((at_s, core_k, water_loss_fraction, crust_mm)),
                    _ => None,
                })
                .expect("the load came off");
            let recovered = d.recoveries().next().unwrap_or((0, 0.0, f64::NAN));
            println!(
                "case=griddle-day-load pieces={pieces} out_s={:.0} mid_c={:.1} water_loss={:.4} \
                 crust_mm={:.3} recovery_s={:.0} low_c={:.1} extra_kwh={:.4} food_kwh={:.4} \
                 vapour_kg={:.4} residual={:.2e}",
                out.0,
                out.1 - 273.15,
                out.2,
                out.3,
                recovered.1,
                recovered.2 - 273.15,
                d.totals.electric_kwh - empty.totals.electric_kwh,
                d.totals.food_kwh,
                d.totals.food_water_out_kg,
                d.totals.energy_residual_rel
            );
            assert!(
                d.events
                    .iter()
                    .any(|e| matches!(e, DayEvent::LoadIn { load: 0, .. }))
            );
            assert!(
                (out.0 - (9.0 * 3_600.0 + 360.0)).abs() < 1.0e-6,
                "off at 09:06"
            );
            assert!(
                out.1 > f_to_k(0.0) + 40.0 && out.2 > 0.0,
                "six minutes on the plate thaw and heat it"
            );
            assert!(d.totals.energy_residual_rel < 1.0e-9);
            assert!(d.totals.cooking_kwh > 0.0 && d.totals.food_water_out_kg > 0.0);
            // While the food is on, room heat = plume + radiant + the vapour's latent heat.
            assert!(d.vapour_kg_s.iter().any(|&v| v > 0.0));
            assert!(
                d.t_s
                    .iter()
                    .zip(&d.phase)
                    .all(|(&t, p)| *p != DayPhase::Cooking || t > 9.0 * 3_600.0),
                "cooking only once the load is on"
            );
        }
        assert!(
            heavy.totals.food_kwh > 5.0 * light.totals.food_kwh,
            "eight times the patties"
        );
        // The heavy load's extra electricity is its food's heat, give or take the plate's
        // smaller loss while it recovers and where its thermostats stood at switch-off.
        let extra = heavy.totals.electric_kwh - empty.totals.electric_kwh;
        assert!(
            extra > 0.8 * heavy.totals.food_kwh && extra < 1.15 * heavy.totals.food_kwh,
            "extra {extra} kWh for {} kWh into the food",
            heavy.totals.food_kwh
        );
        let weak = DayAppliance::Griddle {
            spec: GriddleSpec {
                zone_w: 1_000.0,
                ..griddle()
            },
            setpoint_k: f_to_k(375.0),
            contact_w_m2_k: 300.0,
            room_rh: 0.5,
        };
        let outdrawn = with_cx(42, |cx| {
            run_day(&weak, &griddle_day(vec![patty_load(24, 360.0)]), cx)
        })
        .expect("weak griddle day");
        let (_, recovery_s, low_k) = outdrawn
            .recoveries()
            .next()
            .expect("24 patties on 3 kW: recovered");
        println!(
            "case=griddle-day-recovery zone_w=1000 recovery_s={recovery_s:.0} low_c={:.2} \
             residual={:.2e}",
            low_k - 273.15,
            outdrawn.totals.energy_residual_rel
        );
        assert!(
            recovery_s > 360.0 && low_k < f_to_k(375.0) - 10.0,
            "24 patties pull a 3 kW plate out of its band: {recovery_s} s, low {low_k} K"
        );
        assert!(outdrawn.totals.energy_residual_rel < 1.0e-9);
    }

    #[test]
    fn a_griddle_refuses_settings_a_cold_set_point_a_two_sided_slab_and_a_covered_plate() {
        let refused = |appliance: &DayAppliance, day: &OperatingDay| {
            with_cx(43, |cx| run_day(appliance, day, cx)).expect_err("refused")
        };
        let mut day = griddle_day(Vec::new());
        day.settings = vec![(0.0, 0.5)];
        let e = refused(&griddle_day_appliance(), &day);
        assert!(e.contains("thermostats decide"), "{e}");
        let mut day = griddle_day(Vec::new());
        day.setpoints = vec![(0.0, f_to_k(78.0))];
        let e = refused(&griddle_day_appliance(), &day);
        assert!(e.contains("set point"), "{e}");
        let wet = DayAppliance::Griddle {
            spec: griddle(),
            setpoint_k: f_to_k(375.0),
            contact_w_m2_k: 300.0,
            room_rh: 1.5,
        };
        let e = refused(&wet, &griddle_day(Vec::new()));
        assert!(e.contains("humidity"), "{e}");
        let slippery = DayAppliance::Griddle {
            spec: griddle(),
            setpoint_k: f_to_k(375.0),
            contact_w_m2_k: 0.0,
            room_rh: 0.5,
        };
        let e = refused(&slippery, &griddle_day(Vec::new()));
        assert!(e.contains("contact conductance"), "{e}");
        let mut two_sided = patty_load(3, 360.0);
        if let FoodGeometry::Slab { both_faces, .. } = &mut two_sided.food.geometry {
            *both_faces = true;
        }
        let e = refused(&griddle_day_appliance(), &griddle_day(vec![two_sided]));
        assert!(e.contains("one-sided slab"), "{e}");
        // 48 patties: 16 a zone cover 283 of a zone's 288 in^2 with 4.75 in discs; 51 cover it.
        let e = refused(
            &griddle_day_appliance(),
            &griddle_day(vec![patty_load(51, 360.0)]),
        );
        assert!(e.contains("cover"), "{e}");
    }

    #[test]
    fn the_griddle_calibration_inverts_its_own_preheat_and_idle() {
        let truth = griddle();
        let (room_k, p) = (f_to_k(77.0), 101_325.0);
        let g = Griddle::new(&truth, room_k, p).expect("griddle");
        let idle_k = f_to_k(373.0);
        let (surface_w, chassis_w) = g.steady_loss_w(idle_k, room_k).expect("steady loss");
        let power = 10_600.0;
        let heated = GriddleSpec {
            zone_w: power / truth.zones as f64,
            ..truth.clone()
        };
        let ready_k = f_to_k(350.0);
        let (time, _) =
            griddle_preheat_s(&heated, room_k, p, ready_k, 7_200.0, 1.0).expect("preheat");
        let preheat_s = time.expect("the plate preheats");
        let c = GriddleCalibration {
            idle_room_k: room_k,
            idle_surface_k: idle_k,
            idle_w: surface_w + chassis_w,
            preheat_room_k: room_k,
            ready_k,
            preheat_s,
            preheat_j: power * preheat_s,
        };
        let (chassis, attached) = calibrate_griddle(&truth, p, &c, 1.0).expect("calibrates");
        println!(
            "case=griddle-calibration preheat_s={preheat_s:.1} chassis={chassis:.9} \
             attached={attached:.6}"
        );
        assert!((chassis - truth.chassis_w_m2_k).abs() < 1.0e-9 * truth.chassis_w_m2_k);
        assert!((attached - truth.attached_j_k_m2).abs() < 1.0e-6 * truth.attached_j_k_m2);
        let low = GriddleCalibration {
            idle_w: 0.5 * surface_w,
            ..c
        };
        let e = calibrate_griddle(&truth, p, &low, 1.0).expect_err("idle below the surface loss");
        assert!(e.contains("cooking surface alone"), "{e}");
        let fast = GriddleCalibration {
            preheat_s: 10.0,
            preheat_j: power * 10.0,
            ..c
        };
        let e = calibrate_griddle(&truth, p, &fast, 1.0).expect_err("faster than the bare plate");
        assert!(e.contains("bare plate"), "{e}");
    }

    /// The F1275 griddle's size, input and set point carry its grade on a day of quarter-pound
    /// patties, the food the grade measured; a day of no food or of other food does not, nor does
    /// a 72 in, 24 kW griddle, and each label says what missed.
    #[test]
    fn a_griddle_inside_the_f1275_envelope_carries_its_grade_on_patties() {
        let family = "griddles-charbroilers-and-salamanders";
        let f1275 = DayAppliance::Griddle {
            spec: GriddleSpec {
                zone_w: 11_000.0 / 3.0,
                ..griddle()
            },
            setpoint_k: f_to_k(375.0),
            contact_w_m2_k: 300.0,
            room_rh: 0.5,
        };
        let label_on = |appliance: &DayAppliance, loads: Vec<FoodLoad>| {
            basis_at(
                "appliance-day",
                family,
                &appliance.day_envelope_point(&griddle_day(loads), None),
            )
        };
        let label = label_on(&f1275, vec![patty_load(24, 360.0), patty_load(12, 300.0)]);
        println!("case=grade-envelope griddle=11kW food=patties basis={label}");
        assert_eq!(label, basis(family));
        let label = label_on(&f1275, Vec::new());
        println!("case=grade-envelope griddle=11kW food=none basis={label}");
        assert!(label.contains("food not given"), "{label}");
        // A half-pound patty is not the food F1275 cooked.
        let mut half = patty_load(12, 480.0);
        if let FoodGeometry::Slab { thickness_m, .. } = &mut half.food.geometry {
            *thickness_m *= 2.0;
        }
        let food = griddle_food(std::slice::from_ref(&half)).expect("a load");
        assert_eq!(food, "beef-ground-80-20-patty in 227 g pieces");
        let label = label_on(&f1275, vec![patty_load(24, 360.0), half]);
        println!("case=grade-envelope griddle=11kW food=mixed basis={label}");
        assert!(
            label.contains("is not 1/4 lb 80/20 beef patties"),
            "{label}"
        );
        let big = DayAppliance::Griddle {
            spec: GriddleSpec {
                plate_m: [72.0 * INCH_M, 30.0 * INCH_M],
                zones: 6,
                zone_w: 4_000.0,
                ..griddle()
            },
            setpoint_k: f_to_k(375.0),
            contact_w_m2_k: 300.0,
            room_rh: 0.5,
        };
        let label = label_on(&big, vec![patty_load(24, 360.0)]);
        println!("case=grade-envelope griddle=24kW basis={label}");
        assert!(
            label.starts_with("ungraded (outside every graded envelope"),
            "{label}"
        );
        assert!(label.contains("input_w"), "{label}");
    }

    fn cabinet_day_appliance(rh_set: Option<f64>) -> DayAppliance {
        DayAppliance::Cabinet {
            spec: cabinet(),
            setpoint_k: f_to_k(150.0),
            rh_set,
            room_rh: 0.4,
        }
    }

    /// A holding day switched on from 06:00 to 20:00 with `door_openings`, in 10 s steps.
    fn holding_day(door_openings: Vec<(f64, f64)>) -> OperatingDay {
        OperatingDay {
            horizon_s: 86_400.0,
            step_s: 10.0,
            room_k: f_to_k(75.0),
            p_pa: 101_325.0,
            on: vec![(6.0 * 3_600.0, 20.0 * 3_600.0)],
            setpoints: Vec::new(),
            settings: Vec::new(),
            loads: Vec::new(),
            door_openings,
            steam: Vec::new(),
            water: Vec::new(),
        }
    }

    /// Eight 20 s openings, one every quarter hour from 11:00.
    fn lunch_openings() -> Vec<(f64, f64)> {
        (0..8)
            .map(|k| (11.0 * 3_600.0 + 900.0 * f64::from(k), 20.0))
            .collect()
    }

    #[test]
    fn cabinet_day_holds_at_its_steady_loss_and_books_close() {
        let day = holding_day(Vec::new());
        let trace =
            with_cx(51, |cx| run_day(&cabinet_day_appliance(None), &day, cx)).expect("cabinet day");
        let preheat_s: Vec<f64> = trace.preheats().collect();
        assert_eq!(preheat_s.len(), 1, "one switch-on, one ready");
        assert!(
            preheat_s[0] > 60.0 && preheat_s[0] < 3.0 * 3_600.0,
            "{preheat_s:?}"
        );
        // Off before 06:00 and after 20:00: no electricity, and the cabinet cools.
        let at = |s: f64| trace.t_s.iter().position(|&t| t >= s).expect("in the day");
        assert!(
            trace.electric_w[..at(6.0 * 3_600.0)]
                .iter()
                .all(|&w| w <= 0.0)
        );
        assert!(
            trace.electric_w[at(20.0 * 3_600.0) + 1..]
                .iter()
                .all(|&w| w <= 0.0)
        );
        let (off_k, later_k) = (
            trace.medium_k[at(20.0 * 3_600.0)],
            trace.medium_k[at(22.0 * 3_600.0)],
        );
        assert!(
            later_k < off_k - 10.0,
            "cools after switch-off: {off_k} -> {later_k}"
        );
        // Over whole thermostat cycles the electricity is the steady loss of a cabinet held a
        // little under its set point: the inside cycles in the band below it.
        let (a, b, cycles) = trace
            .whole_cycles(&trace.electric_w, 10.0 * 3_600.0, 18.0 * 3_600.0)
            .expect("cycles");
        let held_w = trace.mean_over(&trace.electric_w, a, b);
        let cab = HoldingCabinet::new(&cabinet(), MoistAirState::new(day.room_k, 0.4), day.p_pa)
            .expect("cabinet");
        let (wall_w, edge_w) = cab
            .steady_loss_w(f_to_k(150.0), day.room_k)
            .expect("steady loss");
        let ratio = held_w / (wall_w + edge_w);
        let draw = trace.held_mean_w().expect("held");
        println!(
            "case=cabinet-day-hold preheat_s={:.0} held_w={held_w:.1} steady_at_setpoint_w={:.1} \
             ratio={ratio:.4} cycles={cycles} draw_fraction={:.4} residual={:.2e} kwh={:.3}",
            preheat_s[0],
            wall_w + edge_w,
            draw / cabinet().element_w,
            trace.totals.energy_residual_rel,
            trace.totals.electric_kwh
        );
        assert!(cycles > 10, "{cycles} cycles");
        assert!(ratio > 0.93 && ratio < 1.01, "{ratio}");
        assert!(trace.totals.energy_residual_rel < 1.0e-9);
        assert!(trace.totals.cooking_kwh.abs() <= 0.0);
        assert!(trace.totals.preheat_kwh > 0.0 && trace.totals.idle_kwh > 0.0);
        // A dry cabinet with its doors shut passes no vapour; room heat = plume + radiant, the
        // radiant part the skin's.
        for k in 0..trace.t_s.len() {
            let loss = trace.plume_w[k] + trace.radiant_w[k];
            assert!(trace.vapour_kg_s[k].abs() <= 0.0);
            assert!((trace.room_heat_w[k] - loss).abs() <= 1.0e-9 * loss.abs().max(1.0));
            assert!(trace.radiant_w[k] >= 0.0 && trace.radiant_w[k] <= loss.max(0.0) + 1.0e-9);
        }
    }

    #[test]
    fn cabinet_doors_put_it_in_use_raise_its_energy_and_it_recovers() {
        let cab = cabinet_day_appliance(None);
        let run = |openings: Vec<(f64, f64)>| {
            with_cx(52, |cx| run_day(&cab, &holding_day(openings), cx)).expect("cabinet day")
        };
        let (shut, opened) = (run(Vec::new()), run(lunch_openings()));
        let extra = opened.totals.electric_kwh - shut.totals.electric_kwh;
        let in_use: Vec<f64> = opened
            .t_s
            .iter()
            .zip(&opened.phase)
            .filter(|&(_, p)| *p == DayPhase::Cooking)
            .map(|(&t, _)| t)
            .collect();
        println!(
            "case=cabinet-day-doors openings=8 extra_kwh={extra:.4} in_use_s={} \
             first_in_use={:.0} last_in_use={:.0} held_w_shut={:.1} held_w_opened={:.1} \
             residual={:.2e}",
            in_use.len() as f64 * 10.0,
            in_use.first().copied().unwrap_or(f64::NAN),
            in_use.last().copied().unwrap_or(f64::NAN),
            shut.held_mean_w().unwrap_or(f64::NAN),
            opened.held_mean_w().unwrap_or(f64::NAN),
            opened.totals.energy_residual_rel
        );
        assert!(extra > 0.0, "the openings cost energy: {extra} kWh");
        assert!(opened.totals.cooking_kwh > 0.0);
        assert!(opened.totals.energy_residual_rel < 1.0e-9);
        // In use from the first opening until the cabinet is back in its band after the last,
        // and never outside the lunch hours.
        assert!(
            in_use
                .iter()
                .all(|&t| t > 11.0 * 3_600.0 && t < 14.0 * 3_600.0),
            "in use only around the openings"
        );
        assert!(opened.held_mean_w() > shut.held_mean_w());
        // The planted refusals.
        let refused = |appliance: &DayAppliance, day: &OperatingDay| {
            with_cx(52, |cx| run_day(appliance, day, cx)).expect_err("refused")
        };
        let e = refused(&cab, &holding_day(vec![(40_000.0, 30.0), (40_010.0, 30.0)]));
        assert!(e.contains("door opening"), "{e}");
        let e = refused(&cab, &holding_day(vec![(86_390.0, 30.0)]));
        assert!(e.contains("door opening"), "{e}");
        let mut day = holding_day(Vec::new());
        day.settings = vec![(0.0, 0.5)];
        assert!(refused(&cab, &day).contains("thermostat decides"));
        let mut day = holding_day(Vec::new());
        day.setpoints = vec![(0.0, f_to_k(76.0))];
        assert!(refused(&cab, &day).contains("set point"));
        let mut day = holding_day(Vec::new());
        day.loads = vec![patty_load(3, 360.0)];
        assert!(refused(&cab, &day).contains("no food loads"));
        let e = refused(&oven_day_appliance(), &holding_day(lunch_openings()));
        assert!(e.contains("holding cabinet"), "{e}");
    }

    #[test]
    fn the_cabinet_calibration_inverts_its_own_preheat_and_idle() {
        let truth = cabinet();
        let (room_k, p, rh) = (f_to_k(75.0), 101_325.0, 0.4);
        let idle_k = f_to_k(150.0);
        let probe =
            HoldingCabinet::new(&truth, MoistAirState::new(room_k, rh), p).expect("cabinet");
        let (wall_w, edge_w) = probe.steady_loss_w(idle_k, room_k).expect("steady loss");
        let final_k = f_to_k(150.0);
        let day = CabinetDay {
            room: MoistAirState::new(room_k, rh),
            p_pa: p,
            horizon_s: 4.0 * 3_600.0,
            step_s: 1.0,
            setpoint_k: final_k,
            openings: Vec::new(),
            rh_set: None,
        };
        let preheat_s = run_cabinet(&truth, &day)
            .expect("preheat")
            .ready_s
            .expect("the cabinet preheats");
        let c = CabinetCalibration {
            idle_room_k: room_k,
            idle_k,
            idle_w: wall_w + edge_w,
            preheat_room_k: room_k,
            final_k,
            preheat_s,
            preheat_j: truth.element_w * preheat_s,
        };
        let (edge, fittings) = calibrate_cabinet(&truth, p, rh, &c, 1.0).expect("calibrates");
        println!(
            "case=cabinet-calibration preheat_s={preheat_s:.1} door_edge={edge:.9} \
             fittings={fittings:.6}"
        );
        assert!((edge - truth.door_edge_w_m_k).abs() < 1.0e-9 * truth.door_edge_w_m_k);
        assert!((fittings - truth.fittings_j_k_m3).abs() < 1.0e-6 * truth.fittings_j_k_m3);
        let low = CabinetCalibration {
            idle_w: 0.5 * wall_w,
            ..c
        };
        let e = calibrate_cabinet(&truth, p, rh, &low, 1.0).expect_err("idle below the walls'");
        assert!(e.contains("walls alone"), "{e}");
        let fast = CabinetCalibration {
            preheat_s: 10.0,
            preheat_j: truth.element_w * 10.0,
            ..c
        };
        let e = calibrate_cabinet(&truth, p, rh, &fast, 1.0).expect_err("faster than bare");
        assert!(e.contains("no fittings"), "{e}");
    }

    /// A dry 1.2 kW, 0.56 m^3 cabinet held through a day sits inside the 1650 W F2140 unit's
    /// envelopes and carries their grades; humidified, never run, or at 4 kW it does not, and
    /// each label says what missed.
    #[test]
    fn a_dry_cabinet_inside_an_f2140_envelope_carries_its_grades() {
        let family = "hot-holding-cabinets-and-cambros";
        let day = holding_day(Vec::new());
        let label = |appliance: &DayAppliance| {
            let trace = with_cx(53, |cx| run_day(appliance, &day, cx)).expect("cabinet day");
            basis_at(
                "appliance-day",
                family,
                &appliance.day_envelope_point(&day, Some(&trace)),
            )
        };
        let dry = cabinet_day_appliance(None);
        let graded = label(&dry);
        println!("case=grade-envelope cabinet=dry-1200W basis={graded}");
        assert!(
            graded.starts_with("graded (") && graded.contains("astm-f2140"),
            "{graded}"
        );
        let unrun = basis_at("appliance-day", family, &dry.day_envelope_point(&day, None));
        assert!(unrun.contains("holding_draw_fraction not given"), "{unrun}");
        let humid = label(&cabinet_day_appliance(Some(0.6)));
        println!("case=grade-envelope cabinet=humidified basis={humid}");
        assert!(
            humid.contains("humidity_hardware humidified is not dry"),
            "{humid}"
        );
        let big = DayAppliance::Cabinet {
            spec: CabinetSpec {
                element_w: 4_000.0,
                ..cabinet()
            },
            setpoint_k: f_to_k(150.0),
            rh_set: None,
            room_rh: 0.4,
        };
        let big = label(&big);
        println!("case=grade-envelope cabinet=4kW basis={big}");
        assert!(
            big.starts_with("ungraded (outside every graded envelope") && big.contains("input_w"),
            "{big}"
        );
    }

    /// `oven_day` with the combination oven on its steam generator from switch-on at 06:00 to
    /// 09:00, convection after.
    fn steam_morning(loads: Vec<FoodLoad>) -> OperatingDay {
        OperatingDay {
            steam: vec![(6.0 * 3_600.0, 9.0 * 3_600.0)],
            ..oven_day(loads)
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_steam_morning_holds_the_saturation_point_closes_its_books_and_vents_at_its_end() {
        let day = steam_morning(Vec::new());
        let combi_day = oven_day_appliance();
        let trace = with_cx(61, |cx| run_day(&combi_day, &day, cx)).expect("steam morning");
        let oven = Oven::new(&combi(), day.room_k, day.p_pa).expect("oven");
        let sat_k = oven.saturation_k();
        let at = |s: f64| trace.t_s.iter().position(|&t| t >= s).expect("in the day");
        // Ready in steam: the cavity reaches the band below the saturation temperature.
        let ready: Vec<f64> = trace.preheats().collect();
        assert_eq!(ready.len(), 1, "one switch-on, one ready");
        let k = at(6.0 * 3_600.0 + ready[0]);
        assert!(
            (trace.medium_k[k] - sat_k).abs() <= combi().differential_k + 0.1,
            "ready near the saturation point: {} K against {sat_k} K",
            trace.medium_k[k]
        );
        // Over whole cycles in steam the draw is the model's steady steam idle.
        let (a, b, cycles) = trace
            .whole_cycles(&trace.electric_w, 7.0 * 3_600.0, 8.9 * 3_600.0)
            .expect("steam cycles");
        let steam_w = trace.mean_over(&trace.electric_w, a, b);
        let steady_w = oven
            .steady_idle_w(OvenMode::Steam, 0.0, day.room_k)
            .expect("steady steam idle");
        let rel = (steam_w - steady_w).abs() / steady_w;
        // The held steam vents into the kitchen at 09:00 and convection takes over.
        let vent = trace.vapour_kg_s[at(9.0 * 3_600.0) + 1];
        let before = trace.vapour_kg_s[at(9.0 * 3_600.0) - 1];
        println!(
            "case=oven-steam-morning ready_s={:.0} steam_w={steam_w:.1} steady_w={steady_w:.1} \
             cycles={cycles} rel={rel:.2e} steam_water_kg={:.3} vent_kg_s={vent:.5} \
             leak_kg_s={before:.6} residual={:.2e} kwh={:.3}",
            ready[0],
            trace.totals.steam_water_kg,
            trace.totals.energy_residual_rel,
            trace.totals.electric_kwh
        );
        assert!(cycles > 5 && rel < 0.02, "{steam_w} W against {steady_w} W");
        assert!(trace.totals.energy_residual_rel < 1.0e-9);
        assert!(trace.totals.steam_water_kg > 0.0);
        assert!(
            before > 0.0,
            "the saturated cavity leaks steam into the kitchen"
        );
        assert!(vent > before, "the switch out vents what the cavity held");
        // After the switch the elements bring the cavity to the convection set point.
        assert!(trace.medium_k[at(11.0 * 3_600.0)] > f_to_k(340.0));
        // The day's mode for the grade envelope: steam for part of the day is neither mode.
        let point = combi_day.day_envelope_point(&day, Some(&trace));
        assert_eq!(
            point.categories.get("mode").map(String::as_str),
            Some("convection and steam")
        );
        let all_steam = OperatingDay {
            steam: vec![(0.0, 86_400.0)],
            ..oven_day(Vec::new())
        };
        let point = combi_day.day_envelope_point(&all_steam, None);
        assert_eq!(
            point.categories.get("mode").map(String::as_str),
            Some("steam")
        );
    }

    #[test]
    fn a_load_in_steam_takes_up_condensate_and_comes_out_heated() {
        let load = FoodLoad {
            at_s: 7.0 * 3_600.0,
            duration_s: 1_800.0,
            basket: 0,
            food: potato_test(OvenMode::Steam, 1).food,
            mass_kg: 10.0,
            t0_k: f_to_k(75.0),
        };
        let trace = with_cx(62, |cx| {
            run_day(&oven_day_appliance(), &steam_morning(vec![load]), cx)
        })
        .expect("steam load");
        let out = trace
            .events
            .iter()
            .find_map(|e| match *e {
                DayEvent::LoadOut { core_k, .. } => Some(core_k),
                _ => None,
            })
            .expect("the load came out");
        println!(
            "case=oven-steam-load core_c={:.1} food_water_kg={:.4} food_kwh={:.3} \
             steam_water_kg={:.3} residual={:.2e}",
            out - 273.15,
            trace.totals.food_water_out_kg,
            trace.totals.food_kwh,
            trace.totals.steam_water_kg,
            trace.totals.energy_residual_rel
        );
        assert!(
            trace.totals.food_water_out_kg < 0.0,
            "steam condenses on the cold potatoes"
        );
        // A 217 g russet's centre lags its steam face by a large Fourier time; 30 min lifts it
        // well clear of its start.
        assert!(out > f_to_k(75.0) + 20.0, "30 min in steam heats them");
        assert!(trace.totals.energy_residual_rel < 1.0e-9);
        assert!(trace.totals.cooking_kwh > 0.0);
    }

    #[test]
    fn steam_intervals_need_a_generator_an_order_and_an_oven() {
        let refused = |appliance: &DayAppliance, day: &OperatingDay| {
            with_cx(63, |cx| run_day(appliance, day, cx)).expect_err("refused")
        };
        let dry = DayAppliance::Oven {
            spec: OvenSpec {
                steam: None,
                ..combi()
            },
            setpoint_k: f_to_k(350.0),
            pan_capacity: 12.0,
            room_rh: 0.5,
        };
        let e = refused(&dry, &steam_morning(Vec::new()));
        assert!(e.contains("steam generator"), "{e}");
        let crossed = OperatingDay {
            steam: vec![
                (7.0 * 3_600.0, 9.0 * 3_600.0),
                (8.0 * 3_600.0, 10.0 * 3_600.0),
            ],
            ..oven_day(Vec::new())
        };
        let e = refused(&oven_day_appliance(), &crossed);
        assert!(e.contains("must be increasing"), "{e}");
        let fried = OperatingDay {
            steam: vec![(7.0 * 3_600.0, 9.0 * 3_600.0)],
            ..day(3_600.0)
        };
        let e = refused(&DayAppliance::Fryer(fryer()), &fried);
        assert!(e.contains("oven's day only"), "{e}");
    }

    #[test]
    fn the_steam_leak_calibration_inverts_its_own_steam_idle() {
        let truth = combi();
        let (room_k, p) = (f_to_k(76.3), 99_559.6);
        let idle_w = Oven::new(&truth, room_k, p)
            .expect("oven")
            .steady_idle_w(OvenMode::Steam, 0.0, room_k)
            .expect("steam idle");
        let leak = calibrate_steam_leak(&truth, p, room_k, idle_w).expect("calibrates");
        let want = truth.steam.expect("a generator").leak_kg_s;
        println!("case=oven-steam-leak idle_w={idle_w:.2} leak={leak:.9e} want={want:.9e}");
        assert!((leak - want).abs() < 1.0e-9 * want);
        let e = calibrate_steam_leak(&truth, p, room_k, 10.0).expect_err("below the walls");
        assert!(e.contains("walls alone"), "{e}");
        let dry = OvenSpec {
            steam: None,
            ..combi()
        };
        let e = calibrate_steam_leak(&dry, p, room_k, idle_w).expect_err("no generator");
        assert!(e.contains("steam generator"), "{e}");
    }

    #[test]
    fn oven_books_close_in_both_modes_and_the_steam_water_balances() {
        let spec = combi();
        for mode in [OvenMode::Convection, OvenMode::Steam] {
            let test = potato_test(mode, 60);
            let run = with_cx(7, |cx| run_oven_cook(&spec, &test, cx)).expect("oven run");
            let load_kg = test.piece_kg * test.pieces as f64;
            println!(
                "case=oven-books mode={mode:?} preheat_s={:.0} cook_s={:.0} kwh={:.3} \
                 food_kwh={:.3} pans_kj={:.1} low_f={:.1} mass_change={:.4} water_in={:.3} \
                 out={:?} defect={:.2e} residual={:.2e} water_residual={:.2e}",
                run.preheat_s,
                run.cook_s,
                run.cook_electric_j / 3.6e6,
                run.food_j / 3.6e6,
                run.pans_j / 1e3,
                k_to_f(run.cavity_low_k),
                run.food_mass_change,
                run.water_in_kg,
                run.water_out_kg,
                run.max_step_defect_rel,
                run.energy_residual_rel,
                run.water_residual_rel
            );
            assert!(
                run.max_step_defect_rel < 1.0e-9,
                "{}",
                run.max_step_defect_rel
            );
            assert!(
                run.energy_residual_rel < 1.0e-9,
                "{}",
                run.energy_residual_rel
            );
            assert!(
                run.water_residual_rel < 1.0e-9,
                "{}",
                run.water_residual_rel
            );
            assert!(run.cook_s > 0.0 && run.food_j > 0.0 && run.pans_j > 0.0);
            assert!(run.food_j < run.cook_electric_j + 1.0e-6);
            match mode {
                OvenMode::Convection => {
                    assert_eq!(run.water_in_kg, 0.0);
                    assert!(run.food_mass_change < 0.0, "baking dries the load");
                }
                OvenMode::Steam => {
                    // The food's own books hold the condensate the oven's books gave it, less
                    // the air that the steam drove out: under a thousandth of a potato's gain.
                    let air = run.food_gas_out_kg;
                    assert!(
                        0.0 < air && air < 1.0e-3 * run.water_out_kg[0],
                        "air {air} kg"
                    );
                    let gained = run.food_mass_change * load_kg + air;
                    assert!(
                        (gained - run.water_out_kg[0]).abs() < 1.0e-9 * load_kg,
                        "food took up {gained} kg of water, oven condensed {} kg on it",
                        run.water_out_kg[0]
                    );
                    assert!(run.water_out_kg[0] > 0.0 && run.water_in_kg > run.water_out_kg[0]);
                }
            }
        }
    }

    #[test]
    fn oven_idle_is_its_conductance_and_the_preheat_its_capacity() {
        let spec = combi();
        let (room_k, p) = (f_to_k(75.0), 101_325.0);
        let mut oven = Oven::new(&spec, room_k, p).expect("oven");
        let setpoint = f_to_k(350.0);
        let (mut t, mut on_j, mut window_s, mut cavity_k_s) = (0.0, 0.0, 0.0, 0.0);
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        while t < 5.0 * 3_600.0 {
            let st = oven
                .step(
                    OvenMode::Convection,
                    1.0,
                    setpoint,
                    room_k,
                    0.0,
                    0.0,
                    0.0,
                    false,
                )
                .expect("step");
            assert!(st.defect_rel < 1.0e-12, "{}", st.defect_rel);
            t += 1.0;
            if t > 3_600.0 {
                on_j += st.electric_j;
                window_s += 1.0;
                cavity_k_s += oven.cavity_k();
                low = low.min(oven.cavity_k());
                high = high.max(oven.cavity_k());
            }
        }
        // The thermostat opens at the setpoint within the step, so the cavity saws between the
        // setpoint and the differential below it, and the idle draws the walls' loss at the
        // sawtooth's mean.
        let (mean_w, mean_k) = (on_j / window_s, cavity_k_s / window_s);
        let steady_w = spec.ua_w_k * (setpoint - 0.5 * spec.differential_k - room_k);
        println!(
            "case=oven-idle mean_w={mean_w:.1} steady_w={steady_w:.1} cavity_f={:.2} \
             low_f={:.2} high_f={:.2}",
            k_to_f(mean_k),
            k_to_f(low),
            k_to_f(high)
        );
        assert!((high - setpoint).abs() < 1.0e-9);
        assert!(low > setpoint - spec.differential_k - 0.1);
        assert!((mean_w - steady_w).abs() < 0.01 * steady_w);

        // A lumped node at a fixed input: t = -(C/UA) ln(1 - UA dT / P).
        let ready = f_to_k(350.0);
        let (time, residual) =
            oven_preheat_s(&spec, room_k, p, ready, 3_600.0, 0.1).expect("preheat");
        let time = time.expect("preheats");
        let exact = -(spec.cavity_j_k / spec.ua_w_k)
            * (1.0 - spec.ua_w_k * (ready - room_k) / spec.element_w).ln();
        println!(
            "case=oven-preheat ready_s={time:.2} closed_form_s={exact:.2} residual={residual:.2e}"
        );
        assert!((time - exact).abs() < 0.2 && residual < 1.0e-12);
    }

    /// frankensim-jm0o9.3.7: all 8 cooking-oil/fat cards under `data/matdb/kitchen-v1/oils/`
    /// load through `OilCardV1::from_cooking_oil_card`, including soybean oil and short aliases.
    #[test]
    fn all_eight_embedded_oil_cards_load_via_from_cooking_oil_card() {
        assert_eq!(EMBEDDED_OIL_CARDS.len(), 8);
        for &(id, _) in EMBEDDED_OIL_CARDS {
            let oil = load_cooking_oil_card(id).unwrap_or_else(|e| panic!("oil {id}: {e}"));
            assert!(
                oil.t_smoke_fresh_k < oil.t_flash_k && oil.t_flash_k < oil.t_autoignition_k,
                "oil {id}: smoke/flash/autoignition ordering failed"
            );
            assert!(oil.rho_ref_kg_m3 > 800.0 && oil.cp_ref_j_kg_k > 1_500.0);
        }
        let soy = load_cooking_oil_card("soybean-refined").expect("soybean alias");
        let soy_full = load_cooking_oil_card("oil-soybean-refined").expect("soybean pack");
        assert_eq!(soy, soy_full);
        assert!((soy.t_smoke_fresh_k - 500.15).abs() < 1.0e-12);
        assert!(load_cooking_oil_card("unknown-motor-oil").is_err());
    }

    /// frankensim-jm0o9.3.7: all embedded `kitchen-cookware-surface-v1` cards adapt cleanly to
    /// `rohsenow-boiling-surface`, traverse all five Nukiyama boiling regimes on water, and
    /// refuse pure triglyceride oils fail-closed.
    #[test]
    fn cookware_surface_adapter_drives_five_regime_boiling_curve_for_all_cards() {
        assert_eq!(EMBEDDED_COOKWARE_SURFACE_CARDS.len(), 16);
        assert!(
            EMBEDDED_COOKWARE_SURFACE_CARDS
                .windows(2)
                .all(|w| w[0].0 < w[1].0)
        );
        for &(id, _) in EMBEDDED_COOKWARE_SURFACE_CARDS {
            let limit = cookware_max_safe_k(id).expect("surface limit");
            let gate = surface_gate(id, limit).expect("gate");
            assert_eq!(gate.check_temperature_k(limit), Ok(0.0), "{id}");
            assert!(gate.check_temperature_k(limit + 0.01).is_err(), "{id}");
            let curve = cookware_boiling_curve(
                id,
                false,
                0.24,
                BoilingFluidKindV1::PureWater,
                SEA_LEVEL_PRESSURE_PA,
            )
            .unwrap_or_else(|e| panic!("cookware {id}: {e}"));
            assert_eq!(
                curve.surface().surface_emissivity,
                cookware_surface_emissivity(id, false).unwrap()
            );
            let b = curve.regime_boundaries();
            let r_sub = curve
                .evaluate(Temperature::new(b.t_sat_k - 5.0))
                .expect("sub")
                .regime;
            let r_nc = curve
                .evaluate(Temperature::new(0.5 * (b.t_sat_k + b.t_onb_k)))
                .expect("nc")
                .regime;
            let r_nuc = curve
                .evaluate(Temperature::new(0.5 * (b.t_onb_k + b.t_chf_k)))
                .expect("nuc")
                .regime;
            let r_tr = curve
                .evaluate(Temperature::new(0.5 * (b.t_chf_k + b.t_leidenfrost_k)))
                .expect("tr")
                .regime;
            let r_film = curve
                .evaluate(Temperature::new(b.t_leidenfrost_k + 40.0))
                .expect("film")
                .regime;
            assert_eq!(r_sub, BoilingRegimeV1::BelowSaturation, "{id}");
            assert_eq!(r_nc, BoilingRegimeV1::NaturalConvection, "{id}");
            assert_eq!(r_nuc, BoilingRegimeV1::NucleateBoiling, "{id}");
            assert_eq!(r_tr, BoilingRegimeV1::TransitionBoiling, "{id}");
            assert_eq!(r_film, BoilingRegimeV1::FilmBoiling, "{id}");
        }
        let soy = load_cooking_oil_card("soybean-refined").expect("soybean");
        assert!(
            cookware_boiling_curve(
                "cookware-ss304",
                false,
                0.24,
                BoilingFluidKindV1::TriglycerideOil {
                    name: "soybean",
                    smoke_point_k: soy.t_smoke_fresh_k,
                    flash_point_k: soy.t_flash_k,
                },
                SEA_LEVEL_PRESSURE_PA,
            )
            .is_err()
        );
    }

    #[test]
    fn a_stockpot_respects_its_lining_even_when_the_interlock_is_set_higher() {
        with_cx(9_308, |cx| {
            for (id, limit) in [
                ("cookware-ptfe-nonstick", 533.15),
                ("cookware-tin-lined-copper", 505.08),
            ] {
                let mut pot = BoilingVesselRun::new(
                    VesselPreset::Stockpot,
                    id,
                    false,
                    BoilingFluidKindV1::PureWater,
                    VesselInitialStateV1::water(5.0, 340.0),
                    SEA_LEVEL_PRESSURE_PA,
                    0.25,
                    600.0,
                )
                .expect("lined vessel");
                assert_eq!(cookware_max_safe_k(id), Ok(limit));
                let err = pot
                    .step(0.1, limit + 0.01, 0.0, SEA_LEVEL_PRESSURE_PA, cx)
                    .expect_err("wall above card limit");
                assert!(err.contains(id), "{err}");
                assert_eq!(pot.state.t_liq_k, 340.0);
                assert!(!pot.dry_boil_state.tripped);
                let ok = pot
                    .step(0.1, 383.5, 0.0, SEA_LEVEL_PRESSURE_PA, cx)
                    .expect("cooler wall");
                assert!(ok.wall_heat_w > 0.0 && ok.t_liq_k > 340.0, "{id}");
            }
        });
    }

    /// frankensim-jm0o9.3.7: `BoilingVesselRun` on `stockpot_default` triggers Bikerman
    /// foam-stability boil-over on starchy water with First-Law closure, and `saucepan_default`
    /// trips & latches `DryBoilCutoff` on low liquid mass.
    #[test]
    fn boiling_vessel_run_triggers_boilover_and_dry_boil_cutoff() {
        with_cx(9_307, |cx| {
            // 1. Stockpot starchy pasta boil-over: fill to 92% height at saturation + starch.
            let mut init_pasta = VesselInitialStateV1::water(10.5, 373.12);
            init_pasta.m_starch_kg = 0.08;
            let mut pot = BoilingVesselRun::new(
                VesselPreset::Stockpot,
                "cookware-ss304",
                false,
                BoilingFluidKindV1::PureWater,
                init_pasta,
                SEA_LEVEL_PRESSURE_PA,
                0.25,
                520.0,
            )
            .expect("stockpot");
            let mut saw_boilover = false;
            for _ in 0..10 {
                let st = pot
                    .step(1.0, 383.5, 0.0, SEA_LEVEL_PRESSURE_PA, cx)
                    .expect("stockpot step");
                assert_eq!(st.boiling_regime, BoilingRegimeV1::NucleateBoiling);
                assert!(
                    st.balance_defect_j.abs() < 1.0e-5,
                    "defect {}",
                    st.balance_defect_j
                );
                assert!(!st.dry_boil_tripped);
                if st.safety_flags.boil_over {
                    saw_boilover = true;
                    break;
                }
            }
            assert!(
                saw_boilover,
                "starchy stockpot must trigger Bikerman boil-over"
            );

            // 2. Saucepan dry-boil safety cutoff: low mass trips and latches wall_heat_w == 0.
            let init_low = VesselInitialStateV1::water(0.10, 370.0);
            let mut pan = BoilingVesselRun::new(
                VesselPreset::Saucepan,
                "cookware-copper",
                false,
                BoilingFluidKindV1::PureWater,
                init_low,
                SEA_LEVEL_PRESSURE_PA,
                0.20,
                500.0,
            )
            .expect("saucepan");
            let tripped = pan
                .step(1.0, 385.0, 0.0, SEA_LEVEL_PRESSURE_PA, cx)
                .expect("dry-boil trip");
            assert!(tripped.dry_boil_tripped);
            assert_eq!(tripped.wall_heat_w, 0.0);
            assert_ne!(tripped.dry_boil_diagnostic_code & 1, 0);
        });
    }

    /// frankensim-jm0o9.3.7: UL 197 latching high-limit thermostat stays silent during normal
    /// 350 F fryer operation and trips & latches heater power to zero above 450 F.
    #[test]
    fn fryer_run_ul197_high_limit_trips_and_latches_without_affecting_normal_350f_operation() {
        let spec = FryerSpec {
            rated_w: 17_000.0,
            element_rated_v: 208.0,
            supply_v: 208.0,
            active_oil_kg: 17.9,
            coldzone_oil_kg: 4.78,
            vat_width_m: 14.0 * INCH_M,
            vat_depth_m: 18.0 * INCH_M,
            vat_height_m: 7.5 * INCH_M,
            setpoint_k: f_to_k(350.0),
            frypot_sheet_m: 0.0781 * INCH_M,
            thermostat_differential_k: 4.0 * 5.0 / 9.0,
            sensor_tau_s: 20.0,
            oil: load_cooking_oil_card("soybean-refined").expect("soybean"),
        };
        with_cx(9_308, |cx| {
            // Normal 350 F operation: UL 197 never trips.
            let mut normal =
                FryerRun::new_at(&spec, f_to_k(75.0), f_to_k(340.0), SEA_LEVEL_PRESSURE_PA)
                    .expect("normal fryer");
            normal.switch(true);
            normal.step(10.0, spec.setpoint_k, cx).expect("normal step");
            assert!(!normal.high_limit_tripped());
            assert!(normal.trace().totals.electric_kwh > 0.0);

            // Over-temperature fault at 455 F (> 450 F UL 197 limit) with a stuck-low thermostat
            // sensor reading 300 F (which would otherwise call for 17 kW heat at a 350 F setpoint):
            // UL 197 trips, cuts heater power to 0, and stays latched until manual reset.
            let mut fault =
                FryerRun::new_at(&spec, f_to_k(75.0), f_to_k(455.0), SEA_LEVEL_PRESSURE_PA)
                    .expect("over-temp fryer");
            fault.sensor_k = f_to_k(300.0);
            fault.switch(true);
            fault
                .step(10.0, spec.setpoint_k, cx)
                .expect("over-temp step");
            assert!(fault.high_limit_tripped());
            assert_eq!(fault.trace().totals.electric_kwh, 0.0);
            // Cannot reset while oil is still >= 450 F.
            assert!(fault.reset_high_limit().is_err());
            // Stays latched even on subsequent steps while sensor still calls for heat.
            fault.sensor_k = f_to_k(300.0);
            fault.step(10.0, spec.setpoint_k, cx).expect("latched step");
            assert!(fault.high_limit_tripped());
            assert_eq!(fault.trace().totals.electric_kwh, 0.0);
        });
    }

    /// frankensim-jm0o9.3.5: heat-lamp mounting-height ordering (10 in vs 16 in) matches the
    /// `fs-conduction` radiosity oracle, irradiance-only changes shift face heat flux while
    /// keeping ambient air T, ambient vapour pressure, and `h_m` byte-identical, and outputs are
    /// explicitly ungraded.
    #[test]
    fn heat_lamp_10in_vs_16in_ordering_and_irradiance_leaves_air_and_vapor_state_byte_identical() {
        let lamp_10 =
            HeatLampRun::new(HeatLampSpec::pass_heat_lamp(10.0 * INCH_M)).expect("10 in lamp");
        let lamp_16 =
            HeatLampRun::new(HeatLampSpec::pass_heat_lamp(16.0 * INCH_M)).expect("16 in lamp");
        let salamander =
            HeatLampRun::new(HeatLampSpec::salamander(10.0 * INCH_M)).expect("salamander");
        assert_eq!(lamp_10.basis(), "ungraded");
        assert_eq!(lamp_16.basis(), "ungraded");
        assert_eq!(salamander.basis(), "ungraded");
        assert_eq!(
            basis_for("heat-lamp", "griddles-charbroilers-and-salamanders"),
            "ungraded"
        );
        assert_eq!(
            basis_for(
                "salamander-top-browning",
                "griddles-charbroilers-and-salamanders"
            ),
            "ungraded"
        );

        // 1. Mounting-height ordering against fs-conduction::component::radiosity oracle.
        assert!(
            lamp_10.view_factor_lamp_to_food() > 1.6 * lamp_16.view_factor_lamp_to_food(),
            "10 in F12 ({:.4}) must exceed 1.6x 16 in F12 ({:.4})",
            lamp_10.view_factor_lamp_to_food(),
            lamp_16.view_factor_lamp_to_food()
        );

        let card = crate::kitchen_food::FoodCard::parse(
            "beef-ribeye-steak",
            crate::kitchen_food::embedded_food_card("beef-ribeye-steak")
                .expect("embedded beef card"),
        )
        .expect("parse beef card");
        let piece_area = 0.30 * 0.60;
        let food_spec = FoodSpec {
            card,
            family: crate::kitchen_food::ClosureFamily::Muscle,
            geometry: FoodGeometry::Slab {
                thickness_m: 0.025,
                area_m2: piece_area,
                both_faces: false,
            },
            n_cells: 10,
        };
        let make_food = || FoodBody::new(&food_spec, 338.15, 1.5).expect("pan food body");

        with_cx(9_350, |cx| {
            let irr_10 = lamp_10
                .irradiance_at_surface_k(338.15, cx)
                .expect("10 in irradiance");
            let irr_16 = lamp_16
                .irradiance_at_surface_k(338.15, cx)
                .expect("16 in irradiance");
            assert!(
                irr_10.absorbed_power_w > 1.25 * irr_16.absorbed_power_w,
                "10 in ({:.1} W) must exceed 1.25x 16 in ({:.1} W)",
                irr_10.absorbed_power_w,
                irr_16.absorbed_power_w
            );
            assert!(
                irr_10.enclosure_closure_w.abs() < 1.0e-11 * irr_10.lamp_net_heat_w.abs(),
                "10 in radiosity closure {:.3e}",
                irr_10.enclosure_closure_w
            );

            // 2. Coupled food steps: 10 in heats food surface strictly warmer than 16 in.
            let mut food_10 = make_food();
            let mut food_16 = make_food();
            for _ in 0..30 {
                let s10 = lamp_10
                    .step_food(&mut food_10, 5.0, Surface::Insulated, cx)
                    .expect("10 in food step");
                let s16 = lamp_16
                    .step_food(&mut food_16, 5.0, Surface::Insulated, cx)
                    .expect("16 in food step");
                assert_eq!(s10.basis, "ungraded");
                assert_eq!(s16.basis, "ungraded");
                assert!(s10.food_step.enthalpy_defect < 1.0e-9);
                assert!(s16.food_step.enthalpy_defect < 1.0e-9);
            }
            assert!(
                food_10.surface_k() > food_16.surface_k(),
                "10 in surface {:.2} K must exceed 16 in surface {:.2} K",
                food_10.surface_k(),
                food_16.surface_k()
            );

            // 3. Fixed food surface state: irradiance-only change alters face heat flux by the
            //    expected amount and leaves ambient air T, ambient vapour pressure, and h_m
            //    byte-identical.
            let base_food = make_food();
            let s_low = Surface::AirWithIrradiance {
                t_k: 300.15,
                rh: 0.45,
                h_w_m2_k: 12.0,
                q_rad_w_m2: irr_16.absorbed_flux_w_m2,
            };
            let s_high = Surface::AirWithIrradiance {
                t_k: 300.15,
                rh: 0.45,
                h_w_m2_k: 12.0,
                q_rad_w_m2: irr_10.absorbed_flux_w_m2,
            };
            let m_low = base_food
                .resolved_face_mode(s_low, SEA_LEVEL_PRESSURE_PA)
                .expect("low mode");
            let m_high = base_food
                .resolved_face_mode(s_high, SEA_LEVEL_PRESSURE_PA)
                .expect("high mode");
            match (m_low, m_high) {
                (
                    fs_porous::solver1d::FaceFluxMode::Convective {
                        h_conv_w_m2_k: hc0,
                        t_ambient_k: ta0,
                        h_mass_m_s: hm0,
                        p_vapor_ambient_pa: pv0,
                        q_rad_w_m2: qr0,
                        ..
                    },
                    fs_porous::solver1d::FaceFluxMode::Convective {
                        h_conv_w_m2_k: hc1,
                        t_ambient_k: ta1,
                        h_mass_m_s: hm1,
                        p_vapor_ambient_pa: pv1,
                        q_rad_w_m2: qr1,
                        ..
                    },
                ) => {
                    assert_eq!(hc0.to_bits(), hc1.to_bits());
                    assert_eq!(ta0.to_bits(), ta1.to_bits());
                    assert_eq!(hm0.to_bits(), hm1.to_bits());
                    assert_eq!(pv0.to_bits(), pv1.to_bits());
                    assert!(qr1 > 1.25 * qr0);
                }
                other => panic!("expected Convective face modes, got {other:?}"),
            }

            let mut f_low = base_food.clone();
            let mut f_high = base_food;
            let dt = 1.0e-3;
            let st_low = f_low
                .step(
                    dt,
                    Boundary {
                        inner: Surface::Insulated,
                        outer: s_low,
                        p_pa: SEA_LEVEL_PRESSURE_PA,
                    },
                    cx,
                )
                .expect("low step");
            let st_high = f_high
                .step(
                    dt,
                    Boundary {
                        inner: Surface::Insulated,
                        outer: s_high,
                        p_pa: SEA_LEVEL_PRESSURE_PA,
                    },
                    cx,
                )
                .expect("high step");
            let outer_cell = f_low.state().cells.last().unwrap();
            let vols: Vec<f64> = f_low.state().cells.iter().map(|c| c.volume_m3).collect();
            let faces = f_low.solver().geometry().face_coords_from_volumes(&vols);
            let n = vols.len();
            let dx_face = 0.5 * (faces[n] - faces[n - 1]);
            let k_cell = f_low
                .solver()
                .cell_thermal_conductivity_w_m_k(outer_cell, outer_cell.temperature_k);
            let g_int = k_cell / dx_face;
            let dq_rad = irr_10.absorbed_flux_w_m2 - irr_16.absorbed_flux_w_m2;
            let expected_dq = dt * f_low.scale() * piece_area * dq_rad * (g_int / (12.0 + g_int));
            let observed_dq = st_high.outer_heat_in_j - st_low.outer_heat_in_j;
            assert!(
                ((observed_dq - expected_dq) / expected_dq).abs() < 2.0e-2,
                "irradiance-only heat flux delta: observed {observed_dq:.6} J vs expected {expected_dq:.6} J"
            );

            // 4. Station MRT radiosity solver returns exact air_k at zero radiant power and rises
            //    strictly monotonically with radiant emission.
            let mrt_zero =
                station_mrt_from_radiosity_k(300.0, 0.0, 1.653, 0.04, 0.85, 60.0, 0.90, cx)
                    .expect("zero rad MRT");
            assert!((mrt_zero - 300.0).abs() < 1.0e-9);
            let mrt_hot =
                station_mrt_from_radiosity_k(300.0, 6_000.0, 1.653, 0.04, 0.85, 60.0, 0.90, cx)
                    .expect("hot rad MRT");
            assert!(mrt_hot > mrt_zero + 5.0);
        });
    }

    /// frankensim-jm0o9.3.5: commercial microwave feeds `DielectricHeating1dComponent` into
    /// `fs-porous::volumetric_heat_w`, reports magnetron waste heat to room air, closes energy to
    /// `< 1e-9`, refuses narrow trays via `EdgeFocusRefusal`, and carries `basis: "ungraded"`.
    #[test]
    fn microwave_dielectric_couples_into_porous_volumetric_heat_closes_energy_and_refuses_edge_focus()
     {
        let card = crate::kitchen_food::FoodCard::parse(
            "beef-ribeye-steak",
            crate::kitchen_food::embedded_food_card("beef-ribeye-steak")
                .expect("embedded beef card"),
        )
        .expect("parse beef card");
        let comp = FoodDielectricComposition {
            water_mass_fraction: 0.72,
            salt_mass_fraction: 0.012,
            freezing_temp_k: 271.5,
            mushy_half_width_k: 1.5,
        };
        let mw_spec = MicrowaveSpec::commercial_1800w(comp);
        let food_spec = FoodSpec {
            card: card.clone(),
            family: crate::kitchen_food::ClosureFamily::Muscle,
            geometry: FoodGeometry::Slab {
                thickness_m: 0.025,
                area_m2: mw_spec.tray_length_m * mw_spec.tray_width_m,
                both_faces: false,
            },
            n_cells: 8,
        };
        let mut food = FoodBody::new(&food_spec, 293.15, 1.1).expect("tray food");
        let mut mw = MicrowaveRun::new(mw_spec.clone(), &food).expect("microwave run");
        assert_eq!(mw.basis(), "ungraded");
        assert_eq!(
            basis_for("microwave", "commercial-ovens-and-steamers"),
            "ungraded"
        );

        with_cx(9_351, |cx| {
            let t0 = food.volume_mean_k();
            let mut total_elec_j = 0.0;
            let mut total_food_abs_j = 0.0;
            let mut total_amb_loss_j = 0.0;
            for _ in 0..20 {
                let step = mw
                    .step(&mut food, 2.0, 1_800.0, 1.0, Surface::Insulated, cx)
                    .expect("microwave step");
                assert_eq!(step.basis, "ungraded");
                assert!(
                    step.em_energy_closure_rel < 1.0e-12,
                    "EM closure {:.3e}",
                    step.em_energy_closure_rel
                );
                assert!(
                    step.coupled_energy_closure_rel < 1.0e-9,
                    "coupled microwave closure {:.3e}",
                    step.coupled_energy_closure_rel
                );
                assert!(step.food_absorbed_w > 400.0);
                // Magnetron inefficiency (1 - 0.65) * 1800 = 630 W minimum room waste heat.
                assert!(
                    step.ambient_loss_w >= 630.0 - 1.0e-6,
                    "magnetron waste heat {:.2} W",
                    step.ambient_loss_w
                );
                total_elec_j += step.electric_power_w * 2.0;
                total_food_abs_j += step.food_absorbed_w * 2.0;
                total_amb_loss_j += step.ambient_loss_w * 2.0;
            }
            assert!(
                food.volume_mean_k() > t0 + 5.0,
                "40 s at 1800 W must heat food substantially ({t0:.2} -> {:.2} K)",
                food.volume_mean_k()
            );
            assert!(
                (total_elec_j - (total_food_abs_j + total_amb_loss_j)).abs() / total_elec_j
                    < 1.0e-12
            );

            // Narrow tray (20 mm wide) violates L_edge / D_p >= 4.0 and must fail closed with
            // EdgeFocusRefusal demanding native 3D cavity escalation.
            let mut narrow_spec = mw_spec;
            narrow_spec.tray_width_m = 0.020;
            let narrow_food_spec = FoodSpec {
                card,
                family: crate::kitchen_food::ClosureFamily::Muscle,
                geometry: FoodGeometry::Slab {
                    thickness_m: 0.025,
                    area_m2: narrow_spec.tray_length_m * narrow_spec.tray_width_m,
                    both_faces: false,
                },
                n_cells: 8,
            };
            let mut narrow_food =
                FoodBody::new(&narrow_food_spec, 293.15, 0.2).expect("narrow food");
            let mut narrow_mw =
                MicrowaveRun::new(narrow_spec, &narrow_food).expect("narrow microwave");
            let err = narrow_mw
                .step(&mut narrow_food, 1.0, 1_800.0, 1.0, Surface::Insulated, cx)
                .expect_err("narrow tray must trigger EdgeFocusRefusal");
            assert!(
                matches!(err, MicrowaveError::EdgeFocusRefusal { ratio, min_required_ratio, .. } if ratio < min_required_ratio),
                "expected EdgeFocusRefusal, got {err:?}"
            );
        });
    }

    /// frankensim-jm0o9.3.6 (Item 1): `GasManifoldComponent` in front of `GasHob` leaves a single
    /// open-top F1521 burner bit-identical when header capacity holds regulator setpoint, drops
    /// header pressure and per-burner firing rate monotonically as parallel burners open on an
    /// undersized branch header, conserves branch power to `< 1e-12`, and reports `ungraded`.
    #[test]
    fn gas_manifold_droop_preserves_single_burner_f1521_and_cuts_firing_rate_under_all_burners() {
        let rated_w = 8_585.810_071_765_422; // ASTM F1521 28 kBtu/h open-top burner
        let pot_d = 13.0 * INCH_M;
        let wetted_m = 0.106_04;
        let t_pot = f_to_k(120.0);

        // 1. Single burner on a standard 1 in (25.4 mm) 10 m header holds exact 4 in W.C. setpoint
        //    and reproduces standalone GasHob bit-for-bit.
        let standard_spec =
            GasManifoldSpec::standard_range(GasFuel::NaturalGas, INCH_M, 10.0, 6, rated_w);
        let standalone = GasHob::open_top(pot_d, rated_w, f_to_k(70.0), SEA_LEVEL_PRESSURE_PA)
            .expect("standalone hob")
            .with_wetted_wall(wetted_m)
            .expect("wetted wall");
        let standalone_op = standalone
            .operating_point(t_pot, 1.0, SEA_LEVEL_PRESSURE_PA)
            .expect("standalone op");

        let mut std_run = GasManifoldHobRun::new(
            &standard_spec,
            HobBurner::default(),
            pot_d,
            f_to_k(70.0),
            SEA_LEVEL_PRESSURE_PA,
            wetted_m,
        )
        .expect("standard manifold run");
        assert_eq!(std_run.basis(), "ungraded");

        with_cx(9_361, |cx| {
            let one = std_run
                .step(
                    1.0,
                    &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    t_pot,
                    SEA_LEVEL_PRESSURE_PA,
                    cx,
                )
                .expect("single burner");
            assert_eq!(one.basis, "ungraded");
            assert_eq!(one.btu_droop_fraction, 0.0);
            assert!((one.manifold_pressure_wc - 4.0).abs() < 1.0e-12);
            assert!(one.power_conservation_rel < 1.0e-12);
            let op0 = one.burner_points[0].as_ref().expect("burner 0 active");
            assert_eq!(op0.pan_heat_w.to_bits(), standalone_op.pan_heat_w.to_bits());
            assert_eq!(
                op0.firing_rate_lhv_w.to_bits(),
                standalone_op.firing_rate_lhv_w.to_bits()
            );

            // 2. Undersized 1/2 in (12.7 mm) 20 m branch header feeding 6 commercial 10.25 kW
            //    burners: firing 1 -> 3 -> 6 burners lowers header pressure monotonically, raises
            //    BTU droop, reduces burner 0 pan heat, and conserves branch power to < 1e-12.
            let tight_spec = GasManifoldSpec::standard_range(
                GasFuel::NaturalGas,
                0.5 * INCH_M,
                20.0,
                6,
                10_250.0,
            );
            let mut tight = GasManifoldHobRun::new(
                &tight_spec,
                HobBurner::default(),
                pot_d,
                f_to_k(70.0),
                SEA_LEVEL_PRESSURE_PA,
                wetted_m,
            )
            .expect("tight manifold run");
            let s1 = tight
                .step(
                    1.0,
                    &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    t_pot,
                    SEA_LEVEL_PRESSURE_PA,
                    cx,
                )
                .expect("1 burner");
            let s3 = tight
                .step(
                    1.0,
                    &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                    t_pot,
                    SEA_LEVEL_PRESSURE_PA,
                    cx,
                )
                .expect("3 burners");
            let s6 = tight
                .step(
                    1.0,
                    &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                    t_pot,
                    SEA_LEVEL_PRESSURE_PA,
                    cx,
                )
                .expect("6 burners");

            for s in [&s1, &s3, &s6] {
                assert!(
                    s.power_conservation_rel < 1.0e-12,
                    "branch power conservation {:.3e}",
                    s.power_conservation_rel
                );
            }
            assert!(
                s1.header_drop_wc < s3.header_drop_wc && s3.header_drop_wc < s6.header_drop_wc,
                "header drop must increase monotonically: {:.3} < {:.3} < {:.3} in W.C.",
                s1.header_drop_wc,
                s3.header_drop_wc,
                s6.header_drop_wc
            );
            assert!(
                s6.manifold_pressure_wc < s3.manifold_pressure_wc
                    && s3.manifold_pressure_wc <= s1.manifold_pressure_wc,
                "manifold pressure must drop with parallel firing: 1={:.3}, 3={:.3}, 6={:.3} in W.C.",
                s1.manifold_pressure_wc,
                s3.manifold_pressure_wc,
                s6.manifold_pressure_wc
            );
            assert!(
                s6.btu_droop_fraction > 0.05 && s6.btu_droop_fraction > s3.btu_droop_fraction,
                "all 6 burners firing on 1/2 in header must droop meaningfully: s3={:.4}, s6={:.4}",
                s3.btu_droop_fraction,
                s6.btu_droop_fraction
            );
            let p0_one = s1.burner_points[0].as_ref().unwrap().pan_heat_w;
            let p0_six = s6.burner_points[0].as_ref().unwrap().pan_heat_w;
            assert!(
                p0_six < p0_one,
                "burner 0 pan heat must fall under manifold droop ({p0_six:.1} W vs {p0_one:.1} W)"
            );
        });
    }

    #[test]
    fn oven_two_surface_gray_radiation_matches_radiosity_component_to_1e_9() {
        // Test both A_food < A_liner (unshaded convex food) and A_food > A_liner (F1496 1.18,
        // F2861 1.07 packed racks), across clean stainless, oxidized stainless, dark liner, and
        // pan-shaded partial view factors.
        let cases = [
            (
                "sparse-clean-ss304",
                0.60,
                1.50,
                0.96,
                0.20,
                1.0,
                330.0,
                448.15,
            ),
            (
                "f1496-clean-ss304",
                1.18,
                1.00,
                0.96,
                0.17,
                1.0,
                350.0,
                448.15,
            ),
            (
                "f2861-oxidized-ss",
                1.07,
                1.00,
                0.96,
                0.58,
                1.0,
                340.0,
                448.15,
            ),
            (
                "f1496-dark-liner",
                1.18,
                1.00,
                0.96,
                0.90,
                1.0,
                320.0,
                460.0,
            ),
            (
                "shaded-racks-half",
                1.18,
                1.00,
                0.96,
                0.20,
                0.5,
                360.0,
                448.15,
            ),
        ];
        with_cx(20_926, |cx| {
            for (name, a_food, a_liner, eps_food, eps_liner, vf_scale, t_food, t_liner) in cases {
                let (h_rad, f12) = oven_two_surface_gray_rad_h_w_m2_k(
                    t_food, t_liner, a_food, a_liner, eps_food, eps_liner, vf_scale,
                )
                .unwrap_or_else(|e| panic!("{name}: {e}"));
                let q_closed_w = a_food * h_rad * (t_liner - t_food);

                let f21 = (a_food / a_liner) * f12;
                let vf = ViewFactorMatrix::admit(
                    vec![a_food, a_liner],
                    vec![vec![1.0 - f12, f12], vec![f21, 1.0 - f21]],
                    ViewFactorEvidence::Analytic {
                        geometry: format!("oven-two-surface-{name}"),
                    },
                    ViewFactorTolerance::default(),
                )
                .expect("two-surface view factor matrix");
                let comp = EnclosureRadiosityComponent::gray(
                    vf,
                    &["food", "liner"],
                    vec![eps_food, eps_liner],
                    false,
                )
                .expect("two-surface gray radiosity component");
                let RadiosityEvaluation::Gray(sol) = comp
                    .evaluate_direct(cx, &[t_food, t_liner], false)
                    .expect("radiosity solve")
                else {
                    panic!("expected gray radiosity solution");
                };
                // Radiosity net_outward_heat_w[0] is positive OUT of surface 0; negate for heat INTO food.
                let q_oracle_w = -sol.report.net_outward_heat_w[0];
                let rel_err = (q_closed_w - q_oracle_w).abs() / q_oracle_w.abs().max(1.0e-12);
                assert!(
                    rel_err < 1.0e-9,
                    "{name}: closed={q_closed_w:.12e} W vs radiosity={q_oracle_w:.12e} W (rel={rel_err:.3e})"
                );
            }
        });
        // Emissivity 0 must be refused cleanly (matching EnclosureRadiosityComponent::gray).
        assert!(
            oven_two_surface_gray_rad_h_w_m2_k(330.0, 448.15, 1.0, 1.0, 0.0, 0.2, 1.0).is_err()
        );
        assert!(
            oven_two_surface_gray_rad_h_w_m2_k(330.0, 448.15, 1.0, 1.0, 0.96, 0.0, 1.0).is_err()
        );
    }

    #[test]
    fn oven_food_face_split_sensitivities_and_convective_only_mass_transfer() {
        // Verify embedded cookware-ss304 surface card lookup (browser-safe, no filesystem reads).
        let eps_clean = cookware_surface_emissivity("cookware-ss304", false).expect("clean ss304");
        let eps_ox = cookware_surface_emissivity("cookware-ss304", true).expect("oxidized ss304");
        assert!((eps_clean - 0.20).abs() < 1.0e-12);
        assert!((eps_ox - 0.58).abs() < 1.0e-12);

        // Screening values from jm0o9.1.5 / fs-convection CONTRACT.md:
        // D = 73.421 mm sphere, 400 K dry air film (cavity 448.15 K, food 351.85 K), u = 1.0..1.5 m/s.
        let geom = FoodGeometry::Sphere {
            radius_m: 0.036_710_5,
        };
        let split_1 =
            OvenFoodFaceSplit::from_liner_card(1.0, EMISSIVITY_WATER, "cookware-ss304", false, 1.0)
                .expect("split u=1");
        let split_15 =
            OvenFoodFaceSplit::from_liner_card(1.5, EMISSIVITY_WATER, "cookware-ss304", false, 1.0)
                .expect("split u=1.5");
        let split_ox =
            OvenFoodFaceSplit::from_liner_card(1.5, EMISSIVITY_WATER, "cookware-ss304", true, 1.0)
                .expect("split oxidized");
        let c1 = oven_food_face_coefficients(split_1, geom, 448.15, 351.85, 1.18, 1.0, 101_325.0)
            .expect("c1");
        let c15 = oven_food_face_coefficients(split_15, geom, 448.15, 351.85, 1.18, 1.0, 101_325.0)
            .expect("c15");
        let cox = oven_food_face_coefficients(split_ox, geom, 448.15, 351.85, 1.18, 1.0, 101_325.0)
            .expect("cox");
        assert!(
            (c1.h_conv_w_m2_k - 10.91).abs() < 0.15,
            "expected ~10.91 W/(m^2 K) at 1.0 m/s, got {:.3}",
            c1.h_conv_w_m2_k
        );
        assert!(
            (c15.h_conv_w_m2_k - 13.16).abs() < 0.15,
            "expected ~13.16 W/(m^2 K) at 1.5 m/s, got {:.3}",
            c15.h_conv_w_m2_k
        );
        assert!(
            c15.h_rad_w_m2_k > 2.0 && c15.h_rad_w_m2_k < 3.5,
            "clean SS304 h_rad expected ~2-3 W/(m^2 K), got {:.3}",
            c15.h_rad_w_m2_k
        );
        assert!(
            cox.h_rad_w_m2_k > 6.0 && cox.h_rad_w_m2_k < 8.5,
            "oxidized SS304 h_rad expected ~6-8 W/(m^2 K), got {:.3}",
            cox.h_rad_w_m2_k
        );
        // Convective film stays strictly invariant when only liner emissivity changes!
        assert_eq!(c15.h_conv_w_m2_k, cox.h_conv_w_m2_k);

        // Verify convective-only Chilton-Colburn mass transfer on FoodBody:
        // raising liner_emissivity increases sensible heat without changing h_mass_m_s.
        let test = potato_test(OvenMode::Convection, 40);
        let body = FoodBody::new(&test.food, test.food_t0_k, test.piece_kg * 40.0).expect("body");
        let mode_clean = body
            .resolved_face_mode(
                Surface::AirWithRadiation {
                    t_k: 448.15,
                    rh: 0.05,
                    h_conv_w_m2_k: c15.h_conv_w_m2_k,
                    h_rad_w_m2_k: c15.h_rad_w_m2_k,
                },
                101_325.0,
            )
            .expect("clean face");
        let mode_ox = body
            .resolved_face_mode(
                Surface::AirWithRadiation {
                    t_k: 448.15,
                    rh: 0.05,
                    h_conv_w_m2_k: cox.h_conv_w_m2_k,
                    h_rad_w_m2_k: cox.h_rad_w_m2_k,
                },
                101_325.0,
            )
            .expect("ox face");
        if let (
            fs_porous::FaceFluxMode::Convective {
                h_conv_w_m2_k: h_tot_clean,
                h_mass_m_s: hm_clean,
                ..
            },
            fs_porous::FaceFluxMode::Convective {
                h_conv_w_m2_k: h_tot_ox,
                h_mass_m_s: hm_ox,
                ..
            },
        ) = (mode_clean, mode_ox)
        {
            assert!(h_tot_ox > h_tot_clean + 3.0);
            assert_eq!(
                hm_clean, hm_ox,
                "mass transfer must derive from h_conv only"
            );
        } else {
            panic!("expected Convective face modes");
        }

        // End-to-end oven cook: faster fan and darker liner both shorten cook time while keeping
        // First-Law energy closure < 1e-9, and envelope_point marks split runs ungraded.
        let base = combi();
        assert_eq!(
            oven_envelope_point(&base, 12.0)
                .categories
                .get("mode")
                .map(String::as_str),
            Some("convection")
        );
        let slow_spec = OvenSpec {
            food_face_split: Some(split_1),
            ..base.clone()
        };
        assert_eq!(
            oven_envelope_point(&slow_spec, 12.0)
                .categories
                .get("mode")
                .map(String::as_str),
            Some("convection-split-ungraded")
        );
        let fast_fan_spec = OvenSpec {
            food_face_split: Some(
                OvenFoodFaceSplit::from_liner_card(
                    3.0,
                    EMISSIVITY_WATER,
                    "cookware-ss304",
                    false,
                    1.0,
                )
                .expect("fast fan"),
            ),
            ..base.clone()
        };
        let dark_liner_spec = OvenSpec {
            food_face_split: Some(
                OvenFoodFaceSplit::from_liner_card(
                    1.0,
                    EMISSIVITY_WATER,
                    "cookware-ss304",
                    true,
                    1.0,
                )
                .expect("dark liner"),
            ),
            ..base
        };
        let run_slow = with_cx(20_926, |cx| run_oven_cook(&slow_spec, &test, cx)).expect("slow");
        let run_fast =
            with_cx(20_926, |cx| run_oven_cook(&fast_fan_spec, &test, cx)).expect("fast");
        let run_dark =
            with_cx(20_926, |cx| run_oven_cook(&dark_liner_spec, &test, cx)).expect("dark");
        assert!(
            run_fast.cook_s < run_slow.cook_s,
            "faster fan must cook faster"
        );
        assert!(
            run_dark.cook_s < run_slow.cook_s,
            "darker liner must cook faster"
        );
        for r in [&run_slow, &run_fast, &run_dark] {
            assert!(
                r.energy_residual_rel < 1.0e-9,
                "energy residual {:e}",
                r.energy_residual_rel
            );
        }
    }

    // ----- kettles, dish boosters and heat lamps ------------------------------------------------

    /// A 40 gal electric kettle by its maker's sheet (AccuTemp ALLEC: 15 kW, a bowl 25.5 in
    /// across and 22.3 in deep, two thirds of it jacketed). Steel, jacket water and insulation
    /// are on no sheet: assumed.
    fn kettle() -> KettleSpec {
        KettleSpec {
            element_w: 15_000.0,
            diameter_m: 25.5 * 0.0254,
            depth_m: 22.3 * 0.0254,
            capacity_m3: 40.0 * 3.785_411_784e-3,
            jacket_height_m: 22.3 * 0.0254 * 2.0 / 3.0,
            metal_kg: 60.0,
            jacket_water_kg: 12.0,
            jacket_max_k: f_to_k(290.0),
            insulation_m: 0.038,
            insulation_w_m_k: 0.045,
            skin_emissivity: 0.3,
            lid: true,
            surface_card: "cookware-ss304".to_owned(),
            differential_k: 1.5,
        }
    }

    fn kettle_day(spec: &KettleSpec, setpoint_k: f64, day: &OperatingDay) -> DayTrace {
        let appliance = DayAppliance::Kettle {
            spec: spec.clone(),
            setpoint_k,
            room_rh: 0.5,
        };
        with_cx(61, |cx| run_day(&appliance, day, cx)).expect("kettle day")
    }

    fn batch(at_s: f64, for_s: f64, kg: f64, in_k: f64) -> WaterUse {
        WaterUse {
            at_s,
            for_s,
            kg,
            in_k,
        }
    }

    fn heat_up_s(trace: &DayTrace) -> Vec<f64> {
        trace
            .events
            .iter()
            .filter_map(|e| match *e {
                DayEvent::Recovered { recovery_s, .. } => Some(recovery_s),
                _ => None,
            })
            .collect()
    }

    /// A kettle's batch from 60 s until a minute before the day ends.
    fn one_batch(hours: f64, kg: f64, in_k: f64) -> OperatingDay {
        let h = hours * 3_600.0;
        OperatingDay {
            step_s: 10.0,
            water: vec![batch(60.0, h - 120.0, kg, in_k)],
            ..day(h)
        }
    }

    fn refusal(appliance: &DayAppliance, day: &OperatingDay) -> String {
        with_cx(64, |cx| run_day(appliance, day, cx)).expect_err("a refusal")
    }

    /// G0/G3: a lidded kettle's heat-up. The electricity is what the water took, what the steel
    /// and jacket hold and what the room got, to 0.1 %; the vessel carries water at a constant
    /// 4,200 J/(kg K), which IF97 puts 0.4 % too high from 15 to 74 C. The time is a little
    /// longer than the input alone allows; twice the water takes longer, but not twice as long.
    #[test]
    fn a_kettle_heats_its_water_in_the_time_its_input_allows() {
        let spec = kettle();
        let (cold_k, hot_k) = (288.15, f_to_k(165.0));
        let mut times = Vec::new();
        for kg in [68.0, 136.0] {
            let t = kettle_day(&spec, hot_k, &one_batch(2.0, kg, cold_k));
            let h = |k: f64| {
                water_liquid(101_325.0, k)
                    .expect("IF97")
                    .specific_enthalpy()
                    .value()
            };
            let out_k = t
                .events
                .iter()
                .find_map(|e| match *e {
                    DayEvent::LoadOut { core_k, .. } => Some(core_k),
                    _ => None,
                })
                .expect("emptied");
            let wall_j_k = spec.wall_j_k(101_325.0).expect("wall");
            // The kettle stands empty at the end, so the medium is its wall.
            let wall_end_k = *t.medium_k.last().expect("steps");
            let accounted_kwh = |water_j_kg: f64| {
                (kg * water_j_kg + wall_j_k * (wall_end_k - 297.0)) / 3.6e6 + t.totals.room_heat_kwh
            };
            let by_vessel = accounted_kwh(4_200.0 * (out_k - cold_k)) / t.totals.electric_kwh;
            let by_if97 = accounted_kwh(h(out_k) - h(cold_k)) / t.totals.electric_kwh;
            let least_s =
                (kg * (h(hot_k) - h(cold_k)) + wall_j_k * (hot_k - 297.0)) / spec.element_w;
            let took = heat_up_s(&t);
            println!(
                "kettle kg={kg} heat_up_s={took:?} least_s={least_s:.0} electric_kwh={:.4} \
                 accounted={by_vessel:.6} by_if97={by_if97:.6} residual={:.1e}",
                t.totals.electric_kwh, t.totals.energy_residual_rel
            );
            assert_eq!(took.len(), 1, "{:?}", t.events);
            assert!(
                took[0] > 0.98 * least_s && took[0] < 1.10 * least_s,
                "{took:?} s against at least {least_s} s"
            );
            assert!((by_vessel - 1.0).abs() < 1.0e-3, "{by_vessel}");
            assert!((by_if97 - 1.0).abs() < 5.0e-3, "{by_if97}");
            assert!(t.totals.energy_residual_rel < 1.0e-9);
            assert_eq!(t.totals.boiled_off_kg, 0.0, "a shut lid below the boil");
            times.push(took[0]);
        }
        assert!(
            times[1] > times[0] && times[1] < 2.0 * times[0],
            "{times:?}"
        );
    }

    /// G3: an open kettle's surface gives off water long before the boil, costs far more to hold
    /// than a lidded one, and can still boil; a shallow batch stays between its fill and the
    /// boil at every step, and one left on runs dry with an error, not a number.
    #[test]
    fn an_open_kettle_evaporates_boils_and_runs_dry() {
        let hot_k = f_to_k(165.0);
        let open = KettleSpec {
            lid: false,
            ..kettle()
        };
        let d = one_batch(3.0, 136.0, 288.15);
        let hold = |t: &DayTrace| t.mean_over(&t.room_heat_w, 7_200.0, 10_700.0);
        let (lidded, bare) = (
            kettle_day(&kettle(), hot_k, &d),
            kettle_day(&open, hot_k, &d),
        );
        println!(
            "kettle hold at 165 F: lid {:.0} W, open {:.0} W, {:.2} kg/h evaporated",
            hold(&lidded),
            hold(&bare),
            bare.mean_over(&bare.vapour_kg_s, 7_200.0, 10_700.0) * 3_600.0
        );
        assert!(hold(&bare) > 3.0 * hold(&lidded));
        assert!(bare.totals.energy_residual_rel < 1.0e-9);

        let t_boil_k = boiling_k(101_325.0).expect("boil");
        let boil = kettle_day(&open, t_boil_k, &d);
        assert_eq!(heat_up_s(&boil).len(), 1, "it comes to the boil");
        assert!(boil.totals.boiled_off_kg > 3.0 * bare.totals.boiled_off_kg);

        let shallow = one_batch(0.4, 5.0, 288.15);
        let t = kettle_day(&open, t_boil_k, &shallow);
        let wet = |k: usize| (60.0..1_380.0).contains(&t.t_s[k]);
        for k in (0..t.t_s.len()).filter(|&k| wet(k)) {
            assert!(
                (288.1..=t_boil_k + 0.1).contains(&t.medium_k[k]),
                "{} K at {} s",
                t.medium_k[k],
                t.t_s[k]
            );
        }
        let e = refusal(
            &DayAppliance::Kettle {
                spec: open,
                setpoint_k: t_boil_k,
                room_rh: 0.5,
            },
            &one_batch(3.0, 5.0, 288.15),
        );
        assert!(e.contains("boiled dry"), "{e}");
    }

    #[test]
    fn a_kettle_refuses_what_it_cannot_do() {
        let run = |spec: KettleSpec, setpoint_k: f64, d: &OperatingDay| {
            refusal(
                &DayAppliance::Kettle {
                    spec,
                    setpoint_k,
                    room_rh: 0.5,
                },
                d,
            )
        };
        let d = one_batch(1.0, 100.0, 288.15);
        let hot_k = f_to_k(165.0);
        // Nonstick is kept under 260 C, whatever heats it.
        let ptfe = |jacket_max_k: f64| KettleSpec {
            surface_card: "cookware-ptfe-nonstick".to_owned(),
            jacket_max_k,
            ..kettle()
        };
        let e = run(ptfe(534.0), hot_k, &d);
        assert!(e.contains("ptfe") && e.contains("260 C"), "{e}");
        ptfe(533.0).validate().expect("a jacket under 260 C");
        let e = run(kettle(), 380.0, &d);
        assert!(e.contains("above the boil"), "{e}");
        let e = run(kettle(), hot_k, &one_batch(1.0, 160.0, 288.15));
        assert!(e.contains("overfills"), "{e}");
        let big = KettleSpec {
            capacity_m3: 0.2,
            ..kettle()
        };
        assert!(run(big, hot_k, &d).contains("does not fit"));
        let mut overlap = d.clone();
        overlap.water.push(batch(120.0, 60.0, 10.0, 288.15));
        assert!(run(kettle(), hot_k, &overlap).contains("must follow"));
        let mut fed = d.clone();
        fed.loads = vec![patty_load(1, 60.0)];
        assert!(run(kettle(), hot_k, &fed).contains("no food loads"));
        // And nothing else takes water.
        let e = refusal(&cabinet_day_appliance(None), &d);
        assert!(e.contains("kettle's or a dish booster's"), "{e}");
    }

    fn booster(element_w: f64, tank_kg: f64) -> DayAppliance {
        DayAppliance::Booster {
            spec: BoosterSpec {
                element_w,
                tank_kg,
                standing_w_k: 3.8,
                differential_k: 4.0 * 5.0 / 9.0,
            },
            setpoint_k: f_to_k(188.0),
        }
    }

    /// With the power and room loss off, a mixed tank's excess temperature over
    /// supply falls exponentially with the mass drawn. The draw gets its integral.
    #[test]
    fn a_booster_delivers_the_draw_mean_even_when_the_tank_turns_over_twice() {
        let mut appliance = booster(36_000.0, 20.0);
        let DayAppliance::Booster { spec, .. } = &mut appliance else {
            unreachable!()
        };
        spec.standing_w_k = 0.0;
        spec.differential_k = 0.5;
        let d = OperatingDay {
            on: Vec::new(),
            step_s: 3.0,
            water: vec![batch(0.25, 1.0, 50.0, 284.0)],
            ..day(6.0)
        };
        let t = with_cx(62, |cx| run_day(&appliance, &d, cx)).expect("unpowered draw");
        let fraction = det::exp(-50.0 / 20.0);
        let expected_k = 284.0 + (d.room_k - 284.0) * fraction;
        let mean_k = 284.0 + (d.room_k - 284.0) * (1.0 - fraction) * 20.0 / 50.0;
        let out_k = t
            .events
            .iter()
            .find_map(|event| match *event {
                DayEvent::LoadOut { core_k, .. } => Some(core_k),
                _ => None,
            })
            .expect("one rinse");
        assert!((out_k - mean_k).abs() < 0.001, "{out_k} vs {mean_k}");
        assert!((t.medium_k.last().unwrap() - expected_k).abs() < 0.001);
        assert_eq!(t.totals.electric_kwh, 0.0);
        assert_eq!(t.totals.room_heat_kwh, 0.0);
        assert!((t.totals.food_kwh * 3.6e6 - 50.0 * 4184.0 * (out_k - 284.0)).abs() < 1.0e-5);
    }

    /// G2: the flow a booster keeps up with, against its maker's recovery ratings (Hatco
    /// Compact, 6 gal; the ratings read as calculated, not measured). Drawn harder than its
    /// element can follow, the tank settles where the element carries the flow; that heat over
    /// the rated rise is the flow it sustains.
    #[test]
    fn a_booster_recovers_as_its_maker_rates_it() {
        const GAL_KG: f64 = 3.785_411_784 * 0.9905; // at 110 F
        for (kw, rated_40_f, rated_70_f) in [
            (12.0, 120.0, 69.0),
            (15.0, 151.0, 86.0),
            (39.0, 391.0, 224.0),
            (45.0, 452.0, 258.0),
        ] {
            for (rise_f, rated_gal_h) in [(40.0, rated_40_f), (70.0, rated_70_f)] {
                let in_k = f_to_k(188.0 - rise_f);
                let kg_h = 1.5 * rated_gal_h * GAL_KG;
                let d = OperatingDay {
                    step_s: 10.0,
                    water: vec![batch(1_200.0, 2_400.0, kg_h * 2_400.0 / 3_600.0, in_k)],
                    ..day(3_600.0)
                };
                let t = with_cx(62, |cx| run_day(&booster(kw * 1.0e3, 6.0 * GAL_KG), &d, cx))
                    .expect("booster day");
                let out_k = *t.medium_k.last().expect("steps");
                let sustained = kg_h * (out_k - in_k) / (rise_f * 5.0 / 9.0) / GAL_KG;
                println!(
                    "booster kw={kw} rise_f={rise_f} rated_gal_h={rated_gal_h} \
                     sustained_gal_h={sustained:.1} ratio={:.3} residual={:.1e}",
                    sustained / rated_gal_h,
                    t.totals.energy_residual_rel
                );
                assert!((sustained / rated_gal_h - 1.0).abs() < 0.04, "{sustained}");
                assert!(t.totals.energy_residual_rel < 1.0e-9);
            }
        }
    }

    /// G3: 40 racks an hour of 5.11 L rinsed over 12 s from a 110 F supply (the case of
    /// `kitchen_wave1_oracles` 8A): 36 kW keeps every rinse at the 180 F a hot-water machine
    /// needs, 9 kW does not; more flow leaves the water colder.
    #[test]
    fn a_booster_too_small_for_its_racks_shows_in_the_rinse() {
        let coldest = |element_w: f64, litres: f64| {
            let d = OperatingDay {
                step_s: 10.0,
                water: (0..40)
                    .map(|i| {
                        batch(
                            3_600.0 + 90.0 * f64::from(i),
                            12.0,
                            litres * 0.970,
                            f_to_k(110.0),
                        )
                    })
                    .collect(),
                ..day(7_200.0)
            };
            let t = with_cx(62, |cx| run_day(&booster(element_w, 36.7), &d, cx)).expect("day");
            assert!(t.totals.energy_residual_rel < 1.0e-9);
            let outs: Vec<f64> = t
                .events
                .iter()
                .filter_map(|e| match *e {
                    DayEvent::LoadOut { core_k, .. } => Some(core_k),
                    _ => None,
                })
                .collect();
            assert_eq!(outs.len(), 40);
            k_to_f(outs.into_iter().fold(f64::MAX, f64::min))
        };
        let (large, small, busier) = (
            coldest(36_000.0, 5.11),
            coldest(9_000.0, 5.11),
            coldest(9_000.0, 7.0),
        );
        println!(
            "booster coldest rinse: 36 kW {large:.1} F, 9 kW {small:.1} F, busier {busier:.1} F"
        );
        assert!(large >= 180.0 && small < 180.0 && busier < small);
    }

    fn strip_lamp(element_w: f64) -> StripLampSpec {
        StripLampSpec {
            element_w,
            element_diameter_m: 0.0085,
            element_length_m: 0.91,
            element_emissivity: 0.9,
            reflector_absorptivity: 0.1,
            width_m: 0.35,
            length_m: 0.91,
            height_m: 0.35,
            shelf_sheet_m: 1.2e-3,
        }
    }

    /// Six plated portions, 2 cm deep, under `spec` from 1:00 to 1:20, and what became of them.
    fn plated(spec: StripLampSpec, setting: f64) -> (DayTrace, f64, f64) {
        let mut food = patty_test(0, 1).food;
        food.geometry = FoodGeometry::Slab {
            thickness_m: 0.02,
            area_m2: 0.012,
            both_faces: false,
        };
        let d = OperatingDay {
            step_s: 5.0,
            settings: vec![(0.0, setting)],
            loads: vec![FoodLoad {
                at_s: 3_600.0,
                duration_s: 1_200.0,
                basket: 0,
                food,
                mass_kg: 0.75,
                t0_k: f_to_k(165.0),
            }],
            ..day(5_400.0)
        };
        let lamp = DayAppliance::HeatLamp { spec, room_rh: 0.5 };
        let t = with_cx(63, |cx| run_day(&lamp, &d, cx)).expect("lamp day");
        let (core_k, dried) = t
            .events
            .iter()
            .find_map(|e| match *e {
                DayEvent::LoadOut {
                    core_k,
                    water_loss_fraction,
                    ..
                } => Some((core_k, water_loss_fraction)),
                _ => None,
            })
            .expect("taken off");
        (t, core_k, dried)
    }

    /// G0/G3: food under a lamp stays hotter than under a dark one, and hotter still under a
    /// lower or a stronger one, but it dries faster; every watt is in the food, the shelf or
    /// the room.
    #[test]
    fn a_strip_lamp_keeps_food_hot_and_dries_it() {
        let (dark_day, dark_k, dark_dry) = plated(strip_lamp(800.0), 0.0);
        let (lit_day, lit_k, lit_dry) = plated(strip_lamp(800.0), 1.0);
        let low = StripLampSpec {
            height_m: 0.2,
            ..strip_lamp(800.0)
        };
        let (_, low_k, _) = plated(low, 1.0);
        let (_, strong_k, strong_dry) = plated(strip_lamp(1_400.0), 1.0);
        println!(
            "lamp centre after 20 min [F]: dark {:.1}, 800 W {:.1}, lower {:.1}, 1400 W {:.1}; \
             water lost {dark_dry:.4} {lit_dry:.4} {strong_dry:.4}; element {:.0} K",
            k_to_f(dark_k),
            k_to_f(lit_k),
            k_to_f(low_k),
            k_to_f(strong_k),
            lit_day.medium_k[60]
        );
        assert!(dark_k < lit_k && lit_k < low_k && lit_k < strong_k);
        assert!(dark_dry < lit_dry && lit_dry < strong_dry);
        assert_eq!(dark_day.totals.electric_kwh, 0.0);
        // Before the food goes on, over a shelf that is warm, the room gets all the input.
        let k = lit_day
            .t_s
            .iter()
            .position(|&t| t >= 3_595.0)
            .expect("a step");
        let to_room = lit_day.plume_w[k] + lit_day.radiant_w[k];
        assert!((to_room / 800.0 - 1.0).abs() < 0.01, "{to_room} W of 800");
        assert!(lit_day.totals.energy_residual_rel < 1.0e-9);
    }

    /// G2: the metal-sheath row of ASHRAE's infrared heater table (HVAC Systems and Equipment
    /// 2020, ch. 16, table 2: 60 W/in on a 0.5 in rod, its sheath at 1550 F, 0.58 of the input
    /// radiated), typical characteristics and not a record of one lamp. Nothing here is fitted
    /// to it: with an oxidised sheath's emissivity the model runs about a tenth too cool and
    /// radiates more of its input. The bounds hold those errors where they are.
    #[test]
    fn a_metal_sheath_runs_cooler_and_radiates_more_than_ashraes_typical_one() {
        let length_m = 36.0 * 0.0254;
        let spec = StripLampSpec {
            element_w: 60.0 * 36.0,
            element_diameter_m: 0.5 * 0.0254,
            element_length_m: length_m,
            width_m: 0.15,
            length_m,
            ..strip_lamp(1.0)
        };
        let (t, ..) = plated(spec, 1.0);
        let ratio = t.medium_k[60] / f_to_k(1_550.0);
        let radiated = t.radiant_w[60] / t.electric_w[60];
        println!(
            "lamp sheath: {:.0} K, {ratio:.3} of ASHRAE's; radiated {radiated:.3}",
            t.medium_k[60]
        );
        assert!((0.85..0.95).contains(&ratio), "{ratio}");
        assert!((0.58..0.85).contains(&radiated), "{radiated}");
    }

    #[test]
    fn a_strip_lamp_refuses_what_it_cannot_do() {
        let lamp = |spec: StripLampSpec| DayAppliance::HeatLamp { spec, room_rh: 0.5 };
        let crowded = StripLampSpec {
            element_length_m: 60.0,
            ..strip_lamp(800.0)
        };
        assert!(refusal(&lamp(crowded), &day(60.0)).contains("more surface"));
        let mut two_sided = patty_load(1, 30.0);
        two_sided.at_s = 0.0;
        two_sided.food.geometry = FoodGeometry::Slab {
            thickness_m: 0.01,
            area_m2: 0.012,
            both_faces: true,
        };
        let e = refusal(
            &lamp(strip_lamp(800.0)),
            &OperatingDay {
                loads: vec![two_sided.clone()],
                ..day(60.0)
            },
        );
        assert!(e.contains("one-sided slab"), "{e}");
        let mut heaped = two_sided;
        heaped.food.geometry = FoodGeometry::Slab {
            thickness_m: 0.01,
            area_m2: 0.012,
            both_faces: false,
        };
        heaped.mass_kg = 20.0;
        let e = refusal(
            &lamp(strip_lamp(800.0)),
            &OperatingDay {
                loads: vec![heaped],
                ..day(60.0)
            },
        );
        assert!(e.contains("covers"), "{e}");
        let held = OperatingDay {
            setpoints: vec![(0.0, 350.0)],
            ..day(60.0)
        };
        assert!(refusal(&lamp(strip_lamp(800.0)), &held).contains("no thermostat"));
    }

    /// A food of `card` as `both_faces` slabs `thickness_m` deep, a face of `area_m2`.
    fn slabs(
        card: &str,
        family: crate::kitchen_food::ClosureFamily,
        thickness_m: f64,
        area_m2: f64,
    ) -> FoodSpec {
        let tsv = match card {
            "cod-atlantic-fillet" => {
                include_str!(
                    "../../../data/matdb/kitchen-v1/foods/cod-atlantic-fillet/constitutive.tsv"
                )
            }
            "bread-white-crumb" => {
                include_str!(
                    "../../../data/matdb/kitchen-v1/foods/bread-white-crumb/constitutive.tsv"
                )
            }
            other => panic!("no card {other}"),
        };
        FoodSpec {
            card: crate::kitchen_food::FoodCard::parse(card, tsv).expect("card"),
            family,
            geometry: FoodGeometry::Slab {
                thickness_m,
                area_m2,
                both_faces: true,
            },
            n_cells: 20,
        }
    }

    /// A 12 qt polycarbonate tub (Rubbermaid's, 10.5 by 11.3 by 7.75 in) with 8 kg of water. Its
    /// wall is taken as 3 mm; tub and circulator as 2 kJ/K.
    fn bath(element_w: f64, open_share: f64) -> WaterBathSpec {
        WaterBathSpec {
            element_w,
            tub_m: [10.5 * 0.0254, 11.3 * 0.0254, 7.75 * 0.0254],
            water_kg: 8.0,
            wall_m: 0.003,
            wall_w_m_k: 0.2,
            skin_emissivity: 0.9,
            tub_j_k: 2_000.0,
            open_share,
        }
    }

    fn bath_day(spec: &WaterBathSpec, setpoint_k: f64, d: &OperatingDay) -> DayTrace {
        let bath = DayAppliance::WaterBath {
            spec: spec.clone(),
            setpoint_k,
            room_rh: 0.4,
        };
        with_cx(76, |cx| run_day(&bath, d, cx)).expect("bath day")
    }

    /// Mean electricity between two times [W].
    fn mean_w(t: &DayTrace, from_s: f64, to_s: f64) -> f64 {
        t.mean_over(&t.electric_w, from_s, to_s)
    }

    fn through_s(t: &DayTrace) -> Option<f64> {
        t.events.iter().find_map(|e| match *e {
            DayEvent::Through { after_s, .. } => Some(after_s),
            _ => None,
        })
    }

    /// Fish `thickness_m` thick in a bath at 55 C, in at 4 C one hour after switch-on, for `for_s`.
    fn fish_in_bath(thickness_m: f64, mass_kg: f64, for_s: f64) -> DayTrace {
        let d = OperatingDay {
            step_s: 10.0,
            loads: vec![FoodLoad {
                at_s: 3_600.0,
                duration_s: for_s,
                basket: 0,
                food: slabs(
                    "cod-atlantic-fillet",
                    crate::kitchen_food::ClosureFamily::Muscle,
                    thickness_m,
                    0.015,
                ),
                mass_kg,
                t0_k: 277.15,
            }],
            ..day(3_600.0 + for_s + 60.0)
        };
        bath_day(&bath(1_100.0, 0.0), 328.15, &d)
    }

    /// G2: a 12 qt tub of 8 L at 165 F in a room at 75 F, measured over 24 h
    /// (amazingfoodmadeeasy.com, sous vide sleeve and power test): 0.79 kWh by the second hour
    /// and 4.66 by the 24th under a lid, 0.84 and 5.12 under floating balls, so 176 and 194.5 W
    /// between. The heater's input is taken from its first 45 min; the tub's size from its
    /// catalogue; balls are taken to leave open what a hexagonal packing does, 9.3 %. Nothing is
    /// fitted to the watts: the model draws an eighth and a twelfth too few. It leaves out the
    /// circulator's own losses and the heat into the counter.
    #[test]
    fn a_water_bath_draws_about_a_tenth_less_than_one_was_measured_to() {
        let held_w = |open_share: f64, hours: f64| {
            let d = OperatingDay {
                step_s: 60.0,
                room_k: f_to_k(75.0),
                ..day(3_600.0 * hours)
            };
            let t = bath_day(&bath(741.0, open_share), f_to_k(165.0), &d);
            assert!(t.totals.energy_residual_rel < 1.0e-9);
            let hottest = t.medium_k.iter().copied().fold(0.0, f64::max);
            assert!(hottest < f_to_k(165.0) + 1.0e-6, "{hottest} K");
            (mean_w(&t, 7_200.0, 3_600.0 * hours), t.totals)
        };
        let ((lid_w, lid), (balls_w, balls)) = (held_w(0.0, 24.0), held_w(0.093, 24.0));
        let (open_w, _) = held_w(1.0, 4.0);
        println!(
            "case=bath lid_w={lid_w:.1} balls_w={balls_w:.1} open_w={open_w:.0} lid_kwh={:.2} \
             balls_kwh={:.2} balls_lost_kg={:.2}",
            lid.electric_kwh, balls.electric_kwh, balls.boiled_off_kg
        );
        assert!((0.83..0.93).contains(&(lid_w / 176.0)), "{lid_w} W");
        assert!((0.87..0.97).contains(&(balls_w / 194.5)), "{balls_w} W");
        // What the balls let out over a lid is their open share of what no cover lets out.
        let share = (balls_w - lid_w) / (open_w - lid_w);
        assert!((share / 0.093 - 1.0).abs() < 0.1, "{share}");
        assert!(lid.boiled_off_kg == 0.0);
        // What the meter gave and the room did not get is in the water and its tub.
        let kept = (lid.electric_kwh - lid.room_heat_kwh) * 3.6e6;
        let warmed = (8.0 * 4_185.0 + 2_000.0) * (f_to_k(165.0) - f_to_k(75.0));
        assert!((kept / warmed - 1.0).abs() < 0.01, "{kept} J of {warmed}");
    }

    /// G2: the middle of a 27 mm piece of mahi-mahi in a bath at 55 C, read off the measured dots
    /// of Baldwin's figure A.1 (douglasbaldwin.com/sous-vide.html). Computed for a wide slab of
    /// cod, whose edges bring it nothing: 7 K behind after 10 min and 4 K after 25. G0/G3: the
    /// middle never passes the bath, a thicker piece takes longer, and four times the fish pulls
    /// the bath down further.
    #[test]
    fn fish_in_a_bath_warms_slower_than_measured_and_never_past_the_bath() {
        for (minutes, measured_c) in [(5.0, 20.2), (10.0, 36.4), (15.0, 45.0), (25.0, 52.0)] {
            let core_c = taken_out(&fish_in_bath(0.027, 0.3, 60.0 * minutes)).0 - 273.15;
            println!("case=bath-fish min={minutes} core_c={core_c:.1} measured_c={measured_c}");
            assert!((-9.0..0.0).contains(&(core_c - measured_c)), "{core_c} C");
        }
        let long = |thickness_m, mass_kg| {
            let t = fish_in_bath(thickness_m, mass_kg, 21_600.0);
            assert!(t.totals.energy_residual_rel < 1.0e-9);
            let core_k = taken_out(&t).0;
            assert!(core_k > 327.65 && core_k < 328.15 + 1.0e-6, "{core_k} K");
            let low = t.t_s.iter().zip(&t.medium_k).filter(|(s, _)| **s > 3_600.0);
            let low_k = low.map(|(_, k)| *k).fold(f64::INFINITY, f64::min);
            (through_s(&t).expect("comes through") / 60.0, low_k)
        };
        let (one, more, thick) = (long(0.027, 0.3), long(0.027, 1.2), long(0.054, 0.3));
        println!("case=bath-through one={one:?} four_times={more:?} twice_as_thick={thick:?}");
        assert!(more.0 >= one.0 && more.1 < one.1);
        assert!((3.0..4.2).contains(&(thick.0 / one.0)));
    }

    /// Centre temperature and share of its water lost of the first load to come out.
    fn taken_out(t: &DayTrace) -> (f64, f64) {
        t.events
            .iter()
            .find_map(|e| match *e {
                DayEvent::LoadOut {
                    core_k,
                    water_loss_fraction,
                    ..
                } => Some((core_k, water_loss_fraction)),
                _ => None,
            })
            .expect("a load came out")
    }

    /// A pop-up toaster for two slices, 900 W of nichrome ribbon on mica.
    fn popup() -> ToasterSpec {
        ToasterSpec {
            element_w: 900.0,
            slices: 2,
            plane_m: [0.12, 0.12],
            gap_m: 0.02,
            element_diameter_m: 7.0e-4,
            element_length_m: 10.0,
            element_emissivity: 0.9,
            reflector_absorptivity: 0.3,
            case_kg: 1.0,
            case_m2: 0.2,
            case_emissivity: 0.3,
            always_on: false,
        }
    }

    /// Slices of 28 g with faces of 100 cm2, as thick as the card's density makes them.
    fn toast(spec: &ToasterSpec, slices: f64, at_s: f64, for_s: f64, horizon_s: f64) -> DayTrace {
        let bread = slabs(
            "bread-white-crumb",
            crate::kitchen_food::ClosureFamily::Dough,
            0.028 / (252.88 * 0.01),
            0.01,
        );
        let d = OperatingDay {
            step_s: 2.0,
            loads: vec![FoodLoad {
                at_s,
                duration_s: for_s,
                basket: 0,
                food: bread,
                mass_kg: 0.028 * slices,
                t0_k: 294.0,
            }],
            ..day(horizon_s)
        };
        let toaster = DayAppliance::Toaster {
            spec: spec.clone(),
            room_rh: 0.4,
        };
        with_cx(77, |cx| run_day(&toaster, &d, cx)).expect("toaster day")
    }

    /// Nine toasters browned the same bread to one colour for 12.3 to 16.0 % of its weight, 14.3 %
    /// on average, in "1-2 minutes" (US patent 6,267,044; neither their input nor the slices'
    /// weight is given, so this grades nothing). Here 900 W on two slices take about 3.8 min to
    /// that. G0/G3: more input or a second free slot dries a slice further; the energy is in the
    /// bread, its vapour and, once the case is cold again, the room.
    #[test]
    fn a_toaster_dries_its_slices_and_warms_the_room_with_the_rest() {
        let lost = |spec: &ToasterSpec, slices: f64, for_s: f64, until_cold: bool| {
            let ends_s = if until_cold { 14_400.0 } else { for_s + 30.0 };
            let t = toast(spec, slices, 10.0, for_s, ends_s);
            let tot = t.totals;
            assert!(tot.energy_residual_rel < 1.0e-9);
            let out = tot.food_kwh + tot.room_heat_kwh - tot.food_water_out_kg * 2.257e6 / 3.6e6;
            let missing = 1.0 - out / tot.electric_kwh;
            assert!(!until_cold || missing.abs() < 0.01, "{missing}");
            100.0 * taken_out(&t).1 * 0.365
        };
        let strong = ToasterSpec {
            element_w: 1_200.0,
            ..popup()
        };
        let short = lost(&popup(), 2.0, 120.0, true);
        let long = lost(&popup(), 2.0, 180.0, false);
        let alone = lost(&popup(), 1.0, 120.0, false);
        let hot = lost(&strong, 2.0, 120.0, false);
        println!(
            "case=toast lost_pct 2min={short:.1} 3min={long:.1} alone={alone:.1} 1200W={hot:.1}"
        );
        assert!((5.5..7.0).contains(&short) && (9.7..12.0).contains(&long));
        assert!(alone > short && hot > short);
    }

    /// The fryer of Teruel et al. (Journal of Food Science 80, 2015): 1,300 W. Its size and
    /// weight are not given there; these are typical of one basket.
    fn air_fryer() -> AirFryerSpec {
        AirFryerSpec {
            element_w: 1_300.0,
            cavity_m: [0.22, 0.22, 0.2],
            metal_kg: 1.5,
            insulation_m: 0.01,
            insulation_w_m_k: 0.05,
            vent_m3_s: 1.0e-3,
            food_h_w_m2_k: 70.0,
            differential_k: 5.0,
        }
    }

    /// Potato strips 9 by 9 mm, as rods with the same surface for their volume, in at 20 C.
    fn fries(spec: &AirFryerSpec, mass_kg: f64, for_s: f64, step_s: f64) -> DayTrace {
        let mut load = patty_load(1, for_s);
        load.food = FoodSpec {
            card: crate::kitchen_food::FoodCard::parse(
                "potato-russet-fry-cut",
                include_str!(
                    "../../../data/matdb/kitchen-v1/foods/potato-russet-fry-cut/constitutive.tsv"
                ),
            )
            .expect("card"),
            family: crate::kitchen_food::ClosureFamily::PlantTissue,
            geometry: FoodGeometry::Cylinder {
                radius_m: 0.0045,
                length_m: 0.03,
            },
            n_cells: 20,
        };
        load.at_s = 600.0;
        load.mass_kg = mass_kg;
        load.t0_k = 293.15;
        let d = OperatingDay {
            step_s,
            loads: vec![load],
            ..day(600.0 + for_s + 60.0)
        };
        let fryer = DayAppliance::AirFryer {
            spec: spec.clone(),
            setpoint_k: 453.15,
            room_rh: 0.4,
        };
        with_cx(78, |cx| run_day(&fryer, &d, cx)).expect("air fryer day")
    }

    /// G2: potato strips 9 by 9 by 30 mm in a 1,300 W air fryer at 180 C (Teruel and others 2015;
    /// how much they put in is not stated): about 91 C in the middle after 3 min, boiling from about
    /// 5.5, and 65, 44, 39 and 21 % of the first water left after 3, 6, 12 and 21 min. Nothing is
    /// fitted, and it misses (frankensim-bzueu): the middle stays near 70 C, the strips dry too
    /// slowly at first and too far by the end. The bounds hold those errors where they are. A
    /// quarter of the assumed vent flow does not bring the middle to the boil. G0/G3: the energy
    /// closes, and five times the food keeps more of its water.
    #[test]
    fn air_fried_potato_keeps_too_cool_a_middle_and_dries_too_far() {
        let run = |spec: &AirFryerSpec, kg: f64, minutes: f64| {
            let t = fries(spec, kg, 60.0 * minutes, 10.0);
            assert!(t.totals.energy_residual_rel < 1.0e-9);
            let (core_k, lost) = taken_out(&t);
            (core_k - 273.15, 1.0 - lost)
        };
        let measured = [
            (3.0, 91.0, 0.65, 0.04..0.18),
            (6.0, 100.0, 0.44, 0.04..0.18),
            (12.0, 100.0, 0.39, -0.23..-0.09),
            (21.0, 100.0, 0.21, -0.23..-0.09),
        ];
        for (minutes, core_c, left, miss) in measured {
            let (core, kept) = run(&air_fryer(), 0.1, minutes);
            println!(
                "case=air-fries min={minutes} core_c={core:.0} measured_c={core_c} \
                 water_left={kept:.2} measured_left={left}"
            );
            assert!((-36.0..-18.0).contains(&(core - core_c)), "{core} C");
            assert!(miss.contains(&(kept - left)), "{kept} of the water");
        }
        let tight = AirFryerSpec {
            vent_m3_s: 2.5e-4,
            ..air_fryer()
        };
        assert!(run(&tight, 0.1, 6.0).0 < 90.0);
        assert!(run(&air_fryer(), 0.5, 12.0).1 > run(&air_fryer(), 0.1, 12.0).1);
    }

    /// A 1,000 W microwave oven's day: `load` in for `for_s`, in an oven of `output_w`.
    fn microwaved(spec: &MicrowaveOvenSpec, load: FoodLoad, setting: f64) -> DayTrace {
        let d = OperatingDay {
            step_s: 2.0,
            room_k: 293.15,
            settings: vec![(0.0, setting)],
            loads: vec![load],
            ..day(600.0)
        };
        let oven = DayAppliance::Microwave {
            spec: spec.clone(),
            room_rh: 0.4,
        };
        with_cx(41, |cx| run_day(&oven, &d, cx)).expect("microwave day")
    }

    fn mash(for_s: f64) -> FoodLoad {
        let (_, text) = crate::kitchen_food::find_food_card(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")),
            "potato-yukon-gold",
        )
        .expect("potato card");
        FoodLoad {
            at_s: 0.0,
            duration_s: for_s,
            basket: 0,
            food: FoodSpec {
                card: crate::kitchen_food::FoodCard::parse("potato-yukon-gold", &text)
                    .expect("potato"),
                family: crate::kitchen_food::ClosureFamily::PlantTissue,
                geometry: FoodGeometry::Slab {
                    thickness_m: 0.020,
                    area_m2: 0.014,
                    both_faces: false,
                },
                n_cells: 20,
            },
            mass_kg: 0.3,
            t0_k: 278.15,
        }
    }

    /// Output a litre would take in an oven of `cavity_m` where 300 g of water in a 77 mm beaker
    /// took `water_300g_w`.
    fn rated_from_300_g(cavity_m: [f64; 3], water_300g_w: f64) -> f64 {
        let oven = ReverberantOven::try_new(MICROWAVE_2450_MHZ_HZ, cavity_m, MICROWAVE_WALL_OHM_M)
            .expect("cavity");
        let cold = food_dielectric(1.0, 0.0, 273.15, 288.15).expect("water");
        let lit = PI * 0.077 * 0.077 / 4.0 + 4.0 * 3.0e-4 / 0.077;
        let small = body_absorption_m2(MICROWAVE_2450_MHZ_HZ, cold, lit, 3.0e-4).expect("300 g");
        let litre =
            fs_em::reverberant_oven::litre_test_load_m2(MICROWAVE_2450_MHZ_HZ, 0.0).expect("litre");
        water_300g_w / oven.load_share(small) * oven.load_share(litre)
    }

    /// The data sheet of a 1,000 W counter oven (Amana RCS10DSE).
    fn counter_microwave() -> MicrowaveOvenSpec {
        MicrowaveOvenSpec {
            output_w: 1_000.0,
            input_w: 1_500.0,
            cavity_m: [0.368, 0.216, 0.381],
            underside_share: 0.0,
        }
    }

    fn heated(t: &DayTrace) -> (f64, Option<f64>, Option<f64>, f64) {
        t.events
            .iter()
            .find_map(|e| match *e {
                DayEvent::Heated {
                    mean_k,
                    coldest_k,
                    hottest_k,
                    absorbed_j,
                    ..
                } => Some((mean_k, coldest_k, hottest_k, absorbed_j)),
                _ => None,
            })
            .expect("a load came out")
    }

    /// Before anything boils, twice the output warms a tray twice as fast, whether it comes from
    /// a stronger oven or from the power level.
    #[test]
    fn twice_the_microwave_power_warms_a_tray_twice_as_fast() {
        let run = |output_w: f64, setting: f64| {
            let spec = MicrowaveOvenSpec {
                output_w,
                ..counter_microwave()
            };
            let t = microwaved(&spec, mash(20.0), setting);
            assert!(t.totals.energy_residual_rel < 1.0e-9);
            let (mean_k, cold, hot, absorbed_j) = heated(&t);
            println!(
                "case=mw-power {output_w} x {setting}: {mean_k} {cold:?} {hot:?} {absorbed_j}"
            );
            assert!(hot.expect("a wide tray") < 370.0, "nothing boils yet");
            (mean_k - 278.15, absorbed_j)
        };
        let (full, half, level) = (run(1_000.0, 1.0), run(500.0, 1.0), run(1_000.0, 0.5));
        for low in [half, level] {
            assert!(
                (full.0 / low.0 - 2.0).abs() < 0.08,
                "{} K, {} K",
                full.0,
                low.0
            );
            assert!(
                (full.1 / low.1 - 2.0).abs() < 0.04,
                "{} J, {} J",
                full.1,
                low.1
            );
        }
    }

    /// A bowl is heated evenly: its spots are not claimed, and its mean rise and the water it
    /// boiled off account for the microwaves it took (3,675 J/(kg K) from its water and solids).
    #[test]
    fn a_bowl_in_the_microwave_has_a_mean_and_no_spots() {
        let mut load = mash(60.0);
        load.food.geometry = FoodGeometry::Cylinder {
            radius_m: 0.045,
            length_m: 0.045,
        };
        let t = microwaved(&counter_microwave(), load, 1.0);
        let (mean_k, cold, hot, absorbed_j) = heated(&t);
        assert_eq!((cold, hot), (None, None));
        let kept_j = 0.3 * 3_675.0 * (mean_k - 278.15) + t.totals.food_water_out_kg * 2.4e6;
        println!("case=mw-bowl mean_k={mean_k} absorbed_j={absorbed_j} accounted_j={kept_j}");
        assert!((kept_j / absorbed_j - 1.0).abs() < 0.05);
        assert!(absorbed_j < 60.0 * 1_000.0, "less than a litre takes");
    }

    /// A layer that has dried takes less of what falls on its side: its salt no longer dissolves.
    /// 0.1446 is an integral over angles of Fresnel's formulas, made without this program.
    #[test]
    fn a_dried_layer_lets_side_light_through() {
        let wet = food_dielectric(0.805, 0.010, 272.0, 330.0).expect("wet");
        let dry = food_dielectric(0.02, 0.05, 272.0, 373.0).expect("dry");
        let band = attenuation_and_penetration_depth(
            MICROWAVE_2450_MHZ_HZ,
            wet.eps_prime,
            wet.total_eps_double_prime(MICROWAVE_2450_MHZ_HZ),
        )
        .expect("depth")
        .1;
        let (a, b) = (
            side_absorbed(wet, band).expect("wet"),
            side_absorbed(dry, band).expect("dry"),
        );
        let enters = diffuse_half_space_transmission(MICROWAVE_2450_MHZ_HZ, wet).expect("enters");
        println!("case=mw-side wet={a} dry={b} enters={enters}");
        assert!(
            (a - enters).abs() < 1.0e-12,
            "a wet band holds all that enters"
        );
        assert!((b - 0.1446).abs() < 1.0e-3, "a dry band takes {b}");
    }

    #[test]
    fn what_a_microwave_oven_cannot_hold_is_refused() {
        let refused = |load: FoodLoad, spec: &MicrowaveOvenSpec| {
            let d = OperatingDay {
                loads: vec![load],
                ..day(600.0)
            };
            let oven = DayAppliance::Microwave {
                spec: spec.clone(),
                room_rh: 0.4,
            };
            with_cx(43, |cx| run_day(&oven, &d, cx)).expect_err("refused")
        };
        let mut wide = mash(60.0);
        wide.mass_kg = 3.2;
        let err = refused(wide, &counter_microwave());
        assert!(err.contains("more than its floor"), "{err}");
        let mut fine = mash(60.0);
        fine.food.n_cells = 65;
        let err = refused(fine, &counter_microwave());
        assert!(err.contains("at most 64 cells"), "{err}");
        let weak = MicrowaveOvenSpec {
            input_w: 1_100.0,
            ..counter_microwave()
        };
        let err = refused(mash(60.0), &weak);
        assert!(err.contains("more than its input of 1100 W"), "{err}");
    }

    /// 300 g of mashed potato from 5 C in a 20 mm tray, weighed after 5 min in a 1,000 W and a
    /// 650 W oven with mode stirrers, and probed 10 mm deep and 40 to 60 mm in from the side
    /// (Budd, Hill and Hooper, "Modelling microwave cooking; theory and experiment",
    /// <https://people.bath.ac.uk/mascjb/new2d.pdf>). Too much water leaves here in both ovens;
    /// `MICROWAVE_GAP` tells the user.
    #[test]
    fn a_tray_of_mash_in_the_microwave_measured() {
        // Their 300 g of water took 730 W and 615 W.
        let run = |water_w: f64, underside_share: f64| {
            let cavity_m = [0.368, 0.216, 0.381];
            let spec = MicrowaveOvenSpec {
                output_w: rated_from_300_g(cavity_m, water_w),
                input_w: 1_550.0,
                cavity_m,
                underside_share,
            };
            let t = microwaved(&spec, mash(300.0), 1.0);
            let coldest_k = heated(&t).1.expect("a one-sided slab has a coldest spot");
            (taken_out(&t).1 * 0.3 * 0.805 * 1.0e3, coldest_k - 273.15)
        };
        let (lost_g, coldest_c) = run(730.0, 0.0);
        println!("1000 W: lost {lost_g:.1} g (measured 45.95), coldest {coldest_c:.1} C");
        assert!((52.0..64.0).contains(&lost_g), "{lost_g}");
        // The probes read 70 to 97 C: warmer than a tray lit from above and the sides, cooler
        // than one lit from below too.
        assert!(coldest_c < 70.0, "{coldest_c}");
        let (_, hung_c) = run(730.0, 1.0);
        assert!(hung_c > 97.0, "{hung_c}");
        let (lost_g, _) = run(615.0, 0.0);
        println!("650 W: lost {lost_g:.1} g (measured 27.1)");
        assert!((40.0..49.0).contains(&lost_g), "{lost_g}");
    }
}
