//! WI-FS-040: Liquid-water oracle evaluation of `fs-airflow`'s transient liquid binding
//! and consistency check for `docs/DECISION_AIRFLOW_LIQUID_BINDING.md`.
//!
//! Property source: IAPWS SR6-08(2011), *Revised Supplementary Release on Properties of
//! Liquid Water at 0.1 MPa*, checked into FrankenSim at
//! `data/matdb/seed-v1/water-liquid-iapws-sr6-08/{manifest.tsv,properties.tsv}`
//! (pack `water-liquid-iapws-sr6-08-0.1mpa`, 283.15–353.15 K at 100,000 Pa).
//!
//! All oracle reference formulas and tolerances below are independently derived and
//! declared before running the binding. A failing oracle is reported plainly rather
//! than masked by loosening assertions or altering `crates/fs-airflow/src`.

use core::f64::consts::PI;
use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::path::PathBuf;

use fs_airflow::graph::thermal::medium::series::enthalpy::coupled::feedback::transient::{
    FiniteLiquidLoop, FiniteLoopControls, FiniteLoopLimits, PipeCell,
};
use fs_airflow::graph::thermal::medium::series::hydraulic::MaterialFlowResistance;
use fs_airflow::graph::thermal::medium::series::hydraulic::pressure::SeriesGravity;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_evidence::ValidityDomain;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_material::liquid_temperature::{LiquidTemperatureLaw, LiquidViscosityBasis};
use fs_material::phase::{HeatCapacitySourceQuery, ResolvedHeatCapacityCurve, SolidLiquidPhase};
use fs_material::state_point::MaterialPropertySelection;
use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
use fs_qty::{Area, Dims, Length, QuantitySpec, Temperature};
use fs_solver::NewtonKrylovConfig;
use fs_thermal::enthalpy::backward_euler::{BoundaryStepCoefficients, StepCoefficients};
use fs_thermal::enthalpy::{
    Boundary, CellGeometry, CellId, DepositedCell, DepositionBudget, DepositionSimulation, Event,
    MaterialId, Reservoir, StepConfig, ThermalLaw, TimedEvent,
};

#[cfg(feature = "transient-transport")]
use fs_airflow::graph::thermal::natural_circulation::material_response::MaterialBranchLaw;
#[cfg(feature = "transient-transport")]
use fs_airflow::graph::thermal::transport::transient::distributed::DistributedGraphInventory;
#[cfg(feature = "transient-transport")]
use fs_airflow::graph::thermal::transport::transient::material::{
    LiquidGraphSources, SourceGraphBinding, SourceGraphLimits,
};
#[cfg(feature = "transient-transport")]
use fs_airflow::graph::{GraphBranch, LossGraph};
#[cfg(feature = "transient-transport")]
use fs_airflow::{LossElement, LossResistance, SourceProvenance, ToleranceBasis};
#[cfg(feature = "transient-transport")]
use fs_qty::Density;
#[cfg(feature = "transient-transport")]
use fs_thermal::enthalpy::advection::MassBoundary;

// ---------------------------------------------------------------------------
// Liquid-water property source: IAPWS SR6-08(2011) at 0.1 MPa (283.15-353.15 K)
// ---------------------------------------------------------------------------

const IAPWS_MANIFEST: &str =
    include_str!("../../../data/matdb/seed-v1/water-liquid-iapws-sr6-08/manifest.tsv");
const IAPWS_PROPERTIES: &str =
    include_str!("../../../data/matdb/seed-v1/water-liquid-iapws-sr6-08/properties.tsv");

const PRESSURE_PA: f64 = 100_000.0;
const T_MIN_K: f64 = 283.15;
const T_MAX_K: f64 = 353.15;
const T_COLD_K: f64 = 293.15; // 20 C
const T_REF_K: f64 = 313.15; // 40 C (midpoint of 20 C and 60 C)
const T_HOT_K: f64 = 333.15; // 60 C

// Exact published IAPWS SR6-08(2011) 0.1 MPa table knots checked independently
// against `data/matdb/seed-v1/water-liquid-iapws-sr6-08/properties.tsv`.
const RHO_20C_KG_M3: f64 = 998.206_546_424_115;
const RHO_40C_KG_M3: f64 = 992.215_763_354_935;
const RHO_60C_KG_M3: f64 = 983.195_254_682_058;
const MU_20C_PA_S: f64 = 0.001_001_567_264_603_00;
const MU_60C_PA_S: f64 = 0.000_466_039_294_146_992;
const H_IAPWS_20C_J_KG: f64 = 84_005.842_699_135_0;
const H_IAPWS_60C_J_KG: f64 = 251_246.640_203_514;
const CP_MEAN_20_60C_J_KG_K: f64 = (H_IAPWS_60C_J_KG - H_IAPWS_20C_J_KG) / (T_HOT_K - T_COLD_K);

// ---------------------------------------------------------------------------
// Pre-declared tolerances (fixed before running the binding)
// ---------------------------------------------------------------------------

/// Oracle 1 (stagnant single-pipe cool-down): max |T_sim(t) - T_analytic(t)| / (T_0 - T_amb)
/// over checkpoints t in {0.5, 1.0, 2.0, 3.0} * tau, where tau = C / UA.
///
/// Justification (1.0%):
/// - Discretization: backward Euler at `dt = tau / 300` has first-order time-stepping error
///   `O(dt / (2 * tau)) ~= 0.17%` at `t = tau`.
/// - IAPWS SR6-08(2011) vs constant-property reference: liquid water `cp(T)` varies by `~0.16%`
///   over 20-60 C (published SR6-08 `cp` uncertainty `<= 0.1%`), and fixed Boussinesq reference
///   density `rho(40 C)` differs from `rho(20 C)`/`rho(60 C)` by `-0.6%`/`+0.9%` in cell mass.
/// - Plumbing requirement: `1%` of a 40 K span is `0.4 K`, tighter than residential standby
///   cool-down and freeze-protection temperature margins (`~1 K`).
const COOLDOWN_REL_TOL: f64 = 0.01;

/// Oracle 2 (plug-flow hot-front arrival): relative 50%-breakthrough arrival error
/// |t_50 - V/Q| / (V/Q).
///
/// Justification (5.0%):
/// - Discretization: `0.1 s` outer sampling over `t_transit = 10 s` adds `<= 0.5%` linear
///   crossing interpolation error, and two `0.5%`-pipe-volume junction cells add `~1%` nominal
///   residence time.
/// - IAPWS SR6-08(2011) property uncertainty: SR6-08 liquid density uncertainty is `< 0.003%`
///   and Boussinesq constant-density `rho(40 C)` departs from `rho(20-60 C)` by `<= 0.9%`.
/// - Plumbing delivery-time requirement: domestic hot-water wait-time sizing (IPC/ASPE branch
///   draws of 10-30 s) requires predicting 50% arrival within `+/- 0.5 s` on a 10 s draw (`5%`).
const HOT_FRONT_ARRIVAL_REL_TOL: f64 = 0.05;

/// Oracle 2 (plug-flow hot-front spread): relative 10%-to-90% breakthrough width
/// (t_90 - t_10) / (V/Q) measuring numerical axial dispersion against plug flow.
///
/// Justification (15.0%):
/// - Physical / discretization basis: turbulent plug flow in a 16 mm, 10 m copper branch
///   (`Re ~= 2.4e4`) has physical Taylor dispersion width `~3-6%` of `V/Q`; numerical dispersion
///   from finite control volumes must remain bounded at `<= 15%` (`<= 1.5 s` on a 10 s draw)
///   rather than smearing into a multi-second lukewarm ramp.
/// - IAPWS SR6-08(2011) uncertainty: `< 1%` density/`cp` variation is negligible beside the
///   numerical-dispersion budget.
/// - Plumbing delivery-time requirement: spreads above `15%` separate time-to-usable hot water
///   (`t_90`) materially from `V/Q` and distort short-draw waste and mixing-valve transients.
const HOT_FRONT_SPREAD_REL_TOL: f64 = 0.15;

/// Oracle 3 (two-leg laminar thermosiphon): relative steady volumetric flow error
/// |Q_sim - Q_analytic| / Q_analytic against hand-derived buoyancy-friction balance.
///
/// Justification (1.0%):
/// - Discretization / boundary clamping: `1e5 W/K` leg reservoirs hold hot/cold legs within
///   `< 0.01 K` of 60 C / 20 C, and 20 s integration settles flow within `< 1e-4` relative.
/// - IAPWS SR6-08(2011) property uncertainty: SR6-08 density uncertainty is `< 0.003%` and
///   viscosity uncertainty is `~0.5-1%`; both simulator and analytic formula evaluate the same
///   checked-in SR6-08 table knots (leaving `< 0.1%` interpolation/convergence slack).
/// - Plumbing natural-circulation requirement: `1%` laminar buoyancy-friction fidelity is needed
///   to size gravity-loop heat traps and parasitic thermosiphon losses accurately.
const THERMOSIPHON_REL_TOL: f64 = 0.01;

/// Six existing liquid-binding test targets in `fs-airflow` that must all be
/// accounted for in the decision record with zero skips and zero failures.
const REQUIRED_EXISTING_TARGETS: [&str; 6] = [
    "liquid_enthalpy_flow",
    "liquid_feedback",
    "liquid_parallel",
    "liquid_pressure",
    "liquid_pump",
    "liquid_recirculation",
];

// ---------------------------------------------------------------------------
// Structured oracle result types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CooldownOutcome {
    tau_s: f64,
    max_abs_err_k: f64,
    max_rel_err: f64,
    tolerance: f64,
    pass: bool,
    max_abs_flow_m3_s: f64,
}

#[derive(Debug, Clone)]
struct HotFrontOutcome {
    binding: &'static str,
    n_pipe_cells: usize,
    open_inlet_supported: bool,
    t_transit_s: f64,
    t_10_s: f64,
    t_50_s: f64,
    t_90_s: f64,
    arrival_error: f64,
    arrival_tolerance: f64,
    spread_error: f64,
    spread_tolerance: f64,
}

impl HotFrontOutcome {
    fn arrival_pass(&self) -> bool {
        self.arrival_error <= self.arrival_tolerance
    }

    fn spread_pass(&self) -> bool {
        self.spread_error <= self.spread_tolerance
    }

    fn pass(&self) -> bool {
        self.open_inlet_supported && self.arrival_pass() && self.spread_pass()
    }
}

#[derive(Debug, Clone)]
struct ThermosiphonOutcome {
    q_sim_m3_s: f64,
    q_analytic_m3_s: f64,
    buoyancy_head_pa: f64,
    loop_resistance_pa_s_m3: f64,
    re_hot: f64,
    re_cold: f64,
    rel_err: f64,
    tolerance: f64,
    pass: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecisionCode {
    ReuseComponent,
    PortToFsThermal,
    NewLaws,
}

impl DecisionCode {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().trim_matches('`') {
            "reuse_component" => Ok(Self::ReuseComponent),
            "port_to_fs_thermal" => Ok(Self::PortToFsThermal),
            "new_laws" => Ok(Self::NewLaws),
            other => Err(format!("unknown Decision-Code `{other}`")),
        }
    }
}

#[derive(Debug, Clone)]
struct RecordedOracleRow {
    measured_error: f64,
    declared_tolerance: f64,
    pass: bool,
}

#[derive(Debug, Clone)]
struct RecordedTargetRow {
    passed: usize,
    failed: usize,
    ignored: usize,
}

#[derive(Debug, Clone)]
struct ValidatedDecisionRecord {
    revision: String,
    decision: DecisionCode,
    failing_oracles: BTreeSet<String>,
    targets: BTreeMap<String, RecordedTargetRow>,
    oracles: BTreeMap<String, RecordedOracleRow>,
}

// ---------------------------------------------------------------------------
// IAPWS SR6-08(2011) MaterialCard assembly and helpers
// ---------------------------------------------------------------------------

fn with_cx<R>(seed: u64, run: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 40_040,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        run(&cx)
    })
}

fn absolute_temperature() -> QuantitySpec {
    QuantitySpec::semantic(SemanticType::new(
        QuantityKind::AbsoluteTemperature,
        ValueForm::Static,
    ))
}

fn query_point(temp_k: f64) -> QueryPoint {
    QueryPoint::new()
        .with_quantity("T", absolute_temperature(), temp_k)
        .expect("valid temperature axis")
        .with("pressure", PRESSURE_PA)
        .expect("valid pressure axis")
}

fn parse_iapws_curves() -> BTreeMap<String, Vec<(f64, f64)>> {
    assert!(
        IAPWS_MANIFEST.contains("pack_id\twater-liquid-iapws-sr6-08-0.1mpa"),
        "expected IAPWS SR6-08(2011) 0.1 MPa manifest"
    );
    assert!(
        IAPWS_MANIFEST.contains("IAPWS SR6-08"),
        "manifest must cite IAPWS SR6-08"
    );
    let mut curves = BTreeMap::new();
    for line in IAPWS_PROPERTIES.lines().skip(1) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 9 && cols[0] == "curve" {
            let prop_name = cols[3].to_owned();
            let mut knots = Vec::new();
            for pair in cols[7].split(',') {
                let (t_str, v_str) = pair
                    .split_once(':')
                    .expect("IAPWS curve knot must be T:value");
                let t: f64 = t_str.parse().expect("finite knot temperature");
                let v: f64 = v_str.parse().expect("finite knot value");
                knots.push((t, v));
            }
            curves.insert(prop_name, knots);
        }
    }
    curves
}

fn lookup_exact_knot(knots: &[(f64, f64)], temp_k: f64) -> f64 {
    knots
        .iter()
        .find(|&&(t, _)| (t - temp_k).abs() < 1e-9)
        .map(|&(_, v)| v)
        .unwrap_or_else(|| panic!("missing IAPWS knot at {temp_k} K"))
}

fn build_iapws_water_card() -> MaterialCard {
    let curves = parse_iapws_curves();

    // Cross-check published reference constants against the checked-in IAPWS table.
    let rho_knots = &curves["density"];
    let mu_knots = &curves["dynamic_viscosity"];
    let h_knots = &curves["specific_enthalpy"];
    assert!((lookup_exact_knot(rho_knots, T_COLD_K) - RHO_20C_KG_M3).abs() < 1e-12);
    assert!((lookup_exact_knot(rho_knots, T_REF_K) - RHO_40C_KG_M3).abs() < 1e-12);
    assert!((lookup_exact_knot(rho_knots, T_HOT_K) - RHO_60C_KG_M3).abs() < 1e-12);
    assert!((lookup_exact_knot(mu_knots, T_COLD_K) - MU_20C_PA_S).abs() < 1e-15);
    assert!((lookup_exact_knot(mu_knots, T_HOT_K) - MU_60C_PA_S).abs() < 1e-15);
    assert!((lookup_exact_knot(h_knots, T_COLD_K) - H_IAPWS_20C_J_KG).abs() < 1e-9);
    assert!((lookup_exact_knot(h_knots, T_HOT_K) - H_IAPWS_60C_J_KG).abs() < 1e-9);

    let mut claims = ClaimSet::new();
    let specs: [(&str, Dims, bool); 4] = [
        ("density", Dims([-3, 1, 0, 0, 0, 0]), false),
        ("specific_heat_capacity", Dims([2, 0, -2, -1, 0, 0]), false),
        ("dynamic_viscosity", Dims([-1, 1, -1, 0, 0, 0]), false),
        ("thermal_conductivity", Dims([1, 1, -3, -1, 0, 0]), true),
    ];

    for (name, dims, is_thermal_conductivity) in specs {
        let knots = curves
            .get(name)
            .unwrap_or_else(|| panic!("missing IAPWS curve `{name}`"))
            .clone();
        let quantity = if is_thermal_conductivity {
            QuantitySpec::semantic(SemanticType::new(
                QuantityKind::ThermalConductivity,
                ValueForm::Static,
            ))
        } else {
            QuantitySpec::dimensional(dims)
        };
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::with_quantity(name, quantity),
                value: PropertyValue::Curve {
                    abscissa: "T".into(),
                    abscissa_dims: Temperature::DIMS,
                    knots,
                    dims,
                },
                validity: ValidityDomain::unconstrained()
                    .with_quantity("T", absolute_temperature(), T_MIN_K, T_MAX_K)
                    .with("pressure", PRESSURE_PA, PRESSURE_PA),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::LinearInside,
                observations: vec![],
                provenance: Provenance {
                    source: "IAPWS SR6-08(2011) liquid water at 0.1 MPa (water-liquid-iapws-sr6-08-0.1mpa)".into(),
                    license: "IAPWS-SR6-08-2011-Attribution-Permitted".into(),
                    artifact: None,
                },
            })
            .expect("valid IAPWS property claim");
    }

    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "H2O".into(),
            phase: "liquid".into(),
            process: "iapws-sr6-08-0.1mpa".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .expect("valid IAPWS liquid-water MaterialCard")
}

fn build_water_laws(card: &MaterialCard) -> (LiquidTemperatureLaw<'_>, ResolvedHeatCapacityCurve) {
    let law = LiquidTemperatureLaw::try_new(
        card,
        &query_point(T_REF_K),
        "T",
        LiquidViscosityBasis::Dynamic,
        MaterialPropertySelection::SingleClaimOnly,
    )
    .expect("valid IAPWS LiquidTemperatureLaw");
    let cp_key = PropertyKey::with_quantity(
        "specific_heat_capacity",
        QuantitySpec::dimensional(Dims([2, 0, -2, -1, 0, 0])),
    );
    let rho_key = PropertyKey::with_quantity(
        "density",
        QuantitySpec::dimensional(Dims([-3, 1, 0, 0, 0, 0])),
    );
    let caloric = ResolvedHeatCapacityCurve::try_new_exact(
        card,
        HeatCapacitySourceQuery {
            heat_capacity: &cp_key,
            density: &rho_key,
            temperature_axis: "T",
            lower: &query_point(T_MIN_K),
            upper: &query_point(T_MAX_K),
            selection: SelectionPolicy::SingleClaimOnly,
        },
        SolidLiquidPhase::Liquid,
        0.0,
    )
    .expect("valid exact IAPWS ResolvedHeatCapacityCurve");
    (law, caloric)
}

/// Invert `caloric.curve().temperature_at_specific_enthalpy(h) == target_temp_k`
/// via monotone bisection over the admitted enthalpy domain.
fn enthalpy_for_temperature(caloric: &ResolvedHeatCapacityCurve, target_temp_k: f64) -> f64 {
    let knots = caloric.curve().knots();
    let mut lo = knots[0].specific_enthalpy_j_kg;
    let mut hi = knots[knots.len() - 1].specific_enthalpy_j_kg;
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        let t_mid = caloric
            .curve()
            .temperature_at_specific_enthalpy(mid)
            .expect("interior enthalpy");
        if t_mid < target_temp_k {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let h = 0.5 * (lo + hi);
    let check_t = caloric
        .curve()
        .temperature_at_specific_enthalpy(h)
        .expect("converged enthalpy");
    assert!(
        (check_t - target_temp_k).abs() < 1e-11,
        "caloric inverse mismatch: {check_t} != {target_temp_k}"
    );
    h
}

fn empty_coefficients() -> BoundaryStepCoefficients<()> {
    StepCoefficients {
        sources_w: BTreeMap::new(),
        conductances_w_k: BTreeMap::new(),
        payload: (),
    }
    .into()
}

fn default_loop_controls(energy_scale_j: f64, flow_scale_m3_s: f64) -> FiniteLoopControls {
    FiniteLoopControls {
        solver: NewtonKrylovConfig {
            absolute_tolerance: 1e-10,
            relative_tolerance: 0.0,
            forcing_minimum: 1e-6,
            ..NewtonKrylovConfig::default()
        },
        maximum_newton_iterations: 48,
        maximum_residual_evaluations: 4096,
        energy_scale_j,
        flow_scale_m3_s,
        finite_difference_step: 1e-4,
        cell_tolerance_j: 1e-5,
        total_thermal_tolerance_j: 1e-5,
        momentum_tolerance_pa_s: 1e-5,
        mechanical_energy_tolerance_j: 1e-8,
        maximum_neglected_power_w: 10.0,
        maximum_neglected_energy_j: 10.0,
        maximum_drag_step: 2.0,
    }
}

fn build_simulation<'a>(
    caloric: &'a ResolvedHeatCapacityCurve,
    cells: Vec<DepositedCell>,
    max_links: usize,
) -> DepositionSimulation<'a> {
    let max_cells = cells.len().max(2);
    let events = cells
        .into_iter()
        .map(|cell| TimedEvent {
            time_s: 0.0,
            event: Event::Birth(cell),
        })
        .collect();
    DepositionSimulation::new(
        events,
        &[(MaterialId(1), caloric.curve() as &dyn ThermalLaw)],
        DepositionBudget {
            max_cells,
            max_links,
            max_events: max_cells + 4,
            max_substeps: 1024,
        },
    )
    .expect("valid DepositionSimulation")
    .advance_to(
        0.0,
        StepConfig {
            max_dt_s: 1.0,
            energy_tolerance_j: 1e-7,
        },
        || Ok(()),
    )
    .expect("zero-time birth activation")
    .0
}

fn crossing_time(samples: &[(f64, f64)], threshold: f64) -> f64 {
    for pair in samples.windows(2) {
        let (t0, f0) = pair[0];
        let (t1, f1) = pair[1];
        if f0 <= threshold && f1 >= threshold {
            let denom = f1 - f0;
            if denom.abs() < 1e-15 {
                return 0.5 * (t0 + t1);
            }
            return t0 + (threshold - f0) / denom * (t1 - t0);
        }
    }
    panic!("breakthrough curve never crossed threshold {threshold}");
}

// ---------------------------------------------------------------------------
// Oracle 1: Single-pipe stagnant cool-down (T(t) = T_amb + (T_0 - T_amb) exp(-t/tau))
// ---------------------------------------------------------------------------

fn build_cooldown_cells(
    h_init: f64,
    diameter_m: f64,
    seg_length_m: f64,
    u_w_m2_k: f64,
) -> (Vec<[f64; 3]>, Vec<DepositedCell>, Vec<PipeCell>) {
    let area_m2 = 0.25 * PI * diameter_m * diameter_m;
    let seg_vol_m3 = area_m2 * seg_length_m;
    let seg_mass_kg = RHO_40C_KG_M3 * seg_vol_m3;
    let seg_surface_m2 = PI * diameter_m * seg_length_m;
    let vertices = vec![[0.0, 0.0, 0.0], [seg_length_m, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let cells = (0_u32..2)
        .map(|i| {
            let idx = usize::try_from(i).expect("small index");
            DepositedCell {
                id: CellId(u64::from(i)),
                segment_id: u64::from(i),
                body_id: 0,
                material_id: MaterialId(1),
                mass_kg: seg_mass_kg,
                specific_h_j_kg: h_init,
                geometry: CellGeometry {
                    start_m: vertices[idx],
                    end_m: vertices[idx + 1],
                    volume_m3: seg_vol_m3,
                    surface_area_m2: seg_surface_m2,
                },
                boundary: Boundary {
                    ambient_k: T_COLD_K,
                    htc_w_m2_k: u_w_m2_k,
                    reservoir: None,
                    source_w: 0.0,
                },
            }
        })
        .collect();
    let resistance = MaterialFlowResistance::circular_laminar(
        Length::new(seg_length_m),
        Length::new(diameter_m),
        2300.0,
    )
    .expect("valid laminar pipe resistance");
    let sections = vec![
        PipeCell {
            cell: CellId(0),
            resistance,
        },
        PipeCell {
            cell: CellId(1),
            resistance,
        },
    ];
    (vertices, cells, sections)
}

fn run_cooldown_oracle_finite_loop() -> CooldownOutcome {
    let card = build_iapws_water_card();
    let (law, caloric) = build_water_laws(&card);

    // 16 mm ID, 10 m pipe filled with liquid water at 60 C cooling toward 20 C ambient
    // with overall heat-transfer coefficient U = 10 W/(m^2 K).
    // FiniteLiquidLoop requires a closed polygon of >= 2 sections, so the 10 m stagnant
    // branch is represented as two equal horizontal 5 m cells at zero gravity and zero flow.
    let diameter_m = 0.016_f64;
    let total_length_m = 10.0_f64;
    let u_w_m2_k = 10.0_f64;
    let area_m2 = 0.25 * PI * diameter_m * diameter_m;
    let total_capacity_j_k = (RHO_40C_KG_M3 * area_m2 * total_length_m) * CP_MEAN_20_60C_J_KG_K;
    let total_ua_w_k = u_w_m2_k * PI * diameter_m * total_length_m;
    let tau_s = total_capacity_j_k / total_ua_w_k;

    let h_init = enthalpy_for_temperature(&caloric, T_HOT_K);
    let (vertices, cells, sections) =
        build_cooldown_cells(h_init, diameter_m, 0.5 * total_length_m, u_w_m2_k);

    with_cx(401, |cx| {
        let mut thermal = build_simulation(&caloric, cells, 8);
        let mut owner = FiniteLiquidLoop::try_new(
            cx,
            &law,
            &caloric,
            &thermal,
            &sections,
            SeriesGravity::try_new([0.0, 0.0, 0.0], vertices).expect("zero gravity"),
            0.0,
            FiniteLoopLimits {
                maximum_cells: 8,
                maximum_relative_density_departure: 0.05,
            },
        )
        .expect("valid FiniteLiquidLoop for cool-down");

        // Hydraulic drag-step limit in FiniteLiquidLoop requires dt * R / I <= 2.0.
        // For 16 mm ID water at 20 C, R / I = 32 * mu / (rho0 * D^2) ~= 0.126 s^-1, so
        // 300 steps per tau gives dt ~= 5.53 s and dt * R / I ~= 0.70 <= 2.0 everywhere.
        let steps_per_tau = 300_u32;
        let dt = tau_s / f64::from(steps_per_tau);
        let controls = default_loop_controls(1000.0, 1e-5);
        let checkpoints = [150_u32, 300, 600, 900];
        let mut max_abs_err_k = 0.0_f64;
        let mut max_abs_flow = 0.0_f64;

        for step in 1..=(3 * steps_per_tau) {
            let target_s = f64::from(step) * dt;
            let report = owner
                .advance(
                    cx,
                    &mut thermal,
                    target_s,
                    0.0,
                    |_, _| Ok::<_, Infallible>(empty_coefficients()),
                    controls,
                    &[0.0; 2],
                )
                .expect("cool-down step succeeds");
            max_abs_flow = max_abs_flow
                .max(report.hydraulics.average_volume_flow_m3_s.abs())
                .max(owner.volume_flow_m3_s().abs());

            if checkpoints.contains(&step) {
                let t_sim = thermal.temperature_k(CellId(0)).expect("cell 0 temp");
                let t_sim_1 = thermal.temperature_k(CellId(1)).expect("cell 1 temp");
                assert!(
                    (t_sim - t_sim_1).abs() < 1e-11,
                    "symmetric stagnant cells diverged: {t_sim} vs {t_sim_1}"
                );
                let t_analytic = T_COLD_K + (T_HOT_K - T_COLD_K) * (-target_s / tau_s).exp();
                max_abs_err_k = max_abs_err_k.max((t_sim - t_analytic).abs());
            }
        }

        let max_rel_err = max_abs_err_k / (T_HOT_K - T_COLD_K);
        CooldownOutcome {
            tau_s,
            max_abs_err_k,
            max_rel_err,
            tolerance: COOLDOWN_REL_TOL,
            pass: max_rel_err <= COOLDOWN_REL_TOL,
            max_abs_flow_m3_s: max_abs_flow,
        }
    })
}

// ---------------------------------------------------------------------------
// Oracle 2: Plug-flow hot-front arrival & front spread (t_transit = V / Q)
// ---------------------------------------------------------------------------

/// Runs the hot-front advection test on `FiniteLiquidLoop` (default-feature binding).
///
/// Structural limit: `FiniteLiquidLoop` is strictly closed-loop and rejects external
/// advective streams (`open_inlet_supported = false`). To still quantify its perfectly-mixed
/// node arrival error and front spread, an 8-cell adiabatic 10 m pipe branch (`cells 0..8`)
/// is placed inside a 10-cell closed ring where `cell 9` immediately upstream of `cell 0` is
/// clamped at `T_hot = 333.15 K` by a `1e7 W/K` isothermal conditioning reservoir and `cell 8`
/// closes the return path. A viscosity-independent quadratic loss holds constant `Q = V / 10 s`.
fn build_hot_front_ring(
    caloric: &ResolvedHeatCapacityCurve,
    n_pipe: u32,
    diameter_m: f64,
    pipe_length_m: f64,
    b_per_cell: f64,
) -> (Vec<[f64; 3]>, Vec<DepositedCell>, Vec<PipeCell>) {
    let dx_m = pipe_length_m / f64::from(n_pipe);
    let area_m2 = 0.25 * PI * diameter_m * diameter_m;
    let n_pipe_usize = usize::try_from(n_pipe).expect("small pipe count");
    let mut vertices = Vec::with_capacity(n_pipe_usize + 3);
    for i in 0..=n_pipe {
        vertices.push([f64::from(i) * dx_m, 0.0, 0.0]);
    }
    vertices.push([1.0, 0.0, 0.0]);
    vertices.push([0.0, 0.0, 0.0]);

    let h_cold = enthalpy_for_temperature(caloric, T_COLD_K);
    let h_hot = enthalpy_for_temperature(caloric, T_HOT_K);
    let cell_resistance = MaterialFlowResistance::try_new(
        0.0,
        b_per_cell,
        Area::new(area_m2),
        Length::new(diameter_m),
        (0.0, 1.0e8),
    )
    .expect("valid quadratic flow resistance");

    let n_total = n_pipe + 2;
    let n_total_usize = usize::try_from(n_total).expect("small ring count");
    let mut cells = Vec::with_capacity(n_total_usize);
    let mut sections = Vec::with_capacity(n_total_usize);
    for i in 0..n_total {
        let idx = usize::try_from(i).expect("small ring index");
        let start = vertices[idx];
        let end = vertices[idx + 1];
        let seg_len = ((end[0] - start[0]).powi(2)
            + (end[1] - start[1]).powi(2)
            + (end[2] - start[2]).powi(2))
        .sqrt();
        let vol = area_m2 * seg_len;
        let surf = PI * diameter_m * seg_len;
        let is_inlet_conditioner = i == n_pipe + 1;
        let boundary = if is_inlet_conditioner {
            Boundary {
                ambient_k: T_HOT_K,
                htc_w_m2_k: 0.0,
                reservoir: Some(Reservoir {
                    area_m2: surf,
                    conductance_w_k: 1.0e7,
                    temperature_k: T_HOT_K,
                }),
                source_w: 0.0,
            }
        } else {
            Boundary {
                ambient_k: T_COLD_K,
                htc_w_m2_k: 0.0,
                reservoir: None,
                source_w: 0.0,
            }
        };
        cells.push(DepositedCell {
            id: CellId(u64::from(i)),
            segment_id: u64::from(i),
            body_id: 0,
            material_id: MaterialId(1),
            mass_kg: RHO_40C_KG_M3 * vol,
            specific_h_j_kg: if is_inlet_conditioner { h_hot } else { h_cold },
            geometry: CellGeometry {
                start_m: start,
                end_m: end,
                volume_m3: vol,
                surface_area_m2: surf,
            },
            boundary,
        });
        sections.push(PipeCell {
            cell: CellId(u64::from(i)),
            resistance: cell_resistance,
        });
    }
    (vertices, cells, sections)
}

fn summarize_hot_front(
    binding: &'static str,
    n_pipe_cells: usize,
    open_inlet_supported: bool,
    t_transit_s: f64,
    samples: &[(f64, f64)],
) -> HotFrontOutcome {
    let t_10_s = crossing_time(samples, 0.10);
    let t_50_s = crossing_time(samples, 0.50);
    let t_90_s = crossing_time(samples, 0.90);
    HotFrontOutcome {
        binding,
        n_pipe_cells,
        open_inlet_supported,
        t_transit_s,
        t_10_s,
        t_50_s,
        t_90_s,
        arrival_error: (t_50_s - t_transit_s).abs() / t_transit_s,
        arrival_tolerance: HOT_FRONT_ARRIVAL_REL_TOL,
        spread_error: (t_90_s - t_10_s) / t_transit_s,
        spread_tolerance: HOT_FRONT_SPREAD_REL_TOL,
    }
}

fn run_hot_front_oracle_finite_loop() -> HotFrontOutcome {
    let card = build_iapws_water_card();
    let (law, caloric) = build_water_laws(&card);

    let n_pipe = 8_u32;
    let diameter_m = 0.016_f64;
    let pipe_length_m = 10.0_f64;
    let area_m2 = 0.25 * PI * diameter_m * diameter_m;
    let t_transit_s = 10.0_f64;
    let q_target_m3_s = (area_m2 * pipe_length_m) / t_transit_s;
    let b_per_cell = 1.0e5_f64;
    let n_total = n_pipe + 2;
    let n_total_usize = usize::try_from(n_total).expect("small ring count");
    let (vertices, cells, sections) =
        build_hot_front_ring(&caloric, n_pipe, diameter_m, pipe_length_m, b_per_cell);
    let drive_pa = f64::from(n_total) * b_per_cell * RHO_40C_KG_M3 * q_target_m3_s * q_target_m3_s;

    with_cx(402, |cx| {
        let mut thermal = build_simulation(&caloric, cells, n_total_usize + 8);
        let mut owner = FiniteLiquidLoop::try_new(
            cx,
            &law,
            &caloric,
            &thermal,
            &sections,
            SeriesGravity::try_new([0.0, 0.0, 0.0], vertices).expect("zero gravity"),
            q_target_m3_s,
            FiniteLoopLimits {
                maximum_cells: n_total_usize + 4,
                maximum_relative_density_departure: 0.05,
            },
        )
        .expect("valid FiniteLiquidLoop for hot-front advection");

        let dt = 0.1_f64;
        let total_steps = 250_u32;
        let controls = default_loop_controls(500.0, q_target_m3_s);
        let guess = vec![0.0_f64; n_total_usize];
        let outlet_id = CellId(u64::from(n_pipe - 1));
        let inlet_cond_id = CellId(u64::from(n_pipe + 1));

        let mut samples =
            Vec::with_capacity(usize::try_from(total_steps + 1).expect("small count"));
        samples.push((0.0_f64, 0.0_f64));
        for step in 1..=total_steps {
            let target_s = f64::from(step) * dt;
            let report = owner
                .advance(
                    cx,
                    &mut thermal,
                    target_s,
                    drive_pa,
                    |_, _| Ok::<_, Infallible>(empty_coefficients()),
                    controls,
                    &guess,
                )
                .expect("hot-front step succeeds");
            let q_err =
                (report.hydraulics.average_volume_flow_m3_s - q_target_m3_s).abs() / q_target_m3_s;
            assert!(
                q_err < 1e-9,
                "flow drifted during constant-flow test: {q_err}"
            );
            let t_in_cond = thermal.temperature_k(inlet_cond_id).expect("cond temp");
            assert!(
                (t_in_cond - T_HOT_K).abs() < 0.02,
                "inlet conditioner slipped too far: {t_in_cond}"
            );
            let t_out = thermal.temperature_k(outlet_id).expect("outlet temp");
            samples.push((target_s, (t_out - T_COLD_K) / (T_HOT_K - T_COLD_K)));
        }

        summarize_hot_front(
            "FiniteLiquidLoop",
            usize::try_from(n_pipe).expect("small pipe count"),
            false,
            t_transit_s,
            &samples,
        )
    })
}

/// Under `--features transient-transport`, builds the open-pipe cell layout with
/// `n_pipe` contiguous axial cells and tiny junction cells (0.5% of pipe volume each).
#[cfg(feature = "transient-transport")]
fn build_open_pipe_cells_with_resistance(
    h_cold: f64,
    n_pipe: u32,
    diameter_m: f64,
    pipe_length_m: f64,
    cell_res: MaterialFlowResistance,
) -> (Vec<DepositedCell>, Vec<CellId>, Vec<MaterialBranchLaw>) {
    let dx_m = pipe_length_m / f64::from(n_pipe);
    let area_m2 = 0.25 * PI * diameter_m * diameter_m;
    let node_vol_m3 = 0.005 * (area_m2 * pipe_length_m);
    let node_len_m = node_vol_m3 / area_m2;
    let make_cell = |id: CellId, start_x: f64, end_x: f64, vol: f64| DepositedCell {
        id,
        segment_id: id.0,
        body_id: 0,
        material_id: MaterialId(1),
        mass_kg: RHO_40C_KG_M3 * vol,
        specific_h_j_kg: h_cold,
        geometry: CellGeometry {
            start_m: [start_x, 0.0, 0.0],
            end_m: [end_x, 0.0, 0.0],
            volume_m3: vol,
            surface_area_m2: PI * diameter_m * (end_x - start_x).abs(),
        },
        boundary: Boundary {
            ambient_k: T_COLD_K,
            htc_w_m2_k: 0.0,
            reservoir: None,
            source_w: 0.0,
        },
    };
    let n_pipe_usize = usize::try_from(n_pipe).expect("small pipe count");
    let mut xs = Vec::with_capacity(n_pipe_usize + 1);
    for i in 0..=n_pipe {
        let x = if i == n_pipe {
            pipe_length_m
        } else {
            f64::from(i) * dx_m
        };
        xs.push(x);
    }
    let mut cells = Vec::with_capacity(n_pipe_usize + 2);
    cells.push(make_cell(CellId(0), -node_len_m, 0.0, node_vol_m3));
    cells.push(make_cell(
        CellId(1),
        pipe_length_m,
        pipe_length_m + node_len_m,
        node_vol_m3,
    ));

    let mut path = Vec::with_capacity(n_pipe_usize);
    let mut section_laws = Vec::with_capacity(n_pipe_usize);
    for i in 0..n_pipe {
        let idx = usize::try_from(i).expect("small pipe index");
        let id = CellId(10 + u64::from(i));
        let start_x = xs[idx];
        let end_x = xs[idx + 1];
        path.push(id);
        cells.push(make_cell(id, start_x, end_x, area_m2 * (end_x - start_x)));
        section_laws.push(MaterialBranchLaw {
            resistance: cell_res,
            source: SourceProvenance::new("IAPWS-SR6-08 copper pipe", "hot-front-oracle"),
            uncertainty_rel: 0.0,
            tolerance_basis: ToleranceBasis::Analytic,
            exchange: vec![],
        });
    }
    (cells, path, section_laws)
}

/// Builds the open-pipe cell layout with an authored constant quadratic flow resistance.
///
/// `evaluate_distributed_material_graph` (`natural_circulation/distributed_response.rs:152-161`)
/// rejects any distributed pipe section carrying Reynolds-dependent turbulent friction
/// (`circular_churchill` / `circular_colebrook`). That capability limit is verified explicitly
/// by `verify_distributed_churchill_refused`.
#[cfg(feature = "transient-transport")]
fn build_open_pipe_cells(
    h_cold: f64,
    n_pipe: u32,
    diameter_m: f64,
    pipe_length_m: f64,
) -> (Vec<DepositedCell>, Vec<CellId>, Vec<MaterialBranchLaw>) {
    let area_m2 = 0.25 * PI * diameter_m * diameter_m;
    let cell_res = MaterialFlowResistance::try_new(
        0.0,
        1.0e5 / f64::from(n_pipe),
        Area::new(area_m2),
        Length::new(diameter_m),
        (0.0, 1.0e8),
    )
    .expect("valid constant quadratic pipe resistance");
    build_open_pipe_cells_with_resistance(h_cold, n_pipe, diameter_m, pipe_length_m, cell_res)
}

#[cfg(feature = "transient-transport")]
fn open_pipe_template_graph() -> LossGraph {
    LossGraph::new(
        2,
        vec![GraphBranch {
            from: 0,
            to: 1,
            loss: LossElement::new(
                "dhw-branch",
                LossResistance::new(1.0),
                0.0,
                SourceProvenance::new("open pipe template", "hot-front-oracle"),
                ToleranceBasis::Analytic,
            )
            .expect("valid loss element"),
        }],
    )
    .expect("valid open-pipe LossGraph")
}

/// Verifies the documented capability limit that `evaluate_distributed_material_graph`
/// rejects Reynolds-dependent turbulent pipe friction (`circular_churchill`) on distributed
/// branches.
#[cfg(feature = "transient-transport")]
fn verify_distributed_churchill_refused() {
    let card = build_iapws_water_card();
    let (law, caloric) = build_water_laws(&card);
    let diameter_m = 0.016_f64;
    let pipe_length_m = 10.0_f64;
    let q_target_m3_s = (0.25 * PI * diameter_m * diameter_m * pipe_length_m) / 10.0;
    let h_cold = enthalpy_for_temperature(&caloric, T_COLD_K);
    let churchill = MaterialFlowResistance::circular_churchill(
        Length::new(pipe_length_m),
        Length::new(diameter_m),
        Length::new(1.5e-6),
        (0.0, 1.0e8),
    )
    .expect("valid Churchill resistance");
    let (cells, path, section_laws) =
        build_open_pipe_cells_with_resistance(h_cold, 1, diameter_m, pipe_length_m, churchill);
    let graph = open_pipe_template_graph();

    with_cx(411, |cx| {
        let thermal = build_simulation(&caloric, cells, 8);
        let inventory = DistributedGraphInventory::new(
            cx,
            &graph,
            Density::new(RHO_40C_KG_M3),
            &[CellId(0), CellId(1)],
            &[path],
            &thermal,
            16,
        )
        .expect("valid DistributedGraphInventory for Churchill check");
        let branch_laws = vec![section_laws];
        let result = LiquidGraphSources::try_new(
            cx,
            &law,
            &caloric,
            &thermal,
            SourceGraphBinding {
                graph: &graph,
                inventory: &inventory,
                laws: &branch_laws,
                acceleration_m_s2: [0.0; 3],
            },
            SourceGraphLimits {
                maximum_cells: 8,
                maximum_relative_density_departure: 0.05,
                maximum_neglected_section_power_w: 1.0e4,
                maximum_neglected_section_energy_j: 1.0e4,
            },
        )
        .and_then(|sources| sources.resolve(cx, &thermal, &[q_target_m3_s]));
        let Err(err) = result else {
            panic!("evaluate_distributed_material_graph must reject Churchill turbulent sections");
        };
        let reason = err.to_string();
        assert!(
            reason.contains("Reynolds-dependent"),
            "expected Reynolds-dependent turbulent pipe refusal, got: {reason}"
        );
        println!("CAPABILITY_LIMIT distributed_churchill_refused=true reason={reason}");
    });
}

#[cfg(feature = "transient-transport")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenPipeScheme {
    UpwindImplicit,
    LimitedExplicit,
}

#[cfg(feature = "transient-transport")]
fn advance_open_pipe_samples(
    cx: &Cx<'_>,
    binding: &fs_airflow::graph::thermal::transport::transient::GraphEnthalpyTransport,
    mut thermal: DepositionSimulation<'_>,
) -> Vec<(f64, f64)> {
    let mut samples = Vec::with_capacity(301);
    samples.push((0.0_f64, 0.0_f64));
    for step in 1..=300_u32 {
        let target_s = f64::from(step) * 0.1;
        let (next, audit) = binding
            .advance_advection_implicit(cx, &thermal, target_s, 1e-5, 1e-5)
            .expect("open-pipe advection step succeeds");
        assert!(
            audit.residual_j.abs() <= 1e-4,
            "energy audit residual too large: {}",
            audit.residual_j
        );
        thermal = next;
        let t_out = thermal.temperature_k(CellId(1)).expect("outlet node temp");
        samples.push((target_s, (t_out - T_COLD_K) / (T_HOT_K - T_COLD_K)));
    }
    samples
}

#[cfg(feature = "transient-transport")]
fn advance_open_pipe_limited_samples(
    cx: &Cx<'_>,
    binding: &fs_airflow::graph::thermal::transport::transient::GraphEnthalpyTransport,
    mut thermal: DepositionSimulation<'_>,
) -> Vec<(f64, f64)> {
    let mut samples = Vec::with_capacity(251);
    samples.push((0.0_f64, 0.0_f64));
    for step in 1..=250_u32 {
        let target_s = f64::from(step) * 0.1;
        let (next, energy_audit, _adv_audit) = binding
            .advance_to(
                cx,
                &thermal,
                target_s,
                StepConfig {
                    max_dt_s: 0.1,
                    energy_tolerance_j: 1e-4,
                },
            )
            .expect("limited-reconstruction open-pipe step succeeds");
        assert!(
            energy_audit.residual_j.abs() <= 1e-4,
            "limited-reconstruction energy audit residual too large: {}",
            energy_audit.residual_j
        );
        thermal = next;
        let t_out = thermal.temperature_k(CellId(1)).expect("outlet node temp");
        assert!(
            (T_COLD_K - 1e-4..=T_HOT_K + 1e-4).contains(&t_out),
            "limited-reconstruction outlet temperature out of bounds: {t_out}"
        );
        samples.push((target_s, (t_out - T_COLD_K) / (T_HOT_K - T_COLD_K)));
    }
    samples
}

#[cfg(feature = "transient-transport")]
fn prepare_open_pipe_inventory(
    cx: &Cx<'_>,
    graph: &LossGraph,
    thermal: &DepositionSimulation<'_>,
    path: Vec<CellId>,
    n_pipe: u32,
    scheme: OpenPipeScheme,
) -> DistributedGraphInventory {
    let n_pipe_usize = usize::try_from(n_pipe).expect("small pipe count");
    let base_inventory = DistributedGraphInventory::new(
        cx,
        graph,
        Density::new(RHO_40C_KG_M3),
        &[CellId(0), CellId(1)],
        &[path],
        thermal,
        n_pipe_usize + 16,
    )
    .expect("valid DistributedGraphInventory");
    match scheme {
        OpenPipeScheme::UpwindImplicit => base_inventory,
        OpenPipeScheme::LimitedExplicit => {
            let limited = base_inventory
                .with_limited_reconstruction(cx, graph, thermal, n_pipe_usize.saturating_sub(2))
                .expect("valid limited axial reconstruction");
            assert!(
                limited.reconstruction().is_some(),
                "limited reconstruction must attach interior stencils for N={n_pipe}"
            );
            limited
        }
    }
}

#[cfg(feature = "transient-transport")]
fn run_hot_front_oracle_distributed(n_pipe: u32, scheme: OpenPipeScheme) -> HotFrontOutcome {
    let card = build_iapws_water_card();
    let (law, caloric) = build_water_laws(&card);

    let diameter_m = 0.016_f64;
    let pipe_length_m = 10.0_f64;
    let t_transit_s = 10.0_f64;
    let q_target_m3_s = (0.25 * PI * diameter_m * diameter_m * pipe_length_m) / t_transit_s;
    let mdot_kg_s = RHO_40C_KG_M3 * q_target_m3_s;
    let h_cold = enthalpy_for_temperature(&caloric, T_COLD_K);
    let h_hot = enthalpy_for_temperature(&caloric, T_HOT_K);
    let (cells, path, section_laws) =
        build_open_pipe_cells(h_cold, n_pipe, diameter_m, pipe_length_m);
    let graph = open_pipe_template_graph();
    let n_pipe_usize = usize::try_from(n_pipe).expect("small pipe count");
    let seed_offset = match scheme {
        OpenPipeScheme::UpwindImplicit => 412,
        OpenPipeScheme::LimitedExplicit => 512,
    };

    with_cx(seed_offset + u64::from(n_pipe), |cx| {
        let thermal = build_simulation(&caloric, cells, n_pipe_usize + 8);
        let inventory = prepare_open_pipe_inventory(cx, &graph, &thermal, path, n_pipe, scheme);
        let branch_laws = vec![section_laws];
        let sources = LiquidGraphSources::try_new(
            cx,
            &law,
            &caloric,
            &thermal,
            SourceGraphBinding {
                graph: &graph,
                inventory: &inventory,
                laws: &branch_laws,
                acceleration_m_s2: [0.0; 3],
            },
            SourceGraphLimits {
                maximum_cells: n_pipe_usize + 8,
                maximum_relative_density_departure: 0.05,
                maximum_neglected_section_power_w: 1.0e4,
                maximum_neglected_section_energy_j: 1.0e4,
            },
        )
        .expect("LiquidGraphSources admits IAPWS open pipe");
        let resolved = sources
            .resolve(cx, &thermal, &[q_target_m3_s])
            .expect("LiquidGraphSources resolves IAPWS liquid water at Q_target");

        let boundaries = vec![
            MassBoundary::Inlet {
                id: 100_000,
                cell: CellId(0),
                kg_s: mdot_kg_s,
                material_id: MaterialId(1),
                specific_h_j_kg: h_hot,
            },
            MassBoundary::Outlet {
                id: 100_001,
                cell: CellId(1),
                kg_s: mdot_kg_s,
            },
        ];
        let binding = inventory
            .bind(
                cx,
                &resolved.graph,
                &[q_target_m3_s],
                &thermal,
                boundaries,
                n_pipe_usize + 16,
            )
            .expect("valid open-pipe transport binding");
        let (label, samples) = match scheme {
            OpenPipeScheme::UpwindImplicit => (
                "LiquidGraphSources+DistributedGraphInventory",
                advance_open_pipe_samples(cx, &binding, thermal),
            ),
            OpenPipeScheme::LimitedExplicit => (
                "LiquidGraphSources+DistributedGraphInventory+LimitedReconstruction",
                advance_open_pipe_limited_samples(cx, &binding, thermal),
            ),
        };

        summarize_hot_front(label, n_pipe_usize, true, t_transit_s, &samples)
    })
}

// ---------------------------------------------------------------------------
// Oracle 3: Two-leg laminar thermosiphon steady flow (hand-derived balance)
// ---------------------------------------------------------------------------

fn build_thermosiphon_loop(
    caloric: &ResolvedHeatCapacityCurve,
    height_m: f64,
    diameter_m: f64,
    clamp_conductance_w_k: f64,
) -> (Vec<[f64; 3]>, Vec<DepositedCell>, Vec<PipeCell>) {
    let area_m2 = 0.25 * PI * diameter_m * diameter_m;
    let leg_vol_m3 = area_m2 * height_m;
    let leg_mass_kg = RHO_40C_KG_M3 * leg_vol_m3;
    let leg_surf_m2 = PI * diameter_m * height_m;
    let vertices = vec![[0.0, 0.0, 0.0], [0.0, 0.0, height_m], [0.0, 0.0, 0.0]];
    let leg_specs = [
        (0_u32, T_HOT_K, enthalpy_for_temperature(caloric, T_HOT_K)),
        (1_u32, T_COLD_K, enthalpy_for_temperature(caloric, T_COLD_K)),
    ];
    let cells = leg_specs
        .into_iter()
        .map(|(i, temp_k, h)| {
            let idx = usize::try_from(i).expect("small leg index");
            DepositedCell {
                id: CellId(u64::from(i)),
                segment_id: u64::from(i),
                body_id: 0,
                material_id: MaterialId(1),
                mass_kg: leg_mass_kg,
                specific_h_j_kg: h,
                geometry: CellGeometry {
                    start_m: vertices[idx],
                    end_m: vertices[idx + 1],
                    volume_m3: leg_vol_m3,
                    surface_area_m2: leg_surf_m2,
                },
                boundary: Boundary {
                    ambient_k: temp_k,
                    htc_w_m2_k: 0.0,
                    reservoir: Some(Reservoir {
                        area_m2: leg_surf_m2,
                        conductance_w_k: clamp_conductance_w_k,
                        temperature_k: temp_k,
                    }),
                    source_w: 0.0,
                },
            }
        })
        .collect();
    let resistance = MaterialFlowResistance::circular_laminar(
        Length::new(height_m),
        Length::new(diameter_m),
        2300.0,
    )
    .expect("valid laminar thermosiphon leg resistance");
    let sections = vec![
        PipeCell {
            cell: CellId(0),
            resistance,
        },
        PipeCell {
            cell: CellId(1),
            resistance,
        },
    ];
    (vertices, cells, sections)
}

fn run_thermosiphon_oracle_finite_loop() -> ThermosiphonOutcome {
    let card = build_iapws_water_card();
    let (law, caloric) = build_water_laws(&card);

    let height_m = 2.0_f64;
    let diameter_m = 0.006_f64;
    let g_m_s2 = 9.81_f64;
    let buoyancy_head_pa = (RHO_20C_KG_M3 - RHO_60C_KG_M3) * g_m_s2 * height_m;
    let geom_factor = 128.0 * height_m / (PI * diameter_m.powi(4));
    let loop_resistance_pa_s_m3 = geom_factor * (MU_60C_PA_S + MU_20C_PA_S);
    let q_analytic_m3_s = buoyancy_head_pa / loop_resistance_pa_s_m3;

    let (vertices, cells, sections) =
        build_thermosiphon_loop(&caloric, height_m, diameter_m, 1.0e5);

    with_cx(403, |cx| {
        let mut thermal = build_simulation(&caloric, cells, 8);
        let mut owner = FiniteLiquidLoop::try_new(
            cx,
            &law,
            &caloric,
            &thermal,
            &sections,
            SeriesGravity::try_new([0.0, 0.0, -g_m_s2], vertices).expect("valid vertical gravity"),
            0.0,
            FiniteLoopLimits {
                maximum_cells: 8,
                maximum_relative_density_departure: 0.05,
            },
        )
        .expect("valid FiniteLiquidLoop for thermosiphon");

        let controls = default_loop_controls(10.0, 1e-6);
        let mut prev_flow = 0.0_f64;
        let mut last_re_hot = 0.0_f64;
        let mut last_re_cold = 0.0_f64;
        for step in 1..=80_u32 {
            let target_s = f64::from(step) * 0.25;
            prev_flow = owner.volume_flow_m3_s();
            let report = owner
                .advance(
                    cx,
                    &mut thermal,
                    target_s,
                    0.0,
                    |_, _| Ok::<_, Infallible>(empty_coefficients()),
                    controls,
                    &[0.0; 2],
                )
                .expect("thermosiphon step succeeds");
            last_re_hot = report.hydraulics.losses[0].reynolds;
            last_re_cold = report.hydraulics.losses[1].reynolds;
        }

        let q_sim_m3_s = owner.volume_flow_m3_s();
        assert!(
            q_sim_m3_s > 0.0,
            "thermosiphon must circulate upward in hot leg"
        );
        let settle_change = (q_sim_m3_s - prev_flow).abs() / q_sim_m3_s;
        assert!(
            settle_change < 1e-4,
            "thermosiphon did not settle by 20 s: relative step change = {settle_change}"
        );
        assert!(
            last_re_hot < 2300.0 && last_re_cold < 2300.0,
            "thermosiphon must stay laminar: Re_hot={last_re_hot}, Re_cold={last_re_cold}"
        );

        let rel_err = (q_sim_m3_s - q_analytic_m3_s).abs() / q_analytic_m3_s;
        ThermosiphonOutcome {
            q_sim_m3_s,
            q_analytic_m3_s,
            buoyancy_head_pa,
            loop_resistance_pa_s_m3,
            re_hot: last_re_hot,
            re_cold: last_re_cold,
            rel_err,
            tolerance: THERMOSIPHON_REL_TOL,
            pass: rel_err <= THERMOSIPHON_REL_TOL,
        }
    })
}

// ---------------------------------------------------------------------------
// Decision-record parser and consistency validator (with negative-control check)
// ---------------------------------------------------------------------------

fn decision_record_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("FrankenSim workspace root")
        .join("docs/DECISION_AIRFLOW_LIQUID_BINDING.md")
}

fn extract_metadata_value<'a>(markdown: &'a str, key: &str) -> Result<&'a str, String> {
    let prefix = format!("**{key}:**");
    let mut found: Option<&'a str> = None;
    for line in markdown.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(&prefix) {
            let val = rest.trim();
            if val.is_empty() {
                return Err(format!("empty metadata value for `{key}`"));
            }
            if found.is_some() {
                return Err(format!("duplicate metadata line `**{key}:**`"));
            }
            found = Some(val);
        }
    }
    found.ok_or_else(|| format!("missing metadata line `**{key}:**`"))
}

fn parse_markdown_cells(line: &str) -> Option<Vec<&str>> {
    let trimmed = line.trim();
    if !trimmed.starts_with('|') || !trimmed.ends_with('|') {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let cells: Vec<&str> = inner.split('|').map(str::trim).collect();
    if cells.iter().all(|c| {
        !c.is_empty()
            && c.chars()
                .all(|ch| ch == '-' || ch == ':' || ch.is_whitespace())
    }) {
        return None;
    }
    Some(cells)
}

fn strip_code_ticks(raw: &str) -> &str {
    raw.trim().trim_matches('`').trim()
}

fn parse_record_tables(
    markdown: &str,
) -> Result<
    (
        BTreeMap<String, RecordedTargetRow>,
        BTreeMap<String, RecordedOracleRow>,
    ),
    String,
> {
    let mut targets = BTreeMap::new();
    let mut oracles = BTreeMap::new();
    for line in markdown.lines() {
        let Some(cells) = parse_markdown_cells(line) else {
            continue;
        };
        if cells.len() == 5 {
            let target = strip_code_ticks(cells[0]);
            if REQUIRED_EXISTING_TARGETS.contains(&target) {
                let passed = strip_code_ticks(cells[2])
                    .parse()
                    .map_err(|_| format!("invalid passed count for `{target}`"))?;
                let failed = strip_code_ticks(cells[3])
                    .parse()
                    .map_err(|_| format!("invalid failed count for `{target}`"))?;
                let ignored = strip_code_ticks(cells[4])
                    .parse()
                    .map_err(|_| format!("invalid ignored count for `{target}`"))?;
                if targets
                    .insert(
                        target.to_owned(),
                        RecordedTargetRow {
                            passed,
                            failed,
                            ignored,
                        },
                    )
                    .is_some()
                {
                    return Err(format!("duplicate existing target row `{target}`"));
                }
            }
        } else if cells.len() == 6 {
            let id = strip_code_ticks(cells[0]);
            if matches!(
                id,
                "cooldown"
                    | "hot_front"
                    | "hot_front_arrival"
                    | "hot_front_spread"
                    | "thermosiphon"
            ) {
                let measured_error: f64 = strip_code_ticks(cells[3])
                    .parse()
                    .map_err(|_| format!("invalid measured error for `{id}`"))?;
                let declared_tolerance: f64 = strip_code_ticks(cells[4])
                    .parse()
                    .map_err(|_| format!("invalid tolerance for `{id}`"))?;
                let pass: bool = strip_code_ticks(cells[5])
                    .parse()
                    .map_err(|_| format!("invalid pass flag for `{id}`"))?;
                if !measured_error.is_finite() || measured_error < 0.0 {
                    return Err(format!("nonfinite or negative error for `{id}`"));
                }
                if !declared_tolerance.is_finite() || declared_tolerance <= 0.0 {
                    return Err(format!("invalid nonpositive tolerance for `{id}`"));
                }
                if oracles
                    .insert(
                        id.to_owned(),
                        RecordedOracleRow {
                            measured_error,
                            declared_tolerance,
                            pass,
                        },
                    )
                    .is_some()
                {
                    return Err(format!("duplicate oracle row `{id}`"));
                }
            }
        }
    }
    Ok((targets, oracles))
}

fn check_live_oracle_agreement(
    oracles: &BTreeMap<String, RecordedOracleRow>,
    cool: &CooldownOutcome,
    hf: &HotFrontOutcome,
    thermo: &ThermosiphonOutcome,
) -> Result<(), String> {
    let checks = [
        ("cooldown", cool.max_rel_err, cool.tolerance, cool.pass),
        (
            "hot_front_arrival",
            hf.arrival_error,
            hf.arrival_tolerance,
            hf.arrival_pass(),
        ),
        (
            "hot_front_spread",
            hf.spread_error,
            hf.spread_tolerance,
            hf.spread_pass(),
        ),
        ("hot_front", hf.spread_error, hf.spread_tolerance, hf.pass()),
        (
            "thermosiphon",
            thermo.rel_err,
            thermo.tolerance,
            thermo.pass,
        ),
    ];
    for (id, live_err, live_tol, live_pass) in checks {
        let rec = &oracles[id];
        if (rec.declared_tolerance - live_tol).abs() > 1e-9 {
            return Err(format!(
                "oracle `{id}` tolerance drift: record={} vs live={live_tol}",
                rec.declared_tolerance
            ));
        }
        if rec.pass != live_pass {
            return Err(format!(
                "oracle `{id}` pass flag drift: record={} vs live={live_pass}",
                rec.pass
            ));
        }
        if (rec.measured_error - live_err).abs() > 5e-4 {
            return Err(format!(
                "oracle `{id}` error drift: record={} vs live={live_err}",
                rec.measured_error
            ));
        }
    }
    Ok(())
}

fn validate_table_invariants(
    targets: &BTreeMap<String, RecordedTargetRow>,
    oracles: &BTreeMap<String, RecordedOracleRow>,
) -> Result<(), String> {
    for req in REQUIRED_EXISTING_TARGETS {
        let row = targets
            .get(req)
            .ok_or_else(|| format!("missing existing target row `{req}`"))?;
        if row.passed == 0 || row.failed != 0 || row.ignored != 0 {
            return Err(format!(
                "target `{req}` invalid counts: passed={} failed={} ignored={}",
                row.passed, row.failed, row.ignored
            ));
        }
    }
    for req in [
        "cooldown",
        "hot_front_arrival",
        "hot_front_spread",
        "hot_front",
        "thermosiphon",
    ] {
        let row = oracles
            .get(req)
            .ok_or_else(|| format!("missing oracle row `{req}`"))?;
        if row.pass && row.measured_error > row.declared_tolerance {
            return Err(format!(
                "oracle `{req}` claims pass=true with measured_error={} > tolerance={}",
                row.measured_error, row.declared_tolerance
            ));
        }
        if req != "hot_front" && !row.pass && row.measured_error <= row.declared_tolerance {
            return Err(format!(
                "oracle `{req}` claims pass=false with measured_error={} <= tolerance={}",
                row.measured_error, row.declared_tolerance
            ));
        }
    }
    if oracles["hot_front"].pass
        && (!oracles["hot_front_arrival"].pass || !oracles["hot_front_spread"].pass)
    {
        return Err("hot_front claims pass=true while an arrival/spread check failed".into());
    }
    Ok(())
}

fn validate_decision_record(
    markdown: &str,
    live_check: Option<(&CooldownOutcome, &HotFrontOutcome, &ThermosiphonOutcome)>,
) -> Result<ValidatedDecisionRecord, String> {
    let rev_raw = strip_code_ticks(extract_metadata_value(markdown, "fs-airflow revision")?);
    let rev_token = rev_raw.split_whitespace().next().unwrap_or("");
    if rev_token.len() != 40
        || !rev_token
            .chars()
            .all(|c| matches!(c, '0'..='9' | 'a'..='f'))
    {
        return Err(format!("invalid 40-hex fs-airflow revision `{rev_token}`"));
    }

    let prop_source = extract_metadata_value(markdown, "Liquid-water property source")?;
    if !prop_source.contains("IAPWS SR6-08") || !prop_source.contains("water-liquid-iapws-sr6-08") {
        return Err(format!(
            "property source must name IAPWS SR6-08 and water-liquid-iapws-sr6-08, got `{prop_source}`"
        ));
    }

    let decision = DecisionCode::parse(extract_metadata_value(markdown, "Decision-Code")?)?;
    let failing_raw = strip_code_ticks(extract_metadata_value(markdown, "Failing-Oracles")?);
    let mut failing_oracles = BTreeSet::new();
    if failing_raw != "none" {
        for item in failing_raw.split(',') {
            let name = strip_code_ticks(item);
            if !matches!(name, "cooldown" | "hot_front" | "thermosiphon") {
                return Err(format!("invalid oracle name in Failing-Oracles: `{name}`"));
            }
            failing_oracles.insert(name.to_owned());
        }
    }

    for (label, needle) in [
        ("cool-down formula", "C / UA"),
        ("hot-front formula", "V / Q"),
        ("thermosiphon buoyancy-friction formula", "(rho_c - rho_h)"),
    ] {
        if !markdown.contains(needle) {
            return Err(format!("decision record missing {label} (`{needle}`)"));
        }
    }

    let (targets, oracles) = parse_record_tables(markdown)?;
    validate_table_invariants(&targets, &oracles)?;

    let actual_failing: BTreeSet<String> = ["cooldown", "hot_front", "thermosiphon"]
        .into_iter()
        .filter(|&k| !oracles[k].pass)
        .map(str::to_owned)
        .collect();
    if decision == DecisionCode::ReuseComponent && !actual_failing.is_empty() {
        return Err(format!(
            "Decision-Code `reuse_component` is forbidden while oracles fail: {actual_failing:?}"
        ));
    }
    if failing_oracles != actual_failing {
        return Err(format!(
            "Failing-Oracles `{failing_raw}` disagrees with recorded oracle rows {actual_failing:?}"
        ));
    }
    if let Some((cool, hf, thermo)) = live_check {
        check_live_oracle_agreement(&oracles, cool, hf, thermo)?;
    }

    Ok(ValidatedDecisionRecord {
        revision: rev_token.to_owned(),
        decision,
        failing_oracles,
        targets,
        oracles,
    })
}

fn replace_metadata_line(markdown: &str, key: &str, new_val: &str) -> String {
    let prefix = format!("**{key}:**");
    let mut replaced = 0_usize;
    let mut out = Vec::new();
    for line in markdown.lines() {
        if line.trim().starts_with(&prefix) {
            out.push(format!("**{key}:** `{new_val}`"));
            replaced += 1;
        } else {
            out.push(line.to_owned());
        }
    }
    assert_eq!(
        replaced, 1,
        "expected exactly one `**{key}:**` metadata line to mutate, found {replaced}"
    );
    let mut joined = out.join("\n");
    if markdown.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

fn replace_oracle_row(
    markdown: &str,
    id: &str,
    new_err: f64,
    new_tol: f64,
    new_pass: bool,
) -> String {
    let mut replaced = 0_usize;
    let mut out = Vec::new();
    for line in markdown.lines() {
        if let Some(cells) = parse_markdown_cells(line)
            && cells.len() == 6
            && strip_code_ticks(cells[0]) == id
        {
            out.push(format!(
                "| `{id}` | {} | {} | `{new_err:.6}` | `{new_tol:.6}` | `{new_pass}` |",
                cells[1], cells[2]
            ));
            replaced += 1;
        } else {
            out.push(line.to_owned());
        }
    }
    assert_eq!(
        replaced, 1,
        "expected exactly one `{id}` oracle row to mutate, found {replaced}"
    );
    let mut joined = out.join("\n");
    if markdown.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

fn duplicate_table_row(markdown: &str, first_cell: &str) -> String {
    let mut matched = 0_usize;
    let mut out = Vec::new();
    for line in markdown.lines() {
        out.push(line.to_owned());
        if let Some(cells) = parse_markdown_cells(line)
            && !cells.is_empty()
            && strip_code_ticks(cells[0]) == first_cell
        {
            out.push(line.to_owned());
            matched += 1;
        }
    }
    assert_eq!(
        matched, 1,
        "expected exactly one `{first_cell}` table row to duplicate, found {matched}"
    );
    let mut joined = out.join("\n");
    if markdown.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

fn run_planted_negative_controls(
    markdown: &str,
    validated: &ValidatedDecisionRecord,
    cool: &CooldownOutcome,
    hf: &HotFrontOutcome,
    thermo: &ThermosiphonOutcome,
) {
    // Control 1: force `reuse_component` alongside at least one failing oracle,
    // without hardcoding the real record's decision code or failing oracle list.
    let planted_reuse = if validated.failing_oracles.is_empty() {
        let with_fail = replace_oracle_row(markdown, "cooldown", 0.05, COOLDOWN_REL_TOL, false);
        let with_list = replace_metadata_line(&with_fail, "Failing-Oracles", "cooldown");
        replace_metadata_line(&with_list, "Decision-Code", "reuse_component")
    } else {
        replace_metadata_line(markdown, "Decision-Code", "reuse_component")
    };
    assert_ne!(
        planted_reuse, markdown,
        "planted negative control must actually mutate the decision record"
    );
    let err_reuse = validate_decision_record(&planted_reuse, None)
        .expect_err("planted record choosing reuse while an oracle fails MUST be rejected");
    assert!(
        err_reuse.contains("reuse_component"),
        "expected reuse_component rejection, got: {err_reuse}"
    );
    println!(
        "PLANTED_NEGATIVE_CONTROL case=reuse_with_failing_oracle rejected=true reason={err_reuse}"
    );

    // Control 2: mutate Failing-Oracles away from the actual failing oracle set.
    let wrong_failing = if validated.failing_oracles.is_empty() {
        "cooldown"
    } else {
        "none"
    };
    let planted_omitted = replace_metadata_line(markdown, "Failing-Oracles", wrong_failing);
    assert_ne!(
        planted_omitted, markdown,
        "planted negative control must actually mutate Failing-Oracles"
    );
    let err_omitted = validate_decision_record(&planted_omitted, None)
        .expect_err("planted record with mismatched Failing-Oracles MUST be rejected");
    assert!(
        err_omitted.contains("Failing-Oracles"),
        "expected Failing-Oracles rejection, got: {err_omitted}"
    );
    println!(
        "PLANTED_NEGATIVE_CONTROL case=mismatched_failing_oracles rejected=true reason={err_omitted}"
    );

    // Control 3: live-oracle drift (valid schema/policy alone, rejected by live check).
    let drifted_err = if cool.max_rel_err < 0.005 {
        0.0095
    } else {
        0.0001
    };
    let planted_err_drift =
        replace_oracle_row(markdown, "cooldown", drifted_err, cool.tolerance, cool.pass);
    validate_decision_record(&planted_err_drift, None)
        .expect("in-tolerance drifted error should pass policy-only check");
    let err_drift = validate_decision_record(&planted_err_drift, Some((cool, hf, thermo)))
        .expect_err("live-oracle check MUST reject drifted measured error");
    assert!(
        err_drift.contains("error drift"),
        "expected live error drift rejection, got: {err_drift}"
    );

    let planted_tol_drift =
        replace_oracle_row(markdown, "cooldown", cool.max_rel_err, 0.02, cool.pass);
    validate_decision_record(&planted_tol_drift, None)
        .expect("loosened tolerance should pass policy-only check");
    let err_tol = validate_decision_record(&planted_tol_drift, Some((cool, hf, thermo)))
        .expect_err("live-oracle check MUST reject drifted tolerance");
    assert!(
        err_tol.contains("tolerance drift"),
        "expected live tolerance drift rejection, got: {err_tol}"
    );
    println!(
        "PLANTED_NEGATIVE_CONTROL case=live_oracle_drift rejected=true reason={err_drift} | {err_tol}"
    );

    check_planted_duplicates_and_synthetic(markdown);
}

fn check_planted_duplicates_and_synthetic(markdown: &str) {
    // Control 4: duplicate oracle and target rows MUST be rejected.
    let dup_oracle = duplicate_table_row(markdown, "cooldown");
    let err_dup_oracle = validate_decision_record(&dup_oracle, None)
        .expect_err("duplicate oracle row MUST be rejected");
    assert!(
        err_dup_oracle.contains("duplicate"),
        "expected duplicate oracle rejection, got: {err_dup_oracle}"
    );
    let dup_target = duplicate_table_row(markdown, "liquid_enthalpy_flow");
    let err_dup_target = validate_decision_record(&dup_target, None)
        .expect_err("duplicate target row MUST be rejected");
    assert!(
        err_dup_target.contains("duplicate"),
        "expected duplicate target rejection, got: {err_dup_target}"
    );
    println!(
        "PLANTED_NEGATIVE_CONTROL case=duplicate_table_key rejected=true reason={err_dup_oracle} | {err_dup_target}"
    );

    // Control 5: self-contained synthetic record choosing reuse with failing cooldown.
    let synthetic_inconsistent = "\
# Synthetic Planted Record\n\
**fs-airflow revision:** `0123456789abcdef0123456789abcdef01234567`\n\
**Liquid-water property source:** IAPWS SR6-08(2011), water-liquid-iapws-sr6-08-0.1mpa\n\
**Decision-Code:** `reuse_component`\n\
**Failing-Oracles:** `cooldown`\n\
Formulas: tau = C / UA, t = V / Q, dp = (rho_c - rho_h) * g * H.\n\
| Target | Feature set | Passed | Failed | Ignored |\n\
| --- | --- | ---: | ---: | ---: |\n\
| `liquid_enthalpy_flow` | default | 1 | 0 | 0 |\n\
| `liquid_feedback` | default | 1 | 0 | 0 |\n\
| `liquid_parallel` | default | 1 | 0 | 0 |\n\
| `liquid_pressure` | default | 1 | 0 | 0 |\n\
| `liquid_pump` | default | 1 | 0 | 0 |\n\
| `liquid_recirculation` | default | 1 | 0 | 0 |\n\
| Oracle | Binding | Metric | Measured Error | Declared Tolerance | Pass |\n\
| --- | --- | --- | ---: | ---: | --- |\n\
| `cooldown` | `FiniteLiquidLoop` | rel err | `0.050000` | `0.010000` | `false` |\n\
| `hot_front_arrival` | `FiniteLiquidLoop` | rel err | `0.010000` | `0.050000` | `true` |\n\
| `hot_front_spread` | `FiniteLiquidLoop` | rel err | `0.050000` | `0.150000` | `true` |\n\
| `hot_front` | `FiniteLiquidLoop` | composite | `0.050000` | `0.150000` | `true` |\n\
| `thermosiphon` | `FiniteLiquidLoop` | rel err | `0.001000` | `0.010000` | `true` |\n";
    let err_synth = validate_decision_record(synthetic_inconsistent, None)
        .expect_err("synthetic planted inconsistent reuse record MUST be rejected");
    assert!(
        err_synth.contains("reuse_component") && err_synth.contains("cooldown"),
        "expected synthetic cooldown reuse rejection, got: {err_synth}"
    );
    println!(
        "PLANTED_NEGATIVE_CONTROL case=synthetic_reuse_with_failing_cooldown rejected=true reason={err_synth}"
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn oracle_1_single_pipe_cooldown_exponential_decay() {
    let outcome = run_cooldown_oracle_finite_loop();
    println!(
        "ORACLE cooldown binding=FiniteLiquidLoop tau_s={:.6} max_abs_err_k={:.6} error={:.6} tolerance={:.6} pass={}",
        outcome.tau_s, outcome.max_abs_err_k, outcome.max_rel_err, outcome.tolerance, outcome.pass
    );
    assert!(
        outcome.max_abs_flow_m3_s < 1e-15,
        "stagnant cool-down must remain at zero flow, got {}",
        outcome.max_abs_flow_m3_s
    );
    assert!(
        outcome.pass,
        "cool-down oracle failed: error={:.6} > tolerance={:.6}",
        outcome.max_rel_err, outcome.tolerance
    );
}

#[test]
fn oracle_2_plug_flow_hot_front_arrival_and_spread() {
    let outcome = run_hot_front_oracle_finite_loop();
    println!(
        "ORACLE hot_front binding={} n_cells={} open_inlet_supported={} t_transit_s={:.6} t_10_s={:.6} t_50_s={:.6} t_90_s={:.6} arrival_error={:.6} arrival_tolerance={:.6} arrival_pass={} spread_error={:.6} spread_tolerance={:.6} spread_pass={} error={:.6} tolerance={:.6} pass={}",
        outcome.binding,
        outcome.n_pipe_cells,
        outcome.open_inlet_supported,
        outcome.t_transit_s,
        outcome.t_10_s,
        outcome.t_50_s,
        outcome.t_90_s,
        outcome.arrival_error,
        outcome.arrival_tolerance,
        outcome.arrival_pass(),
        outcome.spread_error,
        outcome.spread_tolerance,
        outcome.spread_pass(),
        outcome.spread_error,
        outcome.spread_tolerance,
        outcome.pass()
    );
    // Report arrival/spread errors and pass status plainly as measured; assert only
    // FiniteLiquidLoop's closed-loop API constraint and basic physical crossing order.
    assert!(!outcome.open_inlet_supported);
    assert!(
        outcome.t_10_s.is_finite()
            && outcome.t_50_s.is_finite()
            && outcome.t_90_s.is_finite()
            && 0.0 < outcome.t_10_s
            && outcome.t_10_s <= outcome.t_50_s
            && outcome.t_50_s <= outcome.t_90_s,
        "invalid hot-front breakthrough ordering: t10={} t50={} t90={}",
        outcome.t_10_s,
        outcome.t_50_s,
        outcome.t_90_s
    );
    assert!(outcome.arrival_error.is_finite() && outcome.arrival_error >= 0.0);
    assert!(outcome.spread_error.is_finite() && outcome.spread_error >= 0.0);
}

#[cfg(feature = "transient-transport")]
#[test]
fn oracle_2b_distributed_open_pipe_hot_front_refinement_sweep() {
    verify_distributed_churchill_refused();

    let mut upwind_spread_by_n = Vec::new();
    for n_cells in [1_u32, 8, 16, 32] {
        let outcome = run_hot_front_oracle_distributed(n_cells, OpenPipeScheme::UpwindImplicit);
        println!(
            "ORACLE hot_front_open binding={} n_cells={} open_inlet_supported={} t_transit_s={:.6} t_10_s={:.6} t_50_s={:.6} t_90_s={:.6} arrival_error={:.6} arrival_tolerance={:.6} arrival_pass={} spread_error={:.6} spread_tolerance={:.6} spread_pass={} error={:.6} tolerance={:.6} pass={}",
            outcome.binding,
            outcome.n_pipe_cells,
            outcome.open_inlet_supported,
            outcome.t_transit_s,
            outcome.t_10_s,
            outcome.t_50_s,
            outcome.t_90_s,
            outcome.arrival_error,
            outcome.arrival_tolerance,
            outcome.arrival_pass(),
            outcome.spread_error,
            outcome.spread_tolerance,
            outcome.spread_pass(),
            outcome.spread_error,
            outcome.spread_tolerance,
            outcome.pass()
        );
        assert!(
            0.0 < outcome.t_10_s
                && outcome.t_10_s <= outcome.t_50_s
                && outcome.t_50_s <= outcome.t_90_s,
            "invalid upwind breakthrough ordering at N={n_cells}"
        );
        upwind_spread_by_n.push((n_cells, outcome.spread_error));
    }
    for pair in upwind_spread_by_n.windows(2) {
        assert!(
            pair[1].1 < pair[0].1,
            "upwind spread should decrease with N: {pair:?}"
        );
    }

    let mut limited_spread_by_n = Vec::new();
    for n_cells in [32_u32, 64, 128] {
        let outcome = run_hot_front_oracle_distributed(n_cells, OpenPipeScheme::LimitedExplicit);
        println!(
            "ORACLE hot_front_open_limited binding={} n_cells={} open_inlet_supported={} t_transit_s={:.6} t_10_s={:.6} t_50_s={:.6} t_90_s={:.6} arrival_error={:.6} arrival_tolerance={:.6} arrival_pass={} spread_error={:.6} spread_tolerance={:.6} spread_pass={} error={:.6} tolerance={:.6} pass={}",
            outcome.binding,
            outcome.n_pipe_cells,
            outcome.open_inlet_supported,
            outcome.t_transit_s,
            outcome.t_10_s,
            outcome.t_50_s,
            outcome.t_90_s,
            outcome.arrival_error,
            outcome.arrival_tolerance,
            outcome.arrival_pass(),
            outcome.spread_error,
            outcome.spread_tolerance,
            outcome.spread_pass(),
            outcome.spread_error,
            outcome.spread_tolerance,
            outcome.pass()
        );
        assert!(
            0.0 < outcome.t_10_s
                && outcome.t_10_s <= outcome.t_50_s
                && outcome.t_50_s <= outcome.t_90_s,
            "invalid limited-reconstruction breakthrough ordering at N={n_cells}"
        );
        limited_spread_by_n.push((n_cells, outcome.spread_error));
    }
    for pair in limited_spread_by_n.windows(2) {
        assert!(
            pair[1].1 < pair[0].1,
            "limited-reconstruction spread should decrease with N: {pair:?}"
        );
    }
}

#[test]
fn oracle_3_two_leg_thermosiphon_steady_flow() {
    let outcome = run_thermosiphon_oracle_finite_loop();
    println!(
        "ORACLE thermosiphon binding=FiniteLiquidLoop q_sim_m3_s={:.9e} q_analytic_m3_s={:.9e} buoyancy_head_pa={:.6} loop_resistance_pa_s_m3={:.6e} re_hot={:.2} re_cold={:.2} error={:.6} tolerance={:.6} pass={}",
        outcome.q_sim_m3_s,
        outcome.q_analytic_m3_s,
        outcome.buoyancy_head_pa,
        outcome.loop_resistance_pa_s_m3,
        outcome.re_hot,
        outcome.re_cold,
        outcome.rel_err,
        outcome.tolerance,
        outcome.pass
    );
    assert!(
        outcome.pass,
        "thermosiphon oracle failed: error={:.6} > tolerance={:.6}",
        outcome.rel_err, outcome.tolerance
    );
}

#[test]
fn decision_record_matches_live_oracles_and_planted_inconsistent_record_fails() {
    let cool = run_cooldown_oracle_finite_loop();
    let hf = run_hot_front_oracle_finite_loop();
    let thermo = run_thermosiphon_oracle_finite_loop();

    let path = decision_record_path();
    let markdown = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("failed to read decision record {}: {err}", path.display()));

    let validated = validate_decision_record(&markdown, Some((&cool, &hf, &thermo)))
        .expect("committed decision record must pass consistency and live-oracle check");
    println!(
        "DECISION_RECORD_CHECK status=pass revision={} decision={:?} failing_oracles={:?} targets_verified={} oracles_verified={}",
        validated.revision,
        validated.decision,
        validated.failing_oracles,
        validated.targets.len(),
        validated.oracles.len()
    );

    run_planted_negative_controls(&markdown, &validated, &cool, &hf, &thermo);
}
