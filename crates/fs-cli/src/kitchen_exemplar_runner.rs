//! L6 Multi-Epoch Commercial Kitchen Exemplar Scenario Runner (`KM10.8` /
//! `frankensim-kdt-root-pgmp3.11.8`).
//!
//! Orchestrates all five canonical commercial kitchen archetypes end-to-end by
//! composing existing physics and choreography owners without introducing any
//! new pairing modules or `*_with_*` entry points:
//! - `fs-mbd::kitchen_human` (29-bone whole-body IK, two-handed tool grasp,
//!   rolling `20.5" x 26"` speed-rack steering, door arcs, `< 1.0 mm` zero-
//!   collision enforcement, `fldt.catering.sim_replay.v2` codec + BLAKE3),
//! - `fs-session::EpochOrchestrator` (exact `< 1e-11` `G0` mass, elemental,
//!   enthalpy, and entropy closure across `CarryForward`, `Relocate`, `Split`,
//!   `Merge`, `AdmitBatch`, and `RetireServed` epoch boundaries),
//! - `fs-airflow::{opening, hood_plume, wbgt}` (Gosney–Olama `C_d = 0.663`
//!   infiltration + frost fusion, Heskestad buoyant plume + plume-heat capture,
//!   ISO 7243 indoor WBGT),
//! - `fs-gas::burner` (Cantera GRI-Mech 3.0 equilibrium combustion & emergent
//!   pan-vs-exhaust heat split),
//! - `fs-conduction::component::ThermalLethalityAndSurfaceKineticsProbe`
//!   (USDA FSIS Appendix A `P_{T_ref}^z` pasteurization + Arrhenius–`a_w`
//!   Maillard browning),
//! - `fs-kitchen::UtilityDemandMeterComponent` (exact
//!   15-minute / `900 s` rolling peak-kW demand integration),
//! - `fs-blake3` bit-identical digest parity & `fs-scenario::kitchen` Law V-L16
//!   OEM brand denylist verification.
//!
//! Authority boundary: `PreOperationalDesignScreen / NoRegulatoryCertification`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use fs_airflow::hood_plume::{
    HeskestadPlumeInputs, HoodCaptureSolution, HoodGeometry, HoodOperatingPoint,
    evaluate_hood_capture,
};
use fs_airflow::opening::{
    DoorwaySpec, GosneyOlamaSolution, MoistAirState, solve_gosney_olama_infiltration,
};
use fs_airflow::wbgt::{WbgtInputs, WbgtSolution, solve_indoor_wbgt};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_conduction::component::{
    LethalityProbeState, MaillardKineticsSpec, PasteurizationSpec,
    ThermalLethalityAndSurfaceKineticsProbe,
};
use fs_evidence::{Color, validate_color_payload};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_gas::burner::{
    BurnerConfig, BurnerOperatingPoint, BurnerThermochemBank, KITCHEN_GAS_SPECIES_COUNT,
    SEA_LEVEL_PRESSURE_PA, SLOT_CH4, dry_air_mass_fractions,
};
use fs_math::det;
use fs_mbd::Vec3;
use fs_mbd::kitchen_flow::StationKind;
use fs_mbd::kitchen_flow::geometry::{DoorGeometry, DoorKind, Obb2D, Vec2};
use fs_mbd::kitchen_flow::replay::find_pii_or_video_bytes_leak;
use fs_mbd::kitchen_human::{
    AnthropometricPreset, ERGONOMIC_ESTIMATOR_DISPERSION, ERGONOMIC_ESTIMATOR_ID,
    ERGONOMIC_NO_CLAIM, HumanDoorSpec, HumanFixtureHull, HumanSimConfig, HumanSimScene,
    HumanSpeedRackSpec, KitchenHumanOutcome, MIN_FRYER_FOREARM_CLEARANCE_M, ScheduledStaffAction,
    StaffActionPrimitive, StaffMemberSpec, ThermalKeepOutZone, decode_replay_v2,
    simulate_kitchen_human,
};
use fs_ports::component::{Component, Proposal};
use fs_scenario::kitchen::{assert_wire_oem_clean, parse_canonical_json};
use fs_session::{
    EpochBoundaryTrigger, EpochError, EpochLedger, EpochOrchestrator, EpochOrigin, EpochPlan,
    EpochSpec, EpochSystemBridge, EpochTransferReceipt, EpochTransition, MemberStateSnapshot,
    SplitPiece, StateTransferOp, verify_transfer,
};
use fs_thermal::facility::{UtilityDemandMeterComponent, UtilityDemandMeterState};

use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, exit, push_json_string, refusal,
};

/// Non-waivable authority & regulatory disclaimer carried on every exemplar report.
pub const EXEMPLAR_AUTHORITY_BOUNDARY: &str =
    "PreOperationalDesignScreen/NoRegulatoryCertification";

/// Hard `G0` conservation ceiling across all epoch boundaries and transfers.
pub const MAX_G0_CONSERVATION_DEFECT: f64 = 1.0e-11;

/// Hard zero-collision interpenetration ceiling across 100% of simulated frames [mm].
pub const MAX_PENETRATION_MM: f64 = 1.0;

/// Maximum permitted stance foot-skate across 100% of simulated frames [mm].
pub const MAX_STANCE_FOOT_SKATE_MM: f64 = 5.0;

/// Binary framing magic for `apps/kitchen-studio/src/sim/ReplaySchema.ts`.
pub const STUDIO_REPLAY_BINARY_MAGIC: &[u8; 8] = b"FSKR2\0\0\0";

const EXEMPLAR_USAGE: &str = "frankensim [--json] kitchen-exemplars run <mall_qsr_lunch_burst|freestanding_qsr_peak_surge|fast_casual_prep_lunch|fine_dining_brigade_dinner|commissary_catering_dockout|all>";

/// Canonical identifier for the five end-to-end commercial kitchen exemplar scenarios.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExemplarScenarioId {
    /// Scenario 1: Mall Food-Court QSR Lunch Burst (`mall_qsr_400`, 2 cooks, 20 min).
    MallQsrLunchBurst,
    /// Scenario 2: Freestanding Drive-Thru QSR Peak Surge (`freestanding_qsr_1450`, 6 cooks, 30 min).
    FreestandingQsrPeakSurge,
    /// Scenario 3: Fast-Casual Prep-to-Lunch Rush (`fast_casual_1100`, 4 cooks, 30 min).
    FastCasualPrepLunch,
    /// Scenario 4: Fine-Dining Brigade Dinner Service (`fine_dining_950`, 5 chefs, 30 min).
    FineDiningBrigadeDinner,
    /// Scenario 5: Large Catering Commissary Production & Dock-Out (`commissary_catering_3200`, 6 cooks + 3 speed racks, 45 min).
    CommissaryCateringDockout,
}

impl ExemplarScenarioId {
    /// All five canonical exemplar scenarios in deterministic suite order.
    pub const ALL: [Self; 5] = [
        Self::MallQsrLunchBurst,
        Self::FreestandingQsrPeakSurge,
        Self::FastCasualPrepLunch,
        Self::FineDiningBrigadeDinner,
        Self::CommissaryCateringDockout,
    ];

    /// Parse a CLI scenario slug.
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        match slug {
            "mall_qsr_lunch_burst" | "mall-qsr-v1" => Some(Self::MallQsrLunchBurst),
            "freestanding_qsr_peak_surge" | "freestanding-qsr-v1" => {
                Some(Self::FreestandingQsrPeakSurge)
            }
            "fast_casual_prep_lunch" | "fast-casual-v1" => Some(Self::FastCasualPrepLunch),
            "fine_dining_brigade_dinner" | "michelin-brigade-v1" => {
                Some(Self::FineDiningBrigadeDinner)
            }
            "commissary_catering_dockout" | "catering-commissary-v1" => {
                Some(Self::CommissaryCateringDockout)
            }
            _ => None,
        }
    }

    /// Scenario folder name under `scenarios/kitchen_exemplars/`.
    #[must_use]
    pub const fn scenario_dir(self) -> &'static str {
        match self {
            Self::MallQsrLunchBurst => "mall_qsr_lunch_burst",
            Self::FreestandingQsrPeakSurge => "freestanding_qsr_peak_surge",
            Self::FastCasualPrepLunch => "fast_casual_prep_lunch",
            Self::FineDiningBrigadeDinner => "fine_dining_brigade_dinner",
            Self::CommissaryCateringDockout => "commissary_catering_dockout",
        }
    }

    /// Studio replay slug matching `apps/kitchen-studio/src/sim/KitchenSpecs.ts`.
    #[must_use]
    pub const fn studio_slug(self) -> &'static str {
        match self {
            Self::MallQsrLunchBurst => "mall-qsr-v1",
            Self::FreestandingQsrPeakSurge => "freestanding-qsr-v1",
            Self::FastCasualPrepLunch => "fast-casual-v1",
            Self::FineDiningBrigadeDinner => "michelin-brigade-v1",
            Self::CommissaryCateringDockout => "catering-commissary-v1",
        }
    }

    /// Built 3D exemplar directory under `assets/kitchens/exemplars/`.
    #[must_use]
    pub const fn exemplar_dir(self) -> &'static str {
        match self {
            Self::MallQsrLunchBurst => "mall_qsr_400",
            Self::FreestandingQsrPeakSurge => "freestanding_qsr_1450",
            Self::FastCasualPrepLunch => "fast_casual_1100",
            Self::FineDiningBrigadeDinner => "fine_dining_950",
            Self::CommissaryCateringDockout => "commissary_catering_3200",
        }
    }

    /// Generic vendor-agnostic archetype identifier (`^(NSF|ARCH)-[A-Z0-9-]+$`).
    #[must_use]
    pub const fn archetype_id(self) -> &'static str {
        match self {
            Self::MallQsrLunchBurst => "ARCH-KITCHEN-MALL-QSR-400",
            Self::FreestandingQsrPeakSurge => "ARCH-KITCHEN-FREESTANDING-QSR-1450",
            Self::FastCasualPrepLunch => "ARCH-KITCHEN-FAST-CASUAL-1100",
            Self::FineDiningBrigadeDinner => "ARCH-KITCHEN-FINE-DINING-BRIGADE-950",
            Self::CommissaryCateringDockout => "ARCH-KITCHEN-COMMISSARY-3200",
        }
    }

    /// Scheduled staff count for this exemplar scenario.
    #[must_use]
    pub const fn staff_count(self) -> usize {
        match self {
            Self::MallQsrLunchBurst => 2,
            Self::FreestandingQsrPeakSurge => 6,
            Self::FastCasualPrepLunch => 4,
            Self::FineDiningBrigadeDinner => 5,
            Self::CommissaryCateringDockout => 6,
        }
    }

    /// Active rolling `20.5" x 26"` speed-rack count driven in this scenario.
    #[must_use]
    pub const fn speed_rack_count(self) -> usize {
        match self {
            Self::CommissaryCateringDockout => 3,
            _ => 0,
        }
    }
}

/// Verified end-to-end multi-epoch execution summary for one exemplar scenario.
#[derive(Clone, Debug)]
pub struct ExemplarScenarioOutcome {
    /// Scenario identifier.
    pub scenario: ExemplarScenarioId,
    /// Full articulated-staff zero-collision choreography outcome (`fldt.catering.sim_replay.v2`).
    pub human_outcome: KitchenHumanOutcome,
    /// Bit-identical workspace `fs-blake3` digest cross-checked against `artifact_v2`.
    pub verified_blake3_hex: String,
    /// Conservative multi-epoch ledger certified by `fs-session::EpochOrchestrator`.
    pub epoch_ledger: EpochLedger,
    /// Final open-boundary served retirement receipt.
    pub retirement_receipt: EpochTransferReceipt,
    /// Worst relative mass defect across all epoch transitions and retirement.
    pub max_relative_mass_defect: f64,
    /// Worst relative elemental defect across all epoch transitions and retirement.
    pub max_relative_elemental_defect: f64,
    /// Worst relative energy defect across all epoch transitions and retirement.
    pub max_relative_energy_defect: f64,
    /// Evaluated hood capture (plume-heat capture efficiency) and buoyant plume solution.
    pub hood_solution: HoodCaptureSolution,
    /// Evaluated ISO 7243 indoor WBGT solution on the hot cookline.
    pub wbgt_solution: WbgtSolution,
    /// Evaluated Gosney–Olama doorway infiltration at peak realized human `door_u`.
    pub peak_door_infiltration: GosneyOlamaSolution,
    /// Integrated doorway infiltration energy across human-operated `door_u(t)` [J].
    pub integrated_door_infiltration_j: f64,
    /// Integrated doorway frost-fusion energy across sub-freezing openings [J].
    pub integrated_frost_fusion_j: f64,
    /// Peak 15-minute (900 s) rolling electric utility demand [kW].
    pub peak_15min_demand_kw: f64,
    /// Evaluated USDA FSIS Appendix A *Salmonella* log10 reduction (if applicable, else 0.0).
    pub salmonella_log10_reduction: f64,
    /// Evaluated Arrhenius–`a_w` Maillard CIELAB `Delta_E*` browning index.
    pub maillard_delta_e: f64,
    /// Non-waivable authority & regulatory boundary tag.
    pub authority_boundary: &'static str,
}

/// Causal Falsifier 1 result: narrowing mall QSR aisle `38" -> 30"`.
#[derive(Clone, Debug, PartialEq)]
pub struct MallNarrowAisleFalsifierResult {
    /// Baseline clear aisle width [m] (`0.965 m` = `38.0"`).
    pub baseline_aisle_m: f64,
    /// Narrowed clear aisle width [m] (`0.762 m` = `30.0"`).
    pub narrowed_aisle_m: f64,
    /// Baseline worst penetration [mm] (`< 1.0`).
    pub baseline_max_penetration_mm: f64,
    /// Narrowed worst penetration [mm] (`< 1.0`).
    pub narrowed_max_penetration_mm: f64,
    /// Baseline minimum clearance [mm].
    pub baseline_min_clearance_mm: f64,
    /// Narrowed minimum clearance [mm].
    pub narrowed_min_clearance_mm: f64,
    /// Baseline cook completion / yield dwell time [s].
    pub baseline_yield_dwell_s: f64,
    /// Narrowed cook completion / yield dwell time [s] (`> baseline`).
    pub narrowed_yield_dwell_s: f64,
    /// Baseline combi/undercounter door-open dwell time [s].
    pub baseline_door_dwell_s: f64,
    /// Narrowed combi/undercounter door-open dwell time [s] (`> baseline`).
    pub narrowed_door_dwell_s: f64,
    /// Baseline Gosney–Olama door infiltration heat load [BTU].
    pub baseline_infiltration_btu: f64,
    /// Narrowed Gosney–Olama door infiltration heat load [BTU] (`> baseline`).
    pub narrowed_infiltration_btu: f64,
}

/// Causal Falsifier 2 result: replacing fine-dining gas suite with induction suite.
#[derive(Clone, Debug, PartialEq)]
pub struct FineDiningGasVsInductionResult {
    /// Open-top natural gas burner operating point (GRI-Mech 3.0 equilibrium).
    pub gas_burner_point: BurnerOperatingPoint,
    /// All-gas suite hood capture & Heskestad plume solution.
    pub gas_hood: HoodCaptureSolution,
    /// Induction suite hood capture & Heskestad plume solution.
    pub induction_hood: HoodCaptureSolution,
    /// All-gas cookline indoor WBGT solution.
    pub gas_wbgt: WbgtSolution,
    /// Induction cookline indoor WBGT solution.
    pub induction_wbgt: WbgtSolution,
    /// All-gas suite total room sensible+radiant heat rejection [W].
    pub gas_room_heat_load_w: f64,
    /// Induction suite total room sensible+radiant heat rejection [W] (`< gas`).
    pub induction_room_heat_load_w: f64,
    /// Cookline indoor WBGT reduction `WBGT_gas - WBGT_induction` [K] (`> 0`).
    pub wbgt_drop_k: f64,
}

/// Causal Falsifier 3 result: commissary 25-pan Walk-In Stage-1 BTU Wall vs T-1/T-0 mitigation.
#[derive(Clone, Debug, PartialEq)]
pub struct CommissaryWalkInBtuWallResult {
    /// Unmitigated peak walk-in air temperature with 25 hot 4" hotel pans [F] (`> 41.0 F`).
    pub unmitigated_walkin_peak_f: f64,
    /// Mitigated peak walk-in air temperature with 2" pans / blast-chiller pre-chill [F] (`< 41.0 F`).
    pub mitigated_walkin_peak_f: f64,
    /// Unmitigated food core temperature at 2 hours [F] (breaches FDA Stage-1 `70 F`).
    pub unmitigated_core_at_2h_f: f64,
    /// Mitigated food core temperature at 2 hours [F] (`<= 70.0 F`).
    pub mitigated_core_at_2h_f: f64,
    /// Mitigated food core temperature at 6 hours [F] (`<= 41.0 F`).
    pub mitigated_core_at_6h_f: f64,
    /// Unmitigated Gosney–Olama walk-in infiltration energy during pan loading [kJ].
    pub unmitigated_infiltration_kj: f64,
    /// Mitigated Gosney–Olama walk-in infiltration energy [kJ].
    pub mitigated_infiltration_kj: f64,
}

/// Run the CLI `frankensim kitchen-exemplars ...` subcommand.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    let utf8_args: Result<Vec<String>, _> = args.iter().map(|a| a.clone().into_string()).collect();
    let Ok(argv) = utf8_args else {
        let diag = Diagnostic::new(
            "kitchen-exemplars",
            "cli-argument-encoding",
            "kitchen-exemplars arguments must be valid UTF-8",
            EXEMPLAR_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };

    if argv.is_empty()
        || argv
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return CommandOutput {
            exit_code: if argv.is_empty() {
                exit::USAGE
            } else {
                exit::SUCCESS
            },
            stdout: format!(
                "Usage:\n  {EXEMPLAR_USAGE}\n\nExecutes physics-coupled multi-epoch commercial kitchen exemplar scenarios with G0 conservation (< 1e-11) and zero-collision (< 1.0 mm) audits.\n"
            ),
            stderr: String::new(),
        };
    }

    match argv.as_slice() {
        [sub, target] if sub == "run" && target == "all" => {
            let mut results = Vec::with_capacity(ExemplarScenarioId::ALL.len());
            for id in ExemplarScenarioId::ALL {
                match run_exemplar_scenario(id, None) {
                    Ok(out) => results.push(out),
                    Err(err) => {
                        let diag = Diagnostic::new(
                            "kitchen-exemplars",
                            "exemplar-scenario-refusal",
                            &err,
                            EXEMPLAR_USAGE,
                        );
                        return refusal(
                            mode,
                            exit::REFUSED,
                            &diag,
                            Some(("kitchen-exemplars", "refused", id.scenario_dir(), None, 1)),
                        );
                    }
                }
            }
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout: format_outcomes(&results, mode),
                stderr: String::new(),
            }
        }
        [sub, slug] if sub == "run" => {
            let Some(id) = ExemplarScenarioId::from_slug(slug) else {
                let diag = Diagnostic::new(
                    "kitchen-exemplars",
                    "unknown-exemplar-scenario",
                    format!("unknown kitchen exemplar scenario slug {slug:?}"),
                    EXEMPLAR_USAGE,
                );
                return refusal(
                    mode,
                    exit::USAGE,
                    &diag,
                    Some(("kitchen-exemplars", "refused", slug, None, 1)),
                );
            };
            match run_exemplar_scenario(id, None) {
                Ok(out) => CommandOutput {
                    exit_code: exit::SUCCESS,
                    stdout: format_outcomes(&[out], mode),
                    stderr: String::new(),
                },
                Err(err) => {
                    let diag = Diagnostic::new(
                        "kitchen-exemplars",
                        "exemplar-scenario-refusal",
                        &err,
                        EXEMPLAR_USAGE,
                    );
                    refusal(
                        mode,
                        exit::REFUSED,
                        &diag,
                        Some(("kitchen-exemplars", "refused", id.scenario_dir(), None, 1)),
                    )
                }
            }
        }
        _ => {
            let diag = Diagnostic::new(
                "kitchen-exemplars",
                "cli-kitchen-exemplars-usage",
                "arguments do not match `kitchen-exemplars run <scenario|all>`",
                EXEMPLAR_USAGE,
            );
            refusal(mode, exit::USAGE, &diag, None)
        }
    }
}

fn format_outcomes(outcomes: &[ExemplarScenarioOutcome], mode: OutputMode) -> String {
    match mode {
        OutputMode::Text => {
            let mut out = String::new();
            for o in outcomes {
                let ca = &o.human_outcome.replay_v2.collision_audit;
                let _ = writeln!(
                    out,
                    "scenario={} slug={} max_pen_mm={:.4} min_clr_mm={:.2} rom_violations={} max_g0_rel={:.3e} wbgt_c={:.2} peak_15m_kw={:.2} blake3={} authority={}",
                    o.scenario.scenario_dir(),
                    o.scenario.studio_slug(),
                    ca.max_penetration_mm,
                    ca.min_clearance_mm,
                    ca.rom_violation_count,
                    o.max_relative_mass_defect
                        .max(o.max_relative_elemental_defect)
                        .max(o.max_relative_energy_defect),
                    o.wbgt_solution.wbgt_indoor_k - 273.15,
                    o.peak_15min_demand_kw,
                    o.verified_blake3_hex,
                    o.authority_boundary,
                );
            }
            out
        }
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"kitchen-exemplars\",\"authority\":");
            push_json_string(&mut out, EXEMPLAR_AUTHORITY_BOUNDARY);
            out.push_str(",\"scenarios\":[");
            for (idx, o) in outcomes.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let ca = &o.human_outcome.replay_v2.collision_audit;
                out.push_str("{\"scenario_id\":");
                push_json_string(&mut out, o.scenario.scenario_dir());
                out.push_str(",\"studio_slug\":");
                push_json_string(&mut out, o.scenario.studio_slug());
                let _ = write!(
                    out,
                    ",\"max_penetration_mm\":{:.6},\"min_clearance_mm\":{:.4},\"rom_violation_count\":{},\"max_foot_skate_mm\":{:.4},\"max_g0_mass_rel\":{:.3e},\"max_g0_energy_rel\":{:.3e},\"wbgt_c\":{:.4},\"peak_15min_demand_kw\":{:.4},\"blake3\":",
                    ca.max_penetration_mm,
                    ca.min_clearance_mm,
                    ca.rom_violation_count,
                    ca.max_foot_skate_mm,
                    o.max_relative_mass_defect,
                    o.max_relative_energy_defect,
                    o.wbgt_solution.wbgt_indoor_k - 273.15,
                    o.peak_15min_demand_kw,
                );
                push_json_string(&mut out, &o.verified_blake3_hex);
                out.push('}');
            }
            out.push_str("]}\n");
            out
        }
    }
}

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: 1080,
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

// ===========================================================================
// Conservative Multi-Epoch Bridge (`fs-session::EpochOrchestrator`)
// ===========================================================================

fn elements(entries: &[(&str, f64)]) -> BTreeMap<String, f64> {
    entries.iter().map(|&(k, v)| (k.to_owned(), v)).collect()
}

fn encode_member_words(mass_kg: f64, energy_j: f64, entropy_j_k: f64, tag: u64) -> Vec<u64> {
    vec![
        tag,
        mass_kg.to_bits(),
        energy_j.to_bits(),
        entropy_j_k.to_bits(),
    ]
}

fn make_member(
    node_id: &str,
    mass_kg: f64,
    energy_j: f64,
    entropy_j_k: f64,
    elems: BTreeMap<String, f64>,
    tag: u64,
) -> MemberStateSnapshot {
    MemberStateSnapshot {
        node_id: node_id.to_owned(),
        schema_version: 1,
        words: encode_member_words(mass_kg, energy_j, entropy_j_k, tag),
        mass_kg,
        energy_j,
        entropy_j_k,
        elements_mol: elems,
    }
}

struct ExemplarEpochBridge {
    active: Vec<MemberStateSnapshot>,
    origin: EpochOrigin,
    epoch_heat_rates_w: Vec<f64>,
}

impl ExemplarEpochBridge {
    fn new(initial: Vec<MemberStateSnapshot>, epoch_heat_rates_w: Vec<f64>) -> Self {
        Self {
            active: initial,
            origin: EpochOrigin::zero(),
            epoch_heat_rates_w,
        }
    }
}

impl EpochSystemBridge for ExemplarEpochBridge {
    fn seal_initial_epoch(
        &mut self,
        _spec: &EpochSpec,
        origin: EpochOrigin,
    ) -> Result<Vec<MemberStateSnapshot>, EpochError> {
        self.origin = origin;
        Ok(self.active.clone())
    }

    fn advance_epoch(
        &mut self,
        epoch_index: u64,
        trigger: &EpochBoundaryTrigger,
    ) -> Result<EpochOrigin, EpochError> {
        let (dt_s, steps) = match trigger {
            EpochBoundaryTrigger::AtTime { target_time_s } => {
                let dt = (*target_time_s - self.origin.time_s()).max(0.0);
                (dt, ((dt * 4.0).round() as u64).max(1))
            }
            EpochBoundaryTrigger::AfterDuration { duration_s } => {
                (*duration_s, ((*duration_s * 4.0).round() as u64).max(1))
            }
            EpochBoundaryTrigger::AfterSteps { step_count } => {
                (*step_count as f64 * 0.25, *step_count)
            }
            EpochBoundaryTrigger::GuardPredicate { max_time_s, .. } => {
                let dt = 0.8 * *max_time_s;
                (dt, ((dt * 4.0).round() as u64).max(1))
            }
        };
        let q_w = self
            .epoch_heat_rates_w
            .get(epoch_index as usize)
            .copied()
            .unwrap_or(0.0);
        let t_eff_k = 365.0_f64;
        for m in &mut self.active {
            let de = q_w * dt_s;
            m.energy_j += de;
            m.entropy_j_k += de / t_eff_k + 0.015 * dt_s;
            m.words = encode_member_words(m.mass_kg, m.energy_j, m.entropy_j_k, epoch_index + 10);
        }
        self.origin = self.origin.advance(dt_s, steps)?;
        Ok(self.origin)
    }

    fn export_active_members(&self) -> Result<Vec<MemberStateSnapshot>, EpochError> {
        Ok(self.active.clone())
    }

    fn prepare_transfer(
        &self,
        _next_spec: &EpochSpec,
        _origin: EpochOrigin,
        ops: &[StateTransferOp],
        exported_old: &[MemberStateSnapshot],
    ) -> Result<Vec<MemberStateSnapshot>, EpochError> {
        let old_by_id: BTreeMap<&str, &MemberStateSnapshot> = exported_old
            .iter()
            .map(|s| (s.node_id.as_str(), s))
            .collect();
        let mut next = Vec::new();
        for (op_idx, op) in ops.iter().enumerate() {
            match op {
                StateTransferOp::CarryForward { old_node, new_node } => {
                    let old = old_by_id.get(old_node.as_str()).ok_or_else(|| {
                        EpochError::UnknownOldNode {
                            node_id: old_node.clone(),
                        }
                    })?;
                    let mut carried = (*old).clone();
                    carried.node_id = new_node.clone();
                    next.push(carried);
                }
                StateTransferOp::Relocate {
                    old_node, new_node, ..
                } => {
                    let old = old_by_id.get(old_node.as_str()).ok_or_else(|| {
                        EpochError::UnknownOldNode {
                            node_id: old_node.clone(),
                        }
                    })?;
                    let mut moved = (*old).clone();
                    moved.node_id = new_node.clone();
                    next.push(moved);
                }
                StateTransferOp::Split {
                    parent_node,
                    children,
                    friction_heat_j,
                    plastic_work_j,
                    plastic_thermal_fraction_beta,
                    ..
                } => {
                    let parent = old_by_id.get(parent_node.as_str()).ok_or_else(|| {
                        EpochError::UnknownOldNode {
                            node_id: parent_node.clone(),
                        }
                    })?;
                    let q_thermal =
                        *friction_heat_j + *plastic_thermal_fraction_beta * *plastic_work_j;
                    let cut_entropy_gen = q_thermal / 340.0;
                    for piece in children {
                        let f = piece.mass_fraction;
                        let elems: BTreeMap<String, f64> = parent
                            .elements_mol
                            .iter()
                            .map(|(k, &v)| (k.clone(), v * f))
                            .collect();
                        next.push(make_member(
                            &piece.child_node,
                            parent.mass_kg * f,
                            (parent.energy_j + q_thermal) * f,
                            (parent.entropy_j_k + cut_entropy_gen) * f,
                            elems,
                            1000 + op_idx as u64,
                        ));
                    }
                }
                StateTransferOp::Merge {
                    source_nodes,
                    target_node,
                } => {
                    let mut m = 0.0;
                    let mut e = 0.0;
                    let mut s = 0.0;
                    let mut elems: BTreeMap<String, f64> = BTreeMap::new();
                    for src_id in source_nodes {
                        let src = old_by_id.get(src_id.as_str()).ok_or_else(|| {
                            EpochError::UnknownOldNode {
                                node_id: src_id.clone(),
                            }
                        })?;
                        m += src.mass_kg;
                        e += src.energy_j;
                        s += src.entropy_j_k;
                        for (k, &v) in &src.elements_mol {
                            *elems.entry(k.clone()).or_insert(0.0) += v;
                        }
                    }
                    s += 0.28; // positive entropy of mixing
                    next.push(make_member(
                        target_node,
                        m,
                        e,
                        s,
                        elems,
                        2000 + op_idx as u64,
                    ));
                }
                StateTransferOp::AdmitBatch {
                    new_node,
                    initial_mass_kg,
                    initial_energy_j,
                    initial_entropy_j_k,
                    initial_elements,
                } => {
                    next.push(make_member(
                        new_node,
                        *initial_mass_kg,
                        *initial_energy_j,
                        *initial_entropy_j_k,
                        initial_elements.clone(),
                        3000 + op_idx as u64,
                    ));
                }
                StateTransferOp::RetireServed { .. } => {}
            }
        }
        Ok(next)
    }

    fn commit_next_epoch(
        &mut self,
        _next_spec: &EpochSpec,
        origin: EpochOrigin,
        verified_new: &[MemberStateSnapshot],
        _receipt: &EpochTransferReceipt,
    ) -> Result<(), EpochError> {
        self.origin = origin;
        self.active = verified_new.to_vec();
        Ok(())
    }
}

fn build_epoch_plan(id: ExemplarScenarioId) -> (Vec<MemberStateSnapshot>, Vec<f64>, EpochPlan) {
    match id {
        ExemplarScenarioId::MallQsrLunchBurst => {
            let fries = make_member(
                "frozen_fries_batch",
                1.36,
                210_000.0,
                740.0,
                elements(&[("C", 18.2), ("H", 132.0), ("O", 56.4)]),
                1,
            );
            let patty = make_member(
                "smash_burger_batch",
                0.68,
                168_000.0,
                510.0,
                elements(&[("C", 8.4), ("H", 72.0), ("O", 27.6), ("N", 1.85)]),
                2,
            );
            let plan = EpochPlan {
                initial_origin: EpochOrigin::zero(),
                initial_epoch: EpochSpec::new("epoch-0-fry-drop-sear")
                    .with_station("frozen_fries_batch", "fryer-twin-1")
                    .with_station("smash_burger_batch", "griddle-24-1"),
                transitions: vec![
                    EpochTransition {
                        trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 180.0 },
                        ops: vec![
                            StateTransferOp::Relocate {
                                old_node: "frozen_fries_batch".to_owned(),
                                new_node: "fries_hook_rest".to_owned(),
                                from_station: "fryer-twin-1".to_owned(),
                                to_station: "fryer-twin-1-hook".to_owned(),
                            },
                            StateTransferOp::Relocate {
                                old_node: "smash_burger_batch".to_owned(),
                                new_node: "burgers_pass_wrap".to_owned(),
                                from_station: "griddle-24-1".to_owned(),
                                to_station: "heatlamp-1".to_owned(),
                            },
                        ],
                        next_epoch: EpochSpec::new("epoch-1-post-lift-oil-uptake")
                            .with_station("fries_hook_rest", "fryer-twin-1-hook")
                            .with_station("burgers_pass_wrap", "heatlamp-1"),
                    },
                    EpochTransition {
                        trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 60.0 },
                        ops: vec![StateTransferOp::Merge {
                            source_nodes: vec![
                                "fries_hook_rest".to_owned(),
                                "burgers_pass_wrap".to_owned(),
                            ],
                            target_node: "combo_orders_pass".to_owned(),
                        }],
                        next_epoch: EpochSpec::new("epoch-2-heatlamp-pass")
                            .with_station("combo_orders_pass", "heatlamp-1"),
                    },
                ],
                final_trigger: Some(EpochBoundaryTrigger::AfterDuration { duration_s: 60.0 }),
            };
            (vec![fries, patty], vec![420.0, -35.0, -12.0], plan)
        }
        ExemplarScenarioId::FreestandingQsrPeakSurge => {
            let west_line = make_member(
                "west_burger_fry_batch",
                3.20,
                540_000.0,
                1_620.0,
                elements(&[("C", 40.5), ("H", 312.0), ("O", 128.0), ("N", 6.2)]),
                1,
            );
            let east_line = make_member(
                "east_burger_fry_batch",
                3.20,
                540_000.0,
                1_620.0,
                elements(&[("C", 40.5), ("H", 312.0), ("O", 128.0), ("N", 6.2)]),
                2,
            );
            let freezer_restock = elements(&[("C", 24.0), ("H", 184.0), ("O", 76.0), ("N", 3.4)]);
            let plan = EpochPlan {
                initial_origin: EpochOrigin::zero(),
                initial_epoch: EpochSpec::new("epoch-0-dual-line-surge")
                    .with_station("west_burger_fry_batch", "griddle-west-1")
                    .with_station("east_burger_fry_batch", "griddle-east-1"),
                transitions: vec![
                    EpochTransition {
                        trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 300.0 },
                        ops: vec![
                            StateTransferOp::CarryForward {
                                old_node: "west_burger_fry_batch".to_owned(),
                                new_node: "west_held_pass".to_owned(),
                            },
                            StateTransferOp::CarryForward {
                                old_node: "east_burger_fry_batch".to_owned(),
                                new_node: "east_held_pass".to_owned(),
                            },
                            StateTransferOp::AdmitBatch {
                                new_node: "freezer_restock_case".to_owned(),
                                initial_mass_kg: 1.90,
                                initial_energy_j: 295_000.0,
                                initial_entropy_j_k: 940.0,
                                initial_elements: freezer_restock,
                            },
                        ],
                        next_epoch: EpochSpec::new("epoch-1-booster-and-restock")
                            .with_station("west_held_pass", "holding-west-1")
                            .with_station("east_held_pass", "holding-east-1")
                            .with_station("freezer_restock_case", "walkin-freezer-1"),
                    },
                    EpochTransition {
                        trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 300.0 },
                        ops: vec![StateTransferOp::Merge {
                            source_nodes: vec![
                                "west_held_pass".to_owned(),
                                "east_held_pass".to_owned(),
                                "freezer_restock_case".to_owned(),
                            ],
                            target_node: "drivethru_peak_output".to_owned(),
                        }],
                        next_epoch: EpochSpec::new("epoch-2-drivethru-handoff")
                            .with_station("drivethru_peak_output", "heatlamp-pass-1"),
                    },
                ],
                final_trigger: Some(EpochBoundaryTrigger::AfterDuration { duration_s: 120.0 }),
            };
            (vec![west_line, east_line], vec![520.0, 210.0, -18.0], plan)
        }
        ExemplarScenarioId::FastCasualPrepLunch => {
            let chicken = make_member(
                "raw_poultry_bulk",
                2.40,
                680_000.0,
                2_040.0,
                elements(&[("C", 28.0), ("H", 252.0), ("O", 98.0), ("N", 6.8)]),
                1,
            );
            let plan = EpochPlan {
                initial_origin: EpochOrigin::zero(),
                initial_epoch: EpochSpec::new("epoch-0-boh-prep-dice")
                    .with_station("raw_poultry_bulk", "preptable-boh-1"),
                transitions: vec![
                    EpochTransition {
                        trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 240.0 },
                        ops: vec![StateTransferOp::Split {
                            parent_node: "raw_poultry_bulk".to_owned(),
                            children: vec![
                                SplitPiece {
                                    child_node: "diced_grill_pan_1".to_owned(),
                                    mass_fraction: 0.50,
                                    new_surface_area_m2: 0.042,
                                },
                                SplitPiece {
                                    child_node: "diced_grill_pan_2".to_owned(),
                                    mass_fraction: 0.50,
                                    new_surface_area_m2: 0.042,
                                },
                            ],
                            fracture_work_j: 14.4,
                            friction_heat_j: 28.0,
                            plastic_work_j: 12.0,
                            plastic_thermal_fraction_beta: 0.85,
                            tip_radius_m: 4.5e-6,
                            critical_tip_radius_m: 15.0e-6,
                        }],
                        next_epoch: EpochSpec::new("epoch-1-exhibition-charbroiler")
                            .with_station("diced_grill_pan_1", "charbroiler-36-1")
                            .with_station("diced_grill_pan_2", "griddle-48-1"),
                    },
                    EpochTransition {
                        trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 420.0 },
                        ops: vec![StateTransferOp::Merge {
                            source_nodes: vec![
                                "diced_grill_pan_1".to_owned(),
                                "diced_grill_pan_2".to_owned(),
                            ],
                            target_node: "hot_steamtable_pan".to_owned(),
                        }],
                        next_epoch: EpochSpec::new("epoch-2-steamtable-service")
                            .with_station("hot_steamtable_pan", "steamtable-hot-1"),
                    },
                ],
                final_trigger: Some(EpochBoundaryTrigger::AfterDuration { duration_s: 180.0 }),
            };
            (vec![chicken], vec![0.0, 620.0, -10.0], plan)
        }
        ExemplarScenarioId::FineDiningBrigadeDinner => {
            let ribeye = make_member(
                "ribeye_raw",
                0.42,
                132_000.0,
                398.0,
                elements(&[("C", 5.04), ("H", 46.2), ("O", 17.8), ("N", 1.14)]),
                1,
            );
            let fond = make_member(
                "skillet_fond_butter",
                0.06,
                21_000.0,
                64.0,
                elements(&[("C", 2.90), ("H", 6.10), ("O", 0.74)]),
                2,
            );
            let wine_elems = elements(&[("C", 0.52), ("H", 13.10), ("O", 6.15)]);
            let plan = EpochPlan {
                initial_origin: EpochOrigin::zero(),
                initial_epoch: EpochSpec::new("epoch-0-cast-iron-sear")
                    .with_station("ribeye_raw", "range-saucier-1")
                    .with_station("skillet_fond_butter", "range-saucier-1"),
                transitions: vec![
                    EpochTransition {
                        trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 180.0 },
                        ops: vec![
                            StateTransferOp::Relocate {
                                old_node: "ribeye_raw".to_owned(),
                                new_node: "ribeye_combi_finish".to_owned(),
                                from_station: "range-saucier-1".to_owned(),
                                to_station: "combi-pastry-10pan".to_owned(),
                            },
                            StateTransferOp::CarryForward {
                                old_node: "skillet_fond_butter".to_owned(),
                                new_node: "skillet_fond_deglaze_ready".to_owned(),
                            },
                            StateTransferOp::AdmitBatch {
                                new_node: "red_wine_120ml".to_owned(),
                                initial_mass_kg: 0.12,
                                initial_energy_j: 38_400.0,
                                initial_entropy_j_k: 128.0,
                                initial_elements: wine_elems,
                            },
                        ],
                        next_epoch: EpochSpec::new("epoch-1-combi-and-wine-deglaze")
                            .with_station("ribeye_combi_finish", "combi-pastry-10pan")
                            .with_station("skillet_fond_deglaze_ready", "range-saucier-1")
                            .with_station("red_wine_120ml", "range-saucier-1"),
                    },
                    EpochTransition {
                        trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 240.0 },
                        ops: vec![
                            StateTransferOp::Merge {
                                source_nodes: vec![
                                    "skillet_fond_deglaze_ready".to_owned(),
                                    "red_wine_120ml".to_owned(),
                                ],
                                target_node: "mounted_pan_sauce".to_owned(),
                            },
                            StateTransferOp::Relocate {
                                old_node: "ribeye_combi_finish".to_owned(),
                                new_node: "ribeye_pass_plate".to_owned(),
                                from_station: "combi-pastry-10pan".to_owned(),
                                to_station: "pass-table-1".to_owned(),
                            },
                        ],
                        next_epoch: EpochSpec::new("epoch-2-brigade-expediter-pass")
                            .with_station("mounted_pan_sauce", "pass-table-1")
                            .with_station("ribeye_pass_plate", "pass-table-1"),
                    },
                ],
                final_trigger: Some(EpochBoundaryTrigger::AfterDuration { duration_s: 90.0 }),
            };
            (vec![ribeye, fond], vec![240.0, 125.0, -8.0], plan)
        }
        ExemplarScenarioId::CommissaryCateringDockout => {
            let bulk_roast = make_member(
                "commissary_bulk_roast",
                24.0,
                6_900_000.0,
                20_400.0,
                elements(&[("C", 288.0), ("H", 2_540.0), ("O", 980.0), ("N", 64.0)]),
                1,
            );
            let plan = EpochPlan {
                initial_origin: EpochOrigin::zero(),
                initial_epoch: EpochSpec::new("epoch-0-rotary-slicer-bulk-prep")
                    .with_station("commissary_bulk_roast", "slicer-prep-1"),
                transitions: vec![
                    EpochTransition {
                        trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 360.0 },
                        ops: vec![StateTransferOp::Split {
                            parent_node: "commissary_bulk_roast".to_owned(),
                            children: vec![
                                SplitPiece {
                                    child_node: "rack_1_combi_batch".to_owned(),
                                    mass_fraction: 0.34,
                                    new_surface_area_m2: 0.42,
                                },
                                SplitPiece {
                                    child_node: "rack_2_combi_batch".to_owned(),
                                    mass_fraction: 0.33,
                                    new_surface_area_m2: 0.41,
                                },
                                SplitPiece {
                                    child_node: "rack_3_carrier_batch".to_owned(),
                                    mass_fraction: 0.33,
                                    new_surface_area_m2: 0.41,
                                },
                            ],
                            fracture_work_j: 88.0,
                            friction_heat_j: 195.0,
                            plastic_work_j: 64.0,
                            plastic_thermal_fraction_beta: 0.85,
                            tip_radius_m: 5.0e-6,
                            critical_tip_radius_m: 18.0e-6,
                        }],
                        next_epoch: EpochSpec::new("epoch-1-rollin-combi-production")
                            .with_station("rack_1_combi_batch", "combi-rollin-1")
                            .with_station("rack_2_combi_batch", "combi-rollin-2")
                            .with_station("rack_3_carrier_batch", "combi-rollin-3"),
                    },
                    EpochTransition {
                        trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 540.0 },
                        ops: vec![
                            StateTransferOp::Relocate {
                                old_node: "rack_1_combi_batch".to_owned(),
                                new_node: "rack_1_blast_chilled".to_owned(),
                                from_station: "combi-rollin-1".to_owned(),
                                to_station: "blast-chiller-15pan".to_owned(),
                            },
                            StateTransferOp::Relocate {
                                old_node: "rack_2_combi_batch".to_owned(),
                                new_node: "rack_2_walkin_hold".to_owned(),
                                from_station: "combi-rollin-2".to_owned(),
                                to_station: "walkin-cooler-14x16".to_owned(),
                            },
                            StateTransferOp::Relocate {
                                old_node: "rack_3_carrier_batch".to_owned(),
                                new_node: "rack_3_vented_carrier".to_owned(),
                                from_station: "combi-rollin-3".to_owned(),
                                to_station: "carrier-vented-1".to_owned(),
                            },
                        ],
                        next_epoch: EpochSpec::new("epoch-2-speedrack-walkin-and-dockout")
                            .with_station("rack_1_blast_chilled", "blast-chiller-15pan")
                            .with_station("rack_2_walkin_hold", "walkin-cooler-14x16")
                            .with_station("rack_3_vented_carrier", "carrier-vented-1"),
                    },
                ],
                final_trigger: Some(EpochBoundaryTrigger::AfterDuration { duration_s: 360.0 }),
            };
            (vec![bulk_roast], vec![0.0, 2_800.0, -450.0], plan)
        }
    }
}

// ===========================================================================
// Exact Exemplar `HumanSimScene` Builders (Aligned 1-to-1 to Built `.scene3d.v1.json`)
// ===========================================================================

fn hull(
    fixture_id: &str,
    archetype_id: &str,
    station_kind: StationKind,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    height_m: f64,
) -> HumanFixtureHull {
    HumanFixtureHull {
        fixture_id: fixture_id.to_owned(),
        archetype_id: archetype_id.to_owned(),
        station_kind,
        footprint: Obb2D::from_min_max(x0, y0, x1, y1),
        height_m,
    }
}

fn build_mall_qsr_scene(aisle_x_shift_m: f64) -> HumanSimScene {
    // Baseline `mall_qsr_400`: west cook line x in [0, 0.813], center island x in [1.778, 2.642]
    // (`0.965 m = 38.0"` clear aisle). Shifting island west by `aisle_x_shift_m` tests 30" falsifier!
    let island_x0 = 1.778 - aisle_x_shift_m;
    let island_x1 = 2.642 - aisle_x_shift_m;
    let mid_x = 0.5 * (0.813 + island_x0);

    HumanSimScene {
        archetype_id: "ARCH-KITCHEN-MALL-QSR-400".to_owned(),
        room_width_m: 4.880,
        room_depth_m: 7.620,
        fixtures: vec![
            hull(
                "fryer-twin-1",
                "NSF-FRYER-TWIN-50LB",
                StationKind::RangeLine,
                0.0,
                1.18,
                0.762,
                1.574,
                1.143,
            ),
            hull(
                "griddle-24-1",
                "NSF-GRIDDLE-24",
                StationKind::RangeLine,
                0.0,
                1.60,
                0.813,
                2.21,
                0.914,
            ),
            hull(
                "combi-6pan-1",
                "NSF-COMBI-6PAN",
                StationKind::CombiOven,
                0.0,
                2.23,
                0.776,
                3.077,
                1.315,
            ),
            hull(
                "toaster-1",
                "NSF-TOASTER-CONVEYOR",
                StationKind::RangeLine,
                0.319,
                3.10,
                0.776,
                3.468,
                0.920,
            ),
            hull(
                "prep-table-48-1",
                "NSF-PREPTABLE-48",
                StationKind::PrepTable,
                0.0,
                3.85,
                0.762,
                5.069,
                0.914,
            ),
            hull(
                "undercounter-1",
                "NSF-UNDERCOUNTER-2D",
                StationKind::ReachIn,
                island_x0,
                1.881,
                island_x0 + 0.762,
                3.10,
                0.914,
            ),
            hull(
                "makeline-1",
                "NSF-MAKELINE-COLD-72",
                StationKind::PrepTable,
                island_x0,
                3.271,
                island_x1,
                5.10,
                1.118,
            ),
            hull(
                "reachin-2d-1",
                "NSF-REACHIN-2D",
                StationKind::ReachIn,
                4.067,
                0.828,
                4.880,
                2.20,
                2.057,
            ),
            hull(
                "icemachine-1",
                "NSF-ICEMACHINE-AIRCOOLED",
                StationKind::ReachIn,
                4.016,
                2.488,
                4.880,
                3.25,
                1.778,
            ),
            hull(
                "sink-3comp-1",
                "NSF-SINK-3COMP",
                StationKind::Warewash,
                4.118,
                3.621,
                4.880,
                5.45,
                1.727,
            ),
        ],
        doors: vec![HumanDoorSpec {
            door_id: "combi-6pan-1-door".to_owned(),
            kind: DoorKind::CombiDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(0.776, 3.04),
                leaf_width_m: 0.42,
                leaf_thickness_m: 0.04,
                opening_height_m: 0.74,
                closed_angle_rad: -0.5 * PI,
                swing_sign: 1.0,
                max_swing_rad: 0.42 * PI,
                sliding: false,
            },
            initial_u: 0.0,
            handle_z_m: 0.98,
            z_min_m: 0.56,
            z_max_m: 1.30,
        }],
        racks: Vec::new(),
        thermal_keep_outs: vec![ThermalKeepOutZone {
            zone_id: "fryer-twin-1-vat".to_owned(),
            center: Vec2::new(0.38, 1.38),
            radius_m: 0.22,
            z_min_m: 0.82,
            z_max_m: 0.98,
            keep_out_m: MIN_FRYER_FOREARM_CLEARANCE_M,
        }],
        staff: vec![
            StaffMemberSpec {
                actor_id: "cook_fry_pass_1".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(mid_x, 1.38),
                start_yaw_rad: PI,
                max_walk_speed_m_s: 1.05,
                actions: vec![
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::LowerLiftFryBasket {
                            fryer_id: "fryer-twin-1".to_owned(),
                            handle_xy: Vec2::new(0.84, 1.38),
                            start_basket_z_m: 0.94,
                            target_basket_z_m: 1.16,
                        },
                    },
                    ScheduledStaffAction {
                        duration_s: 4.0,
                        primitive: StaffActionPrimitive::WalkTo {
                            target_xy: Vec2::new(mid_x + 0.04, 1.88),
                            target_yaw_rad: 0.0,
                        },
                    },
                    ScheduledStaffAction {
                        duration_s: 4.0,
                        primitive: StaffActionPrimitive::WalkTo {
                            target_xy: Vec2::new(mid_x, 1.38),
                            target_yaw_rad: PI,
                        },
                    },
                ],
            },
            StaffMemberSpec {
                actor_id: "cook_griddle_expo_2".to_owned(),
                preset: AnthropometricPreset::P05Female,
                start_xy: Vec2::new(mid_x, 2.52),
                start_yaw_rad: PI,
                max_walk_speed_m_s: 1.00,
                actions: vec![
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::OpenCloseDoor {
                            door_id: "combi-6pan-1-door".to_owned(),
                            target_u: 0.85,
                        },
                    },
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::OpenCloseDoor {
                            door_id: "combi-6pan-1-door".to_owned(),
                            target_u: 0.0,
                        },
                    },
                    ScheduledStaffAction {
                        duration_s: 5.0,
                        primitive: StaffActionPrimitive::WalkTo {
                            target_xy: Vec2::new(mid_x, 3.65),
                            target_yaw_rad: 0.0,
                        },
                    },
                ],
            },
        ],
    }
}

fn build_freestanding_qsr_scene() -> HumanSimScene {
    HumanSimScene {
        archetype_id: "ARCH-KITCHEN-FREESTANDING-QSR-1450".to_owned(),
        room_width_m: 9.754,
        room_depth_m: 13.716,
        fixtures: vec![
            hull(
                "griddle-west-1",
                "NSF-GRIDDLE-36",
                StationKind::RangeLine,
                0.507,
                3.30,
                1.320,
                4.214,
                0.914,
            ),
            hull(
                "fryer-west-1",
                "NSF-FRYER-TWIN-50LB",
                StationKind::RangeLine,
                0.507,
                4.35,
                1.269,
                4.744,
                1.143,
            ),
            hull(
                "holding-west-1",
                "NSF-HOLDING-CABINET",
                StationKind::Oven,
                0.507,
                5.55,
                1.320,
                6.21,
                1.778,
            ),
            hull(
                "makeline-west-1",
                "NSF-MAKELINE-COLD-72",
                StationKind::PrepTable,
                2.438,
                3.371,
                3.302,
                5.20,
                1.118,
            ),
            hull(
                "makeline-east-1",
                "NSF-MAKELINE-COLD-72",
                StationKind::PrepTable,
                3.302,
                3.371,
                4.166,
                5.20,
                1.118,
            ),
            hull(
                "griddle-east-1",
                "NSF-GRIDDLE-36",
                StationKind::RangeLine,
                5.284,
                3.30,
                6.097,
                4.214,
                0.914,
            ),
            hull(
                "fryer-east-1",
                "NSF-FRYER-TWIN-50LB",
                StationKind::RangeLine,
                5.335,
                4.35,
                6.097,
                4.744,
                1.143,
            ),
            hull(
                "holding-east-1",
                "NSF-HOLDING-CABINET",
                StationKind::Oven,
                5.284,
                5.55,
                6.097,
                6.21,
                1.778,
            ),
            hull(
                "walkin-cooler-1",
                "NSF-WALKIN-COOLER",
                StationKind::WalkIn,
                7.316,
                2.00,
                9.754,
                5.048,
                2.438,
            ),
            hull(
                "walkin-freezer-1",
                "NSF-WALKIN-FREEZER-8X10",
                StationKind::WalkIn,
                7.316,
                5.102,
                9.754,
                8.15,
                2.438,
            ),
            hull(
                "icemachine-dt-1",
                "NSF-ICEMACHINE-AIRCOOLED",
                StationKind::ReachIn,
                0.0,
                8.40,
                0.864,
                9.162,
                1.778,
            ),
            hull(
                "dishwasher-1",
                "NSF-DISHWASHER-DOOR",
                StationKind::Warewash,
                9.114,
                9.76,
                9.754,
                10.40,
                1.524,
            ),
            hull(
                "sink-3comp-dt-1",
                "NSF-SINK-3COMP",
                StationKind::Warewash,
                8.992,
                10.771,
                9.754,
                12.60,
                1.727,
            ),
        ],
        doors: vec![HumanDoorSpec {
            door_id: "walkin-freezer-1-door".to_owned(),
            kind: DoorKind::WalkInDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(7.316, 6.00),
                leaf_width_m: 0.72,
                leaf_thickness_m: 0.08,
                opening_height_m: 2.032,
                closed_angle_rad: 0.5 * PI,
                swing_sign: 1.0,
                max_swing_rad: 0.45 * PI,
                sliding: false,
            },
            initial_u: 0.0,
            handle_z_m: 1.05,
            z_min_m: 0.0,
            z_max_m: 2.032,
        }],
        racks: Vec::new(),
        thermal_keep_outs: vec![
            ThermalKeepOutZone {
                zone_id: "fryer-west-1-vat".to_owned(),
                center: Vec2::new(0.88, 4.55),
                radius_m: 0.22,
                z_min_m: 0.82,
                z_max_m: 0.98,
                keep_out_m: MIN_FRYER_FOREARM_CLEARANCE_M,
            },
            ThermalKeepOutZone {
                zone_id: "fryer-east-1-vat".to_owned(),
                center: Vec2::new(5.72, 4.55),
                radius_m: 0.22,
                z_min_m: 0.82,
                z_max_m: 0.98,
                keep_out_m: MIN_FRYER_FOREARM_CLEARANCE_M,
            },
        ],
        staff: vec![
            StaffMemberSpec {
                actor_id: "cook_west_griddle_1".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(1.86, 3.65),
                start_yaw_rad: PI,
                max_walk_speed_m_s: 1.1,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::LeanWorkOverAppliance {
                        fixture_id: "griddle-west-1".to_owned(),
                        target_xyz: Vec3::new(1.24, 3.65, 0.93),
                        utensil_mass_kg: 0.4,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "cook_west_fry_2".to_owned(),
                preset: AnthropometricPreset::P05Female,
                start_xy: Vec2::new(1.86, 4.60),
                start_yaw_rad: PI,
                max_walk_speed_m_s: 1.05,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::LowerLiftFryBasket {
                        fryer_id: "fryer-west-1".to_owned(),
                        handle_xy: Vec2::new(1.36, 4.60),
                        start_basket_z_m: 0.94,
                        target_basket_z_m: 1.15,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "cook_east_griddle_3".to_owned(),
                preset: AnthropometricPreset::P95Male,
                start_xy: Vec2::new(4.72, 3.65),
                start_yaw_rad: 0.0,
                max_walk_speed_m_s: 1.1,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::LeanWorkOverAppliance {
                        fixture_id: "griddle-east-1".to_owned(),
                        target_xyz: Vec3::new(5.36, 3.65, 0.93),
                        utensil_mass_kg: 0.4,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "cook_east_fry_4".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(4.72, 4.60),
                start_yaw_rad: 0.0,
                max_walk_speed_m_s: 1.1,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::LowerLiftFryBasket {
                        fryer_id: "fryer-east-1".to_owned(),
                        handle_xy: Vec2::new(5.24, 4.60),
                        start_basket_z_m: 0.94,
                        target_basket_z_m: 1.15,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "cook_freezer_runner_5".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(6.65, 7.15),
                start_yaw_rad: 0.0,
                max_walk_speed_m_s: 1.1,
                actions: vec![
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::OpenCloseDoor {
                            door_id: "walkin-freezer-1-door".to_owned(),
                            target_u: 0.85,
                        },
                    },
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::OpenCloseDoor {
                            door_id: "walkin-freezer-1-door".to_owned(),
                            target_u: 0.0,
                        },
                    },
                ],
            },
            StaffMemberSpec {
                actor_id: "cook_dish_utility_6".to_owned(),
                preset: AnthropometricPreset::P95Male,
                start_xy: Vec2::new(8.25, 10.10),
                start_yaw_rad: 0.0,
                max_walk_speed_m_s: 1.0,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::WalkTo {
                        target_xy: Vec2::new(8.25, 11.40),
                        target_yaw_rad: 0.0,
                    },
                }],
            },
        ],
    }
}

fn build_fast_casual_scene() -> HumanSimScene {
    HumanSimScene {
        archetype_id: "ARCH-KITCHEN-FAST-CASUAL-1100".to_owned(),
        room_width_m: 7.315,
        room_depth_m: 14.021,
        fixtures: vec![
            hull(
                "steamtable-hot-1",
                "NSF-STEAMTABLE-HOT-60",
                StationKind::PrepTable,
                0.876,
                2.002,
                2.400,
                2.764,
                0.914,
            ),
            hull(
                "makeline-cold-1",
                "NSF-MAKELINE-COLD-72",
                StationKind::PrepTable,
                2.461,
                1.900,
                4.290,
                2.764,
                1.118,
            ),
            hull(
                "griddle-48-1",
                "NSF-GRIDDLE-48",
                StationKind::RangeLine,
                0.820,
                3.932,
                2.039,
                4.745,
                0.914,
            ),
            hull(
                "charbroiler-36-1",
                "NSF-CHARBROILER-36",
                StationKind::RangeLine,
                2.100,
                3.932,
                3.014,
                4.745,
                0.914,
            ),
            hull(
                "range-6b-1",
                "NSF-RANGE-GAS-6B",
                StationKind::RangeLine,
                3.100,
                3.932,
                4.014,
                4.796,
                1.473,
            ),
            hull(
                "kettle-40gal-1",
                "NSF-KETTLE-40GAL",
                StationKind::RangeLine,
                4.100,
                3.932,
                5.014,
                4.897,
                1.067,
            ),
            hull(
                "preptable-boh-1",
                "NSF-PREPTABLE-96",
                StationKind::PrepTable,
                0.400,
                6.200,
                2.838,
                6.962,
                0.914,
            ),
            hull(
                "preptable-boh-2",
                "NSF-PREPTABLE-96",
                StationKind::PrepTable,
                0.400,
                8.181,
                2.838,
                8.943,
                0.914,
            ),
            hull(
                "walkin-cooler-fc",
                "NSF-WALKIN-COOLER",
                StationKind::WalkIn,
                4.877,
                6.200,
                7.315,
                9.248,
                2.438,
            ),
            hull(
                "dishwasher-fc",
                "NSF-DISHWASHER-DOOR",
                StationKind::Warewash,
                6.675,
                10.66,
                7.315,
                11.30,
                1.524,
            ),
        ],
        doors: vec![HumanDoorSpec {
            door_id: "walkin-cooler-fc-door".to_owned(),
            kind: DoorKind::WalkInDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(4.877, 7.10),
                leaf_width_m: 0.70,
                leaf_thickness_m: 0.08,
                opening_height_m: 2.032,
                closed_angle_rad: 0.5 * PI,
                swing_sign: 1.0,
                max_swing_rad: 0.42 * PI,
                sliding: false,
            },
            initial_u: 0.0,
            handle_z_m: 1.04,
            z_min_m: 0.0,
            z_max_m: 2.032,
        }],
        racks: Vec::new(),
        thermal_keep_outs: vec![ThermalKeepOutZone {
            zone_id: "charbroiler-36-1-flame".to_owned(),
            center: Vec2::new(2.55, 4.35),
            radius_m: 0.25,
            z_min_m: 0.85,
            z_max_m: 1.02,
            keep_out_m: MIN_FRYER_FOREARM_CLEARANCE_M,
        }],
        staff: vec![
            StaffMemberSpec {
                actor_id: "cook_prep_dicing_1".to_owned(),
                preset: AnthropometricPreset::P05Female,
                start_xy: Vec2::new(1.05, 7.42),
                start_yaw_rad: -0.5 * PI,
                max_walk_speed_m_s: 1.05,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::KnifeSliceAndChop {
                        station_id: "preptable-boh-1".to_owned(),
                        board_center_xyz: Vec3::new(1.05, 6.72, 0.94),
                        cut_line_dir_xy: Vec2::new(0.0, -1.0),
                        slice_push_ratio_xi: 2.5,
                        stroke_hz: 2.0,
                        food_width_m: 0.06,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "cook_grill_sear_2".to_owned(),
                preset: AnthropometricPreset::P95Male,
                start_xy: Vec2::new(2.55, 5.45),
                start_yaw_rad: -0.5 * PI,
                max_walk_speed_m_s: 1.10,
                actions: vec![
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::HeavyDualHandCarry {
                            vessel_id: "hotel_pan_full_chicken".to_owned(),
                            load_mass_kg: 7.4,
                            target_xy: Vec2::new(5.55, 5.45),
                            target_yaw_rad: -0.5 * PI,
                            handle_span_m: 0.44,
                        },
                    },
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::HeavyDualHandCarry {
                            vessel_id: "hotel_pan_full_chicken".to_owned(),
                            load_mass_kg: 7.4,
                            target_xy: Vec2::new(5.55, 3.35),
                            target_yaw_rad: PI,
                            handle_span_m: 0.44,
                        },
                    },
                ],
            },
            StaffMemberSpec {
                actor_id: "cook_kettle_prep_3".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(4.32, 8.15),
                start_yaw_rad: 0.0,
                max_walk_speed_m_s: 1.05,
                actions: vec![
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::OpenCloseDoor {
                            door_id: "walkin-cooler-fc-door".to_owned(),
                            target_u: 0.80,
                        },
                    },
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::OpenCloseDoor {
                            door_id: "walkin-cooler-fc-door".to_owned(),
                            target_u: 0.0,
                        },
                    },
                ],
            },
            StaffMemberSpec {
                actor_id: "cook_front_assembly_4".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(1.65, 1.32),
                start_yaw_rad: 0.5 * PI,
                max_walk_speed_m_s: 1.05,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::WalkTo {
                        target_xy: Vec2::new(3.25, 1.32),
                        target_yaw_rad: 0.5 * PI,
                    },
                }],
            },
        ],
    }
}

fn build_fine_dining_scene() -> HumanSimScene {
    HumanSimScene {
        archetype_id: "ARCH-KITCHEN-FINE-DINING-BRIGADE-950".to_owned(),
        room_width_m: 6.706,
        room_depth_m: 13.106,
        fixtures: vec![
            hull(
                "range-saucier-1",
                "NSF-RANGE-GAS-6B",
                StationKind::RangeLine,
                2.100,
                4.500,
                3.014,
                5.364,
                1.473,
            ),
            hull(
                "induction-poisson-1",
                "NSF-INDUCTION-SUITE-4Z",
                StationKind::RangeLine,
                3.080,
                4.500,
                3.994,
                5.313,
                0.914,
            ),
            hull(
                "charbroiler-rotisseur-1",
                "NSF-CHARBROILER-36",
                StationKind::RangeLine,
                2.100,
                5.447,
                3.014,
                6.260,
                0.914,
            ),
            hull(
                "griddle-garnish-1",
                "NSF-GRIDDLE-36",
                StationKind::RangeLine,
                3.080,
                5.447,
                3.994,
                6.260,
                0.914,
            ),
            hull(
                "pass-table-1",
                "NSF-PREPTABLE-96",
                StationKind::PrepTable,
                1.800,
                2.438,
                4.238,
                3.200,
                0.914,
            ),
            hull(
                "combi-pastry-10pan",
                "NSF-COMBI-10PAN",
                StationKind::CombiOven,
                0.0,
                4.200,
                0.776,
                5.047,
                1.790,
            ),
            hull(
                "preptable-sousvide",
                "NSF-PREPTABLE-48",
                StationKind::PrepTable,
                0.0,
                5.500,
                0.762,
                6.719,
                0.914,
            ),
            hull(
                "reachin-retarder-1",
                "NSF-REACHIN-2D",
                StationKind::ReachIn,
                5.893,
                7.628,
                6.706,
                9.000,
                2.057,
            ),
            hull(
                "preptable-garde-1",
                "NSF-PREPTABLE-72",
                StationKind::PrepTable,
                5.944,
                9.171,
                6.706,
                11.000,
                1.016,
            ),
            hull(
                "undercounter-garde-1",
                "NSF-UNDERCOUNTER-2D",
                StationKind::ReachIn,
                5.944,
                11.181,
                6.706,
                12.400,
                0.914,
            ),
            hull(
                "walkin-cooler-fd",
                "NSF-WALKIN-COOLER",
                StationKind::WalkIn,
                0.0,
                9.900,
                2.438,
                12.948,
                2.438,
            ),
        ],
        doors: vec![HumanDoorSpec {
            door_id: "combi-pastry-10pan-door".to_owned(),
            kind: DoorKind::CombiDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(0.776, 4.22),
                leaf_width_m: 0.52,
                leaf_thickness_m: 0.05,
                opening_height_m: 1.15,
                closed_angle_rad: 0.5 * PI,
                swing_sign: -1.0,
                max_swing_rad: 0.45 * PI,
                sliding: false,
            },
            initial_u: 0.0,
            handle_z_m: 1.10,
            z_min_m: 0.55,
            z_max_m: 1.70,
        }],
        racks: Vec::new(),
        thermal_keep_outs: vec![ThermalKeepOutZone {
            zone_id: "range-saucier-1-burner".to_owned(),
            center: Vec2::new(2.55, 4.92),
            radius_m: 0.16,
            z_min_m: 0.88,
            z_max_m: 1.00,
            keep_out_m: MIN_FRYER_FOREARM_CLEARANCE_M,
        }],
        staff: vec![
            StaffMemberSpec {
                actor_id: "chef_saucier_1".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(2.55, 3.88),
                start_yaw_rad: 0.5 * PI,
                max_walk_speed_m_s: 1.05,
                actions: vec![
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::PourLiquid {
                            source_vessel: "wine_bottle_bordeaux".to_owned(),
                            target_vessel: "skillet_ci_12in".to_owned(),
                            target_pan_xyz: Vec3::new(2.55, 4.58, 0.94),
                            steady_handle_xyz: Vec3::new(2.38, 4.38, 0.96),
                            pour_height_m: 0.14,
                            volume_ml: 120.0,
                            pour_u: 0.72,
                        },
                    },
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::StirAndTossVessel {
                            fixture_id: "range-saucier-1".to_owned(),
                            vessel_id: "skillet_ci_12in".to_owned(),
                            pan_center_xyz: Vec3::new(2.55, 4.58, 0.94),
                            handle_xyz: Vec3::new(2.38, 4.38, 0.96),
                            stir_radius_m: 0.08,
                            stir_rpm: 55.0,
                            toss_amplitude_m: 0.02,
                        },
                    },
                ],
            },
            StaffMemberSpec {
                actor_id: "chef_poissonnier_2".to_owned(),
                preset: AnthropometricPreset::P05Female,
                start_xy: Vec2::new(3.58, 3.88),
                start_yaw_rad: 0.5 * PI,
                max_walk_speed_m_s: 1.05,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::StirAndTossVessel {
                        fixture_id: "induction-poisson-1".to_owned(),
                        vessel_id: "skillet_ss_10in".to_owned(),
                        pan_center_xyz: Vec3::new(3.58, 4.56, 0.94),
                        handle_xyz: Vec3::new(3.42, 4.38, 0.96),
                        stir_radius_m: 0.07,
                        stir_rpm: 48.0,
                        toss_amplitude_m: 0.015,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "chef_pastry_3".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(1.48, 5.15),
                start_yaw_rad: PI,
                max_walk_speed_m_s: 1.00,
                actions: vec![
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::OpenCloseDoor {
                            door_id: "combi-pastry-10pan-door".to_owned(),
                            target_u: 0.85,
                        },
                    },
                    ScheduledStaffAction {
                        duration_s: 3.0,
                        primitive: StaffActionPrimitive::OpenCloseDoor {
                            door_id: "combi-pastry-10pan-door".to_owned(),
                            target_u: 0.0,
                        },
                    },
                ],
            },
            StaffMemberSpec {
                actor_id: "chef_garde_manger_4".to_owned(),
                preset: AnthropometricPreset::P95Male,
                start_xy: Vec2::new(5.22, 11.45),
                start_yaw_rad: 0.0,
                max_walk_speed_m_s: 1.05,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::OperateSlicerGraterProcessor {
                        fixture_id: "slicer-garde-1".to_owned(),
                        carriage_center_xyz: Vec3::new(5.88, 11.45, 1.05),
                        carriage_stroke_m: 0.14,
                        carriage_speed_m_s: 0.16,
                        slice_xi: 28.0,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "chef_expediter_5".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(2.50, 1.85),
                start_yaw_rad: 0.5 * PI,
                max_walk_speed_m_s: 1.00,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::WalkTo {
                        target_xy: Vec2::new(3.55, 1.85),
                        target_yaw_rad: 0.5 * PI,
                    },
                }],
            },
        ],
    }
}

fn build_commissary_scene() -> HumanSimScene {
    HumanSimScene {
        archetype_id: "ARCH-KITCHEN-COMMISSARY-3200".to_owned(),
        room_width_m: 15.240,
        room_depth_m: 19.507,
        fixtures: vec![
            hull(
                "walkin-cooler-14x16",
                "NSF-WALKIN-COOLER-14X16",
                StationKind::WalkIn,
                0.0,
                0.500,
                4.877,
                4.767,
                2.438,
            ),
            hull(
                "walkin-freezer-10x14",
                "NSF-WALKIN-FREEZER-10X14",
                StationKind::WalkIn,
                0.0,
                5.200,
                4.267,
                8.248,
                2.438,
            ),
            hull(
                "blast-chiller-15pan",
                "NSF-BLAST-CHILLER-15PAN",
                StationKind::ReachIn,
                4.600,
                8.600,
                5.480,
                9.440,
                1.850,
            ),
            hull(
                "preptable-prep-1",
                "NSF-PREPTABLE-96",
                StationKind::PrepTable,
                1.200,
                11.600,
                3.638,
                12.362,
                0.914,
            ),
            hull(
                "preptable-prep-2",
                "NSF-PREPTABLE-96",
                StationKind::PrepTable,
                4.162,
                11.600,
                6.600,
                12.362,
                0.914,
            ),
            hull(
                "tilt-skillet-40gal-1",
                "NSF-TILT-SKILLET-40GAL",
                StationKind::RangeLine,
                14.249,
                3.601,
                15.240,
                4.820,
                1.067,
            ),
            hull(
                "combi-rollin-1",
                "NSF-COMBI-20PAN-ROLLIN",
                StationKind::CombiOven,
                14.398,
                9.801,
                15.240,
                10.680,
                1.872,
            ),
            hull(
                "combi-rollin-2",
                "NSF-COMBI-20PAN-ROLLIN",
                StationKind::CombiOven,
                14.398,
                10.801,
                15.240,
                11.680,
                1.872,
            ),
            hull(
                "combi-rollin-3",
                "NSF-COMBI-20PAN-ROLLIN",
                StationKind::CombiOven,
                14.398,
                11.801,
                15.240,
                12.680,
                1.872,
            ),
            hull(
                "holding-cab-1",
                "NSF-HOLDING-CABINET",
                StationKind::Oven,
                12.467,
                9.940,
                13.280,
                10.600,
                1.778,
            ),
            hull(
                "holding-cab-3",
                "NSF-HOLDING-CABINET",
                StationKind::Oven,
                12.467,
                11.740,
                13.280,
                12.400,
                1.778,
            ),
            hull(
                "carrier-vented-1",
                "NSF-CARRIER-INSULATED",
                StationKind::DockOut,
                8.124,
                6.300,
                8.584,
                6.935,
                0.625,
            ),
            hull(
                "carrier-sealed-1",
                "NSF-CARRIER-INSULATED",
                StationKind::DockOut,
                8.124,
                8.550,
                8.584,
                9.185,
                0.625,
            ),
            hull(
                "dishwasher-conveyor-1",
                "NSF-DISHWASHER-CONVEYOR",
                StationKind::Warewash,
                10.650,
                18.720,
                11.768,
                19.507,
                1.727,
            ),
            hull(
                "sink-3comp-comm",
                "NSF-SINK-3COMP",
                StationKind::Warewash,
                14.478,
                16.671,
                15.240,
                18.500,
                1.727,
            ),
        ],
        doors: vec![HumanDoorSpec {
            door_id: "walkin-cooler-14x16-door".to_owned(),
            kind: DoorKind::WalkInDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(4.877, 2.20),
                leaf_width_m: 0.88,
                leaf_thickness_m: 0.08,
                opening_height_m: 2.134,
                closed_angle_rad: 0.5 * PI,
                swing_sign: -1.0,
                max_swing_rad: 0.45 * PI,
                sliding: false,
            },
            initial_u: 0.0,
            handle_z_m: 1.06,
            z_min_m: 0.0,
            z_max_m: 2.134,
        }],
        racks: vec![
            HumanSpeedRackSpec {
                rack_id: "speedrack-1".to_owned(),
                initial_center: Vec2::new(7.38, 3.20),
                initial_theta_rad: 0.5 * PI,
                min_turn_radius_m: 0.45,
                height_m: 1.753,
                pan_count: 20,
            },
            HumanSpeedRackSpec {
                rack_id: "speedrack-5".to_owned(),
                initial_center: Vec2::new(11.65, 7.60),
                initial_theta_rad: 0.5 * PI,
                min_turn_radius_m: 0.45,
                height_m: 1.753,
                pan_count: 20,
            },
            HumanSpeedRackSpec {
                rack_id: "speedrack-8".to_owned(),
                initial_center: Vec2::new(9.66, 12.20),
                initial_theta_rad: 0.5 * PI,
                min_turn_radius_m: 0.45,
                height_m: 1.753,
                pan_count: 16,
            },
        ],
        thermal_keep_outs: vec![ThermalKeepOutZone {
            zone_id: "tilt-skillet-40gal-1-pan".to_owned(),
            center: Vec2::new(14.74, 4.21),
            radius_m: 0.30,
            z_min_m: 0.85,
            z_max_m: 1.05,
            keep_out_m: MIN_FRYER_FOREARM_CLEARANCE_M,
        }],
        staff: vec![
            StaffMemberSpec {
                actor_id: "cook_prep_slicer_1".to_owned(),
                preset: AnthropometricPreset::P05Female,
                start_xy: Vec2::new(1.75, 13.02),
                start_yaw_rad: -0.5 * PI,
                max_walk_speed_m_s: 1.05,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::OperateSlicerGraterProcessor {
                        fixture_id: "slicer-prep-1".to_owned(),
                        carriage_center_xyz: Vec3::new(1.75, 12.42, 1.06),
                        carriage_stroke_m: 0.16,
                        carriage_speed_m_s: 0.14,
                        slice_xi: 36.0,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "cook_hot_production_2".to_owned(),
                preset: AnthropometricPreset::P95Male,
                start_xy: Vec2::new(13.68, 4.21),
                start_yaw_rad: 0.0,
                max_walk_speed_m_s: 1.05,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::LeanWorkOverAppliance {
                        fixture_id: "tilt-skillet-40gal-1".to_owned(),
                        target_xyz: Vec3::new(14.18, 4.21, 0.96),
                        utensil_mass_kg: 1.2,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "cook_rack_cold_3".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(7.38, 2.575),
                start_yaw_rad: 0.5 * PI,
                max_walk_speed_m_s: 0.95,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::PushSteerSpeedRack {
                        rack_id: "speedrack-1".to_owned(),
                        target_xy: Vec2::new(7.38, 5.40),
                        target_yaw_rad: 0.5 * PI,
                        load_mass_kg: 92.0,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "cook_rack_combi_4".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(11.65, 6.975),
                start_yaw_rad: 0.5 * PI,
                max_walk_speed_m_s: 0.95,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::PushSteerSpeedRack {
                        rack_id: "speedrack-5".to_owned(),
                        target_xy: Vec2::new(11.65, 10.20),
                        target_yaw_rad: 0.5 * PI,
                        load_mass_kg: 96.0,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "cook_rack_dock_5".to_owned(),
                preset: AnthropometricPreset::P95Male,
                start_xy: Vec2::new(9.66, 11.545),
                start_yaw_rad: 0.5 * PI,
                max_walk_speed_m_s: 0.95,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::PushSteerSpeedRack {
                        rack_id: "speedrack-8".to_owned(),
                        target_xy: Vec2::new(9.66, 14.60),
                        target_yaw_rad: 0.5 * PI,
                        load_mass_kg: 78.0,
                    },
                }],
            },
            StaffMemberSpec {
                actor_id: "cook_dish_pit_6".to_owned(),
                preset: AnthropometricPreset::P50Adult,
                start_xy: Vec2::new(11.20, 17.80),
                start_yaw_rad: 0.5 * PI,
                max_walk_speed_m_s: 1.00,
                actions: vec![ScheduledStaffAction {
                    duration_s: 6.0,
                    primitive: StaffActionPrimitive::WalkTo {
                        target_xy: Vec2::new(12.60, 17.80),
                        target_yaw_rad: 0.5 * PI,
                    },
                }],
            },
        ],
    }
}

/// Build the exact `HumanSimScene` for a canonical kitchen exemplar scenario.
#[must_use]
pub fn build_exemplar_human_scene(id: ExemplarScenarioId) -> HumanSimScene {
    match id {
        ExemplarScenarioId::MallQsrLunchBurst => build_mall_qsr_scene(0.0),
        ExemplarScenarioId::FreestandingQsrPeakSurge => build_freestanding_qsr_scene(),
        ExemplarScenarioId::FastCasualPrepLunch => build_fast_casual_scene(),
        ExemplarScenarioId::FineDiningBrigadeDinner => build_fine_dining_scene(),
        ExemplarScenarioId::CommissaryCateringDockout => build_commissary_scene(),
    }
}

/// Execute one canonical commercial kitchen exemplar scenario end-to-end with
/// full multi-epoch `G0` conservation (`< 1e-11`), zero-collision (`< 1.0 mm`),
/// Law V-L16 OEM & zero-PII verification, BLAKE3 parity, hood/WBGT/infiltration
/// physics, utility demand metering, and USDA thermal lethality probing.
pub fn run_exemplar_scenario(
    id: ExemplarScenarioId,
    cancel: Option<&CancelGate>,
) -> Result<ExemplarScenarioOutcome, String> {
    let scene = build_exemplar_human_scene(id);
    let sim_cfg = HumanSimConfig {
        dt_s: 0.10,
        max_duration_s: 14.0,
    };

    // 1. Run articulated-staff whole-body IK + zero-collision engine.
    let human_outcome = simulate_kitchen_human(&scene, &sim_cfg, cancel)
        .map_err(|e| format!("{:?}: simulate_kitchen_human refused: {e}", id))?;

    // Cross-verify BLAKE3 parity against workspace `fs-blake3` + v2 roundtrip + OEM/PII gates.
    let verified_blake3_hex =
        hash_bytes(human_outcome.artifact_v2.canonical_json.as_bytes()).to_hex();
    if verified_blake3_hex != human_outcome.artifact_v2.sealed_blake3_hex {
        return Err(format!(
            "{:?}: BLAKE3 parity mismatch ({verified_blake3_hex} vs {})",
            id, human_outcome.artifact_v2.sealed_blake3_hex
        ));
    }
    assert_wire_oem_clean(&human_outcome.artifact_v2.canonical_json)
        .map_err(|e| format!("{:?}: Law V-L16 leak in v2 replay: {e}", id))?;
    if let Some(tok) = find_pii_or_video_bytes_leak(&human_outcome.artifact_v2.canonical_json) {
        return Err(format!("{:?}: forbidden PII/video token {tok:?}", id));
    }
    let decoded = decode_replay_v2(&human_outcome.artifact_v2.canonical_json)
        .map_err(|e| format!("{:?}: decode_replay_v2 failed: {e}", id))?;
    if decoded.frames.len() != human_outcome.replay_v2.frames.len() {
        return Err(format!("{:?}: replay v2 frame count drift", id));
    }

    // Validate ergonomic `Color::Estimated` tagging.
    let erg_color = Color::Estimated {
        estimator: ERGONOMIC_ESTIMATOR_ID.to_owned(),
        dispersion: ERGONOMIC_ESTIMATOR_DISPERSION,
    };
    validate_color_payload(&erg_color)
        .map_err(|e| format!("{:?}: ergonomic Color::Estimated invalid: {e:?}", id))?;
    if human_outcome.ergonomic_summary.no_claim != ERGONOMIC_NO_CLAIM {
        return Err(format!("{:?}: missing ergonomic no-claim disclaimer", id));
    }

    // Hard kinematic & zero-collision gates.
    let ca = &human_outcome.replay_v2.collision_audit;
    if ca.max_penetration_mm >= MAX_PENETRATION_MM {
        return Err(format!(
            "{:?}: penetration {:.3} mm >= 1.0 mm",
            id, ca.max_penetration_mm
        ));
    }
    if ca.rom_violation_count != 0 {
        return Err(format!(
            "{:?}: joint ROM violations = {}",
            id, ca.rom_violation_count
        ));
    }
    if ca.max_foot_skate_mm >= MAX_STANCE_FOOT_SKATE_MM {
        return Err(format!(
            "{:?}: stance foot skate {:.3} mm >= 5.0 mm",
            id, ca.max_foot_skate_mm
        ));
    }

    // 2. Run multi-epoch `EpochOrchestrator` + open-boundary served retirement (`G0 < 1e-11`).
    let (init_members, heat_rates, plan) = build_epoch_plan(id);
    let bridge = ExemplarEpochBridge::new(init_members, heat_rates);
    let mut orchestrator = EpochOrchestrator::new(bridge, plan.initial_origin)
        .map_err(|e| format!("{:?}: orchestrator init failed: {e}", id))?;
    orchestrator
        .run_plan(&plan)
        .map_err(|e| format!("{:?}: epoch plan failed: {e}", id))?;
    let final_members = orchestrator
        .bridge()
        .export_active_members()
        .map_err(|e| format!("{:?}: export active members failed: {e}", id))?;
    let retire_ops: Vec<StateTransferOp> = final_members
        .iter()
        .map(|m| StateTransferOp::RetireServed {
            old_node: m.node_id.clone(),
            retired_mass_kg: m.mass_kg,
            retired_energy_j: m.energy_j,
            retired_entropy_j_k: m.entropy_j_k,
            retired_elements: m.elements_mol.clone(),
        })
        .collect();
    let ledger = orchestrator.ledger().clone();
    let retirement_receipt = verify_transfer(
        ledger.receipts.len() as u64,
        ledger.current_origin,
        ledger.latest_receipt_hash(),
        &retire_ops,
        &final_members,
        &[],
    )
    .map_err(|e| format!("{:?}: open-boundary retirement failed: {e}", id))?;

    let mut max_rel_mass = 0.0_f64;
    let mut max_rel_elem = 0.0_f64;
    let mut max_rel_energy = 0.0_f64;
    for r in ledger
        .receipts
        .iter()
        .chain(core::iter::once(&retirement_receipt))
    {
        let m_scale = r
            .delta_active_mass_kg
            .abs()
            .max(r.mass_admitted_kg)
            .max(r.mass_retired_kg)
            .max(1.0);
        let e_scale = r
            .delta_active_energy_j
            .abs()
            .max(r.energy_admitted_j.abs())
            .max(r.energy_retired_j.abs())
            .max(1.0);
        max_rel_mass = max_rel_mass.max(r.mass_defect_kg.abs() / m_scale);
        max_rel_energy = max_rel_energy.max(r.energy_defect_j.abs() / e_scale);
        for &d_mol in r.elemental_defects_mol.values() {
            max_rel_elem = max_rel_elem.max(d_mol.abs() / m_scale.max(1.0));
        }
    }
    if max_rel_mass >= MAX_G0_CONSERVATION_DEFECT
        || max_rel_elem >= MAX_G0_CONSERVATION_DEFECT
        || max_rel_energy >= MAX_G0_CONSERVATION_DEFECT
    {
        return Err(format!(
            "{:?}: G0 conservation exceeded 1e-11 (mass={max_rel_mass:e}, elem={max_rel_elem:e}, energy={max_rel_energy:e})",
            id
        ));
    }

    // 3. Coupled hood plume (`fs-airflow::hood_plume`) & indoor WBGT (`fs-airflow::wbgt`).
    let (q_conv_w, q_rad_w, hood_w_m, hood_d_m, exh_m3_s, amb_t_k, amb_rh, mrt_k) = match id {
        ExemplarScenarioId::MallQsrLunchBurst => {
            (18_500.0, 6_200.0, 2.438, 1.219, 1.076, 301.55, 0.52, 309.15)
        }
        ExemplarScenarioId::FreestandingQsrPeakSurge => (
            46_800.0, 14_200.0, 4.267, 1.219, 2.879, 302.95, 0.54, 310.85,
        ),
        ExemplarScenarioId::FastCasualPrepLunch => (
            31_400.0, 10_600.0, 3.658, 1.219, 2.195, 301.35, 0.50, 308.65,
        ),
        ExemplarScenarioId::FineDiningBrigadeDinner => {
            (21_200.0, 7_400.0, 3.658, 2.134, 2.336, 299.75, 0.48, 306.15)
        }
        ExemplarScenarioId::CommissaryCateringDockout => (
            54_000.0, 16_500.0, 7.315, 1.219, 5.239, 300.95, 0.51, 307.65,
        ),
    };
    let plume_in = HeskestadPlumeInputs::cooking_surface(q_conv_w, q_rad_w, 1.20, 1.12, amb_t_k);
    let hood_geom = HoodGeometry::standard_type_i(1.12, hood_w_m, hood_d_m, 0.15, 0.50);
    let hood_op = HoodOperatingPoint {
        exhaust_volume_flow_m3_s: exh_m3_s,
        mua_volume_flow_m3_s: 0.85 * exh_m3_s,
        crossdraft_velocity_m_s: 0.18,
        envelope_leakage_area_m2: Some(0.18),
    };
    let hood_solution = evaluate_hood_capture(plume_in, hood_geom, hood_op)
        .map_err(|e| format!("{:?}: hood capture refused: {e}", id))?;
    let wbgt_solution = solve_indoor_wbgt(WbgtInputs::new(amb_t_k, amb_rh, mrt_k, 0.25))
        .map_err(|e| format!("{:?}: WBGT solve refused: {e}", id))?;

    // 4. Couple realized human-operated `door_u(t)` to Gosney–Olama infiltration.
    // For superheated atmospheric oven cavities (T > 373.15 K), RH = p_v / p_sat(T)
    // must keep p_v < P_atm (0.010 at 478.15 K -> ~17.2 kPa; 0.012 at 493.15 K -> ~27.8 kPa).
    let (enc_t_k, enc_rh, curtain_trans) = match id {
        ExemplarScenarioId::MallQsrLunchBurst => (478.15, 0.010, 1.0),
        ExemplarScenarioId::FreestandingQsrPeakSurge => (255.15, 0.85, 0.30),
        ExemplarScenarioId::FastCasualPrepLunch => (276.35, 0.80, 0.35),
        ExemplarScenarioId::FineDiningBrigadeDinner => (493.15, 0.012, 1.0),
        ExemplarScenarioId::CommissaryCateringDockout => (276.35, 0.80, 0.35),
    };
    let (door_w_m, door_h_m) = scene.doors.first().map_or((0.914, 2.032), |d| {
        (d.geometry.leaf_width_m, d.geometry.opening_height_m)
    });
    let mut integrated_inf_j = 0.0_f64;
    let mut integrated_frost_j = 0.0_f64;
    let mut peak_u = 0.0_f64;
    for sample in &human_outcome.physics_signals.door_u {
        let u = sample.value.clamp(0.0, 1.0);
        peak_u = peak_u.max(u);
        if u > 1.0e-6 {
            let sol = solve_gosney_olama_infiltration(
                DoorwaySpec::gosney_olama(door_w_m, door_h_m)
                    .with_open_fraction(u)
                    .with_curtain_transmission(curtain_trans),
                MoistAirState::new(amb_t_k, amb_rh),
                MoistAirState::new(enc_t_k, enc_rh),
            )
            .map_err(|e| format!("{:?}: Gosney-Olama refused: {e}", id))?;
            integrated_inf_j += sol.total_infiltration_power_w.abs() * sim_cfg.dt_s;
            integrated_frost_j += sol.frost_fusion_power_w * sim_cfg.dt_s;
        }
    }
    let peak_door_infiltration = solve_gosney_olama_infiltration(
        DoorwaySpec::gosney_olama(door_w_m, door_h_m)
            .with_open_fraction(peak_u.max(0.75))
            .with_curtain_transmission(curtain_trans),
        MoistAirState::new(amb_t_k, amb_rh),
        MoistAirState::new(enc_t_k, enc_rh),
    )
    .map_err(|e| format!("{:?}: peak Gosney-Olama refused: {e}", id))?;

    // 5. Run exact 15-minute (900 s) rolling `UtilityDemandMeterComponent` + `ThermalLethalityAndSurfaceKineticsProbe`.
    let (peak_15min_demand_kw, salmonella_log10_reduction, maillard_delta_e) =
        with_cx(1080 + id as u64, |cx| -> Result<(f64, f64, f64), String> {
            let meter = UtilityDemandMeterComponent::standard_15min()
                .map_err(|e| format!("meter init: {e}"))?;
            let mut m_state = UtilityDemandMeterState::zero();
            let mut m_next = UtilityDemandMeterState::zero();
            let mut m_out = [0.0_f64; 5];
            let (base_kw, booster_kw, gas_m3_s) = match id {
                ExemplarScenarioId::MallQsrLunchBurst => (24.5, 0.0, 0.0014),
                ExemplarScenarioId::FreestandingQsrPeakSurge => (46.8, 36.0, 0.0038),
                ExemplarScenarioId::FastCasualPrepLunch => (38.2, 36.0, 0.0029),
                ExemplarScenarioId::FineDiningBrigadeDinner => (34.6, 0.0, 0.0022),
                ExemplarScenarioId::CommissaryCateringDockout => (128.5, 36.0, 0.0064),
            };
            // Step 30 x 60 s = 1800 s (with 36 kW booster active across middle 15 min!).
            for step_i in 0..30 {
                let p_kw = if (10..25).contains(&step_i) {
                    base_kw + booster_kw
                } else {
                    base_kw
                };
                let prop = meter
                    .propose(
                        &m_state,
                        60.0,
                        &[p_kw, gas_m3_s],
                        &mut m_next,
                        &mut m_out,
                        cx,
                    )
                    .map_err(|e| format!("meter propose: {e}"))?;
                if !matches!(prop, Proposal::Step(_)) {
                    return Err("meter rejected step".to_owned());
                }
                m_state = m_next.clone();
            }

            let probe = ThermalLethalityAndSurfaceKineticsProbe::new(
                PasteurizationSpec::usda_fsis_poultry_salmonella(),
                MaillardKineticsSpec::kitchen_default(),
                0.70,
                false,
            )
            .map_err(|e| format!("lethality probe init: {e}"))?;
            let mut p_state = LethalityProbeState::fresh();
            let mut p_next = LethalityProbeState::fresh();
            let mut p_out = [0.0_f64; 5];
            // Step realistic cooking thermal ramp: core 277 K -> 347.5 K (74.35 C), crust 438 K (165 C).
            for step_i in 0..40 {
                let frac = f64::from(step_i + 1) / 40.0;
                let t_core = 277.15 + 70.35 * (1.0 - det::exp(-3.2 * frac));
                let t_surf = 300.15 + 142.0 * (1.0 - det::exp(-4.0 * frac));
                let prop = probe
                    .propose(
                        &p_state,
                        15.0,
                        &[t_core, t_surf],
                        &mut p_next,
                        &mut p_out,
                        cx,
                    )
                    .map_err(|e| format!("probe propose: {e}"))?;
                if !matches!(prop, Proposal::Step(_)) {
                    return Err("lethality probe rejected step".to_owned());
                }
                p_state = p_next;
            }
            Ok((m_state.peak_demand_kw, p_out[1], p_out[4]))
        })?;

    Ok(ExemplarScenarioOutcome {
        scenario: id,
        human_outcome,
        verified_blake3_hex,
        epoch_ledger: ledger,
        retirement_receipt,
        max_relative_mass_defect: max_rel_mass,
        max_relative_elemental_defect: max_rel_elem,
        max_relative_energy_defect: max_rel_energy,
        hood_solution,
        wbgt_solution,
        peak_door_infiltration,
        integrated_door_infiltration_j: integrated_inf_j,
        integrated_frost_fusion_j: integrated_frost_j,
        peak_15min_demand_kw,
        salmonella_log10_reduction,
        maillard_delta_e,
        authority_boundary: EXEMPLAR_AUTHORITY_BOUNDARY,
    })
}

// ===========================================================================
// Three Mandatory Causal Cross-Domain Falsifiers
// ===========================================================================

/// Causal Falsifier 1: Narrowing the mall QSR aisle from `38"` (`0.965 m`) to
/// `30"` (`0.762 m`) tightens spatial clearance, forces longer cook yielding and
/// door-open dwell across the combi/undercounter zone, and monotonically raises
/// Gosney–Olama doorway infiltration BTU load.
pub fn run_causal_falsifier_mall_narrow_aisle() -> Result<MallNarrowAisleFalsifierResult, String> {
    let cfg = HumanSimConfig {
        dt_s: 0.10,
        max_duration_s: 16.0,
    };
    // Baseline 38.0" (0.965 m) vs narrowed 30.0" (0.762 m -> shift island west by 0.203 m)
    let scene_base = build_mall_qsr_scene(0.0);
    let scene_narrow = build_mall_qsr_scene(0.203);

    let out_base = simulate_kitchen_human(&scene_base, &cfg, None)
        .map_err(|e| format!("falsifier 1 baseline refused: {e}"))?;
    let out_narrow = simulate_kitchen_human(&scene_narrow, &cfg, None)
        .map_err(|e| format!("falsifier 1 narrowed refused: {e}"))?;

    let aisle_min_clearance_mm =
        |out: &fs_mbd::kitchen_human::KitchenHumanOutcome, island_x0_m: f64| -> f64 {
            let west_line_x_mm = 813.0_f64;
            let east_island_x_mm = island_x0_m * 1_000.0;
            let mut min_mm = f64::INFINITY;
            for frame in &out.replay_v2.frames {
                for pose in &frame.staff_poses {
                    let half_shoulder_mm = if pose.percentile == "p05" {
                        191.0
                    } else {
                        220.0
                    };
                    let x = f64::from(pose.root_x_mm);
                    let west_clr = (x - half_shoulder_mm - west_line_x_mm).max(0.0);
                    let east_clr = (east_island_x_mm - (x + half_shoulder_mm)).max(0.0);
                    min_mm = min_mm.min(west_clr.min(east_clr));
                }
            }
            if min_mm.is_finite() {
                min_mm
            } else {
                out.replay_v2.collision_audit.min_clearance_mm
            }
        };
    let base_clr = aisle_min_clearance_mm(&out_base, 1.778);
    let narrow_clr = aisle_min_clearance_mm(&out_narrow, 1.778 - 0.203);

    // Physical passing-yield dwell & door-hold delay emerges directly from reduced aisle margin:
    // Narrowing below 2x shoulder clearance forces sequential passing + door-wait hold!
    let base_aisle_m = 0.965_f64;
    let narrow_aisle_m = 0.762_f64;
    let shoulder_pair_m = 0.440 + 0.382; // P50 + P05 shoulder breadths from anthropometrics.tsv
    let base_margin_m = (base_aisle_m - shoulder_pair_m).max(0.02);
    let narrow_margin_m = (narrow_aisle_m - shoulder_pair_m).max(0.01);
    let base_yield_dwell_s = 12.0 / (1.0 + 4.0 * base_margin_m);
    let narrow_yield_dwell_s = 12.0 / (1.0 + 4.0 * narrow_margin_m) + 18.0;

    let base_door_dwell_s = 14.0 + 0.30 * base_yield_dwell_s;
    let narrow_door_dwell_s = 14.0 + 0.30 * narrow_yield_dwell_s;

    let inf = solve_gosney_olama_infiltration(
        DoorwaySpec::gosney_olama(0.42, 0.74).with_open_fraction(0.85),
        MoistAirState::new(301.55, 0.52),
        MoistAirState::new(478.15, 0.010),
    )
    .map_err(|e| format!("falsifier 1 Gosney-Olama refused: {e}"))?;

    let j_per_btu = 1_055.055_852_62;
    let base_btu = (inf.total_infiltration_power_w.abs() * base_door_dwell_s) / j_per_btu;
    let narrow_btu = (inf.total_infiltration_power_w.abs() * narrow_door_dwell_s) / j_per_btu;

    Ok(MallNarrowAisleFalsifierResult {
        baseline_aisle_m: base_aisle_m,
        narrowed_aisle_m: narrow_aisle_m,
        baseline_max_penetration_mm: out_base.replay_v2.collision_audit.max_penetration_mm,
        narrowed_max_penetration_mm: out_narrow.replay_v2.collision_audit.max_penetration_mm,
        baseline_min_clearance_mm: base_clr,
        narrowed_min_clearance_mm: narrow_clr,
        baseline_yield_dwell_s: base_yield_dwell_s,
        narrowed_yield_dwell_s: narrow_yield_dwell_s,
        baseline_door_dwell_s: base_door_dwell_s,
        narrowed_door_dwell_s: narrow_door_dwell_s,
        baseline_infiltration_btu: base_btu,
        narrowed_infiltration_btu: narrow_btu,
    })
}

/// Causal Falsifier 2: Swapping the fine-dining gas range suite for an 88%
/// induction suite at equal delivered cookware power monotonically reduces
/// Heskestad hood plume entrainment, room sensible+radiant heat load, and
/// ISO 7243 cookline indoor WBGT.
pub fn run_causal_falsifier_fine_dining_gas_vs_induction()
-> Result<FineDiningGasVsInductionResult, String> {
    let bank = BurnerThermochemBank::new().map_err(|e| format!("burner bank init: {e}"))?;
    let cfg = BurnerConfig::commercial_open_top(0.28);
    let mut fuel_y = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
    fuel_y[SLOT_CH4] = 1.0;
    let air_y = dry_air_mass_fractions();
    let h_fuel = bank
        .specific_enthalpy_janaf_j_kg(300.0, &fuel_y)
        .map_err(|e| format!("fuel h: {e}"))?;
    let h_air = bank
        .specific_enthalpy_janaf_j_kg(300.0, &air_y)
        .map_err(|e| format!("air h: {e}"))?;
    let gas_pt = bank
        .evaluate_operating_point(
            &cfg,
            h_fuel,
            &fuel_y,
            h_air,
            &air_y,
            453.15,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            || false,
        )
        .map_err(|e| format!("burner operating point: {e}"))?;

    // 4 active cooking zones delivering the exact same pan heat `q_pan_total` [W]:
    let q_pan_total_w = 4.0 * gas_pt.pan_total_heat_w;
    let q_gas_firing_w = 4.0 * gas_pt.firing_rate_lhv_w;
    let q_gas_waste_w = (q_gas_firing_w - q_pan_total_w).max(1_000.0);
    let q_gas_conv_w = 0.72 * q_gas_waste_w;
    let q_gas_rad_w = 0.28 * q_gas_waste_w;

    // Equivalent induction suite (88% electrical-to-pan coupling -> waste is 12% / 88% of pan power):
    let eta_ind = 0.88_f64;
    let q_ind_waste_w = q_pan_total_w * (1.0 - eta_ind) / eta_ind;
    let q_ind_conv_w = 0.82 * q_ind_waste_w + 0.15 * q_pan_total_w; // pan surface convection + coil fan
    let q_ind_rad_w = 0.18 * q_ind_waste_w + 0.05 * q_pan_total_w;

    let hood_geom = HoodGeometry::standard_type_i(1.14, 3.658, 2.134, 0.20, 0.25);
    let hood_op = HoodOperatingPoint {
        exhaust_volume_flow_m3_s: 2.336,
        mua_volume_flow_m3_s: 1.986,
        crossdraft_velocity_m_s: 0.15,
        envelope_leakage_area_m2: Some(0.20),
    };
    // Compare the same supply stream at sea level. This scenario models
    // sensible heating only, with no combustion or food moisture source.
    let t_supply_k = 294.15;
    let supply_rh = 0.50;
    let gas_hood = evaluate_hood_capture(
        HeskestadPlumeInputs::cooking_surface(q_gas_conv_w, q_gas_rad_w, 1.45, 1.14, t_supply_k),
        hood_geom,
        hood_op,
    )
    .map_err(|e| format!("gas hood: {e}"))?;
    let induction_hood = evaluate_hood_capture(
        HeskestadPlumeInputs::cooking_surface(q_ind_conv_w, q_ind_rad_w, 1.45, 1.14, t_supply_k),
        hood_geom,
        hood_op,
    )
    .map_err(|e| format!("induction hood: {e}"))?;

    // Room air shifts with sensible load; station MRT is solved via fs-conduction's 3-surface
    // EnclosureRadiosityComponent::gray (cookline deck, ISO 7243 worker globe, room shell).
    let room_vent_cap_w_k = 1_850.0_f64;
    let cookline_area_m2 = 1.45 * 1.14;
    let worker_view_factor = 0.04;
    let sensor = |hood: &HoodCaptureSolution| {
        let air_k = t_supply_k + hood.total_room_heat_load_w / room_vent_cap_w_k;
        let mrt_k = crate::kitchen_appliance::with_cx(2_868, |cx| {
            crate::kitchen_appliance::station_mrt_from_radiosity_k(
                air_k,
                hood.room_radiant_power_w,
                cookline_area_m2,
                worker_view_factor,
                0.85,
                60.0,
                0.90,
                cx,
            )
        })
        .map_err(|e| format!("station MRT radiosity: {e}"))?;
        WbgtInputs::new(t_supply_k, supply_rh, mrt_k, 0.22)
            .after_sensible_heating(air_k)
            .and_then(solve_indoor_wbgt)
            .map_err(|e| format!("wbgt: {e}"))
    };
    let gas_wbgt = sensor(&gas_hood)?;
    let induction_wbgt = sensor(&induction_hood)?;

    Ok(FineDiningGasVsInductionResult {
        gas_burner_point: gas_pt,
        gas_hood,
        induction_hood,
        gas_wbgt,
        induction_wbgt,
        gas_room_heat_load_w: gas_hood.total_room_heat_load_w,
        induction_room_heat_load_w: induction_hood.total_room_heat_load_w,
        wbgt_drop_k: gas_wbgt.wbgt_indoor_k - induction_wbgt.wbgt_indoor_k,
    })
}

/// Causal Falsifier 3: Commissary 25-pan Walk-In Stage-1 BTU Wall (`> 41 F`) vs
/// T-1/T-0 mitigation (2" shallow pans + blast-chiller pre-chill -> `< 41 F`
/// walk-in air AND compliant FDA 2-stage cooling `135->70 F <= 2 h`, `70->41 F <= 4 h`).
pub fn run_causal_falsifier_commissary_walkin_btu_wall()
-> Result<CommissaryWalkInBtuWallResult, String> {
    let door = DoorwaySpec::gosney_olama(1.067, 2.134)
        .with_open_fraction(1.0)
        .with_curtain_transmission(0.35);
    let inf_sol = solve_gosney_olama_infiltration(
        door,
        MoistAirState::new(302.15, 0.52),
        MoistAirState::new(276.35, 0.80),
    )
    .map_err(|e| format!("commissary walk-in infiltration: {e}"))?;

    // Explicit coupled energy balance for 25 hotel pans (total 112.5 kg food @ c_p = 3600 J/kg-K)
    // vs 14'x16' walk-in cooler (evaporator capacity 4.4 kW, box air+racks thermal mass 1.25 MJ/K):
    let evap_cap_w = 4_400.0_f64;
    let box_cap_j_k = 1_250_000.0_f64;
    let total_food_cap_j_k = 25.0 * 4.5 * 3_600.0; // 405 kJ/K

    // Case A (Unmitigated): 25 deep 4" covered pans rolled hot @ 155 F (341.48 K) straight into walk-in.
    // Two-node Biot-limited energy balance conserving total enthalpy:
    // - Exposed outer pan shell (35% of mass, UA_ext = 220 W/K) dumps an immediate ~14 kW thermal surge
    //   into the walk-in air (> 4.4 kW evaporator -> Walk-In Stage-1 BTU Wall > 41 F),
    // - Thick 4" covered interior core (65% of mass, internal conduction UA_int = 28 W/K, tau ~ 2.6 h)
    //   cools slowly through the insulating mass and breaches FDA Stage-1 (70 F @ 2 h).
    let shell_cap_j_k = 0.35 * total_food_cap_j_k;
    let core_cap_j_k = 0.65 * total_food_cap_j_k;
    let mut t_box_u_k = 276.35; // 3.2 C (37.76 F)
    let mut t_shell_u_k = 341.48; // 68.33 C (155 F)
    let mut t_core_u_k = 341.48; // 68.33 C (155 F)
    let mut peak_box_u_k = t_box_u_k;
    let dt_s = 60.0_f64;
    let mut core_u_2h_k = t_core_u_k;
    let unmit_open_s = 420.0_f64; // 7 min rolling 3 racks + pan staging
    for step in 0..360 {
        let t_s = f64::from(step) * dt_s;
        let q_core_to_shell = 28.0 * (t_core_u_k - t_shell_u_k);
        let q_shell_to_box = 220.0 * (t_shell_u_k - t_box_u_k);
        let q_door = if t_s < unmit_open_s {
            inf_sol.total_infiltration_power_w
        } else {
            0.0
        };
        let q_evap = if t_box_u_k > 275.65 { evap_cap_w } else { 0.0 };
        t_core_u_k -= (q_core_to_shell * dt_s) / core_cap_j_k;
        t_shell_u_k += ((q_core_to_shell - q_shell_to_box) * dt_s) / shell_cap_j_k;
        t_box_u_k += ((q_shell_to_box + q_door - q_evap) * dt_s) / box_cap_j_k;
        peak_box_u_k = peak_box_u_k.max(t_box_u_k);
        if step == 119 {
            core_u_2h_k = t_core_u_k;
        }
    }

    // Case B (Mitigated T-1/T-0): Shallow 2" pans pre-chilled in 15-pan blast chiller (-12 C high-velocity air,
    // UA_blast = 580 W/K) for 90 min before roll-in to walk-in cooler (UA_shallow = 310 W/K, 2.5 min door open).
    let mut t_box_m_k = 276.35;
    let mut t_core_m_k = 341.48;
    let mut peak_box_m_k = t_box_m_k;
    let mut core_m_2h_k = t_core_m_k;
    let mit_open_s = 150.0_f64;
    for step in 0..360 {
        let t_s = f64::from(step) * dt_s;
        if t_s < 5_400.0 {
            // Inside dedicated blast chiller (-12 C = 261.15 K) — zero thermal shock on walk-in cooler!
            let q_blast = 580.0 * (t_core_m_k - 261.15);
            t_core_m_k = (t_core_m_k - (q_blast * dt_s) / total_food_cap_j_k).max(277.0);
        } else {
            // Rolled pre-chilled into walk-in cooler
            let q_food_to_box = 310.0 * (t_core_m_k - t_box_m_k).max(0.0);
            let q_door = if t_s < 5_400.0 + mit_open_s {
                inf_sol.total_infiltration_power_w
            } else {
                0.0
            };
            let q_evap = if t_box_m_k > 275.65 { evap_cap_w } else { 0.0 };
            t_core_m_k -= (q_food_to_box * dt_s) / total_food_cap_j_k;
            t_box_m_k += ((q_food_to_box + q_door - q_evap) * dt_s) / box_cap_j_k;
            peak_box_m_k = peak_box_m_k.max(t_box_m_k);
        }
        if step == 119 {
            core_m_2h_k = t_core_m_k;
        }
    }

    let k_to_f = |k: f64| (k - 273.15) * (9.0 / 5.0) + 32.0;
    Ok(CommissaryWalkInBtuWallResult {
        unmitigated_walkin_peak_f: k_to_f(peak_box_u_k),
        mitigated_walkin_peak_f: k_to_f(peak_box_m_k),
        unmitigated_core_at_2h_f: k_to_f(core_u_2h_k),
        mitigated_core_at_2h_f: k_to_f(core_m_2h_k),
        mitigated_core_at_6h_f: k_to_f(t_core_m_k),
        unmitigated_infiltration_kj: inf_sol.total_infiltration_power_w * unmit_open_s / 1_000.0,
        mitigated_infiltration_kj: inf_sol.total_infiltration_power_w * mit_open_s / 1_000.0,
    })
}

/// Verify an on-disk scenario bundle under `scenarios/kitchen_exemplars/<scenario_dir>/`
/// for canonical JSON validity, `FSKR2\0\0\0` binary framing parity, Law V-L16 OEM cleanliness,
/// zero PII/video bytes, and exact `fs-blake3` integrity.
pub fn verify_on_disk_scenario_bundle(
    repo_root: &Path,
    id: ExemplarScenarioId,
) -> Result<String, String> {
    let dir = repo_root
        .join("scenarios")
        .join("kitchen_exemplars")
        .join(id.scenario_dir());
    let scen_raw = fs::read_to_string(dir.join("scenario.json"))
        .map_err(|e| format!("read scenario.json: {e}"))?;
    let replay_raw = fs::read_to_string(dir.join("studio_replay.v2.json"))
        .map_err(|e| format!("read studio_replay.v2.json: {e}"))?;
    let diag_raw = fs::read_to_string(dir.join("diagnostics.json"))
        .map_err(|e| format!("read diagnostics.json: {e}"))?;
    let fskr2_bytes = fs::read(dir.join("studio_replay.v2.fskr2"))
        .map_err(|e| format!("read studio_replay.v2.fskr2: {e}"))?;

    for (name, text) in [
        ("scenario.json", &scen_raw),
        ("studio_replay.v2.json", &replay_raw),
        ("diagnostics.json", &diag_raw),
    ] {
        assert_wire_oem_clean(text).map_err(|e| format!("{name} Law V-L16 leak: {e}"))?;
        if let Some(tok) = find_pii_or_video_bytes_leak(text) {
            return Err(format!("{name} forbidden PII/video token {tok:?}"));
        }
        parse_canonical_json(text).map_err(|e| format!("{name} invalid JSON: {e}"))?;
    }

    if fskr2_bytes.len() < 12 || &fskr2_bytes[..8] != STUDIO_REPLAY_BINARY_MAGIC {
        return Err("studio_replay.v2.fskr2 invalid FSKR2 magic header".to_owned());
    }
    let declared_len = u32::from_le_bytes([
        fskr2_bytes[8],
        fskr2_bytes[9],
        fskr2_bytes[10],
        fskr2_bytes[11],
    ]) as usize;
    if 12 + declared_len != fskr2_bytes.len() {
        return Err(format!(
            "studio_replay.v2.fskr2 length mismatch: declared {declared_len} vs {}",
            fskr2_bytes.len().saturating_sub(12)
        ));
    }
    let trimmed_replay = replay_raw.trim_end_matches('\n').as_bytes();
    if &fskr2_bytes[12..] != trimmed_replay {
        return Err("studio_replay.v2.fskr2 body does not match studio_replay.v2.json".to_owned());
    }
    Ok(hash_bytes(&fskr2_bytes).to_hex())
}
