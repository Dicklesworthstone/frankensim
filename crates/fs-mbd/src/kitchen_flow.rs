//! Commercial kitchen multi-agent crew, `20.5" x 26"` speed-rack & dynamic
//! door-swing spatial-contact flow engine (`KM6.4`).
//!
//! Replaces static waypoint heuristics and hardcoded `yield_sec` formulas with
//! continuous collision-free 2D/3D spatial-contact dynamics:
//! - Cooks modeled as vertical bounding cylinders/capsules (`r ~ 0.24 m`) with
//!   finite walking/turning speeds and an explicit upper-body reach/carry lumbar
//!   torque proxy tagged [`ERGONOMIC_EVIDENCE_COLOR`] (`"Color::Estimated"`,
//!   [`ERGONOMIC_NO_CLAIM`]);
//! - Rolling `20.5" x 26"` (`521 x 660 mm`) commercial speed racks modeled as
//!   exact oriented bounding boxes ([`geometry::Obb2D`]) with non-holonomic
//!   caster turning radii and pan-load translational/rotational inertia;
//! - Hinged and sliding appliance doors (`OvenDoor`, `CombiDoor`, `WalkInDoor`,
//!   `ReachInDoor`) sweeping exact circular arcs (`angle(t) = theta_0 + s * u(t)
//!   * theta_max`) synchronized bidirectionally with `KM4.2` `StratifiedOpening`
//!   Gosney–Olama (`C_d = 0.663`) doorway infiltration physics;
//! - Deterministic `fs-contact` spacetime broad-phase pruning plus exact
//!   narrow-phase zero-interpenetration enforcement (`max_penetration_mm < 1.0`)
//!   across every simulation frame;
//! - Max-plus tropical critical-path makespan (`p50`/`p95` dock-out ticks,
//!   per-task slack, certified unique bottleneck, Karp cycle mean);
//! - Byte-free `fldt.catering.sim_replay.v1` canonical zero-`serde` JSON codec,
//!   pure-Rust FIPS 180-4 SHA-256 (`r2_replay_sha256`), Pass-P9 structured
//!   numeric congestion contour JSON (strictly zero raw SVG/HTML), Law V-L16
//!   OEM brand denylist gate, and zero-PII / zero-video-bytes enforcement.
//!
//! All transcendentals route strictly through [`fs_math::det`]; zero `unsafe`,
//! zero external runtime dependencies, zero `.powi`/`.powf`.

/// Exact 2D/3D swept collision geometry and `fs-contact` broad-phase bridge.
pub mod geometry;
/// Byte-free `fldt.catering.sim_replay.v1` codec, SHA-256, Pass-P9 contour export,
/// and Law V-L16 / zero-PII / zero-video-bytes gates.
pub mod replay;
/// Continuous multi-agent crew, speed-rack, and dynamic door-swing simulator.
pub mod simulator;
/// Max-plus (tropical) critical-path makespan and cycle-mean analytics.
pub mod tropical;

use core::fmt;
use fs_exec::CancelGate;
use fs_math::det;

pub use geometry::{
    Aabb2D, BROAD_PHASE_PADDING_M, Capsule2D, DEFAULT_COOK_HEIGHT_M, DEFAULT_COOK_RADIUS_M,
    DoorGeometry, DoorKind, Obb2D, SIDE_ON_M, SPEED_RACK_LENGTH_M, SPEED_RACK_WIDTH_M, Vec2,
    circle_vs_circle_penetration, circle_vs_obb_penetration, circle_vs_room_walls_penetration,
    make_broad_phase_item, obb_vs_obb_penetration, obb_vs_room_walls_penetration,
    run_kitchen_broad_phase, shortest_angle_delta, swept_circle_vs_circle_penetration,
    swept_circle_vs_obb_penetration, swept_obb_vs_circle_penetration, swept_obb_vs_obb_penetration,
    wrap_angle_rad,
};
pub use replay::{
    CONGESTION_CONTOUR_SCHEMA_ID, CongestionContourGridV1, EncodedReplayArtifactV1,
    FORBIDDEN_PII_AND_BYTE_TOKENS, FORBIDDEN_WIRE_MARKUP_TOKENS, KITCHEN_OEM_DENYLIST,
    MAX_REPLAY_JSON_BYTES, MAX_REPLAY_JSON_DEPTH, ReplayActorSample, ReplayDoorSample,
    ReplayFrameV1, ReplayJsonValue, ReplayRackSample, ReplayThermalZoneSample,
    SIM_REPLAY_SCHEMA_ID, SimReplayPayloadV1, assert_replay_json_clean, find_oem_brand_leak,
    find_pii_or_video_bytes_leak, find_raw_markup_leak, is_valid_generic_archetype_id,
    parse_canonical_json, sha256_bytes, sha256_hex, validate_clean_wire_identifier,
    write_canonical_json,
};
pub use simulator::simulate_kitchen_spatial;
pub use tropical::{
    KitchenCriticalPath, MAX_CYCLE_MATRIX_NODES, MAX_KITCHEN_DAG_EDGES, MAX_KITCHEN_DAG_NODES,
    TROPICAL_NEG_INF, TropicalAnalysisError, TropicalTaskDag, deterministic_percentile_u64,
    max_cycle_mean,
};

/// Explicit evidence color tag for the ergonomic reach/carry lumbar torque proxy.
pub const ERGONOMIC_EVIDENCE_COLOR: &str = "Color::Estimated";

/// Explicit estimator identity for `fs_evidence::Color::Estimated`.
pub const ERGONOMIC_ESTIMATOR_ID: &str = "fs-mbd::kitchen_flow::lumbar-torque-proxy-v1";

/// Declared fractional model-form dispersion band for the ergonomic proxy (`35%`).
pub const ERGONOMIC_ESTIMATOR_DISPERSION: f64 = 0.35;

/// Non-waivable no-claim disclaimer for ergonomic reach/carry estimates.
pub const ERGONOMIC_NO_CLAIM: &str = "PreOperationalDesignScreen/NoClinicalOrOshaCertification";

/// Hard interpenetration ceiling [mm] across all simulation frames.
pub const MAX_ADMITTED_PENETRATION_MM: f64 = 1.0;

/// Gosney & Olama (1975) commercial doorway discharge coefficient (`C_d / 3 = 0.221`).
pub const GOSNEY_OLAMA_CD: f64 = 0.663;

/// International Steam Table BTU conversion factor [J / BTU].
pub const JOULES_PER_BTU: f64 = 1_055.055_852_62;

/// Standard gravity [m/s^2].
pub const STANDARD_GRAVITY_M_S2: f64 = 9.806_65;

/// Nominal adult walking stride length [m/step] for `steps_per_100_meals`.
pub const DEFAULT_STRIDE_LENGTH_M: f64 = 0.68;

/// Structured refusal errors raised by the commercial kitchen spatial-contact flow engine.
#[derive(Debug, Clone, PartialEq)]
pub enum KitchenFlowError {
    /// A configuration or geometry parameter violated its admitted physical domain.
    InvalidSpec {
        /// Stable field path.
        field: &'static str,
        /// Explanation of the domain violation.
        detail: String,
    },
    /// Initial layout places two actors, racks, doors, fixtures, or walls in collision.
    InitialCollision {
        /// First colliding entity identifier.
        entity_a: String,
        /// Second colliding entity identifier.
        entity_b: String,
        /// Observed overlap depth [mm].
        penetration_mm: f64,
    },
    /// A Law V-L16 forbidden commercial kitchen OEM brand token appeared in a wire identifier.
    OemBrandLeak {
        /// Offending field name.
        field: &'static str,
        /// Matched denylist token.
        token: &'static str,
    },
    /// Forbidden PII, biometric, or raw video/image byte payload detected.
    PrivacyOrVideoBytesForbidden {
        /// Offending field name.
        field: &'static str,
        /// Matched forbidden token.
        token: &'static str,
    },
    /// Forbidden raw SVG/HTML markup detected in structured contour output (Pass P9).
    RawMarkupForbidden {
        /// Matched forbidden markup token.
        token: &'static str,
    },
    /// Deterministic `fs-contact` broad-phase refused (bounds or budget).
    BroadPhase {
        /// Underlying broad-phase diagnosis.
        detail: String,
    },
    /// Max-plus tropical critical-path analyzer refused (e.g. cyclic task DAG).
    Tropical(TropicalAnalysisError),
    /// Frame interpenetration audit detected overlap >= [`MAX_ADMITTED_PENETRATION_MM`].
    PenetrationInvariantViolated {
        /// Offending tick index.
        tick: u64,
        /// Measured penetration depth [mm].
        penetration_mm: f64,
    },
    /// Canonical replay JSON codec refusal (syntax, depth, size, duplicate key).
    ReplayCodec {
        /// Diagnosis.
        detail: String,
    },
    /// Cooperative cancellation requested via [`CancelGate`].
    Cancelled,
}

impl fmt::Display for KitchenFlowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec { field, detail } => {
                write!(f, "kitchen spatial spec invalid at {field}: {detail}")
            }
            Self::InitialCollision {
                entity_a,
                entity_b,
                penetration_mm,
            } => write!(
                f,
                "initial layout collision between {entity_a:?} and {entity_b:?} ({penetration_mm:.2} mm overlap)"
            ),
            Self::OemBrandLeak { field, token } => write!(
                f,
                "Law V-L16 refusal: forbidden OEM brand token {token:?} in {field}"
            ),
            Self::PrivacyOrVideoBytesForbidden { field, token } => write!(
                f,
                "privacy/zero-bytes refusal: forbidden token {token:?} in {field}"
            ),
            Self::RawMarkupForbidden { token } => write!(
                f,
                "Pass-P9 refusal: raw markup token {token:?} forbidden on wire"
            ),
            Self::BroadPhase { detail } => write!(f, "broad-phase refusal: {detail}"),
            Self::Tropical(err) => write!(f, "tropical makespan analysis failed: {err}"),
            Self::PenetrationInvariantViolated {
                tick,
                penetration_mm,
            } => write!(
                f,
                "zero-interpenetration invariant violated at tick {tick}: {penetration_mm:.3} mm >= 1.0 mm"
            ),
            Self::ReplayCodec { detail } => write!(f, "replay codec refusal: {detail}"),
            Self::Cancelled => f.write_str("kitchen spatial simulation cancelled"),
        }
    }
}

impl std::error::Error for KitchenFlowError {}

impl From<TropicalAnalysisError> for KitchenFlowError {
    fn from(value: TropicalAnalysisError) -> Self {
        Self::Tropical(value)
    }
}

/// Functional station category for occupancy reporting and fixture classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StationKind {
    /// Walk-in cooler or freezer cold storage.
    WalkIn,
    /// Combination convection-steam oven station.
    CombiOven,
    /// Dry convection or deck oven station.
    Oven,
    /// Open gas/induction range or flattop cooking line.
    RangeLine,
    /// Stainless prep table or cold assembly bench.
    PrepTable,
    /// Reach-in refrigerator/freezer station.
    ReachIn,
    /// Hot/cold catering pack-out and dock staging zone.
    DockOut,
    /// Dishwashing / warewashing station.
    Warewash,
}

impl StationKind {
    /// Canonical snake_case identifier string.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::WalkIn => "walk_in",
            Self::CombiOven => "combi_oven",
            Self::Oven => "oven",
            Self::RangeLine => "range_line",
            Self::PrepTable => "prep_table",
            Self::ReachIn => "reach_in",
            Self::DockOut => "dock_out",
            Self::Warewash => "warewash",
        }
    }
}

/// Static commercial kitchen equipment fixture or worktable footprint.
#[derive(Clone, Debug, PartialEq)]
pub struct StaticFixture {
    /// Unique station/fixture identifier (Law V-L16 clean).
    pub fixture_id: String,
    /// Generic vendor-agnostic archetype matching `^(NSF|ARCH)-[A-Z0-9-]+$`.
    pub archetype_id: String,
    /// Solid floor-plan obstacle footprint [m].
    pub bounds: Obb2D,
    /// Functional station category.
    pub station_kind: StationKind,
    /// Standing work point [m] where a cook operates this station (outside door arcs).
    pub service_point: Vec2,
    /// Nominal facing angle [rad] toward the work surface.
    pub service_facing_rad: f64,
    /// Maximum simultaneous cooks allowed at this station (`>= 1`).
    pub capacity: usize,
}

/// Hinged or sliding appliance door coupled bidirectionally to `KM4.2` Gosney–Olama
/// `StratifiedOpening` infiltration (`u(t) in [0, 1]`).
#[derive(Clone, Debug, PartialEq)]
pub struct ApplianceDoorSpec {
    /// Unique door identifier (Law V-L16 clean).
    pub door_id: String,
    /// Parent fixture identifier.
    pub fixture_id: String,
    /// Appliance door category (`OvenDoor`, `CombiDoor`, `WalkInDoor`, `ReachInDoor`).
    pub kind: DoorKind,
    /// Exact floor-plan hinge, leaf dimensions, swing direction, and opening height.
    pub geometry: DoorGeometry,
    /// Enclosure interior dry-bulb temperature [K] (e.g. `275.37 K` cooler, `477.59 K` combi).
    pub enclosure_temp_k: f64,
    /// Enclosure interior relative humidity fraction in `[0, 1]`.
    pub enclosure_rh: f64,
    /// Gosney–Olama discharge coefficient in `(0, 1]` (default [`GOSNEY_OLAMA_CD`] = `0.663`).
    pub discharge_coefficient: f64,
    /// Strip-curtain or air-curtain transmission factor `(1 - E)` in `[0, 1]` (`1.0` = bare).
    pub curtain_transmission: f64,
    /// Opening slew rate `du/dt` [1/s] (`> 0`).
    pub open_slew_rate_per_s: f64,
    /// Closing slew rate `du/dt` [1/s] (`> 0`).
    pub close_slew_rate_per_s: f64,
}

/// Cook agent physical & kinematic parameters (strictly non-PII role identifiers).
#[derive(Clone, Debug, PartialEq)]
pub struct CookSpec {
    /// Anonymous non-PII identifier (e.g. `"cook-1"`, `"line-lead"`).
    pub cook_id: String,
    /// Functional kitchen role tag (e.g. `"hot-line"`, `"prep"`, `"expo"`).
    pub role: String,
    /// Initial standing floor coordinate `(x, y)` [m].
    pub start_pos: Vec2,
    /// Initial facing heading [rad].
    pub start_theta_rad: f64,
    /// Horizontal bounding cylinder radius [m] (default [`DEFAULT_COOK_RADIUS_M`] = `0.24 m`).
    pub radius_m: f64,
    /// Standing height [m] (default [`DEFAULT_COOK_HEIGHT_M`] = `1.75 m`).
    pub height_m: f64,
    /// Maximum unloaded walking speed [m/s] (typically `1.20–1.50 m/s`).
    pub max_speed_m_s: f64,
    /// Maximum angular turning rate [rad/s] (typically `2.5–4.0 rad/s`).
    pub max_turn_rate_rad_s: f64,
    /// Sustained horizontal push force [N] when accelerating a loaded speed rack.
    pub push_force_n: f64,
    /// Representative torso-to-hands horizontal reach lever arm [m] for lumbar proxy.
    pub torso_lever_arm_m: f64,
}

impl CookSpec {
    /// Construct a standard adult commercial line cook with physically typical defaults.
    #[must_use]
    pub fn standard(
        cook_id: impl Into<String>,
        role: impl Into<String>,
        start_pos: Vec2,
        start_theta_rad: f64,
    ) -> Self {
        Self {
            cook_id: cook_id.into(),
            role: role.into(),
            start_pos,
            start_theta_rad,
            radius_m: DEFAULT_COOK_RADIUS_M,
            height_m: DEFAULT_COOK_HEIGHT_M,
            max_speed_m_s: 1.35,
            max_turn_rate_rad_s: 3.2,
            push_force_n: 145.0,
            torso_lever_arm_m: 0.34,
        }
    }
}

/// Commercial `20.5" x 26"` (`521 x 660 mm`) rolling speed-rack physical parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeedRackSpec {
    /// Generic speed-rack identifier (Law V-L16 clean).
    pub rack_id: String,
    /// Generic archetype matching `^(NSF|ARCH)-[A-Z0-9-]+$`.
    pub archetype_id: String,
    /// Initial floor center `(x, y)` [m].
    pub start_pos: Vec2,
    /// Initial heading angle [rad] (local length axis).
    pub start_theta_rad: f64,
    /// Exterior width [m] (default `0.5207 m` = `20.5"`).
    pub width_m: f64,
    /// Exterior length [m] (default `0.6604 m` = `26.0"`).
    pub length_m: f64,
    /// Non-holonomic caster minimum turning radius `R_min` [m] (typically `0.55–0.75 m`).
    pub min_turn_radius_m: f64,
    /// Empty aluminum frame tare mass [kg].
    pub tare_mass_kg: f64,
    /// Loaded sheet/hotel pan count.
    pub pan_count: u16,
    /// Average mass per loaded pan [kg].
    pub mass_per_pan_kg: f64,
    /// Swivel caster rolling-resistance coefficient `mu_roll` (dimensionless, typically `0.025`).
    pub rolling_friction_coeff: f64,
}

impl SpeedRackSpec {
    /// Construct a standard `20.5" x 26"` (`521 x 660 mm`) commercial speed rack.
    #[must_use]
    pub fn standard_20_5x26(
        rack_id: impl Into<String>,
        start_pos: Vec2,
        start_theta_rad: f64,
        pan_count: u16,
    ) -> Self {
        Self {
            rack_id: rack_id.into(),
            archetype_id: "NSF-SPEED-RACK-20X26-PAN20".to_string(),
            start_pos,
            start_theta_rad,
            width_m: SPEED_RACK_WIDTH_M,
            length_m: SPEED_RACK_LENGTH_M,
            min_turn_radius_m: 0.65,
            tare_mass_kg: 18.0,
            pan_count,
            mass_per_pan_kg: 3.2,
            rolling_friction_coeff: 0.025,
        }
    }

    /// Total loaded mass `m_tare + pan_count * m_pan` [kg].
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.tare_mass_kg + f64::from(self.pan_count) * self.mass_per_pan_kg
    }

    /// Instantaneous OBB at `(pos, theta_rad)`.
    #[must_use]
    pub fn obb_at(&self, pos: Vec2, theta_rad: f64) -> Obb2D {
        Obb2D::new(pos, 0.5 * self.length_m, 0.5 * self.width_m, theta_rad)
    }
}

/// One scheduled culinary task node from a compiled `DishPrepGraph` / `CulinaryGesture`.
#[derive(Clone, Debug, PartialEq)]
pub struct KitchenTaskNode {
    /// Unique task identifier (Law V-L16 clean).
    pub task_id: String,
    /// Parent dish/order batch identifier.
    pub dish_id: String,
    /// Assigned cook index into `KitchenLayout::cooks`.
    pub assigned_cook: usize,
    /// Target station fixture identifier.
    pub station_fixture_id: String,
    /// Optional appliance door opened during this task (`KM4.2` `u(t)` coupling).
    pub door_id: Option<String>,
    /// Target door opening fraction `u_target` in `[0, 1]` when `door_id` is `Some`.
    pub door_open_fraction: f64,
    /// Optional speed rack index wheeled to/from this station during the task.
    pub rack_id: Option<usize>,
    /// Hand-carried pan/pot mass [kg] during transit & handling (`0.0` if unloaded or pushing rack).
    pub carrying_mass_kg: f64,
    /// Vertical work elevation [m] above floor (e.g. `0.90 m` counter, `0.45 m` low oven deck).
    pub work_height_m: f64,
    /// Intrinsic unobstructed culinary work duration at station [s].
    pub process_duration_s: f64,
    /// Time that then passes without the cook before a successor may start [s] (`>= 0`): a patty
    /// on the griddle, a basket in the oil. It keeps neither the cook nor the station.
    pub unattended_s: f64,
    /// Earliest wall-clock release time [s] (`>= 0`).
    pub release_time_s: f64,
    /// Precedence predecessor task indices in `KitchenLayout::tasks`.
    pub predecessors: Vec<usize>,
    /// Priority tier (`0` = normal, `1` = hot-load / active pan, `2` = dock-out critical).
    pub priority: u8,
    /// True if completing this task finishes an order batch at dock-out.
    pub is_dock_out: bool,
    /// Meal portions delivered on completion (used for `steps_per_100_meals`).
    pub meals_served: u32,
}

/// Complete commercial kitchen spatial layout and shift task schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct KitchenLayout {
    /// Scenario identifier (Law V-L16 & zero-PII verified).
    pub scenario_id: String,
    /// Interior room width along X [m].
    pub room_width_m: f64,
    /// Interior room depth along Y [m].
    pub room_depth_m: f64,
    /// Finished ceiling height [m].
    pub ceiling_height_m: f64,
    /// Kitchen ambient dry-bulb temperature [K].
    pub ambient_temp_k: f64,
    /// Kitchen ambient relative humidity fraction in `[0, 1]`.
    pub ambient_rh: f64,
    /// Explicit local barometric pressure [Pa] (caller supplied, never hidden `101325`).
    pub barometric_pressure_pa: f64,
    /// Placed equipment fixtures & worktables.
    pub fixtures: Vec<StaticFixture>,
    /// Dynamic hinged/sliding appliance doors.
    pub doors: Vec<ApplianceDoorSpec>,
    /// Active kitchen crew.
    pub cooks: Vec<CookSpec>,
    /// Rolling `20.5" x 26"` speed racks.
    pub racks: Vec<SpeedRackSpec>,
    /// Acyclic shift task DAG.
    pub tasks: Vec<KitchenTaskNode>,
}

/// Deterministic spatial-contact simulation parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialSimConfig {
    /// Fixed simulation timestep [s] (recommended `0.25 s`, admitted `[0.05, 0.5] s`).
    pub dt_s: f64,
    /// Maximum simulated shift duration [s] (e.g. `10_800 s` = 3 h, `28_800 s` = 8 h).
    pub max_duration_s: f64,
    /// Replay frame sampling interval [s] (`>= dt_s`).
    pub replay_sample_interval_s: f64,
    /// Congestion-heatmap grid cell size [m] (default `0.50 m`).
    pub heatmap_cell_size_m: f64,
    /// Static navigation grid resolution [m] (default `0.10 m`).
    pub nav_grid_cell_m: f64,
}

impl Default for SpatialSimConfig {
    fn default() -> Self {
        Self {
            dt_s: 0.25,
            max_duration_s: 10_800.0,
            replay_sample_interval_s: 1.0,
            heatmap_cell_size_m: 0.50,
            nav_grid_cell_m: 0.10,
        }
    }
}

/// Classification of emergent spatial-contact conflict events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictEventKind {
    /// Cook yielded or retreated in a constrained aisle ("behind!/corner!").
    AisleYield,
    /// Door opening or closing sweep paused due to an obstructing cook or speed rack.
    DoorSwingBlocked,
    /// Open door held open longer because aisle/apron congestion paused pan extraction.
    DoorHoldCongestion,
    /// Rolling `20.5" x 26"` speed rack yielded/backed up due to turning or corridor clearance.
    RackTurningYield,
    /// Cook waited for an occupied station or door slot.
    StationQueueWait,
}

impl ConflictEventKind {
    /// Canonical lowercase wire string.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::AisleYield => "aisle_yield",
            Self::DoorSwingBlocked => "door_swing_blocked",
            Self::DoorHoldCongestion => "door_hold_congestion",
            Self::RackTurningYield => "rack_turning_yield",
            Self::StationQueueWait => "station_queue_wait",
        }
    }
}

/// Structured conflict event logged for diagnostics and replay overlays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpatialConflictEvent {
    /// Event start timestamp [ms].
    pub t_ms: u64,
    /// Conflict category.
    pub kind: ConflictEventKind,
    /// Affected cook or door identifier.
    pub actor_id: String,
    /// Obstructing entity identifier (cook, rack, door, or station).
    pub blocker_id: String,
    /// World X coordinate [mm].
    pub x_mm: i32,
    /// World Y coordinate [mm].
    pub y_mm: i32,
    /// Aggregated duration of this contiguous conflict episode [ms].
    pub duration_ms: u64,
}

/// Per-door realized opening history synchronized with `KM4.2` `StratifiedOpening`.
#[derive(Clone, Debug, PartialEq)]
pub struct DoorThermalTrace {
    /// Door identifier.
    pub door_id: String,
    /// Parent fixture identifier.
    pub fixture_id: String,
    /// Door kind.
    pub kind: DoorKind,
    /// Time-integrated opening exposure `integral u(t) dt` [s].
    pub open_integral_s: f64,
    /// Total wall-clock seconds where `u(t) > 0.01` [s].
    pub open_duration_s: f64,
    /// Extra door-open dwell caused by emergent aisle/doorway congestion [s].
    pub conflict_dwell_s: f64,
    /// Total integrated Gosney–Olama thermal infiltration penalty [J] (positive magnitude).
    pub infiltration_energy_j: f64,
    /// Total integrated Gosney–Olama thermal infiltration penalty [BTU].
    pub infiltration_btu: f64,
    /// Signed net sensible + latent energy transferred into the enclosure [J].
    pub signed_enclosure_energy_j: f64,
    /// Integrated freezer frost-fusion energy penalty [J] (`0.0` for above-freezing enclosures).
    pub frost_fusion_energy_j: f64,
    /// Sampled `(t_ms, u)` opening-fraction signal for direct `KM4.2` `StratifiedOpening` replay.
    pub opening_samples: Vec<(u64, f64)>,
}

/// Realized timing decomposition for one task node fed into max-plus tropical analysis.
#[derive(Clone, Debug, PartialEq)]
pub struct RealizedTaskMetrics {
    /// Task index in `KitchenLayout::tasks`.
    pub task_index: usize,
    /// Task identifier.
    pub task_id: String,
    /// Wall-clock start time [s].
    pub start_s: f64,
    /// Wall-clock finish time [s].
    pub finish_s: f64,
    /// Unobstructed travel duration [s].
    pub transit_s: f64,
    /// Station occupancy queue wait duration [s].
    pub queue_wait_s: f64,
    /// Emergent aisle-yield / rack-negotiation delay [s].
    pub aisle_yield_s: f64,
    /// Door open/close + congestion dwell delay [s].
    pub door_conflict_s: f64,
    /// Intrinsic culinary process duration [s].
    pub process_s: f64,
    /// Total realized latency `finish_s - effective_release_s` [s].
    pub realized_latency_s: f64,
}

/// Per-station occupancy summary matching `fldt-catering-twin::calibration` M3 schema.
#[derive(Clone, Debug, PartialEq)]
pub struct StationOccupancySeries {
    /// Fixture/station identifier.
    pub fixture_id: String,
    /// Station kind.
    pub station_kind: StationKind,
    /// Total occupied cook-seconds at this station [s].
    pub occupied_cook_s: f64,
    /// Peak simultaneous cook count observed.
    pub peak_occupancy: usize,
    /// Sampled `(t_ms, active_cooks)` time series at replay cadence.
    pub samples: Vec<(u64, u16)>,
}

/// Explicit ergonomic evidence metadata (`Color::Estimated`, zero clinical certification).
#[derive(Clone, Debug, PartialEq)]
pub struct ErgonomicTorqueSummary {
    /// Evidence color string (`"Color::Estimated"`).
    pub evidence_color: &'static str,
    /// Estimator identity string.
    pub estimator_id: &'static str,
    /// Model-form fractional dispersion band.
    pub dispersion: f64,
    /// Mandatory no-claim disclaimer.
    pub disclaimer: &'static str,
    /// Peak L5/S1 lumbar flexion torque proxy across all cooks and frames [N*m].
    pub peak_lumbar_torque_nm: f64,
    /// Time-averaged lumbar torque proxy across active working ticks [N*m].
    pub mean_lumbar_torque_nm: f64,
}

/// Complete shift-level spatial-contact & critical-path report (`SpatialSimReport`, M3).
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialSimReport {
    /// Scenario identifier.
    pub scenario_id: String,
    /// Number of simulation ticks executed.
    pub total_ticks: u64,
    /// Total simulated duration [s].
    pub simulated_duration_s: f64,
    /// Number of completed tasks vs total scheduled tasks.
    pub completed_tasks: usize,
    /// Total scheduled tasks.
    pub total_tasks: usize,
    /// Total meals served across completed tasks.
    pub total_meals_served: u32,
    /// Median (`p50`) dock-out finish tick across dock-out tasks (or all tasks if none tagged).
    pub p50_dock_out_tick: u64,
    /// 95th-percentile (`p95`) dock-out finish tick.
    pub p95_dock_out_tick: u64,
    /// Max-plus tropical critical-path analysis of the realized shift DAG.
    pub critical_path: KitchenCriticalPath,
    /// Total cook walking distance summed across crew [m].
    pub total_walk_distance_m: f64,
    /// Estimated walking steps per 100 meals served (`distance / stride / (meals / 100)`).
    pub steps_per_100_meals: f64,
    /// Ratio of in-place body pivots (`|dtheta| >= 0.45 rad` with `< 0.15 m` translation) to steps.
    pub pivot_vs_step_ratio: f64,
    /// Total emergent aisle-yield & rack-turning delay summed across all cooks [s].
    pub total_aisle_yield_s: f64,
    /// Total door-conflict dwell seconds (door swing blocks + congestion holds) [s].
    pub door_conflict_dwell_s: f64,
    /// Total time-integrated door opening exposure `sum integral u_d(t) dt` [s].
    pub total_door_open_integral_s: f64,
    /// Total Gosney–Olama doorway infiltration energy across all doors [J].
    pub total_infiltration_j: f64,
    /// Total Gosney–Olama doorway infiltration energy across all doors [BTU].
    pub total_infiltration_btu: f64,
    /// Maximum pairwise geometric interpenetration observed across every frame [mm].
    /// Strictly `< 1.0 mm` (zero-interpenetration invariant).
    pub max_penetration_mm: f64,
    /// Peak L5/S1 lumbar torque proxy [N*m] (see [`Self::ergonomics`], `Color::Estimated`).
    pub peak_lumbar_torque_nm: f64,
    /// Ergonomic proxy summary tagged `Color::Estimated`.
    pub ergonomics: ErgonomicTorqueSummary,
    /// Per-door realized opening & infiltration summaries.
    pub door_traces: Vec<DoorThermalTrace>,
    /// Per-task realized timing decomposition.
    pub task_metrics: Vec<RealizedTaskMetrics>,
    /// Per-station occupancy time series.
    pub station_occupancy: Vec<StationOccupancySeries>,
    /// Total broad-phase pair checks pruned by `fs-contact`.
    pub broad_phase_pruned_pairs: u64,
    /// Total broad-phase candidate pairs inspected.
    pub broad_phase_checked_pairs: u64,
}

/// Complete output bundle produced by [`simulate_kitchen_spatial`].
#[derive(Clone, Debug, PartialEq)]
pub struct KitchenSpatialOutcome {
    /// M3 spatial-contact, critical-path, and thermal-coupling summary.
    pub report: SpatialSimReport,
    /// Structured conflict events logged during the shift.
    pub conflict_events: Vec<SpatialConflictEvent>,
    /// Byte-free `fldt.catering.sim_replay.v1` structured payload.
    pub replay: SimReplayPayloadV1,
    /// Pass-P9 structured numeric congestion-heatmap contour grid (zero SVG/HTML).
    pub congestion_contour: CongestionContourGridV1,
}

// ===========================================================================
// Ergonomic Lumbar Torque Proxy (`Color::Estimated`)
// ===========================================================================

/// Compute an explicit `Color::Estimated` L5/S1 lumbar flexion torque proxy [N*m]
/// from standing height, carried pan mass, work elevation, and rack push load.
///
/// This is a pre-operational layout screening proxy only and makes ZERO clinical
/// or OSHA ergonomic injury certification claims ([`ERGONOMIC_NO_CLAIM`]).
#[must_use]
pub fn estimate_lumbar_torque_nm(
    cook_height_m: f64,
    torso_lever_arm_m: f64,
    carrying_mass_kg: f64,
    work_height_m: f64,
    push_force_n: f64,
) -> f64 {
    let elbow_height_m = 0.62 * cook_height_m;
    let lumbar_height_m = 0.53 * cook_height_m;
    let delta_h = (elbow_height_m - work_height_m).abs();
    // Estimate forward trunk flexion angle from vertical reach away from neutral elbow height.
    let flexion_rad = (delta_h / (0.55 * cook_height_m)).clamp(0.0, 0.95);
    let m_torso_kg = 33.75; // ~45% of 75 kg reference upper body
    let torso_cg_m = 0.24;
    let torso_moment = m_torso_kg * STANDARD_GRAVITY_M_S2 * torso_cg_m * det::sin(flexion_rad);

    // Additional horizontal reach extension when stooping or reaching high into a combi/deck oven.
    let reach_arm_m = torso_lever_arm_m + 0.18 * det::sin(flexion_rad);
    let load_moment = carrying_mass_kg.max(0.0) * STANDARD_GRAVITY_M_S2 * reach_arm_m;

    // Rack pushing moment about L5/S1 from handle height (~1.05 m) relative to lumbar pivot.
    let handle_moment = push_force_n.max(0.0) * (1.05 - lumbar_height_m).abs();

    torso_moment + load_moment + handle_moment
}

// ===========================================================================
// Exact Gosney–Olama (1975) Doorway Infiltration Kernel (matching `fs-airflow`)
// ===========================================================================

const DRY_AIR_GAS_CONSTANT_J_KG_K: f64 = 8.314_462_618 / 0.028_964_7;
const WATER_AIR_MOLAR_MASS_RATIO: f64 = 18.015_28 / 28.964_7;
const CP_DRY_AIR_J_KG_K: f64 = 1006.0;
const CP_WATER_VAPOR_J_KG_K: f64 = 1860.0;
const LATENT_HEAT_VAPORIZATION_0C_J_KG: f64 = 2_501_000.0;
const LATENT_HEAT_FUSION_ICE_J_KG: f64 = 333_550.0;
const FREEZING_POINT_K: f64 = 273.15;
const WATER_TRIPLE_POINT_K: f64 = 273.16;
const WATER_TRIPLE_PRESSURE_PA: f64 = 611.657;
const WATER_CRITICAL_TEMP_K: f64 = 647.096;
const WATER_CRITICAL_PRESSURE_PA: f64 = 22_064_000.0;

/// Instantaneous Gosney–Olama doorway infiltration evaluation at opening fraction `u`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoorInfiltrationStep {
    /// Bidirectional counterflow mass rate [kg/s].
    pub mass_flow_kg_s: f64,
    /// Signed total moist-air enthalpy rate entering the enclosure [W].
    /// Positive warms a cooler/freezer; negative cools a hot oven to ambient.
    pub signed_total_power_w: f64,
    /// Freezer frost-fusion heat rejection load [W] (`>= 0`).
    pub frost_fusion_power_w: f64,
    /// Positive thermal penalty magnitude [W] (`|signed_total_power_w| + frost_fusion_power_w`).
    pub penalty_power_w: f64,
}

/// Wagner–Pruss (IAPWS-95) liquid saturation vapor pressure (`>= 273.15 K`) or
/// Wagner–Riethmann–Feistel (2011) Ice Ih sublimation vapor pressure (`< 273.15 K`) [Pa].
#[must_use]
pub fn saturation_vapor_pressure_pa(temperature_k: f64) -> f64 {
    let t = temperature_k.clamp(180.0, 600.0);
    if t >= FREEZING_POINT_K {
        let tau = 1.0 - t / WATER_CRITICAL_TEMP_K;
        let sqrt_tau = det::sqrt(tau);
        let tau15 = tau * sqrt_tau;
        let tau3 = tau * tau * tau;
        let tau35 = tau3 * sqrt_tau;
        let tau4 = tau3 * tau;
        let tau75 = tau4 * tau35;
        let poly = -7.859_517_83 * tau + 1.844_082_59 * tau15 - 11.786_649_7 * tau3
            + 22.680_741_1 * tau35
            - 15.961_871_9 * tau4
            + 1.801_225_02 * tau75;
        WATER_CRITICAL_PRESSURE_PA * det::exp((WATER_CRITICAL_TEMP_K / t) * poly)
    } else {
        let theta = t / WATER_TRIPLE_POINT_K;
        let exponent = (-21.214_400_6 * det::pow(theta, 0.003_333_333_333_333_333_5)
            + 27.320_381_9 * det::pow(theta, 1.206_666_666_666_666_8)
            - 6.105_981_30 * det::pow(theta, 1.703_333_333_333_333_4))
            / theta;
        WATER_TRIPLE_PRESSURE_PA * det::exp(exponent)
    }
}

fn moist_air_density_and_enthalpy(
    temperature_k: f64,
    relative_humidity: f64,
    barometric_pressure_pa: f64,
) -> (f64, f64, f64) {
    let p_sat = saturation_vapor_pressure_pa(temperature_k);
    let p_v = (relative_humidity.clamp(0.0, 1.0) * p_sat).min(0.95 * barometric_pressure_pa);
    let p_dry = barometric_pressure_pa - p_v;
    let w = WATER_AIR_MOLAR_MASS_RATIO * (p_v / p_dry);
    let y_v = w / (1.0 + w);
    let rho = (barometric_pressure_pa / (DRY_AIR_GAS_CONSTANT_J_KG_K * temperature_k))
        * (1.0 - (1.0 - WATER_AIR_MOLAR_MASS_RATIO) * (p_v / barometric_pressure_pa));
    let t_c = temperature_k - FREEZING_POINT_K;
    let h_da = CP_DRY_AIR_J_KG_K * t_c
        + w * (LATENT_HEAT_VAPORIZATION_0C_J_KG + CP_WATER_VAPOR_J_KG_K * t_c);
    let h_moist = h_da / (1.0 + w);
    (rho, y_v, h_moist)
}

/// Evaluate exact Gosney–Olama (1975) doorway counterflow infiltration at instantaneous
/// opening fraction `open_fraction` in `[0, 1]`.
///
/// Matches `crates/fs-airflow/src/opening.rs::solve_gosney_olama_infiltration` using
/// `C_d = 0.663` (or caller override) and deterministic [`fs_math::det`] transcendentals.
#[must_use]
pub fn evaluate_door_infiltration(
    door: &ApplianceDoorSpec,
    open_fraction: f64,
    ambient_temp_k: f64,
    ambient_rh: f64,
    barometric_pressure_pa: f64,
) -> DoorInfiltrationStep {
    let u = open_fraction.clamp(0.0, 1.0);
    if u <= 0.0 || door.curtain_transmission <= 0.0 {
        return DoorInfiltrationStep {
            mass_flow_kg_s: 0.0,
            signed_total_power_w: 0.0,
            frost_fusion_power_w: 0.0,
            penalty_power_w: 0.0,
        };
    }

    let (rho_amb, yv_amb, h_amb) =
        moist_air_density_and_enthalpy(ambient_temp_k, ambient_rh, barometric_pressure_pa);
    let (rho_enc, yv_enc, h_enc) = moist_air_density_and_enthalpy(
        door.enclosure_temp_k,
        door.enclosure_rh,
        barometric_pressure_pa,
    );

    let (rho_heavy, rho_light) = if rho_enc > rho_amb {
        (rho_enc, rho_amb)
    } else if rho_amb > rho_enc {
        (rho_amb, rho_enc)
    } else {
        return DoorInfiltrationStep {
            mass_flow_kg_s: 0.0,
            signed_total_power_w: 0.0,
            frost_fusion_power_w: 0.0,
            penalty_power_w: 0.0,
        };
    };

    let area_eff =
        door.geometry.leaf_width_m * door.geometry.opening_height_m * u * door.curtain_transmission;
    let density_ratio = rho_heavy / rho_light;
    let denom = 1.0 + det::pow(density_ratio, 1.0 / 3.0);
    let fm = det::pow(2.0 / denom, 1.5);
    let rel_buoyancy = (rho_heavy - rho_light) / rho_heavy;

    let mass_flow_kg_s = (door.discharge_coefficient / 3.0)
        * area_eff
        * rho_heavy
        * det::sqrt(rel_buoyancy)
        * det::sqrt(STANDARD_GRAVITY_M_S2 * door.geometry.opening_height_m)
        * fm;

    let signed_total_power_w = mass_flow_kg_s * (h_amb - h_enc);
    let mdot_h2o = mass_flow_kg_s * (yv_amb - yv_enc);
    let frost_fusion_power_w = if door.enclosure_temp_k < FREEZING_POINT_K && mdot_h2o > 0.0 {
        mdot_h2o * LATENT_HEAT_FUSION_ICE_J_KG
    } else {
        0.0
    };
    let penalty_power_w = signed_total_power_w.abs() + frost_fusion_power_w;

    DoorInfiltrationStep {
        mass_flow_kg_s,
        signed_total_power_w,
        frost_fusion_power_w,
        penalty_power_w,
    }
}

/// Convenience helper invoking [`simulate_kitchen_spatial`] with a fresh uncancelled [`CancelGate`].
pub fn run_kitchen_spatial_uncancelled(
    layout: &KitchenLayout,
    config: SpatialSimConfig,
) -> Result<KitchenSpatialOutcome, KitchenFlowError> {
    let gate = CancelGate::new();
    simulate_kitchen_spatial(layout, config, &gate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn obb_sat_and_door_arc_penetration_exact_boundaries() {
        // 20.5" x 26" speed rack at origin aligned with +X
        let rack = Obb2D::new(
            Vec2::new(0.0, 0.0),
            0.5 * SPEED_RACK_LENGTH_M,
            0.5 * SPEED_RACK_WIDTH_M,
            0.0,
        );
        // Cook outside by 10 mm along +Y
        let clear_cook = Vec2::new(0.0, 0.5 * SPEED_RACK_WIDTH_M + DEFAULT_COOK_RADIUS_M + 0.01);
        assert_eq!(
            circle_vs_obb_penetration(clear_cook, DEFAULT_COOK_RADIUS_M, rack),
            0.0
        );
        // Cook overlapping by 25 mm along +Y
        let overlap_cook = Vec2::new(
            0.0,
            0.5 * SPEED_RACK_WIDTH_M + DEFAULT_COOK_RADIUS_M - 0.025,
        );
        let pen = circle_vs_obb_penetration(overlap_cook, DEFAULT_COOK_RADIUS_M, rack);
        assert!((pen - 0.025).abs() < 1.0e-12);

        // Door swinging 90 deg from +X into +Y sweeps through (0.35, 0.35)
        let door = DoorGeometry {
            hinge: Vec2::new(0.0, 0.0),
            leaf_width_m: 0.62,
            leaf_thickness_m: 0.05,
            opening_height_m: 1.80,
            closed_angle_rad: 0.0,
            swing_sign: 1.0,
            max_swing_rad: core::f64::consts::FRAC_PI_2,
            sliding: false,
        };
        let swept_pen = door.circle_vs_swept_arc_penetration(Vec2::new(0.35, 0.35), 0.15, 0.0, 1.0);
        assert!(swept_pen > 0.10, "swept arc must catch interior actor");
        let outside_pen =
            door.circle_vs_swept_arc_penetration(Vec2::new(0.95, 0.95), 0.24, 0.0, 1.0);
        assert_eq!(outside_pen, 0.0);
    }

    #[test]
    fn tropical_critical_path_computes_bounds_slack_and_refuses_cycles() {
        let dag = TropicalTaskDag::new(vec![10.0, 25.0, 12.0, 8.0])
            .with_edge(0, 1)
            .with_edge(0, 2)
            .with_edge(1, 3)
            .with_edge(2, 3);
        let cp = dag.critical_path().expect("acyclic DAG");
        assert!((cp.makespan_s - 43.0).abs() < 1.0e-12);
        assert!(cp.makespan_lo_s <= cp.makespan_s);
        assert!(cp.makespan_hi_s >= cp.makespan_s);
        assert!(cp.path_is_unique);
        assert_eq!(cp.path, vec![0, 1, 3]);
        assert_eq!(cp.bottleneck_task, Some(1));
        assert!((cp.slack_s[2] - 13.0).abs() < 1.0e-12);

        let cyclic = TropicalTaskDag::new(vec![5.0, 5.0])
            .with_edge(0, 1)
            .with_edge(1, 0);
        assert_eq!(cyclic.critical_path(), Err(TropicalAnalysisError::Cyclic));
    }
}
