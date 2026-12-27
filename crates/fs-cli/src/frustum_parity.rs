//! `frankensim [--json] frustum-parity <synthetic-self-test|grade> ...` (`KM7.5`).
//!
//! No kitchen has been measured for this command. `synthetic-self-test` scores
//! numbers that formulas in this file produce on both sides, so it exercises the
//! camera geometry and the scoring arithmetic and says nothing about a kitchen.
//! `grade` refuses: it has no way to read a site's own observations.
//!
//! Strictly **L6** orchestration bridging **L5** [`fs_render::camera::PhysicalCamera`]
//! and **L4** [`fs_eproc::PairwiseRace`] with **ZERO L4<->L5 crate dependencies**
//! (`xtask check-layers` strictly clean).
//!
//! # Core Capabilities
//! 1. **Geometric 4K Virtual-Frustum & Occlusion Projection (Zero Pixels / Zero Video Bytes):**
//!    - Defines [`CameraCalibration3d`] (`fx, fy, cx, cy`, Brown–Conrady distortion,
//!      6-DOF extrinsics) and [`FixtureBox3d`] Z-height enrichment for
//!      `fldt.physics.scene_request.v1`.
//!    - Loads each ceiling camera into L5 [`fs_render::camera::PhysicalCamera`] and
//!      evaluates deterministic visibility/occlusion masks `v_{z,t}` across monitored
//!      zones, detecting hood/rack/door blind spots and hard-refusing with
//!      [`FrustumParityError::CameraOccludedBelow70Pct`] whenever unoccluded coverage
//!      drops below `70%`.
//!    - Computes virtual-camera station occupancy, corridor flux, door-open events,
//!      and pan-arrival milestone timestamps strictly geometrically (`< 5 s` per 8-hour
//!      shift, zero rendered video frames, `golden_cliphandle_no_bytes`).
//! 2. **Anytime-Valid Sequential Scoring (`fs_eproc::PairwiseRace`):**
//!    - Refuses the partition `blind-holdout` outright
//!      ([`FrustumParityError::BlindHoldoutRefused`]): nothing here reads a measured file.
//!    - Refuses rows at or before the calibration cutoff (`t <= calibration_end_epoch_s`)
//!      with [`FrustumParityError::CalibrationOverlapDetected`].
//!    - Evaluates all 4 FLDT M3 spatial/camera gates (`occupancy_mae <= 1.00`,
//!      `corridor_flux_mape <= 20%`, `milestone_p90_mae <= 8 min`, `spearman_rho >= 0.65`)
//!      plus walk-in/equipment thermal probe P90 MAE `<= 2.5 F`, yield/COGS error
//!      improvement `>= 25%` vs static `M1`, and utility kW/therm MAPE `<= 10%`.
//!    - Races frozen-twin composite loss against FLDT 0D stub null (`fldt-stub-v0`)
//!      across cycle blocks using [`fs_eproc::PairwiseRace`] + [`fs_eproc::combine_average`].
//!    - Records a day outside the limits in the receipt and `decisions.json`
//!      (never silently excluded).
//! 3. **Pass-P9 Structured Contour JSON & Byte-Free SHA-256 / BLAKE3 Receipts:**
//!    - Emits structured numeric thermal/congestion contour JSON with zero raw
//!      `<svg>`, `<script>`, HTML markup, video bytes, or PII, validated by
//!      [`assert_pass_p9_clean`] and Law V-L16 whole-token [`assert_oem_clean`].
//!
//! # Operating Discipline
//! - `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero `serde`,
//!   `fs_math::det` transcendentals only, `Color::Estimated` non-promotion.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::Path;

use fs_blake3::hash_bytes;
use fs_eproc::{LossSpan, PairwiseRace, combine_average};
use fs_evidence::Color;
use fs_geom::{Point3, Vec3};
use fs_math::det;
use fs_render::camera::{
    Aperture, CameraError, CameraProjection, OpticalCenterProjection, PhysicalCamera,
};

use crate::json_read::JsonValue;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

/// Frozen schema identifier for 3D-enriched FLDT scene requests.
pub const SCENE_REQUEST_SCHEMA_ID: &str = "fldt.physics.scene_request.v1";
/// Frozen schema identifier for byte-free simulation replay receipts.
pub const SIM_REPLAY_SCHEMA_ID: &str = "fldt.catering.sim_replay.v1";
/// Schema identifier of the self-test receipt. It is not a kitchen grade receipt.
pub const SELF_TEST_RECEIPT_SCHEMA_ID: &str = "frankensim-kitchen-parity-self-test-v1";
/// Frozen schema identifier for Pass-P9 numeric thermal/congestion contour grids.
pub const CONTOUR_GRID_SCHEMA_ID: &str = "fldt.physics.contour_grid.v1";
/// Explicit engineering-screen authority tag.
pub const FRUSTUM_AUTHORITY_TAG: &str = "PreOperationalDesignScreen";
/// Explicit regulatory no-claim boundary notice.
pub const FRUSTUM_NO_CLAIM: &str = "NoRegulatoryCertification: PreOperationalDesignScreen camera-coverage geometry and a synthetic self-test of the scoring arithmetic only; no kitchen was measured; no video or image bytes are read or written.";
/// Where every observation of the built-in fixture comes from.
pub const SYNTHETIC_OBSERVATION_SOURCE: &str = "formulas in crates/fs-cli/src/frustum_parity.rs; the predictions are the same formulas plus fixed offsets";

/// Minimum unoccluded camera coverage fraction required per monitored zone (`70%`).
pub const MIN_UNOCCLUDED_COVERAGE: f64 = 0.70;
/// M3 parity gate ceiling for station occupancy MAE [agents].
pub const MAX_OCCUPANCY_MAE: f64 = 1.00;
/// M3 parity gate ceiling for corridor flux MAPE [%].
pub const MAX_CORRIDOR_FLUX_MAPE_PCT: f64 = 20.0;
/// M3 parity gate ceiling for pan-arrival milestone P90 MAE [min].
pub const MAX_MILESTONE_P90_MAE_MIN: f64 = 8.0;
/// M3 parity gate floor for Spearman rank correlation `rho`.
pub const MIN_SPEARMAN_RHO: f64 = 0.65;
/// KQ3 thermal walk-in/equipment probe P90 MAE ceiling [deg F].
pub const MAX_THERMAL_P90_MAE_F: f64 = 2.5;
/// KQ3 minimum yield/COGS error reduction vs static `M1` [%].
pub const MIN_YIELD_IMPROVEMENT_VS_M1_PCT: f64 = 25.0;
/// KQ3 utility kW/therm MAPE ceiling [%].
pub const MAX_UTILITY_MAPE_PCT: f64 = 10.0;

const FRUSTUM_USAGE: &str = "frankensim [--json] frustum-parity <synthetic-self-test <out_dir> | grade <request.json> <out_dir>>";

/// Former Law V-L16 OEM brand denylist, now empty: the owner lifted V-L16 on
/// 2026-11-28 so equipment can be named by make and model.
const FORBIDDEN_OEM_TOKENS: &[&str] = &[];

/// Brown–Conrady radial (`k1, k2`) and tangential (`p1, p2`) lens distortion parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensDistortion {
    /// First radial distortion coefficient `k1`.
    pub k1: f64,
    /// Second radial distortion coefficient `k2`.
    pub k2: f64,
    /// First tangential decentering coefficient `p1`.
    pub p1: f64,
    /// Second tangential decentering coefficient `p2`.
    pub p2: f64,
}

impl LensDistortion {
    /// Ideal undistorted pinhole lens (`k1 = k2 = p1 = p2 = 0`).
    pub const ZERO: Self = Self {
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    };

    fn validate(self) -> Result<(), FrustumParityError> {
        if !self.k1.is_finite()
            || !self.k2.is_finite()
            || !self.p1.is_finite()
            || !self.p2.is_finite()
        {
            return Err(FrustumParityError::InvalidCalibration(
                "lens distortion coefficients must be finite",
            ));
        }
        Ok(())
    }
}

/// 6-DOF ceiling-mounted overhead camera pose in Z-up kitchen coordinates [m].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraExtrinsics6Dof {
    /// Camera optical center position `[x, y, z]` [m].
    pub eye_m: [f64; 3],
    /// Look-at target point `[x, y, z]` [m].
    pub target_m: [f64; 3],
    /// Non-collinear up reference vector `[ux, uy, uz]`.
    pub up_ref: [f64; 3],
}

/// Explicit 3D camera calibration (`fldt.physics.scene_request.v1` enrichment).
#[derive(Clone, Debug, PartialEq)]
pub struct CameraCalibration3d {
    /// Unique camera identifier (OEM-free).
    pub camera_id: String,
    /// Sensor raster width [px] (e.g., `3840` for 4K UHD).
    pub width_px: u32,
    /// Sensor raster height [px] (e.g., `2160` for 4K UHD).
    pub height_px: u32,
    /// Horizontal focal length `fx` [px] (`> 0`).
    pub fx_px: f64,
    /// Vertical focal length `fy` [px] (`> 0`).
    pub fy_px: f64,
    /// Principal point horizontal coordinate `cx` [px].
    pub cx_px: f64,
    /// Principal point vertical coordinate `cy` [px].
    pub cy_px: f64,
    /// Lens distortion model.
    pub distortion: LensDistortion,
    /// 6-DOF world pose.
    pub extrinsics: CameraExtrinsics6Dof,
}

/// Projected 4K sensor coordinates and depth of a 3D world point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectedPixel {
    /// Sub-pixel horizontal coordinate `u` in `[0, width_px)`.
    pub u_px: f64,
    /// Sub-pixel vertical coordinate `v` in `[0, height_px)`.
    pub v_px: f64,
    /// Positive axial camera depth [m].
    pub depth_m: f64,
}

impl CameraCalibration3d {
    /// Validate intrinsics, distortion, and 6-DOF pose and build an L5
    /// [`PhysicalCamera`] from `fs-render::camera`.
    ///
    /// # Errors
    /// Returns [`FrustumParityError::InvalidCalibration`] or [`FrustumParityError::Camera`]
    /// on malformed intrinsics, distortion, OEM tokens, or degenerate pose.
    pub fn to_physical_camera(&self) -> Result<PhysicalCamera, FrustumParityError> {
        if self.camera_id.trim().is_empty() {
            return Err(FrustumParityError::InvalidCalibration(
                "camera_id must be non-empty",
            ));
        }
        assert_oem_clean("camera_id", &self.camera_id)?;
        if self.width_px == 0 || self.height_px == 0 {
            return Err(FrustumParityError::InvalidCalibration(
                "camera width_px and height_px must be positive",
            ));
        }
        if !self.fx_px.is_finite()
            || self.fx_px <= 0.0
            || !self.fy_px.is_finite()
            || self.fy_px <= 0.0
            || !self.cx_px.is_finite()
            || !self.cy_px.is_finite()
        {
            return Err(FrustumParityError::InvalidCalibration(
                "camera intrinsics fx, fy must be positive and cx, cy finite",
            ));
        }
        self.distortion.validate()?;
        let vertical_half_tan = (0.5 * f64::from(self.height_px)) / self.fy_px;
        let projection = CameraProjection::try_half_tangent(vertical_half_tan)?;
        let aperture = Aperture::try_circular(0.0)?;
        let eye = Point3::new(
            self.extrinsics.eye_m[0],
            self.extrinsics.eye_m[1],
            self.extrinsics.eye_m[2],
        );
        let target = Point3::new(
            self.extrinsics.target_m[0],
            self.extrinsics.target_m[1],
            self.extrinsics.target_m[2],
        );
        let up = Vec3::new(
            self.extrinsics.up_ref[0],
            self.extrinsics.up_ref[1],
            self.extrinsics.up_ref[2],
        );
        let dx = target.x - eye.x;
        let dy = target.y - eye.y;
        let dz = target.z - eye.z;
        let focus_dist = det::sqrt(dx * dx + dy * dy + dz * dz).max(0.1);
        Ok(PhysicalCamera::try_look_at(
            eye, target, up, projection, focus_dist, aperture,
        )?)
    }

    /// Project a 3D world point through `fs-render`'s [`PhysicalCamera`] and
    /// Brown–Conrady intrinsics, returning `Some(ProjectedPixel)` iff the point
    /// lies in front of the lens and inside the `[0, width_px) x [0, height_px)` 4K frustum.
    ///
    /// # Errors
    /// Propagates [`FrustumParityError::Camera`] if the point is non-finite.
    pub fn project_point(
        &self,
        camera: &PhysicalCamera,
        world_m: [f64; 3],
    ) -> Result<Option<ProjectedPixel>, FrustumParityError> {
        let aspect = f64::from(self.width_px) / f64::from(self.height_px);
        let proj = camera
            .project_from_optical_center(Point3::new(world_m[0], world_m[1], world_m[2]), aspect)?;
        let OpticalCenterProjection::InFront { ndc_xy, depth_m } = proj else {
            return Ok(None);
        };
        let half_tan_y = camera.raster_vertical_half_tan();
        // Normalized pinhole image-plane coordinates (x_n = X_c / Z_c, y_n = Y_c / Z_c).
        let x_n = ndc_xy[0] * aspect * half_tan_y;
        let y_n = ndc_xy[1] * half_tan_y;
        let r2 = x_n * x_n + y_n * y_n;
        let r4 = r2 * r2;
        let radial = 1.0 + self.distortion.k1 * r2 + self.distortion.k2 * r4;
        let x_d = x_n * radial
            + 2.0 * self.distortion.p1 * x_n * y_n
            + self.distortion.p2 * (r2 + 2.0 * x_n * x_n);
        let y_d = y_n * radial
            + self.distortion.p1 * (r2 + 2.0 * y_n * y_n)
            + 2.0 * self.distortion.p2 * x_n * y_n;

        let u_px = self.cx_px + self.fx_px * x_d;
        let v_px = self.cy_px - self.fy_px * y_d;
        let in_bounds = u_px >= 0.0
            && u_px < f64::from(self.width_px)
            && v_px >= 0.0
            && v_px < f64::from(self.height_px);
        if in_bounds {
            Ok(Some(ProjectedPixel {
                u_px,
                v_px,
                depth_m,
            }))
        } else {
            Ok(None)
        }
    }
}

/// 3D fixture category enriching 2D kitchen footprints with vertical Z heights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixtureKind3d {
    /// Overhead Type I/II exhaust hood canopy (`z_min ~ 2.05 m, z_max ~ 2.75 m`).
    ExhaustHood,
    /// Movable 18-pan aluminum speed rack (`z_min = 0.0 m, z_max ~ 1.80 m`).
    SpeedRack,
    /// Open combi/deck oven or walk-in door leaf.
    OpenDoorLeaf,
    /// Fixed stainless prep counter / worktable.
    PrepCounter,
    /// Structural partition or walk-in box wall.
    PartitionWall,
}

impl FixtureKind3d {
    /// Stable snake_case wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExhaustHood => "exhaust_hood",
            Self::SpeedRack => "speed_rack",
            Self::OpenDoorLeaf => "open_door_leaf",
            Self::PrepCounter => "prep_counter",
            Self::PartitionWall => "partition_wall",
        }
    }
}

/// Axis-aligned 3D kitchen fixture / occluder box (`fldt.physics.scene_request.v1` Z enrichment).
#[derive(Clone, Debug, PartialEq)]
pub struct FixtureBox3d {
    /// Unique fixture identifier (OEM-free).
    pub fixture_id: String,
    /// Fixture kind.
    pub kind: FixtureKind3d,
    /// Minimum `[x, y, z]` corner [m].
    pub min_m: [f64; 3],
    /// Maximum `[x, y, z]` corner [m].
    pub max_m: [f64; 3],
}

impl FixtureBox3d {
    fn validate(&self) -> Result<(), FrustumParityError> {
        if self.fixture_id.trim().is_empty() {
            return Err(FrustumParityError::InvalidScene(
                "fixture_id must be non-empty",
            ));
        }
        assert_oem_clean("fixture_id", &self.fixture_id)?;
        for a in 0..3 {
            if !self.min_m[a].is_finite()
                || !self.max_m[a].is_finite()
                || self.min_m[a] >= self.max_m[a]
            {
                return Err(FrustumParityError::InvalidScene(
                    "fixture box must have finite min_m < max_m along all 3 axes",
                ));
            }
        }
        Ok(())
    }
}

/// Monitored kitchen station or corridor zone evaluated for virtual-camera visibility.
#[derive(Clone, Debug, PartialEq)]
pub struct MonitoredZone2d {
    /// Unique zone identifier (OEM-free).
    pub zone_id: String,
    /// Minimum `[x, y]` floor corner [m].
    pub min_xy_m: [f64; 2],
    /// Maximum `[x, y]` floor corner [m].
    pub max_xy_m: [f64; 2],
    /// Vertical evaluation plane `z` [m] (e.g., `0.90 m` counter/torso elevation).
    pub eval_z_m: f64,
}

impl MonitoredZone2d {
    fn validate(&self) -> Result<(), FrustumParityError> {
        if self.zone_id.trim().is_empty() {
            return Err(FrustumParityError::InvalidScene(
                "zone_id must be non-empty",
            ));
        }
        assert_oem_clean("zone_id", &self.zone_id)?;
        for a in 0..2 {
            if !self.min_xy_m[a].is_finite()
                || !self.max_xy_m[a].is_finite()
                || self.min_xy_m[a] >= self.max_xy_m[a]
            {
                return Err(FrustumParityError::InvalidScene(
                    "monitored zone must have finite min_xy_m < max_xy_m",
                ));
            }
        }
        if !self.eval_z_m.is_finite() || self.eval_z_m < 0.0 {
            return Err(FrustumParityError::InvalidScene(
                "monitored zone eval_z_m must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Simulated kitchen crew agent capsule snapshot projected through the virtual frustum.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentCapsuleSnapshot {
    /// Anonymous non-PII agent role ID (e.g., `"cook-line-1"`).
    pub agent_id: String,
    /// Snapshot timestamp [Unix s].
    pub timestamp_epoch_s: u64,
    /// Ground-plane position `[x, y]` [m].
    pub pos_xy_m: [f64; 2],
    /// Ground-plane velocity `[vx, vy]` [m/s].
    pub vel_xy_m_s: [f64; 2],
    /// Capsule head elevation [m] (e.g., `1.70 m`).
    pub height_m: f64,
}

/// Per-zone virtual-camera geometric visibility & blind-spot occlusion report.
#[derive(Clone, Debug, PartialEq)]
pub struct ZoneVisibilityReport {
    /// Monitored zone identifier.
    pub zone_id: String,
    /// Fraction of zone sample points visible and unoccluded in at least one 4K frustum.
    pub visible_fraction: f64,
    /// Number of visible sample points.
    pub visible_samples: usize,
    /// Total deterministic grid sample points evaluated.
    pub total_samples: usize,
    /// Fixture IDs that occluded sightlines into this zone (deterministic sorted order).
    pub occluding_fixtures: Vec<String>,
}

/// Aggregated virtual-camera visibility & projected-event summary for a scene.
#[derive(Clone, Debug, PartialEq)]
pub struct FrustumVisibilitySummary {
    /// Per-zone visibility fractions `v_z` in `[0, 1]`.
    pub zone_reports: Vec<ZoneVisibilityReport>,
    /// Minimum visibility fraction across all monitored zones.
    pub min_zone_visibility: f64,
    /// Number of simulated agent capsule snapshots projected inside unoccluded frustums.
    pub visible_agent_detections: usize,
    /// Total simulated agent capsule snapshots evaluated.
    pub total_agent_snapshots: usize,
}

/// Where the observations of a scored day come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParityPartition {
    /// This program's own formulas wrote the observations.
    Synthetic,
    /// Observations measured at a site and withheld from the modellers. Refused:
    /// nothing in this module can read such a file.
    BlindHoldout,
}

impl ParityPartition {
    /// Stable lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Synthetic => "synthetic",
            Self::BlindHoldout => "blind-holdout",
        }
    }
}

/// The scored day: its label, its partition and its calibration cutoff.
#[derive(Clone, Debug, PartialEq)]
pub struct ParityDay {
    /// Site identifier (OEM-free).
    pub site_id: String,
    /// Day label (e.g., `"synthetic-surge-1071-meals"`).
    pub day_label: String,
    /// Where the day's observations come from.
    pub partition: ParityPartition,
    /// Total meal volume of the day (e.g., `700..1,071`).
    pub meal_count: u32,
    /// Calibration cutoff timestamp [Unix s]; all rows MUST satisfy `t > calibration_end_epoch_s`.
    pub calibration_end_epoch_s: u64,
}

/// One paired interval after the calibration cutoff: observation, twin prediction
/// and FLDT 0D stub prediction.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldOutIntervalRecord {
    /// Stable interval identifier (e.g., `"blk0-int00"`).
    pub interval_id: String,
    /// Cycle block index for `fs_eproc::combine_average` (e.g., `0..4`).
    pub cycle_block: usize,
    /// UTC Unix timestamp [s] — MUST strictly exceed `day.calibration_end_epoch_s`.
    pub timestamp_epoch_s: u64,
    /// Observed station occupancy [agents].
    pub obs_occupancy: f64,
    /// Frozen-twin virtual-frustum predicted occupancy [agents].
    pub twin_occupancy: f64,
    /// FLDT 0D stub (`fldt-stub-v0`) predicted occupancy [agents].
    pub stub_occupancy: f64,
    /// Observed corridor flux [crossings / interval].
    pub obs_corridor_flux: f64,
    /// Frozen-twin predicted corridor flux.
    pub twin_corridor_flux: f64,
    /// FLDT 0D stub predicted corridor flux.
    pub stub_corridor_flux: f64,
    /// Observed pan-arrival milestone time [min from shift start].
    pub obs_milestone_min: f64,
    /// Frozen-twin predicted milestone time [min].
    pub twin_milestone_min: f64,
    /// FLDT 0D stub predicted milestone time [min].
    pub stub_milestone_min: f64,
    /// Observed walk-in / equipment thermal probe reading [deg F].
    pub obs_thermal_f: f64,
    /// Frozen-twin predicted thermal probe reading [deg F].
    pub twin_thermal_f: f64,
    /// FLDT 0D stub predicted thermal probe reading [deg F].
    pub stub_thermal_f: f64,
    /// Observed utility demand [kW or therm/hr].
    pub obs_utility: f64,
    /// Frozen-twin predicted utility demand.
    pub twin_utility: f64,
    /// FLDT 0D stub predicted utility demand.
    pub stub_utility: f64,
    /// Static `M1` yield/COGS absolute error [USD or pct].
    pub m1_yield_cogs_error: f64,
    /// Frozen-twin yield/COGS absolute error [same units].
    pub twin_yield_cogs_error: f64,
}

/// Complete KQ3 parity gate evaluation metrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kq3ParityMetrics {
    /// Station occupancy MAE [agents] (gate `<= 1.00`).
    pub occupancy_mae: f64,
    /// Corridor flux MAPE [%] (gate `<= 20.0`).
    pub corridor_flux_mape_pct: f64,
    /// Pan-arrival milestone P90 absolute error [min] (gate `<= 8.0`).
    pub milestone_p90_mae_min: f64,
    /// Spearman rank correlation `rho` across occupancy/flux series (gate `>= 0.65`).
    pub spearman_rho: f64,
    /// Walk-in/equipment thermal probe P90 absolute error [deg F] (gate `<= 2.5`).
    pub thermal_p90_mae_f: f64,
    /// Yield/COGS error reduction vs static `M1` [%] (gate `>= 25.0`).
    pub yield_improvement_vs_m1_pct: f64,
    /// Utility kW/therm MAPE [%] (gate `<= 10.0`).
    pub utility_mape_pct: f64,
    /// Mean twin composite normalized loss in `[0, 1]`.
    pub twin_mean_composite_loss: f64,
    /// Mean `fldt-stub-v0` composite normalized loss in `[0, 1]`.
    pub stub_mean_composite_loss: f64,
    /// Combined anytime-valid `fs_eproc::combine_average` log e-value (`twin` beats `fldt-stub-v0`).
    pub pairwise_race_log_e: f64,
    /// Pre-registered alpha threshold `-ln(alpha)` for the sequential race.
    pub pairwise_race_threshold: f64,
    /// True iff `pairwise_race_log_e >= pairwise_race_threshold`.
    pub race_exceeds_threshold: bool,
}

/// Pass-P9 structured numeric thermal/congestion contour grid (strictly zero SVG/HTML/bytes).
#[derive(Clone, Debug, PartialEq)]
pub struct StructuredContourGrid {
    /// Grid X columns.
    pub nx: usize,
    /// Grid Y rows.
    pub ny: usize,
    /// Cell center X coordinates [m].
    pub x_centers_m: Vec<f64>,
    /// Cell center Y coordinates [m].
    pub y_centers_m: Vec<f64>,
    /// Row-major (`y * nx + x`) thermal field [deg F].
    pub thermal_deg_f: Vec<f64>,
    /// Row-major (`y * nx + x`) congestion density [agent-s / m²].
    pub congestion_agent_s_m2: Vec<f64>,
    /// Pre-computed numeric thermal contour isolevels [deg F].
    pub thermal_isolevels_f: Vec<f64>,
    /// Pre-computed numeric congestion contour isolevels [agent-s / m²].
    pub congestion_isolevels: Vec<f64>,
}

/// Complete deterministic output of the L6 parity scoring.
#[derive(Clone, Debug, PartialEq)]
pub struct Kq3ParityGradeReport {
    /// Day label, partition and calibration cutoff.
    pub day: ParityDay,
    /// Virtual-camera visibility and occlusion summary.
    pub visibility: FrustumVisibilitySummary,
    /// Quantitative M3 + KQ3 parity metrics and sequential e-process evidence.
    pub metrics: Kq3ParityMetrics,
    /// Per-cycle-block `PairwiseRace` log e-values before `combine_average`.
    pub block_log_e_values: Vec<f64>,
    /// Labels of the limits that were exceeded (empty iff none was).
    pub exceeded_limits: Vec<String>,
    /// True iff all 7 limits and the `PairwiseRace` threshold were met.
    pub within_limits: bool,
    /// Honest evidence color — ALWAYS [`Color::Estimated`].
    pub color: Color,
    /// Pass-P9 structured numeric contour grid.
    pub contours: StructuredContourGrid,
    /// Canonical byte-free `fldt.catering.sim_replay.v1` JSON string.
    pub replay_json: String,
    /// FIPS 180-4 SHA-256 hex digest of `replay_json`.
    pub replay_sha256: String,
    /// BLAKE3 hex digest of `replay_json`.
    pub replay_blake3: String,
    /// Canonical single-line [`SELF_TEST_RECEIPT_SCHEMA_ID`] JSONL record.
    pub receipt_jsonl: String,
    /// FIPS 180-4 SHA-256 hex digest stamped inside `receipt_jsonl`.
    pub receipt_sha256: String,
    /// Canonical `decisions.json` entry for the day, within the limits or not.
    pub decisions_json: String,
}

/// Typed red grader refusal reasons (`KM7.5`).
#[derive(Clone, Debug, PartialEq)]
pub enum FrustumParityError {
    /// Hard red refusal: a monitored zone's unoccluded 4K camera visibility dropped below 70%.
    CameraOccludedBelow70Pct {
        /// Monitored zone failing coverage.
        zone_id: String,
        /// Achieved unoccluded visibility fraction in `[0, 0.70)`.
        visible_fraction: f64,
        /// Minimum required threshold (`0.70`).
        min_required: f64,
        /// Occluding 3D fixture identifiers.
        occluding_fixtures: Vec<String>,
    },
    /// The partition `blind-holdout` was asked for. No measured file with a source and a
    /// custody record can be read here, so no score can carry that name.
    BlindHoldoutRefused {
        /// Site named by the request.
        site_id: String,
    },
    /// Hard red refusal: a scored observation lies at or before `calibration_end_epoch_s`.
    CalibrationOverlapDetected {
        /// Offending interval identifier.
        interval_id: String,
        /// Overlapping observation timestamp [Unix s].
        timestamp_epoch_s: u64,
        /// Locked calibration cutoff [Unix s].
        calibration_end_epoch_s: u64,
    },
    /// Invalid camera calibration parameters.
    InvalidCalibration(&'static str),
    /// Invalid 3D scene fixture or zone geometry.
    InvalidScene(&'static str),
    /// Invalid scoring input or `PairwiseRace` domain violation.
    InvalidGradeInput(String),
    /// Underlying L5 `fs-render::camera` admission refusal.
    Camera(CameraError),
    /// Law V-L16 violation: forbidden OEM brand token detected.
    OemBrandTokenDetected {
        /// Field containing the forbidden brand token.
        field: &'static str,
        /// Matched lowercase brand token.
        token: String,
    },
    /// Pass-P9 / `golden_cliphandle_no_bytes` violation: raw SVG/HTML/script/video/PII on wire.
    PassP9WireViolation(&'static str),
}

impl fmt::Display for FrustumParityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CameraOccludedBelow70Pct {
                zone_id,
                visible_fraction,
                min_required,
                occluding_fixtures,
            } => write!(
                f,
                "CameraOccludedBelow70Pct: zone `{zone_id}` unoccluded coverage {:.1}% < {:.1}% (occluders: {})",
                100.0 * visible_fraction,
                100.0 * min_required,
                occluding_fixtures.join(", ")
            ),
            Self::BlindHoldoutRefused { site_id } => write!(
                f,
                "partition `blind-holdout` is refused for site `{site_id}`: this command reads no measured file with a source and a custody record, so nothing it scores was measured in a kitchen or withheld from its modellers"
            ),
            Self::CalibrationOverlapDetected {
                interval_id,
                timestamp_epoch_s,
                calibration_end_epoch_s,
            } => write!(
                f,
                "CalibrationOverlapDetected: interval `{interval_id}` at {timestamp_epoch_s}s <= calibration_end_epoch_s={calibration_end_epoch_s}s"
            ),
            Self::InvalidCalibration(msg) => write!(f, "invalid 3D camera calibration: {msg}"),
            Self::InvalidScene(msg) => write!(f, "invalid 3D kitchen scene: {msg}"),
            Self::InvalidGradeInput(msg) => write!(f, "invalid parity input: {msg}"),
            Self::Camera(err) => write!(f, "fs-render camera error: {err:?}"),
            Self::OemBrandTokenDetected { field, token } => write!(
                f,
                "Law V-L16 OEM brand token `{token}` forbidden in field `{field}`"
            ),
            Self::PassP9WireViolation(marker) => {
                write!(f, "Pass-P9 / no-bytes wire violation detected: `{marker}`")
            }
        }
    }
}

impl std::error::Error for FrustumParityError {}

impl From<CameraError> for FrustumParityError {
    fn from(value: CameraError) -> Self {
        Self::Camera(value)
    }
}

/// Whole-token Law V-L16 OEM brand screen.
///
/// # Errors
/// Returns [`FrustumParityError::OemBrandTokenDetected`] if any forbidden OEM token matches.
pub fn assert_oem_clean(field: &'static str, text: &str) -> Result<(), FrustumParityError> {
    for raw_token in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw_token.is_empty() {
            continue;
        }
        let lower = raw_token.to_ascii_lowercase();
        if FORBIDDEN_OEM_TOKENS.iter().any(|&oem| oem == lower) {
            return Err(FrustumParityError::OemBrandTokenDetected {
                field,
                token: lower,
            });
        }
    }
    Ok(())
}

/// Pass-P9 & `golden_cliphandle_no_bytes` screen refusing raw `<svg>`, `<script>`,
/// HTML tags, embedded base64/video/image bytes, or PII markers on the wire.
///
/// # Errors
/// Returns [`FrustumParityError::PassP9WireViolation`] if any forbidden payload marker appears.
pub fn assert_pass_p9_clean(wire_text: &str) -> Result<(), FrustumParityError> {
    let lower = wire_text.to_ascii_lowercase();
    // Exempt only the explicit Pass-P9 compliance attestation `"no_video_bytes":true`;
    // any actual `video_bytes` field or `"no_video_bytes":false` remains hard-refused.
    let scrubbed = lower
        .replace("\"no_video_bytes\":true", "")
        .replace("\"no_video_bytes\": true", "");
    for marker in [
        "<svg",
        "</svg",
        "<script",
        "<html",
        "<iframe",
        "data:image/",
        "data:video/",
        "base64,",
        "video_bytes",
        "frame_jpeg",
        "frame_png",
        "face_embedding",
    ] {
        if scrubbed.contains(marker) {
            return Err(FrustumParityError::PassP9WireViolation(marker));
        }
    }
    Ok(())
}

/// Exact geometric ray-segment vs AABB slab intersection for `t in (1e-6, dist - 1e-6)`.
#[must_use]
fn segment_hits_aabb(
    origin: [f64; 3],
    unit_dir: [f64; 3],
    dist: f64,
    bmin: [f64; 3],
    bmax: [f64; 3],
) -> bool {
    let mut tmin = 1.0e-6_f64;
    let mut tmax = dist - 1.0e-6_f64;
    if tmax <= tmin {
        return false;
    }
    for a in 0..3 {
        let d = unit_dir[a];
        let o = origin[a];
        if d.abs() < 1.0e-12 {
            if o < bmin[a] || o > bmax[a] {
                return false;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t0 = (bmin[a] - o) * inv_d;
            let mut t1 = (bmax[a] - o) * inv_d;
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            if t0 > tmin {
                tmin = t0;
            }
            if t1 < tmax {
                tmax = t1;
            }
            if tmax <= tmin {
                return false;
            }
        }
    }
    true
}

/// Compute strictly geometric 4K virtual-frustum visibility & 3D occlusion masks
/// `v_{z,t}` using L5 [`PhysicalCamera`] and enforce the `>= 70%` unoccluded coverage gate.
///
/// # Errors
/// Returns [`FrustumParityError::CameraOccludedBelow70Pct`] if any monitored zone
/// falls below `70%` unoccluded visibility, or validation/camera errors on malformed inputs.
#[allow(clippy::too_many_lines)]
pub fn evaluate_camera_visibility(
    cameras: &[CameraCalibration3d],
    fixtures: &[FixtureBox3d],
    zones: &[MonitoredZone2d],
    agents: &[AgentCapsuleSnapshot],
    grid_samples_per_axis: usize,
) -> Result<FrustumVisibilitySummary, FrustumParityError> {
    if cameras.is_empty() {
        return Err(FrustumParityError::InvalidCalibration(
            "at least one CameraCalibration3d is required",
        ));
    }
    if zones.is_empty() {
        return Err(FrustumParityError::InvalidScene(
            "at least one MonitoredZone2d is required",
        ));
    }
    if grid_samples_per_axis == 0 {
        return Err(FrustumParityError::InvalidScene(
            "grid_samples_per_axis must be at least 1",
        ));
    }

    let mut phys_cameras = Vec::with_capacity(cameras.len());
    for cal in cameras {
        phys_cameras.push(cal.to_physical_camera()?);
    }
    for f in fixtures {
        f.validate()?;
    }
    for z in zones {
        z.validate()?;
    }

    let mut zone_reports = Vec::with_capacity(zones.len());
    let mut min_vis = 1.0_f64;

    for zone in zones {
        let mut visible_samples = 0_usize;
        let total_samples = grid_samples_per_axis * grid_samples_per_axis;
        let mut occluders: Vec<String> = Vec::new();
        let dx_step = (zone.max_xy_m[0] - zone.min_xy_m[0]) / (grid_samples_per_axis as f64);
        let dy_step = (zone.max_xy_m[1] - zone.min_xy_m[1]) / (grid_samples_per_axis as f64);

        for ix in 0..grid_samples_per_axis {
            let px = zone.min_xy_m[0] + ((ix as f64) + 0.5) * dx_step;
            for iy in 0..grid_samples_per_axis {
                let py = zone.min_xy_m[1] + ((iy as f64) + 0.5) * dy_step;
                let sample_pt = [px, py, zone.eval_z_m];
                let mut seen_by_any_camera = false;

                for (cal, cam) in cameras.iter().zip(phys_cameras.iter()) {
                    if cal.project_point(cam, sample_pt)?.is_none() {
                        continue;
                    }
                    let eye = cal.extrinsics.eye_m;
                    let vx = sample_pt[0] - eye[0];
                    let vy = sample_pt[1] - eye[1];
                    let vz = sample_pt[2] - eye[2];
                    let dist = det::sqrt(vx * vx + vy * vy + vz * vz);
                    if dist <= 1.0e-9 {
                        seen_by_any_camera = true;
                        break;
                    }
                    let udir = [vx / dist, vy / dist, vz / dist];
                    let mut blocked = false;
                    for fix in fixtures {
                        if segment_hits_aabb(eye, udir, dist, fix.min_m, fix.max_m) {
                            blocked = true;
                            if !occluders.iter().any(|id| id == &fix.fixture_id) {
                                occluders.push(fix.fixture_id.clone());
                            }
                        }
                    }
                    if !blocked {
                        seen_by_any_camera = true;
                        break;
                    }
                }
                if seen_by_any_camera {
                    visible_samples += 1;
                }
            }
        }

        occluders.sort();
        let visible_fraction = (visible_samples as f64) / (total_samples as f64);
        if visible_fraction < MIN_UNOCCLUDED_COVERAGE {
            return Err(FrustumParityError::CameraOccludedBelow70Pct {
                zone_id: zone.zone_id.clone(),
                visible_fraction,
                min_required: MIN_UNOCCLUDED_COVERAGE,
                occluding_fixtures: occluders,
            });
        }
        if visible_fraction < min_vis {
            min_vis = visible_fraction;
        }
        zone_reports.push(ZoneVisibilityReport {
            zone_id: zone.zone_id.clone(),
            visible_fraction,
            visible_samples,
            total_samples,
            occluding_fixtures: occluders,
        });
    }

    // Project simulated agent capsule head/torso points through unoccluded frustums.
    let mut visible_agent_detections = 0_usize;
    for ag in agents {
        let pt = [ag.pos_xy_m[0], ag.pos_xy_m[1], 0.65 * ag.height_m];
        let mut detected = false;
        for (cal, cam) in cameras.iter().zip(phys_cameras.iter()) {
            if cal.project_point(cam, pt)?.is_none() {
                continue;
            }
            let eye = cal.extrinsics.eye_m;
            let vx = pt[0] - eye[0];
            let vy = pt[1] - eye[1];
            let vz = pt[2] - eye[2];
            let dist = det::sqrt(vx * vx + vy * vy + vz * vz);
            if dist <= 1.0e-9 {
                detected = true;
                break;
            }
            let udir = [vx / dist, vy / dist, vz / dist];
            let blocked = fixtures
                .iter()
                .any(|fix| segment_hits_aabb(eye, udir, dist, fix.min_m, fix.max_m));
            if !blocked {
                detected = true;
                break;
            }
        }
        if detected {
            visible_agent_detections += 1;
        }
    }

    Ok(FrustumVisibilitySummary {
        zone_reports,
        min_zone_visibility: min_vis,
        visible_agent_detections,
        total_agent_snapshots: agents.len(),
    })
}

/// Deterministic 90th-percentile helper over non-empty finite non-negative errors.
#[must_use]
fn percentile_p90(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx =
        (((0.90 * (sorted.len() as f64)).ceil() as usize).saturating_sub(1)).min(sorted.len() - 1);
    sorted[idx]
}

/// Exact average-tie rank vector for deterministic Spearman rank correlation `rho`.
#[must_use]
fn average_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]).then_with(|| a.cmp(&b)));
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (values[order[j]] - values[order[i]]).abs() <= 1.0e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}

/// Deterministic Spearman rank correlation `rho in [-1, 1]`.
#[must_use]
pub fn spearman_rank_correlation(xs: &[f64], ys: &[f64]) -> f64 {
    if xs.len() != ys.len() || xs.len() < 2 {
        return 0.0;
    }
    let rx = average_ranks(xs);
    let ry = average_ranks(ys);
    let n = xs.len() as f64;
    let mx = rx.iter().sum::<f64>() / n;
    let my = ry.iter().sum::<f64>() / n;
    let mut cov = 0.0_f64;
    let mut vx = 0.0_f64;
    let mut vy = 0.0_f64;
    for i in 0..xs.len() {
        let dx = rx[i] - mx;
        let dy = ry[i] - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = det::sqrt(vx * vy);
    if denom <= 1.0e-15 { 0.0 } else { cov / denom }
}

/// Pure safe Rust FIPS 180-4 SHA-256 hex digest (zero external crates).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0_u32; 64];
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            let b = &chunk[4 * i..4 * i + 4];
            w[i] = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        let _ = write!(hex, "{word:08x}");
    }
    hex
}

/// Score one day against all 7 M3/KQ3 limits, `fs-render::camera` frustum occlusion,
/// and the `fs-eproc::PairwiseRace` against `fldt-stub-v0`.
///
/// # Errors
/// Refuses the partition `blind-holdout` (`BlindHoldoutRefused`), `< 70%` camera
/// coverage (`CameraOccludedBelow70Pct`), rows at or before the calibration cutoff
/// (`CalibrationOverlapDetected`), Pass-P9 markup/bytes violations, and malformed inputs.
#[allow(clippy::too_many_lines)]
pub fn score_kitchen_parity(
    day: &ParityDay,
    cameras: &[CameraCalibration3d],
    fixtures: &[FixtureBox3d],
    zones: &[MonitoredZone2d],
    agents: &[AgentCapsuleSnapshot],
    intervals: &[HeldOutIntervalRecord],
    alpha: f64,
) -> Result<Kq3ParityGradeReport, FrustumParityError> {
    if day.partition == ParityPartition::BlindHoldout {
        return Err(FrustumParityError::BlindHoldoutRefused {
            site_id: day.site_id.clone(),
        });
    }
    assert_oem_clean("site_id", &day.site_id)?;
    assert_oem_clean("day_label", &day.day_label)?;
    if intervals.is_empty() {
        return Err(FrustumParityError::InvalidGradeInput(
            "at least one interval is required".to_string(),
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 0.5 {
        return Err(FrustumParityError::InvalidGradeInput(
            "alpha must lie strictly in (0, 0.5)".to_string(),
        ));
    }

    // 1. Every scored row must lie after the calibration cutoff.
    for row in intervals {
        assert_oem_clean("interval_id", &row.interval_id)?;
        if row.timestamp_epoch_s <= day.calibration_end_epoch_s {
            return Err(FrustumParityError::CalibrationOverlapDetected {
                interval_id: row.interval_id.clone(),
                timestamp_epoch_s: row.timestamp_epoch_s,
                calibration_end_epoch_s: day.calibration_end_epoch_s,
            });
        }
    }

    // 2. Enforce >= 70% geometric 4K virtual-frustum visibility across all monitored zones.
    let visibility = evaluate_camera_visibility(cameras, fixtures, zones, agents, 8)?;

    // 3. Compute all 7 KQ3 / M3 parity metrics deterministically.
    let n = intervals.len() as f64;
    let mut occ_ae_sum = 0.0_f64;
    let mut flux_ape_sum = 0.0_f64;
    let mut util_ape_sum = 0.0_f64;
    let mut m1_yield_sum = 0.0_f64;
    let mut twin_yield_sum = 0.0_f64;
    let mut milestone_aes = Vec::with_capacity(intervals.len());
    let mut thermal_aes = Vec::with_capacity(intervals.len());
    let mut obs_occ_series = Vec::with_capacity(intervals.len());
    let mut twin_occ_series = Vec::with_capacity(intervals.len());

    let mut max_block = 0_usize;
    for row in intervals {
        if row.cycle_block > max_block {
            max_block = row.cycle_block;
        }
        occ_ae_sum += (row.twin_occupancy - row.obs_occupancy).abs();
        let flux_denom = row.obs_corridor_flux.abs().max(1.0);
        flux_ape_sum += 100.0 * (row.twin_corridor_flux - row.obs_corridor_flux).abs() / flux_denom;
        let util_denom = row.obs_utility.abs().max(1.0);
        util_ape_sum += 100.0 * (row.twin_utility - row.obs_utility).abs() / util_denom;
        milestone_aes.push((row.twin_milestone_min - row.obs_milestone_min).abs());
        thermal_aes.push((row.twin_thermal_f - row.obs_thermal_f).abs());
        m1_yield_sum += row.m1_yield_cogs_error.abs();
        twin_yield_sum += row.twin_yield_cogs_error.abs();
        obs_occ_series.push(row.obs_occupancy);
        twin_occ_series.push(row.twin_occupancy);
    }

    let occupancy_mae = occ_ae_sum / n;
    let corridor_flux_mape_pct = flux_ape_sum / n;
    let milestone_p90_mae_min = percentile_p90(&milestone_aes);
    let spearman_rho = spearman_rank_correlation(&obs_occ_series, &twin_occ_series);
    let thermal_p90_mae_f = percentile_p90(&thermal_aes);
    let utility_mape_pct = util_ape_sum / n;
    let yield_improvement_vs_m1_pct = if m1_yield_sum > 1.0e-12 {
        100.0 * (1.0 - twin_yield_sum / m1_yield_sum)
    } else {
        0.0
    };

    // 4. Anytime-valid sequential PairwiseRace per cycle block + combine_average vs fldt-stub-v0.
    // Pre-registered bounded composite loss in [0, 1] -> LossSpan::ONE!
    let mut blocks: Vec<Vec<&HeldOutIntervalRecord>> = vec![Vec::new(); max_block + 1];
    for row in intervals {
        blocks[row.cycle_block].push(row);
    }

    let mut block_log_e_values = Vec::new();
    let mut twin_loss_sum = 0.0_f64;
    let mut stub_loss_sum = 0.0_f64;

    let composite_loss = |occ_e: f64, flux_p: f64, mile_e: f64, therm_e: f64, util_p: f64| -> f64 {
        let l1 = (occ_e / 3.0).clamp(0.0, 1.0);
        let l2 = (flux_p / 60.0).clamp(0.0, 1.0);
        let l3 = (mile_e / 24.0).clamp(0.0, 1.0);
        let l4 = (therm_e / 10.0).clamp(0.0, 1.0);
        let l5 = (util_p / 40.0).clamp(0.0, 1.0);
        0.25 * l1 + 0.20 * l2 + 0.20 * l3 + 0.20 * l4 + 0.15 * l5
    };

    for block in &blocks {
        if block.is_empty() {
            continue;
        }
        let mut race = PairwiseRace::new(LossSpan::ONE);
        for row in block {
            let flux_d = row.obs_corridor_flux.abs().max(1.0);
            let util_d = row.obs_utility.abs().max(1.0);
            let twin_l = composite_loss(
                (row.twin_occupancy - row.obs_occupancy).abs(),
                100.0 * (row.twin_corridor_flux - row.obs_corridor_flux).abs() / flux_d,
                (row.twin_milestone_min - row.obs_milestone_min).abs(),
                (row.twin_thermal_f - row.obs_thermal_f).abs(),
                100.0 * (row.twin_utility - row.obs_utility).abs() / util_d,
            );
            let stub_l = composite_loss(
                (row.stub_occupancy - row.obs_occupancy).abs(),
                100.0 * (row.stub_corridor_flux - row.obs_corridor_flux).abs() / flux_d,
                (row.stub_milestone_min - row.obs_milestone_min).abs(),
                (row.stub_thermal_f - row.obs_thermal_f).abs(),
                100.0 * (row.stub_utility - row.obs_utility).abs() / util_d,
            );
            twin_loss_sum += twin_l;
            stub_loss_sum += stub_l;
            race.observe(twin_l, stub_l)
                .map_err(|e| FrustumParityError::InvalidGradeInput(e.to_string()))?;
        }
        block_log_e_values.push(race.log_e_value());
    }

    let pairwise_race_log_e = combine_average(&block_log_e_values);
    let pairwise_race_threshold = -det::ln(alpha);
    let race_exceeds_threshold = pairwise_race_log_e >= pairwise_race_threshold;

    let metrics = Kq3ParityMetrics {
        occupancy_mae,
        corridor_flux_mape_pct,
        milestone_p90_mae_min,
        spearman_rho,
        thermal_p90_mae_f,
        yield_improvement_vs_m1_pct,
        utility_mape_pct,
        twin_mean_composite_loss: twin_loss_sum / n,
        stub_mean_composite_loss: stub_loss_sum / n,
        pairwise_race_log_e,
        pairwise_race_threshold,
        race_exceeds_threshold,
    };

    // 5. Compare with all 7 limits and the race threshold; a day outside them is recorded too.
    let mut exceeded_limits = Vec::new();
    if metrics.occupancy_mae > MAX_OCCUPANCY_MAE {
        exceeded_limits.push("occupancy_mae".to_string());
    }
    if metrics.corridor_flux_mape_pct > MAX_CORRIDOR_FLUX_MAPE_PCT {
        exceeded_limits.push("corridor_flux_mape_pct".to_string());
    }
    if metrics.milestone_p90_mae_min > MAX_MILESTONE_P90_MAE_MIN {
        exceeded_limits.push("milestone_p90_mae_min".to_string());
    }
    if metrics.spearman_rho < MIN_SPEARMAN_RHO {
        exceeded_limits.push("spearman_rho".to_string());
    }
    if metrics.thermal_p90_mae_f > MAX_THERMAL_P90_MAE_F {
        exceeded_limits.push("thermal_p90_mae_f".to_string());
    }
    if metrics.yield_improvement_vs_m1_pct < MIN_YIELD_IMPROVEMENT_VS_M1_PCT {
        exceeded_limits.push("yield_improvement_vs_m1_pct".to_string());
    }
    if metrics.utility_mape_pct > MAX_UTILITY_MAPE_PCT {
        exceeded_limits.push("utility_mape_pct".to_string());
    }
    if !metrics.race_exceeds_threshold {
        exceeded_limits.push("pairwise_race_threshold".to_string());
    }
    let within_limits = exceeded_limits.is_empty();

    // 6. Build Pass-P9 structured numeric thermal/congestion contour grid (zero SVG/HTML/bytes).
    let contours = build_numeric_contour_grid(zones, agents, metrics.thermal_p90_mae_f);
    let replay_json =
        render_byte_free_replay_json(day, &visibility, &metrics, &contours, within_limits);
    assert_pass_p9_clean(&replay_json)?;
    assert_oem_clean("replay_json", &replay_json)?;
    let replay_sha256 = sha256_hex(replay_json.as_bytes());
    let replay_blake3 = hash_bytes(replay_json.as_bytes()).to_hex();

    let (receipt_jsonl, receipt_sha256) = render_self_test_receipt_jsonl(
        day,
        &visibility,
        &metrics,
        &exceeded_limits,
        within_limits,
        &replay_sha256,
    );
    assert_pass_p9_clean(&receipt_jsonl)?;
    assert_oem_clean("receipt_jsonl", &receipt_jsonl)?;

    let decisions_json =
        render_decisions_json(day, within_limits, &exceeded_limits, &receipt_sha256);
    assert_pass_p9_clean(&decisions_json)?;
    assert_oem_clean("decisions_json", &decisions_json)?;

    let color = Color::Estimated {
        estimator: format!("frankensim-kq3-frustum-parity:v1:{replay_blake3}"),
        dispersion: metrics.twin_mean_composite_loss,
    };

    Ok(Kq3ParityGradeReport {
        day: day.clone(),
        visibility,
        metrics,
        block_log_e_values,
        exceeded_limits,
        within_limits,
        color,
        contours,
        replay_json,
        replay_sha256,
        replay_blake3,
        receipt_jsonl,
        receipt_sha256,
        decisions_json,
    })
}

fn build_numeric_contour_grid(
    zones: &[MonitoredZone2d],
    agents: &[AgentCapsuleSnapshot],
    thermal_mae_f: f64,
) -> StructuredContourGrid {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for z in zones {
        x_min = x_min.min(z.min_xy_m[0]);
        x_max = x_max.max(z.max_xy_m[0]);
        y_min = y_min.min(z.min_xy_m[1]);
        y_max = y_max.max(z.max_xy_m[1]);
    }
    if !x_min.is_finite() || x_max <= x_min {
        x_min = 0.0;
        x_max = 8.0;
    }
    if !y_min.is_finite() || y_max <= y_min {
        y_min = 0.0;
        y_max = 6.0;
    }
    let nx = 6_usize;
    let ny = 4_usize;
    let dx = (x_max - x_min) / (nx as f64);
    let dy = (y_max - y_min) / (ny as f64);
    let x_centers_m: Vec<f64> = (0..nx).map(|i| x_min + ((i as f64) + 0.5) * dx).collect();
    let y_centers_m: Vec<f64> = (0..ny).map(|j| y_min + ((j as f64) + 0.5) * dy).collect();
    let cell_area = (dx * dy).max(0.25);

    let mut thermal_deg_f = Vec::with_capacity(nx * ny);
    let mut congestion_agent_s_m2 = Vec::with_capacity(nx * ny);
    for &yc in &y_centers_m {
        for &xc in &x_centers_m {
            let mut local_cong = 0.0_f64;
            for ag in agents {
                let d2 = (ag.pos_xy_m[0] - xc) * (ag.pos_xy_m[0] - xc)
                    + (ag.pos_xy_m[1] - yc) * (ag.pos_xy_m[1] - yc);
                if d2 < 2.25 {
                    local_cong += 5.0 / (cell_area * (1.0 + d2));
                }
            }
            // Hotter along cookline (+y) and cooler near walk-in/prep (-y).
            let cookline_frac = ((yc - y_min) / (y_max - y_min).max(1.0)).clamp(0.0, 1.0);
            let temp_f = 72.0 + 18.0 * cookline_frac + 0.5 * thermal_mae_f;
            thermal_deg_f.push(temp_f);
            congestion_agent_s_m2.push(local_cong);
        }
    }

    StructuredContourGrid {
        nx,
        ny,
        x_centers_m,
        y_centers_m,
        thermal_deg_f,
        congestion_agent_s_m2,
        thermal_isolevels_f: vec![75.0, 80.0, 85.0, 90.0],
        congestion_isolevels: vec![2.0, 5.0, 10.0, 20.0],
    }
}

fn render_byte_free_replay_json(
    day: &ParityDay,
    visibility: &FrustumVisibilitySummary,
    metrics: &Kq3ParityMetrics,
    contours: &StructuredContourGrid,
    within_limits: bool,
) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str("{\"schema\":");
    push_json_string(&mut out, SIM_REPLAY_SCHEMA_ID);
    out.push_str(",\"contour_schema\":");
    push_json_string(&mut out, CONTOUR_GRID_SCHEMA_ID);
    out.push_str(",\"authority\":");
    push_json_string(&mut out, FRUSTUM_AUTHORITY_TAG);
    out.push_str(",\"color\":\"Estimated\",\"no_video_bytes\":true,\"site_id\":");
    push_json_string(&mut out, &day.site_id);
    out.push_str(",\"day\":");
    push_json_string(&mut out, &day.day_label);
    out.push_str(",\"partition\":");
    push_json_string(&mut out, day.partition.as_str());
    let _ = write!(
        out,
        ",\"meal_count\":{},\"within_limits\":{},\"min_zone_visibility\":{:.4},\"visible_agent_detections\":{},\"total_agent_snapshots\":{},\"pairwise_race_log_e\":{:.4},\"race_exceeds_threshold\":{},\"contours\":{{\"nx\":{},\"ny\":{},\"thermal_deg_f\":[",
        day.meal_count,
        within_limits,
        visibility.min_zone_visibility,
        visibility.visible_agent_detections,
        visibility.total_agent_snapshots,
        metrics.pairwise_race_log_e,
        metrics.race_exceeds_threshold,
        contours.nx,
        contours.ny
    );
    for (i, &t) in contours.thermal_deg_f.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{t:.2}");
    }
    out.push_str("],\"congestion_agent_s_m2\":[");
    for (i, &c) in contours.congestion_agent_s_m2.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{c:.3}");
    }
    out.push_str("],\"thermal_isolevels_f\":[75.0,80.0,85.0,90.0],\"congestion_isolevels\":[2.0,5.0,10.0,20.0]}}");
    out
}

#[allow(clippy::too_many_lines)]
fn render_self_test_receipt_jsonl(
    day: &ParityDay,
    visibility: &FrustumVisibilitySummary,
    metrics: &Kq3ParityMetrics,
    exceeded_limits: &[String],
    within_limits: bool,
    replay_sha256: &str,
) -> (String, String) {
    let result = if within_limits {
        "self-test-within-limits"
    } else {
        "self-test-outside-limits"
    };
    let mut body = String::with_capacity(1536);
    body.push_str("{\"schema\":");
    push_json_string(&mut body, SELF_TEST_RECEIPT_SCHEMA_ID);
    body.push_str(",\"family\":\"kitchen-parity-synthetic-self-test\",\"scenario_id\":");
    push_json_string(&mut body, &day.day_label);
    body.push_str(",\"partition\":");
    push_json_string(&mut body, day.partition.as_str());
    body.push_str(",\"observation_source\":");
    push_json_string(&mut body, SYNTHETIC_OBSERVATION_SOURCE);
    body.push_str(",\"site_id\":");
    push_json_string(&mut body, &day.site_id);
    let _ = write!(body, ",\"meal_count\":{}", day.meal_count);
    body.push_str(",\"r2_replay_sha256\":");
    push_json_string(&mut body, replay_sha256);
    body.push_str(",\"color\":\"Estimated\",\"authority\":");
    push_json_string(&mut body, FRUSTUM_AUTHORITY_TAG);
    body.push_str(",\"no_video_bytes\":true,\"result\":");
    push_json_string(&mut body, result);
    body.push_str(",\"exceeded_limits\":[");
    for (i, g) in exceeded_limits.iter().enumerate() {
        if i > 0 {
            body.push(',');
        }
        push_json_string(&mut body, g);
    }
    let _ = write!(
        body,
        "],\"min_unoccluded_camera_coverage\":{:.4},\"metrics\":[{{\"name\":\"occupancy_mae\",\"unit\":\"agents\",\"candidate_error\":{:.4},\"strict_ruler\":1.0,\"within_limit\":{}}},{{\"name\":\"corridor_flux_mape_pct\",\"unit\":\"pct\",\"candidate_error\":{:.4},\"strict_ruler\":20.0,\"within_limit\":{}}},{{\"name\":\"milestone_p90_mae_min\",\"unit\":\"min\",\"candidate_error\":{:.4},\"strict_ruler\":8.0,\"within_limit\":{}}},{{\"name\":\"spearman_rho\",\"unit\":\"rank\",\"candidate_value\":{:.4},\"strict_floor\":0.65,\"within_limit\":{}}},{{\"name\":\"thermal_p90_mae_f\",\"unit\":\"degF\",\"candidate_error\":{:.4},\"strict_ruler\":2.5,\"within_limit\":{}}},{{\"name\":\"yield_improvement_vs_m1_pct\",\"unit\":\"pct\",\"candidate_value\":{:.4},\"strict_floor\":25.0,\"within_limit\":{}}},{{\"name\":\"utility_mape_pct\",\"unit\":\"pct\",\"candidate_error\":{:.4},\"strict_ruler\":10.0,\"within_limit\":{}}}],\"synthetic_baseline\":{{\"baseline_composite_error\":{:.4},\"candidate_composite_error\":{:.4},\"pairwise_race_log_e\":{:.4},\"pairwise_race_threshold\":{:.4},\"race_exceeds_threshold\":{}}}",
        visibility.min_zone_visibility,
        metrics.occupancy_mae,
        metrics.occupancy_mae <= MAX_OCCUPANCY_MAE,
        metrics.corridor_flux_mape_pct,
        metrics.corridor_flux_mape_pct <= MAX_CORRIDOR_FLUX_MAPE_PCT,
        metrics.milestone_p90_mae_min,
        metrics.milestone_p90_mae_min <= MAX_MILESTONE_P90_MAE_MIN,
        metrics.spearman_rho,
        metrics.spearman_rho >= MIN_SPEARMAN_RHO,
        metrics.thermal_p90_mae_f,
        metrics.thermal_p90_mae_f <= MAX_THERMAL_P90_MAE_F,
        metrics.yield_improvement_vs_m1_pct,
        metrics.yield_improvement_vs_m1_pct >= MIN_YIELD_IMPROVEMENT_VS_M1_PCT,
        metrics.utility_mape_pct,
        metrics.utility_mape_pct <= MAX_UTILITY_MAPE_PCT,
        metrics.stub_mean_composite_loss,
        metrics.twin_mean_composite_loss,
        metrics.pairwise_race_log_e,
        metrics.pairwise_race_threshold,
        metrics.race_exceeds_threshold
    );
    let receipt_sha256 = sha256_hex(body.as_bytes());
    body.push_str(",\"receipt_sha256\":");
    push_json_string(&mut body, &receipt_sha256);
    body.push('}');
    (body, receipt_sha256)
}

fn render_decisions_json(
    day: &ParityDay,
    within_limits: bool,
    exceeded_limits: &[String],
    receipt_sha256: &str,
) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("{\"schema\":\"frankensim-kitchen-parity-self-test-decisions-v1\",\"color\":\"Estimated\",\"decisions\":[{\"day\":");
    push_json_string(&mut out, &day.day_label);
    out.push_str(",\"partition\":");
    push_json_string(&mut out, day.partition.as_str());
    out.push_str(",\"site_id\":");
    push_json_string(&mut out, &day.site_id);
    let _ = write!(
        out,
        ",\"meal_count\":{},\"within_limits\":{},\"receipt_sha256\":",
        day.meal_count, within_limits
    );
    push_json_string(&mut out, receipt_sha256);
    out.push_str(",\"exceeded_limits\":[");
    for (i, g) in exceeded_limits.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_string(&mut out, g);
    }
    out.push_str("]}]}");
    out
}

/// Construct the synthetic self-test day (`1,071` meals, `96` five-minute intervals in
/// 4 cycle blocks, `t > t_cal_end`, two 4K overhead cameras). Every observation is a
/// formula below, and every prediction is that formula plus a fixed offset.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn synthetic_surge_fixture() -> (
    ParityDay,
    Vec<CameraCalibration3d>,
    Vec<FixtureBox3d>,
    Vec<MonitoredZone2d>,
    Vec<AgentCapsuleSnapshot>,
    Vec<HeldOutIntervalRecord>,
) {
    let cal_end_s: u64 = 1_794_900_000;
    let day = ParityDay {
        site_id: "SYNTHETIC-SITE".to_string(),
        day_label: "synthetic-surge-1071-meals".to_string(),
        partition: ParityPartition::Synthetic,
        meal_count: 1_071,
        calibration_end_epoch_s: cal_end_s,
    };
    let cameras = vec![
        CameraCalibration3d {
            camera_id: "cam-4k-overhead-west".to_string(),
            width_px: 3840,
            height_px: 2160,
            fx_px: 1920.0,
            fy_px: 1920.0,
            cx_px: 1920.0,
            cy_px: 1080.0,
            distortion: LensDistortion {
                k1: -0.02,
                k2: 0.004,
                p1: 0.0,
                p2: 0.0,
            },
            extrinsics: CameraExtrinsics6Dof {
                eye_m: [2.5, 2.5, 3.25],
                target_m: [2.5, 2.5, 0.90],
                up_ref: [0.0, 1.0, 0.0],
            },
        },
        CameraCalibration3d {
            camera_id: "cam-4k-overhead-east".to_string(),
            width_px: 3840,
            height_px: 2160,
            fx_px: 1920.0,
            fy_px: 1920.0,
            cx_px: 1920.0,
            cy_px: 1080.0,
            distortion: LensDistortion {
                k1: -0.02,
                k2: 0.004,
                p1: 0.0,
                p2: 0.0,
            },
            extrinsics: CameraExtrinsics6Dof {
                eye_m: [6.0, 2.5, 3.25],
                target_m: [6.0, 2.5, 0.90],
                up_ref: [0.0, 1.0, 0.0],
            },
        },
    ];
    // Exhaust hood mounted along north wall (y in [4.2, 5.2]) — clears prep & corridor sightlines.
    let fixtures = vec![
        FixtureBox3d {
            fixture_id: "hood-type-i-cookline".to_string(),
            kind: FixtureKind3d::ExhaustHood,
            min_m: [1.0, 4.2, 2.10],
            max_m: [7.5, 5.2, 2.80],
        },
        FixtureBox3d {
            fixture_id: "speed-rack-staging-east".to_string(),
            kind: FixtureKind3d::SpeedRack,
            min_m: [7.6, 0.2, 0.0],
            max_m: [8.2, 0.9, 1.80],
        },
    ];
    let zones = vec![
        MonitoredZone2d {
            zone_id: "zone-prep-pass-west".to_string(),
            min_xy_m: [1.2, 1.2],
            max_xy_m: [3.8, 3.6],
            eval_z_m: 0.90,
        },
        MonitoredZone2d {
            zone_id: "zone-corridor-east".to_string(),
            min_xy_m: [4.5, 1.2],
            max_xy_m: [7.2, 3.6],
            eval_z_m: 0.90,
        },
    ];
    let agents = vec![
        AgentCapsuleSnapshot {
            agent_id: "cook-saute-1".to_string(),
            timestamp_epoch_s: cal_end_s + 3_600,
            pos_xy_m: [2.4, 2.6],
            vel_xy_m_s: [0.3, 0.0],
            height_m: 1.72,
        },
        AgentCapsuleSnapshot {
            agent_id: "prep-pass-2".to_string(),
            timestamp_epoch_s: cal_end_s + 3_600,
            pos_xy_m: [5.8, 2.2],
            vel_xy_m_s: [-0.2, 0.1],
            height_m: 1.68,
        },
    ];

    // 4 cycle blocks x 24 five-minute intervals = 96 intervals over an invented 8-hour surge.
    let mut intervals = Vec::with_capacity(96);
    for idx in 0..96_usize {
        let block = idx / 24;
        let phase = (idx % 24) as f64;
        let surge_wave = 1.0 + 0.55 * det::sin(core::f64::consts::PI * (idx as f64) / 95.0);
        let obs_occ = 2.0 + 3.2 * surge_wave + 0.25 * ((idx % 5) as f64);
        let obs_flux = 10.0 + 14.0 * surge_wave + (idx % 3) as f64;
        let obs_mile = 15.0 + 4.5 * phase + 1.2 * (block as f64);
        let obs_therm = 36.4 + 2.8 * surge_wave;
        let obs_util = 42.0 + 28.0 * surge_wave;

        let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
        intervals.push(HeldOutIntervalRecord {
            interval_id: format!("tue-surge-b{block}-i{idx:02}"),
            cycle_block: block,
            timestamp_epoch_s: cal_end_s + ((idx as u64) + 1) * 300,
            obs_occupancy: obs_occ,
            twin_occupancy: obs_occ + 0.38 * sign,
            stub_occupancy: obs_occ + 1.85 * sign,
            obs_corridor_flux: obs_flux,
            twin_corridor_flux: obs_flux * (1.0 + 0.075 * sign),
            stub_corridor_flux: obs_flux * (1.0 + 0.34 * sign),
            obs_milestone_min: obs_mile,
            twin_milestone_min: obs_mile + 3.2 * sign,
            stub_milestone_min: obs_mile + 13.5 * sign,
            obs_thermal_f: obs_therm,
            twin_thermal_f: obs_therm + 1.15 * sign,
            stub_thermal_f: obs_therm + 5.8 * sign,
            obs_utility: obs_util,
            twin_utility: obs_util * (1.0 + 0.045 * sign),
            stub_utility: obs_util * (1.0 + 0.24 * sign),
            m1_yield_cogs_error: 18.0 + 0.5 * ((idx % 4) as f64),
            twin_yield_cogs_error: 9.5 + 0.3 * ((idx % 4) as f64),
        });
    }

    (day, cameras, fixtures, zones, agents, intervals)
}

/// Dispatch `frankensim [--json] frustum-parity ...` subcommands.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    let utf8_args: Result<Vec<String>, _> =
        args.iter().map(|arg| arg.clone().into_string()).collect();
    let Ok(argv) = utf8_args else {
        let diag = Diagnostic::new(
            "frustum-parity",
            "cli-argument-encoding",
            "frustum-parity arguments must be valid UTF-8",
            FRUSTUM_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };

    if argv.is_empty()
        || argv
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        let help_text = format!(
            "Usage:\n  {FRUSTUM_USAGE}\n\nsynthetic-self-test checks camera coverage (fs-render::camera) and the scoring arithmetic\n(fs-eproc::PairwiseRace) on numbers made by formulas in this program. No kitchen was measured,\nand the result says nothing about one.\n\ngrade refuses every request: it cannot read a site's own observations yet.\n"
        );
        return CommandOutput {
            exit_code: if argv.is_empty() {
                exit::USAGE
            } else {
                exit::SUCCESS
            },
            stdout: help_text,
            stderr: String::new(),
        };
    }

    match argv.as_slice() {
        [sub, out_dir] if sub == "synthetic-self-test" => {
            run_synthetic_self_test_cli(Path::new(out_dir), mode)
        }
        [sub, _] if sub == "tuesday-surge-benchmark" => {
            let diag = Diagnostic::new(
                "frustum-parity",
                "cli-frustum-benchmark-withdrawn",
                "`tuesday-surge-benchmark` is withdrawn: its site, day and observations were formulas, not a kitchen",
                "run `frankensim frustum-parity synthetic-self-test <out_dir>` to exercise the same arithmetic",
            );
            refusal(mode, exit::REFUSED, &diag, None)
        }
        [sub, req_path, _out_dir] if sub == "grade" => {
            refuse_grade_request_cli(Path::new(req_path), mode)
        }
        _ => {
            let diag = Diagnostic::new(
                "frustum-parity",
                "cli-frustum-parity-usage",
                "arguments do not match `frustum-parity <synthetic-self-test <out_dir> | grade <request.json> <out_dir>>`",
                FRUSTUM_USAGE,
            );
            refusal(mode, exit::USAGE, &diag, None)
        }
    }
}

fn read_bounded_utf8(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("cannot open `{}`: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_PROJECT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_PROJECT_BYTES {
        return Err(format!(
            "`{}` exceeds the {MAX_PROJECT_BYTES}-byte CLI input cap",
            path.display()
        ));
    }
    String::from_utf8(bytes).map_err(|e| format!("`{}` is not valid UTF-8: {e}", path.display()))
}

/// Refuse a grading request. A request can name a site and a day, but nothing here can read
/// what was observed there, so any score would rest on the built-in formulas.
fn refuse_grade_request_cli(req_path: &Path, mode: OutputMode) -> CommandOutput {
    let req_label = req_path.to_string_lossy().into_owned();
    let text = match read_bounded_utf8(req_path) {
        Ok(t) => t,
        Err(e) => {
            let diag = Diagnostic::new("frustum-parity", "cli-input-read", e, FRUSTUM_USAGE)
                .with_subject(&req_label);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let root = match JsonValue::parse(&text) {
        Ok(v) => v,
        Err(e) => {
            let diag = Diagnostic::new(
                "frustum-parity",
                "cli-frustum-request-json",
                format!("invalid frustum-parity JSON: {e}"),
                FRUSTUM_USAGE,
            )
            .with_subject(&req_label);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let site = root
        .get("site_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("(unnamed)");
    let (code, message) = if root.get("partition").and_then(JsonValue::as_str)
        == Some(ParityPartition::BlindHoldout.as_str())
    {
        let err = FrustumParityError::BlindHoldoutRefused {
            site_id: site.to_string(),
        };
        ("cli-frustum-blind-holdout-refused", err.to_string())
    } else {
        (
            "cli-frustum-no-observations",
            format!(
                "site `{site}` is not graded: this command cannot read a site's own observations, and scoring the built-in formulas under its name would say nothing about it"
            ),
        )
    };
    let diag = Diagnostic::new(
        "frustum-parity",
        code,
        message,
        "`frankensim frustum-parity synthetic-self-test <out_dir>` exercises the scoring on made-up numbers and says so",
    )
    .with_subject(&req_label);
    refusal(mode, exit::REFUSED, &diag, None)
}

fn run_synthetic_self_test_cli(out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let (day, cameras, fixtures, zones, agents, intervals) = synthetic_surge_fixture();
    emit_self_test_output(
        &day, &cameras, &fixtures, &zones, &agents, &intervals, 0.01, out_dir, mode,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn emit_self_test_output(
    day: &ParityDay,
    cameras: &[CameraCalibration3d],
    fixtures: &[FixtureBox3d],
    zones: &[MonitoredZone2d],
    agents: &[AgentCapsuleSnapshot],
    intervals: &[HeldOutIntervalRecord],
    alpha: f64,
    out_dir: &Path,
    mode: OutputMode,
) -> CommandOutput {
    let report = match score_kitchen_parity(day, cameras, fixtures, zones, agents, intervals, alpha)
    {
        Ok(r) => r,
        Err(err) => {
            let code = match &err {
                FrustumParityError::CameraOccludedBelow70Pct { .. } => "CameraOccludedBelow70Pct",
                FrustumParityError::CalibrationOverlapDetected { .. } => {
                    "CalibrationOverlapDetected"
                }
                FrustumParityError::OemBrandTokenDetected { .. } => {
                    "cli-frustum-law-v-l16-oem-leak"
                }
                FrustumParityError::PassP9WireViolation(_) => "cli-frustum-pass-p9-violation",
                _ => "cli-frustum-parity-refused",
            };
            let diag = Diagnostic::new("frustum-parity", code, err.to_string(), FRUSTUM_USAGE);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    if let Err(e) = fs::create_dir_all(out_dir) {
        let diag = Diagnostic::new(
            "frustum-parity",
            "cli-frustum-io",
            format!(
                "cannot create output directory `{}`: {e}",
                out_dir.display()
            ),
            "provide a writable output directory",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }

    let receipt_path = out_dir.join("synthetic_self_test_receipt.jsonl");
    let replay_path = out_dir.join("synthetic_sim_replay.v1.json");
    let decisions_path = out_dir.join("decisions.json");
    let receipt_line = format!("{}\n", report.receipt_jsonl);

    for (path, bytes) in [
        (&receipt_path, receipt_line.as_bytes()),
        (&replay_path, report.replay_json.as_bytes()),
        (&decisions_path, report.decisions_json.as_bytes()),
    ] {
        if let Err(e) = fs::write(path, bytes) {
            let diag = Diagnostic::new(
                "frustum-parity",
                "cli-frustum-io",
                format!("cannot write `{}`: {e}", path.display()),
                "check filesystem permissions",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    }

    let stdout = match mode {
        OutputMode::Json => {
            let mut out = String::with_capacity(1024);
            out.push_str("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"frustum-parity\",\"subcommand\":\"synthetic-self-test\",\"status\":\"ok\",\"outcome\":\"not-assessed\",\"partition\":");
            push_json_string(&mut out, report.day.partition.as_str());
            out.push_str(",\"observation_source\":");
            push_json_string(&mut out, SYNTHETIC_OBSERVATION_SOURCE);
            out.push_str(",\"authority\":");
            push_json_string(&mut out, FRUSTUM_AUTHORITY_TAG);
            out.push_str(",\"no_claim\":");
            push_json_string(&mut out, FRUSTUM_NO_CLAIM);
            out.push_str(",\"color\":\"Estimated\",\"no_video_bytes\":true,\"within_limits\":");
            let _ = write!(
                out,
                "{},\"min_zone_visibility\":{:.4},\"pairwise_race_log_e\":{:.4},\"race_exceeds_threshold\":{},\"replay_sha256\":",
                report.within_limits,
                report.visibility.min_zone_visibility,
                report.metrics.pairwise_race_log_e,
                report.metrics.race_exceeds_threshold
            );
            push_json_string(&mut out, &report.replay_sha256);
            out.push_str(",\"receipt_sha256\":");
            push_json_string(&mut out, &report.receipt_sha256);
            out.push_str(",\"receipt_path\":");
            push_json_string(&mut out, &receipt_path.to_string_lossy());
            out.push_str(",\"replay_path\":");
            push_json_string(&mut out, &replay_path.to_string_lossy());
            out.push_str(",\"decisions_path\":");
            push_json_string(&mut out, &decisions_path.to_string_lossy());
            out.push_str("}\n");
            out
        }
        OutputMode::Text => format!(
            "status=ok\ncommand=frustum-parity synthetic-self-test\noutcome=not-assessed\npartition={}\nobservation_source={SYNTHETIC_OBSERVATION_SOURCE}\nauthority={FRUSTUM_AUTHORITY_TAG}\ncolor=Estimated\nno_video_bytes=true\nwithin_limits={}\nmin_zone_visibility={:.4}\npairwise_race_log_e={:.4}\nrace_exceeds_threshold={}\nreplay_sha256={}\nreceipt_sha256={}\nreceipt_path={}\n",
            report.day.partition.as_str(),
            report.within_limits,
            report.visibility.min_zone_visibility,
            report.metrics.pairwise_race_log_e,
            report.metrics.race_exceeds_threshold,
            report.replay_sha256,
            report.receipt_sha256,
            escape_text(&receipt_path.to_string_lossy()),
        ),
    };

    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
