//! Material-point enthalpy and reversible shear transport across dynamic,
//! splitting, merging, and returning contact footprints.
//!
//! # Physics & Composition
//!
//! Rather than attaching friction state to an ephemeral contact slot that resets
//! when a contact translates, splits, lifts off, or returns over a previously
//! swept surface, this module binds BOTH:
//! - conserved thermal enthalpy (via [`fs_thermal::enthalpy::DepositionSimulation`]
//!   and [`fs_thermal::enthalpy::ContactPatchUpdate`]), and
//! - two-region reversible tangential shear strain (via
//!   [`fs_tribo::partial_slip::PartialSlipLaw`])
//!
//! directly to material cells on **both** moving solids (`SolidSide::A` and
//! `SolidSide::B`).
//!
//! At every step:
//! 1. Each solid's [`MaterialVelocityStationMap`] maps its material cells (open
//!    strip or periodic returning belt/rotor loop) into world coordinates and
//!    local tangent velocities.
//! 2. Exact interval intersection across the caller-supplied disjoint active
//!    [`ContactFootprintSegment`]s produces canonical overlap sub-patches
//!    `(segment_id, cell_a, cell_b)` covering birth, translation, splitting,
//!    merging, periodic wrap-around, and lift-off without double-counting area.
//! 3. Dynamic cross-body thermal links (`ContactPatch`) are updated atomically
//!    on the `fs-thermal` timeline via `replace_contact_patches`, preserving
//!    exact exposed-area accounting and internal longitudinal conduction.
//! 4. On each overlap sub-patch, the interface temperature is evaluated from
//!    the two active `fs-thermal` cells, the caller's [`FrictionTemperatureLaw`]
//!    sets the step's Coulomb capacities, and `fs-tribo::partial_slip` advances
//!    the combined series-spring elastic shear `u_if = u_A + u_B`.
//! 5. Exact algebraic series-spring decomposition and Jensen convex projection
//!    ensure every joule of pre-contact shear mismatch (`Q_mismatch >= 0`),
//!    sub-cell merge variance (`Q_remap >= 0`), optional free-surface relaxation
//!    (`Q_free_relax >= 0`), and microslip friction dissipation (`Q_friction >= 0`)
//!    is deposited into the owning material cells via `DepositionObserver`, while
//!    backward-Euler numerical dissipation from `fs-tribo` is tracked separately
//!    and never masqueraded as physical heat.
//!
//! # Explicit Scope & No-Claim Boundaries
//!
//! - One-dimensional along-track material coordinates (`s`) with uniform contact
//!   width `w` and declared thermal layer thickness `d` per solid (lumped across
//!   depth `d`, conductive along `s` and across active overlaps).
//! - First-order operator split within each step (temperatures held at step start
//!   for friction evaluation, exact CFL sub-stepping inside `fs-thermal`);
//!   temporal and spatial convergence require independent `(dt, N)` refinement.
//! - Caller supplies caloric laws (`ThermalLaw`), conductances, compliance split,
//!   heat partition, and friction-temperature card; no hidden material fitting,
//!   audio targets, or waveform calibration exist here.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;

use fs_math::dd::Dd;
use fs_math::det;
use fs_thermal::enthalpy::{
    Boundary, CellGeometry, CellId, ContactPatch, ContactPatchUpdate, DepositionBudget,
    DepositionError, DepositionObserver, DepositionSimulation, DepositedCell, EnergyAudit, Event,
    MaterialId, StepConfig, ThermalLaw, ThermalLink, TimedEvent, series_conductance_w_k,
    series_contact_conductance_w_k,
};
use fs_tribo::partial_slip::{
    GeneralizedWorkOwnership, NormalPatchAuthority, NormalPatchView, PartialSlipError,
    PartialSlipInterface, PartialSlipKinematics, PartialSlipLaw, PartialSlipParameters,
    PartialSlipState, PartialSlipStateKind, TangentFrame,
};

/// Minimum geometric overlap length [m] admitted as an active sub-patch.
const MIN_OVERLAP_LENGTH_M: f64 = 1.0e-12;

/// Minimum link/cell ID base offset for dynamic cross-body overlap patches
/// (kept disjoint from internal longitudinal conduction link IDs).
const OVERLAP_LINK_ID_BASE: u64 = 1_000_000_000;

/// Identifies which of the two contacting solids owns a track or material cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SolidSide {
    /// First moving solid (e.g., sliding belt, brake pad, tool, or runner).
    A,
    /// Second solid (e.g., track, disc rotor, rail, or workpiece).
    B,
}

/// Along-track topology of a material solid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackTopology {
    /// Finite open strip `s in [0, length_m]` with insulated ends.
    Open,
    /// Closed returning loop `s in [0, length_m) (mod length_m)` (e.g. belt or rotor).
    PeriodicLoop,
}

/// Policy governing reversible shear strain stored on material area that is
/// currently outside every active contact footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreeSurfaceShearPolicy {
    /// Retain stored surface shear strain on free material until it re-enters contact.
    Retain,
    /// Relax free-surface shear to zero immediately upon leaving contact,
    /// depositing its exact released elastic energy into that material cell's enthalpy.
    RelaxToEnthalpy,
}

/// Explicit caller-declared material-velocity station map along a solid's track.
///
/// Maps material coordinate `s in [0, length_m]` to world coordinate `x(s)` and
/// local along-track material velocity `v(s)` `[m/s]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaterialVelocityStationMap {
    /// Rigid translation: `x(s) = origin_x_m + s`, `v(s) = velocity_mps`.
    RigidTranslation {
        /// World coordinate of material origin `s = 0` `[m]`.
        origin_x_m: f64,
        /// Uniform material translation velocity `[m/s]`.
        velocity_mps: f64,
    },
    /// Monotone affine stretch/velocity field along the track:
    /// `x(s) = origin_x_m + stretch * s`, `v(s) = base_velocity_mps + velocity_gradient_per_s * s`.
    /// Requires `stretch > 0`.
    AffineStationVelocity {
        /// World coordinate of `s = 0` `[m]`.
        origin_x_m: f64,
        /// Positive axial stretch factor `dx/ds` (dimensionless).
        stretch: f64,
        /// Material velocity at `s = 0` `[m/s]`.
        base_velocity_mps: f64,
        /// Spatial velocity gradient `dv/ds` `[1/s]`.
        velocity_gradient_per_s: f64,
    },
}

impl MaterialVelocityStationMap {
    /// Validate finiteness and positive stretch.
    pub fn validate(&self) -> Result<(), FootprintTransportError> {
        match *self {
            Self::RigidTranslation {
                origin_x_m,
                velocity_mps,
            } => {
                check_finite("station_map.origin_x_m", origin_x_m)?;
                check_finite("station_map.velocity_mps", velocity_mps)?;
                Ok(())
            }
            Self::AffineStationVelocity {
                origin_x_m,
                stretch,
                base_velocity_mps,
                velocity_gradient_per_s,
            } => {
                check_finite("station_map.origin_x_m", origin_x_m)?;
                check_positive("station_map.stretch", stretch)?;
                check_finite("station_map.base_velocity_mps", base_velocity_mps)?;
                check_finite(
                    "station_map.velocity_gradient_per_s",
                    velocity_gradient_per_s,
                )?;
                Ok(())
            }
        }
    }

    /// World coordinate `x(s)` `[m]` for material coordinate `s` `[m]`.
    #[must_use]
    pub fn world_x_m(&self, s_m: f64) -> f64 {
        match *self {
            Self::RigidTranslation { origin_x_m, .. } => origin_x_m + s_m,
            Self::AffineStationVelocity {
                origin_x_m,
                stretch,
                ..
            } => origin_x_m + stretch * s_m,
        }
    }

    /// Local tangent material velocity `v(s)` `[m/s]` at material coordinate `s` `[m]`.
    #[must_use]
    pub fn velocity_at_s_mps(&self, s_m: f64) -> f64 {
        match *self {
            Self::RigidTranslation { velocity_mps, .. } => velocity_mps,
            Self::AffineStationVelocity {
                base_velocity_mps,
                velocity_gradient_per_s,
                ..
            } => base_velocity_mps + velocity_gradient_per_s * s_m,
        }
    }

    /// Return a new station map shifted by rigid displacement `dx_m` `[m]`.
    #[must_use]
    pub fn shifted_by(&self, dx_m: f64) -> Self {
        match *self {
            Self::RigidTranslation {
                origin_x_m,
                velocity_mps,
            } => Self::RigidTranslation {
                origin_x_m: origin_x_m + dx_m,
                velocity_mps,
            },
            Self::AffineStationVelocity {
                origin_x_m,
                stretch,
                base_velocity_mps,
                velocity_gradient_per_s,
            } => Self::AffineStationVelocity {
                origin_x_m: origin_x_m + dx_m,
                stretch,
                base_velocity_mps,
                velocity_gradient_per_s,
            },
        }
    }

    /// Mean translation velocity across `[0, length_m]` `[m/s]`.
    #[must_use]
    pub fn mean_velocity_mps(&self, length_m: f64) -> f64 {
        self.velocity_at_s_mps(0.5 * length_m)
    }

    /// World length occupied by the track `[0, length_m]` `[m]`.
    #[must_use]
    pub fn world_span_m(&self, length_m: f64) -> f64 {
        match *self {
            Self::RigidTranslation { .. } => length_m,
            Self::AffineStationVelocity { stretch, .. } => stretch * length_m,
        }
    }
}

/// Caller-declared temperature-dependent friction law evaluated at each active
/// overlap's material interface temperature `T_if` `[K]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FrictionTemperatureLaw {
    /// Temperature-independent Coulomb static/kinetic coefficients.
    Constant {
        /// Static friction coefficient (dimensionless, `> 0`).
        static_mu: f64,
        /// Kinetic friction coefficient (`0 < kinetic_mu <= static_mu`).
        kinetic_mu: f64,
    },
    /// Monotone linear thermal sensitivity bounded by explicit clamp factors:
    /// `scale(T) = clamp(1 + slope_per_k * (T - t_ref_k), min_factor, max_factor)`.
    ///
    /// Negative `slope_per_k` models thermal softening / brake or rosin fade;
    /// positive `slope_per_k` models thermal tack/hardening.
    LinearThermalSensitivity {
        /// Reference temperature `[K]`.
        t_ref_k: f64,
        /// Static friction coefficient at `t_ref_k`.
        static_mu_ref: f64,
        /// Kinetic friction coefficient at `t_ref_k` (`<= static_mu_ref`).
        kinetic_mu_ref: f64,
        /// Fractional sensitivity `d(mu/mu_ref)/dT` `[1/K]`.
        slope_per_k: f64,
        /// Lower bound on the dimensionless multiplier (`> 0`).
        min_factor: f64,
        /// Upper bound on the dimensionless multiplier (`>= min_factor`).
        max_factor: f64,
    },
}

impl FrictionTemperatureLaw {
    /// Validate positivity and ordering invariants.
    pub fn validate(&self) -> Result<(), FootprintTransportError> {
        match *self {
            Self::Constant {
                static_mu,
                kinetic_mu,
            } => {
                check_positive("friction.static_mu", static_mu)?;
                check_positive("friction.kinetic_mu", kinetic_mu)?;
                if kinetic_mu > static_mu {
                    return Err(FootprintTransportError::InvalidInput(
                        "kinetic_mu must not exceed static_mu",
                    ));
                }
                Ok(())
            }
            Self::LinearThermalSensitivity {
                t_ref_k,
                static_mu_ref,
                kinetic_mu_ref,
                slope_per_k,
                min_factor,
                max_factor,
            } => {
                check_positive("friction.t_ref_k", t_ref_k)?;
                check_positive("friction.static_mu_ref", static_mu_ref)?;
                check_positive("friction.kinetic_mu_ref", kinetic_mu_ref)?;
                if kinetic_mu_ref > static_mu_ref {
                    return Err(FootprintTransportError::InvalidInput(
                        "kinetic_mu_ref must not exceed static_mu_ref",
                    ));
                }
                check_finite("friction.slope_per_k", slope_per_k)?;
                check_positive("friction.min_factor", min_factor)?;
                check_positive("friction.max_factor", max_factor)?;
                if min_factor > max_factor {
                    return Err(FootprintTransportError::InvalidInput(
                        "friction min_factor must not exceed max_factor",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Evaluate `(static_mu, kinetic_mu)` at interface temperature `temperature_k` `[K]`.
    #[must_use]
    pub fn evaluate(&self, temperature_k: f64) -> (f64, f64) {
        match *self {
            Self::Constant {
                static_mu,
                kinetic_mu,
            } => (static_mu, kinetic_mu),
            Self::LinearThermalSensitivity {
                t_ref_k,
                static_mu_ref,
                kinetic_mu_ref,
                slope_per_k,
                min_factor,
                max_factor,
            } => {
                let raw = 1.0 + slope_per_k * (temperature_k - t_ref_k);
                let factor = raw.clamp(min_factor, max_factor);
                (static_mu_ref * factor, kinetic_mu_ref * factor)
            }
        }
    }
}

/// Specification of one solid material track discretized into conserved
/// `fs-thermal` enthalpy cells and reversible shear storage slots.
#[derive(Clone)]
pub struct MaterialTrackSpec {
    /// Which solid (`A` or `B`).
    pub side: SolidSide,
    /// Open finite strip or periodic returning belt/rotor loop.
    pub topology: TrackTopology,
    /// Material law identity registered in `fs-thermal`.
    pub material_id: MaterialId,
    /// Immutable caloric law `T(h)` used by `fs-thermal::enthalpy`.
    pub thermal_law: Rc<dyn ThermalLaw>,
    /// Total along-track length `[m]`.
    pub length_m: f64,
    /// Contact track width `[m]` (shared across both solids).
    pub width_m: f64,
    /// Effective active thermal layer thickness normal to the contact `[m]`.
    pub thickness_m: f64,
    /// Bulk material mass density `[kg/m^3]`.
    pub density_kg_m3: f64,
    /// Isotropic thermal conductivity `[W/(m K)]` (zero insulates conduction).
    pub conductivity_w_m_k: f64,
    /// Number of uniform material cells along `[0, length_m]`.
    pub cell_count: usize,
    /// Initial specific enthalpy `[J/kg]` on all cells (consistent with `thermal_law`).
    pub initial_specific_h_j_kg: f64,
    /// Ambient bath temperature `[K]` on uncovered free surfaces.
    pub ambient_k: f64,
    /// Free-surface convective heat transfer coefficient `[W/(m^2 K)]` (`0` = insulated).
    pub ambient_htc_w_m2_k: f64,
}

impl fmt::Debug for MaterialTrackSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaterialTrackSpec")
            .field("side", &self.side)
            .field("topology", &self.topology)
            .field("material_id", &self.material_id)
            .field("length_m", &self.length_m)
            .field("width_m", &self.width_m)
            .field("thickness_m", &self.thickness_m)
            .field("density_kg_m3", &self.density_kg_m3)
            .field("conductivity_w_m_k", &self.conductivity_w_m_k)
            .field("cell_count", &self.cell_count)
            .field("initial_specific_h_j_kg", &self.initial_specific_h_j_kg)
            .field("ambient_k", &self.ambient_k)
            .field("ambient_htc_w_m2_k", &self.ambient_htc_w_m2_k)
            .finish()
    }
}

impl MaterialTrackSpec {
    /// Validate physical dimensions, counts, and caloric law compatibility.
    pub fn validate(&self) -> Result<(), FootprintTransportError> {
        check_positive("track.length_m", self.length_m)?;
        check_positive("track.width_m", self.width_m)?;
        check_positive("track.thickness_m", self.thickness_m)?;
        check_positive("track.density_kg_m3", self.density_kg_m3)?;
        check_nonnegative("track.conductivity_w_m_k", self.conductivity_w_m_k)?;
        check_finite("track.initial_specific_h_j_kg", self.initial_specific_h_j_kg)?;
        check_positive("track.ambient_k", self.ambient_k)?;
        check_nonnegative("track.ambient_htc_w_m2_k", self.ambient_htc_w_m2_k)?;
        if self.cell_count == 0 {
            return Err(FootprintTransportError::InvalidInput(
                "track cell_count must be positive",
            ));
        }
        let t0 = self
            .thermal_law
            .temperature_k(self.initial_specific_h_j_kg)?;
        check_positive("track.initial_temperature_k", t0)?;
        Ok(())
    }

    /// Length of one uniform material cell `[m]`.
    #[must_use]
    pub fn cell_length_m(&self) -> f64 {
        self.length_m / (self.cell_count as f64)
    }

    /// Contact-face area of one material cell `[m^2]`.
    #[must_use]
    pub fn cell_contact_area_m2(&self) -> f64 {
        self.width_m * self.cell_length_m()
    }
}

/// Constitutive interface parameters combining `fs-tribo::partial_slip` shear
/// mechanics with `fs-thermal` interfacial conductance and energy partitioning.
#[derive(Debug, Clone, PartialEq)]
pub struct ContactInterfaceConfig {
    /// Stable model/card identity passed to `fs-tribo::partial_slip`.
    pub model_id: String,
    /// Stable source/provenance identity passed to `fs-tribo::partial_slip`.
    pub source_id: String,
    /// Authority ceiling passed to `fs-tribo::partial_slip`.
    pub authority: NormalPatchAuthority,
    /// Temperature-coupled static/kinetic Coulomb law.
    pub friction: FrictionTemperatureLaw,
    /// Total interface tangential stiffness per unit area `k''` `[N/m^3]`.
    pub tangential_stiffness_n_per_m3: f64,
    /// First (weaker) Iwan region yield fraction in `(0, 1)`.
    pub partial_slip_onset_fraction: f64,
    /// Harder Iwan region stiffness fraction in `(0, 1)`.
    pub partial_slip_hardening_fraction: f64,
    /// Series-spring elastic compliance share belonging to Solid A, in `(0, 1)`.
    /// Solid B owns `1.0 - elastic_compliance_share_a`.
    pub elastic_compliance_share_a: f64,
    /// Fraction of generated frictional/mismatch heat routed to Solid A, in `[0, 1]`.
    /// Solid B receives `1.0 - heat_partition_a`.
    pub heat_partition_a: f64,
    /// Area-specific thermal contact resistance `[m^2 K/W]` (`0` = ideal thermal contact).
    pub thermal_contact_resistance_m2_k_w: f64,
    /// Policy for stored shear strain on free (uncovered) surface material.
    pub free_surface_shear: FreeSurfaceShearPolicy,
    /// Stepping configuration passed to `fs-thermal::enthalpy`.
    pub thermal_step: StepConfig,
    /// Maximum allowed global First-Law combined energy defect `[J]`.
    pub combined_energy_tolerance_j: f64,
}

impl ContactInterfaceConfig {
    /// Validate every constitutive parameter and tolerance.
    pub fn validate(&self) -> Result<(), FootprintTransportError> {
        if self.model_id.trim().is_empty() || self.source_id.trim().is_empty() {
            return Err(FootprintTransportError::InvalidInput(
                "interface model_id and source_id must be nonblank",
            ));
        }
        self.friction.validate()?;
        check_positive(
            "interface.tangential_stiffness_n_per_m3",
            self.tangential_stiffness_n_per_m3,
        )?;
        check_unit_open(
            "interface.partial_slip_onset_fraction",
            self.partial_slip_onset_fraction,
        )?;
        check_unit_open(
            "interface.partial_slip_hardening_fraction",
            self.partial_slip_hardening_fraction,
        )?;
        check_unit_open(
            "interface.elastic_compliance_share_a",
            self.elastic_compliance_share_a,
        )?;
        if !self.heat_partition_a.is_finite()
            || self.heat_partition_a < 0.0
            || self.heat_partition_a > 1.0
        {
            return Err(FootprintTransportError::InvalidInput(
                "heat_partition_a must lie in [0, 1]",
            ));
        }
        check_nonnegative(
            "interface.thermal_contact_resistance_m2_k_w",
            self.thermal_contact_resistance_m2_k_w,
        )?;
        check_positive("thermal_step.max_dt_s", self.thermal_step.max_dt_s)?;
        check_nonnegative(
            "thermal_step.energy_tolerance_j",
            self.thermal_step.energy_tolerance_j,
        )?;
        check_nonnegative(
            "interface.combined_energy_tolerance_j",
            self.combined_energy_tolerance_j,
        )?;
        Ok(())
    }

    /// Region stiffness weights `[w_weak, w_hard]` matching `fs-tribo::partial_slip`.
    #[must_use]
    pub const fn region_weights(&self) -> [f64; 2] {
        let hard = self.partial_slip_hardening_fraction;
        [1.0 - hard, hard]
    }
}

/// One active disjoint contact footprint interval in world coordinates `[m]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactFootprintSegment {
    /// Caller-stable identifier for this footprint region.
    pub segment_id: u64,
    /// Lower world coordinate `[m]`.
    pub x_min_m: f64,
    /// Upper world coordinate `[m]` (strictly greater than `x_min_m`).
    pub x_max_m: f64,
    /// Compressive normal load per unit along-track length `[N/m]` (`> 0`).
    pub normal_line_load_n_per_m: f64,
    /// Optional lateral (cross-track) relative slip velocity `[m/s]`.
    pub lateral_slip_velocity_mps: f64,
}

impl ContactFootprintSegment {
    /// Validate segment extent and loading.
    pub fn validate(&self) -> Result<(), FootprintTransportError> {
        check_finite("segment.x_min_m", self.x_min_m)?;
        check_finite("segment.x_max_m", self.x_max_m)?;
        if self.x_max_m <= self.x_min_m {
            return Err(FootprintTransportError::InvalidInput(
                "footprint segment requires x_max_m > x_min_m",
            ));
        }
        check_positive(
            "segment.normal_line_load_n_per_m",
            self.normal_line_load_n_per_m,
        )?;
        check_finite(
            "segment.lateral_slip_velocity_mps",
            self.lateral_slip_velocity_mps,
        )?;
        Ok(())
    }
}

/// One resolved canonical overlap between a footprint segment, a cell on Solid A,
/// and a cell on Solid B.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FootprintOverlap {
    /// Owning active footprint segment ID.
    pub segment_id: u64,
    /// Material cell index on Solid A (`0..n_a`).
    pub cell_a_index: usize,
    /// Material cell index on Solid B (`0..n_b`).
    pub cell_b_index: usize,
    /// Persistent `fs-thermal` cell ID on Solid A.
    pub cell_a_id: CellId,
    /// Persistent `fs-thermal` cell ID on Solid B.
    pub cell_b_id: CellId,
    /// Exact overlap length along the track `[m]`.
    pub overlap_length_m: f64,
    /// Exact overlap area `width_m * overlap_length_m` `[m^2]`.
    pub overlap_area_m2: f64,
    /// Compressive normal force on this sub-patch `[N]`.
    pub normal_load_n: f64,
    /// World midpoint coordinate of the overlap `[m]`.
    pub x_mid_m: f64,
    /// Material midpoint on Solid A `[m]`.
    pub s_a_mid_m: f64,
    /// Material midpoint on Solid B `[m]`.
    pub s_b_mid_m: f64,
    /// Relative tangent slip velocity `[v_a - v_b, lateral]` `[m/s]`.
    pub relative_slip_velocity_mps: [f64; 2],
}

/// Reversible two-region tangential shear state attached to one material cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialCellShear {
    /// Reversible tangential shear displacement owned by this solid `[region][axis]` `[m]`.
    /// Ordered weaker region (`0`) then harder region (`1`), matching `fs-tribo::partial_slip`.
    pub region_shear_m: [[f64; 2]; 2],
    /// Retained kinetic slip-branch flags per region (`[weak, hard]`).
    pub sliding_regions: [bool; 2],
}

impl MaterialCellShear {
    /// Zero stored shear and sticking branches.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            region_shear_m: [[0.0; 2]; 2],
            sliding_regions: [false; 2],
        }
    }

    /// Exact stored reversible shear energy `[J]` on a material area `area_m2`
    /// with side-specific stiffness per unit area `side_stiffness_n_per_m3 = k'' / share`.
    #[must_use]
    pub fn stored_energy_j(
        &self,
        area_m2: f64,
        side_stiffness_n_per_m3: f64,
        weights: [f64; 2],
    ) -> f64 {
        let mut total = 0.0;
        for r in 0..2 {
            let u = self.region_shear_m[r];
            let u2 = u[0] * u[0] + u[1] * u[1];
            total += 0.5 * area_m2 * side_stiffness_n_per_m3 * weights[r] * u2;
        }
        total
    }
}

/// Inputs advancing the coupled thermomechanical contact-footprint state by one step.
#[derive(Debug, Clone)]
pub struct FootprintStepInput<'a> {
    /// Positive step duration `[s]`.
    pub dt_s: f64,
    /// Current material-velocity station map for Solid A.
    pub station_a: MaterialVelocityStationMap,
    /// Current material-velocity station map for Solid B.
    pub station_b: MaterialVelocityStationMap,
    /// Disjoint active world contact footprint segments (empty = full lift-off).
    pub segments: &'a [ContactFootprintSegment],
}

/// Per-overlap constitutive diagnostic emitted inside [`FootprintStepReceipt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlapStepSummary {
    /// Geometric overlap descriptor.
    pub overlap: FootprintOverlap,
    /// Start-of-step interface temperature `[K]`.
    pub interface_temperature_k: f64,
    /// Active static friction coefficient evaluated at `interface_temperature_k`.
    pub static_mu: f64,
    /// Active kinetic friction coefficient evaluated at `interface_temperature_k`.
    pub kinetic_mu: f64,
    /// Branch selected by `fs-tribo::partial_slip`.
    pub branch: PartialSlipStateKind,
    /// Tangential contact force `[longitudinal, lateral]` `[N]`.
    pub tangent_force_n: [f64; 2],
    /// Mechanical work into this sub-patch `[J]`.
    pub work_into_interface_j: f64,
    /// Microslip/sliding friction heat generated on this sub-patch `[J]`.
    pub friction_heat_j: f64,
    /// Pre-contact series-spring mismatch relaxation heat `[J]` (`>= 0`).
    pub mismatch_heat_j: f64,
    /// Backward-Euler numerical dissipation from `fs-tribo::partial_slip` `[J]`.
    pub numerical_dissipation_j: f64,
}

/// Complete audit and observable receipt for one accepted step.
#[derive(Debug, Clone, PartialEq)]
pub struct FootprintStepReceipt {
    /// Accepted physical end time `[s]`.
    pub time_s: f64,
    /// Step duration `[s]`.
    pub dt_s: f64,
    /// Number of active overlap sub-patches evaluated in this step.
    pub active_overlap_count: usize,
    /// Number of active dynamic thermal links installed on `fs-thermal`.
    pub active_thermal_link_count: usize,
    /// Total tangential force summed over all active overlaps `[longitudinal, lateral]` `[N]`.
    pub total_tangent_force_n: [f64; 2],
    /// Total mechanical work into the contact interface `[J]`.
    pub mechanical_work_j: f64,
    /// Total physical microslip/sliding friction heat `[J]`.
    pub friction_heat_j: f64,
    /// Total pre-contact elastic mismatch relaxation heat `[J]` (`>= 0`).
    pub mismatch_heat_j: f64,
    /// Total post-step sub-cell convex merge/remap relaxation heat `[J]` (`>= 0`).
    pub remap_heat_j: f64,
    /// Total free-surface shear relaxation heat `[J]` (`>= 0`).
    pub free_surface_relax_heat_j: f64,
    /// Total backward-Euler numerical dissipation reported by `fs-tribo` `[J]`.
    /// Never added to enthalpy or counted as physical heat.
    pub numerical_dissipation_j: f64,
    /// Total heat deposited into `fs-thermal` enthalpy cells from the interface `[J]`.
    pub deposited_interface_heat_j: f64,
    /// External thermal heat (ambient convection/reservoirs, excluding interface heat) `[J]`.
    pub external_ambient_heat_j: f64,
    /// Change in total thermal enthalpy across both solids `[J]`.
    pub delta_enthalpy_j: f64,
    /// Change in total stored reversible shear energy across both solids `[J]`.
    pub delta_elastic_energy_j: f64,
    /// Exact total stored reversible shear energy on Solid A after the step `[J]`.
    pub elastic_energy_a_j: f64,
    /// Exact total stored reversible shear energy on Solid B after the step `[J]`.
    pub elastic_energy_b_j: f64,
    /// Underlying `fs-thermal` energy audit.
    pub thermal_audit: EnergyAudit,
    /// Global First-Law residual:
    /// `(delta_enthalpy + delta_elastic + numerical_dissipation) - (mechanical_work + external_ambient_heat)` `[J]`.
    pub combined_energy_residual_j: f64,
    /// Per-overlap diagnostics in canonical order.
    pub overlaps: Vec<OverlapStepSummary>,
}

/// Refusal surface for coupled contact-footprint heat and shear transport.
#[derive(Debug, Clone, PartialEq)]
pub enum FootprintTransportError {
    /// Invalid geometry, material, station map, or footprint segment input.
    InvalidInput(&'static str),
    /// Caller cancelled execution before publication.
    Cancelled,
    /// Underlying `fs-thermal::enthalpy` refusal.
    Thermal(DepositionError),
    /// Underlying `fs-tribo::partial_slip` refusal.
    Tribo(PartialSlipError),
    /// Global First-Law combined energy balance exceeded declared tolerance.
    EnergyBalance {
        /// Signed combined energy residual `[J]`.
        residual_j: f64,
        /// Declared absolute allowance `[J]`.
        allowance_j: f64,
    },
}

impl fmt::Display for FootprintTransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "contact footprint transport invalid input: {msg}"),
            Self::Cancelled => write!(f, "contact footprint transport cancelled"),
            Self::Thermal(err) => write!(f, "contact footprint thermal error: {err}"),
            Self::Tribo(err) => write!(f, "contact footprint partial-slip error: {err}"),
            Self::EnergyBalance {
                residual_j,
                allowance_j,
            } => write!(
                f,
                "contact footprint energy residual {residual_j:.3e} J exceeded tolerance {allowance_j:.3e} J"
            ),
        }
    }
}

impl std::error::Error for FootprintTransportError {}

impl From<DepositionError> for FootprintTransportError {
    fn from(value: DepositionError) -> Self {
        match value {
            DepositionError::Cancelled => Self::Cancelled,
            other => Self::Thermal(other),
        }
    }
}

impl From<PartialSlipError> for FootprintTransportError {
    fn from(value: PartialSlipError) -> Self {
        Self::Tribo(value)
    }
}

/// Coupled two-solid material-point enthalpy and reversible shear transport engine.
///
/// Owns a live [`fs_thermal::enthalpy::DepositionSimulation`] timeline plus
/// per-cell reversible shear states on both solids and the active overlap link
/// table. Every `step` executes transactionally: on any refusal or cancellation,
/// `self` remains bit-for-bit unchanged.
#[derive(Clone)]
pub struct ContactFootprintTransport {
    track_a: MaterialTrackSpec,
    track_b: MaterialTrackSpec,
    interface: ContactInterfaceConfig,
    cell_ids_a: Vec<CellId>,
    cell_ids_b: Vec<CellId>,
    shear_a: Vec<MaterialCellShear>,
    shear_b: Vec<MaterialCellShear>,
    thermal: DepositionSimulation<'static>,
    /// Active cross-body thermal patches keyed by canonical `(cell_a_index, cell_b_index)`.
    active_patches: BTreeMap<(usize, usize), ContactPatch>,
    step_counter: u64,
    cumulative_mechanical_work_j: Dd,
    cumulative_friction_heat_j: Dd,
    cumulative_mismatch_heat_j: Dd,
    cumulative_remap_heat_j: Dd,
    cumulative_free_relax_heat_j: Dd,
    cumulative_numerical_dissipation_j: Dd,
    cumulative_external_ambient_heat_j: Dd,
    initial_enthalpy_j: f64,
}

impl ContactFootprintTransport {
    /// Construct and activate both solid material tracks at `t = 0`.
    ///
    /// Material cells are birthed on the `fs-thermal` timeline with internal
    /// longitudinal conduction links between neighboring material points (including
    /// the seam link for `TrackTopology::PeriodicLoop`).
    pub fn new(
        track_a: MaterialTrackSpec,
        track_b: MaterialTrackSpec,
        interface: ContactInterfaceConfig,
    ) -> Result<Self, FootprintTransportError> {
        track_a.validate()?;
        track_b.validate()?;
        interface.validate()?;
        if track_a.side != SolidSide::A || track_b.side != SolidSide::B {
            return Err(FootprintTransportError::InvalidInput(
                "track_a must have SolidSide::A and track_b must have SolidSide::B",
            ));
        }
        if (track_a.width_m - track_b.width_m).abs() > 1.0e-12 * track_a.width_m.max(1.0) {
            return Err(FootprintTransportError::InvalidInput(
                "both tracks must share the same contact width_m",
            ));
        }

        let n_a = track_a.cell_count;
        let n_b = track_b.cell_count;
        let total_cells = n_a
            .checked_add(n_b)
            .ok_or(FootprintTransportError::InvalidInput("cell count overflow"))?;

        let mut cell_ids_a = Vec::with_capacity(n_a);
        let mut cell_ids_b = Vec::with_capacity(n_b);
        let mut schedule: Vec<TimedEvent> = Vec::with_capacity(total_cells * 3);

        // Birth all material cells on Solid A and Solid B at t = 0.
        append_track_births(&track_a, 1, &mut cell_ids_a, &mut schedule)?;
        let b_base_id = (n_a as u64) + 1;
        append_track_births(&track_b, b_base_id, &mut cell_ids_b, &mut schedule)?;

        // Install internal longitudinal conduction links on both tracks.
        let mut next_internal_link_id = 1_u64;
        append_internal_links(
            &track_a,
            &cell_ids_a,
            &mut next_internal_link_id,
            &mut schedule,
        )?;
        append_internal_links(
            &track_b,
            &cell_ids_b,
            &mut next_internal_link_id,
            &mut schedule,
        )?;

        // Register distinct material laws on `fs-thermal`.
        let mut materials: Vec<(MaterialId, Rc<dyn ThermalLaw>)> = Vec::new();
        materials.push((track_a.material_id, Rc::clone(&track_a.thermal_law)));
        if track_b.material_id != track_a.material_id {
            materials.push((track_b.material_id, Rc::clone(&track_b.thermal_law)));
        }

        let max_overlap_links = n_a.saturating_mul(n_b).saturating_add(total_cells * 2).max(64);
        let budget = DepositionBudget {
            max_cells: total_cells.max(4),
            max_links: max_overlap_links,
            max_events: schedule.len().saturating_add(max_overlap_links).max(256),
            max_substeps: 100_000,
        };

        let sim = DepositionSimulation::new_shared(schedule, &materials, budget)?;
        let (thermal, _birth_audit) = sim.advance_to(0.0, interface.thermal_step, || Ok(()))?;
        let initial_enthalpy_j = thermal.energy_j();

        Ok(Self {
            track_a,
            track_b,
            interface,
            cell_ids_a,
            cell_ids_b,
            shear_a: vec![MaterialCellShear::zero(); n_a],
            shear_b: vec![MaterialCellShear::zero(); n_b],
            thermal,
            active_patches: BTreeMap::new(),
            step_counter: 0,
            cumulative_mechanical_work_j: Dd::ZERO,
            cumulative_friction_heat_j: Dd::ZERO,
            cumulative_mismatch_heat_j: Dd::ZERO,
            cumulative_remap_heat_j: Dd::ZERO,
            cumulative_free_relax_heat_j: Dd::ZERO,
            cumulative_numerical_dissipation_j: Dd::ZERO,
            cumulative_external_ambient_heat_j: Dd::ZERO,
            initial_enthalpy_j,
        })
    }

    /// Current accepted simulation time `[s]`.
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.thermal.time_s()
    }

    /// Number of accepted steps.
    #[must_use]
    pub const fn step_count(&self) -> u64 {
        self.step_counter
    }

    /// Borrow the underlying `fs-thermal` simulation state.
    #[must_use]
    pub fn thermal(&self) -> &DepositionSimulation<'static> {
        &self.thermal
    }

    /// Borrow Solid A's track specification.
    #[must_use]
    pub const fn track_a(&self) -> &MaterialTrackSpec {
        &self.track_a
    }

    /// Borrow Solid B's track specification.
    #[must_use]
    pub const fn track_b(&self) -> &MaterialTrackSpec {
        &self.track_b
    }

    /// Persistent `fs-thermal` cell IDs on Solid A in material-coordinate order.
    #[must_use]
    pub fn cell_ids_a(&self) -> &[CellId] {
        &self.cell_ids_a
    }

    /// Persistent `fs-thermal` cell IDs on Solid B in material-coordinate order.
    #[must_use]
    pub fn cell_ids_b(&self) -> &[CellId] {
        &self.cell_ids_b
    }

    /// Current per-cell reversible shear states on Solid A.
    #[must_use]
    pub fn shear_a(&self) -> &[MaterialCellShear] {
        &self.shear_a
    }

    /// Current per-cell reversible shear states on Solid B.
    #[must_use]
    pub fn shear_b(&self) -> &[MaterialCellShear] {
        &self.shear_b
    }

    /// Current cell temperatures `[K]` along Solid A.
    pub fn temperatures_a_k(&self) -> Result<Vec<f64>, FootprintTransportError> {
        self.cell_ids_a
            .iter()
            .map(|&id| self.thermal.temperature_k(id).map_err(Into::into))
            .collect()
    }

    /// Current cell temperatures `[K]` along Solid B.
    pub fn temperatures_b_k(&self) -> Result<Vec<f64>, FootprintTransportError> {
        self.cell_ids_b
            .iter()
            .map(|&id| self.thermal.temperature_k(id).map_err(Into::into))
            .collect()
    }

    /// Total thermal enthalpy stored in Solid A `[J]`.
    #[must_use]
    pub fn enthalpy_a_j(&self) -> f64 {
        let mut acc = Dd::ZERO;
        for &id in &self.cell_ids_a {
            if let Some(cell) = self.thermal.cells().get(&id) {
                acc = acc + Dd::from_f64(cell.mass_kg * cell.specific_h_j_kg);
            }
        }
        acc.to_f64()
    }

    /// Total thermal enthalpy stored in Solid B `[J]`.
    #[must_use]
    pub fn enthalpy_b_j(&self) -> f64 {
        let mut acc = Dd::ZERO;
        for &id in &self.cell_ids_b {
            if let Some(cell) = self.thermal.cells().get(&id) {
                acc = acc + Dd::from_f64(cell.mass_kg * cell.specific_h_j_kg);
            }
        }
        acc.to_f64()
    }

    /// Exact total reversible shear energy stored across Solid A `[J]`.
    #[must_use]
    pub fn elastic_energy_a_j(&self) -> f64 {
        let k_a =
            self.interface.tangential_stiffness_n_per_m3 / self.interface.elastic_compliance_share_a;
        let area_a = self.track_a.cell_contact_area_m2();
        let weights = self.interface.region_weights();
        let mut acc = Dd::ZERO;
        for s in &self.shear_a {
            acc = acc + Dd::from_f64(s.stored_energy_j(area_a, k_a, weights));
        }
        acc.to_f64()
    }

    /// Exact total reversible shear energy stored across Solid B `[J]`.
    #[must_use]
    pub fn elastic_energy_b_j(&self) -> f64 {
        let share_b = 1.0 - self.interface.elastic_compliance_share_a;
        let k_b = self.interface.tangential_stiffness_n_per_m3 / share_b;
        let area_b = self.track_b.cell_contact_area_m2();
        let weights = self.interface.region_weights();
        let mut acc = Dd::ZERO;
        for s in &self.shear_b {
            acc = acc + Dd::from_f64(s.stored_energy_j(area_b, k_b, weights));
        }
        acc.to_f64()
    }

    /// Exact total reversible shear energy stored across both solids `[J]`.
    #[must_use]
    pub fn total_elastic_energy_j(&self) -> f64 {
        self.elastic_energy_a_j() + self.elastic_energy_b_j()
    }

    /// Cumulative global First-Law energy residual since `t = 0` `[J]`:
    /// `(H(t) - H(0) + E_el(t) + D_num_cum) - (W_mech_cum + Q_ext_cum)`.
    #[must_use]
    pub fn cumulative_energy_residual_j(&self) -> f64 {
        let dh = Dd::from_f64(self.thermal.energy_j()) - Dd::from_f64(self.initial_enthalpy_j);
        let de = Dd::from_f64(self.total_elastic_energy_j());
        let lhs = dh + de + self.cumulative_numerical_dissipation_j;
        let rhs = self.cumulative_mechanical_work_j + self.cumulative_external_ambient_heat_j;
        (lhs - rhs).to_f64()
    }

    /// Cumulative mechanical work put into the contact interface `[J]`.
    #[must_use]
    pub fn cumulative_mechanical_work_j(&self) -> f64 {
        self.cumulative_mechanical_work_j.to_f64()
    }

    /// Cumulative physical friction heat generated `[J]`.
    #[must_use]
    pub fn cumulative_friction_heat_j(&self) -> f64 {
        self.cumulative_friction_heat_j.to_f64()
    }

    /// Cumulative sub-cell merge/remap relaxation heat deposited into enthalpy `[J]`.
    #[must_use]
    pub fn cumulative_remap_heat_j(&self) -> f64 {
        self.cumulative_remap_heat_j.to_f64()
    }

    /// Cumulative pre-contact mismatch relaxation heat deposited into enthalpy `[J]`.
    #[must_use]
    pub fn cumulative_mismatch_heat_j(&self) -> f64 {
        self.cumulative_mismatch_heat_j.to_f64()
    }

    /// Compute the exact canonical geometric overlap map for the supplied
    /// station maps and disjoint active footprint segments without mutating state.
    pub fn compute_overlap_map(
        &self,
        station_a: MaterialVelocityStationMap,
        station_b: MaterialVelocityStationMap,
        segments: &[ContactFootprintSegment],
    ) -> Result<Vec<FootprintOverlap>, FootprintTransportError> {
        station_a.validate()?;
        station_b.validate()?;
        validate_disjoint_segments(segments)?;

        let mut segs_sorted: Vec<ContactFootprintSegment> = segments.to_vec();
        segs_sorted.sort_by(|lhs, rhs| {
            lhs.x_min_m
                .total_cmp(&rhs.x_min_m)
                .then_with(|| lhs.segment_id.cmp(&rhs.segment_id))
        });

        let mut overlaps = Vec::new();
        for seg in &segs_sorted {
            let cells_a = project_track_cells_to_window(&self.track_a, station_a, seg.x_min_m, seg.x_max_m);
            let cells_b = project_track_cells_to_window(&self.track_b, station_b, seg.x_min_m, seg.x_max_m);

            for ca in &cells_a {
                for cb in &cells_b {
                    let lo = ca.x_lo.max(cb.x_lo);
                    let hi = ca.x_hi.min(cb.x_hi);
                    let len = hi - lo;
                    if len <= MIN_OVERLAP_LENGTH_M {
                        continue;
                    }
                    let x_mid = 0.5 * (lo + hi);
                    let frac_a = ((x_mid - ca.x_lo) / (ca.x_hi - ca.x_lo)).clamp(0.0, 1.0);
                    let frac_b = ((x_mid - cb.x_lo) / (cb.x_hi - cb.x_lo)).clamp(0.0, 1.0);
                    let s_a_mid = ca.s_lo + frac_a * (ca.s_hi - ca.s_lo);
                    let s_b_mid = cb.s_lo + frac_b * (cb.s_hi - cb.s_lo);
                    let v_a = station_a.velocity_at_s_mps(s_a_mid);
                    let v_b = station_b.velocity_at_s_mps(s_b_mid);
                    let overlap_area_m2 = self.track_a.width_m * len;
                    let normal_load_n = seg.normal_line_load_n_per_m * len;
                    overlaps.push(FootprintOverlap {
                        segment_id: seg.segment_id,
                        cell_a_index: ca.cell_index,
                        cell_b_index: cb.cell_index,
                        cell_a_id: self.cell_ids_a[ca.cell_index],
                        cell_b_id: self.cell_ids_b[cb.cell_index],
                        overlap_length_m: len,
                        overlap_area_m2,
                        normal_load_n,
                        x_mid_m: x_mid,
                        s_a_mid_m: s_a_mid,
                        s_b_mid_m: s_b_mid,
                        relative_slip_velocity_mps: [v_a - v_b, seg.lateral_slip_velocity_mps],
                    });
                }
            }
        }

        // Canonical deterministic ordering by `(segment_id, cell_a_index, cell_b_index, x_mid)`.
        overlaps.sort_by(|lhs, rhs| {
            lhs.segment_id
                .cmp(&rhs.segment_id)
                .then_with(|| lhs.cell_a_index.cmp(&rhs.cell_a_index))
                .then_with(|| lhs.cell_b_index.cmp(&rhs.cell_b_index))
                .then_with(|| lhs.x_mid_m.total_cmp(&rhs.x_mid_m))
        });

        Ok(overlaps)
    }

    /// Advance the coupled thermomechanical contact footprint by `input.dt_s`.
    ///
    /// Transactional: any validation, cancellation, `fs-tribo`, `fs-thermal`, or
    /// energy-balance refusal discards the trial candidate and leaves `self`
    /// completely unchanged.
    #[allow(clippy::too_many_lines)]
    pub fn step(
        &mut self,
        input: &FootprintStepInput<'_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<FootprintStepReceipt, FootprintTransportError> {
        let mut check = || -> Result<(), DepositionError> {
            if cancelled() {
                Err(DepositionError::Cancelled)
            } else {
                Ok(())
            }
        };
        check()?;
        check_positive("step.dt_s", input.dt_s)?;
        input.station_a.validate()?;
        input.station_b.validate()?;
        validate_disjoint_segments(input.segments)?;

        let dt = input.dt_s;
        let t_start = self.thermal.time_s();
        let t_end = t_start + dt;
        if !t_end.is_finite() || t_end <= t_start {
            return Err(FootprintTransportError::InvalidInput(
                "step duration produces non-advancing time",
            ));
        }

        let overlaps =
            self.compute_overlap_map(input.station_a, input.station_b, input.segments)?;

        // Aggregate exact per-(cell_a, cell_b) overlap areas for dynamic `fs-thermal`
        // contact links (merging multiple periodic wraps of the same pair cleanly).
        let mut pair_areas: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        for ov in &overlaps {
            *pair_areas
                .entry((ov.cell_a_index, ov.cell_b_index))
                .or_insert(0.0) += ov.overlap_area_m2;
        }

        // Build exact atomic `ContactPatchUpdate` batch for `fs-thermal`.
        let mut new_patches: BTreeMap<(usize, usize), ContactPatch> = BTreeMap::new();
        let n_b_u64 = self.track_b.cell_count as u64;
        for (&(ia, ib), &area_m2) in &pair_areas {
            if area_m2 <= 0.0 {
                continue;
            }
            let link_id = OVERLAP_LINK_ID_BASE + (ia as u64) * n_b_u64 + (ib as u64);
            let conductance_w_k = series_contact_conductance_w_k(
                area_m2,
                [
                    0.5 * self.track_a.thickness_m,
                    0.5 * self.track_b.thickness_m,
                ],
                [
                    self.track_a.conductivity_w_m_k,
                    self.track_b.conductivity_w_m_k,
                ],
                self.interface.thermal_contact_resistance_m2_k_w,
            )?;
            let link = ThermalLink {
                id: link_id,
                a: self.cell_ids_a[ia],
                b: self.cell_ids_b[ib],
                area_m2,
                conductance_w_k,
            };
            new_patches.insert((ia, ib), ContactPatch::symmetric(link));
        }

        let mut updates: Vec<ContactPatchUpdate> = Vec::new();
        for (&key, &old_patch) in &self.active_patches {
            match new_patches.get(&key) {
                Some(&rep) if rep == old_patch => {}
                Some(&rep) => updates.push(ContactPatchUpdate {
                    id: old_patch.link.id,
                    expected: Some(old_patch),
                    replacement: Some(rep),
                }),
                None => updates.push(ContactPatchUpdate {
                    id: old_patch.link.id,
                    expected: Some(old_patch),
                    replacement: None,
                }),
            }
        }
        for (&key, &rep) in &new_patches {
            if !self.active_patches.contains_key(&key) {
                updates.push(ContactPatchUpdate {
                    id: rep.link.id,
                    expected: None,
                    replacement: Some(rep),
                });
            }
        }
        updates.sort_by_key(|u| u.id);

        // Apply contact patch topology update to a cloned thermal candidate.
        let thermal_patched = if updates.is_empty() {
            self.thermal.clone()
        } else {
            self.thermal.replace_contact_patches(&updates, &mut check)?
        };

        // Record start-of-step total enthalpy & total stored elastic shear energy.
        let start_enthalpy_j = thermal_patched.energy_j();
        let start_elastic_a_j = self.elastic_energy_a_j();
        let start_elastic_b_j = self.elastic_energy_b_j();
        let start_elastic_total_j = start_elastic_a_j + start_elastic_b_j;

        // Fetch start-of-step material-point temperatures from `fs-thermal`.
        let mut temp_a = Vec::with_capacity(self.cell_ids_a.len());
        for &id in &self.cell_ids_a {
            temp_a.push(thermal_patched.temperature_k(id)?);
        }
        let mut temp_b = Vec::with_capacity(self.cell_ids_b.len());
        for &id in &self.cell_ids_b {
            temp_b.push(thermal_patched.temperature_k(id)?);
        }

        let share_a = self.interface.elastic_compliance_share_a;
        let share_b = 1.0 - share_a;
        let beta_a = self.interface.heat_partition_a;
        let beta_b = 1.0 - beta_a;
        let k_area = self.interface.tangential_stiffness_n_per_m3;
        let k_a = k_area / share_a;
        let k_b = k_area / share_b;
        let weights = self.interface.region_weights();
        let frame = TangentFrame::new([0.0, 0.0, 1.0], [1.0, 0.0, 0.0])?;

        // Accumulate per-cell sub-overlap contributions for conservative projection.
        let n_a = self.track_a.cell_count;
        let n_b = self.track_b.cell_count;
        let mut cell_heat_a = vec![Dd::ZERO; n_a];
        let mut cell_heat_b = vec![Dd::ZERO; n_b];
        let mut subs_a: Vec<Vec<(f64, [[f64; 2]; 2], [bool; 2])>> = vec![Vec::new(); n_a];
        let mut subs_b: Vec<Vec<(f64, [[f64; 2]; 2], [bool; 2])>> = vec![Vec::new(); n_b];

        let mut total_force = [Dd::ZERO; 2];
        let mut total_work = Dd::ZERO;
        let mut total_friction_heat = Dd::ZERO;
        let mut total_mismatch_heat = Dd::ZERO;
        let mut total_num_diss = Dd::ZERO;
        let mut overlap_summaries = Vec::with_capacity(overlaps.len());

        let next_step_num = self.step_counter + 1;
        for (ov_idx, ov) in overlaps.iter().copied().enumerate() {
            if ov_idx % 64 == 0 {
                check()?;
            }
            let ia = ov.cell_a_index;
            let ib = ov.cell_b_index;
            let ta = temp_a[ia];
            let tb = temp_b[ib];
            let t_if = beta_a * ta + beta_b * tb;
            let (static_mu, kinetic_mu) = self.interface.friction.evaluate(t_if);

            // Series-spring pre-contact shear combination:
            // u_if = u_A + u_B; exact mismatch relaxation energy:
            // Q_mismatch = sum_r 0.5 * A * w_r * k'' * ||share_b * u_A - share_a * u_B||^2 / (share_a * share_b) >= 0.
            let sa = self.shear_a[ia];
            let sb = self.shear_b[ib];
            let mut u_if_in = [[0.0_f64; 2]; 2];
            let mut mismatch_j = 0.0_f64;
            for r in 0..2 {
                for axis in 0..2 {
                    u_if_in[r][axis] = sa.region_shear_m[r][axis] + sb.region_shear_m[r][axis];
                }
                let diff0 =
                    share_b * sa.region_shear_m[r][0] - share_a * sb.region_shear_m[r][0];
                let diff1 =
                    share_b * sa.region_shear_m[r][1] - share_a * sb.region_shear_m[r][1];
                let diff2 = diff0 * diff0 + diff1 * diff1;
                mismatch_j +=
                    0.5 * ov.overlap_area_m2 * weights[r] * k_area * diff2 / (share_a * share_b);
            }
            let sliding_in = [
                sa.sliding_regions[0] || sb.sliding_regions[0],
                sa.sliding_regions[1] || sb.sliding_regions[1],
            ];
            let has_history = sliding_in[0]
                || sliding_in[1]
                || u_if_in
                    .iter()
                    .flatten()
                    .any(|&x| x != 0.0);
            let pre_state = if has_history {
                PartialSlipState::from_region_checkpoint(
                    u_if_in,
                    [0.0; 2],
                    sliding_in,
                    Some(frame),
                    self.step_counter.max(1),
                )?
            } else {
                PartialSlipState::zero()
            };

            let k_patch = k_area * ov.overlap_area_m2;
            let semi_long = 0.5 * ov.overlap_length_m;
            let semi_lat = 0.5 * self.track_a.width_m;
            let moment_m2 = (semi_long * semi_long + semi_lat * semi_lat) / 5.0;
            let k_tor = (k_patch * moment_m2).max(1.0e-12);

            let params = PartialSlipParameters {
                static_mu,
                kinetic_mu,
                tangential_stiffness_n_per_m: k_patch,
                torsional_stiffness_nm_per_rad: k_tor,
                torsional_capacity_factor: 1.0,
                partial_slip_onset_fraction: self.interface.partial_slip_onset_fraction,
                partial_slip_hardening_fraction: self.interface.partial_slip_hardening_fraction,
            };
            let law = PartialSlipLaw::new(
                self.interface.model_id.clone(),
                self.interface.source_id.clone(),
                params,
            )?;

            let patch_id = format!("seg{}_a{}_b{}_o{}", ov.segment_id, ia, ib, ov_idx);
            let patch_view = NormalPatchView::new(
                patch_id.clone(),
                "contact-footprint-segment-load",
                self.interface.source_id.clone(),
                self.interface.authority,
                ov.normal_load_n,
                semi_long,
                semi_lat,
                moment_m2,
            )?;
            let ps_interface = PartialSlipInterface::new(
                "solid-a-vs-solid-b",
                format!("hist_a{}_b{}", ia, ib),
                self.interface.source_id.clone(),
                self.interface.authority,
            )?;
            let kinematics = PartialSlipKinematics {
                creepage: ov.relative_slip_velocity_mps,
                rolling_speed_mps: 1.0,
                torsional_spin_rad_per_s: 0.0,
                contact_spin_rad_per_s: 0.0,
                dt_s: dt,
            };
            let ownership = GeneralizedWorkOwnership::new(
                patch_id,
                format!("step_{}", next_step_num),
                "s_longitudinal",
                "s_lateral",
                "theta_normal",
            )?;

            let ps_step = law.advance(
                &patch_view,
                &ps_interface,
                frame,
                kinematics,
                &ownership,
                &pre_state,
            )?;

            let u_if_out = ps_step.next_state.region_elastic_displacement_m();
            let sliding_out = ps_step.next_state.sliding_regions();

            // Exact series-spring equilibrium partition back onto Solid A and Solid B.
            let mut u_a_out = [[0.0_f64; 2]; 2];
            let mut u_b_out = [[0.0_f64; 2]; 2];
            for r in 0..2 {
                for axis in 0..2 {
                    u_a_out[r][axis] = share_a * u_if_out[r][axis];
                    u_b_out[r][axis] = share_b * u_if_out[r][axis];
                }
            }
            subs_a[ia].push((ov.overlap_area_m2, u_a_out, sliding_out));
            subs_b[ib].push((ov.overlap_area_m2, u_b_out, sliding_out));

            // Partition physical friction heat + mismatch relaxation heat onto the two cells.
            let q_total_ov = ps_step.dissipation.heat_j + mismatch_j;
            cell_heat_a[ia] = cell_heat_a[ia] + Dd::from_f64(beta_a * q_total_ov);
            cell_heat_b[ib] = cell_heat_b[ib] + Dd::from_f64(beta_b * q_total_ov);

            total_force[0] = total_force[0] + Dd::from_f64(ps_step.tangent_force_n[0]);
            total_force[1] = total_force[1] + Dd::from_f64(ps_step.tangent_force_n[1]);
            total_work = total_work + Dd::from_f64(ps_step.generalized_work.work_into_interface_j);
            total_friction_heat = total_friction_heat + Dd::from_f64(ps_step.dissipation.heat_j);
            total_mismatch_heat = total_mismatch_heat + Dd::from_f64(mismatch_j);
            total_num_diss =
                total_num_diss + Dd::from_f64(ps_step.generalized_work.numerical_dissipation_j);

            overlap_summaries.push(OverlapStepSummary {
                overlap: ov,
                interface_temperature_k: t_if,
                static_mu,
                kinetic_mu,
                branch: ps_step.state,
                tangent_force_n: ps_step.tangent_force_n,
                work_into_interface_j: ps_step.generalized_work.work_into_interface_j,
                friction_heat_j: ps_step.dissipation.heat_j,
                mismatch_heat_j: mismatch_j,
                numerical_dissipation_j: ps_step.generalized_work.numerical_dissipation_j,
            });
        }

        // Project sub-overlap shear back onto every material cell on Solid A & Solid B,
        // routing exact non-negative Jensen remap heat and free-surface relaxation heat
        // directly into the owning cell's enthalpy!
        let area_a = self.track_a.cell_contact_area_m2();
        let area_b = self.track_b.cell_contact_area_m2();
        let mut next_shear_a = self.shear_a.clone();
        let mut next_shear_b = self.shear_b.clone();
        let mut total_remap_heat = Dd::ZERO;
        let mut total_free_relax_heat = Dd::ZERO;

        project_side_shear(
            &self.shear_a,
            &subs_a,
            area_a,
            k_a,
            weights,
            self.interface.free_surface_shear,
            &mut next_shear_a,
            &mut cell_heat_a,
            &mut total_remap_heat,
            &mut total_free_relax_heat,
        )?;
        project_side_shear(
            &self.shear_b,
            &subs_b,
            area_b,
            k_b,
            weights,
            self.interface.free_surface_shear,
            &mut next_shear_b,
            &mut cell_heat_b,
            &mut total_remap_heat,
            &mut total_free_relax_heat,
        )?;

        // Build per-cell constant power rates [W] streamed into `fs-thermal::DepositionObserver`.
        let mut cell_powers_w: BTreeMap<CellId, f64> = BTreeMap::new();
        let mut deposited_heat_total = Dd::ZERO;
        for (ia, &q_dd) in cell_heat_a.iter().enumerate() {
            let q = q_dd.to_f64();
            if q != 0.0 {
                let watts = q / dt;
                if !watts.is_finite() {
                    return Err(FootprintTransportError::InvalidInput(
                        "non-finite cell heat rate on solid A",
                    ));
                }
                cell_powers_w.insert(self.cell_ids_a[ia], watts);
                deposited_heat_total = deposited_heat_total + q_dd;
            }
        }
        for (ib, &q_dd) in cell_heat_b.iter().enumerate() {
            let q = q_dd.to_f64();
            if q != 0.0 {
                let watts = q / dt;
                if !watts.is_finite() {
                    return Err(FootprintTransportError::InvalidInput(
                        "non-finite cell heat rate on solid B",
                    ));
                }
                cell_powers_w.insert(self.cell_ids_b[ib], watts);
                deposited_heat_total = deposited_heat_total + q_dd;
            }
        }

        let observer = FootprintHeatObserver {
            cell_powers_w,
            integrated_deposited_j: Dd::ZERO,
        };
        let (thermal_next, observer_done, thermal_audit) = thermal_patched.advance_observed(
            &observer,
            t_end,
            self.interface.thermal_step,
            &mut check,
        )?;

        // Compute post-step stored elastic energies on the candidate.
        let mut end_elastic_a = Dd::ZERO;
        for s in &next_shear_a {
            end_elastic_a = end_elastic_a + Dd::from_f64(s.stored_energy_j(area_a, k_a, weights));
        }
        let mut end_elastic_b = Dd::ZERO;
        for s in &next_shear_b {
            end_elastic_b = end_elastic_b + Dd::from_f64(s.stored_energy_j(area_b, k_b, weights));
        }
        let end_elastic_total = end_elastic_a + end_elastic_b;
        let delta_elastic = end_elastic_total - Dd::from_f64(start_elastic_total_j);

        let end_enthalpy_j = thermal_next.energy_j();
        let delta_enthalpy = Dd::from_f64(end_enthalpy_j) - Dd::from_f64(start_enthalpy_j);
        let deposited_j = observer_done.integrated_deposited_j.to_f64();
        let handoff_defect_j =
            (observer_done.integrated_deposited_j - deposited_heat_total).to_f64();
        let external_ambient_j =
            (Dd::from_f64(thermal_audit.external_heat_j) - observer_done.integrated_deposited_j)
                .to_f64();

        // Exact global First-Law combined energy check:
        // (Delta H + Delta E_el + D_num) == (W_mech + Q_ext_ambient).
        let lhs = delta_enthalpy + delta_elastic + total_num_diss;
        let rhs = total_work + Dd::from_f64(external_ambient_j);
        let combined_residual_j = (lhs - rhs).to_f64();

        // Scale-aware tolerance guard respecting declared combined_energy_tolerance_j.
        let energy_scale = start_enthalpy_j
            .abs()
            .max(end_enthalpy_j.abs())
            .max(total_work.to_f64().abs())
            .max(1.0);
        let effective_allowance = self
            .interface
            .combined_energy_tolerance_j
            .max(64.0 * f64::EPSILON * energy_scale);
        if !combined_residual_j.is_finite()
            || combined_residual_j.abs() > effective_allowance
            || !handoff_defect_j.is_finite()
            || handoff_defect_j.abs() > effective_allowance
        {
            return Err(FootprintTransportError::EnergyBalance {
                residual_j: if handoff_defect_j.abs() > combined_residual_j.abs() {
                    handoff_defect_j
                } else {
                    combined_residual_j
                },
                allowance_j: effective_allowance,
            });
        }

        // Commit accepted candidate transactionally.
        self.thermal = thermal_next;
        self.shear_a = next_shear_a;
        self.shear_b = next_shear_b;
        self.active_patches = new_patches;
        self.step_counter = next_step_num;
        self.cumulative_mechanical_work_j = self.cumulative_mechanical_work_j + total_work;
        self.cumulative_friction_heat_j = self.cumulative_friction_heat_j + total_friction_heat;
        self.cumulative_mismatch_heat_j = self.cumulative_mismatch_heat_j + total_mismatch_heat;
        self.cumulative_remap_heat_j = self.cumulative_remap_heat_j + total_remap_heat;
        self.cumulative_free_relax_heat_j =
            self.cumulative_free_relax_heat_j + total_free_relax_heat;
        self.cumulative_numerical_dissipation_j =
            self.cumulative_numerical_dissipation_j + total_num_diss;
        self.cumulative_external_ambient_heat_j =
            self.cumulative_external_ambient_heat_j + Dd::from_f64(external_ambient_j);

        Ok(FootprintStepReceipt {
            time_s: self.thermal.time_s(),
            dt_s: dt,
            active_overlap_count: overlap_summaries.len(),
            active_thermal_link_count: self.active_patches.len(),
            total_tangent_force_n: [total_force[0].to_f64(), total_force[1].to_f64()],
            mechanical_work_j: total_work.to_f64(),
            friction_heat_j: total_friction_heat.to_f64(),
            mismatch_heat_j: total_mismatch_heat.to_f64(),
            remap_heat_j: total_remap_heat.to_f64(),
            free_surface_relax_heat_j: total_free_relax_heat.to_f64(),
            numerical_dissipation_j: total_num_diss.to_f64(),
            deposited_interface_heat_j: deposited_j,
            external_ambient_heat_j: external_ambient_j,
            delta_enthalpy_j: delta_enthalpy.to_f64(),
            delta_elastic_energy_j: delta_elastic.to_f64(),
            elastic_energy_a_j: end_elastic_a.to_f64(),
            elastic_energy_b_j: end_elastic_b.to_f64(),
            thermal_audit,
            combined_energy_residual_j: combined_residual_j,
            overlaps: overlap_summaries,
        })
    }
}

/// Internal `fs-thermal::enthalpy::DepositionObserver` streaming exact per-cell
/// interface heat rates (`W`) into the explicit CFL-substepped enthalpy solver.
#[derive(Clone)]
struct FootprintHeatObserver {
    cell_powers_w: BTreeMap<CellId, f64>,
    integrated_deposited_j: Dd,
}

impl DepositionObserver for FootprintHeatObserver {
    type Error = DepositionError;

    fn visit_sources(
        &mut self,
        _thermal: &DepositionSimulation<'_>,
        emit: &mut dyn FnMut(CellId, f64) -> Result<(), DepositionError>,
        checkpoint: &mut dyn FnMut() -> Result<(), DepositionError>,
    ) -> Result<(), Self::Error> {
        for (idx, (&id, &watts)) in self.cell_powers_w.iter().enumerate() {
            if idx % 256 == 0 {
                checkpoint()?;
            }
            emit(id, watts)?;
        }
        Ok(())
    }

    fn event(
        &mut self,
        _event: &Event,
        _thermal: &DepositionSimulation<'_>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    fn step(
        &mut self,
        _start_s: f64,
        duration_s: f64,
        _old_temperatures_k: &BTreeMap<CellId, f64>,
        _thermal: &DepositionSimulation<'_>,
        _checkpoint: &mut dyn FnMut() -> Result<(), DepositionError>,
    ) -> Result<(), Self::Error> {
        for &watts in self.cell_powers_w.values() {
            self.integrated_deposited_j =
                self.integrated_deposited_j + Dd::from_f64(watts * duration_s);
        }
        Ok(())
    }
}

/// Exact world-interval image of one material cell (or periodic wrap image).
#[derive(Debug, Clone, Copy)]
struct ProjectedCellSlice {
    cell_index: usize,
    x_lo: f64,
    x_hi: f64,
    s_lo: f64,
    s_hi: f64,
}

/// Project all material cells of `track` that intersect world window `[win_lo, win_hi]`
/// into exact `(x_lo, x_hi, s_lo, s_hi)` slices, handling `TrackTopology::PeriodicLoop`
/// wrap-arounds seamlessly across any number of revolutions.
fn project_track_cells_to_window(
    track: &MaterialTrackSpec,
    station: MaterialVelocityStationMap,
    win_lo: f64,
    win_hi: f64,
) -> Vec<ProjectedCellSlice> {
    let n = track.cell_count;
    let ds = track.cell_length_m();
    let span = station.world_span_m(track.length_m);
    let x0 = station.world_x_m(0.0);

    let (k_start, k_end) = match track.topology {
        TrackTopology::Open => (0_i64, 0_i64),
        TrackTopology::PeriodicLoop => {
            let k_lo = ((win_lo - x0) / span).floor() as i64 - 1;
            let k_hi = ((win_hi - x0) / span).ceil() as i64 + 1;
            (k_lo, k_hi)
        }
    };

    let mut out = Vec::new();
    for k in k_start..=k_end {
        let shift = (k as f64) * span;
        for i in 0..n {
            let s_lo = (i as f64) * ds;
            let s_hi = ((i + 1) as f64) * ds;
            let cx_lo = station.world_x_m(s_lo) + shift;
            let cx_hi = station.world_x_m(s_hi) + shift;
            let lo = cx_lo.max(win_lo);
            let hi = cx_hi.min(win_hi);
            if hi - lo <= MIN_OVERLAP_LENGTH_M {
                continue;
            }
            let inv_dx = 1.0 / (cx_hi - cx_lo);
            let f_lo = ((lo - cx_lo) * inv_dx).clamp(0.0, 1.0);
            let f_hi = ((hi - cx_lo) * inv_dx).clamp(0.0, 1.0);
            out.push(ProjectedCellSlice {
                cell_index: i,
                x_lo: lo,
                x_hi: hi,
                s_lo: s_lo + f_lo * (s_hi - s_lo),
                s_hi: s_lo + f_hi * (s_hi - s_lo),
            });
        }
    }
    out
}

/// Project sub-overlap updated shear states and uncovered free-surface shear back
/// onto each material cell via exact area-weighted averaging, depositing the exact
/// non-negative convex Jensen variance (`Q_remap >= 0`) and any free-surface
/// relaxation energy (`Q_free_relax >= 0`) directly into the cell's heat accumulator.
#[allow(clippy::too_many_arguments)]
fn project_side_shear(
    old_shear: &[MaterialCellShear],
    subs: &[Vec<(f64, [[f64; 2]; 2], [bool; 2])>],
    cell_area_m2: f64,
    side_stiffness_n_per_m3: f64,
    weights: [f64; 2],
    free_policy: FreeSurfaceShearPolicy,
    next_shear: &mut [MaterialCellShear],
    cell_heat: &mut [Dd],
    total_remap_heat: &mut Dd,
    total_free_relax_heat: &mut Dd,
) -> Result<(), FootprintTransportError> {
    for i in 0..old_shear.len() {
        let pieces = &subs[i];
        let mut covered_area = 0.0_f64;
        for &(a, _, _) in pieces {
            covered_area += a;
        }
        // Guard against tiny floating-point overshoot beyond cell_area_m2.
        if covered_area > cell_area_m2 * (1.0 + 1.0e-11) {
            return Err(FootprintTransportError::InvalidInput(
                "overlap sub-patches exceeded material cell area",
            ));
        }
        let free_area = (cell_area_m2 - covered_area).max(0.0);

        let old_u = old_shear[i].region_shear_m;
        let old_slide = old_shear[i].sliding_regions;

        // Handle uncovered free-surface material according to caller policy.
        let (free_u, free_slide, q_free_j) = match free_policy {
            FreeSurfaceShearPolicy::Retain => (old_u, old_slide, 0.0_f64),
            FreeSurfaceShearPolicy::RelaxToEnthalpy => {
                let q = if free_area > 0.0 {
                    old_shear[i].stored_energy_j(free_area, side_stiffness_n_per_m3, weights)
                } else {
                    0.0
                };
                ([[0.0; 2]; 2], [false; 2], q)
            }
        };

        if q_free_j > 0.0 {
            cell_heat[i] = cell_heat[i] + Dd::from_f64(q_free_j);
            *total_free_relax_heat = *total_free_relax_heat + Dd::from_f64(q_free_j);
        }

        if pieces.is_empty() {
            next_shear[i] = MaterialCellShear {
                region_shear_m: free_u,
                sliding_regions: free_slide,
            };
            continue;
        }

        // Compute area-weighted mean shear across covered pieces + free remainder.
        let total_area = (covered_area + free_area).max(cell_area_m2);
        let mut mean_u = [[0.0_f64; 2]; 2];
        let mut any_slide = [false; 2];
        for r in 0..2 {
            let mut sum0 = free_area * free_u[r][0];
            let mut sum1 = free_area * free_u[r][1];
            if free_area > 0.0 && free_slide[r] {
                any_slide[r] = true;
            }
            for &(a, u_sub, s_sub) in pieces {
                sum0 += a * u_sub[r][0];
                sum1 += a * u_sub[r][1];
                if s_sub[r] {
                    any_slide[r] = true;
                }
            }
            mean_u[r][0] = sum0 / total_area;
            mean_u[r][1] = sum1 / total_area;
        }

        // Exact non-negative Jensen variance:
        // Q_remap = sum_r 0.5 * k_side * w_r * (A_free * ||u_free - mean||^2 + sum_p A_p * ||u_p - mean||^2) >= 0.
        let mut q_remap_j = 0.0_f64;
        for r in 0..2 {
            let mut var = 0.0_f64;
            if free_area > 0.0 {
                let d0 = free_u[r][0] - mean_u[r][0];
                let d1 = free_u[r][1] - mean_u[r][1];
                var += free_area * (d0 * d0 + d1 * d1);
            }
            for &(a, u_sub, _) in pieces {
                let d0 = u_sub[r][0] - mean_u[r][0];
                let d1 = u_sub[r][1] - mean_u[r][1];
                var += a * (d0 * d0 + d1 * d1);
            }
            q_remap_j += 0.5 * side_stiffness_n_per_m3 * weights[r] * var;
        }

        if q_remap_j > 0.0 {
            cell_heat[i] = cell_heat[i] + Dd::from_f64(q_remap_j);
            *total_remap_heat = *total_remap_heat + Dd::from_f64(q_remap_j);
        }

        next_shear[i] = MaterialCellShear {
            region_shear_m: mean_u,
            sliding_regions: any_slide,
        };
    }
    Ok(())
}

/// Append cell birth events for one solid track at `t = 0`.
fn append_track_births(
    track: &MaterialTrackSpec,
    base_id: u64,
    cell_ids: &mut Vec<CellId>,
    schedule: &mut Vec<TimedEvent>,
) -> Result<(), FootprintTransportError> {
    let ds = track.cell_length_m();
    let w = track.width_m;
    let d = track.thickness_m;
    let vol = ds * w * d;
    let mass = track.density_kg_m3 * vol;
    let contact_face_area = w * ds;
    let cross_section_area = w * d;
    let lateral_face_area = d * ds;
    // Exact 6-face geometric surface area of the rectangular prism (ds x w x d):
    // top contact face + bottom back face + 2 longitudinal neighbor interfaces + 2 lateral sides.
    // Keeps exposed exterior area strictly positive even at 100% top-face contact coverage
    // and avoids IEEE-754 rounding underflow against `fs_thermal::enthalpy`'s nonnegativity check.
    let total_surface_area = 2.0 * (contact_face_area + cross_section_area + lateral_face_area);
    let body_id = match track.side {
        SolidSide::A => 1,
        SolidSide::B => 2,
    };
    let z_offset = match track.side {
        SolidSide::A => 0.5 * d,
        SolidSide::B => -0.5 * d,
    };

    for i in 0..track.cell_count {
        let id = CellId(base_id + (i as u64));
        cell_ids.push(id);
        let s0 = (i as f64) * ds;
        let s1 = ((i + 1) as f64) * ds;
        let cell = DepositedCell {
            id,
            segment_id: body_id,
            body_id,
            material_id: track.material_id,
            mass_kg: mass,
            specific_h_j_kg: track.initial_specific_h_j_kg,
            geometry: CellGeometry {
                start_m: [s0, 0.0, z_offset],
                end_m: [s1, 0.0, z_offset],
                volume_m3: vol,
                surface_area_m2: total_surface_area,
            },
            boundary: Boundary {
                ambient_k: track.ambient_k,
                htc_w_m2_k: track.ambient_htc_w_m2_k,
                reservoir: None,
                source_w: 0.0,
            },
        };
        schedule.push(TimedEvent {
            time_s: 0.0,
            event: Event::Birth(cell),
        });
    }
    Ok(())
}

/// Append internal longitudinal conduction links between adjacent material cells.
fn append_internal_links(
    track: &MaterialTrackSpec,
    cell_ids: &[CellId],
    next_link_id: &mut u64,
    schedule: &mut Vec<TimedEvent>,
) -> Result<(), FootprintTransportError> {
    let n = cell_ids.len();
    if n < 2 {
        return Ok(());
    }
    let ds = track.cell_length_m();
    let cross_section_area = track.width_m * track.thickness_m;
    let g_long = series_conductance_w_k(
        cross_section_area,
        [0.5 * ds, 0.5 * ds],
        [track.conductivity_w_m_k, track.conductivity_w_m_k],
    )?;

    for i in 0..(n - 1) {
        let link = ThermalLink {
            id: *next_link_id,
            a: cell_ids[i],
            b: cell_ids[i + 1],
            area_m2: cross_section_area,
            conductance_w_k: g_long,
        };
        *next_link_id += 1;
        schedule.push(TimedEvent {
            time_s: 0.0,
            event: Event::Contact(link),
        });
    }

    if track.topology == TrackTopology::PeriodicLoop && n >= 3 {
        let link = ThermalLink {
            id: *next_link_id,
            a: cell_ids[n - 1],
            b: cell_ids[0],
            area_m2: cross_section_area,
            conductance_w_k: g_long,
        };
        *next_link_id += 1;
        schedule.push(TimedEvent {
            time_s: 0.0,
            event: Event::Contact(link),
        });
    }
    Ok(())
}

/// Validate that all footprint segments are individually valid, have unique IDs,
/// and do not overlap in world space.
fn validate_disjoint_segments(
    segments: &[ContactFootprintSegment],
) -> Result<(), FootprintTransportError> {
    for seg in segments {
        seg.validate()?;
    }
    let mut ordered: Vec<ContactFootprintSegment> = segments.to_vec();
    ordered.sort_by(|a, b| {
        a.x_min_m
            .total_cmp(&b.x_min_m)
            .then_with(|| a.segment_id.cmp(&b.segment_id))
    });
    for i in 0..ordered.len() {
        for j in (i + 1)..ordered.len() {
            if ordered[i].segment_id == ordered[j].segment_id {
                return Err(FootprintTransportError::InvalidInput(
                    "duplicate footprint segment_id",
                ));
            }
        }
        if i + 1 < ordered.len() && ordered[i + 1].x_min_m < ordered[i].x_max_m - MIN_OVERLAP_LENGTH_M {
            return Err(FootprintTransportError::InvalidInput(
                "footprint segments must be disjoint",
            ));
        }
    }
    Ok(())
}

/// Analytic 1-D moving-band Gaussian/advection-diffusion helper for independent
/// verification of translating heat sources on a periodic insulated ring:
/// evaluates the exact Fourier-series solution for a band heat source of width
/// `band_width_m` translating at speed `speed_mps` over a periodic ring of
/// length `ring_length_m`, volumetric heat capacity `rho_c_j_m3_k`, thermal
/// diffusivity `alpha_m2_s`, thickness `thickness_m`, and total input power
/// `power_w` at time `time_s`.
///
/// Uses deterministic `fs_math::det` math only (zero platform libm).
#[must_use]
pub fn periodic_moving_band_analytic_temp_rise_k(
    x_m: f64,
    time_s: f64,
    ring_length_m: f64,
    band_center_0_m: f64,
    band_width_m: f64,
    speed_mps: f64,
    power_w: f64,
    rho_c_j_m3_k: f64,
    alpha_m2_s: f64,
    width_m: f64,
    thickness_m: f64,
    harmonics: usize,
) -> f64 {
    let total_heat_capacity = rho_c_j_m3_k * ring_length_m * width_m * thickness_m;
    let mean_rise = (power_w * time_s) / total_heat_capacity;
    let mut sum = mean_rise;
    let two_pi = 2.0 * core::f64::consts::PI;

    // Exact closed-form integral of each spatial Fourier mode m >= 1:
    // dT_m/dt + lambda_m T_m = S_m exp(-i k_m (x_0 + v t)), lambda_m = alpha k_m^2,
    // S_m = (P / C_tot) * sinc(k_m * band_width / 2).
    for m in 1..=harmonics {
        let km = two_pi * (m as f64) / ring_length_m;
        let half_arg = 0.5 * km * band_width_m;
        let sinc = if half_arg.abs() < 1.0e-12 {
            1.0
        } else {
            det::sin(half_arg) / half_arg
        };
        let amp = (power_w / total_heat_capacity) * sinc;
        let lambda = alpha_m2_s * km * km;
        let omega = km * speed_mps;
        let denom = lambda * lambda + omega * omega;
        if denom <= 0.0 {
            continue;
        }
        let decay = det::exp(-lambda * time_s);
        let phase_now = km * (x_m - (band_center_0_m + speed_mps * time_s));
        let phase_0 = km * (x_m - band_center_0_m);
        // Real part of 2 * amp * (exp(i phase_now) - decay * exp(i phase_0)) / (lambda - i omega)
        let cos_now = det::cos(phase_now);
        let sin_now = det::sin(phase_now);
        let cos_0 = det::cos(phase_0);
        let sin_0 = det::sin(phase_0);
        let re_num = cos_now - decay * cos_0;
        let im_num = sin_now - decay * sin_0;
        // Re((re + i im) * (lambda + i omega)) = lambda * re - omega * im
        let mode = 2.0 * amp * (lambda * re_num - omega * im_num) / denom;
        sum += mode;
    }
    sum
}

#[inline]
fn check_finite(field: &'static str, v: f64) -> Result<(), FootprintTransportError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(FootprintTransportError::InvalidInput(field))
    }
}

#[inline]
fn check_positive(field: &'static str, v: f64) -> Result<(), FootprintTransportError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(FootprintTransportError::InvalidInput(field))
    }
}

#[inline]
fn check_nonnegative(field: &'static str, v: f64) -> Result<(), FootprintTransportError> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(FootprintTransportError::InvalidInput(field))
    }
}

#[inline]
fn check_unit_open(field: &'static str, v: f64) -> Result<(), FootprintTransportError> {
    if v.is_finite() && v > 0.0 && v < 1.0 {
        Ok(())
    } else {
        Err(FootprintTransportError::InvalidInput(field))
    }
}
