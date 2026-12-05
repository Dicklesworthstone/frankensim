//! Frozen `fs-ports::Component` v1 adapter for 2-D D2Q9 incompressible channel
//! fluid-structure interaction (`ChannelFsi2d`).
//!
//! Wraps [`super::Grid`]'s Noble-Torczynski partial-saturation collision
//! (`collide_into_with_partial_saturation`), halfway bounce-back streaming,
//! and regularized velocity-inlet / pressure-outlet boundaries behind
//! [`fs_ports::Component`] and [`fs_ports::PortTangent`].
//!
//! # Physics & Scope
//!
//! - 2-D incompressible isothermal laminar channel flow (`Re` laminar,
//!   low-Mach `|u_lu| < 0.15`, `tau in [0.505, 2.0]`) with parabolic Poiseuille
//!   inlet velocity profile `u(y) = 6 U_bar (y/H)(1 - y/H)` and constant
//!   density/pressure outlet (`rho_lu = 1.0`).
//! - Optional rigid immersed circular cylinder rasterized analytically with
//!   [`super::moving_disk::disk_cell_fraction`] and optional trailing elastic
//!   cantilever flag with smooth cubic Euler-Bernoulli mode shape
//!   `phi(s) = 0.5 * s^2 * (3 - s)` (`s in [0, 1]`).
//! - Bidirectional mechanical coupling on port `"structure"` (`FlowIn`:
//!   generalized tip velocity `v_tip` `[m/s]`; `EffortOut`: reaction force
//!   `-F_fluid_on_flag` `[N]`), hydraulic pumping port `"channel_pump"`
//!   (`FlowIn`: volumetric flux `Q_in = U_bar * H * W_z` `[m^3/s]`; `EffortOut`:
//!   measured lattice pressure drop `p_in - p_out` `[Pa]`), and thermal
//!   viscous-dissipation port `"heat"` (`EffortIn`: fluid temperature `T` `[K]`;
//!   `FlowOut`: `-P_visc` `[W]`, `entropy_generated = dissipated / T >= 0`).
//!
//! # No-Claim Boundary
//!
//! Single-mode transverse flag kinematics (no large-rotation geometrically
//! exact shell remeshing), low-Mach isothermal Newtonian laminar flow
//! (`|u_lu| < 0.15`), and no turbulent wall model or cavitation.

use std::cell::RefCell;
use std::fmt;
use std::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{
    Class, Component, PortLayout, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};
use fs_qty::Dims;

use super::moving_disk::disk_cell_fraction;
use super::{Cell, CollisionModel2, Grid, PartialSaturationCell2, shear_rate};
use crate::{CS2, E, Q, equilibrium};

/// Maximum admitted lattice velocity magnitude (`Ma = 0.15 * sqrt(3) ~ 0.26`).
pub const MAX_LBM_SPEED_LU: f64 = 0.15;

/// Minimum admitted BGK relaxation time `tau` for laminar stability.
pub const MIN_LBM_TAU: f64 = 0.505;

/// Maximum admitted BGK relaxation time `tau`.
pub const MAX_LBM_TAU: f64 = 2.0;

/// Maximum substeps allowed in a single macro step to guard runaway budgets.
const MAX_SUBSTEPS_PER_STEP: usize = 50_000;

/// Codec version tag for [`ChannelFsi2dState`].
const STATE_CODEC_TAG: u64 = 0x4653_4653_4932_0001;

/// Number of read-only scalar probe outputs appended after the 3 power ports.
const FSI_PROBE_COUNT: usize = 4;

const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const VELOCITY_DIMS: Dims = Dims([1, 0, -1, 0, 0, 0]);
const FORCE_DIMS: Dims = Dims([1, 1, -2, 0, 0, 0]);

/// Typed refusal returned by [`ChannelFsi2d`].
#[derive(Debug, Clone, PartialEq)]
pub enum ChannelFsiError {
    /// An input, parameter, or geometric dimension failed admission.
    InvalidInput {
        /// Offending parameter or port name.
        field: &'static str,
        /// Actionable refusal reason.
        reason: String,
    },
    /// Lattice speed exceeded the low-Mach D2Q9 admission envelope.
    MachLimitExceeded {
        /// Offending velocity source (`inlet` or `structure`).
        source: &'static str,
        /// Observed lattice speed magnitude.
        speed_lu: f64,
        /// Maximum admitted lattice speed magnitude.
        max_speed_lu: f64,
    },
    /// Elastic flag deflection contacted or crossed a channel wall halo.
    FlagWallContact {
        /// Tip displacement `[m]`.
        displacement_m: f64,
        /// Available clearance `[m]`.
        clearance_m: f64,
    },
    /// State length mismatch or non-finite population.
    StateMismatch {
        /// Expected cell count.
        expected_cells: usize,
        /// Actual cell count.
        actual_cells: usize,
    },
    /// Non-finite fluid population emerged during a lattice tick.
    NonFiniteFluid {
        /// Substep index where instability occurred.
        substep: usize,
    },
    /// Cancellation requested through `Cx`.
    Cancelled,
}

impl fmt::Display for ChannelFsiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { field, reason } => {
                write!(f, "channel-fsi invalid `{field}`: {reason}")
            }
            Self::MachLimitExceeded {
                source,
                speed_lu,
                max_speed_lu,
            } => write!(
                f,
                "channel-fsi low-Mach limit exceeded on `{source}`: |u_lu| = {speed_lu:.4} >= {max_speed_lu:.4}"
            ),
            Self::FlagWallContact {
                displacement_m,
                clearance_m,
            } => write!(
                f,
                "channel-fsi flag displacement {displacement_m:.6} m exceeds channel wall clearance {clearance_m:.6} m"
            ),
            Self::StateMismatch {
                expected_cells,
                actual_cells,
            } => write!(
                f,
                "channel-fsi state cell count mismatch: expected {expected_cells}, got {actual_cells}"
            ),
            Self::NonFiniteFluid { substep } => {
                write!(f, "channel-fsi non-finite population at substep {substep}")
            }
            Self::Cancelled => write!(f, "channel-fsi cancelled via Cx"),
        }
    }
}

impl std::error::Error for ChannelFsiError {}

/// Optional rigid circular obstacle inside the 2-D channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylinderObstacle2d {
    /// Center x-coordinate `[m]` measured from channel inlet `x = 0`.
    pub center_x_m: f64,
    /// Center y-coordinate `[m]` measured from bottom channel wall `y = 0`.
    pub center_y_m: f64,
    /// Cylinder radius `[m]`.
    pub radius_m: f64,
}

/// Optional deformable cantilever flag coupled to the `"structure"` port.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticFlag2d {
    /// Attachment x-coordinate `[m]` (for Turek-Hron: `center_x + radius`).
    pub root_x_m: f64,
    /// Neutral centerline y-coordinate `[m]` (for Turek-Hron: `center_y`).
    pub center_y_m: f64,
    /// Flag length `[m]`.
    pub length_m: f64,
    /// Flag thickness `[m]`.
    pub thickness_m: f64,
}

/// Construction specification for [`ChannelFsi2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelFsiSpec {
    /// Channel streamwise length `L` `[m]`.
    pub length_m: f64,
    /// Channel height `H` `[m]` (distance between halfway bounce-back walls).
    pub height_m: f64,
    /// Out-of-plane span width `W_z` `[m]` for SI force/power conversion.
    pub span_width_m: f64,
    /// Number of interior fluid cells across channel height (`>= 6`).
    pub ny_fluid: usize,
    /// Fluid mass density `rho` `[kg/m^3]`.
    pub fluid_density_kg_m3: f64,
    /// Fluid kinematic viscosity `nu` `[m^2/s]`.
    pub fluid_kinematic_viscosity_m2_s: f64,
    /// BGK relaxation time `tau` in `[MIN_LBM_TAU, MAX_LBM_TAU]`.
    pub tau: f64,
    /// Optional rigid immersed circular cylinder.
    pub cylinder: Option<CylinderObstacle2d>,
    /// Optional deformable trailing cantilever flag.
    pub flag: Option<ElasticFlag2d>,
}

/// Full Markov state of [`ChannelFsi2d`]: D2Q9 populations plus flag tip deflection.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelFsi2dState {
    /// Row-major D2Q9 populations (`nx * ny` entries).
    pub f: Vec<[f64; Q]>,
    /// Transverse tip displacement of the immersed flag `[m]`.
    pub flag_displacement_m: f64,
}

impl ChannelFsi2dState {
    fn validate(&self, expected_cells: usize) -> Result<(), ChannelFsiError> {
        if self.f.len() != expected_cells {
            return Err(ChannelFsiError::StateMismatch {
                expected_cells,
                actual_cells: self.f.len(),
            });
        }
        if !self.flag_displacement_m.is_finite() {
            return Err(ChannelFsiError::InvalidInput {
                field: "flag_displacement_m",
                reason: "must be finite".into(),
            });
        }
        for (i, cell) in self.f.iter().enumerate() {
            if !cell.iter().all(|v| v.is_finite()) {
                return Err(ChannelFsiError::InvalidInput {
                    field: "state.f",
                    reason: format!("non-finite population at cell {i}"),
                });
            }
        }
        Ok(())
    }
}

/// Reusable per-step workspace for [`ChannelFsi2d`] so warm accepted steps and
/// `PortTangent` evaluations perform zero heap allocations.
#[derive(Debug, Clone)]
struct ChannelFsiScratch {
    inlet_profile_lu: Vec<[f64; 2]>,
    cells: Vec<PartialSaturationCell2>,
    flag_weights: Vec<(usize, f64)>,
    pre_py: Vec<f64>,
    grid: Grid,
    post: Vec<[f64; Q]>,
    proposal: Vec<[f64; Q]>,
    f_before: Vec<[f64; Q]>,
}

/// 2-D D2Q9 incompressible channel fluid-structure interaction [`Component`].
#[derive(Debug, Clone)]
pub struct ChannelFsi2d {
    spec: ChannelFsiSpec,
    nx: usize,
    ny: usize,
    dx_m: f64,
    dt_lbm_s: f64,
    velocity_scale_m_s: f64,
    pressure_scale_pa: f64,
    force_scale_n: f64,
    energy_scale_j: f64,
    dissipation_scale_j: f64,
    cyl_fractions: Vec<f64>,
    ports: Vec<PortSpec>,
    layout: PortLayout,
    scratch: RefCell<ChannelFsiScratch>,
}

impl ChannelFsi2d {
    /// Validate geometry, fluid properties, and relaxation time, and build a
    /// deterministic [`ChannelFsi2d`] component.
    pub fn new(spec: ChannelFsiSpec) -> Result<Self, ChannelFsiError> {
        finite_positive("length_m", spec.length_m)?;
        finite_positive("height_m", spec.height_m)?;
        finite_positive("span_width_m", spec.span_width_m)?;
        finite_positive("fluid_density_kg_m3", spec.fluid_density_kg_m3)?;
        finite_positive(
            "fluid_kinematic_viscosity_m2_s",
            spec.fluid_kinematic_viscosity_m2_s,
        )?;
        if !spec.tau.is_finite() || !(MIN_LBM_TAU..=MAX_LBM_TAU).contains(&spec.tau) {
            return Err(ChannelFsiError::InvalidInput {
                field: "tau",
                reason: format!(
                    "must be finite and in [{MIN_LBM_TAU}, {MAX_LBM_TAU}], got {}",
                    spec.tau
                ),
            });
        }
        if spec.ny_fluid < 6 {
            return Err(ChannelFsiError::InvalidInput {
                field: "ny_fluid",
                reason: format!("requires at least 6 fluid rows across height, got {}", spec.ny_fluid),
            });
        }
        let dx_m = spec.height_m / (spec.ny_fluid as f64);
        let nx = (spec.length_m / dx_m).round().max(1.0) as usize;
        if nx < 12 {
            return Err(ChannelFsiError::InvalidInput {
                field: "length_m",
                reason: format!("resolved streamwise cells nx={nx} < 12"),
            });
        }
        let ny = spec.ny_fluid + 2;

        if let Some(cyl) = spec.cylinder {
            finite_positive("cylinder.radius_m", cyl.radius_m)?;
            if !cyl.center_x_m.is_finite() || !cyl.center_y_m.is_finite() {
                return Err(ChannelFsiError::InvalidInput {
                    field: "cylinder.center",
                    reason: "must be finite".into(),
                });
            }
            if cyl.center_x_m - cyl.radius_m <= dx_m
                || cyl.center_x_m + cyl.radius_m >= (nx as f64 - 1.0) * dx_m
                || cyl.center_y_m - cyl.radius_m <= 0.5 * dx_m
                || cyl.center_y_m + cyl.radius_m >= spec.height_m - 0.5 * dx_m
            {
                return Err(ChannelFsiError::InvalidInput {
                    field: "cylinder",
                    reason: "cylinder must remain strictly inside channel fluid interior with 1-cell halo".into(),
                });
            }
        }
        if let Some(flag) = spec.flag {
            finite_positive("flag.length_m", flag.length_m)?;
            finite_positive("flag.thickness_m", flag.thickness_m)?;
            if !flag.root_x_m.is_finite() || !flag.center_y_m.is_finite() {
                return Err(ChannelFsiError::InvalidInput {
                    field: "flag.root",
                    reason: "must be finite".into(),
                });
            }
            if flag.root_x_m <= dx_m
                || flag.root_x_m + flag.length_m >= (nx as f64 - 1.0) * dx_m
                || flag.center_y_m - 0.5 * flag.thickness_m <= 0.5 * dx_m
                || flag.center_y_m + 0.5 * flag.thickness_m >= spec.height_m - 0.5 * dx_m
            {
                return Err(ChannelFsiError::InvalidInput {
                    field: "flag",
                    reason: "flag must remain strictly inside channel fluid interior".into(),
                });
            }
        }

        let nu_lu = (spec.tau - 0.5) / 3.0;
        let dt_lbm_s = nu_lu * dx_m * dx_m / spec.fluid_kinematic_viscosity_m2_s;
        let velocity_scale_m_s = dx_m / dt_lbm_s;
        let pressure_scale_pa = spec.fluid_density_kg_m3 * velocity_scale_m_s * velocity_scale_m_s;
        let cell_mass_kg = spec.fluid_density_kg_m3 * dx_m * dx_m * spec.span_width_m;
        let force_scale_n = cell_mass_kg * velocity_scale_m_s / dt_lbm_s;
        let energy_scale_j = cell_mass_kg * velocity_scale_m_s * velocity_scale_m_s;
        let dissipation_scale_j = spec.fluid_density_kg_m3
            * spec.fluid_kinematic_viscosity_m2_s
            * dx_m
            * dx_m
            * spec.span_width_m
            / dt_lbm_s;

        // Precompute exact analytical circle-square solid fractions for the rigid cylinder.
        let count = nx * ny;
        let mut cyl_fractions = vec![0.0_f64; count];
        if let Some(cyl) = spec.cylinder {
            let r_lu = cyl.radius_m / dx_m;
            for iy in 1..(ny - 1) {
                let y_c = (iy as f64 - 0.5) * dx_m;
                let dy_lu = (y_c - cyl.center_y_m) / dx_m;
                for ix in 1..(nx - 1) {
                    let x_c = (ix as f64 + 0.5) * dx_m;
                    let dx_lu = (x_c - cyl.center_x_m) / dx_m;
                    let frac = disk_cell_fraction(r_lu, [dx_lu, dy_lu]);
                    if frac > 0.0 {
                        cyl_fractions[iy * nx + ix] = frac.clamp(0.0, 1.0);
                    }
                }
            }
        }

        let ports = vec![
            PortSpec::power(
                StableId::new("structure").expect("valid port id"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .expect("structure port"),
            PortSpec::power(
                StableId::new("channel_pump").expect("valid port id"),
                PortKind::FluidPressureFlux,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .expect("channel_pump port"),
            PortSpec::heat(
                StableId::new("heat").expect("valid port id"),
                PortRole::EffortIn,
            )
            .expect("heat port"),
            PortSpec::signal_out_with_dims(
                StableId::new("flag_lift_n").expect("valid port id"),
                NonZeroUsize::MIN,
                FORCE_DIMS,
            ),
            PortSpec::signal_out_with_dims(
                StableId::new("flag_drag_n").expect("valid port id"),
                NonZeroUsize::MIN,
                FORCE_DIMS,
            ),
            PortSpec::signal_out_with_dims(
                StableId::new("flag_tip_y_m").expect("valid port id"),
                NonZeroUsize::MIN,
                LENGTH_DIMS,
            ),
            PortSpec::signal_out_with_dims(
                StableId::new("max_speed_m_s").expect("valid port id"),
                NonZeroUsize::MIN,
                VELOCITY_DIMS,
            ),
        ];
        let layout = PortLayout::new(&ports).expect("valid ChannelFsi2d port layout");

        let mut flags = vec![Cell::Fluid; count];
        for ix in 0..nx {
            flags[ix] = Cell::Wall;
            flags[(ny - 1) * nx + ix] = Cell::Wall;
        }
        let grid = Grid {
            nx,
            ny,
            periodic_x: false,
            periodic_y: false,
            flags,
            tau: vec![spec.tau; count],
            collision: CollisionModel2::Bgk,
            g: [0.0, 0.0],
            fext: vec![[0.0, 0.0]; count],
            f: vec![[0.0; Q]; count],
            central_moment_bulk_tau: None,
        };
        let scratch = RefCell::new(ChannelFsiScratch {
            inlet_profile_lu: vec![[0.0_f64; 2]; ny],
            cells: vec![PartialSaturationCell2::default(); count],
            flag_weights: Vec::with_capacity(count),
            pre_py: Vec::with_capacity(count),
            grid,
            post: Vec::with_capacity(count + 2 * ny),
            proposal: Vec::with_capacity(count),
            f_before: vec![[0.0; Q]; count],
        });

        Ok(Self {
            spec,
            nx,
            ny,
            dx_m,
            dt_lbm_s,
            velocity_scale_m_s,
            pressure_scale_pa,
            force_scale_n,
            energy_scale_j,
            dissipation_scale_j,
            cyl_fractions,
            ports,
            layout,
            scratch,
        })
    }

    /// Resolved lattice dimensions `(nx, ny)` including the two channel wall rows.
    #[must_use]
    pub const fn grid_dims(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    /// Physical lattice spacing `dx` `[m]`.
    #[must_use]
    pub const fn dx_m(&self) -> f64 {
        self.dx_m
    }

    /// Physical duration of one lattice tick `dt_lbm` `[s]`.
    #[must_use]
    pub const fn dt_lbm_s(&self) -> f64 {
        self.dt_lbm_s
    }

    /// Specification used to build this component.
    #[must_use]
    pub const fn spec(&self) -> &ChannelFsiSpec {
        &self.spec
    }

    /// Build a quiescent rest state (`rho = 1`, `u = 0`, `flag_displacement = 0`).
    #[must_use]
    pub fn rest_state(&self) -> ChannelFsi2dState {
        let eq = equilibrium(1.0, 0.0, 0.0);
        ChannelFsi2dState {
            f: vec![eq; self.nx * self.ny],
            flag_displacement_m: 0.0,
        }
    }

    /// Build a state initialized to the analytical laminar Poiseuille velocity
    /// profile for mean channel velocity `u_bar_m_s` `[m/s]`.
    pub fn poiseuille_state(&self, u_bar_m_s: f64) -> Result<ChannelFsi2dState, ChannelFsiError> {
        if !u_bar_m_s.is_finite() || u_bar_m_s < 0.0 {
            return Err(ChannelFsiError::InvalidInput {
                field: "u_bar_m_s",
                reason: format!("must be finite and >= 0, got {u_bar_m_s}"),
            });
        }
        let u_max_lu = 1.5 * u_bar_m_s / self.velocity_scale_m_s;
        if u_max_lu >= MAX_LBM_SPEED_LU {
            return Err(ChannelFsiError::MachLimitExceeded {
                source: "inlet",
                speed_lu: u_max_lu,
                max_speed_lu: MAX_LBM_SPEED_LU,
            });
        }
        let mut f = vec![equilibrium(1.0, 0.0, 0.0); self.nx * self.ny];
        let u_bar_lu = u_bar_m_s / self.velocity_scale_m_s;
        let nf = self.spec.ny_fluid as f64;
        for iy in 1..(self.ny - 1) {
            let eta = (iy as f64 - 0.5) / nf;
            let ux = 6.0 * u_bar_lu * eta * (1.0 - eta);
            let eq = equilibrium(1.0, ux, 0.0);
            for ix in 0..self.nx {
                f[iy * self.nx + ix] = eq;
            }
        }
        Ok(ChannelFsi2dState {
            f,
            flag_displacement_m: 0.0,
        })
    }

    /// Sample physical streamwise velocity `u_x(x_ix, y)` `[m/s]` along column
    /// `ix` across the `ny_fluid` interior rows (`iy = 1..=ny_fluid`).
    #[must_use]
    pub fn column_velocity_x_m_s(&self, state: &ChannelFsi2dState, ix: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.spec.ny_fluid);
        for iy in 1..(self.ny - 1) {
            let cell = &state.f[iy * self.nx + ix];
            let mut rho = 0.0;
            let mut px = 0.0;
            for q in 0..Q {
                rho += cell[q];
                px += f64::from(E[q].0) * cell[q];
            }
            out.push((px / rho) * self.velocity_scale_m_s);
        }
        out
    }

    fn validate_flag_clearance(
        &self,
        flag_disp_m: f64,
        v_tip_m_s: f64,
    ) -> Result<f64, ChannelFsiError> {
        let v_tip_lu = v_tip_m_s / self.velocity_scale_m_s;
        if !v_tip_lu.is_finite() || v_tip_lu.abs() >= MAX_LBM_SPEED_LU {
            return Err(ChannelFsiError::MachLimitExceeded {
                source: "structure",
                speed_lu: v_tip_lu.abs(),
                max_speed_lu: MAX_LBM_SPEED_LU,
            });
        }
        if let Some(flag) = self.spec.flag {
            let half_h = 0.5 * flag.thickness_m;
            let min_y = flag.center_y_m + flag_disp_m.min(0.0) - half_h;
            let max_y = flag.center_y_m + flag_disp_m.max(0.0) + half_h;
            let margin = 0.5 * self.dx_m;
            if min_y <= margin {
                return Err(ChannelFsiError::FlagWallContact {
                    displacement_m: flag_disp_m,
                    clearance_m: flag.center_y_m - half_h - margin,
                });
            }
            if max_y >= self.spec.height_m - margin {
                return Err(ChannelFsiError::FlagWallContact {
                    displacement_m: flag_disp_m,
                    clearance_m: self.spec.height_m - flag.center_y_m - half_h - margin,
                });
            }
        }
        Ok(v_tip_lu)
    }

    fn rasterize_solid_cells_into(
        &self,
        flag_disp_m: f64,
        v_tip_m_s: f64,
        cells: &mut Vec<PartialSaturationCell2>,
        flag_weights: &mut Vec<(usize, f64)>,
    ) -> Result<(), ChannelFsiError> {
        let v_tip_lu = self.validate_flag_clearance(flag_disp_m, v_tip_m_s)?;
        let count = self.nx * self.ny;
        cells.clear();
        cells.resize(count, PartialSaturationCell2::default());
        flag_weights.clear();

        if let Some(flag) = self.spec.flag {
            let half_h = 0.5 * flag.thickness_m;
            let x0 = flag.root_x_m;
            let x1 = flag.root_x_m + flag.length_m;
            for iy in 1..(self.ny - 1) {
                let y_lo = (iy as f64 - 1.0) * self.dx_m;
                let y_hi = y_lo + self.dx_m;
                for ix in 1..(self.nx - 1) {
                    let idx = iy * self.nx + ix;
                    let eps_cyl = self.cyl_fractions[idx];
                    let x_lo = (ix as f64) * self.dx_m;
                    let x_hi = x_lo + self.dx_m;
                    let x_ov = (x_hi.min(x1) - x_lo.max(x0)).max(0.0) / self.dx_m;
                    let mut eps_flag = 0.0;
                    let mut phi = 0.0;
                    if x_ov > 0.0 {
                        let x_mid = 0.5 * (x_lo.max(x0) + x_hi.min(x1));
                        let s = ((x_mid - x0) / flag.length_m).clamp(0.0, 1.0);
                        phi = 0.5 * s * s * (3.0 - s);
                        let y_mid = flag.center_y_m + flag_disp_m * phi;
                        let y_ov = (y_hi.min(y_mid + half_h) - y_lo.max(y_mid - half_h)).max(0.0)
                            / self.dx_m;
                        eps_flag = (x_ov * y_ov).clamp(0.0, 1.0);
                    }
                    let eps_sum = eps_cyl + eps_flag;
                    if eps_sum > 0.0 {
                        let eps_tot = eps_sum.min(1.0);
                        let flag_share = eps_flag / eps_sum;
                        let vy_lu = flag_share * v_tip_lu * phi;
                        cells[idx] = PartialSaturationCell2::new(eps_tot, [0.0, vy_lu]);
                        if eps_flag > 0.0 && phi > 0.0 {
                            flag_weights.push((idx, flag_share * phi));
                        }
                    }
                }
            }
        } else if self.spec.cylinder.is_some() {
            for (idx, &eps_cyl) in self.cyl_fractions.iter().enumerate() {
                if eps_cyl > 0.0 {
                    cells[idx] = PartialSaturationCell2::new(eps_cyl, [0.0, 0.0]);
                }
            }
        }

        Ok(())
    }

    fn run_one_tick(
        &self,
        grid: &mut Grid,
        post: &mut Vec<[f64; Q]>,
        proposal: &mut Vec<[f64; Q]>,
        pre_py: &mut Vec<f64>,
        cells: &[PartialSaturationCell2],
        flag_weights: &[(usize, f64)],
        inlet_profile_lu: &[[f64; 2]],
    ) -> Result<(f64, f64, f64, f64), ChannelFsiError> {
        let count = self.nx * self.ny;
        // 1. Measure viscous dissipation rate across interior fluid cells before collision.
        let mut shear_sq_sum = 0.0_f64;
        for iy in 1..(self.ny - 1) {
            for ix in 0..self.nx {
                let idx = iy * self.nx + ix;
                let m = grid.moments(idx);
                if !(m.rho.is_finite() && m.rho > 0.0 && m.u[0].is_finite() && m.u[1].is_finite()) {
                    return Err(ChannelFsiError::NonFiniteFluid { substep: 0 });
                }
                let feq = equilibrium(m.rho, m.u[0], m.u[1]);
                let g = shear_rate(&grid.f[idx], &feq, m.rho, self.spec.tau);
                shear_sq_sum += g * g;
            }
        }

        // 2. Capture pre-collision momentum on flag cells for exact per-cell Noble-Torczynski force.
        pre_py.clear();
        for &(idx, _) in flag_weights {
            let cell = &grid.f[idx];
            let mut py = 0.0;
            for q in 0..Q {
                py += f64::from(E[q].1) * cell[q];
            }
            pre_py.push(py);
        }

        // 3. Exact audited Noble-Torczynski partial-saturation collision on `core2::Grid`.
        let exchange =
            grid.collide_into_with_partial_saturation_using(post, proposal, cells, [0.0, 0.0]);
        let mut flag_lift_lu = 0.0_f64;
        for (&(idx, weight), &py_before) in flag_weights.iter().zip(pre_py.iter()) {
            let cell_post = &post[idx];
            let mut py_after = 0.0;
            for q in 0..Q {
                py_after += f64::from(E[q].1) * cell_post[q];
            }
            // BGK conserves momentum identically (zero body force), so
            // `py_before - py_after` equals the exact solid y-impulse on this cell.
            flag_lift_lu += weight * (py_before - py_after);
        }
        let drag_total_lu = exchange.solid_impulse[0];

        // 4. Prepare regularized parabolic velocity inlet (x = 0) and constant-pressure
        //    outlet (x = nx - 1, rho = 1.0), reusing Grid's exact face operators.
        post.truncate(count);
        if post.capacity() < count + 2 * self.ny {
            post.reserve(2 * self.ny);
        }
        for y in 0..self.ny {
            let inlet = grid.idx(0, y);
            let outlet = grid.idx(self.nx - 1, y);
            let pulled = |x, index| {
                core::array::from_fn(|q| {
                    grid.stationary_pull_population(post, index, q, grid.source(x, y, q))
                })
            };
            let inlet_pop = if grid.flags[inlet] == Cell::Wall {
                grid.f[inlet]
            } else {
                let source = grid.idx(1, y);
                let (rho, _vel, stress) = grid.regularized_source(source, &pulled(1, source));
                grid.regularized_face_populations(inlet, rho, inlet_profile_lu[y], stress)
            };
            let outlet_pop = if grid.flags[outlet] == Cell::Wall {
                grid.f[outlet]
            } else {
                let source = grid.idx(self.nx - 2, y);
                let (_rho, vel, stress) =
                    grid.regularized_source(source, &pulled(self.nx - 2, source));
                grid.regularized_face_populations(outlet, 1.0, vel, stress)
            };
            post.extend_from_slice(&[inlet_pop, outlet_pop]);
        }

        // 5. Stream interior populations + publish regularized x-faces.
        let _ = grid.stream_from_inner(&post[..count], None);
        for y in 0..self.ny {
            let inlet = grid.idx(0, y);
            let outlet = grid.idx(self.nx - 1, y);
            grid.f[inlet] = post[count + 2 * y];
            grid.f[outlet] = post[count + 2 * y + 1];
        }
        post.truncate(count);

        // 6. Measure mean inlet - outlet pressure drop in lattice units.
        let mut rho_in_sum = 0.0_f64;
        let mut rho_out_sum = 0.0_f64;
        for iy in 1..(self.ny - 1) {
            rho_in_sum += grid.moments(grid.idx(0, iy)).rho;
            rho_out_sum += grid.moments(grid.idx(self.nx - 1, iy)).rho;
        }
        let nf = self.spec.ny_fluid as f64;
        let dp_lu = CS2 * (rho_in_sum - rho_out_sum) / nf;

        Ok((flag_lift_lu, drag_total_lu, dp_lu, shear_sq_sum))
    }

    fn stored_energy_of_populations(&self, populations: &[[f64; Q]]) -> f64 {
        let mut ke_lu = 0.0_f64;
        for iy in 1..(self.ny - 1) {
            for ix in 0..self.nx {
                let cell = &populations[iy * self.nx + ix];
                let mut rho = 0.0;
                let mut px = 0.0;
                let mut py = 0.0;
                for q in 0..Q {
                    rho += cell[q];
                    px += f64::from(E[q].0) * cell[q];
                    py += f64::from(E[q].1) * cell[q];
                }
                if rho > 0.0 {
                    ke_lu += 0.5 * (px * px + py * py) / rho;
                }
            }
        }
        ke_lu * self.energy_scale_j
    }

    fn eval_step_into(
        &self,
        old: &ChannelFsi2dState,
        dt_s: f64,
        inputs: &[f64],
        out_state: Option<&mut ChannelFsi2dState>,
        cx: &Cx<'_>,
    ) -> Result<([f64; 3 + FSI_PROBE_COUNT], Receipt), ChannelFsiError> {
        if cx.cancel_gate().is_requested() {
            return Err(ChannelFsiError::Cancelled);
        }
        old.validate(self.nx * self.ny)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(ChannelFsiError::InvalidInput {
                field: "dt_s",
                reason: format!("must be finite and > 0, got {dt_s}"),
            });
        }
        if inputs.len() != self.layout.input_len() {
            return Err(ChannelFsiError::InvalidInput {
                field: "inputs",
                reason: format!(
                    "expected {} inputs, got {}",
                    self.layout.input_len(),
                    inputs.len()
                ),
            });
        }
        let v_tip = inputs[0];
        let q_in = inputs[1];
        let t_fluid = inputs[2];
        if !v_tip.is_finite() {
            return Err(ChannelFsiError::InvalidInput {
                field: "structure.flow",
                reason: "tip velocity must be finite".into(),
            });
        }
        if !q_in.is_finite() || q_in < 0.0 {
            return Err(ChannelFsiError::InvalidInput {
                field: "channel_pump.flow",
                reason: format!("volumetric flow rate must be finite and >= 0, got {q_in}"),
            });
        }
        if !t_fluid.is_finite() || t_fluid <= 0.0 {
            return Err(ChannelFsiError::InvalidInput {
                field: "heat.effort",
                reason: format!("fluid temperature must be finite and > 0 K, got {t_fluid}"),
            });
        }

        let u_bar_m_s = q_in / (self.spec.height_m * self.spec.span_width_m);
        let u_bar_lu = u_bar_m_s / self.velocity_scale_m_s;
        let u_max_lu = 1.5 * u_bar_lu;
        if u_max_lu >= MAX_LBM_SPEED_LU {
            return Err(ChannelFsiError::MachLimitExceeded {
                source: "inlet",
                speed_lu: u_max_lu,
                max_speed_lu: MAX_LBM_SPEED_LU,
            });
        }

        let exact_ticks = dt_s / self.dt_lbm_s;
        let n_full = exact_ticks.floor() as usize;
        let frac = (exact_ticks - n_full as f64).clamp(0.0, 1.0);
        let total_iters = n_full + usize::from(frac > 1.0e-12);
        if total_iters == 0 || total_iters > MAX_SUBSTEPS_PER_STEP {
            return Err(ChannelFsiError::InvalidInput {
                field: "dt_s",
                reason: format!(
                    "step requires {total_iters} lattice ticks (cap {MAX_SUBSTEPS_PER_STEP})"
                ),
            });
        }

        let mut scratch = self.scratch.borrow_mut();
        let ChannelFsiScratch {
            inlet_profile_lu,
            cells,
            flag_weights,
            pre_py,
            grid,
            post,
            proposal,
            f_before,
        } = &mut *scratch;

        inlet_profile_lu.fill([0.0_f64; 2]);
        let nf = self.spec.ny_fluid as f64;
        for iy in 1..(self.ny - 1) {
            let eta = (iy as f64 - 0.5) / nf;
            inlet_profile_lu[iy] = [6.0 * u_bar_lu * eta * (1.0 - eta), 0.0];
        }

        // Midpoint flag configuration over this macro step for smooth PortTangent derivatives.
        let q_mid = old.flag_displacement_m + 0.5 * dt_s * v_tip;
        let q_new = old.flag_displacement_m + dt_s * v_tip;
        self.rasterize_solid_cells_into(q_mid, v_tip, cells, flag_weights)?;
        // Also validate endpoint clearance so a step cannot terminate inside a channel wall.
        let _ = self.validate_flag_clearance(q_new, v_tip)?;

        grid.f.copy_from_slice(&old.f);

        let mut lift_acc_lu = 0.0_f64;
        let mut drag_acc_lu = 0.0_f64;
        let mut dp_acc_lu = 0.0_f64;
        let mut shear_sq_acc = 0.0_f64;

        for step_i in 0..n_full {
            if cx.cancel_gate().is_requested() {
                return Err(ChannelFsiError::Cancelled);
            }
            let (lift, drag, dp, ssq) = self
                .run_one_tick(
                    grid,
                    post,
                    proposal,
                    pre_py,
                    cells,
                    flag_weights,
                    inlet_profile_lu,
                )
                .map_err(|e| match e {
                    ChannelFsiError::NonFiniteFluid { .. } => {
                        ChannelFsiError::NonFiniteFluid { substep: step_i }
                    }
                    other => other,
                })?;
            lift_acc_lu += lift;
            drag_acc_lu += drag;
            dp_acc_lu += dp;
            shear_sq_acc += ssq;
        }

        if frac > 1.0e-12 {
            if cx.cancel_gate().is_requested() {
                return Err(ChannelFsiError::Cancelled);
            }
            f_before.copy_from_slice(&grid.f);
            let (lift, drag, dp, ssq) = self
                .run_one_tick(
                    grid,
                    post,
                    proposal,
                    pre_py,
                    cells,
                    flag_weights,
                    inlet_profile_lu,
                )
                .map_err(|e| match e {
                    ChannelFsiError::NonFiniteFluid { .. } => {
                        ChannelFsiError::NonFiniteFluid { substep: n_full }
                    }
                    other => other,
                })?;
            let om = 1.0 - frac;
            for (dst, src) in grid.f.iter_mut().zip(f_before.iter()) {
                for q in 0..Q {
                    dst[q] = om.mul_add(src[q], frac * dst[q]);
                }
            }
            lift_acc_lu += frac * lift;
            drag_acc_lu += frac * drag;
            dp_acc_lu += frac * dp;
            shear_sq_acc += frac * ssq;
        }

        let inv_ticks = 1.0 / exact_ticks;
        let flag_lift_n = (lift_acc_lu * inv_ticks) * self.force_scale_n;
        let flag_drag_n = (drag_acc_lu * inv_ticks) * self.force_scale_n;
        let dp_meas_pa = (dp_acc_lu * inv_ticks) * self.pressure_scale_pa;
        let dissipated_j = (shear_sq_acc * self.dissipation_scale_j).max(0.0);
        let heat_out_w = dissipated_j / dt_s;
        let effort_struct_n = -flag_lift_n;

        // Compute peak physical fluid speed for diagnostic probe output.
        let mut max_speed_lu_sq = 0.0_f64;
        for iy in 1..(self.ny - 1) {
            for ix in 0..self.nx {
                let m = grid.moments(iy * self.nx + ix);
                if !(m.rho.is_finite() && m.u[0].is_finite() && m.u[1].is_finite()) {
                    return Err(ChannelFsiError::NonFiniteFluid {
                        substep: total_iters,
                    });
                }
                let sp2 = m.u[0].mul_add(m.u[0], m.u[1] * m.u[1]);
                if sp2 > max_speed_lu_sq {
                    max_speed_lu_sq = sp2;
                }
            }
        }
        let max_speed_m_s = max_speed_lu_sq.sqrt() * self.velocity_scale_m_s;

        // Validate finite populations before publishing into `out_state`.
        for (i, cell) in grid.f.iter().enumerate() {
            if !cell.iter().all(|v| v.is_finite()) {
                return Err(ChannelFsiError::InvalidInput {
                    field: "state.f",
                    reason: format!("non-finite population at cell {i}"),
                });
            }
        }
        let e_old = self.stored_energy_of_populations(&old.f);
        let e_new = self.stored_energy_of_populations(&grid.f);
        if let Some(dst) = out_state {
            if dst.f.len() == grid.f.len() {
                dst.f.copy_from_slice(&grid.f);
            } else {
                dst.f.clear();
                dst.f.extend_from_slice(&grid.f);
            }
            dst.flag_displacement_m = q_new;
        }
        let stored_change_j = e_new - e_old;
        let w_struct_in = effort_struct_n * v_tip * dt_s;
        let w_pump_in = dp_meas_pa * q_in * dt_s;
        let port_energy_in_j = w_struct_in + w_pump_in - dissipated_j;
        let numerical_loss_j = port_energy_in_j - stored_change_j;
        let entropy_generated = dissipated_j / t_fluid;

        let scale = e_old.abs()
            + e_new.abs()
            + w_struct_in.abs()
            + w_pump_in.abs()
            + dissipated_j.abs()
            + 1.0;
        let energy_tol = 1024.0 * f64::EPSILON * scale;

        let receipt = Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k: entropy_generated,
            energy_tolerance_j: energy_tol,
            residual: 0.0,
            tolerance: 1.0e-12,
        };
        let outputs = [
            effort_struct_n,
            dp_meas_pa,
            -heat_out_w,
            flag_lift_n,
            flag_drag_n,
            q_new,
            max_speed_m_s,
        ];
        Ok((outputs, receipt))
    }

    fn tangent_column(
        &self,
        old: &ChannelFsi2dState,
        dt_s: f64,
        inputs: &[f64],
        col: usize,
        cx: &Cx<'_>,
    ) -> Result<[f64; 3 + FSI_PROBE_COUNT], ChannelFsiError> {
        if col == 2 {
            // Isothermal incompressible D2Q9 outputs do not depend on ambient heat-bath T.
            return Ok([0.0; 3 + FSI_PROBE_COUNT]);
        }
        let h_base = match col {
            0 => 1.0e-4 * self.velocity_scale_m_s.min(1.0),
            1 => {
                let q_scale =
                    (0.01 * self.velocity_scale_m_s) * self.spec.height_m * self.spec.span_width_m;
                1.0e-4 * inputs[1].abs().max(q_scale)
            }
            _ => 1.0e-5,
        };
        let mut plus = [inputs[0], inputs[1], inputs[2]];
        let mut minus = plus;
        if col == 1 && inputs[1] <= h_base {
            // One-sided forward difference at Q_in = 0 boundary (Q_in >= 0).
            plus[1] += h_base;
            let (y0, _) = self.eval_step_into(old, dt_s, inputs, None, cx)?;
            let (y1, _) = self.eval_step_into(old, dt_s, &plus, None, cx)?;
            let inv_h = 1.0 / h_base;
            let mut deriv = [0.0; 3 + FSI_PROBE_COUNT];
            for i in 0..deriv.len() {
                deriv[i] = (y1[i] - y0[i]) * inv_h;
            }
            return Ok(deriv);
        }
        plus[col] += h_base;
        minus[col] -= h_base;
        let (y_plus, _) = self.eval_step_into(old, dt_s, &plus, None, cx)?;
        let (y_minus, _) = self.eval_step_into(old, dt_s, &minus, None, cx)?;
        let inv_2h = 0.5 / h_base;
        let mut deriv = [0.0; 3 + FSI_PROBE_COUNT];
        for i in 0..deriv.len() {
            deriv[i] = (y_plus[i] - y_minus[i]) * inv_2h;
        }
        Ok(deriv)
    }
}

impl Component for ChannelFsi2d {
    type State = ChannelFsi2dState;
    type Error = ChannelFsiError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-lbm::ChannelFsi2d",
        state_family: "d2q9-channel-fsi-v1",
        schema_grammar: "row-major D2Q9 populations f[nx*ny][9] plus scalar flag tip displacement [m]",
        codec_grammar: "little-endian u64 words: codec tag, nx, ny, flag_displacement_m bits, then nx*ny*9 f64 population bits",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        state.validate(self.nx * self.ny)?;
        let mut ke_lu = 0.0_f64;
        for iy in 1..(self.ny - 1) {
            for ix in 0..self.nx {
                let cell = &state.f[iy * self.nx + ix];
                let mut rho = 0.0;
                let mut px = 0.0;
                let mut py = 0.0;
                for q in 0..Q {
                    rho += cell[q];
                    px += f64::from(E[q].0) * cell[q];
                    py += f64::from(E[q].1) * cell[q];
                }
                if rho > 0.0 {
                    ke_lu += 0.5 * (px * px + py * py) / rho;
                }
            }
        }
        Ok(ke_lu * self.energy_scale_j)
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        if outputs.len() != self.layout.output_len() {
            return Err(ChannelFsiError::InvalidInput {
                field: "outputs",
                reason: format!(
                    "expected {} outputs, got {}",
                    self.layout.output_len(),
                    outputs.len()
                ),
            });
        }
        let (out_vals, receipt) = self.eval_step_into(old, dt_s, inputs, Some(new), cx)?;
        outputs.copy_from_slice(&out_vals);
        Ok(Proposal::Step(receipt))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if state.validate(self.nx * self.ny).is_err() {
            return false;
        }
        words.push(STATE_CODEC_TAG);
        words.push(self.nx as u64);
        words.push(self.ny as u64);
        words.push(state.flag_displacement_m.to_bits());
        for cell in &state.f {
            for &v in cell {
                words.push(v.to_bits());
            }
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        let count = self.nx * self.ny;
        if words.len() != 4 + count * Q
            || words[0] != STATE_CODEC_TAG
            || words[1] != self.nx as u64
            || words[2] != self.ny as u64
        {
            return None;
        }
        let flag_displacement_m = f64::from_bits(words[3]);
        if !flag_displacement_m.is_finite() {
            return None;
        }
        let mut f = Vec::with_capacity(count);
        for chunk in words[4..].chunks_exact(Q) {
            let mut cell = [0.0_f64; Q];
            for q in 0..Q {
                let v = f64::from_bits(chunk[q]);
                if !v.is_finite() {
                    return None;
                }
                cell[q] = v;
            }
            f.push(cell);
        }
        Some(ChannelFsi2dState {
            f,
            flag_displacement_m,
        })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(STATE_CODEC_TAG);
        words.push(self.nx as u64);
        words.push(self.ny as u64);
        words.push(self.spec.length_m.to_bits());
        words.push(self.spec.height_m.to_bits());
        words.push(self.spec.span_width_m.to_bits());
        words.push(self.spec.fluid_density_kg_m3.to_bits());
        words.push(self.spec.fluid_kinematic_viscosity_m2_s.to_bits());
        words.push(self.spec.tau.to_bits());
        match self.spec.cylinder {
            Some(c) => {
                words.push(1);
                words.push(c.center_x_m.to_bits());
                words.push(c.center_y_m.to_bits());
                words.push(c.radius_m.to_bits());
            }
            None => words.push(0),
        }
        match self.spec.flag {
            Some(fl) => {
                words.push(1);
                words.push(fl.root_x_m.to_bits());
                words.push(fl.center_y_m.to_bits());
                words.push(fl.length_m.to_bits());
                words.push(fl.thickness_m.to_bits());
            }
            None => words.push(0),
        }
    }
}

impl PortTangent for ChannelFsi2d {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if d_inputs.len() != self.layout.input_len() || d_outputs.len() != self.layout.output_len()
        {
            return Err(ChannelFsiError::InvalidInput {
                field: "jvp",
                reason: "tangent buffer length mismatch".into(),
            });
        }
        d_outputs.fill(0.0);
        for (col, &di) in d_inputs.iter().enumerate() {
            if di == 0.0 {
                continue;
            }
            let deriv = self.tangent_column(old, dt_s, inputs, col, cx)?;
            for (dst, &d) in d_outputs.iter_mut().zip(&deriv) {
                *dst += d * di;
            }
        }
        Ok(())
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        adj_outputs: &[f64],
        adj_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if adj_outputs.len() != self.layout.output_len()
            || adj_inputs.len() != self.layout.input_len()
        {
            return Err(ChannelFsiError::InvalidInput {
                field: "vjp",
                reason: "adjoint buffer length mismatch".into(),
            });
        }
        for (col, dst) in adj_inputs.iter_mut().enumerate() {
            let deriv = self.tangent_column(old, dt_s, inputs, col, cx)?;
            *dst = deriv
                .iter()
                .zip(adj_outputs)
                .map(|(d, a)| d * a)
                .sum();
        }
        Ok(())
    }
}

fn finite_positive(field: &'static str, value: f64) -> Result<(), ChannelFsiError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(ChannelFsiError::InvalidInput {
            field,
            reason: format!("must be finite and > 0, got {value}"),
        })
    }
}
