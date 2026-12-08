//! The general D2Q9 core (bead tfz.19): cell flags, VECTOR gravity
//! (tilt schedules rotate it), per-cell relaxation time (the
//! non-Newtonian hook), Guo forcing, pull streaming with halfway
//! bounce-back at walls — the substrate the thermal, rheology,
//! refinement, and free-surface extensions all share. Deterministic:
//! fixed row-major cell order, no RNG.

use crate::{CS2, E, OPP, Q, W};
use std::f64::consts::{PI, SQRT_2};

/// Prescribed translating/rotating frames on the original force operator.
pub mod frame;

/// Finite-inertia disk motion with geometry rasterized on the native lattice.
pub mod moving_disk;

/// Frozen `fs-ports::Component` v1 adapter for 2-D D2Q9 incompressible channel FSI.
#[cfg(feature = "component")]
pub mod component;

mod forcing;
mod impulse;
mod kinematics;
pub use forcing::{ForceRebindError2, ForceStepError2};

const MAX_REGULARIZED_BOUNDARY_SPEED_SQ: f64 = 0.03;
const UNIT_NORMAL_TOLERANCE: f64 = 128.0 * f64::EPSILON;

/// Collision operator for the D2Q9 core (naming follows the d3q19
/// [`crate::d3q19::CollisionModel3`] precedent; shear tau stays per-cell).
///
/// Default is [`CollisionModel2::Bgk`], whose arithmetic path is
/// byte-for-byte the historical one — every existing pin and golden
/// is unchanged. [`CollisionModel2::Regularized`] is the
/// Latt–Chopard regularized collision: the non-equilibrium part is
/// projected onto the second-order Hermite subspace
/// (`f_neq_reg = w_i (9/2) Q_i : Pi_neq`, `Q_i = e_i e_i - cs^2 I`),
/// discarding the non-hydrodynamic ghost content that drives the
/// plain-BGK instability at high cell Reynolds number (executed
/// boundary on the jet-labium family: `Re/delta` in (36, 48)). The
/// shear viscosity keeps the identical `nu = (tau - 1/2)/3` law.
///
/// Scope: honored by the plain [`Grid::collide_into`] path (and
/// everything built on it, including the stepping drivers and the
/// partial-saturation proposal). Body forcing uses the physical half-source
/// transform before projection; TRT applies each mode's own forcing rate.
/// The collision battery checks force-independent momentum delivery and
/// laminar channel viscosity. Combining non-BGK collision with the
/// partial-saturation solid operator or free-surface bookkeeping remains
/// unvalidated.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum CollisionModel2 {
    /// Plain BGK single-relaxation-time collision (historical path).
    #[default]
    Bgk,
    /// Latt–Chopard regularized collision (second-order Hermite
    /// projection of the non-equilibrium). EXECUTED BOUNDARIES: on
    /// the jet-labium rig it roughly doubles the stable window
    /// (Re_cell (36,48) -> (48,96)) but its plate-force spectrum is
    /// dominated by a temporal-Nyquist parity artifact with
    /// bounce-back walls, and on an UNRESOLVED (about one cell)
    /// free shear layer it destabilizes where plain BGK survives.
    Regularized,
    /// Recursive regularized collision (Coreixas-style RR3): as
    /// [`CollisionModel2::Regularized`], plus the two D2Q9-supported
    /// third-order Hermite coefficients reconstructed RECURSIVELY
    /// from the second-order ones
    /// (`a3_xxy = 2 ux a2_xy + uy a2_xx`,
    /// `a3_xyy = 2 uy a2_xy + ux a2_yy`), which repairs the
    /// projected operator's high-shear fragility.
    RecursiveRegularized,
    /// Two-relaxation-time collision (Ginzburg/d'Humieres): the
    /// even (symmetric) non-equilibrium relaxes at the viscous rate
    /// `1/tau` (so `nu = (tau - 1/2)/3` exactly as BGK), the odd
    /// (antisymmetric) part at the rate fixed by the magic
    /// combination `magic = (tau_even - 1/2)(tau_odd - 1/2)`.
    /// `magic = 3/16` places straight bounce-back walls exactly
    /// halfway; `Trt { magic: (tau - 1/2)^2 }` is analytically BGK.
    /// EXECUTED WARNING (2026-08-10 scan, this crate's example
    /// driver): the folklore "magic = 1/4 is stability-optimal" is
    /// FALSE on impulsively started shear layers at tau near 1/2 —
    /// every tested magic above the BGK point REDUCED the stable
    /// window on both the periodic box and the jet-labium rig
    /// (tau_odd = 1/2 + magic/(tau - 1/2) grows huge, freezing odd
    /// modes). Use [`CollisionModel2::CentralMoment`] when the goal
    /// is stability.
    Trt {
        /// The magic parameter `(tau_even - 1/2)(tau_odd - 1/2)`;
        /// must be finite and positive.
        magic: f64,
    },
    /// Central-moment (cascaded, Geier/De Rosis class) collision,
    /// the D2Q9 analog of the d3q19 `CollisionModel3::CentralMoment`
    /// precedent: moments are shifted into the local velocity frame,
    /// the shear pair `{k11, k20 - k02}` relaxes at the viscous rate
    /// `1/tau` (so `nu = (tau - 1/2)/3` exactly), and the bulk
    /// (`k20 + k02`), third (`k21`, `k12`), and fourth (`k22`)
    /// central moments are EQUILIBRATED each step to their
    /// Maxwellian values — the maximally dissipative ghost/bulk
    /// choice. Note the enhanced bulk dissipation damps in-domain
    /// acoustics harder than BGK; for the Curle rigs (surface-force
    /// sources, sponge-absorbed domain waves) that is a stability
    /// feature, but it is NOT a faithful acoustic-propagation
    /// operator.
    CentralMoment,
    /// Central-moment collision with independently specified bulk viscosity.
    /// Shear modes retain the per-cell [`Grid::tau`], while the trace of the
    /// second central moment relaxes at `1 / bulk_tau`. In two dimensions,
    /// `zeta / rho = CS2 * (bulk_tau - 1/2)` (the general `2 / D`
    /// factor equals one in 2-D); the kinematic shear viscosity
    /// remains `nu = CS2 * (tau - 1/2)`. Thus acoustic attenuation can reflect
    /// a material's bulk viscosity independently of its shear viscosity.
    /// For planar flow in a three-dimensional material, the matching 2-D
    /// coefficient is `zeta_2 / rho = zeta_3 / rho + nu / 3`.
    /// Third- and fourth-order moments are equilibrated as in
    /// [`CollisionModel2::CentralMoment`]. Setting `bulk_tau = 1` reproduces
    /// that historical operator bit-for-bit.
    CentralMomentBulk {
        /// Bulk relaxation time, finite and strictly greater than `1/2`.
        bulk_tau: f64,
    },
}

impl CollisionModel2 {
    /// Resolve and validate the bulk relaxation once per collision/rheology
    /// sweep, keeping material parameters out of the per-cell hot path.
    pub(crate) fn central_moment_bulk_tau(self) -> Option<f64> {
        match self {
            Self::CentralMoment => Some(1.0),
            Self::CentralMomentBulk { bulk_tau } => {
                assert!(
                    bulk_tau.is_finite() && bulk_tau > 0.5,
                    "central-moment bulk relaxation time must be finite and greater than 0.5"
                );
                Some(bulk_tau)
            }
            _ => None,
        }
    }
}

/// Cell classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cell {
    /// Bulk fluid.
    Fluid,
    /// Solid wall (halfway bounce-back).
    Wall,
    /// Free-surface interface cell (carries partial mass).
    Interface,
    /// Gas cell (no populations).
    Gas,
}

/// The general D2Q9 lattice.
#[derive(Debug, Clone)]
pub struct Grid {
    /// Cells in x.
    pub nx: usize,
    /// Cells in y.
    pub ny: usize,
    /// Cell flags.
    pub flags: Vec<Cell>,
    /// Populations.
    pub f: Vec<[f64; Q]>,
    /// Per-cell relaxation time.
    pub tau: Vec<f64>,
    /// Gravity vector (lattice units). Direct assignment changes the Guo
    /// half-force interpretation; use [`Grid::rebind_gravity`] to change a
    /// held acceleration without an instantaneous physical impulse.
    pub g: [f64; 2],
    /// Per-cell external force (Boussinesq buoyancy etc.), added to
    /// ρ·g. Use [`Grid::rebind_forcing`] to replace a held force field while
    /// preserving the physical state.
    pub fext: Vec<[f64; 2]>,
    /// Periodic in x?
    pub periodic_x: bool,
    /// Periodic in y?
    pub periodic_y: bool,
    /// Collision operator (default [`CollisionModel2::Bgk`], the
    /// byte-identical historical path).
    pub collision: CollisionModel2,
    /// Optional per-cell trace relaxation times, used only by central-moment
    /// collision. Other collision selections leave this field dormant.
    /// Entries cover the complete grid and must be finite and greater than 1/2.
    /// For planar physical material, tau_bulk corresponds to zeta_3 + mu / 3.
    pub central_moment_bulk_tau: Option<Vec<f64>>,
}

/// Macroscopic moments of one cell.
#[derive(Debug, Clone, Copy)]
pub struct Moments {
    /// Density.
    pub rho: f64,
    /// Velocity (force-corrected).
    pub u: [f64; 2],
}

/// Momentum delivered to a selected set of stationary halfway-bounce-back
/// wall cells during one D2Q9 stream.
///
/// `wall_impulse` uses lattice momentum units. With the lattice time step
/// equal to one it is also the raw lattice force; callers remain responsible
/// for physical-unit and drag/lift normalization.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[must_use]
pub struct MomentumExchange2 {
    /// Net `(x, y)` impulse delivered by the fluid to selected walls.
    pub wall_impulse: [f64; 2],
    /// Number of selected fluid-wall links included in the sum.
    pub measured_links: usize,
}

/// Momentum, torque, and work delivered to selected moving D2Q9 walls.
///
/// `wall_impulse` uses the boundary-relative momentum-exchange expression
/// `(c_out - u_wall) f_out - (c_in - u_wall) f_in`. The separate population
/// and wall-velocity mass terms retain the discrete balance
///
/// `wall_impulse + fluid_population_impulse = wall_velocity_mass_impulse`
///
/// up to floating-point roundoff. All values are raw lattice quantities for
/// one stream step; no physical-unit or reference-area normalization is
/// applied. The relative-velocity force convention follows Wen et al.,
/// *Galilean Invariant Fluid-Solid Interfacial Dynamics in Lattice Boltzmann
/// Simulations* (2014; <https://arxiv.org/abs/1303.0625>).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[must_use]
pub struct MovingWallMomentumExchange2 {
    /// Boundary-relative hydrodynamic impulse delivered to selected walls.
    pub wall_impulse: [f64; 2],
    /// Change in resolved fluid-population momentum across selected links.
    pub fluid_population_impulse: [f64; 2],
    /// Net incoming-minus-outgoing population mass across selected links.
    pub fluid_mass_change: f64,
    /// Sum of `u_wall * (f_in - f_out)` across selected links.
    pub wall_velocity_mass_impulse: [f64; 2],
    /// Scalar 2-D wall angular impulse about the requested origin.
    pub wall_angular_impulse: f64,
    /// Scalar angular impulse of the resolved fluid-population change.
    pub fluid_population_angular_impulse: f64,
    /// Scalar angular impulse of `wall_velocity_mass_impulse`.
    pub wall_velocity_mass_angular_impulse: f64,
    /// Work delivered to selected walls, `sum(wall_impulse_link dot u_wall)`.
    pub wall_work: f64,
    /// Number of selected fluid-wall links included in the receipt.
    pub measured_links: usize,
}

/// Caller-supplied solid coverage and velocity for one partially saturated
/// D2Q9 cell.
///
/// `solid_fraction` is the solid volume fraction `epsilon_s` in `[0, 1]`.
/// The zero-fraction endpoint requires exactly zero solid velocity so an
/// inactive entry cannot carry latent motion into a later interpretation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PartialSaturationCell2 {
    solid_fraction: f64,
    solid_velocity: [f64; 2],
}

impl PartialSaturationCell2 {
    /// Construct a checked partial-saturation cell descriptor.
    #[must_use]
    pub fn new(solid_fraction: f64, solid_velocity: [f64; 2]) -> Self {
        assert!(
            solid_fraction.is_finite() && (0.0..=1.0).contains(&solid_fraction),
            "D2Q9 partial-saturation solid fraction must be finite and in [0, 1]"
        );
        assert!(
            solid_velocity.into_iter().all(f64::is_finite),
            "D2Q9 partial-saturation solid velocity must be finite"
        );
        let speed_sq =
            solid_velocity[0].mul_add(solid_velocity[0], solid_velocity[1] * solid_velocity[1]);
        assert!(
            speed_sq < MAX_REGULARIZED_BOUNDARY_SPEED_SQ,
            "D2Q9 partial-saturation solid velocity exceeds the low-Mach admission envelope"
        );
        assert!(
            solid_fraction > 0.0 || solid_velocity == [0.0; 2],
            "zero D2Q9 solid fraction requires zero solid velocity"
        );
        Self {
            solid_fraction,
            solid_velocity,
        }
    }

    /// Solid volume fraction in this lattice cell.
    #[must_use]
    pub const fn solid_fraction(self) -> f64 {
        self.solid_fraction
    }

    /// Prescribed local solid velocity in lattice units.
    #[must_use]
    pub const fn solid_velocity(self) -> [f64; 2] {
        self.solid_velocity
    }

    fn coupling_weight(self, tau: f64) -> f64 {
        let relaxation_margin = tau - 0.5;
        self.solid_fraction * relaxation_margin / ((1.0 - self.solid_fraction) + relaxation_margin)
    }
}

/// Aggregate exchange generated by one partially saturated D2Q9 collision.
///
/// The fluid terms are the population mass, momentum, and angular-momentum
/// changes contributed by the solid-coupling correction relative to ordinary
/// BGK/Guo collision. Solid impulse and angular impulse are their
/// equal-and-opposite counterparts. All values are raw lattice quantities for
/// one collision; physical-unit conversion and body attribution remain with
/// the caller. Imposed fluid forcing is accounted separately in `forcing`;
/// it is neither a solid reaction nor part of `solid_work`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[must_use]
pub struct PartialSaturationExchange2 {
    /// Population mass change contributed by solid coupling (roundoff only).
    pub fluid_population_mass_change: f64,
    /// Population momentum change contributed by solid coupling.
    pub fluid_population_impulse: [f64; 2],
    /// Equal-and-opposite hydrodynamic impulse delivered to the solid field.
    pub solid_impulse: [f64; 2],
    /// Fluid angular impulse about the caller's requested origin.
    pub fluid_population_angular_impulse: f64,
    /// Equal-and-opposite solid angular impulse about that origin.
    pub solid_angular_impulse: f64,
    /// Work delivered to the solid field, `sum(solid_impulse_cell dot u_s)`.
    pub solid_work: f64,
    /// Number of cells with strictly positive solid fraction.
    pub coupled_cells: usize,
    /// Sum of the relaxation-dependent Noble-Torczynski coupling weights.
    pub coupling_weight_sum: f64,
    /// Imposed fluid force over all active cells, independent of occupancy.
    pub forcing: PartialSaturationForcing2,
}

/// Imposed D2Q9 fluid force, separate from immersed-solid and wall reactions.
///
/// The partial-saturation model retains fluid inside occupied cells. The
/// complete held force `rho*g + fext` therefore acts once per active cell;
/// no solid-fraction multiplier removes it or transfers it to the body.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PartialSaturationForcing2 {
    /// Sum of the held force densities over one lattice time step.
    pub impulse: [f64; 2],
    /// Moment of those impulses about the same origin as the exchange.
    pub angular_impulse: f64,
    /// Imposed impulse dotted with the mean physical pre/post-collision
    /// velocity. This excludes streaming and pressure/internal-energy work;
    /// it is not a complete fluid energy balance.
    pub midpoint_work: f64,
}

/// Finite inertia and accepted velocity of one planar immersed solid.
///
/// All quantities use lattice units (`dx = dt = 1`), with mass and polar
/// inertia per the same out-of-plane depth as the fluid populations. `center`
/// is the center of mass in lattice coordinates; inertia is about that center.
/// The partial-saturation body step updates velocities only. The caller owns
/// pose integration and the geometry-derived cell fractions for each step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartialSaturationBody2 {
    /// Positive finite total body mass.
    pub mass: f64,
    /// Positive finite planar moment of inertia about the center of mass.
    pub inertia: f64,
    /// Frozen center of mass for this collision/stream interval.
    pub center: [f64; 2],
    /// Accepted center-of-mass velocity.
    pub velocity: [f64; 2],
    /// Accepted counterclockwise angular velocity.
    pub angular_velocity: f64,
}

/// Coupled rigid-body response to the actual partial-saturation collision.
///
/// Hydrodynamic angular impulse is about the body's supplied center of mass.
/// Applied linear impulse acts at that center; `external_angular_impulse` in
/// the stepping API is an additional couple about it. Work uses the same
/// midpoint velocity as the fluid collision. This is a body kinetic-energy
/// account, not a compressible-fluid total-energy or thermal model.
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct PartialSaturationBodyExchange2 {
    /// Measured equal-and-opposite exchange from the native collision.
    pub hydrodynamic: PartialSaturationExchange2,
    /// Center-of-mass velocity imposed on the fluid during this interval.
    pub velocity_midpoint: [f64; 2],
    /// Angular velocity imposed on the fluid during this interval.
    pub angular_velocity_midpoint: f64,
    /// Change in translational plus rotational body kinetic energy.
    pub kinetic_energy_change: f64,
    /// Work of the declared external linear impulse and couple.
    pub external_work: f64,
    /// `M delta_velocity - external_impulse - measured_hydrodynamic_impulse`.
    /// The third component uses polar inertia and angular impulse.
    pub momentum_residual: [f64; 3],
}

/// Checked local geometry and motion for one under-resolved pair of circular
/// cylinders in a D2Q9 plane.
///
/// The correction is per unit out-of-plane depth and acts only along the
/// caller-supplied common normal. `reduced_radius` is
/// `(1 / radius_first + 1 / radius_second)^-1`; a planar second surface is
/// represented by the first cylinder's radius. Geometry discovery, pair
/// enumeration, and rigid-body integration remain caller responsibilities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnderResolvedCylinderPair2 {
    gap: f64,
    cutoff_gap: f64,
    minimum_gap: f64,
    reduced_radius: f64,
    dynamic_viscosity: f64,
    normal_first_to_second: [f64; 2],
    line_of_action_point: [f64; 2],
    surface_velocities: [[f64; 2]; 2],
}

impl UnderResolvedCylinderPair2 {
    /// Construct a checked pair-local lubrication descriptor.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gap: f64,
        cutoff_gap: f64,
        minimum_gap: f64,
        reduced_radius: f64,
        dynamic_viscosity: f64,
        normal_first_to_second: [f64; 2],
        line_of_action_point: [f64; 2],
        surface_velocities: [[f64; 2]; 2],
    ) -> Self {
        assert!(
            gap.is_finite() && gap >= 0.0,
            "D2Q9 lubrication gap must be finite and nonnegative"
        );
        assert!(
            cutoff_gap.is_finite() && cutoff_gap > 0.0,
            "D2Q9 lubrication cutoff gap must be positive and finite"
        );
        assert!(
            minimum_gap.is_finite() && minimum_gap > 0.0,
            "D2Q9 lubrication minimum gap must be positive and finite"
        );
        assert!(
            minimum_gap < cutoff_gap,
            "D2Q9 lubrication minimum gap must be below the cutoff gap"
        );
        assert!(
            reduced_radius.is_finite() && reduced_radius > 0.0,
            "D2Q9 lubrication reduced radius must be positive and finite"
        );
        assert!(
            dynamic_viscosity.is_finite() && dynamic_viscosity > 0.0,
            "D2Q9 lubrication dynamic viscosity must be positive and finite"
        );
        assert!(
            normal_first_to_second.into_iter().all(f64::is_finite),
            "D2Q9 lubrication normal must be finite"
        );
        let normal_norm = normal_first_to_second[0]
            .mul_add(
                normal_first_to_second[0],
                normal_first_to_second[1] * normal_first_to_second[1],
            )
            .sqrt();
        assert!(
            (normal_norm - 1.0).abs() <= UNIT_NORMAL_TOLERANCE,
            "D2Q9 lubrication normal must have unit length"
        );
        assert!(
            line_of_action_point.into_iter().all(f64::is_finite),
            "D2Q9 lubrication line-of-action point must be finite"
        );
        for surface_velocity in surface_velocities {
            assert!(
                surface_velocity.into_iter().all(f64::is_finite),
                "D2Q9 lubrication surface velocity must be finite"
            );
            let speed_sq = surface_velocity[0].mul_add(
                surface_velocity[0],
                surface_velocity[1] * surface_velocity[1],
            );
            assert!(
                speed_sq < MAX_REGULARIZED_BOUNDARY_SPEED_SQ,
                "D2Q9 lubrication surface velocity exceeds the low-Mach admission envelope"
            );
        }
        Self {
            gap,
            cutoff_gap,
            minimum_gap,
            reduced_radius,
            dynamic_viscosity,
            normal_first_to_second,
            line_of_action_point,
            surface_velocities,
        }
    }

    /// Surface-to-surface gap in lattice units.
    #[must_use]
    pub const fn gap(self) -> f64 {
        self.gap
    }

    /// Gap at which the explicit unresolved correction vanishes.
    #[must_use]
    pub const fn cutoff_gap(self) -> f64 {
        self.cutoff_gap
    }

    /// Positive gap floor used to regularize the singular resistance.
    #[must_use]
    pub const fn minimum_gap(self) -> f64 {
        self.minimum_gap
    }

    /// Pair reduced radius in lattice units.
    #[must_use]
    pub const fn reduced_radius(self) -> f64 {
        self.reduced_radius
    }

    /// Dynamic viscosity in raw lattice units.
    #[must_use]
    pub const fn dynamic_viscosity(self) -> f64 {
        self.dynamic_viscosity
    }

    /// Unit normal directed from the first surface to the second.
    #[must_use]
    pub const fn normal_first_to_second(self) -> [f64; 2] {
        self.normal_first_to_second
    }

    /// Point on the declared common normal used for both angular impulses.
    #[must_use]
    pub const fn line_of_action_point(self) -> [f64; 2] {
        self.line_of_action_point
    }

    /// First and second surface velocities at the line-of-action point.
    #[must_use]
    pub const fn surface_velocities(self) -> [[f64; 2]; 2] {
        self.surface_velocities
    }

    /// Evaluate the pair-local correction about `moment_origin`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn correction(self, moment_origin: [f64; 2]) -> UnderResolvedLubricationExchange2 {
        assert!(
            moment_origin.into_iter().all(f64::is_finite),
            "D2Q9 lubrication moment origin must be finite"
        );

        let effective_gap = self.gap.max(self.minimum_gap);
        let within_cutoff = self.gap < self.cutoff_gap;
        let resistance_increment = if within_cutoff {
            let radius_three_halves = self.reduced_radius * self.reduced_radius.sqrt();
            let effective_gap_inverse_three_halves = 1.0 / (effective_gap * effective_gap.sqrt());
            let cutoff_inverse_three_halves = 1.0 / (self.cutoff_gap * self.cutoff_gap.sqrt());
            3.0 * PI
                * SQRT_2
                * self.dynamic_viscosity
                * radius_three_halves
                * (effective_gap_inverse_three_halves - cutoff_inverse_three_halves)
        } else {
            0.0
        };
        assert!(
            resistance_increment.is_finite() && resistance_increment >= 0.0,
            "D2Q9 lubrication resistance increment must be finite and nonnegative"
        );

        let relative_velocity = [
            self.surface_velocities[1][0] - self.surface_velocities[0][0],
            self.surface_velocities[1][1] - self.surface_velocities[0][1],
        ];
        let normal_gap_velocity = relative_velocity[0].mul_add(
            self.normal_first_to_second[0],
            relative_velocity[1] * self.normal_first_to_second[1],
        );
        assert!(
            normal_gap_velocity.is_finite(),
            "D2Q9 lubrication normal gap velocity must be finite"
        );
        let impulse_scale = resistance_increment * normal_gap_velocity;
        assert!(
            impulse_scale.is_finite(),
            "D2Q9 lubrication impulse scale must be finite"
        );
        let first_solid_impulse = if impulse_scale == 0.0 {
            [0.0; 2]
        } else {
            [
                impulse_scale * self.normal_first_to_second[0],
                impulse_scale * self.normal_first_to_second[1],
            ]
        };
        assert!(
            first_solid_impulse.into_iter().all(f64::is_finite),
            "D2Q9 lubrication solid impulse must be finite"
        );
        let second_solid_impulse = if first_solid_impulse == [0.0; 2] {
            [0.0; 2]
        } else {
            [-first_solid_impulse[0], -first_solid_impulse[1]]
        };
        let offset = [
            self.line_of_action_point[0] - moment_origin[0],
            self.line_of_action_point[1] - moment_origin[1],
        ];
        assert!(
            offset.into_iter().all(f64::is_finite),
            "D2Q9 lubrication line-of-action offset must be finite"
        );
        let first_solid_angular_impulse = offset[0].mul_add(
            first_solid_impulse[1],
            -(offset[1] * first_solid_impulse[0]),
        );
        assert!(
            first_solid_angular_impulse.is_finite(),
            "D2Q9 lubrication angular impulse must be finite"
        );
        let second_solid_angular_impulse = if first_solid_angular_impulse == 0.0 {
            0.0
        } else {
            -first_solid_angular_impulse
        };
        let solid_pair_work = if impulse_scale == 0.0 {
            0.0
        } else {
            -(impulse_scale * normal_gap_velocity)
        };
        assert!(
            solid_pair_work.is_finite() && solid_pair_work <= 0.0,
            "D2Q9 lubrication pair work must be finite and nonpositive"
        );

        UnderResolvedLubricationExchange2 {
            first_solid_impulse,
            second_solid_impulse,
            first_solid_angular_impulse,
            second_solid_angular_impulse,
            solid_pair_work,
            normal_gap_velocity,
            resistance_increment,
            effective_gap,
            within_cutoff,
            gap_floor_applied: self.gap < self.minimum_gap,
        }
    }
}

/// Equal-and-opposite impulse receipt for one local D2Q9 lubrication pair.
///
/// All values are raw lattice quantities for one lattice time step and per
/// unit out-of-plane depth. The receipt contains no resolved-fluid population
/// term because it is an explicit correction to resistance missing below the
/// declared cutoff.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[must_use]
pub struct UnderResolvedLubricationExchange2 {
    /// Correction impulse delivered to the first solid.
    pub first_solid_impulse: [f64; 2],
    /// Exact equal-and-opposite correction impulse delivered to the second.
    pub second_solid_impulse: [f64; 2],
    /// First-solid angular impulse about the requested origin.
    pub first_solid_angular_impulse: f64,
    /// Exact equal-and-opposite second-solid angular impulse.
    pub second_solid_angular_impulse: f64,
    /// Pair work, `-resistance_increment * normal_gap_velocity^2`.
    pub solid_pair_work: f64,
    /// Signed gap rate `(u_second - u_first) dot normal_first_to_second`.
    pub normal_gap_velocity: f64,
    /// Unresolved normal resistance after subtracting its cutoff value.
    pub resistance_increment: f64,
    /// Gap used in the singular resistance after applying the positive floor.
    pub effective_gap: f64,
    /// Whether the supplied gap is strictly below the correction cutoff.
    pub within_cutoff: bool,
    /// Whether `minimum_gap` replaced the supplied gap.
    pub gap_floor_applied: bool,
}

/// Geometry and velocity for one off-lattice D2Q9 fluid-to-wall link.
///
/// `fraction` is the distance from the destination fluid-cell center to the
/// wall intersection divided by the full lattice-link length. A value of
/// `0.5` is the ordinary halfway wall. The velocity is evaluated at the wall
/// intersection rather than at the center of a stair-step wall cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurvedMovingWallLink2 {
    fraction: f64,
    wall_velocity: [f64; 2],
}

impl CurvedMovingWallLink2 {
    /// Construct a checked off-lattice wall-link description.
    #[must_use]
    pub fn new(fraction: f64, wall_velocity: [f64; 2]) -> Self {
        assert!(
            fraction.is_finite() && fraction > 0.0 && fraction <= 1.0,
            "D2Q9 curved-wall link fraction must be finite and in (0, 1]"
        );
        assert!(
            wall_velocity.into_iter().all(f64::is_finite),
            "D2Q9 curved-wall velocity must be finite"
        );
        let speed_sq =
            wall_velocity[0].mul_add(wall_velocity[0], wall_velocity[1] * wall_velocity[1]);
        assert!(
            speed_sq < MAX_REGULARIZED_BOUNDARY_SPEED_SQ,
            "D2Q9 curved-wall velocity exceeds the low-Mach admission envelope"
        );
        Self {
            fraction,
            wall_velocity,
        }
    }

    /// Fluid-center-to-wall distance as a fraction of the lattice link.
    #[must_use]
    pub const fn fraction(self) -> f64 {
        self.fraction
    }

    /// Wall velocity at the link intersection in lattice units.
    #[must_use]
    pub const fn wall_velocity(self) -> [f64; 2] {
        self.wall_velocity
    }
}

/// Atomic receipt for a D2Q9 fluid/wall cell-topology transition.
///
/// Newly uncovered fluid cells are initialized by an equal-weight average of
/// unique, surviving one-ring fluid donors in the physical Guo frame.
/// Covered-cell removal and fresh-cell insertion are reported separately so a
/// caller can ledger the exact active-fluid mass and raw momentum delta.
/// The raw momentum fields do not include the changed active half-force
/// inventory; this receipt is not a hydrodynamic body impulse.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[must_use]
pub struct WallTopologyTransition2 {
    /// Number of pre-transition fluid cells changed to wall cells.
    pub covered_fluid_cells: usize,
    /// Number of pre-transition wall cells initialized as fresh fluid.
    pub fresh_fluid_cells: usize,
    /// Total unique donor-cell samples used across all fresh cells.
    pub fresh_donor_samples: usize,
    /// Active-fluid population mass removed by newly covered cells.
    pub removed_mass: f64,
    /// Active-fluid population mass inserted into fresh cells.
    pub fresh_mass: f64,
    /// `fresh_mass - removed_mass` for the complete transition.
    pub net_mass_change: f64,
    /// Raw population momentum removed by newly covered cells.
    pub removed_momentum: [f64; 2],
    /// Raw population momentum inserted into fresh cells.
    pub fresh_momentum: [f64; 2],
    /// `fresh_momentum - removed_momentum` for the complete transition.
    pub net_momentum_change: [f64; 2],
}

/// Low-Mach regularized velocity inlet at `x = 0` and isothermal
/// pressure/density outlet at `x = nx - 1`.
///
/// The inlet copies density and non-equilibrium stress from `x = 1` while
/// prescribing velocity. The outlet copies velocity and stress from
/// `x = nx - 2` while prescribing density. This boundary pair is intended for
/// x-directed crossflow fixtures with periodic y closure.
/// Velocity and stress are physical Guo moments under the held acceleration
/// and local external force density; each destination uses its own force.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelocityPressureX2 {
    inlet_velocity: [f64; 2],
    outlet_density: f64,
}

/// Two low-Mach isothermal pressure boundaries on the x faces.
///
/// Each face prescribes density (`p = CS2 * rho`) and copies physical velocity
/// and non-equilibrium stress from its first-interior column. The pressure
/// difference therefore determines the flow, including reversal: neither face
/// imposes an inlet velocity. The grid requires non-periodic x. Each face row
/// and its first-interior neighbor must either both be fluid or both be wall.
/// Transverse y may be periodic or sealed by complete stationary wall rows.
/// Use [`PressureProfileX2`] when the reservoir pressure varies with y, as in
/// a channel with transverse gravity.
///
/// These are lattice pressure densities, not absolute thermodynamic pressures.
/// Use [`crate::material::MaterialScaling::density_lattice_from_pressure_perturbation`]
/// to convert an SI pressure perturbation with the selected material scaling.
/// Like the other regularized boundaries, a fixed pressure reflects acoustic
/// waves; this is not a characteristic radiation boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PressureX2 {
    min_density: f64,
    max_density: f64,
}

impl PressureX2 {
    /// Construct checked pressure densities at `x = 0` and `x = nx - 1`.
    #[must_use]
    pub fn new(min_density: f64, max_density: f64) -> Self {
        assert!(
            [min_density, max_density]
                .iter()
                .all(|rho| rho.is_finite() && *rho > 0.0),
            "D2Q9 pressure-face densities must be positive and finite"
        );
        Self {
            min_density,
            max_density,
        }
    }

    /// Prescribed density at the x-min face in lattice units.
    #[must_use]
    pub const fn min_density(self) -> f64 {
        self.min_density
    }

    /// Prescribed density at the x-max face in lattice units.
    #[must_use]
    pub const fn max_density(self) -> f64 {
        self.max_density
    }
}

/// Spatially varying isothermal pressure on both x faces, indexed by grid y.
///
/// The immutable slices hold lattice densities (`p = CS2 * rho`), including
/// entries for wall rows, and must each have exactly `grid.ny` entries. Wall
/// rows are masked by the original grid and retain their populations. This
/// borrowed view introduces no profile allocation or per-step callbacks.
/// Construct a new view to change prescribed pressures between steps.
///
/// Pressure reconstruction, low-Mach limits, force framing, and acoustic
/// reflection are the same as [`PressureX2`]. A transverse hydrostatic load
/// must match the solver's discrete force balance; a uniform outlet pressure
/// cannot represent that load. SI callers must convert pressure perturbations
/// with one common reference through the material scaling API.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PressureProfileX2<'a> {
    min_densities: &'a [f64],
    max_densities: &'a [f64],
}

impl<'a> PressureProfileX2<'a> {
    /// Check equally sized, nonempty profiles of positive finite densities.
    #[must_use]
    pub fn new(min_densities: &'a [f64], max_densities: &'a [f64]) -> Self {
        assert!(
            !min_densities.is_empty() && min_densities.len() == max_densities.len(),
            "D2Q9 pressure profiles require equal nonempty row counts"
        );
        assert!(
            min_densities
                .iter()
                .chain(max_densities)
                .all(|rho| rho.is_finite() && *rho > 0.0),
            "D2Q9 pressure-profile densities must be positive and finite"
        );
        Self {
            min_densities,
            max_densities,
        }
    }

    /// Prescribed x-min density at every grid y, including masked wall rows.
    #[must_use]
    pub const fn min_densities(self) -> &'a [f64] {
        self.min_densities
    }

    /// Prescribed x-max density at every grid y, including masked wall rows.
    #[must_use]
    pub const fn max_densities(self) -> &'a [f64] {
        self.max_densities
    }
}

#[derive(Clone, Copy)]
enum RegularizedX2<'a> {
    VelocityPressure(VelocityPressureX2),
    Pressure(PressureX2),
    PressureProfile(PressureProfileX2<'a>),
}

impl RegularizedX2<'_> {
    fn min_density(self, y: usize) -> Option<f64> {
        match self {
            Self::VelocityPressure(_) => None,
            Self::Pressure(boundary) => Some(boundary.min_density),
            Self::PressureProfile(boundary) => Some(boundary.min_densities[y]),
        }
    }

    fn max_density(self, y: usize) -> f64 {
        match self {
            Self::VelocityPressure(boundary) => boundary.outlet_density,
            Self::Pressure(boundary) => boundary.max_density,
            Self::PressureProfile(boundary) => boundary.max_densities[y],
        }
    }
}

// Face candidates occupy reusable capacity after the collision field, but
// callers always recover exactly the original collision-buffer extent.
struct RegularizedScratch2<'a> {
    post: &'a mut Vec<[f64; Q]>,
    cells: usize,
}

impl Drop for RegularizedScratch2<'_> {
    fn drop(&mut self) {
        self.post.truncate(self.cells);
    }
}

impl VelocityPressureX2 {
    /// Construct a checked low-Mach boundary pair.
    #[must_use]
    pub fn new(inlet_velocity: [f64; 2], outlet_density: f64) -> Self {
        assert!(
            inlet_velocity.iter().all(|component| component.is_finite()),
            "D2Q9 inlet velocity must be finite"
        );
        let speed_sq = inlet_velocity
            .iter()
            .map(|component| component * component)
            .sum::<f64>();
        assert!(
            speed_sq < MAX_REGULARIZED_BOUNDARY_SPEED_SQ,
            "D2Q9 inlet velocity exceeds the low-Mach boundary envelope"
        );
        assert!(
            outlet_density.is_finite() && outlet_density > 0.0,
            "D2Q9 outlet density must be positive and finite"
        );
        Self {
            inlet_velocity,
            outlet_density,
        }
    }

    /// Prescribed inlet velocity in lattice units.
    #[must_use]
    pub const fn inlet_velocity(self) -> [f64; 2] {
        self.inlet_velocity
    }

    /// Prescribed outlet density in lattice units.
    #[must_use]
    pub const fn outlet_density(self) -> f64 {
        self.outlet_density
    }
}

pub(crate) fn raw_population_moments(populations: &[f64; Q]) -> (f64, [f64; 2]) {
    let mut mass = 0.0;
    let mut momentum = [0.0; 2];
    for (q, &population) in populations.iter().enumerate() {
        mass += population;
        momentum[0] += f64::from(E[q].0) * population;
        momentum[1] += f64::from(E[q].1) * population;
    }
    (mass, momentum)
}

impl Grid {
    /// A grid of fluid at rest (unit density), uniform `tau`.
    #[must_use]
    pub fn uniform(nx: usize, ny: usize, tau: f64) -> Grid {
        assert!(nx > 0 && ny > 0, "grid dimensions must be positive");
        assert!(
            tau.is_finite() && tau > 0.5,
            "relaxation time tau must be finite and greater than 0.5"
        );
        let f0 = crate::equilibrium(1.0, 0.0, 0.0);
        Grid {
            nx,
            ny,
            flags: vec![Cell::Fluid; nx * ny],
            f: vec![f0; nx * ny],
            tau: vec![tau; nx * ny],
            g: [0.0, 0.0],
            fext: vec![[0.0; 2]; nx * ny],
            periodic_x: true,
            periodic_y: true,
            collision: CollisionModel2::default(),
            central_moment_bulk_tau: None,
        }
    }

    /// Select the existing central collision with one trace tau per cell.
    /// Shear keeps its original per-cell tau; higher moments still equilibrate.
    /// Invalid shape or values preserve the complete grid and old selection.
    pub fn set_central_moment_bulk_field(&mut self, taus: &[f64]) -> Result<(), ForceStepError2> {
        if self.nx.checked_mul(self.ny) != Some(taus.len())
            || taus.is_empty()
            || taus.len() != self.f.len()
            || taus.iter().any(|tau| !tau.is_finite() || *tau <= 0.5)
        {
            return Err(ForceStepError2::Invalid(
                "central-moment trace field requires one finite tau greater than one half per cell",
            ));
        }
        self.central_moment_bulk_tau = Some(taus.to_vec());
        self.collision = CollisionModel2::CentralMomentBulk { bulk_tau: 1.0 };
        Ok(())
    }

    /// Actual trace relaxation for a central-moment cell, or None otherwise.
    /// As with moments(), the caller supplies an admitted cell index and grid.
    pub fn central_moment_bulk_tau_at(&self, cell: usize) -> Option<f64> {
        let uniform = self.collision.central_moment_bulk_tau()?;
        Some(
            self.central_moment_bulk_tau
                .as_ref()
                .map_or(uniform, |field| field[cell]),
        )
    }

    pub(crate) fn central_moment_bulk_valid(&self) -> bool {
        match self.collision {
            CollisionModel2::CentralMoment => {}
            CollisionModel2::CentralMomentBulk { bulk_tau } => {
                if !bulk_tau.is_finite() || bulk_tau <= 0.5 {
                    return false;
                }
            }
            _ => return true,
        }
        self.central_moment_bulk_tau.as_ref().is_none_or(|field| {
            field.len() == self.f.len() && field.iter().all(|tau| tau.is_finite() && *tau > 0.5)
        })
    }

    /// Row-major index.
    #[must_use]
    pub fn idx(&self, x: usize, y: usize) -> usize {
        y * self.nx + x
    }

    /// Moments of cell `i` (Guo half-force correction).
    #[must_use]
    pub fn moments(&self, i: usize) -> Moments {
        let f = &self.f[i];
        let rho: f64 = f.iter().sum();
        assert!(
            rho.is_finite() && rho > 0.0,
            "moments require positive finite density"
        );
        let mut m = [0.0f64; 2];
        for (q, fi) in f.iter().enumerate() {
            m[0] += f64::from(E[q].0) * fi;
            m[1] += f64::from(E[q].1) * fi;
        }
        let fx = self.g[0].mul_add(rho, self.fext[i][0]);
        let fy = self.g[1].mul_add(rho, self.fext[i][1]);
        Moments {
            rho,
            u: [(m[0] + 0.5 * fx) / rho, (m[1] + 0.5 * fy) / rho],
        }
    }

    /// Total mass over non-gas cells.
    #[must_use]
    pub fn total_mass(&self) -> f64 {
        self.f
            .iter()
            .zip(&self.flags)
            .filter(|&(_, &fl)| fl != Cell::Gas && fl != Cell::Wall)
            .map(|(c, _)| c.iter().sum::<f64>())
            .sum()
    }

    /// Atomically replace the D2Q9 wall mask and initialize fresh fluid cells.
    ///
    /// This narrow moving-topology rung accepts only a fluid/wall domain.
    /// Fresh cells average unique surviving one-ring physical populations
    /// `h = f + S(u,F)/2`, relaxation times, and external forces from the
    /// pre-transition state. The result is stored in its own Guo force frame.
    /// Thus differing donor forces do not contaminate the interpolated stress
    /// with force/velocity covariance. Unforced donor arithmetic is unchanged.
    /// Freshly covered cells have their populations cleared. Every donor and
    /// receipt is validated before any grid field is published. This remains
    /// an initialization, not a conservative mass remap or body-motion solve.
    pub fn transition_wall_topology(&mut self, next_walls: &[bool]) -> WallTopologyTransition2 {
        let cell_count = self.nx * self.ny;
        assert_eq!(
            next_walls.len(),
            cell_count,
            "next wall mask length must match the grid"
        );
        assert_eq!(
            self.flags.len(),
            cell_count,
            "cell flags must cover the grid"
        );
        assert_eq!(self.f.len(), cell_count, "populations must cover the grid");
        assert_eq!(
            self.tau.len(),
            cell_count,
            "relaxation times must cover the grid"
        );
        assert_eq!(
            self.fext.len(),
            cell_count,
            "external forces must cover the grid"
        );
        assert!(
            self.flags
                .iter()
                .all(|flag| matches!(*flag, Cell::Fluid | Cell::Wall)),
            "wall topology transition currently requires a fluid/wall-only domain"
        );
        assert!(
            next_walls.iter().any(|&is_wall| !is_wall),
            "wall topology transition must leave at least one fluid cell"
        );
        assert!(
            self.g.into_iter().all(f64::is_finite),
            "wall topology transition requires finite acceleration"
        );

        let mut next_flags = self.flags.clone();
        let mut next_populations = self.f.clone();
        let mut next_tau = self.tau.clone();
        let mut next_external_force = self.fext.clone();
        let mut receipt = WallTopologyTransition2::default();

        for y in 0..self.ny {
            for x in 0..self.nx {
                let index = self.idx(x, y);
                match (self.flags[index], next_walls[index]) {
                    (Cell::Fluid, true) => {
                        assert!(
                            self.f[index].into_iter().all(f64::is_finite),
                            "covered fluid populations must be finite"
                        );
                        let (mass, momentum) = raw_population_moments(&self.f[index]);
                        assert!(
                            mass.is_finite()
                                && mass > 0.0
                                && momentum.into_iter().all(f64::is_finite),
                            "covered fluid cell must have positive finite mass and finite momentum"
                        );
                        receipt.covered_fluid_cells += 1;
                        receipt.removed_mass += mass;
                        receipt.removed_momentum[0] += momentum[0];
                        receipt.removed_momentum[1] += momentum[1];
                        next_flags[index] = Cell::Wall;
                        next_populations[index] = [0.0; Q];
                    }
                    (Cell::Wall, false) => {
                        let mut donors = Vec::with_capacity(Q - 1);
                        for direction in 1..Q {
                            let Some(donor) = self.source(x, y, direction) else {
                                continue;
                            };
                            if self.flags[donor] == Cell::Fluid
                                && !next_walls[donor]
                                && !donors.contains(&donor)
                            {
                                donors.push(donor);
                            }
                        }
                        assert!(
                            !donors.is_empty(),
                            "fresh fluid cell requires a surviving one-ring fluid donor"
                        );

                        let mut populations = [0.0; Q];
                        let mut relaxation_time = 0.0;
                        let mut external_force = [0.0; 2];
                        for &donor in &donors {
                            assert!(
                                self.f[donor].into_iter().all(f64::is_finite),
                                "fresh-cell donor populations must be finite"
                            );
                            let (donor_mass, donor_momentum) =
                                raw_population_moments(&self.f[donor]);
                            assert!(
                                donor_mass.is_finite()
                                    && donor_mass > 0.0
                                    && donor_momentum.into_iter().all(f64::is_finite),
                                "fresh-cell donor must have positive finite mass and finite momentum"
                            );
                            assert!(
                                self.tau[donor].is_finite() && self.tau[donor] > 0.5,
                                "fresh-cell donor relaxation time must be finite and greater than 0.5"
                            );
                            assert!(
                                self.fext[donor].into_iter().all(f64::is_finite),
                                "fresh-cell donor external force must be finite"
                            );
                            let donor_force = core::array::from_fn(|axis| {
                                self.g[axis].mul_add(donor_mass, self.fext[donor][axis])
                            });
                            let donor_velocity = core::array::from_fn(|axis| {
                                (donor_momentum[axis] + 0.5 * donor_force[axis]) / donor_mass
                            });
                            assert!(
                                donor_force
                                    .into_iter()
                                    .chain(donor_velocity)
                                    .all(f64::is_finite),
                                "fresh-cell donor force and physical velocity must be finite"
                            );
                            let mut physical = self.f[donor];
                            if donor_force != [0.0; 2] {
                                crate::thermal::forcing::reframe2(
                                    &mut physical,
                                    donor_velocity,
                                    donor_force,
                                    [0.0; 2],
                                );
                            }
                            for q in 0..Q {
                                populations[q] += physical[q];
                            }
                            relaxation_time += self.tau[donor];
                            external_force[0] += self.fext[donor][0];
                            external_force[1] += self.fext[donor][1];
                        }
                        let inverse_donor_count = 1.0 / donors.len() as f64;
                        for population in &mut populations {
                            *population *= inverse_donor_count;
                        }
                        relaxation_time *= inverse_donor_count;
                        external_force[0] *= inverse_donor_count;
                        external_force[1] *= inverse_donor_count;

                        let (mass, physical_momentum) = raw_population_moments(&populations);
                        assert!(
                            populations.into_iter().all(f64::is_finite)
                                && mass.is_finite()
                                && mass > 0.0
                                && physical_momentum.into_iter().all(f64::is_finite)
                                && relaxation_time.is_finite()
                                && relaxation_time > 0.5
                                && external_force.into_iter().all(f64::is_finite),
                            "fresh-cell averaged state must remain physically admissible"
                        );
                        let force = core::array::from_fn(|axis| {
                            self.g[axis].mul_add(mass, external_force[axis])
                        });
                        let velocity = physical_momentum.map(|value| value / mass);
                        assert!(
                            force.into_iter().chain(velocity).all(f64::is_finite),
                            "fresh-cell force and physical velocity must be finite"
                        );
                        if force != [0.0; 2] {
                            crate::thermal::forcing::reframe2(
                                &mut populations,
                                velocity,
                                [0.0; 2],
                                force,
                            );
                        }
                        let (mass, momentum) = raw_population_moments(&populations);
                        assert!(
                            populations.into_iter().all(f64::is_finite)
                                && mass.is_finite()
                                && mass > 0.0
                                && momentum.into_iter().all(f64::is_finite),
                            "fresh-cell Guo representation must remain physically admissible"
                        );
                        receipt.fresh_fluid_cells += 1;
                        receipt.fresh_donor_samples += donors.len();
                        receipt.fresh_mass += mass;
                        receipt.fresh_momentum[0] += momentum[0];
                        receipt.fresh_momentum[1] += momentum[1];
                        next_flags[index] = Cell::Fluid;
                        next_populations[index] = populations;
                        next_tau[index] = relaxation_time;
                        next_external_force[index] = external_force;
                    }
                    (Cell::Fluid, false) | (Cell::Wall, true) => {}
                    (Cell::Interface | Cell::Gas, _) => unreachable!(
                        "fluid/wall-only transition was validated before proposal construction"
                    ),
                }
            }
        }

        receipt.net_mass_change = receipt.fresh_mass - receipt.removed_mass;
        receipt.net_momentum_change = [
            receipt.fresh_momentum[0] - receipt.removed_momentum[0],
            receipt.fresh_momentum[1] - receipt.removed_momentum[1],
        ];
        assert!(
            [
                receipt.removed_mass,
                receipt.fresh_mass,
                receipt.net_mass_change,
                receipt.removed_momentum[0],
                receipt.removed_momentum[1],
                receipt.fresh_momentum[0],
                receipt.fresh_momentum[1],
                receipt.net_momentum_change[0],
                receipt.net_momentum_change[1],
            ]
            .into_iter()
            .all(f64::is_finite),
            "wall topology transition receipt overflowed"
        );

        self.flags = next_flags;
        self.f = next_populations;
        self.tau = next_tau;
        self.fext = next_external_force;
        receipt
    }

    /// Collide (per-cell tau, vector Guo forcing) into `post`,
    /// honoring [`Grid::collision`]. The BGK branch is byte-for-byte
    /// the historical arithmetic.
    pub fn collide_into(&self, post: &mut Vec<[f64; Q]>) {
        post.clear();
        post.resize(self.nx * self.ny, [0.0; Q]);
        self.collide_cells_into(0, post);
    }

    // Shared by the ordinary full-grid collision and cancellable force-history
    // proposals. Chunk boundaries change no cell arithmetic or reduction order.
    fn collide_cells_into(&self, start: usize, post: &mut [[f64; Q]]) {
        let model = self.collision;
        let central_bulk_omega = model.central_moment_bulk_tau().map(|tau| 1.0 / tau);
        let bulk_field = self.central_moment_bulk_tau.as_deref()
            .filter(|_| central_bulk_omega.is_some());
        assert!(bulk_field.is_none_or(|field| field.len() == self.f.len()),
            "central-moment trace field must cover the complete grid");
        if let CollisionModel2::Trt { magic } = model {
            assert!(
                magic.is_finite() && magic > 0.0,
                "TRT magic parameter must be finite and positive"
            );
        }
        for (offset, out) in post.iter_mut().enumerate() {
            let i = start + offset;
            if !matches!(self.flags[i], Cell::Fluid | Cell::Interface) {
                *out = self.f[i];
                continue;
            }
            let mm = self.moments(i);
            let (rho, ux, uy) = (mm.rho, mm.u[0], mm.u[1]);
            let feq = crate::equilibrium(rho, ux, uy);
            let tau = self.tau[i];
            assert!(
                tau.is_finite() && tau > 0.5,
                "cell relaxation time tau must be finite and greater than 0.5"
            );
            let coef = 1.0 - 0.5 / tau;
            let (gx, gy) = (
                self.g[0].mul_add(rho, self.fext[i][0]),
                self.g[1].mul_add(rho, self.fext[i][1]),
            );
            if let Some(mut bulk_omega) = central_bulk_omega {
                if let Some(field) = bulk_field {
                    let bulk_tau = field[i];
                    assert!(bulk_tau.is_finite() && bulk_tau > 0.5,
                        "cell trace relaxation must be finite and greater than one half");
                    bulk_omega = 1.0 / bulk_tau;
                }
                // Collide the physical populations f + S/2, then publish
                // f_post = C(f + S/2) + S/2. At frozen u this is the MRT
                // forcing rule (I - Lambda/2)S in EACH central mode,
                // including the conserved first moments (zero rate).
                // Premnath et al. (2009), Eq. (1): arXiv:0901.2786.
                let mut source = [0.0; Q];
                let mut k = [[0.0f64; 3]; 3];
                for q in 0..Q {
                    let (ex, ey) = (f64::from(E[q].0), f64::from(E[q].1));
                    let eu = ex * ux + ey * uy;
                    let fx = (ex - ux) / CS2 + eu * ex / (CS2 * CS2);
                    let fy = (ey - uy) / CS2 + eu * ey / (CS2 * CS2);
                    source[q] = W[q] * (fx * gx + fy * gy);
                    let cx = ex - ux;
                    let cy = ey - uy;
                    let (cx2, cy2) = (cx * cx, cy * cy);
                    let fi = self.f[i][q] + 0.5 * source[q];
                    let xs = [1.0, cx, cx2];
                    let ys = [1.0, cy, cy2];
                    for (m, xv) in xs.iter().enumerate() {
                        for (n, yv) in ys.iter().enumerate() {
                            k[m][n] += fi * xv * yv;
                        }
                    }
                }
                // Relax: conserved k00/k10/k01 untouched; shear pair
                // at 1/tau toward 0 (k11) and 0 (k20 - k02); bulk at
                // its material rate; third and fourth equilibrated.
                let omega = 1.0 / tau;
                let shear_diff = (1.0 - omega) * (k[2][0] - k[0][2]);
                let bulk_eq = 2.0 * rho * CS2;
                let bulk = if bulk_omega == 1.0 {
                    // Preserve the historical central-moment arithmetic.
                    bulk_eq
                } else {
                    let bulk_old = k[2][0] + k[0][2];
                    bulk_old + bulk_omega * (bulk_eq - bulk_old)
                };
                k[1][1] *= 1.0 - omega;
                k[2][0] = 0.5 * (bulk + shear_diff);
                k[0][2] = 0.5 * (bulk - shear_diff);
                k[2][1] = 0.0;
                k[1][2] = 0.0;
                k[2][2] = rho * CS2 * CS2;
                // Central -> raw moments (binomial shift by +u).
                let mut m_raw = [[0.0f64; 3]; 3];
                let binom = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 2.0, 1.0]];
                let uxp = [1.0, ux, ux * ux];
                let uyp = [1.0, uy, uy * uy];
                for m in 0..3 {
                    for n in 0..3 {
                        let mut acc = 0.0;
                        for p in 0..=m {
                            for r in 0..=n {
                                acc +=
                                    binom[m][p] * binom[n][r] * uxp[m - p] * uyp[n - r] * k[p][r];
                            }
                        }
                        m_raw[m][n] = acc;
                    }
                }
                // Exact tensor-product reconstruction on {-1,0,1}^2:
                // 1D: g(-1) = (mu2 - mu1)/2, g(0) = mu0 - mu2,
                // g(1) = (mu2 + mu1)/2, applied per axis.
                let g = |mu: [f64; 3], a: i32| -> f64 {
                    match a {
                        -1 => 0.5 * (mu[2] - mu[1]),
                        0 => mu[0] - mu[2],
                        _ => 0.5 * (mu[2] + mu[1]),
                    }
                };
                for q in 0..Q {
                    let (ax, ay) = (E[q].0, E[q].1);
                    let partial = [
                        g([m_raw[0][0], m_raw[1][0], m_raw[2][0]], ax),
                        g([m_raw[0][1], m_raw[1][1], m_raw[2][1]], ax),
                        g([m_raw[0][2], m_raw[1][2], m_raw[2][2]], ax),
                    ];
                    out[q] = g(partial, ay) + 0.5 * source[q];
                }
            } else if let CollisionModel2::Trt { magic } = model {
                // Even/odd split of the non-equilibrium; the odd
                // relaxation rate comes from the magic combination.
                let omega_even = 1.0 / tau;
                let tau_odd = 0.5 + magic / (tau - 0.5);
                let omega_odd = 1.0 / tau_odd;
                let mut fneq = [0.0f64; Q];
                for q in 0..Q {
                    fneq[q] = self.f[i][q] - feq[q];
                }
                for q in 0..Q {
                    let (ex, ey) = (f64::from(E[q].0), f64::from(E[q].1));
                    let eu = ex * ux + ey * uy;
                    let ef = ex * gx + ey * gy;
                    // Guo's source has an odd first-order part and an even
                    // second-order part. In particular, the odd force rate
                    // must match omega_odd so momentum receives exactly F.
                    let source_odd = W[q] * ef / CS2;
                    let source_even = W[q] * (eu * ef / (CS2 * CS2) - (ux * gx + uy * gy) / CS2);
                    let force = (1.0 - 0.5 * omega_even) * source_even
                        + (1.0 - 0.5 * omega_odd) * source_odd;
                    let even = 0.5 * (fneq[q] + fneq[OPP[q]]);
                    let odd = 0.5 * (fneq[q] - fneq[OPP[q]]);
                    out[q] = self.f[i][q] - omega_even * even - omega_odd * odd + force;
                }
            } else if matches!(
                model,
                CollisionModel2::Regularized | CollisionModel2::RecursiveRegularized
            ) {
                // Physical non-equilibrium stress of f + S/2. Projecting
                // f itself would discard its -F/2 first moment, and RR3
                // would also mistake force stress for physical third-order
                // stress. Both defects disappear before reconstruction.
                let (mut pxx, mut pyy, mut pxy) = (0.0f64, 0.0f64, 0.0f64);
                for q in 0..Q {
                    let (ex, ey) = (f64::from(E[q].0), f64::from(E[q].1));
                    let fneq = self.f[i][q] - feq[q];
                    pxx += ex * ex * fneq;
                    pyy += ey * ey * fneq;
                    pxy += ex * ey * fneq;
                }
                pxx += ux * gx;
                pyy += uy * gy;
                pxy += 0.5 * (ux * gy + uy * gx);
                let relax = 1.0 - 1.0 / tau;
                // Recursive third-order Hermite coefficients (RR3);
                // zero for the plain projected operator.
                let (a3_xxy, a3_xyy) = if matches!(model, CollisionModel2::RecursiveRegularized) {
                    (2.0 * ux * pxy + uy * pxx, 2.0 * uy * pxy + ux * pyy)
                } else {
                    (0.0, 0.0)
                };
                for q in 0..Q {
                    let (ex, ey) = (f64::from(E[q].0), f64::from(E[q].1));
                    let eu = ex * ux + ey * uy;
                    let fx = (ex - ux) / CS2 + eu * ex / (CS2 * CS2);
                    let fy = (ey - uy) / CS2 + eu * ey / (CS2 * CS2);
                    let force = 0.5 * W[q] * (fx * gx + fy * gy);
                    // w_i / (2 cs^4) = 4.5 w_i; Q_i : Pi_neq with the
                    // symmetric off-diagonal counted twice.
                    let qxx = ex * ex - CS2;
                    let qyy = ey * ey - CS2;
                    // Third-order Hermite polynomials H_xxy, H_xyy;
                    // w_i / (2 cs^6) = 13.5 w_i.
                    let h_xxy = qxx * ey;
                    let h_xyy = ex * qyy;
                    let fneq_reg = 4.5 * W[q] * (qxx * pxx + qyy * pyy + 2.0 * ex * ey * pxy)
                        + 13.5 * W[q] * (h_xxy * a3_xxy + h_xyy * a3_xyy);
                    out[q] = feq[q] + relax * fneq_reg + force;
                }
            } else {
                for q in 0..Q {
                    let (ex, ey) = (f64::from(E[q].0), f64::from(E[q].1));
                    let eu = ex * ux + ey * uy;
                    // Guo forcing, vector form.
                    let fx = (ex - ux) / CS2 + eu * ex / (CS2 * CS2);
                    let fy = (ey - uy) / CS2 + eu * ey / (CS2 * CS2);
                    let force = coef * W[q] * (fx * gx + fy * gy);
                    out[q] = self.f[i][q] + (feq[q] - self.f[i][q]) / tau + force;
                }
            }
        }
    }

    /// Collide with the Noble-Torczynski partially saturated cell operator.
    ///
    /// For solid fraction `epsilon_s`, lattice time step one, and local
    /// relaxation time `tau`, the coupling weight is
    ///
    /// `B = epsilon_s (tau - 1/2) / ((1 - epsilon_s) + (tau - 1/2))`.
    ///
    /// The ordinary BGK collision `Omega_f` is blended with the published
    /// non-equilibrium-bounce-back solid collision
    ///
    /// `Omega_s[q] = f[opp(q)] - f[q] + feq[q](rho, u_s) - feq[opp(q)](rho, u)`.
    ///
    /// With imposed force `F = rho*g + fext`, evaluate these operators on
    /// physical populations `h = f + S(u,F)/2`, then add
    /// `B*(Omega_s(h)-Omega_f(h))` to the native BGK/Guo result. Its first
    /// moment is `B*rho*(u_s-u)`; the full imposed impulse `F` remains separate.
    /// This is the same retained-fluid additive-force extension used by the
    /// spatial partial-saturation owner. Zero occupancy keeps native collision
    /// bits; zero force keeps the original partial-saturation arithmetic.
    ///
    /// The output and aggregate exchange receipt are published only after the
    /// full request and resulting proposal are finite. See Noble and Torczynski
    /// (1998), <https://doi.org/10.1142/S0129183198001084>, and the original
    /// Guo source-frame owner in `thermal::forcing`.
    #[allow(clippy::too_many_lines)] // Keep the auditable collision/receipt order contiguous.
    pub fn collide_into_with_partial_saturation(
        &self,
        post: &mut Vec<[f64; Q]>,
        cells: &[PartialSaturationCell2],
        moment_origin: [f64; 2],
    ) -> PartialSaturationExchange2 {
        let mut proposal = Vec::new();
        self.collide_into_with_partial_saturation_using(post, &mut proposal, cells, moment_origin)
    }

    /// Scratch-reusing twin of [`Self::collide_into_with_partial_saturation`]
    /// that writes through caller-owned `proposal` so warm component steps
    /// allocate zero heap memory while retaining the refusal-atomic publish.
    pub(crate) fn collide_into_with_partial_saturation_using(
        &self,
        post: &mut Vec<[f64; Q]>,
        proposal: &mut Vec<[f64; Q]>,
        cells: &[PartialSaturationCell2],
        moment_origin: [f64; 2],
    ) -> PartialSaturationExchange2 {
        self.validate_partial_saturation_fields(cells, moment_origin);

        // Build in a private proposal so a later arithmetic refusal cannot
        // leave the caller's reusable scratch buffer partially overwritten.
        self.collide_into(proposal);
        let mut receipt = PartialSaturationExchange2::default();

        for y in 0..self.ny {
            for x in 0..self.nx {
                let index = self.idx(x, y);
                let cell = cells[index];
                if !matches!(self.flags[index], Cell::Fluid | Cell::Interface)
                    || (cell.solid_fraction <= 0.0
                        && self.g == [0.0; 2]
                        && self.fext[index] == [0.0; 2])
                {
                    continue;
                }

                let moments = self.moments(index);
                let force = [
                    self.g[0].mul_add(moments.rho, self.fext[index][0]),
                    self.g[1].mul_add(moments.rho, self.fext[index][1]),
                ];
                if cell.solid_fraction > 0.0 {
                    let fluid_equilibrium =
                        crate::equilibrium(moments.rho, moments.u[0], moments.u[1]);
                    let solid_equilibrium = crate::equilibrium(
                        moments.rho,
                        cell.solid_velocity[0],
                        cell.solid_velocity[1],
                    );
                    let mut physical = self.f[index];
                    if force != [0.0; 2] {
                        crate::thermal::forcing::reframe2(
                            &mut physical,
                            moments.u,
                            force,
                            [0.0; 2],
                        );
                    }
                    let tau = self.tau[index];
                    let coupling_weight = cell.coupling_weight(tau);
                    assert!(
                        coupling_weight.is_finite() && (0.0..=1.0).contains(&coupling_weight),
                        "partial-saturation coupling weight at cell {index} left [0, 1]"
                    );

                    let mut fluid_mass_change = 0.0;
                    let mut fluid_impulse = [0.0; 2];
                    for q in 0..Q {
                        let fluid_collision = (fluid_equilibrium[q] - physical[q]) / tau;
                        let solid_collision = physical[OPP[q]] - physical[q] + solid_equilibrium[q]
                            - fluid_equilibrium[OPP[q]];
                        let ordinary_population = proposal[index][q];
                        let blended_population = if force == [0.0; 2] {
                            self.f[index][q]
                                + (1.0 - coupling_weight) * fluid_collision
                                + coupling_weight * solid_collision
                        } else {
                            ordinary_population
                                + coupling_weight * (solid_collision - fluid_collision)
                        };
                        let coupling_correction = blended_population - ordinary_population;
                        proposal[index][q] = blended_population;
                        fluid_mass_change += coupling_correction;
                        fluid_impulse[0] += f64::from(E[q].0) * coupling_correction;
                        fluid_impulse[1] += f64::from(E[q].1) * coupling_correction;
                    }
                    assert!(
                        proposal[index].into_iter().all(f64::is_finite)
                            && fluid_mass_change.is_finite()
                            && fluid_impulse.into_iter().all(f64::is_finite),
                        "partial-saturation collision at cell {index} produced a non-finite proposal"
                    );

                    let solid_impulse = [-fluid_impulse[0], -fluid_impulse[1]];
                    let offset = [x as f64 - moment_origin[0], y as f64 - moment_origin[1]];
                    let fluid_angular_impulse =
                        offset[0] * fluid_impulse[1] - offset[1] * fluid_impulse[0];
                    let solid_angular_impulse = -fluid_angular_impulse;

                    receipt.fluid_population_mass_change += fluid_mass_change;
                    receipt.fluid_population_impulse[0] += fluid_impulse[0];
                    receipt.fluid_population_impulse[1] += fluid_impulse[1];
                    receipt.solid_impulse[0] += solid_impulse[0];
                    receipt.solid_impulse[1] += solid_impulse[1];
                    receipt.fluid_population_angular_impulse += fluid_angular_impulse;
                    receipt.solid_angular_impulse += solid_angular_impulse;
                    receipt.solid_work += solid_impulse[0].mul_add(
                        cell.solid_velocity[0],
                        solid_impulse[1] * cell.solid_velocity[1],
                    );
                    receipt.coupled_cells += 1;
                    receipt.coupling_weight_sum += coupling_weight;
                }

                if force != [0.0; 2] {
                    let (rho_after, momentum_after) = raw_population_moments(&proposal[index]);
                    assert!(
                        rho_after.is_finite() && rho_after > 0.0,
                        "partial-saturation force account requires positive finite density"
                    );
                    let midpoint: [f64; 2] = core::array::from_fn(|axis| {
                        0.5 * (moments.u[axis]
                            + (momentum_after[axis] + 0.5 * force[axis]) / rho_after)
                    });
                    receipt.forcing.impulse[0] += force[0];
                    receipt.forcing.impulse[1] += force[1];
                    receipt.forcing.angular_impulse += (x as f64 - moment_origin[0]) * force[1]
                        - (y as f64 - moment_origin[1]) * force[0];
                    receipt.forcing.midpoint_work +=
                        force[0].mul_add(midpoint[0], force[1] * midpoint[1]);
                }
            }
        }

        assert!(
            proposal.iter().flatten().copied().all(f64::is_finite),
            "partial-saturation collision produced a non-finite full-grid proposal"
        );
        assert!(
            [
                receipt.fluid_population_mass_change,
                receipt.fluid_population_impulse[0],
                receipt.fluid_population_impulse[1],
                receipt.solid_impulse[0],
                receipt.solid_impulse[1],
                receipt.fluid_population_angular_impulse,
                receipt.solid_angular_impulse,
                receipt.solid_work,
                receipt.coupling_weight_sum,
                receipt.forcing.impulse[0],
                receipt.forcing.impulse[1],
                receipt.forcing.angular_impulse,
                receipt.forcing.midpoint_work,
            ]
            .into_iter()
            .all(f64::is_finite),
            "partial-saturation aggregate receipt overflowed"
        );

        post.clear();
        post.extend_from_slice(proposal);
        receipt
    }

    /// Couple a finite-inertia solid to the existing partial-saturation collision.
    ///
    /// At cell offset `r`, solid velocity is `G v = V + omega cross r`, and
    /// the native operator gives solid impulse `B rho (u - G v)`. Summing
    /// these cell responses gives the positive-semidefinite resistance
    /// `K = sum(B rho G^T G)`. One 3-by-3 Cholesky solve determines the rigid
    /// velocity increment from `(M + K/2) delta_v = sum(B rho G^T (u-G v_n))
    /// + external_impulse`, where `M = diag(mass, mass, inertia)`.
    ///
    /// The original collision then runs once with the solved midpoint rigid
    /// velocity. Translation and rotation are coupled even when the sampled
    /// solid fractions are not symmetric about the center of mass. Updating
    /// with a prescribed-velocity impulse divided by mass instead would be
    /// unstable for sufficiently light bodies. The solve uses increments and
    /// never divides the measured near-canceling load by a tiny body mass.
    ///
    /// Fractions and center are frozen during this velocity-coupling substep;
    /// geometry motion, displaced/interior-fluid mass correction, overlapping
    /// bodies, and free surfaces remain outside this API. Inertias therefore
    /// describe the solid velocity degree of freedom in this discrete model.
    /// External linear impulse acts at the center; angular impulse is a couple.
    ///
    /// # Panics
    /// Refuses invalid or unresolved inertia, non-BGK/free-surface
    /// grids, nonfinite data, and body point speeds outside the same low-Mach
    /// envelope as prescribed partial saturation. The body and output buffer
    /// are unchanged on refusal.
    #[allow(clippy::too_many_lines)] // Keep the coupled proposal and publication together.
    pub fn collide_into_with_partial_saturation_body(
        &self,
        post: &mut Vec<[f64; Q]>,
        solid_fractions: &[f64],
        body: &mut PartialSaturationBody2,
        external_impulse: [f64; 2],
        external_angular_impulse: f64,
    ) -> PartialSaturationBodyExchange2 {
        assert!(
            self.nx > 0 && self.ny > 0,
            "partial-saturation grid dimensions must be positive"
        );
        assert!(
            body.mass.is_finite()
                && body.mass > 0.0
                && body.inertia.is_finite()
                && body.inertia > 0.0,
            "partial-saturation body mass and inertia must be finite and positive"
        );
        assert!(
            body.center
                .into_iter()
                .chain(body.velocity)
                .chain([body.angular_velocity, external_angular_impulse])
                .chain(external_impulse)
                .all(f64::is_finite),
            "partial-saturation body state and impulses must be finite"
        );
        assert_eq!(
            self.collision,
            CollisionModel2::Bgk,
            "finite-inertia partial saturation currently requires BGK collision"
        );
        assert!(
            self.flags
                .iter()
                .all(|&flag| matches!(flag, Cell::Fluid | Cell::Wall)),
            "finite-inertia partial saturation requires a fluid/wall domain"
        );
        assert_eq!(
            solid_fractions.len(),
            self.f.len(),
            "partial-saturation solid fractions must cover the grid"
        );
        let point_velocity = |index: usize, velocity: [f64; 2], angular_velocity: f64| {
            let r = [index % self.nx, index / self.nx];
            [
                (-angular_velocity).mul_add(r[1] as f64 - body.center[1], velocity[0]),
                angular_velocity.mul_add(r[0] as f64 - body.center[0], velocity[1]),
            ]
        };
        let mut cells: Vec<_> = solid_fractions
            .iter()
            .enumerate()
            .map(|(index, &fraction)| {
                let velocity = if fraction > 0.0 {
                    point_velocity(index, body.velocity, body.angular_velocity)
                } else {
                    [0.0; 2]
                };
                PartialSaturationCell2::new(fraction, velocity)
            })
            .collect();
        self.validate_partial_saturation_fields(&cells, body.center);

        let mut matrix = [0.0; 9];
        let mut increment = [
            external_impulse[0],
            external_impulse[1],
            external_angular_impulse,
        ];
        for (index, cell) in cells.iter().copied().enumerate() {
            if cell.solid_fraction == 0.0 {
                continue;
            }
            let fluid = self.moments(index);
            let weight = cell.coupling_weight(self.tau[index]) * fluid.rho;
            let r = [index % self.nx, index / self.nx];
            let rx = r[0] as f64 - body.center[0];
            let ry = r[1] as f64 - body.center[1];
            let slip = [
                fluid.u[0] - cell.solid_velocity[0],
                fluid.u[1] - cell.solid_velocity[1],
            ];
            let half_weight = 0.5 * weight;
            matrix[0] += half_weight;
            matrix[2] -= half_weight * ry;
            matrix[5] += half_weight * rx;
            matrix[8] += half_weight * rx.mul_add(rx, ry * ry);
            increment[0] = weight.mul_add(slip[0], increment[0]);
            increment[1] = weight.mul_add(slip[1], increment[1]);
            increment[2] = weight.mul_add(rx.mul_add(slip[1], -ry * slip[0]), increment[2]);
        }
        matrix[0] += body.mass;
        matrix[4] = matrix[0];
        matrix[6] = matrix[2];
        matrix[7] = matrix[5];
        matrix[8] += body.inertia;
        assert!(
            matrix.into_iter().chain(increment).all(f64::is_finite),
            "partial-saturation rigid response overflowed"
        );
        fs_la::factor::cholesky(&matrix, 3)
            .expect("partial-saturation rigid inertia must be numerically positive definite")
            .solve(&mut increment);
        let midpoint = [
            body.velocity[0] + 0.5 * increment[0],
            body.velocity[1] + 0.5 * increment[1],
        ];
        let after = [
            body.velocity[0] + increment[0],
            body.velocity[1] + increment[1],
        ];
        let angular_midpoint = body.angular_velocity + 0.5 * increment[2];
        let angular_after = body.angular_velocity + increment[2];
        for velocity in [body.velocity, midpoint, after] {
            assert!(
                velocity[0].mul_add(velocity[0], velocity[1] * velocity[1])
                    < MAX_REGULARIZED_BOUNDARY_SPEED_SQ,
                "partial-saturation body translation exceeds the low-Mach envelope"
            );
        }
        assert!(
            [angular_midpoint, angular_after]
                .into_iter()
                .all(f64::is_finite),
            "partial-saturation body rotation must remain finite"
        );
        for (index, cell) in cells.iter_mut().enumerate() {
            if cell.solid_fraction > 0.0 {
                // Admit the endpoint as well as the velocity actually used by
                // the fluid, before publishing either subsystem's state.
                let _ = PartialSaturationCell2::new(
                    cell.solid_fraction,
                    point_velocity(index, after, angular_after),
                );
                *cell = PartialSaturationCell2::new(
                    cell.solid_fraction,
                    point_velocity(index, midpoint, angular_midpoint),
                );
            }
        }

        let mut proposal = Vec::new();
        let hydrodynamic =
            self.collide_into_with_partial_saturation(&mut proposal, &cells, body.center);
        // Read the accepted velocity changes, including their final rounding.
        // A small algebraic increment can be unrepresentable beside a large
        // initial velocity; the residual must not hide that lost impulse.
        let accepted_increment = [
            after[0] - body.velocity[0],
            after[1] - body.velocity[1],
            angular_after - body.angular_velocity,
        ];
        let kinetic_energy_change = 0.5
            * body.mass
            * (accepted_increment[0] * (after[0] + body.velocity[0])
                + accepted_increment[1] * (after[1] + body.velocity[1]))
            + 0.5 * body.inertia * accepted_increment[2] * (angular_after + body.angular_velocity);
        let external_work = external_impulse[0]
            .mul_add(midpoint[0], external_impulse[1] * midpoint[1])
            + external_angular_impulse * angular_midpoint;
        let momentum_residual = [
            body.mass * accepted_increment[0] - external_impulse[0] - hydrodynamic.solid_impulse[0],
            body.mass * accepted_increment[1] - external_impulse[1] - hydrodynamic.solid_impulse[1],
            body.inertia * accepted_increment[2]
                - external_angular_impulse
                - hydrodynamic.solid_angular_impulse,
        ];
        assert!(
            [kinetic_energy_change, external_work]
                .into_iter()
                .chain(momentum_residual)
                .all(f64::is_finite),
            "partial-saturation body energy and momentum must remain finite"
        );
        let receipt = PartialSaturationBodyExchange2 {
            hydrodynamic,
            velocity_midpoint: midpoint,
            angular_velocity_midpoint: angular_midpoint,
            kinetic_energy_change,
            external_work,
            momentum_residual,
        };
        *post = proposal;
        body.velocity = after;
        body.angular_velocity = angular_after;
        receipt
    }

    /// Source cell for pull-streaming direction `q` into (x, y);
    /// `None` when the pull crosses a non-periodic boundary (treated
    /// as wall bounce-back).
    #[must_use]
    pub fn source(&self, x: usize, y: usize, q: usize) -> Option<usize> {
        let (ex, ey) = E[q];
        let sx = match ex {
            1 => {
                if x == 0 {
                    if self.periodic_x {
                        self.nx - 1
                    } else {
                        return None;
                    }
                } else {
                    x - 1
                }
            }
            -1 => {
                if x + 1 == self.nx {
                    if self.periodic_x {
                        0
                    } else {
                        return None;
                    }
                } else {
                    x + 1
                }
            }
            _ => x,
        };
        let sy = match ey {
            1 => {
                if y == 0 {
                    if self.periodic_y {
                        self.ny - 1
                    } else {
                        return None;
                    }
                } else {
                    y - 1
                }
            }
            -1 => {
                if y + 1 == self.ny {
                    if self.periodic_y {
                        0
                    } else {
                        return None;
                    }
                } else {
                    y + 1
                }
            }
            _ => y,
        };
        Some(self.idx(sx, sy))
    }

    fn validate_stream_input(&self, post: &[[f64; Q]]) {
        assert!(
            post.len() >= self.nx * self.ny,
            "post-collision populations must cover every grid cell"
        );
    }

    fn validate_partial_saturation_fields(
        &self,
        cells: &[PartialSaturationCell2],
        moment_origin: [f64; 2],
    ) {
        assert!(
            self.nx > 0 && self.ny > 0,
            "partial-saturation grid dimensions must be positive"
        );
        let cell_count = self
            .nx
            .checked_mul(self.ny)
            .expect("D2Q9 partial-saturation grid size overflowed");
        assert_eq!(
            cells.len(),
            cell_count,
            "partial-saturation field length must match the grid"
        );
        assert_eq!(
            self.flags.len(),
            cell_count,
            "partial-saturation grid flags must cover the grid"
        );
        assert_eq!(
            self.f.len(),
            cell_count,
            "partial-saturation populations must cover the grid"
        );
        assert_eq!(
            self.tau.len(),
            cell_count,
            "partial-saturation relaxation times must cover the grid"
        );
        assert_eq!(
            self.fext.len(),
            cell_count,
            "partial-saturation external forces must cover the grid"
        );
        assert!(
            moment_origin.into_iter().all(f64::is_finite),
            "partial-saturation moment origin must be finite"
        );
        assert!(
            self.g.into_iter().all(f64::is_finite),
            "partial-saturation acceleration must be finite"
        );
        assert_eq!(
            self.collision,
            CollisionModel2::Bgk,
            "partial saturation currently requires BGK collision"
        );

        for (index, cell) in cells.iter().copied().enumerate() {
            assert!(
                self.f[index].into_iter().all(f64::is_finite),
                "partial-saturation populations at cell {index} must be finite"
            );
            if matches!(self.flags[index], Cell::Fluid | Cell::Interface) {
                let (density, momentum) = raw_population_moments(&self.f[index]);
                assert!(
                    density.is_finite()
                        && density > 0.0
                        && momentum.into_iter().all(f64::is_finite),
                    "partial-saturation active cell {index} requires positive finite density and finite momentum"
                );
                assert!(
                    self.tau[index].is_finite() && self.tau[index] > 0.5,
                    "partial-saturation active cell {index} requires finite tau greater than 0.5"
                );
                let force = [
                    self.g[0].mul_add(density, self.fext[index][0]),
                    self.g[1].mul_add(density, self.fext[index][1]),
                ];
                assert!(
                    self.fext[index].into_iter().all(f64::is_finite)
                        && force.into_iter().all(f64::is_finite)
                        && (0..2).all(|axis| {
                            ((momentum[axis] + 0.5 * force[axis]) / density).is_finite()
                        }),
                    "partial-saturation active cell {index} requires finite force and velocity"
                );
            }
            assert!(
                cell.solid_fraction <= 0.0 || self.flags[index] == Cell::Fluid,
                "partial saturation may be positive only on fluid cell {index}"
            );
        }
    }

    fn validate_measured_walls(&self, measured_walls: &[bool]) {
        assert_eq!(
            measured_walls.len(),
            self.nx * self.ny,
            "measured-wall mask length must match the grid"
        );
        for (index, (&measured, &flag)) in measured_walls.iter().zip(&self.flags).enumerate() {
            assert!(
                !measured || flag == Cell::Wall,
                "measured-wall mask selects non-wall cell {index}"
            );
        }
    }

    fn validate_moving_wall_fields(&self, wall_velocities: &[[f64; 2]], moment_origin: [f64; 2]) {
        assert_eq!(
            wall_velocities.len(),
            self.nx * self.ny,
            "moving-wall velocity field length must match the grid"
        );
        assert!(
            moment_origin.into_iter().all(f64::is_finite),
            "moving-wall moment origin must be finite"
        );
        for (index, (&velocity, &flag)) in wall_velocities.iter().zip(&self.flags).enumerate() {
            assert!(
                velocity.into_iter().all(f64::is_finite),
                "moving-wall velocity at cell {index} must be finite"
            );
            let speed_sq = velocity[0].mul_add(velocity[0], velocity[1] * velocity[1]);
            assert!(
                speed_sq < MAX_REGULARIZED_BOUNDARY_SPEED_SQ,
                "moving-wall velocity at cell {index} exceeds the low-Mach admission envelope"
            );
            assert!(
                flag == Cell::Wall || velocity == [0.0; 2],
                "moving-wall velocity field assigns motion to non-wall cell {index}"
            );
        }
    }

    fn validate_moving_wall_post(&self, post: &[[f64; Q]], wall_velocities: &[[f64; 2]]) {
        self.validate_stream_input(post);
        for y in 0..self.ny {
            for x in 0..self.nx {
                let i = self.idx(x, y);
                if !matches!(self.flags[i], Cell::Fluid | Cell::Interface) {
                    continue;
                }
                let mut needs_density = false;
                for q in 0..Q {
                    let Some(source) = self.source(x, y, q) else {
                        continue;
                    };
                    if self.flags[source] != Cell::Wall {
                        continue;
                    }
                    assert!(
                        post[i][OPP[q]].is_finite(),
                        "moving-wall outgoing population must be finite"
                    );
                    needs_density |= wall_velocities[source] != [0.0; 2];
                }
                if needs_density {
                    let rho_post = post[i].iter().sum::<f64>();
                    assert!(
                        rho_post.is_finite() && rho_post > 0.0,
                        "moving-wall bounce-back requires positive finite post-collision density"
                    );
                }
            }
        }
    }

    fn validate_curved_moving_wall_fields(
        &self,
        wall_links: &[[Option<CurvedMovingWallLink2>; Q]],
        moment_origin: [f64; 2],
    ) {
        assert_eq!(
            wall_links.len(),
            self.nx * self.ny,
            "curved-wall link field length must match the grid"
        );
        assert!(
            moment_origin.into_iter().all(f64::is_finite),
            "curved-wall moment origin must be finite"
        );
        for y in 0..self.ny {
            for x in 0..self.nx {
                let index = self.idx(x, y);
                let active = matches!(self.flags[index], Cell::Fluid | Cell::Interface);
                for q in 0..Q {
                    let wall_source = active
                        .then(|| self.source(x, y, q))
                        .flatten()
                        .filter(|&source| self.flags[source] == Cell::Wall);
                    match (wall_source, wall_links[index][q]) {
                        (Some(_), Some(link)) => {
                            assert!(
                                link.fraction.is_finite()
                                    && link.fraction > 0.0
                                    && link.fraction <= 1.0,
                                "curved-wall link fraction at cell {index}, direction {q} must be finite and in (0, 1]"
                            );
                            assert!(
                                link.wall_velocity.into_iter().all(f64::is_finite),
                                "curved-wall velocity at cell {index}, direction {q} must be finite"
                            );
                            let speed_sq = link.wall_velocity[0].mul_add(
                                link.wall_velocity[0],
                                link.wall_velocity[1] * link.wall_velocity[1],
                            );
                            assert!(
                                speed_sq < MAX_REGULARIZED_BOUNDARY_SPEED_SQ,
                                "curved-wall velocity at cell {index}, direction {q} exceeds the low-Mach admission envelope"
                            );
                        }
                        (Some(_), None) => panic!(
                            "curved-wall geometry omits wall link at cell {index}, direction {q}"
                        ),
                        (None, Some(_)) => panic!(
                            "curved-wall geometry assigns a link without a wall at cell {index}, direction {q}"
                        ),
                        (None, None) => {}
                    }
                }
            }
        }
    }

    fn validate_curved_moving_wall_post(
        &self,
        post: &[[f64; Q]],
        wall_links: &[[Option<CurvedMovingWallLink2>; Q]],
    ) {
        self.validate_stream_input(post);
        for y in 0..self.ny {
            for x in 0..self.nx {
                let index = self.idx(x, y);
                if !matches!(self.flags[index], Cell::Fluid | Cell::Interface) {
                    continue;
                }
                let mut needs_density = false;
                for q in 0..Q {
                    let Some(link) = wall_links[index][q] else {
                        continue;
                    };
                    assert!(
                        post[index][OPP[q]].is_finite(),
                        "curved-wall outgoing population at cell {index}, direction {q} must be finite"
                    );
                    if link.fraction < 0.5 {
                        let far = self.source(x, y, OPP[q]).unwrap_or_else(|| {
                            panic!(
                                "curved-wall short-link branch at cell {index}, direction {q} requires an in-domain far-fluid donor"
                            )
                        });
                        assert!(
                            matches!(self.flags[far], Cell::Fluid | Cell::Interface),
                            "curved-wall short-link branch at cell {index}, direction {q} requires a far-fluid donor"
                        );
                        assert!(
                            post[far][OPP[q]].is_finite(),
                            "curved-wall far-fluid population at cell {index}, direction {q} must be finite"
                        );
                    } else if link.fraction > 0.5 {
                        assert!(
                            post[index][q].is_finite(),
                            "curved-wall long-link population at cell {index}, direction {q} must be finite"
                        );
                    }
                    needs_density |= link.wall_velocity != [0.0; 2];
                }
                if needs_density {
                    let rho_post = post[index].iter().sum::<f64>();
                    assert!(
                        rho_post.is_finite() && rho_post > 0.0,
                        "curved moving-wall bounce-back requires positive finite post-collision density"
                    );
                }
            }
        }
    }

    fn validate_regularized_x(&self, boundary: RegularizedX2<'_>) {
        assert!(
            self.nx >= 3,
            "D2Q9 x-open flow requires at least three columns"
        );
        assert!(!self.periodic_x, "D2Q9 x-open flow requires non-periodic x");
        let pressure_faces = !matches!(boundary, RegularizedX2::VelocityPressure(_));
        if let RegularizedX2::PressureProfile(profile) = boundary {
            assert_eq!(
                profile.min_densities.len(),
                self.ny,
                "D2Q9 pressure-profile length must match grid.ny"
            );
        }
        if !self.periodic_y {
            assert!(
                pressure_faces && self.ny >= 3,
                "D2Q9 non-periodic y pressure flow requires two wall rows and a fluid row"
            );
            assert!(
                (0..self.nx).all(|x| {
                    self.flags[self.idx(x, 0)] == Cell::Wall
                        && self.flags[self.idx(x, self.ny - 1)] == Cell::Wall
                }),
                "D2Q9 non-periodic y pressure flow requires complete stationary wall rows"
            );
        }
        assert!(
            self.fext.len() == self.nx * self.ny
                && self
                    .g
                    .iter()
                    .chain(self.fext.iter().flatten())
                    .all(|f| f.is_finite()),
            "D2Q9 regularized open boundaries require complete finite forcing"
        );
        if self.g != [0.0; 2] {
            for (cell, populations) in self.f.iter().enumerate() {
                if matches!(self.flags[cell], Cell::Fluid | Cell::Interface) {
                    let rho = populations.iter().sum::<f64>();
                    assert!(rho.is_finite() && rho > 0.0, "invalid forced cell density");
                    self.regularized_force(cell, rho);
                }
            }
        }
        let mut has_open_face = [false; 2];
        for y in 0..self.ny {
            for (side, (face_x, donor_x)) in
                [(0, 1), (self.nx - 1, self.nx - 2)].into_iter().enumerate()
            {
                let face = self.idx(face_x, y);
                let donor = self.idx(donor_x, y);
                let fluid = self.flags[face] == Cell::Fluid;
                assert!(
                    (fluid && self.flags[donor] == Cell::Fluid)
                        || (pressure_faces
                            && self.flags[face] == Cell::Wall
                            && self.flags[donor] == Cell::Wall),
                    "D2Q9 pressure face and first-interior row must both be fluid or both wall"
                );
                has_open_face[side] |= fluid;
                if fluid {
                    let density = if side == 0 {
                        boundary.min_density(y)
                    } else {
                        Some(boundary.max_density(y))
                    };
                    if let Some(density) = density {
                        self.regularized_force(face, density);
                    }
                }
            }
        }
        assert!(
            has_open_face.into_iter().all(|open| open),
            "D2Q9 pressure flow requires an open fluid row on each x face"
        );
    }

    fn regularized_force(&self, index: usize, rho: f64) -> [f64; 2] {
        let force = core::array::from_fn(|d| self.g[d].mul_add(rho, self.fext[index][d]));
        assert!(
            force.iter().all(|f| f.is_finite()),
            "D2Q9 open-face total force overflow"
        );
        force
    }

    fn regularized_source(
        &self,
        index: usize,
        populations: &[f64; Q],
    ) -> (f64, [f64; 2], [[f64; 2]; 2]) {
        let (rho, momentum) = raw_population_moments(populations);
        assert!(
            rho.is_finite() && rho > 0.0,
            "invalid D2Q9 open-face source density"
        );
        let force = self.regularized_force(index, rho);
        let velocity = core::array::from_fn(|d| (momentum[d] + 0.5 * force[d]) / rho);
        assert!(
            velocity.iter().all(|u| u.is_finite())
                && velocity.iter().map(|u| u * u).sum::<f64>() < MAX_REGULARIZED_BOUNDARY_SPEED_SQ,
            "D2Q9 open-face source exceeds the low-Mach boundary envelope"
        );
        let [sxx, sxy, syy] = if force == [0.0; 2] {
            nonequilibrium_stress(
                populations,
                &crate::equilibrium(rho, velocity[0], velocity[1]),
            )
        } else {
            force_corrected_stress(populations, rho, velocity, force)
        };
        (rho, velocity, [[sxx, sxy], [sxy, syy]])
    }

    fn regularized_face_populations(
        &self,
        index: usize,
        rho: f64,
        velocity: [f64; 2],
        stress: [[f64; 2]; 2],
    ) -> [f64; Q] {
        let mut populations = regularized_populations(rho, velocity, stress);
        // The regularized tensor belongs to the physical population f + S/2.
        // Rebind only after reconstruction, using the actual destination mass.
        let force = self.regularized_force(index, populations.iter().sum());
        if force != [0.0; 2] {
            crate::thermal::forcing::reframe2(&mut populations, velocity, [0.0; 2], force);
        }
        let density = populations.iter().sum::<f64>();
        assert!(
            density.is_finite() && density > 0.0 && populations.iter().all(|f| f.is_finite()),
            "D2Q9 regularized open-face populations must be finite with positive density"
        );
        populations
    }

    fn prepare_regularized_x(&self, post: &mut Vec<[f64; Q]>, boundary: RegularizedX2<'_>) {
        // Read the same native pulls that streaming will publish. Appended
        // face candidates reuse collision scratch and admit every row before
        // any accepted population is changed, including a late-row refusal.
        post.reserve(2 * self.ny);
        for y in 0..self.ny {
            let inlet = self.idx(0, y);
            let outlet = self.idx(self.nx - 1, y);
            let pulled = |x, index| {
                core::array::from_fn(|q| {
                    self.stationary_pull_population(post, index, q, self.source(x, y, q))
                })
            };
            let inlet_populations = if self.flags[inlet] == Cell::Wall {
                self.f[inlet]
            } else {
                let source = self.idx(1, y);
                let (rho, velocity, stress) = self.regularized_source(source, &pulled(1, source));
                let (rho, velocity) = match boundary {
                    RegularizedX2::VelocityPressure(pair) => (rho, pair.inlet_velocity),
                    _ => (
                        boundary.min_density(y).expect("pressure face density"),
                        velocity,
                    ),
                };
                self.regularized_face_populations(inlet, rho, velocity, stress)
            };
            let outlet_populations = if self.flags[outlet] == Cell::Wall {
                self.f[outlet]
            } else {
                let source = self.idx(self.nx - 2, y);
                let (_, velocity, stress) =
                    self.regularized_source(source, &pulled(self.nx - 2, source));
                self.regularized_face_populations(outlet, boundary.max_density(y), velocity, stress)
            };
            post.extend_from_slice(&[inlet_populations, outlet_populations]);
        }
    }

    // The dry-body correction observes the identical nonpublishing pull.
    // `source` is supplied by the native owner to avoid a second lookup.
    fn stationary_pull_population(
        &self,
        post: &[[f64; Q]],
        index: usize,
        q: usize,
        source: Option<usize>,
    ) -> f64 {
        match source {
            Some(s) if matches!(self.flags[s], Cell::Wall | Cell::Gas) => post[index][OPP[q]],
            Some(s) => post[s][q],
            None => post[index][OPP[q]],
        }
    }

    fn stream_from_inner(
        &mut self,
        post: &[[f64; Q]],
        measured_walls: Option<&[bool]>,
    ) -> MomentumExchange2 {
        let mut receipt = MomentumExchange2::default();
        for y in 0..self.ny {
            for x in 0..self.nx {
                let i = self.idx(x, y);
                if !matches!(self.flags[i], Cell::Fluid | Cell::Interface) {
                    continue;
                }
                for q in 0..Q {
                    let source = self.source(x, y, q);
                    let pulled = self.stationary_pull_population(post, i, q, source);
                    if let Some(s) = source {
                        if self.flags[s] == Cell::Wall && measured_walls.is_some_and(|mask| mask[s])
                        {
                            // Pull direction q points from the wall back into
                            // the fluid. The fluid momentum change is
                            // +2 f_post c_q, so the opposite impulse delivered
                            // to the stationary wall is -2 f_post c_q.
                            receipt.wall_impulse[0] -= 2.0 * pulled * f64::from(E[q].0);
                            receipt.wall_impulse[1] -= 2.0 * pulled * f64::from(E[q].1);
                            receipt.measured_links += 1;
                        }
                    }
                    self.f[i][q] = pulled;
                }
            }
        }
        receipt
    }

    fn stream_from_moving_wall_inner(
        &mut self,
        post: &[[f64; Q]],
        measured_walls: &[bool],
        wall_velocities: &[[f64; 2]],
        moment_origin: [f64; 2],
    ) -> MovingWallMomentumExchange2 {
        let mut receipt = MovingWallMomentumExchange2::default();
        for y in 0..self.ny {
            for x in 0..self.nx {
                let i = self.idx(x, y);
                if !matches!(self.flags[i], Cell::Fluid | Cell::Interface) {
                    continue;
                }
                let mut rho_post = None;
                for q in 0..Q {
                    let pulled = match self.source(x, y, q) {
                        Some(source) if self.flags[source] == Cell::Wall => {
                            let outgoing = post[i][OPP[q]];
                            let wall_velocity = wall_velocities[source];
                            let incoming = if wall_velocity == [0.0; 2] {
                                outgoing
                            } else {
                                let rho =
                                    *rho_post.get_or_insert_with(|| post[i].iter().sum::<f64>());
                                let e = [f64::from(E[q].0), f64::from(E[q].1)];
                                let e_dot_wall =
                                    e[0].mul_add(wall_velocity[0], e[1] * wall_velocity[1]);
                                outgoing + 2.0 * W[q] * rho * e_dot_wall / CS2
                            };

                            if measured_walls[source] {
                                let e = [f64::from(E[q].0), f64::from(E[q].1)];
                                let wall_impulse = if wall_velocity == [0.0; 2] {
                                    [-2.0 * outgoing * e[0], -2.0 * outgoing * e[1]]
                                } else {
                                    [
                                        (-e[0] - wall_velocity[0]) * outgoing
                                            - (e[0] - wall_velocity[0]) * incoming,
                                        (-e[1] - wall_velocity[1]) * outgoing
                                            - (e[1] - wall_velocity[1]) * incoming,
                                    ]
                                };
                                let fluid_population_impulse =
                                    [e[0] * (incoming + outgoing), e[1] * (incoming + outgoing)];
                                let fluid_mass_change = incoming - outgoing;
                                let wall_velocity_mass_impulse = [
                                    wall_velocity[0] * fluid_mass_change,
                                    wall_velocity[1] * fluid_mass_change,
                                ];
                                let link_offset = [
                                    (x as f64 - 0.5 * e[0]) - moment_origin[0],
                                    (y as f64 - 0.5 * e[1]) - moment_origin[1],
                                ];

                                receipt.wall_impulse[0] += wall_impulse[0];
                                receipt.wall_impulse[1] += wall_impulse[1];
                                receipt.fluid_population_impulse[0] += fluid_population_impulse[0];
                                receipt.fluid_population_impulse[1] += fluid_population_impulse[1];
                                receipt.fluid_mass_change += fluid_mass_change;
                                receipt.wall_velocity_mass_impulse[0] +=
                                    wall_velocity_mass_impulse[0];
                                receipt.wall_velocity_mass_impulse[1] +=
                                    wall_velocity_mass_impulse[1];
                                receipt.wall_angular_impulse += link_offset[0] * wall_impulse[1]
                                    - link_offset[1] * wall_impulse[0];
                                receipt.fluid_population_angular_impulse += link_offset[0]
                                    * fluid_population_impulse[1]
                                    - link_offset[1] * fluid_population_impulse[0];
                                receipt.wall_velocity_mass_angular_impulse += link_offset[0]
                                    * wall_velocity_mass_impulse[1]
                                    - link_offset[1] * wall_velocity_mass_impulse[0];
                                receipt.wall_work += wall_impulse[0]
                                    .mul_add(wall_velocity[0], wall_impulse[1] * wall_velocity[1]);
                                receipt.measured_links += 1;
                            }
                            incoming
                        }
                        Some(source) if self.flags[source] == Cell::Gas => post[i][OPP[q]],
                        Some(source) => post[source][q],
                        None => post[i][OPP[q]],
                    };
                    self.f[i][q] = pulled;
                }
            }
        }
        receipt
    }

    fn stream_from_curved_moving_wall_inner(
        &mut self,
        post: &[[f64; Q]],
        measured_walls: &[bool],
        wall_links: &[[Option<CurvedMovingWallLink2>; Q]],
        moment_origin: [f64; 2],
    ) -> MovingWallMomentumExchange2 {
        let mut receipt = MovingWallMomentumExchange2::default();
        for y in 0..self.ny {
            for x in 0..self.nx {
                let index = self.idx(x, y);
                if !matches!(self.flags[index], Cell::Fluid | Cell::Interface) {
                    continue;
                }
                let mut rho_post = None;
                for q in 0..Q {
                    let pulled = match self.source(x, y, q) {
                        Some(source) if self.flags[source] == Cell::Wall => {
                            let link = wall_links[index][q].expect(
                                "validated curved-wall geometry must cover every wall link",
                            );
                            let fraction = link.fraction;
                            let wall_velocity = link.wall_velocity;
                            let outgoing = post[index][OPP[q]];
                            let e = [f64::from(E[q].0), f64::from(E[q].1)];
                            let moving_correction = if wall_velocity == [0.0; 2] {
                                0.0
                            } else {
                                let rho = *rho_post
                                    .get_or_insert_with(|| post[index].iter().sum::<f64>());
                                let e_dot_wall =
                                    e[0].mul_add(wall_velocity[0], e[1] * wall_velocity[1]);
                                2.0 * W[q] * rho * e_dot_wall / CS2
                            };
                            let incoming = if fraction == 0.5 {
                                // Preserve the established halfway operation tree exactly.
                                outgoing + moving_correction
                            } else if fraction < 0.5 {
                                let far = self.source(x, y, OPP[q]).expect(
                                    "validated curved-wall short link must have a far-fluid donor",
                                );
                                2.0 * fraction * outgoing
                                    + (1.0 - 2.0 * fraction) * post[far][OPP[q]]
                                    + moving_correction
                            } else {
                                let denominator = 2.0 * fraction;
                                (outgoing + moving_correction) / denominator
                                    + ((denominator - 1.0) / denominator) * post[index][q]
                            };

                            if measured_walls[source] {
                                let wall_impulse = if fraction == 0.5 && wall_velocity == [0.0; 2] {
                                    // Preserve the established stationary-halfway bits.
                                    [-2.0 * outgoing * e[0], -2.0 * outgoing * e[1]]
                                } else {
                                    [
                                        (-e[0] - wall_velocity[0]) * outgoing
                                            - (e[0] - wall_velocity[0]) * incoming,
                                        (-e[1] - wall_velocity[1]) * outgoing
                                            - (e[1] - wall_velocity[1]) * incoming,
                                    ]
                                };
                                let fluid_population_impulse =
                                    [e[0] * (incoming + outgoing), e[1] * (incoming + outgoing)];
                                let fluid_mass_change = incoming - outgoing;
                                let wall_velocity_mass_impulse = [
                                    wall_velocity[0] * fluid_mass_change,
                                    wall_velocity[1] * fluid_mass_change,
                                ];
                                let link_offset = [
                                    (x as f64 - fraction * e[0]) - moment_origin[0],
                                    (y as f64 - fraction * e[1]) - moment_origin[1],
                                ];

                                receipt.wall_impulse[0] += wall_impulse[0];
                                receipt.wall_impulse[1] += wall_impulse[1];
                                receipt.fluid_population_impulse[0] += fluid_population_impulse[0];
                                receipt.fluid_population_impulse[1] += fluid_population_impulse[1];
                                receipt.fluid_mass_change += fluid_mass_change;
                                receipt.wall_velocity_mass_impulse[0] +=
                                    wall_velocity_mass_impulse[0];
                                receipt.wall_velocity_mass_impulse[1] +=
                                    wall_velocity_mass_impulse[1];
                                receipt.wall_angular_impulse += link_offset[0] * wall_impulse[1]
                                    - link_offset[1] * wall_impulse[0];
                                receipt.fluid_population_angular_impulse += link_offset[0]
                                    * fluid_population_impulse[1]
                                    - link_offset[1] * fluid_population_impulse[0];
                                receipt.wall_velocity_mass_angular_impulse += link_offset[0]
                                    * wall_velocity_mass_impulse[1]
                                    - link_offset[1] * wall_velocity_mass_impulse[0];
                                receipt.wall_work += wall_impulse[0]
                                    .mul_add(wall_velocity[0], wall_impulse[1] * wall_velocity[1]);
                                receipt.measured_links += 1;
                            }
                            incoming
                        }
                        Some(source) if self.flags[source] == Cell::Gas => post[index][OPP[q]],
                        Some(source) => post[source][q],
                        None => post[index][OPP[q]],
                    };
                    self.f[index][q] = pulled;
                }
            }
        }
        receipt
    }

    /// Stream `post` into `self.f` (fluid pull; wall and out-of-domain
    /// pulls bounce back).
    pub fn stream_from(&mut self, post: &[[f64; Q]]) {
        self.validate_stream_input(post);
        let _ = self.stream_from_inner(post, None);
    }

    /// Stream while measuring momentum delivered to selected wall cells.
    ///
    /// Only bounce-back links whose source cell is both [`Cell::Wall`] and
    /// `true` in `measured_walls` contribute. Gas-boundary and non-periodic
    /// exterior bounces are deliberately excluded.
    pub fn stream_from_with_wall_momentum(
        &mut self,
        post: &[[f64; Q]],
        measured_walls: &[bool],
    ) -> MomentumExchange2 {
        self.validate_stream_input(post);
        self.validate_measured_walls(measured_walls);
        self.stream_from_inner(post, Some(measured_walls))
    }

    /// Stream with per-wall-cell velocities and a moving-wall exchange receipt.
    ///
    /// Moving halfway bounce-back is applied to every wall cell according to
    /// `wall_velocities`; `measured_walls` only selects which links contribute
    /// to the returned receipt. Torque uses each destination-local halfway-link
    /// midpoint about `moment_origin`. All request and post-collision inputs are
    /// validated before populations are mutated.
    pub fn stream_from_with_moving_wall_momentum(
        &mut self,
        post: &[[f64; Q]],
        measured_walls: &[bool],
        wall_velocities: &[[f64; 2]],
        moment_origin: [f64; 2],
    ) -> MovingWallMomentumExchange2 {
        self.validate_measured_walls(measured_walls);
        self.validate_moving_wall_fields(wall_velocities, moment_origin);
        self.validate_moving_wall_post(post, wall_velocities);
        self.stream_from_moving_wall_inner(post, measured_walls, wall_velocities, moment_origin)
    }

    /// Stream with linear Bouzidi-Firdaouss-Lallemand off-lattice wall links.
    ///
    /// `wall_links[destination][q]` must contain exactly one description for
    /// every pull link whose source is a wall, and `None` everywhere else.
    /// Link fractions below one half interpolate the outgoing population from
    /// the destination and next fluid node; fractions above one half
    /// interpolate the two local post-collision directions. At exactly one
    /// half this is bit-compatible with
    /// [`Grid::stream_from_with_moving_wall_momentum`]. Torque is evaluated at
    /// the declared off-lattice wall intersection. The linear rule follows
    /// Bouzidi, Firdaouss, and Lallemand (2001),
    /// <https://doi.org/10.1063/1.1399290>.
    pub fn stream_from_with_curved_moving_wall_momentum(
        &mut self,
        post: &[[f64; Q]],
        measured_walls: &[bool],
        wall_links: &[[Option<CurvedMovingWallLink2>; Q]],
        moment_origin: [f64; 2],
    ) -> MovingWallMomentumExchange2 {
        self.validate_measured_walls(measured_walls);
        self.validate_curved_moving_wall_fields(wall_links, moment_origin);
        self.validate_curved_moving_wall_post(post, wall_links);
        self.stream_from_curved_moving_wall_inner(post, measured_walls, wall_links, moment_origin)
    }

    /// One plain step (no free-surface bookkeeping).
    pub fn step(&mut self, scratch: &mut Vec<[f64; Q]>) {
        self.collide_into(scratch);
        let post = std::mem::take(scratch);
        self.stream_from(&post);
        *scratch = post;
    }

    /// One BGK/Guo partially saturated collision followed by plain stream.
    ///
    /// The complete cell field and collision proposal are admitted before the
    /// grid populations advance, so a malformed request leaves both `self`
    /// and the caller's scratch buffer unchanged.
    pub fn step_with_partial_saturation(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        cells: &[PartialSaturationCell2],
        moment_origin: [f64; 2],
    ) -> PartialSaturationExchange2 {
        let receipt = self.collide_into_with_partial_saturation(scratch, cells, moment_origin);
        let post = std::mem::take(scratch);
        self.stream_from(&post);
        *scratch = post;
        receipt
    }

    /// Couple finite body inertia, then stream the same admitted populations.
    ///
    /// The body velocity kick is owned by
    /// [`Self::collide_into_with_partial_saturation_body`]. Stationary outer
    /// walls can exchange further momentum during streaming; periodic seams
    /// transport angular momentum across the coordinate cut. Those effects
    /// are separate from the immersed-body collision receipt. Geometry stays
    /// frozen; this is not a pose/rasterization integrator.
    pub fn step_with_partial_saturation_body(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        solid_fractions: &[f64],
        body: &mut PartialSaturationBody2,
        external_impulse: [f64; 2],
        external_angular_impulse: f64,
    ) -> PartialSaturationBodyExchange2 {
        let receipt = self.collide_into_with_partial_saturation_body(
            scratch,
            solid_fractions,
            body,
            external_impulse,
            external_angular_impulse,
        );
        let post = std::mem::take(scratch);
        self.stream_from(&post);
        *scratch = post;
        receipt
    }

    /// One plain step plus a raw stationary-wall momentum-exchange receipt.
    ///
    /// The mask is validated before collision, so a malformed measurement
    /// request cannot partially advance the grid.
    pub fn step_with_wall_momentum(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        measured_walls: &[bool],
    ) -> MomentumExchange2 {
        self.validate_measured_walls(measured_walls);
        self.collide_into(scratch);
        let post = std::mem::take(scratch);
        let receipt = self.stream_from_inner(&post, Some(measured_walls));
        *scratch = post;
        receipt
    }

    /// One collide-stream step with moving walls and a selected-wall receipt.
    ///
    /// The velocity field, measurement mask, moment origin, and post-collision
    /// state are all admitted before streaming can mutate `self.f`.
    pub fn step_with_moving_wall_momentum(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        measured_walls: &[bool],
        wall_velocities: &[[f64; 2]],
        moment_origin: [f64; 2],
    ) -> MovingWallMomentumExchange2 {
        self.validate_measured_walls(measured_walls);
        self.validate_moving_wall_fields(wall_velocities, moment_origin);
        self.collide_into(scratch);
        self.validate_moving_wall_post(scratch, wall_velocities);
        let post = std::mem::take(scratch);
        let receipt = self.stream_from_moving_wall_inner(
            &post,
            measured_walls,
            wall_velocities,
            moment_origin,
        );
        *scratch = post;
        receipt
    }

    /// One collide-stream step with checked linear off-lattice moving walls.
    ///
    /// The measurement mask, complete link geometry, link velocities, and
    /// moment origin are admitted before collision. The resulting
    /// post-collision populations are admitted before grid publication.
    pub fn step_with_curved_moving_wall_momentum(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        measured_walls: &[bool],
        wall_links: &[[Option<CurvedMovingWallLink2>; Q]],
        moment_origin: [f64; 2],
    ) -> MovingWallMomentumExchange2 {
        self.validate_measured_walls(measured_walls);
        self.validate_curved_moving_wall_fields(wall_links, moment_origin);
        self.collide_into(scratch);
        self.validate_curved_moving_wall_post(scratch, wall_links);
        let post = std::mem::take(scratch);
        let receipt = self.stream_from_curved_moving_wall_inner(
            &post,
            measured_walls,
            wall_links,
            moment_origin,
        );
        *scratch = post;
        receipt
    }

    fn step_regularized_x_inner(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        boundary: RegularizedX2<'_>,
        measured_walls: Option<&[bool]>,
    ) -> MomentumExchange2 {
        self.collide_into(scratch);
        let count = self.nx * self.ny;
        let scratch = RegularizedScratch2 {
            post: scratch,
            cells: count,
        };
        self.prepare_regularized_x(scratch.post, boundary);
        let receipt = self.stream_from_inner(scratch.post, measured_walls);
        for y in 0..self.ny {
            let inlet = self.idx(0, y);
            let outlet = self.idx(self.nx - 1, y);
            self.f[inlet] = scratch.post[count + 2 * y];
            self.f[outlet] = scratch.post[count + 2 * y + 1];
        }
        receipt
    }

    /// One collide-stream step followed by regularized x-face reconstruction.
    /// Held `rho*g + fext` is applied once by collision. Face velocity and
    /// extrapolated stress use the physical Guo frame, then each face restores
    /// its own half-source. All face candidates are admitted before streaming;
    /// a refusal leaves grid state unchanged but may change collision scratch.
    pub fn step_velocity_pressure_x(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        boundary: VelocityPressureX2,
    ) {
        let boundary = RegularizedX2::VelocityPressure(boundary);
        self.validate_regularized_x(boundary);
        let _ = self.step_regularized_x_inner(scratch, boundary, None);
    }

    /// Regularized x-flow step plus a selected-wall momentum receipt.
    ///
    /// Grid topology, periodicity, forcing, and the wall mask are validated
    /// before collision, so a refused request cannot partially advance state.
    pub fn step_velocity_pressure_x_with_wall_momentum(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        boundary: VelocityPressureX2,
        measured_walls: &[bool],
    ) -> MomentumExchange2 {
        self.validate_measured_walls(measured_walls);
        let boundary = RegularizedX2::VelocityPressure(boundary);
        self.validate_regularized_x(boundary);
        self.step_regularized_x_inner(scratch, boundary, Some(measured_walls))
    }

    /// Advance flow driven by the two prescribed face pressures.
    ///
    /// Both faces copy the physical Guo velocity and stress from their interior
    /// neighbor and restore their own `rho*g + fext` half-source. Collision
    /// applies forcing once. All face candidates are admitted before streaming;
    /// refusal leaves the grid unchanged. Collision scratch is reused, with
    /// O(ny) additional capacity and its original field extent on return.
    pub fn step_pressure_x(&mut self, scratch: &mut Vec<[f64; Q]>, boundary: PressureX2) {
        let boundary = RegularizedX2::Pressure(boundary);
        self.validate_regularized_x(boundary);
        let _ = self.step_regularized_x_inner(scratch, boundary, None);
    }

    /// Advance with a prescribed pressure density at every y on each x face.
    ///
    /// This is the spatially resolved counterpart of [`Self::step_pressure_x`].
    /// Complete transverse wall rows support pressure-driven channels and
    /// transverse hydrostatics. Wall face/donor pairs retain their populations;
    /// all fluid candidates are prepared before any grid state changes.
    pub fn step_pressure_profile_x(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        boundary: PressureProfileX2<'_>,
    ) {
        let boundary = RegularizedX2::PressureProfile(boundary);
        self.validate_regularized_x(boundary);
        let _ = self.step_regularized_x_inner(scratch, boundary, None);
    }

    /// Pressure-driven x-flow step with the original selected-wall impulse.
    ///
    /// The wall mask and prescribed-pressure forcing are admitted before
    /// collision. The receipt measures only selected stationary wall links;
    /// prescribed-pressure faces are separate open boundaries.
    pub fn step_pressure_x_with_wall_momentum(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        boundary: PressureX2,
        measured_walls: &[bool],
    ) -> MomentumExchange2 {
        self.validate_measured_walls(measured_walls);
        let boundary = RegularizedX2::Pressure(boundary);
        self.validate_regularized_x(boundary);
        self.step_regularized_x_inner(scratch, boundary, Some(measured_walls))
    }

    /// Spatial pressure step with the original selected-wall link impulse.
    ///
    /// The receipt records stationary bounce-back before face reconstruction.
    /// Reservoir reconstruction supplies a separate open-boundary momentum
    /// exchange, including at fluid cells adjacent to transverse walls.
    pub fn step_pressure_profile_x_with_wall_momentum(
        &mut self,
        scratch: &mut Vec<[f64; Q]>,
        boundary: PressureProfileX2<'_>,
        measured_walls: &[bool],
    ) -> MomentumExchange2 {
        self.validate_measured_walls(measured_walls);
        let boundary = RegularizedX2::PressureProfile(boundary);
        self.validate_regularized_x(boundary);
        self.step_regularized_x_inner(scratch, boundary, Some(measured_walls))
    }
}

fn regularized_populations(rho: f64, velocity: [f64; 2], stress: [[f64; 2]; 2]) -> [f64; Q] {
    let mut populations = crate::equilibrium(rho, velocity[0], velocity[1]);
    let coefficient = 1.0 / (2.0 * CS2 * CS2);
    for q in 0..Q {
        let e = [f64::from(E[q].0), f64::from(E[q].1)];
        let mut contraction = 0.0;
        for row in 0..2 {
            for column in 0..2 {
                let isotropic = if row == column { CS2 } else { 0.0 };
                contraction += (e[row] * e[column] - isotropic) * stress[row][column];
            }
        }
        populations[q] += coefficient * W[q] * contraction;
    }
    populations
}

/// Full planar strain-rate magnitude `sqrt(2 D:D)` of one cell from its
/// non-equilibrium populations. This diagnostic includes volume change;
/// constitutive shear viscosity instead uses the three-dimensional deviatoric
/// invariant, as documented by [`crate::rheology::Rheology`]. `feq` must match
/// the cell's moments. This raw estimator is for unforced populations with
/// tied trace/shear relaxation; Guo-forced consumers must restore the
/// half-source stress before extracting strain.
#[must_use]
pub fn shear_rate(f: &[f64; Q], feq: &[f64; Q], rho: f64, tau: f64) -> f64 {
    shear_rate_from_stress(nonequilibrium_stress(f, feq), rho, tau)
}

fn nonequilibrium_stress(f: &[f64; Q], feq: &[f64; Q]) -> [f64; 3] {
    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    let mut syy = 0.0f64;
    for q in 0..Q {
        let neq = f[q] - feq[q];
        let (ex, ey) = (f64::from(E[q].0), f64::from(E[q].1));
        sxx += ex * ex * neq;
        sxy += ex * ey * neq;
        syy += ey * ey * neq;
    }
    [sxx, sxy, syy]
}

fn shear_rate_from_stress([sxx, sxy, syy]: [f64; 3], rho: f64, tau: f64) -> f64 {
    // S_ab = −(3 / (2 ρ τ)) Π_ab^neq   (c_s² = 1/3).
    let c = -3.0 / (2.0 * rho * tau);
    let (sxx, sxy, syy) = (c * sxx, c * sxy, c * syy);
    let ss = 2.0f64.mul_add(sxy * sxy, sxx.mul_add(sxx, syy * syy));
    (2.0 * ss).sqrt()
}

/// Molecular strain rate in the physical Guo frame. `u` includes the
/// half-force velocity correction; `force` is total force density, including
/// `rho * g`, without the collision prefactor `1 - 1/(2 tau)`.
///
/// The raw source's second moment is `u F^T + F u^T`, so correcting the three
/// independent tensor entries avoids a second population loop and temporary
/// source array. See Premnath, Pattison and Banerjee, arXiv:0901.2786,
/// equations (5), (7) and (B23).
#[cfg(test)]
pub(crate) fn force_corrected_shear_rate(
    f: &[f64; Q],
    rho: f64,
    u: [f64; 2],
    force: [f64; 2],
    tau: f64,
) -> f64 {
    shear_rate_from_stress(force_corrected_stress(f, rho, u, force), rho, tau)
}

/// Physical second-order non-equilibrium stress, including the Guo
/// half-source correction. Keeping the tensor permits independent bulk and
/// deviatoric relaxation when a collision model does not use one BGK rate.
pub(crate) fn force_corrected_stress(
    f: &[f64; Q],
    rho: f64,
    u: [f64; 2],
    force: [f64; 2],
) -> [f64; 3] {
    let [sxx, sxy, syy] = nonequilibrium_stress(f, &crate::equilibrium(rho, u[0], u[1]));
    [
        sxx + u[0] * force[0],
        sxy + 0.5 * (u[0] * force[1] + u[1] * force[0]),
        syy + u[1] * force[1],
    ]
}

/// Physical material strain for planar flow, embedded with `D_zz = 0`.
/// The material owner defines shear as `sqrt(2 dev_3(D):dev_3(D))`; removing
/// the two-dimensional trace instead would discard real planar extension.
///
/// For tied relaxation, return its tau-weighted shear and dilation invariants.
/// For independent trace relaxation, the first entry is the numerator of the
/// in-plane trace-free rate and the second is `sqrt(2/3)|div(u)|`, already
/// divided by bulk tau. The material root then combines the first / shear tau
/// with the second / sqrt(2), since
/// `2 dev_3(D):dev_3(D) = 4(D_dev2,xx^2 + D_xy^2) + div(u)^2/3`.
/// Native and source-backed rheology share this invariant; the collision and
/// full-strain heating conventions remain separate.
pub(crate) fn material_strain_components2(
    f: &[f64; Q],
    rho: f64,
    u: [f64; 2],
    force: [f64; 2],
    central_bulk_tau: Option<f64>,
) -> [f64; 2] {
    let [sxx, sxy, syy] = force_corrected_stress(f, rho, u, force);
    let mean = 0.5 * sxx + 0.5 * syy;
    let (xx, yy) = if central_bulk_tau.is_some() {
        let difference = 0.5 * sxx - 0.5 * syy;
        (difference, -difference)
    } else {
        (sxx, syy)
    };
    // Pi = -2 rho cs² tau D. Reuse the physical material tensor invariant,
    // retaining tensor shear (D_xy, not the engineering rate 2 D_xy).
    let shear = crate::kinematics::deviatoric_rate3([
        -1.5 * (xx / rho),
        -1.5 * (yy / rho),
        0.0,
        -1.5 * (sxy / rho),
        0.0,
        0.0,
    ]);
    let dilation = (mean / rho).abs() * 6.0_f64.sqrt() / central_bulk_tau.unwrap_or(1.0);
    [shear, dilation]
}
