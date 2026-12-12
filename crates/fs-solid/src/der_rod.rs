//! 1D Discrete Elastic Rods (`DerCableComponent`, Bergou et al. 2008 / 2010)
//! with circular and rectangular St. Venant cross-sections, per-edge axial
//! twist DOFs, time-parallel Bishop reference frames `(u_e, v_e)`, exact
//! analytical elastic gradients, banded discrete-metric damped implicit stepping
//! (`M + h D + h^2 K`), and optional frozen `fs-ports::Component` v1 integration
//! (bead `frankensim-mujoco-robotics-k6d9k.38`, feature `der-rods`).
//!
//! # Physics & Frame-Scaling Invariance
//!
//! For an open chain of `n_vert >= 3` vertices (`n_edge = n_vert - 1` edges,
//! `n_hinge = n_vert - 2` interior hinges):
//! - Curvature binormal at hinge `h = (x_h, x_{h+1}, x_{h+2})`:
//!   `kb = 2 * (e0 x e1) / (|e0| * |e1| + e0 . e1)` with scale-invariant
//!   antiparallel denominator guard `|e0|*|e1| + e0.e1 >= ROD_STRAIGHT_TOL * |e0|*|e1|`
//!   (`ROD_STRAIGHT_TOL = 1e-4`).
//! - Circular section (radius `r`): `A = pi r^2`, `I1 = I2 = pi r^4 / 4`,
//!   `J = 2 I1 = pi r^4 / 2`.
//! - Rectangular section (half-widths `hx, hy`, `a = max(hx, hy) >= b = min(hx, hy)`):
//!   `A = 4 a b`, `I1 = 4 a b^3 / 3` (weak), `I2 = 4 b a^3 / 3` (strong),
//!   St. Venant torsion `J = a b^3 * (16/3 - 3.36*(b/a)*(1 - (b/a)^4/12))`,
//!   polar mass moment `I_p = I1 + I2`.
//! - Under uniform geometric scaling `s > 0` (`x0 -> s x0`, section -> `s` * section,
//!   holding `E, G, rho` fixed): `A ~ s^2`, `I1, I2, J, I_p ~ s^4`, `L ~ s`,
//!   so `EA ~ s^2`, `EI/L ~ s^3`, and `GJ/L ~ s^3` (at `s = 2`, torsional
//!   stiffness `tau / phi = G J / L` scales by **exact `8x`**, avoiding
//!   MuJoCo 4.1.1's fixed `4x` twist-scale defect).
//! - Interleaving DOFs as `[x_0, y_0, z_0, theta_0, x_1, ..., x_{n-1}, y_{n-1}, z_{n-1}]`
//!   yields exact symmetric half-bandwidth `10`, so every implicit step and
//!   Sylvester inertia buckling check executes in `O(n_vert)` time with zero
//!   warm heap allocations (scratch lives inside transient `DerCableState` fields
//!   excluded from `PartialEq` and `STATE_CHARTER`).
//!
//! All transcendentals go through `fs_math::det` with zero FMA and zero
//! `unsafe` code.

#![forbid(unsafe_code)]

use core::f64::consts::{FRAC_PI_2, PI};
use core::fmt;
#[cfg(feature = "component")]
use core::num::NonZeroUsize;

#[cfg(feature = "component")]
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;
#[cfg(feature = "component")]
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
#[cfg(feature = "component")]
use fs_ports::{PortKind, StableId};

/// Scale-invariant straightness / antiparallel denominator guard (`1e-4`).
///
/// - In [`curvature_binormal`], refuses folds with `1 + cos(phi) < ROD_STRAIGHT_TOL`
///   (`denom < ROD_STRAIGHT_TOL * |e0| * |e1|`, i.e., `phi > 179.19 deg`).
/// - In [`parallel_transport`], refuses antipodal tangents with
///   `1 + t_from . t_to < ROD_STRAIGHT_TOL`.
/// - During rest-configuration initialization, reference curvature magnitudes
///   `|kb0| <= ROD_STRAIGHT_TOL` are snapped to `0.0` (matching MuJoCo `kRodStraightTol`).
pub const ROD_STRAIGHT_TOL: f64 = 1.0e-4;

/// Minimum strictly positive edge length [m] accepted as non-degenerate.
pub const MIN_EDGE_LENGTH_M: f64 = 1.0e-12;

/// First positive root `u` of `tan(u / 2) = u / 2` for clamped-clamped elastic
/// torsion buckling (`M_cr = u * E * I / L`, Greenhill / Michell / Timoshenko).
pub const CLAMPED_CLAMPED_TORSION_BUCKLING_COEFF: f64 = 8.986_818_915_8;

/// Exact pinned-pinned axial (chord) torsion buckling coefficient (`2 * pi`,
/// `M_cr = 2 * pi * E * I / L`, Greenhill 1883).
pub const GREENHILL_PINNED_AXIAL_COEFF: f64 = 2.0 * PI;

/// Exact pinned-pinned semi-tangential torsion buckling coefficient (`~4.911288`,
/// Ziegler 1977) produced by time-parallel end frames on free-slope pinned ends.
pub const SEMI_TANGENTIAL_PINNED_COEFF: f64 = 4.911_288;

/// Codec identity magic tag (`"FSDERR\0\x01"`).
const DER_CODEC_TAG: u64 = 0x4653_4445_5252_0001;

/// Exact lower-band half-width for interleaved `[x_v, y_v, z_v, theta_e]` DOFs.
const BAND_HALF_WIDTH: usize = 10;

/// Row stride in the packed lower-triangular band matrix (`BAND_HALF_WIDTH + 1`).
const BAND_STRIDE: usize = BAND_HALF_WIDTH + 1;

/// Unit-frame tolerance used when validating externally supplied or decoded states.
const FRAME_ORTHO_TOL: f64 = 1.0e-6;

/// Frozen durable-state identity charter for [`DerCableComponent`].
///
/// Always available under `feature = "der-rods"` (and also exposed through
/// `Component::STATE_CHARTER` when `feature = "component"` is enabled).
pub const DER_CABLE_STATE_CHARTER: StateIdentityCharterV2 = StateIdentityCharterV2 {
    owner: "fs-solid::der_rod::DerCableComponent",
    state_family: "der-bishop-cable-rod-1d-v1",
    schema_grammar: "n_vert u64; n_edge u64; n_hinge u64; positions [3*n_vert f64]; velocities [3*n_vert f64]; twist [n_edge f64]; twist_vel [n_edge f64]; ref_tangents [3*n_edge f64]; ref_u [3*n_edge f64]; ref_v [3*n_edge f64]; ref_twist [n_hinge f64]",
    codec_grammar: "u64 words: codec tag, n_vert, n_edge, n_hinge, followed by canonical IEEE-754 to_bits (-0.0 -> +0.0) of all eight durable Markov arrays; transient solver scratch excluded",
    codec_version: 1,
};

/// Typed refusal errors for DER cross-sections, kinematics, states, and stepping.
#[derive(Debug, Clone, PartialEq)]
pub enum DerRodError {
    /// Invalid caller parameter, geometry, material, or port input.
    Invalid(&'static str),
    /// An edge length was non-finite or `<= MIN_EDGE_LENGTH_M`.
    DegenerateEdge {
        /// Zero-based edge index.
        edge: usize,
        /// Observed length [m].
        length_m: f64,
    },
    /// A hinge folded near 180 degrees (`1 + cos(phi) < ROD_STRAIGHT_TOL`).
    AntiparallelHinge {
        /// Zero-based hinge index.
        hinge: usize,
        /// Dimensionless `1 + cos(phi) = denom / (l0 * l1)`.
        cos_plus_one: f64,
    },
    /// Parallel transport attempted between nearly antipodal unit tangents.
    AntiparallelTransport {
        /// Zero-based edge or hinge index.
        index: usize,
        /// Observed `1 + t_from . t_to`.
        cos_plus_one: f64,
    },
    /// A state array length did not match the component topology.
    StateDimensionMismatch {
        /// Name of the mismatched durable array.
        field: &'static str,
        /// Expected element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
    },
    /// Stored Bishop reference frame violated unit-norm or right-handed orthogonality.
    InvalidBishopFrame {
        /// Zero-based edge index.
        edge: usize,
        /// Brief description of the violated invariant.
        reason: &'static str,
    },
    /// Banded factorization encountered a non-positive or non-finite pivot.
    SingularSystem {
        /// Zero-based interleaved DOF index.
        dof: usize,
    },
    /// Quasistatic equilibrium solve did not meet tolerance within iteration budget.
    NonConverged {
        /// Iterations executed.
        iterations: usize,
        /// Final infinity-norm free residual.
        residual_norm: f64,
    },
    /// Step cancelled via `fs_exec::Cx`.
    Cancelled,
}

impl fmt::Display for DerRodError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "DER rod invalid: {msg}"),
            Self::DegenerateEdge { edge, length_m } => {
                write!(
                    f,
                    "DER rod edge {edge} is degenerate (length {length_m:.3e} m)"
                )
            }
            Self::AntiparallelHinge {
                hinge,
                cos_plus_one,
            } => write!(
                f,
                "DER rod hinge {hinge} is nearly antiparallel (1 + cos = {cos_plus_one:.3e})"
            ),
            Self::AntiparallelTransport {
                index,
                cos_plus_one,
            } => write!(
                f,
                "DER rod parallel transport at {index} is nearly antipodal (1 + dot = {cos_plus_one:.3e})"
            ),
            Self::StateDimensionMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "DER rod state field `{field}` expected length {expected}, got {actual}"
            ),
            Self::InvalidBishopFrame { edge, reason } => {
                write!(f, "DER rod edge {edge} has invalid Bishop frame: {reason}")
            }
            Self::SingularSystem { dof } => {
                write!(f, "DER rod banded factorization failed at DOF {dof}")
            }
            Self::NonConverged {
                iterations,
                residual_norm,
            } => write!(
                f,
                "DER rod equilibrium solve did not converge after {iterations} iterations (residual {residual_norm:.3e})"
            ),
            Self::Cancelled => write!(f, "DER rod step cancelled"),
        }
    }
}

impl std::error::Error for DerRodError {}

/// Cross-sectional geometry of a 1D Discrete Elastic Rod.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RodCrossSection {
    /// Solid circular cross-section of radius `radius_m > 0` [m].
    Circular {
        /// Outer radius [m].
        radius_m: f64,
    },
    /// Solid rectangular box cross-section of half-widths `half_width_x_m > 0`
    /// and `half_width_y_m > 0` [m] (full dimensions `2*hx` by `2*hy`).
    Rectangular {
        /// Half-width along the local `u` axis [m].
        half_width_x_m: f64,
        /// Half-width along the local `v` axis [m].
        half_width_y_m: f64,
    },
}

/// Derived geometric section invariants (`A ~ s^2`; `I1, I2, J, I_p ~ s^4`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossSectionProperties {
    /// Cross-sectional area `A` [m^2].
    pub area_m2: f64,
    /// Weak-axis second moment of area `I1` [m^4] (`I1 <= I2`).
    pub i1_m4: f64,
    /// Strong-axis second moment of area `I2` [m^4] (`I2 >= I1`).
    pub i2_m4: f64,
    /// St. Venant torsion constant `J` [m^4] (`2 * I1` for circle).
    pub j_torsion_m4: f64,
    /// Polar mass moment of area `I_p = I1 + I2` [m^4] used for axial twist inertia.
    pub polar_inertia_m4: f64,
    /// Roll angle [rad] mapping edge-0 base `u` onto the weak-axis principal frame
    /// (`0` for circle or `hx >= hy`; `pi / 2` for `hx < hy`).
    pub principal_angle_offset_rad: f64,
    /// Minor contact radius (`r` for circle, `min(hx, hy)` for box) [m].
    pub minor_radius_m: f64,
}

impl RodCrossSection {
    /// Validate strictly positive finite cross-section dimensions.
    pub fn validate(self) -> Result<(), DerRodError> {
        match self {
            Self::Circular { radius_m } => check_pos(radius_m, "radius_m").map(|_| ()),
            Self::Rectangular {
                half_width_x_m,
                half_width_y_m,
            } => {
                check_pos(half_width_x_m, "half_width_x_m")?;
                check_pos(half_width_y_m, "half_width_y_m")?;
                Ok(())
            }
        }
    }

    /// Uniformly scale cross-section dimensions by `scale > 0`.
    pub fn scale_uniform(self, scale: f64) -> Result<Self, DerRodError> {
        check_pos(scale, "scale")?;
        self.validate()?;
        let scaled = match self {
            Self::Circular { radius_m } => Self::Circular {
                radius_m: radius_m * scale,
            },
            Self::Rectangular {
                half_width_x_m,
                half_width_y_m,
            } => Self::Rectangular {
                half_width_x_m: half_width_x_m * scale,
                half_width_y_m: half_width_y_m * scale,
            },
        };
        scaled.validate()?;
        Ok(scaled)
    }

    /// Compute exact area, principal second moments, and St. Venant torsion constant.
    pub fn properties(self) -> Result<CrossSectionProperties, DerRodError> {
        self.validate()?;
        let props = match self {
            Self::Circular { radius_m: r } => {
                let r2 = r * r;
                let r4 = r2 * r2;
                let area_m2 = PI * r2;
                let i1_m4 = 0.25_f64 * PI * r4;
                let j_torsion_m4 = 2.0_f64 * i1_m4;
                CrossSectionProperties {
                    area_m2,
                    i1_m4,
                    i2_m4: i1_m4,
                    j_torsion_m4,
                    polar_inertia_m4: j_torsion_m4,
                    principal_angle_offset_rad: 0.0_f64,
                    minor_radius_m: r,
                }
            }
            Self::Rectangular {
                half_width_x_m: hx,
                half_width_y_m: hy,
            } => {
                let (a, b, offset) = if hx >= hy {
                    (hx, hy, 0.0_f64)
                } else {
                    (hy, hx, FRAC_PI_2)
                };
                let b2 = b * b;
                let b3 = b2 * b;
                let a2 = a * a;
                let a3 = a2 * a;
                let ratio = b / a;
                let r2 = ratio * ratio;
                let r4 = r2 * r2;
                let i1_m4 = (4.0_f64 / 3.0_f64) * a * b3;
                let i2_m4 = (4.0_f64 / 3.0_f64) * b * a3;
                // Roark / Timoshenko St. Venant torsion constant for rectangle 2a x 2b (a >= b).
                let j_torsion_m4 =
                    a * b3 * (16.0_f64 / 3.0_f64 - 3.36_f64 * ratio * (1.0_f64 - r4 / 12.0_f64));
                CrossSectionProperties {
                    area_m2: 4.0_f64 * a * b,
                    i1_m4,
                    i2_m4,
                    j_torsion_m4,
                    polar_inertia_m4: i1_m4 + i2_m4,
                    principal_angle_offset_rad: offset,
                    minor_radius_m: b,
                }
            }
        };
        if !(props.area_m2.is_finite()
            && props.area_m2 > 0.0_f64
            && props.i1_m4.is_finite()
            && props.i1_m4 > 0.0_f64
            && props.i2_m4.is_finite()
            && props.i2_m4 > 0.0_f64
            && props.j_torsion_m4.is_finite()
            && props.j_torsion_m4 > 0.0_f64
            && props.polar_inertia_m4.is_finite()
            && props.polar_inertia_m4 > 0.0_f64)
        {
            return Err(DerRodError::Invalid(
                "cross-section moments underflowed or overflowed",
            ));
        }
        Ok(props)
    }

    /// True iff `I1` and `I2` are identical (circular section).
    #[must_use]
    pub const fn is_circular(self) -> bool {
        matches!(self, Self::Circular { .. })
    }
}

/// Linear isotropic elastic material invariants (`E, G, rho`) independent of frame scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DerMaterial {
    /// Young's modulus `E` [Pa] (`> 0`).
    pub young_modulus_pa: f64,
    /// Shear modulus `G` [Pa] (`> 0`).
    pub shear_modulus_pa: f64,
    /// Mass density `rho` [kg / m^3] (`> 0`).
    pub density_kg_m3: f64,
}

impl DerMaterial {
    /// Construct from explicit `(E, G, rho)`.
    pub fn new(
        young_modulus_pa: f64,
        shear_modulus_pa: f64,
        density_kg_m3: f64,
    ) -> Result<Self, DerRodError> {
        check_pos(young_modulus_pa, "young_modulus_pa")?;
        check_pos(shear_modulus_pa, "shear_modulus_pa")?;
        check_pos(density_kg_m3, "density_kg_m3")?;
        Ok(Self {
            young_modulus_pa,
            shear_modulus_pa,
            density_kg_m3,
        })
    }

    /// Construct from Young's modulus `E`, Poisson ratio `nu in (-1, 0.5)`, and density `rho`.
    pub fn from_young_poisson(
        young_modulus_pa: f64,
        poisson_ratio: f64,
        density_kg_m3: f64,
    ) -> Result<Self, DerRodError> {
        check_pos(young_modulus_pa, "young_modulus_pa")?;
        check_pos(density_kg_m3, "density_kg_m3")?;
        if !(poisson_ratio.is_finite() && poisson_ratio > -1.0_f64 && poisson_ratio < 0.5_f64) {
            return Err(DerRodError::Invalid("poisson_ratio must lie in (-1, 0.5)"));
        }
        let shear_modulus_pa = young_modulus_pa / (2.0_f64 * (1.0_f64 + poisson_ratio));
        Self::new(young_modulus_pa, shear_modulus_pa, density_kg_m3)
    }

    /// Effective Poisson ratio `nu = E / (2 * G) - 1`.
    #[must_use]
    pub fn poisson_ratio(self) -> f64 {
        self.young_modulus_pa / (2.0_f64 * self.shear_modulus_pa) - 1.0_f64
    }

    /// Validate material positivity and finiteness.
    pub fn validate(self) -> Result<(), DerRodError> {
        check_pos(self.young_modulus_pa, "young_modulus_pa")?;
        check_pos(self.shear_modulus_pa, "shear_modulus_pa")?;
        check_pos(self.density_kg_m3, "density_kg_m3")?;
        Ok(())
    }
}

/// Rayleigh viscous damping parameters `D = alpha * M + beta * K_spd`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DerDamping {
    /// Mass-proportional damping rate `alpha` [1/s] (`>= 0`).
    pub alpha_mass_per_s: f64,
    /// Stiffness-proportional damping time `beta` [s] (`>= 0`).
    pub beta_stiff_s: f64,
}

impl DerDamping {
    /// Zero physical damping.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            alpha_mass_per_s: 0.0_f64,
            beta_stiff_s: 0.0_f64,
        }
    }

    /// Validated non-negative Rayleigh damping parameters.
    pub fn new(alpha_mass_per_s: f64, beta_stiff_s: f64) -> Result<Self, DerRodError> {
        check_nonneg(alpha_mass_per_s, "alpha_mass_per_s")?;
        check_nonneg(beta_stiff_s, "beta_stiff_s")?;
        Ok(Self {
            alpha_mass_per_s,
            beta_stiff_s,
        })
    }

    /// Validate damping parameters.
    pub fn validate(self) -> Result<(), DerRodError> {
        check_nonneg(self.alpha_mass_per_s, "alpha_mass_per_s")?;
        check_nonneg(self.beta_stiff_s, "beta_stiff_s")?;
        Ok(())
    }
}

/// Kinematic boundary conditions for an open 1D DER rod chain.
#[derive(Debug, Clone, PartialEq)]
pub enum DerBoundaryConditions {
    /// All vertices and edge twists are free (e.g., rolling or tumbling cable).
    FreeFree,
    /// Root edge clamped (`x_0, x_1` fixed in all axes; `theta_0 = 0`; edge 0 Bishop frame fixed).
    CantileverClamped,
    /// Both root edge `(x_0, x_1)` and tail edge `(x_{n-2}, x_{n-1})` tangent-clamped with
    /// prescribed end twists; `allow_tip_axial_slide` frees tail global `x` translation.
    ClampedClamped {
        /// Prescribed root edge twist `theta_0` [rad].
        root_twist_rad: f64,
        /// Prescribed tail edge twist `theta_{n_edge - 1}` [rad].
        tip_twist_rad: f64,
        /// If `true`, leaves tail global `x` coordinate unconstrained (zero axial tension).
        allow_tip_axial_slide: bool,
    },
    /// Simply supported ends (`x_0` fixed in `x, y, z`; `x_{n-1}` fixed in `y, z` and optionally `x`;
    /// slopes free; end twists prescribed on `theta_0` and `theta_{n_edge - 1}`).
    PinnedPinned {
        /// Prescribed root edge twist `theta_0` [rad].
        root_twist_rad: f64,
        /// Prescribed tail edge twist `theta_{n_edge - 1}` [rad].
        tip_twist_rad: f64,
        /// If `true`, leaves tail global `x` coordinate unconstrained.
        allow_tip_axial_slide: bool,
    },
    /// General per-vertex axis locks and optional per-edge prescribed twists.
    Custom {
        /// Length `n_vert`: `true` fixes that Cartesian axis.
        fixed_vertex_axes: Vec<[bool; 3]>,
        /// Length `n_edge`: `Some(theta)` fixes that edge's twist to `theta` [rad].
        fixed_edge_twists: Vec<Option<f64>>,
        /// Freeze edge 0 Bishop frame `(t_0, u_0, v_0)` to its initial clamped frame.
        clamped_root_frame: bool,
        /// Freeze edge `n_edge - 1` Bishop frame to its initial clamped frame.
        clamped_tail_frame: bool,
    },
}

/// Specification used to construct a [`DerCableComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct DerCableSpec {
    /// Ordered rest-state centerline vertex positions (`len >= 3`).
    pub rest_positions: Vec<[f64; 3]>,
    /// Cross-sectional shape and dimensions.
    pub section: RodCrossSection,
    /// Isotropic linear elastic material properties.
    pub material: DerMaterial,
    /// Rayleigh viscous damping coefficients.
    pub damping: DerDamping,
    /// Uniform gravity acceleration `[gx, gy, gz]` [m / s^2].
    pub gravity_m_s2: [f64; 3],
    /// Kinematic boundary conditions.
    pub boundary: DerBoundaryConditions,
}

impl DerCableSpec {
    /// Build a straight cantilevered rod aligned with `+x` over `[0, span_m]` with
    /// `n_segments >= 2` deformable segments and a clamped root stub `[-stub_len, 0]`,
    /// where `stub_len = stub_fraction * (span_m / n_segments)`.
    ///
    /// - `stub_fraction = 1.0` produces uniform spacing (`twist_span_length_m == span_m` exactly).
    /// - Small `stub_fraction` (e.g. `0.01`) approximates half-length trapezoid endpoint
    ///   quadrature at the clamp (`l_bar_0 ≈ 0.5 * dl`) with zero conditioning penalty because
    ///   both stub vertices are constrained.
    pub fn straight_cantilever(
        span_m: f64,
        n_segments: usize,
        stub_fraction: f64,
        section: RodCrossSection,
        material: DerMaterial,
        damping: DerDamping,
        gravity_m_s2: [f64; 3],
    ) -> Result<Self, DerRodError> {
        check_pos(span_m, "span_m")?;
        check_pos(stub_fraction, "stub_fraction")?;
        if n_segments < 2 {
            return Err(DerRodError::Invalid("n_segments must be >= 2"));
        }
        let dl = span_m / (n_segments as f64);
        let stub = stub_fraction * dl;
        if !(stub.is_finite() && stub > MIN_EDGE_LENGTH_M) {
            return Err(DerRodError::Invalid(
                "root stub length below MIN_EDGE_LENGTH_M",
            ));
        }
        let mut rest_positions = Vec::with_capacity(n_segments + 2);
        rest_positions.push([-stub, 0.0_f64, 0.0_f64]);
        for i in 0..=n_segments {
            rest_positions.push([(i as f64) * dl, 0.0_f64, 0.0_f64]);
        }
        Ok(Self {
            rest_positions,
            section,
            material,
            damping,
            gravity_m_s2,
            boundary: DerBoundaryConditions::CantileverClamped,
        })
    }

    /// Build a straight clamped-clamped rod over `[0, span_m]` with `n_segments >= 2`
    /// deformable segments plus clamped root and tail stubs of length `stub_fraction * dl`.
    #[allow(clippy::too_many_arguments)]
    pub fn straight_clamped_clamped(
        span_m: f64,
        n_segments: usize,
        stub_fraction: f64,
        section: RodCrossSection,
        material: DerMaterial,
        damping: DerDamping,
        root_twist_rad: f64,
        tip_twist_rad: f64,
        allow_tip_axial_slide: bool,
    ) -> Result<Self, DerRodError> {
        check_pos(span_m, "span_m")?;
        check_pos(stub_fraction, "stub_fraction")?;
        check_finite(root_twist_rad, "root_twist_rad")?;
        check_finite(tip_twist_rad, "tip_twist_rad")?;
        if n_segments < 2 {
            return Err(DerRodError::Invalid("n_segments must be >= 2"));
        }
        let dl = span_m / (n_segments as f64);
        let stub = stub_fraction * dl;
        if !(stub.is_finite() && stub > MIN_EDGE_LENGTH_M) {
            return Err(DerRodError::Invalid(
                "clamp stub length below MIN_EDGE_LENGTH_M",
            ));
        }
        let mut rest_positions = Vec::with_capacity(n_segments + 3);
        rest_positions.push([-stub, 0.0_f64, 0.0_f64]);
        for i in 0..=n_segments {
            rest_positions.push([(i as f64) * dl, 0.0_f64, 0.0_f64]);
        }
        rest_positions.push([span_m + stub, 0.0_f64, 0.0_f64]);
        Ok(Self {
            rest_positions,
            section,
            material,
            damping,
            gravity_m_s2: [0.0_f64; 3],
            boundary: DerBoundaryConditions::ClampedClamped {
                root_twist_rad,
                tip_twist_rad,
                allow_tip_axial_slide,
            },
        })
    }

    /// Build a uniformly spaced straight rod over `[0, span_m]` with `n_edges >= 2`
    /// edges and caller-supplied boundary conditions.
    pub fn straight_uniform(
        span_m: f64,
        n_edges: usize,
        section: RodCrossSection,
        material: DerMaterial,
        damping: DerDamping,
        gravity_m_s2: [f64; 3],
        boundary: DerBoundaryConditions,
    ) -> Result<Self, DerRodError> {
        check_pos(span_m, "span_m")?;
        if n_edges < 2 {
            return Err(DerRodError::Invalid("n_edges must be >= 2"));
        }
        let dl = span_m / (n_edges as f64);
        let mut rest_positions = Vec::with_capacity(n_edges + 1);
        for i in 0..=n_edges {
            rest_positions.push([(i as f64) * dl, 0.0_f64, 0.0_f64]);
        }
        Ok(Self {
            rest_positions,
            section,
            material,
            damping,
            gravity_m_s2,
            boundary,
        })
    }

    /// Return a uniformly geometrically scaled copy (`x0 -> s * x0`, section -> `s` * section)
    /// while preserving exact material invariants `(E, G, rho)`.
    pub fn scale_uniform(&self, scale: f64) -> Result<Self, DerRodError> {
        check_pos(scale, "scale")?;
        let mut rest_positions = Vec::with_capacity(self.rest_positions.len());
        for &p in &self.rest_positions {
            let sp = [p[0] * scale, p[1] * scale, p[2] * scale];
            if !(sp[0].is_finite() && sp[1].is_finite() && sp[2].is_finite()) {
                return Err(DerRodError::Invalid("scaled rest position overflowed"));
            }
            rest_positions.push(sp);
        }
        Ok(Self {
            rest_positions,
            section: self.section.scale_uniform(scale)?,
            material: self.material,
            damping: self.damping,
            gravity_m_s2: self.gravity_m_s2,
            boundary: self.boundary.clone(),
        })
    }
}

/// External tip wrench applied during one step (`force` on last vertex, `twist_torque`
/// on last edge).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DerTipLoads {
    /// World-frame force `[fx, fy, fz]` [N] applied to vertex `n_vert - 1`.
    pub force_n: [f64; 3],
    /// Axial twist torque `tau` [N*m] applied to edge `n_edge - 1`.
    pub twist_torque_nm: f64,
}

/// Diagnostic energy breakdown of a [`DerCableState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DerEnergyBreakdown {
    /// Lumped translational + axial rotational kinetic energy [J].
    pub kinetic_j: f64,
    /// Axial stretching elastic strain energy [J].
    pub stretch_j: f64,
    /// Principal-axis bending elastic strain energy [J].
    pub bend_j: f64,
    /// St. Venant twisting elastic strain energy [J].
    pub twist_j: f64,
    /// Gravitational potential energy relative to rest configuration [J].
    pub gravity_j: f64,
}

impl DerEnergyBreakdown {
    /// Total elastic strain energy (`stretch + bend + twist`) [J].
    #[must_use]
    pub fn elastic_j(self) -> f64 {
        self.stretch_j + self.bend_j + self.twist_j
    }

    /// Total potential energy (`elastic + gravity`) [J].
    #[must_use]
    pub fn potential_j(self) -> f64 {
        self.elastic_j() + self.gravity_j
    }

    /// Total mechanical energy (`kinetic + elastic + gravity`) [J].
    #[must_use]
    pub fn total_j(self) -> f64 {
        self.kinetic_j + self.potential_j()
    }
}

/// Per-step energy and solver diagnostics returned by [`DerCableComponent::step_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DerStepReport {
    /// Total mechanical energy before the step [J].
    pub energy_before_j: f64,
    /// Total mechanical energy after the step [J].
    pub energy_after_j: f64,
    /// Exact Rayleigh viscous dissipation `dt * v_new^T D v_new >= 0` [J].
    pub dissipated_j: f64,
    /// Mechanical work done by `tip_force` and `tip_twist` at `v_new` [J].
    pub external_work_j: f64,
    /// Honest discrete-metric implicit Euler residual `W_ext - D - (E_after - E_before)` [J].
    pub numerical_loss_j: f64,
    /// Infinity norm of the linear system residual `||A v_new - rhs||_inf`.
    pub linear_residual_inf: f64,
    /// Infinity norm of the assembled linear right-hand side `||rhs||_inf`.
    pub rhs_inf: f64,
}

/// Summary returned by [`DerCableComponent::solve_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DerEquilibriumReport {
    /// Outer damped-Newton iterations performed.
    pub iterations: usize,
    /// Final infinity-norm generalized residual on free DOFs.
    pub residual_inf: f64,
    /// Final elastic + gravity energy [J].
    pub potential_energy_j: f64,
}

/// Transient pre-allocated solver workspace embedded inside [`DerCableState`].
///
/// Excluded from `PartialEq` and `STATE_CHARTER` serialization so warm `step_into`
/// and `Component::propose` calls perform zero heap allocations while remaining
/// strictly pure (no numeric value is ever read before being overwritten).
#[derive(Debug, Clone, Default)]
struct DerScratch {
    t_cur: Vec<[f64; 3]>,
    l_cur: Vec<f64>,
    u_cur: Vec<[f64; 3]>,
    v_cur: Vec<[f64; 3]>,
    dpsi_cur: Vec<f64>,
    grad: Vec<f64>,
    g_edge: Vec<[f64; 3]>,
    k_spd_band: Vec<f64>,
    a_band: Vec<f64>,
    chol_band: Vec<f64>,
    rhs: Vec<f64>,
    v_new: Vec<f64>,
}

impl DerScratch {
    fn ensure_sized(&mut self, n_vert: usize) {
        let n_edge = n_vert.saturating_sub(1);
        let n_hinge = n_vert.saturating_sub(2);
        let n_dof = 4 * n_vert - 1;
        let band_len = n_dof * BAND_STRIDE;
        if self.t_cur.len() != n_edge {
            self.t_cur.resize(n_edge, [0.0_f64; 3]);
        }
        if self.l_cur.len() != n_edge {
            self.l_cur.resize(n_edge, 0.0_f64);
        }
        if self.u_cur.len() != n_edge {
            self.u_cur.resize(n_edge, [0.0_f64; 3]);
        }
        if self.v_cur.len() != n_edge {
            self.v_cur.resize(n_edge, [0.0_f64; 3]);
        }
        if self.dpsi_cur.len() != n_hinge {
            self.dpsi_cur.resize(n_hinge, 0.0_f64);
        }
        if self.grad.len() != n_dof {
            self.grad.resize(n_dof, 0.0_f64);
        }
        if self.g_edge.len() != n_edge {
            self.g_edge.resize(n_edge, [0.0_f64; 3]);
        }
        if self.k_spd_band.len() != band_len {
            self.k_spd_band.resize(band_len, 0.0_f64);
        }
        if self.a_band.len() != band_len {
            self.a_band.resize(band_len, 0.0_f64);
        }
        if self.chol_band.len() != band_len {
            self.chol_band.resize(band_len, 0.0_f64);
        }
        if self.rhs.len() != n_dof {
            self.rhs.resize(n_dof, 0.0_f64);
        }
        if self.v_new.len() != n_dof {
            self.v_new.resize(n_dof, 0.0_f64);
        }
    }
}

/// Markov state of a [`DerCableComponent`], carrying positions, velocities,
/// per-edge axial twists, and time-parallel Bishop reference frames `(t_e, u_e, v_e)`
/// plus unwrapped reference twists `dpsi_h`.
///
/// Transient solver scratch is excluded from [`PartialEq`], [`Self::bit_eq`], and
/// `STATE_CHARTER` serialization.
#[derive(Debug, Clone)]
pub struct DerCableState {
    /// World-frame vertex positions `[x, y, z]` [m], length `n_vert`.
    pub positions: Vec<[f64; 3]>,
    /// World-frame vertex velocities `[vx, vy, vz]` [m/s], length `n_vert`.
    pub velocities: Vec<[f64; 3]>,
    /// Per-edge axial material twist angle `theta_e` [rad], length `n_edge`.
    pub twist: Vec<f64>,
    /// Per-edge axial twist angular velocity `omega_e` [rad/s], length `n_edge`.
    pub twist_vel: Vec<f64>,
    /// Unit edge tangent `t_e` corresponding to the stored Bishop frame, length `n_edge`.
    pub ref_tangents: Vec<[f64; 3]>,
    /// Unit Bishop reference director `u_e` orthogonal to `t_e`, length `n_edge`.
    pub ref_u: Vec<[f64; 3]>,
    /// Unit Bishop reference director `v_e = t_e x u_e`, length `n_edge`.
    pub ref_v: Vec<[f64; 3]>,
    /// Unwrapped discrete reference twist `dpsi_h` [rad] per interior hinge, length `n_hinge`.
    pub ref_twist: Vec<f64>,
    /// Transient pre-allocated solver buffers (excluded from equality & codec).
    scratch: DerScratch,
}

impl PartialEq for DerCableState {
    fn eq(&self, other: &Self) -> bool {
        self.positions == other.positions
            && self.velocities == other.velocities
            && self.twist == other.twist
            && self.twist_vel == other.twist_vel
            && self.ref_tangents == other.ref_tangents
            && self.ref_u == other.ref_u
            && self.ref_v == other.ref_v
            && self.ref_twist == other.ref_twist
    }
}

impl DerCableState {
    /// True iff all eight durable Markov arrays have identical lengths and
    /// bitwise-identical IEEE-754 encodings (`f64::to_bits()`), ignoring transient scratch.
    #[must_use]
    pub fn bit_eq(&self, other: &Self) -> bool {
        slice_vec3_bit_eq(&self.positions, &other.positions)
            && slice_vec3_bit_eq(&self.velocities, &other.velocities)
            && slice_f64_bit_eq(&self.twist, &other.twist)
            && slice_f64_bit_eq(&self.twist_vel, &other.twist_vel)
            && slice_vec3_bit_eq(&self.ref_tangents, &other.ref_tangents)
            && slice_vec3_bit_eq(&self.ref_u, &other.ref_u)
            && slice_vec3_bit_eq(&self.ref_v, &other.ref_v)
            && slice_f64_bit_eq(&self.ref_twist, &other.ref_twist)
    }

    /// Pre-allocate all durable arrays and transient solver scratch for `n_vert` vertices.
    fn ensure_sized(&mut self, n_vert: usize) {
        let n_edge = n_vert - 1;
        let n_hinge = n_vert - 2;
        if self.positions.len() != n_vert {
            self.positions.resize(n_vert, [0.0_f64; 3]);
        }
        if self.velocities.len() != n_vert {
            self.velocities.resize(n_vert, [0.0_f64; 3]);
        }
        if self.twist.len() != n_edge {
            self.twist.resize(n_edge, 0.0_f64);
        }
        if self.twist_vel.len() != n_edge {
            self.twist_vel.resize(n_edge, 0.0_f64);
        }
        if self.ref_tangents.len() != n_edge {
            self.ref_tangents.resize(n_edge, [0.0_f64; 3]);
        }
        if self.ref_u.len() != n_edge {
            self.ref_u.resize(n_edge, [0.0_f64; 3]);
        }
        if self.ref_v.len() != n_edge {
            self.ref_v.resize(n_edge, [0.0_f64; 3]);
        }
        if self.ref_twist.len() != n_hinge {
            self.ref_twist.resize(n_hinge, 0.0_f64);
        }
        self.scratch.ensure_sized(n_vert);
    }

    /// Material frame `(m1_e, m2_e)` of edge `e`, rotated by `twist[e]` from the
    /// stored Bishop reference frame `(ref_u[e], ref_v[e])`.
    #[must_use]
    pub fn material_frame(&self, edge: usize) -> Option<([f64; 3], [f64; 3])> {
        let &u = self.ref_u.get(edge)?;
        let &v = self.ref_v.get(edge)?;
        let &th = self.twist.get(edge)?;
        let (s, c) = det::sin_cos(th);
        let m1 = [
            c * u[0] + s * v[0],
            c * u[1] + s * v[1],
            c * u[2] + s * v[2],
        ];
        let m2 = [
            -s * u[0] + c * v[0],
            -s * u[1] + c * v[1],
            -s * u[2] + c * v[2],
        ];
        Some((m1, m2))
    }

    /// Clear transient scratch buffers without touching durable Markov state
    /// (useful for proving `PartialEq` and `STATE_CHARTER` invariance).
    pub fn clear_scratch(&mut self) {
        self.scratch = DerScratch::default();
    }

    /// Pre-allocate transient solver scratch for zero-allocation stepping.
    pub fn warm_scratch(&mut self) {
        if self.positions.len() >= 3 {
            self.scratch.ensure_sized(self.positions.len());
        }
    }
}

/// 1D Discrete Elastic Rod (`Bergou et al. 2008 / 2010`) with per-edge twist DOFs,
/// time-parallel Bishop reference frames, and banded discrete-metric damped
/// implicit integration (`M + h D + h^2 K`).
///
/// When `feature = "component"` is also enabled, implements the frozen
/// `fs_ports::component::Component` v1 contract with ports:
/// 0. `tip_force` (`MechanicalForceVelocity`, `EffortIn`, width 3)
/// 1. `tip_twist` (`RotationalTorqueAngularVelocity`, `EffortIn`, width 1)
/// 2. `heat` (`Heat`, `EffortIn`, width 1; input `T_sink [K] > 0`, output `Q_in <= 0 [W]`)
/// 3. `tip_position` (`SignalOut`, width 3)
/// 4. `tip_angle` (`SignalOut`, width 1)
#[derive(Debug, Clone)]
pub struct DerCableComponent {
    n_vert: usize,
    n_edge: usize,
    n_hinge: usize,
    n_dof: usize,
    rest_positions: Vec<[f64; 3]>,
    rest_lengths: Vec<f64>,
    voronoi_lengths: Vec<f64>,
    rest_tangents: Vec<[f64; 3]>,
    rest_u: Vec<[f64; 3]>,
    rest_v: Vec<[f64; 3]>,
    rest_omega0: Vec<[f64; 2]>,
    rest_twist0: Vec<f64>,
    hinge_straight_ref: Vec<bool>,
    section: RodCrossSection,
    props: CrossSectionProperties,
    material: DerMaterial,
    damping: DerDamping,
    gravity_m_s2: [f64; 3],
    ea_n: f64,
    ei1_nm2: f64,
    ei2_nm2: f64,
    gj_nm2: f64,
    is_isotropic: bool,
    mass_diag: Vec<f64>,
    vertex_mass: Vec<f64>,
    total_mass_kg: f64,
    fixed_dof: Vec<bool>,
    initial_twist: Vec<f64>,
    clamped_root_frame: bool,
    clamped_tail_frame: bool,
    #[cfg(feature = "component")]
    ports: [PortSpec; 5],
}

impl DerCableComponent {
    /// Construct and validate a [`DerCableComponent`] from `spec`.
    #[allow(clippy::too_many_lines)]
    pub fn new(spec: &DerCableSpec) -> Result<Self, DerRodError> {
        let n_vert = spec.rest_positions.len();
        if n_vert < 3 {
            return Err(DerRodError::Invalid("DER rod requires at least 3 vertices"));
        }
        for &p in &spec.rest_positions {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return Err(DerRodError::Invalid("non-finite rest vertex position"));
            }
        }
        for &g in &spec.gravity_m_s2 {
            check_finite(g, "gravity_m_s2")?;
        }
        spec.material.validate()?;
        spec.damping.validate()?;
        let props = spec.section.properties()?;

        let ea_n = spec.material.young_modulus_pa * props.area_m2;
        let ei1_nm2 = spec.material.young_modulus_pa * props.i1_m4;
        let ei2_nm2 = spec.material.young_modulus_pa * props.i2_m4;
        let gj_nm2 = spec.material.shear_modulus_pa * props.j_torsion_m4;
        for (val, name) in [
            (ea_n, "EA"),
            (ei1_nm2, "EI1"),
            (ei2_nm2, "EI2"),
            (gj_nm2, "GJ"),
        ] {
            check_pos(val, name)?;
        }

        let n_edge = n_vert - 1;
        let n_hinge = n_vert - 2;
        let n_dof = 4 * n_vert - 1;

        // Rest edges & unit tangents.
        let mut rest_lengths = Vec::with_capacity(n_edge);
        let mut rest_tangents = Vec::with_capacity(n_edge);
        for e in 0..n_edge {
            let d = vsub(spec.rest_positions[e + 1], spec.rest_positions[e]);
            let len = vnorm(d);
            if !(len.is_finite() && len > MIN_EDGE_LENGTH_M) {
                return Err(DerRodError::DegenerateEdge {
                    edge: e,
                    length_m: len,
                });
            }
            rest_lengths.push(len);
            rest_tangents.push([d[0] / len, d[1] / len, d[2] / len]);
        }

        // Spatial Bishop reference frame along the rest centerline.
        let mut rest_u = Vec::with_capacity(n_edge);
        let mut rest_v = Vec::with_capacity(n_edge);
        let (_, u0, v0) =
            make_orthonormal_frame(rest_tangents[0], props.principal_angle_offset_rad)?;
        rest_u.push(u0);
        rest_v.push(v0);
        for e in 1..n_edge {
            let (ue, ve) =
                parallel_transport_at(e, rest_tangents[e - 1], rest_tangents[e], rest_u[e - 1])?;
            rest_u.push(ue);
            rest_v.push(ve);
        }

        // Voronoi hinge lengths and rest curvature components in Bishop frame.
        let mut voronoi_lengths = Vec::with_capacity(n_hinge);
        let mut rest_omega0 = Vec::with_capacity(n_hinge);
        let mut hinge_straight_ref = Vec::with_capacity(n_hinge);
        for h in 0..n_hinge {
            let l_bar = 0.5_f64 * (rest_lengths[h] + rest_lengths[h + 1]);
            check_pos(l_bar, "voronoi_length")?;
            voronoi_lengths.push(l_bar);
            let (kb0, _, _) = curvature_binormal_at(
                h,
                spec.rest_positions[h],
                spec.rest_positions[h + 1],
                spec.rest_positions[h + 2],
            )?;
            let kb0_norm = vnorm(kb0);
            if kb0_norm <= ROD_STRAIGHT_TOL {
                rest_omega0.push([0.0_f64, 0.0_f64]);
                hinge_straight_ref.push(true);
            } else {
                rest_omega0.push([vdot(kb0, rest_u[h]), vdot(kb0, rest_v[h])]);
                hinge_straight_ref.push(false);
            }
        }

        // Lumped diagonal translational and axial rotational mass.
        let mut vertex_mass = vec![0.0_f64; n_vert];
        let mut mass_diag = vec![0.0_f64; n_dof];
        let mut total_mass_kg = 0.0_f64;
        for (e, &len) in rest_lengths.iter().enumerate() {
            let m_e = spec.material.density_kg_m3 * props.area_m2 * len;
            let j_e = spec.material.density_kg_m3 * props.polar_inertia_m4 * len;
            check_pos(m_e, "edge_mass")?;
            check_pos(j_e, "edge_twist_inertia")?;
            vertex_mass[e] += 0.5_f64 * m_e;
            vertex_mass[e + 1] += 0.5_f64 * m_e;
            mass_diag[twist_dof(e)] = j_e;
            total_mass_kg += m_e;
        }
        for (v, &mv) in vertex_mass.iter().enumerate() {
            mass_diag[vert_dof(v, 0)] = mv;
            mass_diag[vert_dof(v, 1)] = mv;
            mass_diag[vert_dof(v, 2)] = mv;
        }

        // Resolve boundary conditions.
        let (fixed_dof, initial_twist, clamped_root_frame, clamped_tail_frame) =
            resolve_boundary_conditions(n_vert, n_edge, n_dof, &voronoi_lengths, &spec.boundary)?;

        let is_isotropic = spec.section.is_circular()
            || (ei2_nm2 - ei1_nm2).abs() <= 16.0_f64 * f64::EPSILON * ei2_nm2;

        #[cfg(feature = "component")]
        let ports = build_component_ports()?;

        Ok(Self {
            n_vert,
            n_edge,
            n_hinge,
            n_dof,
            rest_positions: spec.rest_positions.iter().map(|&p| canon_vec3(p)).collect(),
            rest_lengths,
            voronoi_lengths,
            rest_tangents: rest_tangents.into_iter().map(canon_vec3).collect(),
            rest_u: rest_u.into_iter().map(canon_vec3).collect(),
            rest_v: rest_v.into_iter().map(canon_vec3).collect(),
            rest_omega0,
            rest_twist0: vec![0.0_f64; n_hinge],
            hinge_straight_ref,
            section: spec.section,
            props,
            material: spec.material,
            damping: spec.damping,
            gravity_m_s2: spec.gravity_m_s2,
            ea_n,
            ei1_nm2,
            ei2_nm2,
            gj_nm2,
            is_isotropic,
            mass_diag,
            vertex_mass,
            total_mass_kg,
            fixed_dof,
            initial_twist,
            clamped_root_frame,
            clamped_tail_frame,
            #[cfg(feature = "component")]
            ports,
        })
    }

    /// Number of centerline vertices (`>= 3`).
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.n_vert
    }

    /// Number of edges (`n_vert - 1`).
    #[must_use]
    pub const fn edge_count(&self) -> usize {
        self.n_edge
    }

    /// Number of interior bending/twisting hinges (`n_vert - 2`).
    #[must_use]
    pub const fn hinge_count(&self) -> usize {
        self.n_hinge
    }

    /// Total interleaved DOF count (`4 * n_vert - 1`).
    #[must_use]
    pub const fn dof_count(&self) -> usize {
        self.n_dof
    }

    /// Cross-section specification.
    #[must_use]
    pub const fn section(&self) -> RodCrossSection {
        self.section
    }

    /// Derived cross-section invariants (`A, I1, I2, J, I_p`).
    #[must_use]
    pub const fn section_properties(&self) -> CrossSectionProperties {
        self.props
    }

    /// Material invariants `(E, G, rho)`.
    #[must_use]
    pub const fn material(&self) -> DerMaterial {
        self.material
    }

    /// Rayleigh damping parameters.
    #[must_use]
    pub const fn damping(&self) -> DerDamping {
        self.damping
    }

    /// Axial rigidity `E * A` [N].
    #[must_use]
    pub const fn axial_rigidity_n(&self) -> f64 {
        self.ea_n
    }

    /// Principal bending rigidities `(E * I1, E * I2)` [N*m^2].
    #[must_use]
    pub const fn bending_rigidities_nm2(&self) -> (f64, f64) {
        (self.ei1_nm2, self.ei2_nm2)
    }

    /// St. Venant torsional rigidity `G * J` [N*m^2].
    #[must_use]
    pub const fn torsional_rigidity_nm2(&self) -> f64 {
        self.gj_nm2
    }

    /// Total rest arc length `sum_e l0_e` [m].
    #[must_use]
    pub fn total_length_m(&self) -> f64 {
        self.rest_lengths.iter().copied().sum()
    }

    /// Effective discrete twist span `sum_h l_bar_h` [m] between edge-0 midpoint
    /// and edge-`(n_edge - 1)` midpoint (`tau = G * J * (theta_tip - theta_root) / L_twist`).
    #[must_use]
    pub fn twist_span_length_m(&self) -> f64 {
        self.voronoi_lengths.iter().copied().sum()
    }

    /// Analytical end-to-end linear torsional stiffness `G * J / twist_span_length_m` [N*m/rad].
    #[must_use]
    pub fn analytical_torsional_stiffness_nm_per_rad(&self) -> f64 {
        self.gj_nm2 / self.twist_span_length_m()
    }

    /// Total lumped mass `sum_e rho * A * l0_e` [kg].
    #[must_use]
    pub const fn total_mass_kg(&self) -> f64 {
        self.total_mass_kg
    }

    /// Lumped translational mass per vertex `[kg]` (`len == vertex_count()`).
    #[must_use]
    pub fn vertex_masses(&self) -> &[f64] {
        &self.vertex_mass
    }

    /// Rest-state centerline vertex positions `[m]` (`len == vertex_count()`).
    #[must_use]
    pub fn rest_positions(&self) -> &[[f64; 3]] {
        &self.rest_positions
    }

    /// Uniform gravity acceleration `[m/s^2]` baked into potential energy.
    #[must_use]
    pub const fn gravity_m_s2(&self) -> [f64; 3] {
        self.gravity_m_s2
    }

    /// Update live uniform gravity acceleration `[m/s^2]` without rebuilding the rod.
    pub fn set_gravity(&mut self, gravity_m_s2: [f64; 3]) -> Result<(), DerRodError> {
        for &g in &gravity_m_s2 {
            check_finite(g, "gravity_m_s2")?;
        }
        self.gravity_m_s2 = gravity_m_s2;
        Ok(())
    }

    /// Rest-state edge lengths `l0_e` [m].
    #[must_use]
    pub fn rest_lengths(&self) -> &[f64] {
        &self.rest_lengths
    }

    /// Rest-state Voronoi hinge lengths `l_bar_h = 0.5 * (l0_h + l0_{h+1})` [m].
    #[must_use]
    pub fn voronoi_lengths(&self) -> &[f64] {
        &self.voronoi_lengths
    }

    /// Rest-state initial [`DerCableState`] with pre-allocated scratch buffers
    /// and linearly interpolated twist when both ends have prescribed twist angles.
    #[must_use]
    pub fn initial_state(&self) -> DerCableState {
        let mut scratch = DerScratch::default();
        scratch.ensure_sized(self.n_vert);
        DerCableState {
            positions: self.rest_positions.clone(),
            velocities: vec![[0.0_f64; 3]; self.n_vert],
            twist: self.initial_twist.iter().map(|&t| canon_f64(t)).collect(),
            twist_vel: vec![0.0_f64; self.n_edge],
            ref_tangents: self.rest_tangents.clone(),
            ref_u: self.rest_u.clone(),
            ref_v: self.rest_v.clone(),
            ref_twist: vec![0.0_f64; self.n_hinge],
            scratch,
        }
    }

    /// Construct a straight uniform-torque initial state with constant hinge torque
    /// `torque_nm` (`theta_{h+1} - theta_h = torque_nm * l_bar_h / (G * J)`).
    pub fn uniform_torque_state(&self, torque_nm: f64) -> Result<DerCableState, DerRodError> {
        check_finite(torque_nm, "torque_nm")?;
        let mut st = self.initial_state();
        let mut th = st.twist[0];
        for h in 0..self.n_hinge {
            th += torque_nm * self.voronoi_lengths[h] / self.gj_nm2;
            st.twist[h + 1] = canon_f64(th);
        }
        Ok(st)
    }

    /// Validate lengths, finiteness, edge lengths, and Bishop frame orthonormality.
    pub fn validate_state(&self, state: &DerCableState) -> Result<(), DerRodError> {
        check_len("positions", self.n_vert, state.positions.len())?;
        check_len("velocities", self.n_vert, state.velocities.len())?;
        check_len("twist", self.n_edge, state.twist.len())?;
        check_len("twist_vel", self.n_edge, state.twist_vel.len())?;
        check_len("ref_tangents", self.n_edge, state.ref_tangents.len())?;
        check_len("ref_u", self.n_edge, state.ref_u.len())?;
        check_len("ref_v", self.n_edge, state.ref_v.len())?;
        check_len("ref_twist", self.n_hinge, state.ref_twist.len())?;

        for &p in &state.positions {
            if !vec3_is_finite(p) {
                return Err(DerRodError::Invalid("non-finite vertex position"));
            }
        }
        for &v in &state.velocities {
            if !vec3_is_finite(v) {
                return Err(DerRodError::Invalid("non-finite vertex velocity"));
            }
        }
        for &t in &state.twist {
            check_finite(t, "twist")?;
        }
        for &w in &state.twist_vel {
            check_finite(w, "twist_vel")?;
        }
        for &dp in &state.ref_twist {
            check_finite(dp, "ref_twist")?;
        }
        for e in 0..self.n_edge {
            let te = state.ref_tangents[e];
            let ue = state.ref_u[e];
            let ve = state.ref_v[e];
            if !(vec3_is_finite(te) && vec3_is_finite(ue) && vec3_is_finite(ve)) {
                return Err(DerRodError::InvalidBishopFrame {
                    edge: e,
                    reason: "non-finite frame vector",
                });
            }
            if (vnorm(te) - 1.0_f64).abs() > FRAME_ORTHO_TOL {
                return Err(DerRodError::InvalidBishopFrame {
                    edge: e,
                    reason: "tangent is not unit length",
                });
            }
            if (vnorm(ue) - 1.0_f64).abs() > FRAME_ORTHO_TOL {
                return Err(DerRodError::InvalidBishopFrame {
                    edge: e,
                    reason: "director u is not unit length",
                });
            }
            if (vnorm(ve) - 1.0_f64).abs() > FRAME_ORTHO_TOL {
                return Err(DerRodError::InvalidBishopFrame {
                    edge: e,
                    reason: "director v is not unit length",
                });
            }
            if vdot(te, ue).abs() > FRAME_ORTHO_TOL {
                return Err(DerRodError::InvalidBishopFrame {
                    edge: e,
                    reason: "director u is not orthogonal to tangent",
                });
            }
            let cross = vcross(te, ue);
            if vnorm(vsub(cross, ve)) > FRAME_ORTHO_TOL {
                return Err(DerRodError::InvalidBishopFrame {
                    edge: e,
                    reason: "director v disagrees with t x u",
                });
            }
        }
        Ok(())
    }

    /// Compute the exact kinetic, stretching, bending, twisting, and gravitational
    /// energy breakdown of `state`.
    pub fn energy_breakdown(
        &self,
        state: &DerCableState,
    ) -> Result<DerEnergyBreakdown, DerRodError> {
        self.validate_state(state)?;
        let mut kinetic_j = 0.0_f64;
        let mut gravity_j = 0.0_f64;
        for v in 0..self.n_vert {
            let mv = self.vertex_mass[v];
            let vel = state.velocities[v];
            kinetic_j += 0.5_f64 * mv * vdot(vel, vel);
            let disp = vsub(state.positions[v], self.rest_positions[v]);
            gravity_j -= mv * vdot(self.gravity_m_s2, disp);
        }
        for e in 0..self.n_edge {
            let je = self.mass_diag[twist_dof(e)];
            let w = state.twist_vel[e];
            kinetic_j += 0.5_f64 * je * w * w;
        }

        let mut stretch_j = 0.0_f64;
        let mut bend_j = 0.0_f64;
        let mut twist_j = 0.0_f64;

        // Compute current transported frames without allocating by reusing small locals
        // in a single pass across consecutive edges.
        let mut prev_t = [0.0_f64; 3];
        let mut prev_u = [0.0_f64; 3];
        let mut prev_v = [0.0_f64; 3];

        for e in 0..self.n_edge {
            let d = vsub(state.positions[e + 1], state.positions[e]);
            let len = vnorm(d);
            if !(len.is_finite() && len > MIN_EDGE_LENGTH_M) {
                return Err(DerRodError::DegenerateEdge {
                    edge: e,
                    length_m: len,
                });
            }
            let te = [d[0] / len, d[1] / len, d[2] / len];
            let dl = len - self.rest_lengths[e];
            stretch_j += 0.5_f64 * (self.ea_n / self.rest_lengths[e]) * dl * dl;

            let (ue, ve) = self.transport_edge_frame(e, state, te)?;

            if e > 0 {
                let h = e - 1;
                let l_bar = self.voronoi_lengths[h];
                let k1 = self.ei1_nm2 / (2.0_f64 * l_bar);
                let k2 = self.ei2_nm2 / (2.0_f64 * l_bar);
                let kt = self.gj_nm2 / (2.0_f64 * l_bar);
                let (kb, _, _) = curvature_binormal_at(
                    h,
                    state.positions[h],
                    state.positions[h + 1],
                    state.positions[h + 2],
                )?;
                let [w1_0, w2_0] = self.rest_omega0[h];

                for (edge_idx, u_ref, v_ref) in [(h, prev_u, prev_v), (e, ue, ve)] {
                    let (se, ce) = det::sin_cos(state.twist[edge_idx]);
                    let om0 = vdot(kb, u_ref);
                    let om1 = vdot(kb, v_ref);
                    let w1 = ce * om0 + se * om1;
                    let w2 = -se * om0 + ce * om1;
                    let dw1 = w1 - w1_0;
                    let dw2 = w2 - w2_0;
                    bend_j += 0.5_f64 * (k1 * dw1 * dw1 + k2 * dw2 * dw2);
                }

                let dpsi = unwrap_reference_twist(h, prev_t, te, prev_u, ue, state.ref_twist[h])?;
                let m_h = state.twist[e] - state.twist[h] + dpsi - self.rest_twist0[h];
                twist_j += kt * m_h * m_h;
            }

            prev_t = te;
            prev_u = ue;
            prev_v = ve;
        }

        let breakdown = DerEnergyBreakdown {
            kinetic_j,
            stretch_j,
            bend_j,
            twist_j,
            gravity_j,
        };
        if !breakdown.total_j().is_finite() {
            return Err(DerRodError::Invalid("rod energy overflowed"));
        }
        Ok(breakdown)
    }

    /// Evaluate exact potential energy `U(positions, twist)` (elastic + gravity)
    /// and its exact analytical interleaved gradient `dU / dq` (`len == dof_count()`),
    /// differentiating through the time-parallel Bishop frame transport from
    /// `ref_state`'s stored `(ref_tangents, ref_u, ref_twist)`.
    pub fn potential_energy_and_gradient(
        &self,
        positions: &[[f64; 3]],
        twist: &[f64],
        ref_state: &DerCableState,
        grad_out: &mut Vec<f64>,
    ) -> Result<f64, DerRodError> {
        self.validate_state(ref_state)?;
        check_len("positions", self.n_vert, positions.len())?;
        check_len("twist", self.n_edge, twist.len())?;
        let mut scratch = DerScratch::default();
        scratch.ensure_sized(self.n_vert);
        let energy =
            self.eval_potential_and_grad(positions, twist, ref_state, &mut scratch, false)?;
        grad_out.clear();
        grad_out.extend_from_slice(&scratch.grad);
        Ok(energy)
    }

    /// Advance one damped discrete-metric implicit step `(M + h D + h^2 K_spd) v_new = rhs`
    /// from `old` into `new`, performing **zero heap allocations** once `new`'s buffers
    /// are sized (guaranteed after `initial_state()` or a single warm-up call).
    ///
    /// Strictly pure wrt `new`: no numerical content of `new` is ever read before overwrite.
    #[allow(clippy::too_many_lines)]
    pub fn step_into(
        &self,
        old: &DerCableState,
        dt_s: f64,
        loads: &DerTipLoads,
        new: &mut DerCableState,
    ) -> Result<DerStepReport, DerRodError> {
        check_pos(dt_s, "dt_s")?;
        if !(vec3_is_finite(loads.force_n) && loads.twist_torque_nm.is_finite()) {
            return Err(DerRodError::Invalid("non-finite external tip load"));
        }
        self.validate_state(old)?;
        let energy_before = self.energy_breakdown(old)?.total_j();

        new.ensure_sized(self.n_vert);
        let scratch = &mut new.scratch;

        // 1. Evaluate exact analytical gradient & SPD Gauss-Newton stiffness K_spd at old state.
        let _u_old =
            self.eval_potential_and_grad(&old.positions, &old.twist, old, scratch, true)?;

        // 2. Assemble discrete effective metric:
        //    A = M + h D + h^2 K_spd = (1 + h alpha) M + (h beta + h^2) K_spd
        //    rhs = M v_old + h (f_ext - grad_U(q_old))
        let m_scale = 1.0_f64 + dt_s * self.damping.alpha_mass_per_s;
        let k_scale = dt_s * self.damping.beta_stiff_s + dt_s * dt_s;
        for (a, &k) in scratch.a_band.iter_mut().zip(&scratch.k_spd_band) {
            *a = k_scale * k;
        }
        for i in 0..self.n_dof {
            scratch.a_band[i * BAND_STRIDE] += m_scale * self.mass_diag[i];
        }

        for v in 0..self.n_vert {
            for c in 0..3 {
                let d = vert_dof(v, c);
                scratch.rhs[d] = self.mass_diag[d] * old.velocities[v][c] - dt_s * scratch.grad[d];
            }
        }
        for e in 0..self.n_edge {
            let d = twist_dof(e);
            scratch.rhs[d] = self.mass_diag[d] * old.twist_vel[e] - dt_s * scratch.grad[d];
        }

        // Apply external tip force (last vertex) and axial twist torque (last edge).
        let tip_v = self.n_vert - 1;
        let tip_e = self.n_edge - 1;
        for c in 0..3 {
            scratch.rhs[vert_dof(tip_v, c)] += dt_s * loads.force_n[c];
        }
        scratch.rhs[twist_dof(tip_e)] += dt_s * loads.twist_torque_nm;

        // Enforce homogeneous Dirichlet boundary conditions on fixed DOFs (v_new = 0).
        apply_band_dirichlet(&self.fixed_dof, &mut scratch.a_band, &mut scratch.rhs);

        let mut rhs_inf = 0.0_f64;
        for &r in &scratch.rhs {
            rhs_inf = rhs_inf.max(r.abs());
        }

        // 3. Banded Cholesky factorization & back-substitution (strictly SPD).
        banded_cholesky_factor(self.n_dof, &scratch.a_band, &mut scratch.chol_band)?;
        banded_cholesky_solve(
            self.n_dof,
            &scratch.chol_band,
            &scratch.rhs,
            &mut scratch.v_new,
        );
        let linear_residual_inf =
            banded_sym_residual_inf(self.n_dof, &scratch.a_band, &scratch.v_new, &scratch.rhs);

        // 4. Exact non-negative Rayleigh dissipation dt * (alpha * v^T M v + beta * v^T K_spd v).
        let mut v_m_v = 0.0_f64;
        for i in 0..self.n_dof {
            let vi = scratch.v_new[i];
            if !vi.is_finite() {
                return Err(DerRodError::Invalid("non-finite solved velocity"));
            }
            v_m_v += self.mass_diag[i] * vi * vi;
        }
        let v_k_v = if self.damping.beta_stiff_s > 0.0_f64 {
            banded_sym_quad_form(self.n_dof, &scratch.k_spd_band, &scratch.v_new).max(0.0_f64)
        } else {
            0.0_f64
        };
        let dissipated_j =
            dt_s * (self.damping.alpha_mass_per_s * v_m_v + self.damping.beta_stiff_s * v_k_v);

        // 5. Advance positions and twist angles (semi-implicit / backward-Euler kinematics).
        for v in 0..self.n_vert {
            for c in 0..3 {
                let d = vert_dof(v, c);
                if self.fixed_dof[d] {
                    new.velocities[v][c] = 0.0_f64;
                    new.positions[v][c] = canon_f64(old.positions[v][c]);
                } else {
                    let vn = scratch.v_new[d];
                    let pn = old.positions[v][c] + dt_s * vn;
                    if !pn.is_finite() {
                        return Err(DerRodError::Invalid("position update overflowed"));
                    }
                    new.velocities[v][c] = canon_f64(vn);
                    new.positions[v][c] = canon_f64(pn);
                }
            }
        }
        for e in 0..self.n_edge {
            let d = twist_dof(e);
            if self.fixed_dof[d] {
                new.twist_vel[e] = 0.0_f64;
                new.twist[e] = canon_f64(old.twist[e]);
            } else {
                let wn = scratch.v_new[d];
                let tn = old.twist[e] + dt_s * wn;
                if !tn.is_finite() {
                    return Err(DerRodError::Invalid("twist update overflowed"));
                }
                new.twist_vel[e] = canon_f64(wn);
                new.twist[e] = canon_f64(tn);
            }
        }

        // 6. Time-parallel transport of Bishop reference frames (u_e, v_e) onto new edges,
        //    plus continuous unwrapped reference twist dpsi_h.
        for e in 0..self.n_edge {
            let diff = vsub(new.positions[e + 1], new.positions[e]);
            let len = vnorm(diff);
            if !(len.is_finite() && len > MIN_EDGE_LENGTH_M) {
                return Err(DerRodError::DegenerateEdge {
                    edge: e,
                    length_m: len,
                });
            }
            let te = [diff[0] / len, diff[1] / len, diff[2] / len];
            let (ue, ve) = self.transport_edge_frame(e, old, te)?;
            new.ref_tangents[e] = canon_vec3(te);
            new.ref_u[e] = canon_vec3(ue);
            new.ref_v[e] = canon_vec3(ve);
        }
        for h in 0..self.n_hinge {
            let dpsi = unwrap_reference_twist(
                h,
                new.ref_tangents[h],
                new.ref_tangents[h + 1],
                new.ref_u[h],
                new.ref_u[h + 1],
                old.ref_twist[h],
            )?;
            new.ref_twist[h] = canon_f64(dpsi);
        }

        // 7. Exact post-step mechanical energy & honest numerical residual.
        let energy_after = self.energy_breakdown(new)?.total_j();
        let external_work_j = dt_s
            * (vdot(loads.force_n, new.velocities[tip_v])
                + loads.twist_torque_nm * new.twist_vel[tip_e]);
        let numerical_loss_j = (external_work_j - dissipated_j) - (energy_after - energy_before);

        if !(energy_after.is_finite()
            && dissipated_j.is_finite()
            && external_work_j.is_finite()
            && numerical_loss_j.is_finite()
            && linear_residual_inf.is_finite())
        {
            return Err(DerRodError::Invalid("step diagnostic quantity overflowed"));
        }

        Ok(DerStepReport {
            energy_before_j: energy_before,
            energy_after_j: energy_after,
            dissipated_j,
            external_work_j,
            numerical_loss_j,
            linear_residual_inf,
            rhs_inf,
        })
    }

    /// Advance the rod by `dt_s` under general per-vertex external forces
    /// `vertex_forces_n` (`len == n_vert`), optional per-edge axial twist torques
    /// `edge_torques_nm` (empty or `len == n_edge`), and optional symmetric PSD
    /// `3×3` per-vertex implicit contact metric blocks `vertex_metric_blocks_3x3`
    /// (empty or `len == n_vert`, already scaled to velocity form `h * (h K_c + C_c)`
    /// and folded straight into the banded SPD metric without widening half-bandwidth).
    ///
    /// Moving pinned vertices (whose `fixed_dof` entries are `true`) prescribe
    /// `v_new = old.velocities[v]` via exact non-homogeneous banded Dirichlet
    /// elimination and keep `new.positions[v] = old.positions[v]`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step_with_nodal_loads_into(
        &self,
        old: &DerCableState,
        dt_s: f64,
        vertex_forces_n: &[[f64; 3]],
        edge_torques_nm: &[f64],
        vertex_metric_blocks_3x3: &[[[f64; 3]; 3]],
        new: &mut DerCableState,
    ) -> Result<DerStepReport, DerRodError> {
        check_pos(dt_s, "dt_s")?;
        if vertex_forces_n.len() != self.n_vert {
            return Err(DerRodError::Invalid(
                "vertex_forces_n length does not match vertex_count",
            ));
        }
        if !edge_torques_nm.is_empty() && edge_torques_nm.len() != self.n_edge {
            return Err(DerRodError::Invalid(
                "edge_torques_nm length must be 0 or edge_count",
            ));
        }
        if !vertex_metric_blocks_3x3.is_empty() && vertex_metric_blocks_3x3.len() != self.n_vert {
            return Err(DerRodError::Invalid(
                "vertex_metric_blocks_3x3 length must be 0 or vertex_count",
            ));
        }
        for &f in vertex_forces_n {
            if !vec3_is_finite(f) {
                return Err(DerRodError::Invalid("non-finite vertex external force"));
            }
        }
        for &t in edge_torques_nm {
            if !t.is_finite() {
                return Err(DerRodError::Invalid("non-finite edge twist torque"));
            }
        }
        for blk in vertex_metric_blocks_3x3 {
            for row in blk {
                if !vec3_is_finite(*row) {
                    return Err(DerRodError::Invalid("non-finite vertex contact metric block"));
                }
            }
        }
        self.validate_state(old)?;
        let energy_before = self.energy_breakdown(old)?.total_j();

        new.ensure_sized(self.n_vert);
        let scratch = &mut new.scratch;

        // 1. Evaluate exact analytical elastic gradient & SPD Gauss-Newton stiffness K_spd.
        let _u_old =
            self.eval_potential_and_grad(&old.positions, &old.twist, old, scratch, true)?;

        // 2. Assemble discrete effective metric A = (1 + h alpha) M + (h beta + h^2) K_spd + B_c.
        let m_scale = 1.0_f64 + dt_s * self.damping.alpha_mass_per_s;
        let k_scale = dt_s * self.damping.beta_stiff_s + dt_s * dt_s;
        for (a, &k) in scratch.a_band.iter_mut().zip(&scratch.k_spd_band) {
            *a = k_scale * k;
        }
        for i in 0..self.n_dof {
            scratch.a_band[i * BAND_STRIDE] += m_scale * self.mass_diag[i];
        }
        if !vertex_metric_blocks_3x3.is_empty() {
            for (v, blk) in vertex_metric_blocks_3x3.iter().enumerate() {
                let d0 = vert_dof(v, 0);
                let b10 = 0.5 * (blk[1][0] + blk[0][1]);
                let b20 = 0.5 * (blk[2][0] + blk[0][2]);
                let b21 = 0.5 * (blk[2][1] + blk[1][2]);
                scratch.a_band[d0 * BAND_STRIDE] += blk[0][0];
                scratch.a_band[(d0 + 1) * BAND_STRIDE + 1] += b10;
                scratch.a_band[(d0 + 1) * BAND_STRIDE] += blk[1][1];
                scratch.a_band[(d0 + 2) * BAND_STRIDE + 2] += b20;
                scratch.a_band[(d0 + 2) * BAND_STRIDE + 1] += b21;
                scratch.a_band[(d0 + 2) * BAND_STRIDE] += blk[2][2];
            }
        }

        for v in 0..self.n_vert {
            for c in 0..3 {
                let d = vert_dof(v, c);
                scratch.rhs[d] = self.mass_diag[d] * old.velocities[v][c]
                    + dt_s * (vertex_forces_n[v][c] - scratch.grad[d]);
            }
        }
        for e in 0..self.n_edge {
            let d = twist_dof(e);
            let tau = edge_torques_nm.get(e).copied().unwrap_or(0.0_f64);
            scratch.rhs[d] = self.mass_diag[d] * old.twist_vel[e] + dt_s * (tau - scratch.grad[d]);
        }

        // Enforce (possibly moving) Dirichlet velocities on pinned DOFs.
        let mut prescribed_v = vec![0.0_f64; self.n_dof];
        for v in 0..self.n_vert {
            for c in 0..3 {
                let d = vert_dof(v, c);
                if self.fixed_dof[d] {
                    prescribed_v[d] = old.velocities[v][c];
                }
            }
        }
        apply_band_dirichlet_values(
            &self.fixed_dof,
            &prescribed_v,
            &mut scratch.a_band,
            &mut scratch.rhs,
        );

        let mut rhs_inf = 0.0_f64;
        for &r in &scratch.rhs {
            rhs_inf = rhs_inf.max(r.abs());
        }

        // 3. Banded Cholesky factorization & solve (O(n_vert), strictly SPD).
        banded_cholesky_factor(self.n_dof, &scratch.a_band, &mut scratch.chol_band)?;
        banded_cholesky_solve(
            self.n_dof,
            &scratch.chol_band,
            &scratch.rhs,
            &mut scratch.v_new,
        );
        let linear_residual_inf =
            banded_sym_residual_inf(self.n_dof, &scratch.a_band, &scratch.v_new, &scratch.rhs);

        // 4. Exact non-negative Rayleigh dissipation.
        let mut v_m_v = 0.0_f64;
        for i in 0..self.n_dof {
            let vi = scratch.v_new[i];
            if !vi.is_finite() {
                return Err(DerRodError::Invalid("non-finite solved velocity"));
            }
            v_m_v += self.mass_diag[i] * vi * vi;
        }
        let v_k_v = if self.damping.beta_stiff_s > 0.0_f64 {
            banded_sym_quad_form(self.n_dof, &scratch.k_spd_band, &scratch.v_new).max(0.0_f64)
        } else {
            0.0_f64
        };
        let dissipated_j =
            dt_s * (self.damping.alpha_mass_per_s * v_m_v + self.damping.beta_stiff_s * v_k_v);

        // 5. Advance free positions/twists; keep pinned positions/velocities at prescribed values.
        for v in 0..self.n_vert {
            for c in 0..3 {
                let d = vert_dof(v, c);
                if self.fixed_dof[d] {
                    new.velocities[v][c] = canon_f64(old.velocities[v][c]);
                    new.positions[v][c] = canon_f64(old.positions[v][c]);
                } else {
                    let vn = scratch.v_new[d];
                    let pn = old.positions[v][c] + dt_s * vn;
                    if !pn.is_finite() {
                        return Err(DerRodError::Invalid("position update overflowed"));
                    }
                    new.velocities[v][c] = canon_f64(vn);
                    new.positions[v][c] = canon_f64(pn);
                }
            }
        }
        for e in 0..self.n_edge {
            let d = twist_dof(e);
            if self.fixed_dof[d] {
                new.twist_vel[e] = 0.0_f64;
                new.twist[e] = canon_f64(old.twist[e]);
            } else {
                let wn = scratch.v_new[d];
                let tn = old.twist[e] + dt_s * wn;
                if !tn.is_finite() {
                    return Err(DerRodError::Invalid("twist update overflowed"));
                }
                new.twist_vel[e] = canon_f64(wn);
                new.twist[e] = canon_f64(tn);
            }
        }

        // 6. Time-parallel transport of Bishop reference frames & continuous unwrapped ref_twist.
        for e in 0..self.n_edge {
            let diff = vsub(new.positions[e + 1], new.positions[e]);
            let len = vnorm(diff);
            if !(len.is_finite() && len > MIN_EDGE_LENGTH_M) {
                return Err(DerRodError::DegenerateEdge {
                    edge: e,
                    length_m: len,
                });
            }
            let te = [diff[0] / len, diff[1] / len, diff[2] / len];
            let (ue, ve) = self.transport_edge_frame(e, old, te)?;
            new.ref_tangents[e] = canon_vec3(te);
            new.ref_u[e] = canon_vec3(ue);
            new.ref_v[e] = canon_vec3(ve);
        }
        for h in 0..self.n_hinge {
            let dpsi = unwrap_reference_twist(
                h,
                new.ref_tangents[h],
                new.ref_tangents[h + 1],
                new.ref_u[h],
                new.ref_u[h + 1],
                old.ref_twist[h],
            )?;
            new.ref_twist[h] = canon_f64(dpsi);
        }

        // 7. Post-step mechanical energy & external work audit.
        let energy_after = self.energy_breakdown(new)?.total_j();
        let mut ext_power_w = 0.0_f64;
        for v in 0..self.n_vert {
            ext_power_w += vdot(vertex_forces_n[v], new.velocities[v]);
        }
        for (e, &tau) in edge_torques_nm.iter().enumerate() {
            ext_power_w += tau * new.twist_vel[e];
        }
        let external_work_j = dt_s * ext_power_w;
        let numerical_loss_j = (external_work_j - dissipated_j) - (energy_after - energy_before);

        if !(energy_after.is_finite()
            && dissipated_j.is_finite()
            && external_work_j.is_finite()
            && numerical_loss_j.is_finite()
            && linear_residual_inf.is_finite())
        {
            return Err(DerRodError::Invalid("step diagnostic quantity overflowed"));
        }

        Ok(DerStepReport {
            energy_before_j: energy_before,
            energy_after_j: energy_after,
            dissipated_j,
            external_work_j,
            numerical_loss_j,
            linear_residual_inf,
            rhs_inf,
        })
    }

    /// Solve quasistatic equilibrium (`grad_U(q) = f_ext` on free DOFs) starting from
    /// `state` using Levenberg-Marquardt regularized Gauss-Newton with Armijo backtracking
    /// and time-parallel Bishop frame updates.
    #[allow(clippy::too_many_lines)]
    pub fn solve_equilibrium(
        &self,
        state: &mut DerCableState,
        loads: &DerTipLoads,
        max_iters: usize,
        residual_tol: f64,
    ) -> Result<DerEquilibriumReport, DerRodError> {
        check_pos(residual_tol, "residual_tol")?;
        if !(vec3_is_finite(loads.force_n) && loads.twist_torque_nm.is_finite()) {
            return Err(DerRodError::Invalid("non-finite external tip load"));
        }
        if max_iters == 0 {
            return Err(DerRodError::Invalid("max_iters must be >= 1"));
        }
        self.validate_state(state)?;
        state.velocities.fill([0.0_f64; 3]);
        state.twist_vel.fill(0.0_f64);

        let tip_v = self.n_vert - 1;
        let tip_e = self.n_edge - 1;
        let total_pot = |u: f64, pos: &[[f64; 3]], tw: &[f64]| -> f64 {
            let disp_tip = vsub(pos[tip_v], self.rest_positions[tip_v]);
            u - vdot(loads.force_n, disp_tip) - loads.twist_torque_nm * tw[tip_e]
        };

        let mut scratch = DerScratch::default();
        scratch.ensure_sized(self.n_vert);
        let mut trial_pos = state.positions.clone();
        let mut trial_tw = state.twist.clone();
        let mut lambda = 1.0e-12_f64;
        let mut last_res = f64::INFINITY;

        for iter in 0..max_iters {
            let u_cur = self.eval_potential_and_grad(
                &state.positions,
                &state.twist,
                state,
                &mut scratch,
                true,
            )?;
            let phi_cur = total_pot(u_cur, &state.positions, &state.twist);

            // Build negative residual rhs = f_ext - grad_U.
            let mut res_inf = 0.0_f64;
            for i in 0..self.n_dof {
                scratch.rhs[i] = -scratch.grad[i];
            }
            for c in 0..3 {
                scratch.rhs[vert_dof(tip_v, c)] += loads.force_n[c];
            }
            scratch.rhs[twist_dof(tip_e)] += loads.twist_torque_nm;
            for i in 0..self.n_dof {
                if self.fixed_dof[i] {
                    scratch.rhs[i] = 0.0_f64;
                } else {
                    res_inf = res_inf.max(scratch.rhs[i].abs());
                }
            }
            last_res = res_inf;
            if res_inf <= residual_tol {
                return Ok(DerEquilibriumReport {
                    iterations: iter,
                    residual_inf: res_inf,
                    potential_energy_j: u_cur,
                });
            }

            // Factor (K_spd + lambda * diag(K_spd)) with Marquardt diagonal scaling so
            // slender beams (EA/dl >> EI/dl^3) stay uniformly conditioned across axes.
            let mut factored = false;
            for _ in 0..16 {
                scratch.a_band.copy_from_slice(&scratch.k_spd_band);
                for i in 0..self.n_dof {
                    if !self.fixed_dof[i] {
                        let d_i = scratch.k_spd_band[i * BAND_STRIDE].max(1.0e-12_f64);
                        scratch.a_band[i * BAND_STRIDE] += lambda * d_i;
                    }
                }
                apply_band_dirichlet(&self.fixed_dof, &mut scratch.a_band, &mut scratch.rhs);
                if banded_cholesky_factor(self.n_dof, &scratch.a_band, &mut scratch.chol_band)
                    .is_ok()
                {
                    factored = true;
                    break;
                }
                lambda = (lambda * 10.0_f64).max(1.0e-10_f64);
            }
            if !factored {
                return Err(DerRodError::NonConverged {
                    iterations: iter,
                    residual_norm: res_inf,
                });
            }

            banded_cholesky_solve(
                self.n_dof,
                &scratch.chol_band,
                &scratch.rhs,
                &mut scratch.v_new,
            );
            let mut slope = 0.0_f64;
            for i in 0..self.n_dof {
                if !self.fixed_dof[i] {
                    slope -= scratch.rhs[i] * scratch.v_new[i];
                }
            }

            // Armijo backtracking line search on total potential energy.
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            for _ in 0..32 {
                for v in 0..self.n_vert {
                    for c in 0..3 {
                        let d = vert_dof(v, c);
                        trial_pos[v][c] = if self.fixed_dof[d] {
                            state.positions[v][c]
                        } else {
                            state.positions[v][c] + alpha * scratch.v_new[d]
                        };
                    }
                }
                for e in 0..self.n_edge {
                    let d = twist_dof(e);
                    trial_tw[e] = if self.fixed_dof[d] {
                        state.twist[e]
                    } else {
                        state.twist[e] + alpha * scratch.v_new[d]
                    };
                }
                if let Ok(u_try) = self.eval_potential_only(&trial_pos, &trial_tw, state) {
                    let phi_try = total_pot(u_try, &trial_pos, &trial_tw);
                    let tol_round =
                        32.0_f64 * f64::EPSILON * (phi_cur.abs() + phi_try.abs() + 1.0_f64);
                    if phi_try <= phi_cur + 1.0e-4_f64 * alpha * slope + tol_round {
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5_f64;
            }

            if !accepted {
                lambda = (lambda * 100.0_f64).min(1.0e6_f64);
                continue;
            }

            // Commit trial configuration and parallel-transport Bishop frames.
            for v in 0..self.n_vert {
                state.positions[v] = canon_vec3(trial_pos[v]);
            }
            for e in 0..self.n_edge {
                state.twist[e] = canon_f64(trial_tw[e]);
            }
            for e in 0..self.n_edge {
                let diff = vsub(state.positions[e + 1], state.positions[e]);
                let len = vnorm(diff);
                let te = [diff[0] / len, diff[1] / len, diff[2] / len];
                let (ue, ve) = self.transport_edge_frame(e, state, te)?;
                state.ref_tangents[e] = canon_vec3(te);
                state.ref_u[e] = canon_vec3(ue);
                state.ref_v[e] = canon_vec3(ve);
            }
            for h in 0..self.n_hinge {
                let dpsi = unwrap_reference_twist(
                    h,
                    state.ref_tangents[h],
                    state.ref_tangents[h + 1],
                    state.ref_u[h],
                    state.ref_u[h + 1],
                    state.ref_twist[h],
                )?;
                state.ref_twist[h] = canon_f64(dpsi);
            }

            if alpha > 0.5_f64 {
                lambda = (lambda * 0.25_f64).max(1.0e-14_f64);
            } else {
                lambda = (lambda * 4.0_f64).min(1.0e4_f64);
            }
        }

        Err(DerRodError::NonConverged {
            iterations: max_iters,
            residual_norm: last_res,
        })
    }

    /// Count strictly non-positive pivots (negative curvature modes) of the exact
    /// tangent stiffness matrix `K_exact = d^2 U / dq^2` on the free DOFs via
    /// Sylvester's law of inertia (`banded LDLT`), assembled in `O(n_vert)` time
    /// using distance-2 banded coloring (`2 * BAND_HALF_WIDTH + 1 = 21` colors).
    ///
    /// Returns `(is_strictly_stable, non_positive_pivot_count)`.
    pub fn tangent_stability_inertia(
        &self,
        state: &DerCableState,
        fd_eps: f64,
    ) -> Result<(bool, usize), DerRodError> {
        check_pos(fd_eps, "fd_eps")?;
        self.validate_state(state)?;

        let n_colors = 2 * BAND_HALF_WIDTH + 1;
        let mut k_band = vec![0.0_f64; self.n_dof * BAND_STRIDE];
        let mut pos_p = state.positions.clone();
        let mut pos_m = state.positions.clone();
        let mut tw_p = state.twist.clone();
        let mut tw_m = state.twist.clone();
        let mut scratch_p = DerScratch::default();
        let mut scratch_m = DerScratch::default();
        scratch_p.ensure_sized(self.n_vert);
        scratch_m.ensure_sized(self.n_vert);

        for color in 0..n_colors.min(self.n_dof) {
            pos_p.copy_from_slice(&state.positions);
            pos_m.copy_from_slice(&state.positions);
            tw_p.copy_from_slice(&state.twist);
            tw_m.copy_from_slice(&state.twist);

            let mut any_free = false;
            let mut j = color;
            while j < self.n_dof {
                if !self.fixed_dof[j] {
                    any_free = true;
                    if j % 4 < 3 {
                        pos_p[j / 4][j % 4] += fd_eps;
                        pos_m[j / 4][j % 4] -= fd_eps;
                    } else {
                        tw_p[j / 4] += fd_eps;
                        tw_m[j / 4] -= fd_eps;
                    }
                }
                j += n_colors;
            }
            if !any_free {
                continue;
            }

            self.eval_potential_and_grad(&pos_p, &tw_p, state, &mut scratch_p, false)?;
            self.eval_potential_and_grad(&pos_m, &tw_m, state, &mut scratch_m, false)?;

            let inv_2eps = 0.5_f64 / fd_eps;
            let mut col = color;
            while col < self.n_dof {
                if !self.fixed_dof[col] {
                    let row_end = (col + BAND_HALF_WIDTH + 1).min(self.n_dof);
                    for row in col..row_end {
                        if !self.fixed_dof[row] {
                            let val = (scratch_p.grad[row] - scratch_m.grad[row]) * inv_2eps;
                            k_band[row * BAND_STRIDE + (row - col)] = val;
                        }
                    }
                }
                col += n_colors;
            }
        }

        for i in 0..self.n_dof {
            if self.fixed_dof[i] {
                k_band[i * BAND_STRIDE] = 1.0_f64;
            }
        }

        let neg = banded_ldlt_nonpositive_pivots(self.n_dof, &k_band)?;
        Ok((neg == 0, neg))
    }

    /// Bisect the uniform-torque straight-rod buckling threshold (`M_cr` [N*m]) in
    /// `[torque_min_nm, torque_max_nm]` using [`Self::tangent_stability_inertia`].
    ///
    /// Returns `Ok(None)` if `torque_max_nm` is still strictly stable (`neg == 0`),
    /// or `Err(Invalid)` if `torque_min_nm` is already unstable.
    pub fn estimate_critical_twist_torque(
        &self,
        torque_min_nm: f64,
        torque_max_nm: f64,
        bisection_iters: usize,
        fd_eps: f64,
    ) -> Result<Option<f64>, DerRodError> {
        check_nonneg(torque_min_nm, "torque_min_nm")?;
        check_pos(torque_max_nm, "torque_max_nm")?;
        if !(torque_min_nm < torque_max_nm) {
            return Err(DerRodError::Invalid(
                "torque_min_nm must be < torque_max_nm",
            ));
        }
        let st_lo = self.uniform_torque_state(torque_min_nm)?;
        let (stable_lo, _) = self.tangent_stability_inertia(&st_lo, fd_eps)?;
        if !stable_lo {
            return Err(DerRodError::Invalid(
                "rod is already unstable at torque_min_nm",
            ));
        }
        let st_hi = self.uniform_torque_state(torque_max_nm)?;
        let (stable_hi, _) = self.tangent_stability_inertia(&st_hi, fd_eps)?;
        if stable_hi {
            return Ok(None);
        }
        let mut lo = torque_min_nm;
        let mut hi = torque_max_nm;
        for _ in 0..bisection_iters {
            let mid = 0.5_f64 * (lo + hi);
            let st_mid = self.uniform_torque_state(mid)?;
            let (stable_mid, _) = self.tangent_stability_inertia(&st_mid, fd_eps)?;
            if stable_mid {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(Some(0.5_f64 * (lo + hi)))
    }

    /// Encode durable Markov state into `words` per [`DER_CABLE_STATE_CHARTER`].
    /// Transient scratch is excluded; `-0.0` is canonicalized to `+0.0`.
    pub fn encode_state_words(&self, state: &DerCableState, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        let count = 4 + 6 * self.n_vert + 11 * self.n_edge + self.n_hinge;
        words.reserve(count);
        words.push(DER_CODEC_TAG);
        words.push(self.n_vert as u64);
        words.push(self.n_edge as u64);
        words.push(self.n_hinge as u64);
        push_vec3_words(&state.positions, words);
        push_vec3_words(&state.velocities, words);
        push_f64_words(&state.twist, words);
        push_f64_words(&state.twist_vel, words);
        push_vec3_words(&state.ref_tangents, words);
        push_vec3_words(&state.ref_u, words);
        push_vec3_words(&state.ref_v, words);
        push_f64_words(&state.ref_twist, words);
        true
    }

    /// Decode durable Markov state from `words` per [`DER_CABLE_STATE_CHARTER`],
    /// validating topology counts, finiteness, and Bishop frame orthonormality.
    #[must_use]
    pub fn decode_state_words(&self, words: &[u64]) -> Option<DerCableState> {
        let expected = 4 + 6 * self.n_vert + 11 * self.n_edge + self.n_hinge;
        if words.len() != expected {
            return None;
        }
        if words[0] != DER_CODEC_TAG
            || words[1] != self.n_vert as u64
            || words[2] != self.n_edge as u64
            || words[3] != self.n_hinge as u64
        {
            return None;
        }
        let mut cursor = 4;
        let positions = read_vec3_words(words, &mut cursor, self.n_vert);
        let velocities = read_vec3_words(words, &mut cursor, self.n_vert);
        let twist = read_f64_words(words, &mut cursor, self.n_edge);
        let twist_vel = read_f64_words(words, &mut cursor, self.n_edge);
        let ref_tangents = read_vec3_words(words, &mut cursor, self.n_edge);
        let ref_u = read_vec3_words(words, &mut cursor, self.n_edge);
        let ref_v = read_vec3_words(words, &mut cursor, self.n_edge);
        let ref_twist = read_f64_words(words, &mut cursor, self.n_hinge);
        debug_assert_eq!(cursor, expected);

        let mut scratch = DerScratch::default();
        scratch.ensure_sized(self.n_vert);
        let state = DerCableState {
            positions,
            velocities,
            twist,
            twist_vel,
            ref_tangents,
            ref_u,
            ref_v,
            ref_twist,
            scratch,
        };
        self.validate_state(&state).ok()?;
        Some(state)
    }

    /// Append deterministic structural identity words for this component.
    pub fn identity_words_into(&self, words: &mut Vec<u64>) {
        words.push(DER_CODEC_TAG);
        words.push(self.n_vert as u64);
        match self.section {
            RodCrossSection::Circular { radius_m } => {
                words.push(0);
                words.push(canon_f64(radius_m).to_bits());
            }
            RodCrossSection::Rectangular {
                half_width_x_m,
                half_width_y_m,
            } => {
                words.push(1);
                words.push(canon_f64(half_width_x_m).to_bits());
                words.push(canon_f64(half_width_y_m).to_bits());
            }
        }
        words.extend(
            [
                self.material.young_modulus_pa,
                self.material.shear_modulus_pa,
                self.material.density_kg_m3,
                self.damping.alpha_mass_per_s,
                self.damping.beta_stiff_s,
                self.gravity_m_s2[0],
                self.gravity_m_s2[1],
                self.gravity_m_s2[2],
            ]
            .map(|x| canon_f64(x).to_bits()),
        );
        push_vec3_words(&self.rest_positions, words);
        words.push(u64::from(self.clamped_root_frame));
        words.push(u64::from(self.clamped_tail_frame));
        for &f in &self.fixed_dof {
            words.push(u64::from(f));
        }
    }

    // -----------------------------------------------------------------------
    // Internal core evaluation helpers (zero heap allocations)
    // -----------------------------------------------------------------------

    #[inline]
    fn transport_edge_frame(
        &self,
        edge: usize,
        ref_state: &DerCableState,
        t_new: [f64; 3],
    ) -> Result<([f64; 3], [f64; 3]), DerRodError> {
        let (t_from, u_from) = if (edge == 0 && self.clamped_root_frame)
            || (edge == self.n_edge - 1 && self.clamped_tail_frame)
        {
            (self.rest_tangents[edge], self.rest_u[edge])
        } else {
            (ref_state.ref_tangents[edge], ref_state.ref_u[edge])
        };
        parallel_transport_at(edge, t_from, t_new, u_from)
    }

    fn eval_potential_only(
        &self,
        positions: &[[f64; 3]],
        twist: &[f64],
        ref_state: &DerCableState,
    ) -> Result<f64, DerRodError> {
        let mut energy = 0.0_f64;
        for v in 0..self.n_vert {
            let disp = vsub(positions[v], self.rest_positions[v]);
            energy -= self.vertex_mass[v] * vdot(self.gravity_m_s2, disp);
        }
        let mut prev_t = [0.0_f64; 3];
        let mut prev_u = [0.0_f64; 3];
        let mut prev_v = [0.0_f64; 3];
        for e in 0..self.n_edge {
            let d = vsub(positions[e + 1], positions[e]);
            let len = vnorm(d);
            if !(len.is_finite() && len > MIN_EDGE_LENGTH_M) {
                return Err(DerRodError::DegenerateEdge {
                    edge: e,
                    length_m: len,
                });
            }
            let te = [d[0] / len, d[1] / len, d[2] / len];
            let dl = len - self.rest_lengths[e];
            energy += 0.5_f64 * (self.ea_n / self.rest_lengths[e]) * dl * dl;
            let (ue, ve) = self.transport_edge_frame(e, ref_state, te)?;
            if e > 0 {
                let h = e - 1;
                let l_bar = self.voronoi_lengths[h];
                let k1 = self.ei1_nm2 / (2.0_f64 * l_bar);
                let k2 = self.ei2_nm2 / (2.0_f64 * l_bar);
                let kt = self.gj_nm2 / (2.0_f64 * l_bar);
                let (kb, _, _) =
                    curvature_binormal_at(h, positions[h], positions[h + 1], positions[h + 2])?;
                let [w1_0, w2_0] = self.rest_omega0[h];
                for (edge_idx, u_ref, v_ref) in [(h, prev_u, prev_v), (e, ue, ve)] {
                    let (se, ce) = det::sin_cos(twist[edge_idx]);
                    let om0 = vdot(kb, u_ref);
                    let om1 = vdot(kb, v_ref);
                    let dw1 = ce * om0 + se * om1 - w1_0;
                    let dw2 = -se * om0 + ce * om1 - w2_0;
                    energy += 0.5_f64 * (k1 * dw1 * dw1 + k2 * dw2 * dw2);
                }
                let dpsi =
                    unwrap_reference_twist(h, prev_t, te, prev_u, ue, ref_state.ref_twist[h])?;
                let m_h = twist[e] - twist[h] + dpsi - self.rest_twist0[h];
                energy += kt * m_h * m_h;
            }
            prev_t = te;
            prev_u = ue;
            prev_v = ve;
        }
        if !energy.is_finite() {
            return Err(DerRodError::Invalid("potential energy overflowed"));
        }
        Ok(energy)
    }

    #[allow(clippy::too_many_lines)]
    fn eval_potential_and_grad(
        &self,
        positions: &[[f64; 3]],
        twist: &[f64],
        ref_state: &DerCableState,
        scratch: &mut DerScratch,
        assemble_k_spd: bool,
    ) -> Result<f64, DerRodError> {
        scratch.grad.fill(0.0_f64);
        scratch.g_edge.fill([0.0_f64; 3]);
        if assemble_k_spd {
            scratch.k_spd_band.fill(0.0_f64);
        }

        // Edge tangents, lengths, and time-parallel Bishop frames.
        for e in 0..self.n_edge {
            let diff = vsub(positions[e + 1], positions[e]);
            let len = vnorm(diff);
            if !(len.is_finite() && len > MIN_EDGE_LENGTH_M) {
                return Err(DerRodError::DegenerateEdge {
                    edge: e,
                    length_m: len,
                });
            }
            let te = [diff[0] / len, diff[1] / len, diff[2] / len];
            let (ue, ve) = self.transport_edge_frame(e, ref_state, te)?;
            scratch.l_cur[e] = len;
            scratch.t_cur[e] = te;
            scratch.u_cur[e] = ue;
            scratch.v_cur[e] = ve;
        }

        // Unwrapped hinge reference twists dpsi_h.
        for h in 0..self.n_hinge {
            scratch.dpsi_cur[h] = unwrap_reference_twist(
                h,
                scratch.t_cur[h],
                scratch.t_cur[h + 1],
                scratch.u_cur[h],
                scratch.u_cur[h + 1],
                ref_state.ref_twist[h],
            )?;
        }

        let mut energy = 0.0_f64;

        // Gravity potential & gradient (-m_v * g).
        for v in 0..self.n_vert {
            let mv = self.vertex_mass[v];
            let disp = vsub(positions[v], self.rest_positions[v]);
            energy -= mv * vdot(self.gravity_m_s2, disp);
            for c in 0..3 {
                scratch.grad[vert_dof(v, c)] -= mv * self.gravity_m_s2[c];
            }
        }

        // Axial stretching energy, gradient, and SPD stiffness block.
        for e in 0..self.n_edge {
            let l0 = self.rest_lengths[e];
            let l = scratch.l_cur[e];
            let te = scratch.t_cur[e];
            let k_s = self.ea_n / l0;
            let dl = l - l0;
            energy += 0.5_f64 * k_s * dl * dl;
            let f_mag = k_s * dl;
            for c in 0..3 {
                let fc = f_mag * te[c];
                scratch.grad[vert_dof(e, c)] -= fc;
                scratch.grad[vert_dof(e + 1, c)] += fc;
            }
            if assemble_k_spd {
                let eps_pos = (dl / l).max(0.0_f64);
                for r in 0..3 {
                    for c in 0..3 {
                        let diag = if r == c { 1.0_f64 } else { 0.0_f64 };
                        let krc = k_s * (te[r] * te[c] + eps_pos * (diag - te[r] * te[c]));
                        let i0 = vert_dof(e, r);
                        let j0 = vert_dof(e, c);
                        let i1 = vert_dof(e + 1, r);
                        let j1 = vert_dof(e + 1, c);
                        if i0 >= j0 {
                            scratch.k_spd_band[i0 * BAND_STRIDE + (i0 - j0)] += krc;
                            scratch.k_spd_band[i1 * BAND_STRIDE + (i1 - j1)] += krc;
                        }
                        // Cross block (i1 > j0 always since e + 1 > e).
                        scratch.k_spd_band[i1 * BAND_STRIDE + (i1 - j0)] -= krc;
                    }
                }
            }
        }

        // Interior hinge bending and twisting energies, gradients, and SPSD stiffness.
        for h in 0..self.n_hinge {
            let l_bar = self.voronoi_lengths[h];
            let k1 = self.ei1_nm2 / (2.0_f64 * l_bar);
            let k2 = self.ei2_nm2 / (2.0_f64 * l_bar);
            let kt = self.gj_nm2 / (2.0_f64 * l_bar);
            let (kb, _, _, jac) = curvature_binormal_with_jacobian_at(
                h,
                positions[h],
                positions[h + 1],
                positions[h + 2],
            )?;
            let [w1_0, w2_0] = self.rest_omega0[h];
            let mut g_kb = [0.0_f64; 3];
            let omit_theta_gn = self.is_isotropic && self.hinge_straight_ref[h];

            let v_dofs: [usize; 9] = [
                vert_dof(h, 0),
                vert_dof(h, 1),
                vert_dof(h, 2),
                vert_dof(h + 1, 0),
                vert_dof(h + 1, 1),
                vert_dof(h + 1, 2),
                vert_dof(h + 2, 0),
                vert_dof(h + 2, 1),
                vert_dof(h + 2, 2),
            ];

            for side in 0..2 {
                let e = h + side;
                let ue = scratch.u_cur[e];
                let ve = scratch.v_cur[e];
                let (se, ce) = det::sin_cos(twist[e]);
                let m1 = [
                    ce * ue[0] + se * ve[0],
                    ce * ue[1] + se * ve[1],
                    ce * ue[2] + se * ve[2],
                ];
                let m2 = [
                    -se * ue[0] + ce * ve[0],
                    -se * ue[1] + ce * ve[1],
                    -se * ue[2] + ce * ve[2],
                ];
                let w1 = vdot(kb, m1);
                let w2 = vdot(kb, m2);
                let dw1 = w1 - w1_0;
                let dw2 = w2 - w2_0;

                energy += 0.5_f64 * (k1 * dw1 * dw1 + k2 * dw2 * dw2);
                for c in 0..3 {
                    g_kb[c] += k1 * dw1 * m1[c] + k2 * dw2 * m2[c];
                }
                scratch.grad[twist_dof(e)] += k1 * dw1 * w2 - k2 * dw2 * w1;

                if assemble_k_spd {
                    let mut jm1 = [0.0_f64; 9];
                    let mut jm2 = [0.0_f64; 9];
                    for k in 0..9 {
                        jm1[k] = jac[0][k] * m1[0] + jac[1][k] * m1[1] + jac[2][k] * m1[2];
                        jm2[k] = jac[0][k] * m2[0] + jac[1][k] * m2[1] + jac[2][k] * m2[2];
                    }
                    if omit_theta_gn {
                        add_rank1_band(&mut scratch.k_spd_band, &v_dofs, &jm1, k1);
                        add_rank1_band(&mut scratch.k_spd_band, &v_dofs, &jm2, k2);
                    } else {
                        let d10: [usize; 10] = [
                            v_dofs[0],
                            v_dofs[1],
                            v_dofs[2],
                            v_dofs[3],
                            v_dofs[4],
                            v_dofs[5],
                            v_dofs[6],
                            v_dofs[7],
                            v_dofs[8],
                            twist_dof(e),
                        ];
                        let r1: [f64; 10] = [
                            jm1[0], jm1[1], jm1[2], jm1[3], jm1[4], jm1[5], jm1[6], jm1[7], jm1[8],
                            w2,
                        ];
                        let r2: [f64; 10] = [
                            jm2[0], jm2[1], jm2[2], jm2[3], jm2[4], jm2[5], jm2[6], jm2[7], jm2[8],
                            -w1,
                        ];
                        add_rank1_band(&mut scratch.k_spd_band, &d10, &r1, k1);
                        add_rank1_band(&mut scratch.k_spd_band, &d10, &r2, k2);
                    }
                }
            }

            // Pull g_kb back onto hinge vertex positions via J^T g_kb.
            for k in 0..9 {
                let gk = jac[0][k] * g_kb[0] + jac[1][k] * g_kb[1] + jac[2][k] * g_kb[2];
                scratch.grad[v_dofs[k]] += gk;
            }

            // Discrete St. Venant twist energy and exact reference-twist gradient.
            let m_h = twist[h + 1] - twist[h] + scratch.dpsi_cur[h] - self.rest_twist0[h];
            energy += kt * m_h * m_h;
            let tau_h = 2.0_f64 * kt * m_h;
            scratch.grad[twist_dof(h)] -= tau_h;
            scratch.grad[twist_dof(h + 1)] += tau_h;
            let inv_2l0 = 0.5_f64 / scratch.l_cur[h];
            let inv_2l1 = 0.5_f64 / scratch.l_cur[h + 1];
            for c in 0..3 {
                scratch.g_edge[h][c] += tau_h * kb[c] * inv_2l0;
                scratch.g_edge[h + 1][c] += tau_h * kb[c] * inv_2l1;
            }
            if assemble_k_spd {
                let d11: [usize; 11] = [
                    v_dofs[0],
                    v_dofs[1],
                    v_dofs[2],
                    twist_dof(h),
                    v_dofs[3],
                    v_dofs[4],
                    v_dofs[5],
                    twist_dof(h + 1),
                    v_dofs[6],
                    v_dofs[7],
                    v_dofs[8],
                ];
                let rt: [f64; 11] = [
                    -kb[0] * inv_2l0,
                    -kb[1] * inv_2l0,
                    -kb[2] * inv_2l0,
                    -1.0_f64,
                    kb[0] * (inv_2l0 - inv_2l1),
                    kb[1] * (inv_2l0 - inv_2l1),
                    kb[2] * (inv_2l0 - inv_2l1),
                    1.0_f64,
                    kb[0] * inv_2l1,
                    kb[1] * inv_2l1,
                    kb[2] * inv_2l1,
                ];
                add_rank1_band(&mut scratch.k_spd_band, &d11, &rt, 2.0_f64 * kt);
            }
        }

        // Pull edge sensitivity (Bergou twist dpsi/de + time-parallel Bishop frame
        // transport holonomy -grad_theta * (t_prev x t_cur) / (l * (1 + t_prev . t_cur)))
        // back onto endpoint vertices.
        for e in 0..self.n_edge {
            let gt = scratch.grad[twist_dof(e)];
            if gt.abs() > 0.0_f64 {
                let t_prev = if (e == 0 && self.clamped_root_frame)
                    || (e == self.n_edge - 1 && self.clamped_tail_frame)
                {
                    self.rest_tangents[e]
                } else {
                    ref_state.ref_tangents[e]
                };
                let te = scratch.t_cur[e];
                let denom = scratch.l_cur[e] * (1.0_f64 + vdot(t_prev, te));
                if denom >= ROD_STRAIGHT_TOL * scratch.l_cur[e] {
                    let cr = vcross(t_prev, te);
                    let scl = -gt / denom;
                    for c in 0..3 {
                        scratch.g_edge[e][c] += scl * cr[c];
                    }
                }
            }
            for c in 0..3 {
                let ge = scratch.g_edge[e][c];
                scratch.grad[vert_dof(e, c)] -= ge;
                scratch.grad[vert_dof(e + 1, c)] += ge;
            }
        }

        if !energy.is_finite() {
            return Err(DerRodError::Invalid("potential energy overflowed"));
        }
        Ok(energy)
    }
}

// ---------------------------------------------------------------------------
// Frozen fs-ports::Component v1 integration (requires `feature = "component"`)
// ---------------------------------------------------------------------------

#[cfg(feature = "component")]
fn build_component_ports() -> Result<[PortSpec; 5], DerRodError> {
    let tip_force = PortSpec::power(
        StableId::new("tip_force").expect("static port id tip_force"),
        PortKind::MechanicalForceVelocity,
        PortRole::EffortIn,
        NonZeroUsize::new(3).expect("width 3"),
    )
    .map_err(|_| DerRodError::Invalid("invalid tip_force port"))?;
    let tip_twist = PortSpec::power(
        StableId::new("tip_twist").expect("static port id tip_twist"),
        PortKind::RotationalTorqueAngularVelocity,
        PortRole::EffortIn,
        NonZeroUsize::MIN,
    )
    .map_err(|_| DerRodError::Invalid("invalid tip_twist port"))?;
    let heat = PortSpec::heat(
        StableId::new("heat").expect("static port id heat"),
        PortRole::EffortIn,
    )
    .map_err(|_| DerRodError::Invalid("invalid heat port"))?;
    let tip_position = PortSpec::signal_out(
        StableId::new("tip_position").expect("static port id tip_position"),
        NonZeroUsize::new(3).expect("width 3"),
    );
    let tip_angle = PortSpec::signal_out(
        StableId::new("tip_angle").expect("static port id tip_angle"),
        NonZeroUsize::MIN,
    );
    Ok([tip_force, tip_twist, heat, tip_position, tip_angle])
}

#[cfg(feature = "component")]
impl Component for DerCableComponent {
    type State = DerCableState;
    type Error = DerRodError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(DER_CABLE_STATE_CHARTER);

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &DerCableState) -> Result<f64, DerRodError> {
        Ok(self.energy_breakdown(state)?.total_j())
    }

    fn stored_mass_kg(&self, state: &DerCableState) -> Result<Option<f64>, DerRodError> {
        self.validate_state(state)?;
        Ok(Some(self.total_mass_kg))
    }

    fn propose(
        &self,
        old: &DerCableState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut DerCableState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, DerRodError> {
        cx.checkpoint().map_err(|_| DerRodError::Cancelled)?;
        let &[fx, fy, fz, tau_tip, t_sink_k] = inputs else {
            return Err(DerRodError::Invalid(
                "DerCableComponent expects 5 inputs [fx, fy, fz, tau_tip, t_sink_k]",
            ));
        };
        if outputs.len() != 9 {
            return Err(DerRodError::Invalid(
                "DerCableComponent expects 9 outputs [vx, vy, vz, omega_tip, q_in, px, py, pz, theta_tip]",
            ));
        }
        check_pos(t_sink_k, "t_sink_k")?;
        check_pos(dt_s, "dt_s")?;

        let loads = DerTipLoads {
            force_n: [fx, fy, fz],
            twist_torque_nm: tau_tip,
        };
        let report = self.step_into(old, dt_s, &loads, new)?;

        let tip_v = self.n_vert - 1;
        let tip_e = self.n_edge - 1;
        let q_in_w = canon_f64(-report.dissipated_j / dt_s);
        let entropy_generated_j_per_k = canon_f64(report.dissipated_j / t_sink_k);
        if !(q_in_w.is_finite() && entropy_generated_j_per_k.is_finite()) {
            return Err(DerRodError::Invalid("heat flow or entropy rate overflowed"));
        }

        outputs[0] = new.velocities[tip_v][0];
        outputs[1] = new.velocities[tip_v][1];
        outputs[2] = new.velocities[tip_v][2];
        outputs[3] = new.twist_vel[tip_e];
        outputs[4] = q_in_w;
        outputs[5] = new.positions[tip_v][0];
        outputs[6] = new.positions[tip_v][1];
        outputs[7] = new.positions[tip_v][2];
        outputs[8] = new.twist[tip_e];

        // Sum wire energies in the exact same port order as `fs_ports::component::audit_step`.
        let mut energy_in_j = 0.0_f64;
        energy_in_j += self.ports[0].energy_in_j(dt_s, &inputs[0..3], &outputs[0..3]);
        energy_in_j += self.ports[1].energy_in_j(dt_s, &inputs[3..4], &outputs[3..4]);
        energy_in_j += self.ports[2].energy_in_j(dt_s, &inputs[4..5], &outputs[4..5]);
        energy_in_j += self.ports[3].energy_in_j(dt_s, &[], &outputs[5..8]);
        energy_in_j += self.ports[4].energy_in_j(dt_s, &[], &outputs[8..9]);

        let stored_change_j = report.energy_after_j - report.energy_before_j;
        let numerical_loss_j = energy_in_j - stored_change_j;
        if !(energy_in_j.is_finite() && stored_change_j.is_finite() && numerical_loss_j.is_finite())
        {
            return Err(DerRodError::Invalid("component energy ledger overflowed"));
        }

        let scale = report.energy_before_j.abs()
            + report.energy_after_j.abs()
            + energy_in_j.abs()
            + report.dissipated_j
            + 1.0e-30_f64;
        let res_tol = 1.0e-6_f64 * (report.rhs_inf + 1.0_f64);

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: report.dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j: 256.0_f64 * f64::EPSILON * scale + f64::MIN_POSITIVE,
            residual: report.linear_residual_inf,
            tolerance: res_tol,
        }))
    }

    fn encode_state(&self, state: &DerCableState, words: &mut Vec<u64>) -> bool {
        self.encode_state_words(state, words)
    }

    fn decode_state(&self, words: &[u64]) -> Option<DerCableState> {
        self.decode_state_words(words)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        self.identity_words_into(words);
    }
}

// ---------------------------------------------------------------------------
// Public pure kinematics primitives (Bergou et al. 2008 / 2010)
// ---------------------------------------------------------------------------

/// Compute the discrete curvature binormal `kb = 2 * (e0 x e1) / (|e0|*|e1| + e0.e1)`
/// together with edge lengths `(|e0|, |e1|)` for hinge `(xa, xv, xb)`.
///
/// Refuses degenerate edges (`<= MIN_EDGE_LENGTH_M`) and nearly antiparallel folds
/// (`|e0|*|e1| + e0.e1 < ROD_STRAIGHT_TOL * |e0|*|e1|`).
pub fn curvature_binormal(
    xa: [f64; 3],
    xv: [f64; 3],
    xb: [f64; 3],
) -> Result<([f64; 3], f64, f64), DerRodError> {
    curvature_binormal_at(0, xa, xv, xb)
}

/// Compute [`curvature_binormal`] plus its exact `3 x 9` Jacobian `d(kb) / d[xa, xv, xb]`.
pub fn curvature_binormal_with_jacobian(
    xa: [f64; 3],
    xv: [f64; 3],
    xb: [f64; 3],
) -> Result<([f64; 3], f64, f64, [[f64; 9]; 3]), DerRodError> {
    curvature_binormal_with_jacobian_at(0, xa, xv, xb)
}

/// Parallel-transport unit normal vector `u_in` (orthogonal to unit `t_from`) onto
/// unit tangent `t_to`, returning the re-orthonormalized right-handed directors
/// `(u_out, v_out = t_to x u_out)`.
///
/// Refuses nearly antipodal tangents (`1 + t_from . t_to < ROD_STRAIGHT_TOL`).
pub fn parallel_transport(
    t_from: [f64; 3],
    t_to: [f64; 3],
    u_in: [f64; 3],
) -> Result<([f64; 3], [f64; 3]), DerRodError> {
    parallel_transport_at(0, t_from, t_to, u_in)
}

/// Construct a deterministic right-handed orthonormal frame `(t, u, v)` around
/// `tangent`, rolled by `roll_offset_rad` about `t`.
pub fn make_orthonormal_frame(
    tangent: [f64; 3],
    roll_offset_rad: f64,
) -> Result<([f64; 3], [f64; 3], [f64; 3]), DerRodError> {
    check_finite(roll_offset_rad, "roll_offset_rad")?;
    if !vec3_is_finite(tangent) {
        return Err(DerRodError::Invalid("non-finite tangent"));
    }
    let tn = vnorm(tangent);
    if !(tn.is_finite() && tn > MIN_EDGE_LENGTH_M) {
        return Err(DerRodError::Invalid("zero-length tangent"));
    }
    let t = [tangent[0] / tn, tangent[1] / tn, tangent[2] / tn];
    // Pick the coordinate axis least aligned with `t` for well-conditioned cross product.
    let ax = t[0].abs();
    let ay = t[1].abs();
    let az = t[2].abs();
    let helper = if ax <= ay && ax <= az {
        [1.0_f64, 0.0_f64, 0.0_f64]
    } else if ay <= az {
        [0.0_f64, 1.0_f64, 0.0_f64]
    } else {
        [0.0_f64, 0.0_f64, 1.0_f64]
    };
    let u_raw = vcross(t, helper);
    let un = vnorm(u_raw);
    let u_base = [u_raw[0] / un, u_raw[1] / un, u_raw[2] / un];
    let v_base = vcross(t, u_base);
    let (s, c) = det::sin_cos(roll_offset_rad);
    let u = [
        c * u_base[0] + s * v_base[0],
        c * u_base[1] + s * v_base[1],
        c * u_base[2] + s * v_base[2],
    ];
    let u_norm = vnorm(u);
    let u_unit = [u[0] / u_norm, u[1] / u_norm, u[2] / u_norm];
    let v_unit = vcross(t, u_unit);
    Ok((t, u_unit, v_unit))
}

// ---------------------------------------------------------------------------
// Internal geometry, linear algebra & validation helpers (no FMA)
// ---------------------------------------------------------------------------

fn curvature_binormal_at(
    hinge: usize,
    xa: [f64; 3],
    xv: [f64; 3],
    xb: [f64; 3],
) -> Result<([f64; 3], f64, f64), DerRodError> {
    let e0 = vsub(xv, xa);
    let e1 = vsub(xb, xv);
    let l0 = vnorm(e0);
    let l1 = vnorm(e1);
    if !(l0.is_finite() && l0 > MIN_EDGE_LENGTH_M) {
        return Err(DerRodError::DegenerateEdge {
            edge: hinge,
            length_m: l0,
        });
    }
    if !(l1.is_finite() && l1 > MIN_EDGE_LENGTH_M) {
        return Err(DerRodError::DegenerateEdge {
            edge: hinge + 1,
            length_m: l1,
        });
    }
    let prod = l0 * l1;
    let denom = prod + vdot(e0, e1);
    let cos_plus_one = denom / prod;
    if !(denom.is_finite() && cos_plus_one >= ROD_STRAIGHT_TOL) {
        return Err(DerRodError::AntiparallelHinge {
            hinge,
            cos_plus_one,
        });
    }
    let cr = vcross(e0, e1);
    let scl = 2.0_f64 / denom;
    Ok(([scl * cr[0], scl * cr[1], scl * cr[2]], l0, l1))
}

fn curvature_binormal_with_jacobian_at(
    hinge: usize,
    xa: [f64; 3],
    xv: [f64; 3],
    xb: [f64; 3],
) -> Result<([f64; 3], f64, f64, [[f64; 9]; 3]), DerRodError> {
    let e0 = vsub(xv, xa);
    let e1 = vsub(xb, xv);
    let (kb, l0, l1) = curvature_binormal_at(hinge, xa, xv, xb)?;
    let denom = l0 * l1 + vdot(e0, e1);
    let r10 = l1 / l0;
    let r01 = l0 / l1;
    let g0 = [
        r10 * e0[0] + e1[0],
        r10 * e0[1] + e1[1],
        r10 * e0[2] + e1[2],
    ];
    let g1 = [
        r01 * e1[0] + e0[0],
        r01 * e1[1] + e0[1],
        r01 * e1[2] + e0[2],
    ];
    // -[e1]_x and +[e0]_x
    let sk_neg_e1 = [
        [0.0_f64, e1[2], -e1[1]],
        [-e1[2], 0.0_f64, e1[0]],
        [e1[1], -e1[0], 0.0_f64],
    ];
    let sk_pos_e0 = [
        [0.0_f64, -e0[2], e0[1]],
        [e0[2], 0.0_f64, -e0[0]],
        [-e0[1], e0[0], 0.0_f64],
    ];
    let inv_d = 1.0_f64 / denom;
    let mut jac = [[0.0_f64; 9]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let a0 = (2.0_f64 * sk_neg_e1[r][c] - kb[r] * g0[c]) * inv_d;
            let a1 = (2.0_f64 * sk_pos_e0[r][c] - kb[r] * g1[c]) * inv_d;
            jac[r][c] = -a0;
            jac[r][3 + c] = a0 - a1;
            jac[r][6 + c] = a1;
        }
    }
    Ok((kb, l0, l1, jac))
}

fn parallel_transport_at(
    index: usize,
    t_from: [f64; 3],
    t_to: [f64; 3],
    u_in: [f64; 3],
) -> Result<([f64; 3], [f64; 3]), DerRodError> {
    let denom = 1.0_f64 + vdot(t_from, t_to);
    if !(denom.is_finite() && denom >= ROD_STRAIGHT_TOL) {
        return Err(DerRodError::AntiparallelTransport {
            index,
            cos_plus_one: denom,
        });
    }
    let scl = vdot(t_to, u_in) / denom;
    let sum = [
        t_from[0] + t_to[0],
        t_from[1] + t_to[1],
        t_from[2] + t_to[2],
    ];
    let u_raw = [
        u_in[0] - scl * sum[0],
        u_in[1] - scl * sum[1],
        u_in[2] - scl * sum[2],
    ];
    // Re-orthogonalize against t_to and re-normalize to prevent drift across long runs.
    let proj = vdot(u_raw, t_to);
    let u_orth = [
        u_raw[0] - proj * t_to[0],
        u_raw[1] - proj * t_to[1],
        u_raw[2] - proj * t_to[2],
    ];
    let un = vnorm(u_orth);
    if !(un.is_finite() && un > MIN_EDGE_LENGTH_M) {
        return Err(DerRodError::InvalidBishopFrame {
            edge: index,
            reason: "parallel-transported director collapsed",
        });
    }
    let u_out = [u_orth[0] / un, u_orth[1] / un, u_orth[2] / un];
    let v_out = vcross(t_to, u_out);
    Ok((u_out, v_out))
}

fn unwrap_reference_twist(
    hinge: usize,
    t0: [f64; 3],
    t1: [f64; 3],
    u0: [f64; 3],
    u1: [f64; 3],
    prev_dpsi: f64,
) -> Result<f64, DerRodError> {
    let (u_tr, v_tr) = parallel_transport_at(hinge, t0, t1, u0)?;
    let raw = det::atan2(vdot(u1, v_tr), vdot(u1, u_tr));
    let two_pi = 2.0_f64 * PI;
    let turns = ((raw - prev_dpsi) / two_pi).round();
    Ok(raw - two_pi * turns)
}

#[allow(clippy::too_many_lines)]
fn resolve_boundary_conditions(
    n_vert: usize,
    n_edge: usize,
    n_dof: usize,
    voronoi_lengths: &[f64],
    bc: &DerBoundaryConditions,
) -> Result<(Vec<bool>, Vec<f64>, bool, bool), DerRodError> {
    let mut fixed = vec![false; n_dof];
    let mut init_twist = vec![0.0_f64; n_edge];
    let mut clamped_root = false;
    let mut clamped_tail = false;

    let fill_linear_twist = |out: &mut [f64], root: f64, tip: f64| {
        let total: f64 = voronoi_lengths.iter().copied().sum();
        out[0] = root;
        let mut acc = 0.0_f64;
        for (h, &l_bar) in voronoi_lengths.iter().enumerate() {
            acc += l_bar;
            out[h + 1] = root + (tip - root) * (acc / total);
        }
        out[n_edge - 1] = tip;
    };

    match bc {
        DerBoundaryConditions::FreeFree => {}
        DerBoundaryConditions::CantileverClamped => {
            for v in [0, 1] {
                for c in 0..3 {
                    fixed[vert_dof(v, c)] = true;
                }
            }
            fixed[twist_dof(0)] = true;
            clamped_root = true;
        }
        DerBoundaryConditions::ClampedClamped {
            root_twist_rad,
            tip_twist_rad,
            allow_tip_axial_slide,
        } => {
            if n_vert < 4 {
                return Err(DerRodError::Invalid(
                    "ClampedClamped requires at least 4 vertices",
                ));
            }
            check_finite(*root_twist_rad, "root_twist_rad")?;
            check_finite(*tip_twist_rad, "tip_twist_rad")?;
            for v in [0, 1] {
                for c in 0..3 {
                    fixed[vert_dof(v, c)] = true;
                }
            }
            for v in [n_vert - 2, n_vert - 1] {
                fixed[vert_dof(v, 0)] = !*allow_tip_axial_slide;
                fixed[vert_dof(v, 1)] = true;
                fixed[vert_dof(v, 2)] = true;
            }
            fixed[twist_dof(0)] = true;
            fixed[twist_dof(n_edge - 1)] = true;
            fill_linear_twist(&mut init_twist, *root_twist_rad, *tip_twist_rad);
            clamped_root = true;
            clamped_tail = true;
        }
        DerBoundaryConditions::PinnedPinned {
            root_twist_rad,
            tip_twist_rad,
            allow_tip_axial_slide,
        } => {
            check_finite(*root_twist_rad, "root_twist_rad")?;
            check_finite(*tip_twist_rad, "tip_twist_rad")?;
            for c in 0..3 {
                fixed[vert_dof(0, c)] = true;
            }
            fixed[vert_dof(n_vert - 1, 0)] = !*allow_tip_axial_slide;
            fixed[vert_dof(n_vert - 1, 1)] = true;
            fixed[vert_dof(n_vert - 1, 2)] = true;
            fixed[twist_dof(0)] = true;
            fixed[twist_dof(n_edge - 1)] = true;
            fill_linear_twist(&mut init_twist, *root_twist_rad, *tip_twist_rad);
        }
        DerBoundaryConditions::Custom {
            fixed_vertex_axes,
            fixed_edge_twists,
            clamped_root_frame,
            clamped_tail_frame,
        } => {
            check_len("fixed_vertex_axes", n_vert, fixed_vertex_axes.len())?;
            check_len("fixed_edge_twists", n_edge, fixed_edge_twists.len())?;
            for (v, axes) in fixed_vertex_axes.iter().enumerate() {
                for c in 0..3 {
                    fixed[vert_dof(v, c)] = axes[c];
                }
            }
            for (e, opt_th) in fixed_edge_twists.iter().enumerate() {
                if let Some(th) = opt_th {
                    check_finite(*th, "fixed_edge_twist")?;
                    fixed[twist_dof(e)] = true;
                    init_twist[e] = *th;
                }
            }
            clamped_root = *clamped_root_frame;
            clamped_tail = *clamped_tail_frame;
        }
    }

    Ok((fixed, init_twist, clamped_root, clamped_tail))
}

#[inline]
const fn vert_dof(v: usize, c: usize) -> usize {
    4 * v + c
}

#[inline]
const fn twist_dof(e: usize) -> usize {
    4 * e + 3
}

#[inline]
fn add_rank1_band<const K: usize>(
    band: &mut [f64],
    dofs: &[usize; K],
    vec: &[f64; K],
    weight: f64,
) {
    for a in 0..K {
        let da = dofs[a];
        let wva = weight * vec[a];
        if !(wva.abs() > 0.0_f64) {
            continue;
        }
        for b in 0..=a {
            let db = dofs[b];
            let (r, c) = if da >= db { (da, db) } else { (db, da) };
            debug_assert!(r - c <= BAND_HALF_WIDTH);
            band[r * BAND_STRIDE + (r - c)] += wva * vec[b];
        }
    }
}

fn apply_band_dirichlet(fixed: &[bool], band: &mut [f64], rhs: &mut [f64]) {
    let n = fixed.len();
    for i in 0..n {
        if fixed[i] {
            rhs[i] = 0.0_f64;
            let row_off = i * BAND_STRIDE;
            for k in 0..BAND_STRIDE {
                band[row_off + k] = 0.0_f64;
            }
            band[row_off] = 1.0_f64;
            let r_end = (i + BAND_HALF_WIDTH + 1).min(n);
            for r in (i + 1)..r_end {
                band[r * BAND_STRIDE + (r - i)] = 0.0_f64;
            }
        }
    }
}

fn apply_band_dirichlet_values(
    fixed: &[bool],
    prescribed: &[f64],
    band: &mut [f64],
    rhs: &mut [f64],
) {
    let n = fixed.len();
    for i in 0..n {
        if fixed[i] {
            let vi = prescribed[i];
            let row_off = i * BAND_STRIDE;
            if vi != 0.0_f64 {
                let j_start = i.saturating_sub(BAND_HALF_WIDTH);
                for j in j_start..i {
                    if !fixed[j] {
                        rhs[j] -= band[row_off + (i - j)] * vi;
                    }
                }
                let r_end = (i + BAND_HALF_WIDTH + 1).min(n);
                for r in (i + 1)..r_end {
                    if !fixed[r] {
                        rhs[r] -= band[r * BAND_STRIDE + (r - i)] * vi;
                    }
                }
            }
            rhs[i] = vi;
            for k in 0..BAND_STRIDE {
                band[row_off + k] = 0.0_f64;
            }
            band[row_off] = 1.0_f64;
            let r_end = (i + BAND_HALF_WIDTH + 1).min(n);
            for r in (i + 1)..r_end {
                band[r * BAND_STRIDE + (r - i)] = 0.0_f64;
            }
        }
    }
}

fn banded_cholesky_factor(n: usize, a_band: &[f64], l_band: &mut [f64]) -> Result<(), DerRodError> {
    l_band.fill(0.0_f64);
    for i in 0..n {
        let j_start = i.saturating_sub(BAND_HALF_WIDTH);
        let i_off = i * BAND_STRIDE;
        for j in j_start..i {
            let j_off = j * BAND_STRIDE;
            let mut sum = a_band[i_off + (i - j)];
            for m in j_start..j {
                sum -= l_band[i_off + (i - m)] * l_band[j_off + (j - m)];
            }
            l_band[i_off + (i - j)] = sum / l_band[j_off];
        }
        let mut diag = a_band[i_off];
        for m in j_start..i {
            let v = l_band[i_off + (i - m)];
            diag -= v * v;
        }
        if !(diag.is_finite() && diag > 0.0_f64) {
            return Err(DerRodError::SingularSystem { dof: i });
        }
        l_band[i_off] = det::sqrt(diag);
    }
    Ok(())
}

fn banded_cholesky_solve(n: usize, l_band: &[f64], rhs: &[f64], out: &mut [f64]) {
    // Forward substitution: L y = rhs
    for i in 0..n {
        let j_start = i.saturating_sub(BAND_HALF_WIDTH);
        let i_off = i * BAND_STRIDE;
        let mut sum = rhs[i];
        for j in j_start..i {
            sum -= l_band[i_off + (i - j)] * out[j];
        }
        out[i] = sum / l_band[i_off];
    }
    // Backward substitution: L^T x = y
    for i in (0..n).rev() {
        let r_end = (i + BAND_HALF_WIDTH + 1).min(n);
        let mut sum = out[i];
        for r in (i + 1)..r_end {
            sum -= l_band[r * BAND_STRIDE + (r - i)] * out[r];
        }
        out[i] = sum / l_band[i * BAND_STRIDE];
    }
}

fn banded_sym_residual_inf(n: usize, a_band: &[f64], x: &[f64], rhs: &[f64]) -> f64 {
    let mut max_r = 0.0_f64;
    for i in 0..n {
        let j_start = i.saturating_sub(BAND_HALF_WIDTH);
        let i_off = i * BAND_STRIDE;
        let mut ax = a_band[i_off] * x[i];
        for j in j_start..i {
            ax += a_band[i_off + (i - j)] * x[j];
        }
        let r_end = (i + BAND_HALF_WIDTH + 1).min(n);
        for r in (i + 1)..r_end {
            ax += a_band[r * BAND_STRIDE + (r - i)] * x[r];
        }
        max_r = max_r.max((ax - rhs[i]).abs());
    }
    max_r
}

fn banded_sym_quad_form(n: usize, a_band: &[f64], x: &[f64]) -> f64 {
    let mut total = 0.0_f64;
    for i in 0..n {
        let xi = x[i];
        let i_off = i * BAND_STRIDE;
        total += a_band[i_off] * xi * xi;
        let j_start = i.saturating_sub(BAND_HALF_WIDTH);
        let mut off = 0.0_f64;
        for j in j_start..i {
            off += a_band[i_off + (i - j)] * x[j];
        }
        total += 2.0_f64 * xi * off;
    }
    total
}

fn banded_ldlt_nonpositive_pivots(n: usize, a_band: &[f64]) -> Result<usize, DerRodError> {
    let mut l_band = vec![0.0_f64; n * BAND_STRIDE];
    let mut d = vec![0.0_f64; n];
    let mut non_pos = 0usize;
    for i in 0..n {
        let j_start = i.saturating_sub(BAND_HALF_WIDTH);
        let i_off = i * BAND_STRIDE;
        for j in j_start..i {
            let j_off = j * BAND_STRIDE;
            let mut sum = a_band[i_off + (i - j)];
            for m in j_start..j {
                sum -= l_band[i_off + (i - m)] * l_band[j_off + (j - m)] * d[m];
            }
            l_band[i_off + (i - j)] = sum / d[j];
        }
        let mut diag = a_band[i_off];
        for m in j_start..i {
            let v = l_band[i_off + (i - m)];
            diag -= v * v * d[m];
        }
        if !diag.is_finite() {
            return Err(DerRodError::SingularSystem { dof: i });
        }
        if diag <= 0.0_f64 {
            non_pos += 1;
            // Guard exact zero pivot so subsequent inertia entries stay finite.
            d[i] = if diag.abs() < 1.0e-30_f64 {
                -1.0e-30_f64
            } else {
                diag
            };
        } else {
            d[i] = diag;
        }
    }
    Ok(non_pos)
}

#[inline]
fn check_pos(val: f64, msg: &'static str) -> Result<f64, DerRodError> {
    if val.is_finite() && val > 0.0_f64 {
        Ok(val)
    } else {
        Err(DerRodError::Invalid(msg))
    }
}

#[inline]
fn check_nonneg(val: f64, msg: &'static str) -> Result<f64, DerRodError> {
    if val.is_finite() && val >= 0.0_f64 {
        Ok(val)
    } else {
        Err(DerRodError::Invalid(msg))
    }
}

#[inline]
fn check_finite(val: f64, msg: &'static str) -> Result<f64, DerRodError> {
    if val.is_finite() {
        Ok(val)
    } else {
        Err(DerRodError::Invalid(msg))
    }
}

#[inline]
fn check_len(field: &'static str, expected: usize, actual: usize) -> Result<(), DerRodError> {
    if expected == actual {
        Ok(())
    } else {
        Err(DerRodError::StateDimensionMismatch {
            field,
            expected,
            actual,
        })
    }
}

#[inline]
fn vec3_is_finite(a: [f64; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

#[inline]
fn vsub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vdot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vnorm(a: [f64; 3]) -> f64 {
    det::sqrt(vdot(a, a))
}

#[inline]
#[allow(clippy::float_cmp)]
fn canon_f64(x: f64) -> f64 {
    if x == 0.0_f64 { 0.0_f64 } else { x }
}

#[inline]
fn canon_vec3(v: [f64; 3]) -> [f64; 3] {
    [canon_f64(v[0]), canon_f64(v[1]), canon_f64(v[2])]
}

fn slice_f64_bit_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| canon_f64(*x).to_bits() == canon_f64(*y).to_bits())
}

fn slice_vec3_bit_eq(a: &[[f64; 3]], b: &[[f64; 3]]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            canon_f64(x[0]).to_bits() == canon_f64(y[0]).to_bits()
                && canon_f64(x[1]).to_bits() == canon_f64(y[1]).to_bits()
                && canon_f64(x[2]).to_bits() == canon_f64(y[2]).to_bits()
        })
}

fn push_f64_words(slice: &[f64], out: &mut Vec<u64>) {
    for &x in slice {
        out.push(canon_f64(x).to_bits());
    }
}

fn push_vec3_words(slice: &[[f64; 3]], out: &mut Vec<u64>) {
    for &v in slice {
        out.push(canon_f64(v[0]).to_bits());
        out.push(canon_f64(v[1]).to_bits());
        out.push(canon_f64(v[2]).to_bits());
    }
}

fn read_f64_words(words: &[u64], cursor: &mut usize, count: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(canon_f64(f64::from_bits(words[*cursor])));
        *cursor += 1;
    }
    out
}

fn read_vec3_words(words: &[u64], cursor: &mut usize, count: usize) -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let x = canon_f64(f64::from_bits(words[*cursor]));
        let y = canon_f64(f64::from_bits(words[*cursor + 1]));
        let z = canon_f64(f64::from_bits(words[*cursor + 2]));
        *cursor += 3;
        out.push([x, y, z]);
    }
    out
}

/// First-Law-closed receipt from [`DerCableComponent::apply_rod_plastic_return_map`]
/// (`Q3`, 5th of 5 MuJoCo plasticity families: 1D DER combined bend + torsion von Mises).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DerPlasticReceipt {
    /// Combined elastic bending + twisting strain energy immediately before return map `[J]`.
    pub energy_before_j: f64,
    /// Combined elastic bending + twisting strain energy immediately after return map `[J]`.
    pub energy_after_j: f64,
    /// Net irreversible plastic energy dissipated `energy_before_j - energy_after_j >= 0` `[J]`.
    pub plastic_dissipated_j: f64,
    /// Number of interior hinges whose combined von Mises stress exceeded `yield_stress_pa`.
    pub yielded_hinges: usize,
}

impl DerCableComponent {
    /// Per-hinge plastic/rest integrated curvature vectors `[rad]`.
    #[must_use]
    pub fn rest_omega0(&self) -> &[[f64; 2]] {
        &self.rest_omega0
    }

    /// Per-hinge plastic/rest integrated twist offsets `[rad]`.
    #[must_use]
    pub fn rest_twist0(&self) -> &[f64] {
        &self.rest_twist0
    }

    /// Outer-fiber cross-section radius `[m]` used for combined bend + torsion von Mises stress.
    #[must_use]
    pub fn outer_fiber_radius_m(&self) -> f64 {
        match self.section {
            RodCrossSection::Circular { radius_m } => radius_m,
            RodCrossSection::Rectangular {
                half_width_x_m,
                half_width_y_m,
            } => half_width_x_m.max(half_width_y_m),
        }
    }

    /// Apply combined bending + torsion von Mises radial return mapping across all interior
    /// hinges (MuJoCo `mj_rodPlasticReturn`, `Q3`, 5th of 5 plasticity families):
    ///
    /// `sigma_eq = sqrt((E * r * |kappa_el|)^2 + 3 * (G * r * |tau_el|)^2)`.
    ///
    /// Whenever `sigma_eq > yield_stress_pa`, shifts `(rest_omega0[h], rest_twist0[h])` radially
    /// onto the yield surface so the rod acquires a permanent plastic kink/twist set while
    /// strictly decreasing elastic energy (`plastic_dissipated_j >= 0`).
    ///
    /// # Errors
    /// Refuses non-positive `yield_stress_pa` or invalid/degenerate rod states.
    pub fn apply_rod_plastic_return_map(
        &mut self,
        state: &DerCableState,
        yield_stress_pa: f64,
    ) -> Result<DerPlasticReceipt, DerRodError> {
        check_pos(yield_stress_pa, "yield_stress_pa")?;
        self.validate_state(state)?;

        let r_out = self.outer_fiber_radius_m();
        let e_mod = self.material.young_modulus_pa;
        let g_mod = self.material.shear_modulus_pa;

        let mut energy_before_j = 0.0_f64;
        let mut energy_after_j = 0.0_f64;
        let mut yielded_hinges = 0usize;

        let mut prev_t = [0.0_f64; 3];
        let mut prev_u = [0.0_f64; 3];
        let mut prev_v = [0.0_f64; 3];

        for e in 0..self.n_edge {
            let d = vsub(state.positions[e + 1], state.positions[e]);
            let len = vnorm(d);
            if !(len.is_finite() && len > MIN_EDGE_LENGTH_M) {
                return Err(DerRodError::DegenerateEdge {
                    edge: e,
                    length_m: len,
                });
            }
            let te = [d[0] / len, d[1] / len, d[2] / len];
            let (ue, ve) = self.transport_edge_frame(e, state, te)?;

            if e > 0 {
                let h = e - 1;
                let l_bar = self.voronoi_lengths[h];
                let k1 = self.ei1_nm2 / (2.0_f64 * l_bar);
                let k2 = self.ei2_nm2 / (2.0_f64 * l_bar);
                let kt = self.gj_nm2 / (2.0_f64 * l_bar);
                let (kb, _, _) = curvature_binormal_at(
                    h,
                    state.positions[h],
                    state.positions[h + 1],
                    state.positions[h + 2],
                )?;

                let mut w1_pair = [0.0_f64; 2];
                let mut w2_pair = [0.0_f64; 2];
                for (slot, (edge_idx, u_ref, v_ref)) in
                    [(h, prev_u, prev_v), (e, ue, ve)].into_iter().enumerate()
                {
                    let (se, ce) = det::sin_cos(state.twist[edge_idx]);
                    let om0 = vdot(kb, u_ref);
                    let om1 = vdot(kb, v_ref);
                    w1_pair[slot] = ce * om0 + se * om1;
                    w2_pair[slot] = -se * om0 + ce * om1;
                }
                let w1_avg = 0.5_f64 * (w1_pair[0] + w1_pair[1]);
                let w2_avg = 0.5_f64 * (w2_pair[0] + w2_pair[1]);

                let [w1_0, w2_0] = self.rest_omega0[h];
                let dpsi = unwrap_reference_twist(h, prev_t, te, prev_u, ue, state.ref_twist[h])?;
                let m_tot = state.twist[e] - state.twist[h] + dpsi;
                let tw0 = self.rest_twist0[h];
                let dm_before = m_tot - tw0;

                let hinge_energy = |rw1: f64, rw2: f64, rtw: f64| -> f64 {
                    let mut eb = 0.0_f64;
                    for s in 0..2 {
                        let d1 = w1_pair[s] - rw1;
                        let d2 = w2_pair[s] - rw2;
                        eb += 0.5_f64 * (k1 * d1 * d1 + k2 * d2 * d2);
                    }
                    let dm = m_tot - rtw;
                    eb + kt * dm * dm
                };

                let e_bef = hinge_energy(w1_0, w2_0, tw0);
                energy_before_j += e_bef;

                let dw1 = w1_avg - w1_0;
                let dw2 = w2_avg - w2_0;
                let kappa_el = det::sqrt(dw1 * dw1 + dw2 * dw2) / l_bar;
                let tau_el = dm_before.abs() / l_bar;
                let sigma_b = e_mod * r_out * kappa_el;
                let tau_t = g_mod * r_out * tau_el;
                let sigma_eq = det::sqrt(sigma_b * sigma_b + 3.0_f64 * tau_t * tau_t);

                if sigma_eq > yield_stress_pa * (1.0_f64 + 16.0_f64 * f64::EPSILON) {
                    let frac = 1.0_f64 - yield_stress_pa / sigma_eq;
                    let new_w1_0 = w1_0 + frac * dw1;
                    let new_w2_0 = w2_0 + frac * dw2;
                    let new_tw0 = tw0 + frac * dm_before;
                    let e_aft = hinge_energy(new_w1_0, new_w2_0, new_tw0);
                    if e_aft <= e_bef {
                        self.rest_omega0[h] = [new_w1_0, new_w2_0];
                        self.rest_twist0[h] = new_tw0;
                        self.hinge_straight_ref[h] =
                            det::sqrt(new_w1_0 * new_w1_0 + new_w2_0 * new_w2_0)
                                <= ROD_STRAIGHT_TOL;
                        energy_after_j += e_aft;
                        yielded_hinges += 1;
                    } else {
                        energy_after_j += e_bef;
                    }
                } else {
                    energy_after_j += e_bef;
                }
            }

            prev_t = te;
            prev_u = ue;
            prev_v = ve;
        }

        Ok(DerPlasticReceipt {
            energy_before_j,
            energy_after_j,
            plastic_dissipated_j: (energy_before_j - energy_after_j).max(0.0_f64),
            yielded_hinges,
        })
    }
}

#[cfg(test)]
mod q3_der_plasticity_tests {
    use super::*;

    #[test]
    fn q3_paperclip_1d_der_rod_combined_bend_torsion_plastic_kink() {
        // Straight 5-vertex steel wire ("paperclip"): bend center sharply + apply axial twist,
        // run von Mises radial return map, verify permanent kink + twist set + First-Law dissipation!
        let rest_positions = vec![
            [0.0, 0.0, 0.0],
            [0.025, 0.0, 0.0],
            [0.050, 0.0, 0.0],
            [0.075, 0.0, 0.0],
            [0.100, 0.0, 0.0],
        ];
        let spec = DerCableSpec {
            rest_positions,
            section: RodCrossSection::Circular { radius_m: 0.001 },
            material: DerMaterial::from_young_poisson(2.0e9, 0.3, 7800.0).unwrap(),
            damping: DerDamping::zero(),
            gravity_m_s2: [0.0, 0.0, 0.0],
            boundary: DerBoundaryConditions::FreeFree,
        };
        let mut rod = DerCableComponent::new(&spec).expect("build wire");
        let mut state = rod.initial_state();
        let mut next = rod.initial_state();

        // 1. Small elastic deflection below yield_stress_pa = 5e7 Pa -> zero permanent set!
        let yield_pa = 5.0e7_f64;
        state.positions[2][2] = 1.0e-4;
        let r_el = rod
            .apply_rod_plastic_return_map(&state, yield_pa)
            .expect("elastic check");
        assert_eq!(r_el.yielded_hinges, 0);
        assert_eq!(r_el.plastic_dissipated_j, 0.0);

        // 2. Sharp paperclip bend + axial twist exceeding yield_pa -> yields permanently!
        state.positions[2][2] = 0.018;
        state.positions[3][2] = 0.009;
        state.twist[2] = 0.6;
        state.twist[3] = 1.2;
        let r_pl = rod
            .apply_rod_plastic_return_map(&state, yield_pa)
            .expect("plastic kink");
        assert!(r_pl.yielded_hinges >= 1, "paperclip must yield at sharp bend/twist");
        assert!(r_pl.plastic_dissipated_j > 0.0);
        assert!(
            ((r_pl.energy_before_j - r_pl.energy_after_j) - r_pl.plastic_dissipated_j).abs()
                < 1.0e-14
        );
        assert!(
            rod.rest_omega0().iter().any(|w| w[0].abs() + w[1].abs() > 1.0e-3),
            "plastic rest curvature must store permanent bend kink"
        );
        assert!(
            rod.rest_twist0().iter().any(|&t| t.abs() > 1.0e-3),
            "plastic rest twist must store permanent torsional set"
        );

        // 3. Re-applying at the exact same deformed pose is idempotent (zero additional yield).
        let r_idem = rod
            .apply_rod_plastic_return_map(&state, yield_pa)
            .expect("idempotent");
        assert_eq!(r_idem.yielded_hinges, 0);

        // 4. Release free wire and let it relax under damping: permanent kink remains (does NOT
        //    snap back straight to z = 0)!
        let _ = rod.step_into(&state, 0.001, &DerTipLoads::default(), &mut next);
        assert!(next.positions[2][2] > 0.005, "kinked wire retains permanent bend");
    }
}
