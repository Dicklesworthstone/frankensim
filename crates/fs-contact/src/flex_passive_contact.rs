//! Metric-carried compliant deformable contact and lagged Coulomb friction
//! (`flex_passive_contact`, K6).
//!
//! Mirrors MuJoCo 4.1.1+ passive deformable contact (`mjd_flexContactStiffness`,
//! `mjd_flexContactSlack`, `mjd_flexContactResidual`, `mjd_flexContactFriction`
//! in `src/engine/engine_derivative.c` / `src/engine/engine_derivative.h`),
//! routing soft-body-vs-rigid and soft-body-vs-soft-body contacts directly into
//! the implicit elastic metric rather than inflating the rigid dual LCP/QP:
//!
//! - **Mass-scaled pair stiffness** (`k = ω² · m_eff / mult`): handles standard
//!   flex vertices, coarse-cage interpolated (`flex_interp`, K5) node stencils
//!   via `m_eff = (n_dyn · w_quad) / Σ_j (w_j² / m_j)`, rigid bodies via
//!   `invweight0`, and static walls, safely returning `0.0` (never `NaN`) if
//!   both sides are massless.
//! - **Augmented-Lagrangian normal complementarity**:
//!   - Slack `s = max(0, g - λ / k)`
//!   - Residual `r = g - s - λ / k`
//!   - Normal force `f_n = max(0, λ - k · g)` (active iff `λ - k · g > 0`)
//! - **Lagged Coulomb tangential friction**:
//!   - Viscous tangent coefficient `c_t = min(μ · f_n / max(‖v_t‖, v_slip), c_max)`
//!   - Tangential force `f_t = -c_t · v_t` (saturates smoothly at `μ · f_n`
//!     for `‖v_t‖ >= v_slip` while remaining strictly dissipative `v_t · f_t <= 0`)
//! - **SPD implicit metric shift**:
//!   - Local `3 × 3` symmetric positive-semidefinite Hessian block
//!     `H_3x3 = (h² · k_active) n nᵀ + (h · c_t) (I - n nᵀ)`
//!   - Mapped via exact stencil transpose `ΔM = J_relᵀ H_3x3 J_rel` into
//!     `fs_sparse::Csr`, directly consumable by `HybridRigidBlockPrecond` (H2)
//!     or `EisenstatSgs`.
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, zero `HashMap`/`HashSet`.
//! - Uses `fs_math::det::sqrt` for cross-ISA reproducibility.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use fs_math::det;
use fs_sparse::Csr;

/// Default squared natural contact frequency `ω² = 5e7 rad²/s²`
/// (matching MuJoCo `mjFLEXCONTACT_OMEGA2`).
pub const DEFAULT_FLEX_CONTACT_OMEGA2: f64 = 5.0e7;

/// Default regularized Coulomb stick-slip threshold velocity `v_slip = 1e-3 m/s`
/// (matching MuJoCo `mjFLEXCONTACT_VSLIP`).
pub const DEFAULT_FLEX_CONTACT_VSLIP: f64 = 1.0e-3;

/// Default upper cap on lagged tangential friction damping coefficient `[N·s/m]`.
pub const DEFAULT_FLEX_CONTACT_CMAX: f64 = 1.0e9;

/// Typed refusal errors for metric-carried deformable contact evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum FlexContactError {
    /// Non-finite or out-of-range scalar parameter.
    InvalidParameter {
        /// Diagnostic field name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Contact normal had near-zero or non-finite length.
    DegenerateNormal,
    /// Stencil DOF index out of bounds for system dimension `n_dof`.
    DofOutOfBounds {
        /// First DOF index of the 3-DoF node.
        dof_start: usize,
        /// System total DOF count.
        n_dof: usize,
    },
    /// Output slice length mismatch.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
}

impl fmt::Display for FlexContactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid flex passive contact parameter {field}={value}")
            }
            Self::DegenerateNormal => write!(f, "flex passive contact normal must be nonzero finite"),
            Self::DofOutOfBounds { dof_start, n_dof } => {
                write!(
                    f,
                    "flex passive contact node dof range {dof_start}..{} out of bounds for n_dof={n_dof}",
                    dof_start + 3
                )
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field}: expected length {expected}, got {actual}"),
        }
    }
}

impl std::error::Error for FlexContactError {}

/// Weighted 3-DoF control node participating in a deformable contact stencil
/// (e.g. a vertex, triangle/tet element corner, or `flex_interp` K5 cage node).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightedNode3 {
    /// Starting global DOF index (`dof_start..dof_start + 3`) of this node's 3D translation.
    pub dof_start: usize,
    /// Interpolation weight `w_j` (`Σ w_j = 1` for a consistent contact point).
    pub weight: f64,
    /// Point mass `m_j >= 0` `[kg]` (`0.0` for pinned/kinematic nodes).
    pub mass_kg: f64,
}

/// One side of a metric-carried deformable contact pair.
#[derive(Clone, Debug, PartialEq)]
pub enum FlexContactSide {
    /// Static/infinite-mass world fixture (contributes no DOFs and no finite mass).
    Static,
    /// Dynamic rigid body translational coupling (3-DoF linear velocity block at contact point).
    RigidPoint {
        /// Starting global DOF index (`dof_start..dof_start + 3`) of the contact-point linear DOFs.
        dof_start: usize,
        /// Translational inverse inertia `invweight0` `[1/kg]` (`> 0` when known).
        inv_weight0: f64,
        /// Fallback subtree mass `[kg]` used if `inv_weight0 <= 0`.
        subtree_mass_kg: f64,
    },
    /// Standard deformable vertex or element face (`flex_interp == 0`).
    StandardFlex {
        /// Participating 3-DoF vertices and barycentric weights.
        nodes: Vec<WeightedNode3>,
        /// Total dynamic mass `M_dyn` `[kg]` of the flex body.
        dynamic_mass_total_kg: f64,
        /// Quadrature weight `w_quad ∈ (0, 1]` of the contacting vertex/element.
        quadrature_weight: f64,
    },
    /// Coarse-cage interpolated deformable (`flex_interp != 0`, K5).
    InterpolatedFlex {
        /// Boundary-collapsed lattice node stencil `(dof_start, weight, mass_kg)`.
        nodes: Vec<WeightedNode3>,
        /// Number of dynamic 3-DoF control nodes in the cage (`n_dyn`).
        dynamic_node_count: usize,
        /// Quadrature weight `w_quad ∈ (0, 1]` of the contacting vertex/element.
        quadrature_weight: f64,
    },
}

impl FlexContactSide {
    fn effective_mass_kg(&self) -> f64 {
        match self {
            Self::Static => 0.0,
            Self::RigidPoint {
                inv_weight0,
                subtree_mass_kg,
                ..
            } => {
                if *inv_weight0 > 0.0 {
                    1.0 / *inv_weight0
                } else if *subtree_mass_kg > 0.0 {
                    *subtree_mass_kg
                } else {
                    0.0
                }
            }
            Self::StandardFlex {
                nodes,
                dynamic_mass_total_kg,
                quadrature_weight,
            } => {
                let has_dyn = nodes.iter().any(|n| n.mass_kg > 0.0);
                if has_dyn && *dynamic_mass_total_kg > 0.0 && *quadrature_weight > 0.0 {
                    *dynamic_mass_total_kg * *quadrature_weight
                } else {
                    0.0
                }
            }
            Self::InterpolatedFlex {
                nodes,
                dynamic_node_count,
                quadrature_weight,
            } => {
                let mut inv_m = 0.0;
                for node in nodes {
                    if node.mass_kg > 0.0 {
                        inv_m += (node.weight * node.weight) / node.mass_kg;
                    }
                }
                if inv_m > 0.0 && *dynamic_node_count > 0 && *quadrature_weight > 0.0 {
                    ((*dynamic_node_count as f64) * *quadrature_weight) / inv_m
                } else {
                    0.0
                }
            }
        }
    }

    fn push_stencil_dofs(&self, sign: f64, out: &mut Vec<(usize, f64)>) {
        match self {
            Self::Static => {}
            Self::RigidPoint { dof_start, .. } => out.push((*dof_start, sign)),
            Self::StandardFlex { nodes, .. } | Self::InterpolatedFlex { nodes, .. } => {
                for node in nodes {
                    if node.weight != 0.0 {
                        out.push((node.dof_start, sign * node.weight));
                    }
                }
            }
        }
    }
}

/// Compute the effective pair mass `m_eff` `[kg]` following MuJoCo's
/// `mjd_flexContactStiffness` minimum-participant & pair-multiplicity rule.
///
/// Returns `0.0` if both participants are static/massless (never `NaN`).
#[must_use]
pub fn flex_contact_effective_mass(
    side_a: &FlexContactSide,
    side_b: &FlexContactSide,
    pair_multiplicity: usize,
) -> f64 {
    let ma = side_a.effective_mass_kg();
    let mb = side_b.effective_mass_kg();
    let mmin = match (ma > 0.0, mb > 0.0) {
        (true, true) => ma.min(mb),
        (true, false) => ma,
        (false, true) => mb,
        (false, false) => 0.0,
    };
    if mmin > 0.0 && pair_multiplicity > 1 {
        mmin / (pair_multiplicity as f64)
    } else {
        mmin
    }
}

/// Compute the mass-scaled Augmented-Lagrangian normal stiffness `k = ω² · m_eff` `[N/m]`.
#[must_use]
pub fn flex_contact_stiffness(
    side_a: &FlexContactSide,
    side_b: &FlexContactSide,
    pair_multiplicity: usize,
    omega2: f64,
) -> f64 {
    if !omega2.is_finite() || omega2 <= 0.0 {
        return 0.0;
    }
    omega2 * flex_contact_effective_mass(side_a, side_b, pair_multiplicity)
}

/// Augmented-Lagrangian contact gap slack `s = max(0, gap - λ / k)`
/// (matching MuJoCo `mjd_flexContactSlack`).
#[must_use]
pub fn flex_contact_slack(stiffness_k: f64, gap_m: f64, lambda_n: f64) -> f64 {
    let shift = if stiffness_k > 0.0 && lambda_n != 0.0 {
        lambda_n / stiffness_k
    } else {
        0.0
    };
    (gap_m - shift).max(0.0)
}

/// Augmented-Lagrangian complementarity residual `r = gap - s - λ / k`
/// (matching MuJoCo `mjd_flexContactResidual`).
#[must_use]
pub fn flex_contact_residual(stiffness_k: f64, gap_m: f64, slack_m: f64, lambda_n: f64) -> f64 {
    let shift = if stiffness_k > 0.0 && lambda_n != 0.0 {
        lambda_n / stiffness_k
    } else {
        0.0
    };
    gap_m - slack_m - shift
}

/// Active Augmented-Lagrangian normal contact force `f_n = max(0, λ - k · gap)` `[N]`.
#[must_use]
pub fn flex_contact_normal_force(stiffness_k: f64, gap_m: f64, lambda_n: f64) -> f64 {
    if stiffness_k <= 0.0 {
        return 0.0;
    }
    (lambda_n - stiffness_k * gap_m).max(0.0)
}

/// Rockafellar–Hestenes dual multiplier update `λ_next = max(0, λ - k · gap)` `[N]`.
#[must_use]
pub fn flex_contact_al_multiplier_update(stiffness_k: f64, gap_m: f64, lambda_n: f64) -> f64 {
    flex_contact_normal_force(stiffness_k, gap_m, lambda_n)
}

/// Lagged Coulomb tangential friction damping coefficient
/// `c_t = min(μ · f_n / max(‖v_t‖, v_slip), c_max)` `[N·s/m]`
/// (matching MuJoCo `mjd_flexContactFriction`).
#[must_use]
pub fn flex_contact_friction_coeff(
    mu: f64,
    normal_force_n: f64,
    tangent_speed_m_s: f64,
    v_slip_m_s: f64,
    c_max: f64,
) -> f64 {
    if mu <= 0.0 || normal_force_n <= 0.0 || v_slip_m_s <= 0.0 || c_max <= 0.0 {
        return 0.0;
    }
    let denom = tangent_speed_m_s.abs().max(v_slip_m_s);
    (mu * normal_force_n / denom).min(c_max)
}

/// Parameters governing metric-carried deformable contact evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexPassiveContactConfig {
    /// Squared natural frequency `ω² > 0` `[rad²/s²]` (default `5e7`).
    pub omega2: f64,
    /// Regularized Coulomb slip velocity threshold `v_slip > 0` `[m/s]` (default `1e-3`).
    pub v_slip_m_s: f64,
    /// Upper clamp on tangential damping coefficient `c_max > 0` `[N·s/m]` (default `1e9`).
    pub c_max: f64,
}

impl Default for FlexPassiveContactConfig {
    fn default() -> Self {
        Self {
            omega2: DEFAULT_FLEX_CONTACT_OMEGA2,
            v_slip_m_s: DEFAULT_FLEX_CONTACT_VSLIP,
            c_max: DEFAULT_FLEX_CONTACT_CMAX,
        }
    }
}

impl FlexPassiveContactConfig {
    /// Validate physical admissibility of parameters.
    ///
    /// # Errors
    /// Refuses non-finite or non-positive parameters.
    pub fn validate(&self) -> Result<(), FlexContactError> {
        if !self.omega2.is_finite() || self.omega2 <= 0.0 {
            return Err(FlexContactError::InvalidParameter {
                field: "omega2",
                value: self.omega2,
            });
        }
        if !self.v_slip_m_s.is_finite() || self.v_slip_m_s <= 0.0 {
            return Err(FlexContactError::InvalidParameter {
                field: "v_slip_m_s",
                value: self.v_slip_m_s,
            });
        }
        if !self.c_max.is_finite() || self.c_max <= 0.0 {
            return Err(FlexContactError::InvalidParameter {
                field: "c_max",
                value: self.c_max,
            });
        }
        Ok(())
    }
}

/// Complete description of one metric-carried deformable contact pair.
///
/// Sign convention: `normal` points from `side_a` toward `side_b`.
/// `gap_m < 0` indicates penetration; `rel_vel_m_s = v_b - v_a` is the
/// relative velocity of `side_b` with respect to `side_a` at the contact point.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexPassiveContactSpec {
    /// First contacting body/flex (receives force `-force_on_b`).
    pub side_a: FlexContactSide,
    /// Second contacting body/flex (receives force `+force_on_b`).
    pub side_b: FlexContactSide,
    /// Unit contact normal pointing from `side_a` to `side_b` (normalized internally).
    pub normal: [f64; 3],
    /// Signed separation distance `g` `[m]` (`< 0` = penetration).
    pub gap_m: f64,
    /// Current Augmented-Lagrangian normal multiplier `λ >= 0` `[N]`.
    pub lambda_n: f64,
    /// Relative velocity `v_b - v_a` `[m/s]` at the contact point.
    pub rel_vel_m_s: [f64; 3],
    /// Coulomb sliding friction coefficient `μ >= 0`.
    pub friction_mu: f64,
    /// Number of simultaneous contacts belonging to this same colliding pair (`>= 1`).
    pub pair_multiplicity: usize,
}

/// Evaluated local contact force, AL diagnostics, and 3×3 SPD implicit Hessian
/// block for one [`FlexPassiveContactSpec`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexPassiveContactEval {
    /// Effective pair stiffness `k = ω² · m_eff / mult` `[N/m]`.
    pub stiffness_k: f64,
    /// Whether the normal contact constraint is active (`λ - k · g > 0`).
    pub active: bool,
    /// Active AL normal force magnitude `f_n >= 0` `[N]` along `+normal` on `side_b`.
    pub normal_force_n: f64,
    /// AL slack `s >= 0` `[m]`.
    pub slack_m: f64,
    /// AL complementarity residual `r = g - s - λ / k` `[m]`.
    pub residual_m: f64,
    /// Updated AL multiplier `λ_next = max(0, λ - k · g)` `[N]`.
    pub next_lambda_n: f64,
    /// Lagged Coulomb tangential friction coefficient `c_t >= 0` `[N·s/m]`.
    pub friction_coeff: f64,
    /// Tangential slip speed `‖v_t‖` `[m/s]`.
    pub tangent_speed_m_s: f64,
    /// Total 3D contact force `[N]` exerted ON `side_b` (and `-force_on_b` on `side_a`).
    pub force_on_b: [f64; 3],
    /// Local 3×3 SPD implicit metric Hessian block `H_3x3 = h² k_active n nᵀ + h c_t (I - n nᵀ)`.
    pub implicit_metric_3x3: [[f64; 3]; 3],
}

/// Evaluate local force, AL complementarity diagnostics, and 3×3 SPD implicit
/// metric Hessian for a single metric-carried deformable contact at timestep `dt_s`.
///
/// # Errors
/// Refuses invalid config, non-positive `dt_s`, degenerate/non-finite normal,
/// negative `lambda_n` or `friction_mu`, or non-finite gap/velocity.
pub fn evaluate_flex_passive_contact(
    spec: &FlexPassiveContactSpec,
    dt_s: f64,
    config: FlexPassiveContactConfig,
) -> Result<FlexPassiveContactEval, FlexContactError> {
    config.validate()?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(FlexContactError::InvalidParameter {
            field: "dt_s",
            value: dt_s,
        });
    }
    if !spec.gap_m.is_finite() {
        return Err(FlexContactError::InvalidParameter {
            field: "gap_m",
            value: spec.gap_m,
        });
    }
    if !spec.lambda_n.is_finite() || spec.lambda_n < 0.0 {
        return Err(FlexContactError::InvalidParameter {
            field: "lambda_n",
            value: spec.lambda_n,
        });
    }
    if !spec.friction_mu.is_finite() || spec.friction_mu < 0.0 {
        return Err(FlexContactError::InvalidParameter {
            field: "friction_mu",
            value: spec.friction_mu,
        });
    }
    for &c in &spec.rel_vel_m_s {
        if !c.is_finite() {
            return Err(FlexContactError::InvalidParameter {
                field: "rel_vel_m_s",
                value: c,
            });
        }
    }
    let n_raw = spec.normal;
    if !n_raw.iter().all(|c| c.is_finite()) {
        return Err(FlexContactError::DegenerateNormal);
    }
    let n_len = det::sqrt(n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]);
    if n_len <= 1.0e-15 {
        return Err(FlexContactError::DegenerateNormal);
    }
    let n = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];

    let k = flex_contact_stiffness(
        &spec.side_a,
        &spec.side_b,
        spec.pair_multiplicity.max(1),
        config.omega2,
    );
    let slack_m = flex_contact_slack(k, spec.gap_m, spec.lambda_n);
    let residual_m = flex_contact_residual(k, spec.gap_m, slack_m, spec.lambda_n);
    let normal_force_n = flex_contact_normal_force(k, spec.gap_m, spec.lambda_n);
    let active = normal_force_n > 0.0;

    // Tangential relative velocity v_t = v_rel - (v_rel · n) n.
    let vn = spec.rel_vel_m_s[0] * n[0] + spec.rel_vel_m_s[1] * n[1] + spec.rel_vel_m_s[2] * n[2];
    let vt = [
        spec.rel_vel_m_s[0] - vn * n[0],
        spec.rel_vel_m_s[1] - vn * n[1],
        spec.rel_vel_m_s[2] - vn * n[2],
    ];
    let vt_norm = det::sqrt(vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2]);
    let c_t = flex_contact_friction_coeff(
        spec.friction_mu,
        normal_force_n,
        vt_norm,
        config.v_slip_m_s,
        config.c_max,
    );

    let force_on_b = [
        normal_force_n * n[0] - c_t * vt[0],
        normal_force_n * n[1] - c_t * vt[1],
        normal_force_n * n[2] - c_t * vt[2],
    ];

    // Implicit 3x3 SPD Hessian block: H = (h^2 * k_active) n n^T + (h * c_t) (I - n n^T).
    let k_n = if active { dt_s * dt_s * k } else { 0.0 };
    let k_t = dt_s * c_t;
    let mut h_mat = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let nn = n[i] * n[j];
            let proj_t = if i == j { 1.0 - nn } else { -nn };
            h_mat[i][j] = k_n * nn + k_t * proj_t;
        }
    }

    Ok(FlexPassiveContactEval {
        stiffness_k: k,
        active,
        normal_force_n,
        slack_m,
        residual_m,
        next_lambda_n: normal_force_n,
        friction_coeff: c_t,
        tangent_speed_m_s: vt_norm,
        force_on_b,
        implicit_metric_3x3: h_mat,
    })
}

/// Receipt emitted by [`assemble_flex_passive_contact_metric_and_rhs`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlexContactAssemblyReceipt {
    /// Total contacts processed.
    pub total_contacts: usize,
    /// Contacts with strictly positive active normal force `f_n > 0`.
    pub active_contacts: usize,
    /// Contacts with nonzero tangential friction damping `c_t > 0`.
    pub frictional_contacts: usize,
    /// Stored nonzeros in the assembled symmetric positive-semidefinite CSR metric shift.
    pub metric_nnz: usize,
}

/// Assemble generalized passive contact forces `qfrc_out` (additive) and a
/// canonical symmetric positive-semidefinite sparse CSR implicit metric shift
/// `ΔM_contact = Σ_c J_relᵀ H_3x3 J_rel` across all contacts in `contacts`.
///
/// The resulting `Csr` has dimension `n_dof × n_dof` and can be added directly
/// to the elastic + rigid inertia metric and factored by `HybridRigidBlockPrecond`
/// (H2) or `EisenstatSgs`.
///
/// # Errors
/// Refuses invalid contact specifications, out-of-bounds node DOFs, or
/// `qfrc_out.len() != n_dof`.
pub fn assemble_flex_passive_contact_metric_and_rhs(
    n_dof: usize,
    contacts: &[FlexPassiveContactSpec],
    dt_s: f64,
    config: FlexPassiveContactConfig,
    qfrc_out: &mut [f64],
    evals_out: Option<&mut Vec<FlexPassiveContactEval>>,
) -> Result<(Csr, FlexContactAssemblyReceipt), FlexContactError> {
    if qfrc_out.len() != n_dof {
        return Err(FlexContactError::LengthMismatch {
            field: "flex_contact.qfrc_out",
            expected: n_dof,
            actual: qfrc_out.len(),
        });
    }
    config.validate()?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(FlexContactError::InvalidParameter {
            field: "dt_s",
            value: dt_s,
        });
    }

    let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut stencil: Vec<(usize, f64)> = Vec::new();
    let mut receipt = FlexContactAssemblyReceipt {
        total_contacts: contacts.len(),
        ..FlexContactAssemblyReceipt::default()
    };

    let mut eval_storage = evals_out;
    if let Some(ref mut ev) = eval_storage {
        ev.clear();
        ev.reserve(contacts.len());
    }

    for spec in contacts {
        let ev = evaluate_flex_passive_contact(spec, dt_s, config)?;
        if let Some(ref mut list) = eval_storage {
            list.push(ev);
        }
        if ev.active {
            receipt.active_contacts += 1;
        }
        if ev.friction_coeff > 0.0 {
            receipt.frictional_contacts += 1;
        }
        if !ev.active && ev.friction_coeff == 0.0 {
            continue;
        }

        stencil.clear();
        // Relative velocity v_rel = v_b - v_a = Σ_p s_p * v_p (s_p = -w_a on side A, +w_b on side B).
        spec.side_a.push_stencil_dofs(-1.0, &mut stencil);
        spec.side_b.push_stencil_dofs(1.0, &mut stencil);
        for &(dof_start, _) in &stencil {
            if dof_start.saturating_add(3) > n_dof {
                return Err(FlexContactError::DofOutOfBounds { dof_start, n_dof });
            }
        }

        // Virtual work: δW = f_on_b · (δx_b - δx_a) = Σ_p (s_p * f_on_b) · δx_p.
        for &(dof_start, s_p) in &stencil {
            qfrc_out[dof_start] += s_p * ev.force_on_b[0];
            qfrc_out[dof_start + 1] += s_p * ev.force_on_b[1];
            qfrc_out[dof_start + 2] += s_p * ev.force_on_b[2];
        }

        // Metric shift: ΔM[p, q] += (s_p * s_q) * H_3x3 (guaranteed symmetric PSD).
        for &(da, sa) in &stencil {
            for &(db, sb) in &stencil {
                let scale = sa * sb;
                if scale == 0.0 {
                    continue;
                }
                for r in 0..3 {
                    for c in 0..3 {
                        let val = scale * ev.implicit_metric_3x3[r][c];
                        if val != 0.0 {
                            *entries.entry((da + r, db + c)).or_insert(0.0) += val;
                        }
                    }
                }
            }
        }
    }

    let mut row_ptr = vec![0usize; n_dof + 1];
    let mut col_idx = Vec::with_capacity(entries.len());
    let mut vals = Vec::with_capacity(entries.len());
    for ((r, c), v) in entries {
        if v != 0.0 {
            row_ptr[r + 1] += 1;
            col_idx.push(c);
            vals.push(v);
        }
    }
    for r in 0..n_dof {
        row_ptr[r + 1] += row_ptr[r];
    }
    receipt.metric_nnz = vals.len();
    let csr = Csr::from_parts(n_dof, n_dof, row_ptr, col_idx, vals);
    Ok((csr, receipt))
}
