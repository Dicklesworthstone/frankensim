//! Virtual 6-DOF bond-graph equilibrium with XOR leaf peeling,
//! stiffness-centroid shifting, cached minimum-degree $6\times 6$ block
//! $LDL^T$ factorization, exact D'Alembert / Euler / centrifugal inertial
//! relief, and inertia-inferred combined-stress rupture evaluation
//! (`frankensim-physika-uplift-root-0vyf4.7`).
//!
//! # Physics & Algorithm Overview
//!
//! An intact rigid cluster (building, bridge, masonry arch, laminated housing,
//! bolted/welded frame) is modeled as a bond graph of rigid members with zero
//! pre-fracture compliance/sag. At each substep, internal 6-DOF bond impulses
//! $(\mathbf{F}_e, \mathbf{M}_e)$ are obtained by minimizing the virtual
//! small-displacement strain energy:
//!
//! $$E(u) = \sum_e \frac{1}{2}\Big(
//!   \tilde{k}_e \|(B_{e,a} u_a - B_{e,b} u_b)_{\text{lin}}\|^2
//! + \tilde{k}_e r_{g,e}^2 \|(B_{e,a} u_a - B_{e,b} u_b)_{\text{ang}}\|^2
//! \Big) - \sum_i u_i^T w_i,$$
//!
//! where $B(r) = \begin{bmatrix} I_3 & -[r]_\times \\ 0 & I_3 \end{bmatrix}$
//! satisfies $\Delta x_{\text{anchor}} = \Delta x + \Delta \theta \times r$ and
//! $B(r)^T [f; m] = [f; r \times f + m]$, $\tilde{k}_e = \sigma_{\text{bond},e} A_e$
//! is the rate-capacity stiffness (`F_cap_e = k_tilde_e * dt`), and
//! $r_{g,e}^2 = \min(r_{g,a}^2, r_{g,b}^2)$ with $r_{g,i}^2 = \operatorname{tr}(I_i)/(6 m_i)$.
//!
//! Key algorithmic stages:
//! 1. **XOR-linked degree-1 leaf peeling** condenses trees, cantilevers, and
//!    branches in $O(V + E)$ time with zero matrix arithmetic and zero
//!    cancellation loss.
//! 2. **Stiffness-centroid moment shifting** places each cyclic node's virtual
//!    twist origin at $p_{\text{ref},i} = \sum \tilde{k}_e p_{\text{anchor},e} / \sum \tilde{k}_e$,
//!    eliminating huge lever-arm ill-conditioning.
//! 3. **Cached minimum-degree $6\times 6$ block $LDL^T$** factors the cyclic
//!    core once per intact cluster topology (explicitly projecting zero angular
//!    rows at coincident pins while refusing genuinely singular/disconnected
//!    networks) and solves warm substeps with **0 heap allocations**.
//! 4. **Exact D'Alembert + Euler gyroscopic + centrifugal inertial relief**
//!    cancels uniform free fall identically to zero and captures spin tension
//!    $F = m \omega^2 r$ to machine precision, handling collinear/singular
//!    cluster inertia tensors via symmetric 3x3 spectral pseudoinverse.
//! 5. **Optional multi-bearing support redistribution** invokes
//!    [`fs_contact::support_balance::balance_supports`] before peeling/solving.
//! 6. **Inertia-inferred combined-stress rupture** evaluates axial compression
//!    offset against rectangular bending tension $6 \|\hat{\mathbf{m}} \times \mathbf{n}\| / h(\mathbf{u})$
//!    plus shear and circular-section torsion $2 \tau_{\text{twist}}^2 / r_{g,\text{polar}}^2$.
//!
//! # No-Claim Boundary
//!
//! Small-displacement brittle linear-elastic bond-graph equilibrium (`NumericalKind::Estimate`);
//! does not model visible pre-fracture sag, plastic hinges, or cyclic fatigue.

use super::{AssemblyPart, RigidAssembly};
use crate::Vec3;
use core::cmp::Reverse;
use core::fmt;
use fs_contact::support_balance::{
    BearingReference, SupportBalanceConfig, SupportBalanceError, SupportBalanceReceipt,
    SupportBalanceWorkspace, SupportContact, balance_supports,
};
use fs_evidence::NumericalKind;
use fs_exec::Cx;
use fs_geom::{Point3 as GeomPoint3, Vec3 as GeomVec3};
use fs_math::det;
use std::collections::{BTreeMap, BinaryHeap};

/// Schema version tag for bond-equilibrium receipts.
pub const BOND_EQUILIBRIUM_RECEIPT_VERSION: &str = "fs-mbd.bond_equilibrium.v1";

/// Hard upper bound on nodes admitted in a single cluster bond graph.
pub const HARD_MAX_CLUSTER_NODES: usize = 32_768;

/// Hard upper bound on bonds admitted in a single cluster bond graph.
pub const HARD_MAX_CLUSTER_BONDS: usize = 131_072;

/// Hard upper bound on block-factor fill links admitted (`RULE 1.1` RAM cap).
pub const HARD_MAX_FILL_LINKS: usize = 2_000_000;

/// Cancellation polling stride during factorization.
const CANCEL_POLL_STRIDE: usize = 16;

/// One rigid member node in an intact cluster bond graph (undeformed body frame).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondMember {
    /// Member center of mass in the cluster's undeformed body frame `[m]`.
    pub center_m: Vec3,
    /// Member mass `[kg]` (must be finite and `> 0`).
    pub mass_kg: f64,
    /// Symmetric positive-semidefinite 3x3 inertia tensor about `center_m`
    /// expressed in the cluster body frame `[kg m^2]`.
    pub inertia_kg_m2: [[f64; 3]; 3],
}

impl BondMember {
    /// Construct a uniform axis-aligned rectangular box member with side lengths
    /// `(lx, ly, lz)` `[m]`.
    #[must_use]
    pub fn from_box(center_m: Vec3, mass_kg: f64, dims_m: Vec3) -> Self {
        let ixx = mass_kg * (dims_m.y * dims_m.y + dims_m.z * dims_m.z) / 12.0;
        let iyy = mass_kg * (dims_m.x * dims_m.x + dims_m.z * dims_m.z) / 12.0;
        let izz = mass_kg * (dims_m.x * dims_m.x + dims_m.y * dims_m.y) / 12.0;
        Self {
            center_m,
            mass_kg,
            inertia_kg_m2: [[ixx, 0.0, 0.0], [0.0, iyy, 0.0], [0.0, 0.0, izz]],
        }
    }

    /// Construct a uniform solid sphere member of radius `radius_m` `[m]`.
    #[must_use]
    pub fn from_sphere(center_m: Vec3, mass_kg: f64, radius_m: f64) -> Self {
        let i = 0.4 * mass_kg * radius_m * radius_m;
        Self {
            center_m,
            mass_kg,
            inertia_kg_m2: [[i, 0.0, 0.0], [0.0, i, 0.0], [0.0, 0.0, i]],
        }
    }

    /// Construct a uniform solid circular cylinder aligned along the Z axis
    /// with radius `radius_m` and length `height_m` `[m]`.
    #[must_use]
    pub fn from_cylinder_z(center_m: Vec3, mass_kg: f64, radius_m: f64, height_m: f64) -> Self {
        let izz = 0.5 * mass_kg * radius_m * radius_m;
        let i_trans = mass_kg * (3.0 * radius_m * radius_m + height_m * height_m) / 12.0;
        Self {
            center_m,
            mass_kg,
            inertia_kg_m2: [
                [i_trans, 0.0, 0.0],
                [0.0, i_trans, 0.0],
                [0.0, 0.0, izz],
            ],
        }
    }

    /// Construct a `BondMember` directly from an [`AssemblyPart`] in its
    /// assembly reference frame (rotating the principal inertia tensor into
    /// assembly axes).
    #[must_use]
    pub fn from_assembly_part(part: &AssemblyPart) -> Self {
        let q_part = part.pose_in_reference.orientation();
        let q_princ = part.properties.principal_axes_to_body();
        let basis = [
            q_part.rotate_body_to_world(q_princ.rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0))),
            q_part.rotate_body_to_world(q_princ.rotate_body_to_world(Vec3::new(0.0, 1.0, 0.0))),
            q_part.rotate_body_to_world(q_princ.rotate_body_to_world(Vec3::new(0.0, 0.0, 1.0))),
        ];
        let d = part.properties.principal_inertia_body();
        let diag = [d.x, d.y, d.z];
        let cols = [
            [basis[0].x, basis[0].y, basis[0].z],
            [basis[1].x, basis[1].y, basis[1].z],
            [basis[2].x, basis[2].y, basis[2].z],
        ];
        let mut inertia = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                inertia[r][c] = diag[0] * cols[0][r] * cols[0][c]
                    + diag[1] * cols[1][r] * cols[1][c]
                    + diag[2] * cols[2][r] * cols[2][c];
            }
        }
        Self {
            center_m: part.pose_in_reference.position_world(),
            mass_kg: part.properties.mass(),
            inertia_kg_m2: inertia,
        }
    }

    /// Extract all [`BondMember`] records from a [`RigidAssembly`] in part order.
    #[must_use]
    pub fn from_rigid_assembly(assembly: &RigidAssembly) -> Vec<Self> {
        assembly
            .parts()
            .iter()
            .map(Self::from_assembly_part)
            .collect()
    }

    /// Mean squared radius of gyration along a coordinate axis: `tr(I) / (6 m)` `[m^2]`.
    #[must_use]
    pub fn mean_axis_rg_sq(&self) -> f64 {
        let trace = self.inertia_kg_m2[0][0] + self.inertia_kg_m2[1][1] + self.inertia_kg_m2[2][2];
        (trace / (6.0 * self.mass_kg)).max(0.0)
    }

    /// Rectangular section depth `h(u) = sqrt(max(0, 12 * (0.5 * tr(I) - u^T I u) / m))`
    /// inferred from the 3D inertia tensor along unit direction `u` `[m]`.
    #[must_use]
    pub fn section_depth_along(&self, unit_u: Vec3) -> f64 {
        let trace = self.inertia_kg_m2[0][0] + self.inertia_kg_m2[1][1] + self.inertia_kg_m2[2][2];
        let iu = mat3_mul_vec(&self.inertia_kg_m2, unit_u);
        let u_iu = unit_u.dot(iu);
        let val = (12.0 * (0.5 * trace - u_iu) / self.mass_kg).max(0.0);
        det::sqrt(val)
    }

    /// Polar squared radius of gyration about unit bond axis `n`: `n^T I n / m` `[m^2]`.
    #[must_use]
    pub fn polar_rg_sq_about(&self, unit_n: Vec3) -> f64 {
        let in_v = mat3_mul_vec(&self.inertia_kg_m2, unit_n);
        (unit_n.dot(in_v) / self.mass_kg).max(0.0)
    }
}

/// Typed bond strength parameters sourced from a cited `fs-matdb` card (keeps
/// `fs-mbd`'s runtime dependency graph lean while preserving material fidelity).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondStrengthCard {
    /// Tensile bond strength `sigma_bond` `[Pa]` (`>= 0`; `0` triggers immediate failure).
    pub tensile_strength_pa: f64,
    /// Dimensionless shear-to-tensile strength ratio `beta = tau_cap / sigma_cap`
    /// (`> 0`; `1.0` recovers isotropic `f_tens^2 + f_shear^2 >= 1`).
    pub shear_to_tensile_ratio: f64,
}

impl BondStrengthCard {
    /// Isotropic brittle bond card (`tau_cap == sigma_cap`).
    #[must_use]
    pub const fn isotropic(tensile_strength_pa: f64) -> Self {
        Self {
            tensile_strength_pa,
            shear_to_tensile_ratio: 1.0,
        }
    }
}

/// One structural bond connecting two rigid members (`b = Some(j)`) or one
/// member to static ground (`b = None`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondEdge {
    /// Primary member index (`0..n_nodes`).
    pub a: usize,
    /// Secondary member index (`Some(j)`) or `None` when anchored to static ground.
    pub b: Option<usize>,
    /// Bond interface centroid / anchor point in the cluster body frame `[m]`.
    pub anchor_m: Vec3,
    /// Bonded cross-sectional area `A_e` `[m^2]` (`>= 0`).
    pub area_m2: f64,
    /// Bond tensile/shear strength parameters.
    pub strength: BondStrengthCard,
}

impl BondEdge {
    /// Rate-capacity stiffness `k_tilde = sigma_bond * A_e` `[N]`.
    #[must_use]
    pub fn rate_capacity_n(&self) -> f64 {
        self.strength.tensile_strength_pa * self.area_m2
    }
}

/// Configuration and explicit resource caps for bond-graph factorization and
/// substep equilibrium solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondEquilibriumConfig {
    /// Maximum members admitted in a cluster.
    pub max_nodes: usize,
    /// Maximum bonds admitted in a cluster.
    pub max_bonds: usize,
    /// Maximum block-factor fill links admitted (`RULE 1.1` memory cap).
    pub max_fill_links: usize,
    /// Minimum section depth floor `h_min` `[m]` preventing division by zero on thin shards.
    pub min_section_depth_m: f64,
    /// Minimum polar squared gyration radius floor `[m^2]` for torsion shear.
    pub min_polar_rg_sq_m2: f64,
    /// Relative SPD pivot threshold in 6x6 block Cholesky inversion.
    pub pivot_rel_tol: f64,
    /// Configuration forwarded to [`fs_contact::support_balance::balance_supports`].
    pub support_balance: SupportBalanceConfig,
}

impl Default for BondEquilibriumConfig {
    fn default() -> Self {
        Self {
            max_nodes: 8_192,
            max_bonds: 32_768,
            max_fill_links: 262_144,
            min_section_depth_m: 1e-6,
            min_polar_rg_sq_m2: 1e-12,
            pivot_rel_tol: 1e-12,
            support_balance: SupportBalanceConfig::default(),
        }
    }
}

/// Non-support external contact/impact impulse applied directly to one member
/// (referenced at that member's COM in the cluster body frame).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MemberExternalLoad {
    /// Linear impulse on member `i` `[N s]`.
    pub contact_impulse_ns: Vec3,
    /// Angular impulse about member `i`'s COM `[N m s]`.
    pub contact_moment_nms: Vec3,
}

/// One static-bearing support contact on a cluster member, redistributed via
/// [`fs_contact::support_balance::balance_supports`] before internal-load solving.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterSupportContact {
    /// Supporting member index (`0..n_nodes`).
    pub member: usize,
    /// Contact point in the cluster body frame `[m]`.
    pub point_m: Vec3,
    /// Unit contact normal pointing into the cluster in the cluster body frame.
    pub normal: Vec3,
    /// Non-negative Coulomb friction coefficient `mu >= 0`.
    pub friction_mu: f64,
    /// Raw impulse from the contact solver `[N s]`.
    pub impulse_ns: Vec3,
}

/// Per-substep external loading for [`CachedClusterEquilibrium::solve`].
#[derive(Clone, Copy, Debug)]
pub struct ClusterStepLoad<'a> {
    /// Substep duration `dt` `[s]` (must be finite and `> 0`).
    pub dt_s: f64,
    /// Gravity acceleration vector expressed in the cluster body frame `[m/s^2]`.
    pub gravity_body_mps2: Vec3,
    /// Cluster angular velocity expressed in the cluster body frame `[rad/s]`.
    pub angular_velocity_body_radps: Vec3,
    /// Non-support per-member external impulses (length `0` or `n_nodes`).
    pub member_loads: &'a [MemberExternalLoad],
    /// Optional static-bearing support contacts redistributed via Davis--Yin
    /// before peeling and solving.
    pub support_contacts: &'a [ClusterSupportContact],
}

/// Reconstructed physical wrench and combined-stress rupture diagnostics for
/// one bond `e = (a, b)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BondWrench {
    /// Physical impulse transmitted from `a` to `b` at `anchor_m` `[N s]`.
    pub force_impulse_ns: Vec3,
    /// Physical moment impulse about `anchor_m` transmitted from `a` to `b` `[N m s]`.
    pub moment_impulse_nms: Vec3,
    /// Capacity-normalized force impulse `f_hat = F_e / F_cap_e` (dimensionless).
    pub normalized_force: Vec3,
    /// Capacity-normalized moment impulse `m_hat = M_e / F_cap_e` `[m]`.
    pub normalized_moment: Vec3,
    /// Dimensionless axial compression `c = f_hat . n` (`> 0` compresses interface).
    pub axial_compression_ratio: f64,
    /// Dimensionless equivalent bending tension `f_bend = 6 ||m_hat x n|| / h`.
    pub bending_tension_ratio: f64,
    /// Net tensile demand `f_tens = max(0, f_bend - c)`.
    pub net_tensile_demand: f64,
    /// Combined transverse-shear and circular-torsion demand (scaled by `1 / beta`).
    pub shear_demand: f64,
    /// Scalar combined-stress utilization `eta = sqrt(f_tens^2 + f_shear^2)` (`>= 1` ruptures).
    pub utilization: f64,
    /// `true` iff `utilization >= 1.0` or the bond had zero strength capacity.
    pub ruptured: bool,
}

/// Audit receipt emitted by [`CachedClusterEquilibrium::solve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondEquilibriumReceipt {
    /// Receipt semantics version.
    pub version: &'static str,
    /// Honest evidence authority (`NumericalKind::Estimate`).
    pub authority: NumericalKind,
    /// Whether the cluster has at least one static ground bond.
    pub is_pinned: bool,
    /// Total member nodes in the cluster.
    pub node_count: usize,
    /// Total bonds in the cluster.
    pub bond_count: usize,
    /// Number of degree-1 tree/cantilever nodes statically condensed via XOR peeling.
    pub peeled_node_count: usize,
    /// Number of remaining cyclic nodes factored in the $6\times 6$ block $LDL^T$ core.
    pub cyclic_node_count: usize,
    /// Total off-diagonal fill links in the cached block factor.
    pub factor_link_count: usize,
    /// Maximum utilization `eta_e` across all bonds (or `f64::INFINITY` if zero-strength bond exists).
    pub max_utilization: f64,
    /// Number of bonds satisfying rupture (`eta_e >= 1.0` or zero capacity).
    pub failed_bond_count: usize,
    /// Maximum Euclidean nodal force-balance residual across all free/non-ground nodes `[N s]`.
    pub max_nodal_force_residual_ns: f64,
    /// Maximum Euclidean nodal moment-balance residual across all free/non-ground nodes `[N m s]`.
    pub max_nodal_moment_residual_nms: f64,
    /// Optional Davis--Yin support-balance receipt when `support_contacts` is non-empty.
    pub support_balance: Option<SupportBalanceReceipt>,
}

/// Typed refusal returned by bond-graph setup, factorization, or solve.
#[derive(Clone, Debug, PartialEq)]
pub enum BondEquilibriumError {
    /// Invalid member mass/inertia, bond indices, non-finite inputs, or bad config.
    InvalidInput {
        /// Field or stage name.
        what: &'static str,
        /// Actionable diagnostic detail.
        detail: String,
    },
    /// Node count, bond count, or block-factor fill exceeded its explicit cap.
    BudgetExceeded {
        /// Resource name.
        what: &'static str,
        /// Observed count.
        requested: usize,
        /// Admitted limit.
        maximum: usize,
    },
    /// Disconnected unpinned component or singular/non-SPD cyclic stiffness pivot.
    IllConditionedNetwork {
        /// Node index (or `None` for whole-graph connectivity check).
        node: Option<usize>,
        /// Diagnostic detail.
        detail: String,
    },
    /// Upstream multi-bearing support-balance refusal.
    SupportBalance(SupportBalanceError),
    /// Cooperative cancellation observed via [`Cx::checkpoint`].
    Cancelled,
}

impl fmt::Display for BondEquilibriumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { what, detail } => {
                write!(f, "bond_equilibrium invalid {what}: {detail}")
            }
            Self::BudgetExceeded {
                what,
                requested,
                maximum,
            } => write!(
                f,
                "bond_equilibrium budget exceeded for {what}: requested {requested} > maximum {maximum}"
            ),
            Self::IllConditionedNetwork { node, detail } => {
                write!(
                    f,
                    "bond_equilibrium ill-conditioned network (node {node:?}): {detail}"
                )
            }
            Self::SupportBalance(err) => write!(f, "bond_equilibrium support balance: {err}"),
            Self::Cancelled => write!(f, "bond_equilibrium cancelled"),
        }
    }
}

impl std::error::Error for BondEquilibriumError {}

/// Symmetric/general 6x6 dense block matrix used in the cyclic $LDL^T$ core.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block6 {
    /// Row-major `6 x 6` entries.
    pub m: [[f64; 6]; 6],
}

impl Block6 {
    /// All-zero 6x6 block.
    pub const ZERO: Self = Self { m: [[0.0; 6]; 6] };

    /// Screw-kinematics arm matrix `B(r) = [I_3, -[r]_x; 0, I_3]` mapping
    /// member twist `u = (dx, dtheta)` at `p_ref` to anchor displacement
    /// `(dx + dtheta x r, dtheta)` at `p_anchor = p_ref + r`.
    #[must_use]
    pub fn screw_arm(r: Vec3) -> Self {
        let mut b = Self::ZERO;
        b.m[0][0] = 1.0;
        b.m[1][1] = 1.0;
        b.m[2][2] = 1.0;
        b.m[3][3] = 1.0;
        b.m[4][4] = 1.0;
        b.m[5][5] = 1.0;
        // (dtheta x r)_0 = +r.z * dtheta_y - r.y * dtheta_z
        b.m[0][4] = r.z;
        b.m[0][5] = -r.y;
        // (dtheta x r)_1 = -r.z * dtheta_x + r.x * dtheta_z
        b.m[1][3] = -r.z;
        b.m[1][5] = r.x;
        // (dtheta x r)_2 = +r.y * dtheta_x - r.x * dtheta_y
        b.m[2][3] = r.y;
        b.m[2][4] = -r.x;
        b
    }

    /// Matrix-vector product `self * v`.
    #[must_use]
    pub fn mul_vec(&self, v: [f64; 6]) -> [f64; 6] {
        let mut out = [0.0; 6];
        for r in 0..6 {
            let row = &self.m[r];
            out[r] = row[0] * v[0]
                + row[1] * v[1]
                + row[2] * v[2]
                + row[3] * v[3]
                + row[4] * v[4]
                + row[5] * v[5];
        }
        out
    }

    /// Transpose matrix-vector product `self^T * v`.
    #[must_use]
    pub fn mul_transpose_vec(&self, v: [f64; 6]) -> [f64; 6] {
        let mut out = [0.0; 6];
        for c in 0..6 {
            out[c] = self.m[0][c] * v[0]
                + self.m[1][c] * v[1]
                + self.m[2][c] * v[2]
                + self.m[3][c] * v[3]
                + self.m[4][c] * v[4]
                + self.m[5][c] * v[5];
        }
        out
    }

    /// Transpose of this 6x6 block.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut out = Self::ZERO;
        for r in 0..6 {
            for c in 0..6 {
                out.m[r][c] = self.m[c][r];
            }
        }
        out
    }

    /// Matrix-matrix product `self * rhs`.
    #[must_use]
    pub fn mul_mat(&self, rhs: &Self) -> Self {
        let mut out = Self::ZERO;
        for r in 0..6 {
            for k in 0..6 {
                let a = self.m[r][k];
                if a == 0.0 {
                    continue;
                }
                for c in 0..6 {
                    out.m[r][c] += a * rhs.m[k][c];
                }
            }
        }
        out
    }

    /// Accumulate `self += rhs`.
    pub fn add_assign(&mut self, rhs: &Self) {
        for r in 0..6 {
            for c in 0..6 {
                self.m[r][c] += rhs.m[r][c];
            }
        }
    }

    /// Accumulate `self -= rhs`.
    pub fn sub_assign(&mut self, rhs: &Self) {
        for r in 0..6 {
            for c in 0..6 {
                self.m[r][c] -= rhs.m[r][c];
            }
        }
    }

    /// Symmetrize `0.5 * (self + self^T)` to keep diagonal Schur complements
    /// exactly symmetric.
    fn symmetrize(&mut self) {
        for r in 0..6 {
            for c in (r + 1)..6 {
                let avg = 0.5 * (self.m[r][c] + self.m[c][r]);
                self.m[r][c] = avg;
                self.m[c][r] = avg;
            }
        }
    }

    /// Compute `B_l^T * diag(k, k, k, k*rg2, k*rg2, k*rg2) * B_r`.
    #[must_use]
    fn bt_diag_b(b_left: &Self, b_right: &Self, k: f64, k_ang: f64) -> Self {
        let weights = [k, k, k, k_ang, k_ang, k_ang];
        let mut out = Self::ZERO;
        for p in 0..6 {
            let wp = weights[p];
            if wp == 0.0 {
                continue;
            }
            for r in 0..6 {
                let bl = b_left.m[p][r] * wp;
                if bl == 0.0 {
                    continue;
                }
                for c in 0..6 {
                    out.m[r][c] += bl * b_right.m[p][c];
                }
            }
        }
        out
    }

    /// Invert a symmetric positive-(semi-)definite 6x6 diagonal pivot block.
    ///
    /// Angular rows `k >= 3` whose entire row and column are identically zero
    /// (e.g., coincident pins with `rg^2 == 0`) are explicitly projected to `0.0`
    /// in the inverse; any genuinely non-SPD or near-singular active pivot
    /// returns `None`.
    fn invert_spd_with_zero_angular_projection(&self, pivot_rel_tol: f64) -> Option<Self> {
        let mut active = [true; 6];
        let mut max_diag = 0.0_f64;
        for r in 0..6 {
            let d = self.m[r][r];
            if !d.is_finite() {
                return None;
            }
            if d > max_diag {
                max_diag = d;
            }
        }
        if max_diag <= 0.0 {
            return None;
        }
        for k in 3..6 {
            let mut max_abs = 0.0_f64;
            for j in 0..6 {
                max_abs = max_abs.max(self.m[k][j].abs()).max(self.m[j][k].abs());
            }
            if max_abs == 0.0 {
                active[k] = false;
            }
        }

        // Dense Cholesky `L * L^T = A` on active indices.
        let mut active_idx = [0usize; 6];
        let mut m = 0usize;
        for (k, &is_act) in active.iter().enumerate() {
            if is_act {
                active_idx[m] = k;
                m += 1;
            }
        }
        if m == 0 {
            return None;
        }

        let mut l = [[0.0_f64; 6]; 6];
        for i in 0..m {
            let ri = active_idx[i];
            for j in 0..=i {
                let rj = active_idx[j];
                let mut sum = self.m[ri][rj];
                for p in 0..j {
                    sum -= l[i][p] * l[j][p];
                }
                if i == j {
                    let diag_ref = self.m[ri][ri].abs().max(max_diag * 1e-12);
                    if !sum.is_finite() || sum <= pivot_rel_tol * diag_ref {
                        return None;
                    }
                    l[i][j] = det::sqrt(sum);
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }

        // Solve `L * L^T * X = I_m` column-by-column.
        let mut inv = Self::ZERO;
        for col in 0..m {
            let mut y = [0.0_f64; 6];
            for i in col..m {
                let mut sum = if i == col { 1.0 } else { 0.0 };
                for p in col..i {
                    sum -= l[i][p] * y[p];
                }
                y[i] = sum / l[i][i];
            }
            let mut x = [0.0_f64; 6];
            for i in (0..m).rev() {
                let mut sum = y[i];
                for p in (i + 1)..m {
                    sum -= l[p][i] * x[p];
                }
                x[i] = sum / l[i][i];
            }
            let rc = active_idx[col];
            for i in 0..m {
                inv.m[active_idx[i]][rc] = x[i];
            }
        }
        inv.symmetrize();
        Some(inv)
    }
}

/// One statically condensed leaf node peeled via XOR-linked degree-1 reduction.
#[derive(Clone, Copy, Debug)]
struct PeeledTip {
    /// Leaf member index (`0..n_nodes`).
    node: usize,
    /// Bond index attaching `node` to `parent`.
    bond_idx: usize,
    /// Parent member index, or `None` if attached to static ground.
    parent: Option<usize>,
    /// `+1.0` if `node == bond.a`, `-1.0` if `node == bond.b`.
    orientation_sign: f64,
}

/// One eliminated cyclic row in the cached block $LDL^T$ factorization.
#[derive(Clone, Copy, Debug)]
struct FactorRow {
    /// Cyclic-space node index (`0..n_cyclic`).
    cyclic_node: usize,
    /// Inverse diagonal pivot `D_{pp}^{-1}`.
    inv_diag: Block6,
    /// Start index into `CachedClusterEquilibrium::factor_links`.
    link_start: usize,
    /// Exclusive end index into `CachedClusterEquilibrium::factor_links`.
    link_end: usize,
}

/// One off-diagonal elimination link `W_{pj} = D_{pp}^{-1} A_{pj}`.
#[derive(Clone, Copy, Debug)]
struct FactorLink {
    /// Neighbor index in cyclic space (`0..n_cyclic`).
    neighbor: usize,
    /// Elimination weight `W_{pj}`.
    weight: Block6,
}

/// Cached 3x3 spectral pseudoinverse of the group inertia tensor (handles
/// collinear / point-mass clusters without dividing by zero).
#[derive(Clone, Copy, Debug)]
struct GroupInertiaCache {
    total_mass_kg: f64,
    group_com_m: Vec3,
    group_inertia_kg_m2: [[f64; 3]; 3],
    /// Pseudoinverse `I_group^+` skipping zero principal axes.
    group_inv_inertia: [[f64; 3]; 3],
}

/// Cached topology, XOR leaf-peeling order, stiffness centroids, and minimum-degree
/// $6\times 6$ block $LDL^T$ factorization for one intact rigid cluster.
///
/// Build once per intact cluster topology via [`Self::build`], then reuse across
/// all substeps until a bond ruptures using [`Self::solve`] (0 warm-step heap
/// allocations when called with a pre-sized [`BondEquilibriumWorkspace`]).
#[derive(Clone, Debug)]
pub struct CachedClusterEquilibrium {
    config: BondEquilibriumConfig,
    members: Vec<BondMember>,
    bonds: Vec<BondEdge>,
    /// Rate-capacity stiffness `k_tilde_e = sigma_e * A_e` (`0` for zero-strength bonds).
    bond_rate_cap_n: Vec<f64>,
    /// Per-bond `r_{g,e}^2 = min(r_{g,a}^2, r_{g,b}^2)`.
    bond_rg_sq: Vec<f64>,
    /// `true` iff bond `e` participates in the cyclic block solve (`false` if peeled or zero-strength).
    bond_is_cyclic: Vec<bool>,
    /// Bond indices with zero capacity (fail immediately without entering the stiffness matrix).
    zero_strength_bonds: Vec<usize>,
    /// Whether any live bond attaches to static ground (`b == None`).
    is_pinned: bool,
    /// Reference node fixed to `u = 0` when `!is_pinned` (`None` when `is_pinned`).
    free_ref_node: Option<usize>,
    /// XOR-peeled tree/cantilever nodes in peeling order (leaves -> root).
    peeled_tips: Vec<PeeledTip>,
    /// Map from original member index `0..n_nodes` to cyclic index (`u32::MAX` if peeled or clamped).
    node_to_cyclic: Vec<u32>,
    /// Original member index for each cyclic node `0..n_cyclic`.
    cyclic_to_node: Vec<usize>,
    /// Stiffness-centroid reference point `p_ref_i` for each member (member COM if not cyclic).
    ref_pos_m: Vec<Vec3>,
    /// Per-member joint centroid used as bearing reference in `fs_contact::support_balance`
    /// (weighted average of all live incident bond anchors, or member COM if none).
    bearing_centroid_m: Vec<Vec3>,
    /// Cached block $LDL^T$ elimination rows.
    factor_rows: Vec<FactorRow>,
    /// Cached block $LDL^T$ elimination links.
    factor_links: Vec<FactorLink>,
    /// Cached group mass, COM, inertia, and pseudoinverse for D'Alembert relief.
    group_inertia: GroupInertiaCache,
}

/// Caller-owned reusable workspace for zero-allocation warm substep solves in
/// [`CachedClusterEquilibrium::solve`].
#[derive(Clone, Debug, Default)]
pub struct BondEquilibriumWorkspace {
    /// Working per-member force impulse (at member COM) `[N s]`.
    node_force_ns: Vec<Vec3>,
    /// Working per-member moment impulse (about member COM) `[N m s]`.
    node_moment_nms: Vec<Vec3>,
    /// Saved post-relief (pre-peeling) external force on each node for residual auditing.
    orig_force_ns: Vec<Vec3>,
    /// Saved post-relief (pre-peeling) external moment on each node for residual auditing.
    orig_moment_nms: Vec<Vec3>,
    /// Cyclic-core right-hand side and forward-elimination buffer.
    cyclic_rhs: Vec<[f64; 6]>,
    /// Cyclic-core virtual twist solution `u_tilde`.
    cyclic_sol: Vec<[f64; 6]>,
    /// Reconstructed bond wrenches and utilizations (length `n_bonds`).
    bond_wrenches: Vec<BondWrench>,
    /// Indices of ruptured bonds in ascending bond order.
    failed_bonds: Vec<usize>,
    /// Residual audit accumulators per node.
    audit_force_ns: Vec<Vec3>,
    audit_moment_nms: Vec<Vec3>,
    /// Scratch buffers for Davis--Yin support redistribution.
    support_contacts: Vec<SupportContact>,
    support_bearings: Vec<BearingReference>,
    support_member_seen: Vec<bool>,
    support_workspace: SupportBalanceWorkspace,
}

impl BondEquilibriumWorkspace {
    /// Allocate an empty workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-size all scratch buffers for `cluster` and up to `max_support_contacts`
    /// so every subsequent warm [`CachedClusterEquilibrium::solve`] allocates 0 bytes.
    pub fn reserve_for(
        &mut self,
        cluster: &CachedClusterEquilibrium,
        max_support_contacts: usize,
    ) {
        let n_nodes = cluster.members.len();
        let n_bonds = cluster.bonds.len();
        let n_cyclic = cluster.cyclic_to_node.len();
        self.node_force_ns.reserve(n_nodes);
        self.node_moment_nms.reserve(n_nodes);
        self.orig_force_ns.reserve(n_nodes);
        self.orig_moment_nms.reserve(n_nodes);
        self.cyclic_rhs.reserve(n_cyclic);
        self.cyclic_sol.reserve(n_cyclic);
        self.bond_wrenches.reserve(n_bonds);
        self.failed_bonds.reserve(n_bonds);
        self.audit_force_ns.reserve(n_nodes);
        self.audit_moment_nms.reserve(n_nodes);
        self.support_contacts.reserve(max_support_contacts);
        self.support_bearings.reserve(n_nodes);
        self.support_member_seen.reserve(n_nodes);
        self.support_workspace
            .reserve(max_support_contacts, n_nodes);
    }

    /// Reconstructed bond wrenches and utilizations in input bond order.
    #[must_use]
    pub fn bond_wrenches(&self) -> &[BondWrench] {
        &self.bond_wrenches
    }

    /// Ruptured bond indices in deterministic ascending order.
    #[must_use]
    pub fn failed_bonds(&self) -> &[usize] {
        &self.failed_bonds
    }
}

impl CachedClusterEquilibrium {
    /// Validate a cluster bond graph, execute XOR degree-1 leaf peeling, shift
    /// cyclic stiffness centroids, and compute the cached minimum-degree
    /// $6\times 6$ block $LDL^T$ factorization.
    ///
    /// # Errors
    /// Returns [`BondEquilibriumError`] on invalid member/bond inputs, exceeded
    /// node/bond/fill budgets, disconnected or ill-conditioned cyclic graphs,
    /// or cooperative cancellation via `cx`.
    #[allow(clippy::too_many_lines)] // Single coherent validation, XOR peeling, centroid shift, and block LDL^T transaction.
    pub fn build(
        members: &[BondMember],
        bonds: &[BondEdge],
        config: BondEquilibriumConfig,
        cx: &Cx<'_>,
    ) -> Result<Self, BondEquilibriumError> {
        check_cancel(cx)?;
        validate_config(&config)?;

        let n_nodes = members.len();
        let n_bonds = bonds.len();
        if n_nodes == 0 {
            return Err(BondEquilibriumError::InvalidInput {
                what: "members",
                detail: "cluster must contain at least one member".to_string(),
            });
        }
        if n_nodes > config.max_nodes {
            return Err(BondEquilibriumError::BudgetExceeded {
                what: "nodes",
                requested: n_nodes,
                maximum: config.max_nodes,
            });
        }
        if n_bonds > config.max_bonds {
            return Err(BondEquilibriumError::BudgetExceeded {
                what: "bonds",
                requested: n_bonds,
                maximum: config.max_bonds,
            });
        }

        // Validate members and precompute per-member mean squared gyration radius.
        let mut member_rg_sq = Vec::with_capacity(n_nodes);
        for (i, m) in members.iter().enumerate() {
            if !m.center_m.is_finite() || !m.mass_kg.is_finite() || m.mass_kg <= 0.0 {
                return Err(BondEquilibriumError::InvalidInput {
                    what: "member",
                    detail: format!("member {i} has invalid center or non-positive mass"),
                });
            }
            for r in 0..3 {
                for c in 0..3 {
                    let v = m.inertia_kg_m2[r][c];
                    if !v.is_finite() {
                        return Err(BondEquilibriumError::InvalidInput {
                            what: "inertia_kg_m2",
                            detail: format!("member {i} inertia[{r}][{c}] is non-finite"),
                        });
                    }
                }
                if m.inertia_kg_m2[r][r] < -1e-12 {
                    return Err(BondEquilibriumError::InvalidInput {
                        what: "inertia_kg_m2",
                        detail: format!("member {i} has negative diagonal inertia"),
                    });
                }
            }
            member_rg_sq.push(m.mean_axis_rg_sq());
        }

        // Validate bonds, detect zero-strength bonds (excluded from stiffness
        // matrix so they fail immediately without creating zero rows!), and
        // build XOR peeling degree/edge accumulators.
        let ground_sentinel = n_nodes;
        let mut deg = vec![0usize; n_nodes + 1];
        let mut xor_edge = vec![0usize; n_nodes + 1];
        let mut bond_rate_cap_n = Vec::with_capacity(n_bonds);
        let mut bond_rg_sq = Vec::with_capacity(n_bonds);
        let mut zero_strength_bonds = Vec::new();
        let mut has_live_ground = false;

        // Track weighted joint centroid across all live bonds per member for `.6`.
        let mut bearing_w_sum = vec![0.0_f64; n_nodes];
        let mut bearing_pos_sum = vec![Vec3::ZERO; n_nodes];

        for (e_idx, bond) in bonds.iter().enumerate() {
            if bond.a >= n_nodes {
                return Err(BondEquilibriumError::InvalidInput {
                    what: "bond.a",
                    detail: format!("bond {e_idx} member a={} out of range 0..{n_nodes}", bond.a),
                });
            }
            if let Some(b_idx) = bond.b {
                if b_idx >= n_nodes {
                    return Err(BondEquilibriumError::InvalidInput {
                        what: "bond.b",
                        detail: format!("bond {e_idx} member b={b_idx} out of range 0..{n_nodes}"),
                    });
                }
                if b_idx == bond.a {
                    return Err(BondEquilibriumError::InvalidInput {
                        what: "bond",
                        detail: format!("bond {e_idx} is a self-loop on member {}", bond.a),
                    });
                }
            }
            if !bond.anchor_m.is_finite()
                || !bond.area_m2.is_finite()
                || bond.area_m2 < 0.0
                || !bond.strength.tensile_strength_pa.is_finite()
                || bond.strength.tensile_strength_pa < 0.0
                || !bond.strength.shear_to_tensile_ratio.is_finite()
                || bond.strength.shear_to_tensile_ratio <= 0.0
            {
                return Err(BondEquilibriumError::InvalidInput {
                    what: "bond",
                    detail: format!("bond {e_idx} has non-finite or invalid geometry/strength"),
                });
            }

            let rg2 = match bond.b {
                Some(b_idx) => member_rg_sq[bond.a].min(member_rg_sq[b_idx]),
                None => member_rg_sq[bond.a],
            };
            bond_rg_sq.push(rg2);

            let rate_cap = bond.rate_capacity_n();
            if !rate_cap.is_finite() {
                return Err(BondEquilibriumError::InvalidInput {
                    what: "bond_capacity",
                    detail: format!("bond {e_idx} rate capacity overflowed"),
                });
            }
            bond_rate_cap_n.push(rate_cap);

            if rate_cap <= 0.0 {
                zero_strength_bonds.push(e_idx);
                continue;
            }

            let u = bond.a;
            let v = match bond.b {
                Some(b_idx) => b_idx,
                None => {
                    has_live_ground = true;
                    ground_sentinel
                }
            };
            deg[u] += 1;
            xor_edge[u] ^= e_idx;
            deg[v] += 1;
            xor_edge[v] ^= e_idx;

            bearing_w_sum[u] += rate_cap;
            bearing_pos_sum[u] = bearing_pos_sum[u].add(bond.anchor_m.scale(rate_cap));
            if let Some(b_idx) = bond.b {
                bearing_w_sum[b_idx] += rate_cap;
                bearing_pos_sum[b_idx] = bearing_pos_sum[b_idx].add(bond.anchor_m.scale(rate_cap));
            }
        }

        let is_pinned = has_live_ground;
        let free_ref_node = if is_pinned { None } else { Some(n_nodes - 1) };
        let clamped_node = if is_pinned {
            ground_sentinel
        } else {
            n_nodes - 1
        };

        // 1. XOR-linked O(V + E) degree-1 leaf-peeling static condensation.
        let mut peel_queue = Vec::new();
        for node in 0..n_nodes {
            if node != clamped_node && deg[node] == 1 {
                peel_queue.push(node);
            }
        }
        let mut bond_is_cyclic = vec![false; n_bonds];
        for (e_idx, &cap) in bond_rate_cap_n.iter().enumerate() {
            bond_is_cyclic[e_idx] = cap > 0.0;
        }
        let mut peeled_tips = Vec::new();
        let mut q_head = 0usize;
        while q_head < peel_queue.len() {
            let node = peel_queue[q_head];
            q_head += 1;
            if node == clamped_node || deg[node] != 1 {
                continue;
            }
            let e_idx = xor_edge[node];
            let bond = bonds[e_idx];
            let (parent_node, parent_opt, orientation_sign) = if bond.a == node {
                match bond.b {
                    Some(b_idx) => (b_idx, Some(b_idx), 1.0),
                    None => (ground_sentinel, None, 1.0),
                }
            } else {
                (bond.a, Some(bond.a), -1.0)
            };

            bond_is_cyclic[e_idx] = false;
            deg[node] = 0;
            xor_edge[node] = 0;
            deg[parent_node] -= 1;
            xor_edge[parent_node] ^= e_idx;

            peeled_tips.push(PeeledTip {
                node,
                bond_idx: e_idx,
                parent: parent_opt,
                orientation_sign,
            });

            if parent_node != clamped_node && deg[parent_node] == 1 {
                peel_queue.push(parent_node);
            }
        }

        // Verify connectivity: any non-clamped node with `deg == 0` that was NOT
        // peeled is isolated (zero incident live bonds) — disconnected network!
        let mut was_peeled = vec![false; n_nodes];
        for tip in &peeled_tips {
            was_peeled[tip.node] = true;
        }
        for node in 0..n_nodes {
            if node != clamped_node && !was_peeled[node] && deg[node] == 0 {
                return Err(BondEquilibriumError::IllConditionedNetwork {
                    node: Some(node),
                    detail: format!(
                        "member {node} is disconnected from all live bonds/supports"
                    ),
                });
            }
        }

        // Map remaining cyclic nodes (`deg[node] > 0 && node != clamped_node`).
        let mut node_to_cyclic = vec![u32::MAX; n_nodes];
        let mut cyclic_to_node = Vec::new();
        for node in 0..n_nodes {
            if node != clamped_node && deg[node] > 0 {
                node_to_cyclic[node] = cyclic_to_node.len() as u32;
                cyclic_to_node.push(node);
            }
        }
        let n_cyclic = cyclic_to_node.len();

        // 2. Stiffness-centroid moment shifting for every cyclic node.
        let mut ref_pos_m: Vec<Vec3> = members.iter().map(|m| m.center_m).collect();
        let mut cyclic_w_sum = vec![0.0_f64; n_cyclic];
        let mut cyclic_pos_sum = vec![Vec3::ZERO; n_cyclic];
        for (e_idx, bond) in bonds.iter().enumerate() {
            if !bond_is_cyclic[e_idx] {
                continue;
            }
            let k = bond_rate_cap_n[e_idx];
            let ca = node_to_cyclic[bond.a];
            if ca != u32::MAX {
                let ci = ca as usize;
                cyclic_w_sum[ci] += k;
                cyclic_pos_sum[ci] = cyclic_pos_sum[ci].add(bond.anchor_m.scale(k));
            }
            if let Some(b_idx) = bond.b {
                let cb = node_to_cyclic[b_idx];
                if cb != u32::MAX {
                    let ci = cb as usize;
                    cyclic_w_sum[ci] += k;
                    cyclic_pos_sum[ci] = cyclic_pos_sum[ci].add(bond.anchor_m.scale(k));
                }
            }
        }
        for ci in 0..n_cyclic {
            if cyclic_w_sum[ci] > 0.0 {
                ref_pos_m[cyclic_to_node[ci]] = cyclic_pos_sum[ci].scale(1.0 / cyclic_w_sum[ci]);
            }
        }

        let mut bearing_centroid_m = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            if bearing_w_sum[i] > 0.0 {
                bearing_centroid_m.push(bearing_pos_sum[i].scale(1.0 / bearing_w_sum[i]));
            } else {
                bearing_centroid_m.push(members[i].center_m);
            }
        }

        // 3. Assemble cyclic block stiffness matrix (`Vec<BTreeMap<u32, Block6>>`,
        //    strictly deterministic, zero HashMap) and factor via minimum-degree
        //    6x6 block LDL^T.
        let mut diag_blocks = vec![Block6::ZERO; n_cyclic];
        let mut off_blocks: Vec<BTreeMap<u32, Block6>> = vec![BTreeMap::new(); n_cyclic];

        for (e_idx, bond) in bonds.iter().enumerate() {
            if !bond_is_cyclic[e_idx] {
                continue;
            }
            let k = bond_rate_cap_n[e_idx];
            let k_ang = k * bond_rg_sq[e_idx];
            let ca = node_to_cyclic[bond.a];
            let cb = bond.b.map_or(u32::MAX, |b_idx| node_to_cyclic[b_idx]);

            let b_a = if ca != u32::MAX {
                let r_a = bond.anchor_m.sub(ref_pos_m[bond.a]);
                Some(Block6::screw_arm(r_a))
            } else {
                None
            };
            let b_b = if cb != u32::MAX {
                let b_idx = bond.b.unwrap_or(0);
                let r_b = bond.anchor_m.sub(ref_pos_m[b_idx]);
                Some(Block6::screw_arm(r_b))
            } else {
                None
            };

            if let Some(ba) = &b_a {
                let daa = Block6::bt_diag_b(ba, ba, k, k_ang);
                diag_blocks[ca as usize].add_assign(&daa);
            }
            if let Some(bb) = &b_b {
                let dbb = Block6::bt_diag_b(bb, bb, k, k_ang);
                diag_blocks[cb as usize].add_assign(&dbb);
            }
            if let (Some(ba), Some(bb)) = (&b_a, &b_b) {
                // Off-diagonal block `A_{ab} = -B_a^T K_e B_b`, `A_{ba} = A_{ab}^T`.
                let kab = Block6::bt_diag_b(ba, bb, -k, -k_ang);
                let kba = kab.transpose();
                off_blocks[ca as usize]
                    .entry(cb)
                    .and_modify(|blk| blk.add_assign(&kab))
                    .or_insert(kab);
                off_blocks[cb as usize]
                    .entry(ca)
                    .and_modify(|blk| blk.add_assign(&kba))
                    .or_insert(kba);
            }
        }

        let (factor_rows, factor_links) = factor_minimum_degree_block_ldlt(
            &mut diag_blocks,
            &mut off_blocks,
            &cyclic_to_node,
            &config,
            cx,
        )?;

        let group_inertia = compute_group_inertia_cache(members);

        Ok(Self {
            config,
            members: members.to_vec(),
            bonds: bonds.to_vec(),
            bond_rate_cap_n,
            bond_rg_sq,
            bond_is_cyclic,
            zero_strength_bonds,
            is_pinned,
            free_ref_node,
            peeled_tips,
            node_to_cyclic,
            cyclic_to_node,
            ref_pos_m,
            bearing_centroid_m,
            factor_rows,
            factor_links,
            group_inertia,
        })
    }

    /// Number of members in the cluster.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.members.len()
    }

    /// Number of bonds in the cluster.
    #[must_use]
    pub fn bond_count(&self) -> usize {
        self.bonds.len()
    }

    /// Number of degree-1 nodes statically condensed via XOR leaf peeling.
    #[must_use]
    pub fn peeled_node_count(&self) -> usize {
        self.peeled_tips.len()
    }

    /// Number of cyclic nodes in the cached $6\times 6$ block $LDL^T$ core.
    #[must_use]
    pub fn cyclic_node_count(&self) -> usize {
        self.cyclic_to_node.len()
    }

    /// Number of off-diagonal fill links in the cached block factor.
    #[must_use]
    pub fn factor_link_count(&self) -> usize {
        self.factor_links.len()
    }

    /// Whether the cluster has at least one live bond to static ground.
    #[must_use]
    pub const fn is_pinned(&self) -> bool {
        self.is_pinned
    }

    /// Solve internal 6-DOF bond wrenches and combined-stress rupture criteria
    /// for one substep using the cached factorization.
    ///
    /// When `workspace` has been warmed (or pre-sized with
    /// [`BondEquilibriumWorkspace::reserve_for`]), this method performs **zero
    /// heap allocations**.
    ///
    /// # Errors
    /// Returns [`BondEquilibriumError`] on invalid `dt_s`, non-finite loads,
    /// invalid support-contact member indices, support-balance failures, or
    /// cooperative cancellation via `cx`.
    #[allow(clippy::too_many_lines)] // Single coherent support-balance, D'Alembert relief, peel, LDL^T backsolve, rupture, and residual audit transaction.
    pub fn solve(
        &self,
        load: &ClusterStepLoad<'_>,
        workspace: &mut BondEquilibriumWorkspace,
        cx: &Cx<'_>,
    ) -> Result<BondEquilibriumReceipt, BondEquilibriumError> {
        check_cancel(cx)?;
        let n_nodes = self.members.len();
        let n_bonds = self.bonds.len();
        let n_cyclic = self.cyclic_to_node.len();

        if !load.dt_s.is_finite() || load.dt_s <= 0.0 {
            return Err(BondEquilibriumError::InvalidInput {
                what: "dt_s",
                detail: format!("dt_s must be finite and > 0, got {}", load.dt_s),
            });
        }
        if !load.gravity_body_mps2.is_finite() || !load.angular_velocity_body_radps.is_finite() {
            return Err(BondEquilibriumError::InvalidInput {
                what: "kinematics",
                detail: "gravity_body_mps2 and angular_velocity_body_radps must be finite"
                    .to_string(),
            });
        }
        if !load.member_loads.is_empty() && load.member_loads.len() != n_nodes {
            return Err(BondEquilibriumError::InvalidInput {
                what: "member_loads",
                detail: format!(
                    "member_loads length {} must be 0 or node_count ({n_nodes})",
                    load.member_loads.len()
                ),
            });
        }
        for (i, ml) in load.member_loads.iter().enumerate() {
            if !ml.contact_impulse_ns.is_finite() || !ml.contact_moment_nms.is_finite() {
                return Err(BondEquilibriumError::InvalidInput {
                    what: "member_loads",
                    detail: format!("member_loads[{i}] contains non-finite values"),
                });
            }
        }
        for (idx, sc) in load.support_contacts.iter().enumerate() {
            if sc.member >= n_nodes {
                return Err(BondEquilibriumError::InvalidInput {
                    what: "support_contacts",
                    detail: format!(
                        "support_contacts[{idx}].member={} out of range 0..{n_nodes}",
                        sc.member
                    ),
                });
            }
        }

        // Resize reusable workspace buffers (0 heap allocations on warm steps).
        workspace.node_force_ns.clear();
        workspace.node_force_ns.resize(n_nodes, Vec3::ZERO);
        workspace.node_moment_nms.clear();
        workspace.node_moment_nms.resize(n_nodes, Vec3::ZERO);
        workspace.orig_force_ns.clear();
        workspace.orig_force_ns.resize(n_nodes, Vec3::ZERO);
        workspace.orig_moment_nms.clear();
        workspace.orig_moment_nms.resize(n_nodes, Vec3::ZERO);
        workspace.cyclic_rhs.clear();
        workspace.cyclic_rhs.resize(n_cyclic, [0.0; 6]);
        workspace.cyclic_sol.clear();
        workspace.cyclic_sol.resize(n_cyclic, [0.0; 6]);
        workspace.bond_wrenches.clear();
        workspace
            .bond_wrenches
            .resize(n_bonds, BondWrench::default());
        workspace.failed_bonds.clear();

        // 1. Optional multi-bearing Davis--Yin support redistribution (`.6`).
        let support_receipt = if !load.support_contacts.is_empty() {
            workspace.support_contacts.clear();
            workspace.support_bearings.clear();
            workspace.support_member_seen.clear();
            workspace.support_member_seen.resize(n_nodes, false);

            for sc in load.support_contacts {
                if !workspace.support_member_seen[sc.member] {
                    workspace.support_member_seen[sc.member] = true;
                    let c = self.bearing_centroid_m[sc.member];
                    workspace.support_bearings.push(BearingReference::at_centroid(
                        sc.member,
                        GeomPoint3::new(c.x, c.y, c.z),
                    ));
                }
                workspace.support_contacts.push(SupportContact {
                    bearing: sc.member,
                    point_m: GeomPoint3::new(sc.point_m.x, sc.point_m.y, sc.point_m.z),
                    normal: GeomVec3::new(sc.normal.x, sc.normal.y, sc.normal.z),
                    friction_mu: sc.friction_mu,
                    impulse_ns: GeomVec3::new(sc.impulse_ns.x, sc.impulse_ns.y, sc.impulse_ns.z),
                });
            }

            let receipt = balance_supports(
                &workspace.support_contacts,
                &workspace.support_bearings,
                &self.config.support_balance,
                &mut workspace.support_workspace,
                cx,
            )
            .map_err(BondEquilibriumError::SupportBalance)?;

            let balanced = workspace.support_workspace.balanced_impulses_ns();
            for (sc, &imp_g) in load.support_contacts.iter().zip(balanced.iter()) {
                let imp = Vec3::new(imp_g.x, imp_g.y, imp_g.z);
                let r = sc.point_m.sub(self.members[sc.member].center_m);
                workspace.node_force_ns[sc.member] = workspace.node_force_ns[sc.member].add(imp);
                workspace.node_moment_nms[sc.member] =
                    workspace.node_moment_nms[sc.member].add(r.cross(imp));
            }
            Some(receipt)
        } else {
            None
        };

        // Add non-support member external contact impulses.
        for (i, ml) in load.member_loads.iter().enumerate() {
            workspace.node_force_ns[i] = workspace.node_force_ns[i].add(ml.contact_impulse_ns);
            workspace.node_moment_nms[i] = workspace.node_moment_nms[i].add(ml.contact_moment_nms);
        }

        // 2. Apply gravity (pinned) or exact D'Alembert + Euler gyroscopic +
        //    centrifugal inertial relief (free).
        let dt = load.dt_s;
        if self.is_pinned {
            for (i, m) in self.members.iter().enumerate() {
                let grav_imp = load.gravity_body_mps2.scale(m.mass_kg * dt);
                workspace.node_force_ns[i] = workspace.node_force_ns[i].add(grav_imp);
            }
        } else {
            let omega = load.angular_velocity_body_radps;
            let com = self.group_inertia.group_com_m;

            let mut j_tot = Vec3::ZERO;
            let mut m_tot = Vec3::ZERO;
            for (i, m) in self.members.iter().enumerate() {
                let r_i = m.center_m.sub(com);
                let j_i = workspace.node_force_ns[i];
                let tau_i = workspace.node_moment_nms[i];
                j_tot = j_tot.add(j_i);
                m_tot = m_tot.add(tau_i).add(r_i.cross(j_i));
            }

            let i_group_omega = mat3_mul_vec(&self.group_inertia.group_inertia_kg_m2, omega);
            let euler_gyro_group = omega.cross(i_group_omega).scale(dt);
            let dv_accel = j_tot.scale(1.0 / self.group_inertia.total_mass_kg);
            let domega = mat3_mul_vec(
                &self.group_inertia.group_inv_inertia,
                m_tot.sub(euler_gyro_group),
            );

            for (i, m) in self.members.iter().enumerate() {
                let r_i = m.center_m.sub(com);
                let centripetal = omega.cross(omega.cross(r_i)).scale(dt);
                let lin_inertia = dv_accel.add(domega.cross(r_i)).add(centripetal).scale(m.mass_kg);
                workspace.node_force_ns[i] = workspace.node_force_ns[i].sub(lin_inertia);

                let i_domega = mat3_mul_vec(&m.inertia_kg_m2, domega);
                let i_omega = mat3_mul_vec(&m.inertia_kg_m2, omega);
                let ang_inertia = i_domega.add(omega.cross(i_omega).scale(dt));
                workspace.node_moment_nms[i] = workspace.node_moment_nms[i].sub(ang_inertia);
            }
        }

        // Snapshot post-relief nodal loads for exact residual auditing.
        workspace
            .orig_force_ns
            .copy_from_slice(&workspace.node_force_ns);
        workspace
            .orig_moment_nms
            .copy_from_slice(&workspace.node_moment_nms);

        // 3. Static condensation along XOR-peeled tips (leaves -> parents).
        for tip in &self.peeled_tips {
            let f_node = workspace.node_force_ns[tip.node];
            let m_node = workspace.node_moment_nms[tip.node];
            let bond = self.bonds[tip.bond_idx];
            let f_cap = self.bond_rate_cap_n[tip.bond_idx] * dt;
            let c_i = self.members[tip.node].center_m;

            // Physical wrench transmitted across bond `e = (a, b)` from `a` to `b`
            // referenced at `bond.anchor_m`:
            //   sign = +1 if node == a, -1 if node == b.
            let m_at_anchor = m_node.add(c_i.sub(bond.anchor_m).cross(f_node));
            let f_bond = f_node.scale(tip.orientation_sign);
            let m_bond = m_at_anchor.scale(tip.orientation_sign);
            let inv_cap = 1.0 / f_cap;
            let f_hat = f_bond.scale(inv_cap);
            let m_hat = m_bond.scale(inv_cap);

            workspace.bond_wrenches[tip.bond_idx] =
                self.evaluate_bond_rupture(tip.bond_idx, f_bond, m_bond, f_hat, m_hat);

            if let Some(parent) = tip.parent {
                let c_j = self.members[parent].center_m;
                workspace.node_force_ns[parent] = workspace.node_force_ns[parent].add(f_node);
                workspace.node_moment_nms[parent] = workspace.node_moment_nms[parent]
                    .add(m_node)
                    .add(c_i.sub(c_j).cross(f_node));
            }
        }

        // 4. Solve cyclic core via cached block LDL^T (shift moments from
        //    member COM to stiffness centroid `ref_pos_m[node]`).
        if n_cyclic > 0 {
            for ci in 0..n_cyclic {
                let node = self.cyclic_to_node[ci];
                let f_i = workspace.node_force_ns[node];
                let m_i = workspace.node_moment_nms[node];
                let shift = self.members[node].center_m.sub(self.ref_pos_m[node]);
                let m_ref = m_i.add(shift.cross(f_i));
                workspace.cyclic_rhs[ci] = [f_i.x, f_i.y, f_i.z, m_ref.x, m_ref.y, m_ref.z];
            }

            // Forward elimination: `b_j -= W_{pj}^T b_p`.
            for row in &self.factor_rows {
                let bp = workspace.cyclic_rhs[row.cyclic_node];
                for link in &self.factor_links[row.link_start..row.link_end] {
                    let delta = link.weight.mul_transpose_vec(bp);
                    let dst = &mut workspace.cyclic_rhs[link.neighbor];
                    for k in 0..6 {
                        dst[k] -= delta[k];
                    }
                }
            }

            // Diagonal inverse solve: `u_p = D_{pp}^{-1} b_p`.
            for row in &self.factor_rows {
                workspace.cyclic_sol[row.cyclic_node] =
                    row.inv_diag.mul_vec(workspace.cyclic_rhs[row.cyclic_node]);
            }

            // Backward substitution: `u_p -= W_{pj} u_j`.
            for row in self.factor_rows.iter().rev() {
                let mut up = workspace.cyclic_sol[row.cyclic_node];
                for link in &self.factor_links[row.link_start..row.link_end] {
                    let delta = link.weight.mul_vec(workspace.cyclic_sol[link.neighbor]);
                    for k in 0..6 {
                        up[k] -= delta[k];
                    }
                }
                workspace.cyclic_sol[row.cyclic_node] = up;
            }

            // Reconstruct cyclic bond wrenches WITHOUT double-normalizing by `k_tilde`:
            // Since the cached matrix uses `k_tilde_e`, `B_a u_a - B_b u_b` scaled by
            // `1 / dt` is already `(f_hat, m_hat)` directly!
            let inv_dt = 1.0 / dt;
            for e_idx in 0..n_bonds {
                if !self.bond_is_cyclic[e_idx] {
                    continue;
                }
                let bond = self.bonds[e_idx];
                let ca = self.node_to_cyclic[bond.a];
                let cb = bond.b.map_or(u32::MAX, |b_idx| self.node_to_cyclic[b_idx]);

                let disp_a = if ca != u32::MAX {
                    let r_a = bond.anchor_m.sub(self.ref_pos_m[bond.a]);
                    Block6::screw_arm(r_a).mul_vec(workspace.cyclic_sol[ca as usize])
                } else {
                    [0.0; 6]
                };
                let disp_b = if cb != u32::MAX {
                    let b_idx = bond.b.unwrap_or(0);
                    let r_b = bond.anchor_m.sub(self.ref_pos_m[b_idx]);
                    Block6::screw_arm(r_b).mul_vec(workspace.cyclic_sol[cb as usize])
                } else {
                    [0.0; 6]
                };

                let rg2 = self.bond_rg_sq[e_idx];
                let jump_lin = Vec3::new(
                    disp_a[0] - disp_b[0],
                    disp_a[1] - disp_b[1],
                    disp_a[2] - disp_b[2],
                );
                let jump_ang = Vec3::new(
                    (disp_a[3] - disp_b[3]) * rg2,
                    (disp_a[4] - disp_b[4]) * rg2,
                    (disp_a[5] - disp_b[5]) * rg2,
                );

                let k_tilde = self.bond_rate_cap_n[e_idx];
                let f_bond = jump_lin.scale(k_tilde);
                let m_bond = jump_ang.scale(k_tilde);
                let f_hat = jump_lin.scale(inv_dt);
                let m_hat = jump_ang.scale(inv_dt);

                workspace.bond_wrenches[e_idx] =
                    self.evaluate_bond_rupture(e_idx, f_bond, m_bond, f_hat, m_hat);
            }
        }

        // 5. Mark zero-strength bonds as immediately ruptured.
        for &e_idx in &self.zero_strength_bonds {
            workspace.bond_wrenches[e_idx] = BondWrench {
                force_impulse_ns: Vec3::ZERO,
                moment_impulse_nms: Vec3::ZERO,
                normalized_force: Vec3::ZERO,
                normalized_moment: Vec3::ZERO,
                axial_compression_ratio: 0.0,
                bending_tension_ratio: 0.0,
                net_tensile_demand: f64::INFINITY,
                shear_demand: 0.0,
                utilization: f64::INFINITY,
                ruptured: true,
            };
        }

        // Collect failed bonds in ascending index order and track max utilization.
        let mut max_utilization = 0.0_f64;
        for (e_idx, bw) in workspace.bond_wrenches.iter().enumerate() {
            if bw.utilization > max_utilization {
                max_utilization = bw.utilization;
            }
            if bw.ruptured {
                workspace.failed_bonds.push(e_idx);
            }
        }

        // 6. Audit exact nodal force and moment balance across all nodes.
        let (max_nodal_force_residual_ns, max_nodal_moment_residual_nms) =
            self.compute_nodal_balance_residuals(workspace);

        Ok(BondEquilibriumReceipt {
            version: BOND_EQUILIBRIUM_RECEIPT_VERSION,
            authority: NumericalKind::Estimate,
            is_pinned: self.is_pinned,
            node_count: n_nodes,
            bond_count: n_bonds,
            peeled_node_count: self.peeled_tips.len(),
            cyclic_node_count: n_cyclic,
            factor_link_count: self.factor_links.len(),
            max_utilization,
            failed_bond_count: workspace.failed_bonds.len(),
            max_nodal_force_residual_ns,
            max_nodal_moment_residual_nms,
            support_balance: support_receipt,
        })
    }

    fn evaluate_bond_rupture(
        &self,
        bond_idx: usize,
        f_bond: Vec3,
        m_bond: Vec3,
        f_hat: Vec3,
        m_hat: Vec3,
    ) -> BondWrench {
        let bond = self.bonds[bond_idx];
        let ma = &self.members[bond.a];
        let mb = bond.b.map(|idx| &self.members[idx]);

        let axis_vec = match mb {
            Some(b_mem) => b_mem.center_m.sub(ma.center_m),
            None => bond.anchor_m.sub(ma.center_m),
        };
        let axis_len = det::sqrt(axis_vec.norm_squared());
        let has_axis = axis_len > 1e-12;
        let unit_n = if has_axis {
            axis_vec.scale(1.0 / axis_len)
        } else {
            Vec3::ZERO
        };

        let c = if has_axis { f_hat.dot(unit_n) } else { 0.0 };

        let (f_bend, f_shear_unscaled) = if has_axis {
            let g = m_hat.cross(unit_n);
            let g_norm = det::sqrt(g.norm_squared());
            let f_bend = if g_norm > 0.0 {
                let unit_u = g.scale(1.0 / g_norm);
                let h_a = ma.section_depth_along(unit_u);
                let h_min_mem = match mb {
                    Some(b_mem) => h_a.min(b_mem.section_depth_along(unit_u)),
                    None => h_a,
                };
                let h = h_min_mem.max(self.config.min_section_depth_m);
                (6.0 * g_norm) / h
            } else {
                0.0
            };

            let f_trans = f_hat.sub(unit_n.scale(c));
            let tau_twist = m_hat.dot(unit_n);
            let rg_polar_a = ma.polar_rg_sq_about(unit_n);
            let rg_polar_min = match mb {
                Some(b_mem) => rg_polar_a.min(b_mem.polar_rg_sq_about(unit_n)),
                None => rg_polar_a,
            };
            let rg_polar_sq = rg_polar_min.max(self.config.min_polar_rg_sq_m2);
            let shear_sq = f_trans.norm_squared() + (2.0 * tau_twist * tau_twist) / rg_polar_sq;
            (f_bend, det::sqrt(shear_sq.max(0.0)))
        } else {
            // Zero-axis coincident pin: bend against isotropic section depth and
            // treat full `f_hat` as shear/tension without dividing by zero axis.
            let m_norm = det::sqrt(m_hat.norm_squared());
            let rg2 = self.bond_rg_sq[bond_idx];
            // For a uniform cube/sphere, h = sqrt(12 * rg^2) = 2 * sqrt(3) * rg.
            let h = det::sqrt((12.0 * rg2).max(0.0)).max(self.config.min_section_depth_m);
            let f_bend = if m_norm > 0.0 {
                (6.0 * m_norm) / h
            } else {
                0.0
            };
            let f_shear = det::sqrt(f_hat.norm_squared().max(0.0));
            (f_bend, f_shear)
        };

        let f_tens = (f_bend - c).max(0.0);
        let beta = bond.strength.shear_to_tensile_ratio;
        let shear_demand = f_shear_unscaled / beta;
        let utilization = det::sqrt(f_tens * f_tens + shear_demand * shear_demand);

        BondWrench {
            force_impulse_ns: f_bond,
            moment_impulse_nms: m_bond,
            normalized_force: f_hat,
            normalized_moment: m_hat,
            axial_compression_ratio: c,
            bending_tension_ratio: f_bend,
            net_tensile_demand: f_tens,
            shear_demand,
            utilization,
            ruptured: utilization >= 1.0,
        }
    }

    fn compute_nodal_balance_residuals(&self, workspace: &mut BondEquilibriumWorkspace) -> (f64, f64) {
        let n_nodes = self.members.len();
        workspace.audit_force_ns.clear();
        workspace.audit_force_ns.resize(n_nodes, Vec3::ZERO);
        workspace.audit_moment_nms.clear();
        workspace.audit_moment_nms.resize(n_nodes, Vec3::ZERO);

        // Sum bond reactions transferred to each member COM:
        //   On `a`: internal bond transmits `(+F_e, +M_e)` at `anchor_m` from `a` to `b`,
        //           so `a` resists `+F_e` and `+M_e + (anchor_m - center_a) x F_e`.
        //   On `b`: opposite sign `(-F_e, -M_e - (anchor_m - center_b) x F_e)`.
        for (e_idx, bond) in self.bonds.iter().enumerate() {
            if self.bond_rate_cap_n[e_idx] <= 0.0 {
                continue;
            }
            let bw = workspace.bond_wrenches[e_idx];
            let f_e = bw.force_impulse_ns;
            let m_e = bw.moment_impulse_nms;

            let ra = bond.anchor_m.sub(self.members[bond.a].center_m);
            workspace.audit_force_ns[bond.a] = workspace.audit_force_ns[bond.a].add(f_e);
            workspace.audit_moment_nms[bond.a] = workspace.audit_moment_nms[bond.a]
                .add(m_e)
                .add(ra.cross(f_e));

            if let Some(b_idx) = bond.b {
                let rb = bond.anchor_m.sub(self.members[b_idx].center_m);
                workspace.audit_force_ns[b_idx] = workspace.audit_force_ns[b_idx].sub(f_e);
                workspace.audit_moment_nms[b_idx] = workspace.audit_moment_nms[b_idx]
                    .sub(m_e)
                    .sub(rb.cross(f_e));
            }
        }

        let mut max_f = 0.0_f64;
        let mut max_m = 0.0_f64;
        for i in 0..n_nodes {
            // For a free cluster, even the fixed reference node `free_ref_node`
            // must balance identically because D'Alembert loads are in exact
            // 6-DOF self-equilibrium!
            let _ = self.free_ref_node;
            let rf = det::sqrt(
                workspace.audit_force_ns[i]
                    .sub(workspace.orig_force_ns[i])
                    .norm_squared(),
            );
            let rm = det::sqrt(
                workspace.audit_moment_nms[i]
                    .sub(workspace.orig_moment_nms[i])
                    .norm_squared(),
            );
            if rf > max_f {
                max_f = rf;
            }
            if rm > max_m {
                max_m = rm;
            }
        }
        (max_f, max_m)
    }
}

fn factor_minimum_degree_block_ldlt(
    diag_blocks: &mut [Block6],
    off_blocks: &mut [BTreeMap<u32, Block6>],
    cyclic_to_node: &[usize],
    config: &BondEquilibriumConfig,
    cx: &Cx<'_>,
) -> Result<(Vec<FactorRow>, Vec<FactorLink>), BondEquilibriumError> {
    let n_cyclic = diag_blocks.len();
    let mut eliminated = vec![false; n_cyclic];
    let mut heap: BinaryHeap<Reverse<(usize, u32)>> = BinaryHeap::with_capacity(n_cyclic);
    for (ci, adj) in off_blocks.iter().enumerate() {
        heap.push(Reverse((adj.len(), ci as u32)));
    }

    let mut rows = Vec::with_capacity(n_cyclic);
    let mut links = Vec::new();
    let mut active_neighbors: Vec<(usize, Block6)> = Vec::new();
    let mut step = 0usize;

    while let Some(Reverse((recorded_deg, p_u32))) = heap.pop() {
        let p = p_u32 as usize;
        if eliminated[p] {
            continue;
        }
        let actual_deg = off_blocks[p].len();
        if actual_deg != recorded_deg {
            heap.push(Reverse((actual_deg, p_u32)));
            continue;
        }
        if step % CANCEL_POLL_STRIDE == 0 {
            check_cancel(cx)?;
        }
        step += 1;

        eliminated[p] = true;
        diag_blocks[p].symmetrize();
        let inv_diag = diag_blocks[p]
            .invert_spd_with_zero_angular_projection(config.pivot_rel_tol)
            .ok_or_else(|| BondEquilibriumError::IllConditionedNetwork {
                node: Some(cyclic_to_node[p]),
                detail: format!(
                    "singular or non-SPD 6x6 stiffness pivot on member {}",
                    cyclic_to_node[p]
                ),
            })?;

        active_neighbors.clear();
        let row_map = core::mem::take(&mut off_blocks[p]);
        for (nbr_u32, a_pj) in row_map {
            let nbr = nbr_u32 as usize;
            if !eliminated[nbr] {
                active_neighbors.push((nbr, a_pj));
                off_blocks[nbr].remove(&p_u32);
            }
        }

        let link_start = links.len();
        if link_start.saturating_add(active_neighbors.len()) > config.max_fill_links {
            return Err(BondEquilibriumError::BudgetExceeded {
                what: "factor_fill_links",
                requested: link_start.saturating_add(active_neighbors.len()),
                maximum: config.max_fill_links,
            });
        }

        // Compute `W_{pj} = D_{pp}^{-1} A_{pj}` and record factor links.
        for &(nbr, ref a_pj) in &active_neighbors {
            let w_pj = inv_diag.mul_mat(a_pj);
            links.push(FactorLink {
                neighbor: nbr,
                weight: w_pj,
            });
        }
        let link_end = links.len();
        rows.push(FactorRow {
            cyclic_node: p,
            inv_diag,
            link_start,
            link_end,
        });

        // Apply symmetric Schur complement `A_{jk} -= A_{jp} * W_{pk}` for all
        // active neighbor pairs `(j, k)`.
        let d = active_neighbors.len();
        for a in 0..d {
            let (j, ref a_pj) = active_neighbors[a];
            let a_jp = a_pj.transpose();
            let w_pj = links[link_start + a].weight;

            let diag_update = a_jp.mul_mat(&w_pj);
            diag_blocks[j].sub_assign(&diag_update);
            diag_blocks[j].symmetrize();

            for b in (a + 1)..d {
                let (k, _) = active_neighbors[b];
                let w_pk = links[link_start + b].weight;
                let off_update = a_jp.mul_mat(&w_pk);
                let off_update_t = off_update.transpose();

                let j_u32 = j as u32;
                let k_u32 = k as u32;
                let neg_jk = negate_block6(&off_update);
                let neg_kj = negate_block6(&off_update_t);

                off_blocks[j]
                    .entry(k_u32)
                    .and_modify(|blk| blk.sub_assign(&off_update))
                    .or_insert(neg_jk);
                off_blocks[k]
                    .entry(j_u32)
                    .and_modify(|blk| blk.sub_assign(&off_update_t))
                    .or_insert(neg_kj);
            }
        }

        // Push updated degrees of affected neighbors onto the deterministic heap.
        for &(nbr, _) in &active_neighbors {
            heap.push(Reverse((off_blocks[nbr].len(), nbr as u32)));
        }
    }

    Ok((rows, links))
}

fn compute_group_inertia_cache(members: &[BondMember]) -> GroupInertiaCache {
    let mut total_mass = 0.0_f64;
    let mut weighted_pos = Vec3::ZERO;
    for m in members {
        total_mass += m.mass_kg;
        weighted_pos = weighted_pos.add(m.center_m.scale(m.mass_kg));
    }
    let com = weighted_pos.scale(1.0 / total_mass);

    let mut ig = [[0.0_f64; 3]; 3];
    for m in members {
        let r = m.center_m.sub(com);
        let r2 = r.norm_squared();
        let rv = [r.x, r.y, r.z];
        for row in 0..3 {
            for col in 0..3 {
                let shift = if row == col {
                    m.mass_kg * (r2 - rv[row] * rv[col])
                } else {
                    -m.mass_kg * rv[row] * rv[col]
                };
                ig[row][col] += m.inertia_kg_m2[row][col] + shift;
            }
        }
    }
    // Symmetrize exactly.
    for row in 0..3 {
        for col in (row + 1)..3 {
            let avg = 0.5 * (ig[row][col] + ig[col][row]);
            ig[row][col] = avg;
            ig[col][row] = avg;
        }
    }

    let group_inv_inertia = symmetric_3x3_pseudoinverse(&ig);
    GroupInertiaCache {
        total_mass_kg: total_mass,
        group_com_m: com,
        group_inertia_kg_m2: ig,
        group_inv_inertia,
    }
}

/// Deterministic Jacobi eigendecomposition + spectral pseudoinverse of a
/// symmetric 3x3 inertia tensor, skipping zero/near-zero principal axes
/// (cleanly handles collinear point-line clusters without dividing by zero).
fn symmetric_3x3_pseudoinverse(mat: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut a = *mat;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _sweep in 0..32 {
        let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
        let mut max_off = 0.0_f64;
        for (p, q) in pairs {
            let apq = a[p][q];
            if apq.abs() > max_off {
                max_off = apq.abs();
            }
            if apq.abs() <= 1e-30 {
                continue;
            }
            let diff = a[q][q] - a[p][p];
            let t = if diff.abs() <= 1e-30 {
                if apq >= 0.0 { 1.0 } else { -1.0 }
            } else {
                let phi = diff / (2.0 * apq);
                let sign_phi = if phi >= 0.0 { 1.0 } else { -1.0 };
                sign_phi / (phi.abs() + det::sqrt(1.0 + phi * phi))
            };
            let c = 1.0 / det::sqrt(1.0 + t * t);
            let s = t * c;

            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            for r in 0..3 {
                if r != p && r != q {
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
            }
            for row in &mut v {
                let vrp = row[p];
                let vrq = row[q];
                row[p] = c * vrp - s * vrq;
                row[q] = s * vrp + c * vrq;
            }
        }
        if max_off <= 1e-15 * (a[0][0].abs() + a[1][1].abs() + a[2][2].abs()).max(1e-30) {
            break;
        }
    }

    let max_eig = a[0][0].abs().max(a[1][1].abs()).max(a[2][2].abs());
    if max_eig <= 1e-30 {
        return [[0.0; 3]; 3];
    }
    let tol = 1e-12 * max_eig;
    let inv_eigs = [
        if a[0][0] > tol { 1.0 / a[0][0] } else { 0.0 },
        if a[1][1] > tol { 1.0 / a[1][1] } else { 0.0 },
        if a[2][2] > tol { 1.0 / a[2][2] } else { 0.0 },
    ];

    let mut inv = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            inv[r][c] = inv_eigs[0] * v[r][0] * v[c][0]
                + inv_eigs[1] * v[r][1] * v[c][1]
                + inv_eigs[2] * v[r][2] * v[c][2];
        }
    }
    inv
}

fn validate_config(config: &BondEquilibriumConfig) -> Result<(), BondEquilibriumError> {
    if config.max_nodes == 0 || config.max_nodes > HARD_MAX_CLUSTER_NODES {
        return Err(BondEquilibriumError::InvalidInput {
            what: "max_nodes",
            detail: format!(
                "max_nodes {} outside 1..={HARD_MAX_CLUSTER_NODES}",
                config.max_nodes
            ),
        });
    }
    if config.max_bonds == 0 || config.max_bonds > HARD_MAX_CLUSTER_BONDS {
        return Err(BondEquilibriumError::InvalidInput {
            what: "max_bonds",
            detail: format!(
                "max_bonds {} outside 1..={HARD_MAX_CLUSTER_BONDS}",
                config.max_bonds
            ),
        });
    }
    if config.max_fill_links == 0 || config.max_fill_links > HARD_MAX_FILL_LINKS {
        return Err(BondEquilibriumError::InvalidInput {
            what: "max_fill_links",
            detail: format!(
                "max_fill_links {} outside 1..={HARD_MAX_FILL_LINKS}",
                config.max_fill_links
            ),
        });
    }
    if !config.min_section_depth_m.is_finite() || config.min_section_depth_m <= 0.0 {
        return Err(BondEquilibriumError::InvalidInput {
            what: "min_section_depth_m",
            detail: "min_section_depth_m must be finite and > 0".to_string(),
        });
    }
    if !config.min_polar_rg_sq_m2.is_finite() || config.min_polar_rg_sq_m2 <= 0.0 {
        return Err(BondEquilibriumError::InvalidInput {
            what: "min_polar_rg_sq_m2",
            detail: "min_polar_rg_sq_m2 must be finite and > 0".to_string(),
        });
    }
    if !config.pivot_rel_tol.is_finite() || config.pivot_rel_tol <= 0.0 {
        return Err(BondEquilibriumError::InvalidInput {
            what: "pivot_rel_tol",
            detail: "pivot_rel_tol must be finite and > 0".to_string(),
        });
    }
    Ok(())
}

fn check_cancel(cx: &Cx<'_>) -> Result<(), BondEquilibriumError> {
    if cx.checkpoint().is_err() {
        Err(BondEquilibriumError::Cancelled)
    } else {
        Ok(())
    }
}

#[inline]
fn mat3_mul_vec(m: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

#[inline]
fn negate_block6(b: &Block6) -> Block6 {
    let mut out = Block6::ZERO;
    for r in 0..6 {
        for c in 0..6 {
            out.m[r][c] = -b.m[r][c];
        }
    }
    out
}
