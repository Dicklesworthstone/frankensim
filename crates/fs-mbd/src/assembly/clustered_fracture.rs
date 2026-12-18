//! Zero-sag clustered brittle-fracture rigid-assembly [`Component`] v1
//! (`frankensim-physika-uplift-root-0vyf4.8`).
//!
//! Composes [`CachedClusterEquilibrium`] (`.7`), Davis--Yin multi-bearing
//! support redistribution (`.6`), [`RigidAssembly`], and [`AssemblyPartition`]
//! behind the frozen [`fs_ports::component::Component`] v1 contract:
//!
//! - **Zero internal compliance / zero pre-impact sag:** intact connected
//!   components are integrated as single rigid bodies (or held strictly static
//!   when any live bond attaches to ground), requiring zero internal constraint
//!   solver iterations while bonded.
//! - **Exact rigid velocity-field inheritance on rupture:** when `.7`
//!   [`CachedClusterEquilibrium::solve`] reports one or more bonds reaching
//!   combined-stress utilization `eta >= 1.0`, only the dirty parent cluster(s)
//!   are re-partitioned via [`AssemblyPartition`]; every child cluster inherits
//!   $\mathbf{v}_{\text{child}} = \mathbf{v}_p + \boldsymbol{\omega}_p \times
//!   \mathbf{r}_{\text{child}}$, $\boldsymbol{\omega}_{\text{child}} =
//!   \boldsymbol{\omega}_p$, conserving world linear momentum, angular
//!   momentum, and mechanical energy across the split.
//! - **Energy- & momentum-budgeted pinned-release entrainment:**
//!   [`compute_pinned_release_entrainment`] merges dynamic-dynamic striker
//!   exchanges via deterministic Union-Find and clamps detached-fragment
//!   entrainment impulses by $\alpha \le \min(1, \sqrt{\Delta E_{\text{lost}}^+ /
//!   E_{\text{cost}}}, \|\Delta \mathbf{P}_{\text{lost}}\| / \|\mathbf{P}_{\text{req}}\|)$
//!   so dynamic strikers never create spurious kinetic energy or momentum.
//! - **Zero warm-step allocations & bit-exact `split_log` checkpoints:**
//!   pre-allocated per-state scratch buffers (`ClusteredFractureScratch`,
//!   excluded from `PartialEq` and snapshots) reuse cached block-$LDL^T$
//!   factorizations on warm non-rupture steps for `0` heap allocations, while
//!   [`StateIdentityCharterV2`] persists exact `(step_seq, failed_bond_ids,
//!   dirty_roots)` plus card/geometry identity hashes.

#![forbid(unsafe_code)]

use core::fmt;
use core::num::NonZeroUsize;

use fs_blake3::hash_domain;
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
use fs_ports::{PortKind, StableId};

use super::bond_equilibrium::{
    BondEdge, BondEquilibriumConfig, BondEquilibriumError, BondEquilibriumWorkspace, BondMember,
    BondStrengthCard, CachedClusterEquilibrium, ClusterStepLoad, ClusterSupportContact,
    MemberExternalLoad,
};
use super::partition::AssemblyPartition;
use super::{AssemblyControls, AssemblyError, AssemblyPart, RigidAssembly};
use crate::component::snapshot;
use crate::{
    DynamicsError, Gravity, MassProperties, Pose, RigidBodyIntegrator, RigidBodyState,
    UnitQuaternion, Vec3, Wrench,
};

/// Default upper cap on authored pieces in one [`ClusteredFracture`] assembly.
pub const DEFAULT_MAX_FRACTURE_PIECES: usize = 1_024;

/// Default upper cap on authored bonds in one [`ClusteredFracture`] assembly.
pub const DEFAULT_MAX_FRACTURE_BONDS: usize = 4_096;

/// Authored rigid piece in a brittle-fracture assembly.
#[derive(Clone, Debug, PartialEq)]
pub struct FracturePieceSpec {
    /// Stable caller-assigned piece identifier.
    pub id: u32,
    /// Strict symmetric positive-definite mass and inertia properties.
    pub properties: MassProperties,
    /// Rest pose in the assembly reference frame.
    pub rest_pose_world: Pose,
    /// Cited `fs-matdb` material card identifier (hashed into checkpoint identity).
    pub material_card_id: String,
}

impl FracturePieceSpec {
    /// Construct a uniform axis-aligned rectangular box piece at `center_world`
    /// with side lengths `dims_m = (lx, ly, lz)` `[m]` and `mass_kg > 0`.
    ///
    /// # Errors
    /// Returns [`DynamicsError`] if mass, dimensions, or center are invalid.
    pub fn from_box(
        id: u32,
        center_world: Vec3,
        mass_kg: f64,
        dims_m: Vec3,
        material_card_id: impl Into<String>,
    ) -> Result<Self, DynamicsError> {
        if !dims_m.is_finite() || dims_m.x <= 0.0 || dims_m.y <= 0.0 || dims_m.z <= 0.0 {
            return Err(DynamicsError::InvalidPrincipalInertia);
        }
        let ixx = mass_kg * (dims_m.y * dims_m.y + dims_m.z * dims_m.z) / 12.0;
        let iyy = mass_kg * (dims_m.x * dims_m.x + dims_m.z * dims_m.z) / 12.0;
        let izz = mass_kg * (dims_m.x * dims_m.x + dims_m.y * dims_m.y) / 12.0;
        let properties = MassProperties::new(mass_kg, Vec3::ZERO, Vec3::new(ixx, iyy, izz))?;
        let rest_pose_world = Pose::new(center_world, UnitQuaternion::IDENTITY)?;
        Ok(Self {
            id,
            properties,
            rest_pose_world,
            material_card_id: material_card_id.into(),
        })
    }

    /// Construct a piece from an existing [`AssemblyPart`].
    #[must_use]
    pub fn from_assembly_part(
        id: u32,
        part: AssemblyPart,
        material_card_id: impl Into<String>,
    ) -> Self {
        Self {
            id,
            properties: part.properties,
            rest_pose_world: part.pose_in_reference,
            material_card_id: material_card_id.into(),
        }
    }
}

/// Authored structural bond connecting piece `a` to piece `b` (`Some(j)`) or
/// to static ground (`None`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureBondSpec {
    /// Stable caller-assigned bond identifier.
    pub id: u32,
    /// Primary piece index (`0..n_pieces`).
    pub a: usize,
    /// Secondary piece index (`Some(j)`) or `None` for a static ground anchor.
    pub b: Option<usize>,
    /// Bond interface centroid in the assembly rest frame `[m]`.
    pub anchor_world_m: Vec3,
    /// Bonded cross-sectional area `A_e` `[m^2]` (`>= 0`).
    pub area_m2: f64,
    /// Card-backed tensile & shear bond strength parameters.
    pub strength: BondStrengthCard,
    /// Critical fracture surface energy `G_c` `[J/m^2]` (`>= 0`; released into
    /// the heat port upon rupture when `include_heat_port == true`).
    pub fracture_energy_j_per_m2: f64,
    /// Suppress narrow-phase collision between `(a, b)` while bonded; released
    /// immediately upon rupture so detached fragments collide naturally.
    pub suppress_collision_while_bonded: bool,
}

impl FractureBondSpec {
    /// Convenience constructor for an isotropic brittle bond with zero surface
    /// energy (`G_c = 0`) and intra-cluster collision suppression enabled.
    #[must_use]
    pub const fn new(
        id: u32,
        a: usize,
        b: Option<usize>,
        anchor_world_m: Vec3,
        area_m2: f64,
        strength: BondStrengthCard,
    ) -> Self {
        Self {
            id,
            a,
            b,
            anchor_world_m,
            area_m2,
            strength,
            fracture_energy_j_per_m2: 0.0,
            suppress_collision_while_bonded: true,
        }
    }

    /// Attach critical fracture surface energy `G_c` `[J/m^2]`.
    #[must_use]
    pub const fn with_fracture_energy(mut self, fracture_energy_j_per_m2: f64) -> Self {
        self.fracture_energy_j_per_m2 = fracture_energy_j_per_m2;
        self
    }
}

/// Configuration and resource budgets for [`ClusteredFracture`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusteredFractureConfig {
    /// Uniform world gravitational acceleration `[m/s^2]`.
    pub gravity: Gravity,
    /// Maximum pieces admitted (`>= 1`).
    pub max_pieces: usize,
    /// Maximum bonds admitted.
    pub max_bonds: usize,
    /// Configuration forwarded to [`CachedClusterEquilibrium`].
    pub bond_equilibrium: BondEquilibriumConfig,
    /// Expose a `Carrier::Heat` port `"fracture_heat"` for First-Law energy and
    /// entropy accounting of fracture surface energy `G_c * A`. Required when
    /// any bond declares `fracture_energy_j_per_m2 > 0`.
    pub include_heat_port: bool,
}

impl Default for ClusteredFractureConfig {
    fn default() -> Self {
        Self {
            gravity: Gravity::ZERO,
            max_pieces: DEFAULT_MAX_FRACTURE_PIECES,
            max_bonds: DEFAULT_MAX_FRACTURE_BONDS,
            bond_equilibrium: BondEquilibriumConfig::default(),
            include_heat_port: true,
        }
    }
}

/// Typed refusal emitted by [`ClusteredFracture`] construction, stepping, or
/// pinned-release entrainment.
#[derive(Clone, Debug, PartialEq)]
pub enum ClusteredFractureError {
    /// Invalid authored assembly, card, or step argument.
    InvalidInput {
        /// Offending field or invariant name.
        what: &'static str,
        /// Human-readable reason.
        detail: &'static str,
    },
    /// Authored piece or bond count exceeded configured budget.
    BudgetExceeded {
        /// Resource name.
        what: &'static str,
        /// Requested count.
        requested: usize,
        /// Configured cap.
        maximum: usize,
    },
    /// Rigid-body dynamics or inertia admission failure.
    Dynamics(DynamicsError),
    /// Rigid-assembly construction or partition failure.
    Assembly(AssemblyError),
    /// Bond-graph equilibrium factorization or solve failure.
    BondEquilibrium(BondEquilibriumError),
    /// Cooperative cancellation observed via [`Cx::checkpoint`].
    Cancelled,
}

impl From<DynamicsError> for ClusteredFractureError {
    fn from(err: DynamicsError) -> Self {
        Self::Dynamics(err)
    }
}

impl From<AssemblyError> for ClusteredFractureError {
    fn from(err: AssemblyError) -> Self {
        match err {
            AssemblyError::Cancelled => Self::Cancelled,
            other => Self::Assembly(other),
        }
    }
}

impl From<BondEquilibriumError> for ClusteredFractureError {
    fn from(err: BondEquilibriumError) -> Self {
        match err {
            BondEquilibriumError::Cancelled => Self::Cancelled,
            other => Self::BondEquilibrium(other),
        }
    }
}

impl fmt::Display for ClusteredFractureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { what, detail } => {
                write!(f, "clustered fracture invalid {what}: {detail}")
            }
            Self::BudgetExceeded {
                what,
                requested,
                maximum,
            } => write!(
                f,
                "clustered fracture {what} budget exceeded: {requested} > {maximum}"
            ),
            Self::Dynamics(err) => write!(f, "clustered fracture dynamics error: {err}"),
            Self::Assembly(err) => write!(f, "clustered fracture assembly error: {err}"),
            Self::BondEquilibrium(err) => write!(f, "clustered fracture bond equilibrium: {err}"),
            Self::Cancelled => write!(f, "clustered fracture cancelled"),
        }
    }
}

impl std::error::Error for ClusteredFractureError {}

/// One deterministic rupture event recorded in [`ClusteredFractureState::split_log`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitLogEntry {
    /// Monotonic step index when the rupture occurred.
    pub step_seq: u64,
    /// Stable bond IDs that ruptured on this step, sorted ascending.
    pub failed_bond_ids: Vec<u32>,
    /// Canonical root piece IDs of every parent cluster split on this step,
    /// sorted ascending.
    pub dirty_roots: Vec<u32>,
}

/// One intact rigid cluster in [`ClusteredFractureState`].
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterBody {
    /// Canonical smallest member piece index (`0..n_pieces`).
    pub root_piece: u32,
    /// `true` iff any live bond inside this cluster attaches to static ground.
    pub pinned: bool,
    /// Original piece indices in this cluster, sorted ascending.
    pub member_pieces: Vec<usize>,
    /// Composite rigid mass & strict SPD inertia about `com_rest_m`.
    pub properties: MassProperties,
    /// Composite center of mass in the assembly rest frame `[m]`.
    pub com_rest_m: Vec3,
    /// Current rigid-body world state (zero momentum when `pinned`).
    pub body_state: RigidBodyState,
}

impl ClusterBody {
    /// World-space position of member piece `piece_rest_pos_world` belonging
    /// to this cluster.
    #[must_use]
    pub fn piece_world_position(&self, piece_rest_pos_world: Vec3) -> Vec3 {
        let local = piece_rest_pos_world.sub(self.com_rest_m);
        self.body_state
            .pose()
            .position_world()
            .add(self.body_state.pose().orientation().rotate_body_to_world(local))
    }

    /// World-space velocity of member piece `piece_rest_pos_world` belonging
    /// to this cluster.
    #[must_use]
    pub fn piece_world_velocity(&self, piece_rest_pos_world: Vec3) -> Vec3 {
        if self.pinned {
            return Vec3::ZERO;
        }
        let v_com = self
            .body_state
            .linear_momentum_world()
            .scale(1.0 / self.properties.mass());
        let omega_body = self
            .properties
            .angular_velocity_body(self.body_state.angular_momentum_body());
        let q = self.body_state.pose().orientation();
        let omega_world = q.rotate_body_to_world(omega_body);
        let r_world = q.rotate_body_to_world(piece_rest_pos_world.sub(self.com_rest_m));
        v_com.add(omega_world.cross(r_world))
    }
}

/// Cached equilibrium solver and zero-alloc scratch buffers carried inside
/// [`ClusteredFractureState`] (excluded from `PartialEq` and checkpoints).
#[derive(Clone, Debug)]
struct ClusteredFractureScratch {
    cached_epoch: u64,
    /// One optional cached bond-graph factorization per active cluster.
    cluster_equilibria: Vec<Option<CachedClusterEquilibrium>>,
    /// Global bond indices corresponding to each cached cluster's local bonds.
    cluster_bond_ids: Vec<Vec<usize>>,
    /// Reusable zero-alloc bond equilibrium workspace.
    bond_ws: BondEquilibriumWorkspace,
    /// Reusable per-cluster member load staging buffer.
    member_loads: Vec<MemberExternalLoad>,
    /// Reusable per-cluster local support contact staging buffer.
    local_supports: Vec<ClusterSupportContact>,
    /// Reusable piece-to-local-member index map (`usize::MAX` outside cluster).
    piece_to_local: Vec<usize>,
    /// Reusable newly-broken global bond indices for current step.
    newly_failed_bonds: Vec<usize>,
    /// Reusable dirty cluster flags for current step.
    dirty_clusters: Vec<bool>,
}

impl ClusteredFractureScratch {
    fn new(n_pieces: usize, n_bonds: usize) -> Self {
        Self {
            cached_epoch: u64::MAX,
            cluster_equilibria: Vec::with_capacity(n_pieces),
            cluster_bond_ids: Vec::with_capacity(n_pieces),
            bond_ws: BondEquilibriumWorkspace::new(),
            member_loads: Vec::with_capacity(n_pieces),
            local_supports: Vec::with_capacity(n_pieces.saturating_mul(2)),
            piece_to_local: vec![usize::MAX; n_pieces],
            newly_failed_bonds: Vec::with_capacity(n_bonds),
            dirty_clusters: Vec::with_capacity(n_pieces),
        }
    }
}

/// Accepted / candidate dynamic state of a [`ClusteredFracture`] [`Component`].
pub struct ClusteredFractureState {
    /// Monotonic step counter (`0` at initial state).
    pub step_seq: u64,
    /// Monotonic topology version (increments whenever at least one bond breaks).
    pub topology_epoch: u64,
    /// Live (`true`) or broken (`false`) status for each authored bond.
    pub bond_alive: Vec<bool>,
    /// Active intact rigid clusters sorted by canonical `root_piece`.
    pub clusters: Vec<ClusterBody>,
    /// Map `piece_idx -> cluster_idx` into `clusters`.
    pub piece_cluster: Vec<usize>,
    /// Active intra-cluster collision-suppressed piece pairs `(min_id, max_id)`,
    /// sorted ascending; broken bonds are removed immediately on rupture.
    pub suppressed_pairs: Vec<(u32, u32)>,
    /// Deterministic rupture history for bit-exact replay and auditing.
    pub split_log: Vec<SplitLogEntry>,
    /// Maximum bond combined-stress utilization observed on the latest step.
    pub last_max_utilization: f64,
    /// Number of bonds that ruptured on the latest step.
    pub last_ruptured_count: usize,
    /// Pre-allocated warm-step workspace excluded from `PartialEq` & checkpoints.
    scratch: Option<ClusteredFractureScratch>,
}

impl ClusteredFractureState {
    /// Pre-allocate transient solver scratch so subsequent warm `propose` calls
    /// execute with `0` heap allocations.
    pub fn prepare_scratch(&mut self, component: &ClusteredFracture) {
        if self.scratch.is_none() {
            self.scratch = Some(ClusteredFractureScratch::new(
                component.pieces.len(),
                component.bonds.len(),
            ));
        }
    }

    /// Whether warm-step transient scratch is currently allocated.
    #[must_use]
    pub fn has_prepared_scratch(&self) -> bool {
        self.scratch.is_some()
    }

    /// Number of currently intact bonds.
    #[must_use]
    pub fn live_bond_count(&self) -> usize {
        self.bond_alive.iter().filter(|&&alive| alive).count()
    }

    /// Number of currently broken bonds.
    #[must_use]
    pub fn broken_bond_count(&self) -> usize {
        self.bond_alive.iter().filter(|&&alive| !alive).count()
    }

    /// Returns `true` iff narrow-phase collision between piece IDs `a` and `b`
    /// is currently suppressed by a live bond.
    #[must_use]
    pub fn is_pair_suppressed(&self, piece_id_a: u32, piece_id_b: u32) -> bool {
        let key = if piece_id_a <= piece_id_b {
            (piece_id_a, piece_id_b)
        } else {
            (piece_id_b, piece_id_a)
        };
        self.suppressed_pairs.binary_search(&key).is_ok()
    }

    /// Copy every physical state field cleanly from `source` without reading
    /// stale contents of `self` and without freeing pre-allocated vector or
    /// scratch capacity.
    fn overwrite_from(&mut self, source: &Self) {
        self.step_seq = source.step_seq;
        self.topology_epoch = source.topology_epoch;
        self.last_max_utilization = source.last_max_utilization;
        self.last_ruptured_count = source.last_ruptured_count;

        copy_slice_in_place(&mut self.bond_alive, &source.bond_alive);
        copy_slice_in_place(&mut self.piece_cluster, &source.piece_cluster);
        copy_slice_in_place(&mut self.suppressed_pairs, &source.suppressed_pairs);

        if self.clusters.len() == source.clusters.len() {
            for (dst, src) in self.clusters.iter_mut().zip(source.clusters.iter()) {
                dst.root_piece = src.root_piece;
                dst.pinned = src.pinned;
                copy_slice_in_place(&mut dst.member_pieces, &src.member_pieces);
                dst.properties = src.properties;
                dst.com_rest_m = src.com_rest_m;
                dst.body_state = src.body_state;
            }
        } else {
            self.clusters.clear();
            self.clusters.extend(source.clusters.iter().cloned());
        }

        if self.split_log.len() == source.split_log.len() {
            for (dst, src) in self.split_log.iter_mut().zip(source.split_log.iter()) {
                dst.step_seq = src.step_seq;
                copy_slice_in_place(&mut dst.failed_bond_ids, &src.failed_bond_ids);
                copy_slice_in_place(&mut dst.dirty_roots, &src.dirty_roots);
            }
        } else {
            self.split_log.clear();
            self.split_log.extend(source.split_log.iter().cloned());
        }
    }
}

impl PartialEq for ClusteredFractureState {
    fn eq(&self, other: &Self) -> bool {
        self.step_seq == other.step_seq
            && self.topology_epoch == other.topology_epoch
            && self.bond_alive == other.bond_alive
            && self.clusters == other.clusters
            && self.piece_cluster == other.piece_cluster
            && self.suppressed_pairs == other.suppressed_pairs
            && self.split_log == other.split_log
            && self.last_max_utilization.to_bits() == other.last_max_utilization.to_bits()
            && self.last_ruptured_count == other.last_ruptured_count
    }
}

impl Clone for ClusteredFractureState {
    fn clone(&self) -> Self {
        Self {
            step_seq: self.step_seq,
            topology_epoch: self.topology_epoch,
            bond_alive: self.bond_alive.clone(),
            clusters: self.clusters.clone(),
            piece_cluster: self.piece_cluster.clone(),
            suppressed_pairs: self.suppressed_pairs.clone(),
            split_log: self.split_log.clone(),
            last_max_utilization: self.last_max_utilization,
            last_ruptured_count: self.last_ruptured_count,
            scratch: None,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.overwrite_from(source);
    }
}

impl fmt::Debug for ClusteredFractureState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClusteredFractureState")
            .field("step_seq", &self.step_seq)
            .field("topology_epoch", &self.topology_epoch)
            .field("live_bonds", &self.live_bond_count())
            .field("clusters", &self.clusters.len())
            .field("split_log_len", &self.split_log.len())
            .field("last_max_utilization", &self.last_max_utilization)
            .field("last_ruptured_count", &self.last_ruptured_count)
            .field("scratch_prepared", &self.scratch.is_some())
            .finish()
    }
}

fn copy_slice_in_place<T: Copy>(dst: &mut Vec<T>, src: &[T]) {
    dst.clear();
    dst.extend_from_slice(src);
}

/// Static-bearing support contact expressed in the world frame for
/// [`ClusteredFracture::step_with_supports`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldSupportContact {
    /// Authored piece index (`0..n_pieces`) receiving the support contact.
    pub piece: usize,
    /// World contact point `[m]`.
    pub point_world_m: Vec3,
    /// Unit world contact normal pointing into the piece.
    pub normal_world: Vec3,
    /// Non-negative Coulomb friction coefficient `mu >= 0`.
    pub friction_mu: f64,
    /// Raw contact impulse in the world frame `[N s]`.
    pub impulse_world_ns: Vec3,
}

/// Summary returned by [`ClusteredFracture::step_with_supports`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusteredStepOutcome {
    /// Frozen Component v1 energy/dissipation receipt for the step.
    pub receipt: Receipt,
    /// Number of bonds that ruptured during the step.
    pub ruptured_bonds: usize,
    /// Maximum combined-stress utilization across all live bonds.
    pub max_utilization: f64,
    /// Active rigid cluster count after the step.
    pub active_clusters: usize,
}

/// Zero-sag clustered brittle-fracture rigid-assembly [`Component`] v1.
#[derive(Clone, Debug)]
pub struct ClusteredFracture {
    pieces: Vec<FracturePieceSpec>,
    bonds: Vec<FractureBondSpec>,
    config: ClusteredFractureConfig,
    integrator: RigidBodyIntegrator,
    total_mass_kg: f64,
    ports: Vec<PortSpec>,
    heat_in_offset: Option<usize>,
    heat_out_offset: Option<usize>,
    telemetry_out_offset: usize,
}

impl ClusteredFracture {
    /// Validate pieces, bonds, cards, and budgets, and build a
    /// [`ClusteredFracture`] [`Component`] v1.
    ///
    /// # Errors
    /// Returns [`ClusteredFractureError`] on invalid inputs, exceeded budgets,
    /// duplicate piece/bond IDs, nonzero `G_c` without a heat port, or invalid
    /// mass properties.
    pub fn new(
        pieces: Vec<FracturePieceSpec>,
        bonds: Vec<FractureBondSpec>,
        config: ClusteredFractureConfig,
    ) -> Result<Self, ClusteredFractureError> {
        config.gravity.validate()?;
        if config.max_pieces == 0 {
            return Err(ClusteredFractureError::InvalidInput {
                what: "max_pieces",
                detail: "must be >= 1",
            });
        }
        if pieces.is_empty() {
            return Err(ClusteredFractureError::InvalidInput {
                what: "pieces",
                detail: "at least one solid piece required",
            });
        }
        if pieces.len() > config.max_pieces {
            return Err(ClusteredFractureError::BudgetExceeded {
                what: "pieces",
                requested: pieces.len(),
                maximum: config.max_pieces,
            });
        }
        if bonds.len() > config.max_bonds {
            return Err(ClusteredFractureError::BudgetExceeded {
                what: "bonds",
                requested: bonds.len(),
                maximum: config.max_bonds,
            });
        }

        let mut total_mass_kg = 0.0f64;
        for (idx, piece) in pieces.iter().enumerate() {
            piece.properties.validate()?;
            piece.rest_pose_world.validate()?;
            if piece.material_card_id.trim().is_empty() {
                return Err(ClusteredFractureError::InvalidInput {
                    what: "material_card_id",
                    detail: "cited material card id must be non-empty",
                });
            }
            if pieces[..idx].iter().any(|prev| prev.id == piece.id) {
                return Err(ClusteredFractureError::InvalidInput {
                    what: "piece.id",
                    detail: "piece IDs must be unique",
                });
            }
            total_mass_kg += piece.properties.mass();
        }
        if !total_mass_kg.is_finite() || total_mass_kg <= 0.0 {
            return Err(ClusteredFractureError::InvalidInput {
                what: "total_mass_kg",
                detail: "must be finite and positive",
            });
        }

        let n_pieces = pieces.len();
        for (idx, bond) in bonds.iter().enumerate() {
            if bonds[..idx].iter().any(|prev| prev.id == bond.id) {
                return Err(ClusteredFractureError::InvalidInput {
                    what: "bond.id",
                    detail: "bond IDs must be unique",
                });
            }
            if bond.a >= n_pieces {
                return Err(ClusteredFractureError::InvalidInput {
                    what: "bond.a",
                    detail: "piece index out of bounds",
                });
            }
            if let Some(b) = bond.b {
                if b >= n_pieces || b == bond.a {
                    return Err(ClusteredFractureError::InvalidInput {
                        what: "bond.b",
                        detail: "secondary piece index out of bounds or self-loop",
                    });
                }
            }
            if !bond.anchor_world_m.is_finite()
                || !bond.area_m2.is_finite()
                || bond.area_m2 < 0.0
                || !bond.strength.tensile_strength_pa.is_finite()
                || bond.strength.tensile_strength_pa < 0.0
                || !bond.strength.shear_to_tensile_ratio.is_finite()
                || bond.strength.shear_to_tensile_ratio <= 0.0
                || !bond.fracture_energy_j_per_m2.is_finite()
                || bond.fracture_energy_j_per_m2 < 0.0
            {
                return Err(ClusteredFractureError::InvalidInput {
                    what: "bond",
                    detail: "non-finite or out-of-domain bond parameters",
                });
            }
            if bond.fracture_energy_j_per_m2 > 0.0
                && bond.area_m2 > 0.0
                && !config.include_heat_port
            {
                return Err(ClusteredFractureError::InvalidInput {
                    what: "include_heat_port",
                    detail: "nonzero fracture surface energy requires heat port to close the First Law",
                });
            }
        }

        let width3 = NonZeroUsize::new(3).expect("3 is nonzero");
        let mut ports = Vec::with_capacity(n_pieces * 2 + 2);
        for i in 0..n_pieces {
            let f_id = StableId::new(format!("piece_{i}_force")).map_err(|_| {
                ClusteredFractureError::InvalidInput {
                    what: "port_id",
                    detail: "invalid force port identifier",
                }
            })?;
            let t_id = StableId::new(format!("piece_{i}_torque")).map_err(|_| {
                ClusteredFractureError::InvalidInput {
                    what: "port_id",
                    detail: "invalid torque port identifier",
                }
            })?;
            ports.push(
                PortSpec::power(
                    f_id,
                    PortKind::MechanicalForceVelocity,
                    PortRole::EffortIn,
                    width3,
                )
                .map_err(|_| ClusteredFractureError::InvalidInput {
                    what: "port_spec",
                    detail: "force port specification invalid",
                })?,
            );
            ports.push(
                PortSpec::power(
                    t_id,
                    PortKind::RotationalTorqueAngularVelocity,
                    PortRole::EffortIn,
                    width3,
                )
                .map_err(|_| ClusteredFractureError::InvalidInput {
                    what: "port_spec",
                    detail: "torque port specification invalid",
                })?,
            );
        }
        let mech_width = n_pieces * 6;
        let (heat_in_offset, heat_out_offset, telemetry_out_offset) = if config.include_heat_port {
            let h_id = StableId::new("fracture_heat").map_err(|_| {
                ClusteredFractureError::InvalidInput {
                    what: "port_id",
                    detail: "invalid heat port identifier",
                }
            })?;
            ports.push(PortSpec::heat(h_id, PortRole::EffortIn).map_err(|_| {
                ClusteredFractureError::InvalidInput {
                    what: "port_spec",
                    detail: "heat port specification invalid",
                }
            })?);
            (Some(mech_width), Some(mech_width), mech_width + 1)
        } else {
            (None, None, mech_width)
        };
        let tel_id = StableId::new("fracture_telemetry").map_err(|_| {
            ClusteredFractureError::InvalidInput {
                what: "port_id",
                detail: "invalid telemetry port identifier",
            }
        })?;
        ports.push(PortSpec::signal_out(tel_id, width3));

        Ok(Self {
            pieces,
            bonds,
            config,
            integrator: RigidBodyIntegrator::new(config.gravity),
            total_mass_kg,
            ports,
            heat_in_offset,
            heat_out_offset,
            telemetry_out_offset,
        })
    }

    /// Borrow authored pieces.
    #[must_use]
    pub fn pieces(&self) -> &[FracturePieceSpec] {
        &self.pieces
    }

    /// Borrow authored bonds.
    #[must_use]
    pub fn bonds(&self) -> &[FractureBondSpec] {
        &self.bonds
    }

    /// Borrow component configuration.
    #[must_use]
    pub fn config(&self) -> ClusteredFractureConfig {
        self.config
    }

    /// Total authored mass `[kg]`.
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.total_mass_kg
    }

    /// Build the initial intact [`ClusteredFractureState`] at rest with
    /// pre-allocated warm-step scratch and deterministic cluster partitioning.
    ///
    /// # Errors
    /// Returns [`ClusteredFractureError`] on invalid inertia or cancellation.
    pub fn initial_state(&self, cx: &Cx<'_>) -> Result<ClusteredFractureState, ClusteredFractureError> {
        self.initial_state_with_velocity(Vec3::ZERO, Vec3::ZERO, cx)
    }

    /// Build an initial intact [`ClusteredFractureState`] where every unpinned
    /// cluster starts with rigid linear velocity `linear_velocity_world_mps`
    /// and rigid angular velocity `angular_velocity_world_radps` (pinned
    /// clusters remain strictly static at rest).
    ///
    /// # Errors
    /// Returns [`ClusteredFractureError`] on non-finite velocities, invalid
    /// inertia, or cancellation.
    pub fn initial_state_with_velocity(
        &self,
        linear_velocity_world_mps: Vec3,
        angular_velocity_world_radps: Vec3,
        cx: &Cx<'_>,
    ) -> Result<ClusteredFractureState, ClusteredFractureError> {
        check_cx(cx)?;
        if !linear_velocity_world_mps.is_finite() || !angular_velocity_world_radps.is_finite() {
            return Err(ClusteredFractureError::InvalidInput {
                what: "initial_velocity",
                detail: "must be finite",
            });
        }
        let bond_alive = vec![true; self.bonds.len()];
        let (mut clusters, piece_cluster) = self.build_clusters_from_bonds(&bond_alive, cx)?;
        for cluster in &mut clusters {
            if !cluster.pinned {
                let p_world = linear_velocity_world_mps.scale(cluster.properties.mass());
                let q = cluster.body_state.pose().orientation();
                let omega_body = q.rotate_world_to_body(angular_velocity_world_radps);
                let l_body = mul_mat3_vec3(
                    cluster.properties.inertia_tensor_body().m,
                    omega_body,
                );
                cluster.body_state =
                    RigidBodyState::new(cluster.body_state.pose(), p_world, l_body)?;
            }
        }
        let suppressed_pairs = self.collect_suppressed_pairs(&bond_alive);
        let mut state = ClusteredFractureState {
            step_seq: 0,
            topology_epoch: 0,
            bond_alive,
            clusters,
            piece_cluster,
            suppressed_pairs,
            split_log: Vec::new(),
            last_max_utilization: 0.0,
            last_ruptured_count: 0,
            scratch: None,
        };
        state.prepare_scratch(self);
        Ok(state)
    }

    /// Number of scalar inputs expected by [`Component::propose`].
    #[must_use]
    pub fn input_len(&self) -> usize {
        self.pieces.len() * 6 + usize::from(self.config.include_heat_port)
    }

    /// Number of scalar outputs written by [`Component::propose`].
    #[must_use]
    pub fn output_len(&self) -> usize {
        self.telemetry_out_offset + 3
    }

    /// Build a zeroed input vector for `propose` (setting ambient temperature
    /// `ambient_temp_k` on the heat port when enabled).
    #[must_use]
    pub fn zero_inputs(&self, ambient_temp_k: f64) -> Vec<f64> {
        let mut inputs = vec![0.0; self.input_len()];
        if let Some(h) = self.heat_in_offset {
            inputs[h] = ambient_temp_k;
        }
        inputs
    }

    /// Set world force `[N]` on `piece_idx` inside a `propose` input vector.
    pub fn set_piece_force_input(&self, inputs: &mut [f64], piece_idx: usize, force_world: Vec3) {
        let base = piece_idx * 6;
        inputs[base] = force_world.x;
        inputs[base + 1] = force_world.y;
        inputs[base + 2] = force_world.z;
    }

    /// Set world torque `[N m]` on `piece_idx` inside a `propose` input vector.
    pub fn set_piece_torque_input(&self, inputs: &mut [f64], piece_idx: usize, torque_world: Vec3) {
        let base = piece_idx * 6 + 3;
        inputs[base] = torque_world.x;
        inputs[base + 1] = torque_world.y;
        inputs[base + 2] = torque_world.z;
    }

    /// Step the assembly with explicit world-frame piece forces, piece torques,
    /// and multi-bearing [`WorldSupportContact`]s redistributed via Davis--Yin
    /// (`.6`) before bond-graph equilibrium solving (`.7`).
    ///
    /// # Errors
    /// Returns [`ClusteredFractureError`] on invalid inputs, equilibrium errors,
    /// or cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_supports(
        &self,
        old: &ClusteredFractureState,
        dt_s: f64,
        piece_forces_world: &[Vec3],
        piece_torques_world: &[Vec3],
        support_contacts: &[WorldSupportContact],
        ambient_temp_k: f64,
        new: &mut ClusteredFractureState,
        cx: &Cx<'_>,
    ) -> Result<ClusteredStepOutcome, ClusteredFractureError> {
        if piece_forces_world.len() != self.pieces.len()
            || piece_torques_world.len() != self.pieces.len()
        {
            return Err(ClusteredFractureError::InvalidInput {
                what: "piece_loads",
                detail: "length must match piece count",
            });
        }
        let mut inputs = self.zero_inputs(ambient_temp_k);
        for i in 0..self.pieces.len() {
            self.set_piece_force_input(&mut inputs, i, piece_forces_world[i]);
            self.set_piece_torque_input(&mut inputs, i, piece_torques_world[i]);
        }
        let mut outputs = vec![0.0; self.output_len()];
        let receipt = self.step_internal(old, dt_s, &inputs, support_contacts, new, &mut outputs, cx)?;
        Ok(ClusteredStepOutcome {
            receipt,
            ruptured_bonds: new.last_ruptured_count,
            max_utilization: new.last_max_utilization,
            active_clusters: new.clusters.len(),
        })
    }

    fn build_clusters_from_bonds(
        &self,
        bond_alive: &[bool],
        cx: &Cx<'_>,
    ) -> Result<(Vec<ClusterBody>, Vec<usize>), ClusteredFractureError> {
        let n_pieces = self.pieces.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_pieces];
        let mut piece_grounded = vec![false; n_pieces];

        for (bi, bond) in self.bonds.iter().enumerate() {
            if !bond_alive[bi] {
                continue;
            }
            match bond.b {
                Some(b) => {
                    adj[bond.a].push(b);
                    adj[b].push(bond.a);
                }
                None => piece_grounded[bond.a] = true,
            }
        }

        let mut visited = vec![false; n_pieces];
        let mut piece_cluster = vec![0usize; n_pieces];
        let mut clusters = Vec::new();
        let mut queue = Vec::with_capacity(n_pieces);
        let controls = self.assembly_controls();

        for seed in 0..n_pieces {
            if visited[seed] {
                continue;
            }
            check_cx(cx)?;
            visited[seed] = true;
            queue.clear();
            queue.push(seed);
            let mut cursor = 0usize;
            let mut members = Vec::new();
            let mut pinned = false;
            while cursor < queue.len() {
                let u = queue[cursor];
                cursor += 1;
                members.push(u);
                pinned |= piece_grounded[u];
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        queue.push(v);
                    }
                }
            }
            members.sort_unstable();
            let cluster_idx = clusters.len();
            for &m in &members {
                piece_cluster[m] = cluster_idx;
            }
            let parts: Vec<AssemblyPart> = members
                .iter()
                .map(|&m| AssemblyPart {
                    properties: self.pieces[m].properties,
                    pose_in_reference: self.pieces[m].rest_pose_world,
                })
                .collect();
            let assembly = RigidAssembly::new(&parts, controls, || cx.checkpoint().is_err())?;
            let com_rest_m = assembly.center_of_mass_in_reference();
            let pose = Pose::new(com_rest_m, UnitQuaternion::IDENTITY)?;
            let body_state = RigidBodyState::new(pose, Vec3::ZERO, Vec3::ZERO)?;
            clusters.push(ClusterBody {
                root_piece: members[0] as u32,
                pinned,
                member_pieces: members,
                properties: assembly.properties(),
                com_rest_m,
                body_state,
            });
        }

        Ok((clusters, piece_cluster))
    }

    fn collect_suppressed_pairs(&self, bond_alive: &[bool]) -> Vec<(u32, u32)> {
        let mut pairs = Vec::new();
        for (bi, bond) in self.bonds.iter().enumerate() {
            if !bond_alive[bi] || !bond.suppress_collision_while_bonded {
                continue;
            }
            if let Some(b) = bond.b {
                let id_a = self.pieces[bond.a].id;
                let id_b = self.pieces[b].id;
                let pair = if id_a <= id_b {
                    (id_a, id_b)
                } else {
                    (id_b, id_a)
                };
                pairs.push(pair);
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        pairs
    }

    fn ensure_cluster_equilibria(
        &self,
        state: &ClusteredFractureState,
        scratch: &mut ClusteredFractureScratch,
        max_support_contacts: usize,
        cx: &Cx<'_>,
    ) -> Result<(), ClusteredFractureError> {
        if scratch.cached_epoch == state.topology_epoch
            && scratch.cluster_equilibria.len() == state.clusters.len()
        {
            return Ok(());
        }
        scratch.cluster_equilibria.clear();
        scratch.cluster_bond_ids.clear();

        let n_pieces = self.pieces.len();
        let mut members_buf: Vec<BondMember> = Vec::with_capacity(n_pieces);
        let mut edges_buf: Vec<BondEdge> = Vec::with_capacity(self.bonds.len());

        for (ci, cluster) in state.clusters.iter().enumerate() {
            check_cx(cx)?;
            scratch.piece_to_local.fill(usize::MAX);
            members_buf.clear();
            for (local_idx, &p_idx) in cluster.member_pieces.iter().enumerate() {
                scratch.piece_to_local[p_idx] = local_idx;
                let spec = &self.pieces[p_idx];
                let local_center = spec.rest_pose_world.position_world().sub(cluster.com_rest_m);
                let part = AssemblyPart {
                    properties: spec.properties,
                    pose_in_reference: Pose::new(local_center, spec.rest_pose_world.orientation())?,
                };
                members_buf.push(BondMember::from_assembly_part(&part));
            }

            edges_buf.clear();
            let mut global_ids = Vec::new();
            for (bi, bond) in self.bonds.iter().enumerate() {
                if !state.bond_alive[bi] || state.piece_cluster[bond.a] != ci {
                    continue;
                }
                let local_a = scratch.piece_to_local[bond.a];
                let local_b = bond.b.map(|b| scratch.piece_to_local[b]);
                edges_buf.push(BondEdge {
                    a: local_a,
                    b: local_b,
                    anchor_m: bond.anchor_world_m.sub(cluster.com_rest_m),
                    area_m2: bond.area_m2,
                    strength: bond.strength,
                });
                global_ids.push(bi);
            }

            if edges_buf.is_empty() {
                scratch.cluster_equilibria.push(None);
                scratch.cluster_bond_ids.push(global_ids);
            } else {
                let cached = CachedClusterEquilibrium::build(
                    &members_buf,
                    &edges_buf,
                    self.config.bond_equilibrium,
                    cx,
                )?;
                scratch
                    .bond_ws
                    .reserve_for(&cached, max_support_contacts.max(8));
                scratch.cluster_equilibria.push(Some(cached));
                scratch.cluster_bond_ids.push(global_ids);
            }
        }
        scratch.cached_epoch = state.topology_epoch;
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn step_internal(
        &self,
        old: &ClusteredFractureState,
        dt_s: f64,
        inputs: &[f64],
        support_contacts: &[WorldSupportContact],
        new: &mut ClusteredFractureState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Receipt, ClusteredFractureError> {
        check_cx(cx)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(ClusteredFractureError::Dynamics(
                DynamicsError::InvalidStepDuration,
            ));
        }
        if inputs.len() != self.input_len() || outputs.len() != self.output_len() {
            return Err(ClusteredFractureError::InvalidInput {
                what: "port_vectors",
                detail: "input or output slice length mismatch",
            });
        }
        if inputs.iter().any(|v| !v.is_finite()) {
            return Err(ClusteredFractureError::InvalidInput {
                what: "inputs",
                detail: "non-finite port input",
            });
        }
        let ambient_temp_k = if let Some(h) = self.heat_in_offset {
            let t = inputs[h];
            if !t.is_finite() || t <= 0.0 {
                return Err(ClusteredFractureError::InvalidInput {
                    what: "fracture_heat_temperature_k",
                    detail: "ambient temperature must be finite and > 0 K",
                });
            }
            Some(t)
        } else {
            None
        };
        if old.bond_alive.len() != self.bonds.len()
            || old.piece_cluster.len() != self.pieces.len()
        {
            return Err(ClusteredFractureError::InvalidInput {
                what: "state",
                detail: "state dimensions do not match component",
            });
        }

        // Overwrite `new` cleanly from `old` while preserving pre-allocated
        // scratch capacity (never reads stale contents of `new`).
        new.overwrite_from(old);
        new.step_seq = old.step_seq.saturating_add(1);
        new.prepare_scratch(self);

        let mut scratch = new
            .scratch
            .take()
            .expect("scratch guaranteed prepared above");
        let step_result = self.execute_step_with_scratch(
            old,
            dt_s,
            inputs,
            support_contacts,
            ambient_temp_k,
            new,
            outputs,
            &mut scratch,
            cx,
        );
        new.scratch = Some(scratch);
        step_result
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn execute_step_with_scratch(
        &self,
        old: &ClusteredFractureState,
        dt_s: f64,
        inputs: &[f64],
        support_contacts: &[WorldSupportContact],
        ambient_temp_k: Option<f64>,
        new: &mut ClusteredFractureState,
        outputs: &mut [f64],
        scratch: &mut ClusteredFractureScratch,
        cx: &Cx<'_>,
    ) -> Result<Receipt, ClusteredFractureError> {
        self.ensure_cluster_equilibria(old, scratch, support_contacts.len(), cx)?;
        scratch.newly_failed_bonds.clear();
        scratch.dirty_clusters.clear();
        scratch.dirty_clusters.resize(old.clusters.len(), false);

        let gravity_world = self.config.gravity.acceleration_world();
        let mut max_utilization = 0.0f64;
        let mut total_mech_change_j = 0.0f64;
        let mut total_wire_mech_work_j = 0.0f64;
        let mut energy_scale_j = 0.0f64;

        for (ci, old_cluster) in old.clusters.iter().enumerate() {
            check_cx(cx)?;
            let q_before = old_cluster.body_state.pose().orientation();
            let gravity_body = q_before.rotate_world_to_body(gravity_world);
            let omega_before_body = if old_cluster.pinned {
                Vec3::ZERO
            } else {
                old_cluster
                    .properties
                    .angular_velocity_body(old_cluster.body_state.angular_momentum_body())
            };

            let mut total_force_world = Vec3::ZERO;
            let mut total_torque_world = Vec3::ZERO;
            scratch.member_loads.clear();
            scratch.piece_to_local.fill(usize::MAX);

            for (local_i, &p_idx) in old_cluster.member_pieces.iter().enumerate() {
                scratch.piece_to_local[p_idx] = local_i;
                let base = p_idx * 6;
                let f_world = Vec3::new(inputs[base], inputs[base + 1], inputs[base + 2]);
                let tau_world = Vec3::new(inputs[base + 3], inputs[base + 4], inputs[base + 5]);
                let r_local = self.pieces[p_idx]
                    .rest_pose_world
                    .position_world()
                    .sub(old_cluster.com_rest_m);
                let r_world = q_before.rotate_body_to_world(r_local);
                total_force_world = total_force_world.add(f_world);
                total_torque_world = total_torque_world.add(tau_world).add(r_world.cross(f_world));

                scratch.member_loads.push(MemberExternalLoad {
                    contact_impulse_ns: q_before.rotate_world_to_body(f_world.scale(dt_s)),
                    contact_moment_nms: q_before.rotate_world_to_body(tau_world.scale(dt_s)),
                });
            }

            // Collect support contacts belonging to this cluster in body frame.
            scratch.local_supports.clear();
            for sc in support_contacts {
                if sc.piece >= self.pieces.len() {
                    return Err(ClusteredFractureError::InvalidInput {
                        what: "support_contact.piece",
                        detail: "piece index out of bounds",
                    });
                }
                let local_m = scratch.piece_to_local[sc.piece];
                if local_m != usize::MAX {
                    let pt_rel = sc
                        .point_world_m
                        .sub(old_cluster.body_state.pose().position_world());
                    scratch.local_supports.push(ClusterSupportContact {
                        member: local_m,
                        point_m: q_before.rotate_world_to_body(pt_rel),
                        normal: q_before.rotate_world_to_body(sc.normal_world),
                        friction_mu: sc.friction_mu,
                        impulse_ns: q_before.rotate_world_to_body(sc.impulse_world_ns),
                    });
                }
            }

            // Solve internal bond equilibrium & combined-stress rupture (.7).
            if let Some(ref eq) = scratch.cluster_equilibria[ci] {
                let load = ClusterStepLoad {
                    dt_s,
                    gravity_body_mps2: gravity_body,
                    angular_velocity_body_radps: omega_before_body,
                    member_loads: &scratch.member_loads,
                    support_contacts: &scratch.local_supports,
                };
                let eq_receipt = eq.solve(&load, &mut scratch.bond_ws, cx)?;
                if eq_receipt.max_utilization > max_utilization {
                    max_utilization = eq_receipt.max_utilization;
                }
                let global_ids = &scratch.cluster_bond_ids[ci];
                for &local_failed in scratch.bond_ws.failed_bonds() {
                    scratch.newly_failed_bonds.push(global_ids[local_failed]);
                    scratch.dirty_clusters[ci] = true;
                }
            }

            // Integrate rigid cluster motion (zero-sag exact rest when pinned).
            if old_cluster.pinned {
                new.clusters[ci].body_state = old_cluster.body_state;
                for &p_idx in &old_cluster.member_pieces {
                    let base = p_idx * 6;
                    for k in 0..6 {
                        outputs[base + k] = 0.0;
                    }
                }
                energy_scale_j += static_potential_terms_j(
                    self.config.gravity,
                    old_cluster.properties,
                    old_cluster.com_rest_m,
                );
            } else {
                let wrench = Wrench {
                    force_world: total_force_world,
                    torque_body: q_before.rotate_world_to_body(total_torque_world),
                };
                let step_rec = self.integrator.step(
                    old_cluster.body_state,
                    old_cluster.properties,
                    wrench,
                    dt_s,
                )?;
                let after = step_rec.state_after;
                new.clusters[ci].body_state = after;

                let inv_m = 1.0 / old_cluster.properties.mass();
                let v0_com = old_cluster.body_state.linear_momentum_world().scale(inv_m);
                let v1_com = after.linear_momentum_world().scale(inv_m);
                let w0_world = q_before.rotate_body_to_world(omega_before_body);
                let q_after = after.pose().orientation();
                let w1_body = old_cluster
                    .properties
                    .angular_velocity_body(after.angular_momentum_body());
                let w1_world = q_after.rotate_body_to_world(w1_body);

                let mut cluster_wire_work_j = 0.0f64;
                for &p_idx in &old_cluster.member_pieces {
                    let r_local = self.pieces[p_idx]
                        .rest_pose_world
                        .position_world()
                        .sub(old_cluster.com_rest_m);
                    let r0_world = q_before.rotate_body_to_world(r_local);
                    let r1_world = q_after.rotate_body_to_world(r_local);
                    let v0_i = v0_com.add(w0_world.cross(r0_world));
                    let v1_i = v1_com.add(w1_world.cross(r1_world));
                    let v_mid = v0_i.add(v1_i).scale(0.5);
                    let w_mid = w0_world.add(w1_world).scale(0.5);

                    let base = p_idx * 6;
                    outputs[base] = v_mid.x;
                    outputs[base + 1] = v_mid.y;
                    outputs[base + 2] = v_mid.z;
                    outputs[base + 3] = w_mid.x;
                    outputs[base + 4] = w_mid.y;
                    outputs[base + 5] = w_mid.z;

                    let f_i = Vec3::new(inputs[base], inputs[base + 1], inputs[base + 2]);
                    let tau_i = Vec3::new(inputs[base + 3], inputs[base + 4], inputs[base + 5]);
                    cluster_wire_work_j += dt_s * (f_i.dot(v_mid) + tau_i.dot(w_mid));
                    energy_scale_j += dt_s
                        * (vec_norm(f_i) * vec_norm(v_mid) + vec_norm(tau_i) * vec_norm(w_mid));
                }

                total_wire_mech_work_j += cluster_wire_work_j;
                total_mech_change_j += step_rec.work.mechanical_energy_change_j;
                let (b, a) = (step_rec.diagnostics_before, step_rec.diagnostics_after);
                energy_scale_j += b.translational_kinetic_energy
                    + b.rotational_kinetic_energy
                    + a.translational_kinetic_energy
                    + a.rotational_kinetic_energy
                    + static_potential_terms_j(
                        self.config.gravity,
                        old_cluster.properties,
                        old_cluster.body_state.pose().position_world(),
                    )
                    + static_potential_terms_j(
                        self.config.gravity,
                        old_cluster.properties,
                        after.pose().position_world(),
                    )
                    + step_rec.work.mechanical_energy_change_j.abs();
            }
        }

        // Dynamic re-partitioning of dirty clusters on bond rupture.
        let mut dissipated_j = 0.0f64;
        let mut split_energy_drift_j = 0.0f64;
        if !scratch.newly_failed_bonds.is_empty() {
            scratch.newly_failed_bonds.sort_unstable();
            scratch.newly_failed_bonds.dedup();
            let mut failed_ids = Vec::with_capacity(scratch.newly_failed_bonds.len());
            for &bi in &scratch.newly_failed_bonds {
                if new.bond_alive[bi] {
                    new.bond_alive[bi] = false;
                    let bond = &self.bonds[bi];
                    dissipated_j += bond.fracture_energy_j_per_m2 * bond.area_m2;
                    failed_ids.push(bond.id);
                }
            }
            failed_ids.sort_unstable();
            let (e_drift, dirty_roots) =
                self.repartition_dirty_clusters(new, &scratch.dirty_clusters, cx)?;
            split_energy_drift_j = e_drift;
            new.topology_epoch = old.topology_epoch.saturating_add(1);
            new.suppressed_pairs = self.collect_suppressed_pairs(&new.bond_alive);
            new.split_log.push(SplitLogEntry {
                step_seq: new.step_seq,
                failed_bond_ids: failed_ids,
                dirty_roots,
            });
            new.last_ruptured_count = scratch.newly_failed_bonds.len();
        } else {
            new.last_ruptured_count = 0;
        }
        new.last_max_utilization = max_utilization;

        let entropy_generated_j_per_k = if let (Some(h_out), Some(t_k)) =
            (self.heat_out_offset, ambient_temp_k)
        {
            outputs[h_out] = -dissipated_j / dt_s;
            if dissipated_j > 0.0 {
                dissipated_j / t_k
            } else {
                0.0
            }
        } else {
            0.0
        };

        outputs[self.telemetry_out_offset] = new.broken_bond_count() as f64;
        outputs[self.telemetry_out_offset + 1] = new.clusters.len() as f64;
        outputs[self.telemetry_out_offset + 2] = max_utilization;

        let stored_change_j = total_mech_change_j + split_energy_drift_j - dissipated_j;
        let wire_energy_in_j = total_wire_mech_work_j - dissipated_j;
        let numerical_loss_j = wire_energy_in_j - stored_change_j;
        let bond_energy_scale_j: f64 = self
            .bonds
            .iter()
            .map(|b| b.fracture_energy_j_per_m2 * b.area_m2)
            .sum();
        let total_scale_j =
            energy_scale_j + bond_energy_scale_j + dissipated_j + numerical_loss_j.abs();

        Ok(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j: 128.0 * f64::EPSILON * total_scale_j + 1.0e-12,
            residual: 0.0,
            tolerance: 0.0,
        })
    }

    fn repartition_dirty_clusters(
        &self,
        state: &mut ClusteredFractureState,
        dirty_clusters: &[bool],
        cx: &Cx<'_>,
    ) -> Result<(f64, Vec<u32>), ClusteredFractureError> {
        let n_pieces = self.pieces.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_pieces];
        let mut piece_grounded = vec![false; n_pieces];
        for (bi, bond) in self.bonds.iter().enumerate() {
            if !state.bond_alive[bi] {
                continue;
            }
            match bond.b {
                Some(b) => {
                    adj[bond.a].push(b);
                    adj[b].push(bond.a);
                }
                None => piece_grounded[bond.a] = true,
            }
        }

        let controls = self.assembly_controls();
        let mut next_clusters = Vec::with_capacity(state.clusters.len() + 4);
        let mut dirty_roots = Vec::new();
        let mut energy_before_split = 0.0f64;
        let mut energy_after_split = 0.0f64;

        for (ci, parent) in state.clusters.iter().enumerate() {
            check_cx(cx)?;
            if !dirty_clusters[ci] {
                next_clusters.push(parent.clone());
                continue;
            }
            dirty_roots.push(parent.root_piece);
            energy_before_split += self.cluster_mechanical_energy_j(parent)?;

            let mut local_visited = vec![false; parent.member_pieces.len()];
            let mut global_to_local = vec![usize::MAX; n_pieces];
            for (li, &p_idx) in parent.member_pieces.iter().enumerate() {
                global_to_local[p_idx] = li;
            }

            let mut groups: Vec<(Vec<usize>, bool)> = Vec::new();
            let mut membership = vec![0usize; parent.member_pieces.len()];
            let mut queue = Vec::new();

            for seed_local in 0..parent.member_pieces.len() {
                if local_visited[seed_local] {
                    continue;
                }
                local_visited[seed_local] = true;
                queue.clear();
                queue.push(seed_local);
                let mut cursor = 0usize;
                let mut g_members = Vec::new();
                let mut g_pinned = false;
                let g_id = groups.len();
                while cursor < queue.len() {
                    let li = queue[cursor];
                    cursor += 1;
                    let p_idx = parent.member_pieces[li];
                    membership[li] = g_id;
                    g_members.push(p_idx);
                    g_pinned |= piece_grounded[p_idx];
                    for &nbr in &adj[p_idx] {
                        let nbr_local = global_to_local[nbr];
                        if nbr_local != usize::MAX && !local_visited[nbr_local] {
                            local_visited[nbr_local] = true;
                            queue.push(nbr_local);
                        }
                    }
                }
                g_members.sort_unstable();
                groups.push((g_members, g_pinned));
            }

            if groups.len() == 1 {
                let mut retained = parent.clone();
                retained.pinned = groups[0].1;
                energy_after_split += self.cluster_mechanical_energy_j(&retained)?;
                next_clusters.push(retained);
                continue;
            }

            let parent_parts: Vec<AssemblyPart> = parent
                .member_pieces
                .iter()
                .map(|&p_idx| AssemblyPart {
                    properties: self.pieces[p_idx].properties,
                    pose_in_reference: self.pieces[p_idx].rest_pose_world,
                })
                .collect();
            let parent_assembly =
                RigidAssembly::new(&parent_parts, controls, || cx.checkpoint().is_err())?;
            let partition = AssemblyPartition::new(
                &parent_assembly,
                &membership,
                controls,
                || cx.checkpoint().is_err(),
            )?;
            let release =
                partition.release(parent.body_state, &[], controls, || cx.checkpoint().is_err())?;

            for ((g_members, g_pinned), child_state) in groups
                .into_iter()
                .zip(release.bodies.into_iter())
            {
                let child_rest_parts: Vec<AssemblyPart> = g_members
                    .iter()
                    .map(|&p_idx| AssemblyPart {
                        properties: self.pieces[p_idx].properties,
                        pose_in_reference: self.pieces[p_idx].rest_pose_world,
                    })
                    .collect();
                let child_rest_asm = RigidAssembly::new(
                    &child_rest_parts,
                    controls,
                    || cx.checkpoint().is_err(),
                )?;
                let child = ClusterBody {
                    root_piece: g_members[0] as u32,
                    pinned: g_pinned,
                    member_pieces: g_members,
                    properties: child_rest_asm.properties(),
                    com_rest_m: child_rest_asm.center_of_mass_in_reference(),
                    body_state: child_state,
                };
                energy_after_split += self.cluster_mechanical_energy_j(&child)?;
                next_clusters.push(child);
            }
        }

        next_clusters.sort_unstable_by_key(|c| c.root_piece);
        dirty_roots.sort_unstable();
        for (ci, cluster) in next_clusters.iter().enumerate() {
            for &p_idx in &cluster.member_pieces {
                state.piece_cluster[p_idx] = ci;
            }
        }
        state.clusters = next_clusters;
        Ok((energy_after_split - energy_before_split, dirty_roots))
    }

    fn assembly_controls(&self) -> AssemblyControls {
        AssemblyControls {
            maximum_parts: self.config.max_pieces.max(1),
            maximum_impulses: 0,
            linear_momentum_tolerance_ns: 1.0e-5,
            angular_momentum_tolerance_nms: 1.0e-5,
            energy_tolerance_j: 1.0e-5,
        }
    }

    fn cluster_mechanical_energy_j(
        &self,
        cluster: &ClusterBody,
    ) -> Result<f64, ClusteredFractureError> {
        if cluster.pinned {
            let g = self.config.gravity.acceleration_world();
            Ok(-cluster.properties.mass() * g.dot(cluster.com_rest_m))
        } else {
            Ok(self
                .integrator
                .diagnostics(cluster.body_state, cluster.properties)?
                .mechanical_energy)
        }
    }
}

impl Component for ClusteredFracture {
    type State = ClusteredFractureState;
    type Error = ClusteredFractureError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-mbd::assembly::clustered_fracture::ClusteredFracture",
        state_family: "clustered-rigid-fracture",
        schema_grammar: "step_seq, topology_epoch, last_max_utilization, last_ruptured_count, bond_alive bit words, active ClusterBody records (root_piece, pinned, sorted member_pieces, 13-word RigidBodyState), and deterministic split_log entries (step_seq, failed_bond_ids, dirty_roots)",
        codec_grammar: "exact little-endian u64 word stream preserving f64 bit patterns and canonical unit quaternions without renormalization",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if state.bond_alive.len() != self.bonds.len() {
            return Err(ClusteredFractureError::InvalidInput {
                what: "bond_alive",
                detail: "length mismatch in stored_energy_j",
            });
        }
        let mut total = 0.0f64;
        for cluster in &state.clusters {
            total += self.cluster_mechanical_energy_j(cluster)?;
        }
        for (bi, bond) in self.bonds.iter().enumerate() {
            if state.bond_alive[bi] {
                total += bond.fracture_energy_j_per_m2 * bond.area_m2;
            }
        }
        Ok(total)
    }

    fn stored_mass_kg(&self, _state: &Self::State) -> Result<Option<f64>, Self::Error> {
        Ok(Some(self.total_mass_kg))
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
        let receipt = self.step_internal(old, dt_s, inputs, &[], new, outputs, cx)?;
        Ok(Proposal::Step(receipt))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if state.bond_alive.len() != self.bonds.len()
            || state.piece_cluster.len() != self.pieces.len()
            || !self.stored_energy_j(state).is_ok_and(f64::is_finite)
        {
            return false;
        }
        let start_len = words.len();
        words.push(state.step_seq);
        words.push(state.topology_epoch);
        words.push(state.last_max_utilization.to_bits());
        words.push(state.last_ruptured_count as u64);

        words.push(state.bond_alive.len() as u64);
        let mut bit_word = 0u64;
        for (i, &alive) in state.bond_alive.iter().enumerate() {
            if alive {
                bit_word |= 1u64 << (i & 63);
            }
            if (i & 63) == 63 || i + 1 == state.bond_alive.len() {
                words.push(bit_word);
                bit_word = 0;
            }
        }

        words.push(state.clusters.len() as u64);
        for cluster in &state.clusters {
            words.push(u64::from(cluster.root_piece));
            words.push(u64::from(cluster.pinned));
            words.push(cluster.member_pieces.len() as u64);
            for &m in &cluster.member_pieces {
                words.push(m as u64);
            }
            if !snapshot::encode_bodies(core::slice::from_ref(&cluster.body_state), words) {
                words.truncate(start_len);
                return false;
            }
        }

        words.push(state.split_log.len() as u64);
        for entry in &state.split_log {
            words.push(entry.step_seq);
            words.push(entry.failed_bond_ids.len() as u64);
            for &bid in &entry.failed_bond_ids {
                words.push(u64::from(bid));
            }
            words.push(entry.dirty_roots.len() as u64);
            for &root in &entry.dirty_roots {
                words.push(u64::from(root));
            }
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        let mut cursor = 0usize;
        let read_u64 = |c: &mut usize| -> Option<u64> {
            let val = *words.get(*c)?;
            *c += 1;
            Some(val)
        };

        let step_seq = read_u64(&mut cursor)?;
        let topology_epoch = read_u64(&mut cursor)?;
        let last_max_utilization = f64::from_bits(read_u64(&mut cursor)?);
        let last_ruptured_count = usize::try_from(read_u64(&mut cursor)?).ok()?;
        if !last_max_utilization.is_finite() || last_max_utilization < 0.0 {
            return None;
        }

        let bond_len = usize::try_from(read_u64(&mut cursor)?).ok()?;
        if bond_len != self.bonds.len() {
            return None;
        }
        let n_words = bond_len.div_ceil(64);
        let mut bond_alive = vec![false; bond_len];
        for w_idx in 0..n_words {
            let w = read_u64(&mut cursor)?;
            let base = w_idx * 64;
            let end = (base + 64).min(bond_len);
            for (offset, slot) in bond_alive[base..end].iter_mut().enumerate() {
                *slot = ((w >> offset) & 1) != 0;
            }
        }

        let cluster_count = usize::try_from(read_u64(&mut cursor)?).ok()?;
        if cluster_count == 0 || cluster_count > self.pieces.len() {
            return None;
        }
        let controls = self.assembly_controls();
        let mut clusters = Vec::with_capacity(cluster_count);
        let mut piece_cluster = vec![usize::MAX; self.pieces.len()];
        let mut seen_pieces = 0usize;

        for ci in 0..cluster_count {
            let root_piece = u32::try_from(read_u64(&mut cursor)?).ok()?;
            let pinned_word = read_u64(&mut cursor)?;
            if pinned_word > 1 {
                return None;
            }
            let pinned = pinned_word == 1;
            let mem_len = usize::try_from(read_u64(&mut cursor)?).ok()?;
            if mem_len == 0 || mem_len > self.pieces.len() {
                return None;
            }
            let mut member_pieces = Vec::with_capacity(mem_len);
            let mut parts = Vec::with_capacity(mem_len);
            for _ in 0..mem_len {
                let p_idx = usize::try_from(read_u64(&mut cursor)?).ok()?;
                if p_idx >= self.pieces.len() || piece_cluster[p_idx] != usize::MAX {
                    return None;
                }
                piece_cluster[p_idx] = ci;
                seen_pieces += 1;
                member_pieces.push(p_idx);
                parts.push(AssemblyPart {
                    properties: self.pieces[p_idx].properties,
                    pose_in_reference: self.pieces[p_idx].rest_pose_world,
                });
            }
            let body_slice = words.get(cursor..cursor + snapshot::BODY_WORDS)?;
            cursor += snapshot::BODY_WORDS;
            let body_state = snapshot::decode_bodies(body_slice, 1)?.pop()?;
            let asm = RigidAssembly::new(&parts, controls, || false).ok()?;
            clusters.push(ClusterBody {
                root_piece,
                pinned,
                member_pieces,
                properties: asm.properties(),
                com_rest_m: asm.center_of_mass_in_reference(),
                body_state,
            });
        }
        if seen_pieces != self.pieces.len() {
            return None;
        }

        let log_len = usize::try_from(read_u64(&mut cursor)?).ok()?;
        let mut split_log = Vec::with_capacity(log_len);
        for _ in 0..log_len {
            let entry_step = read_u64(&mut cursor)?;
            let fb_len = usize::try_from(read_u64(&mut cursor)?).ok()?;
            let mut failed_bond_ids = Vec::with_capacity(fb_len);
            for _ in 0..fb_len {
                failed_bond_ids.push(u32::try_from(read_u64(&mut cursor)?).ok()?);
            }
            let dr_len = usize::try_from(read_u64(&mut cursor)?).ok()?;
            let mut dirty_roots = Vec::with_capacity(dr_len);
            for _ in 0..dr_len {
                dirty_roots.push(u32::try_from(read_u64(&mut cursor)?).ok()?);
            }
            split_log.push(SplitLogEntry {
                step_seq: entry_step,
                failed_bond_ids,
                dirty_roots,
            });
        }
        if cursor != words.len() {
            return None;
        }

        let suppressed_pairs = self.collect_suppressed_pairs(&bond_alive);
        let state = ClusteredFractureState {
            step_seq,
            topology_epoch,
            bond_alive,
            clusters,
            piece_cluster,
            suppressed_pairs,
            split_log,
            last_max_utilization,
            last_ruptured_count,
            scratch: None,
        };
        self.stored_energy_j(&state)
            .ok()?
            .is_finite()
            .then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        snapshot::push_vec3(self.config.gravity.acceleration_world(), words);
        words.push(u64::from(self.config.include_heat_port));
        words.push(self.pieces.len() as u64);
        for piece in &self.pieces {
            words.push(u64::from(piece.id));
            snapshot::push_properties(core::slice::from_ref(&piece.properties), words);
            snapshot::push_vec3(piece.rest_pose_world.position_world(), words);
            words.extend(
                piece
                    .rest_pose_world
                    .orientation()
                    .components()
                    .map(f64::to_bits),
            );
            let card_digest = hash_domain(
                "fs-mbd::clustered_fracture::material_card_id.v1",
                piece.material_card_id.as_bytes(),
            );
            for chunk in card_digest.as_bytes().chunks_exact(8) {
                let arr: [u8; 8] = chunk.try_into().expect("8-byte chunk");
                words.push(u64::from_le_bytes(arr));
            }
        }
        words.push(self.bonds.len() as u64);
        for bond in &self.bonds {
            words.push(u64::from(bond.id));
            words.push(bond.a as u64);
            words.push(bond.b.map_or(u64::MAX, |j| j as u64));
            snapshot::push_vec3(bond.anchor_world_m, words);
            words.push(bond.area_m2.to_bits());
            words.push(bond.strength.tensile_strength_pa.to_bits());
            words.push(bond.strength.shear_to_tensile_ratio.to_bits());
            words.push(bond.fracture_energy_j_per_m2.to_bits());
            words.push(u64::from(bond.suppress_collision_while_bonded));
        }
    }
}

/// Striker pre/post collision momentum & kinetic energy state for
/// [`compute_pinned_release_entrainment`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrikerBudgetState {
    /// Stable striker identifier.
    pub striker_id: u32,
    /// Striker mass `[kg]` (ignored when `is_kinematic == true`).
    pub mass_kg: f64,
    /// World-space inverse inertia tensor `I_d^{-1}` `[kg^-1 m^-2]`.
    pub inv_inertia_world: [[f64; 3]; 3],
    /// Striker COM in world frame `[m]`.
    pub com_world_m: Vec3,
    /// Earliest pre-collision linear momentum `p_0` `[N s]`.
    pub pre_momentum_ns: Vec3,
    /// Earliest pre-collision total kinetic energy `E_0` `[J]`.
    pub pre_kinetic_j: f64,
    /// Post-collision linear momentum `p_1` `[N s]`.
    pub post_momentum_ns: Vec3,
    /// Post-collision total kinetic energy `E_1` `[J]`.
    pub post_kinetic_j: f64,
    /// `true` for a prescribed-motion kinematic striker (`M_eff^{-1} = 0`).
    pub is_kinematic: bool,
}

/// Dynamic-dynamic contact edge linking two strikers into a shared Union-Find
/// momentum/energy budget group (internal transfers cancel out).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrikerExchange {
    /// First striker index (`0..strikers.len()`).
    pub striker_a: usize,
    /// Second striker index (`0..strikers.len()`).
    pub striker_b: usize,
}

/// One impact between a striker and a piece that detached from a pinned
/// structure during the same substep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetachedImpactHit {
    /// Striker index (`0..strikers.len()`).
    pub striker_idx: usize,
    /// Detached leaf piece index (`0..n_pieces`).
    pub detached_piece_idx: usize,
    /// Spawned child cluster index (`0..n_detached_clusters`).
    pub detached_cluster_idx: usize,
    /// Leaf piece mass `m_i` `[kg]` (`<= cluster_mass_kg`).
    pub piece_mass_kg: f64,
    /// Spawned child cluster mass `m_child` `[kg]`.
    pub cluster_mass_kg: f64,
    /// World impact point `[m]`.
    pub contact_point_world_m: Vec3,
    /// Unit normal pointing from striker into the detached piece.
    pub normal_into_detached: Vec3,
    /// Positive closing speed `v_closing >= 0` `[m/s]`.
    pub closing_speed_mps: f64,
    /// Impact restitution `e in [0, 1]`.
    pub restitution: f64,
}

/// Output and conservation receipt from [`compute_pinned_release_entrainment`].
#[derive(Clone, Debug, PartialEq)]
pub struct PinnedReleaseReceipt {
    /// Velocity increment `Delta v_c` `[m/s]` to apply to each detached cluster.
    pub cluster_delta_v_mps: Vec<Vec3>,
    /// Applied budget scale factor `alpha_g in [0, 1]` per striker (reflecting
    /// its Union-Find striker group's energy/momentum clamp).
    pub striker_scale_alpha: Vec<f64>,
    /// Total kinetic energy imparted to detached clusters from dynamic strikers `[J]`.
    pub dynamic_kinetic_delivered_j: f64,
    /// Total positive kinetic energy surrendered by dynamic striker groups `[J]`.
    pub dynamic_kinetic_budget_j: f64,
    /// Exact external mechanical work imparted by kinematic strikers `[J]`.
    pub kinematic_prescribed_work_j: f64,
}

/// Compute energy- & momentum-budgeted pinned-release entrainment impulses for
/// fragments detached from pinned supports in the same substep.
///
/// Guarantees for dynamic striker groups that
/// `dynamic_kinetic_delivered_j <= dynamic_kinetic_budget_j` and every group's
/// applied impulse magnitude is bounded by `||Delta P_lost||`.
///
/// # Errors
/// Returns [`ClusteredFractureError::InvalidInput`] on out-of-range indices or
/// non-finite parameters.
#[allow(clippy::too_many_lines)]
pub fn compute_pinned_release_entrainment(
    strikers: &[StrikerBudgetState],
    exchanges: &[StrikerExchange],
    hits: &[DetachedImpactHit],
    detached_cluster_count: usize,
) -> Result<PinnedReleaseReceipt, ClusteredFractureError> {
    let n_strikers = strikers.len();
    for s in strikers {
        if !s.com_world_m.is_finite()
            || !s.pre_momentum_ns.is_finite()
            || !s.post_momentum_ns.is_finite()
            || !s.pre_kinetic_j.is_finite()
            || !s.post_kinetic_j.is_finite()
            || (!s.is_kinematic && (!s.mass_kg.is_finite() || s.mass_kg <= 0.0))
        {
            return Err(ClusteredFractureError::InvalidInput {
                what: "striker",
                detail: "non-finite striker state or non-positive dynamic mass",
            });
        }
    }

    // Union-Find over dynamic-dynamic striker exchanges so connected dynamic
    // strikers share a single combined momentum & energy budget.
    let mut parent: Vec<usize> = (0..n_strikers).collect();
    for ex in exchanges {
        if ex.striker_a >= n_strikers || ex.striker_b >= n_strikers {
            return Err(ClusteredFractureError::InvalidInput {
                what: "exchange",
                detail: "striker index out of bounds",
            });
        }
        if !strikers[ex.striker_a].is_kinematic && !strikers[ex.striker_b].is_kinematic {
            uf_union(&mut parent, ex.striker_a, ex.striker_b);
        }
    }
    for i in 0..n_strikers {
        uf_find(&mut parent, i);
    }

    // Sort hits canonically for bitwise determinism independent of contact order.
    let mut order: Vec<usize> = (0..hits.len()).collect();
    order.sort_unstable_by_key(|&hi| {
        let h = &hits[hi];
        (
            h.striker_idx,
            h.detached_cluster_idx,
            h.detached_piece_idx,
            h.closing_speed_mps.to_bits(),
            h.contact_point_world_m.x.to_bits(),
            h.contact_point_world_m.y.to_bits(),
            h.contact_point_world_m.z.to_bits(),
        )
    });

    let mut req_j = vec![0.0f64; hits.len()];
    let mut hit_group = vec![0usize; hits.len()];
    let mut group_p_req = vec![Vec3::ZERO; n_strikers];
    let mut piece_sum_j: Vec<((usize, usize), f64)> = Vec::with_capacity(hits.len());

    for &hi in &order {
        let h = &hits[hi];
        if h.striker_idx >= n_strikers || h.detached_cluster_idx >= detached_cluster_count {
            return Err(ClusteredFractureError::InvalidInput {
                what: "hit",
                detail: "striker or detached cluster index out of bounds",
            });
        }
        if !h.piece_mass_kg.is_finite()
            || h.piece_mass_kg <= 0.0
            || !h.cluster_mass_kg.is_finite()
            || h.cluster_mass_kg < h.piece_mass_kg - 1.0e-12 * h.piece_mass_kg
            || !h.closing_speed_mps.is_finite()
            || !h.restitution.is_finite()
            || !h.normal_into_detached.is_finite()
            || !h.contact_point_world_m.is_finite()
        {
            return Err(ClusteredFractureError::InvalidInput {
                what: "hit",
                detail: "invalid hit mass, velocity, or normal",
            });
        }
        let n_len = vec_norm(h.normal_into_detached);
        if n_len <= 0.0 {
            continue;
        }
        let n = h.normal_into_detached.scale(1.0 / n_len);
        let s = &strikers[h.striker_idx];
        let inv_m_eff_d = if s.is_kinematic {
            0.0
        } else {
            let r_d = h.contact_point_world_m.sub(s.com_world_m);
            let r_cross_n = r_d.cross(n);
            let i_inv_rn = mul_sym3_vec3(s.inv_inertia_world, r_cross_n);
            (1.0 / s.mass_kg) + r_cross_n.dot(i_inv_rn).max(0.0)
        };
        let e_eff = h.restitution.clamp(0.0, 1.0);
        let v_close = h.closing_speed_mps.max(0.0);
        let denom = (1.0 / h.piece_mass_kg) + inv_m_eff_d;
        let j_req = if denom > 0.0 {
            ((1.0 - e_eff) * v_close / denom).max(0.0)
        } else {
            0.0
        };

        let g = parent[h.striker_idx];
        req_j[hi] = j_req;
        hit_group[hi] = g;
        group_p_req[g] = group_p_req[g].add(n.scale(j_req));
        piece_sum_j.push(((g, h.detached_piece_idx), j_req));
    }

    // Aggregate per-(group, detached_piece) sum of J_req deterministically.
    piece_sum_j.sort_unstable_by_key(|&(k, _)| k);
    let mut group_e_cost = vec![0.0f64; n_strikers];
    let mut idx = 0usize;
    while idx < piece_sum_j.len() {
        let key = piece_sum_j[idx].0;
        let mut sum_j = 0.0f64;
        while idx < piece_sum_j.len() && piece_sum_j[idx].0 == key {
            sum_j += piece_sum_j[idx].1;
            idx += 1;
        }
        // Lookup piece mass from first matching hit.
        if let Some(&hi) = order
            .iter()
            .find(|&&hi| hit_group[hi] == key.0 && hits[hi].detached_piece_idx == key.1)
        {
            let m_i = hits[hi].piece_mass_kg;
            group_e_cost[key.0] += 0.5 * sum_j * sum_j / m_i;
        }
    }

    let mut group_p_lost = vec![Vec3::ZERO; n_strikers];
    let mut group_e_lost = vec![0.0f64; n_strikers];
    let mut group_is_kinematic = vec![false; n_strikers];
    for (si, s) in strikers.iter().enumerate() {
        let g = parent[si];
        if s.is_kinematic {
            group_is_kinematic[g] = true;
        } else {
            group_p_lost[g] = group_p_lost[g].add(s.pre_momentum_ns.sub(s.post_momentum_ns));
            group_e_lost[g] += s.pre_kinetic_j - s.post_kinetic_j;
        }
    }

    let mut group_alpha = vec![1.0f64; n_strikers];
    let mut dynamic_kinetic_budget_j = 0.0f64;
    for g in 0..n_strikers {
        if parent[g] != g {
            continue;
        }
        if group_is_kinematic[g] {
            group_alpha[g] = 1.0;
            continue;
        }
        let e_lost_pos = group_e_lost[g].max(0.0);
        dynamic_kinetic_budget_j += e_lost_pos;
        let mut alpha = 1.0f64;
        if group_e_cost[g] > 0.0 {
            alpha = alpha.min((e_lost_pos / group_e_cost[g]).sqrt());
        }
        let p_req_norm = vec_norm(group_p_req[g]);
        if p_req_norm > 0.0 {
            alpha = alpha.min(vec_norm(group_p_lost[g]) / p_req_norm);
        }
        group_alpha[g] = alpha.clamp(0.0, 1.0);
    }

    let mut cluster_impulse_dyn = vec![Vec3::ZERO; detached_cluster_count];
    let mut cluster_impulse_kin = vec![Vec3::ZERO; detached_cluster_count];
    let mut cluster_mass = vec![0.0f64; detached_cluster_count];
    for &hi in &order {
        let h = &hits[hi];
        let n_len = vec_norm(h.normal_into_detached);
        if n_len <= 0.0 {
            continue;
        }
        let n = h.normal_into_detached.scale(1.0 / n_len);
        let g = hit_group[hi];
        let alpha = group_alpha[g];
        let imp = n.scale(alpha * req_j[hi]);
        cluster_mass[h.detached_cluster_idx] = h.cluster_mass_kg;
        if group_is_kinematic[g] {
            cluster_impulse_kin[h.detached_cluster_idx] =
                cluster_impulse_kin[h.detached_cluster_idx].add(imp);
        } else {
            cluster_impulse_dyn[h.detached_cluster_idx] =
                cluster_impulse_dyn[h.detached_cluster_idx].add(imp);
        }
    }

    let mut cluster_delta_v_mps = vec![Vec3::ZERO; detached_cluster_count];
    let mut dynamic_kinetic_delivered_j = 0.0f64;
    let mut kinematic_prescribed_work_j = 0.0f64;
    for c in 0..detached_cluster_count {
        let m_c = cluster_mass[c];
        if m_c <= 0.0 {
            continue;
        }
        let imp_total = cluster_impulse_dyn[c].add(cluster_impulse_kin[c]);
        let dv_total = imp_total.scale(1.0 / m_c);
        cluster_delta_v_mps[c] = dv_total;
        let dv_dyn = cluster_impulse_dyn[c].scale(1.0 / m_c);
        let e_total = 0.5 * m_c * dv_total.norm_squared();
        let e_dyn = 0.5 * m_c * dv_dyn.norm_squared();
        dynamic_kinetic_delivered_j += e_dyn;
        kinematic_prescribed_work_j += (e_total - e_dyn).max(0.0);
    }

    let striker_scale_alpha: Vec<f64> = (0..n_strikers).map(|i| group_alpha[parent[i]]).collect();
    Ok(PinnedReleaseReceipt {
        cluster_delta_v_mps,
        striker_scale_alpha,
        dynamic_kinetic_delivered_j,
        dynamic_kinetic_budget_j,
        kinematic_prescribed_work_j,
    })
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra < rb {
        parent[rb] = ra;
    } else if rb < ra {
        parent[ra] = rb;
    }
}

#[inline]
fn check_cx(cx: &Cx<'_>) -> Result<(), ClusteredFractureError> {
    cx.checkpoint().map_err(|_| ClusteredFractureError::Cancelled)
}

#[inline]
fn mul_mat3_vec3(m: [f64; 9], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[3] * v.x + m[4] * v.y + m[5] * v.z,
        m[6] * v.x + m[7] * v.y + m[8] * v.z,
    )
}

#[inline]
fn mul_sym3_vec3(m: [[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

#[inline]
fn vec_norm(v: Vec3) -> f64 {
    v.norm_squared().sqrt()
}

#[inline]
fn static_potential_terms_j(gravity: Gravity, properties: MassProperties, pos: Vec3) -> f64 {
    let g = gravity.acceleration_world();
    properties.mass() * ((g.x * pos.x).abs() + (g.y * pos.y).abs() + (g.z * pos.z).abs())
}
