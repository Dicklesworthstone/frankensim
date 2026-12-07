//! Zero-allocation circular-linked-list sleeping islands with dimensionally
//! weighted velocity thresholds and `StateMask::SLEEP` checkpoint parity
//! (bead `frankensim-mujoco-robotics-k6d9k.31`).
//!
//! Mirrors MuJoCo 4.1.1 (`engine_sleep.c:34-789`) with two safety/determinism
//! improvements:
//!
//! 1. **Fail-closed cycle corruption detection:** `tree_asleep[t]` holds either
//!    a negative countdown hysteresis value (`<= -1`, where `-1` is ready to
//!    sleep and `-(1 + min_awake_steps)` is fully awake) or the next tree index
//!    `0..ntree` in a circular singly-linked cycle representing a sleeping
//!    contact island. Every cycle walk validates links and bounds step count to
//!    `<= ntree` **before** mutating state, returning typed `Err` on any
//!    corrupted link or non-returning lasso (`0 -> 1 -> 2 -> 1`).
//! 2. **First-class `StateMask::SLEEP` / `INTEGRATION` snapshots:** packs exact
//!    lossless `f64::from(tree_asleep[t])` words (every `i32` fits exactly in
//!    IEEE-754 `f64`'s 53-bit significand) directly into `.28`'s
//!    [`ArticulatedData::sleep`] slice and [`crate::state_mask::StateMask::SLEEP`]
//!    buffers so checkpoint/resume is bit-exact across settle and wake transitions.
//!
//! `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, zero `HashMap`/`RefCell`.

#![forbid(unsafe_code)]

use core::fmt;

use crate::articulated::ArticulatedModel;
use crate::articulated::islands::{IslandWorkspace, STATIC_TREE};
use crate::model_data::ArticulatedData;
use crate::state_mask::StateMaskError;

/// Default settle hysteresis window in steps (matching MuJoCo `mjMINAWAKE = 10`).
pub const DEFAULT_MIN_AWAKE_STEPS: u32 = 10;

/// Hard ceiling on `min_awake_steps` so `-(1 + min_awake_steps as i32)` never overflows.
pub const MAX_MIN_AWAKE_STEPS: u32 = (i32::MAX as u32) - 2;

/// Default dimensionally weighted linear-equivalent sleep tolerance \[m/s\].
pub const DEFAULT_SLEEP_TOLERANCE_MPS: f64 = 1.0e-4;

/// Sentinel tree ID for static world and DOF-less mocap bodies (`-1`).
pub const STATIC_BODY_TREE: i32 = STATIC_TREE;

/// Per-tree sleeping admission policy (matching MuJoCo `mjtSleepPolicy`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SleepPolicy {
    /// Compiler-resolved default: eligible to sleep when conditions hold.
    #[default]
    Auto,
    /// Compiler-resolved opt-out (e.g. un-sleepable coupling): never sleeps.
    AutoNever,
    /// User explicitly allows sleeping when conditions hold.
    Allowed,
    /// User explicitly forbids sleeping.
    Never,
}

impl SleepPolicy {
    /// Returns `true` when this policy allows the tree to enter sleep.
    #[inline]
    #[must_use]
    pub const fn permits_sleep(self) -> bool {
        matches!(self, Self::Auto | Self::Allowed)
    }
}

/// Per-body sleep classification (matching MuJoCo `mjtSleepState`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BodySleepStatus {
    /// World-static body with zero DOFs (non-mocap).
    Static,
    /// Dynamic body belonging to a sleeping tree cycle.
    Asleep,
    /// Dynamic body in an awake tree, or a kinematically driven mocap body.
    Awake,
}

/// Reason a sleeping tree cycle was woken (diagnostic tag).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WakeReason {
    /// Sleeping was globally disabled.
    Disabled,
    /// Tree policy became `Never` or `AutoNever`.
    PolicyRefused,
    /// Manual `qpos` modification differed from the frozen sleeping pose.
    QposMutation,
    /// Nonzero generalized velocity appeared on a sleeping tree.
    QvelMutation,
    /// Nonzero `qfrc_applied` or `xfrc_applied` applied to a sleeping tree.
    ExternalForce,
    /// Actuator `ctrl` targeting a sleeping tree changed beyond tolerance.
    ActuatorChange,
    /// Contact with an awake dynamic tree (or distinct sleeping cycle).
    Contact,
    /// Contact with an always-awake mocap body.
    MocapContact,
    /// Active equality constraint linking to an awake/mocap body or distinct cycle.
    Equality,
    /// Active tendon linking to an awake tree or distinct cycle.
    Tendon,
    /// Explicit caller wake request.
    Manual,
}

/// Typed refusal for sleeping-island topology, validation, and corruption checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepError {
    /// Tree index out of `0..tree_count`.
    TreeIndexOutOfBounds {
        /// Requested tree index.
        tree: usize,
        /// Available tree count.
        tree_count: usize,
    },
    /// Body index out of `0..body_count`.
    BodyIndexOutOfBounds {
        /// Requested body index.
        body: usize,
        /// Available body count.
        body_count: usize,
    },
    /// A sleeping node pointed to an invalid or awake tree index.
    CorruptedCycleLink {
        /// Sleeping tree holding the bad pointer.
        tree: usize,
        /// Invalid `tree_asleep[tree]` entry.
        next: i32,
        /// Available tree count.
        tree_count: usize,
    },
    /// Following `tree_asleep` did not return to `start_tree` within `<= tree_count`
    /// steps (e.g. a lasso `0 -> 1 -> 2 -> 1`).
    CycleLengthExceeded {
        /// Tree where the cycle walk began.
        start_tree: usize,
        /// Available tree count (maximum valid cycle length).
        tree_count: usize,
    },
    /// Caller queried a cycle ID on a tree that is currently awake (`< 0`).
    TreeNotAsleep {
        /// Tree index.
        tree: usize,
        /// Current negative `tree_asleep[tree]` value.
        value: i32,
    },
    /// Caller supplied a non-negative `wakeval` (must be `<= -1`).
    InvalidWakeValue {
        /// Invalid wake countdown supplied.
        wakeval: i32,
    },
    /// Static [`SleepTopology`] failed consistency validation.
    InvalidTopology {
        /// Description of the violated invariant.
        reason: &'static str,
    },
    /// [`SleepConfig`] parameter failed validation.
    InvalidConfig {
        /// Description of the violated constraint.
        reason: &'static str,
    },
    /// Input or output slice length did not match the topology dimension.
    SliceLengthMismatch {
        /// Name of the mismatched slice.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// A numeric input contained `NaN` or `±inf`.
    NonFiniteInput {
        /// Name of the offending slice or parameter.
        field: &'static str,
        /// Element index.
        index: usize,
    },
    /// A `StateMask::SLEEP` snapshot word was non-finite, fractional, or outside `i32`.
    InvalidSleepSnapshotWord {
        /// Tree slot index.
        tree: usize,
        /// Raw IEEE-754 bit pattern of the invalid word.
        bits: u64,
    },
    /// An already-sleeping tree appeared inside an active constraint island during `step_sleep`.
    SleepingTreeInActiveIsland {
        /// Sleeping tree index.
        tree: usize,
        /// Island index containing it.
        island: usize,
    },
    /// Underlying `StateMask` pack/unpack failure.
    StateMask(StateMaskError),
}

impl From<StateMaskError> for SleepError {
    fn from(value: StateMaskError) -> Self {
        Self::StateMask(value)
    }
}

impl fmt::Display for SleepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TreeIndexOutOfBounds { tree, tree_count } => {
                write!(f, "tree {tree} out of bounds for ntree={tree_count}")
            }
            Self::BodyIndexOutOfBounds { body, body_count } => {
                write!(f, "body {body} out of bounds for nbody={body_count}")
            }
            Self::CorruptedCycleLink {
                tree,
                next,
                tree_count,
            } => write!(
                f,
                "corrupted sleep cycle link at tree {tree}: next={next} (ntree={tree_count})"
            ),
            Self::CycleLengthExceeded {
                start_tree,
                tree_count,
            } => write!(
                f,
                "corrupted sleep cycle starting at tree {start_tree}: did not close within {tree_count} steps"
            ),
            Self::TreeNotAsleep { tree, value } => {
                write!(
                    f,
                    "tree {tree} is awake (tree_asleep={value}), not in a sleep cycle"
                )
            }
            Self::InvalidWakeValue { wakeval } => {
                write!(f, "wake countdown must be <= -1, got {wakeval}")
            }
            Self::InvalidTopology { reason } => write!(f, "invalid sleep topology: {reason}"),
            Self::InvalidConfig { reason } => write!(f, "invalid sleep config: {reason}"),
            Self::SliceLengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "sleep slice '{field}' length mismatch: expected {expected}, got {actual}"
            ),
            Self::NonFiniteInput { field, index } => {
                write!(f, "non-finite value in '{field}' at index {index}")
            }
            Self::InvalidSleepSnapshotWord { tree, bits } => write!(
                f,
                "invalid StateMask::SLEEP snapshot word for tree {tree} (bits={bits:#018x})"
            ),
            Self::SleepingTreeInActiveIsland { tree, island } => write!(
                f,
                "sleeping tree {tree} encountered inside active island {island}"
            ),
            Self::StateMask(err) => write!(f, "sleep StateMask error: {err}"),
        }
    }
}

impl core::error::Error for SleepError {}

/// Runtime configuration for per-tree sleeping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SleepConfig {
    /// Master enable switch (`false` wakes all sleeping trees and suppresses sleeping).
    pub enabled: bool,
    /// Weighted linear-equivalent velocity tolerance \[m/s\] (`max_k dof_length_m[k] * |qvel[k]| < tol`).
    pub sleep_tol_mps: f64,
    /// Number of consecutive quiet steps required before a tree becomes ready (`-1`).
    pub min_awake_steps: u32,
    /// Actuator `ctrl` delta above which an actuated tree wakes / resets its timer.
    pub actuator_change_tol: f64,
    /// External `qfrc_applied` / `xfrc_applied` magnitude above which a tree cannot sleep.
    pub force_zero_tol: f64,
}

impl Default for SleepConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            sleep_tol_mps: DEFAULT_SLEEP_TOLERANCE_MPS,
            min_awake_steps: DEFAULT_MIN_AWAKE_STEPS,
            actuator_change_tol: 0.0,
            force_zero_tol: 0.0,
        }
    }
}

impl SleepConfig {
    /// Canonical `tree_asleep` countdown assigned to a freshly woken or moving tree
    /// (`-(1 + min_awake_steps as i32)`).
    #[inline]
    #[must_use]
    pub const fn fully_awake_value(&self) -> i32 {
        let clamped = if self.min_awake_steps > MAX_MIN_AWAKE_STEPS {
            MAX_MIN_AWAKE_STEPS
        } else {
            self.min_awake_steps
        };
        -(1 + clamped as i32)
    }

    /// Validate all fields (finite, non-negative, overflow-safe hysteresis).
    pub fn validate(&self) -> Result<(), SleepError> {
        if !(self.sleep_tol_mps.is_finite() && self.sleep_tol_mps >= 0.0) {
            return Err(SleepError::InvalidConfig {
                reason: "sleep_tol_mps must be finite and >= 0.0",
            });
        }
        if self.min_awake_steps > MAX_MIN_AWAKE_STEPS {
            return Err(SleepError::InvalidConfig {
                reason: "min_awake_steps exceeds MAX_MIN_AWAKE_STEPS",
            });
        }
        if !(self.actuator_change_tol.is_finite() && self.actuator_change_tol >= 0.0) {
            return Err(SleepError::InvalidConfig {
                reason: "actuator_change_tol must be finite and >= 0.0",
            });
        }
        if !(self.force_zero_tol.is_finite() && self.force_zero_tol >= 0.0) {
            return Err(SleepError::InvalidConfig {
                reason: "force_zero_tol must be finite and >= 0.0",
            });
        }
        Ok(())
    }
}

/// Static immutable per-tree slice descriptor inside [`SleepTopology`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeSleepDesc {
    /// First body index owned by this tree.
    pub body_start: usize,
    /// Number of contiguous bodies owned by this tree.
    pub body_count: usize,
    /// First generalized position (`qpos`) index owned by this tree.
    pub qpos_start: usize,
    /// Number of contiguous `qpos` scalars owned by this tree.
    pub qpos_count: usize,
    /// First generalized velocity (`qvel`) index owned by this tree.
    pub dof_start: usize,
    /// Number of contiguous velocity DOFs owned by this tree.
    pub dof_count: usize,
    /// Per-tree sleep admission policy.
    pub policy: SleepPolicy,
}

/// Validated static model topology for multi-tree sleeping and awake-list construction.
#[derive(Clone, Debug, PartialEq)]
pub struct SleepTopology {
    trees: Vec<TreeSleepDesc>,
    body_tree_id: Vec<i32>,
    body_parent_id: Vec<usize>,
    body_root_id: Vec<usize>,
    body_is_mocap: Vec<bool>,
    dof_body_id: Vec<usize>,
    dof_length_m: Vec<f64>,
    actuator_tree_id: Vec<i32>,
    nq: usize,
}

impl SleepTopology {
    /// Construct and validate a multi-tree sleep topology.
    ///
    /// - Every `dof_length_m[k]` must be finite and strictly positive (`1.0` for
    ///   slide/translational DOFs, characteristic subtree radius `[m]` for
    ///   revolute/ball/angular DOFs).
    /// - Static world and mocap bodies carry `body_tree_id[b] == -1`.
    /// - Mocap status is checked on `body_root_id[b]` (matching MuJoCo `engine_sleep.c:66`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        trees: Vec<TreeSleepDesc>,
        body_tree_id: Vec<i32>,
        body_parent_id: Vec<usize>,
        body_root_id: Vec<usize>,
        body_is_mocap: Vec<bool>,
        dof_body_id: Vec<usize>,
        dof_length_m: Vec<f64>,
        actuator_tree_id: Vec<i32>,
        nq: usize,
    ) -> Result<Self, SleepError> {
        let ntree = trees.len();
        if ntree > i32::MAX as usize {
            return Err(SleepError::InvalidTopology {
                reason: "ntree exceeds i32::MAX",
            });
        }
        let nbody = body_tree_id.len();
        let nv = dof_body_id.len();
        if body_parent_id.len() != nbody
            || body_root_id.len() != nbody
            || body_is_mocap.len() != nbody
        {
            return Err(SleepError::InvalidTopology {
                reason: "body_parent_id, body_root_id, and body_is_mocap must match body_tree_id length",
            });
        }
        if dof_length_m.len() != nv {
            return Err(SleepError::InvalidTopology {
                reason: "dof_length_m length must match dof_body_id length",
            });
        }
        for (k, &len) in dof_length_m.iter().enumerate() {
            if !(len.is_finite() && len > 0.0) {
                return Err(SleepError::NonFiniteInput {
                    field: "dof_length_m",
                    index: k,
                });
            }
        }
        for &b in &dof_body_id {
            if b >= nbody {
                return Err(SleepError::InvalidTopology {
                    reason: "dof_body_id entry out of bounds",
                });
            }
        }
        for b in 0..nbody {
            let t = body_tree_id[b];
            if t < STATIC_BODY_TREE || (t >= 0 && (t as usize) >= ntree) {
                return Err(SleepError::InvalidTopology {
                    reason: "body_tree_id entry out of bounds",
                });
            }
            if body_parent_id[b] >= nbody || body_root_id[b] >= nbody {
                return Err(SleepError::InvalidTopology {
                    reason: "body_parent_id or body_root_id entry out of bounds",
                });
            }
        }
        for &at in &actuator_tree_id {
            if at < STATIC_BODY_TREE || (at >= 0 && (at as usize) >= ntree) {
                return Err(SleepError::InvalidTopology {
                    reason: "actuator_tree_id entry out of bounds",
                });
            }
        }
        for desc in &trees {
            let b_end = desc.body_start.checked_add(desc.body_count).ok_or(
                SleepError::InvalidTopology {
                    reason: "tree body range overflow",
                },
            )?;
            let q_end = desc.qpos_start.checked_add(desc.qpos_count).ok_or(
                SleepError::InvalidTopology {
                    reason: "tree qpos range overflow",
                },
            )?;
            let d_end =
                desc.dof_start
                    .checked_add(desc.dof_count)
                    .ok_or(SleepError::InvalidTopology {
                        reason: "tree dof range overflow",
                    })?;
            if b_end > nbody || q_end > nq || d_end > nv {
                return Err(SleepError::InvalidTopology {
                    reason: "tree slice range exceeds nbody, nq, or nv",
                });
            }
        }
        Ok(Self {
            trees,
            body_tree_id,
            body_parent_id,
            body_root_id,
            body_is_mocap,
            dof_body_id,
            dof_length_m,
            actuator_tree_id,
            nq,
        })
    }

    /// Convenience constructor wrapping a single compiled [`ArticulatedModel`]
    /// (compatible with `.28`'s [`ArticulatedData`] layout: `nbody = link_count`,
    /// `ntree = 1`, `nu = actuator_count`).
    pub fn for_articulated_model(
        model: &ArticulatedModel,
        free_floating: bool,
        dof_length_m: Vec<f64>,
        actuator_count: usize,
        policy: SleepPolicy,
    ) -> Result<Self, SleepError> {
        let nbody = model.link_count();
        let joint_dofs = model.dof_count();
        let nq = if free_floating {
            joint_dofs + 7
        } else {
            joint_dofs
        };
        let nv = if free_floating {
            joint_dofs + 6
        } else {
            joint_dofs
        };
        if nbody == 0 {
            return Err(SleepError::InvalidTopology {
                reason: "ArticulatedModel has zero links",
            });
        }
        let body_tree_id = vec![0i32; nbody];
        let mut body_parent_id = Vec::with_capacity(nbody);
        for i in 0..nbody {
            body_parent_id.push(model.links()[i].parent().unwrap_or(0));
        }
        let body_root_id = vec![0usize; nbody];
        let body_is_mocap = vec![false; nbody];
        let mut dof_body_id = Vec::with_capacity(nv);
        if free_floating {
            dof_body_id.extend([0usize; 6]);
        }
        for i in 0..nbody {
            let link_dofs = model.links()[i].joint().dof_count();
            for _ in 0..link_dofs {
                dof_body_id.push(i);
            }
        }
        let trees = vec![TreeSleepDesc {
            body_start: 0,
            body_count: nbody,
            qpos_start: 0,
            qpos_count: nq,
            dof_start: 0,
            dof_count: nv,
            policy,
        }];
        let actuator_tree_id = vec![0i32; actuator_count];
        Self::new(
            trees,
            body_tree_id,
            body_parent_id,
            body_root_id,
            body_is_mocap,
            dof_body_id,
            dof_length_m,
            actuator_tree_id,
            nq,
        )
    }

    /// Number of dynamic kinematic trees.
    #[inline]
    #[must_use]
    pub fn ntree(&self) -> usize {
        self.trees.len()
    }

    /// Total number of bodies (static world + mocap + dynamic).
    #[inline]
    #[must_use]
    pub fn nbody(&self) -> usize {
        self.body_tree_id.len()
    }

    /// Total generalized position scalar count (`qpos.len()`).
    #[inline]
    #[must_use]
    pub const fn nq(&self) -> usize {
        self.nq
    }

    /// Total generalized velocity DOF count (`qvel.len()`).
    #[inline]
    #[must_use]
    pub fn nv(&self) -> usize {
        self.dof_body_id.len()
    }

    /// Total actuator control scalar count (`ctrl.len()`).
    #[inline]
    #[must_use]
    pub fn nu(&self) -> usize {
        self.actuator_tree_id.len()
    }

    /// Per-tree descriptors.
    #[inline]
    #[must_use]
    pub fn trees(&self) -> &[TreeSleepDesc] {
        &self.trees
    }

    /// Per-body owning tree ID (`-1` for static world or mocap bodies).
    #[inline]
    #[must_use]
    pub fn body_tree_id(&self) -> &[i32] {
        &self.body_tree_id
    }

    /// Per-body mocap flag.
    #[inline]
    #[must_use]
    pub fn body_is_mocap(&self) -> &[bool] {
        &self.body_is_mocap
    }

    /// Per-DOF characteristic length weights \[m\] (`1.0` for slides, subtree radius for angular DOFs).
    #[inline]
    #[must_use]
    pub fn dof_length_m(&self) -> &[f64] {
        &self.dof_length_m
    }

    /// Per-actuator target tree ID (`-1` if unattached).
    #[inline]
    #[must_use]
    pub fn actuator_tree_id(&self) -> &[i32] {
        &self.actuator_tree_id
    }

    /// Update a single tree's sleep policy in place.
    pub fn set_tree_policy(&mut self, tree: usize, policy: SleepPolicy) -> Result<(), SleepError> {
        let ntree = self.trees.len();
        let desc = self
            .trees
            .get_mut(tree)
            .ok_or(SleepError::TreeIndexOutOfBounds {
                tree,
                tree_count: ntree,
            })?;
        desc.policy = policy;
        Ok(())
    }
}

/// Compact awake index lists derived from `tree_asleep` (`engine_sleep.c:34-102`).
///
/// Consumed by kinematics, CRBA, constraints, SAP broadphase, and non-history sensors
/// to skip sleeping bodies and DOFs in tight loops.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AwakeIndexLists {
    /// Per-tree awake flag (`tree_asleep[t] < 0`).
    pub tree_awake: Vec<bool>,
    /// Per-body status (`Static`, `Asleep`, or `Awake`).
    pub body_status: Vec<BodySleepStatus>,
    /// Indices of all non-sleeping bodies (`Static` + `Awake` + mocap).
    pub body_awake_ind: Vec<usize>,
    /// Indices of non-root bodies (`i > 0`) whose kinematic parent is not asleep.
    pub parent_awake_ind: Vec<usize>,
    /// Indices of velocity DOFs belonging to awake dynamic bodies.
    pub dof_awake_ind: Vec<usize>,
    /// Count of awake dynamic trees.
    pub ntree_awake: usize,
}

impl AwakeIndexLists {
    /// Pre-allocate exact capacity for `ntree`, `nbody`, and `nv`.
    #[must_use]
    pub fn with_capacity(ntree: usize, nbody: usize, nv: usize) -> Self {
        Self {
            tree_awake: Vec::with_capacity(ntree),
            body_status: Vec::with_capacity(nbody),
            body_awake_ind: Vec::with_capacity(nbody),
            parent_awake_ind: Vec::with_capacity(nbody),
            dof_awake_ind: Vec::with_capacity(nv),
            ntree_awake: 0,
        }
    }

    /// Recompute all compact index lists from `tree_asleep` without allocating once warmed.
    pub fn refresh(
        &mut self,
        topo: &SleepTopology,
        tree_asleep: &[i32],
        static_awake: bool,
    ) -> Result<(), SleepError> {
        let ntree = topo.ntree();
        if tree_asleep.len() != ntree {
            return Err(SleepError::SliceLengthMismatch {
                field: "tree_asleep",
                expected: ntree,
                actual: tree_asleep.len(),
            });
        }
        let nbody = topo.nbody();
        let nv = topo.nv();

        self.tree_awake.clear();
        let mut ntree_awake = 0usize;
        for &val in tree_asleep {
            let awake = val < 0;
            self.tree_awake.push(awake);
            if awake {
                ntree_awake += 1;
            }
        }
        self.ntree_awake = ntree_awake;

        self.body_status.clear();
        self.body_awake_ind.clear();
        self.parent_awake_ind.clear();
        for b in 0..nbody {
            let tid = topo.body_tree_id[b];
            let status = if tid < 0 {
                if topo.body_is_mocap[topo.body_root_id[b]] {
                    BodySleepStatus::Awake
                } else if static_awake {
                    BodySleepStatus::Awake
                } else {
                    BodySleepStatus::Static
                }
            } else if self.tree_awake[tid as usize] {
                BodySleepStatus::Awake
            } else {
                BodySleepStatus::Asleep
            };
            self.body_status.push(status);
            if status != BodySleepStatus::Asleep {
                self.body_awake_ind.push(b);
            }
        }
        // Second loop handles arbitrary parent ordering cleanly (matches L86 for topological order).
        for b in 1..nbody {
            if self.body_status[topo.body_parent_id[b]] != BodySleepStatus::Asleep {
                self.parent_awake_ind.push(b);
            }
        }

        self.dof_awake_ind.clear();
        for d in 0..nv {
            let b = topo.dof_body_id[d];
            if topo.body_tree_id[b] >= 0 && self.body_status[b] == BodySleepStatus::Awake {
                self.dof_awake_ind.push(d);
            }
        }
        Ok(())
    }

    /// Returns `true` if a non-history sensor referencing `obj_body` and optional
    /// `ref_body` must be evaluated on this step (skip when all dynamic endpoints sleep).
    #[inline]
    #[must_use]
    pub fn should_eval_sensor(&self, obj_body: Option<usize>, ref_body: Option<usize>) -> bool {
        match (obj_body, ref_body) {
            (None, None) => true,
            (Some(b), None) | (None, Some(b)) => {
                self.body_status.get(b).copied() != Some(BodySleepStatus::Asleep)
            }
            (Some(a), Some(b)) => {
                let sa = self.body_status.get(a).copied();
                let sb = self.body_status.get(b).copied();
                sa == Some(BodySleepStatus::Awake) || sb == Some(BodySleepStatus::Awake)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Standalone dimension-weighted velocity & circular-cycle primitives
// ---------------------------------------------------------------------------

/// Dimensionally weighted infinity-norm velocity threshold (`engine_sleep.c:113-122`).
///
/// Checks `max_k (dof_length_m[k] * |qvel[k]|) < tol_mps` (`qvel[k] == 0.0` when
/// `tol_mps == 0.0`). Refuses non-finite `qvel`, `dof_length_m`, or `tol_mps` so
/// `NaN` can never falsely pass the threshold.
pub fn weighted_velocity_below_tol(
    qvel: &[f64],
    dof_length_m: &[f64],
    tol_mps: f64,
) -> Result<bool, SleepError> {
    if qvel.len() != dof_length_m.len() {
        return Err(SleepError::SliceLengthMismatch {
            field: "qvel",
            expected: dof_length_m.len(),
            actual: qvel.len(),
        });
    }
    if !(tol_mps.is_finite() && tol_mps >= 0.0) {
        return Err(SleepError::InvalidConfig {
            reason: "tol_mps must be finite and >= 0.0",
        });
    }
    for (k, (&v, &w)) in qvel.iter().zip(dof_length_m.iter()).enumerate() {
        if !v.is_finite() {
            return Err(SleepError::NonFiniteInput {
                field: "qvel",
                index: k,
            });
        }
        if !(w.is_finite() && w > 0.0) {
            return Err(SleepError::NonFiniteInput {
                field: "dof_length_m",
                index: k,
            });
        }
        let weighted = w * v.abs();
        if tol_mps == 0.0 {
            if v != 0.0 {
                return Ok(false);
            }
        } else if weighted >= tol_mps {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Return the canonical (smallest) tree index in the sleeping cycle containing
/// `start`, validating links and step count `<= ntree` (`engine_sleep.c:157-186`).
///
/// Fails closed on out-of-bounds links, awake links inside a cycle, or non-returning
/// lassos (never loops forever).
pub fn sleep_cycle_canonical_id(tree_asleep: &[i32], start: usize) -> Result<usize, SleepError> {
    let ntree = tree_asleep.len();
    if start >= ntree {
        return Err(SleepError::TreeIndexOutOfBounds {
            tree: start,
            tree_count: ntree,
        });
    }
    if tree_asleep[start] < 0 {
        return Err(SleepError::TreeNotAsleep {
            tree: start,
            value: tree_asleep[start],
        });
    }

    let mut smallest = start;
    let mut current = start;
    let mut steps = 0usize;
    loop {
        if steps >= ntree {
            return Err(SleepError::CycleLengthExceeded {
                start_tree: start,
                tree_count: ntree,
            });
        }
        let next = tree_asleep[current];
        if next < 0 || (next as usize) >= ntree {
            return Err(SleepError::CorruptedCycleLink {
                tree: current,
                next,
                tree_count: ntree,
            });
        }
        let next_u = next as usize;
        if next_u < smallest {
            smallest = next_u;
        }
        current = next_u;
        steps += 1;
        if current == start {
            return Ok(smallest);
        }
    }
}

/// Validate **every** sleeping cycle inside `tree_asleep` (no dangling awake links,
/// no out-of-range indices, no rho/lasso structures, every sleeping node lies on a
/// pure directed cycle of length `1..=ntree`).
pub fn validate_sleep_cycles(tree_asleep: &[i32]) -> Result<(), SleepError> {
    for (i, &val) in tree_asleep.iter().enumerate() {
        if val >= 0 {
            let _ = sleep_cycle_canonical_id(tree_asleep, i)?;
        }
    }
    Ok(())
}

/// Atomically wake `tree` and its entire circular sleeping cycle in `O(|cycle|)`
/// (`engine_sleep.c:211-271`).
///
/// Validates the full cycle **before** modifying `tree_asleep`, so any corruption
/// returns `Err` without leaving a half-woken torn cycle. If `tree` is already
/// awake (`< 0`), strengthens its countdown via `min(current, wakeval)` and
/// returns `Ok(0)`.
pub fn wake_island_cycle(
    tree_asleep: &mut [i32],
    tree: usize,
    wakeval: i32,
) -> Result<usize, SleepError> {
    let ntree = tree_asleep.len();
    if tree >= ntree {
        return Err(SleepError::TreeIndexOutOfBounds {
            tree,
            tree_count: ntree,
        });
    }
    if wakeval >= 0 {
        return Err(SleepError::InvalidWakeValue { wakeval });
    }
    if tree_asleep[tree] < 0 {
        tree_asleep[tree] = tree_asleep[tree].min(wakeval);
        return Ok(0);
    }

    // Read-only validation guarantees atomic fail-closed behavior before any write.
    let _ = sleep_cycle_canonical_id(tree_asleep, tree)?;

    let mut current = tree;
    let mut woke = 0usize;
    loop {
        let next = tree_asleep[current] as usize;
        tree_asleep[current] = wakeval;
        woke += 1;
        current = next;
        if current == tree {
            break;
        }
    }
    Ok(woke)
}

/// Encode one `tree_asleep` `i32` losslessly into a finite IEEE-754 `f64` word.
#[inline]
#[must_use]
pub const fn encode_sleep_word(val: i32) -> f64 {
    val as f64
}

/// Decode one `StateMask::SLEEP` `f64` word back into an exact `i32`, refusing
/// non-finite, fractional, negative-zero-safe, or out-of-range words.
#[inline]
pub fn decode_sleep_word(tree: usize, word: f64) -> Result<i32, SleepError> {
    if !word.is_finite()
        || word.fract() != 0.0
        || word < f64::from(i32::MIN)
        || word > f64::from(i32::MAX)
    {
        return Err(SleepError::InvalidSleepSnapshotWord {
            tree,
            bits: word.to_bits(),
        });
    }
    Ok(word as i32)
}

// ---------------------------------------------------------------------------
// Per-world SleepState manager
// ---------------------------------------------------------------------------

/// Safe pointer-and-capacity snapshot of [`SleepState`] for zero-allocation checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SleepStateSnapshot {
    tree_asleep: (*const i32, usize),
    body_awake_ind: (*const usize, usize),
    parent_awake_ind: (*const usize, usize),
    dof_awake_ind: (*const usize, usize),
    last_ctrl: (*const f64, usize),
    frozen_qpos: (*const f64, usize),
}

/// Per-world zero-allocation sleeping-island state.
#[derive(Clone, Debug, PartialEq)]
pub struct SleepState {
    tree_asleep: Vec<i32>,
    awake: AwakeIndexLists,
    last_ctrl: Vec<f64>,
    frozen_qpos: Vec<f64>,
    decode_scratch: Vec<i32>,
}

impl SleepState {
    /// Allocate and initialize all trees as fully awake (`-(1 + min_awake_steps)`).
    pub fn new(topo: &SleepTopology, config: SleepConfig) -> Result<Self, SleepError> {
        config.validate()?;
        let ntree = topo.ntree();
        let tree_asleep = vec![config.fully_awake_value(); ntree];
        let mut awake = AwakeIndexLists::with_capacity(ntree, topo.nbody(), topo.nv());
        awake.refresh(topo, &tree_asleep, false)?;
        Ok(Self {
            tree_asleep,
            awake,
            last_ctrl: vec![0.0; topo.nu()],
            frozen_qpos: vec![0.0; topo.nq()],
            decode_scratch: Vec::with_capacity(ntree),
        })
    }

    /// Borrow the raw circular-linked-list `tree_asleep` slice (`< 0` awake, `>= 0` next in cycle).
    #[inline]
    #[must_use]
    pub fn tree_asleep(&self) -> &[i32] {
        &self.tree_asleep
    }

    /// Directly overwrite `tree_asleep` after validating every cycle (atomic fail-closed).
    pub fn set_tree_asleep(
        &mut self,
        topo: &SleepTopology,
        values: &[i32],
        current_qpos: &[f64],
        current_ctrl: &[f64],
    ) -> Result<(), SleepError> {
        if values.len() != topo.ntree() {
            return Err(SleepError::SliceLengthMismatch {
                field: "tree_asleep",
                expected: topo.ntree(),
                actual: values.len(),
            });
        }
        if current_qpos.len() != topo.nq() {
            return Err(SleepError::SliceLengthMismatch {
                field: "qpos",
                expected: topo.nq(),
                actual: current_qpos.len(),
            });
        }
        if current_ctrl.len() != topo.nu() {
            return Err(SleepError::SliceLengthMismatch {
                field: "ctrl",
                expected: topo.nu(),
                actual: current_ctrl.len(),
            });
        }
        validate_sleep_cycles(values)?;
        self.tree_asleep.copy_from_slice(values);
        self.frozen_qpos.copy_from_slice(current_qpos);
        self.last_ctrl.copy_from_slice(current_ctrl);
        self.awake.refresh(topo, &self.tree_asleep, false)
    }

    /// Borrow the precomputed compact [`AwakeIndexLists`].
    #[inline]
    #[must_use]
    pub const fn awake_lists(&self) -> &AwakeIndexLists {
        &self.awake
    }

    /// Returns `true` if dynamic `tree` is currently awake (`tree_asleep[tree] < 0`).
    #[inline]
    #[must_use]
    pub fn is_tree_awake(&self, tree: usize) -> bool {
        self.tree_asleep.get(tree).is_some_and(|&v| v < 0)
    }

    /// Returns `true` if dynamic `tree` is currently asleep (`tree_asleep[tree] >= 0`).
    #[inline]
    #[must_use]
    pub fn is_tree_asleep(&self, tree: usize) -> bool {
        self.tree_asleep.get(tree).is_some_and(|&v| v >= 0)
    }

    /// Capture current buffer base pointers and capacities (safe, zero `unsafe`).
    #[must_use]
    pub fn snapshot_ptrs(&self) -> SleepStateSnapshot {
        SleepStateSnapshot {
            tree_asleep: (self.tree_asleep.as_ptr(), self.tree_asleep.capacity()),
            body_awake_ind: (
                self.awake.body_awake_ind.as_ptr(),
                self.awake.body_awake_ind.capacity(),
            ),
            parent_awake_ind: (
                self.awake.parent_awake_ind.as_ptr(),
                self.awake.parent_awake_ind.capacity(),
            ),
            dof_awake_ind: (
                self.awake.dof_awake_ind.as_ptr(),
                self.awake.dof_awake_ind.capacity(),
            ),
            last_ctrl: (self.last_ctrl.as_ptr(), self.last_ctrl.capacity()),
            frozen_qpos: (self.frozen_qpos.as_ptr(), self.frozen_qpos.capacity()),
        }
    }

    /// Validate all sleeping cycles currently stored in `self.tree_asleep`.
    pub fn validate(&self) -> Result<(), SleepError> {
        validate_sleep_cycles(&self.tree_asleep)
    }

    /// Recompute [`AwakeIndexLists`] from `self.tree_asleep` without allocating.
    pub fn refresh_awake_lists(
        &mut self,
        topo: &SleepTopology,
        static_awake: bool,
    ) -> Result<(), SleepError> {
        self.awake.refresh(topo, &self.tree_asleep, static_awake)
    }

    /// Reset all trees to fully awake, seeding `last_ctrl` and `frozen_qpos`.
    pub fn wake_all(
        &mut self,
        topo: &SleepTopology,
        config: SleepConfig,
        current_ctrl: &[f64],
    ) -> Result<usize, SleepError> {
        config.validate()?;
        if current_ctrl.len() != topo.nu() {
            return Err(SleepError::SliceLengthMismatch {
                field: "ctrl",
                expected: topo.nu(),
                actual: current_ctrl.len(),
            });
        }
        let woke = self.tree_asleep.iter().filter(|&&v| v >= 0).count();
        self.tree_asleep.fill(config.fully_awake_value());
        self.last_ctrl.copy_from_slice(current_ctrl);
        self.awake.refresh(topo, &self.tree_asleep, false)?;
        Ok(woke)
    }

    /// Manually wake `tree` and its entire circular sleeping cycle.
    pub fn wake_tree(
        &mut self,
        topo: &SleepTopology,
        config: SleepConfig,
        tree: usize,
    ) -> Result<usize, SleepError> {
        config.validate()?;
        let woke = wake_island_cycle(&mut self.tree_asleep, tree, config.fully_awake_value())?;
        if woke > 0 {
            self.awake.refresh(topo, &self.tree_asleep, false)?;
        }
        Ok(woke)
    }

    /// Pre-step user/force/actuator wake sweep (`mj_wake`, `engine_sleep.c:330-363`):
    /// wakes any sleeping cycle whose policy forbids sleeping, whose `qpos` was
    /// manually mutated since sleeping, whose `qvel` became nonzero, that carries
    /// nonzero `qfrc_applied` / `xfrc_applied`, or whose actuator `ctrl` changed.
    ///
    /// Also resets the settle countdown of **awake** trees whose actuator `ctrl`
    /// changed during this step.
    #[allow(clippy::too_many_arguments)]
    pub fn wake_from_user_and_forces(
        &mut self,
        topo: &SleepTopology,
        config: SleepConfig,
        qpos: &[f64],
        qvel: &[f64],
        ctrl: &[f64],
        qfrc_applied: &[f64],
        xfrc_applied: &[f64],
    ) -> Result<usize, SleepError> {
        config.validate()?;
        check_state_slices(topo, qpos, qvel, ctrl, qfrc_applied, xfrc_applied)?;
        validate_sleep_cycles(&self.tree_asleep)?;

        let k_awake = config.fully_awake_value();
        if !config.enabled {
            return self.wake_all(topo, config, ctrl);
        }

        let mut total_woke = 0usize;

        // 1. Actuator control changes wake sleeping trees and reset awake hysteresis.
        for (ai, (&cur, &prev)) in ctrl.iter().zip(self.last_ctrl.iter()).enumerate() {
            if !cur.is_finite() {
                return Err(SleepError::NonFiniteInput {
                    field: "ctrl",
                    index: ai,
                });
            }
            let tid = topo.actuator_tree_id[ai];
            if tid < 0 {
                continue;
            }
            let changed = if config.actuator_change_tol == 0.0 {
                cur != prev
            } else {
                (cur - prev).abs() > config.actuator_change_tol
            };
            if changed {
                let tu = tid as usize;
                if self.tree_asleep[tu] >= 0 {
                    total_woke += wake_island_cycle(&mut self.tree_asleep, tu, k_awake)?;
                } else {
                    self.tree_asleep[tu] = k_awake;
                }
            }
        }
        self.last_ctrl.copy_from_slice(ctrl);

        // 2. Policy, manual qpos mutation, qvel mutation, and external wrench/force checks.
        for (t, desc) in topo.trees.iter().enumerate() {
            if self.tree_asleep[t] < 0 {
                continue;
            }
            let mut must_wake = !desc.policy.permits_sleep();

            if !must_wake {
                let q_end = desc.qpos_start + desc.qpos_count;
                for k in desc.qpos_start..q_end {
                    if !qpos[k].is_finite() {
                        return Err(SleepError::NonFiniteInput {
                            field: "qpos",
                            index: k,
                        });
                    }
                    if qpos[k] != self.frozen_qpos[k] {
                        must_wake = true;
                        break;
                    }
                }
            }

            if !must_wake {
                let d_end = desc.dof_start + desc.dof_count;
                let quiet_vel = weighted_velocity_below_tol(
                    &qvel[desc.dof_start..d_end],
                    &topo.dof_length_m[desc.dof_start..d_end],
                    0.0,
                )?;
                if !quiet_vel {
                    must_wake = true;
                }
            }

            if !must_wake
                && !forces_are_zero(desc, qfrc_applied, xfrc_applied, config.force_zero_tol)?
            {
                must_wake = true;
            }

            if must_wake {
                total_woke += wake_island_cycle(&mut self.tree_asleep, t, k_awake)?;
            }
        }

        if total_woke > 0 {
            self.awake.refresh(topo, &self.tree_asleep, false)?;
        }
        Ok(total_woke)
    }

    /// Wake sleeping cycles touched by contacts (`mj_wakeCollision`, `engine_sleep.c:403-451`).
    ///
    /// - Contact between a sleeping tree and an always-awake `mocap` body wakes the
    ///   entire sleeping cycle to `fully_awake_value()`.
    /// - Contact between a sleeping tree and an awake dynamic tree wakes the entire
    ///   sleeping cycle using the awake tree's countdown (matching MuJoCo `L446`).
    /// - Unfiltered contact between two *distinct* sleeping cycles wakes both cycles;
    ///   internal contact within the same sleeping cycle is a no-op.
    pub fn wake_from_contacts(
        &mut self,
        topo: &SleepTopology,
        config: SleepConfig,
        contact_body_pairs: &[(usize, usize)],
    ) -> Result<usize, SleepError> {
        config.validate()?;
        if !config.enabled {
            return Ok(0);
        }
        validate_sleep_cycles(&self.tree_asleep)?;

        let nbody = topo.nbody();
        let k_awake = config.fully_awake_value();
        let mut total_woke = 0usize;

        for &(b1, b2) in contact_body_pairs {
            if b1 >= nbody {
                return Err(SleepError::BodyIndexOutOfBounds {
                    body: b1,
                    body_count: nbody,
                });
            }
            if b2 >= nbody {
                return Err(SleepError::BodyIndexOutOfBounds {
                    body: b2,
                    body_count: nbody,
                });
            }
            let t1 = topo.body_tree_id[b1];
            let t2 = topo.body_tree_id[b2];

            if t1 < 0 || t2 < 0 {
                let (tree, static_body) = if t1 < 0 { (t2, b1) } else { (t1, b2) };
                if tree >= 0 {
                    let tu = tree as usize;
                    let is_mocap = topo.body_is_mocap[topo.body_root_id[static_body]];
                    if is_mocap && self.tree_asleep[tu] >= 0 {
                        total_woke += wake_island_cycle(&mut self.tree_asleep, tu, k_awake)?;
                    }
                }
                continue;
            }

            let u1 = t1 as usize;
            let u2 = t2 as usize;
            let awake1 = self.tree_asleep[u1] < 0;
            let awake2 = self.tree_asleep[u2] < 0;
            match (awake1, awake2) {
                (true, true) => {}
                (true, false) => {
                    let wakeval = self.tree_asleep[u1];
                    total_woke += wake_island_cycle(&mut self.tree_asleep, u2, wakeval)?;
                }
                (false, true) => {
                    let wakeval = self.tree_asleep[u2];
                    total_woke += wake_island_cycle(&mut self.tree_asleep, u1, wakeval)?;
                }
                (false, false) => {
                    let c1 = sleep_cycle_canonical_id(&self.tree_asleep, u1)?;
                    let c2 = sleep_cycle_canonical_id(&self.tree_asleep, u2)?;
                    if c1 != c2 {
                        total_woke += wake_island_cycle(&mut self.tree_asleep, u1, k_awake)?;
                        total_woke += wake_island_cycle(&mut self.tree_asleep, u2, k_awake)?;
                    }
                }
            }
        }

        if total_woke > 0 {
            self.awake.refresh(topo, &self.tree_asleep, false)?;
        }
        Ok(total_woke)
    }

    /// Wake sleeping cycles linked by active bilateral equalities `(body_a, body_b, active)`
    /// (`mj_wakeEquality`, `engine_sleep.c:525-668`).
    pub fn wake_from_equalities(
        &mut self,
        topo: &SleepTopology,
        config: SleepConfig,
        equalities: &[(usize, usize, bool)],
    ) -> Result<usize, SleepError> {
        config.validate()?;
        if !config.enabled {
            return Ok(0);
        }
        validate_sleep_cycles(&self.tree_asleep)?;

        let nbody = topo.nbody();
        let k_awake = config.fully_awake_value();
        let mut total_woke = 0usize;

        for &(b1, b2, active) in equalities {
            if !active {
                continue;
            }
            if b1 >= nbody {
                return Err(SleepError::BodyIndexOutOfBounds {
                    body: b1,
                    body_count: nbody,
                });
            }
            if b2 >= nbody {
                return Err(SleepError::BodyIndexOutOfBounds {
                    body: b2,
                    body_count: nbody,
                });
            }
            let t1 = topo.body_tree_id[b1];
            let t2 = topo.body_tree_id[b2];
            if t1 == t2 {
                continue;
            }
            if t1 < 0 || t2 < 0 {
                let (tree, static_body) = if t1 < 0 { (t2, b1) } else { (t1, b2) };
                if tree >= 0 && topo.body_is_mocap[topo.body_root_id[static_body]] {
                    let tu = tree as usize;
                    if self.tree_asleep[tu] >= 0 {
                        total_woke += wake_island_cycle(&mut self.tree_asleep, tu, k_awake)?;
                    }
                }
                continue;
            }
            let u1 = t1 as usize;
            let u2 = t2 as usize;
            let a1 = self.tree_asleep[u1] < 0;
            let a2 = self.tree_asleep[u2] < 0;
            match (a1, a2) {
                (true, true) => {}
                (true, false) => {
                    total_woke += wake_island_cycle(&mut self.tree_asleep, u2, k_awake)?;
                }
                (false, true) => {
                    total_woke += wake_island_cycle(&mut self.tree_asleep, u1, k_awake)?;
                }
                (false, false) => {
                    let c1 = sleep_cycle_canonical_id(&self.tree_asleep, u1)?;
                    let c2 = sleep_cycle_canonical_id(&self.tree_asleep, u2)?;
                    if c1 != c2 {
                        total_woke += wake_island_cycle(&mut self.tree_asleep, u1, k_awake)?;
                        total_woke += wake_island_cycle(&mut self.tree_asleep, u2, k_awake)?;
                    }
                }
            }
        }

        if total_woke > 0 {
            self.awake.refresh(topo, &self.tree_asleep, false)?;
        }
        Ok(total_woke)
    }

    /// Wake sleeping cycles coupled by active two- or multi-tree tendons `(trees, active)`
    /// (`mj_wakeTendon`, `engine_sleep.c:456-521`).
    pub fn wake_from_tendons(
        &mut self,
        topo: &SleepTopology,
        config: SleepConfig,
        tendons: &[(&[i32], bool)],
    ) -> Result<usize, SleepError> {
        config.validate()?;
        if !config.enabled {
            return Ok(0);
        }
        validate_sleep_cycles(&self.tree_asleep)?;

        let ntree = topo.ntree();
        let k_awake = config.fully_awake_value();
        let mut total_woke = 0usize;

        for &(trees, active) in tendons {
            if !active || trees.len() < 2 {
                continue;
            }
            let mut any_awake = false;
            let mut wakeval = -1i32;
            let mut first_cycle: Option<usize> = None;
            let mut multiple_cycles = false;

            for &t in trees {
                if t < 0 {
                    continue;
                }
                let tu = t as usize;
                if tu >= ntree {
                    return Err(SleepError::TreeIndexOutOfBounds {
                        tree: tu,
                        tree_count: ntree,
                    });
                }
                if self.tree_asleep[tu] < 0 {
                    any_awake = true;
                    wakeval = wakeval.min(self.tree_asleep[tu]);
                } else {
                    let cid = sleep_cycle_canonical_id(&self.tree_asleep, tu)?;
                    match first_cycle {
                        None => first_cycle = Some(cid),
                        Some(prev) if prev != cid => multiple_cycles = true,
                        Some(_) => {}
                    }
                }
            }

            if any_awake || multiple_cycles {
                let target_wake = if any_awake { wakeval } else { k_awake };
                for &t in trees {
                    if t >= 0 {
                        let tu = t as usize;
                        if self.tree_asleep[tu] >= 0 {
                            total_woke +=
                                wake_island_cycle(&mut self.tree_asleep, tu, target_wake)?;
                        }
                    }
                }
            }
        }

        if total_woke > 0 {
            self.awake.refresh(topo, &self.tree_asleep, false)?;
        }
        Ok(total_woke)
    }

    /// Post-step hysteresis tick & island sleep formation (`mj_sleep`, `engine_sleep.c:719-789`).
    ///
    /// - Awake trees passing policy, zero-force, and dimensionally weighted velocity
    ///   (`< sleep_tol_mps`) increment `tree_asleep[t]` toward `-1`; others reset to
    ///   `fully_awake_value()`.
    /// - Any discovered island whose member trees are **all** at `-1` is linked into
    ///   a single circular cycle `trees[0] -> trees[1] -> ... -> trees[n-1] -> trees[0]`,
    ///   its `qvel` (and optional `qacc`) are zeroed, and its `frozen_qpos` is recorded.
    /// - Any unconstrained tree at `-1` sleeps as a 1-node self-cycle `t -> t`.
    /// - Returns the number of newly slept trees. Zero heap allocations once warmed.
    #[allow(clippy::too_many_arguments)]
    pub fn step_sleep(
        &mut self,
        topo: &SleepTopology,
        config: SleepConfig,
        islands: &IslandWorkspace,
        qpos: &[f64],
        qvel: &mut [f64],
        mut qacc: Option<&mut [f64]>,
        qfrc_applied: &[f64],
        xfrc_applied: &[f64],
    ) -> Result<usize, SleepError> {
        config.validate()?;
        if !config.enabled {
            return Ok(0);
        }
        let ntree = topo.ntree();
        if islands.ntree() != ntree {
            return Err(SleepError::SliceLengthMismatch {
                field: "islands.ntree",
                expected: ntree,
                actual: islands.ntree(),
            });
        }
        if qpos.len() != topo.nq() {
            return Err(SleepError::SliceLengthMismatch {
                field: "qpos",
                expected: topo.nq(),
                actual: qpos.len(),
            });
        }
        if qvel.len() != topo.nv() {
            return Err(SleepError::SliceLengthMismatch {
                field: "qvel",
                expected: topo.nv(),
                actual: qvel.len(),
            });
        }
        if let Some(ref acc) = qacc
            && acc.len() != topo.nv()
        {
            return Err(SleepError::SliceLengthMismatch {
                field: "qacc",
                expected: topo.nv(),
                actual: acc.len(),
            });
        }
        if qfrc_applied.len() != topo.nv() {
            return Err(SleepError::SliceLengthMismatch {
                field: "qfrc_applied",
                expected: topo.nv(),
                actual: qfrc_applied.len(),
            });
        }
        if xfrc_applied.len() != 6 * topo.nbody() {
            return Err(SleepError::SliceLengthMismatch {
                field: "xfrc_applied",
                expected: 6 * topo.nbody(),
                actual: xfrc_applied.len(),
            });
        }

        validate_sleep_cycles(&self.tree_asleep)?;

        if islands.niefc() > 0 && islands.nisland() == 0 {
            return Ok(0);
        }

        // 1. Update hysteresis countdown on every currently awake tree.
        let k_awake = config.fully_awake_value();
        for (t, desc) in topo.trees.iter().enumerate() {
            if self.tree_asleep[t] >= 0 {
                continue;
            }
            let can = desc.policy.permits_sleep()
                && forces_are_zero(desc, qfrc_applied, xfrc_applied, config.force_zero_tol)?
                && weighted_velocity_below_tol(
                    &qvel[desc.dof_start..desc.dof_start + desc.dof_count],
                    &topo.dof_length_m[desc.dof_start..desc.dof_start + desc.dof_count],
                    config.sleep_tol_mps,
                )?;
            if can {
                if self.tree_asleep[t] < -1 {
                    self.tree_asleep[t] += 1;
                }
            } else {
                self.tree_asleep[t] = k_awake;
            }
        }

        let mut nslept = 0usize;

        // 2. Put whole constrained islands to sleep when every member reached -1.
        for isl in 0..islands.nisland() {
            let members = islands.island_trees(isl);
            let mut all_ready = !members.is_empty();
            for &t in members {
                let v = self.tree_asleep[t];
                if v >= 0 {
                    return Err(SleepError::SleepingTreeInActiveIsland {
                        tree: t,
                        island: isl,
                    });
                }
                if v < -1 {
                    all_ready = false;
                }
            }
            if all_ready {
                sleep_tree_group(
                    &mut self.tree_asleep,
                    &mut self.frozen_qpos,
                    topo,
                    members,
                    qpos,
                    qvel,
                    qacc.as_deref_mut(),
                );
                nslept += members.len();
            }
        }

        // 3. Sleep unconstrained trees ready at -1 as 1-node self-cycles.
        for &t in islands.unconstrained_trees() {
            if self.tree_asleep[t] == -1 {
                sleep_tree_group(
                    &mut self.tree_asleep,
                    &mut self.frozen_qpos,
                    topo,
                    &[t],
                    qpos,
                    qvel,
                    qacc.as_deref_mut(),
                );
                nslept += 1;
            }
        }

        if nslept > 0 {
            self.awake.refresh(topo, &self.tree_asleep, false)?;
        }
        Ok(nslept)
    }

    /// Pack `tree_asleep` into `out` (`out.len() == ntree`) as exact finite
    /// `f64` words compatible with `StateMask::SLEEP`. Zero heap allocation.
    pub fn pack_sleep_words(&self, out: &mut [f64]) -> Result<usize, SleepError> {
        let ntree = self.tree_asleep.len();
        if out.len() != ntree {
            return Err(SleepError::SliceLengthMismatch {
                field: "sleep_words",
                expected: ntree,
                actual: out.len(),
            });
        }
        for (dst, &val) in out.iter_mut().zip(self.tree_asleep.iter()) {
            *dst = encode_sleep_word(val);
        }
        Ok(ntree)
    }

    /// Atomically decode, cycle-validate, and restore `tree_asleep` from a
    /// `StateMask::SLEEP` buffer (`src.len() == ntree`), synchronizing
    /// `frozen_qpos` and `last_ctrl` from the restored `current_qpos` and
    /// `current_ctrl` slices and rebuilding [`AwakeIndexLists`].
    ///
    /// Zero heap allocations once warmed; leaves `self` unchanged on `Err`.
    pub fn unpack_sleep_words(
        &mut self,
        topo: &SleepTopology,
        src: &[f64],
        current_qpos: &[f64],
        current_ctrl: &[f64],
    ) -> Result<(), SleepError> {
        let ntree = topo.ntree();
        if src.len() != ntree {
            return Err(SleepError::SliceLengthMismatch {
                field: "sleep_words",
                expected: ntree,
                actual: src.len(),
            });
        }
        if current_qpos.len() != topo.nq() {
            return Err(SleepError::SliceLengthMismatch {
                field: "qpos",
                expected: topo.nq(),
                actual: current_qpos.len(),
            });
        }
        if current_ctrl.len() != topo.nu() {
            return Err(SleepError::SliceLengthMismatch {
                field: "ctrl",
                expected: topo.nu(),
                actual: current_ctrl.len(),
            });
        }
        self.decode_scratch.clear();
        for (t, &word) in src.iter().enumerate() {
            self.decode_scratch.push(decode_sleep_word(t, word)?);
        }
        validate_sleep_cycles(&self.decode_scratch)?;
        self.tree_asleep.copy_from_slice(&self.decode_scratch);
        self.frozen_qpos.copy_from_slice(current_qpos);
        self.last_ctrl.copy_from_slice(current_ctrl);
        self.awake.refresh(topo, &self.tree_asleep, false)
    }

    /// Write `tree_asleep` into `.28`'s [`ArticulatedData::sleep`] slice prior
    /// to calling `data.get_state(StateMask::SLEEP | ...)` or `StateMask::INTEGRATION`.
    pub fn sync_to_data(&self, data: &mut ArticulatedData) -> Result<usize, SleepError> {
        self.pack_sleep_words(&mut data.sleep)
    }

    /// Restore `self` atomically from `.28`'s [`ArticulatedData`] after calling
    /// `data.set_state(StateMask::INTEGRATION, ...)` (or `StateMask::SLEEP`).
    pub fn restore_from_data(
        &mut self,
        topo: &SleepTopology,
        data: &ArticulatedData,
    ) -> Result<(), SleepError> {
        self.unpack_sleep_words(topo, &data.sleep, &data.qpos, &data.ctrl)
    }
}

fn sleep_tree_group(
    tree_asleep: &mut [i32],
    frozen_qpos: &mut [f64],
    topo: &SleepTopology,
    members: &[usize],
    qpos: &[f64],
    qvel: &mut [f64],
    mut qacc: Option<&mut [f64]>,
) {
    let n = members.len();
    for (idx, &cur) in members.iter().enumerate() {
        let next = if idx + 1 == n {
            members[0]
        } else {
            members[idx + 1]
        };
        tree_asleep[cur] = next as i32;

        let desc = topo.trees[cur];
        let q_range = desc.qpos_start..desc.qpos_start + desc.qpos_count;
        frozen_qpos[q_range.clone()].copy_from_slice(&qpos[q_range]);

        let d_range = desc.dof_start..desc.dof_start + desc.dof_count;
        qvel[d_range.clone()].fill(0.0);
        if let Some(ref mut acc) = qacc {
            acc[d_range].fill(0.0);
        }
    }
}

fn check_state_slices(
    topo: &SleepTopology,
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
    qfrc_applied: &[f64],
    xfrc_applied: &[f64],
) -> Result<(), SleepError> {
    if qpos.len() != topo.nq() {
        return Err(SleepError::SliceLengthMismatch {
            field: "qpos",
            expected: topo.nq(),
            actual: qpos.len(),
        });
    }
    if qvel.len() != topo.nv() {
        return Err(SleepError::SliceLengthMismatch {
            field: "qvel",
            expected: topo.nv(),
            actual: qvel.len(),
        });
    }
    if ctrl.len() != topo.nu() {
        return Err(SleepError::SliceLengthMismatch {
            field: "ctrl",
            expected: topo.nu(),
            actual: ctrl.len(),
        });
    }
    if qfrc_applied.len() != topo.nv() {
        return Err(SleepError::SliceLengthMismatch {
            field: "qfrc_applied",
            expected: topo.nv(),
            actual: qfrc_applied.len(),
        });
    }
    if xfrc_applied.len() != 6 * topo.nbody() {
        return Err(SleepError::SliceLengthMismatch {
            field: "xfrc_applied",
            expected: 6 * topo.nbody(),
            actual: xfrc_applied.len(),
        });
    }
    Ok(())
}

fn forces_are_zero(
    desc: &TreeSleepDesc,
    qfrc_applied: &[f64],
    xfrc_applied: &[f64],
    zero_tol: f64,
) -> Result<bool, SleepError> {
    let x_start = 6 * desc.body_start;
    let x_end = 6 * (desc.body_start + desc.body_count);
    for (idx, &w) in xfrc_applied[x_start..x_end].iter().enumerate() {
        if !w.is_finite() {
            return Err(SleepError::NonFiniteInput {
                field: "xfrc_applied",
                index: x_start + idx,
            });
        }
        if (zero_tol == 0.0 && w != 0.0) || (zero_tol > 0.0 && w.abs() > zero_tol) {
            return Ok(false);
        }
    }
    let q_start = desc.dof_start;
    let q_end = desc.dof_start + desc.dof_count;
    for (idx, &f) in qfrc_applied[q_start..q_end].iter().enumerate() {
        if !f.is_finite() {
            return Err(SleepError::NonFiniteInput {
                field: "qfrc_applied",
                index: q_start + idx,
            });
        }
        if (zero_tol == 0.0 && f != 0.0) || (zero_tol > 0.0 && f.abs() > zero_tol) {
            return Ok(false);
        }
    }
    Ok(true)
}
