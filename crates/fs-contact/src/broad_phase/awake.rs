//! Zero-allocation adapter mapping `tree_asleep` / [`AwakeBodyMask`] onto the
//! SAP broadphase's [`BodyFilterState`] sleep/mocap bits
//! (bead `frankensim-mujoco-robotics-k6d9k.31`).
//!
//! Ensures SAP skips sleeping-vs-sleeping and sleeping-vs-world-static pairs
//! while **retaining sleeping-vs-mocap pairs** so kinematic pusher motion wakes
//! resting stacks on the exact collision step.
//!
//! `#![forbid(unsafe_code)]`, zero heap allocations, zero `.mul_add`.

#![forbid(unsafe_code)]

use core::fmt;

use super::filter::{BodyFilterState, SleepState};
use super::sap::{SapBodyInput, SapCompositeBody};

/// Typed refusal returned by [`AwakeBodyMask`] adapters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AwakeAdapterError {
    /// A body slice length did not equal `body_tree_id.len()`.
    LengthMismatch {
        /// Name of the mismatched slice.
        field: &'static str,
        /// Expected body count.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// A body referenced a tree index `>= tree_asleep.len()` or `< -1`.
    TreeIndexOutOfBounds {
        /// Body index holding the invalid tree ID.
        body_index: usize,
        /// Invalid `body_tree_id[body_index]`.
        tree_id: i32,
        /// Available `tree_asleep.len()`.
        tree_count: usize,
    },
    /// Requested body index was `>= body_tree_id.len()`.
    BodyIndexOutOfBounds {
        /// Requested body index.
        body_index: usize,
        /// Available `body_tree_id.len()`.
        body_count: usize,
    },
}

impl fmt::Display for AwakeAdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "awake broadphase adapter '{field}' length mismatch: expected {expected}, got {actual}"
            ),
            Self::TreeIndexOutOfBounds {
                body_index,
                tree_id,
                tree_count,
            } => write!(
                f,
                "body {body_index} references tree {tree_id} out of bounds for ntree={tree_count}"
            ),
            Self::BodyIndexOutOfBounds {
                body_index,
                body_count,
            } => write!(
                f,
                "body index {body_index} out of bounds for nbody={body_count}"
            ),
        }
    }
}

impl core::error::Error for AwakeAdapterError {}

/// Classification counts reported by [`AwakeBodyMask`] synchronization helpers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AwakeSyncCounts {
    /// Dynamic bodies currently awake (`SleepState::Awake`).
    pub awake: usize,
    /// Dynamic bodies currently sleeping (`SleepState::Asleep`).
    pub asleep: usize,
    /// Non-mocap static world bodies (`SleepState::Static`, `!is_mocap`).
    pub static_world: usize,
    /// Kinematically driven mocap bodies (`SleepState::Static`, `is_mocap && weld_id != 0`),
    /// kept active against sleeping dynamic bodies in SAP.
    pub mocap: usize,
}

/// Borrowed view combining canonical circular-list `tree_asleep` (`< 0` awake,
/// `>= 0` asleep) with per-body `body_tree_id` (`-1` static/mocap, `0..ntree` dynamic).
#[derive(Clone, Copy, Debug)]
pub struct AwakeBodyMask<'a> {
    tree_asleep: &'a [i32],
    body_tree_id: &'a [i32],
}

impl<'a> AwakeBodyMask<'a> {
    /// Validate and construct a zero-copy [`AwakeBodyMask`].
    pub fn new(tree_asleep: &'a [i32], body_tree_id: &'a [i32]) -> Result<Self, AwakeAdapterError> {
        let ntree = tree_asleep.len();
        for (body_index, &tree_id) in body_tree_id.iter().enumerate() {
            if tree_id < -1 || (tree_id >= 0 && (tree_id as usize) >= ntree) {
                return Err(AwakeAdapterError::TreeIndexOutOfBounds {
                    body_index,
                    tree_id,
                    tree_count: ntree,
                });
            }
        }
        Ok(Self {
            tree_asleep,
            body_tree_id,
        })
    }

    /// Number of kinematic trees referenced by this mask.
    #[inline]
    #[must_use]
    pub const fn tree_count(&self) -> usize {
        self.tree_asleep.len()
    }

    /// Number of bodies covered by this mask.
    #[inline]
    #[must_use]
    pub const fn body_count(&self) -> usize {
        self.body_tree_id.len()
    }

    /// Borrow the underlying `tree_asleep` slice.
    #[inline]
    #[must_use]
    pub const fn tree_asleep(&self) -> &'a [i32] {
        self.tree_asleep
    }

    /// Borrow the underlying `body_tree_id` slice.
    #[inline]
    #[must_use]
    pub const fn body_tree_id(&self) -> &'a [i32] {
        self.body_tree_id
    }

    /// Returns `Some(true)` if `tree_id` is asleep (`>= 0`), `Some(false)` if awake (`< 0`).
    #[inline]
    #[must_use]
    pub fn is_tree_asleep(&self, tree_id: usize) -> Option<bool> {
        self.tree_asleep.get(tree_id).map(|&v| v >= 0)
    }

    /// Compute the [`SleepState`] for `body_index`.
    ///
    /// Static and mocap bodies (`body_tree_id[b] == -1`) map to [`SleepState::Static`]
    /// (mocap activity is carried by `BodyFilterState::is_mocap` with `weld_id != 0`,
    /// preserving sleeping-vs-mocap broadphase pairs).
    #[inline]
    pub fn sleep_state_for_body(&self, body_index: usize) -> Result<SleepState, AwakeAdapterError> {
        let Some(&tid) = self.body_tree_id.get(body_index) else {
            return Err(AwakeAdapterError::BodyIndexOutOfBounds {
                body_index,
                body_count: self.body_tree_id.len(),
            });
        };
        if tid < 0 {
            Ok(SleepState::Static)
        } else if self.tree_asleep[tid as usize] < 0 {
            Ok(SleepState::Awake)
        } else {
            Ok(SleepState::Asleep)
        }
    }

    /// Update `sleep_state` in place on a slice of [`BodyFilterState`] without
    /// allocating, preserving `is_mocap`, `weld_id`, `parent_weld_id`, and masks.
    pub fn apply_to_filter_states(
        &self,
        bodies: &mut [BodyFilterState],
    ) -> Result<AwakeSyncCounts, AwakeAdapterError> {
        if bodies.len() != self.body_tree_id.len() {
            return Err(AwakeAdapterError::LengthMismatch {
                field: "bodies",
                expected: self.body_tree_id.len(),
                actual: bodies.len(),
            });
        }
        let mut counts = AwakeSyncCounts::default();
        for (i, body) in bodies.iter_mut().enumerate() {
            update_one(body, self.body_tree_id[i], self.tree_asleep, &mut counts);
        }
        Ok(counts)
    }

    /// Update `filter.sleep_state` in place on a slice of [`SapBodyInput`] without
    /// allocating, preserving mocap flags so sleeping-vs-mocap pairs survive SAP.
    pub fn apply_to_sap_bodies(
        &self,
        bodies: &mut [SapBodyInput<'_>],
    ) -> Result<AwakeSyncCounts, AwakeAdapterError> {
        if bodies.len() != self.body_tree_id.len() {
            return Err(AwakeAdapterError::LengthMismatch {
                field: "sap_bodies",
                expected: self.body_tree_id.len(),
                actual: bodies.len(),
            });
        }
        let mut counts = AwakeSyncCounts::default();
        for (i, body) in bodies.iter_mut().enumerate() {
            update_one(
                &mut body.filter,
                self.body_tree_id[i],
                self.tree_asleep,
                &mut counts,
            );
        }
        Ok(counts)
    }

    /// Update `filter.sleep_state` in place on a slice of [`SapCompositeBody`]
    /// without allocating.
    pub fn apply_to_sap_composites(
        &self,
        bodies: &mut [SapCompositeBody<'_>],
    ) -> Result<AwakeSyncCounts, AwakeAdapterError> {
        if bodies.len() != self.body_tree_id.len() {
            return Err(AwakeAdapterError::LengthMismatch {
                field: "sap_composites",
                expected: self.body_tree_id.len(),
                actual: bodies.len(),
            });
        }
        let mut counts = AwakeSyncCounts::default();
        for (i, body) in bodies.iter_mut().enumerate() {
            update_one(
                &mut body.filter,
                self.body_tree_id[i],
                self.tree_asleep,
                &mut counts,
            );
        }
        Ok(counts)
    }
}

#[inline]
fn update_one(
    body: &mut BodyFilterState,
    tree_id: i32,
    tree_asleep: &[i32],
    counts: &mut AwakeSyncCounts,
) {
    if tree_id < 0 {
        body.sleep_state = SleepState::Static;
        if body.is_active_mocap() {
            counts.mocap += 1;
        } else {
            counts.static_world += 1;
        }
    } else if tree_asleep[tree_id as usize] < 0 {
        body.sleep_state = SleepState::Awake;
        counts.awake += 1;
    } else {
        body.sleep_state = SleepState::Asleep;
        counts.asleep += 1;
    }
}

/// Convenience zero-allocation helper mirroring [`AwakeBodyMask::apply_to_filter_states`].
pub fn sync_filter_sleep_states(
    tree_asleep: &[i32],
    body_tree_id: &[i32],
    bodies: &mut [BodyFilterState],
) -> Result<AwakeSyncCounts, AwakeAdapterError> {
    AwakeBodyMask::new(tree_asleep, body_tree_id)?.apply_to_filter_states(bodies)
}

/// Returns `true` when SAP sleep filtering skips `(a, b)`:
/// sleeping-vs-sleeping or sleeping-vs-world-static.
///
/// Returns `false` for sleeping-vs-awake and **sleeping-vs-mocap**.
#[inline]
#[must_use]
pub const fn should_skip_sleeping_pair(a: &BodyFilterState, b: &BodyFilterState) -> bool {
    let asleep_a = matches!(a.sleep_state, SleepState::Asleep);
    let asleep_b = matches!(b.sleep_state, SleepState::Asleep);
    (asleep_a && asleep_b) || (asleep_a && b.is_world_static()) || (asleep_b && a.is_world_static())
}
