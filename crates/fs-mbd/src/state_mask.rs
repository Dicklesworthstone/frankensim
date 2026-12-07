//! Composable 15-bit canonical state bitmask ([`StateMask`]), element layout
//! ([`StateLayout`]), and zero-allocation packed-buffer slicer
//! ([`StateLayout::extract_state`]).
//!
//! Matches MuJoCo 4.1.1's `mjtState` canonical bit order (`mjtype.h:535-562`,
//! `engine_support.c:135-364`) **plus** adds [`StateMask::SLEEP`] inside
//! [`StateMask::INTEGRATION`] so checkpoint/replay and mid-rollout continuation
//! preserve sleeping-island state bit-for-bit (fixing MuJoCo's sleep omission).

use crate::articulated::ArticulatedModel;
use core::fmt;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

/// Number of canonical state bits in [`StateMask`].
pub const NUM_STATE_BITS: u32 = 15;

/// Raw mask covering all 15 defined bits (`0x7FFF`).
pub const ALL_STATE_BITS: u32 = (1 << NUM_STATE_BITS) - 1;

/// Composable 15-bit bitmask selecting canonical simulation state segments for
/// selective reset, checkpoint/replay, finite-difference perturbations, and
/// zero-copy state extraction.
///
/// Segments are always packed in **ascending bit order** (`0..15`):
/// `TIME`, `QPOS`, `QVEL`, `ACT`, `HISTORY`, `WARMSTART`, `CTRL`,
/// `QFRC_APPLIED`, `XFRC_APPLIED`, `EQ_ACTIVE`, `MOCAP_POS`, `MOCAP_QUAT`,
/// `USERDATA`, `PLASTIC`, `SLEEP`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StateMask(u32);

impl StateMask {
    /// Empty mask (zero state elements).
    pub const EMPTY: Self = Self(0);

    /// Bit 0: simulation time (`1` scalar, in s).
    pub const TIME: Self = Self(1 << 0);
    /// Bit 1: generalized positions (`nq` scalars; free base is `[tx, ty, tz, qw, qx, qy, qz]` followed by joints).
    pub const QPOS: Self = Self(1 << 1);
    /// Bit 2: generalized velocities (`nv` scalars; free base is body twist `[wx, wy, wz, vx, vy, vz]` followed by joints).
    pub const QVEL: Self = Self(1 << 2);
    /// Bit 3: actuator activations (`na` scalars).
    pub const ACT: Self = Self(1 << 3);
    /// Bit 4: delayed control / sensor history ring buffers (`nhistory` scalars).
    pub const HISTORY: Self = Self(1 << 4);
    /// Bit 5: solver acceleration / impulse warmstart (`nv` scalars).
    pub const WARMSTART: Self = Self(1 << 5);
    /// Bit 6: actuator control inputs (`nu` scalars).
    pub const CTRL: Self = Self(1 << 6);
    /// Bit 7: user-applied generalized forces (`nv` scalars).
    pub const QFRC_APPLIED: Self = Self(1 << 7);
    /// Bit 8: user-applied Cartesian link wrenches (`6 * nbody` scalars, `[tx, ty, tz, fx, fy, fz]` per link).
    pub const XFRC_APPLIED: Self = Self(1 << 8);
    /// Bit 9: equality constraint enable flags (`neq` scalars, `1.0` active / `0.0` inactive).
    pub const EQ_ACTIVE: Self = Self(1 << 9);
    /// Bit 10: mocap body world positions (`3 * nmocap` scalars).
    pub const MOCAP_POS: Self = Self(1 << 10);
    /// Bit 11: mocap body unit quaternions (`4 * nmocap` scalars, `[w, x, y, z]`).
    pub const MOCAP_QUAT: Self = Self(1 << 11);
    /// Bit 12: caller-defined auxiliary state (`nuserdata` scalars).
    pub const USERDATA: Self = Self(1 << 12);
    /// Bit 13: internal plastic / hysteretic state (`nplastic` scalars).
    pub const PLASTIC: Self = Self(1 << 13);
    /// Bit 14: per-tree / per-island sleep state & wake timers (`nsleep` scalars, exact `f64` bit patterns).
    pub const SLEEP: Self = Self(1 << 14);

    /// All 15 canonical single-bit flags in ascending order.
    pub const ALL_SINGLE_BITS: [Self; NUM_STATE_BITS as usize] = [
        Self::TIME,
        Self::QPOS,
        Self::QVEL,
        Self::ACT,
        Self::HISTORY,
        Self::WARMSTART,
        Self::CTRL,
        Self::QFRC_APPLIED,
        Self::XFRC_APPLIED,
        Self::EQ_ACTIVE,
        Self::MOCAP_POS,
        Self::MOCAP_QUAT,
        Self::USERDATA,
        Self::PLASTIC,
        Self::SLEEP,
    ];

    /// Dynamic physics state (`QPOS | QVEL | ACT | HISTORY | PLASTIC`).
    pub const PHYSICS: Self =
        Self(Self::QPOS.0 | Self::QVEL.0 | Self::ACT.0 | Self::HISTORY.0 | Self::PLASTIC.0);

    /// Full physics state including simulation clock (`TIME | PHYSICS`).
    pub const FULL_PHYSICS: Self = Self(Self::TIME.0 | Self::PHYSICS.0);

    /// User-supplied external inputs and auxiliary flags
    /// (`CTRL | QFRC_APPLIED | XFRC_APPLIED | EQ_ACTIVE | MOCAP_POS | MOCAP_QUAT | USERDATA`).
    pub const USER: Self = Self(
        Self::CTRL.0
            | Self::QFRC_APPLIED.0
            | Self::XFRC_APPLIED.0
            | Self::EQ_ACTIVE.0
            | Self::MOCAP_POS.0
            | Self::MOCAP_QUAT.0
            | Self::USERDATA.0,
    );

    /// Complete bitwise-continuation snapshot (`FULL_PHYSICS | USER | WARMSTART | SLEEP`).
    /// Includes [`Self::SLEEP`] so sleeping islands resume identically across
    /// checkpoints and replays.
    pub const INTEGRATION: Self =
        Self(Self::FULL_PHYSICS.0 | Self::USER.0 | Self::WARMSTART.0 | Self::SLEEP.0);

    /// Construct from raw bits, refusing any unknown bit above bit 14.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if bits & !ALL_STATE_BITS == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Construct from raw bits, masking away unknown bits above bit 14.
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & ALL_STATE_BITS)
    }

    /// Underlying `u32` bit pattern (guaranteed `<= 0x7FFF`).
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when no bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Number of active state segments in this mask.
    #[must_use]
    pub const fn count_bits(self) -> u32 {
        self.0.count_ones()
    }

    /// Returns `true` when every bit of `other` is set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when `self` and `other` share at least one bit.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Bitwise union (`self | other`).
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection (`self & other`).
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Bitwise difference (`self & !other`).
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Bitwise complement truncated to the 15 defined bits.
    #[must_use]
    pub const fn complement(self) -> Self {
        Self((!self.0) & ALL_STATE_BITS)
    }

    /// Iterate over every set single-bit flag in canonical ascending order (`0..15`).
    #[must_use]
    pub const fn iter_single_bits(self) -> StateMaskIter {
        StateMaskIter {
            remaining: self.0,
            bit: 0,
        }
    }
}

/// Iterator over set single-bit flags of a [`StateMask`] in canonical ascending
/// order (`0..15`).
#[derive(Clone, Copy, Debug)]
pub struct StateMaskIter {
    remaining: u32,
    bit: u32,
}

impl Iterator for StateMaskIter {
    type Item = StateMask;

    fn next(&mut self) -> Option<Self::Item> {
        while self.bit < NUM_STATE_BITS {
            let flag = 1u32 << self.bit;
            self.bit += 1;
            if (self.remaining & flag) != 0 {
                self.remaining &= !flag;
                return Some(StateMask(flag));
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let count = self.remaining.count_ones() as usize;
        (count, Some(count))
    }
}

impl ExactSizeIterator for StateMaskIter {}

impl BitOr for StateMask {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for StateMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for StateMask {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl BitAndAssign for StateMask {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitXor for StateMask {
    type Output = Self;
    fn bitxor(self, rhs: Self) -> Self::Output {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for StateMask {
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Not for StateMask {
    type Output = Self;
    fn not(self) -> Self::Output {
        self.complement()
    }
}

/// Errors returned by [`StateLayout`] and [`crate::model_data::ArticulatedData`]
/// state pack, unpack, copy, and extraction operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateMaskError {
    /// Raw bitmask contained unknown bits above bit 14.
    InvalidMask {
        /// Supplied raw `u32` bit pattern.
        bits: u32,
    },
    /// `dst_mask` requested bits not present in `src_mask`.
    SubsetViolation {
        /// Source packed buffer mask.
        src_mask: StateMask,
        /// Destination extraction mask.
        dst_mask: StateMask,
    },
    /// Supplied slice length did not equal `state_size(mask)`.
    BufferLength {
        /// Expected number of `f64` words.
        expected: usize,
        /// Actual slice length supplied.
        actual: usize,
    },
    /// Source and destination layouts (or model dimensions) did not match.
    LayoutMismatch,
    /// `EQ_ACTIVE` word was `NaN` when unpacking boolean constraint flags.
    NonFiniteFlag {
        /// Constraint index whose flag word was `NaN`.
        index: usize,
    },
    /// Free-floating base quaternion failed finite/unit `SO(3)` validation.
    InvalidFreeBasePose,
    /// Combined element count overflowed `usize`.
    SizeOverflow,
}

impl fmt::Display for StateMaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMask { bits } => {
                write!(
                    f,
                    "invalid StateMask bits {bits:#x} (valid mask {ALL_STATE_BITS:#x})"
                )
            }
            Self::SubsetViolation { src_mask, dst_mask } => write!(
                f,
                "cannot extract dst_mask {:#x} from src_mask {:#x}",
                dst_mask.bits(),
                src_mask.bits()
            ),
            Self::BufferLength { expected, actual } => {
                write!(
                    f,
                    "state buffer length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::LayoutMismatch => write!(f, "state layout mismatch against model or counterpart"),
            Self::NonFiniteFlag { index } => {
                write!(f, "non-finite EQ_ACTIVE flag word at index {index}")
            }
            Self::InvalidFreeBasePose => {
                write!(
                    f,
                    "free-floating base pose failed finite/unit SE(3) validation"
                )
            }
            Self::SizeOverflow => write!(f, "state buffer size arithmetic overflow"),
        }
    }
}

impl std::error::Error for StateMaskError {}

/// Segment dimensions for canonical [`StateMask`] packing and unpacking.
///
/// Allows slicing packed state vectors via [`Self::extract_state`] without
/// holding a live [`crate::model_data::ArticulatedData`] buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StateLayout {
    /// Generalized position scalars (`QPOS`).
    pub nq: usize,
    /// Generalized velocity / warmstart / applied-force scalars (`QVEL`, `WARMSTART`, `QFRC_APPLIED`).
    pub nv: usize,
    /// Actuator activation scalars (`ACT`).
    pub na: usize,
    /// Delayed control / sensor history scalars (`HISTORY`).
    pub nhistory: usize,
    /// Actuator control scalars (`CTRL`).
    pub nu: usize,
    /// Link / body count (`XFRC_APPLIED` has `6 * nbody` scalars).
    pub nbody: usize,
    /// Equality constraint count (`EQ_ACTIVE`).
    pub neq: usize,
    /// Mocap body count (`MOCAP_POS` has `3 * nmocap`, `MOCAP_QUAT` has `4 * nmocap`).
    pub nmocap: usize,
    /// User-defined auxiliary scalars (`USERDATA`).
    pub nuserdata: usize,
    /// Internal plastic / hysteretic scalars (`PLASTIC`).
    pub nplastic: usize,
    /// Sleep state / wake-timer words (`SLEEP`).
    pub nsleep: usize,
}

impl StateLayout {
    /// Derive the default layout for an [`ArticulatedModel`].
    ///
    /// - Prescribed base (`free_floating == false`): `nq = dof_count`, `nv = dof_count`.
    /// - Free floating (`free_floating == true`): `nq = 7 + dof_count`
    ///   (`[tx, ty, tz, qw, qx, qy, qz, q...]`), `nv = 6 + dof_count`
    ///   (`[wx, wy, wz, vx, vy, vz, qd...]`).
    /// - `nbody = link_count`, `nsleep = 1` (one tree sleep slot).
    #[must_use]
    pub fn for_articulated_model(model: &ArticulatedModel, free_floating: bool) -> Self {
        let dofs = model.dof_count();
        Self {
            nq: if free_floating { 7 + dofs } else { dofs },
            nv: if free_floating { 6 + dofs } else { dofs },
            na: 0,
            nhistory: 0,
            nu: dofs,
            nbody: model.link_count(),
            neq: 0,
            nmocap: 0,
            nuserdata: 0,
            nplastic: 0,
            nsleep: 1,
        }
    }

    /// Set actuator activation count (`na`) and control count (`nu`).
    #[must_use]
    pub const fn with_actuators(mut self, na: usize, nu: usize) -> Self {
        self.na = na;
        self.nu = nu;
        self
    }

    /// Set delayed history buffer scalar count (`nhistory`).
    #[must_use]
    pub const fn with_history(mut self, nhistory: usize) -> Self {
        self.nhistory = nhistory;
        self
    }

    /// Set equality constraint flag count (`neq`).
    #[must_use]
    pub const fn with_equality(mut self, neq: usize) -> Self {
        self.neq = neq;
        self
    }

    /// Set mocap body count (`nmocap`).
    #[must_use]
    pub const fn with_mocap(mut self, nmocap: usize) -> Self {
        self.nmocap = nmocap;
        self
    }

    /// Set user auxiliary scalar count (`nuserdata`).
    #[must_use]
    pub const fn with_userdata(mut self, nuserdata: usize) -> Self {
        self.nuserdata = nuserdata;
        self
    }

    /// Set plastic / hysteretic internal state count (`nplastic`).
    #[must_use]
    pub const fn with_plastic(mut self, nplastic: usize) -> Self {
        self.nplastic = nplastic;
        self
    }

    /// Set sleep state word count (`nsleep`).
    #[must_use]
    pub const fn with_sleep(mut self, nsleep: usize) -> Self {
        self.nsleep = nsleep;
        self
    }

    /// Number of `f64` words occupied by a **single** [`StateMask`] bit.
    /// Returns `None` if `single_bit` does not have exactly one bit set or on overflow.
    #[must_use]
    pub const fn elem_size(&self, single_bit: StateMask) -> Option<usize> {
        match single_bit.0 {
            x if x == StateMask::TIME.0 => Some(1),
            x if x == StateMask::QPOS.0 => Some(self.nq),
            x if x == StateMask::QVEL.0 => Some(self.nv),
            x if x == StateMask::ACT.0 => Some(self.na),
            x if x == StateMask::HISTORY.0 => Some(self.nhistory),
            x if x == StateMask::WARMSTART.0 => Some(self.nv),
            x if x == StateMask::CTRL.0 => Some(self.nu),
            x if x == StateMask::QFRC_APPLIED.0 => Some(self.nv),
            x if x == StateMask::XFRC_APPLIED.0 => self.nbody.checked_mul(6),
            x if x == StateMask::EQ_ACTIVE.0 => Some(self.neq),
            x if x == StateMask::MOCAP_POS.0 => self.nmocap.checked_mul(3),
            x if x == StateMask::MOCAP_QUAT.0 => self.nmocap.checked_mul(4),
            x if x == StateMask::USERDATA.0 => Some(self.nuserdata),
            x if x == StateMask::PLASTIC.0 => Some(self.nplastic),
            x if x == StateMask::SLEEP.0 => Some(self.nsleep),
            _ => None,
        }
    }

    /// Overflow-checked count of `f64` words selected by `mask`.
    pub const fn checked_state_size(&self, mask: StateMask) -> Result<usize, StateMaskError> {
        let mut total = 0usize;
        let mut i = 0usize;
        while i < StateMask::ALL_SINGLE_BITS.len() {
            let bit = StateMask::ALL_SINGLE_BITS[i];
            if mask.contains(bit) {
                let Some(len) = self.elem_size(bit) else {
                    return Err(StateMaskError::SizeOverflow);
                };
                let Some(next) = total.checked_add(len) else {
                    return Err(StateMaskError::SizeOverflow);
                };
                total = next;
            }
            i += 1;
        }
        Ok(total)
    }

    /// Total count of `f64` words selected by `mask`.
    ///
    /// # Panics
    /// Panics on `usize` arithmetic overflow; use [`Self::checked_state_size`]
    /// for fallible sizing.
    #[must_use]
    pub const fn state_size(&self, mask: StateMask) -> usize {
        match self.checked_state_size(mask) {
            Ok(size) => size,
            Err(_) => panic!("StateLayout::state_size overflow"),
        }
    }

    /// Slice a packed sub-state `dst_mask` out of a packed buffer `src` encoded
    /// with `src_mask`, **without** touching a live `ArticulatedData` instance.
    ///
    /// Copies exact `f64` bit patterns in canonical ascending bit order and
    /// performs zero heap allocations. Returns the number of `f64` words written.
    ///
    /// # Errors
    /// - [`StateMaskError::SubsetViolation`] if `dst_mask` has any bit absent from `src_mask`.
    /// - [`StateMaskError::BufferLength`] if `src.len() != state_size(src_mask)` or
    ///   `dst.len() != state_size(dst_mask)`.
    /// - [`StateMaskError::SizeOverflow`] on dimension arithmetic overflow.
    pub fn extract_state(
        &self,
        src: &[f64],
        src_mask: StateMask,
        dst: &mut [f64],
        dst_mask: StateMask,
    ) -> Result<usize, StateMaskError> {
        if !src_mask.contains(dst_mask) {
            return Err(StateMaskError::SubsetViolation { src_mask, dst_mask });
        }
        let expected_src = self.checked_state_size(src_mask)?;
        if src.len() != expected_src {
            return Err(StateMaskError::BufferLength {
                expected: expected_src,
                actual: src.len(),
            });
        }
        let expected_dst = self.checked_state_size(dst_mask)?;
        if dst.len() != expected_dst {
            return Err(StateMaskError::BufferLength {
                expected: expected_dst,
                actual: dst.len(),
            });
        }
        let mut src_off = 0usize;
        let mut dst_off = 0usize;
        for bit in src_mask.iter_single_bits() {
            let len = self.elem_size(bit).ok_or(StateMaskError::SizeOverflow)?;
            if dst_mask.contains(bit) {
                dst[dst_off..dst_off + len].copy_from_slice(&src[src_off..src_off + len]);
                dst_off += len;
            }
            src_off += len;
        }
        debug_assert_eq!(src_off, expected_src);
        debug_assert_eq!(dst_off, expected_dst);
        Ok(dst_off)
    }
}

/// Convenience free function delegating to [`StateLayout::extract_state`].
pub fn extract_state(
    layout: &StateLayout,
    src: &[f64],
    src_mask: StateMask,
    dst: &mut [f64],
    dst_mask: StateMask,
) -> Result<usize, StateMaskError> {
    layout.extract_state(src, src_mask, dst, dst_mask)
}
