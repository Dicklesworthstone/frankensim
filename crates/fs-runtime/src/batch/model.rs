//! Data model, shallow-copy `Arc<[T]>` assets, modulo-broadcast overrides,
//! canonical 15-bit `BatchStateMask`, and `set_const` dependency metadata for
//! [`super::BatchRunner`].

use core::fmt;
use core::ops::{BitAnd, BitOr, BitOrAssign};
use std::collections::BTreeSet;
use std::sync::Arc;

use super::dynamics::compute_set_const_groups;

/// Shared immutable triangle-mesh asset (never duplicated across worlds).
#[derive(Debug, Clone, PartialEq)]
pub struct MeshAsset {
    /// Human-readable mesh identifier.
    pub name: String,
    /// Flat vertex coordinates `[x0, y0, z0, ...]`, in m.
    pub vertices: Vec<f64>,
    /// Flat triangle vertex indices `[i0, i1, i2, ...]`.
    pub indices: Vec<u32>,
}

/// Shared immutable heightfield elevation asset (never duplicated across worlds).
#[derive(Debug, Clone, PartialEq)]
pub struct HeightFieldAsset {
    /// Grid row count along `+y` (must be `>= 2`).
    pub rows: usize,
    /// Grid column count along `+x` (must be `>= 2`).
    pub cols: usize,
    /// World `x` origin of column 0, in m.
    pub origin_x: f64,
    /// World `y` origin of row 0, in m.
    pub origin_y: f64,
    /// Total world extent along `+x`, in m (must be `> 0`).
    pub size_x: f64,
    /// Total world extent along `+y`, in m (must be `> 0`).
    pub size_y: f64,
    /// Baseline elevation returned outside grid bounds, in m.
    pub base_z: f64,
    /// Row-major elevation values (`rows * cols`), in m.
    pub elevations: Vec<f64>,
}

impl HeightFieldAsset {
    /// Validate grid dimensions and finiteness.
    pub fn validate(&self) -> Result<(), BatchError> {
        if self.rows < 2 || self.cols < 2 {
            return Err(BatchError::InvalidModel(
                "heightfield requires rows >= 2 and cols >= 2".to_owned(),
            ));
        }
        let expected = self
            .rows
            .checked_mul(self.cols)
            .ok_or_else(|| BatchError::InvalidModel("heightfield size overflow".to_owned()))?;
        if self.elevations.len() != expected {
            return Err(BatchError::InvalidModel(format!(
                "heightfield elevations len {} != {} * {}",
                self.elevations.len(),
                self.rows,
                self.cols
            )));
        }
        if !self.origin_x.is_finite()
            || !self.origin_y.is_finite()
            || !self.size_x.is_finite()
            || !self.size_y.is_finite()
            || !self.base_z.is_finite()
            || self.size_x <= 0.0
            || self.size_y <= 0.0
            || self.elevations.iter().any(|z| !z.is_finite())
        {
            return Err(BatchError::InvalidModel(
                "heightfield parameters and elevations must be finite with positive extents"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Evaluate bilinear ground elevation and upward unit normal at `(x, y)`.
    #[must_use]
    pub fn sample(&self, x: f64, y: f64) -> (f64, [f64; 3]) {
        let u_raw = (x - self.origin_x) / self.size_x;
        let v_raw = (y - self.origin_y) / self.size_y;
        if !(0.0..=1.0).contains(&u_raw) || !(0.0..=1.0).contains(&v_raw) {
            return (self.base_z, [0.0, 0.0, 1.0]);
        }
        let max_c = self.cols - 1;
        let max_r = self.rows - 1;
        let fx = u_raw * (max_c as f64);
        let fy = v_raw * (max_r as f64);
        let c0 = (fx.floor() as usize).min(max_c - 1);
        let r0 = (fy.floor() as usize).min(max_r - 1);
        let tx = fx - (c0 as f64);
        let ty = fy - (r0 as f64);

        let z00 = self.elevations[r0 * self.cols + c0];
        let z10 = self.elevations[r0 * self.cols + c0 + 1];
        let z01 = self.elevations[(r0 + 1) * self.cols + c0];
        let z11 = self.elevations[(r0 + 1) * self.cols + c0 + 1];

        let z0 = z00 + tx * (z10 - z00);
        let z1 = z01 + tx * (z11 - z01);
        let z = z0 + ty * (z1 - z0);

        let dx = self.size_x / (max_c as f64);
        let dy = self.size_y / (max_r as f64);
        let dz_dx = ((z10 - z00) + ty * ((z11 - z01) - (z10 - z00))) / dx;
        let dz_dy = ((z01 - z00) + tx * ((z11 - z10) - (z01 - z00))) / dy;
        let nx = -dz_dx;
        let ny = -dz_dy;
        let nz = 1.0;
        let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
        (z, [nx * inv_len, ny * inv_len, nz * inv_len])
    }
}

/// Shared immutable static BVH node (never duplicated across worlds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhNodeAsset {
    /// Center-and-half-extent AABB `[cx, cy, cz, hx, hy, hz]`, in m.
    pub aabb: [f64; 6],
    /// Left child index (`-1` for leaf).
    pub left: i32,
    /// Right child index (`-1` for leaf).
    pub right: i32,
    /// Referenced mesh/geom primitive id (`-1` for internal node).
    pub leaf_id: i32,
}

/// Shared immutable static octree node (never duplicated across worlds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OctreeNodeAsset {
    /// Octree cell center `[cx, cy, cz]`, in m.
    pub center: [f64; 3],
    /// Octree cell half-width, in m.
    pub half_size: f64,
    /// Child node indices (`-1` when absent).
    pub children: [i32; 8],
    /// Payload signed-distance value at cell center, in m.
    pub sdf: f64,
}

/// Heavy read-only geometry assets shared zero-copy behind `Arc<[T]>` across
/// the template model, per-thread shallow-copy models, and all batch worlds.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchAssets {
    /// Shared triangle meshes.
    pub meshes: Arc<[MeshAsset]>,
    /// Shared elevation heightfields.
    pub hfields: Arc<[HeightFieldAsset]>,
    /// Shared static BVH nodes.
    pub bvhs: Arc<[BvhNodeAsset]>,
    /// Shared static octree nodes.
    pub octrees: Arc<[OctreeNodeAsset]>,
}

impl Default for BatchAssets {
    fn default() -> Self {
        Self {
            meshes: Arc::from([]),
            hfields: Arc::from([]),
            bvhs: Arc::from([]),
            octrees: Arc::from([]),
        }
    }
}

impl BatchAssets {
    /// Validate every embedded asset (e.g. heightfield dimensions).
    pub fn validate(&self) -> Result<(), BatchError> {
        for hf in self.hfields.iter() {
            hf.validate()?;
        }
        Ok(())
    }

    /// Returns `true` when every heavy asset `Arc<[T]>` points to the exact
    /// same allocation as `other` (zero per-world duplication check).
    #[must_use]
    pub fn shares_all_arcs_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.meshes, &other.meshes)
            && Arc::ptr_eq(&self.hfields, &other.hfields)
            && Arc::ptr_eq(&self.bvhs, &other.bvhs)
            && Arc::ptr_eq(&self.octrees, &other.octrees)
    }
}

/// MJWarp-style modulo-broadcast batch field (`world_id % batch_len`).
///
/// Unrandomized fields keep `len() == 1` (zero broadcast memory across `nsim`
/// worlds). Randomized fields store either `len() == nsim` (one row per world)
/// or a periodic table `len() == k` (`1 < k < nsim`).
#[derive(Debug, Clone, PartialEq)]
pub struct BroadcastField<T> {
    data: Vec<T>,
    row_len: usize,
    batch_len: usize,
    derived: bool,
    marked_expanded: bool,
}

impl<T: Clone> BroadcastField<T> {
    /// Create a shared unrandomized field with `len() == 1`.
    #[must_use]
    pub fn shared(row: Vec<T>) -> Self {
        let row_len = row.len();
        Self {
            data: row,
            row_len,
            batch_len: 1,
            derived: false,
            marked_expanded: false,
        }
    }

    /// Create a field from a flat row-major buffer of `batch_len` rows, each of `row_len` elements.
    pub fn from_rows(rows: Vec<T>, row_len: usize, batch_len: usize) -> Result<Self, BatchError> {
        if batch_len == 0 {
            return Err(BatchError::InvalidBroadcastShape {
                expected: row_len,
                actual: 0,
            });
        }
        let expected = row_len
            .checked_mul(batch_len)
            .ok_or(BatchError::InvalidBroadcastShape {
                expected: usize::MAX,
                actual: rows.len(),
            })?;
        if rows.len() != expected {
            return Err(BatchError::InvalidBroadcastShape {
                expected,
                actual: rows.len(),
            });
        }
        Ok(Self {
            data: rows,
            row_len,
            batch_len,
            derived: false,
            marked_expanded: batch_len > 1,
        })
    }

    /// Number of stored batch rows (`1` when unrandomized / broadcast, `nsim` when expanded).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.batch_len
    }

    /// Returns `true` only if `batch_len == 0` (never true for valid fields).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.batch_len == 0
    }

    /// Number of elements stored per row (`0` is allowed for empty tables, e.g. `ngeom == 0`).
    #[must_use]
    pub const fn row_len(&self) -> usize {
        self.row_len
    }

    /// Returns `true` when this field is still unexpanded (`len() == 1`).
    #[must_use]
    pub const fn is_broadcast(&self) -> bool {
        self.batch_len == 1
    }

    /// Returns `true` when this field holds per-world or periodic rows (including
    /// explicitly expanded single-world fields).
    #[must_use]
    pub const fn is_expanded(&self) -> bool {
        self.batch_len > 1 || self.marked_expanded
    }

    /// Returns `true` when this field was auto-expanded by the `set_const` fixpoint loop.
    #[must_use]
    pub const fn is_derived(&self) -> bool {
        self.derived
    }

    /// Read world `world_id`'s row using modulo broadcasting (`world_id % len()`).
    #[must_use]
    pub fn row(&self, world_id: usize) -> &[T] {
        let slot = world_id % self.batch_len;
        let start = slot * self.row_len;
        &self.data[start..start + self.row_len]
    }

    /// Mutably borrow stored row `slot` (refuses out-of-range `slot >= len()`).
    pub fn row_mut(&mut self, slot: usize) -> Result<&mut [T], BatchError> {
        if slot >= self.batch_len {
            return Err(BatchError::WorldOutOfBounds {
                world: slot,
                nsim: self.batch_len,
            });
        }
        let start = slot * self.row_len;
        Ok(&mut self.data[start..start + self.row_len])
    }

    /// Expand a broadcast or smaller field to `nsim` independent rows seeded by
    /// modulo-broadcasting the current rows.
    ///
    /// If `derived` is `false`, clears the `derived` flag so an explicitly
    /// expanded field is treated as a caller input to `set_const`.
    pub fn expand_to(&mut self, nsim: usize, derived: bool) {
        if self.batch_len != nsim {
            let mut next = Vec::with_capacity(self.row_len * nsim);
            for w in 0..nsim {
                let slot = w % self.batch_len;
                let start = slot * self.row_len;
                next.extend_from_slice(&self.data[start..start + self.row_len]);
            }
            self.data = next;
            self.batch_len = nsim;
            self.derived = derived;
        } else if !self.marked_expanded {
            self.derived = derived;
        } else if !derived {
            self.derived = false;
        }
        self.marked_expanded = true;
    }

    /// Replace this field with a periodic modulo-broadcast table of `batch_len` rows.
    pub fn set_periodic(&mut self, batch_len: usize, values: Vec<T>) -> Result<(), BatchError> {
        if batch_len == 0 {
            return Err(BatchError::InvalidBroadcastShape {
                expected: self.row_len,
                actual: 0,
            });
        }
        let expected =
            self.row_len
                .checked_mul(batch_len)
                .ok_or(BatchError::InvalidBroadcastShape {
                    expected: usize::MAX,
                    actual: values.len(),
                })?;
        if values.len() != expected {
            return Err(BatchError::InvalidBroadcastShape {
                expected,
                actual: values.len(),
            });
        }
        self.data = values;
        self.batch_len = batch_len;
        self.derived = false;
        self.marked_expanded = true;
        Ok(())
    }

    /// Flat underlying slice across all stored batch rows.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutable flat underlying slice across all stored batch rows.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }
}

/// Number of canonical state bits in [`BatchStateMask`].
pub const NUM_BATCH_STATE_BITS: u32 = 15;
/// Raw bitmask covering all 15 defined canonical state bits (`0x7FFF`).
pub const ALL_BATCH_STATE_BITS: u32 = (1 << NUM_BATCH_STATE_BITS) - 1;

/// Canonical 15-bit state bitmask matching `fs_mbd::state_mask::StateMask` and
/// MuJoCo 4.1.1's `mjtState` order, with [`Self::SLEEP`] included inside
/// [`Self::INTEGRATION`] so sleeping worlds survive non-persistent round-trips
/// bit-for-bit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BatchStateMask(u32);

impl BatchStateMask {
    /// Empty mask (`0` scalars).
    pub const EMPTY: Self = Self(0);
    /// Bit 0: simulation time (`1` scalar, in s).
    pub const TIME: Self = Self(1 << 0);
    /// Bit 1: generalized positions (`nq` scalars).
    pub const QPOS: Self = Self(1 << 1);
    /// Bit 2: generalized velocities (`nv` scalars).
    pub const QVEL: Self = Self(1 << 2);
    /// Bit 3: actuator activations (`na` scalars).
    pub const ACT: Self = Self(1 << 3);
    /// Bit 4: delayed sensor/control history words (`nhistory` scalars).
    pub const HISTORY: Self = Self(1 << 4);
    /// Bit 5: solver acceleration warmstart (`nv` scalars).
    pub const WARMSTART: Self = Self(1 << 5);
    /// Bit 6: actuator control inputs (`nu` scalars).
    pub const CTRL: Self = Self(1 << 6);
    /// Bit 7: applied generalized forces (`nv` scalars).
    pub const QFRC_APPLIED: Self = Self(1 << 7);
    /// Bit 8: applied per-body world-frame wrenches (`6 * nbody`, `[tx, ty, tz, fx, fy, fz]`).
    pub const XFRC_APPLIED: Self = Self(1 << 8);
    /// Bit 9: equality constraint enable flags (`neq` scalars, `1.0` / `0.0`).
    pub const EQ_ACTIVE: Self = Self(1 << 9);
    /// Bit 10: mocap body positions (`3 * nmocap` scalars).
    pub const MOCAP_POS: Self = Self(1 << 10);
    /// Bit 11: mocap body unit quaternions (`4 * nmocap` scalars, `[w, x, y, z]`).
    pub const MOCAP_QUAT: Self = Self(1 << 11);
    /// Bit 12: caller-defined auxiliary state (`nuserdata` scalars).
    pub const USERDATA: Self = Self(1 << 12);
    /// Bit 13: internal plastic / hysteretic state (`nplastic` scalars).
    pub const PLASTIC: Self = Self(1 << 13);
    /// Bit 14: per-tree circular-list sleeping countdown/link words (`nsleep` scalars).
    pub const SLEEP: Self = Self(1 << 14);

    /// Dynamic physics state (`QPOS | QVEL | ACT | HISTORY | PLASTIC`).
    pub const PHYSICS: Self =
        Self(Self::QPOS.0 | Self::QVEL.0 | Self::ACT.0 | Self::HISTORY.0 | Self::PLASTIC.0);
    /// Full physics state including clock (`TIME | PHYSICS`).
    pub const FULL_PHYSICS: Self = Self(Self::TIME.0 | Self::PHYSICS.0);
    /// User-supplied external inputs (`CTRL | QFRC_APPLIED | XFRC_APPLIED | EQ_ACTIVE | MOCAP_POS | MOCAP_QUAT | USERDATA`).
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
    pub const INTEGRATION: Self =
        Self(Self::FULL_PHYSICS.0 | Self::USER.0 | Self::WARMSTART.0 | Self::SLEEP.0);

    /// All 15 single-bit flags in ascending canonical bit order.
    pub const ALL_SINGLE_BITS: [Self; NUM_BATCH_STATE_BITS as usize] = [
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

    /// Construct from raw bits, refusing any undefined bit above bit 14.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if bits & !ALL_BATCH_STATE_BITS == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Underlying `u32` bit pattern.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when every bit of `other` is set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when exactly one canonical bit is set.
    #[must_use]
    pub const fn is_single_bit(self) -> bool {
        self.0.count_ones() == 1
    }

    /// Returns `true` when no bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for BatchStateMask {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for BatchStateMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for BatchStateMask {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Scalar dimensions for packing/unpacking [`BatchStateMask`] rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BatchStateLayout {
    /// Generalized coordinate count (`QPOS`).
    pub nq: usize,
    /// Generalized velocity / warmstart / applied-force count (`QVEL`, `WARMSTART`, `QFRC_APPLIED`).
    pub nv: usize,
    /// Actuator activation count (`ACT`).
    pub na: usize,
    /// Delayed history word count (`HISTORY`).
    pub nhistory: usize,
    /// Actuator control count (`CTRL`).
    pub nu: usize,
    /// Body count (`XFRC_APPLIED` has `6 * nbody` scalars).
    pub nbody: usize,
    /// Equality constraint count (`EQ_ACTIVE`).
    pub neq: usize,
    /// Mocap body count (`MOCAP_POS` has `3 * nmocap`, `MOCAP_QUAT` has `4 * nmocap`).
    pub nmocap: usize,
    /// Auxiliary user state count (`USERDATA`).
    pub nuserdata: usize,
    /// Plastic/hysteretic state count (`PLASTIC`).
    pub nplastic: usize,
    /// Sleep state word count (`SLEEP`, equals `ntree`).
    pub nsleep: usize,
}

impl BatchStateLayout {
    /// Number of `f64` scalars occupied by one single-bit segment.
    #[must_use]
    pub const fn single_bit_len(&self, bit: BatchStateMask) -> usize {
        match bit.bits() {
            1 => 1,                  // TIME
            2 => self.nq,            // QPOS
            4 => self.nv,            // QVEL
            8 => self.na,            // ACT
            16 => self.nhistory,     // HISTORY
            32 => self.nv,           // WARMSTART
            64 => self.nu,           // CTRL
            128 => self.nv,          // QFRC_APPLIED
            256 => 6 * self.nbody,   // XFRC_APPLIED
            512 => self.neq,         // EQ_ACTIVE
            1024 => 3 * self.nmocap, // MOCAP_POS
            2048 => 4 * self.nmocap, // MOCAP_QUAT
            4096 => self.nuserdata,  // USERDATA
            8192 => self.nplastic,   // PLASTIC
            16384 => self.nsleep,    // SLEEP
            _ => 0,
        }
    }

    /// Total `f64` scalar length of `mask` packed in ascending bit order.
    #[must_use]
    pub const fn state_size(&self, mask: BatchStateMask) -> usize {
        let mut total = 0usize;
        let mut idx = 0usize;
        while idx < BatchStateMask::ALL_SINGLE_BITS.len() {
            let bit = BatchStateMask::ALL_SINGLE_BITS[idx];
            if mask.contains(bit) {
                total += self.single_bit_len(bit);
            }
            idx += 1;
        }
        total
    }

    /// Total length of a full [`BatchStateMask::INTEGRATION`] row.
    #[must_use]
    pub const fn integration_size(&self) -> usize {
        self.state_size(BatchStateMask::INTEGRATION)
    }

    /// `(offset, len)` range of a single canonical bit inside a full
    /// [`BatchStateMask::INTEGRATION`] row.
    pub fn component_range(&self, bit: BatchStateMask) -> Result<(usize, usize), BatchError> {
        if !bit.is_single_bit() || !BatchStateMask::INTEGRATION.contains(bit) {
            return Err(BatchError::InvalidStateMask(bit.bits()));
        }
        let mut off = 0usize;
        for b in BatchStateMask::ALL_SINGLE_BITS {
            let len = self.single_bit_len(b);
            if b == bit {
                return Ok((off, len));
            }
            off += len;
        }
        Err(BatchError::InvalidStateMask(bit.bits()))
    }

    /// Start and end offsets `(start, end)` of `CTRL | QFRC_APPLIED | XFRC_APPLIED`
    /// inside an [`BatchStateMask::INTEGRATION`] row (bits 6, 7, 8 are contiguous).
    #[must_use]
    pub const fn step2_input_bounds(&self) -> (usize, usize) {
        let before_ctrl = 1 + self.nq + self.nv + self.na + self.nhistory + self.nv;
        let input_len = self.nu + self.nv + 6 * self.nbody;
        (before_ctrl, before_ctrl + input_len)
    }
}

/// Forward-computation pipeline stage (matching MuJoCo `mjtStage`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum BatchStage {
    /// Do not evaluate trailing forward stages after stepping/resetting.
    #[default]
    None = 0,
    /// Evaluate kinematics, CRBA mass matrix, implicit factor, contacts, and potential energy.
    Position = 1,
    /// Evaluate `Position` plus spatial velocities, RNE bias, passive/contact forces, and kinetic energy.
    Velocity = 2,
    /// Evaluate `Velocity` plus actuator/external forces and generalized accelerations `qacc`.
    Acceleration = 3,
}

/// Individual computation group of `set_const`, mirroring MuJoCo 4.1.1's
/// `MJSETCONST_ARRAYS` columns (`mjSCGROUP_{FIXED,KIN0,INERT0,SPRING}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SetConstGroup {
    /// Configuration-independent constants (`subtree_mass`, `body_bound_radius`, `ngravcomp`, `total_mass`).
    Fixed = 0,
    /// Forward kinematics in `qpos0` (`body_xpos0`, `body_xquat0`, `subtree_com0`, `dof_length`).
    Kin0 = 1,
    /// Composite rigid-body inertia and inverse weights in `qpos0` (`dof_m0`, `dof_invweight0`, `body_invweight0`).
    Inert0 = 2,
    /// Spring-configuration, damping-ratio, and implicit metric constants (`dampratio_kv`, `dof_efm0`).
    Spring = 3,
}

impl SetConstGroup {
    /// Single-bit [`SetConstGroupMask`] representing this group.
    #[must_use]
    pub const fn mask(self) -> SetConstGroupMask {
        SetConstGroupMask(1 << (self as u8))
    }

    /// All four groups in topological execution order.
    pub const ALL: [Self; 4] = [Self::Fixed, Self::Kin0, Self::Inert0, Self::Spring];
}

/// Bitset of [`SetConstGroup`] computation groups.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SetConstGroupMask(u8);

impl SetConstGroupMask {
    /// No groups selected.
    pub const EMPTY: Self = Self(0);
    /// Configuration-independent group (`1 << 0`).
    pub const FIXED: Self = Self(1 << 0);
    /// Reference-pose kinematics group (`1 << 1`).
    pub const KIN0: Self = Self(1 << 1);
    /// Reference-pose inertia group (`1 << 2`).
    pub const INERT0: Self = Self(1 << 2);
    /// Spring & damping-ratio group (`1 << 3`).
    pub const SPRING: Self = Self(1 << 3);
    /// All four groups (`FIXED | KIN0 | INERT0 | SPRING`).
    pub const ALL: Self = Self(0b1111);

    /// Underlying bit pattern.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` when no groups are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when `group` is set in this mask.
    #[must_use]
    pub const fn contains(self, group: SetConstGroup) -> bool {
        (self.0 & group.mask().0) != 0
    }

    /// Insert `group` into this mask.
    pub const fn insert(&mut self, group: SetConstGroup) {
        self.0 |= group.mask().0;
    }

    /// Returns `true` when `self` and `other` share at least one group bit.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl BitOr for SetConstGroupMask {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for SetConstGroupMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for SetConstGroupMask {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Randomizable input and auto-derived constant fields of [`BatchWorldModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelField {
    // --- Randomizable inputs ---
    /// Local body frame offset relative to parent (`3 * nbody`, `[x, y, z]`, m).
    BodyPos,
    /// Local body frame orientation quaternion (`4 * nbody`, `[w, x, y, z]`).
    BodyQuat,
    /// Body mass (`nbody`, kg, strictly `> 0` for dynamic bodies).
    BodyMass,
    /// Body CoM offset in body frame (`3 * nbody`, `[x, y, z]`, m).
    BodyIpos,
    /// Principal diagonal body inertia about CoM in body frame (`3 * nbody`, kg*m^2).
    BodyInertia,
    /// Gravity compensation fraction per body (`nbody`, typically in `[0, 1]`).
    BodyGravcomp,
    /// Local unit joint axis (`3 * njnt`, `[ax, ay, az]`).
    JntAxis,
    /// Reference joint configuration `qpos0` (`nq`).
    Qpos0,
    /// Spring reference configuration `qpos_spring` (`nq`).
    QposSpring,
    /// Reflected joint rotor inertia / armature (`nv`).
    DofArmature,
    /// Passive linear viscous joint damping (`nv`).
    DofDamping,
    /// Passive linear joint spring stiffness (`nv`).
    DofStiffness,
    /// Passive joint spring rest position (`nv`).
    DofSpringRef,
    /// Dry joint bearing friction torque/force limit (`nv`).
    DofFrictionloss,
    /// Actuator gear ratio (`nu`).
    ActGear,
    /// Actuator position-servo proportional gain `kp` (`nu`).
    ActKp,
    /// Actuator dimensionless damping ratio `zeta` (`nu`).
    ActDampratio,
    /// Actuator rotor inertia (`nu`, reflected by `gear^2`).
    ActArmature,
    /// Collision geom center in body frame (`3 * ngeom`, m).
    GeomPos,
    /// Collision geom bounding/contact sphere radius (`ngeom`, m).
    GeomRadius,
    /// Collision geom Coulomb friction coefficient `mu` (`ngeom`).
    GeomFriction,
    /// Collision geom normal contact stiffness (`ngeom`, N/m).
    GeomStiffness,
    /// Collision geom normal contact damping (`ngeom`, N*s/m).
    GeomDamping,
    /// Integration timestep `dt` (`1`, s, strictly `> 0`).
    Timestep,
    /// World gravity acceleration vector (`3`, m/s^2).
    Gravity,

    // --- Auto-derived `set_const` outputs ---
    /// Cumulative subtree mass (`nbody`, kg) — written by `Fixed`.
    SubtreeMass,
    /// Geom bounding-sphere radius about body inertial origin `body_ipos` (`nbody`, m) — written by `Fixed`.
    BodyBoundRadius,
    /// World-frame body origin in `qpos0` (`3 * nbody`, m) — written by `Kin0`.
    BodyXpos0,
    /// World-frame body quaternion in `qpos0` (`4 * nbody`, `[w, x, y, z]`) — written by `Kin0`.
    BodyXquat0,
    /// World-frame subtree center of mass in `qpos0` (`3 * nbody`, m) — written by `Kin0`.
    SubtreeCom0,
    /// Characteristic sleep-velocity scaling length per DOF (`nv`, m or m/rad) — written by `Kin0`.
    DofLength,
    /// Diagonal of `M(qpos0)` including armature & reflected actuator inertia (`nv`) — written by `Inert0`.
    DofM0,
    /// Diagonal of `M(qpos0)^-1` (`nv`) — written by `Inert0`.
    DofInvweight0,
    /// Mean translational & rotational inverse inertia weight per body (`2 * nbody`) — written by `Inert0`.
    BodyInvweight0,
    /// Damping-ratio derived actuator derivative gain `kv = 2 * zeta * sqrt(kp * m_ref)` (`nu`) — written by `Spring`.
    DampratioKv,
    /// Implicit effective diagonal metric factor `M0_ii + h * d_eff_i + h^2 * k_eff_i` (`nv`) — written by `Spring`.
    DofEfm0,
}

/// Static read/write group dependency descriptor for a [`ModelField`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldMeta {
    /// Stable lowercase field identifier.
    pub name: &'static str,
    /// `set_const` groups that read this field.
    pub reads: SetConstGroupMask,
    /// `set_const` groups that write this field.
    pub writes: SetConstGroupMask,
    /// `true` if the first group touching this field reads it (a caller input).
    pub is_input: bool,
}

impl ModelField {
    /// All derived output fields written by `set_const`, in canonical order.
    pub const DERIVED_OUTPUTS: [Self; 11] = [
        Self::SubtreeMass,
        Self::BodyBoundRadius,
        Self::BodyXpos0,
        Self::BodyXquat0,
        Self::SubtreeCom0,
        Self::DofLength,
        Self::DofM0,
        Self::DofInvweight0,
        Self::BodyInvweight0,
        Self::DampratioKv,
        Self::DofEfm0,
    ];

    /// All 36 fields in canonical order.
    pub const ALL: [Self; 36] = [
        Self::BodyPos,
        Self::BodyQuat,
        Self::BodyMass,
        Self::BodyIpos,
        Self::BodyInertia,
        Self::BodyGravcomp,
        Self::JntAxis,
        Self::Qpos0,
        Self::QposSpring,
        Self::DofArmature,
        Self::DofDamping,
        Self::DofStiffness,
        Self::DofSpringRef,
        Self::DofFrictionloss,
        Self::ActGear,
        Self::ActKp,
        Self::ActDampratio,
        Self::ActArmature,
        Self::GeomPos,
        Self::GeomRadius,
        Self::GeomFriction,
        Self::GeomStiffness,
        Self::GeomDamping,
        Self::Timestep,
        Self::Gravity,
        Self::SubtreeMass,
        Self::BodyBoundRadius,
        Self::BodyXpos0,
        Self::BodyXquat0,
        Self::SubtreeCom0,
        Self::DofLength,
        Self::DofM0,
        Self::DofInvweight0,
        Self::BodyInvweight0,
        Self::DampratioKv,
        Self::DofEfm0,
    ];

    /// Return this field's declarative `MJSETCONST_ARRAYS`-equivalent dependency metadata.
    #[must_use]
    pub const fn meta(self) -> FieldMeta {
        const E: SetConstGroupMask = SetConstGroupMask::EMPTY;
        const F: SetConstGroupMask = SetConstGroupMask::FIXED;
        const K: SetConstGroupMask = SetConstGroupMask::KIN0;
        const I: SetConstGroupMask = SetConstGroupMask::INERT0;
        const S: SetConstGroupMask = SetConstGroupMask::SPRING;
        const KIS: SetConstGroupMask = SetConstGroupMask(K.bits() | I.bits() | S.bits());
        const FKIS: SetConstGroupMask =
            SetConstGroupMask(F.bits() | K.bits() | I.bits() | S.bits());
        const FK: SetConstGroupMask = SetConstGroupMask(F.bits() | K.bits());
        const IS: SetConstGroupMask = SetConstGroupMask(I.bits() | S.bits());

        match self {
            Self::BodyPos => FieldMeta {
                name: "body_pos",
                reads: KIS,
                writes: E,
                is_input: true,
            },
            Self::BodyQuat => FieldMeta {
                name: "body_quat",
                reads: KIS,
                writes: E,
                is_input: true,
            },
            Self::BodyMass => FieldMeta {
                name: "body_mass",
                reads: FKIS,
                writes: E,
                is_input: true,
            },
            Self::BodyIpos => FieldMeta {
                name: "body_ipos",
                reads: FKIS,
                writes: E,
                is_input: true,
            },
            Self::BodyInertia => FieldMeta {
                name: "body_inertia",
                reads: KIS,
                writes: E,
                is_input: true,
            },
            Self::BodyGravcomp => FieldMeta {
                name: "body_gravcomp",
                reads: F,
                writes: E,
                is_input: true,
            },
            Self::JntAxis => FieldMeta {
                name: "jnt_axis",
                reads: KIS,
                writes: E,
                is_input: true,
            },
            Self::Qpos0 => FieldMeta {
                name: "qpos0",
                reads: KIS,
                writes: E,
                is_input: true,
            },
            Self::QposSpring => FieldMeta {
                name: "qpos_spring",
                reads: S,
                writes: E,
                is_input: true,
            },
            Self::DofArmature => FieldMeta {
                name: "dof_armature",
                reads: I,
                writes: E,
                is_input: true,
            },
            Self::DofDamping => FieldMeta {
                name: "dof_damping",
                reads: S,
                writes: E,
                is_input: true,
            },
            Self::DofStiffness => FieldMeta {
                name: "dof_stiffness",
                reads: S,
                writes: E,
                is_input: true,
            },
            Self::DofSpringRef => FieldMeta {
                name: "dof_spring_ref",
                reads: E,
                writes: E,
                is_input: true,
            },
            Self::DofFrictionloss => FieldMeta {
                name: "dof_frictionloss",
                reads: E,
                writes: E,
                is_input: true,
            },
            Self::ActGear => FieldMeta {
                name: "act_gear",
                reads: IS,
                writes: E,
                is_input: true,
            },
            Self::ActKp => FieldMeta {
                name: "act_kp",
                reads: S,
                writes: E,
                is_input: true,
            },
            Self::ActDampratio => FieldMeta {
                name: "act_dampratio",
                reads: S,
                writes: E,
                is_input: true,
            },
            Self::ActArmature => FieldMeta {
                name: "act_armature",
                reads: I,
                writes: E,
                is_input: true,
            },
            Self::GeomPos => FieldMeta {
                name: "geom_pos",
                reads: FK,
                writes: E,
                is_input: true,
            },
            Self::GeomRadius => FieldMeta {
                name: "geom_radius",
                reads: FK,
                writes: E,
                is_input: true,
            },
            Self::GeomFriction => FieldMeta {
                name: "geom_friction",
                reads: E,
                writes: E,
                is_input: true,
            },
            Self::GeomStiffness => FieldMeta {
                name: "geom_stiffness",
                reads: E,
                writes: E,
                is_input: true,
            },
            Self::GeomDamping => FieldMeta {
                name: "geom_damping",
                reads: E,
                writes: E,
                is_input: true,
            },
            Self::Timestep => FieldMeta {
                name: "timestep",
                reads: S,
                writes: E,
                is_input: true,
            },
            Self::Gravity => FieldMeta {
                name: "gravity",
                reads: E,
                writes: E,
                is_input: true,
            },
            Self::SubtreeMass => FieldMeta {
                name: "subtree_mass",
                reads: KIS,
                writes: F,
                is_input: false,
            },
            Self::BodyBoundRadius => FieldMeta {
                name: "body_bound_radius",
                reads: K,
                writes: F,
                is_input: false,
            },
            Self::BodyXpos0 => FieldMeta {
                name: "body_xpos0",
                reads: IS,
                writes: K,
                is_input: false,
            },
            Self::BodyXquat0 => FieldMeta {
                name: "body_xquat0",
                reads: IS,
                writes: K,
                is_input: false,
            },
            Self::SubtreeCom0 => FieldMeta {
                name: "subtree_com0",
                reads: E,
                writes: K,
                is_input: false,
            },
            Self::DofLength => FieldMeta {
                name: "dof_length",
                reads: E,
                writes: K,
                is_input: false,
            },
            Self::DofM0 => FieldMeta {
                name: "dof_m0",
                reads: S,
                writes: I,
                is_input: false,
            },
            Self::DofInvweight0 => FieldMeta {
                name: "dof_invweight0",
                reads: S,
                writes: I,
                is_input: false,
            },
            Self::BodyInvweight0 => FieldMeta {
                name: "body_invweight0",
                reads: E,
                writes: I,
                is_input: false,
            },
            Self::DampratioKv => FieldMeta {
                name: "dampratio_kv",
                reads: E,
                writes: S,
                is_input: false,
            },
            Self::DofEfm0 => FieldMeta {
                name: "dof_efm0",
                reads: E,
                writes: S,
                is_input: false,
            },
        }
    }

    /// Stable lowercase field name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        self.meta().name
    }
}

/// Receipt emitted by `BatchRunner::set_const` documenting the exact dirty
/// groups executed, fixpoint iteration count, and newly auto-expanded derived fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetConstReceipt {
    /// Transitive closure of dirty `set_const` groups executed.
    pub groups_run: SetConstGroupMask,
    /// Number of parallel fixpoint rounds run (`0` when no group was dirty).
    pub iterations: usize,
    /// Caller-randomized input fields that triggered `set_const`.
    pub input_fields: BTreeSet<ModelField>,
    /// Derived output fields newly expanded during this call.
    pub newly_expanded_derived: BTreeSet<ModelField>,
    /// All currently expanded fields (explicit inputs + derived outputs).
    pub all_expanded_fields: BTreeSet<ModelField>,
    /// Number of selected worlds that failed validation/computation and were quarantined.
    pub failed_worlds: usize,
    /// Number of selected worlds cancelled before completion.
    pub cancelled_worlds: usize,
}

/// Joint kinematic class supported by [`BatchWorldModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BatchJointKind {
    /// 1-DOF revolute joint (`nq = 1`, `nv = 1`).
    Hinge,
    /// 1-DOF prismatic joint (`nq = 1`, `nv = 1`).
    Slide,
    /// 6-DOF floating base (`nq = 7` `[tx, ty, tz, qw, qx, qy, qz]`,
    /// `nv = 6` `[wx_world, wy_world, wz_world, vx_world, vy_world, vz_world]`).
    ///
    /// Note: this differs from `fs_mbd::articulated::JointKind::Free` (and
    /// MuJoCo `mjJNT_FREE`), which stores `[vx_world, vy_world, vz_world,
    /// wx_body, wy_body, wz_body]` with right-multiplied orientation updates.
    /// Convert explicitly with [`free_qvel_from_mbd`] and [`free_qvel_to_mbd`].
    Free,
}

impl BatchJointKind {
    /// Generalized position scalar count.
    #[must_use]
    pub const fn nq(self) -> usize {
        match self {
            Self::Hinge | Self::Slide => 1,
            Self::Free => 7,
        }
    }

    /// Generalized velocity scalar count.
    #[must_use]
    pub const fn nv(self) -> usize {
        match self {
            Self::Hinge | Self::Slide => 1,
            Self::Free => 6,
        }
    }
}

/// Per-tree sleeping admission policy (matching `fs_mbd::articulated::sleep::SleepPolicy`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum BatchSleepPolicy {
    /// Eligible to sleep when velocity/acceleration stay below tolerance.
    #[default]
    Auto,
    /// Explicitly allowed to sleep.
    Allowed,
    /// Never permitted to sleep.
    Never,
}

impl BatchSleepPolicy {
    /// Returns `true` when this policy permits sleeping.
    #[must_use]
    pub const fn permits_sleep(self) -> bool {
        matches!(self, Self::Auto | Self::Allowed)
    }
}

/// Declarative sleeping-island parameters on a [`BatchWorldModel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchSleepConfig {
    /// Enable circular-list tree sleeping (persisted across non-persistent round-trips via `SLEEP`).
    pub enabled: bool,
    /// Linear-equivalent velocity sleep threshold (`|qvel_i| * dof_length_i`), in m/s.
    pub velocity_tolerance: f64,
    /// Linear-equivalent acceleration sleep threshold (`|qacc_i| * dof_length_i`), in m/s^2.
    pub accel_tolerance: f64,
    /// Actuator force threshold above which a sleeping tree wakes, in N or N*m.
    pub actuator_wake_tolerance: f64,
    /// Minimum consecutive quiet steps before entering sleep (default: `10`, matching `mjMINAWAKE`).
    pub min_awake_steps: u32,
}

impl Default for BatchSleepConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            velocity_tolerance: 1.0e-4,
            accel_tolerance: 1.0e-3,
            actuator_wake_tolerance: 1.0e-9,
            min_awake_steps: 10,
        }
    }
}

/// Numerical divergence guards applied safely per world (returning `Err(WorldFailure::Diverged)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DivergenceGuard {
    /// Maximum allowed `|qpos_i|` (default: `1.0e6`).
    pub max_abs_qpos: f64,
    /// Maximum allowed `|qvel_i|` (default: `1.0e5`).
    pub max_abs_qvel: f64,
    /// Maximum allowed `|qacc_i|` (default: `1.0e7`).
    pub max_abs_qacc: f64,
    /// Maximum allowed `|energy_pos| + |energy_vel|` (default: `1.0e12`).
    pub max_abs_energy: f64,
}

impl Default for DivergenceGuard {
    fn default() -> Self {
        Self {
            max_abs_qpos: 1.0e6,
            max_abs_qvel: 1.0e5,
            max_abs_qacc: 1.0e7,
            max_abs_energy: 1.0e12,
        }
    }
}

/// Specification for one rigid body inside [`BatchModelSpec`].
#[derive(Debug, Clone, PartialEq)]
pub struct BodySpec {
    /// Parent body index (`None` for a tree root; must satisfy `parent < index`).
    pub parent: Option<usize>,
    /// Joint/body frame translation in parent frame (or world frame for roots), in m.
    pub pos: [f64; 3],
    /// Joint/body frame orientation quaternion `[w, x, y, z]`.
    pub quat: [f64; 4],
    /// Center of mass offset in body frame, in m.
    pub ipos: [f64; 3],
    /// Rigid-body mass, in kg (must be strictly `> 0` for dynamic bodies).
    pub mass: f64,
    /// Principal diagonal inertia about CoM in body frame, in kg*m^2 (strictly `> 0` for dynamic bodies).
    pub inertia: [f64; 3],
    /// Gravity compensation fraction (typically `0.0..=1.0`).
    pub gravcomp: f64,
    /// Optional per-root sleep policy (read for root bodies; ignored for child bodies).
    pub sleep_policy: BatchSleepPolicy,
}

/// Specification for one joint attached to a body inside [`BatchModelSpec`].
#[derive(Debug, Clone, PartialEq)]
pub struct JointSpec {
    /// Owning body index (`0..nbody`).
    pub body: usize,
    /// Joint kinematic type (`Hinge`, `Slide`, or `Free`).
    pub kind: BatchJointKind,
    /// Local joint axis (normalized automatically for `Hinge`/`Slide`; ignored for `Free`).
    pub axis: [f64; 3],
    /// Reflected rotor inertia per DOF (repeated for `Free`).
    pub armature: f64,
    /// Passive viscous damping per DOF.
    pub damping: f64,
    /// Passive spring stiffness per DOF (applied to `Hinge`/`Slide`; `0` for `Free`).
    pub stiffness: f64,
    /// Passive spring reference position (for `Hinge`/`Slide`).
    pub spring_ref: f64,
    /// Dry bearing frictionloss limit per DOF (`>= 0`).
    pub frictionloss: f64,
    /// Reference coordinate `qpos0` (length 1 for `Hinge`/`Slide`, or `[tx,ty,tz,qw,qx,qy,qz]` for `Free`).
    pub qpos0: Vec<f64>,
    /// Spring reference coordinate `qpos_spring` (defaults to `qpos0` if empty).
    pub qpos_spring: Vec<f64>,
}

/// Specification for one scalar actuator driving a single velocity DOF.
#[derive(Debug, Clone, PartialEq)]
pub struct ActuatorSpec {
    /// Driven velocity DOF index (`0..nv`).
    pub dof: usize,
    /// Gear transmission ratio (must be finite and nonzero).
    pub gear: f64,
    /// Position-servo proportional gain `kp` (`0.0` for direct torque/force motor).
    pub kp: f64,
    /// Dimensionless damping ratio `zeta >= 0` (converted by `set_const` into `dampratio_kv`).
    pub dampratio: f64,
    /// Actuator rotor inertia (`>= 0`, adds `gear^2 * armature` to `dof_m0[dof]`).
    pub armature: f64,
    /// Optional `[min, max]` control clamp (`[f64::NEG_INFINITY, f64::INFINITY]` for unclamped).
    pub ctrl_range: [f64; 2],
    /// Optional `[min, max]` force/torque clamp before gear multiplication.
    pub force_range: [f64; 2],
}

/// Specification for one collision/bounding sphere geom attached to a body.
#[derive(Debug, Clone, PartialEq)]
pub struct GeomSpec {
    /// Owning body index (`0..nbody`).
    pub body: usize,
    /// Local geom center in body frame, in m.
    pub pos: [f64; 3],
    /// Sphere radius, in m (`>= 0`).
    pub radius: f64,
    /// Coulomb friction coefficient `mu >= 0`.
    pub friction: f64,
    /// Normal compliant contact stiffness, in N/m (`>= 0`).
    pub stiffness: f64,
    /// Normal compliant contact damping, in N*s/m (`>= 0`).
    pub damping: f64,
}

/// Named reset keyframe (stored on [`BatchWorldModel`]).
#[derive(Debug, Clone, PartialEq)]
pub struct BatchKeyframe {
    /// Keyframe name.
    pub name: String,
    /// Simulation clock at reset, in s.
    pub time: f64,
    /// Generalized position snapshot (`nq`).
    pub qpos: Vec<f64>,
    /// Generalized velocity snapshot (`nv`).
    pub qvel: Vec<f64>,
    /// Actuator activation snapshot (`na`, optional — zeroed if empty).
    pub act: Vec<f64>,
    /// Control vector snapshot (`nu`, optional — zeroed if empty).
    pub ctrl: Vec<f64>,
}

/// Input specification compiled into an immutable [`BatchWorldModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct BatchModelSpec {
    /// Human-readable model name (e.g. `"quadruped"`, `"humanoid"`, `"arm6"`).
    pub name: String,
    /// Integration timestep `dt`, in s (strictly `> 0`).
    pub timestep: f64,
    /// World gravity acceleration vector, in m/s^2.
    pub gravity: [f64; 3],
    /// Flat ground plane elevation, in m (used when `ground_hfield` is `None`).
    pub ground_z: f64,
    /// Optional index into `assets.hfields` used as ground surface.
    pub ground_hfield: Option<usize>,
    /// Rigid bodies in topological order (`parent < index`).
    pub bodies: Vec<BodySpec>,
    /// Joints attached to bodies (`Free` allowed only as sole joint on a root body).
    pub joints: Vec<JointSpec>,
    /// Scalar actuators targeting single DOFs.
    pub actuators: Vec<ActuatorSpec>,
    /// Collision/bounding geoms attached to bodies.
    pub geoms: Vec<GeomSpec>,
    /// Named reset keyframes.
    pub keyframes: Vec<BatchKeyframe>,
    /// Shared heavy read-only assets behind `Arc<[T]>`.
    pub assets: BatchAssets,
    /// Sleeping-island configuration.
    pub sleep: BatchSleepConfig,
    /// Numerical divergence guard bounds.
    pub divergence: DivergenceGuard,
    /// Optional per-world contact budget cap (`None` = unbounded unless global pool sets one).
    pub contact_cap: Option<usize>,
    /// Optional auxiliary state sizes `(na, nhistory, neq, nmocap, nuserdata, nplastic)`.
    pub extra_state_dims: [usize; 6],
}

impl Default for BatchModelSpec {
    fn default() -> Self {
        Self {
            name: "unnamed".to_owned(),
            timestep: 0.002,
            gravity: [0.0, 0.0, -9.81],
            ground_z: 0.0,
            ground_hfield: None,
            bodies: Vec::new(),
            joints: Vec::new(),
            actuators: Vec::new(),
            geoms: Vec::new(),
            keyframes: Vec::new(),
            assets: BatchAssets::default(),
            sleep: BatchSleepConfig::default(),
            divergence: DivergenceGuard::default(),
            contact_cap: None,
            extra_state_dims: [0; 6],
        }
    }
}

/// Scalar constants written by `set_const` (tracked per world alongside expanded arrays).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldScalars {
    /// Number of bodies with `body_gravcomp > 0.0`.
    pub ngravcomp: usize,
    /// Total dynamic mass across all bodies, in kg.
    pub total_mass: f64,
}

/// Compiled articulated world model suitable for zero-copy sharing (`Arc<BatchWorldModel>`)
/// and shallow-copy per-thread domain-randomization overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchWorldModel {
    /// Human-readable model identifier.
    pub name: String,
    /// Canonical 15-bit packed state layout.
    pub layout: BatchStateLayout,
    /// Number of rigid bodies.
    pub nbody: usize,
    /// Number of kinematic trees (root bodies).
    pub ntree: usize,
    /// Number of joints.
    pub njnt: usize,
    /// Number of generalized positions.
    pub nq: usize,
    /// Number of generalized velocities.
    pub nv: usize,
    /// Number of actuators.
    pub nu: usize,
    /// Number of collision/bounding geoms.
    pub ngeom: usize,

    // --- Fixed topology (shared/immutable during DR) ---
    /// Parent body index (`None` for roots).
    pub body_parent: Vec<Option<usize>>,
    /// Tree index owning each body (`0..ntree`).
    pub body_tree: Vec<usize>,
    /// First joint index on each body.
    pub body_jnt_adr: Vec<usize>,
    /// Number of joints on each body.
    pub body_jnt_num: Vec<usize>,
    /// First geom index on each body (or via `body_geoms` indirect list).
    pub body_geom_list: Vec<Vec<usize>>,
    /// Root body index of each tree (`ntree`).
    pub tree_root_body: Vec<usize>,
    /// Sleep policy per tree (`ntree`).
    pub tree_sleep_policy: Vec<BatchSleepPolicy>,
    /// Joint indices grouped in body order (`njnt`).
    pub jnt_body: Vec<usize>,
    /// Joint kind per joint (`njnt`).
    pub jnt_kind: Vec<BatchJointKind>,
    /// Starting `qpos` offset per joint (`njnt`).
    pub jnt_qadr: Vec<usize>,
    /// Starting `qvel` offset per joint (`njnt`).
    pub jnt_dadr: Vec<usize>,
    /// Owning body index per velocity DOF (`nv`).
    pub dof_body: Vec<usize>,
    /// Parent velocity DOF in the kinematic tree (`nv`).
    pub dof_parent: Vec<Option<usize>>,
    /// Tree index owning each velocity DOF (`nv`).
    pub dof_tree: Vec<usize>,
    /// Joint index owning each velocity DOF (`nv`).
    pub dof_jnt: Vec<usize>,
    /// Local DOF index within its joint (`0` for Hinge/Slide, `0..6` for Free).
    pub dof_local_idx: Vec<usize>,
    /// Driven velocity DOF per actuator (`nu`).
    pub act_dof: Vec<usize>,
    /// Control clamp `[min, max]` per actuator (`nu`).
    pub act_ctrl_range: Vec<[f64; 2]>,
    /// Force/torque clamp `[min, max]` per actuator (`nu`).
    pub act_force_range: Vec<[f64; 2]>,
    /// Owning body per geom (`ngeom`).
    pub geom_body: Vec<usize>,
    /// Named reset keyframes.
    pub keyframes: Vec<BatchKeyframe>,
    /// Flat ground plane elevation, in m.
    pub ground_z: f64,
    /// Optional index into `assets.hfields`.
    pub ground_hfield: Option<usize>,
    /// Sleeping configuration.
    pub sleep: BatchSleepConfig,
    /// Numerical divergence guard bounds.
    pub divergence: DivergenceGuard,
    /// Optional per-world contact cap.
    pub contact_cap: Option<usize>,

    // --- Shared heavy read-only assets behind `Arc<[T]>` ---
    /// Shared heavy assets (meshes, heightfields, BVHs, octrees).
    pub assets: BatchAssets,

    // --- Randomizable input arrays (flat `f64` matching `ModelField`) ---
    /// `3 * nbody`.
    pub body_pos: Vec<f64>,
    /// `4 * nbody`.
    pub body_quat: Vec<f64>,
    /// `nbody`.
    pub body_mass: Vec<f64>,
    /// `3 * nbody`.
    pub body_ipos: Vec<f64>,
    /// `3 * nbody`.
    pub body_inertia: Vec<f64>,
    /// `nbody`.
    pub body_gravcomp: Vec<f64>,
    /// `3 * njnt`.
    pub jnt_axis: Vec<f64>,
    /// `nq`.
    pub qpos0: Vec<f64>,
    /// `nq`.
    pub qpos_spring: Vec<f64>,
    /// `nv`.
    pub dof_armature: Vec<f64>,
    /// `nv`.
    pub dof_damping: Vec<f64>,
    /// `nv`.
    pub dof_stiffness: Vec<f64>,
    /// `nv`.
    pub dof_spring_ref: Vec<f64>,
    /// `nv`.
    pub dof_frictionloss: Vec<f64>,
    /// `nu`.
    pub act_gear: Vec<f64>,
    /// `nu`.
    pub act_kp: Vec<f64>,
    /// `nu`.
    pub act_dampratio: Vec<f64>,
    /// `nu`.
    pub act_armature: Vec<f64>,
    /// `3 * ngeom`.
    pub geom_pos: Vec<f64>,
    /// `ngeom`.
    pub geom_radius: Vec<f64>,
    /// `ngeom`.
    pub geom_friction: Vec<f64>,
    /// `ngeom`.
    pub geom_stiffness: Vec<f64>,
    /// `ngeom`.
    pub geom_damping: Vec<f64>,
    /// `1`-element timestep array `[dt]`.
    pub timestep: [f64; 1],
    /// `3`-element gravity vector `[gx, gy, gz]`.
    pub gravity: [f64; 3],

    // --- Auto-derived `set_const` outputs ---
    /// `nbody`.
    pub subtree_mass: Vec<f64>,
    /// `nbody`.
    pub body_bound_radius: Vec<f64>,
    /// `3 * nbody`.
    pub body_xpos0: Vec<f64>,
    /// `4 * nbody`.
    pub body_xquat0: Vec<f64>,
    /// `3 * nbody`.
    pub subtree_com0: Vec<f64>,
    /// `nv`.
    pub dof_length: Vec<f64>,
    /// `nv`.
    pub dof_m0: Vec<f64>,
    /// `nv`.
    pub dof_invweight0: Vec<f64>,
    /// `2 * nbody` (`[trans_w, rot_w]` per body).
    pub body_invweight0: Vec<f64>,
    /// `nu`.
    pub dampratio_kv: Vec<f64>,
    /// `nv`.
    pub dof_efm0: Vec<f64>,
    /// Derived scalar constants.
    pub scalars: WorldScalars,
}

impl BatchWorldModel {
    /// Validate `spec`, compile topology, and run all four `set_const` groups
    /// (`Fixed | Kin0 | Inert0 | Spring`).
    #[allow(clippy::too_many_lines)]
    pub fn compile(spec: &BatchModelSpec) -> Result<Self, BatchError> {
        if spec.bodies.is_empty() {
            return Err(BatchError::InvalidModel(
                "model must define at least one body".to_owned(),
            ));
        }
        if !spec.timestep.is_finite() || spec.timestep <= 0.0 {
            return Err(BatchError::InvalidModel(format!(
                "timestep must be finite and > 0, got {}",
                spec.timestep
            )));
        }
        if spec.gravity.iter().any(|g| !g.is_finite()) || !spec.ground_z.is_finite() {
            return Err(BatchError::InvalidModel(
                "gravity and ground_z must be finite".to_owned(),
            ));
        }
        spec.assets.validate()?;
        if let Some(hi) = spec.ground_hfield {
            if hi >= spec.assets.hfields.len() {
                return Err(BatchError::InvalidModel(format!(
                    "ground_hfield index {hi} out of bounds (len {})",
                    spec.assets.hfields.len()
                )));
            }
        }
        if !spec.sleep.velocity_tolerance.is_finite()
            || spec.sleep.velocity_tolerance < 0.0
            || !spec.sleep.accel_tolerance.is_finite()
            || spec.sleep.accel_tolerance < 0.0
            || !spec.sleep.actuator_wake_tolerance.is_finite()
            || spec.sleep.actuator_wake_tolerance < 0.0
            || spec.sleep.min_awake_steps > (i32::MAX as u32) - 2
        {
            return Err(BatchError::InvalidModel(
                "invalid sleep configuration".to_owned(),
            ));
        }

        let nbody = spec.bodies.len();
        let mut body_parent = Vec::with_capacity(nbody);
        let mut body_tree = Vec::with_capacity(nbody);
        let mut tree_root_body = Vec::new();
        let mut tree_sleep_policy = Vec::new();
        let mut body_pos = Vec::with_capacity(3 * nbody);
        let mut body_quat = Vec::with_capacity(4 * nbody);
        let mut body_mass = Vec::with_capacity(nbody);
        let mut body_ipos = Vec::with_capacity(3 * nbody);
        let mut body_inertia = Vec::with_capacity(3 * nbody);
        let mut body_gravcomp = Vec::with_capacity(nbody);

        for (b, bs) in spec.bodies.iter().enumerate() {
            if let Some(p) = bs.parent {
                if p >= b {
                    return Err(BatchError::InvalidModel(format!(
                        "body {b} parent {p} must be < {b} (topological order required)"
                    )));
                }
                body_tree.push(body_tree[p]);
            } else {
                let tid = tree_root_body.len();
                tree_root_body.push(b);
                tree_sleep_policy.push(bs.sleep_policy);
                body_tree.push(tid);
            }
            body_parent.push(bs.parent);
            if bs.pos.iter().any(|x| !x.is_finite())
                || bs.quat.iter().any(|x| !x.is_finite())
                || bs.ipos.iter().any(|x| !x.is_finite())
                || !bs.mass.is_finite()
                || bs.mass <= 0.0
                || bs.inertia.iter().any(|x| !x.is_finite() || *x <= 0.0)
                || !bs.gravcomp.is_finite()
            {
                return Err(BatchError::InvalidModel(format!(
                    "body {b} has non-finite or non-positive inertial parameter"
                )));
            }
            let qn = (bs.quat[0] * bs.quat[0]
                + bs.quat[1] * bs.quat[1]
                + bs.quat[2] * bs.quat[2]
                + bs.quat[3] * bs.quat[3])
                .sqrt();
            if qn <= 1.0e-12 {
                return Err(BatchError::InvalidModel(format!(
                    "body {b} has near-zero quaternion norm"
                )));
            }
            let inv_qn = 1.0 / qn;
            body_pos.extend_from_slice(&bs.pos);
            body_quat.extend_from_slice(&[
                bs.quat[0] * inv_qn,
                bs.quat[1] * inv_qn,
                bs.quat[2] * inv_qn,
                bs.quat[3] * inv_qn,
            ]);
            body_mass.push(bs.mass);
            body_ipos.extend_from_slice(&bs.ipos);
            body_inertia.extend_from_slice(&bs.inertia);
            body_gravcomp.push(bs.gravcomp);
        }
        let ntree = tree_root_body.len();

        // Group joints in ascending body order (preserving relative declaration order per body).
        let mut joints_per_body: Vec<Vec<&JointSpec>> = vec![Vec::new(); nbody];
        for (ji, js) in spec.joints.iter().enumerate() {
            if js.body >= nbody {
                return Err(BatchError::InvalidModel(format!(
                    "joint {ji} references body {} >= nbody {nbody}",
                    js.body
                )));
            }
            joints_per_body[js.body].push(js);
        }

        let njnt = spec.joints.len();
        let mut body_jnt_adr = vec![0usize; nbody];
        let mut body_jnt_num = vec![0usize; nbody];
        let mut jnt_body = Vec::with_capacity(njnt);
        let mut jnt_kind = Vec::with_capacity(njnt);
        let mut jnt_axis = Vec::with_capacity(3 * njnt);
        let mut jnt_qadr = Vec::with_capacity(njnt);
        let mut jnt_dadr = Vec::with_capacity(njnt);
        let mut qpos0 = Vec::new();
        let mut qpos_spring = Vec::new();
        let mut dof_body = Vec::new();
        let mut dof_parent = Vec::new();
        let mut dof_tree = Vec::new();
        let mut dof_jnt = Vec::new();
        let mut dof_local_idx = Vec::new();
        let mut dof_armature = Vec::new();
        let mut dof_damping = Vec::new();
        let mut dof_stiffness = Vec::new();
        let mut dof_spring_ref = Vec::new();
        let mut dof_frictionloss = Vec::new();
        let mut body_last_dof: Vec<Option<usize>> = vec![None; nbody];

        for b in 0..nbody {
            body_jnt_adr[b] = jnt_body.len();
            body_jnt_num[b] = joints_per_body[b].len();
            let mut cur_parent_dof = body_parent[b].and_then(|p| body_last_dof[p]);

            for js in &joints_per_body[b] {
                if js.kind == BatchJointKind::Free
                    && (body_parent[b].is_some() || joints_per_body[b].len() != 1)
                {
                    return Err(BatchError::InvalidModel(format!(
                        "free joint on body {b} must be the sole joint on a root body"
                    )));
                }
                if !js.armature.is_finite()
                    || js.armature < 0.0
                    || !js.damping.is_finite()
                    || js.damping < 0.0
                    || !js.stiffness.is_finite()
                    || js.stiffness < 0.0
                    || !js.spring_ref.is_finite()
                    || !js.frictionloss.is_finite()
                    || js.frictionloss < 0.0
                {
                    return Err(BatchError::InvalidModel(format!(
                        "joint on body {b} has invalid scalar dynamics parameter"
                    )));
                }
                let axis = match js.kind {
                    BatchJointKind::Free => [0.0, 0.0, 1.0],
                    BatchJointKind::Hinge | BatchJointKind::Slide => {
                        if js.axis.iter().any(|x| !x.is_finite()) {
                            return Err(BatchError::InvalidModel(format!(
                                "joint on body {b} has non-finite axis"
                            )));
                        }
                        let an = (js.axis[0] * js.axis[0]
                            + js.axis[1] * js.axis[1]
                            + js.axis[2] * js.axis[2])
                            .sqrt();
                        if an <= 1.0e-12 {
                            return Err(BatchError::InvalidModel(format!(
                                "joint on body {b} has near-zero axis norm"
                            )));
                        }
                        [js.axis[0] / an, js.axis[1] / an, js.axis[2] / an]
                    }
                };
                let j_idx = jnt_body.len();
                let qa = qpos0.len();
                let da = dof_body.len();
                let jnq = js.kind.nq();
                let jnv = js.kind.nv();

                let q0_slice: Vec<f64> = if js.qpos0.is_empty() {
                    match js.kind {
                        BatchJointKind::Hinge | BatchJointKind::Slide => vec![0.0],
                        BatchJointKind::Free => {
                            let bp = spec.bodies[b].pos;
                            let bq = &body_quat[4 * b..4 * b + 4];
                            vec![bp[0], bp[1], bp[2], bq[0], bq[1], bq[2], bq[3]]
                        }
                    }
                } else {
                    if js.qpos0.len() != jnq || js.qpos0.iter().any(|x| !x.is_finite()) {
                        return Err(BatchError::InvalidModel(format!(
                            "joint on body {b} qpos0 must have {jnq} finite values"
                        )));
                    }
                    js.qpos0.clone()
                };
                let qs_slice: Vec<f64> = if js.qpos_spring.is_empty() {
                    q0_slice.clone()
                } else {
                    if js.qpos_spring.len() != jnq || js.qpos_spring.iter().any(|x| !x.is_finite())
                    {
                        return Err(BatchError::InvalidModel(format!(
                            "joint on body {b} qpos_spring must have {jnq} finite values"
                        )));
                    }
                    js.qpos_spring.clone()
                };
                if js.kind == BatchJointKind::Free {
                    let qn = (q0_slice[3] * q0_slice[3]
                        + q0_slice[4] * q0_slice[4]
                        + q0_slice[5] * q0_slice[5]
                        + q0_slice[6] * q0_slice[6])
                        .sqrt();
                    if qn <= 1.0e-12 {
                        return Err(BatchError::InvalidModel(format!(
                            "free joint on body {b} has near-zero qpos0 quaternion norm"
                        )));
                    }
                }

                jnt_body.push(b);
                jnt_kind.push(js.kind);
                jnt_axis.extend_from_slice(&axis);
                jnt_qadr.push(qa);
                jnt_dadr.push(da);
                qpos0.extend_from_slice(&q0_slice);
                qpos_spring.extend_from_slice(&qs_slice);

                for local_k in 0..jnv {
                    let d_idx = dof_body.len();
                    dof_body.push(b);
                    dof_parent.push(cur_parent_dof);
                    dof_tree.push(body_tree[b]);
                    dof_jnt.push(j_idx);
                    dof_local_idx.push(local_k);
                    dof_armature.push(js.armature);
                    dof_damping.push(js.damping);
                    let stiff = if js.kind == BatchJointKind::Free {
                        0.0
                    } else {
                        js.stiffness
                    };
                    dof_stiffness.push(stiff);
                    dof_spring_ref.push(js.spring_ref);
                    dof_frictionloss.push(js.frictionloss);
                    cur_parent_dof = Some(d_idx);
                }
            }
            body_last_dof[b] = cur_parent_dof;
        }

        let nq = qpos0.len();
        let nv = dof_body.len();

        let nu = spec.actuators.len();
        let mut act_dof = Vec::with_capacity(nu);
        let mut act_gear = Vec::with_capacity(nu);
        let mut act_kp = Vec::with_capacity(nu);
        let mut act_dampratio = Vec::with_capacity(nu);
        let mut act_armature = Vec::with_capacity(nu);
        let mut act_ctrl_range = Vec::with_capacity(nu);
        let mut act_force_range = Vec::with_capacity(nu);
        for (ai, act) in spec.actuators.iter().enumerate() {
            if act.dof >= nv {
                return Err(BatchError::InvalidModel(format!(
                    "actuator {ai} references dof {} >= nv {nv}",
                    act.dof
                )));
            }
            if !act.gear.is_finite()
                || act.gear == 0.0
                || !act.kp.is_finite()
                || act.kp < 0.0
                || !act.dampratio.is_finite()
                || act.dampratio < 0.0
                || !act.armature.is_finite()
                || act.armature < 0.0
                || act.ctrl_range[0].is_nan()
                || act.ctrl_range[1].is_nan()
                || act.ctrl_range[0] > act.ctrl_range[1]
                || act.force_range[0].is_nan()
                || act.force_range[1].is_nan()
                || act.force_range[0] > act.force_range[1]
            {
                return Err(BatchError::InvalidModel(format!(
                    "actuator {ai} has invalid parameter"
                )));
            }
            act_dof.push(act.dof);
            act_gear.push(act.gear);
            act_kp.push(act.kp);
            act_dampratio.push(act.dampratio);
            act_armature.push(act.armature);
            act_ctrl_range.push(act.ctrl_range);
            act_force_range.push(act.force_range);
        }

        let ngeom = spec.geoms.len();
        let mut geom_body = Vec::with_capacity(ngeom);
        let mut body_geom_list = vec![Vec::new(); nbody];
        let mut geom_pos = Vec::with_capacity(3 * ngeom);
        let mut geom_radius = Vec::with_capacity(ngeom);
        let mut geom_friction = Vec::with_capacity(ngeom);
        let mut geom_stiffness = Vec::with_capacity(ngeom);
        let mut geom_damping = Vec::with_capacity(ngeom);
        for (gi, g) in spec.geoms.iter().enumerate() {
            if g.body >= nbody {
                return Err(BatchError::InvalidModel(format!(
                    "geom {gi} references body {} >= nbody {nbody}",
                    g.body
                )));
            }
            if g.pos.iter().any(|x| !x.is_finite())
                || !g.radius.is_finite()
                || g.radius < 0.0
                || !g.friction.is_finite()
                || g.friction < 0.0
                || !g.stiffness.is_finite()
                || g.stiffness < 0.0
                || !g.damping.is_finite()
                || g.damping < 0.0
            {
                return Err(BatchError::InvalidModel(format!(
                    "geom {gi} has invalid parameter"
                )));
            }
            geom_body.push(g.body);
            body_geom_list[g.body].push(gi);
            geom_pos.extend_from_slice(&g.pos);
            geom_radius.push(g.radius);
            geom_friction.push(g.friction);
            geom_stiffness.push(g.stiffness);
            geom_damping.push(g.damping);
        }

        let [na, nhistory, neq, nmocap, nuserdata, nplastic] = spec.extra_state_dims;
        for (ki, kf) in spec.keyframes.iter().enumerate() {
            if !kf.time.is_finite()
                || kf.qpos.len() != nq
                || kf.qvel.len() != nv
                || (!kf.act.is_empty() && kf.act.len() != na)
                || (!kf.ctrl.is_empty() && kf.ctrl.len() != nu)
                || kf.qpos.iter().any(|x| !x.is_finite())
                || kf.qvel.iter().any(|x| !x.is_finite())
                || kf.act.iter().any(|x| !x.is_finite())
                || kf.ctrl.iter().any(|x| !x.is_finite())
            {
                return Err(BatchError::InvalidModel(format!(
                    "keyframe {ki} (`{}`) has wrong length or non-finite values",
                    kf.name
                )));
            }
        }

        let layout = BatchStateLayout {
            nq,
            nv,
            na,
            nhistory,
            nu,
            nbody,
            neq,
            nmocap,
            nuserdata,
            nplastic,
            nsleep: ntree,
        };

        let mut model = Self {
            name: spec.name.clone(),
            layout,
            nbody,
            ntree,
            njnt,
            nq,
            nv,
            nu,
            ngeom,
            body_parent,
            body_tree,
            body_jnt_adr,
            body_jnt_num,
            body_geom_list,
            tree_root_body,
            tree_sleep_policy,
            jnt_body,
            jnt_kind,
            jnt_qadr,
            jnt_dadr,
            dof_body,
            dof_parent,
            dof_tree,
            dof_jnt,
            dof_local_idx,
            act_dof,
            act_ctrl_range,
            act_force_range,
            geom_body,
            keyframes: spec.keyframes.clone(),
            ground_z: spec.ground_z,
            ground_hfield: spec.ground_hfield,
            sleep: spec.sleep,
            divergence: spec.divergence,
            contact_cap: spec.contact_cap,
            assets: spec.assets.clone(),
            body_pos,
            body_quat,
            body_mass,
            body_ipos,
            body_inertia,
            body_gravcomp,
            jnt_axis,
            qpos0,
            qpos_spring,
            dof_armature,
            dof_damping,
            dof_stiffness,
            dof_spring_ref,
            dof_frictionloss,
            act_gear,
            act_kp,
            act_dampratio,
            act_armature,
            geom_pos,
            geom_radius,
            geom_friction,
            geom_stiffness,
            geom_damping,
            timestep: [spec.timestep],
            gravity: spec.gravity,
            subtree_mass: vec![0.0; nbody],
            body_bound_radius: vec![0.0; nbody],
            body_xpos0: vec![0.0; 3 * nbody],
            body_xquat0: vec![0.0; 4 * nbody],
            subtree_com0: vec![0.0; 3 * nbody],
            dof_length: vec![1.0; nv],
            dof_m0: vec![0.0; nv],
            dof_invweight0: vec![0.0; nv],
            body_invweight0: vec![0.0; 2 * nbody],
            dampratio_kv: vec![0.0; nu],
            dof_efm0: vec![0.0; nv],
            scalars: WorldScalars {
                ngravcomp: 0,
                total_mass: 0.0,
            },
        };

        let mut scratch = super::dynamics::BatchWorldData::new(&model);
        compute_set_const_groups(&mut model, &mut scratch, SetConstGroupMask::ALL)
            .map_err(|f| BatchError::InvalidModel(f.to_string()))?;
        Ok(model)
    }

    /// Look up a named keyframe index on this model.
    #[must_use]
    pub fn keyframe_index(&self, name: &str) -> Option<usize> {
        self.keyframes.iter().position(|kf| kf.name == name)
    }

    /// Ground elevation and upward unit normal at world `(x, y)`.
    #[must_use]
    pub fn ground_sample(&self, x: f64, y: f64) -> (f64, [f64; 3]) {
        if let Some(hi) = self.ground_hfield {
            if let Some(hf) = self.assets.hfields.get(hi) {
                return hf.sample(x, y);
            }
        }
        (self.ground_z, [0.0, 0.0, 1.0])
    }

    /// Borrow the immutable flat `f64` slice corresponding to `field`.
    #[must_use]
    pub fn field_slice(&self, field: ModelField) -> &[f64] {
        match field {
            ModelField::BodyPos => &self.body_pos,
            ModelField::BodyQuat => &self.body_quat,
            ModelField::BodyMass => &self.body_mass,
            ModelField::BodyIpos => &self.body_ipos,
            ModelField::BodyInertia => &self.body_inertia,
            ModelField::BodyGravcomp => &self.body_gravcomp,
            ModelField::JntAxis => &self.jnt_axis,
            ModelField::Qpos0 => &self.qpos0,
            ModelField::QposSpring => &self.qpos_spring,
            ModelField::DofArmature => &self.dof_armature,
            ModelField::DofDamping => &self.dof_damping,
            ModelField::DofStiffness => &self.dof_stiffness,
            ModelField::DofSpringRef => &self.dof_spring_ref,
            ModelField::DofFrictionloss => &self.dof_frictionloss,
            ModelField::ActGear => &self.act_gear,
            ModelField::ActKp => &self.act_kp,
            ModelField::ActDampratio => &self.act_dampratio,
            ModelField::ActArmature => &self.act_armature,
            ModelField::GeomPos => &self.geom_pos,
            ModelField::GeomRadius => &self.geom_radius,
            ModelField::GeomFriction => &self.geom_friction,
            ModelField::GeomStiffness => &self.geom_stiffness,
            ModelField::GeomDamping => &self.geom_damping,
            ModelField::Timestep => &self.timestep,
            ModelField::Gravity => &self.gravity,
            ModelField::SubtreeMass => &self.subtree_mass,
            ModelField::BodyBoundRadius => &self.body_bound_radius,
            ModelField::BodyXpos0 => &self.body_xpos0,
            ModelField::BodyXquat0 => &self.body_xquat0,
            ModelField::SubtreeCom0 => &self.subtree_com0,
            ModelField::DofLength => &self.dof_length,
            ModelField::DofM0 => &self.dof_m0,
            ModelField::DofInvweight0 => &self.dof_invweight0,
            ModelField::BodyInvweight0 => &self.body_invweight0,
            ModelField::DampratioKv => &self.dampratio_kv,
            ModelField::DofEfm0 => &self.dof_efm0,
        }
    }

    /// Mutably borrow the flat `f64` slice corresponding to `field`.
    pub fn field_slice_mut(&mut self, field: ModelField) -> &mut [f64] {
        match field {
            ModelField::BodyPos => &mut self.body_pos,
            ModelField::BodyQuat => &mut self.body_quat,
            ModelField::BodyMass => &mut self.body_mass,
            ModelField::BodyIpos => &mut self.body_ipos,
            ModelField::BodyInertia => &mut self.body_inertia,
            ModelField::BodyGravcomp => &mut self.body_gravcomp,
            ModelField::JntAxis => &mut self.jnt_axis,
            ModelField::Qpos0 => &mut self.qpos0,
            ModelField::QposSpring => &mut self.qpos_spring,
            ModelField::DofArmature => &mut self.dof_armature,
            ModelField::DofDamping => &mut self.dof_damping,
            ModelField::DofStiffness => &mut self.dof_stiffness,
            ModelField::DofSpringRef => &mut self.dof_spring_ref,
            ModelField::DofFrictionloss => &mut self.dof_frictionloss,
            ModelField::ActGear => &mut self.act_gear,
            ModelField::ActKp => &mut self.act_kp,
            ModelField::ActDampratio => &mut self.act_dampratio,
            ModelField::ActArmature => &mut self.act_armature,
            ModelField::GeomPos => &mut self.geom_pos,
            ModelField::GeomRadius => &mut self.geom_radius,
            ModelField::GeomFriction => &mut self.geom_friction,
            ModelField::GeomStiffness => &mut self.geom_stiffness,
            ModelField::GeomDamping => &mut self.geom_damping,
            ModelField::Timestep => &mut self.timestep,
            ModelField::Gravity => &mut self.gravity,
            ModelField::SubtreeMass => &mut self.subtree_mass,
            ModelField::BodyBoundRadius => &mut self.body_bound_radius,
            ModelField::BodyXpos0 => &mut self.body_xpos0,
            ModelField::BodyXquat0 => &mut self.body_xquat0,
            ModelField::SubtreeCom0 => &mut self.subtree_com0,
            ModelField::DofLength => &mut self.dof_length,
            ModelField::DofM0 => &mut self.dof_m0,
            ModelField::DofInvweight0 => &mut self.dof_invweight0,
            ModelField::BodyInvweight0 => &mut self.body_invweight0,
            ModelField::DampratioKv => &mut self.dampratio_kv,
            ModelField::DofEfm0 => &mut self.dof_efm0,
        }
    }

    /// Restore all `set_const`-written output arrays and scalars from `template`.
    pub(crate) fn restore_set_const_outputs_from(&mut self, template: &Self) {
        for field in ModelField::DERIVED_OUTPUTS {
            self.field_slice_mut(field)
                .copy_from_slice(template.field_slice(field));
        }
        self.scalars = template.scalars;
    }

    /// Restore all mutable input & output arrays (keeping shared `Arc<[T]>` assets untouched).
    pub(crate) fn restore_all_fields_from(&mut self, template: &Self) {
        for field in ModelField::ALL {
            self.field_slice_mut(field)
                .copy_from_slice(template.field_slice(field));
        }
        self.scalars = template.scalars;
    }

    /// Integration timestep `dt`, in s.
    #[must_use]
    pub const fn dt(&self) -> f64 {
        self.timestep[0]
    }
}

const _: () = {
    assert!(ModelField::DofEfm0 as usize == 35);
    assert!(ModelField::ALL.len() == 36);
};

/// Bitwise comparison of two `f64` slices (`to_bits()` distinguishes `-0.0` vs `+0.0` and `NaN`).
#[must_use]
pub fn f64_slice_bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Modulo-broadcast override table held by a homogeneous `BatchRunner`.
///
/// Every field starts as `len() == 1` (single shared template row, zero broadcast memory).
#[derive(Debug, Clone)]
pub struct ModelOverrideTable {
    fields: [BroadcastField<f64>; 36],
    /// In persistent mode, snapshot of each expanded field at the time world `i`'s
    /// cached `Position`/`Velocity` stages were computed.
    applied: Vec<Option<Vec<f64>>>,
    /// Per-world derived scalars (`ngravcomp`, `total_mass`).
    pub scalars: Vec<WorldScalars>,
}

impl ModelOverrideTable {
    /// Initialize every field to a shared `len() == 1` broadcast copy of `template`.
    #[must_use]
    pub fn from_template(template: &BatchWorldModel, nsim: usize, persistent: bool) -> Self {
        let fields: [BroadcastField<f64>; 36] = core::array::from_fn(|idx| {
            let f = ModelField::ALL[idx];
            BroadcastField::shared(template.field_slice(f).to_vec())
        });
        let applied = if persistent {
            vec![None; 36]
        } else {
            Vec::new()
        };
        Self {
            fields,
            applied,
            scalars: vec![template.scalars; nsim],
        }
    }

    #[inline]
    const fn field_index(field: ModelField) -> usize {
        field as usize
    }

    /// Borrow the [`BroadcastField`] for `field`.
    #[must_use]
    pub fn field(&self, field: ModelField) -> &BroadcastField<f64> {
        &self.fields[Self::field_index(field)]
    }

    /// Mutably borrow the [`BroadcastField`] for `field`.
    pub fn field_mut(&mut self, field: ModelField) -> &mut BroadcastField<f64> {
        &mut self.fields[Self::field_index(field)]
    }

    /// Expand `field` to `nsim` rows (seeding any newly created persistent `applied` snapshot).
    pub fn expand(&mut self, field: ModelField, nsim: usize, derived: bool, persistent: bool) {
        let idx = Self::field_index(field);
        let was_expanded = self.fields[idx].is_expanded();
        self.fields[idx].expand_to(nsim, derived);
        if persistent && !was_expanded && self.fields[idx].is_expanded() {
            self.applied[idx] = Some(self.fields[idx].as_slice().to_vec());
        }
    }

    /// Replace `field` with a periodic modulo-broadcast table (`batch_len` rows).
    pub fn set_periodic(
        &mut self,
        field: ModelField,
        batch_len: usize,
        values: Vec<f64>,
        nsim: usize,
        persistent: bool,
    ) -> Result<(), BatchError> {
        let idx = Self::field_index(field);
        let was_len = self.fields[idx].len();
        let prev_row = self.fields[idx].as_slice().to_vec();
        let row_len = self.fields[idx].row_len();
        self.fields[idx].set_periodic(batch_len, values)?;
        if persistent && self.applied[idx].is_none() && batch_len > 1 {
            // Preserve the old applied values so `continues()` detects the edit and
            // does not reuse stale Position/Velocity stages.
            let mut old_applied = Vec::with_capacity(row_len * nsim);
            for w in 0..nsim {
                let slot = w % was_len;
                let s = slot * row_len;
                old_applied.extend_from_slice(&prev_row[s..s + row_len]);
            }
            self.applied[idx] = Some(old_applied);
        }
        Ok(())
    }

    /// Returns `true` if any field is currently expanded (`len() > 1`).
    #[must_use]
    pub fn any_expanded(&self) -> bool {
        self.fields.iter().any(BroadcastField::is_expanded)
    }

    /// Set of all currently expanded fields (`len() > 1`).
    #[must_use]
    pub fn expanded_set(&self) -> BTreeSet<ModelField> {
        let mut out = BTreeSet::new();
        for f in ModelField::ALL {
            if self.field(f).is_expanded() {
                out.insert(f);
            }
        }
        out
    }

    /// Whether `field` currently acts as a per-world input to `set_const`.
    #[must_use]
    pub fn is_set_const_input(&self, field: ModelField) -> bool {
        let bf = self.field(field);
        bf.is_expanded() && !bf.is_derived() && field.meta().is_input
    }

    /// Compute the transitive closure of dirty [`SetConstGroupMask`] groups,
    /// mirroring `mjBatch_::SetConstGroups()` (`batch.cc:633-650`).
    #[must_use]
    pub fn dirty_set_const_groups(&self) -> (SetConstGroupMask, BTreeSet<ModelField>) {
        let mut inputs = BTreeSet::new();
        let mut affected = BTreeSet::new();
        for f in ModelField::ALL {
            if self.is_set_const_input(f) {
                inputs.insert(f);
                affected.insert(f);
            }
        }
        let mut run = SetConstGroupMask::EMPTY;
        for group in SetConstGroup::ALL {
            let gmask = group.mask();
            let reads = affected.iter().any(|f| f.meta().reads.intersects(gmask));
            if !reads {
                continue;
            }
            run |= gmask;
            for out_f in ModelField::DERIVED_OUTPUTS {
                if out_f.meta().writes.intersects(gmask) {
                    affected.insert(out_f);
                }
            }
        }
        (run, inputs)
    }

    /// Overlay all expanded fields (modulo-indexed) for `world_id` into `dst`.
    /// When `for_set_const` is `true`, skips non-input derived outputs so
    /// `set_const` recomputes them cleanly from template defaults.
    pub fn apply_to_model(&self, world_id: usize, dst: &mut BatchWorldModel, for_set_const: bool) {
        for f in ModelField::ALL {
            let bf = self.field(f);
            if !bf.is_expanded() {
                continue;
            }
            if for_set_const && !f.meta().writes.is_empty() && !self.is_set_const_input(f) {
                continue;
            }
            dst.field_slice_mut(f).copy_from_slice(bf.row(world_id));
        }
        if !for_set_const {
            dst.scalars = self.scalars[world_id];
        }
    }

    /// Returns `true` when every expanded field for `world_id` matches the last
    /// applied snapshot used to compute its cached `Position`/`Velocity` stages.
    #[must_use]
    pub fn matches_applied(&self, world_id: usize) -> bool {
        if self.applied.is_empty() {
            return true;
        }
        for f in ModelField::ALL {
            let idx = Self::field_index(f);
            let bf = &self.fields[idx];
            if !bf.is_expanded() {
                continue;
            }
            let Some(app) = &self.applied[idx] else {
                return false;
            };
            let rl = bf.row_len();
            let start = world_id * rl;
            if !f64_slice_bits_eq(bf.row(world_id), &app[start..start + rl]) {
                return false;
            }
        }
        true
    }

    /// Record world `world_id`'s current expanded field rows as applied.
    pub fn snapshot_applied(&mut self, world_id: usize) {
        if self.applied.is_empty() {
            return;
        }
        for f in ModelField::ALL {
            let idx = Self::field_index(f);
            let bf = &self.fields[idx];
            if !bf.is_expanded() {
                continue;
            }
            let rl = bf.row_len();
            let row = bf.row(world_id);
            if let Some(app) = &mut self.applied[idx] {
                let start = world_id * rl;
                app[start..start + rl].copy_from_slice(row);
            }
        }
    }
}

/// Per-world execution status after the most recent batch call.
#[derive(Debug, Clone, PartialEq)]
pub enum WorldStatus {
    /// World completed its requested operation cleanly.
    Healthy,
    /// World encountered a typed error/divergence and was quarantined without
    /// corrupting any sibling world.
    Failed(WorldFailure),
    /// World observed `Cx::checkpoint()` cancellation and drained at an atomic
    /// step boundary with zero partial state corruption.
    Cancelled,
}

/// Typed per-world failure recorded inside [`WorldStatus::Failed`].
#[derive(Debug, Clone, PartialEq)]
pub enum WorldFailure {
    /// Non-finite (`NaN`/`Inf`) value detected in state (`time`, `qpos`, `qvel`, `act`).
    NonFiniteState {
        /// World index.
        world: usize,
        /// State component name.
        component: &'static str,
        /// Element index within that component.
        index: usize,
    },
    /// Non-finite (`NaN`/`Inf`) value detected in user control/force (`ctrl`, `qfrc_applied`, `xfrc_applied`).
    NonFiniteControl {
        /// World index.
        world: usize,
        /// Input component name.
        component: &'static str,
        /// Element index within that component.
        index: usize,
    },
    /// Free-root quaternion degenerated to near-zero norm.
    DegenerateQuaternion {
        /// World index.
        world: usize,
        /// Joint index.
        joint: usize,
    },
    /// Mass or implicit effective inertia matrix was not strictly positive definite.
    NonSpdMassMatrix {
        /// World index.
        world: usize,
        /// Failing diagonal DOF pivot index.
        dof: usize,
        /// Pivot value encountered.
        pivot: f64,
    },
    /// State, acceleration, or energy became non-finite or exceeded [`DivergenceGuard`].
    Diverged {
        /// World index.
        world: usize,
        /// Diverged quantity (`qpos`, `qvel`, `qacc`, `energy`).
        quantity: &'static str,
        /// Observed magnitude (or non-finite value).
        value: f64,
        /// Configured limit.
        limit: f64,
    },
    /// Contact count exceeded per-world `contact_cap` or shared [`super::GlobalContactPool`].
    ContactBudgetExceeded {
        /// World index.
        world: usize,
        /// Contacts required by this world on the substep.
        needed: usize,
        /// Available capacity (per-world cap or remaining global burst slots).
        capacity: usize,
        /// `true` when rejected by the shared global burst pool; `false` for per-world cap.
        global_pool: bool,
    },
    /// Circular-linked-list sleeping state failed cycle integrity validation.
    CorruptedSleepState {
        /// World index.
        world: usize,
        /// Tree index exhibiting the corrupted link.
        tree: usize,
        /// Invalid raw sleep word.
        raw_word: f64,
    },
    /// Randomized model parameter violated positivity/finiteness during `set_const`.
    InvalidModelParameter {
        /// World index.
        world: usize,
        /// Failing parameter name.
        field: &'static str,
        /// Element index.
        index: usize,
        /// Invalid value.
        value: f64,
    },
    /// Failure lowering or advancing this row through the articulated contact solver.
    #[cfg(feature = "robotics-world")]
    Robotics {
        /// World index.
        world: usize,
        /// Reason the model or step was refused.
        message: String,
    },
    /// Error returned explicitly by a user closure in `apply_with_cx`.
    UserError {
        /// World index.
        world: usize,
        /// Diagnostic message.
        message: String,
    },
}

impl fmt::Display for WorldFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteState {
                world,
                component,
                index,
            } => write!(f, "world {world}: non-finite state in {component}[{index}]"),
            Self::NonFiniteControl {
                world,
                component,
                index,
            } => write!(f, "world {world}: non-finite input in {component}[{index}]"),
            Self::DegenerateQuaternion { world, joint } => {
                write!(f, "world {world}: degenerate quaternion on joint {joint}")
            }
            Self::NonSpdMassMatrix { world, dof, pivot } => {
                write!(
                    f,
                    "world {world}: non-SPD mass matrix pivot at dof {dof} ({pivot})"
                )
            }
            Self::Diverged {
                world,
                quantity,
                value,
                limit,
            } => write!(
                f,
                "world {world}: {quantity} diverged ({value} exceeds limit {limit})"
            ),
            Self::ContactBudgetExceeded {
                world,
                needed,
                capacity,
                global_pool,
            } => write!(
                f,
                "world {world}: {} contact budget exceeded (needed {needed}, available {capacity})",
                if *global_pool { "global" } else { "per-world" }
            ),
            Self::CorruptedSleepState {
                world,
                tree,
                raw_word,
            } => write!(
                f,
                "world {world}: corrupted sleep link at tree {tree} (word {raw_word})"
            ),
            Self::InvalidModelParameter {
                world,
                field,
                index,
                value,
            } => write!(
                f,
                "world {world}: invalid model parameter {field}[{index}] = {value}"
            ),
            #[cfg(feature = "robotics-world")]
            Self::Robotics { world, message } => write!(f, "world {world} robotics: {message}"),
            Self::UserError { world, message } => write!(f, "world {world}: {message}"),
        }
    }
}

impl std::error::Error for WorldFailure {}

/// Top-level API refusal returned by `BatchRunner` construction or call validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchError {
    /// Requested `nsim == 0` (at least one world is required).
    ZeroWorlds,
    /// Requested `n_threads == 0` (at least one thread is required).
    ZeroThreads,
    /// Configured `max_threads_cap == 0`.
    InvalidThreadCap {
        /// Invalid cap value.
        cap: usize,
    },
    /// Requested `n_threads` exceeded RULE 1.1 cap without valid `ElevatedThreadBudget`.
    ThreadCapExceeded {
        /// Requested worker count.
        requested: usize,
        /// Effective permitted cap.
        cap: usize,
    },
    /// Invalid `ElevatedThreadBudget` admission (zero limit or empty approval reason).
    InvalidElevatedBudget(String),
    /// Global burst contact pool was requested with `persistent = false`.
    GlobalContactPoolRequiresPersistent,
    /// Global burst contact pool had zero `max_total_contacts` or zero `per_world_cap`.
    InvalidContactPoolConfig {
        /// Configured max total contacts.
        max_total_contacts: usize,
        /// Configured per-world cap.
        per_world_cap: usize,
    },
    /// Invalid [`BatchModelSpec`].
    InvalidModel(String),
    /// Subset `ids` slice was unsorted, contained duplicates, or was out of `0..nsim`.
    InvalidSubsetIds {
        /// Offending position inside `ids`.
        position: usize,
        /// Offending world id value.
        id: usize,
        /// Batch world count.
        nsim: usize,
        /// Failure explanation.
        reason: &'static str,
    },
    /// Requested `n_steps == 0` in `step` or `rollout`.
    ZeroSteps,
    /// World index out of `0..nsim`.
    WorldOutOfBounds {
        /// Requested world index.
        world: usize,
        /// Batch world count.
        nsim: usize,
    },
    /// Invalid or non-single-bit [`BatchStateMask`].
    InvalidStateMask(u32),
    /// Operation is supported only on homogeneous batches (e.g. `expand_field`, `set_const`).
    HeterogeneousUnsupported(&'static str),
    /// Keyframe selection slice length did not match selected world count, or index/name was invalid.
    InvalidKeyframe(String),
    /// Rollout control mask contained non-`USER` bits or buffer length mismatched `(n_sel, n_steps, width)`.
    InvalidRolloutControls(String),
    /// Broadcast field buffer length did not match `row_len * batch_len`.
    InvalidBroadcastShape {
        /// Expected element count.
        expected: usize,
        /// Provided element count.
        actual: usize,
    },
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroWorlds => write!(f, "batch requires at least one world (nsim >= 1)"),
            Self::ZeroThreads => write!(f, "batch requires at least one thread (n_threads >= 1)"),
            Self::InvalidThreadCap { cap } => {
                write!(f, "max_threads_cap must be >= 1, got {cap}")
            }
            Self::ThreadCapExceeded { requested, cap } => write!(
                f,
                "requested n_threads ({requested}) exceeds RULE 1.1 cap ({cap}); supply ElevatedThreadBudget"
            ),
            Self::InvalidElevatedBudget(msg) => write!(f, "invalid elevated thread budget: {msg}"),
            Self::GlobalContactPoolRequiresPersistent => {
                write!(
                    f,
                    "GlobalContactPool requires BatchConfig.persistent = true"
                )
            }
            Self::InvalidContactPoolConfig {
                max_total_contacts,
                per_world_cap,
            } => write!(
                f,
                "invalid GlobalContactPoolConfig: max_total_contacts={max_total_contacts}, per_world_cap={per_world_cap}"
            ),
            Self::InvalidModel(msg) => write!(f, "invalid model: {msg}"),
            Self::InvalidSubsetIds {
                position,
                id,
                nsim,
                reason,
            } => write!(
                f,
                "invalid subset ids[{position}] = {id} (nsim={nsim}): {reason}"
            ),
            Self::ZeroSteps => write!(f, "n_steps must be >= 1"),
            Self::WorldOutOfBounds { world, nsim } => {
                write!(f, "world index {world} out of bounds (nsim={nsim})")
            }
            Self::InvalidStateMask(bits) => write!(f, "invalid BatchStateMask bits {bits:#x}"),
            Self::HeterogeneousUnsupported(op) => {
                write!(f, "{op} is not supported on heterogeneous model batches")
            }
            Self::InvalidKeyframe(msg) => write!(f, "invalid keyframe: {msg}"),
            Self::InvalidRolloutControls(msg) => write!(f, "invalid rollout controls: {msg}"),
            Self::InvalidBroadcastShape { expected, actual } => {
                write!(f, "broadcast buffer len {actual} != expected {expected}")
            }
        }
    }
}

impl std::error::Error for BatchError {}

pub(super) fn normalize_free_quat(quat_wxyz: [f64; 4]) -> Result<[f64; 4], BatchError> {
    if !quat_wxyz.iter().all(|c| c.is_finite()) {
        return Err(BatchError::InvalidModel(
            "free-joint quaternion must be finite".to_owned(),
        ));
    }
    let max_abs = quat_wxyz.iter().fold(0.0_f64, |acc, c| acc.max(c.abs()));
    if max_abs == 0.0 {
        return Err(BatchError::InvalidModel(
            "free-joint quaternion must have nonzero norm".to_owned(),
        ));
    }
    let s = quat_wxyz.map(|c| c / max_abs);
    let inv = 1.0 / (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
    if !inv.is_finite() {
        return Err(BatchError::InvalidModel(
            "free-joint quaternion normalization overflowed".to_owned(),
        ));
    }
    Ok(s.map(|c| c * inv))
}

fn rotate_free_omega(unit_quat_wxyz: [f64; 4], omega: [f64; 3]) -> Result<[f64; 3], BatchError> {
    let [w, x, y, z] = unit_quat_wxyz;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    let rows = [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ];
    let direct = rows.map(|r| r[0] * omega[0] + r[1] * omega[1] + r[2] * omega[2]);
    if direct.iter().all(|c| c.is_finite()) {
        return Ok(direct);
    }
    let peak = omega[0].abs().max(omega[1].abs()).max(omega[2].abs());
    if peak == 0.0 {
        return Err(BatchError::InvalidModel(
            "rotated free-joint angular velocity overflowed".to_owned(),
        ));
    }
    let scaled = omega.map(|c| c / peak);
    let out = rows.map(|r| (r[0] * scaled[0] + r[1] * scaled[1] + r[2] * scaled[2]) * peak);
    if !out.iter().all(|c| c.is_finite()) {
        return Err(BatchError::InvalidModel(
            "rotated free-joint angular velocity overflowed".to_owned(),
        ));
    }
    Ok(out)
}

/// Convert a 6-DOF free-joint velocity from `fs_mbd::articulated::JointKind::Free`
/// / MuJoCo `mjJNT_FREE` convention (`[vx_world, vy_world, vz_world, wx_body,
/// wy_body, wz_body]`, right-multiplied `q_next = q * exp(dt * w_body)`) into
/// [`BatchJointKind::Free`] convention (`[wx_world, wy_world, wz_world,
/// vx_world, vy_world, vz_world]`, left-multiplied `q_next = exp(dt * w_world) * q`).
///
/// `quat_wxyz` is the body orientation `[w, x, y, z]` mapping body vectors into
/// world coordinates (`v_world = R(q) * v_body`); any finite nonzero quaternion
/// is normalized before rotation.
///
/// # Errors
/// Returns [`BatchError::InvalidModel`] if `quat_wxyz` or `mbd_qvel` contains
/// non-finite values, `quat_wxyz` has zero norm, or rotating the angular
/// velocity overflows `f64`.
pub fn free_qvel_from_mbd(
    quat_wxyz: [f64; 4],
    mbd_qvel: [f64; 6],
) -> Result<[f64; 6], BatchError> {
    if !mbd_qvel.iter().all(|c| c.is_finite()) {
        return Err(BatchError::InvalidModel(
            "free-joint mbd velocity must be finite".to_owned(),
        ));
    }
    let q = normalize_free_quat(quat_wxyz)?;
    let [ww0, ww1, ww2] = rotate_free_omega(q, [mbd_qvel[3], mbd_qvel[4], mbd_qvel[5]])?;
    Ok([ww0, ww1, ww2, mbd_qvel[0], mbd_qvel[1], mbd_qvel[2]])
}

/// Inverse of [`free_qvel_from_mbd`]: convert a [`BatchJointKind::Free`]
/// velocity (`[wx_world, wy_world, wz_world, vx_world, vy_world, vz_world]`)
/// into `fs_mbd::articulated::JointKind::Free` / MuJoCo `mjJNT_FREE` convention
/// (`[vx_world, vy_world, vz_world, wx_body, wy_body, wz_body]`).
///
/// # Errors
/// Returns [`BatchError::InvalidModel`] if `quat_wxyz` or `batch_qvel` contains
/// non-finite values, `quat_wxyz` has zero norm, or rotating the angular
/// velocity overflows `f64`.
pub fn free_qvel_to_mbd(
    quat_wxyz: [f64; 4],
    batch_qvel: [f64; 6],
) -> Result<[f64; 6], BatchError> {
    if !batch_qvel.iter().all(|c| c.is_finite()) {
        return Err(BatchError::InvalidModel(
            "free-joint batch velocity must be finite".to_owned(),
        ));
    }
    let [w, x, y, z] = normalize_free_quat(quat_wxyz)?;
    // Apply R(q)^T = R(q^{-1}).
    let [wb0, wb1, wb2] =
        rotate_free_omega([w, -x, -y, -z], [batch_qvel[0], batch_qvel[1], batch_qvel[2]])?;
    Ok([batch_qvel[3], batch_qvel[4], batch_qvel[5], wb0, wb1, wb2])
}

#[cfg(test)]
mod free_twist_tests {
    use super::*;

    fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    }

    fn qexp(theta: [f64; 3]) -> [f64; 4] {
        let ang = (theta[0] * theta[0] + theta[1] * theta[1] + theta[2] * theta[2]).sqrt();
        if ang == 0.0 {
            return [1.0, 0.0, 0.0, 0.0];
        }
        let s = (0.5 * ang).sin() / ang;
        [(0.5 * ang).cos(), theta[0] * s, theta[1] * s, theta[2] * s]
    }

    #[test]
    fn free_qvel_roundtrip_and_left_right_exp_match() {
        let q = normalize_free_quat([0.7, -0.3, 0.5, 0.4]).expect("unit quat");
        let v_mbd = [1.25, -0.75, 2.5, 0.4, -1.1, 0.8];
        let v_batch = free_qvel_from_mbd(q, v_mbd).expect("from_mbd");
        let back = free_qvel_to_mbd(q, v_batch).expect("to_mbd");
        for i in 0..6 {
            assert!((back[i] - v_mbd[i]).abs() < 1.0e-14, "idx {i}");
        }
        assert_eq!(&v_batch[3..6], &v_mbd[0..3]);

        // exp(dt * w_world) * q == q * exp(dt * w_body)
        let dt = 0.02;
        let q_left = qmul(qexp([dt * v_batch[0], dt * v_batch[1], dt * v_batch[2]]), q);
        let q_right = qmul(q, qexp([dt * v_mbd[3], dt * v_mbd[4], dt * v_mbd[5]]));
        for k in 0..4 {
            assert!((q_left[k] - q_right[k]).abs() < 1.0e-14, "quat {k}");
        }

        assert!(free_qvel_from_mbd([0.0; 4], v_mbd).is_err());
        assert!(free_qvel_to_mbd([f64::NAN, 0.0, 0.0, 1.0], v_batch).is_err());
        assert!(free_qvel_from_mbd(q, [f64::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0]).is_err());

        // True rotated magnitude sqrt(2) * 1.5e308 > f64::MAX must refuse instead of
        // returning Ok([inf, ...]).
        let q_z45 = [
            (core::f64::consts::FRAC_PI_8).cos(),
            0.0,
            0.0,
            (core::f64::consts::FRAC_PI_8).sin(),
        ];
        assert!(free_qvel_from_mbd(q_z45, [0.0, 0.0, 0.0, 1.5e308, -1.5e308, 0.0]).is_err());
        assert!(free_qvel_to_mbd(q_z45, [1.5e308, 1.5e308, 0.0, 0.0, 0.0, 0.0]).is_err());

        // Spurious intermediate overflow: for q = normalize([1, 1, 1, 0]), row 2 is
        // [-2/3, 2/3, -1/3], so direct `r2[0]*w0 + r2[1]*w1 = 2.0e308` overflows f64::MAX
        // while the exact rotated vector is [1.5e308, -1.5e308, 1.5e308].
        let recovered = free_qvel_from_mbd(
            [1.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, -1.5e308, 1.5e308, 1.5e308],
        )
        .expect("peak-scaled fallback recovers exact representable rotated omega");
        assert!((recovered[0] - 1.5e308).abs() < 1.0e294);
        assert!((recovered[1] - (-1.5e308)).abs() < 1.0e294);
        assert!((recovered[2] - 1.5e308).abs() < 1.0e294);
    }
}
