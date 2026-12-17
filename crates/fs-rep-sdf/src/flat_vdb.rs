//! Compiled flat 8³ sparse tile grid ([`FlatVdbGrid`]), leaf-boundary-split
//! mass-conserving compact quartic splatting ([`splat_quartic_conserving`]),
//! and FrankenVDB / flat-grid memory-budget accounting ([`VdbBudgetTracker`]).
//!
//! Layer: L2 (`fs-rep-sdf`). Companion to [`crate::VdbGrid`] for hot stencil
//! loops (7-point FD Laplacian, narrow-band evolution, D3Q19/D3Q27 LBM
//! streaming, volumetric raymarching) and particle-to-grid density splatting.
//!
//! # Layout & Determinism
//!
//! - Allocated 8³ tiles are stored in strict canonical `(z, y, x)`
//!   lexicographical order of their 8-aligned origins `[x & !7, y & !7, z & !7]`.
//! - Within each tile, voxel `(x, y, z)` occupies linear index
//!   `(x & 7) + 8 * (y & 7) + 64 * (z & 7)`, identical to [`crate::VdbGrid`]'s
//!   `Leaf` layout, so compilation copies each 512-voxel tile and its 8-word
//!   bitmask directly with zero re-indexing.
//! - Face-adjacent 6-neighbor tile indices (`-x, +x, -y, +y, -z, +z`) are
//!   precomputed in `neighbors: Vec<[u32; 6]>`, eliminating tree walks and hash
//!   probes in stencil inner loops.
//! - Random tile queries use a deterministic power-of-two open-addressed
//!   fingerprint table (`lookup: Vec<(u32, u32)>`, load factor `<= 0.5`) with
//!   wrapping `u32` spatial hashing (zero `HashMap`, zero overflow panics on
//!   negative/extreme `i32` coordinates).

#![deny(unsafe_code)]

use crate::vdb::{
    INTERNAL_DIM, INTERNAL_LOG2, INTERNAL_NODE_RESIDENT_BYTES, LEAF_DIM, LEAF_LOG2, LEAF_VOLUME,
    VdbGrid, VdbStats, leaf_entry_bytes,
};
use fs_exec::Cx;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

/// Edge length of one sparse tile along each axis (`8` voxels).
pub const FLAT_VDB_TILE_DIM: i32 = LEAF_DIM;

/// Base-2 logarithm of [`FLAT_VDB_TILE_DIM`] (`3`).
pub const FLAT_VDB_TILE_LOG2: i32 = LEAF_LOG2;

/// Number of voxels in one 8³ tile (`512`).
pub const FLAT_VDB_TILE_VOLUME: usize = LEAF_VOLUME;

/// Number of `u64` words in one tile's 512-bit active mask (`8`).
pub const FLAT_VDB_MASK_WORDS: usize = LEAF_VOLUME / 64;

/// Number of 8³ leaves per axis inside one FrankenVDB `32^3` internal node.
pub const VDB_INTERNAL_DIM: i32 = INTERNAL_DIM;

/// Voxel span of one FrankenVDB `32^3` internal node along each axis (`256`).
pub const VDB_INTERNAL_VOXEL_SPAN: i32 = LEAF_DIM * INTERNAL_DIM;

/// Base-2 shift from global voxel coordinate to FrankenVDB internal-node root key (`8`).
pub const VDB_INTERNAL_VOXEL_SHIFT: i32 = LEAF_LOG2 + INTERNAL_LOG2;

/// Sentinel tile row index indicating an absent neighbor or empty lookup slot.
pub const TILE_ABSENT: u32 = u32::MAX;

/// Maximum number of tiles supported by [`FlatVdbGrid`] (`u32::MAX / 512`).
///
/// Guarantees `n_tiles * 512 <= u32::MAX`, `tile_row < TILE_ABSENT`, and
/// power-of-two lookup table sizing without overflow.
pub const MAX_FLAT_VDB_TILES: usize = (u32::MAX as usize) / FLAT_VDB_TILE_VOLUME;

/// Maximum admissible normalized particle grid coordinate magnitude `|p_i / h|`
/// in [`splat_quartic_conserving`]. Values with `|p_i / h| >= 1e9` or non-finite
/// values are refused cleanly before integer conversion.
pub const MAX_SPLAT_GRID_COORD: f64 = 1.0e9;

/// Bounded tile stride between `Cx::checkpoint()` polls during compilation and
/// decompilation.
const CX_POLL_TILE_STRIDE: usize = 64;

/// Bounded particle stride between `Cx::checkpoint()` polls during splatting.
const CX_POLL_PARTICLE_STRIDE: usize = 256;

/// Six face-adjacent neighbor directions in canonical order (`-x, +x, -y, +y, -z, +z`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Face6 {
    /// Negative X neighbor (`origin + [-8, 0, 0]`).
    NegX = 0,
    /// Positive X neighbor (`origin + [+8, 0, 0]`).
    PosX = 1,
    /// Negative Y neighbor (`origin + [0, -8, 0]`).
    NegY = 2,
    /// Positive Y neighbor (`origin + [0, +8, 0]`).
    PosY = 3,
    /// Negative Z neighbor (`origin + [0, 0, -8]`).
    NegZ = 4,
    /// Positive Z neighbor (`origin + [0, 0, +8]`).
    PosZ = 5,
}

impl Face6 {
    /// All six faces in canonical index order `0..6`.
    pub const ALL: [Face6; 6] = [
        Face6::NegX,
        Face6::PosX,
        Face6::NegY,
        Face6::PosY,
        Face6::NegZ,
        Face6::PosZ,
    ];

    /// Opposite face direction (`NegX <-> PosX`, `NegY <-> PosY`, `NegZ <-> PosZ`).
    #[inline]
    #[must_use]
    pub const fn opposite(self) -> Face6 {
        match self {
            Face6::NegX => Face6::PosX,
            Face6::PosX => Face6::NegX,
            Face6::NegY => Face6::PosY,
            Face6::PosY => Face6::NegY,
            Face6::NegZ => Face6::PosZ,
            Face6::PosZ => Face6::NegZ,
        }
    }

    /// Unit voxel step vector along this face direction.
    #[inline]
    #[must_use]
    pub const fn unit_offset(self) -> [i32; 3] {
        match self {
            Face6::NegX => [-1, 0, 0],
            Face6::PosX => [1, 0, 0],
            Face6::NegY => [0, -1, 0],
            Face6::PosY => [0, 1, 0],
            Face6::NegZ => [0, 0, -1],
            Face6::PosZ => [0, 0, 1],
        }
    }

    /// Tile-origin step vector (`±8` voxels) along this face direction.
    #[inline]
    #[must_use]
    pub const fn tile_offset(self) -> [i32; 3] {
        match self {
            Face6::NegX => [-FLAT_VDB_TILE_DIM, 0, 0],
            Face6::PosX => [FLAT_VDB_TILE_DIM, 0, 0],
            Face6::NegY => [0, -FLAT_VDB_TILE_DIM, 0],
            Face6::PosY => [0, FLAT_VDB_TILE_DIM, 0],
            Face6::NegZ => [0, 0, -FLAT_VDB_TILE_DIM],
            Face6::PosZ => [0, 0, FLAT_VDB_TILE_DIM],
        }
    }

    /// Compute the 8-aligned neighbor tile origin along this face, returning
    /// `None` if stepping by `±8` would overflow or underflow `i32`.
    #[inline]
    #[must_use]
    pub const fn checked_neighbor_origin(self, origin: [i32; 3]) -> Option<[i32; 3]> {
        match self {
            Face6::NegX => match origin[0].checked_sub(FLAT_VDB_TILE_DIM) {
                Some(x) => Some([x, origin[1], origin[2]]),
                None => None,
            },
            Face6::PosX => match origin[0].checked_add(FLAT_VDB_TILE_DIM) {
                Some(x) => Some([x, origin[1], origin[2]]),
                None => None,
            },
            Face6::NegY => match origin[1].checked_sub(FLAT_VDB_TILE_DIM) {
                Some(y) => Some([origin[0], y, origin[2]]),
                None => None,
            },
            Face6::PosY => match origin[1].checked_add(FLAT_VDB_TILE_DIM) {
                Some(y) => Some([origin[0], y, origin[2]]),
                None => None,
            },
            Face6::NegZ => match origin[2].checked_sub(FLAT_VDB_TILE_DIM) {
                Some(z) => Some([origin[0], origin[1], z]),
                None => None,
            },
            Face6::PosZ => match origin[2].checked_add(FLAT_VDB_TILE_DIM) {
                Some(z) => Some([origin[0], origin[1], z]),
                None => None,
            },
        }
    }
}

/// True when `origin` is aligned to an 8³ tile boundary (`origin[d] & 7 == 0`).
#[inline]
#[must_use]
pub const fn is_tile_aligned(origin: [i32; 3]) -> bool {
    ((origin[0] | origin[1] | origin[2]) & (FLAT_VDB_TILE_DIM - 1)) == 0
}

/// Floor-align an arbitrary voxel coordinate to its enclosing 8³ tile origin.
///
/// Works identically for negative coordinates in two's complement
/// (e.g. `[-1, -8, -9]` maps to `[-8, -8, -16]`).
#[inline]
#[must_use]
pub const fn tile_origin_of(coord: [i32; 3]) -> [i32; 3] {
    [
        coord[0] & !(FLAT_VDB_TILE_DIM - 1),
        coord[1] & !(FLAT_VDB_TILE_DIM - 1),
        coord[2] & !(FLAT_VDB_TILE_DIM - 1),
    ]
}

/// Linear voxel index inside an 8³ tile: `(x & 7) + 8*(y & 7) + 64*(z & 7)`.
///
/// Matches [`crate::VdbGrid`]'s internal leaf layout identically.
#[inline]
#[must_use]
pub const fn local_voxel_index(coord: [i32; 3]) -> usize {
    let lx = (coord[0] & (FLAT_VDB_TILE_DIM - 1)) as usize;
    let ly = (coord[1] & (FLAT_VDB_TILE_DIM - 1)) as usize;
    let lz = (coord[2] & (FLAT_VDB_TILE_DIM - 1)) as usize;
    (lz << 6) | (ly << 3) | lx
}

/// Canonical `(z, y, x)` sort key for an 8-aligned tile origin.
#[inline]
#[must_use]
pub const fn tile_key_zyx(origin: [i32; 3]) -> (i32, i32, i32) {
    (origin[2], origin[1], origin[0])
}

/// FrankenVDB 2-level `32^3` internal-node root key containing `origin`.
#[inline]
#[must_use]
pub const fn vdb_internal_key(origin: [i32; 3]) -> [i32; 3] {
    [
        origin[0] >> VDB_INTERNAL_VOXEL_SHIFT,
        origin[1] >> VDB_INTERNAL_VOXEL_SHIFT,
        origin[2] >> VDB_INTERNAL_VOXEL_SHIFT,
    ]
}

/// Deterministic spatial fingerprint hash for an 8-aligned tile origin.
///
/// Uses arithmetic right shift `k[d] >> 3` (equivalent to `div_euclid(8)` for
/// every `i32`, including negatives and `i32::MIN`) and wrapping `u32`
/// multiplications so debug builds never overflow on negative or large keys.
#[inline]
#[must_use]
pub const fn tile_fingerprint(origin: [i32; 3]) -> u32 {
    let tx = (origin[0] >> FLAT_VDB_TILE_LOG2) as u32;
    let ty = (origin[1] >> FLAT_VDB_TILE_LOG2) as u32;
    let tz = (origin[2] >> FLAT_VDB_TILE_LOG2) as u32;
    tx.wrapping_mul(73_856_093)
        ^ ty.wrapping_mul(19_349_663)
        ^ tz.wrapping_mul(83_492_791)
}

/// Linear index in `0..27` for a 3×3×3 tile neighborhood offset
/// `(dx, dy, dz) in {-1, 0, +1}^3` in canonical `(z, y, x)` order.
///
/// Center `(0, 0, 0)` maps to index `13`.
#[inline]
#[must_use]
pub const fn stencil_27_index(dx: i32, dy: i32, dz: i32) -> usize {
    debug_assert!(matches!(dx, -1..=1));
    debug_assert!(matches!(dy, -1..=1));
    debug_assert!(matches!(dz, -1..=1));
    ((dz + 1) * 9 + (dy + 1) * 3 + (dx + 1)) as usize
}

/// Power-of-two slot count for [`FlatVdbGrid`]'s open-addressed lookup table:
/// `next_pow2(2 * n_tiles).max(1)` with load factor `<= 0.5`.
#[inline]
#[must_use]
pub const fn flat_lookup_slots(n_tiles: usize) -> Option<usize> {
    if n_tiles > MAX_FLAT_VDB_TILES {
        return None;
    }
    let Some(doubled) = n_tiles.checked_mul(2) else {
        return None;
    };
    let min_slots = if doubled == 0 { 1 } else { doubled };
    min_slots.checked_next_power_of_two()
}

// ---------------------------------------------------------------------------
// Error & budget accounting types
// ---------------------------------------------------------------------------

/// Memory-budget or cancellation refusal for FrankenVDB / [`FlatVdbGrid`]
/// allocation tracking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VdbBudgetError {
    /// Adding `requested_bytes` to `used_bytes` would exceed `limit_bytes`.
    LimitExceeded {
        /// Allocation category (`"vdb_internal"`, `"vdb_leaf"`, `"vdb_topology"`,
        /// `"flat_vdb"`, etc.).
        kind: &'static str,
        /// Bytes already accounted for prior to this reservation.
        used_bytes: u64,
        /// Additional bytes required by this reservation.
        requested_bytes: u64,
        /// Configured byte cap.
        limit_bytes: u64,
    },
    /// Tile or node count overflowed addressable bounds or [`MAX_FLAT_VDB_TILES`].
    CountOverflow {
        /// Requested tile count (or `usize::MAX` when a `u64` byte product overflowed).
        tiles: usize,
        /// Maximum admitted tile count ([`MAX_FLAT_VDB_TILES`]).
        max_tiles: usize,
    },
    /// Cancellation observed via [`Cx::checkpoint`].
    Cancelled,
}

impl fmt::Display for VdbBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded {
                kind,
                used_bytes,
                requested_bytes,
                limit_bytes,
            } => write!(
                f,
                "VDB memory budget exceeded for {kind}: used {used_bytes} B + requested \
                 {requested_bytes} B > limit {limit_bytes} B"
            ),
            Self::CountOverflow { tiles, max_tiles } => write!(
                f,
                "VDB allocation count overflow: requested {tiles} tiles (max {max_tiles})"
            ),
            Self::Cancelled => write!(f, "VDB budgeted operation cancelled via Cx"),
        }
    }
}

impl std::error::Error for VdbBudgetError {}

/// Memory-budget tracker matching FrankenVDB's actual 2-level sparse hierarchy
/// (`root BTreeMap -> 32^3 InternalNode (256^3 voxel span) -> 8^3 Leaf`) plus
/// [`FlatVdbGrid`] flat arrays (`keys`, `masks`, `values`, `neighbors`, `lookup`).
///
/// Every reservation checks `used_bytes + requested_bytes <= limit_bytes`
/// atomically BEFORE mutation, refusing with [`VdbBudgetError::LimitExceeded`]
/// without altering accounted totals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VdbBudgetTracker {
    limit_bytes: u64,
    vdb_internals: u64,
    vdb_leaves: u64,
    vdb_bytes: u64,
    flat_bytes: u64,
}

impl VdbBudgetTracker {
    /// Create a tracker enforcing a hard byte cap of `limit_bytes`.
    #[must_use]
    pub const fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            vdb_internals: 0,
            vdb_leaves: 0,
            vdb_bytes: 0,
            flat_bytes: 0,
        }
    }

    /// Create an unbounded tracker (`limit_bytes = u64::MAX`) that still records
    /// exact VDB and flat-grid byte accounting.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self::new(u64::MAX)
    }

    /// Configured memory cap in bytes.
    #[must_use]
    pub const fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Total accounted resident bytes across VDB hierarchy and flat grids.
    #[must_use]
    pub const fn used_bytes(&self) -> u64 {
        self.vdb_bytes.saturating_add(self.flat_bytes)
    }

    /// Remaining bytes available before hitting [`Self::limit_bytes`].
    #[must_use]
    pub const fn remaining_bytes(&self) -> u64 {
        self.limit_bytes.saturating_sub(self.used_bytes())
    }

    /// Accounted count of FrankenVDB `32^3` internal nodes.
    #[must_use]
    pub const fn vdb_internals(&self) -> u64 {
        self.vdb_internals
    }

    /// Accounted count of FrankenVDB `8^3` leaf blocks.
    #[must_use]
    pub const fn vdb_leaves(&self) -> u64 {
        self.vdb_leaves
    }

    /// Accounted bytes attributable to FrankenVDB 2-level hierarchy nodes.
    #[must_use]
    pub const fn vdb_bytes(&self) -> u64 {
        self.vdb_bytes
    }

    /// Accounted bytes attributable to [`FlatVdbGrid`] flat arrays.
    #[must_use]
    pub const fn flat_bytes(&self) -> u64 {
        self.flat_bytes
    }

    /// Layout-derived resident byte cost of one FrankenVDB `32^3` internal node
    /// (matching [`VdbGrid::memory_stats`] exactly).
    #[must_use]
    pub const fn vdb_internal_bytes() -> u64 {
        INTERNAL_NODE_RESIDENT_BYTES
    }

    /// Layout-derived resident byte cost of one FrankenVDB `8^3` leaf entry
    /// (matching [`VdbGrid::memory_stats`] exactly).
    #[must_use]
    pub const fn vdb_leaf_bytes<T>() -> u64 {
        leaf_entry_bytes::<T>()
    }

    /// Exact layout-derived resident bytes for a FrankenVDB 2-level hierarchy
    /// with `internals` `32^3` internal nodes and `leaves` `8^3` leaf blocks.
    ///
    /// Cross-checked against [`VdbStats::resident_bytes`].
    pub fn vdb_resident_bytes<T>(internals: u64, leaves: u64) -> Result<u64, VdbBudgetError> {
        let overflow = || VdbBudgetError::CountOverflow {
            tiles: usize::try_from(leaves).unwrap_or(usize::MAX),
            max_tiles: MAX_FLAT_VDB_TILES,
        };
        let leaf_part = leaves
            .checked_mul(Self::vdb_leaf_bytes::<T>())
            .ok_or_else(overflow)?;
        let internal_part = internals
            .checked_mul(Self::vdb_internal_bytes())
            .ok_or_else(overflow)?;
        leaf_part.checked_add(internal_part).ok_or_else(overflow)
    }

    /// Exact layout-derived resident bytes for a [`FlatVdbGrid<T>`] holding
    /// `n_tiles` tiles (`keys + masks + values + neighbors + lookup`).
    pub fn flat_grid_bytes<T>(n_tiles: usize) -> Result<u64, VdbBudgetError> {
        let overflow = || VdbBudgetError::CountOverflow {
            tiles: n_tiles,
            max_tiles: MAX_FLAT_VDB_TILES,
        };
        let slots = flat_lookup_slots(n_tiles).ok_or_else(overflow)?;
        let n = n_tiles as u64;
        let slots_u64 = slots as u64;
        let keys_bytes = n
            .checked_mul(size_of::<[i32; 3]>() as u64)
            .ok_or_else(overflow)?;
        let masks_bytes = n
            .checked_mul(size_of::<[u64; FLAT_VDB_MASK_WORDS]>() as u64)
            .ok_or_else(overflow)?;
        let values_count = n
            .checked_mul(FLAT_VDB_TILE_VOLUME as u64)
            .ok_or_else(overflow)?;
        let values_bytes = values_count
            .checked_mul(size_of::<T>() as u64)
            .ok_or_else(overflow)?;
        let neighbors_bytes = n
            .checked_mul(size_of::<[u32; 6]>() as u64)
            .ok_or_else(overflow)?;
        let lookup_bytes = slots_u64
            .checked_mul(size_of::<(u32, u32)>() as u64)
            .ok_or_else(overflow)?;
        keys_bytes
            .checked_add(masks_bytes)
            .and_then(|acc| acc.checked_add(values_bytes))
            .and_then(|acc| acc.checked_add(neighbors_bytes))
            .and_then(|acc| acc.checked_add(lookup_bytes))
            .ok_or_else(overflow)
    }

    fn check_headroom(&self, requested_bytes: u64, kind: &'static str) -> Result<(), VdbBudgetError> {
        let used_bytes = self.used_bytes();
        let next = used_bytes.checked_add(requested_bytes);
        if next.is_none_or(|total| total > self.limit_bytes) {
            return Err(VdbBudgetError::LimitExceeded {
                kind,
                used_bytes,
                requested_bytes,
                limit_bytes: self.limit_bytes,
            });
        }
        Ok(())
    }

    /// Poll `cx` for cancellation and verify tracked usage remains within the
    /// configured cap, returning [`VdbBudgetError::Cancelled`] if tripped.
    pub fn poll_cx(&self, cx: &Cx<'_>) -> Result<(), VdbBudgetError> {
        self.check_headroom(0, "cx_poll")?;
        cx.checkpoint().map_err(|_| VdbBudgetError::Cancelled)
    }

    /// Reserve budget for one FrankenVDB `32^3` internal node before allocation.
    pub fn reserve_vdb_internal(&mut self) -> Result<(), VdbBudgetError> {
        let bytes = Self::vdb_internal_bytes();
        self.check_headroom(bytes, "vdb_internal")?;
        self.vdb_internals = self.vdb_internals.saturating_add(1);
        self.vdb_bytes = self.vdb_bytes.saturating_add(bytes);
        Ok(())
    }

    /// Reserve budget for one FrankenVDB `8^3` leaf block before allocation.
    pub fn reserve_vdb_leaf<T>(&mut self) -> Result<(), VdbBudgetError> {
        let bytes = Self::vdb_leaf_bytes::<T>();
        self.check_headroom(bytes, "vdb_leaf")?;
        self.vdb_leaves = self.vdb_leaves.saturating_add(1);
        self.vdb_bytes = self.vdb_bytes.saturating_add(bytes);
        Ok(())
    }

    /// Atomically reserve budget for `add_internals` `32^3` internal nodes and
    /// `add_leaves` `8^3` leaves in FrankenVDB's 2-level hierarchy.
    pub fn reserve_vdb_topology<T>(
        &mut self,
        add_internals: u64,
        add_leaves: u64,
    ) -> Result<u64, VdbBudgetError> {
        let bytes = Self::vdb_resident_bytes::<T>(add_internals, add_leaves)?;
        self.check_headroom(bytes, "vdb_topology")?;
        self.vdb_internals = self.vdb_internals.saturating_add(add_internals);
        self.vdb_leaves = self.vdb_leaves.saturating_add(add_leaves);
        self.vdb_bytes = self.vdb_bytes.saturating_add(bytes);
        Ok(bytes)
    }

    /// Release previously reserved FrankenVDB 2-level hierarchy counts/bytes.
    pub fn release_vdb_topology<T>(&mut self, internals: u64, leaves: u64) {
        let bytes = Self::vdb_resident_bytes::<T>(internals, leaves).unwrap_or(self.vdb_bytes);
        self.vdb_internals = self.vdb_internals.saturating_sub(internals);
        self.vdb_leaves = self.vdb_leaves.saturating_sub(leaves);
        self.vdb_bytes = self.vdb_bytes.saturating_sub(bytes);
    }

    /// Account for an existing [`VdbGrid<T>`]'s resident 2-level hierarchy,
    /// cross-checking against [`VdbStats::resident_bytes`].
    pub fn account_vdb_grid<T: Copy>(
        &mut self,
        grid: &VdbGrid<T>,
    ) -> Result<VdbStats, VdbBudgetError> {
        let stats = grid.memory_stats();
        let bytes = self.reserve_vdb_topology::<T>(stats.internals, stats.leaves)?;
        debug_assert_eq!(bytes, stats.resident_bytes);
        Ok(stats)
    }

    /// Reserve exact flat-array bytes (`keys + masks + values + neighbors + lookup`)
    /// for a [`FlatVdbGrid<T>`] of `n_tiles` tiles before allocation.
    pub fn reserve_flat_grid<T>(&mut self, n_tiles: usize) -> Result<u64, VdbBudgetError> {
        let bytes = Self::flat_grid_bytes::<T>(n_tiles)?;
        self.check_headroom(bytes, "flat_vdb")?;
        self.flat_bytes = self.flat_bytes.saturating_add(bytes);
        Ok(bytes)
    }

    /// Release previously reserved [`FlatVdbGrid`] flat-array bytes.
    pub fn release_flat_bytes(&mut self, bytes: u64) {
        self.flat_bytes = self.flat_bytes.saturating_sub(bytes);
    }
}

/// Structured errors returned by [`FlatVdbGrid`] construction, conversion, and
/// conserving compact quartic splatting.
#[derive(Debug, Clone, PartialEq)]
pub enum FlatVdbError {
    /// Memory budget cap exceeded or tile/byte count overflowed.
    Budget(VdbBudgetError),
    /// A tile origin was not 8-aligned (`origin[d] & 7 != 0`).
    MisalignedTileOrigin {
        /// Index of the misaligned tile in the input slice.
        tile_index: usize,
        /// The misaligned coordinate.
        origin: [i32; 3],
    },
    /// Tile origins were not in strict canonical `(z, y, x)` ascending order.
    UnsortedTileOrigins {
        /// Index where the ordering violation occurred.
        tile_index: usize,
        /// Preceding tile origin.
        previous: [i32; 3],
        /// Out-of-order tile origin.
        current: [i32; 3],
    },
    /// Two input tiles shared the same 8-aligned origin.
    DuplicateTileOrigin {
        /// Index of the duplicate tile.
        tile_index: usize,
        /// The duplicated origin.
        origin: [i32; 3],
    },
    /// Requested tile count exceeded [`MAX_FLAT_VDB_TILES`].
    TooManyTiles {
        /// Requested tile count.
        tiles: usize,
        /// Maximum supported tile count ([`MAX_FLAT_VDB_TILES`]).
        cap: usize,
    },
    /// Voxel spacing `h` was non-finite, `<= 0.0`, or produced non-finite `1 / h^3`.
    InvalidSpacing {
        /// The offending spacing value.
        h: f64,
    },
    /// Particle position or mass was non-finite, `|p_i / h| >= 1e9`, or
    /// `mass / h^3` overflowed to non-finite.
    InvalidSplatParticle {
        /// Index of the offending particle.
        particle_index: usize,
        /// Particle position.
        position: [f64; 3],
        /// Particle conserved mass.
        mass: f64,
        /// Normalized grid coordinates `p / h`.
        grid_coord: [f64; 3],
    },
    /// Fixed-topology splatting encountered an unallocated tile with non-zero weight.
    MissingTile {
        /// Index of the particle whose footprint touched an absent tile.
        particle_index: usize,
        /// 8-aligned origin of the missing tile.
        origin: [i32; 3],
    },
    /// Operation observed cancellation at a bounded [`Cx::checkpoint`].
    Cancelled,
}

impl From<VdbBudgetError> for FlatVdbError {
    fn from(err: VdbBudgetError) -> Self {
        match err {
            VdbBudgetError::Cancelled => Self::Cancelled,
            other => Self::Budget(other),
        }
    }
}

impl fmt::Display for FlatVdbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Budget(err) => write!(f, "{err}"),
            Self::MisalignedTileOrigin { tile_index, origin } => write!(
                f,
                "tile {tile_index} origin {origin:?} is not 8-aligned (requires origin[d] & 7 == 0)"
            ),
            Self::UnsortedTileOrigins {
                tile_index,
                previous,
                current,
            } => write!(
                f,
                "tile {tile_index} origin {current:?} is not strictly greater than {previous:?} in canonical (z, y, x) order"
            ),
            Self::DuplicateTileOrigin { tile_index, origin } => {
                write!(f, "duplicate tile origin {origin:?} at index {tile_index}")
            }
            Self::TooManyTiles { tiles, cap } => {
                write!(f, "tile count {tiles} exceeds FlatVdbGrid cap {cap}")
            }
            Self::InvalidSpacing { h } => {
                write!(f, "invalid voxel spacing h={h} (must be finite with finite h^3 > 0)")
            }
            Self::InvalidSplatParticle {
                particle_index,
                position,
                mass,
                grid_coord,
            } => write!(
                f,
                "invalid splat particle {particle_index} (pos={position:?}, mass={mass}, p/h={grid_coord:?}; requires finite values and |p/h| < {MAX_SPLAT_GRID_COORD:e})"
            ),
            Self::MissingTile {
                particle_index,
                origin,
            } => write!(
                f,
                "fixed-topology splat for particle {particle_index} touched missing tile {origin:?}"
            ),
            Self::Cancelled => write!(f, "FlatVdbGrid operation cancelled via Cx"),
        }
    }
}

impl std::error::Error for FlatVdbError {}

// ---------------------------------------------------------------------------
// FlatVdbGrid<T> & stencil types
// ---------------------------------------------------------------------------

/// One 8³ tile descriptor for direct [`FlatVdbGrid::compile_from_tiles`]
/// construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlatVdbTile<T: Copy> {
    /// 8-aligned tile origin `[x & !7, y & !7, z & !7]`.
    pub origin: [i32; 3],
    /// 512-bit active voxel bitmask matching [`VdbGrid`]'s `Leaf::mask`.
    pub mask: [u64; FLAT_VDB_MASK_WORDS],
    /// 512 contiguous voxel values in `(z, y, x)` local order (`x` fastest).
    pub values: [T; FLAT_VDB_TILE_VOLUME],
}

/// Layout-derived memory and lookup statistics for [`FlatVdbGrid`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlatVdbStats {
    /// Number of allocated 8³ tiles.
    pub tiles: u64,
    /// Number of active voxels across all tiles.
    pub active: u64,
    /// Power-of-two slot count of the open-addressed `lookup` table.
    pub lookup_slots: u64,
    /// Exact layout-derived resident bytes across `keys`, `masks`, `values`,
    /// `neighbors`, and `lookup`.
    pub resident_bytes: u64,
    /// Resident bytes per active voxel (`resident_bytes / active.max(1)`).
    pub bytes_per_active: f64,
    /// Open-addressed hash table load factor (`tiles / lookup_slots`, always `<= 0.5`).
    pub load_factor: f64,
}

impl FlatVdbStats {
    /// Canonical JSON representation for ledger/evidence logging.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(144);
        let _ = write!(
            s,
            "{{\"tiles\":{},\"active\":{},\"lookup_slots\":{},\"resident_bytes\":{},\
             \"bytes_per_active\":{:.2},\"load_factor\":{:.4}}}",
            self.tiles,
            self.active,
            self.lookup_slots,
            self.resident_bytes,
            self.bytes_per_active,
            self.load_factor
        );
        s
    }
}

/// Zero-hash 6-face neighborhood view for a single 8³ tile passed to callbacks
/// in [`FlatVdbGrid::stencil_6_for_each_tile`].
#[derive(Debug, Clone, Copy)]
pub struct TileStencil6<'a, T: Copy> {
    /// Canonical row index of the center tile (`0..tile_count`).
    pub tile_row: u32,
    /// 8-aligned origin of the center tile.
    pub origin: [i32; 3],
    /// Active bitmask of the center tile.
    pub mask: &'a [u64; FLAT_VDB_MASK_WORDS],
    /// Contiguous 512-voxel payload slice of the center tile.
    pub values: &'a [T],
    /// Grid background value returned for absent/inactive voxels.
    pub background: T,
    /// Precomputed face-adjacent neighbor tile rows (`[-x, +x, -y, +y, -z, +z]`),
    /// [`TILE_ABSENT`] when absent or at an `i32` boundary.
    pub neighbor_rows: [u32; 6],
    /// Optional 512-voxel payload slices for each of the 6 face-adjacent tiles.
    pub neighbor_values: [Option<&'a [T]>; 6],
    /// Optional 8-word active masks for each of the 6 face-adjacent tiles.
    pub neighbor_masks: [Option<&'a [u64; FLAT_VDB_MASK_WORDS]>; 6],
}

impl<'a, T: Copy> TileStencil6<'a, T> {
    /// True if local voxel `(lx, ly, lz)` (`0..8` each) in the center tile is active.
    #[inline]
    #[must_use]
    pub fn is_center_active(&self, lx: usize, ly: usize, lz: usize) -> bool {
        debug_assert!(lx < 8 && ly < 8 && lz < 8);
        let bit = 1u64 << ((ly << 3) | lx);
        (self.mask[lz] & bit) != 0
    }

    /// Active-checked value at local voxel `(lx, ly, lz)` in the center tile,
    /// returning `background` if inactive.
    #[inline]
    #[must_use]
    pub fn center_value(&self, lx: usize, ly: usize, lz: usize) -> T {
        if self.is_center_active(lx, ly, lz) {
            self.values[(lz << 6) | (ly << 3) | lx]
        } else {
            self.background
        }
    }

    /// Zero-hash lookup of the face-adjacent voxel in direction `face` from
    /// local coordinate `(lx, ly, lz)`.
    ///
    /// Returns `Some(value)` when the neighbor voxel is active, or `None` when
    /// inactive or when the adjacent tile does not exist.
    #[inline]
    #[must_use]
    pub fn neighbor_voxel(&self, lx: usize, ly: usize, lz: usize, face: Face6) -> Option<T> {
        debug_assert!(lx < 8 && ly < 8 && lz < 8);
        let (mask, values, nx, ny, nz) = match face {
            Face6::NegX => {
                if lx > 0 {
                    (self.mask, self.values, lx - 1, ly, lz)
                } else {
                    let f = Face6::NegX as usize;
                    (self.neighbor_masks[f]?, self.neighbor_values[f]?, 7, ly, lz)
                }
            }
            Face6::PosX => {
                if lx < 7 {
                    (self.mask, self.values, lx + 1, ly, lz)
                } else {
                    let f = Face6::PosX as usize;
                    (self.neighbor_masks[f]?, self.neighbor_values[f]?, 0, ly, lz)
                }
            }
            Face6::NegY => {
                if ly > 0 {
                    (self.mask, self.values, lx, ly - 1, lz)
                } else {
                    let f = Face6::NegY as usize;
                    (self.neighbor_masks[f]?, self.neighbor_values[f]?, lx, 7, lz)
                }
            }
            Face6::PosY => {
                if ly < 7 {
                    (self.mask, self.values, lx, ly + 1, lz)
                } else {
                    let f = Face6::PosY as usize;
                    (self.neighbor_masks[f]?, self.neighbor_values[f]?, lx, 0, lz)
                }
            }
            Face6::NegZ => {
                if lz > 0 {
                    (self.mask, self.values, lx, ly, lz - 1)
                } else {
                    let f = Face6::NegZ as usize;
                    (self.neighbor_masks[f]?, self.neighbor_values[f]?, lx, ly, 7)
                }
            }
            Face6::PosZ => {
                if lz < 7 {
                    (self.mask, self.values, lx, ly, lz + 1)
                } else {
                    let f = Face6::PosZ as usize;
                    (self.neighbor_masks[f]?, self.neighbor_values[f]?, lx, ly, 0)
                }
            }
        };
        let bit = 1u64 << ((ny << 3) | nx);
        if (mask[nz] & bit) != 0 {
            Some(values[(nz << 6) | (ny << 3) | nx])
        } else {
            None
        }
    }

    /// Zero-hash lookup of the face-adjacent voxel, falling back to `background`
    /// when absent or inactive.
    #[inline]
    #[must_use]
    pub fn neighbor_voxel_or_bg(&self, lx: usize, ly: usize, lz: usize, face: Face6) -> T {
        self.neighbor_voxel(lx, ly, lz, face)
            .unwrap_or(self.background)
    }

    /// Fetch all 6 face-adjacent voxel values `[-x, +x, -y, +y, -z, +z]` with
    /// zero hashing, returning `None` if any face neighbor is inactive or absent.
    ///
    /// Uses a single-tile fast path for interior local voxels (`1..=6` on all
    /// axes) and direct pre-resolved neighbor slice reads on tile faces.
    #[inline]
    #[must_use]
    pub fn neighbors_6_if_all_active(&self, lx: usize, ly: usize, lz: usize) -> Option<[T; 6]> {
        debug_assert!(lx < 8 && ly < 8 && lz < 8);
        if (1..7).contains(&lx) && (1..7).contains(&ly) && (1..7).contains(&lz) {
            let bit_xy = (ly << 3) | lx;
            let same_z_req = (1u64 << (bit_xy - 1))
                | (1u64 << (bit_xy + 1))
                | (1u64 << (bit_xy - 8))
                | (1u64 << (bit_xy + 8));
            let z_bit = 1u64 << bit_xy;
            if (self.mask[lz] & same_z_req) != same_z_req
                || (self.mask[lz - 1] & z_bit) == 0
                || (self.mask[lz + 1] & z_bit) == 0
            {
                return None;
            }
            let idx = (lz << 6) | bit_xy;
            return Some([
                self.values[idx - 1],
                self.values[idx + 1],
                self.values[idx - 8],
                self.values[idx + 8],
                self.values[idx - 64],
                self.values[idx + 64],
            ]);
        }
        Some([
            self.neighbor_voxel(lx, ly, lz, Face6::NegX)?,
            self.neighbor_voxel(lx, ly, lz, Face6::PosX)?,
            self.neighbor_voxel(lx, ly, lz, Face6::NegY)?,
            self.neighbor_voxel(lx, ly, lz, Face6::PosY)?,
            self.neighbor_voxel(lx, ly, lz, Face6::NegZ)?,
            self.neighbor_voxel(lx, ly, lz, Face6::PosZ)?,
        ])
    }

    /// Iterate active voxels of this tile in canonical `(lz, ly, lx)` order,
    /// skipping inactive bits via `trailing_zeros`.
    #[inline]
    pub fn for_each_active_voxel(&self, mut f: impl FnMut(usize, usize, usize, T)) {
        for (lz, &word) in self.mask.iter().enumerate() {
            let mut bits = word;
            let z_off = lz << 6;
            while bits != 0 {
                let bit_xy = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let ly = bit_xy >> 3;
                let lx = bit_xy & 7;
                f(lx, ly, lz, self.values[z_off | bit_xy]);
            }
        }
    }
}

/// Compiled flat 8³ sparse tile grid with precomputed 6-neighbor indirection
/// and an O(1) open-addressed fingerprint hash table.
///
/// Built from [`VdbGrid<T>`] via [`FlatVdbGrid::compile_from`], from canonical
/// tiles via [`FlatVdbGrid::compile_from_tiles`], or from particles via
/// [`splat_quartic_conserving`].
#[derive(Debug, Clone, PartialEq)]
pub struct FlatVdbGrid<T: Copy> {
    background: T,
    keys: Vec<[i32; 3]>,
    masks: Vec<[u64; FLAT_VDB_MASK_WORDS]>,
    values: Vec<T>,
    neighbors: Vec<[u32; 6]>,
    lookup: Vec<(u32, u32)>,
}

#[inline]
fn probe_lookup(keys: &[[i32; 3]], lookup: &[(u32, u32)], origin: [i32; 3]) -> Option<u32> {
    if keys.is_empty() || !is_tile_aligned(origin) {
        return None;
    }
    let mask = lookup.len() - 1;
    let fp = tile_fingerprint(origin);
    let mut slot = (fp as usize) & mask;
    loop {
        let (entry_fp, row) = lookup[slot];
        if row == TILE_ABSENT {
            return None;
        }
        if entry_fp == fp && keys[row as usize] == origin {
            return Some(row);
        }
        slot = (slot + 1) & mask;
    }
}

fn build_lookup_and_neighbors(
    keys: &[[i32; 3]],
    cx: &Cx<'_>,
) -> Result<(Vec<(u32, u32)>, Vec<[u32; 6]>), FlatVdbError> {
    let n_tiles = keys.len();
    let slots = flat_lookup_slots(n_tiles).ok_or(FlatVdbError::TooManyTiles {
        tiles: n_tiles,
        cap: MAX_FLAT_VDB_TILES,
    })?;
    let mut lookup = vec![(0u32, TILE_ABSENT); slots];
    let mask = slots - 1;

    for (row_idx, &origin) in keys.iter().enumerate() {
        if row_idx.is_multiple_of(CX_POLL_TILE_STRIDE) {
            cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
        }
        let fp = tile_fingerprint(origin);
        let mut slot = (fp as usize) & mask;
        while lookup[slot].1 != TILE_ABSENT {
            slot = (slot + 1) & mask;
        }
        lookup[slot] = (fp, row_idx as u32);
    }

    let mut neighbors = Vec::with_capacity(n_tiles);
    for (row_idx, &origin) in keys.iter().enumerate() {
        if row_idx.is_multiple_of(CX_POLL_TILE_STRIDE) {
            cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
        }
        let mut nbr = [TILE_ABSENT; 6];
        for face in Face6::ALL {
            if let Some(nbr_origin) = face.checked_neighbor_origin(origin)
                && let Some(nbr_row) = probe_lookup(keys, &lookup, nbr_origin)
            {
                nbr[face as usize] = nbr_row;
            }
        }
        neighbors.push(nbr);
    }

    cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
    Ok((lookup, neighbors))
}

impl<T: Copy> FlatVdbGrid<T> {
    /// Construct an empty `FlatVdbGrid` returning `background` everywhere.
    ///
    /// Its open-addressed `lookup` table contains a single `(0, TILE_ABSENT)`
    /// sentinel slot so `tile_row` returns `None` cleanly with zero branching
    /// special-cases.
    #[must_use]
    pub fn empty(background: T) -> Self {
        Self {
            background,
            keys: Vec::new(),
            masks: Vec::new(),
            values: Vec::new(),
            neighbors: Vec::new(),
            lookup: vec![(0, TILE_ABSENT)],
        }
    }

    /// Compile a [`VdbGrid<T>`] into a cache-contiguous [`FlatVdbGrid<T>`] in
    /// `O(n_tiles)` tile-block copies (zero voxel-by-voxel scanning or re-indexing).
    ///
    /// Leaf blocks are sorted into canonical `(z, y, x)` order, memory is
    /// reserved upfront via `budget` (rolled back cleanly if cancelled), and
    /// `cx.checkpoint()` is polled per tile batch.
    pub fn compile_from(
        grid: &VdbGrid<T>,
        budget: &mut VdbBudgetTracker,
        cx: &Cx<'_>,
    ) -> Result<Self, FlatVdbError> {
        cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
        let n_tiles = grid.leaf_count();
        if n_tiles > MAX_FLAT_VDB_TILES {
            return Err(FlatVdbError::TooManyTiles {
                tiles: n_tiles,
                cap: MAX_FLAT_VDB_TILES,
            });
        }
        let reserved = budget.reserve_flat_grid::<T>(n_tiles)?;
        if n_tiles == 0 {
            return Ok(Self::empty(grid.background()));
        }

        let result = (|| -> Result<Self, FlatVdbError> {
            let mut leaves: Vec<([i32; 3], &[u64; FLAT_VDB_MASK_WORDS], &[T; FLAT_VDB_TILE_VOLUME])> =
                Vec::with_capacity(n_tiles);
            for (idx, leaf) in grid.iter_leaves().enumerate() {
                if idx.is_multiple_of(CX_POLL_TILE_STRIDE) {
                    cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
                }
                leaves.push(leaf);
            }
            cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
            leaves.sort_unstable_by_key(|&(origin, _, _)| tile_key_zyx(origin));
            cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;

            let mut keys = Vec::with_capacity(n_tiles);
            let mut masks = Vec::with_capacity(n_tiles);
            let mut values = Vec::with_capacity(n_tiles * FLAT_VDB_TILE_VOLUME);
            for (idx, (origin, mask, leaf_vals)) in leaves.into_iter().enumerate() {
                if idx.is_multiple_of(CX_POLL_TILE_STRIDE) {
                    cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
                }
                keys.push(origin);
                masks.push(*mask);
                values.extend_from_slice(leaf_vals);
            }

            let (lookup, neighbors) = build_lookup_and_neighbors(&keys, cx)?;
            Ok(Self {
                background: grid.background(),
                keys,
                masks,
                values,
                neighbors,
                lookup,
            })
        })();

        if result.is_err() {
            budget.release_flat_bytes(reserved);
        }
        result
    }

    /// Construct a [`FlatVdbGrid<T>`] directly from pre-built 8³ tiles in
    /// strict canonical `(z, y, x)` order.
    ///
    /// Refuses misaligned (`origin[d] & 7 != 0`), duplicate, or unsorted tile
    /// origins before reserving memory.
    pub fn compile_from_tiles(
        background: T,
        tiles: &[FlatVdbTile<T>],
        budget: &mut VdbBudgetTracker,
        cx: &Cx<'_>,
    ) -> Result<Self, FlatVdbError> {
        cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
        let n_tiles = tiles.len();
        if n_tiles > MAX_FLAT_VDB_TILES {
            return Err(FlatVdbError::TooManyTiles {
                tiles: n_tiles,
                cap: MAX_FLAT_VDB_TILES,
            });
        }

        for (idx, tile) in tiles.iter().enumerate() {
            if idx.is_multiple_of(CX_POLL_TILE_STRIDE) {
                cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
            }
            if !is_tile_aligned(tile.origin) {
                return Err(FlatVdbError::MisalignedTileOrigin {
                    tile_index: idx,
                    origin: tile.origin,
                });
            }
            if idx > 0 {
                let prev = tiles[idx - 1].origin;
                match tile_key_zyx(prev).cmp(&tile_key_zyx(tile.origin)) {
                    Ordering::Less => {}
                    Ordering::Equal => {
                        return Err(FlatVdbError::DuplicateTileOrigin {
                            tile_index: idx,
                            origin: tile.origin,
                        });
                    }
                    Ordering::Greater => {
                        return Err(FlatVdbError::UnsortedTileOrigins {
                            tile_index: idx,
                            previous: prev,
                            current: tile.origin,
                        });
                    }
                }
            }
        }

        let reserved = budget.reserve_flat_grid::<T>(n_tiles)?;
        if n_tiles == 0 {
            return Ok(Self::empty(background));
        }

        let result = (|| -> Result<Self, FlatVdbError> {
            let mut keys = Vec::with_capacity(n_tiles);
            let mut masks = Vec::with_capacity(n_tiles);
            let mut values = Vec::with_capacity(n_tiles * FLAT_VDB_TILE_VOLUME);
            for (idx, tile) in tiles.iter().enumerate() {
                if idx.is_multiple_of(CX_POLL_TILE_STRIDE) {
                    cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
                }
                keys.push(tile.origin);
                masks.push(tile.mask);
                values.extend_from_slice(&tile.values);
            }
            let (lookup, neighbors) = build_lookup_and_neighbors(&keys, cx)?;
            Ok(Self {
                background,
                keys,
                masks,
                values,
                neighbors,
                lookup,
            })
        })();

        if result.is_err() {
            budget.release_flat_bytes(reserved);
        }
        result
    }

    /// Decompile this flat grid back into a dynamic [`VdbGrid<T>`] in
    /// `O(n_tiles)` leaf-block copies, preserving every active voxel, bitmask,
    /// background value, and leaf payload bitwise identically.
    #[must_use]
    pub fn decompile_to_vdb(&self) -> VdbGrid<T> {
        let mut grid = VdbGrid::new(self.background);
        for (row, &origin) in self.keys.iter().enumerate() {
            let base = row * FLAT_VDB_TILE_VOLUME;
            let mut block = [self.background; FLAT_VDB_TILE_VOLUME];
            block.copy_from_slice(&self.values[base..base + FLAT_VDB_TILE_VOLUME]);
            grid.insert_leaf_block(origin, self.masks[row], block);
        }
        grid
    }

    /// Budgeted, cancellable variant of [`Self::decompile_to_vdb`] that counts
    /// distinct FrankenVDB `32^3` internal nodes and `8^3` leaves and reserves
    /// their exact resident bytes in `budget` before allocating.
    pub fn decompile_to_vdb_budgeted(
        &self,
        budget: &mut VdbBudgetTracker,
        cx: &Cx<'_>,
    ) -> Result<VdbGrid<T>, FlatVdbError> {
        cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
        let mut internal_keys = BTreeSet::new();
        for (idx, &origin) in self.keys.iter().enumerate() {
            if idx.is_multiple_of(CX_POLL_TILE_STRIDE) {
                cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
            }
            internal_keys.insert(vdb_internal_key(origin));
        }
        let n_internals = internal_keys.len() as u64;
        let n_leaves = self.keys.len() as u64;
        budget.reserve_vdb_topology::<T>(n_internals, n_leaves)?;

        let mut grid = VdbGrid::new(self.background);
        for (row, &origin) in self.keys.iter().enumerate() {
            if row.is_multiple_of(CX_POLL_TILE_STRIDE) && cx.checkpoint().is_err() {
                budget.release_vdb_topology::<T>(n_internals, n_leaves);
                return Err(FlatVdbError::Cancelled);
            }
            let base = row * FLAT_VDB_TILE_VOLUME;
            let mut block = [self.background; FLAT_VDB_TILE_VOLUME];
            block.copy_from_slice(&self.values[base..base + FLAT_VDB_TILE_VOLUME]);
            grid.insert_leaf_block(origin, self.masks[row], block);
        }
        if cx.checkpoint().is_err() {
            budget.release_vdb_topology::<T>(n_internals, n_leaves);
            return Err(FlatVdbError::Cancelled);
        }
        Ok(grid)
    }

    /// Background value returned for inactive or unallocated voxels.
    #[inline]
    #[must_use]
    pub fn background(&self) -> T {
        self.background
    }

    /// Number of allocated 8³ tiles.
    #[inline]
    #[must_use]
    pub fn tile_count(&self) -> usize {
        self.keys.len()
    }

    /// True when no tiles are allocated.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Canonical `(z, y, x)`-sorted 8-aligned tile origins.
    #[inline]
    #[must_use]
    pub fn keys(&self) -> &[[i32; 3]] {
        &self.keys
    }

    /// Active bitmasks per tile (`[u64; 8]`, matching [`VdbGrid`]'s `Leaf::mask`).
    #[inline]
    #[must_use]
    pub fn masks(&self) -> &[[u64; FLAT_VDB_MASK_WORDS]] {
        &self.masks
    }

    /// Contiguous `n_tiles * 512` voxel payload array.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Mutable access to the contiguous `n_tiles * 512` voxel payload array.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// Precomputed 6-face neighbor tile rows (`[-x, +x, -y, +y, -z, +z]`).
    #[inline]
    #[must_use]
    pub fn neighbors(&self) -> &[[u32; 6]] {
        &self.neighbors
    }

    /// Open-addressed power-of-two lookup table storing `(fingerprint, tile_row)`.
    #[inline]
    #[must_use]
    pub fn lookup_table(&self) -> &[(u32, u32)] {
        &self.lookup
    }

    /// Contiguous 512-voxel slice for `tile_row`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn tile_values(&self, tile_row: u32) -> Option<&[T]> {
        let row = tile_row as usize;
        if row < self.keys.len() {
            let base = row * FLAT_VDB_TILE_VOLUME;
            Some(&self.values[base..base + FLAT_VDB_TILE_VOLUME])
        } else {
            None
        }
    }

    /// Mutable contiguous 512-voxel slice for `tile_row`, or `None` if out of bounds.
    #[inline]
    pub fn tile_values_mut(&mut self, tile_row: u32) -> Option<&mut [T]> {
        let row = tile_row as usize;
        if row < self.keys.len() {
            let base = row * FLAT_VDB_TILE_VOLUME;
            Some(&mut self.values[base..base + FLAT_VDB_TILE_VOLUME])
        } else {
            None
        }
    }

    /// Active bitmask for `tile_row`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn tile_mask(&self, tile_row: u32) -> Option<&[u64; FLAT_VDB_MASK_WORDS]> {
        self.masks.get(tile_row as usize)
    }

    /// O(1) open-addressed lookup of the row index for an 8-aligned tile `origin`.
    ///
    /// Returns `None` if `origin` is not 8-aligned or is not present.
    #[inline]
    #[must_use]
    pub fn tile_row(&self, origin: [i32; 3]) -> Option<u32> {
        probe_lookup(&self.keys, &self.lookup, origin)
    }

    /// O(1) open-addressed lookup of the row index containing an arbitrary voxel `coord`.
    #[inline]
    #[must_use]
    pub fn tile_row_for_voxel(&self, coord: [i32; 3]) -> Option<u32> {
        self.tile_row(tile_origin_of(coord))
    }

    /// O(1) precomputed face-adjacent neighbor tile row (single array read, zero hashing).
    #[inline]
    #[must_use]
    pub fn neighbor_tile(&self, tile_row: u32, face: Face6) -> Option<u32> {
        let nbr = self.neighbors.get(tile_row as usize)?[face as usize];
        (nbr != TILE_ABSENT).then_some(nbr)
    }

    /// True when voxel `coord` is active.
    #[inline]
    #[must_use]
    pub fn is_active(&self, coord: [i32; 3]) -> bool {
        let Some(row) = self.tile_row_for_voxel(coord) else {
            return false;
        };
        let idx = local_voxel_index(coord);
        (self.masks[row as usize][idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Read voxel `coord`, returning `background` when absent or inactive.
    #[inline]
    #[must_use]
    pub fn get(&self, coord: [i32; 3]) -> T {
        let Some(row) = self.tile_row_for_voxel(coord) else {
            return self.background;
        };
        let idx = local_voxel_index(coord);
        if (self.masks[row as usize][idx >> 6] & (1u64 << (idx & 63))) != 0 {
            self.values[(row as usize) * FLAT_VDB_TILE_VOLUME + idx]
        } else {
            self.background
        }
    }

    /// Total number of active voxels across all tiles.
    #[must_use]
    pub fn active_count(&self) -> u64 {
        self.masks
            .iter()
            .flat_map(|m| m.iter())
            .map(|w| u64::from(w.count_ones()))
            .sum()
    }

    /// Deterministic iterator over active voxels in strict canonical tile
    /// `(z, y, x)` order and local `(z, y, x)` order.
    pub fn iter_active(&self) -> impl Iterator<Item = ([i32; 3], T)> + '_ {
        self.keys.iter().enumerate().flat_map(|(row, &origin)| {
            let mask = &self.masks[row];
            let base = row * FLAT_VDB_TILE_VOLUME;
            let vals = &self.values[base..base + FLAT_VDB_TILE_VOLUME];
            (0..FLAT_VDB_MASK_WORDS).flat_map(move |lz| {
                let mut bits = mask[lz];
                let z_off = lz << 6;
                std::iter::from_fn(move || {
                    if bits == 0 {
                        return None;
                    }
                    let bit_xy = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let ly = bit_xy >> 3;
                    let lx = bit_xy & 7;
                    let coord = [
                        origin[0] + lx as i32,
                        origin[1] + ly as i32,
                        origin[2] + lz as i32,
                    ];
                    Some((coord, vals[z_off | bit_xy]))
                })
            })
        })
    }

    /// Exact layout-derived resident bytes across `keys`, `masks`, `values`,
    /// `neighbors`, and `lookup`.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        let keys_bytes = (self.keys.len() as u64) * (size_of::<[i32; 3]>() as u64);
        let masks_bytes =
            (self.masks.len() as u64) * (size_of::<[u64; FLAT_VDB_MASK_WORDS]>() as u64);
        let values_bytes = (self.values.len() as u64) * (size_of::<T>() as u64);
        let neighbors_bytes = (self.neighbors.len() as u64) * (size_of::<[u32; 6]>() as u64);
        let lookup_bytes = (self.lookup.len() as u64) * (size_of::<(u32, u32)>() as u64);
        keys_bytes + masks_bytes + values_bytes + neighbors_bytes + lookup_bytes
    }

    /// Layout-derived memory and lookup statistics.
    #[must_use]
    pub fn memory_stats(&self) -> FlatVdbStats {
        let tiles = self.keys.len() as u64;
        let active = self.active_count();
        let lookup_slots = self.lookup.len() as u64;
        let resident_bytes = self.resident_bytes();
        FlatVdbStats {
            tiles,
            active,
            lookup_slots,
            resident_bytes,
            bytes_per_active: resident_bytes as f64 / active.max(1) as f64,
            load_factor: tiles as f64 / lookup_slots.max(1) as f64,
        }
    }

    /// Build a zero-hash [`TileStencil6`] view for `tile_row`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn tile_stencil_6(&self, tile_row: u32) -> Option<TileStencil6<'_, T>> {
        let row = tile_row as usize;
        if row >= self.keys.len() {
            return None;
        }
        let base = row * FLAT_VDB_TILE_VOLUME;
        let neighbor_rows = self.neighbors[row];
        let mut neighbor_values = [None; 6];
        let mut neighbor_masks = [None; 6];
        for (face_idx, &nrow) in neighbor_rows.iter().enumerate() {
            if nrow != TILE_ABSENT {
                let nr = nrow as usize;
                let nbase = nr * FLAT_VDB_TILE_VOLUME;
                neighbor_values[face_idx] = Some(&self.values[nbase..nbase + FLAT_VDB_TILE_VOLUME]);
                neighbor_masks[face_idx] = Some(&self.masks[nr]);
            }
        }
        Some(TileStencil6 {
            tile_row,
            origin: self.keys[row],
            mask: &self.masks[row],
            values: &self.values[base..base + FLAT_VDB_TILE_VOLUME],
            background: self.background,
            neighbor_rows,
            neighbor_values,
            neighbor_masks,
        })
    }

    /// Invoke `f` once per allocated tile in canonical `(z, y, x)` order with a
    /// pre-resolved zero-hash [`TileStencil6`] neighborhood view.
    pub fn stencil_6_for_each_tile(&self, mut f: impl FnMut(TileStencil6<'_, T>)) {
        for row in 0..self.keys.len() {
            if let Some(view) = self.tile_stencil_6(row as u32) {
                f(view);
            }
        }
    }

    /// Resolve the full 3×3×3 (center + 26-neighbor) tile neighborhood of
    /// `tile_row` in canonical `(dz, dy, dx) in {-1, 0, +1}^3` order
    /// (indexed via [`stencil_27_index`]; center is index `13`).
    ///
    /// Composes precomputed face-neighbor hops (`nbr[fx] -> nbr[fy] -> nbr[fz]`)
    /// with zero hashing whenever any connecting face/edge tile exists, and
    /// falls back to checked-offset [`Self::tile_row`] only when all intermediate
    /// bridge tiles are absent (ensuring 100% exactness even on disconnected
    /// diagonal tiles and at `i32::MIN` / `i32::MAX` boundaries).
    #[must_use]
    pub fn stencil_26_neighbor_tiles(&self, tile_row: u32) -> [u32; 27] {
        let mut out = [TILE_ABSENT; 27];
        let row = tile_row as usize;
        if row >= self.keys.len() {
            return out;
        }
        let origin = self.keys[row];
        out[stencil_27_index(0, 0, 0)] = tile_row;

        let nbr = self.neighbors[row];
        let [nx, px, ny, py, nz, pz] = nbr;
        out[stencil_27_index(-1, 0, 0)] = nx;
        out[stencil_27_index(1, 0, 0)] = px;
        out[stencil_27_index(0, -1, 0)] = ny;
        out[stencil_27_index(0, 1, 0)] = py;
        out[stencil_27_index(0, 0, -1)] = nz;
        out[stencil_27_index(0, 0, 1)] = pz;

        // 12 edge neighbors (two-hop face composition when bridged, checked fallback otherwise).
        let edges: [(i32, i32, i32, u32, Face6, u32, Face6); 12] = [
            (-1, -1, 0, nx, Face6::NegY, ny, Face6::NegX),
            (1, -1, 0, px, Face6::NegY, ny, Face6::PosX),
            (-1, 1, 0, nx, Face6::PosY, py, Face6::NegX),
            (1, 1, 0, px, Face6::PosY, py, Face6::PosX),
            (-1, 0, -1, nx, Face6::NegZ, nz, Face6::NegX),
            (1, 0, -1, px, Face6::NegZ, nz, Face6::PosX),
            (-1, 0, 1, nx, Face6::PosZ, pz, Face6::NegX),
            (1, 0, 1, px, Face6::PosZ, pz, Face6::PosX),
            (0, -1, -1, ny, Face6::NegZ, nz, Face6::NegY),
            (0, 1, -1, py, Face6::NegZ, nz, Face6::PosY),
            (0, -1, 1, ny, Face6::PosZ, pz, Face6::NegY),
            (0, 1, 1, py, Face6::PosZ, pz, Face6::PosY),
        ];
        for (dx, dy, dz, t_a, face_b, t_b, face_a) in edges {
            out[stencil_27_index(dx, dy, dz)] = if t_a != TILE_ABSENT {
                self.neighbors[t_a as usize][face_b as usize]
            } else if t_b != TILE_ABSENT {
                self.neighbors[t_b as usize][face_a as usize]
            } else {
                self.checked_offset_tile_row(origin, dx, dy, dz)
            };
        }

        // 8 corner neighbors (one face hop from any resolved incident edge).
        for dz in [-1, 1] {
            let fz = if dz < 0 { Face6::NegZ } else { Face6::PosZ };
            for dy in [-1, 1] {
                let fy = if dy < 0 { Face6::NegY } else { Face6::PosY };
                for dx in [-1, 1] {
                    let fx = if dx < 0 { Face6::NegX } else { Face6::PosX };
                    let e_xy = out[stencil_27_index(dx, dy, 0)];
                    let e_xz = out[stencil_27_index(dx, 0, dz)];
                    let e_yz = out[stencil_27_index(0, dy, dz)];
                    out[stencil_27_index(dx, dy, dz)] = if e_xy != TILE_ABSENT {
                        self.neighbors[e_xy as usize][fz as usize]
                    } else if e_xz != TILE_ABSENT {
                        self.neighbors[e_xz as usize][fy as usize]
                    } else if e_yz != TILE_ABSENT {
                        self.neighbors[e_yz as usize][fx as usize]
                    } else {
                        self.checked_offset_tile_row(origin, dx, dy, dz)
                    };
                }
            }
        }

        out
    }

    #[inline]
    fn checked_offset_tile_row(&self, origin: [i32; 3], dx: i32, dy: i32, dz: i32) -> u32 {
        let Some(ox) = origin[0].checked_add(dx * FLAT_VDB_TILE_DIM) else {
            return TILE_ABSENT;
        };
        let Some(oy) = origin[1].checked_add(dy * FLAT_VDB_TILE_DIM) else {
            return TILE_ABSENT;
        };
        let Some(oz) = origin[2].checked_add(dz * FLAT_VDB_TILE_DIM) else {
            return TILE_ABSENT;
        };
        self.tile_row([ox, oy, oz]).unwrap_or(TILE_ABSENT)
    }
}

// ---------------------------------------------------------------------------
// Leaf-boundary-split conserving compact quartic splatting
// ---------------------------------------------------------------------------

/// Input particle for conserving compact quartic density splatting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatParticle {
    /// World-space particle position `[x, y, z]`.
    pub position: [f64; 3],
    /// Conserved scalar `M` (mass or optical area) deposited as `M / h^3`.
    pub mass: f64,
}

/// Deterministic telemetry returned by [`splat_quartic_conserving`] and
/// [`splat_quartic_into_existing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplatReport {
    /// Number of particles processed.
    pub particles: u64,
    /// Total number of sparse 8³ tile lookups performed across all particles.
    pub tile_lookups: u64,
    /// Maximum sparse 8³ tile lookups performed for any single particle
    /// (guaranteed `<= 8`, vs `64` for naive voxel-by-voxel splatting).
    pub max_tile_lookups_per_particle: u32,
    /// Number of sparse 8³ tiles touched / allocated in the grid.
    pub tiles_touched: usize,
    /// Number of FrankenVDB `32^3` internal nodes spanned by touched tiles.
    pub vdb_internals: u64,
}

/// Evaluate the normalized 1D compact quartic splat weights for fractional
/// voxel offset `t = x - floor(x)` in `[0.0, 1.0]`.
///
/// For `j in 0..4`:
/// `r = 0.5 * (j - 1 - t)`, `u = 1 - r * r`, `w_raw[j] = u * u`, and
/// `w[j] = w_raw[j] / sum_k w_raw[k]`, guaranteeing `sum_j w[j] == 1` to
/// machine precision on every axis.
#[inline]
#[must_use]
pub fn splat_quartic_weights_1d(t: f64) -> [f64; 4] {
    let mut raw = [0.0f64; 4];
    for (j, slot) in raw.iter_mut().enumerate() {
        let r = 0.5 * (j as f64 - 1.0 - t);
        let u = 1.0 - r * r;
        *slot = u * u;
    }
    let sum = (raw[0] + raw[1]) + (raw[2] + raw[3]);
    [raw[0] / sum, raw[1] / sum, raw[2] / sum, raw[3] / sum]
}

struct PreparedSplat {
    start: [i32; 3],
    weights: [[f64; 4]; 3],
    density_scale: f64,
}

fn validate_spacing(h: f64) -> Result<f64, FlatVdbError> {
    if !h.is_finite() || h <= 0.0 {
        return Err(FlatVdbError::InvalidSpacing { h });
    }
    let h3 = h * h * h;
    if !h3.is_finite() || h3 <= 0.0 || !(1.0 / h3).is_finite() {
        return Err(FlatVdbError::InvalidSpacing { h });
    }
    Ok(h3)
}

fn prepare_particle(
    particle_index: usize,
    particle: SplatParticle,
    h: f64,
    h3: f64,
) -> Result<PreparedSplat, FlatVdbError> {
    let p = particle.position;
    let x = [p[0] / h, p[1] / h, p[2] / h];
    let coords_ok = p[0].is_finite()
        && p[1].is_finite()
        && p[2].is_finite()
        && particle.mass.is_finite()
        && x[0].is_finite()
        && x[1].is_finite()
        && x[2].is_finite()
        && x[0].abs() < MAX_SPLAT_GRID_COORD
        && x[1].abs() < MAX_SPLAT_GRID_COORD
        && x[2].abs() < MAX_SPLAT_GRID_COORD;
    let density_scale = particle.mass / h3;
    if !coords_ok || !density_scale.is_finite() {
        return Err(FlatVdbError::InvalidSplatParticle {
            particle_index,
            position: p,
            mass: particle.mass,
            grid_coord: x,
        });
    }

    let mut start = [0i32; 3];
    let mut weights = [[0.0f64; 4]; 3];
    for axis in 0..3 {
        let fl = x[axis].floor();
        let t = x[axis] - fl;
        start[axis] = (fl as i32) - 1;
        weights[axis] = splat_quartic_weights_1d(t);
    }

    Ok(PreparedSplat {
        start,
        weights,
        density_scale,
    })
}

/// Dynamic 8³ accumulator tile used internally by [`splat_quartic_conserving`].
struct SplatTile {
    mask: [u64; FLAT_VDB_MASK_WORDS],
    values: [f64; FLAT_VDB_TILE_VOLUME],
}

impl SplatTile {
    fn new() -> Self {
        Self {
            mask: [0u64; FLAT_VDB_MASK_WORDS],
            values: [0.0f64; FLAT_VDB_TILE_VOLUME],
        }
    }
}

/// Partition a 4-voxel 1D splat interval `[start, start + 4)` along 8-voxel
/// tile boundaries into 1 or 2 contiguous `(tile_origin, j_start, j_end)` runs.
#[inline]
fn split_axis_runs(start: i32) -> ([(i32, usize, usize); 2], usize) {
    let mut runs = [(0i32, 0usize, 0usize); 2];
    let mut count = 0usize;
    let mut j = 0usize;
    while j < 4 {
        let g = start + j as i32;
        let tile = g & !(FLAT_VDB_TILE_DIM - 1);
        let j_end = 4usize.min((tile + FLAT_VDB_TILE_DIM - start) as usize);
        runs[count] = (tile, j, j_end);
        count += 1;
        j = j_end;
    }
    (runs, count)
}

#[inline]
fn run_has_nonzero_weight(w: &[f64; 4], j_start: usize, j_end: usize) -> bool {
    let mut j = j_start;
    while j < j_end {
        if w[j] != 0.0 {
            return true;
        }
        j += 1;
    }
    false
}

#[inline]
fn scatter_into_tile_block(
    prep: &PreparedSplat,
    origin: [i32; 3],
    ranges: [(usize, usize); 3],
    tile_vals: &mut [f64],
    tile_mask: &mut [u64; FLAT_VDB_MASK_WORDS],
) {
    let [(a_start, a_end), (b_start, b_end), (c_start, c_end)] = ranges;
    for c in c_start..c_end {
        let wz = prep.density_scale * prep.weights[2][c];
        if wz == 0.0 {
            continue;
        }
        let lz = (prep.start[2] + c as i32 - origin[2]) as usize;
        let z_off = lz << 6;
        for b in b_start..b_end {
            let wyz = wz * prep.weights[1][b];
            if wyz == 0.0 {
                continue;
            }
            let ly = (prep.start[1] + b as i32 - origin[1]) as usize;
            let zy_off = z_off | (ly << 3);
            let y_bit_off = ly << 3;
            for a in a_start..a_end {
                let contrib = wyz * prep.weights[0][a];
                if contrib == 0.0 {
                    continue;
                }
                let lx = (prep.start[0] + a as i32 - origin[0]) as usize;
                tile_vals[zy_off | lx] += contrib;
                tile_mask[lz] |= 1u64 << (y_bit_off | lx);
            }
        }
    }
}

/// Visit each touched 8³ tile slice of a prepared 4³ particle footprint
/// (1 to 8 invocations per particle) in canonical `(z, y, x)` order.
fn for_each_touched_tile_slice<E>(
    prep: &PreparedSplat,
    mut f: impl FnMut([i32; 3], [(usize, usize); 3]) -> Result<(), E>,
) -> Result<u32, E> {
    let (runs_x, nx) = split_axis_runs(prep.start[0]);
    let (runs_y, ny) = split_axis_runs(prep.start[1]);
    let (runs_z, nz) = split_axis_runs(prep.start[2]);
    let mut lookups = 0u32;

    for &(tile_z, c_start, c_end) in &runs_z[..nz] {
        if !run_has_nonzero_weight(&prep.weights[2], c_start, c_end) {
            continue;
        }
        for &(tile_y, b_start, b_end) in &runs_y[..ny] {
            if !run_has_nonzero_weight(&prep.weights[1], b_start, b_end) {
                continue;
            }
            for &(tile_x, a_start, a_end) in &runs_x[..nx] {
                if !run_has_nonzero_weight(&prep.weights[0], a_start, a_end) {
                    continue;
                }
                lookups += 1;
                f([tile_x, tile_y, tile_z], [(a_start, a_end), (b_start, b_end), (c_start, c_end)])?;
            }
        }
    }
    debug_assert!(lookups <= 8);
    Ok(lookups)
}

/// Splat particles onto a sparse 8³ grid using leaf-boundary-split normalized
/// compact quartic weights, returning a compiled [`FlatVdbGrid<f64>`] and
/// [`SplatReport`].
///
/// # Conservation & Complexity
/// - Each particle's 4³ footprint is split along 8³ leaf boundaries so each
///   touched sparse tile is looked up **at most once** (1 to 8 lookups per
///   particle instead of 64 naive voxel lookups).
/// - Per-axis weight normalization (`sum_j w[axis][j] == 1`) guarantees exact
///   discrete conservation `sum_voxels rho * h^3 == sum_p M_p` to floating-point
///   roundoff (`< 1e-13` relative error across 10,000+ particles).
/// - Memory usage of the dynamic 2-level VDB accumulator plus the compiled
///   [`FlatVdbGrid<f64>`] is enforced against `budget` BEFORE allocation
///   (peaking inside `limit_bytes` and releasing the temporary accumulator
///   reservation on return or error).
/// - Polls `cx.checkpoint()` per particle batch and per tile batch during
///   compilation.
pub fn splat_quartic_conserving(
    particles: &[SplatParticle],
    h: f64,
    budget: &mut VdbBudgetTracker,
    cx: &Cx<'_>,
) -> Result<(FlatVdbGrid<f64>, SplatReport), FlatVdbError> {
    cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
    let h3 = validate_spacing(h)?;

    let mut tiles: BTreeMap<(i32, i32, i32), Box<SplatTile>> = BTreeMap::new();
    let mut internals: BTreeSet<[i32; 3]> = BTreeSet::new();
    let mut acc_internals = 0u64;
    let mut acc_leaves = 0u64;
    let mut total_lookups = 0u64;
    let mut max_lookups_per_particle = 0u32;

    let splat_res: Result<(), FlatVdbError> = (|| {
        for (p_idx, &particle) in particles.iter().enumerate() {
            if p_idx.is_multiple_of(CX_POLL_PARTICLE_STRIDE) {
                cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
            }
            let prep = prepare_particle(p_idx, particle, h, h3)?;
            if prep.density_scale == 0.0 {
                continue;
            }
            let p_lookups = for_each_touched_tile_slice(&prep, |origin, ranges| {
                let key = tile_key_zyx(origin);
                let tile = if let Some(existing) = tiles.get_mut(&key) {
                    existing.as_mut()
                } else {
                    if tiles.len() >= MAX_FLAT_VDB_TILES {
                        return Err(FlatVdbError::TooManyTiles {
                            tiles: tiles.len() + 1,
                            cap: MAX_FLAT_VDB_TILES,
                        });
                    }
                    let ikey = vdb_internal_key(origin);
                    let add_int = u64::from(!internals.contains(&ikey));
                    budget.reserve_vdb_topology::<f64>(add_int, 1)?;
                    if add_int == 1 {
                        internals.insert(ikey);
                        acc_internals += 1;
                    }
                    acc_leaves += 1;
                    tiles
                        .entry(key)
                        .or_insert_with(|| Box::new(SplatTile::new()))
                        .as_mut()
                };
                scatter_into_tile_block(&prep, origin, ranges, &mut tile.values, &mut tile.mask);
                Ok(())
            })?;
            total_lookups += u64::from(p_lookups);
            max_lookups_per_particle = max_lookups_per_particle.max(p_lookups);
        }
        Ok(())
    })();

    if let Err(err) = splat_res {
        drop(tiles);
        budget.release_vdb_topology::<f64>(acc_internals, acc_leaves);
        return Err(err);
    }

    cx.checkpoint().map_err(|_| {
        budget.release_vdb_topology::<f64>(acc_internals, acc_leaves);
        FlatVdbError::Cancelled
    })?;

    let n_tiles = tiles.len();
    let flat_reserved = match budget.reserve_flat_grid::<f64>(n_tiles) {
        Ok(bytes) => bytes,
        Err(err) => {
            drop(tiles);
            budget.release_vdb_topology::<f64>(acc_internals, acc_leaves);
            return Err(err.into());
        }
    };

    let build_res = compile_splat_tiles(tiles, cx);

    // Temporary dynamic accumulator tiles are now consumed/dropped; release
    // their VDB topology reservation so `budget` reflects the live FlatVdbGrid.
    budget.release_vdb_topology::<f64>(acc_internals, acc_leaves);

    match build_res {
        Ok(flat) => Ok((
            flat,
            SplatReport {
                particles: particles.len() as u64,
                tile_lookups: total_lookups,
                max_tile_lookups_per_particle: max_lookups_per_particle,
                tiles_touched: n_tiles,
                vdb_internals: acc_internals,
            },
        )),
        Err(err) => {
            budget.release_flat_bytes(flat_reserved);
            Err(err)
        }
    }
}

fn compile_splat_tiles(
    tiles: BTreeMap<(i32, i32, i32), Box<SplatTile>>,
    cx: &Cx<'_>,
) -> Result<FlatVdbGrid<f64>, FlatVdbError> {
    let n_tiles = tiles.len();
    if n_tiles == 0 {
        return Ok(FlatVdbGrid::empty(0.0));
    }
    let mut keys = Vec::with_capacity(n_tiles);
    let mut masks = Vec::with_capacity(n_tiles);
    let mut values = Vec::with_capacity(n_tiles * FLAT_VDB_TILE_VOLUME);
    for (idx, ((tz, ty, tx), tile)) in tiles.into_iter().enumerate() {
        if idx.is_multiple_of(CX_POLL_TILE_STRIDE) {
            cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
        }
        keys.push([tx, ty, tz]);
        masks.push(tile.mask);
        values.extend_from_slice(&tile.values);
    }
    let (lookup, neighbors) = build_lookup_and_neighbors(&keys, cx)?;
    Ok(FlatVdbGrid {
        background: 0.0,
        keys,
        masks,
        values,
        neighbors,
        lookup,
    })
}

/// Splat particles in-place into an existing fixed-topology [`FlatVdbGrid<f64>`]
/// using leaf-boundary-split compact quartic weights and O(1) open-addressed
/// [`FlatVdbGrid::tile_row`] lookups (at most 8 lookups per particle).
///
/// Validates all particle inputs and verifies that every non-zero-weight tile
/// exists in `grid` before mutating any voxel so mass is never silently dropped.
pub fn splat_quartic_into_existing(
    grid: &mut FlatVdbGrid<f64>,
    particles: &[SplatParticle],
    h: f64,
    cx: &Cx<'_>,
) -> Result<SplatReport, FlatVdbError> {
    cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
    let h3 = validate_spacing(h)?;

    // Preflight validation + missing-tile check before mutating `grid`.
    for (p_idx, &particle) in particles.iter().enumerate() {
        if p_idx.is_multiple_of(CX_POLL_PARTICLE_STRIDE) {
            cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
        }
        let prep = prepare_particle(p_idx, particle, h, h3)?;
        if prep.density_scale == 0.0 {
            continue;
        }
        for_each_touched_tile_slice(&prep, |origin, _ranges| {
            if grid.tile_row(origin).is_none() {
                return Err(FlatVdbError::MissingTile {
                    particle_index: p_idx,
                    origin,
                });
            }
            Ok(())
        })?;
    }

    let mut total_lookups = 0u64;
    let mut max_lookups_per_particle = 0u32;
    let mut touched_rows = BTreeSet::new();
    let mut touched_internals = BTreeSet::new();

    for (p_idx, &particle) in particles.iter().enumerate() {
        if p_idx.is_multiple_of(CX_POLL_PARTICLE_STRIDE) {
            cx.checkpoint().map_err(|_| FlatVdbError::Cancelled)?;
        }
        let prep = prepare_particle(p_idx, particle, h, h3)?;
        if prep.density_scale == 0.0 {
            continue;
        }
        let p_lookups = for_each_touched_tile_slice::<FlatVdbError>(&prep, |origin, ranges| {
            let row = grid
                .tile_row(origin)
                .expect("preflight verified tile existence");
            touched_rows.insert(row);
            touched_internals.insert(vdb_internal_key(origin));
            let base = (row as usize) * FLAT_VDB_TILE_VOLUME;
            let tile_vals = &mut grid.values[base..base + FLAT_VDB_TILE_VOLUME];
            let tile_mask = &mut grid.masks[row as usize];
            scatter_into_tile_block(&prep, origin, ranges, tile_vals, tile_mask);
            Ok(())
        })?;
        total_lookups += u64::from(p_lookups);
        max_lookups_per_particle = max_lookups_per_particle.max(p_lookups);
    }

    Ok(SplatReport {
        particles: particles.len() as u64,
        tile_lookups: total_lookups,
        max_tile_lookups_per_particle: max_lookups_per_particle,
        tiles_touched: touched_rows.len(),
        vdb_internals: touched_internals.len() as u64,
    })
}
