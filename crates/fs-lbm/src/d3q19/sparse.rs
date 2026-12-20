//! Sparse active-tile D3Q19 infrastructure (bead sjro, plan §5 + §14.1).
//!
//! Most of a pour domain is empty: the free-surface flagship and the scale
//! workstream need stream+collide over only the ACTIVE 4×4×4 tiles. This
//! module provides the Morton-ordered active-tile grid, a serial two-pass
//! sweep (collide, then pull-stream), and a TilePool-parallel sweep through
//! the [`fs_exec::KernelRunner`] seam with the same
//! bitwise-across-worker-counts guarantee the pooled FFT path proved:
//! every output tile is written by exactly one kernel tile from read-only
//! inputs, kernel tiles partition the Morton-sorted slot vector into
//! worker-count-independent groups, and the transactional destination becomes
//! published state only after both passes finish — so scheduling and a drained
//! cancellation can influence timing but never published bytes.
//!
//! Active-tile ordering is the sorted Morton key order, NEVER insertion
//! order: activation history cannot leak into iteration order, sweep order,
//! or reduction order.
//!
//! Occupancy is whole-tile in this increment: an active tile is 64 fluid
//! cells; an inactive tile behaves as solid wall (halfway bounce-back on
//! every link into it), and the domain boundary behaves the same way, so a
//! fully-enclosed seeded box conserves mass. Per-cell occupancy masks and
//! the free-surface activation/deactivation rules (WS1-E) build on top of
//! this layer in a later increment and are explicitly out of scope here.
//!
//! No-claims: this increment claims determinism and memory proportionality,
//! not throughput (the GLUP/s perf lane is bead 712t); collision is the
//! shared per-cell kernel (scalar, not the SIMD duct path); tile size is
//! pinned at the dense core's 4³ (the 4³→8³ autotune sweep is follow-on
//! work recorded through the fs-exec tune path when the perf lane lands).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;
use std::sync::Mutex;

use fs_exec::{CancelGate, Cancelled, Cx, KernelRunner, Reduce, RunReport, TileKernel, TilePlan};

use super::{CollisionError3, CollisionModel3, E3, Q3, TILE, Tile, equilibrium3};

/// Full-gradient subgrid transport on the native sparse active tiles.
pub mod sgs;

/// Number of cells in one tile (4×4×4).
const TILE_CELLS: usize = TILE * TILE * TILE;

/// Morton coordinates are interleaved from 21 bits per axis (3×21 = 63).
pub const MORTON_COORD_BITS: u32 = 21;
const MORTON_COORD_LIMIT: u32 = 1 << MORTON_COORD_BITS;

/// Consecutive Morton-sorted tile slots processed by one kernel tile. A
/// worker-count-INDEPENDENT constant: the tile plan (and therefore the
/// reduction shape) is a function of the active set alone, so worker count
/// can never change how work is grouped, only who executes it.
pub const SPARSE_SWEEP_GROUP_TILES: usize = 8;

/// Spread the low 21 bits of `v` so consecutive bits land 3 apart.
const fn spread3(v: u64) -> u64 {
    let mut x = v & 0x1f_ffff;
    x = (x | (x << 32)) & 0x1f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x1f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    (x | (x << 2)) & 0x1249_2492_4924_9249
}

/// Collapse every third bit of `v` back into the low 21 bits.
const fn compact3(v: u64) -> u64 {
    let mut x = v & 0x1249_2492_4924_9249;
    x = (x | (x >> 2)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x >> 4)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x >> 8)) & 0x1f_0000_ff00_00ff;
    x = (x | (x >> 16)) & 0x1f_0000_0000_ffff;
    (x | (x >> 32)) & 0x1f_ffff
}

/// Morton (Z-order) key of tile coordinates: bit `3k` of the key is bit `k`
/// of `tx`, bit `3k+1` is bit `k` of `ty`, bit `3k+2` is bit `k` of `tz`.
///
/// # Panics
/// If any coordinate needs more than 21 bits.
#[must_use]
pub fn morton3(tx: u32, ty: u32, tz: u32) -> u64 {
    assert!(
        tx < MORTON_COORD_LIMIT && ty < MORTON_COORD_LIMIT && tz < MORTON_COORD_LIMIT,
        "tile coordinate exceeds the 21-bit Morton range"
    );
    spread3(u64::from(tx)) | (spread3(u64::from(ty)) << 1) | (spread3(u64::from(tz)) << 2)
}

/// Inverse of [`morton3`].
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn demorton3(key: u64) -> (u32, u32, u32) {
    (
        compact3(key) as u32,
        compact3(key >> 1) as u32,
        compact3(key >> 2) as u32,
    )
}

/// One active tile's populations: 19 SoA lanes of one 4×4×4 tile.
#[derive(Clone)]
struct TileBlock {
    f: [Tile; Q3],
}

impl TileBlock {
    fn equilibrium(rho: f64, force: [f64; 3]) -> TileBlock {
        let eq = physical_rest(rho, force);
        TileBlock {
            f: core::array::from_fn(|q| Tile([eq[q]; TILE_CELLS])),
        }
    }
}

/// The native collision reads physical momentum as sum(c_q*f_q) + F/2.
/// Newly activated fluid therefore needs the same half-source frame as every
/// subsequent step. Bare zero-velocity equilibrium would start it at F/(2rho).
fn physical_rest(rho: f64, force: [f64; 3]) -> [f64; Q3] {
    let mut populations = equilibrium3(rho, [0.0; 3]);
    if force != [0.0; 3] {
        crate::thermal::forcing::reframe3(&mut populations, [0.0; 3], [0.0; 3], force);
    }
    populations
}

/// Bytes of population state held per active tile (published, collided, and
/// transactional-destination buffers).
#[must_use]
pub const fn state_bytes_per_tile() -> usize {
    3 * Q3 * core::mem::size_of::<Tile>()
}

/// Wall-clock envelope and executor facts for one pooled sparse pass.
///
/// `wall_ns` includes the serving runner's scheduling and drain overhead. It
/// is measurement-only and cannot affect the published lattice state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparsePassObservation {
    /// Executor-owned report for the exact pass invocation.
    pub executor: RunReport,
    /// Saturating positive wall time around the complete runner call.
    pub wall_ns: u64,
}

/// Per-group local-stream and cross-tile halo wall envelopes.
///
/// Groups retain canonical Morton-slot identity. Their wall values may overlap
/// across workers and therefore must be composed as a task DAG, not summed as
/// if they were serial stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseStreamGroupObservation {
    /// Worker-count-independent group identity.
    pub group: u64,
    /// First Morton-sorted active-tile slot in this group.
    pub first_tile_slot: usize,
    /// Active tiles covered by this group.
    pub tiles: usize,
    /// Saturating positive wall time for same-tile population pulls.
    pub local_stream_wall_ns: u64,
    /// Saturating positive wall time for cross-tile/domain lookup and pulls.
    pub halo_wall_ns: u64,
}

/// Opt-in timing evidence from one successfully published pooled sweep.
///
/// The ordinary [`SparseGrid3::step_pooled`] path creates no timers or timing
/// buffers. The observed path retains the same two executor passes and the
/// same failure-atomic publication boundary, while conservatively measuring
/// the split local-stream/halo loops used by both paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseSweepObservation {
    /// Active tile count used by both passes.
    pub active_tiles: usize,
    /// Normalized serving-worker count.
    pub workers: usize,
    /// Collide-pass executor and wall envelope.
    pub collide: SparsePassObservation,
    /// Combined local-stream/halo pass executor and wall envelope.
    pub stream: SparsePassObservation,
    /// Canonical per-group local-stream/halo observations.
    pub stream_groups: Vec<SparseStreamGroupObservation>,
    /// Saturating positive wall time for the final publication swap/counter.
    pub publication_wall_ns: u64,
}

/// Typed refusal from sparse-grid construction or a sweep.
#[derive(Debug, Clone, PartialEq)]
pub enum SparseError3 {
    /// Domain dimensions must be positive multiples of the tile edge.
    Dims { nx: usize, ny: usize, nz: usize },
    /// A tile coordinate lies outside the declared domain.
    TileOutOfDomain { tx: u32, ty: u32, tz: u32 },
    /// The per-cell collision kernel refused; the cell is identified by
    /// Morton tile key and lane for forensics.
    Collision {
        /// Morton key of the refusing tile.
        tile_key: u64,
        /// Lane (0..64) of the refusing cell inside the tile.
        lane: usize,
        /// The underlying collision refusal.
        source: CollisionError3,
    },
    /// The pooled sweep was cancelled before completion; the pre-sweep
    /// state is intact and the step may be re-issued deterministically.
    Cancelled,
    /// The kernel pool refused the run.
    Pool(String),
    /// A successful observed pass did not retain every canonical group row.
    IncompleteObservation {
        /// Groups required by the immutable active-set plan.
        expected_groups: usize,
        /// Complete group rows recovered before publication.
        observed_groups: usize,
    },
}

impl core::fmt::Display for SparseError3 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SparseError3::Dims { nx, ny, nz } => write!(
                f,
                "sparse domain dims ({nx},{ny},{nz}) must be positive multiples of {TILE}"
            ),
            SparseError3::TileOutOfDomain { tx, ty, tz } => {
                write!(f, "tile ({tx},{ty},{tz}) lies outside the declared domain")
            }
            SparseError3::Collision {
                tile_key,
                lane,
                source,
            } => write!(
                f,
                "collision refused at tile key {tile_key:#x} lane {lane}: {source}"
            ),
            SparseError3::Cancelled => f.write_str("sparse sweep cancelled before completion"),
            SparseError3::Pool(detail) => write!(f, "kernel pool refused the sweep: {detail}"),
            SparseError3::IncompleteObservation {
                expected_groups,
                observed_groups,
            } => write!(
                f,
                "sparse sweep observed {observed_groups}/{expected_groups} stream groups"
            ),
        }
    }
}

impl std::error::Error for SparseError3 {}

/// First refusal in ascending kernel-tile order — the deterministic error
/// reduction for pooled sweeps ([`Reduce::merge`] is always applied in
/// ascending tile order, so "first" is well-defined and scheduling-free).
struct FirstRefusal(Option<SparseError3>);

impl Reduce for FirstRefusal {
    fn identity() -> Self {
        FirstRefusal(None)
    }

    fn merge(self, other: Self) -> Self {
        FirstRefusal(self.0.or(other.0))
    }
}

/// Sentinel stored in [`SparseGrid3::neighbors`] for inactive or out-of-domain
/// neighbor tiles (halfway bounce-back wall semantics).
const NO_NEIGHBOR: u32 = u32::MAX;

/// Morton-ordered sparse active-tile D3Q19 grid.
///
/// State exists only for active tiles; memory is proportional to the active
/// set ([`SparseGrid3::allocated_state_bytes`]). Sweeps are two passes —
/// collide (own-tile only), then pull-stream (own tile + face/edge
/// neighbors' post-collision state) — followed by one failure-atomic
/// publication swap, so every pass writes each output exactly once from
/// read-only inputs.
#[derive(Clone)]
pub struct SparseGrid3 {
    ntx: usize,
    nty: usize,
    ntz: usize,
    model: CollisionModel3,
    force: [f64; 3],
    /// Ascending Morton keys of the active tiles; parallel to the state
    /// vectors. THE canonical iteration order.
    keys: Vec<u64>,
    /// Morton key → slot index into `keys`/`pre`/`post`/`next`.
    index: BTreeMap<u64, usize>,
    /// Precomputed D3Q19 pull-neighbor active slots per tile (`neighbors[slot][q]`
    /// is the active slot of tile `(tx - E3[q].0, ty - E3[q].1, tz - E3[q].2)`,
    /// or [`NO_NEIGHBOR`] when inactive or out-of-domain). Rebuilt only when
    /// active topology changes so streaming performs zero map lookups.
    neighbors: Vec<[u32; Q3]>,
    pre: Vec<TileBlock>,
    post: Vec<TileBlock>,
    /// Stream destination kept private until a complete pass commits.
    next: Vec<TileBlock>,
    steps: u64,
}

impl core::fmt::Debug for SparseGrid3 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SparseGrid3")
            .field("tile_dims", &(self.ntx, self.nty, self.ntz))
            .field("active_tiles", &self.keys.len())
            .field("steps", &self.steps)
            .field("model", &self.model)
            .field("force", &self.force)
            .finish_non_exhaustive()
    }
}

impl SparseGrid3 {
    /// An empty sparse grid over an `nx × ny × nz` cell domain (each a
    /// positive multiple of the 4-cell tile edge) with BGK relaxation time
    /// `tau` and a uniform body force.
    ///
    /// # Errors
    /// [`SparseError3::Dims`] for inadmissible dimensions.
    pub fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        tau: f64,
        force: [f64; 3],
    ) -> Result<SparseGrid3, SparseError3> {
        if nx == 0 || ny == 0 || nz == 0 || nx % TILE != 0 || ny % TILE != 0 || nz % TILE != 0 {
            return Err(SparseError3::Dims { nx, ny, nz });
        }
        Ok(SparseGrid3 {
            ntx: nx / TILE,
            nty: ny / TILE,
            ntz: nz / TILE,
            model: CollisionModel3::Bgk { tau },
            force,
            keys: Vec::new(),
            index: BTreeMap::new(),
            neighbors: Vec::new(),
            pre: Vec::new(),
            post: Vec::new(),
            next: Vec::new(),
            steps: 0,
        })
    }

    /// Activate tiles (idempotent), initializing new tiles at unit density
    /// and physical rest in the retained Guo force frame. Existing tile state is preserved; the active list is
    /// re-sorted into Morton order, so iteration order depends only on the
    /// final active SET, never on activation history.
    ///
    /// # Errors
    /// [`SparseError3::TileOutOfDomain`] if any coordinate lies outside the
    /// domain (no partial activation is applied).
    pub fn activate_tiles(&mut self, tiles: &[(u32, u32, u32)]) -> Result<(), SparseError3> {
        for &(tx, ty, tz) in tiles {
            if tx as usize >= self.ntx || ty as usize >= self.nty || tz as usize >= self.ntz {
                return Err(SparseError3::TileOutOfDomain { tx, ty, tz });
            }
        }
        let mut merged: BTreeMap<u64, Option<usize>> = self
            .index
            .iter()
            .map(|(&key, &slot)| (key, Some(slot)))
            .collect();
        for &(tx, ty, tz) in tiles {
            merged.entry(morton3(tx, ty, tz)).or_insert(None);
        }
        let mut keys = Vec::with_capacity(merged.len());
        let mut pre = Vec::with_capacity(merged.len());
        let mut post = Vec::with_capacity(merged.len());
        let mut next = Vec::with_capacity(merged.len());
        let mut index = BTreeMap::new();
        for (slot, (key, old)) in merged.into_iter().enumerate() {
            keys.push(key);
            match old {
                Some(old_slot) => {
                    pre.push(self.pre[old_slot].clone());
                    post.push(self.post[old_slot].clone());
                    next.push(self.next[old_slot].clone());
                }
                None => {
                    pre.push(TileBlock::equilibrium(1.0, self.force));
                    post.push(TileBlock::equilibrium(1.0, self.force));
                    next.push(TileBlock::equilibrium(1.0, self.force));
                }
            }
            index.insert(key, slot);
        }
        self.keys = keys;
        self.pre = pre;
        self.post = post;
        self.next = next;
        self.index = index;
        self.neighbors = build_neighbors(&self.keys, &self.index, (self.ntx, self.nty, self.ntz));
        Ok(())
    }

    /// Deactivate tiles, dropping their state and returning the exact mass
    /// removed (summed in canonical Morton/q/lane order) — the WS1-E
    /// mass-ledger hook: a free-surface activation rule that retires tiles
    /// must account for this mass, never silently drop it. Deactivating a
    /// tile that is not active is a no-op contributing zero mass. Surviving
    /// tiles keep their state bit-exactly; the active list stays
    /// Morton-sorted.
    ///
    /// # Errors
    /// [`SparseError3::TileOutOfDomain`] if any coordinate lies outside the
    /// domain (no partial deactivation is applied).
    pub fn deactivate_tiles(&mut self, tiles: &[(u32, u32, u32)]) -> Result<f64, SparseError3> {
        for &(tx, ty, tz) in tiles {
            if tx as usize >= self.ntx || ty as usize >= self.nty || tz as usize >= self.ntz {
                return Err(SparseError3::TileOutOfDomain { tx, ty, tz });
            }
        }
        let mut retire: BTreeSet<u64> = BTreeSet::new();
        for &(tx, ty, tz) in tiles {
            retire.insert(morton3(tx, ty, tz));
        }
        let mut removed_mass = 0.0;
        for &key in &retire {
            if let Some(&slot) = self.index.get(&key) {
                let block = &self.pre[slot];
                for q in 0..Q3 {
                    for lane in 0..TILE_CELLS {
                        removed_mass += block.f[q].0[lane];
                    }
                }
            }
        }
        let survivors: Vec<usize> = (0..self.keys.len())
            .filter(|&slot| !retire.contains(&self.keys[slot]))
            .collect();
        let mut keys = Vec::with_capacity(survivors.len());
        let mut pre = Vec::with_capacity(survivors.len());
        let mut post = Vec::with_capacity(survivors.len());
        let mut next = Vec::with_capacity(survivors.len());
        let mut index = BTreeMap::new();
        for (new_slot, &old_slot) in survivors.iter().enumerate() {
            keys.push(self.keys[old_slot]);
            pre.push(self.pre[old_slot].clone());
            post.push(self.post[old_slot].clone());
            next.push(self.next[old_slot].clone());
            index.insert(self.keys[old_slot], new_slot);
        }
        self.keys = keys;
        self.pre = pre;
        self.post = post;
        self.next = next;
        self.index = index;
        self.neighbors = build_neighbors(&self.keys, &self.index, (self.ntx, self.nty, self.ntz));
        Ok(removed_mass)
    }

    /// Number of active tiles.
    #[must_use]
    pub fn active_tiles(&self) -> usize {
        self.keys.len()
    }

    /// Completed sweep steps.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The free-surface owner streams directly into these populations.
    /// Count its completed sweeps on the same clock as the sparse kernels.
    pub(super) fn finish_sweep(&mut self) {
        self.steps += 1;
    }

    /// Bytes of population state currently allocated — exactly
    /// proportional to the active set.
    #[must_use]
    pub fn allocated_state_bytes(&self) -> usize {
        (self.pre.len() + self.post.len() + self.next.len()) * Q3 * core::mem::size_of::<Tile>()
    }

    /// Whether the tile at Morton key `key` is active.
    #[must_use]
    pub fn is_active(&self, tx: u32, ty: u32, tz: u32) -> bool {
        self.index.contains_key(&morton3(tx, ty, tz))
    }

    /// Deterministic seeded perturbation: every cell's density is offset by
    /// a splitmix64 hash of `(seed, morton key, lane)` scaled to
    /// `±amplitude`, and populations reset to physical rest at that density
    /// in the retained Guo force frame.
    /// The hash IS the seed schedule — no RNG state, bitwise reproducible.
    pub fn perturb(&mut self, seed: u64, amplitude: f64) {
        fn splitmix64(mut z: u64) -> u64 {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        for (slot, &key) in self.keys.iter().enumerate() {
            for lane in 0..TILE_CELLS {
                let h = splitmix64(seed ^ key.wrapping_mul(0x100_0000_01b3) ^ (lane as u64));
                #[allow(clippy::cast_precision_loss)]
                let unit = (h >> 11) as f64 / (1u64 << 53) as f64;
                let rho = 1.0 + amplitude * (2.0 * unit - 1.0);
                let eq = physical_rest(rho, self.force);
                for q in 0..Q3 {
                    self.pre[slot].f[q].0[lane] = eq[q];
                }
            }
        }
    }

    /// Total mass over the active set, summed in canonical Morton/lane/q
    /// order (deterministic bytes).
    #[must_use]
    pub fn total_mass(&self) -> f64 {
        let mut sum = 0.0;
        for block in &self.pre {
            for q in 0..Q3 {
                for lane in 0..TILE_CELLS {
                    sum += block.f[q].0[lane];
                }
            }
        }
        sum
    }

    /// Exact bits of the full population state in canonical order, for
    /// golden hashing and bitwise comparison across worker counts.
    #[must_use]
    pub fn state_bits(&self) -> Vec<u64> {
        let mut bits = Vec::with_capacity(self.pre.len() * Q3 * TILE_CELLS);
        for block in &self.pre {
            for q in 0..Q3 {
                for lane in 0..TILE_CELLS {
                    bits.push(block.f[q].0[lane].to_bits());
                }
            }
        }
        bits
    }

    /// Density and raw population velocity of the cell at `lane` of active
    /// slot `slot` (canonical slot order is Morton order). Add `F/(2rho)`
    /// for physical velocity. Free-surface owners add their complete local
    /// force, which may differ from this grid's uniform collision force.
    #[must_use]
    pub fn cell_macros(&self, slot: usize, lane: usize) -> (f64, [f64; 3]) {
        let mut rho = 0.0;
        let mut mom = [0.0; 3];
        for q in 0..Q3 {
            let f = self.pre[slot].f[q].0[lane];
            rho += f;
            mom[0] += f * f64::from(E3[q].0);
            mom[1] += f * f64::from(E3[q].1);
            mom[2] += f * f64::from(E3[q].2);
        }
        (rho, [mom[0] / rho, mom[1] / rho, mom[2] / rho])
    }

    /// Ascending Morton keys of the active tiles (the canonical slot
    /// order) — the free-surface layer's topology view.
    pub(super) fn active_keys(&self) -> &[u64] {
        &self.keys
    }

    /// Slot index of an active tile by Morton key.
    pub(super) fn slot_of(&self, key: u64) -> Option<usize> {
        self.index.get(&key).copied()
    }

    /// Domain extent in tiles.
    pub(crate) fn tile_dims(&self) -> (usize, usize, usize) {
        (self.ntx, self.nty, self.ntz)
    }

    /// The grid's collision model and body force (the free-surface step
    /// shares the exact per-cell collision authority).
    pub(super) fn collision(&self) -> (CollisionModel3, [f64; 3]) {
        (self.model, self.force)
    }

    /// Retain populations, forcing and sparse topology while selecting a
    /// checked native collision law. Refusal preserves the current law.
    pub(super) fn set_collision_model(
        &mut self,
        model: CollisionModel3,
    ) -> Result<(), CollisionError3> {
        model.validate()?;
        self.model = model;
        Ok(())
    }

    /// Published populations of one cell.
    pub(super) fn populations(&self, slot: usize, lane: usize) -> [f64; Q3] {
        core::array::from_fn(|q| self.pre[slot].f[q].0[lane])
    }

    /// Overwrite the published populations of one cell (free-surface
    /// streaming commits through this; the sparse sweep never does).
    pub(super) fn set_populations(&mut self, slot: usize, lane: usize, f: [f64; Q3]) {
        for q in 0..Q3 {
            self.pre[slot].f[q].0[lane] = f[q];
        }
    }

    /// Resolve a global cell coordinate to `(active slot, lane)`, or
    /// `None` for out-of-domain / inactive-tile space (wall semantics).
    pub(super) fn resolve_source(&self, sx: i64, sy: i64, sz: i64) -> Option<(usize, usize)> {
        source_slot(sx, sy, sz, &self.index, (self.ntx, self.nty, self.ntz))
    }

    /// One serial sweep step: collide every active cell, pull-stream into a
    /// private transactional destination, then publish by swapping buffers.
    /// The serial path is the bitwise reference the pooled path must reproduce.
    ///
    /// # Errors
    /// [`SparseError3::Collision`] fail-closed on the first refusing cell
    /// in canonical order; the pre-step state is left intact.
    pub fn step_serial(&mut self) -> Result<(), SparseError3> {
        self.step_serial_inner(None, None)
    }

    fn step_serial_inner(
        &mut self,
        gate: Option<&CancelGate>,
        collisions: Option<&[CollisionModel3]>,
    ) -> Result<(), SparseError3> {
        for slot in 0..self.keys.len() {
            if gate.is_some_and(CancelGate::is_requested) {
                return Err(SparseError3::Cancelled);
            }
            collide_block(
                &self.pre[slot],
                &mut self.post[slot],
                self.keys[slot],
                self.model,
                self.force,
                collisions.map(|field| &field[slot * TILE_CELLS..(slot + 1) * TILE_CELLS]),
            )?;
        }
        for slot in 0..self.keys.len() {
            if gate.is_some_and(CancelGate::is_requested) {
                return Err(SparseError3::Cancelled);
            }
            stream_block_fused(
                &mut self.next[slot],
                slot,
                &self.post,
                &self.neighbors[slot],
            );
        }
        if gate.is_some_and(CancelGate::is_requested) {
            return Err(SparseError3::Cancelled);
        }
        std::mem::swap(&mut self.pre, &mut self.next);
        self.finish_sweep();
        Ok(())
    }

    /// One pooled sweep step through any [`KernelRunner`]: identical bytes
    /// to [`SparseGrid3::step_serial`] for every worker count, because each
    /// kernel tile writes a disjoint Morton-contiguous group of slots from
    /// read-only inputs and the group size is worker-count-independent.
    ///
    /// # Errors
    /// [`SparseError3::Collision`] (first refusal in canonical order),
    /// [`SparseError3::Cancelled`] if the gate trips (pre-step state
    /// intact; re-issuing the step after cancellation is deterministic),
    /// [`SparseError3::Pool`] for pool-level refusals.
    pub fn step_pooled<P: KernelRunner>(
        &mut self,
        pool: &P,
        gate: &CancelGate,
    ) -> Result<(), SparseError3> {
        self.step_pooled_inner(pool, gate, false, None).map(|_| ())
    }

    /// One pooled sweep with opt-in measurement-only pass/group observation.
    ///
    /// This uses the same worker-count-independent group plan, collide pass,
    /// combined stream/halo pass, and failure-atomic publication boundary as
    /// [`SparseGrid3::step_pooled`]. Timing adds one pair of clock reads per
    /// completed stream group and around each executor pass. The returned
    /// values are envelope-class telemetry; no numerical result depends on
    /// them.
    ///
    /// # Errors
    /// As [`SparseGrid3::step_pooled`], plus
    /// [`SparseError3::IncompleteObservation`] if a successful executor pass
    /// fails to retain every canonical group row. In every refusal case the
    /// pre-step published state remains intact.
    pub fn step_pooled_observed<P: KernelRunner>(
        &mut self,
        pool: &P,
        gate: &CancelGate,
    ) -> Result<SparseSweepObservation, SparseError3> {
        self.step_pooled_inner(pool, gate, true, None)?
            .ok_or(SparseError3::IncompleteObservation {
                expected_groups: self.keys.len().div_ceil(SPARSE_SWEEP_GROUP_TILES).max(1),
                observed_groups: 0,
            })
    }

    fn step_pooled_inner<P: KernelRunner>(
        &mut self,
        pool: &P,
        gate: &CancelGate,
        observed: bool,
        collisions: Option<&[CollisionModel3]>,
    ) -> Result<Option<SparseSweepObservation>, SparseError3> {
        let group_count = self.keys.len().div_ceil(SPARSE_SWEEP_GROUP_TILES).max(1);
        let groups = group_count as u64;
        let stream_timing = observed.then(|| {
            (0..group_count)
                .map(|_| Mutex::new(None::<SparseStreamGroupObservation>))
                .collect::<Vec<_>>()
        });
        let active_tiles = self.keys.len();
        let workers = pool.workers();

        let collide_started = observed.then(std::time::Instant::now);
        let (collide_outcome, collide_executor) = {
            let kernel = CollideKernel {
                pre: &self.pre,
                chunks: self
                    .post
                    .chunks_mut(SPARSE_SWEEP_GROUP_TILES)
                    .map(Mutex::new)
                    .collect(),
                keys: &self.keys,
                model: self.model,
                force: self.force,
                collisions,
                groups,
            };
            run_sweep(pool, gate, &kernel)
        };
        let collide_wall_ns = collide_started.map(|start| nonzero_wall_ns(start.elapsed()));
        collide_outcome?;

        let stream_started = observed.then(std::time::Instant::now);
        let (stream_outcome, stream_executor) = {
            let kernel = StreamKernel {
                src: &self.post,
                chunks: self
                    .next
                    .chunks_mut(SPARSE_SWEEP_GROUP_TILES)
                    .map(Mutex::new)
                    .collect(),
                neighbors: &self.neighbors,
                groups,
                timings: stream_timing.as_deref(),
            };
            run_sweep(pool, gate, &kernel)
        };
        let stream_wall_ns = stream_started.map(|start| nonzero_wall_ns(start.elapsed()));
        stream_outcome?;

        let mut stream_groups = Vec::new();
        if let Some(timing) = stream_timing {
            stream_groups.reserve(timing.len());
            for slot in timing {
                if let Ok(Some(group)) = slot.into_inner() {
                    stream_groups.push(group);
                }
            }
            if stream_groups.len() != group_count {
                return Err(SparseError3::IncompleteObservation {
                    expected_groups: group_count,
                    observed_groups: stream_groups.len(),
                });
            }
        }

        if gate.is_requested() {
            return Err(SparseError3::Cancelled);
        }
        let publication_started = observed.then(std::time::Instant::now);
        std::mem::swap(&mut self.pre, &mut self.next);
        self.finish_sweep();
        let publication_wall_ns = publication_started.map(|start| nonzero_wall_ns(start.elapsed()));

        Ok(
            match (collide_wall_ns, stream_wall_ns, publication_wall_ns) {
                (Some(collide_wall_ns), Some(stream_wall_ns), Some(publication_wall_ns)) => {
                    Some(SparseSweepObservation {
                        active_tiles,
                        workers,
                        collide: SparsePassObservation {
                            executor: collide_executor,
                            wall_ns: collide_wall_ns,
                        },
                        stream: SparsePassObservation {
                            executor: stream_executor,
                            wall_ns: stream_wall_ns,
                        },
                        stream_groups,
                        publication_wall_ns,
                    })
                }
                _ => None,
            },
        )
    }
}

/// Drive one pass and normalize pool/cancel/collision refusals.
fn run_sweep<P: KernelRunner, K: TileKernel<Out = FirstRefusal>>(
    pool: &P,
    gate: &CancelGate,
    kernel: &K,
) -> (Result<(), SparseError3>, RunReport) {
    let (outcome, report) = pool.run_with_gate(kernel, gate);
    let outcome = match outcome {
        Ok(FirstRefusal(None)) => Ok(()),
        Ok(FirstRefusal(Some(refusal))) => Err(refusal),
        Err(err) => {
            if gate.is_requested() {
                Err(SparseError3::Cancelled)
            } else {
                Err(SparseError3::Pool(format!("{err:?}")))
            }
        }
    };
    (outcome, report)
}

/// Collide every cell of `pre` into `post` (own-tile data only).
fn collide_block(
    pre: &TileBlock,
    post: &mut TileBlock,
    tile_key: u64,
    model: CollisionModel3,
    force: [f64; 3],
    collisions: Option<&[CollisionModel3]>,
) -> Result<(), SparseError3> {
    // Select once per tile. The ordinary/zero-closure path keeps a uniform
    // model, without a per-cell optional-field branch or viscosity round trip.
    match collisions {
        None => {
            let input: super::simd::TileInput<'_> = core::array::from_fn(|q| &pre.f[q].0);
            let mut output: super::simd::TileOutput<'_> =
                post.f.each_mut().map(|tile| &mut tile.0);
            super::simd::collide_tile_general(&input, &mut output, 0u64, model, |_| force).map_err(
                |(lane, source)| SparseError3::Collision {
                    tile_key,
                    lane,
                    source,
                },
            )
        }
        Some(field) => collide_block_models(pre, post, tile_key, force, |lane| field[lane]),
    }
}

fn collide_block_models(
    pre: &TileBlock,
    post: &mut TileBlock,
    tile_key: u64,
    force: [f64; 3],
    model: impl Fn(usize) -> CollisionModel3,
) -> Result<(), SparseError3> {
    let collide = super::collision_kernel3();
    for lane in 0..TILE_CELLS {
        let populations: [f64; Q3] = core::array::from_fn(|q| pre.f[q].0[lane]);
        let collided =
            collide(populations, model(lane), force).map_err(|source| SparseError3::Collision {
                tile_key,
                lane,
                source,
            })?;
        for q in 0..Q3 {
            post.f[q].0[lane] = collided[q];
        }
    }
    Ok(())
}

const _: () = assert!(
    TILE == 4,
    "fast sparse D3Q19 tile stream requires TILE == 4"
);

/// Precompute the 19 D3Q19 pull-neighbor active slots for every active tile.
///
/// Entry `q` holds the active slot of tile `(tx - E3[q].0, ty - E3[q].1, tz - E3[q].2)`,
/// or [`NO_NEIGHBOR`] when that neighbor lies outside the domain or is inactive.
/// Because every D3Q19 velocity satisfies `|ex| + |ey| + |ez| <= 2`, every
/// cross-tile pull from any cell in a 4x4x4 tile resolves to one of these
/// precomputed slots with zero map lookups in the hot sweep.
fn build_neighbors(
    keys: &[u64],
    index: &BTreeMap<u64, usize>,
    (ntx, nty, ntz): (usize, usize, usize),
) -> Vec<[u32; Q3]> {
    assert!(
        keys.len() < NO_NEIGHBOR as usize,
        "active tile count exceeds u32 neighbor table capacity"
    );
    let (ntx, nty, ntz) = (ntx as i64, nty as i64, ntz as i64);
    let mut neighbors = Vec::with_capacity(keys.len());
    for (slot, &key) in keys.iter().enumerate() {
        let (tx, ty, tz) = demorton3(key);
        let (tx, ty, tz) = (i64::from(tx), i64::from(ty), i64::from(tz));
        let mut entry = [NO_NEIGHBOR; Q3];
        #[allow(clippy::cast_possible_truncation)]
        {
            entry[0] = slot as u32;
        }
        for q in 1..Q3 {
            let nx = tx - i64::from(E3[q].0);
            let ny = ty - i64::from(E3[q].1);
            let nz = tz - i64::from(E3[q].2);
            if (0..ntx).contains(&nx) && (0..nty).contains(&ny) && (0..ntz).contains(&nz) {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let nkey = morton3(nx as u32, ny as u32, nz as u32);
                if let Some(&nslot) = index.get(&nkey) {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        entry[q] = nslot as u32;
                    }
                }
            }
        }
        neighbors.push(entry);
    }
    neighbors
}

#[inline(always)]
fn copy_row_x_plus(dst: &mut [f64; TILE_CELLS], src: &[f64; TILE_CELLS], drow: usize, srow: usize) {
    dst[drow + 1] = src[srow];
    dst[drow + 2] = src[srow + 1];
    dst[drow + 3] = src[srow + 2];
}

#[inline(always)]
fn copy_row_x_minus(
    dst: &mut [f64; TILE_CELLS],
    src: &[f64; TILE_CELLS],
    drow: usize,
    srow: usize,
) {
    dst[drow] = src[srow + 1];
    dst[drow + 1] = src[srow + 2];
    dst[drow + 2] = src[srow + 3];
}

/// Same-tile half of one pull-stream group. This loop has no sparse-map
/// lookup: every selected source lane is known to live in `slot`, specialized
/// by compile-time D3Q19 direction offsets for contiguous slice/row moves.
fn stream_local_block(dst: &mut TileBlock, slot: usize, src: &[TileBlock]) {
    let s = &src[slot].f;
    let d = &mut dst.f;

    // q = 0: (0, 0, 0)
    d[0].0 = s[0].0;

    // q = 1: (+1, 0, 0) and q = 2: (-1, 0, 0)
    for row in 0..16 {
        let base = row * 4;
        copy_row_x_plus(&mut d[1].0, &s[1].0, base, base);
        copy_row_x_minus(&mut d[2].0, &s[2].0, base, base);
    }

    // q = 3: (0, +1, 0) and q = 4: (0, -1, 0)
    for z in 0..4 {
        let zb = z * 16;
        d[3].0[zb + 4..zb + 16].copy_from_slice(&s[3].0[zb..zb + 12]);
        d[4].0[zb..zb + 12].copy_from_slice(&s[4].0[zb + 4..zb + 16]);
    }

    // q = 5: (0, 0, +1) and q = 6: (0, 0, -1)
    d[5].0[16..64].copy_from_slice(&s[5].0[0..48]);
    d[6].0[0..48].copy_from_slice(&s[6].0[16..64]);

    // q = 7..=10: (±1, ±1, 0)
    for z in 0..4 {
        let zb = z * 16;
        for y in 1..4 {
            copy_row_x_plus(&mut d[7].0, &s[7].0, zb + y * 4, zb + (y - 1) * 4);
            copy_row_x_minus(&mut d[10].0, &s[10].0, zb + y * 4, zb + (y - 1) * 4);
        }
        for y in 0..3 {
            copy_row_x_minus(&mut d[8].0, &s[8].0, zb + y * 4, zb + (y + 1) * 4);
            copy_row_x_plus(&mut d[9].0, &s[9].0, zb + y * 4, zb + (y + 1) * 4);
        }
    }

    // q = 11..=14: (±1, 0, ±1)
    for z in 1..4 {
        let dz = z * 16;
        let sz = (z - 1) * 16;
        for y in 0..4 {
            let yb = y * 4;
            copy_row_x_plus(&mut d[11].0, &s[11].0, dz + yb, sz + yb);
            copy_row_x_minus(&mut d[14].0, &s[14].0, dz + yb, sz + yb);
        }
    }
    for z in 0..3 {
        let dz = z * 16;
        let sz = (z + 1) * 16;
        for y in 0..4 {
            let yb = y * 4;
            copy_row_x_minus(&mut d[12].0, &s[12].0, dz + yb, sz + yb);
            copy_row_x_plus(&mut d[13].0, &s[13].0, dz + yb, sz + yb);
        }
    }

    // q = 15..=18: (0, ±1, ±1)
    for z in 1..4 {
        let dz = z * 16;
        let sz = (z - 1) * 16;
        d[15].0[dz + 4..dz + 16].copy_from_slice(&s[15].0[sz..sz + 12]);
        d[18].0[dz..dz + 12].copy_from_slice(&s[18].0[sz + 4..sz + 16]);
    }
    for z in 0..3 {
        let dz = z * 16;
        let sz = (z + 1) * 16;
        d[16].0[dz..dz + 12].copy_from_slice(&s[16].0[sz + 4..sz + 16]);
        d[17].0[dz + 4..dz + 16].copy_from_slice(&s[17].0[sz..sz + 12]);
    }
}

/// Cross-tile/domain half of one pull-stream group using precomputed neighbor
/// slot indices. A link whose source cell lies in an inactive tile (or outside
/// the domain) bounces back: the cell keeps its own post-collision opposite
/// population — inactive space is solid wall in this increment. These writes
/// are strictly disjoint from [`stream_local_block`].
#[allow(clippy::too_many_lines)]
fn stream_halo_block(dst: &mut TileBlock, slot: usize, src: &[TileBlock], nbrs: &[u32; Q3]) {
    let own = &src[slot].f;
    let d = &mut dst.f;

    // --- Face directions (6 x 16 = 96 halo links) ---

    // q = 1 (+x, opp = 2): lx = 0 pulls slx = 3 from nbrs[1]
    if nbrs[1] != NO_NEIGHBOR {
        let s = &src[nbrs[1] as usize].f[1].0;
        for r in 0..16 {
            d[1].0[r * 4] = s[r * 4 + 3];
        }
    } else {
        let b = &own[2].0;
        for r in 0..16 {
            d[1].0[r * 4] = b[r * 4];
        }
    }

    // q = 2 (-x, opp = 1): lx = 3 pulls slx = 0 from nbrs[2]
    if nbrs[2] != NO_NEIGHBOR {
        let s = &src[nbrs[2] as usize].f[2].0;
        for r in 0..16 {
            d[2].0[r * 4 + 3] = s[r * 4];
        }
    } else {
        let b = &own[1].0;
        for r in 0..16 {
            d[2].0[r * 4 + 3] = b[r * 4 + 3];
        }
    }

    // q = 3 (+y, opp = 4): ly = 0 pulls sly = 3 from nbrs[3]
    if nbrs[3] != NO_NEIGHBOR {
        let s = &src[nbrs[3] as usize].f[3].0;
        for z in 0..4 {
            let zb = z * 16;
            d[3].0[zb..zb + 4].copy_from_slice(&s[zb + 12..zb + 16]);
        }
    } else {
        let b = &own[4].0;
        for z in 0..4 {
            let zb = z * 16;
            d[3].0[zb..zb + 4].copy_from_slice(&b[zb..zb + 4]);
        }
    }

    // q = 4 (-y, opp = 3): ly = 3 pulls sly = 0 from nbrs[4]
    if nbrs[4] != NO_NEIGHBOR {
        let s = &src[nbrs[4] as usize].f[4].0;
        for z in 0..4 {
            let zb = z * 16;
            d[4].0[zb + 12..zb + 16].copy_from_slice(&s[zb..zb + 4]);
        }
    } else {
        let b = &own[3].0;
        for z in 0..4 {
            let zb = z * 16;
            d[4].0[zb + 12..zb + 16].copy_from_slice(&b[zb + 12..zb + 16]);
        }
    }

    // q = 5 (+z, opp = 6): lz = 0 pulls slz = 3 from nbrs[5]
    if nbrs[5] != NO_NEIGHBOR {
        let s = &src[nbrs[5] as usize].f[5].0;
        d[5].0[0..16].copy_from_slice(&s[48..64]);
    } else {
        d[5].0[0..16].copy_from_slice(&own[6].0[0..16]);
    }

    // q = 6 (-z, opp = 5): lz = 3 pulls slz = 0 from nbrs[6]
    if nbrs[6] != NO_NEIGHBOR {
        let s = &src[nbrs[6] as usize].f[6].0;
        d[6].0[48..64].copy_from_slice(&s[0..16]);
    } else {
        d[6].0[48..64].copy_from_slice(&own[5].0[48..64]);
    }

    // --- XY edge directions (4 x 28 = 112 halo links) ---

    // q = 7 (+1, +1, 0), opp = 8
    {
        let b = &own[8].0;
        if nbrs[1] != NO_NEIGHBOR {
            let s = &src[nbrs[1] as usize].f[7].0;
            for z in 0..4 {
                let zb = z * 16;
                for y in 1..4 {
                    d[7].0[zb + y * 4] = s[zb + (y - 1) * 4 + 3];
                }
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                for y in 1..4 {
                    d[7].0[zb + y * 4] = b[zb + y * 4];
                }
            }
        }
        if nbrs[3] != NO_NEIGHBOR {
            let s = &src[nbrs[3] as usize].f[7].0;
            for z in 0..4 {
                let zb = z * 16;
                copy_row_x_plus(&mut d[7].0, s, zb, zb + 12);
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                d[7].0[zb + 1..zb + 4].copy_from_slice(&b[zb + 1..zb + 4]);
            }
        }
        if nbrs[7] != NO_NEIGHBOR {
            let s = &src[nbrs[7] as usize].f[7].0;
            for z in 0..4 {
                let zb = z * 16;
                d[7].0[zb] = s[zb + 15];
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                d[7].0[zb] = b[zb];
            }
        }
    }

    // q = 8 (-1, -1, 0), opp = 7
    {
        let b = &own[7].0;
        if nbrs[2] != NO_NEIGHBOR {
            let s = &src[nbrs[2] as usize].f[8].0;
            for z in 0..4 {
                let zb = z * 16;
                for y in 0..3 {
                    d[8].0[zb + y * 4 + 3] = s[zb + (y + 1) * 4];
                }
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                for y in 0..3 {
                    d[8].0[zb + y * 4 + 3] = b[zb + y * 4 + 3];
                }
            }
        }
        if nbrs[4] != NO_NEIGHBOR {
            let s = &src[nbrs[4] as usize].f[8].0;
            for z in 0..4 {
                let zb = z * 16;
                copy_row_x_minus(&mut d[8].0, s, zb + 12, zb);
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                d[8].0[zb + 12..zb + 15].copy_from_slice(&b[zb + 12..zb + 15]);
            }
        }
        if nbrs[8] != NO_NEIGHBOR {
            let s = &src[nbrs[8] as usize].f[8].0;
            for z in 0..4 {
                let zb = z * 16;
                d[8].0[zb + 15] = s[zb];
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                d[8].0[zb + 15] = b[zb + 15];
            }
        }
    }

    // q = 9 (+1, -1, 0), opp = 10
    {
        let b = &own[10].0;
        if nbrs[1] != NO_NEIGHBOR {
            let s = &src[nbrs[1] as usize].f[9].0;
            for z in 0..4 {
                let zb = z * 16;
                for y in 0..3 {
                    d[9].0[zb + y * 4] = s[zb + (y + 1) * 4 + 3];
                }
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                for y in 0..3 {
                    d[9].0[zb + y * 4] = b[zb + y * 4];
                }
            }
        }
        if nbrs[4] != NO_NEIGHBOR {
            let s = &src[nbrs[4] as usize].f[9].0;
            for z in 0..4 {
                let zb = z * 16;
                copy_row_x_plus(&mut d[9].0, s, zb + 12, zb);
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                d[9].0[zb + 13..zb + 16].copy_from_slice(&b[zb + 13..zb + 16]);
            }
        }
        if nbrs[9] != NO_NEIGHBOR {
            let s = &src[nbrs[9] as usize].f[9].0;
            for z in 0..4 {
                let zb = z * 16;
                d[9].0[zb + 12] = s[zb + 3];
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                d[9].0[zb + 12] = b[zb + 12];
            }
        }
    }

    // q = 10 (-1, +1, 0), opp = 9
    {
        let b = &own[9].0;
        if nbrs[2] != NO_NEIGHBOR {
            let s = &src[nbrs[2] as usize].f[10].0;
            for z in 0..4 {
                let zb = z * 16;
                for y in 1..4 {
                    d[10].0[zb + y * 4 + 3] = s[zb + (y - 1) * 4];
                }
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                for y in 1..4 {
                    d[10].0[zb + y * 4 + 3] = b[zb + y * 4 + 3];
                }
            }
        }
        if nbrs[3] != NO_NEIGHBOR {
            let s = &src[nbrs[3] as usize].f[10].0;
            for z in 0..4 {
                let zb = z * 16;
                copy_row_x_minus(&mut d[10].0, s, zb, zb + 12);
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                d[10].0[zb..zb + 3].copy_from_slice(&b[zb..zb + 3]);
            }
        }
        if nbrs[10] != NO_NEIGHBOR {
            let s = &src[nbrs[10] as usize].f[10].0;
            for z in 0..4 {
                let zb = z * 16;
                d[10].0[zb + 3] = s[zb + 12];
            }
        } else {
            for z in 0..4 {
                let zb = z * 16;
                d[10].0[zb + 3] = b[zb + 3];
            }
        }
    }

    // --- XZ edge directions (4 x 28 = 112 halo links) ---

    // q = 11 (+1, 0, +1), opp = 12
    {
        let b = &own[12].0;
        if nbrs[1] != NO_NEIGHBOR {
            let s = &src[nbrs[1] as usize].f[11].0;
            for z in 1..4 {
                for y in 0..4 {
                    d[11].0[z * 16 + y * 4] = s[(z - 1) * 16 + y * 4 + 3];
                }
            }
        } else {
            for z in 1..4 {
                for y in 0..4 {
                    d[11].0[z * 16 + y * 4] = b[z * 16 + y * 4];
                }
            }
        }
        if nbrs[5] != NO_NEIGHBOR {
            let s = &src[nbrs[5] as usize].f[11].0;
            for y in 0..4 {
                copy_row_x_plus(&mut d[11].0, s, y * 4, 48 + y * 4);
            }
        } else {
            for y in 0..4 {
                d[11].0[y * 4 + 1..y * 4 + 4].copy_from_slice(&b[y * 4 + 1..y * 4 + 4]);
            }
        }
        if nbrs[11] != NO_NEIGHBOR {
            let s = &src[nbrs[11] as usize].f[11].0;
            for y in 0..4 {
                d[11].0[y * 4] = s[48 + y * 4 + 3];
            }
        } else {
            for y in 0..4 {
                d[11].0[y * 4] = b[y * 4];
            }
        }
    }

    // q = 12 (-1, 0, -1), opp = 11
    {
        let b = &own[11].0;
        if nbrs[2] != NO_NEIGHBOR {
            let s = &src[nbrs[2] as usize].f[12].0;
            for z in 0..3 {
                for y in 0..4 {
                    d[12].0[z * 16 + y * 4 + 3] = s[(z + 1) * 16 + y * 4];
                }
            }
        } else {
            for z in 0..3 {
                for y in 0..4 {
                    d[12].0[z * 16 + y * 4 + 3] = b[z * 16 + y * 4 + 3];
                }
            }
        }
        if nbrs[6] != NO_NEIGHBOR {
            let s = &src[nbrs[6] as usize].f[12].0;
            for y in 0..4 {
                copy_row_x_minus(&mut d[12].0, s, 48 + y * 4, y * 4);
            }
        } else {
            for y in 0..4 {
                d[12].0[48 + y * 4..48 + y * 4 + 3].copy_from_slice(&b[48 + y * 4..48 + y * 4 + 3]);
            }
        }
        if nbrs[12] != NO_NEIGHBOR {
            let s = &src[nbrs[12] as usize].f[12].0;
            for y in 0..4 {
                d[12].0[48 + y * 4 + 3] = s[y * 4];
            }
        } else {
            for y in 0..4 {
                d[12].0[48 + y * 4 + 3] = b[48 + y * 4 + 3];
            }
        }
    }

    // q = 13 (+1, 0, -1), opp = 14
    {
        let b = &own[14].0;
        if nbrs[1] != NO_NEIGHBOR {
            let s = &src[nbrs[1] as usize].f[13].0;
            for z in 0..3 {
                for y in 0..4 {
                    d[13].0[z * 16 + y * 4] = s[(z + 1) * 16 + y * 4 + 3];
                }
            }
        } else {
            for z in 0..3 {
                for y in 0..4 {
                    d[13].0[z * 16 + y * 4] = b[z * 16 + y * 4];
                }
            }
        }
        if nbrs[6] != NO_NEIGHBOR {
            let s = &src[nbrs[6] as usize].f[13].0;
            for y in 0..4 {
                copy_row_x_plus(&mut d[13].0, s, 48 + y * 4, y * 4);
            }
        } else {
            for y in 0..4 {
                d[13].0[48 + y * 4 + 1..48 + y * 4 + 4]
                    .copy_from_slice(&b[48 + y * 4 + 1..48 + y * 4 + 4]);
            }
        }
        if nbrs[13] != NO_NEIGHBOR {
            let s = &src[nbrs[13] as usize].f[13].0;
            for y in 0..4 {
                d[13].0[48 + y * 4] = s[y * 4 + 3];
            }
        } else {
            for y in 0..4 {
                d[13].0[48 + y * 4] = b[48 + y * 4];
            }
        }
    }

    // q = 14 (-1, 0, +1), opp = 13
    {
        let b = &own[13].0;
        if nbrs[2] != NO_NEIGHBOR {
            let s = &src[nbrs[2] as usize].f[14].0;
            for z in 1..4 {
                for y in 0..4 {
                    d[14].0[z * 16 + y * 4 + 3] = s[(z - 1) * 16 + y * 4];
                }
            }
        } else {
            for z in 1..4 {
                for y in 0..4 {
                    d[14].0[z * 16 + y * 4 + 3] = b[z * 16 + y * 4 + 3];
                }
            }
        }
        if nbrs[5] != NO_NEIGHBOR {
            let s = &src[nbrs[5] as usize].f[14].0;
            for y in 0..4 {
                copy_row_x_minus(&mut d[14].0, s, y * 4, 48 + y * 4);
            }
        } else {
            for y in 0..4 {
                d[14].0[y * 4..y * 4 + 3].copy_from_slice(&b[y * 4..y * 4 + 3]);
            }
        }
        if nbrs[14] != NO_NEIGHBOR {
            let s = &src[nbrs[14] as usize].f[14].0;
            for y in 0..4 {
                d[14].0[y * 4 + 3] = s[48 + y * 4];
            }
        } else {
            for y in 0..4 {
                d[14].0[y * 4 + 3] = b[y * 4 + 3];
            }
        }
    }

    // --- YZ edge directions (4 x 28 = 112 halo links; contiguous row/slab slices) ---

    // q = 15 (0, +1, +1), opp = 16
    {
        let b = &own[16].0;
        if nbrs[3] != NO_NEIGHBOR {
            let s = &src[nbrs[3] as usize].f[15].0;
            for z in 1..4 {
                d[15].0[z * 16..z * 16 + 4]
                    .copy_from_slice(&s[(z - 1) * 16 + 12..(z - 1) * 16 + 16]);
            }
        } else {
            for z in 1..4 {
                d[15].0[z * 16..z * 16 + 4].copy_from_slice(&b[z * 16..z * 16 + 4]);
            }
        }
        if nbrs[5] != NO_NEIGHBOR {
            let s = &src[nbrs[5] as usize].f[15].0;
            d[15].0[4..16].copy_from_slice(&s[48..60]);
        } else {
            d[15].0[4..16].copy_from_slice(&b[4..16]);
        }
        if nbrs[15] != NO_NEIGHBOR {
            let s = &src[nbrs[15] as usize].f[15].0;
            d[15].0[0..4].copy_from_slice(&s[60..64]);
        } else {
            d[15].0[0..4].copy_from_slice(&b[0..4]);
        }
    }

    // q = 16 (0, -1, -1), opp = 15
    {
        let b = &own[15].0;
        if nbrs[4] != NO_NEIGHBOR {
            let s = &src[nbrs[4] as usize].f[16].0;
            for z in 0..3 {
                d[16].0[z * 16 + 12..z * 16 + 16]
                    .copy_from_slice(&s[(z + 1) * 16..(z + 1) * 16 + 4]);
            }
        } else {
            for z in 0..3 {
                d[16].0[z * 16 + 12..z * 16 + 16].copy_from_slice(&b[z * 16 + 12..z * 16 + 16]);
            }
        }
        if nbrs[6] != NO_NEIGHBOR {
            let s = &src[nbrs[6] as usize].f[16].0;
            d[16].0[48..60].copy_from_slice(&s[4..16]);
        } else {
            d[16].0[48..60].copy_from_slice(&b[48..60]);
        }
        if nbrs[16] != NO_NEIGHBOR {
            let s = &src[nbrs[16] as usize].f[16].0;
            d[16].0[60..64].copy_from_slice(&s[0..4]);
        } else {
            d[16].0[60..64].copy_from_slice(&b[60..64]);
        }
    }

    // q = 17 (0, +1, -1), opp = 18
    {
        let b = &own[18].0;
        if nbrs[3] != NO_NEIGHBOR {
            let s = &src[nbrs[3] as usize].f[17].0;
            for z in 0..3 {
                d[17].0[z * 16..z * 16 + 4]
                    .copy_from_slice(&s[(z + 1) * 16 + 12..(z + 1) * 16 + 16]);
            }
        } else {
            for z in 0..3 {
                d[17].0[z * 16..z * 16 + 4].copy_from_slice(&b[z * 16..z * 16 + 4]);
            }
        }
        if nbrs[6] != NO_NEIGHBOR {
            let s = &src[nbrs[6] as usize].f[17].0;
            d[17].0[52..64].copy_from_slice(&s[0..12]);
        } else {
            d[17].0[52..64].copy_from_slice(&b[52..64]);
        }
        if nbrs[17] != NO_NEIGHBOR {
            let s = &src[nbrs[17] as usize].f[17].0;
            d[17].0[48..52].copy_from_slice(&s[12..16]);
        } else {
            d[17].0[48..52].copy_from_slice(&b[48..52]);
        }
    }

    // q = 18 (0, -1, +1), opp = 17
    {
        let b = &own[17].0;
        if nbrs[4] != NO_NEIGHBOR {
            let s = &src[nbrs[4] as usize].f[18].0;
            for z in 1..4 {
                d[18].0[z * 16 + 12..z * 16 + 16]
                    .copy_from_slice(&s[(z - 1) * 16..(z - 1) * 16 + 4]);
            }
        } else {
            for z in 1..4 {
                d[18].0[z * 16 + 12..z * 16 + 16].copy_from_slice(&b[z * 16 + 12..z * 16 + 16]);
            }
        }
        if nbrs[5] != NO_NEIGHBOR {
            let s = &src[nbrs[5] as usize].f[18].0;
            d[18].0[0..12].copy_from_slice(&s[52..64]);
        } else {
            d[18].0[0..12].copy_from_slice(&b[0..12]);
        }
        if nbrs[18] != NO_NEIGHBOR {
            let s = &src[nbrs[18] as usize].f[18].0;
            d[18].0[12..16].copy_from_slice(&s[48..52]);
        } else {
            d[18].0[12..16].copy_from_slice(&b[12..16]);
        }
    }
}

#[inline(always)]
fn write_row_x_plus(
    dst: &mut [f64; TILE_CELLS],
    drow: usize,
    edge: f64,
    src: &[f64; TILE_CELLS],
    srow: usize,
) {
    dst[drow..drow + 4].copy_from_slice(&[edge, src[srow], src[srow + 1], src[srow + 2]]);
}

#[inline(always)]
fn write_row_x_minus(
    dst: &mut [f64; TILE_CELLS],
    drow: usize,
    src: &[f64; TILE_CELLS],
    srow: usize,
    edge: f64,
) {
    dst[drow..drow + 4].copy_from_slice(&[src[srow + 1], src[srow + 2], src[srow + 3], edge]);
}

#[inline(always)]
fn stream_fused_xy<
    const Q: usize,
    const OPP: usize,
    const FX: usize,
    const FY: usize,
    const EX_POS: bool,
    const EY_POS: bool,
>(
    dst: &mut [f64; TILE_CELLS],
    own: &[Tile; Q3],
    src: &[TileBlock],
    nbrs: &[u32; Q3],
) {
    let s_self = &own[Q].0;
    let b = &own[OPP].0;
    let s_x = (nbrs[FX] != NO_NEIGHBOR).then(|| &src[nbrs[FX] as usize].f[Q].0);
    let s_y = (nbrs[FY] != NO_NEIGHBOR).then(|| &src[nbrs[FY] as usize].f[Q].0);
    let s_xy = (nbrs[Q] != NO_NEIGHBOR).then(|| &src[nbrs[Q] as usize].f[Q].0);

    let y_halo: usize = if EY_POS { 0 } else { 3 };
    let y_halo_src: usize = if EY_POS { 12 } else { 0 };
    let x_edge_dst: usize = if EX_POS { 0 } else { 3 };
    let x_edge_src: usize = if EX_POS { 3 } else { 0 };

    for z in 0..4 {
        let zb = z * 16;
        for y in 0..4 {
            let drow = zb + y * 4;
            if y == y_halo {
                let corner = match s_xy {
                    Some(s) => s[zb + y_halo_src + x_edge_src],
                    None => b[drow + x_edge_dst],
                };
                match (s_y, EX_POS) {
                    (Some(s), true) => write_row_x_plus(dst, drow, corner, s, zb + y_halo_src),
                    (Some(s), false) => write_row_x_minus(dst, drow, s, zb + y_halo_src, corner),
                    (None, true) => dst[drow..drow + 4].copy_from_slice(&[
                        corner,
                        b[drow + 1],
                        b[drow + 2],
                        b[drow + 3],
                    ]),
                    (None, false) => dst[drow..drow + 4].copy_from_slice(&[
                        b[drow],
                        b[drow + 1],
                        b[drow + 2],
                        corner,
                    ]),
                }
            } else {
                let sy_row = zb + (if EY_POS { y - 1 } else { y + 1 }) * 4;
                let edge = match s_x {
                    Some(s) => s[sy_row + x_edge_src],
                    None => b[drow + x_edge_dst],
                };
                if EX_POS {
                    write_row_x_plus(dst, drow, edge, s_self, sy_row);
                } else {
                    write_row_x_minus(dst, drow, s_self, sy_row, edge);
                }
            }
        }
    }
}

#[inline(always)]
fn stream_fused_xz<
    const Q: usize,
    const OPP: usize,
    const FX: usize,
    const FZ: usize,
    const EX_POS: bool,
    const EZ_POS: bool,
>(
    dst: &mut [f64; TILE_CELLS],
    own: &[Tile; Q3],
    src: &[TileBlock],
    nbrs: &[u32; Q3],
) {
    let s_self = &own[Q].0;
    let b = &own[OPP].0;
    let s_x = (nbrs[FX] != NO_NEIGHBOR).then(|| &src[nbrs[FX] as usize].f[Q].0);
    let s_z = (nbrs[FZ] != NO_NEIGHBOR).then(|| &src[nbrs[FZ] as usize].f[Q].0);
    let s_xz = (nbrs[Q] != NO_NEIGHBOR).then(|| &src[nbrs[Q] as usize].f[Q].0);

    let z_halo: usize = if EZ_POS { 0 } else { 3 };
    let z_halo_src: usize = if EZ_POS { 48 } else { 0 };
    let x_edge_dst: usize = if EX_POS { 0 } else { 3 };
    let x_edge_src: usize = if EX_POS { 3 } else { 0 };

    for z in 0..4 {
        let zb = z * 16;
        if z == z_halo {
            for y in 0..4 {
                let drow = zb + y * 4;
                let srow = z_halo_src + y * 4;
                let corner = match s_xz {
                    Some(s) => s[srow + x_edge_src],
                    None => b[drow + x_edge_dst],
                };
                match (s_z, EX_POS) {
                    (Some(s), true) => write_row_x_plus(dst, drow, corner, s, srow),
                    (Some(s), false) => write_row_x_minus(dst, drow, s, srow, corner),
                    (None, true) => dst[drow..drow + 4].copy_from_slice(&[
                        corner,
                        b[drow + 1],
                        b[drow + 2],
                        b[drow + 3],
                    ]),
                    (None, false) => dst[drow..drow + 4].copy_from_slice(&[
                        b[drow],
                        b[drow + 1],
                        b[drow + 2],
                        corner,
                    ]),
                }
            }
        } else {
            let szb = (if EZ_POS { z - 1 } else { z + 1 }) * 16;
            for y in 0..4 {
                let drow = zb + y * 4;
                let srow = szb + y * 4;
                let edge = match s_x {
                    Some(s) => s[srow + x_edge_src],
                    None => b[drow + x_edge_dst],
                };
                if EX_POS {
                    write_row_x_plus(dst, drow, edge, s_self, srow);
                } else {
                    write_row_x_minus(dst, drow, s_self, srow, edge);
                }
            }
        }
    }
}

#[inline(always)]
fn stream_fused_yz<
    const Q: usize,
    const OPP: usize,
    const FY: usize,
    const FZ: usize,
    const EY_POS: bool,
    const EZ_POS: bool,
>(
    dst: &mut [f64; TILE_CELLS],
    own: &[Tile; Q3],
    src: &[TileBlock],
    nbrs: &[u32; Q3],
) {
    let s_self = &own[Q].0;
    let b = &own[OPP].0;
    let s_y = (nbrs[FY] != NO_NEIGHBOR).then(|| &src[nbrs[FY] as usize].f[Q].0);
    let s_z = (nbrs[FZ] != NO_NEIGHBOR).then(|| &src[nbrs[FZ] as usize].f[Q].0);
    let s_yz = (nbrs[Q] != NO_NEIGHBOR).then(|| &src[nbrs[Q] as usize].f[Q].0);

    let z_halo: usize = if EZ_POS { 0 } else { 3 };
    let z_halo_src: usize = if EZ_POS { 48 } else { 0 };
    let y_halo_off: usize = if EY_POS { 0 } else { 12 };
    let y_halo_src: usize = if EY_POS { 12 } else { 0 };
    let y_int_dst: usize = if EY_POS { 4 } else { 0 };
    let y_int_src: usize = if EY_POS { 0 } else { 4 };

    for z in 0..4 {
        let zb = z * 16;
        if z == z_halo {
            if let Some(s) = s_yz {
                dst[zb + y_halo_off..zb + y_halo_off + 4]
                    .copy_from_slice(&s[z_halo_src + y_halo_src..z_halo_src + y_halo_src + 4]);
            } else {
                dst[zb + y_halo_off..zb + y_halo_off + 4]
                    .copy_from_slice(&b[zb + y_halo_off..zb + y_halo_off + 4]);
            }
            if let Some(s) = s_z {
                dst[zb + y_int_dst..zb + y_int_dst + 12]
                    .copy_from_slice(&s[z_halo_src + y_int_src..z_halo_src + y_int_src + 12]);
            } else {
                dst[zb + y_int_dst..zb + y_int_dst + 12]
                    .copy_from_slice(&b[zb + y_int_dst..zb + y_int_dst + 12]);
            }
        } else {
            let szb = (if EZ_POS { z - 1 } else { z + 1 }) * 16;
            if let Some(s) = s_y {
                dst[zb + y_halo_off..zb + y_halo_off + 4]
                    .copy_from_slice(&s[szb + y_halo_src..szb + y_halo_src + 4]);
            } else {
                dst[zb + y_halo_off..zb + y_halo_off + 4]
                    .copy_from_slice(&b[zb + y_halo_off..zb + y_halo_off + 4]);
            }
            dst[zb + y_int_dst..zb + y_int_dst + 12]
                .copy_from_slice(&s_self[szb + y_int_src..szb + y_int_src + 12]);
        }
    }
}

/// Fused single-pass local+halo pull-stream for the unobserved hot path.
///
/// Writes every 512-byte direction slice `dst.f[q].0` linearly once, eliminating
/// partial cache-line rewrites between [`stream_local_block`] and
/// [`stream_halo_block`] while remaining bit-identical to running them in sequence.
fn stream_block_fused(dst: &mut TileBlock, slot: usize, src: &[TileBlock], nbrs: &[u32; Q3]) {
    let own = &src[slot].f;
    let d = &mut dst.f;

    // q = 0: (0, 0, 0)
    d[0].0 = own[0].0;

    // q = 1: (+1, 0, 0), opp = 2
    if nbrs[1] != NO_NEIGHBOR {
        let s = &src[nbrs[1] as usize].f[1].0;
        for r in 0..16 {
            let b = r * 4;
            write_row_x_plus(&mut d[1].0, b, s[b + 3], &own[1].0, b);
        }
    } else {
        for r in 0..16 {
            let b = r * 4;
            write_row_x_plus(&mut d[1].0, b, own[2].0[b], &own[1].0, b);
        }
    }

    // q = 2: (-1, 0, 0), opp = 1
    if nbrs[2] != NO_NEIGHBOR {
        let s = &src[nbrs[2] as usize].f[2].0;
        for r in 0..16 {
            let b = r * 4;
            write_row_x_minus(&mut d[2].0, b, &own[2].0, b, s[b]);
        }
    } else {
        for r in 0..16 {
            let b = r * 4;
            write_row_x_minus(&mut d[2].0, b, &own[2].0, b, own[1].0[b + 3]);
        }
    }

    // q = 3: (0, +1, 0), opp = 4
    if nbrs[3] != NO_NEIGHBOR {
        let s = &src[nbrs[3] as usize].f[3].0;
        for z in 0..4 {
            let zb = z * 16;
            d[3].0[zb..zb + 4].copy_from_slice(&s[zb + 12..zb + 16]);
            d[3].0[zb + 4..zb + 16].copy_from_slice(&own[3].0[zb..zb + 12]);
        }
    } else {
        for z in 0..4 {
            let zb = z * 16;
            d[3].0[zb..zb + 4].copy_from_slice(&own[4].0[zb..zb + 4]);
            d[3].0[zb + 4..zb + 16].copy_from_slice(&own[3].0[zb..zb + 12]);
        }
    }

    // q = 4: (0, -1, 0), opp = 3
    if nbrs[4] != NO_NEIGHBOR {
        let s = &src[nbrs[4] as usize].f[4].0;
        for z in 0..4 {
            let zb = z * 16;
            d[4].0[zb..zb + 12].copy_from_slice(&own[4].0[zb + 4..zb + 16]);
            d[4].0[zb + 12..zb + 16].copy_from_slice(&s[zb..zb + 4]);
        }
    } else {
        for z in 0..4 {
            let zb = z * 16;
            d[4].0[zb..zb + 12].copy_from_slice(&own[4].0[zb + 4..zb + 16]);
            d[4].0[zb + 12..zb + 16].copy_from_slice(&own[3].0[zb + 12..zb + 16]);
        }
    }

    // q = 5: (0, 0, +1), opp = 6
    if nbrs[5] != NO_NEIGHBOR {
        d[5].0[0..16].copy_from_slice(&src[nbrs[5] as usize].f[5].0[48..64]);
    } else {
        d[5].0[0..16].copy_from_slice(&own[6].0[0..16]);
    }
    d[5].0[16..64].copy_from_slice(&own[5].0[0..48]);

    // q = 6: (0, 0, -1), opp = 5
    d[6].0[0..48].copy_from_slice(&own[6].0[16..64]);
    if nbrs[6] != NO_NEIGHBOR {
        d[6].0[48..64].copy_from_slice(&src[nbrs[6] as usize].f[6].0[0..16]);
    } else {
        d[6].0[48..64].copy_from_slice(&own[5].0[48..64]);
    }

    // q = 7..=10: (±1, ±1, 0)
    stream_fused_xy::<7, 8, 1, 3, true, true>(&mut d[7].0, own, src, nbrs);
    stream_fused_xy::<8, 7, 2, 4, false, false>(&mut d[8].0, own, src, nbrs);
    stream_fused_xy::<9, 10, 1, 4, true, false>(&mut d[9].0, own, src, nbrs);
    stream_fused_xy::<10, 9, 2, 3, false, true>(&mut d[10].0, own, src, nbrs);

    // q = 11..=14: (±1, 0, ±1)
    stream_fused_xz::<11, 12, 1, 5, true, true>(&mut d[11].0, own, src, nbrs);
    stream_fused_xz::<12, 11, 2, 6, false, false>(&mut d[12].0, own, src, nbrs);
    stream_fused_xz::<13, 14, 1, 6, true, false>(&mut d[13].0, own, src, nbrs);
    stream_fused_xz::<14, 13, 2, 5, false, true>(&mut d[14].0, own, src, nbrs);

    // q = 15..=18: (0, ±1, ±1)
    stream_fused_yz::<15, 16, 3, 5, true, true>(&mut d[15].0, own, src, nbrs);
    stream_fused_yz::<16, 15, 4, 6, false, false>(&mut d[16].0, own, src, nbrs);
    stream_fused_yz::<17, 18, 3, 6, true, false>(&mut d[17].0, own, src, nbrs);
    stream_fused_yz::<18, 17, 4, 5, false, true>(&mut d[18].0, own, src, nbrs);
}

/// Resolve a global cell coordinate to `(active slot, lane)`, or `None` if
/// it lies outside the domain or in an inactive tile.
fn source_slot(
    sx: i64,
    sy: i64,
    sz: i64,
    index: &BTreeMap<u64, usize>,
    (ntx, nty, ntz): (usize, usize, usize),
) -> Option<(usize, usize)> {
    if sx < 0 || sy < 0 || sz < 0 {
        return None;
    }
    let (sx, sy, sz) = (sx as usize, sy as usize, sz as usize);
    let (stx, sty, stz) = (sx / TILE, sy / TILE, sz / TILE);
    if stx >= ntx || sty >= nty || stz >= ntz {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    let key = morton3(stx as u32, sty as u32, stz as u32);
    let slot = *index.get(&key)?;
    let lane = ((sz % TILE) * TILE + (sy % TILE)) * TILE + (sx % TILE);
    Some((slot, lane))
}

/// Collide pass: kernel tile `g` collides the Morton-contiguous slot group
/// `g` from the read-only pre buffer into its exclusively-owned post chunk.
struct CollideKernel<'a> {
    pre: &'a [TileBlock],
    chunks: Vec<Mutex<&'a mut [TileBlock]>>,
    keys: &'a [u64],
    model: CollisionModel3,
    force: [f64; 3],
    collisions: Option<&'a [CollisionModel3]>,
    groups: u64,
}

impl TileKernel for CollideKernel<'_> {
    type Out = FirstRefusal;

    fn tiles(&self) -> TilePlan {
        TilePlan::new("fs-lbm/d3q19-sparse-collide", self.groups)
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, FirstRefusal> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let group = tile as usize;
        let base = group * SPARSE_SWEEP_GROUP_TILES;
        let mut chunk = self.chunks[group].lock().expect("collide chunk poisoned");
        for (offset, post) in chunk.iter_mut().enumerate() {
            let slot = base + offset;
            if let Err(refusal) = collide_block(
                &self.pre[slot],
                post,
                self.keys[slot],
                self.model,
                self.force,
                self.collisions
                    .map(|field| &field[slot * TILE_CELLS..(slot + 1) * TILE_CELLS]),
            ) {
                return ControlFlow::Continue(FirstRefusal(Some(refusal)));
            }
        }
        ControlFlow::Continue(FirstRefusal(None))
    }
}

/// Stream pass: kernel tile `g` pull-streams slot group `g` from the
/// read-only post-collision buffer into an exclusively-owned transactional
/// destination chunk. The caller publishes that buffer only after every
/// kernel tile completes.
struct StreamKernel<'a> {
    src: &'a [TileBlock],
    chunks: Vec<Mutex<&'a mut [TileBlock]>>,
    neighbors: &'a [[u32; Q3]],
    groups: u64,
    timings: Option<&'a [Mutex<Option<SparseStreamGroupObservation>>]>,
}

impl TileKernel for StreamKernel<'_> {
    type Out = FirstRefusal;

    fn tiles(&self) -> TilePlan {
        TilePlan::new("fs-lbm/d3q19-sparse-stream", self.groups)
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, FirstRefusal> {
        if cx.checkpoint().is_err() {
            return ControlFlow::Break(Cancelled);
        }
        let group = tile as usize;
        let base = group * SPARSE_SWEEP_GROUP_TILES;
        let mut chunk = self.chunks[group].lock().expect("stream chunk poisoned");
        if let Some(timings) = self.timings {
            let local_started = std::time::Instant::now();
            for (offset, dst) in chunk.iter_mut().enumerate() {
                stream_local_block(dst, base + offset, self.src);
            }
            let local_stream_wall_ns = nonzero_wall_ns(local_started.elapsed());

            let halo_started = std::time::Instant::now();
            for (offset, dst) in chunk.iter_mut().enumerate() {
                let slot = base + offset;
                stream_halo_block(dst, slot, self.src, &self.neighbors[slot]);
            }
            let halo_wall_ns = nonzero_wall_ns(halo_started.elapsed());
            *timings[group].lock().expect("stream timing slot poisoned") =
                Some(SparseStreamGroupObservation {
                    group: tile,
                    first_tile_slot: base,
                    tiles: chunk.len(),
                    local_stream_wall_ns,
                    halo_wall_ns,
                });
        } else {
            for (offset, dst) in chunk.iter_mut().enumerate() {
                let slot = base + offset;
                stream_block_fused(dst, slot, self.src, &self.neighbors[slot]);
            }
        }
        ControlFlow::Continue(FirstRefusal(None))
    }
}

/// Envelope-class ns from a duration. A completed non-empty phase is clamped
/// to one nanosecond when the host clock's resolution reports zero.
fn nonzero_wall_ns(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX).max(1)
}

#[cfg(test)]
mod stream_parity_tests {
    use super::super::OPP3;
    use super::*;

    fn local_source_lane_ref(lx: usize, ly: usize, lz: usize, q: usize) -> Option<usize> {
        let sx = lx as i64 - i64::from(E3[q].0);
        let sy = ly as i64 - i64::from(E3[q].1);
        let sz = lz as i64 - i64::from(E3[q].2);
        let tile = TILE as i64;
        if !(0..tile).contains(&sx) || !(0..tile).contains(&sy) || !(0..tile).contains(&sz) {
            return None;
        }
        Some(((sz as usize * TILE + sy as usize) * TILE) + sx as usize)
    }

    fn reference_stream_block(
        dst: &mut TileBlock,
        slot: usize,
        src: &[TileBlock],
        keys: &[u64],
        index: &BTreeMap<u64, usize>,
        tile_dims: (usize, usize, usize),
    ) {
        let (tx, ty, tz) = demorton3(keys[slot]);
        for lz in 0..TILE {
            for ly in 0..TILE {
                for lx in 0..TILE {
                    let lane = (lz * TILE + ly) * TILE + lx;
                    let gx = i64::from(tx) * TILE as i64 + lx as i64;
                    let gy = i64::from(ty) * TILE as i64 + ly as i64;
                    let gz = i64::from(tz) * TILE as i64 + lz as i64;
                    for q in 0..Q3 {
                        if let Some(src_lane) = local_source_lane_ref(lx, ly, lz, q) {
                            dst.f[q].0[lane] = src[slot].f[q].0[src_lane];
                        } else {
                            let sx = gx - i64::from(E3[q].0);
                            let sy = gy - i64::from(E3[q].1);
                            let sz = gz - i64::from(E3[q].2);
                            dst.f[q].0[lane] = match source_slot(sx, sy, sz, index, tile_dims) {
                                Some((src_slot, src_lane)) => src[src_slot].f[q].0[src_lane],
                                None => src[slot].f[OPP3[q]].0[lane],
                            };
                        }
                    }
                }
            }
        }
    }

    fn assert_stream_matches_reference(active: &[(u32, u32, u32)]) {
        let mut grid = SparseGrid3::new(12, 12, 12, 0.8, [0.0; 3]).expect("dims admissible");
        grid.activate_tiles(active).expect("tiles in domain");
        // Stamp every (slot, q, lane) with a unique finite double bit pattern so
        // any swapped lane, wrong neighbor slot, or wrong bounce-back opposite
        // diverges immediately.
        for slot in 0..grid.post.len() {
            for q in 0..Q3 {
                for lane in 0..TILE_CELLS {
                    let payload = ((slot as u64) << 12) | ((q as u64) << 6) | (lane as u64);
                    grid.post[slot].f[q].0[lane] = f64::from_bits(0x3ff0_0000_0000_0000 | payload);
                }
            }
        }
        let poison = f64::from_bits(0x7ff8_dead_beef_cafe);
        for slot in 0..grid.keys.len() {
            let mut fast_split = TileBlock {
                f: core::array::from_fn(|_| Tile([poison; TILE_CELLS])),
            };
            stream_local_block(&mut fast_split, slot, &grid.post);
            stream_halo_block(&mut fast_split, slot, &grid.post, &grid.neighbors[slot]);

            let mut fast_fused = TileBlock {
                f: core::array::from_fn(|_| Tile([poison; TILE_CELLS])),
            };
            stream_block_fused(&mut fast_fused, slot, &grid.post, &grid.neighbors[slot]);

            let mut expected = TileBlock {
                f: core::array::from_fn(|_| Tile([poison; TILE_CELLS])),
            };
            reference_stream_block(
                &mut expected,
                slot,
                &grid.post,
                &grid.keys,
                &grid.index,
                (grid.ntx, grid.nty, grid.ntz),
            );
            for q in 0..Q3 {
                for lane in 0..TILE_CELLS {
                    assert_eq!(
                        fast_split.f[q].0[lane].to_bits(),
                        expected.f[q].0[lane].to_bits(),
                        "split stream mismatch slot={slot} q={q} lane={lane} (tx,ty,tz)={:?}",
                        demorton3(grid.keys[slot])
                    );
                    assert_eq!(
                        fast_fused.f[q].0[lane].to_bits(),
                        expected.f[q].0[lane].to_bits(),
                        "fused stream mismatch slot={slot} q={q} lane={lane} (tx,ty,tz)={:?}",
                        demorton3(grid.keys[slot])
                    );
                }
            }
        }
    }

    #[test]
    fn fast_local_and_halo_stream_match_reference_bitwise_across_all_neighbor_cases() {
        // 1. Full 3x3x3 dense cube: center has all 18 neighbors; boundary tiles
        //    exercise every domain face, edge, and corner bounce-back.
        let full: Vec<(u32, u32, u32)> = (0..3)
            .flat_map(|z| (0..3).flat_map(move |y| (0..3).map(move |x| (x, y, z))))
            .collect();
        assert_stream_matches_reference(&full);

        // 2. Single isolated center tile: all 18 neighbors inactive.
        assert_stream_matches_reference(&[(1, 1, 1)]);

        // 3. Checkerboard / partial-face / partial-edge masks covering every
        //    combination of active face + inactive edge and vice versa.
        let even_parity: Vec<(u32, u32, u32)> = full
            .iter()
            .copied()
            .filter(|&(x, y, z)| (x + y + z) % 2 == 0)
            .collect();
        assert_stream_matches_reference(&even_parity);

        let odd_parity: Vec<(u32, u32, u32)> = full
            .iter()
            .copied()
            .filter(|&(x, y, z)| (x + y + z) % 2 == 1)
            .collect();
        assert_stream_matches_reference(&odd_parity);

        // 4. Center + each single neighbor direction individually (18 topologies)
        //    and center + all-except-one neighbor (18 topologies).
        for q in 1..Q3 {
            let nx = (1 - E3[q].0) as u32;
            let ny = (1 - E3[q].1) as u32;
            let nz = (1 - E3[q].2) as u32;
            assert_stream_matches_reference(&[(1, 1, 1), (nx, ny, nz)]);
            let minus_one: Vec<_> = full
                .iter()
                .copied()
                .filter(|&p| p != (nx, ny, nz))
                .collect();
            assert_stream_matches_reference(&minus_one);
        }
    }
}
