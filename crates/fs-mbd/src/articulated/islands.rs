//! Canonical-root path-compressing DSU island discovery and zero-copy
//! single-island slice aliasing (bead `frankensim-mujoco-robotics-k6d9k.31`).
//!
//! Mirrors MuJoCo 4.1.1 (`engine_island.c:44-177`):
//!
//! 1. **Canonical-root union-find ([`dsu_root`], [`dsu_merge`], [`dsu_assign`]):**
//!    path-compressing DSU over dynamic trees (`0..ntree`) incident to contacts,
//!    active equalities, tendons, and flexes. Static world endpoints
//!    ([`STATIC_TREE`] = `-1`) never link islands; a single dynamic tree paired
//!    with `-1` is still activated as its own constrained island. Merging always
//!    attaches the larger root under the smaller root (`if r1 < r2 { parent[r2] = r1 }`)
//!    and island IDs are assigned in ascending tree order, guaranteeing **100%
//!    edge-permutation-invariant** island numbering, tree lists, DOF maps, and
//!    constraint-row maps.
//! 2. **Zero-copy single-island aliasing ([`IslandSlice`], [`IslandSliceMut`]):**
//!    when `nisland == 1` and the island covers the global `efc` (or `dof`) slice
//!    in identity order, borrows the global slice directly with zero gather/scatter
//!    copy (identical base pointer).
//! 3. **Zero warm allocations ([`IslandWorkspace`]):**
//!    all scratch vectors are owned by the caller and reused across steps;
//!    [`IslandWorkspace::snapshot`] allows safe verification of pointer and
//!    capacity invariance.
//!
//! `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, zero `HashMap`/`RefCell`.

#![forbid(unsafe_code)]

use core::fmt;
use core::ops::Deref;

/// Sentinel tree identifier representing the static world or a DOF-less body
/// (including mocap). Static endpoints never link dynamic islands together.
pub const STATIC_TREE: i32 = -1;

/// Sentinel island identifier assigned to unconstrained trees (`tree_island[t] == -1`).
pub const NO_ISLAND: i32 = -1;

/// Kind of constraint edge/hyperedge linking dynamic kinematic trees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CouplingKind {
    /// Pairwise contact constraint (e.g. body-body or body-world).
    Contact,
    /// Bilateral equality constraint (`connect`, `weld`, `joint`, `flex`).
    Equality,
    /// Two-tree or multi-tree tendon constraint/metric coupling.
    Tendon,
    /// Multi-tree deformable flex coupling.
    Flex,
}

/// Trees incident to a single constraint (inline pair or borrowed multi-tree hyperedge).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CouplingTrees<'a> {
    /// Two-endpoint edge (use [`STATIC_TREE`] = `-1` for a static endpoint).
    Pair([i32; 2]),
    /// Arbitrary multi-tree hyperedge (any [`STATIC_TREE`] entries are ignored).
    Multi(&'a [i32]),
}

impl<'a> CouplingTrees<'a> {
    /// Borrow the incident tree IDs as a slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[i32] {
        match self {
            Self::Pair(pair) => pair.as_slice(),
            Self::Multi(slice) => slice,
        }
    }
}

/// One constraint descriptor supplied to [`IslandWorkspace::discover`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstraintCoupling<'a> {
    /// Constraint family.
    pub kind: CouplingKind,
    /// Incident kinematic trees (`-1` = static world, ignored as a link).
    pub trees: CouplingTrees<'a>,
    /// Starting row in the global `efc_*` constraint arrays.
    pub efc_start: usize,
    /// Number of contiguous scalar rows occupied in `efc_*`.
    pub efc_count: usize,
    /// Inactive constraints (`false`) are ignored without activating trees.
    pub active: bool,
}

impl<'a> ConstraintCoupling<'a> {
    /// Active pairwise contact coupling `[tree_a, tree_b]`.
    #[inline]
    #[must_use]
    pub const fn contact(tree_a: i32, tree_b: i32, efc_start: usize, efc_count: usize) -> Self {
        Self {
            kind: CouplingKind::Contact,
            trees: CouplingTrees::Pair([tree_a, tree_b]),
            efc_start,
            efc_count,
            active: true,
        }
    }

    /// Pairwise equality coupling `[tree_a, tree_b]` with explicit enable flag.
    #[inline]
    #[must_use]
    pub const fn equality(
        tree_a: i32,
        tree_b: i32,
        active: bool,
        efc_start: usize,
        efc_count: usize,
    ) -> Self {
        Self {
            kind: CouplingKind::Equality,
            trees: CouplingTrees::Pair([tree_a, tree_b]),
            efc_start,
            efc_count,
            active,
        }
    }

    /// Pairwise tendon coupling `[tree_a, tree_b]` with explicit enable flag.
    #[inline]
    #[must_use]
    pub const fn tendon_pair(
        tree_a: i32,
        tree_b: i32,
        active: bool,
        efc_start: usize,
        efc_count: usize,
    ) -> Self {
        Self {
            kind: CouplingKind::Tendon,
            trees: CouplingTrees::Pair([tree_a, tree_b]),
            efc_start,
            efc_count,
            active,
        }
    }

    /// General multi-tree hyperedge coupling (e.g. multi-tree tendon or flex).
    #[inline]
    #[must_use]
    pub const fn multi(
        kind: CouplingKind,
        trees: &'a [i32],
        active: bool,
        efc_start: usize,
        efc_count: usize,
    ) -> Self {
        Self {
            kind,
            trees: CouplingTrees::Multi(trees),
            efc_start,
            efc_count,
            active,
        }
    }
}

/// Contiguous generalized-velocity DOF slice owned by one kinematic tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeDofRange {
    /// First DOF index in the global `qvel` / `dof` vector.
    pub dof_start: usize,
    /// Number of velocity DOFs owned by this tree.
    pub dof_count: usize,
}

impl TreeDofRange {
    /// Construct a new contiguous tree DOF descriptor.
    #[inline]
    #[must_use]
    pub const fn new(dof_start: usize, dof_count: usize) -> Self {
        Self {
            dof_start,
            dof_count,
        }
    }
}

/// Typed refusal returned by island discovery and slice-aliasing routines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IslandError {
    /// A tree identifier was `< -1` or `>= tree_count`.
    TreeIndexOutOfBounds {
        /// Offending tree identifier.
        tree: i32,
        /// Available tree count.
        tree_count: usize,
    },
    /// Tree count exceeds `i32::MAX` and cannot be stored in canonical `i32` links.
    TreeCountOverflow {
        /// Supplied tree count.
        tree_count: usize,
    },
    /// A tree's DOF range exceeded `total_dofs` or overflowed `usize`.
    InvalidTreeDofRange {
        /// Offending tree index.
        tree: usize,
        /// Declared start DOF.
        dof_start: usize,
        /// Declared DOF count.
        dof_count: usize,
        /// Global velocity DOF count.
        total_dofs: usize,
    },
    /// Two trees claimed the same global velocity DOF index.
    OverlappingTreeDof {
        /// Global DOF index claimed more than once.
        dof: usize,
    },
    /// A coupling's `[efc_start, efc_start + efc_count)` exceeded `total_efc`.
    InvalidConstraintRowRange {
        /// Index of the offending coupling in `couplings`.
        coupling_index: usize,
        /// Declared starting row.
        efc_start: usize,
        /// Declared row count.
        efc_count: usize,
        /// Global constraint row count.
        total_efc: usize,
    },
    /// An `efc` row was assigned to two distinct islands simultaneously.
    ConflictingConstraintRow {
        /// Global constraint row index.
        row: usize,
        /// Previously assigned island.
        existing_island: usize,
        /// Conflicting island.
        new_island: usize,
    },
    /// Island index was `>= nisland`.
    IslandIndexOutOfBounds {
        /// Requested island index.
        island: usize,
        /// Discovered island count.
        nisland: usize,
    },
    /// Caller buffer length did not match the expected global or island count.
    BufferLengthMismatch {
        /// Expected slice length.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
}

impl fmt::Display for IslandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TreeIndexOutOfBounds { tree, tree_count } => {
                write!(f, "tree index {tree} out of bounds for ntree={tree_count}")
            }
            Self::TreeCountOverflow { tree_count } => {
                write!(f, "tree count {tree_count} exceeds i32::MAX")
            }
            Self::InvalidTreeDofRange {
                tree,
                dof_start,
                dof_count,
                total_dofs,
            } => write!(
                f,
                "tree {tree} DOF range [{dof_start}, +{dof_count}) exceeds total_dofs={total_dofs}"
            ),
            Self::OverlappingTreeDof { dof } => {
                write!(f, "global DOF {dof} claimed by multiple trees")
            }
            Self::InvalidConstraintRowRange {
                coupling_index,
                efc_start,
                efc_count,
                total_efc,
            } => write!(
                f,
                "coupling {coupling_index} efc range [{efc_start}, +{efc_count}) exceeds total_efc={total_efc}"
            ),
            Self::ConflictingConstraintRow {
                row,
                existing_island,
                new_island,
            } => write!(
                f,
                "efc row {row} belongs to conflicting islands {existing_island} and {new_island}"
            ),
            Self::IslandIndexOutOfBounds { island, nisland } => {
                write!(
                    f,
                    "island index {island} out of bounds for nisland={nisland}"
                )
            }
            Self::BufferLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "buffer length mismatch: expected {expected}, got {actual}"
                )
            }
        }
    }
}

impl core::error::Error for IslandError {}

// ---------------------------------------------------------------------------
// Zero-copy single-island slice aliases
// ---------------------------------------------------------------------------

/// Read-only view of an island's `efc` or `dof` values.
///
/// When `nisland == 1` and the map is identity over the full global array, this
/// borrows the global slice directly via [`IslandSlice::Aliased`] with zero copy
/// and identical `as_ptr()`. Otherwise it borrows the caller's gathered scratch
/// slice via [`IslandSlice::Gathered`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IslandSlice<'a, T> {
    /// Direct zero-copy alias into the global buffer (`nisland == 1`, identity map).
    Aliased(&'a [T]),
    /// Contiguous gathered copy inside caller-owned scratch (`nisland > 1` or subset).
    Gathered(&'a [T]),
}

impl<'a, T> IslandSlice<'a, T> {
    /// Borrow the underlying contiguous slice.
    #[inline]
    #[must_use]
    pub const fn as_slice(&self) -> &'a [T] {
        match self {
            Self::Aliased(s) | Self::Gathered(s) => s,
        }
    }

    /// Returns `true` iff this view aliases the global slice with zero copy.
    #[inline]
    #[must_use]
    pub const fn is_aliased(&self) -> bool {
        matches!(self, Self::Aliased(_))
    }

    /// Raw base pointer of the viewed slice (safe for pointer-identity checks).
    #[inline]
    #[must_use]
    pub const fn as_ptr(&self) -> *const T {
        self.as_slice().as_ptr()
    }

    /// Number of elements in the viewed slice.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` if the viewed slice is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

impl<T> Deref for IslandSlice<'_, T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Mutable view of an island's `efc` or `dof` values supporting zero-copy
/// in-place solves when `nisland == 1`.
#[derive(Debug, PartialEq, Eq)]
pub enum IslandSliceMut<'a, T> {
    /// Direct zero-copy mutable alias into the global buffer (scatter is a no-op).
    Aliased(&'a mut [T]),
    /// Contiguous gathered copy inside caller-owned scratch (scatter writes back).
    Gathered(&'a mut [T]),
}

impl<T> IslandSliceMut<'_, T> {
    /// Borrow immutably.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Aliased(s) | Self::Gathered(s) => s,
        }
    }

    /// Borrow mutably.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Aliased(s) | Self::Gathered(s) => s,
        }
    }

    /// Returns `true` iff this view aliases the global buffer directly.
    #[inline]
    #[must_use]
    pub const fn is_aliased(&self) -> bool {
        matches!(self, Self::Aliased(_))
    }

    /// Raw base pointer (safe for pointer-identity checks).
    #[inline]
    #[must_use]
    pub fn as_ptr(&self) -> *const T {
        self.as_slice().as_ptr()
    }

    /// Number of elements.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` if empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

// ---------------------------------------------------------------------------
// Standalone MuJoCo-exact canonical-root DSU helpers
// ---------------------------------------------------------------------------

/// Iterative path-compressing canonical root lookup (`engine_island.c:102-115`).
///
/// Caller must ensure `tree < parent.len()` and `parent[tree] >= 0`.
#[inline]
#[must_use]
pub fn dsu_root(parent: &mut [i32], mut tree: usize) -> usize {
    let mut root = tree;
    while parent[root] as usize != root {
        root = parent[root] as usize;
    }
    let root_i32 = root as i32;
    while parent[tree] as usize != tree {
        let next = parent[tree] as usize;
        parent[tree] = root_i32;
        tree = next;
    }
    root
}

/// Activate and union two incident trees with smaller-root-wins determinism
/// (`engine_island.c:125-146`).
///
/// - [`STATIC_TREE`] (`-1`) denotes a static world endpoint and never links islands.
/// - If both endpoints are `-1`, returns `Ok(false)` (static-only edge ignored).
/// - If one endpoint is `-1` and the other is dynamic `t`, activates `t` as a
///   singleton island root and returns `Ok(true)`.
/// - Always sets `parent[larger_root] = smaller_root`.
#[inline]
pub fn dsu_merge(parent: &mut [i32], mut tree1: i32, mut tree2: i32) -> Result<bool, IslandError> {
    let ntree = parent.len();
    validate_tree_id(tree1, ntree)?;
    validate_tree_id(tree2, ntree)?;

    if tree1 == STATIC_TREE && tree2 == STATIC_TREE {
        return Ok(false);
    }
    if tree1 == STATIC_TREE {
        tree1 = tree2;
    } else if tree2 == STATIC_TREE {
        tree2 = tree1;
    }

    let u1 = tree1 as usize;
    let u2 = tree2 as usize;
    if parent[u1] == NO_ISLAND {
        parent[u1] = tree1;
    }
    if parent[u2] == NO_ISLAND {
        parent[u2] = tree2;
    }
    if parent[u1] == parent[u2] {
        return Ok(true);
    }

    let r1 = dsu_root(parent, u1);
    let r2 = dsu_root(parent, u2);
    if r1 < r2 {
        parent[r2] = r1 as i32;
    } else if r2 < r1 {
        parent[r1] = r2 as i32;
    }
    Ok(true)
}

/// Assign deterministic island IDs in ascending canonical-root tree order
/// (`engine_island.c:156-177`).
///
/// Returns `(nisland, nidof)` where `nidof` is the sum of DOF counts across all
/// trees assigned to a constrained island (`island[t] >= 0`). Unconstrained trees
/// receive [`NO_ISLAND`] (`-1`).
pub fn dsu_assign(
    island: &mut [i32],
    parent: &mut [i32],
    tree_dof_counts: &[usize],
) -> Result<(usize, usize), IslandError> {
    let ntree = parent.len();
    if island.len() != ntree {
        return Err(IslandError::BufferLengthMismatch {
            expected: ntree,
            actual: island.len(),
        });
    }
    if tree_dof_counts.len() != ntree {
        return Err(IslandError::BufferLengthMismatch {
            expected: ntree,
            actual: tree_dof_counts.len(),
        });
    }
    if ntree > i32::MAX as usize {
        return Err(IslandError::TreeCountOverflow { tree_count: ntree });
    }

    let mut nisland = 0usize;
    let mut nidof = 0usize;
    for tree in 0..ntree {
        let p = parent[tree];
        if p == NO_ISLAND {
            island[tree] = NO_ISLAND;
            continue;
        }
        let pu = p as usize;
        if pu == tree {
            island[tree] = nisland as i32;
            nisland += 1;
        } else {
            // Smaller-root-wins guarantees `pu < tree`, so `pu` is already compressed
            // and assigned its final deterministic island ID.
            let root = parent[pu];
            parent[tree] = root;
            island[tree] = island[root as usize];
        }
        nidof += tree_dof_counts[tree];
    }
    Ok((nisland, nidof))
}

#[inline]
fn validate_tree_id(tree: i32, ntree: usize) -> Result<(), IslandError> {
    if tree < STATIC_TREE || (tree >= 0 && (tree as usize) >= ntree) {
        Err(IslandError::TreeIndexOutOfBounds {
            tree,
            tree_count: ntree,
        })
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Reusable caller-owned IslandWorkspace
// ---------------------------------------------------------------------------

/// Summary returned by [`IslandWorkspace::discover`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IslandSummary {
    /// Number of discovered constrained islands.
    pub nisland: usize,
    /// Number of constrained dynamic trees (`tree_island[t] >= 0`).
    pub ntree_constrained: usize,
    /// Number of unconstrained dynamic trees (`tree_island[t] == -1`).
    pub ntree_unconstrained: usize,
    /// Total velocity DOFs inside constrained islands.
    pub nidof: usize,
    /// Total scalar constraint rows assigned to islands.
    pub niefc: usize,
    /// `true` when `nisland == 1` and global `efc` slices alias with zero copy.
    pub efc_aliased: bool,
    /// `true` when `nisland == 1` and global `dof` slices alias with zero copy.
    pub dof_aliased: bool,
}

/// Safe pointer-and-capacity snapshot of [`IslandWorkspace`] for verifying zero
/// heap reallocations on warm calls without `unsafe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IslandWorkspaceSnapshot {
    parent: (*const i32, usize),
    tree_island: (*const i32, usize),
    island_ntree: (*const usize, usize),
    island_itreeadr: (*const usize, usize),
    map_itree2tree: (*const usize, usize),
    map_tree2itree: (*const usize, usize),
    island_nv: (*const usize, usize),
    island_idofadr: (*const usize, usize),
    map_idof2dof: (*const usize, usize),
    map_dof2idof: (*const i32, usize),
    island_nefc: (*const usize, usize),
    island_iefcadr: (*const usize, usize),
    map_iefc2efc: (*const usize, usize),
    map_efc2iefc: (*const i32, usize),
    row_island: (*const i32, usize),
    cursor: (*const usize, usize),
}

/// Caller-owned reusable workspace for deterministic canonical-root DSU island
/// discovery and zero-copy single-island slice aliasing.
#[derive(Clone, Debug, Default)]
pub struct IslandWorkspace {
    parent: Vec<i32>,
    tree_island: Vec<i32>,
    island_ntree: Vec<usize>,
    island_itreeadr: Vec<usize>,
    map_itree2tree: Vec<usize>,
    map_tree2itree: Vec<usize>,
    island_nv: Vec<usize>,
    island_idofadr: Vec<usize>,
    map_idof2dof: Vec<usize>,
    map_dof2idof: Vec<i32>,
    island_nefc: Vec<usize>,
    island_iefcadr: Vec<usize>,
    map_iefc2efc: Vec<usize>,
    map_efc2iefc: Vec<i32>,
    row_island: Vec<i32>,
    cursor: Vec<usize>,
    ntree: usize,
    ntree_constrained: usize,
    nisland: usize,
    nidof: usize,
    niefc: usize,
    total_dofs: usize,
    total_efc: usize,
    efc_is_identity: bool,
    dof_is_identity: bool,
}

impl IslandWorkspace {
    /// Pre-allocate scratch capacity for up to `max_trees`, `max_dofs`, and `max_efc`.
    #[must_use]
    pub fn with_capacity(max_trees: usize, max_dofs: usize, max_efc: usize) -> Self {
        Self {
            parent: Vec::with_capacity(max_trees),
            tree_island: Vec::with_capacity(max_trees),
            island_ntree: Vec::with_capacity(max_trees),
            island_itreeadr: Vec::with_capacity(max_trees),
            map_itree2tree: Vec::with_capacity(max_trees),
            map_tree2itree: Vec::with_capacity(max_trees),
            island_nv: Vec::with_capacity(max_trees),
            island_idofadr: Vec::with_capacity(max_trees),
            map_idof2dof: Vec::with_capacity(max_dofs),
            map_dof2idof: Vec::with_capacity(max_dofs),
            island_nefc: Vec::with_capacity(max_trees),
            island_iefcadr: Vec::with_capacity(max_trees),
            map_iefc2efc: Vec::with_capacity(max_efc),
            map_efc2iefc: Vec::with_capacity(max_efc),
            row_island: Vec::with_capacity(max_efc),
            cursor: Vec::with_capacity(max_trees),
            ntree: 0,
            ntree_constrained: 0,
            nisland: 0,
            nidof: 0,
            niefc: 0,
            total_dofs: 0,
            total_efc: 0,
            efc_is_identity: false,
            dof_is_identity: false,
        }
    }

    /// Capture current buffer base pointers and capacities (safe, zero `unsafe`).
    #[must_use]
    pub fn snapshot(&self) -> IslandWorkspaceSnapshot {
        IslandWorkspaceSnapshot {
            parent: (self.parent.as_ptr(), self.parent.capacity()),
            tree_island: (self.tree_island.as_ptr(), self.tree_island.capacity()),
            island_ntree: (self.island_ntree.as_ptr(), self.island_ntree.capacity()),
            island_itreeadr: (
                self.island_itreeadr.as_ptr(),
                self.island_itreeadr.capacity(),
            ),
            map_itree2tree: (self.map_itree2tree.as_ptr(), self.map_itree2tree.capacity()),
            map_tree2itree: (self.map_tree2itree.as_ptr(), self.map_tree2itree.capacity()),
            island_nv: (self.island_nv.as_ptr(), self.island_nv.capacity()),
            island_idofadr: (self.island_idofadr.as_ptr(), self.island_idofadr.capacity()),
            map_idof2dof: (self.map_idof2dof.as_ptr(), self.map_idof2dof.capacity()),
            map_dof2idof: (self.map_dof2idof.as_ptr(), self.map_dof2idof.capacity()),
            island_nefc: (self.island_nefc.as_ptr(), self.island_nefc.capacity()),
            island_iefcadr: (self.island_iefcadr.as_ptr(), self.island_iefcadr.capacity()),
            map_iefc2efc: (self.map_iefc2efc.as_ptr(), self.map_iefc2efc.capacity()),
            map_efc2iefc: (self.map_efc2iefc.as_ptr(), self.map_efc2iefc.capacity()),
            row_island: (self.row_island.as_ptr(), self.row_island.capacity()),
            cursor: (self.cursor.as_ptr(), self.cursor.capacity()),
        }
    }

    /// Run canonical-root DSU island discovery over `tree_dofs` and `couplings`.
    ///
    /// Every resulting array (`tree_island`, `map_itree2tree`, `map_idof2dof`,
    /// `map_dof2idof`, `map_iefc2efc`, `map_efc2iefc`) is strictly invariant to
    /// the arrival order of `couplings` and to endpoint swap within each edge.
    /// Once warmed for a given `(ntree, total_dofs, total_efc)` envelope, this
    /// method performs zero heap allocations.
    pub fn discover(
        &mut self,
        tree_dofs: &[TreeDofRange],
        total_dofs: usize,
        total_efc: usize,
        couplings: &[ConstraintCoupling<'_>],
    ) -> Result<IslandSummary, IslandError> {
        let ntree = tree_dofs.len();
        if ntree > i32::MAX as usize {
            return Err(IslandError::TreeCountOverflow { tree_count: ntree });
        }

        // Validate tree DOF ranges & non-overlap before mutating DSU structure.
        self.map_dof2idof.clear();
        self.map_dof2idof.resize(total_dofs, NO_ISLAND);
        for (tree, range) in tree_dofs.iter().enumerate() {
            let Some(end) = range.dof_start.checked_add(range.dof_count) else {
                return Err(IslandError::InvalidTreeDofRange {
                    tree,
                    dof_start: range.dof_start,
                    dof_count: range.dof_count,
                    total_dofs,
                });
            };
            if end > total_dofs {
                return Err(IslandError::InvalidTreeDofRange {
                    tree,
                    dof_start: range.dof_start,
                    dof_count: range.dof_count,
                    total_dofs,
                });
            }
            for dof in range.dof_start..end {
                if self.map_dof2idof[dof] != NO_ISLAND {
                    return Err(IslandError::OverlappingTreeDof { dof });
                }
                // Temporarily mark with tree index to detect overlaps.
                self.map_dof2idof[dof] = tree as i32;
            }
        }
        self.map_dof2idof.fill(NO_ISLAND);

        // Validate coupling tree IDs and efc row ranges.
        for (ci, c) in couplings.iter().enumerate() {
            let Some(end) = c.efc_start.checked_add(c.efc_count) else {
                return Err(IslandError::InvalidConstraintRowRange {
                    coupling_index: ci,
                    efc_start: c.efc_start,
                    efc_count: c.efc_count,
                    total_efc,
                });
            };
            if end > total_efc {
                return Err(IslandError::InvalidConstraintRowRange {
                    coupling_index: ci,
                    efc_start: c.efc_start,
                    efc_count: c.efc_count,
                    total_efc,
                });
            }
            for &t in c.trees.as_slice() {
                validate_tree_id(t, ntree)?;
            }
        }

        // Step 1: Canonical-root DSU merges over active couplings.
        self.parent.clear();
        self.parent.resize(ntree, NO_ISLAND);
        for c in couplings {
            if !c.active {
                continue;
            }
            let slice = c.trees.as_slice();
            let mut anchor = STATIC_TREE;
            for &t in slice {
                if t == STATIC_TREE {
                    continue;
                }
                if anchor == STATIC_TREE {
                    anchor = t;
                    let _ = dsu_merge(&mut self.parent, anchor, STATIC_TREE)?;
                } else {
                    let _ = dsu_merge(&mut self.parent, anchor, t)?;
                }
            }
        }

        // Step 2: Assign island IDs in ascending tree order (smaller canonical root first).
        self.tree_island.clear();
        self.tree_island.resize(ntree, NO_ISLAND);
        let mut nisland = 0usize;
        let mut nidof = 0usize;
        for (tree, range) in tree_dofs.iter().enumerate() {
            let p = self.parent[tree];
            if p == NO_ISLAND {
                self.tree_island[tree] = NO_ISLAND;
                continue;
            }
            let pu = p as usize;
            if pu == tree {
                self.tree_island[tree] = nisland as i32;
                nisland += 1;
            } else {
                let root = self.parent[pu];
                self.parent[tree] = root;
                self.tree_island[tree] = self.tree_island[root as usize];
            }
            nidof += range.dof_count;
        }

        // Step 3: Count trees and DOFs per island, compute prefix addresses.
        self.island_ntree.clear();
        self.island_ntree.resize(nisland, 0);
        self.island_nv.clear();
        self.island_nv.resize(nisland, 0);
        let mut ntree_constrained = 0usize;
        for (tree, range) in tree_dofs.iter().enumerate() {
            let isl = self.tree_island[tree];
            if isl >= 0 {
                let iu = isl as usize;
                self.island_ntree[iu] += 1;
                self.island_nv[iu] += range.dof_count;
                ntree_constrained += 1;
            }
        }

        self.island_itreeadr.clear();
        self.island_itreeadr.resize(nisland, 0);
        self.island_idofadr.clear();
        self.island_idofadr.resize(nisland, 0);
        let mut t_acc = 0usize;
        let mut d_acc = 0usize;
        for i in 0..nisland {
            self.island_itreeadr[i] = t_acc;
            t_acc += self.island_ntree[i];
            self.island_idofadr[i] = d_acc;
            d_acc += self.island_nv[i];
        }

        // Scatter trees into map_itree2tree: constrained trees per island in ascending
        // order, followed by unconstrained trees in ascending order (engine_sleep.c:779).
        self.map_itree2tree.clear();
        self.map_itree2tree.resize(ntree, 0);
        self.map_tree2itree.clear();
        self.map_tree2itree.resize(ntree, 0);
        self.cursor.clear();
        self.cursor.extend_from_slice(&self.island_itreeadr);
        let mut uncon_pos = ntree_constrained;
        for tree in 0..ntree {
            let isl = self.tree_island[tree];
            let slot = if isl >= 0 {
                let iu = isl as usize;
                let s = self.cursor[iu];
                self.cursor[iu] = s + 1;
                s
            } else {
                let s = uncon_pos;
                uncon_pos += 1;
                s
            };
            self.map_itree2tree[slot] = tree;
            self.map_tree2itree[tree] = slot;
        }

        // Scatter DOFs in ascending tree & DOF order within each island.
        self.map_idof2dof.clear();
        self.map_idof2dof.resize(nidof, 0);
        self.cursor.clear();
        self.cursor.extend_from_slice(&self.island_idofadr);
        for (tree, range) in tree_dofs.iter().enumerate() {
            let isl = self.tree_island[tree];
            if isl < 0 {
                continue;
            }
            let iu = isl as usize;
            let mut pos = self.cursor[iu];
            for dof in range.dof_start..range.dof_start + range.dof_count {
                self.map_idof2dof[pos] = dof;
                self.map_dof2idof[dof] = pos as i32;
                pos += 1;
            }
            self.cursor[iu] = pos;
        }

        // Step 4: Assign constraint rows in ascending global row order so map_iefc2efc
        // is also 100% invariant to coupling arrival order.
        self.row_island.clear();
        self.row_island.resize(total_efc, NO_ISLAND);
        for c in couplings {
            if !c.active || c.efc_count == 0 {
                continue;
            }
            let mut found_island = NO_ISLAND;
            for &t in c.trees.as_slice() {
                if t >= 0 {
                    found_island = self.tree_island[t as usize];
                    break;
                }
            }
            if found_island == NO_ISLAND {
                continue;
            }
            for row in c.efc_start..c.efc_start + c.efc_count {
                let prev = self.row_island[row];
                if prev != NO_ISLAND && prev != found_island {
                    return Err(IslandError::ConflictingConstraintRow {
                        row,
                        existing_island: prev as usize,
                        new_island: found_island as usize,
                    });
                }
                self.row_island[row] = found_island;
            }
        }

        self.island_nefc.clear();
        self.island_nefc.resize(nisland, 0);
        let mut niefc = 0usize;
        for &isl in &self.row_island {
            if isl >= 0 {
                self.island_nefc[isl as usize] += 1;
                niefc += 1;
            }
        }

        self.island_iefcadr.clear();
        self.island_iefcadr.resize(nisland, 0);
        let mut e_acc = 0usize;
        for i in 0..nisland {
            self.island_iefcadr[i] = e_acc;
            e_acc += self.island_nefc[i];
        }

        self.map_iefc2efc.clear();
        self.map_iefc2efc.resize(niefc, 0);
        self.map_efc2iefc.clear();
        self.map_efc2iefc.resize(total_efc, NO_ISLAND);
        self.cursor.clear();
        self.cursor.extend_from_slice(&self.island_iefcadr);
        for (row, &isl) in self.row_island.iter().enumerate() {
            if isl >= 0 {
                let iu = isl as usize;
                let slot = self.cursor[iu];
                self.cursor[iu] = slot + 1;
                self.map_iefc2efc[slot] = row;
                self.map_efc2iefc[row] = slot as i32;
            }
        }

        let efc_is_identity = nisland == 1
            && niefc == total_efc
            && self
                .map_iefc2efc
                .iter()
                .enumerate()
                .all(|(i, &row)| i == row);
        let dof_is_identity = nisland == 1
            && nidof == total_dofs
            && self
                .map_idof2dof
                .iter()
                .enumerate()
                .all(|(i, &dof)| i == dof);

        self.ntree = ntree;
        self.ntree_constrained = ntree_constrained;
        self.nisland = nisland;
        self.nidof = nidof;
        self.niefc = niefc;
        self.total_dofs = total_dofs;
        self.total_efc = total_efc;
        self.efc_is_identity = efc_is_identity;
        self.dof_is_identity = dof_is_identity;

        Ok(IslandSummary {
            nisland,
            ntree_constrained,
            ntree_unconstrained: ntree - ntree_constrained,
            nidof,
            niefc,
            efc_aliased: efc_is_identity,
            dof_aliased: dof_is_identity,
        })
    }

    /// Number of kinematic trees from the most recent [`Self::discover`] call.
    #[inline]
    #[must_use]
    pub const fn ntree(&self) -> usize {
        self.ntree
    }

    /// Number of discovered constrained islands.
    #[inline]
    #[must_use]
    pub const fn nisland(&self) -> usize {
        self.nisland
    }

    /// Total velocity DOFs belonging to constrained islands.
    #[inline]
    #[must_use]
    pub const fn nidof(&self) -> usize {
        self.nidof
    }

    /// Total constraint rows assigned to islands.
    #[inline]
    #[must_use]
    pub const fn niefc(&self) -> usize {
        self.niefc
    }

    /// Global velocity DOF count passed to the last [`Self::discover`].
    #[inline]
    #[must_use]
    pub const fn total_dofs(&self) -> usize {
        self.total_dofs
    }

    /// Global constraint row count passed to the last [`Self::discover`].
    #[inline]
    #[must_use]
    pub const fn total_efc(&self) -> usize {
        self.total_efc
    }

    /// Whether global `efc` slices can be aliased zero-copy (`nisland == 1`, identity map).
    #[inline]
    #[must_use]
    pub const fn can_alias_efc(&self) -> bool {
        self.efc_is_identity
    }

    /// Whether global `dof` slices can be aliased zero-copy (`nisland == 1`, identity map).
    #[inline]
    #[must_use]
    pub const fn can_alias_dof(&self) -> bool {
        self.dof_is_identity
    }

    /// Per-tree assigned island ID (`-1` for unconstrained trees).
    #[inline]
    #[must_use]
    pub fn tree_island(&self) -> &[i32] {
        &self.tree_island
    }

    /// Number of trees in each discovered island (`len == nisland()`).
    #[inline]
    #[must_use]
    pub fn island_ntree(&self) -> &[usize] {
        &self.island_ntree
    }

    /// Starting offsets into [`Self::map_itree2tree`] per island.
    #[inline]
    #[must_use]
    pub fn island_itreeadr(&self) -> &[usize] {
        &self.island_itreeadr
    }

    /// Island-ordered trees (constrained per island ascending, then unconstrained ascending).
    #[inline]
    #[must_use]
    pub fn map_itree2tree(&self) -> &[usize] {
        &self.map_itree2tree
    }

    /// Inverse map from tree index to its slot in [`Self::map_itree2tree`].
    #[inline]
    #[must_use]
    pub fn map_tree2itree(&self) -> &[usize] {
        &self.map_tree2itree
    }

    /// Ascending slice of tree indices belonging to `island`.
    #[inline]
    #[must_use]
    pub fn island_trees(&self, island: usize) -> &[usize] {
        let start = self.island_itreeadr[island];
        let len = self.island_ntree[island];
        &self.map_itree2tree[start..start + len]
    }

    /// Ascending slice of unconstrained tree indices (`tree_island[t] == -1`).
    #[inline]
    #[must_use]
    pub fn unconstrained_trees(&self) -> &[usize] {
        &self.map_itree2tree[self.ntree_constrained..self.ntree]
    }

    /// Number of DOFs in each discovered island.
    #[inline]
    #[must_use]
    pub fn island_nv(&self) -> &[usize] {
        &self.island_nv
    }

    /// Starting offsets into [`Self::map_idof2dof`] per island.
    #[inline]
    #[must_use]
    pub fn island_idofadr(&self) -> &[usize] {
        &self.island_idofadr
    }

    /// Map from island-ordered DOF slot to global DOF index.
    #[inline]
    #[must_use]
    pub fn map_idof2dof(&self) -> &[usize] {
        &self.map_idof2dof
    }

    /// Inverse map from global DOF index to island-ordered slot (`-1` if unconstrained).
    #[inline]
    #[must_use]
    pub fn map_dof2idof(&self) -> &[i32] {
        &self.map_dof2idof
    }

    /// Global DOF indices owned by `island` in ascending tree & DOF order.
    #[inline]
    #[must_use]
    pub fn island_dofs(&self, island: usize) -> &[usize] {
        let start = self.island_idofadr[island];
        let len = self.island_nv[island];
        &self.map_idof2dof[start..start + len]
    }

    /// Number of scalar constraint rows in each discovered island.
    #[inline]
    #[must_use]
    pub fn island_nefc(&self) -> &[usize] {
        &self.island_nefc
    }

    /// Starting offsets into [`Self::map_iefc2efc`] per island.
    #[inline]
    #[must_use]
    pub fn island_iefcadr(&self) -> &[usize] {
        &self.island_iefcadr
    }

    /// Map from island-ordered constraint row slot to global `efc` row index.
    #[inline]
    #[must_use]
    pub fn map_iefc2efc(&self) -> &[usize] {
        &self.map_iefc2efc
    }

    /// Inverse map from global `efc` row index to island-ordered slot (`-1` if unassigned).
    #[inline]
    #[must_use]
    pub fn map_efc2iefc(&self) -> &[i32] {
        &self.map_efc2iefc
    }

    /// Global constraint row indices owned by `island` in ascending order.
    #[inline]
    #[must_use]
    pub fn island_efc_indices(&self, island: usize) -> &[usize] {
        let start = self.island_iefcadr[island];
        let len = self.island_nefc[island];
        &self.map_iefc2efc[start..start + len]
    }

    /// Borrow `global` directly when `can_alias_efc()` (`nisland == 1`, zero copy),
    /// otherwise gather `island`'s constraint rows into `scratch`.
    pub fn borrow_or_gather_efc<'a, T: Copy>(
        &self,
        global: &'a [T],
        island: usize,
        scratch: &'a mut Vec<T>,
    ) -> Result<IslandSlice<'a, T>, IslandError> {
        if island >= self.nisland {
            return Err(IslandError::IslandIndexOutOfBounds {
                island,
                nisland: self.nisland,
            });
        }
        if global.len() != self.total_efc {
            return Err(IslandError::BufferLengthMismatch {
                expected: self.total_efc,
                actual: global.len(),
            });
        }
        if self.efc_is_identity {
            return Ok(IslandSlice::Aliased(global));
        }
        let rows = self.island_efc_indices(island);
        scratch.clear();
        if scratch.capacity() < rows.len() {
            scratch.reserve(rows.len());
        }
        for &r in rows {
            scratch.push(global[r]);
        }
        Ok(IslandSlice::Gathered(scratch.as_slice()))
    }

    /// Mutably borrow `global` directly when `can_alias_efc()` (`nisland == 1`,
    /// zero copy), otherwise gather `island`'s constraint rows into `scratch`.
    pub fn borrow_or_gather_efc_mut<'a, T: Copy>(
        &self,
        global: &'a mut [T],
        island: usize,
        scratch: &'a mut Vec<T>,
    ) -> Result<IslandSliceMut<'a, T>, IslandError> {
        if island >= self.nisland {
            return Err(IslandError::IslandIndexOutOfBounds {
                island,
                nisland: self.nisland,
            });
        }
        if global.len() != self.total_efc {
            return Err(IslandError::BufferLengthMismatch {
                expected: self.total_efc,
                actual: global.len(),
            });
        }
        if self.efc_is_identity {
            return Ok(IslandSliceMut::Aliased(global));
        }
        let rows = self.island_efc_indices(island);
        scratch.clear();
        if scratch.capacity() < rows.len() {
            scratch.reserve(rows.len());
        }
        for &r in rows {
            scratch.push(global[r]);
        }
        Ok(IslandSliceMut::Gathered(scratch.as_mut_slice()))
    }

    /// Scatter a gathered `efc` slice back into `global` (no-op if `can_alias_efc()`
    /// and `src.as_ptr() == global.as_ptr()`).
    pub fn scatter_efc<T: Copy>(
        &self,
        island: usize,
        src: &[T],
        global: &mut [T],
    ) -> Result<(), IslandError> {
        if island >= self.nisland {
            return Err(IslandError::IslandIndexOutOfBounds {
                island,
                nisland: self.nisland,
            });
        }
        if global.len() != self.total_efc {
            return Err(IslandError::BufferLengthMismatch {
                expected: self.total_efc,
                actual: global.len(),
            });
        }
        let rows = self.island_efc_indices(island);
        if src.len() != rows.len() {
            return Err(IslandError::BufferLengthMismatch {
                expected: rows.len(),
                actual: src.len(),
            });
        }
        if self.efc_is_identity && core::ptr::eq(src.as_ptr(), global.as_ptr()) {
            return Ok(());
        }
        for (&row, &val) in rows.iter().zip(src.iter()) {
            global[row] = val;
        }
        Ok(())
    }

    /// Borrow `global` directly when `can_alias_dof()` (`nisland == 1`, all DOFs
    /// in identity order, zero copy), otherwise gather `island`'s DOFs into `scratch`.
    pub fn borrow_or_gather_dof<'a, T: Copy>(
        &self,
        global: &'a [T],
        island: usize,
        scratch: &'a mut Vec<T>,
    ) -> Result<IslandSlice<'a, T>, IslandError> {
        if island >= self.nisland {
            return Err(IslandError::IslandIndexOutOfBounds {
                island,
                nisland: self.nisland,
            });
        }
        if global.len() != self.total_dofs {
            return Err(IslandError::BufferLengthMismatch {
                expected: self.total_dofs,
                actual: global.len(),
            });
        }
        if self.dof_is_identity {
            return Ok(IslandSlice::Aliased(global));
        }
        let dofs = self.island_dofs(island);
        scratch.clear();
        if scratch.capacity() < dofs.len() {
            scratch.reserve(dofs.len());
        }
        for &d in dofs {
            scratch.push(global[d]);
        }
        Ok(IslandSlice::Gathered(scratch.as_slice()))
    }

    /// Mutably borrow `global` directly when `can_alias_dof()` (`nisland == 1`,
    /// zero copy), otherwise gather `island`'s DOFs into `scratch`.
    pub fn borrow_or_gather_dof_mut<'a, T: Copy>(
        &self,
        global: &'a mut [T],
        island: usize,
        scratch: &'a mut Vec<T>,
    ) -> Result<IslandSliceMut<'a, T>, IslandError> {
        if island >= self.nisland {
            return Err(IslandError::IslandIndexOutOfBounds {
                island,
                nisland: self.nisland,
            });
        }
        if global.len() != self.total_dofs {
            return Err(IslandError::BufferLengthMismatch {
                expected: self.total_dofs,
                actual: global.len(),
            });
        }
        if self.dof_is_identity {
            return Ok(IslandSliceMut::Aliased(global));
        }
        let dofs = self.island_dofs(island);
        scratch.clear();
        if scratch.capacity() < dofs.len() {
            scratch.reserve(dofs.len());
        }
        for &d in dofs {
            scratch.push(global[d]);
        }
        Ok(IslandSliceMut::Gathered(scratch.as_mut_slice()))
    }

    /// Scatter a gathered `dof` slice back into `global` (no-op if aliased).
    pub fn scatter_dof<T: Copy>(
        &self,
        island: usize,
        src: &[T],
        global: &mut [T],
    ) -> Result<(), IslandError> {
        if island >= self.nisland {
            return Err(IslandError::IslandIndexOutOfBounds {
                island,
                nisland: self.nisland,
            });
        }
        if global.len() != self.total_dofs {
            return Err(IslandError::BufferLengthMismatch {
                expected: self.total_dofs,
                actual: global.len(),
            });
        }
        let dofs = self.island_dofs(island);
        if src.len() != dofs.len() {
            return Err(IslandError::BufferLengthMismatch {
                expected: dofs.len(),
                actual: src.len(),
            });
        }
        if self.dof_is_identity && core::ptr::eq(src.as_ptr(), global.as_ptr()) {
            return Ok(());
        }
        for (&dof, &val) in dofs.iter().zip(src.iter()) {
            global[dof] = val;
        }
        Ok(())
    }
}
