//! Sparse symmetric direct factorization: supernodal multifrontal LDLᵀ with
//! AMD fill-reducing ordering, restricted (within-supernode) 1×1/2×2
//! threshold pivoting, and Sylvester inertia (bead
//! frankensim-fsim-sparse-direct-4a38j, musical-acoustics program).
//!
//! WHY THIS EXISTS — shift-invert modal analysis factors (K − σM), which is
//! symmetric INDEFINITE for interior shifts, and the inertia of D is exactly
//! the eigenvalue count below σ that spectrum-slicing certification needs
//! (Sylvester's law). Cholesky alone cannot serve that consumer; iterative
//! solvers cannot produce inertia at all.
//!
//! DESIGN — three explicit stages with separate cost models:
//! 1. [`amd_order`]: approximate-minimum-degree ordering (Amestoy–Davis–Duff
//!    quotient-graph algorithm; v1 without supervariable merging — an
//!    ordering-QUALITY boundary, never a correctness one).
//! 2. [`SymbolicLdlt::analyze`]: elimination tree, postorder, per-column L
//!    structure, and fundamental supernodes (exact structure-match test, so
//!    within-supernode column exchanges provably preserve the symbolic
//!    factorization). Reusable across every matrix with the SAME pattern —
//!    each shift σ in (K − σM) refactors numerically but never re-analyzes.
//! 3. [`SymbolicLdlt::factor`]: multifrontal numeric factorization. Each
//!    supernode assembles a dense frontal matrix (original entries plus
//!    children's Schur updates), factors its fully-summed block with
//!    threshold pivoting restricted to that block (Duff–Reid growth test,
//!    1×1 and symmetric 2×2 pivots), and passes the Schur complement to its
//!    assembly-tree parent.
//!
//! DELAYED PIVOTS make restricted pivoting complete: a fully-summed column
//! with no acceptable pivot migrates inside the update matrix to its parent
//! front, where more of the matrix has accumulated and 2×2 partners exist
//! (the MA57/MUMPS mechanism). Width-1 supernodes with exactly zero
//! diagonals — e.g. (K − σM) at a shift that zeroes the diagonal — factor
//! correctly this way. Only a column that remains unpivotable at a ROOT
//! front refuses with a named error instead of perturbing: a perturbed
//! factorization would silently corrupt the inertia count that downstream
//! certification treats as authority (refusal-not-clamp, workspace law).
//!
//! Determinism: every stage is sequential with index-ordered tie-breaking —
//! repeat factorization of the same matrix is bitwise identical (tested).

use crate::Csr;

mod budget;
/// Positive scalar-pivot whitening of the native sparse factor.
pub mod positive;
pub use budget::DirectLimits;
use budget::DirectWork;

/// Fill-reducing ordering strategy for [`SymbolicLdlt::analyze`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectOrdering {
    /// Identity permutation — the fill-comparison baseline and the debug aid.
    Natural,
    /// Approximate minimum degree ([`amd_order`]). The default.
    Amd,
    /// Deterministic multilevel nested dissection; AMD remains the default.
    NestedDissection(crate::ordering_nd::NdOptions),
}

/// Options for the numeric factorization stage.
#[derive(Debug, Clone, Copy)]
pub struct LdltOptions {
    /// Relative pivot threshold `u` in (0, 0.5] (Duff–Reid). A 1×1 pivot
    /// `a_kk` is accepted only when `|a_kk| ≥ u·γ_k` (γ_k = largest
    /// off-diagonal magnitude in the candidate column within the front); a
    /// 2×2 pivot must bound the multiplier growth by `1/u`. Larger `u` is
    /// more stable, smaller `u` accepts more pivots. Default `0.01`.
    pub pivot_threshold: f64,
    /// Permit symmetric 2×2 pivots (required for saddle-point/zero-diagonal
    /// indefinite matrices). Default `true`; disabling exists so tests can
    /// prove the 2×2 path is load-bearing.
    pub allow_2x2: bool,
    /// Relative zero-pivot floor: a pivot (or 2×2 block determinant, squared
    /// scale) below `zero_pivot_rel · max|A|` (resp. its square) refuses as
    /// numerically singular. Default `256·ε ≈ 5.7e-14`.
    pub zero_pivot_rel: f64,
    /// Cap on numeric factor + scratch payload bytes (not process RSS).
    /// Symbolic estimate is admitted before numeric allocation; delayed
    /// pivots are checked again before each widened front allocation.
    pub max_factor_bytes: Option<usize>,
}

impl Default for LdltOptions {
    fn default() -> LdltOptions {
        LdltOptions {
            pivot_threshold: 0.01,
            allow_2x2: true,
            zero_pivot_rel: 256.0 * f64::EPSILON,
            max_factor_bytes: None,
        }
    }
}

/// Sylvester inertia of the factored matrix: eigenvalue sign counts of D
/// (equal to those of A by Sylvester's law of inertia). `zero` is always 0
/// here — a numerically singular pivot refuses instead of recording a zero
/// eigenvalue claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inertia {
    /// Number of positive eigenvalues.
    pub positive: usize,
    /// Number of negative eigenvalues.
    pub negative: usize,
}

/// Work/memory/pivot accounting for one numeric factorization.
#[derive(Debug, Clone, Copy)]
pub struct FactorStats {
    /// Matrix dimension.
    pub n: usize,
    /// Stored nonzeros of the input matrix (both triangles as given).
    pub nnz_a: usize,
    /// Nonzeros of L including the unit diagonal.
    pub nnz_l: usize,
    /// `nnz_l / nnz_a` (1.0 when `nnz_a` is 0).
    pub fill_ratio: f64,
    /// Approximate floating-point operation count of the numeric phase.
    pub flops: u64,
    /// Peak bytes of live frontal + update-matrix storage.
    pub peak_front_bytes: usize,
    /// Number of supernodes.
    pub supernodes: usize,
    /// Count of 1×1 pivots taken.
    pub pivots_1x1: usize,
    /// Count of 2×2 pivots taken.
    pub pivots_2x2: usize,
    /// Column-delay events: a fully-summed column with no acceptable pivot
    /// migrated to its parent front and was eliminated there (a column
    /// delayed through several ancestors counts once per hop).
    pub pivots_delayed: usize,
    /// Largest frontal matrix dimension encountered (delays widen ancestor
    /// fronts, so this can exceed the symbolic prediction).
    pub max_front_dim: usize,
    /// Conservative peak numeric payload (factor, front, updates, scratch).
    /// Includes simultaneous front/L/update construction; excludes allocator
    /// overhead, the caller's CSR and the retained symbolic analysis.
    pub peak_factor_bytes: usize,
}

/// Typed refusals of the direct-factorization stages. Display strings carry
/// stable `FS-SPARSE-DIRECT-*` codes for log matching.
#[derive(Debug, Clone, PartialEq)]
pub enum LdltError {
    /// Cooperative cancellation; no factor or symbolic state is published.
    Cancelled,
    /// Symbolic storage was refused before extending the fill structure.
    SymbolicBudget { entries: usize, cap: usize },
    /// A dense front exceeded its explicitly admitted dimension.
    FrontBudget { dimension: usize, cap: usize },
    /// Cumulative owner work would exceed the caller's allowance.
    WorkLimit {
        stage: &'static str,
        required: usize,
        cap: usize,
    },
    /// The matrix is not square.
    NotSquare {
        /// Rows of the offending matrix.
        nrows: usize,
        /// Columns of the offending matrix.
        ncols: usize,
    },
    /// The sparsity pattern is not structurally symmetric; `(row, col)` is a
    /// witness entry whose mirror is absent.
    StructurallyAsymmetric {
        /// Witness row.
        row: usize,
        /// Witness column.
        col: usize,
    },
    /// A stored value is NaN or infinite. Non-finite input would contaminate
    /// every downstream claim, so it fails closed here.
    NonFiniteEntry {
        /// Row of the non-finite entry.
        row: usize,
        /// Column of the non-finite entry.
        col: usize,
    },
    /// `factor` was called with a matrix whose pattern differs from the one
    /// this symbolic analysis was computed for.
    PatternMismatch,
    /// Invalid [`LdltOptions`] field (threshold outside (0, 0.5], or a
    /// non-positive zero-pivot floor).
    InvalidOptions {
        /// Name of the offending option field.
        field: &'static str,
    },
    /// Numeric work was refused before the allocation that would exceed cap.
    FactorBudget { estimated_bytes: usize, cap: usize },
    /// No acceptable 1×1 or 2×2 pivot exists in a ROOT front's fully-summed
    /// block after delayed-pivot migration: the matrix is numerically
    /// singular (or beyond the threshold's reach). The factorization
    /// REFUSES rather than perturbs.
    PivotBreakdown {
        /// Column in the ORIGINAL index space where elimination stopped.
        orig_col: usize,
        /// The same column in elimination (permuted) order.
        permuted_col: usize,
        /// Best candidate pivot magnitude seen in the block.
        best_abs: f64,
        /// The magnitude the threshold test demanded.
        required: f64,
        /// Whether 2×2 pivots were permitted during the search.
        two_by_two_enabled: bool,
    },
}

impl core::fmt::Display for LdltError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            LdltError::Cancelled => f.write_str("FS-SPARSE-DIRECT-CANCELLED"),
            LdltError::SymbolicBudget { entries, cap } => write!(
                f,
                "FS-SPARSE-DIRECT-SYMBOLIC-BUDGET: {entries} entries exceeds {cap}"
            ),
            LdltError::FrontBudget { dimension, cap } => write!(
                f,
                "FS-SPARSE-DIRECT-FRONT-BUDGET: dimension {dimension} exceeds {cap}"
            ),
            LdltError::WorkLimit {
                stage,
                required,
                cap,
            } => write!(
                f,
                "FS-SPARSE-DIRECT-WORK-LIMIT: {stage} work {required} exceeds {cap}"
            ),
            LdltError::NotSquare { nrows, ncols } => {
                write!(f, "FS-SPARSE-DIRECT-NOT-SQUARE: {nrows}x{ncols} matrix")
            }
            LdltError::StructurallyAsymmetric { row, col } => write!(
                f,
                "FS-SPARSE-DIRECT-ASYMMETRIC-PATTERN: entry ({row},{col}) has no stored mirror"
            ),
            LdltError::NonFiniteEntry { row, col } => write!(
                f,
                "FS-SPARSE-DIRECT-NON-FINITE: entry ({row},{col}) is NaN or infinite"
            ),
            LdltError::PatternMismatch => write!(
                f,
                "FS-SPARSE-DIRECT-PATTERN-MISMATCH: matrix pattern differs from the analyzed one"
            ),
            LdltError::InvalidOptions { field } => {
                write!(f, "FS-SPARSE-DIRECT-INVALID-OPTIONS: {field}")
            }
            LdltError::FactorBudget {
                estimated_bytes,
                cap,
            } => write!(
                f,
                "FS-SPARSE-DIRECT-FACTOR-BUDGET: numeric payload {estimated_bytes} bytes exceeds cap {cap}"
            ),
            LdltError::PivotBreakdown {
                orig_col,
                permuted_col,
                best_abs,
                required,
                two_by_two_enabled,
            } => write!(
                f,
                "FS-SPARSE-DIRECT-PIVOT-BREAKDOWN: no acceptable pivot at original column \
                 {orig_col} (elimination position {permuted_col}); best |candidate| {best_abs:.3e} \
                 < required {required:.3e}; 2x2 pivots {}",
                if *two_by_two_enabled {
                    "enabled"
                } else {
                    "disabled"
                }
            ),
        }
    }
}

impl std::error::Error for LdltError {}

// ---------------------------------------------------------------------------
// AMD ordering
// ---------------------------------------------------------------------------

/// Approximate minimum degree ordering (Amestoy–Davis–Duff) on the symmetric
/// pattern of `a` (the pattern is symmetrized internally; values are
/// ignored). Returns `perm` with `perm[k]` = the original index eliminated
/// k-th. Deterministic: minimum approximate degree with smallest-index
/// tie-breaking.
///
/// v1 boundary: no supervariable (indistinguishable-node) merging and no
/// dense-row special case — both affect ordering quality and speed on some
/// graphs, never correctness. Panics on a non-square matrix (programmer
/// error; [`SymbolicLdlt::analyze`] refuses with a typed error first).
#[must_use]
#[allow(clippy::needless_range_loop)] // index-parallel arrays throughout
#[allow(clippy::too_many_lines)] // one quotient-graph elimination loop; splitting hides invariants
pub fn amd_order(a: &Csr) -> Vec<usize> {
    amd_order_controlled(
        a,
        &mut DirectWork::new(DirectLimits::UNLIMITED, &|| false, false),
    )
    .expect("unlimited AMD cannot exhaust its work allowance")
}

fn amd_order_controlled(a: &Csr, work: &mut DirectWork<'_>) -> Result<Vec<usize>, LdltError> {
    assert_eq!(a.nrows(), a.ncols(), "amd_order: matrix must be square");
    work.poll()?;
    work.symbolic(a.nrows().saturating_add(a.nnz()))?;
    let n = a.nrows();
    if n == 0 {
        return Ok(Vec::new());
    }
    // Symmetrized adjacency without the diagonal.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for r in 0..n {
        work.poll()?;
        let (cols, _) = a.row(r);
        work.charge(1 + cols.len().saturating_mul(usize::BITS as usize))?;
        for &c in cols {
            if c != r {
                adj[r].push(c);
            }
        }
    }
    for r in 0..n {
        work.poll()?;
        let (cols, _) = a.row(r);
        work.charge(1 + cols.len().saturating_mul(usize::BITS as usize))?;
        for &c in cols {
            if c != r && !a_contains(a, c, r) {
                adj[c].push(r);
            }
        }
    }
    for l in &mut adj {
        work.charge(DirectWork::sort_work(l.len()))?;
        l.sort_unstable();
        l.dedup();
    }

    // Quotient graph state. Element ids reuse the pivot variable's id.
    let mut elems_of: Vec<Vec<usize>> = vec![Vec::new(); n]; // elements adjacent to variable
    let mut elem_vars: Vec<Vec<usize>> = vec![Vec::new(); n]; // element -> boundary variables
    let mut elem_alive = vec![false; n];
    let mut var_alive = vec![true; n];
    let mut degree: Vec<usize> = adj.iter().map(Vec::len).collect();

    // Explicit work budgets retain the lazy queue's existing accounting.
    // Otherwise bound stale entries without changing the (degree, index) order.
    let compact_queue = !work.bounded();
    let heap_limit = n.saturating_mul(4);
    let mut heap: std::collections::BinaryHeap<core::cmp::Reverse<(usize, usize)>> =
        (0..n).map(|i| core::cmp::Reverse((degree[i], i))).collect();

    let mut perm = Vec::with_capacity(n);
    let mut marked = vec![usize::MAX; n]; // stamp array for Lp membership
    let mut w_stamp = vec![usize::MAX; n]; // stamp array for |Le \ Lp| counters
    let mut w_val = vec![0usize; n];

    let mut quotient_entries = a.nnz();
    for step in 0..n {
        work.poll()?;
        // Pop until a live entry whose recorded degree is current.
        let p = loop {
            work.charge(usize::BITS as usize)?;
            let core::cmp::Reverse((d, i)) = heap.pop().expect("amd: heap exhausted early");
            if var_alive[i] && degree[i] == d {
                break i;
            }
        };
        var_alive[p] = false;
        perm.push(p);

        // Lp = (adj[p] ∪ ⋃_{e ∈ E_p} Le) \ {p}, live variables only.
        work.charge(adj[p].len())?;
        let mut lp: Vec<usize> = adj[p].iter().copied().filter(|&v| var_alive[v]).collect();
        work.charge(elems_of[p].len())?;
        for &e in &elems_of[p] {
            if elem_alive[e] {
                work.charge(elem_vars[e].len())?;
                work.symbolic(
                    quotient_entries
                        .saturating_add(lp.len())
                        .saturating_add(elem_vars[e].len()),
                )?;
                lp.extend(
                    elem_vars[e]
                        .iter()
                        .copied()
                        .filter(|&v| var_alive[v] && v != p),
                );
            }
        }
        work.charge(DirectWork::sort_work(lp.len()))?;
        lp.sort_unstable();
        lp.dedup();
        work.charge(elems_of[p].len())?;
        for &e in &elems_of[p] {
            elem_alive[e] = false; // absorbed into the new element p
        }
        for &v in &lp {
            marked[v] = step;
        }

        // |Le \ Lp| for every live element touching Lp, via the classic
        // decrement pass (i ∈ E_e ∩ Lp ⇔ e ∈ E_i for i ∈ Lp).
        for &i in &lp {
            work.charge(elems_of[i].len())?;
            for &e in &elems_of[i] {
                if elem_alive[e] {
                    if w_stamp[e] != step {
                        w_stamp[e] = step;
                        work.charge(elem_vars[e].len())?;
                        w_val[e] = elem_vars[e].iter().filter(|&&v| var_alive[v]).count();
                    }
                    w_val[e] -= 1;
                }
            }
        }
        // Absorb elements entirely contained in Lp.
        for &i in &lp {
            work.charge(elems_of[i].len())?;
            for &e in &elems_of[i] {
                if elem_alive[e] && w_stamp[e] == step && w_val[e] == 0 {
                    elem_alive[e] = false;
                }
            }
        }

        let remaining = n - step - 1;
        for &i in &lp {
            // Prune variable adjacency: members of Lp now reach i through
            // element p; dead variables drop.
            work.charge(
                adj[i]
                    .len()
                    .saturating_add(2 * elems_of[i].len())
                    .saturating_add(usize::BITS as usize),
            )?;
            let old_len = adj[i].len() + elems_of[i].len();
            adj[i].retain(|&v| var_alive[v] && marked[v] != step);
            elems_of[i].retain(|&e| elem_alive[e]);
            quotient_entries = quotient_entries
                .saturating_sub(old_len)
                .saturating_add(adj[i].len())
                .saturating_add(elems_of[i].len())
                .saturating_add(1);
            work.symbolic(quotient_entries.saturating_add(lp.len()))?;
            elems_of[i].push(p);
            // Approximate external degree (ADD bound).
            let mut d = adj[i].len() + (lp.len() - 1);
            for &e in &elems_of[i] {
                if e != p && w_stamp[e] == step {
                    d += w_val[e];
                }
            }
            let d = d.min(remaining);
            // Every live variable already has a current record unless its degree changes.
            if !compact_queue || degree[i] != d {
                degree[i] = d;
                heap.push(core::cmp::Reverse((d, i)));
            }
        }
        if compact_queue && heap.len() > heap_limit {
            work.charge(n.saturating_mul(4))?;
            heap = (0..n)
                .filter(|&i| var_alive[i])
                .map(|i| core::cmp::Reverse((degree[i], i)))
                .collect();
        }
        quotient_entries = quotient_entries.saturating_add(lp.len());
        work.symbolic(quotient_entries)?;
        elem_vars[p] = lp;
        elem_alive[p] = true;
        quotient_entries = quotient_entries.saturating_sub(elems_of[p].len());
        elems_of[p].clear();
    }
    work.poll()?;
    Ok(perm)
}

fn a_contains(a: &Csr, r: usize, c: usize) -> bool {
    let (cols, _) = a.row(r);
    cols.binary_search(&c).is_ok()
}

// ---------------------------------------------------------------------------
// Symbolic analysis
// ---------------------------------------------------------------------------

const NONE: usize = usize::MAX;

#[derive(Debug, Clone)]
struct SnodeSym {
    /// First column (elimination order) of this supernode.
    col_start: usize,
    /// Number of columns.
    width: usize,
    /// Below-block row structure (elimination-order ids, ascending) — shared
    /// by every column of the supernode (exact-match certified).
    panel: Vec<usize>,
    /// Assembly-tree parent supernode, or `NONE`.
    parent: usize,
    /// Children supernodes (ascending).
    children: Vec<usize>,
}

/// Reusable symbolic factorization of a symmetric sparsity pattern:
/// permutation, elimination tree, supernode partition, and L structure.
/// One `analyze` serves every numeric [`SymbolicLdlt::factor`] with the
/// same pattern — the shift ladder (K − σᵢM) analyzes once and factors per
/// shift.
#[derive(Debug, Clone)]
pub struct SymbolicLdlt {
    n: usize,
    /// `perm[k]` = original index eliminated k-th (AMD ∘ etree postorder).
    perm: Vec<usize>,
    /// Inverse of `perm`.
    iperm: Vec<usize>,
    snodes: Vec<SnodeSym>,
    /// nnz(L) including the unit diagonal.
    nnz_l: usize,
    /// Exact pattern the analysis was computed for (mismatch guard).
    pat_row_ptr: Vec<usize>,
    pat_col_idx: Vec<usize>,
    /// Cached before any numeric call; budget refusal allocates no fronts.
    factor_bytes: usize,
}

impl SymbolicLdlt {
    /// Analyze the symmetric pattern of `a`: validate squareness and
    /// structural symmetry, order (AMD or natural), build the elimination
    /// tree and its postorder, compute per-column L structures, and certify
    /// fundamental supernodes by EXACT structure comparison.
    pub fn analyze(a: &Csr, ordering: DirectOrdering) -> Result<SymbolicLdlt, LdltError> {
        Self::analyze_with_coordinates(a, ordering, None)
    }

    /// Optional geometric coordinates affect ND only; AMD/Natural arithmetic
    /// and permutation construction are unchanged.
    pub fn analyze_with_coordinates(
        a: &Csr,
        ordering: DirectOrdering,
        coordinates: Option<&[[f64; 3]]>,
    ) -> Result<SymbolicLdlt, LdltError> {
        Self::analyze_controlled(
            a,
            ordering,
            coordinates,
            &mut DirectWork::new(DirectLimits::UNLIMITED, &|| false, false),
        )
    }

    /// Analyze with bounded fill, graph work and cooperative cancellation.
    /// AMD and natural ordering use the same native algorithms as `analyze`.
    /// Nested dissection is refused here until its owner supplies equivalent
    /// internal resource accounting; the legacy entry remains available.
    pub fn analyze_bounded(
        a: &Csr,
        ordering: DirectOrdering,
        limits: &DirectLimits,
        cancelled: &impl Fn() -> bool,
    ) -> Result<SymbolicLdlt, LdltError> {
        if matches!(ordering, DirectOrdering::NestedDissection(_)) {
            return Err(LdltError::InvalidOptions {
                field: "bounded analysis currently supports AMD or natural ordering",
            });
        }
        Self::analyze_controlled(
            a,
            ordering,
            None,
            &mut DirectWork::new(*limits, cancelled, false),
        )
    }

    fn analyze_controlled(
        a: &Csr,
        ordering: DirectOrdering,
        coordinates: Option<&[[f64; 3]]>,
        work: &mut DirectWork<'_>,
    ) -> Result<SymbolicLdlt, LdltError> {
        work.poll()?;
        work.symbolic(a.nrows().saturating_add(a.nnz()))?;
        work.charge(a.nrows().saturating_add(a.nnz()))?;
        if a.nrows() != a.ncols() {
            return Err(LdltError::NotSquare {
                nrows: a.nrows(),
                ncols: a.ncols(),
            });
        }
        let n = a.nrows();
        // Structural symmetry: every (r,c) needs its mirror.
        for r in 0..n {
            work.poll()?;
            let (cols, _) = a.row(r);
            work.charge(1 + cols.len().saturating_mul(usize::BITS as usize))?;
            for &c in cols {
                if !a_contains(a, c, r) {
                    return Err(LdltError::StructurallyAsymmetric { row: r, col: c });
                }
            }
        }
        let base_perm = match ordering {
            DirectOrdering::Natural => (0..n).collect::<Vec<usize>>(),
            DirectOrdering::Amd => amd_order_controlled(a, work)?,
            DirectOrdering::NestedDissection(opts) => {
                if work.bounded() {
                    return Err(LdltError::InvalidOptions {
                        field: "bounded analysis currently supports AMD or natural ordering",
                    });
                }
                crate::ordering_nd::nd_order_with_coordinates(a, &opts, coordinates)?.permutation
            }
        };
        let mut base_iperm = vec![0usize; n];
        for (k, &o) in base_perm.iter().enumerate() {
            base_iperm[o] = k;
        }
        // Lower-triangular adjacency in base elimination order.
        let ladj = build_lower_adj(a, &base_iperm, work)?;
        let parent0 = etree(&ladj, work)?;
        let post = postorder(&parent0, work)?;
        // Compose: final elimination order.
        let perm: Vec<usize> = post.iter().map(|&k| base_perm[k]).collect();
        let mut iperm = vec![0usize; n];
        for (k, &o) in perm.iter().enumerate() {
            iperm[o] = k;
        }
        let ladj = build_lower_adj(a, &iperm, work)?;
        let parent = etree(&ladj, work)?; // relabeled tree, recomputed for simplicity
        let colstruct = col_structs(&ladj, &parent, work)?;

        // Fundamental supernodes, certified by exact structure match:
        // col j may join col j+1's supernode iff struct(j) = {j+1} ∪ struct(j+1).
        let mut snodes: Vec<SnodeSym> = Vec::new();
        let mut snode_of = vec![NONE; n.max(1)];
        let mut j = 0usize;
        while j < n {
            work.poll()?;
            work.charge(1 + 2 * colstruct[j].len())?;
            let start = j;
            while j + 1 < n
                && parent[j] == j + 1
                && colstruct[j].len() == colstruct[j + 1].len() + 1
                && colstruct[j].first() == Some(&(j + 1))
                && colstruct[j][1..] == colstruct[j + 1][..]
            {
                j += 1;
                work.charge(1 + 2 * colstruct[j].len())?;
            }
            let width = j - start + 1;
            let panel: Vec<usize> = colstruct[start][width - 1..].to_vec();
            let id = snodes.len();
            for slot in &mut snode_of[start..=j] {
                *slot = id;
            }
            snodes.push(SnodeSym {
                col_start: start,
                width,
                panel,
                parent: NONE,
                children: Vec::new(),
            });
            j += 1;
        }
        for id in 0..snodes.len() {
            work.charge(1)?;
            let last = snodes[id].col_start + snodes[id].width - 1;
            let p = parent[last];
            if p != NONE {
                let ps = snode_of[p];
                snodes[id].parent = ps;
                snodes[ps].children.push(id);
            }
        }
        let nnz_l = n + colstruct.iter().map(Vec::len).sum::<usize>();
        work.charge(n.saturating_add(a.nnz()))?;
        let (pat_row_ptr, pat_col_idx) = pattern_of(a);
        let mut symbolic = SymbolicLdlt {
            n,
            perm,
            iperm,
            snodes,
            nnz_l,
            pat_row_ptr,
            pat_col_idx,
            factor_bytes: 0,
        };
        for front in &symbolic.snodes {
            work.front(front.width.saturating_add(front.panel.len()))?;
        }
        symbolic.factor_bytes = symbolic.compute_factor_bytes();
        work.poll()?;
        Ok(symbolic)
    }

    /// Dimension of the analyzed pattern.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// nnz(L) including the unit diagonal (a pure function of the pattern
    /// and ordering — available before any numeric work, so callers can
    /// budget memory).
    #[must_use]
    pub fn nnz_l(&self) -> usize {
        self.nnz_l
    }

    /// Number of supernodes.
    #[must_use]
    pub fn supernode_count(&self) -> usize {
        self.snodes.len()
    }

    /// The elimination permutation (`perm[k]` = original index eliminated
    /// k-th).
    #[must_use]
    pub fn permutation(&self) -> &[usize] {
        &self.perm
    }

    /// Retained symbolic payload, excluding allocator metadata/capacity slack.
    pub fn symbolic_bytes(&self) -> usize {
        let words = self.perm.len()
            + self.iperm.len()
            + self.pat_row_ptr.len()
            + self.pat_col_idx.len()
            + self
                .snodes
                .iter()
                .map(|s| s.panel.len() + s.children.len())
                .sum::<usize>();
        words
            .saturating_mul(core::mem::size_of::<usize>())
            .saturating_add(
                self.snodes
                    .len()
                    .saturating_mul(core::mem::size_of::<SnodeSym>()),
            )
    }

    fn numeric_base_bytes(&self) -> usize {
        self.n
            .saturating_mul(2 * core::mem::size_of::<usize>())
            // One leader for each nontrivial solve-permutation cycle; every
            // such cycle contains at least two variables. The numeric `pos`
            // scratch is reused to prepare these leaders after factorization.
            .saturating_add((self.n / 2).saturating_mul(core::mem::size_of::<usize>()))
            .saturating_add(
                (self.pat_row_ptr.len() + self.pat_col_idx.len())
                    .saturating_mul(core::mem::size_of::<usize>()),
            )
            .saturating_add(self.snodes.len().saturating_mul(
                core::mem::size_of::<SnodeNum>() + core::mem::size_of::<Option<Update>>(),
            ))
    }

    /// No-delay symbolic upper estimate of numeric payload. Pivot delays can
    /// widen fronts, so factor() additionally admits the actual dimensions.
    pub fn estimated_factor_bytes(&self) -> usize {
        self.factor_bytes
    }

    fn compute_factor_bytes(&self) -> usize {
        let mut stored = self.numeric_base_bytes();
        let mut live = 0usize;
        let mut peak = stored;
        let mut updates = vec![0usize; self.snodes.len()];
        for (sid, s) in self.snodes.iter().enumerate() {
            let m = s.width + s.panel.len();
            let next = m
                .saturating_mul(s.width)
                .saturating_mul(8)
                .saturating_add(m.saturating_mul(core::mem::size_of::<usize>()))
                .saturating_add(s.width.saturating_mul(core::mem::size_of::<DBlock>()));
            let update = packed_update_entries(s.panel.len())
                .saturating_mul(8)
                .saturating_add(s.panel.len().saturating_mul(core::mem::size_of::<usize>()));
            peak = peak.max(
                stored
                    .saturating_add(live)
                    .saturating_add(front_bytes(m, s.width))
                    .saturating_add(s.width.saturating_mul(core::mem::size_of::<DBlock>()))
                    .saturating_add(m.saturating_mul(80)),
            );
            for &child in &s.children {
                live = live.saturating_sub(updates[child]);
            }
            updates[sid] = update;
            live = live.saturating_add(update);
            stored = stored.saturating_add(next);
        }
        peak
    }

    /// No-delay, all-1x1 flop estimate in the numeric owner's counting units.
    /// This is a structural cost estimate, not measured numeric work.
    pub fn estimated_flops(&self) -> u64 {
        self.snodes.iter().fold(0u64, |sum, s| {
            let m = s.width + s.panel.len();
            (0..s.width).fold(sum, |sum, k| {
                sum.saturating_add(((m - k) as u64).saturating_mul((m - k) as u64))
            })
        })
    }

    /// Numeric multifrontal factorization of `a` (which must carry exactly
    /// the analyzed pattern) as P·A·Pᵀ = L·D·Lᵀ with unit-lower L and D of
    /// 1×1/2×2 blocks. Refuses (never perturbs) on pivot breakdown.
    #[allow(clippy::too_many_lines)] // one coherent numeric pipeline; splitting obscures the data flow
    pub fn factor(&self, a: &Csr, opts: &LdltOptions) -> Result<LdltFactor, LdltError> {
        self.factor_controlled(
            a,
            opts,
            &mut DirectWork::new(DirectLimits::UNLIMITED, &|| false, true),
        )
    }

    /// Factor with the existing native pivoting arithmetic under explicit
    /// frontal/work limits and cancellation. Memory is additionally bounded by
    /// `opts.max_factor_bytes`. No partial factor escapes an interrupted call.
    pub fn factor_bounded(
        &self,
        a: &Csr,
        opts: &LdltOptions,
        limits: &DirectLimits,
        cancelled: &impl Fn() -> bool,
    ) -> Result<LdltFactor, LdltError> {
        self.factor_controlled(a, opts, &mut DirectWork::new(*limits, cancelled, true))
    }

    #[allow(clippy::too_many_lines)]
    fn factor_controlled(
        &self,
        a: &Csr,
        opts: &LdltOptions,
        work: &mut DirectWork<'_>,
    ) -> Result<LdltFactor, LdltError> {
        work.poll()?;
        work.charge(a.nrows().saturating_add(a.nnz()).saturating_mul(2))?;
        let estimate = self.estimated_factor_bytes();
        admit_factor_bytes(estimate, opts.max_factor_bytes)?;
        // NaN thresholds fail the finiteness test, so both gates fail closed.
        if !opts.pivot_threshold.is_finite()
            || opts.pivot_threshold <= 0.0
            || opts.pivot_threshold > 0.5
        {
            return Err(LdltError::InvalidOptions {
                field: "pivot_threshold must be in (0, 0.5]",
            });
        }
        if !opts.zero_pivot_rel.is_finite() || opts.zero_pivot_rel <= 0.0 {
            return Err(LdltError::InvalidOptions {
                field: "zero_pivot_rel must be positive",
            });
        }
        let (rp, ci) = pattern_of(a);
        if rp != self.pat_row_ptr || ci != self.pat_col_idx {
            return Err(LdltError::PatternMismatch);
        }
        let n = self.n;
        let mut max_abs = 0.0f64;
        for r in 0..n {
            work.poll()?;
            let (cols, vals) = a.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                if !v.is_finite() {
                    return Err(LdltError::NonFiniteEntry { row: r, col: c });
                }
                max_abs = max_abs.max(v.abs());
            }
        }
        let zero_tol = opts.zero_pivot_rel * max_abs.max(f64::MIN_POSITIVE);

        let mut stats = FactorStats {
            n,
            nnz_a: a.nnz(),
            nnz_l: self.nnz_l,
            fill_ratio: if a.nnz() == 0 {
                1.0
            } else {
                self.nnz_l as f64 / a.nnz() as f64
            },
            flops: 0,
            peak_front_bytes: 0,
            supernodes: self.snodes.len(),
            pivots_1x1: 0,
            pivots_2x2: 0,
            pivots_delayed: 0,
            max_front_dim: 0,
            peak_factor_bytes: estimate,
        };
        let mut nnz_l_actual = 0usize;
        let mut inertia = Inertia {
            positive: 0,
            negative: 0,
        };
        let mut snodes_num: Vec<SnodeNum> = Vec::with_capacity(self.snodes.len());
        let mut updates: Vec<Option<Update>> = vec![None; self.snodes.len()];
        let mut live_update_bytes = 0usize;
        let mut live_update_payload_bytes = 0usize;
        let mut retained_factor_bytes = self.numeric_base_bytes();

        // Scratch var→local-position map, stamped and reset per supernode so
        // the factorization stays O(front work), not O(n · supernodes).
        let mut pos = vec![usize::MAX; n];

        for (sid, sym) in self.snodes.iter().enumerate() {
            work.poll()?;
            let w = sym.width;
            // DELAYED PIVOTS: fully-summed columns of this front are the
            // supernode's own block columns PLUS any columns a descendant
            // failed to pivot and passed upward inside its update matrix
            // (recognizable as update vars below `col_start` — every
            // non-delayed update row is a struct row, which is ≥ col_start).
            // A delayed column is fully summed here because its remaining
            // structure was contained in the child front, which the assembly
            // tree embeds in this one.
            let mut delayed: Vec<usize> = Vec::new();
            for &ch in &sym.children {
                if let Some(up) = updates[ch].as_ref() {
                    delayed.extend(up.vars.iter().copied().filter(|&v| v < sym.col_start));
                }
            }
            delayed.sort_unstable();
            let mut fs: Vec<usize> = delayed;
            fs.extend(sym.col_start..sym.col_start + w);
            let wf = fs.len();
            let m = wf + sym.panel.len();
            work.front(m)?;
            // Bound scatter/extend-add, pivot scans and Schur updates before
            // allocating this front. Two-pivot scans have an extra width factor.
            let width_work = if opts.allow_2x2 {
                wf.saturating_mul(wf)
            } else {
                wf
            };
            work.charge(
                m.saturating_mul(m)
                    .saturating_mul(width_work.saturating_add(1))
                    .saturating_mul(32),
            )?;
            // Actual dimensions include any pivots delayed by the children.
            let frontal_bytes = front_bytes(m, wf);
            let front_scratch_bytes = wf
                .saturating_mul(core::mem::size_of::<DBlock>())
                .saturating_add(m.saturating_mul(80));
            let numeric_base = retained_factor_bytes
                .saturating_add(frontal_bytes)
                .saturating_add(front_scratch_bytes);
            let required = numeric_base.saturating_add(live_update_payload_bytes);
            admit_factor_bytes(required, opts.max_factor_bytes)?;
            stats.peak_factor_bytes = stats.peak_factor_bytes.max(required);
            stats.max_front_dim = stats.max_front_dim.max(m);
            // Local layout: fully-summed columns first, then panel rows.
            let mut front_local: Vec<usize> = fs;
            front_local.extend(sym.panel.iter().copied());
            for (idx, &v) in front_local.iter().enumerate() {
                pos[v] = idx;
            }
            let mut f = NumericFront::new(m, wf);
            stats.peak_front_bytes = stats
                .peak_front_bytes
                .max(frontal_bytes.saturating_add(live_update_bytes));

            // Scatter original entries of the OWN block columns (values read
            // from the row of the eliminated column; the input contract is a
            // numerically symmetric matrix). Delayed columns are NOT
            // rescattered: their original entries already entered the
            // descendant front and travel here inside its update matrix.
            for j in sym.col_start..sym.col_start + w {
                work.poll()?;
                let c = pos[j];
                let orig = self.perm[j];
                let (cols, vals) = a.row(orig);
                for (&oc, &v) in cols.iter().zip(vals) {
                    let pi = self.iperm[oc];
                    if pi >= j {
                        let li = pos[pi];
                        assert!(
                            li != usize::MAX,
                            "symbolic invariant: neighbor outside front"
                        );
                        *f.entry_mut(li, c) += v;
                    }
                }
            }
            // Extend-add the children's Schur updates (delayed rows/columns
            // included — their labels are in this front by construction).
            for &ch in &sym.children {
                let up = updates[ch].take().expect("child update consumed twice");
                let bytes = up.coefficient_bytes();
                live_update_bytes -= bytes;
                live_update_payload_bytes -= bytes + up.vars.len() * core::mem::size_of::<usize>();
                let map: Vec<usize> = up
                    .vars
                    .iter()
                    .map(|&v| {
                        let li = pos[v];
                        assert!(
                            li != usize::MAX,
                            "assembly invariant: child var outside parent front"
                        );
                        li
                    })
                    .collect();
                up.add_to_front(&map, &mut f);
            }
            for &v in &front_local {
                pos[v] = usize::MAX;
            }

            // Factor the fully-summed block with restricted pivoting.
            let mut local2var = front_local;
            let mut dblocks: Vec<DBlock> = Vec::new();
            let mut k = 0usize;
            const PIVOT_BLOCK: usize = 32;
            while k < wf {
                // Only fully-summed columns in this block are examined for
                // pivots. Keep them current and apply the same rank-one
                // updates to the rest of the front in cache-sized tiles.
                if m >= 512 && wf - k >= 2 {
                    let start = k;
                    let end = (k + PIVOT_BLOCK).min(wf);
                    while k < end {
                        work.poll()?;
                        let d = f.pivots[k + k * m].abs();
                        if !(d > zero_tol
                            && d >= opts.pivot_threshold * gamma_of(&f.pivots, m, k, k))
                        {
                            break;
                        }
                        let d = f.single_pivot(k, end);
                        record_single_pivot(d, m - k, &mut inertia, &mut stats, &mut dblocks);
                        k += 1;
                    }
                    if k > start {
                        let (head, tail) = f.pivots.split_at_mut(end * m);
                        let pivots = &head[start * m..k * m];
                        for (group, columns) in tail.chunks_mut(PIVOT_BLOCK * m).enumerate() {
                            work.poll()?;
                            let count = columns.len() / m;
                            crate::fma::front_rank_block_dispatch::<false>(
                                columns,
                                pivots,
                                m,
                                start,
                                end + group * PIVOT_BLOCK,
                                count,
                            );
                        }
                        let mut panel = f.panel.as_mut_slice();
                        for first in (wf..m).step_by(PIVOT_BLOCK) {
                            work.poll()?;
                            let count = (m - first).min(PIVOT_BLOCK);
                            let (columns, rest) =
                                panel.split_at_mut(packed_run_entries(m - first, count));
                            panel = rest;
                            crate::fma::front_rank_block_dispatch::<true>(
                                columns, pivots, m, start, first, count,
                            );
                        }
                    }
                    if k == end {
                        continue;
                    }
                }

                work.poll()?;
                let choice = choose_pivot(&f.pivots, m, wf, k, opts, zero_tol);
                match choice {
                    PivotChoice::One(q) => {
                        if q != k {
                            swap_sym(&mut f.pivots, m, k, q);
                            local2var.swap(k, q);
                        }
                        let d = f.single_pivot(k, m);
                        record_single_pivot(d, m - k, &mut inertia, &mut stats, &mut dblocks);
                        k += 1;
                    }
                    PivotChoice::Two(pq, qq) => {
                        if pq != k {
                            swap_sym(&mut f.pivots, m, k, pq);
                            local2var.swap(k, pq);
                        }
                        // After the first swap, the partner may have moved.
                        let qq = if qq == k { pq } else { qq };
                        if qq != k + 1 {
                            swap_sym(&mut f.pivots, m, k + 1, qq);
                            local2var.swap(k + 1, qq);
                        }
                        let e11 = f.pivots[k + k * m];
                        let e21 = f.pivots[(k + 1) + k * m];
                        let e22 = f.pivots[(k + 1) + (k + 1) * m];
                        let det = e11 * e22 - e21 * e21;
                        if det < 0.0 {
                            inertia.positive += 1;
                            inertia.negative += 1;
                        } else if e11 + e22 > 0.0 {
                            inertia.positive += 2;
                        } else {
                            inertia.negative += 2;
                        }
                        stats.pivots_2x2 += 1;
                        dblocks.push(DBlock::Pair(e11, e21, e22));
                        let inv11 = e22 / det;
                        let inv21 = -e21 / det;
                        let inv22 = e11 / det;
                        let (head, trailing) = f.pivots.split_at_mut((k + 2) * m);
                        let (a, b) = head[k * m..].split_at_mut(m);
                        let acol = a[k + 2..].to_vec();
                        let bcol = b[k + 2..].to_vec();
                        for ((a, b), (&original_a, &original_b)) in a[k + 2..]
                            .iter_mut()
                            .zip(&mut b[k + 2..])
                            .zip(acol.iter().zip(&bcol))
                        {
                            *a = original_a.mul_add(inv11, original_b * inv21);
                            *b = original_a.mul_add(inv21, original_b * inv22);
                        }
                        let mut panel = f.panel.as_mut_slice();
                        for (jc, (&aj, &bj)) in (k + 2..m).zip(acol.iter().zip(&bcol)) {
                            let column = if jc < wf {
                                let offset = (jc - k - 2) * m;
                                &mut trailing[offset + jc..offset + m]
                            } else {
                                let (column, rest) = panel.split_at_mut(m - jc);
                                panel = rest;
                                column
                            };
                            for ((value, &a), &b) in column.iter_mut().zip(&a[jc..]).zip(&b[jc..]) {
                                *value -= a.mul_add(aj, b * bj);
                            }
                        }
                        stats.flops += 2 * ((m - k) as u64) * ((m - k) as u64);
                        // The intra-pair coupling lives in D, not L: the
                        // 2×2 block is eliminated jointly, so L's strict
                        // lower entry inside the pair is exactly zero.
                        a[k + 1] = 0.0;
                        k += 2;
                    }
                    PivotChoice::Fail { best_abs, required } => {
                        if sym.parent == NONE {
                            // No parent front exists to absorb the columns:
                            // the matrix is numerically singular (or beyond
                            // the threshold's reach). Refuse, never perturb.
                            return Err(LdltError::PivotBreakdown {
                                orig_col: self.perm[local2var[k]],
                                permuted_col: local2var[k],
                                best_abs,
                                required,
                                two_by_two_enabled: opts.allow_2x2,
                            });
                        }
                        // Delay every remaining fully-summed column to the
                        // parent front (no further mass can arrive in THIS
                        // front, so re-scanning here cannot succeed).
                        break;
                    }
                }
            }
            let k_elim = k;
            let delayed_here = wf - k_elim;
            stats.pivots_delayed += delayed_here;

            // Move the packed panel directly to the parent. Only delayed
            // pivot columns need a new packed prefix. Charge that prefix and
            // the compacted L separately while the original slab is live.
            let remaining = m - k_elim;
            let mut delayed = Vec::new();
            if delayed_here > 0 {
                let delayed_words = packed_run_entries(remaining, delayed_here);
                let compact_l_words = m.saturating_mul(k_elim);
                let required = numeric_base
                    .saturating_add(live_update_payload_bytes)
                    .saturating_add(
                        delayed_words
                            .saturating_add(compact_l_words)
                            .saturating_mul(8),
                    );
                admit_factor_bytes(required, opts.max_factor_bytes)?;
                stats.peak_factor_bytes = stats.peak_factor_bytes.max(required);
                stats.peak_front_bytes = stats.peak_front_bytes.max(
                    frontal_bytes
                        .saturating_add(live_update_bytes)
                        .saturating_add(delayed_words.saturating_mul(8)),
                );
                delayed = Vec::with_capacity(delayed_words);
                for c in k_elim..wf {
                    delayed.extend_from_slice(&f.pivots[c * m + c..(c + 1) * m]);
                }
                f.pivots = f.pivots[..compact_l_words].to_vec();
            }
            // The rectangular slab already stores the L multipliers.
            for c in 0..k_elim {
                f.pivots[c + c * m] = 1.0;
                nnz_l_actual += m - c;
            }
            debug_assert!(sym.parent != NONE || remaining == 0);
            if remaining > 0 {
                let update = Update {
                    vars: local2var[k_elim..].to_vec(),
                    delayed,
                    panel: f.panel,
                };
                let bytes = update.coefficient_bytes();
                live_update_bytes += bytes;
                live_update_payload_bytes += bytes + remaining * core::mem::size_of::<usize>();
                stats.peak_front_bytes = stats.peak_front_bytes.max(live_update_bytes);
                updates[sid] = Some(update);
            }
            snodes_num.push(SnodeNum {
                block_vars: local2var[..k_elim].to_vec(),
                panel_vars: local2var[k_elim..].to_vec(),
                l: f.pivots,
                d: dblocks,
            });
            retained_factor_bytes = retained_factor_bytes
                .saturating_add(m.saturating_mul(k_elim).saturating_mul(8))
                .saturating_add(m.saturating_mul(core::mem::size_of::<usize>()))
                .saturating_add(k_elim.saturating_mul(core::mem::size_of::<DBlock>()));
        }

        stats.nnz_l = nnz_l_actual;
        stats.fill_ratio = if a.nnz() == 0 {
            1.0
        } else {
            stats.nnz_l as f64 / a.nnz() as f64
        };
        // Retain only cycle leaders. Both directions of the permutation can
        // then be applied in place with one scalar temporary and no visited
        // array in the warm solve. Reuse the existing numeric position scratch.
        pos.fill(usize::MAX);
        let mut solve_cycles = Vec::with_capacity(n / 2);
        for start in 0..n {
            if pos[start] != usize::MAX || self.perm[start] == start {
                continue;
            }
            solve_cycles.push(start);
            let mut current = start;
            loop {
                pos[current] = start;
                current = self.perm[current];
                if current == start {
                    break;
                }
            }
        }
        work.poll()?;
        Ok(LdltFactor {
            n,
            perm: self.perm.clone(),
            solve_cycles,
            snodes: snodes_num,
            inertia,
            stats,
        })
    }
}

fn admit_factor_bytes(estimated_bytes: usize, cap: Option<usize>) -> Result<(), LdltError> {
    if let Some(cap) = cap {
        if estimated_bytes > cap {
            return Err(LdltError::FactorBudget {
                estimated_bytes,
                cap,
            });
        }
    }
    Ok(())
}

fn pattern_of(a: &Csr) -> (Vec<usize>, Vec<usize>) {
    let n = a.nrows();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(a.nnz());
    row_ptr.push(0);
    for r in 0..n {
        let (cols, _) = a.row(r);
        col_idx.extend_from_slice(cols);
        row_ptr.push(col_idx.len());
    }
    (row_ptr, col_idx)
}

/// Lower-triangular adjacency in elimination order: for permuted row `i`,
/// the sorted permuted neighbors `j < i`.
fn build_lower_adj(
    a: &Csr,
    iperm: &[usize],
    work: &mut DirectWork<'_>,
) -> Result<Vec<Vec<usize>>, LdltError> {
    let n = a.nrows();
    let mut ladj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for r in 0..n {
        work.poll()?;
        let (cols, _) = a.row(r);
        work.charge(1 + cols.len())?;
        let pi = iperm[r];
        for &c in cols {
            let pj = iperm[c];
            if pj < pi {
                ladj[pi].push(pj);
            }
        }
    }
    for l in &mut ladj {
        work.charge(DirectWork::sort_work(l.len()))?;
        l.sort_unstable();
    }
    Ok(ladj)
}

/// Elimination tree (Liu's algorithm with path compression).
fn etree(ladj: &[Vec<usize>], work: &mut DirectWork<'_>) -> Result<Vec<usize>, LdltError> {
    let n = ladj.len();
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];
    for (i, lower) in ladj.iter().enumerate() {
        work.poll()?;
        work.charge(1 + lower.len())?;
        for &j in lower {
            let mut t = j;
            while ancestor[t] != NONE && ancestor[t] != i {
                work.charge(1)?;
                let next = ancestor[t];
                ancestor[t] = i;
                t = next;
            }
            if ancestor[t] == NONE {
                ancestor[t] = i;
                parent[t] = i;
            }
        }
    }
    Ok(parent)
}

/// Iterative etree postorder with ascending-child determinism.
fn postorder(parent: &[usize], work: &mut DirectWork<'_>) -> Result<Vec<usize>, LdltError> {
    let n = parent.len();
    work.poll()?;
    work.charge(n.saturating_mul(4))?;
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roots = Vec::new();
    for j in 0..n {
        if parent[j] == NONE {
            roots.push(j);
        } else {
            children[parent[j]].push(j);
        }
    }
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for &r in &roots {
        stack.push((r, 0));
        while let Some(&(node, next)) = stack.last() {
            work.charge(1)?;
            if next < children[node].len() {
                stack.last_mut().expect("nonempty stack").1 += 1;
                stack.push((children[node][next], 0));
            } else {
                post.push(node);
                stack.pop();
            }
        }
    }
    Ok(post)
}

/// Per-column below-diagonal L structure via the row-wise etree traversal
/// (each row i is added to the structure of every column on the path from
/// its lower neighbors up to i). Rows arrive in ascending order, so each
/// structure vector is sorted.
fn col_structs(
    ladj: &[Vec<usize>],
    parent: &[usize],
    work: &mut DirectWork<'_>,
) -> Result<Vec<Vec<usize>>, LdltError> {
    let n = ladj.len();
    let mut cs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut stamp = vec![NONE; n];
    let mut entries = n;
    work.symbolic(entries)?;
    for i in 0..n {
        work.poll()?;
        work.charge(1 + ladj[i].len())?;
        stamp[i] = i;
        for &j in &ladj[i] {
            let mut t = j;
            while t != i && stamp[t] != i {
                work.charge(1)?;
                entries = entries.saturating_add(1);
                work.symbolic(entries)?;
                cs[t].push(i);
                stamp[t] = i;
                let p = parent[t];
                if p == NONE {
                    break;
                }
                t = p;
            }
        }
    }
    Ok(cs)
}

enum PivotChoice {
    One(usize),
    Two(usize, usize),
    Fail { best_abs: f64, required: f64 },
}

fn record_single_pivot(
    diagonal: f64,
    rows: usize,
    inertia: &mut Inertia,
    stats: &mut FactorStats,
    dblocks: &mut Vec<DBlock>,
) {
    if diagonal > 0.0 {
        inertia.positive += 1;
    } else {
        inertia.negative += 1;
    }
    stats.pivots_1x1 += 1;
    dblocks.push(DBlock::Single(diagonal));
    stats.flops += (rows as u64) * (rows as u64);
}

/// Largest off-diagonal magnitude of local column `c` among rows `k..m`.
fn gamma_of(f: &[f64], m: usize, k: usize, c: usize) -> f64 {
    let mut g = 0.0f64;
    for i in k..m {
        if i != c {
            g = g.max(front_entry(f, m, i, c).abs());
        }
    }
    g
}

/// Deterministic restricted pivot search inside the fully-summed block
/// `k..w` of an m×m front: first acceptable 1×1 (current column, then
/// ascending scan), else the lexicographically first acceptable 2×2 under
/// the Duff–Reid growth bound, else a typed failure report.
fn choose_pivot(
    f: &[f64],
    m: usize,
    w: usize,
    k: usize,
    opts: &LdltOptions,
    zero_tol: f64,
) -> PivotChoice {
    let u = opts.pivot_threshold;
    let mut best_abs = 0.0f64;
    let mut required = zero_tol;
    for q in k..w {
        let dq = f[q + q * m].abs();
        let gq = gamma_of(f, m, k, q);
        best_abs = best_abs.max(dq);
        required = required.max(u * gq).max(zero_tol);
        if dq > zero_tol && dq >= u * gq {
            return PivotChoice::One(q);
        }
    }
    if opts.allow_2x2 && w - k >= 2 {
        let det_tol = zero_tol * zero_tol;
        for p in k..w {
            for q in p + 1..w {
                let e11 = f[p + p * m];
                let e21 = f[q + p * m];
                let e22 = f[q + q * m];
                let det = e11 * e22 - e21 * e21;
                if det.abs() <= det_tol {
                    continue;
                }
                let gp = gamma_pair(f, m, k, p, q);
                let gq = gamma_pair(f, m, k, q, p);
                let g1 = e22.abs().mul_add(gp, e21.abs() * gq) / det.abs();
                let g2 = e21.abs().mul_add(gp, e11.abs() * gq) / det.abs();
                if g1.max(g2) <= 1.0 / u {
                    return PivotChoice::Two(p, q);
                }
            }
        }
    }
    PivotChoice::Fail { best_abs, required }
}

/// Largest magnitude in local column `c` among rows `k..m` excluding both
/// pivot-pair rows.
fn gamma_pair(f: &[f64], m: usize, k: usize, c: usize, other: usize) -> f64 {
    let mut g = 0.0f64;
    for i in k..m {
        if i != c && i != other {
            g = g.max(front_entry(f, m, i, c).abs());
        }
    }
    g
}

/// Read the stored lower-triangular entry for either orientation of a front coordinate.
#[inline]
fn front_entry(f: &[f64], stride: usize, row: usize, col: usize) -> f64 {
    f[row.max(col) + row.min(col) * stride]
}

/// Symmetrically swap two variables in the front's lower triangle.
fn swap_sym(f: &mut [f64], m: usize, a: usize, b: usize) {
    let (a, b) = (a.min(b), a.max(b));
    if a == b {
        return;
    }
    for r in 0..a {
        f.swap(a + r * m, b + r * m);
    }
    for r in a + 1..b {
        f.swap(r + a * m, b + r * m);
    }
    for r in b + 1..m {
        f.swap(r + a * m, r + b * m);
    }
    f.swap(a + a * m, b + b * m);
}

fn packed_update_entries(width: usize) -> usize {
    if width % 2 == 0 {
        (width / 2).saturating_mul(width.saturating_add(1))
    } else {
        width.saturating_mul(width / 2 + 1)
    }
}

fn packed_run_entries(rows: usize, columns: usize) -> usize {
    columns
        .saturating_mul(rows - columns)
        .saturating_add(packed_update_entries(columns))
}

fn front_bytes(width: usize, fully_summed: usize) -> usize {
    width
        .saturating_mul(fully_summed)
        .saturating_add(packed_update_entries(width - fully_summed))
        .saturating_mul(8)
}

struct NumericFront {
    width: usize,
    fully_summed: usize,
    // Fully-summed columns are rectangular to keep pivot operations and
    // the retained L layout unchanged.
    pivots: Vec<f64>,
    // The remaining lower triangle is built in its final child-update layout.
    panel: Vec<f64>,
}

impl NumericFront {
    fn new(width: usize, fully_summed: usize) -> Self {
        Self {
            width,
            fully_summed,
            pivots: vec![0.0; width * fully_summed],
            panel: vec![0.0; packed_update_entries(width - fully_summed)],
        }
    }

    #[inline]
    fn lower_column_mut(&mut self, col: usize) -> &mut [f64] {
        if col < self.fully_summed {
            &mut self.pivots[col * self.width + col..(col + 1) * self.width]
        } else {
            let rows = self.width - col;
            let start = self.panel.len() - packed_update_entries(rows);
            &mut self.panel[start..start + rows]
        }
    }

    #[inline]
    fn entry_mut(&mut self, row: usize, col: usize) -> &mut f64 {
        &mut self.lower_column_mut(row.min(col))[row.abs_diff(col)]
    }

    fn single_pivot(&mut self, pivot: usize, end: usize) -> f64 {
        let width = self.width;
        let end_pivot = end.min(self.fully_summed);
        let (head, tail) = self.pivots[..end_pivot * width].split_at_mut((pivot + 1) * width);
        let multipliers = &mut head[pivot * width..];
        let diagonal = multipliers[pivot];
        for value in &mut multipliers[pivot + 1..] {
            *value /= diagonal;
        }
        crate::fma::front_rank_one_dispatch::<false>(tail, multipliers, pivot + 1, diagonal);
        if end > self.fully_summed {
            crate::fma::front_rank_one_dispatch::<true>(
                &mut self.panel,
                multipliers,
                self.fully_summed,
                diagonal,
            );
        }
        diagonal
    }
}

#[derive(Debug, Clone)]
struct Update {
    vars: Vec<usize>,
    // Delayed fully-summed columns precede the original packed panel.
    delayed: Vec<f64>,
    panel: Vec<f64>,
}

impl Update {
    fn coefficient_bytes(&self) -> usize {
        (self.delayed.len() + self.panel.len()) * size_of::<f64>()
    }

    fn add_to_front(&self, map: &[usize], front: &mut NumericFront) {
        let ordered = map.is_sorted();
        // Keep bounded stack scratch for the long contiguous portions. Extra
        // runs fall through to the same indexed additions as short ones.
        let mut run_buffer = [(0, 0); 32];
        let mut runs = if ordered {
            contiguous_front_runs(map, &mut run_buffer)
        } else {
            &[]
        };
        let mut data = self.delayed.as_slice();
        for (child_col, &col) in map.iter().enumerate() {
            if data.is_empty() {
                data = &self.panel;
            }
            let (coefficients, rest) = data.split_at(map.len() - child_col);
            data = rest;
            let rows = &map[child_col..];
            if ordered {
                let target = front.lower_column_mut(col);
                while runs.first().is_some_and(|&(_, end)| end <= child_col) {
                    runs = &runs[1..];
                }
                let mut cursor = child_col;
                for &(start, end) in runs {
                    let start = start.max(child_col);
                    add_indexed_front_rows(
                        target,
                        col,
                        &map[cursor..start],
                        &coefficients[cursor - child_col..start - child_col],
                    );
                    let offset = map[start] - col;
                    for (entry, &value) in target[offset..offset + (end - start)]
                        .iter_mut()
                        .zip(&coefficients[start - child_col..end - child_col])
                    {
                        *entry += value;
                    }
                    cursor = end;
                }
                add_indexed_front_rows(
                    target,
                    col,
                    &map[cursor..],
                    &coefficients[cursor - child_col..],
                );
            } else {
                for (&row, &value) in rows.iter().zip(coefficients) {
                    // Delayed variables can change order in the parent.
                    *front.entry_mut(row, col) += value;
                }
            }
        }
    }
}

fn contiguous_front_runs<'a>(
    map: &[usize],
    buffer: &'a mut [(usize, usize); 32],
) -> &'a [(usize, usize)] {
    const MIN_CONTIGUOUS: usize = 16;
    if map.len() < MIN_CONTIGUOUS {
        return &[];
    }
    let mut start = 0;
    let mut count = 0;
    let gaps = map
        .windows(2)
        .enumerate()
        .filter_map(|(i, pair)| (pair[1] - pair[0] != 1).then_some(i + 1));
    for end in gaps.chain(core::iter::once(map.len())) {
        if end - start >= MIN_CONTIGUOUS {
            buffer[count] = (start, end);
            count += 1;
            if count == buffer.len() {
                break;
            }
        }
        start = end;
    }
    &buffer[..count]
}

#[inline]
fn add_indexed_front_rows(target: &mut [f64], col: usize, rows: &[usize], coefficients: &[f64]) {
    for (&row, &value) in rows.iter().zip(coefficients) {
        target[row - col] += value;
    }
}

#[derive(Debug, Clone, Copy)]
enum DBlock {
    Single(f64),
    Pair(f64, f64, f64), // (d11, d21, d22)
}

#[derive(Debug, Clone)]
struct SnodeNum {
    /// Block columns in PIVOT order (elimination-order ids).
    block_vars: Vec<usize>,
    /// Panel rows (elimination-order ids, ascending).
    panel_vars: Vec<usize>,
    /// Dense unit-diagonal trapezoid, col-major (block+panel) × width.
    l: Vec<f64>,
    /// D blocks in pivot order.
    d: Vec<DBlock>,
}

/// Numeric LDLᵀ factorization: P·A·Pᵀ = L·D·Lᵀ. Produced by
/// [`SymbolicLdlt::factor`]; serves any number of right-hand sides via
/// [`LdltFactor::solve`] and exposes the Sylvester [`Inertia`] that
/// spectrum-slicing certification consumes.
#[derive(Debug, Clone)]
pub struct LdltFactor {
    n: usize,
    perm: Vec<usize>,
    // Leaders of disjoint nontrivial cycles of `perm`, prepared once. The
    // factor-byte admission includes the reserved capacity of this vector.
    solve_cycles: Vec<usize>,
    snodes: Vec<SnodeNum>,
    inertia: Inertia,
    stats: FactorStats,
}

#[inline(always)]
fn update_rhs_columns<const COLUMNS: usize>(
    target: &mut [f64; COLUMNS],
    multiplier: f64,
    source: [f64; COLUMNS],
) {
    for (target, value) in target.iter_mut().zip(source) {
        *target = multiplier.mul_add(-value, *target);
    }
}

impl LdltFactor {
    /// Sylvester inertia of A (sign counts of D). `zero` is structurally
    /// absent: singular pivots refuse during factorization.
    #[must_use]
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    /// Work/memory/pivot accounting of the factorization.
    #[must_use]
    pub fn stats(&self) -> &FactorStats {
        &self.stats
    }

    /// Solve A·x = b. Panics on length mismatch (programmer error).
    #[must_use]
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        crate::fma::direct_solve_dispatch(self, b)
    }

    /// Solve A·x = b into caller-owned storage without allocating a solve
    /// buffer. Both slices use the original variable order. The immutable
    /// factor can be shared by independent callers with separate outputs.
    ///
    /// This uses the same pivots, fused reductions and diagonal arithmetic as
    /// [`Self::solve`]. Preparation stores permutation-cycle leaders once;
    /// numeric factor-byte admission includes their retained capacity.
    ///
    /// # Panics
    /// Either slice has a length different from the factored dimension.
    /// The original direct solve is synchronous; this entry adds no internal
    /// cancellation point or automatic time-step stability guarantee.
    pub fn solve_into(&self, b: &[f64], x: &mut [f64]) {
        assert_eq!(b.len(), self.n, "solve_into: rhs length must equal n");
        assert_eq!(x.len(), self.n, "solve_into: output length must equal n");
        x.copy_from_slice(b);
        self.solve_in_place(x);
    }

    /// Replace a right-hand side by its solution in the original variable
    /// order. No mutable factor cache, heap allocation or external workspace
    /// is needed, including for indefinite and delayed-pivot factors.
    ///
    /// # Panics
    /// `values` has a length different from the factored dimension.
    /// The solve remains synchronous, like [`Self::solve`].
    pub fn solve_in_place(&self, values: &mut [f64]) {
        crate::fma::direct_solve_in_place_dispatch(self, values);
    }

    /// Solve four independent right-hand sides in one traversal of the factor.
    /// Each array contains the four values for one original variable. All four
    /// results use the same arithmetic and reduction order as separate solves.
    ///
    /// # Panics
    /// The row count differs from the factored dimension.
    pub fn solve_four_in_place(&self, values: &mut [[f64; 4]]) {
        crate::fma::direct_solve_four_in_place_dispatch(self, values);
    }

    #[inline(always)]
    pub(crate) fn solve_in_place_body(&self, values: &mut [f64]) {
        self.solve_columns_in_place_body(values.as_chunks_mut::<1>().0);
    }

    // The gathered original solve below remains a separate parity oracle.
    // Direct updates preserve its block/panel reduction order: those variable
    // lists are disjoint within each front, including delayed pivots.
    #[inline(always)]
    pub(crate) fn solve_columns_in_place_body<const COLUMNS: usize>(
        &self,
        values: &mut [[f64; COLUMNS]],
    ) {
        assert_eq!(
            values.len(),
            self.n,
            "solve_in_place: rhs length must equal n"
        );
        // Gather P b by following each precomputed permutation cycle.
        for &start in &self.solve_cycles {
            let saved = values[start];
            let mut current = start;
            loop {
                let next = self.perm[current];
                if next == start {
                    values[current] = saved;
                    break;
                }
                values[current] = values[next];
                current = next;
            }
        }
        // Forward: the same L z = P b updates, directly in elimination order.
        for s in &self.snodes {
            let w = s.block_vars.len();
            let m = w + s.panel_vars.len();
            for k in 0..w {
                let vk = values[s.block_vars[k]];
                for i in k + 1..w {
                    let value = &mut values[s.block_vars[i]];
                    update_rhs_columns(value, s.l[i + k * m], vk);
                }
                for (i, &variable) in s.panel_vars.iter().enumerate() {
                    let value = &mut values[variable];
                    update_rhs_columns(value, s.l[w + i + k * m], vk);
                }
            }
        }
        // Diagonal: retain the original 1x1/2x2 pivot arithmetic verbatim.
        for s in &self.snodes {
            let mut k = 0usize;
            for block in &s.d {
                match *block {
                    DBlock::Single(d) => {
                        for value in &mut values[s.block_vars[k]] {
                            *value /= d;
                        }
                        k += 1;
                    }
                    DBlock::Pair(d11, d21, d22) => {
                        let det = d11 * d22 - d21 * d21;
                        let mut z1 = values[s.block_vars[k]];
                        let mut z2 = values[s.block_vars[k + 1]];
                        for (z1, z2) in z1.iter_mut().zip(&mut z2) {
                            let (first, second) = (*z1, *z2);
                            *z1 = (d22 * first - d21 * second) / det;
                            *z2 = (d11 * second - d21 * first) / det;
                        }
                        values[s.block_vars[k]] = z1;
                        values[s.block_vars[k + 1]] = z2;
                        k += 2;
                    }
                }
            }
        }
        // Backward: the same L^T x = w reductions, block rows before panels.
        for s in self.snodes.iter().rev() {
            let w = s.block_vars.len();
            let m = w + s.panel_vars.len();
            for k in (0..w).rev() {
                let mut acc = values[s.block_vars[k]];
                for i in k + 1..w {
                    update_rhs_columns(&mut acc, s.l[i + k * m], values[s.block_vars[i]]);
                }
                for (i, &variable) in s.panel_vars.iter().enumerate() {
                    update_rhs_columns(&mut acc, s.l[w + i + k * m], values[variable]);
                }
                values[s.block_vars[k]] = acc;
            }
        }
        // Scatter P^T x along the same cycles in the opposite direction.
        for &start in &self.solve_cycles {
            let mut saved = values[start];
            let mut current = start;
            loop {
                let next = self.perm[current];
                core::mem::swap(&mut saved, &mut values[next]);
                current = next;
                if current == start {
                    break;
                }
            }
        }
    }

    // Compile the identical fixed-order solve inside the existing FMA capsule.
    // No reassociation, pivot, gather/scatter or division changes.
    #[inline(always)]
    pub(crate) fn solve_body(&self, b: &[f64]) -> Vec<f64> {
        assert_eq!(b.len(), self.n, "solve: rhs length must equal n");
        // y indexed by elimination-order id.
        let mut y = vec![0.0f64; self.n];
        for (k, &o) in self.perm.iter().enumerate() {
            y[k] = b[o];
        }
        let mut v: Vec<f64> = Vec::with_capacity(self.stats.max_front_dim);
        // Forward: L z = P b.
        for s in &self.snodes {
            let w = s.block_vars.len();
            let m = w + s.panel_vars.len();
            v.clear();
            v.extend(s.block_vars.iter().map(|&i| y[i]));
            v.extend(s.panel_vars.iter().map(|&i| y[i]));
            for k in 0..w {
                let vk = v[k];
                let tail = k + 1;
                let coefficients = &s.l[k * m + tail..(k + 1) * m];
                for (vi, &coefficient) in v[tail..].iter_mut().zip(coefficients) {
                    *vi = coefficient.mul_add(-vk, *vi);
                }
            }
            for (k, &i) in s.block_vars.iter().enumerate() {
                y[i] = v[k];
            }
            for (k, &i) in s.panel_vars.iter().enumerate() {
                y[i] = v[w + k];
            }
        }
        // Diagonal: D w = z.
        for s in &self.snodes {
            let mut k = 0usize;
            for blk in &s.d {
                match *blk {
                    DBlock::Single(d) => {
                        y[s.block_vars[k]] /= d;
                        k += 1;
                    }
                    DBlock::Pair(d11, d21, d22) => {
                        let det = d11 * d22 - d21 * d21;
                        let z1 = y[s.block_vars[k]];
                        let z2 = y[s.block_vars[k + 1]];
                        y[s.block_vars[k]] = (d22 * z1 - d21 * z2) / det;
                        y[s.block_vars[k + 1]] = (d11 * z2 - d21 * z1) / det;
                        k += 2;
                    }
                }
            }
        }
        // Backward: Lᵀ x = w.
        for s in self.snodes.iter().rev() {
            let w = s.block_vars.len();
            let m = w + s.panel_vars.len();
            v.clear();
            v.extend(s.block_vars.iter().map(|&i| y[i]));
            v.extend(s.panel_vars.iter().map(|&i| y[i]));
            for k in (0..w).rev() {
                let mut acc = v[k];
                let tail = k + 1;
                let coefficients = &s.l[k * m + tail..(k + 1) * m];
                for (&vi, &coefficient) in v[tail..].iter().zip(coefficients) {
                    acc = coefficient.mul_add(-vi, acc);
                }
                v[k] = acc;
            }
            for (k, &i) in s.block_vars.iter().enumerate() {
                y[i] = v[k];
            }
        }
        // Un-permute.
        let mut x = vec![0.0f64; self.n];
        for (k, &o) in self.perm.iter().enumerate() {
            x[o] = y[k];
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocked_pivots_flush_before_a_two_by_two_pivot() {
        const N: usize = 513;
        let coupling = 1.0 / 8.0;
        let correction = coupling * coupling / 4.0;
        let mut entries = vec![correction; N * N];
        entries[0] = 4.0;
        for row in 1..N {
            entries[row] = coupling;
            entries[row * N] = coupling;
        }
        for row in (1..N).step_by(2) {
            entries[row * N + row + 1] += 1.0;
            entries[(row + 1) * N + row] += 1.0;
        }
        let rhs: Vec<_> = entries
            .chunks_exact(N)
            .map(|row| row.iter().sum())
            .collect();
        let matrix = Csr::from_parts(
            N,
            N,
            (0..=N).map(|row| row * N).collect(),
            (0..N).cycle().take(N * N).collect(),
            entries,
        );
        let symbolic = SymbolicLdlt::analyze(&matrix, DirectOrdering::Natural).unwrap();
        let factor = symbolic.factor(&matrix, &LdltOptions::default()).unwrap();
        assert_eq!(factor.stats().max_front_dim, N);
        assert_eq!(factor.stats().pivots_1x1, 1);
        assert_eq!(factor.stats().pivots_2x2, (N - 1) / 2);
        assert_eq!(factor.inertia().negative, (N - 1) / 2);
        assert!(factor.solve(&rhs).iter().all(|&value| value == 1.0));
    }

    #[test]
    fn packed_update_extends_contiguous_runs_with_gaps_and_bounded_scratch() {
        let mixed: Vec<_> = [0, 5]
            .into_iter()
            .chain(11..36)
            .chain(42..66)
            .chain([70])
            .collect();
        let more_than_buffer: Vec<_> = (0..33)
            .flat_map(|run| (run * 17)..(run * 17 + 16))
            .collect();
        for map in [mixed, more_than_buffer] {
            let width = map.last().unwrap() + 1;
            let coefficients: Vec<_> = (0..packed_update_entries(map.len()))
                .map(|index| (index as f64 - 89.0) * 0.25)
                .collect();
            let (delayed, panel) = coefficients.split_at(packed_run_entries(map.len(), 2));
            let update = Update {
                vars: (0..map.len()).collect(),
                delayed: delayed.to_vec(),
                panel: panel.to_vec(),
            };
            let mut actual = NumericFront::new(width, 3);
            let mut expected = NumericFront::new(width, 3);
            actual.pivots.fill(8.0);
            actual.panel.fill(-8.0);
            expected.pivots.fill(8.0);
            expected.panel.fill(-8.0);
            let positions = map
                .iter()
                .enumerate()
                .flat_map(|(index, &col)| map[index..].iter().map(move |&row| (row, col)));
            for ((row, col), &value) in positions.zip(&coefficients) {
                *expected.entry_mut(row, col) += value;
            }
            update.add_to_front(&map, &mut actual);
            let same_bits = |left: &[f64], right: &[f64]| {
                left.iter()
                    .map(|v| v.to_bits())
                    .eq(right.iter().map(|v| v.to_bits()))
            };
            assert!(same_bits(&actual.pivots, &expected.pivots));
            assert!(same_bits(&actual.panel, &expected.panel));
        }
    }

    #[test]
    fn packed_update_extends_into_a_reordered_lower_triangle() {
        let update = Update {
            vars: vec![0, 1, 2],
            delayed: vec![11.0, 12.0, 13.0],
            panel: vec![22.0, 23.0, 33.0],
        };
        let width = 5;
        let mut front = NumericFront::new(width, 2);
        front.pivots.fill(8.0);
        front.panel.fill(8.0);
        update.add_to_front(&[4, 1, 3], &mut front);
        let mut expected = NumericFront::new(width, 2);
        expected.pivots.fill(8.0);
        expected.panel.fill(8.0);
        for (row, col, value) in [
            (4, 4, 11.0),
            (4, 1, 12.0),
            (4, 3, 13.0),
            (1, 1, 22.0),
            (3, 1, 23.0),
            (3, 3, 33.0),
        ] {
            *expected.entry_mut(row, col) += value;
        }
        assert_eq!(front.pivots, expected.pivots);
        assert_eq!(front.panel, expected.panel);
    }
    use crate::Coo;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / (1u64 << 53) as f64 - 0.5
    }

    /// tridiag(-1, 2, -1): eigenvalues 2 − 2cos(kπ/(n+1)), k = 1..n.
    fn tridiag(n: usize) -> Csr {
        let mut coo = Coo::new(n, n);
        for i in 0..n {
            coo.push(i, i, 2.0);
            if i > 0 {
                coo.push(i, i - 1, -1.0);
            }
            if i + 1 < n {
                coo.push(i, i + 1, -1.0);
            }
        }
        coo.assemble()
    }

    fn shifted(a: &Csr, sigma: f64) -> Csr {
        let n = a.nrows();
        let mut coo = Coo::new(n, n);
        for r in 0..n {
            let (cols, vals) = a.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                coo.push(r, c, v);
            }
        }
        for i in 0..n {
            coo.push(i, i, -sigma);
        }
        coo.assemble()
    }

    /// Random sparse symmetric matrix with a stored diagonal.
    fn random_sym(n: usize, extra_per_row: usize, seed: u64) -> Csr {
        let mut s = seed;
        let mut coo = Coo::new(n, n);
        for i in 0..n {
            coo.push(i, i, 4.0 + lcg(&mut s));
        }
        for i in 0..n {
            for _ in 0..extra_per_row {
                let j = ((lcg(&mut s) + 0.5) * n as f64) as usize % n;
                if i != j {
                    let v = lcg(&mut s);
                    coo.push(i, j, v);
                    coo.push(j, i, v);
                }
            }
        }
        coo.assemble()
    }

    fn factor(a: &Csr, ordering: DirectOrdering, opts: &LdltOptions) -> LdltFactor {
        let sym = SymbolicLdlt::analyze(a, ordering).expect("analyze");
        sym.factor(a, opts).expect("factor")
    }

    fn max_abs(a: &Csr) -> f64 {
        let mut m = 0.0f64;
        for r in 0..a.nrows() {
            let (_, vals) = a.row(r);
            for &v in vals {
                m = m.max(v.abs());
            }
        }
        m
    }

    #[inline(never)]
    fn portable_solve(factor: &LdltFactor, rhs: &[f64]) -> Vec<f64> {
        factor.solve_body(rhs)
    }

    fn check_in_place(factor: &LdltFactor, rhs: &[f64], expected: &[f64]) {
        let mut in_place = rhs.to_vec();
        factor.solve_in_place(&mut in_place);
        let mut portable = rhs.to_vec();
        factor.solve_in_place_body(&mut portable);
        let mut output = vec![f64::NAN; rhs.len()];
        factor.solve_into(rhs, &mut output);
        for (name, actual) in [
            ("dispatched in-place", &in_place),
            ("portable in-place", &portable),
            ("caller output", &output),
        ] {
            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{name} changed the original direct-solve arithmetic"
            );
        }
        let columns: Vec<_> = rhs
            .iter()
            .zip(rhs.iter().rev())
            .map(|(&value, &reversed)| [value, -value, reversed * 0.5, -0.0])
            .collect();
        let mut batched = columns.clone();
        let mut portable_batched = columns.clone();
        factor.solve_four_in_place(&mut batched);
        factor.solve_columns_in_place_body(&mut portable_batched);
        for column in 0..4 {
            let column_rhs: Vec<_> = columns.iter().map(|row| row[column]).collect();
            let expected = factor.solve(&column_rhs);
            for (name, result) in [
                ("batched", &batched),
                ("portable batched", &portable_batched),
            ] {
                assert_eq!(
                    result
                        .iter()
                        .map(|x| x[column].to_bits())
                        .collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "{name} changed direct-solve arithmetic in column {column}"
                );
            }
        }
    }

    #[test]
    fn dispatched_solve_preserves_portable_bits_across_rhs_scales() {
        for ordering in [DirectOrdering::Natural, DirectOrdering::Amd] {
            let factor = factor(&tridiag(37), ordering, &LdltOptions::default());
            for scale in [0.0, -0.0, 1e-200, 1.0, -1e150] {
                let rhs: Vec<_> = (0..37)
                    .map(|i| scale * ((i * 37 % 101) as f64 / 50.0 - 1.0))
                    .collect();
                let dispatched = factor.solve(&rhs);
                let portable = portable_solve(&factor, &rhs);
                assert!(dispatched.iter().all(|v| v.is_finite()));
                assert_eq!(
                    dispatched.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    portable.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                check_in_place(&factor, &rhs, &dispatched);
            }
        }
    }

    /// Residual gate ‖A·x − b‖∞ ≤ tol·‖A‖·(‖x‖∞ + ‖b‖∞-ish).
    fn check_solve(a: &Csr, f: &LdltFactor, seed: u64, tol_scale: f64) {
        let n = a.nrows();
        let mut s = seed;
        let x_true: Vec<f64> = (0..n).map(|_| lcg(&mut s)).collect();
        let mut b = vec![0.0; n];
        a.spmv(&x_true, &mut b);
        let x = f.solve(&b);
        // Compile the same solve outside the target-feature capsule. Every
        // existing SPD/indefinite/delayed-pivot residual case also checks that
        // runtime dispatch preserves each output bit.
        let portable = portable_solve(f, &b);
        assert_eq!(
            x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            portable.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        check_in_place(f, &b, &x);
        let mut ax = vec![0.0; n];
        a.spmv(&x, &mut ax);
        let xin: f64 = x.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let tol = tol_scale * (n as f64) * f64::EPSILON * max_abs(a) * xin.max(1.0);
        for i in 0..n {
            assert!(
                (ax[i] - b[i]).abs() <= tol,
                "solve residual row {i}: {} vs tol {tol}",
                (ax[i] - b[i]).abs()
            );
        }
    }

    #[test]
    fn etree_matches_hand_example() {
        // Davis, Direct Methods, ch. 4 style: pattern chosen so the tree is
        // hand-checkable. Lower entries: (1,0),(2,1),(3,0),(3,2).
        let mut coo = Coo::new(4, 4);
        for i in 0..4 {
            coo.push(i, i, 4.0);
        }
        for (r, c) in [(1usize, 0usize), (2, 1), (3, 0), (3, 2)] {
            coo.push(r, c, -1.0);
            coo.push(c, r, -1.0);
        }
        let a = coo.assemble();
        let iperm: Vec<usize> = (0..4).collect();
        let mut work = DirectWork::new(DirectLimits::UNLIMITED, &|| false, false);
        let ladj = build_lower_adj(&a, &iperm, &mut work).unwrap();
        let parent = etree(&ladj, &mut work).unwrap();
        // col 0: first lower neighbor is row 1 → parent 1; col 1 → 2; col 2 → 3.
        assert_eq!(parent, vec![1, 2, 3, NONE]);
    }

    #[test]
    fn in_place_solve_handles_empty_and_disconnected_factors() {
        fn send_and_sync<T: Send + Sync>() {}
        send_and_sync::<LdltFactor>();
        let empty = Coo::new(0, 0).assemble();
        let empty_factor = factor(&empty, DirectOrdering::Natural, &LdltOptions::default());
        check_in_place(&empty_factor, &[], &[]);

        let mut coo = Coo::new(7, 7);
        for i in 0..7 {
            coo.push(i, i, (i + 2) as f64);
        }
        for (a, b) in [(0, 6), (6, 2), (1, 5)] {
            coo.push(a, b, -0.125);
            coo.push(b, a, -0.125);
        }
        let matrix = coo.assemble();
        for ordering in [DirectOrdering::Natural, DirectOrdering::Amd] {
            let factor = factor(&matrix, ordering, &LdltOptions::default());
            assert!(factor.solve_cycles.len() <= factor.n / 2);
            check_solve(&matrix, &factor, 93, 8.0);
        }
    }

    #[test]
    fn amd_is_a_permutation_on_assorted_graphs() {
        for a in [
            tridiag(17),
            random_sym(40, 3, 7),
            crate::tests::laplacian_2d(8),
        ] {
            let p = amd_order(&a);
            let n = a.nrows();
            let mut seen = vec![false; n];
            for &v in &p {
                assert!(v < n && !seen[v], "amd emitted a non-permutation");
                seen[v] = true;
            }
        }
    }

    #[test]
    fn amd_compaction_preserves_the_bounded_order() {
        let matrix = crate::tests::laplacian_2d(16);
        let bounded = DirectLimits {
            max_analysis_work: usize::MAX - 1,
            ..DirectLimits::UNLIMITED
        };
        let mut work = DirectWork::new(bounded, &|| false, false);
        let bounded_order = amd_order_controlled(&matrix, &mut work).unwrap();
        assert_eq!(amd_order(&matrix), bounded_order);
    }

    #[test]
    fn amd_beats_natural_ordering_on_the_arrow_matrix() {
        // Arrow pointing the WRONG way: dense first row/column. Natural
        // ordering eliminates column 0 first and fills completely; any
        // minimum-degree ordering eliminates the pendant nodes first and
        // keeps L linear in n.
        let n = 200;
        let mut coo = Coo::new(n, n);
        for i in 0..n {
            coo.push(i, i, 4.0);
        }
        for j in 1..n {
            coo.push(0, j, -1.0);
            coo.push(j, 0, -1.0);
        }
        let a = coo.assemble();
        let nat = SymbolicLdlt::analyze(&a, DirectOrdering::Natural).unwrap();
        let amd = SymbolicLdlt::analyze(&a, DirectOrdering::Amd).unwrap();
        assert!(
            nat.nnz_l() > n * (n - 1) / 4,
            "natural ordering should fill catastrophically (got {})",
            nat.nnz_l()
        );
        assert!(
            amd.nnz_l() < 4 * n,
            "amd must keep the arrow sparse (got {})",
            amd.nnz_l()
        );
        println!(
            "{{\"suite\":\"fs-sparse-direct\",\"case\":\"amd-vs-natural-arrow\",\"nnz_l_natural\":{},\"nnz_l_amd\":{},\"verdict\":\"pass\"}}",
            nat.nnz_l(),
            amd.nnz_l()
        );
    }

    #[test]
    fn spd_tridiagonal_solve_and_inertia() {
        let n = 50;
        let a = tridiag(n);
        let f = factor(&a, DirectOrdering::Amd, &LdltOptions::default());
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: n,
                negative: 0
            }
        );
        assert_eq!(f.stats().pivots_2x2, 0, "SPD must factor with 1x1 pivots");
        check_solve(&a, &f, 11, 8.0);
    }

    #[test]
    fn zero_diagonal_indefinite_needs_the_2x2_path() {
        // [[0,1],[1,0]] — eigenvalues ±1; no 1×1 pivot exists.
        let mut coo = Coo::new(2, 2);
        coo.push(0, 1, 1.0);
        coo.push(1, 0, 1.0);
        let a = coo.assemble();
        let f = factor(&a, DirectOrdering::Natural, &LdltOptions::default());
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: 1,
                negative: 1
            }
        );
        assert_eq!(f.stats().pivots_2x2, 1);
        check_solve(&a, &f, 3, 8.0);

        // MUTATION CONTROL: with 2×2 pivots disabled, the same matrix must
        // REFUSE with the named breakdown — proving the 2×2 path is
        // load-bearing, not decorative.
        let sym = SymbolicLdlt::analyze(&a, DirectOrdering::Natural).unwrap();
        let opts = LdltOptions {
            allow_2x2: false,
            ..LdltOptions::default()
        };
        let err = sym.factor(&a, &opts).unwrap_err();
        assert!(
            matches!(err, LdltError::PivotBreakdown { .. }),
            "expected pivot breakdown, got {err}"
        );
        assert!(err.to_string().contains("FS-SPARSE-DIRECT-PIVOT-BREAKDOWN"));
    }

    #[test]
    fn embedded_2x2_pivot_updates_the_trailing_front() {
        let rows = [
            [0.0, 4.0, 0.5, 0.25],
            [4.0, 0.0, 0.125, -0.5],
            [0.5, 0.125, 0.0, 2.0],
            [0.25, -0.5, 2.0, 0.0],
        ];
        let mut coo = Coo::new(4, 4);
        for (row, entries) in rows.iter().enumerate() {
            for (col, &entry) in entries.iter().enumerate() {
                coo.push(row, col, entry);
            }
        }
        let a = coo.assemble();
        let f = factor(&a, DirectOrdering::Natural, &LdltOptions::default());
        assert_eq!(f.stats().pivots_2x2, 1);
        assert_eq!(f.stats().pivots_1x1, 2);
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: 2,
                negative: 2,
            }
        );
        check_solve(&a, &f, 11, 16.0);
    }

    #[test]
    fn saddle_point_kkt_inertia() {
        // [[A, Bᵀ],[B, 0]] with A = 2·I₃ SPD, B = [[1,0,0],[0,1,0]] full
        // row rank → inertia (3, 2) by the standard KKT result.
        let mut coo = Coo::new(5, 5);
        for i in 0..3 {
            coo.push(i, i, 2.0);
        }
        for (bi, &c) in [0usize, 1usize].iter().enumerate() {
            coo.push(3 + bi, c, 1.0);
            coo.push(c, 3 + bi, 1.0);
        }
        let a = coo.assemble();
        let f = factor(&a, DirectOrdering::Amd, &LdltOptions::default());
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: 3,
                negative: 2
            }
        );
        check_solve(&a, &f, 5, 8.0);
    }

    #[test]
    fn inertia_certifies_analytic_eigenvalue_counts_across_shifts() {
        // THE spectrum-slicing seed property: for K = tridiag(-1,2,-1) the
        // eigenvalues are λ_k = 2 − 2cos(kπ/(n+1)), so the inertia of
        // K − σI must equal the analytic counts on both sides of σ.
        let n = 60;
        let k_mat = tridiag(n);
        let sym = SymbolicLdlt::analyze(&k_mat, DirectOrdering::Amd).unwrap();
        for sigma in [0.1, 0.5, 1.0, 2.0, 3.7] {
            let a = shifted(&k_mat, sigma);
            let f = sym.factor(&a, &LdltOptions::default()).expect("factor");
            let below = (1..=n)
                .filter(|&k| {
                    2.0 - 2.0 * (k as f64 * std::f64::consts::PI / (n as f64 + 1.0)).cos() < sigma
                })
                .count();
            assert_eq!(
                f.inertia(),
                Inertia {
                    positive: n - below,
                    negative: below
                },
                "inertia mismatch at sigma={sigma}"
            );
        }
        println!(
            "{{\"suite\":\"fs-sparse-direct\",\"case\":\"inertia-vs-analytic\",\"shifts\":5,\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn reconstruction_and_solve_on_random_symmetric_matrices() {
        for (n, extra, seed) in [(12usize, 2usize, 1u64), (40, 3, 2), (80, 5, 3)] {
            let a = random_sym(n, extra, seed);
            let f = factor(&a, DirectOrdering::Amd, &LdltOptions::default());
            assert_eq!(f.inertia().positive + f.inertia().negative, n);
            check_solve(&a, &f, seed ^ 0xABCD, 64.0);
        }
    }

    #[test]
    fn indefinite_random_matrices_solve_within_gate() {
        // Indefinite: flip diagonal signs on alternating rows.
        for (n, seed) in [(30usize, 21u64), (70, 22)] {
            let base = random_sym(n, 3, seed);
            let mut coo = Coo::new(n, n);
            for r in 0..n {
                let (cols, vals) = base.row(r);
                for (&c, &v) in cols.iter().zip(vals) {
                    if r == c && r % 2 == 1 {
                        coo.push(r, c, -v);
                    } else {
                        coo.push(r, c, v);
                    }
                }
            }
            let a = coo.assemble();
            let f = factor(&a, DirectOrdering::Amd, &LdltOptions::default());
            assert!(f.inertia().negative >= n / 4, "should be indefinite");
            check_solve(&a, &f, seed ^ 0x77, 64.0);
        }
    }

    #[test]
    fn factorization_is_bitwise_deterministic() {
        let a = random_sym(60, 4, 0xDE7);
        let sym = SymbolicLdlt::analyze(&a, DirectOrdering::Amd).unwrap();
        let f1 = sym.factor(&a, &LdltOptions::default()).unwrap();
        let f2 = sym.factor(&a, &LdltOptions::default()).unwrap();
        assert_eq!(f1.perm, f2.perm);
        for (s1, s2) in f1.snodes.iter().zip(&f2.snodes) {
            assert_eq!(s1.block_vars, s2.block_vars);
            assert!(
                s1.l.iter()
                    .zip(&s2.l)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "L values must be bitwise identical"
            );
        }
        let b: Vec<f64> = (0..60).map(|i| f64::from(i) - 30.0).collect();
        let x1 = f1.solve(&b);
        let x2 = f2.solve(&b);
        assert!(x1.iter().zip(&x2).all(|(a, b)| a.to_bits() == b.to_bits()));
        println!(
            "{{\"suite\":\"fs-sparse-direct\",\"case\":\"bitwise-determinism\",\"verdict\":\"pass\"}}"
        );
    }

    #[test]
    fn symbolic_reuse_rejects_pattern_mismatch() {
        let a = tridiag(10);
        let sym = SymbolicLdlt::analyze(&a, DirectOrdering::Amd).unwrap();
        // Same pattern, different values (a shift) → accepted.
        let shifted_a = shifted(&a, 0.25);
        assert!(sym.factor(&shifted_a, &LdltOptions::default()).is_ok());
        // Different pattern → typed refusal.
        let b = tridiag(11);
        assert_eq!(
            sym.factor(&b, &LdltOptions::default()).unwrap_err(),
            LdltError::PatternMismatch
        );
    }

    #[test]
    fn named_refusals_fire() {
        // Not square.
        let mut coo = Coo::new(2, 3);
        coo.push(0, 0, 1.0);
        let rect = coo.assemble();
        assert!(matches!(
            SymbolicLdlt::analyze(&rect, DirectOrdering::Amd),
            Err(LdltError::NotSquare { nrows: 2, ncols: 3 })
        ));
        // Structurally asymmetric.
        let mut coo = Coo::new(2, 2);
        coo.push(0, 0, 1.0);
        coo.push(1, 1, 1.0);
        coo.push(0, 1, 1.0);
        let asym = coo.assemble();
        assert!(matches!(
            SymbolicLdlt::analyze(&asym, DirectOrdering::Amd),
            Err(LdltError::StructurallyAsymmetric { row: 0, col: 1 })
        ));
        // Non-finite entry.
        let mut coo = Coo::new(2, 2);
        coo.push(0, 0, 1.0);
        coo.push(1, 1, f64::NAN);
        let nan = coo.assemble();
        let sym = SymbolicLdlt::analyze(&nan, DirectOrdering::Amd).unwrap();
        assert!(matches!(
            sym.factor(&nan, &LdltOptions::default()),
            Err(LdltError::NonFiniteEntry { row: 1, col: 1 })
        ));
        // Numerically singular (an exactly zero matrix with stored pattern).
        let mut coo = Coo::new(3, 3);
        for i in 0..3 {
            coo.push(i, i, 0.0);
        }
        let zero = coo.assemble();
        let sym = SymbolicLdlt::analyze(&zero, DirectOrdering::Amd).unwrap();
        assert!(matches!(
            sym.factor(&zero, &LdltOptions::default()),
            Err(LdltError::PivotBreakdown { .. })
        ));
        // Invalid options.
        let a = tridiag(3);
        let sym = SymbolicLdlt::analyze(&a, DirectOrdering::Amd).unwrap();
        let bad = LdltOptions {
            pivot_threshold: 0.9,
            ..LdltOptions::default()
        };
        assert!(matches!(
            sym.factor(&a, &bad),
            Err(LdltError::InvalidOptions { .. })
        ));
    }

    #[test]
    fn empty_and_singleton_matrices() {
        let empty = Coo::new(0, 0).assemble();
        let f = factor(&empty, DirectOrdering::Amd, &LdltOptions::default());
        assert_eq!(f.solve(&[]), Vec::<f64>::new());
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: 0,
                negative: 0
            }
        );

        let mut coo = Coo::new(1, 1);
        coo.push(0, 0, -3.0);
        let one = coo.assemble();
        let f = factor(&one, DirectOrdering::Natural, &LdltOptions::default());
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: 0,
                negative: 1
            }
        );
        let x = f.solve(&[6.0]);
        assert!((x[0] + 2.0).abs() < 1e-15);
    }

    #[test]
    fn grid_laplacian_factors_under_both_orderings_with_fill_recorded() {
        let a = crate::tests::laplacian_2d(16); // 256 unknowns
        let nat = SymbolicLdlt::analyze(&a, DirectOrdering::Natural).unwrap();
        let amd = SymbolicLdlt::analyze(&a, DirectOrdering::Amd).unwrap();
        let f = amd.factor(&a, &LdltOptions::default()).unwrap();
        assert_eq!(f.inertia().negative, 0, "grid Laplacian is SPD");
        check_solve(&a, &f, 31, 64.0);
        println!(
            "{{\"suite\":\"fs-sparse-direct\",\"case\":\"grid-fill\",\"n\":256,\"nnz_l_natural\":{},\"nnz_l_amd\":{},\"supernodes\":{},\"max_front\":{},\"verdict\":\"pass\"}}",
            nat.nnz_l(),
            amd.nnz_l(),
            f.stats().supernodes,
            f.stats().max_front_dim
        );
    }
}
