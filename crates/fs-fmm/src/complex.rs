//! Complex extension of the uniform-depth Chebyshev FMM. The original real
//! engine is reused only for topology/admission; its arithmetic is unchanged.

use core::ops::ControlFlow;
use std::collections::BTreeMap;
use std::sync::OnceLock;

use fs_exec::{
    CancelGate, Cancelled, Cx, ParkedTilePool, PoolConfig, TileKernel, TilePlan, TilePool,
};
use fs_math::{c64::C64, det};

use crate::{
    CellKey, Fmm, FmmError, Laplace3d, MAX_COEFFICIENT_SLOTS, MAX_DIRECT_POINTS,
    MAX_INTERPOLATION_ORDER, MAX_TRANSLATION_WORK, MIN_INTERPOLATION_ORDER, point_leaves,
};

/// Registered capsule: the M2L dot body recompiled with AVX2 on x86-64 CPUs
/// that have it.
mod avx2;
pub mod directional;
mod kernels;
pub use kernels::{
    ComplexKernel, HelmholtzAdjointDouble, HelmholtzDouble, HelmholtzGradient,
    HelmholtzHypersingular, HelmholtzSingle,
};

#[cfg(test)]
mod tests;

/// Non-directional qualification domain, with D the padded root-box side.
/// Higher kD must use the directional successor, not a silently fixed order.
pub const MAX_BB_HELMHOLTZ_KD: f64 = 10.0;
/// Same byte budget as the real path: each C64 occupies two f64 slots.
pub const MAX_COMPLEX_COEFFICIENT_SLOTS: usize = MAX_COEFFICIENT_SLOTS / 2;
const DIRECTIONAL_ROUTE: &str = "M2.5-W5b";

/// Caller-declared W5a resource ceilings. The plain constructors use
/// [`ComplexBudget::V1`]; the `_within` constructors take one explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComplexBudget {
    /// Counted M2L channel multiply-adds in one pass. Passes poll no
    /// cancellation, so this also bounds one uncancellable pass.
    pub max_translation_work: usize,
    /// Peak complex coefficients of one operator, in C64 units: both passes,
    /// transient cell buffers and declared worker rows. Like the work
    /// ceiling, it changes no bits.
    pub max_coefficient_slots: usize,
}
impl ComplexBudget {
    /// The v1 ceilings, [`MAX_TRANSLATION_WORK`] and
    /// [`MAX_COMPLEX_COEFFICIENT_SLOTS`].
    pub const V1: Self = Self {
        max_translation_work: MAX_TRANSLATION_WORK,
        max_coefficient_slots: MAX_COMPLEX_COEFFICIENT_SLOTS,
    };
}

/// Conservative order recommendation within the battery's kD<=10, tol>=1e-6
/// domain. It is not a relative-error certificate for arbitrary cancelling
/// charges. Explicit lower orders are available for convergence measurements.
pub fn helmholtz_order_for(kd: f64, tol: f64) -> Result<usize, FmmError> {
    if !kd.is_finite() || kd < 0.0 || !tol.is_finite() || tol <= 0.0 || tol >= 1.0 {
        return Err(FmmError::ComplexRequest {
            reason: "order selection requires finite kD >= 0 and 0 < tolerance < 1",
        });
    }
    if kd > MAX_BB_HELMHOLTZ_KD || tol < 1.0e-6 {
        return Err(FmmError::HelmholtzRegime {
            kd,
            tolerance: Some(tol),
            route: DIRECTIONAL_ROUTE,
        });
    }
    Ok(MAX_INTERPOLATION_ORDER)
}

enum Operator<'k> {
    Scalar(&'k dyn ComplexKernel),
    // The single layer held by value, so an engine borrows no kernel; it
    // evaluates through the same ComplexKernel::eval as Scalar.
    Single(HelmholtzSingle),
    // Two diagonal radial channels retain (x_axis-y_axis) exactly, instead
    // of spending one interpolation degree on this vanishing linear factor.
    Gradient(HelmholtzGradient),
    Double(HelmholtzDouble),
    Adjoint(HelmholtzAdjointDouble),
    Mixed(HelmholtzHypersingular),
}

impl Operator<'_> {
    fn dimensions(&self) -> (usize, usize) {
        match self {
            Self::Scalar(_) | Self::Single(_) => (1, 1),
            Self::Gradient(_) => (2, 2),
            Self::Double(_) => (3, 1),
            Self::Adjoint(_) => (1, 3),
            Self::Mixed(_) => (3, 3),
        }
    }

    fn wavenumber(&self) -> Option<f64> {
        match self {
            Self::Scalar(k) => k.wavenumber(),
            Self::Single(k) => k.wavenumber(),
            Self::Gradient(k) => Some(k.k),
            Self::Double(k) => Some(k.k),
            Self::Adjoint(k) => Some(k.k),
            Self::Mixed(k) => Some(k.k),
        }
    }

    // Row-major [target component][source component]. Normals are deliberately
    // absent: source normals weight P2M charges; target normals contract L2P.
    fn block(&self, x: [f64; 3], y: [f64; 3]) -> [C64; 9] {
        let mut block = [C64::ZERO; 9];
        if let Self::Scalar(k) = self {
            block[0] = k.eval(x, y);
            return block;
        }
        if let Self::Single(k) = self {
            block[0] = k.eval(x, y);
            return block;
        }
        let Some(v) = kernels::radial(self.wavenumber().expect("Helmholtz operator"), x, y) else {
            return block;
        };
        match self {
            Self::Gradient(_) => {
                let radial = v.gp.scale(v.inv_r);
                block[0] = radial;
                block[3] = radial;
            }
            Self::Double(_) => {
                for (a, slot) in block[..3].iter_mut().enumerate() {
                    *slot = v.gp.scale(-v.unit[a]);
                }
            }
            Self::Adjoint(_) => {
                for (a, slot) in block[..3].iter_mut().enumerate() {
                    *slot = v.gp.scale(v.unit[a]);
                }
            }
            Self::Mixed(_) => {
                let radial = v.gpp - v.gp.scale(v.inv_r);
                for a in 0..3 {
                    for b in 0..3 {
                        block[3 * a + b] = -radial.scale(v.unit[a] * v.unit[b]);
                        if a == b {
                            block[3 * a + b] = block[3 * a + b] - v.gp.scale(v.inv_r);
                        }
                    }
                }
            }
            Self::Scalar(_) | Self::Single(_) => unreachable!("handled above"),
        }
        block
    }
}

/// Immutable integer-indexed octree traversal layout built once per
/// non-directional [`FmmC64`]. Eliminates per-matvec `BTreeMap` lookups and
/// per-pass metadata reconstruction while preserving exact serial cell,
/// child, neighbor, and translation-group order.
struct TreeLayout {
    keys: Vec<CellKey>,
    levels: Vec<(usize, usize)>,
    children: Vec<Vec<usize>>,
    parent: Vec<usize>,
    is_leaf: Vec<bool>,
    points: Vec<Vec<usize>>,
    group_pairs: Vec<Vec<(usize, usize)>>,
    group_rep: Vec<(CellKey, CellKey)>,
    leaves: Vec<usize>,
    leaf_neighbors: Vec<Vec<usize>>,
    leaf_near_offsets: Vec<usize>,
}

impl TreeLayout {
    fn build(
        geometry: &Fmm<'static>,
        interactions: &[(CellKey, CellKey)],
        translations: &[Vec<usize>],
    ) -> Self {
        let keys: Vec<CellKey> = geometry.cells.keys().copied().collect();
        let cells: Vec<&crate::Cell> = geometry.cells.values().collect();
        let index: BTreeMap<CellKey, usize> =
            keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let mut levels: Vec<(usize, usize)> = Vec::new();
        for (i, key) in keys.iter().enumerate() {
            if levels
                .last()
                .is_some_and(|r: &(usize, usize)| keys[r.0].0 == key.0)
            {
                levels.last_mut().expect("nonempty").1 = i + 1;
            } else {
                levels.push((i, i + 1));
            }
        }
        let mut children = Vec::with_capacity(keys.len());
        let mut parent = Vec::with_capacity(keys.len());
        let mut is_leaf = Vec::with_capacity(keys.len());
        let mut points = Vec::with_capacity(keys.len());
        for (&key, &cell) in keys.iter().zip(&cells) {
            is_leaf.push(cell.leaf);
            points.push(cell.points.clone());
            if key.0 > 0 {
                let pkey = (key.0 - 1, key.1 >> 1, key.2 >> 1, key.3 >> 1);
                parent.push(index[&pkey]);
            } else {
                parent.push(0);
            }
            let mut ch = Vec::new();
            if !cell.leaf {
                for di in 0..2 {
                    for dj in 0..2 {
                        for dk in 0..2 {
                            let child = (key.0 + 1, 2 * key.1 + di, 2 * key.2 + dj, 2 * key.3 + dk);
                            if let Some(&c) = index.get(&child) {
                                ch.push(c);
                            }
                        }
                    }
                }
            }
            children.push(ch);
        }
        let mut group_pairs = Vec::with_capacity(translations.len());
        let mut group_rep = Vec::with_capacity(translations.len());
        for group in translations {
            group_rep.push(interactions[group[0]]);
            let pairs: Vec<(usize, usize)> = group
                .iter()
                .map(|&pair| {
                    let (a, b) = interactions[pair];
                    (index[&a], index[&b])
                })
                .collect();
            group_pairs.push(pairs);
        }
        let leaves: Vec<usize> = (0..keys.len()).filter(|&c| is_leaf[c]).collect();
        let mut leaf_neighbors = Vec::with_capacity(leaves.len());
        let mut leaf_near_offsets = Vec::with_capacity(leaves.len());
        let mut next = 0usize;
        for &c in &leaves {
            let key = keys[c];
            leaf_near_offsets.push(next);
            let mut nbrs = Vec::new();
            for o in 0..27i64 {
                let n = [
                    i64::from(key.1) + o / 9 - 1,
                    i64::from(key.2) + (o / 3) % 3 - 1,
                    i64::from(key.3) + o % 3 - 1,
                ];
                if n.iter().any(|&v| v < 0) {
                    continue;
                }
                if let Some(&nc) = index.get(&(key.0, n[0] as u32, n[1] as u32, n[2] as u32)) {
                    nbrs.push(nc);
                    next += points[c].len() * points[nc].len();
                }
            }
            next -= points[c].len();
            leaf_neighbors.push(nbrs);
        }
        Self {
            keys,
            levels,
            children,
            parent,
            is_leaf,
            points,
            group_pairs,
            group_rep,
            leaves,
            leaf_neighbors,
            leaf_near_offsets,
        }
    }
}

/// Build a deterministic `fs-exec` [`TilePool`] reusing a cached host topology
/// probe, capped at host hardware parallelism so extreme test worker counts
/// do not oversubscribe OS threads.
pub(super) fn host_pool(workers: usize) -> TilePool {
    static BASE_CFG: OnceLock<PoolConfig> = OnceLock::new();
    let max_hw = std::thread::available_parallelism().map_or(1, |n| n.get());
    let effective = workers.clamp(1, max_hw);
    let mut cfg = BASE_CFG
        .get_or_init(|| PoolConfig::for_host(1, 0x4653_464D_4D50_4F4C))
        .clone();
    cfg.workers = effective;
    cfg.quantum_weights.clear();
    TilePool::new(cfg)
}

/// Partition `offset..offset + len` into at most `max_parts` non-empty
/// contiguous `(start, end)` ranges.
pub(super) fn contiguous_ranges(offset: usize, len: usize, max_parts: usize) -> Vec<(usize, usize)> {
    let parts = max_parts.min(len).max(1);
    if len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(parts);
    for p in 0..parts {
        let start = offset + p * len / parts;
        let end = offset + (p + 1) * len / parts;
        if start < end {
            out.push((start, end));
        }
    }
    out
}

struct RangeTileKernel<F> {
    plan: TilePlan,
    ranges: Vec<(usize, usize)>,
    body: F,
}

impl<T, F> TileKernel for RangeTileKernel<F>
where
    T: Send,
    F: Fn(usize, usize) -> T + Sync,
{
    type Out = Vec<T>;

    fn tiles(&self) -> TilePlan {
        self.plan.clone()
    }

    fn run(&self, tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, Self::Out> {
        if let Err(cancelled) = cx.checkpoint() {
            return ControlFlow::Break(cancelled);
        }
        let (start, end) = self.ranges[tile as usize];
        let out = (self.body)(start, end);
        if let Err(cancelled) = cx.checkpoint() {
            return ControlFlow::Break(cancelled);
        }
        ControlFlow::Continue(vec![out])
    }
}

/// Dispatch `ranges` in deterministic tile order on `parked`, or inline when
/// `parked` is `None` or there is at most one range.
pub(super) fn run_ranges<Caps, T, F>(
    ranges: Vec<(usize, usize)>,
    kernel_name: &'static str,
    parked: Option<&ParkedTilePool<'_, Caps>>,
    body: F,
) -> Vec<T>
where
    Caps: Send + Sync + 'static,
    T: Send,
    F: Fn(usize, usize) -> T + Sync,
{
    if ranges.len() <= 1 {
        return ranges.into_iter().map(|(s, e)| body(s, e)).collect();
    }
    if let Some(pool) = parked {
        let kernel = RangeTileKernel {
            plan: TilePlan::new(kernel_name, ranges.len() as u64),
            ranges,
            body,
        };
        let gate = CancelGate::new_clock_free();
        let (res, _report) = pool.run_with_gate(&kernel, &gate);
        return res.expect("FMM tile kernel cannot fail or cancel");
    }
    ranges.into_iter().map(|(s, e)| body(s, e)).collect()
}

/// Complex FMM on a shared source/target cloud, with optional per-point unit
/// normals. The non-directional real/complex paths share their partition;
/// directional construction selects a parabolically separated pair tree.
pub struct FmmC64<'k> {
    geometry: Fmm<'static>,
    operator: Operator<'k>,
    normals: Option<Vec<[f64; 3]>>,
    nodes: Vec<f64>,
    barycentric: Vec<f64>,
    interactions: Vec<(CellKey, CellKey)>,
    /// Interaction indices sharing one M2L kernel block, in first-use order.
    /// Translation-invariant operators group by (level, cell offset); other
    /// kernels keep one group per pair.
    translations: Vec<Vec<usize>>,
    /// Pre-indexed octree layout for the non-directional route.
    layout: Option<TreeLayout>,
    /// Optional adjacent-leaf pair values in `potentials` order.
    near: Option<Vec<C64>>,
    coefficient_slots: usize,
    /// Declared W5a coefficient-slot ceiling, kept for [`Self::set_workers`].
    max_coefficient_slots: usize,
    directional: Option<directional::DirectionalPlan>,
    /// Declared worker threads for the non-directional passes; see
    /// [`Self::set_workers`].
    workers: usize,
    /// Reusable deterministic `TilePool` built when `workers > 1`.
    pool: Option<TilePool>,
    /// Optional per-group M2L kernel rows in `potentials` layout; see
    /// [`Self::cache_m2l_rows`].
    m2l_rows: Option<Vec<Vec<C64>>>,
    /// Built without direct near-field work admission; only
    /// [`Self::far_potentials`] evaluates. This applies to both FMM routes.
    far_field_only: bool,
}

impl<'k> FmmC64<'k> {
    /// Construct a scalar complex FMM with explicit interpolation order.
    /// Lower orders are diagnostic approximations, not tolerance certificates.
    pub fn new(
        kernel: &'k dyn ComplexKernel,
        points: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
    ) -> Result<Self, FmmError> {
        Self::new_within(kernel, points, order, leaf_cap, ComplexBudget::V1)
    }

    /// [`Self::new`] under a caller-declared [`ComplexBudget`].
    pub fn new_within(
        kernel: &'k dyn ComplexKernel,
        points: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
    ) -> Result<Self, FmmError> {
        Self::build(
            Operator::Scalar(kernel),
            points,
            None,
            order,
            leaf_cap,
            budget,
        )
    }

    /// Source-normal double layer, with normals factored into three P2M fields.
    pub fn new_double(
        kernel: HelmholtzDouble,
        points: Vec<[f64; 3]>,
        normals: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
    ) -> Result<Self, FmmError> {
        Self::new_double_within(kernel, points, normals, order, leaf_cap, ComplexBudget::V1)
    }

    /// [`Self::new_double`] under a caller-declared [`ComplexBudget`].
    pub fn new_double_within(
        kernel: HelmholtzDouble,
        points: Vec<[f64; 3]>,
        normals: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
    ) -> Result<Self, FmmError> {
        Self::build(
            Operator::Double(kernel),
            points,
            Some(normals),
            order,
            leaf_cap,
            budget,
        )
    }

    /// Target-normal adjoint double layer, contracting three local fields.
    pub fn new_adjoint_double(
        kernel: HelmholtzAdjointDouble,
        points: Vec<[f64; 3]>,
        normals: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
    ) -> Result<Self, FmmError> {
        Self::new_adjoint_double_within(kernel, points, normals, order, leaf_cap, ComplexBudget::V1)
    }

    /// [`Self::new_adjoint_double`] under a caller-declared [`ComplexBudget`].
    pub fn new_adjoint_double_within(
        kernel: HelmholtzAdjointDouble,
        points: Vec<[f64; 3]>,
        normals: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
    ) -> Result<Self, FmmError> {
        Self::build(
            Operator::Adjoint(kernel),
            points,
            Some(normals),
            order,
            leaf_cap,
            budget,
        )
    }

    /// Mixed derivative. This supplies only the off-diagonal point kernel;
    /// BEM must still supply near-panel quadrature and finite-part self terms.
    pub fn new_hypersingular(
        kernel: HelmholtzHypersingular,
        points: Vec<[f64; 3]>,
        normals: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
    ) -> Result<Self, FmmError> {
        Self::new_hypersingular_within(kernel, points, normals, order, leaf_cap, ComplexBudget::V1)
    }

    /// [`Self::new_hypersingular`] under a caller-declared [`ComplexBudget`].
    pub fn new_hypersingular_within(
        kernel: HelmholtzHypersingular,
        points: Vec<[f64; 3]>,
        normals: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
    ) -> Result<Self, FmmError> {
        Self::build(
            Operator::Mixed(kernel),
            points,
            Some(normals),
            order,
            leaf_cap,
            budget,
        )
    }

    /// Scalar engine for a consumer that supplies its own near field, such as
    /// panel quadrature. Only [`Self::far_potentials`] evaluates: it omits
    /// the adjacent-leaf direct sum, whose pairs
    /// [`Self::near_field_neighbor_leaves`] names. That pair work is never
    /// run, so it is not charged, and [`Self::potentials`] refuses.
    pub fn new_far_field_within(
        kernel: &'k dyn ComplexKernel,
        points: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
    ) -> Result<Self, FmmError> {
        Self::build_with(
            Operator::Scalar(kernel),
            points,
            None,
            order,
            leaf_cap,
            budget,
            true,
        )
    }

    /// Source-normal double layer on the far-field route of
    /// [`Self::new_far_field_within`].
    pub fn new_double_far_field_within(
        kernel: HelmholtzDouble,
        points: Vec<[f64; 3]>,
        normals: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
    ) -> Result<Self, FmmError> {
        Self::build_with(
            Operator::Double(kernel),
            points,
            Some(normals),
            order,
            leaf_cap,
            budget,
            true,
        )
    }

    /// [`Self::new_within`] with the single layer held by value, so the
    /// engine borrows no kernel and can be kept by its owner. Its potentials
    /// are the borrowed kernel's, bit for bit.
    pub fn new_single_within(
        kernel: HelmholtzSingle,
        points: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
    ) -> Result<Self, FmmError> {
        Self::build(
            Operator::Single(kernel),
            points,
            None,
            order,
            leaf_cap,
            budget,
        )
    }

    /// [`Self::new_far_field_within`] with the single layer held by value.
    pub fn new_single_far_field_within(
        kernel: HelmholtzSingle,
        points: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
    ) -> Result<Self, FmmError> {
        Self::build_with(
            Operator::Single(kernel),
            points,
            None,
            order,
            leaf_cap,
            budget,
            true,
        )
    }

    /// Hypersingular layer (both normals) on the far-field route of
    /// [`Self::new_far_field_within`].
    pub fn new_hypersingular_far_field_within(
        kernel: HelmholtzHypersingular,
        points: Vec<[f64; 3]>,
        normals: Vec<[f64; 3]>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
    ) -> Result<Self, FmmError> {
        Self::build_with(
            Operator::Mixed(kernel),
            points,
            Some(normals),
            order,
            leaf_cap,
            budget,
            true,
        )
    }

    /// Validate a peak complex coefficient count before allocation. The bound
    /// includes both passes and transient cell buffers, in C64 units.
    pub fn validate_coefficient_slots(slots: usize) -> Result<(), FmmError> {
        Self::validate_coefficient_slots_within(slots, MAX_COMPLEX_COEFFICIENT_SLOTS)
    }

    /// The same check against a caller-declared ceiling, also in C64 units.
    /// The error reports both counts in f64 slots, as the v1 check does.
    pub fn validate_coefficient_slots_within(slots: usize, max: usize) -> Result<(), FmmError> {
        if slots > max {
            return Err(FmmError::WorkEnvelopeExceeded {
                operation: "complex coefficient-slot (two f64 per C64)",
                requested: slots.saturating_mul(2),
                max: max.saturating_mul(2),
            });
        }
        Ok(())
    }

    fn build(
        operator: Operator<'k>,
        points: Vec<[f64; 3]>,
        normals: Option<Vec<[f64; 3]>>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
    ) -> Result<Self, FmmError> {
        Self::build_with(operator, points, normals, order, leaf_cap, budget, false)
    }

    #[allow(clippy::too_many_lines)] // one construction admission audit
    fn build_with(
        operator: Operator<'k>,
        points: Vec<[f64; 3]>,
        normals: Option<Vec<[f64; 3]>>,
        order: usize,
        leaf_cap: usize,
        budget: ComplexBudget,
        far_field_only: bool,
    ) -> Result<Self, FmmError> {
        if budget.max_translation_work == 0 {
            return Err(FmmError::ComplexRequest {
                reason: "the declared M2L work budget must be positive",
            });
        }
        if budget.max_coefficient_slots == 0 {
            return Err(FmmError::ComplexRequest {
                reason: "the declared coefficient-slot budget must be positive",
            });
        }
        if !(MIN_INTERPOLATION_ORDER..=MAX_INTERPOLATION_ORDER).contains(&order) {
            return Err(FmmError::InvalidOrder {
                order,
                min: MIN_INTERPOLATION_ORDER,
                max: MAX_INTERPOLATION_ORDER,
            });
        }
        if let Some(k) = operator.wavenumber() {
            if !k.is_finite() || k < 0.0 {
                return Err(FmmError::ComplexRequest {
                    reason: "wavenumber must be finite and >= 0",
                });
            }
        }
        if let Some(ns) = &normals {
            if ns.len() != points.len()
                || ns.iter().any(|n| {
                    n.iter().any(|v| !v.is_finite()) || (kernels::dot(*n, *n) - 1.0).abs() > 1.0e-12
                })
            {
                return Err(FmmError::ComplexRequest {
                    reason: "normal field must contain one finite unit vector per point (1e-12 squared-norm tolerance)",
                });
            }
        }
        // Reuse tree construction at its smallest coefficient order; it
        // allocates no coefficients. Actual complex storage and M2L work are
        // validated below before any complex pass. The real implementation's
        // conservative p^6 estimate remains untouched for existing consumers.
        let mut geometry = if far_field_only {
            far_field_tree(points, leaf_cap)?
        } else {
            Fmm::new(&Laplace3d, points, MIN_INTERPOLATION_ORDER, leaf_cap)?
        };
        geometry.order = order;
        if let Some(k) = operator.wavenumber() {
            let kd = k * geometry.side;
            if !kd.is_finite() || kd > MAX_BB_HELMHOLTZ_KD {
                return Err(FmmError::HelmholtzRegime {
                    kd,
                    tolerance: None,
                    route: DIRECTIONAL_ROUTE,
                });
            }
        }
        let (ns, nt) = operator.dimensions();
        // Two extra cells bound parent clones and per-cell scratch arrays.
        let coefficient_slots = (geometry.cells.len() + 2)
            .saturating_mul(order.pow(3))
            .saturating_mul(ns + nt);
        Self::validate_coefficient_slots_within(coefficient_slots, budget.max_coefficient_slots)?;
        let mut levels: BTreeMap<u32, Vec<CellKey>> = BTreeMap::new();
        for &key in geometry.cells.keys() {
            levels.entry(key.0).or_default().push(key);
        }
        let mut interactions = Vec::new();
        let work_per_pair = order.pow(6).saturating_mul(ns * nt);
        for (&level, keys) in &levels {
            if level == 0 {
                continue;
            }
            for &a in keys {
                for &b in keys {
                    let pa = (level - 1, a.1 >> 1, a.2 >> 1, a.3 >> 1);
                    let pb = (level - 1, b.1 >> 1, b.2 >> 1, b.3 >> 1);
                    if !Fmm::adjacent(a, b) && Fmm::adjacent(pa, pb) {
                        let requested = (interactions.len() + 1).saturating_mul(work_per_pair);
                        if requested > budget.max_translation_work {
                            return Err(FmmError::WorkEnvelopeExceeded {
                                operation: "complex M2L channel multiply-add",
                                requested,
                                max: budget.max_translation_work,
                            });
                        }
                        interactions.push((a, b));
                    }
                }
            }
        }
        // Same-level grids are translates, so b-a fixes every node displacement.
        let invariant = match &operator {
            Operator::Scalar(k) => k.translation_invariant(),
            Operator::Single(k) => k.translation_invariant(),
            _ => true,
        };
        let mut translations: Vec<Vec<usize>> = Vec::new();
        let mut offsets: BTreeMap<(u32, i64, i64, i64), usize> = BTreeMap::new();
        for (index, &(a, b)) in interactions.iter().enumerate() {
            let offset = (
                a.0,
                i64::from(b.1) - i64::from(a.1),
                i64::from(b.2) - i64::from(a.2),
                i64::from(b.3) - i64::from(a.3),
            );
            let group = if invariant {
                *offsets.entry(offset).or_insert(translations.len())
            } else {
                translations.len()
            };
            if group == translations.len() {
                translations.push(Vec::new());
            }
            translations[group].push(index);
        }
        let mut nodes = Vec::with_capacity(order);
        let mut barycentric = Vec::with_capacity(order);
        for j in 0..order {
            let angle = (2 * j + 1) as f64 * core::f64::consts::PI / (2 * order) as f64;
            let (s, c) = det::sin_cos(angle);
            nodes.push(-c);
            barycentric.push(if j % 2 == 0 { s } else { -s });
        }
        let layout = TreeLayout::build(&geometry, &interactions, &translations);
        Ok(Self {
            geometry,
            operator,
            normals,
            nodes,
            barycentric,
            interactions,
            translations,
            layout: Some(layout),
            near: None,
            coefficient_slots,
            max_coefficient_slots: budget.max_coefficient_slots,
            directional: None,
            workers: 1,
            pool: None,
            m2l_rows: None,
            far_field_only,
        })
    }

    fn weights_into(&self, key: CellKey, point: [f64; 3], out: &mut [f64]) {
        let (lo, side) = self.geometry.cell_box(key);
        let p = self.nodes.len();
        let basis = |axis: usize| -> [f64; MAX_INTERPOLATION_ORDER] {
            let x = ((point[axis] - lo[axis]) * (2.0 / side) - 1.0).clamp(-1.0, 1.0);
            let mut w = [0.0; MAX_INTERPOLATION_ORDER];
            if let Some(j) = self.nodes.iter().position(|&n| (x - n).abs() < 1.0e-14) {
                w[j] = 1.0;
                return w;
            }
            let mut den = 0.0;
            for j in 0..p {
                w[j] = self.barycentric[j] / (x - self.nodes[j]);
                den += w[j];
            }
            for v in &mut w[..p] {
                *v /= den;
            }
            w
        };
        let (wx, wy, wz) = (basis(0), basis(1), basis(2));
        let mut idx = 0;
        for &z in &wz[..p] {
            for &y in &wy[..p] {
                for &x in &wx[..p] {
                    out[idx] = x * y * z;
                    idx += 1;
                }
            }
        }
    }

    fn grid_into(&self, key: CellKey, out: &mut [[f64; 3]]) {
        let (lo, side) = self.geometry.cell_box(key);
        let mut idx = 0;
        for &z in &self.nodes {
            for &y in &self.nodes {
                for &x in &self.nodes {
                    out[idx] = [
                        lo[0] + 0.5 * side * (x + 1.0),
                        lo[1] + 0.5 * side * (y + 1.0),
                        lo[2] + 0.5 * side * (z + 1.0),
                    ];
                    idx += 1;
                }
            }
        }
    }

    fn cell_node(&self, key: CellKey, node_idx: usize) -> [f64; 3] {
        let (lo, side) = self.geometry.cell_box(key);
        let p = self.nodes.len();
        let ix = node_idx % p;
        let iy = (node_idx / p) % p;
        let iz = node_idx / (p * p);
        [
            lo[0] + 0.5 * side * (self.nodes[ix] + 1.0),
            lo[1] + 0.5 * side * (self.nodes[iy] + 1.0),
            lo[2] + 0.5 * side * (self.nodes[iz] + 1.0),
        ]
    }

    fn grid(&self, key: CellKey) -> Vec<[f64; 3]> {
        let mut out = vec![[0.0; 3]; self.nodes.len().pow(3)];
        self.grid_into(key, &mut out);
        out
    }

    fn source_weight(&self, index: usize, channel: usize) -> f64 {
        if let Operator::Gradient(kernel) = &self.operator {
            return if channel == 0 {
                1.0
            } else {
                self.geometry.points[index][kernel.axis] - self.geometry.lo[kernel.axis]
            };
        }
        if self.operator.dimensions().0 == 1 {
            1.0
        } else {
            self.normals.as_ref().expect("normal operator")[index][channel]
        }
    }

    fn target_weight(&self, index: usize, channel: usize) -> f64 {
        if let Operator::Gradient(kernel) = &self.operator {
            return if channel == 0 {
                self.geometry.points[index][kernel.axis] - self.geometry.lo[kernel.axis]
            } else {
                -1.0
            };
        }
        if self.operator.dimensions().1 == 1 {
            1.0
        } else {
            self.normals.as_ref().expect("normal operator")[index][channel]
        }
    }

    fn validate_charges(&self, charges: &[C64]) -> Result<(), FmmError> {
        let bad = charges.iter().position(|q| !finite(*q));
        if charges.len() != self.geometry.points.len() || bad.is_some() {
            return Err(FmmError::InvalidCharges {
                expected: self.geometry.points.len(),
                actual: charges.len(),
                non_finite_index: if charges.len() == self.geometry.points.len() {
                    bad
                } else {
                    None
                },
            });
        }
        Ok(())
    }

    /// P2M/M2M, M2L, L2L/L2P and the adjacent-leaf direct sum. Never invokes
    /// the quadratic oracle. Traversal and accumulation orders are fixed.
    ///
    /// # Errors
    /// Besides charge, kernel and output refusals, `ComplexRequest` on a
    /// far-field-only engine, whose near field was never admitted.
    pub fn potentials(&self, charges: &[C64]) -> Result<Vec<C64>, FmmError> {
        if self.far_field_only {
            return Err(FmmError::ComplexRequest {
                reason: "a far-field-only engine has no admitted near field; use far_potentials",
            });
        }
        self.evaluate::<()>(charges, true, None)
    }

    /// [`Self::potentials`] dispatched onto a caller-owned parked [`TilePool`]
    /// crew (zero OS thread spawns across repeated matvecs such as GMRES).
    /// Output bits are identical to [`Self::potentials`].
    ///
    /// # Errors
    /// Same refusals as [`Self::potentials`].
    pub fn potentials_pooled<Caps: Send + Sync + 'static>(
        &self,
        charges: &[C64],
        pool: &ParkedTilePool<'_, Caps>,
    ) -> Result<Vec<C64>, FmmError> {
        if self.far_field_only {
            return Err(FmmError::ComplexRequest {
                reason: "a far-field-only engine has no admitted near field; use far_potentials",
            });
        }
        self.evaluate(charges, true, Some(pool))
    }

    /// [`Self::potentials`] without its direct leaf sum: every pair
    /// of points in leaves [`Self::near_field_neighbor_leaves`] relates is
    /// omitted, each point's pair with itself included. The remaining passes,
    /// their order and their bits are those of [`Self::potentials`].
    ///
    /// # Errors
    /// Charge and finite-output refusals are those of [`Self::potentials`].
    /// Both ordinary and far-only owners support this operation.
    pub fn far_potentials(&self, charges: &[C64]) -> Result<Vec<C64>, FmmError> {
        self.evaluate::<()>(charges, false, None)
    }

    /// [`Self::far_potentials`] dispatched onto a caller-owned parked
    /// [`TilePool`] crew. Output bits are identical to [`Self::far_potentials`].
    ///
    /// # Errors
    /// Same refusals as [`Self::far_potentials`].
    pub fn far_potentials_pooled<Caps: Send + Sync + 'static>(
        &self,
        charges: &[C64],
        pool: &ParkedTilePool<'_, Caps>,
    ) -> Result<Vec<C64>, FmmError> {
        self.evaluate(charges, false, Some(pool))
    }

    fn evaluate<Caps: Send + Sync + 'static>(
        &self,
        charges: &[C64],
        near: bool,
        parked: Option<&ParkedTilePool<'_, Caps>>,
    ) -> Result<Vec<C64>, FmmError> {
        self.validate_charges(charges)?;
        if let Some(plan) = &self.directional {
            return plan.potentials_pooled(self, charges, near, parked);
        }
        let layout = self.layout.as_ref().expect("non-directional tree layout");
        if parked.is_some() {
            return self.evaluate_layout(layout, charges, near, parked);
        }
        if let Some(pool) = &self.pool {
            return pool.with_parked_crew_local(|crew| {
                self.evaluate_layout(layout, charges, near, Some(crew))
            });
        }
        self.evaluate_layout::<()>(layout, charges, near, None)
    }

    /// Declare `workers` threads (at least one) for the FMM passes. Potentials
    /// are bit-identical for every count:
    /// - upward and downward passes tile each level's cells;
    /// - M2L tiles target Chebyshev nodes `0..p^3`, so every translation group
    ///   row is evaluated or read once across all workers and every target
    ///   slot receives its exact serial accumulation order;
    /// - leaves accumulate their own points in the serial order.
    ///
    /// Each extra worker holds one M2L kernel row, charged to the declared
    /// coefficient-slot envelope.
    ///
    /// # Errors
    /// `WorkEnvelopeExceeded` when the worker rows would exceed the declared
    /// coefficient-slot ceiling; the previous declaration is kept.
    pub fn set_workers(&mut self, workers: usize) -> Result<(), FmmError> {
        let workers = workers.max(1);
        if self.directional.is_none() {
            let (ns, nt) = self.operator.dimensions();
            let row = self.nodes.len().pow(3) * ns * nt;
            let base = self.coefficient_slots - (self.workers - 1) * row;
            let slots = base.saturating_add((workers - 1).saturating_mul(row));
            Self::validate_coefficient_slots_within(slots, self.max_coefficient_slots)?;
            self.coefficient_slots = slots;
        }
        self.workers = workers;
        self.pool = (workers > 1).then(|| host_pool(workers));
        Ok(())
    }

    /// Unified non-directional evaluation over the pre-indexed [`TreeLayout`].
    /// Every coefficient and output receives the serial path's operations in
    /// the exact serial order for any worker count (inline when `parked` is
    /// `None` or has one worker).
    #[allow(clippy::too_many_lines)] // the four passes share one channel layout
    fn evaluate_layout<Caps: Send + Sync + 'static>(
        &self,
        layout: &TreeLayout,
        charges: &[C64],
        near: bool,
        parked: Option<&ParkedTilePool<'_, Caps>>,
    ) -> Result<Vec<C64>, FmmError> {
        let (ns, nt) = self.operator.dimensions();
        let np = self.nodes.len().pow(3);
        let workers = parked.map_or(1, ParkedTilePool::workers);
        let active_parked = (workers > 1).then_some(parked).flatten();

        // Pass 1: Upward (deepest level first; a cell reads only its children).
        let mut multipoles: Vec<Vec<C64>> = vec![Vec::new(); layout.keys.len()];
        for &(start, end) in layout.levels.iter().rev() {
            let len = end - start;
            let (head, deeper) = multipoles.split_at_mut(end);
            let deeper: &[Vec<C64>] = deeper;
            let parts = if active_parked.is_some() && len > 1 {
                (workers * 2).min(len)
            } else {
                1
            };
            let ranges = contiguous_ranges(start, len, parts);
            let chunks = run_ranges(ranges, "fs_fmm.upward", active_parked, |r_start, r_end| {
                let mut weights = vec![0.0; np];
                let mut child_grid = vec![[0.0; 3]; np];
                let mut out = Vec::with_capacity(r_end - r_start);
                for c in r_start..r_end {
                    let key = layout.keys[c];
                    let mut m = vec![C64::ZERO; np * ns];
                    if layout.is_leaf[c] {
                        for &idx in &layout.points[c] {
                            self.weights_into(key, self.geometry.points[idx], &mut weights);
                            for a in 0..ns {
                                let q = charges[idx].scale(self.source_weight(idx, a));
                                for (j, &w) in weights.iter().enumerate() {
                                    m[ns * j + a] = m[ns * j + a] + q.scale(w);
                                }
                            }
                        }
                    } else {
                        for &child_idx in &layout.children[c] {
                            let child_key = layout.keys[child_idx];
                            let cm = &deeper[child_idx - end];
                            self.grid_into(child_key, &mut child_grid);
                            for (j, &point) in child_grid.iter().enumerate() {
                                self.weights_into(key, point, &mut weights);
                                for (i, &w) in weights.iter().enumerate() {
                                    for a in 0..ns {
                                        m[ns * i + a] = m[ns * i + a] + cm[ns * j + a].scale(w);
                                    }
                                }
                            }
                        }
                    }
                    out.push(m);
                }
                out
            });
            let mut pos = start;
            for chunk in chunks {
                for m in chunk {
                    head[pos] = m;
                    pos += 1;
                }
            }
        }

        // Pass 2: M2L.
        // Every target Chebyshev node `i in 0..np` writes exclusively to slots
        // `nt * i .. nt * (i + 1)` of every cell's local expansion. Tiling over
        // `0..np` evaluates/reads each translation group row exactly once
        // across all workers (zero redundant kernel work and 1/W M2L cache
        // bandwidth) while keeping every slot's exact serial summation order.
        let span = np * ns;
        let mut locals: Vec<Vec<C64>> = vec![vec![C64::ZERO; np * nt]; layout.keys.len()];
        if !layout.group_pairs.is_empty() {
            if active_parked.is_none() || np <= 1 {
                let mut buffer = if self.m2l_rows.is_some() {
                    Vec::new()
                } else {
                    vec![C64::ZERO; nt * span]
                };
                let mut ga = if self.m2l_rows.is_some() {
                    Vec::new()
                } else {
                    vec![[0.0; 3]; np]
                };
                let mut gb = if self.m2l_rows.is_some() {
                    Vec::new()
                } else {
                    vec![[0.0; 3]; np]
                };
                for (g, pairs) in layout.group_pairs.iter().enumerate() {
                    if self.m2l_rows.is_none() {
                        let (a0, b0) = layout.group_rep[g];
                        self.grid_into(a0, &mut ga);
                        self.grid_into(b0, &mut gb);
                    }
                    for i in 0..np {
                        let row: &[C64] = if let Some(rows) = &self.m2l_rows {
                            &rows[g][i * nt * span..(i + 1) * nt * span]
                        } else {
                            let x = ga[i];
                            for (j, &y) in gb.iter().enumerate() {
                                let block = self.operator.block(x, y);
                                if block[..ns * nt].iter().any(|&z| !finite(z)) {
                                    return Err(FmmError::NonFiniteOutput { index: i });
                                }
                                for ta in 0..nt {
                                    buffer[ta * span + ns * j..ta * span + ns * (j + 1)]
                                        .copy_from_slice(&block[ns * ta..ns * (ta + 1)]);
                                }
                            }
                            &buffer
                        };
                        for &(ta_cell, b_cell) in pairs {
                            let m = &multipoles[b_cell];
                            let local = &mut locals[ta_cell];
                            for ta in 0..nt {
                                let slot = nt * i + ta;
                                local[slot] =
                                    local[slot] + dot(&row[ta * span..(ta + 1) * span], m);
                            }
                        }
                    }
                }
            } else {
                let group_gb: Vec<Vec<[f64; 3]>> = if self.m2l_rows.is_some() {
                    Vec::new()
                } else {
                    layout
                        .group_rep
                        .iter()
                        .map(|&(_, b0)| self.grid(b0))
                        .collect()
                };
                let multipoles = &multipoles;
                let group_gb = &group_gb;
                let num_cells = layout.keys.len();
                let parts = (workers * 4).min(np);
                let ranges = contiguous_ranges(0, np, parts);
                let tile_results =
                    run_ranges(ranges, "fs_fmm.m2l", active_parked, |i_start, i_end| {
                        let chunk_nodes = i_end - i_start;
                        let mut tile_locals = vec![C64::ZERO; num_cells * chunk_nodes * nt];
                        let mut buffer = if self.m2l_rows.is_some() {
                            Vec::new()
                        } else {
                            vec![C64::ZERO; nt * span]
                        };
                        for (g, pairs) in layout.group_pairs.iter().enumerate() {
                            let a0 = layout.group_rep[g].0;
                            for i in i_start..i_end {
                                let row: &[C64] = if let Some(rows) = &self.m2l_rows {
                                    &rows[g][i * nt * span..(i + 1) * nt * span]
                                } else {
                                    let x = self.cell_node(a0, i);
                                    for (j, &y) in group_gb[g].iter().enumerate() {
                                        let block = self.operator.block(x, y);
                                        if block[..ns * nt].iter().any(|&z| !finite(z)) {
                                            return Err((g, i));
                                        }
                                        for ta in 0..nt {
                                            buffer[ta * span + ns * j..ta * span + ns * (j + 1)]
                                                .copy_from_slice(&block[ns * ta..ns * (ta + 1)]);
                                        }
                                    }
                                    &buffer
                                };
                                let local_k = i - i_start;
                                for &(ta_cell, b_cell) in pairs {
                                    let m = &multipoles[b_cell];
                                    let base = (ta_cell * chunk_nodes + local_k) * nt;
                                    for ta in 0..nt {
                                        tile_locals[base + ta] = tile_locals[base + ta]
                                            + dot(&row[ta * span..(ta + 1) * span], m);
                                    }
                                }
                            }
                        }
                        Ok((i_start, i_end, tile_locals))
                    });
                let mut first_error: Option<(usize, usize)> = None;
                for res in &tile_results {
                    if let Err(at) = *res {
                        first_error = Some(first_error.map_or(at, |e| e.min(at)));
                    }
                }
                if let Some((_, i)) = first_error {
                    return Err(FmmError::NonFiniteOutput { index: i });
                }
                for res in tile_results {
                    let (i_start, i_end, tile_locals) = res.expect("checked errors above");
                    let chunk_nodes = i_end - i_start;
                    let stride = chunk_nodes * nt;
                    for (c, local) in locals.iter_mut().enumerate() {
                        let src_base = c * stride;
                        local[i_start * nt..i_end * nt]
                            .copy_from_slice(&tile_locals[src_base..src_base + stride]);
                    }
                }
            }
        }

        // Pass 3: Downward (parents first; a cell reads only its finished parent).
        for &(start, end) in layout.levels.iter().skip(1) {
            let len = end - start;
            let (parents, rest) = locals.split_at_mut(start);
            let parents: &[Vec<C64>] = parents;
            if active_parked.is_none() || len <= 1 {
                let mut grid = vec![[0.0; 3]; np];
                let mut weights = vec![0.0; np];
                for (offset, local) in rest[..len].iter_mut().enumerate() {
                    let c = start + offset;
                    let key = layout.keys[c];
                    let p_idx = layout.parent[c];
                    let parent_key = layout.keys[p_idx];
                    let lp = &parents[p_idx];
                    self.grid_into(key, &mut grid);
                    for (i, &point) in grid.iter().enumerate() {
                        self.weights_into(parent_key, point, &mut weights);
                        for (j, &w) in weights.iter().enumerate() {
                            for a in 0..nt {
                                local[nt * i + a] = local[nt * i + a] + lp[nt * j + a].scale(w);
                            }
                        }
                    }
                }
            } else {
                let level_slice: &[Vec<C64>] = &rest[..len];
                let parts = (workers * 2).min(len);
                let ranges = contiguous_ranges(0, len, parts);
                let chunks =
                    run_ranges(ranges, "fs_fmm.downward", active_parked, |r_start, r_end| {
                        let mut grid = vec![[0.0; 3]; np];
                        let mut weights = vec![0.0; np];
                        let mut out = Vec::with_capacity(r_end - r_start);
                        for offset in r_start..r_end {
                            let c = start + offset;
                            let key = layout.keys[c];
                            let p_idx = layout.parent[c];
                            let parent_key = layout.keys[p_idx];
                            let lp = &parents[p_idx];
                            let mut local = level_slice[offset].clone();
                            self.grid_into(key, &mut grid);
                            for (i, &point) in grid.iter().enumerate() {
                                self.weights_into(parent_key, point, &mut weights);
                                for (j, &w) in weights.iter().enumerate() {
                                    for a in 0..nt {
                                        local[nt * i + a] =
                                            local[nt * i + a] + lp[nt * j + a].scale(w);
                                    }
                                }
                            }
                            out.push(local);
                        }
                        out
                    });
                let mut pos = 0;
                for chunk in chunks {
                    for local in chunk {
                        rest[pos] = local;
                        pos += 1;
                    }
                }
            }
        }

        // Pass 4: Leaves (L2P then adjacent-leaf P2P, each point in its own leaf).
        let locals = &locals;
        let n_leaves = layout.leaves.len();
        let leaf_parts = if active_parked.is_some() && n_leaves > 1 {
            (workers * 4).min(n_leaves)
        } else {
            1
        };
        let leaf_ranges = contiguous_ranges(0, n_leaves, leaf_parts);
        let leaf_chunks = run_ranges(
            leaf_ranges,
            "fs_fmm.leaves",
            active_parked,
            |l_start, l_end| {
                let mut weights = vec![0.0; np];
                let mut out = Vec::with_capacity(l_end - l_start);
                for l in l_start..l_end {
                    let c = layout.leaves[l];
                    let mut next = layout.leaf_near_offsets[l];
                    let key = layout.keys[c];
                    let pts = &layout.points[c];
                    let local = &locals[c];
                    let mut sums = vec![C64::ZERO; pts.len()];
                    for (p, &idx) in pts.iter().enumerate() {
                        self.weights_into(key, self.geometry.points[idx], &mut weights);
                        for (j, &w) in weights.iter().enumerate() {
                            for a in 0..nt {
                                sums[p] = sums[p]
                                    + local[nt * j + a].scale(w * self.target_weight(idx, a));
                            }
                        }
                    }
                    if near {
                        for &nbr in &layout.leaf_neighbors[l] {
                            let src_pts = &layout.points[nbr];
                            for (p, &t) in pts.iter().enumerate() {
                                for &s in src_pts {
                                    if t != s {
                                        let value = match &self.near {
                                            Some(cache) => {
                                                let v = cache[next];
                                                next += 1;
                                                v
                                            }
                                            None => self.pair(t, s),
                                        };
                                        sums[p] = sums[p] + value * charges[s];
                                    }
                                }
                            }
                        }
                    }
                    out.push(sums);
                }
                out
            },
        );
        let mut out = vec![C64::ZERO; charges.len()];
        let mut l = 0;
        for chunk in leaf_chunks {
            for sums in chunk {
                for (&idx, value) in layout.points[layout.leaves[l]].iter().zip(sums) {
                    out[idx] = value;
                }
                l += 1;
            }
        }
        validate_output(out)
    }

    /// Evaluate every translation group's M2L kernel rows once, on the
    /// declared workers, and reuse them on every later pass. They are the
    /// same `block` evaluations the passes make, so potentials are
    /// bit-identical with and without the cache. Returns its size in bytes.
    ///
    /// # Errors
    /// The engine stays uncached on every error:
    /// - `WorkEnvelopeExceeded` when the cache would exceed `max_bytes` (an
    ///   inclusive cap) or cannot be reserved;
    /// - `NonFiniteOutput`, the passes' own first error, for a non-finite
    ///   kernel row;
    /// - `ComplexRequest` on the directional route.
    pub fn cache_m2l_rows(&mut self, max_bytes: usize) -> Result<usize, FmmError> {
        if self.directional.is_some() {
            return Err(FmmError::ComplexRequest {
                reason: "the M2L row cache applies only to the non-directional route",
            });
        }
        let (ns, nt) = self.operator.dimensions();
        let np = self.nodes.len().pow(3);
        let span = np * ns;
        let per_group = np.saturating_mul(nt).saturating_mul(span);
        let n_groups = self.translations.len();
        let bytes = n_groups
            .saturating_mul(per_group)
            .saturating_mul(core::mem::size_of::<C64>());
        let refused = FmmError::WorkEnvelopeExceeded {
            operation: "complex M2L row cache bytes",
            requested: bytes,
            max: max_bytes,
        };
        if bytes > max_bytes {
            return Err(refused);
        }
        // Pre-validate exact reservation before evaluating any rows.
        let mut all_rows: Vec<Vec<C64>> = Vec::new();
        all_rows
            .try_reserve_exact(n_groups)
            .map_err(|_| refused.clone())?;
        for _ in 0..n_groups {
            let mut rows = Vec::new();
            rows.try_reserve_exact(per_group)
                .map_err(|_| refused.clone())?;
            all_rows.push(rows);
        }
        drop(all_rows);
        let fill_range = |g_start: usize, g_end: usize| -> Vec<Result<Vec<C64>, usize>> {
            let mut ga = vec![[0.0; 3]; np];
            let mut gb = vec![[0.0; 3]; np];
            let mut out = Vec::with_capacity(g_end - g_start);
            for g in g_start..g_end {
                let (a0, b0) = self.interactions[self.translations[g][0]];
                self.grid_into(a0, &mut ga);
                self.grid_into(b0, &mut gb);
                let mut rows = vec![C64::ZERO; per_group];
                let mut bad = None;
                'node: for (i, &x) in ga.iter().enumerate() {
                    let row = &mut rows[i * nt * span..(i + 1) * nt * span];
                    for (j, &y) in gb.iter().enumerate() {
                        let block = self.operator.block(x, y);
                        if block[..ns * nt].iter().any(|&z| !finite(z)) {
                            bad = Some(i);
                            break 'node;
                        }
                        for ta in 0..nt {
                            row[ta * span + ns * j..ta * span + ns * (j + 1)]
                                .copy_from_slice(&block[ns * ta..ns * (ta + 1)]);
                        }
                    }
                }
                out.push(match bad {
                    Some(i) => Err(i),
                    None => Ok(rows),
                });
            }
            out
        };
        let chunks = if let Some(pool) = &self.pool {
            let parts = (pool.workers() * 4).min(n_groups.max(1));
            let ranges = contiguous_ranges(0, n_groups, parts);
            pool.with_parked_crew_local(|parked| {
                run_ranges(ranges, "fs_fmm.cache_m2l_rows", Some(parked), fill_range)
            })
        } else {
            let ranges = contiguous_ranges(0, n_groups, 1);
            run_ranges::<(), _, _>(ranges, "fs_fmm.cache_m2l_rows", None, fill_range)
        };
        let mut final_rows = Vec::with_capacity(n_groups);
        for chunk in chunks {
            for item in chunk {
                match item {
                    Ok(rows) => final_rows.push(rows),
                    Err(index) => return Err(FmmError::NonFiniteOutput { index }),
                }
            }
        }
        self.m2l_rows = Some(final_rows);
        Ok(bytes)
    }

    /// Evaluate every adjacent-leaf pair once, in the exact order
    /// `potentials` consumes them, and reuse the values on every later pass.
    /// They are the same `pair` evaluations, so potentials are bit-identical
    /// with and without the cache. Returns the cache size in bytes.
    ///
    /// # Errors
    /// `WorkEnvelopeExceeded` when the cache would exceed `max_bytes` or
    /// cannot be reserved; the engine then stays uncached. `ComplexRequest`
    /// on the directional route, which owns a different near partition.
    pub fn cache_near_field(&mut self, max_bytes: usize) -> Result<usize, FmmError> {
        if self.directional.is_some() || self.far_field_only {
            return Err(FmmError::ComplexRequest {
                reason: "the near-field cache applies only to the non-directional route with a near field",
            });
        }
        let layout = self.layout.as_ref().expect("non-directional tree layout");
        let mut count = 0usize;
        for (l, &c) in layout.leaves.iter().enumerate() {
            let n_t = layout.points[c].len();
            for &nbr in &layout.leaf_neighbors[l] {
                count = count.saturating_add(n_t.saturating_mul(layout.points[nbr].len()));
            }
            // The cell is its own neighbour; its t == s pairs are excluded.
            count = count.saturating_sub(n_t);
        }
        let bytes = count.saturating_mul(core::mem::size_of::<C64>());
        let refused = FmmError::WorkEnvelopeExceeded {
            operation: "complex near-field cache bytes",
            requested: bytes,
            max: max_bytes,
        };
        if bytes > max_bytes {
            return Err(refused);
        }
        let mut values = Vec::new();
        values.try_reserve_exact(count).map_err(|_| refused)?;
        if let Some(pool) = &self.pool {
            let n_leaves = layout.leaves.len();
            let parts = (pool.workers() * 4).min(n_leaves.max(1));
            let ranges = contiguous_ranges(0, n_leaves, parts);
            let chunks = pool.with_parked_crew_local(|parked| {
                run_ranges(
                    ranges,
                    "fs_fmm.cache_near_field",
                    Some(parked),
                    |l_start, l_end| {
                        let cap = if l_end < n_leaves {
                            layout.leaf_near_offsets[l_end] - layout.leaf_near_offsets[l_start]
                        } else {
                            count - layout.leaf_near_offsets[l_start]
                        };
                        let mut buf = Vec::with_capacity(cap);
                        for l in l_start..l_end {
                            let pts = &layout.points[layout.leaves[l]];
                            for &nbr in &layout.leaf_neighbors[l] {
                                for &t in pts {
                                    for &s in &layout.points[nbr] {
                                        if t != s {
                                            buf.push(self.pair(t, s));
                                        }
                                    }
                                }
                            }
                        }
                        buf
                    },
                )
            });
            for chunk in chunks {
                values.extend_from_slice(&chunk);
            }
        } else {
            for (l, &c) in layout.leaves.iter().enumerate() {
                let pts = &layout.points[c];
                for &nbr in &layout.leaf_neighbors[l] {
                    for &t in pts {
                        for &s in &layout.points[nbr] {
                            if t != s {
                                values.push(self.pair(t, s));
                            }
                        }
                    }
                }
            }
        }
        self.near = Some(values);
        Ok(bytes)
    }

    fn pair(&self, t: usize, s: usize) -> C64 {
        // Keep direct/near evaluation on the original analytic point kernel;
        // it must not inherit cancellation in the far-field moment split.
        if let Operator::Gradient(kernel) = &self.operator {
            return kernel.eval(self.geometry.points[t], self.geometry.points[s]);
        }
        let block = self
            .operator
            .block(self.geometry.points[t], self.geometry.points[s]);
        let (ns, nt) = self.operator.dimensions();
        let mut value = C64::ZERO;
        for a in 0..nt {
            for b in 0..ns {
                value = value
                    + block[ns * a + b].scale(self.target_weight(t, a) * self.source_weight(s, b));
            }
        }
        value
    }

    /// Bounded O(N²) oracle, excluding equal indices. It is never used as a
    /// substitute for FMM potentials or to conceal an unqualified regime.
    pub fn direct(&self, charges: &[C64]) -> Result<Vec<C64>, FmmError> {
        self.validate_charges(charges)?;
        if charges.len() > MAX_DIRECT_POINTS {
            return Err(FmmError::WorkEnvelopeExceeded {
                operation: "complex direct pair",
                requested: charges.len().saturating_mul(charges.len()),
                max: MAX_DIRECT_POINTS * MAX_DIRECT_POINTS,
            });
        }
        let mut out = vec![C64::ZERO; charges.len()];
        for (t, slot) in out.iter_mut().enumerate() {
            for (s, &q) in charges.iter().enumerate() {
                if t != s {
                    *slot = *slot + self.pair(t, s) * q;
                }
            }
        }
        validate_output(out)
    }

    /// Root-box side in coordinate units, including the existing 1e-9 padding.
    #[must_use]
    pub fn root_box_size(&self) -> f64 {
        self.geometry.side
    }

    /// Side of the leaf cells in coordinate units. A point pair closer than
    /// this always falls in the adjacent-leaf direct sum.
    #[must_use]
    pub fn leaf_box_size(&self) -> f64 {
        self.geometry.side / f64::from(1u32 << self.geometry.max_level)
    }

    /// Nonempty direct-interaction leaf groups, in the matvec's fixed tree order.
    /// Every point occurs exactly once. A consumer may subdivide these groups
    /// for a bounded block-Jacobi preconditioner without rebuilding the tree.
    pub fn near_field_blocks(&self) -> impl Iterator<Item = &[usize]> {
        self.geometry
            .cells
            .values()
            .filter(|cell| cell.leaf)
            .map(|cell| cell.points.as_slice())
    }

    /// For each leaf of [`Self::near_field_blocks`], in that order, the
    /// ascending indices (in that same order) of the leaves its points pair
    /// with in the adjacent-leaf direct sum, itself included. These are
    /// exactly the pairs [`Self::far_potentials`] omits. Directional owners
    /// return their actual dual-tree leaf pairs, which need not be adjacent.
    #[must_use]
    pub fn near_field_neighbor_leaves(&self) -> Vec<Vec<usize>> {
        if let Some(plan) = &self.directional {
            return plan.near_field_neighbor_leaves(self);
        }
        let leaves: BTreeMap<CellKey, usize> = self
            .geometry
            .cells
            .iter()
            .filter(|(_, cell)| cell.leaf)
            .enumerate()
            .map(|(i, (&key, _))| (key, i))
            .collect();
        leaves
            .keys()
            .map(|&key| {
                (0..27i64)
                    .filter_map(|o| {
                        let n = [
                            i64::from(key.1) + o / 9 - 1,
                            i64::from(key.2) + (o / 3) % 3 - 1,
                            i64::from(key.3) + o % 3 - 1,
                        ];
                        if n.iter().any(|&v| v < 0) {
                            return None;
                        }
                        leaves
                            .get(&(key.0, n[0] as u32, n[1] as u32, n[2] as u32))
                            .copied()
                    })
                    .collect()
            })
            .collect()
    }

    /// JSON tree/work statistics; coefficient slots are counted in C64 units.
    #[must_use]
    pub fn stats(&self) -> String {
        if let Some(plan) = &self.directional {
            return plan.stats.to_json();
        }
        format!(
            "{{\"tree\":{},\"m2l_pairs\":{},\"m2l_kernel_blocks\":{},\"complex_coefficient_slots\":{},\"near_cache_bytes\":{},\"m2l_cache_bytes\":{}}}",
            self.geometry.stats(),
            self.interactions.len(),
            self.translations.len(),
            self.coefficient_slots,
            self.near
                .as_ref()
                .map_or(0, |v| v.len() * core::mem::size_of::<C64>()),
            self.m2l_rows.as_ref().map_or(0, |rows| {
                rows.iter().map(Vec::len).sum::<usize>() * core::mem::size_of::<C64>()
            })
        )
    }
}

/// The uniform tree [`Fmm::new`] builds, without its direct-sum pair
/// admission, which a far-field-only engine never runs. Every other admission
/// is [`Fmm::validate_request`]'s, and leaves use the shared `point_leaves`
/// rule, so the partition is `Fmm::new`'s (the real engine stays untouched).
fn far_field_tree(points: Vec<[f64; 3]>, leaf_cap: usize) -> Result<Fmm<'static>, FmmError> {
    Fmm::validate_request(&points, MIN_INTERPOLATION_ORDER, leaf_cap)?;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &points {
        for c in 0..3 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
    }
    let side = (hi[0] - lo[0])
        .max(hi[1] - lo[1])
        .max(hi[2] - lo[2])
        .max(1e-12)
        * (1.0 + 1e-9);
    let depth = ((points.len() as f64 / leaf_cap as f64).max(1.0).ln() / (8.0f64).ln()).ceil();
    let max_level = (depth as u32).clamp(1, 6);
    let n_side = 1u32 << max_level;
    let mut cells = point_leaves(&points, lo, side / f64::from(n_side), max_level, n_side);
    let leaves: Vec<CellKey> = cells.keys().copied().collect();
    for mut key in leaves {
        while key.0 > 0 {
            key = (key.0 - 1, key.1 >> 1, key.2 >> 1, key.3 >> 1);
            cells.entry(key).or_insert_with(|| crate::Cell {
                points: Vec::new(),
                leaf: false,
            });
        }
    }
    Ok(Fmm {
        kernel: &Laplace3d,
        points,
        order: MIN_INTERPOLATION_ORDER,
        max_level,
        cells,
        lo,
        side,
    })
}

fn finite(z: C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// The M2L dot product, run with AVX2 codegen where the CPU has it
/// ([`avx2`]); bit-identical to [`dot_body`] on every CPU.
fn dot(a: &[C64], b: &[C64]) -> C64 {
    avx2::dot(a, b)
}

/// Complex dot product in four fixed interleaved partial sums with unfused
/// IEEE products. The order is fixed, so the result is bit-identical on every
/// ISA. The fused `C64` product calls libm `fma` per term when the target
/// lacks FMA, and that call dominated the M2L pass. The interpolation error
/// dwarfs the rounding difference.
#[inline(always)]
#[allow(clippy::inline_always)] // must inline INTO the avx2 capsule's target_feature fn
fn dot_body(a: &[C64], b: &[C64]) -> C64 {
    let (mut re, mut im) = ([0.0f64; 4], [0.0f64; 4]);
    let (a4, b4) = (a.chunks_exact(4), b.chunks_exact(4));
    let (ar, br) = (a4.remainder(), b4.remainder());
    for (x, y) in a4.zip(b4) {
        for lane in 0..4 {
            re[lane] += x[lane].re * y[lane].re - x[lane].im * y[lane].im;
            im[lane] += x[lane].re * y[lane].im + x[lane].im * y[lane].re;
        }
    }
    for (x, y) in ar.iter().zip(br) {
        re[0] += x.re * y.re - x.im * y.im;
        im[0] += x.re * y.im + x.im * y.re;
    }
    C64::new(
        (re[0] + re[1]) + (re[2] + re[3]),
        (im[0] + im[1]) + (im[2] + im[3]),
    )
}

fn validate_output(out: Vec<C64>) -> Result<Vec<C64>, FmmError> {
    if let Some(index) = out.iter().position(|&z| !finite(z)) {
        return Err(FmmError::NonFiniteOutput { index });
    }
    Ok(out)
}

#[cfg(test)]
mod near_block_tests {
    use super::*;

    #[test]
    fn near_blocks_partition_indices_in_fixed_order() {
        let points = (0..40)
            .map(|i| [f64::from(i % 5), f64::from((i / 5) % 4), f64::from(i / 20)])
            .collect();
        let kernel = crate::HelmholtzSingle { k: 0.25 };
        let op = FmmC64::new(&kernel, points, 2, 4).unwrap();
        let first: Vec<_> = op.near_field_blocks().map(<[usize]>::to_vec).collect();
        assert_eq!(
            first,
            op.near_field_blocks()
                .map(<[usize]>::to_vec)
                .collect::<Vec<_>>()
        );
        assert!(first.len() > 1 && first.iter().all(|block| !block.is_empty()));
        let mut indices: Vec<_> = first.into_iter().flatten().collect();
        indices.sort_unstable();
        assert_eq!(indices, (0..40).collect::<Vec<_>>());
    }
}
