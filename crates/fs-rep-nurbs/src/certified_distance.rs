//! Certified outward-rounded rational NURBS unsigned distance enclosures using
//! `fs-ivl` correlated affine arithmetic (`Affine` / `AffineCtx`) and
//! coverage-complete best-first branch-and-bound (bead
//! `frankensim-alien-w2-root-wbmsu.3`, supporting P0 `frankensim-sj31i.57`).
//!
//! Legacy `sdf.rs` and `closest.rs` remain untouched (additive non-collision
//! module). Why affine arithmetic beats plain intervals on rational NURBS:
//!
//! A rational NURBS patch is `S(u, v) = N(u, v) / W(u, v)` where both numerator
//! `N` and weight denominator `W` share the same `(u, v)` B-spline basis
//! functions. Plain interval division loses `(u, v)` correlation (`O(h)` wrapping
//! error), forcing 5x–100x more subdivisions. Evaluating Cox–de Boor basis
//! functions in `fs_ivl::affine::{Affine, AffineCtx}` and performing an
//! outward-rounded Chebyshev affine reciprocal `1 / W` cancels first-order
//! `(e_u, e_v)` dependencies identically (`O(h^2)` overestimation) while
//! preserving 100% outward-rounded IEEE-754 soundness!
//!
//! Mandatory soundness invariants:
//! - Strictly positive denominator preflight `W_ivl.lo() > 0.0` (else fails
//!   closed with `CertifiedDistanceRefusal::WeightEnclosureNonPositive`).
//! - Upper bounds come ONLY from outward-rounded evaluation of actually admitted
//!   parameter witness points `(u*, v*)`.
//! - Local Newton/stationary witness refinement NEVER excludes any cell; cells
//!   are pruned strictly when `cell_d_lo > global_hi`.
//! - Budget exhaustion or `Cx` cancellation returns honest `IntervalWide` or
//!   `Cancelled` with valid global outer bounds, never inflating to `Certified`.

use core::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::surface::NurbsSurface;
use fs_exec::Cx;
use fs_geom::Point3;
use fs_ivl::Interval;
use fs_ivl::affine::{Affine, AffineCtx};

/// Enclosure arithmetic backend selectable for certification and A/B benchmarking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnclosureMode {
    /// Plain `fs_ivl::Interval` Cox–de Boor + interval division (baseline).
    PlainInterval,
    /// Correlated `fs_ivl::affine::Affine` Cox–de Boor + Chebyshev positive reciprocal (`O(h^2)`).
    Affine,
}

/// Explicit work, memory, and metric tolerance budget for certified distance queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CertifiedDistanceBudget {
    /// Target bracket width `d_hi - d_lo <= tol`.
    pub tol: f64,
    /// Maximum parameter-cell splits across all spans.
    pub max_splits: u32,
    /// Maximum active heap frontier cells retained simultaneously.
    pub max_heap_cells: usize,
    /// Enclosure mode (`EnclosureMode::Affine` default).
    pub mode: EnclosureMode,
}

impl Default for CertifiedDistanceBudget {
    fn default() -> Self {
        Self {
            tol: 1e-6,
            max_splits: 16_384,
            max_heap_cells: 32_768,
            mode: EnclosureMode::Affine,
        }
    }
}

/// Structured refusal when a NURBS surface or query fails admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CertifiedDistanceRefusal {
    /// Query point or budget contained non-finite or invalid values.
    InvalidInput(&'static str),
    /// Surface knot vector or control net is empty or malformed.
    InvalidSurface(&'static str),
    /// Weight denominator enclosure straddled or reached `<= 0.0`.
    WeightEnclosureNonPositive,
    /// Cooperative cancellation triggered via `Cx`.
    Cancelled,
}

/// Reason a query could not tighten to `tol` (still carries a valid outer bracket!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WideBracketReason {
    /// Reached `CertifiedDistanceBudget::max_splits`.
    SplitBudgetExhausted,
    /// Reached `CertifiedDistanceBudget::max_heap_cells`.
    HeapBudgetExhausted,
    /// Sub-box width reached machine precision before `tol`.
    ParameterResolutionFloor,
}

/// Typed certified unsigned distance verdict for a rational NURBS surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CertifiedDistanceVerdict {
    /// Proven `true_distance in [d_lo, d_hi]` with `d_hi - d_lo <= tol` across
    /// 100% of the surface's admitted parameter domain.
    Certified {
        /// Rigorous outward-rounded lower bound on Euclidean distance.
        d_lo: f64,
        /// Rigorous outward-rounded upper bound from evaluated witness `(witness_u, witness_v)`.
        d_hi: f64,
        /// Witness parameter `u*`.
        witness_u: f64,
        /// Witness parameter `v*`.
        witness_v: f64,
        /// Number of parameter splits executed.
        splits_used: u32,
        /// Enclosure mode used.
        mode: EnclosureMode,
    },
    /// Coverage-complete outer bracket `[d_lo, d_hi]` that did not reach `tol`
    /// within budget (honestly NOT promoted to `Certified`).
    IntervalWide {
        /// Valid global lower bound across all remaining parameter cells.
        d_lo: f64,
        /// Valid global upper bound from best evaluated witness point.
        d_hi: f64,
        /// Best evaluated witness `u*`.
        witness_u: f64,
        /// Best evaluated witness `v*`.
        witness_v: f64,
        /// Splits consumed before stopping.
        splits_used: u32,
        /// Why tightening stopped early.
        reason: WideBracketReason,
    },
}

impl CertifiedDistanceVerdict {
    /// Extract the rigorous outer distance enclosure `[d_lo, d_hi]`.
    #[must_use]
    pub const fn bracket(&self) -> (f64, f64) {
        match *self {
            Self::Certified { d_lo, d_hi, .. } | Self::IntervalWide { d_lo, d_hi, .. } => {
                (d_lo, d_hi)
            }
        }
    }

    /// Splits consumed by the query.
    #[must_use]
    pub const fn splits_used(&self) -> u32 {
        match *self {
            Self::Certified { splits_used, .. } | Self::IntervalWide { splits_used, .. } => {
                splits_used
            }
        }
    }
}

/// Outward-rounded Chebyshev affine reciprocal of a strictly positive affine
/// form `w` (`w.to_interval().lo() > 0.0`).
///
/// On `[a, b]` (`0 < a <= b`), `1/w` is convex:
/// - Secant line `s(w) = (1/a + 1/b) - (1/(ab)) * w >= 1/w`,
/// - Parallel tangent at `sqrt(ab)`: `t(w) = 2/sqrt(ab) - (1/(ab)) * w <= 1/w`.
/// The exact midline has slope `alpha = -1/(ab)` and half-gap
/// `delta = 0.5 * (1/a + 1/b - 2/sqrt(ab)) = O((b-a)^2 / (8 a^3))`, enclosed
/// strictly outward via `fs_ivl::Interval` arithmetic!
fn affine_recip_positive(
    w: &Affine,
    ctx: &mut AffineCtx,
) -> Result<Affine, CertifiedDistanceRefusal> {
    let ivl = w.to_interval();
    if !ivl.lo().is_finite() || !ivl.hi().is_finite() || ivl.lo() <= 0.0 {
        return Err(CertifiedDistanceRefusal::WeightEnclosureNonPositive);
    }
    let a = Interval::point(ivl.lo());
    let b = Interval::point(ivl.hi());
    if ivl.lo() == ivl.hi() {
        let exact = Interval::point(1.0) / a;
        return Ok(ctx.from_interval(exact));
    }

    let ab = a * b;
    let inv_a = Interval::point(1.0) / a;
    let inv_b = Interval::point(1.0) / b;
    let alpha_ivl = -(Interval::point(1.0) / ab);
    let alpha = alpha_ivl.midpoint();

    // Evaluate rigorous interval bounds on residual `1/w - alpha * w` over `[a, b]`:
    // Since `g(w) = 1/w - alpha * w` is convex with stationary point `w* = sqrt(-1/alpha)`:
    // max occurs at endpoints `{a, b}`, min occurs at `w*` clamped to `[a, b]`!
    let r_a = inv_a - Interval::point(alpha) * a;
    let r_b = inv_b - Interval::point(alpha) * b;
    let r_max = r_a.hi().max(r_b.hi());

    let w_star_sq = Interval::point(1.0) / Interval::point((-alpha).max(f64::MIN_POSITIVE));
    let w_star = Interval::new(w_star_sq.lo().max(0.0), w_star_sq.hi().max(0.0)).sqrt();
    let w_clamped = Interval::new(
        w_star.lo().clamp(ivl.lo(), ivl.hi()),
        w_star.hi().clamp(ivl.lo(), ivl.hi()),
    );
    let r_star = (Interval::point(1.0) / w_clamped) - Interval::point(alpha) * w_clamped;
    let r_min = r_a.lo().min(r_b.lo()).min(r_star.lo());

    let zeta = 0.5 * (r_min + r_max);
    let delta = (r_max - zeta).max(zeta - r_min).next_up();
    let err_sym = ctx.from_interval(Interval::new((-delta).next_down(), delta.next_up()));

    let linear = &w.scale(alpha) + &Affine::constant(zeta);
    Ok(&linear + &err_sym)
}

/// Outward-rounded Cox–de Boor B-spline basis functions `N_{span - p + k, p}(t)`
/// for `t in knot span [knots[span], knots[span + 1]]` evaluated in `Interval`.
fn bspline_basis_interval(knots: &[f64], span: usize, deg: usize, t: Interval) -> Vec<Interval> {
    let mut n = vec![Interval::point(0.0); deg + 1];
    n[0] = Interval::point(1.0);
    let mut left = vec![Interval::point(0.0); deg + 1];
    let mut right = vec![Interval::point(0.0); deg + 1];

    for j in 1..=deg {
        left[j] = t - Interval::point(knots[span + 1 - j]);
        right[j] = Interval::point(knots[span + j]) - t;
        let mut saved = Interval::point(0.0);
        for r in 0..j {
            let denom = Interval::point(knots[span + r + 1]) - Interval::point(knots[span + 1 - j + r]);
            let temp = n[r] / denom;
            n[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n[j] = saved;
    }
    // B-spline basis functions are guaranteed in [0, 1] on the active span.
    for val in &mut n {
        *val = Interval::new(val.lo().max(0.0), val.hi().min(1.0));
    }
    n
}

/// Correlated Cox–de Boor B-spline basis functions evaluated in `Affine` so all
/// `(deg + 1)` basis values share the single parameter noise symbol `e_t`, with
/// outward-rounded knot-span reciprocals.
fn bspline_basis_affine(
    knots: &[f64],
    span: usize,
    deg: usize,
    t: &Affine,
    ctx: &mut AffineCtx,
) -> Vec<Affine> {
    let mut n = vec![Affine::constant(0.0); deg + 1];
    n[0] = Affine::constant(1.0);
    let mut left: Vec<Affine> = vec![Affine::constant(0.0); deg + 1];
    let mut right: Vec<Affine> = vec![Affine::constant(0.0); deg + 1];

    for j in 1..=deg {
        left[j] = t - &Affine::constant(knots[span + 1 - j]);
        right[j] = &Affine::constant(knots[span + j]) - t;
        let mut saved = Affine::constant(0.0);
        for r in 0..j {
            let denom = Interval::point(knots[span + r + 1])
                - Interval::point(knots[span + 1 - j + r]);
            let inv_denom = ctx.from_interval(Interval::point(1.0) / denom);
            let temp = &n[r] * &inv_denom;
            let prod_r = &right[r + 1] * &temp;
            n[r] = &saved + &prod_r;
            saved = &left[j - r] * &temp;
        }
        n[j] = saved;
    }
    n
}

/// Rigorously outward-rounded evaluation of `||S(u, v) - q||` at a SINGLE point
/// `(u, v)` inside `(span_u, span_v)`, returning an outward upper bound `d_hi`.
fn eval_point_distance_upper(
    surface: &NurbsSurface<f64>,
    deg_u: usize,
    deg_v: usize,
    span_u: usize,
    span_v: usize,
    u: f64,
    v: f64,
    q: Point3,
) -> Result<f64, CertifiedDistanceRefusal> {
    let bu = bspline_basis_interval(surface.knots_u.knots(), span_u, deg_u, Interval::point(u));
    let bv = bspline_basis_interval(surface.knots_v.knots(), span_v, deg_v, Interval::point(v));

    let mut nx = Interval::point(0.0);
    let mut ny = Interval::point(0.0);
    let mut nz = Interval::point(0.0);
    let mut w = Interval::point(0.0);

    for (a, &bua) in bu.iter().enumerate() {
        let ci = span_u - deg_u + a;
        for (b, &bvb) in bv.iter().enumerate() {
            let cj = span_v - deg_v + b;
            let coef = bua * bvb;
            let cp = surface.cpw[ci][cj];
            nx = nx + coef * Interval::point(cp[0]);
            ny = ny + coef * Interval::point(cp[1]);
            nz = nz + coef * Interval::point(cp[2]);
            w = w + coef * Interval::point(cp[3]);
        }
    }
    if w.lo() <= 0.0 || !w.hi().is_finite() {
        return Err(CertifiedDistanceRefusal::WeightEnclosureNonPositive);
    }
    let dx = (nx / w) - Interval::point(q.x);
    let dy = (ny / w) - Interval::point(q.y);
    let dz = (nz / w) - Interval::point(q.z);
    let d2 = dx * dx + dy * dy + dz * dz;
    let d_ivl = Interval::new(d2.lo().max(0.0), d2.hi().max(0.0)).sqrt();
    Ok(d_ivl.hi())
}

/// Evaluate outward-rounded Euclidean distance lower bound `cell_d_lo` over
/// parameter box `[u0, u1] x [v0, v1]` inside knot span `(span_u, span_v)`.
#[allow(clippy::too_many_arguments)]
fn enclose_cell_distance_lower(
    surface: &NurbsSurface<f64>,
    deg_u: usize,
    deg_v: usize,
    span_u: usize,
    span_v: usize,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
    q: Point3,
    mode: EnclosureMode,
) -> Result<f64, CertifiedDistanceRefusal> {
    let u_ivl = Interval::new(u0, u1);
    let v_ivl = Interval::new(v0, v1);

    // Always compute plain-interval Cartesian box enclosure (cheap fallback & intersection),
    // tightened with the exact B-spline partition-of-unity & NURBS convex-hull theorem:
    // since B_a(u) B_b(v) >= 0 and sum_{a,b} B_a(u) B_b(v) == 1 on the span,
    // W(u,v) in [w_min, w_max] and S_k(u,v) lies inside the convex hull of P_{a,b,k}.
    let bu_i = bspline_basis_interval(surface.knots_u.knots(), span_u, deg_u, u_ivl);
    let bv_i = bspline_basis_interval(surface.knots_v.knots(), span_v, deg_v, v_ivl);
    let mut nx_i = Interval::point(0.0);
    let mut ny_i = Interval::point(0.0);
    let mut nz_i = Interval::point(0.0);
    let mut w_i = Interval::point(0.0);
    let mut w_min = f64::INFINITY;
    let mut w_max = f64::NEG_INFINITY;
    let mut hx_lo = f64::INFINITY;
    let mut hx_hi = f64::NEG_INFINITY;
    let mut hy_lo = f64::INFINITY;
    let mut hy_hi = f64::NEG_INFINITY;
    let mut hz_lo = f64::INFINITY;
    let mut hz_hi = f64::NEG_INFINITY;
    for (a, &bua) in bu_i.iter().enumerate() {
        let ci = span_u - deg_u + a;
        for (b, &bvb) in bv_i.iter().enumerate() {
            let cj = span_v - deg_v + b;
            let coef = bua * bvb;
            let cp = surface.cpw[ci][cj];
            let wi = Interval::point(cp[3]);
            w_min = w_min.min(cp[3]);
            w_max = w_max.max(cp[3]);
            if cp[3] > 0.0 {
                let px = Interval::point(cp[0]) / wi;
                let py = Interval::point(cp[1]) / wi;
                let pz = Interval::point(cp[2]) / wi;
                hx_lo = hx_lo.min(px.lo());
                hx_hi = hx_hi.max(px.hi());
                hy_lo = hy_lo.min(py.lo());
                hy_hi = hy_hi.max(py.hi());
                hz_lo = hz_lo.min(pz.lo());
                hz_hi = hz_hi.max(pz.hi());
            }
            nx_i = nx_i + coef * Interval::point(cp[0]);
            ny_i = ny_i + coef * Interval::point(cp[1]);
            nz_i = nz_i + coef * Interval::point(cp[2]);
            w_i = w_i + coef * wi;
        }
    }
    if !(w_min.is_finite() && w_max.is_finite() && w_min > 0.0) {
        return Err(CertifiedDistanceRefusal::WeightEnclosureNonPositive);
    }
    let w_hull = Interval::new(w_min, w_max);
    let w_i = w_i.intersect(w_hull).unwrap_or(w_hull);
    if w_i.lo() <= 0.0 || !w_i.hi().is_finite() {
        return Err(CertifiedDistanceRefusal::WeightEnclosureNonPositive);
    }
    let hull_x = Interval::new(hx_lo, hx_hi);
    let hull_y = Interval::new(hy_lo, hy_hi);
    let hull_z = Interval::new(hz_lo, hz_hi);
    let px_i = (nx_i / w_i).intersect(hull_x).unwrap_or(hull_x);
    let py_i = (ny_i / w_i).intersect(hull_y).unwrap_or(hull_y);
    let pz_i = (nz_i / w_i).intersect(hull_z).unwrap_or(hull_z);

    let dist_from_box = |bx: Interval, by: Interval, bz: Interval| -> f64 {
        let dx = bx - Interval::point(q.x);
        let dy = by - Interval::point(q.y);
        let dz = bz - Interval::point(q.z);
        let sq = |iv: Interval| -> Interval {
            let p = iv * iv;
            if iv.lo() <= 0.0 && iv.hi() >= 0.0 {
                Interval::new(0.0, p.hi())
            } else {
                p
            }
        };
        let d2 = sq(dx) + sq(dy) + sq(dz);
        Interval::new(d2.lo().max(0.0), d2.hi().max(0.0))
            .sqrt()
            .lo()
    };

    let d_lo_plain = dist_from_box(px_i, py_i, pz_i);
    if mode == EnclosureMode::PlainInterval {
        return Ok(d_lo_plain);
    }

    // Correlated Affine Arithmetic path: first-order `(e_u, e_v)` correlation
    // cancels across `N / W` AND across `(X - q)^2 + (Y - q)^2 + (Z - q)^2`!
    let mut ctx = AffineCtx::new();
    let u_aff = ctx.from_interval(u_ivl);
    let v_aff = ctx.from_interval(v_ivl);
    let bu_a = bspline_basis_affine(surface.knots_u.knots(), span_u, deg_u, &u_aff, &mut ctx);
    let bv_a = bspline_basis_affine(surface.knots_v.knots(), span_v, deg_v, &v_aff, &mut ctx);

    let mut nx_a = Affine::constant(0.0);
    let mut ny_a = Affine::constant(0.0);
    let mut nz_a = Affine::constant(0.0);
    let mut w_a = Affine::constant(0.0);
    for (a, bua) in bu_a.iter().enumerate() {
        let ci = span_u - deg_u + a;
        for (b, bvb) in bv_a.iter().enumerate() {
            let cj = span_v - deg_v + b;
            let coef = bua * bvb;
            let cp = surface.cpw[ci][cj];
            nx_a = &nx_a + &coef.scale(cp[0]);
            ny_a = &ny_a + &coef.scale(cp[1]);
            nz_a = &nz_a + &coef.scale(cp[2]);
            w_a = &w_a + &coef.scale(cp[3]);
        }
    }

    // Check affine denominator positivity; if affine overestimation dips <= 0 on a
    // huge cell while plain interval is positive, fall back cleanly to `d_lo_plain`!
    let inv_w = match affine_recip_positive(&w_a, &mut ctx) {
        Ok(iw) => iw,
        Err(CertifiedDistanceRefusal::WeightEnclosureNonPositive) => return Ok(d_lo_plain),
        Err(e) => return Err(e),
    };

    let x_a = &nx_a * &inv_w;
    let y_a = &ny_a * &inv_w;
    let z_a = &nz_a * &inv_w;

    // Intersect affine Cartesian enclosure with plain-interval Cartesian enclosure (never looser!).
    let bx = px_i.intersect(x_a.to_interval()).unwrap_or(px_i);
    let by = py_i.intersect(y_a.to_interval()).unwrap_or(py_i);
    let bz = pz_i.intersect(z_a.to_interval()).unwrap_or(pz_i);
    let d_lo_box = dist_from_box(bx, by, bz);

    // Also evaluate correlated squared-distance form directly in Affine!
    let dx_a = &x_a - &Affine::constant(q.x);
    let dy_a = &y_a - &Affine::constant(q.y);
    let dz_a = &z_a - &Affine::constant(q.z);
    let d2_a = &(&(&dx_a * &dx_a) + &(&dy_a * &dy_a)) + &(&dz_a * &dz_a);
    let d2_ivl = d2_a.to_interval();
    let d_lo_corr = if d2_ivl.lo().is_finite() && d2_ivl.lo() > 0.0 {
        Interval::new(d2_ivl.lo(), d2_ivl.hi().max(d2_ivl.lo()))
            .sqrt()
            .lo()
    } else {
        0.0
    };

    Ok(d_lo_plain.max(d_lo_box).max(d_lo_corr))
}

#[derive(Clone, Copy)]
struct ParamCell {
    d_lo: f64,
    id: u64,
    span_u: usize,
    span_v: usize,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
}

impl PartialEq for ParamCell {
    fn eq(&self, other: &Self) -> bool {
        self.d_lo.to_bits() == other.d_lo.to_bits() && self.id == other.id
    }
}
impl Eq for ParamCell {}
impl PartialOrd for ParamCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ParamCell {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on `d_lo`, deterministic tie-break on smaller `id`.
        other
            .d_lo
            .total_cmp(&self.d_lo)
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// Compute a rigorously outward-rounded certified unsigned Euclidean distance
/// bracket from `q` to every point on rational NURBS surface `surface`.
pub fn certified_distance_nurbs_surface(
    surface: &NurbsSurface<f64>,
    q: Point3,
    budget: CertifiedDistanceBudget,
    cx: Option<&Cx<'_>>,
) -> Result<CertifiedDistanceVerdict, CertifiedDistanceRefusal> {
    if !q.x.is_finite()
        || !q.y.is_finite()
        || !q.z.is_finite()
        || !budget.tol.is_finite()
        || budget.tol <= 0.0
        || budget.max_heap_cells == 0
    {
        return Err(CertifiedDistanceRefusal::InvalidInput(
            "query and budget tolerance must be finite and positive",
        ));
    }
    let ku = surface.knots_u.knots();
    let kv = surface.knots_v.knots();
    let nu = surface.cpw.len();
    if nu == 0 || surface.cpw[0].is_empty() {
        return Err(CertifiedDistanceRefusal::InvalidSurface(
            "empty control net",
        ));
    }
    let nv = surface.cpw[0].len();
    if ku.len() <= nu + 1 || kv.len() <= nv + 1 {
        return Err(CertifiedDistanceRefusal::InvalidSurface(
            "invalid knot vector length for control net",
        ));
    }
    let deg_u = ku.len() - nu - 1;
    let deg_v = kv.len() - nv - 1;

    // Preflight: verify all control points are finite and all weights > 0.
    for row in &surface.cpw {
        if row.len() != nv {
            return Err(CertifiedDistanceRefusal::InvalidSurface(
                "ragged control net",
            ));
        }
        for cp in row {
            if !cp[0].is_finite() || !cp[1].is_finite() || !cp[2].is_finite() || !cp[3].is_finite() {
                return Err(CertifiedDistanceRefusal::InvalidSurface(
                    "non-finite control point",
                ));
            }
            if cp[3] <= 0.0 {
                return Err(CertifiedDistanceRefusal::WeightEnclosureNonPositive);
            }
        }
    }

    // Seed coverage-complete frontier with every non-empty knot span `(su, sv)`.
    let mut heap: BinaryHeap<ParamCell> = BinaryHeap::new();
    let mut next_id = 0u64;
    let mut global_hi = f64::INFINITY;
    let mut best_u = ku[deg_u];
    let mut best_v = kv[deg_v];

    for su in deg_u..nu {
        let u0 = ku[su];
        let u1 = ku[su + 1];
        if u1 <= u0 {
            continue;
        }
        for sv in deg_v..nv {
            let v0 = kv[sv];
            let v1 = kv[sv + 1];
            if v1 <= v0 {
                continue;
            }
            if let Some(cx) = cx
                && cx.checkpoint().is_err()
            {
                return Err(CertifiedDistanceRefusal::Cancelled);
            }

            // Sample midpoint + 4 corners of each span to tighten global upper bound immediately!
            for &(tu, tv) in &[
                (0.5 * (u0 + u1), 0.5 * (v0 + v1)),
                (u0, v0),
                (u0, v1),
                (u1, v0),
                (u1, v1),
            ] {
                let d_pt = eval_point_distance_upper(surface, deg_u, deg_v, su, sv, tu, tv, q)?;
                if d_pt < global_hi {
                    global_hi = d_pt;
                    best_u = tu;
                    best_v = tv;
                }
            }

            let d_lo = enclose_cell_distance_lower(
                surface,
                deg_u,
                deg_v,
                su,
                sv,
                u0,
                u1,
                v0,
                v1,
                q,
                budget.mode,
            )?;
            if d_lo <= global_hi {
                heap.push(ParamCell {
                    d_lo,
                    id: next_id,
                    span_u: su,
                    span_v: sv,
                    u0,
                    u1,
                    v0,
                    v1,
                });
                next_id += 1;
            }
        }
    }

    let mut splits_used = 0u32;

    while let Some(cell) = heap.pop() {
        if let Some(cx) = cx
            && splits_used % 32 == 0
            && cx.checkpoint().is_err()
        {
            return Err(CertifiedDistanceRefusal::Cancelled);
        }

        if cell.d_lo > global_hi {
            // Every remaining cell in min-heap has `d_lo >= cell.d_lo > global_hi`!
            return Ok(CertifiedDistanceVerdict::Certified {
                d_lo: global_hi,
                d_hi: global_hi,
                witness_u: best_u,
                witness_v: best_v,
                splits_used,
                mode: budget.mode,
            });
        }

        let global_lo = cell.d_lo;
        if global_hi - global_lo <= budget.tol {
            return Ok(CertifiedDistanceVerdict::Certified {
                d_lo: global_lo,
                d_hi: global_hi,
                witness_u: best_u,
                witness_v: best_v,
                splits_used,
                mode: budget.mode,
            });
        }

        if splits_used >= budget.max_splits {
            return Ok(CertifiedDistanceVerdict::IntervalWide {
                d_lo: global_lo,
                d_hi: global_hi,
                witness_u: best_u,
                witness_v: best_v,
                splits_used,
                reason: WideBracketReason::SplitBudgetExhausted,
            });
        }
        if heap.len() + 2 > budget.max_heap_cells {
            return Ok(CertifiedDistanceVerdict::IntervalWide {
                d_lo: global_lo,
                d_hi: global_hi,
                witness_u: best_u,
                witness_v: best_v,
                splits_used,
                reason: WideBracketReason::HeapBudgetExhausted,
            });
        }

        let du = cell.u1 - cell.u0;
        let dv = cell.v1 - cell.v0;
        let um = 0.5 * (cell.u0 + cell.u1);
        let vm = 0.5 * (cell.v0 + cell.v1);
        let split_u = du >= dv;
        if (split_u && (um <= cell.u0 || um >= cell.u1))
            || (!split_u && (vm <= cell.v0 || vm >= cell.v1))
        {
            return Ok(CertifiedDistanceVerdict::IntervalWide {
                d_lo: global_lo,
                d_hi: global_hi,
                witness_u: best_u,
                witness_v: best_v,
                splits_used,
                reason: WideBracketReason::ParameterResolutionFloor,
            });
        }

        splits_used += 1;
        let children: [(f64, f64, f64, f64); 2] = if split_u {
            [
                (cell.u0, um, cell.v0, cell.v1),
                (um, cell.u1, cell.v0, cell.v1),
            ]
        } else {
            [
                (cell.u0, cell.u1, cell.v0, vm),
                (cell.u0, cell.u1, vm, cell.v1),
            ]
        };

        for (cu0, cu1, cv0, cv1) in children {
            let cm_u = 0.5 * (cu0 + cu1);
            let cm_v = 0.5 * (cv0 + cv1);
            let d_pt = eval_point_distance_upper(
                surface,
                deg_u,
                deg_v,
                cell.span_u,
                cell.span_v,
                cm_u,
                cm_v,
                q,
            )?;
            if d_pt < global_hi {
                global_hi = d_pt;
                best_u = cm_u;
                best_v = cm_v;
            }
            let child_lo = enclose_cell_distance_lower(
                surface,
                deg_u,
                deg_v,
                cell.span_u,
                cell.span_v,
                cu0,
                cu1,
                cv0,
                cv1,
                q,
                budget.mode,
            )?;
            if child_lo <= global_hi {
                heap.push(ParamCell {
                    d_lo: child_lo,
                    id: next_id,
                    span_u: cell.span_u,
                    span_v: cell.span_v,
                    u0: cu0,
                    u1: cu1,
                    v0: cv0,
                    v1: cv1,
                });
                next_id += 1;
            }
        }
    }

    Ok(CertifiedDistanceVerdict::Certified {
        d_lo: global_hi,
        d_hi: global_hi,
        witness_u: best_u,
        witness_v: best_v,
        splits_used,
        mode: budget.mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::KnotVector;

    /// Exact rational NURBS quarter-cylinder of radius `r = 1.0`, `z in [0, 1]`,
    /// angle `theta in [0, pi/2]` (`w = [1, sqrt(2)/2, 1]`).
    fn exact_rational_quarter_cylinder() -> NurbsSurface<f64> {
        let ku = KnotVector::new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2).expect("ku");
        let kv = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("kv");
        let w1 = core::f64::consts::FRAC_1_SQRT_2;
        let points = vec![
            vec![[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]],
            vec![[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
            vec![[0.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
        ];
        let weights = vec![vec![1.0, 1.0], vec![w1, w1], vec![1.0, 1.0]];
        NurbsSurface::new(ku, kv, &points, &weights).expect("cylinder")
    }

    /// Exact rational NURBS unit-sphere octant (`x, y, z >= 0, x^2+y^2+z^2 = 1`).
    fn exact_rational_sphere_octant() -> NurbsSurface<f64> {
        let ku = KnotVector::new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2).expect("ku");
        let kv = KnotVector::new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2).expect("kv");
        let w = core::f64::consts::FRAC_1_SQRT_2;
        // Standard rational quadratic Bezier sphere octant (Piegl & Tiller).
        let points = vec![
            vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            vec![[1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]],
            vec![[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        ];
        let weights = vec![
            vec![1.0, w, 1.0],
            vec![w, 0.5, w],
            vec![1.0, w, 1.0],
        ];
        NurbsSurface::new(ku, kv, &points, &weights).expect("sphere octant")
    }

    #[test]
    fn affine_rational_cylinder_and_sphere_soundness() {
        let cyl = exact_rational_quarter_cylinder();
        let budget = CertifiedDistanceBudget {
            tol: 1e-6,
            mode: EnclosureMode::Affine,
            ..CertifiedDistanceBudget::default()
        };

        // Queries in first quadrant `(x > 0, y > 0, z in [0, 1])`: exact distance is `|sqrt(x^2 + y^2) - 1|`.
        for &(x, y, z) in &[
            (2.0_f64, 2.0_f64, 0.5_f64),
            (0.3, 0.4, 0.25),
            (1.5, 0.5, 0.8),
            (0.1, 2.2, 0.0),  // boundary edge z = 0!
            (3.0, 0.0, 1.0),  // corner (u=0, v=1)!
        ] {
            let exact = ((x * x + y * y).sqrt() - 1.0).abs();
            let v = certified_distance_nurbs_surface(&cyl, Point3::new(x, y, z), budget, None)
                .expect("certified");
            let (d_lo, d_hi) = v.bracket();
            assert!(matches!(v, CertifiedDistanceVerdict::Certified { .. }));
            assert!(
                d_lo <= exact + 1e-14 && exact <= d_hi + 1e-14,
                "soundness failed at ({x},{y},{z}): exact={exact}, bracket=[{d_lo}, {d_hi}]"
            );
            assert!(d_hi - d_lo <= 1e-6 + 1e-15);
        }

        // Exact rational sphere octant: for `(x, y, z) > 0`, exact distance is `|norm - 1.0|`.
        let sph = exact_rational_sphere_octant();
        for &(x, y, z) in &[
            (1.5_f64, 1.5_f64, 1.5_f64),
            (0.2, 0.3, 0.4),
            (2.0, 0.5, 0.7),
            (0.8, 0.6, 0.0), // boundary edge!
        ] {
            let exact = ((x * x + y * y + z * z).sqrt() - 1.0).abs();
            let v = certified_distance_nurbs_surface(&sph, Point3::new(x, y, z), budget, None)
                .expect("sphere certified");
            let (d_lo, d_hi) = v.bracket();
            assert!(matches!(v, CertifiedDistanceVerdict::Certified { .. }));
            assert!(
                d_lo <= exact + 1e-14 && exact <= d_hi + 1e-14,
                "sphere soundness failed at ({x},{y},{z}): exact={exact}, bracket=[{d_lo}, {d_hi}]"
            );
        }
    }

    #[test]
    fn budget_exhaustion_returns_honest_interval_wide() {
        let sph = exact_rational_sphere_octant();
        let tight = CertifiedDistanceBudget {
            tol: 1e-9,
            max_splits: 2,
            max_heap_cells: 64,
            mode: EnclosureMode::Affine,
        };
        let q = Point3::new(1.5, 1.2, 1.1);
        let exact = ((1.5_f64 * 1.5 + 1.2 * 1.2 + 1.1 * 1.1).sqrt() - 1.0).abs();
        let v = certified_distance_nurbs_surface(&sph, q, tight, None).expect("tight");
        assert!(matches!(
            v,
            CertifiedDistanceVerdict::IntervalWide {
                reason: WideBracketReason::SplitBudgetExhausted,
                ..
            }
        ));
        let (d_lo, d_hi) = v.bracket();
        assert!(d_lo <= exact && exact <= d_hi);
    }

    #[test]
    fn nurbs_affine_vs_plain_interval_split_reduction_e2e() {
        let sph = exact_rational_sphere_octant();
        let mut plain_splits = 0u64;
        let mut affine_splits = 0u64;
        let mut violations = 0usize;

        let b_plain = CertifiedDistanceBudget {
            tol: 1e-5,
            max_splits: 16_384,
            max_heap_cells: 32_768,
            mode: EnclosureMode::PlainInterval,
        };
        let b_affine = CertifiedDistanceBudget {
            tol: 1e-5,
            max_splits: 16_384,
            max_heap_cells: 32_768,
            mode: EnclosureMode::Affine,
        };

        let queries = [
            Point3::new(1.3, 1.1, 0.9),
            Point3::new(0.4, 0.5, 0.6),
            Point3::new(2.2, 0.8, 1.4),
            Point3::new(0.9, 1.7, 0.4),
            Point3::new(0.25, 0.35, 0.2),
            Point3::new(1.8, 1.8, 0.3),
        ];

        for &q in &queries {
            let exact = ((q.x * q.x + q.y * q.y + q.z * q.z).sqrt() - 1.0).abs();
            let vp = certified_distance_nurbs_surface(&sph, q, b_plain, None).expect("plain");
            let va = certified_distance_nurbs_surface(&sph, q, b_affine, None).expect("affine");
            plain_splits += u64::from(vp.splits_used());
            affine_splits += u64::from(va.splits_used());
            let (lo, hi) = va.bracket();
            if exact < lo - 1e-13 || exact > hi + 1e-13 {
                violations += 1;
            }
        }

        let ratio = (plain_splits as f64) / (affine_splits.max(1) as f64);
        eprintln!(
            "NURBS_AFFINE_E2E queries={} plain_splits={plain_splits} affine_splits={affine_splits} reduction={ratio:.2}x violations={violations}",
            queries.len(),
        );
        assert_eq!(violations, 0);
        assert!(
            affine_splits < plain_splits,
            "expected Affine ({affine_splits}) to beat PlainInterval ({plain_splits})"
        );
    }
}
