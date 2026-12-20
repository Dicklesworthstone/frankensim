//! Affine-arithmetic range enclosure pass for `fs-cutfem::csg3` smooth blends
//! (bead `frankensim-alien-w2-root-wbmsu.5`).
//!
//! Eliminates interval dependency/wrapping blowup on smooth CSG blends
//! (`gap = b - a`, `h = clamp((k - |gap|) / k, 0, 1)`, `min(a,b) - 0.25 k h^2`)
//! and tilted planes by propagating correlated spatial noise symbols
//! `(e_x, e_y, e_z)` through `fs_ivl::affine::{Affine, AffineCtx}`.
//!
//! **Monotone Tightening & Containment Guarantee**: every affine range is
//! intersected with the legacy `fs_ivl::Interval` range (`final = affine ∩ ivl`),
//! guaranteeing that [`CsgDomain3::enclose_affine`] is **never looser** than
//! [`CutSdf3::enclose`] while preserving 100% outward-rounded containment.

use crate::CutSdf3;
use crate::csg3::{CsgDomain3, CsgOp3, Node};
use fs_ivl::Interval;
use fs_ivl::affine::{Affine, AffineCtx};

/// Hard ceiling on newly introduced linearization noise symbols per evaluation.
/// Excess nonlinear residuals are collapsed into outward interval slack.
pub const MAX_CSG3_AFFINE_SYMBOLS: usize = 128;

/// Grid classification tightening report comparing plain `Interval` vs `Affine`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsgCellClassificationStats {
    /// Total cells classified.
    pub total_cells: usize,
    /// Cells classified as `Cut` (`0 in interval`) by legacy plain `Interval`.
    pub interval_cut_cells: usize,
    /// Cells classified as `Cut` (`0 in interval`) by `Csg3Affine`.
    pub affine_cut_cells: usize,
    /// False `Cut` cells eliminated (`interval_cut_cells - affine_cut_cells`).
    pub false_cut_cells_eliminated: usize,
    /// Maximum width reduction factor `interval_width / affine_width` observed.
    pub max_width_reduction: f64,
    /// Mean width ratio `sum(interval_width) / sum(affine_width)`.
    pub mean_width_reduction: f64,
}

#[inline]
fn add_error_box(a: &Affine, half_err: f64, ctx: &mut AffineCtx, sym_count: &mut usize) -> Affine {
    if half_err <= 0.0 {
        return a.clone();
    }
    if !half_err.is_finite() {
        return ctx.from_interval(Interval::WHOLE);
    }
    let err_ivl = Interval::new((-half_err).next_down(), half_err.next_up());
    if *sym_count < MAX_CSG3_AFFINE_SYMBOLS {
        *sym_count += 1;
        let noise = ctx.from_interval(err_ivl);
        a + &noise
    } else {
        // Condense to anonymous outward interval slack when symbol cap is reached.
        let combined = a.to_interval() + err_ivl;
        ctx.from_interval(combined)
    }
}

/// Outward-rounded Chebyshev affine linearization of `|x|`.
fn affine_abs(x: &Affine, ctx: &mut AffineCtx, sym_count: &mut usize) -> Affine {
    let ivl = x.to_interval();
    if ivl.lo() >= 0.0 {
        return x.clone();
    }
    if ivl.hi() <= 0.0 {
        return -x;
    }
    // `x` straddles 0: `[a, b]` with `a < 0 < b`.
    // Exact secant through `(a, -a)` and `(b, b)` has slope `m = (b + a) / (b - a)`
    // and maximum vertical gap at `0` equal to `g = -2 a b / (b - a) > 0`.
    // Midline: `m * x + g / 2`, max absolute error: `g / 2`!
    let a_ivl = Interval::point(ivl.lo());
    let b_ivl = Interval::point(ivl.hi());
    let span = b_ivl - a_ivl;
    let slope_ivl = (b_ivl + a_ivl) / span;
    let slope = slope_ivl.midpoint();
    // Sound rigorous error bound evaluated via outward interval arithmetic over the
    // 3 critical points of `|t| - (slope * t + c)`: `{a, 0, b}`.
    // At t=0: `|0| - slope*0 = 0`; at t=a: `-a - slope*a`; at t=b: `b - slope*b`.
    let r_a = (-a_ivl) - Interval::point(slope) * a_ivl;
    let r_0 = Interval::point(0.0);
    let r_b = b_ivl - Interval::point(slope) * b_ivl;
    let r_lo = r_a.lo().min(r_0.lo()).min(r_b.lo());
    let r_hi = r_a.hi().max(r_0.hi()).max(r_b.hi());
    let offset = 0.5 * (r_lo + r_hi);
    let delta = (r_hi - offset).max(offset - r_lo).next_up();

    let lin = &x.scale(slope) + &Affine::constant(offset);
    add_error_box(&lin, delta, ctx, sym_count)
}

/// Outward-rounded affine linearization of `clamp(x, 0, 1)`.
fn affine_clamp_unit(x: &Affine, ctx: &mut AffineCtx, sym_count: &mut usize) -> Affine {
    let ivl = x.to_interval();
    if ivl.hi() <= 0.0 {
        return Affine::constant(0.0);
    }
    if ivl.lo() >= 1.0 {
        return Affine::constant(1.0);
    }
    if ivl.lo() >= 0.0 && ivl.hi() <= 1.0 {
        return x.clone();
    }
    // Secant slope over `[a, b]` between `(a, clamp(a))` and `(b, clamp(b))`.
    let a = ivl.lo();
    let b = ivl.hi();
    let fa = a.clamp(0.0, 1.0);
    let fb = b.clamp(0.0, 1.0);
    let slope = if b > a { ((fb - fa) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
    // Residual `clamp(t,0,1) - slope*t` is piecewise linear with breakpoints at `{a, 0, 1, b}`!
    let mut r_lo = f64::INFINITY;
    let mut r_hi = f64::NEG_INFINITY;
    for pt in [a, b, 0.0, 1.0] {
        if pt >= a && pt <= b {
            let f_pt = Interval::point(pt.clamp(0.0, 1.0));
            let res = f_pt - Interval::point(slope) * Interval::point(pt);
            r_lo = r_lo.min(res.lo());
            r_hi = r_hi.max(res.hi());
        }
    }
    let offset = 0.5 * (r_lo + r_hi);
    let delta = (r_hi - offset).max(offset - r_lo).next_up();
    let lin = &x.scale(slope) + &Affine::constant(offset);
    add_error_box(&lin, delta, ctx, sym_count)
}

/// Exact affine identity `min(a, b) = 0.5 * (a + b - |b - a|)` followed by
/// smooth polynomial fillet `- 0.25 * blend * h^2`, preserving full `(e_x, e_y, e_z)`
/// correlation cancellation across `gap = b - a`!
fn affine_smooth_min(
    a: &Affine,
    b: &Affine,
    blend: f64,
    ctx: &mut AffineCtx,
    sym_count: &mut usize,
) -> Affine {
    let ia = a.to_interval();
    let ib = b.to_interval();
    // Exact disjoint fast paths (zero blend activation!).
    if ia.hi() + blend <= ib.lo() {
        return a.clone();
    }
    if ib.hi() + blend <= ia.lo() {
        return b.clone();
    }

    // Correlated gap: shared `(e_x, e_y, e_z)` cancel identically here!
    let gap = b - a;
    let abs_gap = affine_abs(&gap, ctx, sym_count);
    let sum = a + b;
    let hard_min = (&sum - &abs_gap).scale(0.5);

    if blend <= 0.0 {
        return hard_min;
    }

    // `h = clamp((blend - |gap|) / blend, 0, 1) = clamp(1 - |gap|/blend, 0, 1)`
    // Use outward-rounded interval reciprocals so non-power-of-two `blend` never drifts by 1 ULP.
    let inv_blend = ctx.from_interval(Interval::point(1.0) / Interval::point(blend));
    let raw_h = &Affine::constant(1.0) - &(&abs_gap * &inv_blend);
    let h = affine_clamp_unit(&raw_h, ctx, sym_count);
    let h_sq = &h * &h;
    let quarter_blend = ctx.from_interval(Interval::point(0.25) * Interval::point(blend));
    &hard_min - &(&h_sq * &quarter_blend)
}

fn eval_node_affine(
    node: Node,
    x: &[Affine; 3],
    values: &[Affine],
    ctx: &mut AffineCtx,
    sym_count: &mut usize,
) -> Affine {
    match node {
        Node::Plane { normal, offset } => {
            // Exact in affine arithmetic (zero wrapping error!).
            let p0 = x[0].scale(normal[0]);
            let p1 = x[1].scale(normal[1]);
            let p2 = x[2].scale(normal[2]);
            &(&(&p0 + &p1) + &p2) - &Affine::constant(offset)
        }
        Node::Ellipsoid { center, radii } => {
            let scale = radii.into_iter().fold(f64::INFINITY, f64::min);
            let mut sum_sq = Affine::constant(0.0);
            for i in 0..3 {
                let inv_r = ctx.from_interval(Interval::point(1.0) / Interval::point(radii[i]));
                let q = &(&x[i] - &Affine::constant(center[i])) * &inv_r;
                let q2 = &q * &q;
                sum_sq = &sum_sq + &q2;
            }
            let half_scale = ctx.from_interval(Interval::point(0.5) * Interval::point(scale));
            &(&sum_sq - &Affine::constant(1.0)) * &half_scale
        }
        Node::Cylinder {
            axis: along,
            center,
            radius,
        } => {
            let inv_r = ctx.from_interval(Interval::point(1.0) / Interval::point(radius));
            let mut sum_sq = Affine::constant(0.0);
            for i in 0..3 {
                if i == along {
                    continue;
                }
                let q = &(&x[i] - &Affine::constant(center[i])) * &inv_r;
                let q2 = &q * &q;
                sum_sq = &sum_sq + &q2;
            }
            let half_r = ctx.from_interval(Interval::point(0.5) * Interval::point(radius));
            &(&sum_sq - &Affine::constant(1.0)) * &half_r
        }
        Node::Box { center, half } => {
            let mut faces: [Affine; 3] = std::array::from_fn(|i| {
                let d = &x[i] - &Affine::constant(center[i]);
                let ad = affine_abs(&d, ctx, sym_count);
                &ad - &Affine::constant(half[i])
            });
            // max(f0, f1, f2) = -min(-f0, -f1, -f2)
            let neg0 = -&faces[0];
            let neg1 = -&faces[1];
            let m01 = affine_smooth_min(&neg0, &neg1, 0.0, ctx, sym_count);
            let neg2 = -&faces[2];
            let m012 = affine_smooth_min(&m01, &neg2, 0.0, ctx, sym_count);
            let _ = &mut faces;
            -&m012
        }
        Node::Boolean { op, a, b, blend } => match op {
            CsgOp3::Union => affine_smooth_min(&values[a], &values[b], blend, ctx, sym_count),
            CsgOp3::Intersection => {
                let na = -&values[a];
                let nb = -&values[b];
                -&affine_smooth_min(&na, &nb, blend, ctx, sym_count)
            }
            CsgOp3::Difference => {
                let na = -&values[a];
                -&affine_smooth_min(&na, &values[b], blend, ctx, sym_count)
            }
        },
    }
}

impl CsgDomain3 {
    /// Tighter outward-rounded enclosure using correlated affine arithmetic
    /// (`fs_ivl::affine`), intersected with the legacy [`CutSdf3::enclose`]
    /// interval so it is **guaranteed never looser** and falls back cleanly on
    /// any non-finite intermediate.
    #[must_use]
    pub fn enclose_affine(&self, lo: [f64; 3], hi: [f64; 3]) -> Interval {
        let plain = self.enclose(lo, hi);
        if !(0..3).all(|i| lo[i].is_finite() && hi[i].is_finite() && lo[i] <= hi[i]) {
            return plain;
        }
        let mut ctx = AffineCtx::new();
        let x: [Affine; 3] =
            std::array::from_fn(|i| ctx.from_interval(Interval::new(lo[i], hi[i])));
        let mut sym_count = 3usize;
        let mut values: Vec<Affine> = Vec::with_capacity(self.root + 1);
        for &node in self.nodes.iter().take(self.root + 1) {
            let val = eval_node_affine(node, &x, &values, &mut ctx, &mut sym_count);
            values.push(val);
        }
        let aff_ivl = values[self.root].to_interval();
        if !aff_ivl.lo().is_finite() || !aff_ivl.hi().is_finite() {
            return plain;
        }
        // Sound intersection with legacy interval guarantees affine is never looser.
        plain.intersect(aff_ivl).unwrap_or(plain)
    }

    /// Classify a uniform 3D Cartesian grid over `[min, max]` with `dims` cells
    /// using both legacy `Interval` and `enclose_affine`, reporting exact
    /// false-cut elimination statistics.
    #[must_use]
    pub fn audit_affine_grid_tightening(
        &self,
        min: [f64; 3],
        max: [f64; 3],
        dims: [usize; 3],
    ) -> CsgCellClassificationStats {
        let mut total_cells = 0usize;
        let mut interval_cut_cells = 0usize;
        let mut affine_cut_cells = 0usize;
        let mut max_width_reduction = 1.0f64;
        let mut plain_w_sum = 0.0f64;
        let mut affine_w_sum = 0.0f64;

        let h = [
            (max[0] - min[0]) / (dims[0].max(1) as f64),
            (max[1] - min[1]) / (dims[1].max(1) as f64),
            (max[2] - min[2]) / (dims[2].max(1) as f64),
        ];

        for kz in 0..dims[2] {
            let z0 = min[2] + (kz as f64) * h[2];
            let z1 = z0 + h[2];
            for ky in 0..dims[1] {
                let y0 = min[1] + (ky as f64) * h[1];
                let y1 = y0 + h[1];
                for kx in 0..dims[0] {
                    let x0 = min[0] + (kx as f64) * h[0];
                    let x1 = x0 + h[0];
                    let plain = self.enclose([x0, y0, z0], [x1, y1, z1]);
                    let aff = self.enclose_affine([x0, y0, z0], [x1, y1, z1]);
                    total_cells += 1;
                    if plain.contains_zero() {
                        interval_cut_cells += 1;
                    }
                    if aff.contains_zero() {
                        affine_cut_cells += 1;
                    }
                    let pw = plain.width();
                    let aw = aff.width();
                    plain_w_sum += pw;
                    affine_w_sum += aw;
                    if aw > 1e-15 {
                        max_width_reduction = max_width_reduction.max(pw / aw);
                    }
                }
            }
        }

        let mean_width_reduction = if affine_w_sum > 1e-15 {
            plain_w_sum / affine_w_sum
        } else {
            1.0
        };

        CsgCellClassificationStats {
            total_cells,
            interval_cut_cells,
            affine_cut_cells,
            false_cut_cells_eliminated: interval_cut_cells.saturating_sub(affine_cut_cells),
            max_width_reduction,
            mean_width_reduction,
        }
    }
    /// Return a zero-copy [`CutSdf3`] adapter whose [`CutSdf3::enclose`] uses
    /// correlated affine arithmetic ([`Self::enclose_affine`]) intersected with
    /// the legacy interval enclosure.
    ///
    /// Pass `&domain.affine_view()` anywhere a `&dyn CutSdf3` is accepted
    /// (`quad3`, `elastic3`, `octree3`, `fs-topopt::sdf3`) to eliminate
    /// smooth-blend false cut cells with zero change to point values or
    /// derivative enclosures.
    #[must_use]
    pub const fn affine_view(&self) -> AffineCsgDomain3<'_> {
        AffineCsgDomain3(self)
    }
}

/// Zero-copy [`CutSdf3`] wrapper over a [`CsgDomain3`] that routes box
/// enclosures through [`CsgDomain3::enclose_affine`] (`affine ∩ interval`).
#[derive(Debug, Clone, Copy)]
pub struct AffineCsgDomain3<'a>(&'a CsgDomain3);

impl<'a> AffineCsgDomain3<'a> {
    /// Borrow the underlying constructive domain.
    #[must_use]
    pub const fn inner(self) -> &'a CsgDomain3 {
        self.0
    }
}

impl CutSdf3 for AffineCsgDomain3<'_> {
    fn value(&self, point: [f64; 3]) -> f64 {
        self.0.value(point)
    }

    fn enclose(&self, lo: [f64; 3], hi: [f64; 3]) -> Interval {
        self.0.enclose_affine(lo, hi)
    }

    fn derivative_enclose(
        &self,
        lo: [f64; 3],
        hi: [f64; 3],
        axis: crate::HeightAxis,
    ) -> Interval {
        self.0.derivative_enclose(lo, hi, axis)
    }
}
mod tests {
    use super::*;
    use crate::HeightAxis;
    use crate::csg3::{CsgBuilder3, CsgOp3};

    fn filleted_bracket_domain() -> CsgDomain3 {
        // Two overlapping tilted/offset half-spaces & spheres/cylinders with smooth blends
        // (classic case where plain interval dependency explodes on `gap = b - a`).
        let mut b = CsgBuilder3::new();
        let s1 = b.sphere([-0.35, 0.0, 0.0], 0.75).expect("s1");
        let s2 = b.sphere([0.35, 0.15, 0.0], 0.75).expect("s2");
        let u12 = b.combine(CsgOp3::Union, s1, s2, 0.35).expect("u12");
        let bore = b.cylinder(HeightAxis::Z, [0.0, 0.0, 0.0], 0.28).expect("bore");
        let diff = b.combine(CsgOp3::Difference, u12, bore, 0.12).expect("diff");
        let plane = b.half_space([0.6, 0.8, 0.0], 0.55).expect("plane");
        let root = b.combine(CsgOp3::Intersection, diff, plane, 0.20).expect("root");
        b.finish(root).expect("finish")
    }

    #[test]
    fn affine_plane_is_exact_and_never_looser_than_interval() {
        let mut b = CsgBuilder3::new();
        let p1 = b.half_space([0.6, 0.8, 0.0], 0.2).expect("p1");
        let p2 = b.half_space([0.6, 0.8, 0.0], 0.5).expect("p2");
        // Smooth union of two parallel half-spaces has constant gap = 0.3 everywhere!
        // Plain Interval sees `[a_lo - b_hi, a_hi - b_lo]` (huge false gap width);
        // Affine cancels `(0.6 e_x + 0.8 e_y)` identically!
        let root = b.combine(CsgOp3::Union, p1, p2, 0.35).expect("root");
        let dom = b.finish(root).expect("dom");

        let lo = [0.0, 0.0, 0.0];
        let hi = [0.4, 0.4, 0.4];
        let plain = dom.enclose(lo, hi);
        let aff = dom.enclose_affine(lo, hi);
        assert!(aff.lo() >= plain.lo());
        assert!(aff.hi() <= plain.hi());
        assert!(aff.width() < plain.width());

        // Check dense 5x5x5 interior+corner samples all lie inside `aff`.
        for ix in 0..=4 {
            for iy in 0..=4 {
                for iz in 0..=4 {
                    let p = [
                        lo[0] + (hi[0] - lo[0]) * (ix as f64) / 4.0,
                        lo[1] + (hi[1] - lo[1]) * (iy as f64) / 4.0,
                        lo[2] + (hi[2] - lo[2]) * (iz as f64) / 4.0,
                    ];
                    let v = dom.value(p);
                    assert!(aff.contains(v), "v={v} not in {aff:?}");
                }
            }
        }
    }

    #[test]
    fn cutfem_csg3_affine_soundness_and_false_cut_elimination_e2e() {
        let dom = filleted_bracket_domain();
        let min = [-1.4, -1.2, -1.0];
        let max = [1.4, 1.2, 1.0];
        let dims = [14, 12, 10]; // 1,680 cells x 27 samples/cell = 45,360 soundness checks!

        let stats = dom.audit_affine_grid_tightening(min, max, dims);
        let h = [
            (max[0] - min[0]) / (dims[0] as f64),
            (max[1] - min[1]) / (dims[1] as f64),
            (max[2] - min[2]) / (dims[2] as f64),
        ];

        let mut violations = 0usize;
        let mut samples_checked = 0usize;
        for kz in 0..dims[2] {
            for ky in 0..dims[1] {
                for kx in 0..dims[0] {
                    let lo = [
                        min[0] + (kx as f64) * h[0],
                        min[1] + (ky as f64) * h[1],
                        min[2] + (kz as f64) * h[2],
                    ];
                    let hi = [lo[0] + h[0], lo[1] + h[1], lo[2] + h[2]];
                    let plain = dom.enclose(lo, hi);
                    let aff = dom.enclose_affine(lo, hi);
                    assert!(aff.lo() >= plain.lo() && aff.hi() <= plain.hi());
                    for sz in [0.0, 0.5, 1.0] {
                        for sy in [0.0, 0.5, 1.0] {
                            for sx in [0.0, 0.5, 1.0] {
                                let p = [
                                    lo[0] + sx * h[0],
                                    lo[1] + sy * h[1],
                                    lo[2] + sz * h[2],
                                ];
                                let v = dom.value(p);
                                samples_checked += 1;
                                if !aff.contains(v) {
                                    violations += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        eprintln!(
            "CUTFEM_CSG3_AFFINE_E2E cells={} plain_cut={} affine_cut={} eliminated={} mean_width_red={:.2}x max_width_red={:.2}x samples={} violations={violations}",
            stats.total_cells,
            stats.interval_cut_cells,
            stats.affine_cut_cells,
            stats.false_cut_cells_eliminated,
            stats.mean_width_reduction,
            stats.max_width_reduction,
            samples_checked,
        );

        assert_eq!(violations, 0, "affine containment soundness violated!");
        assert!(
            stats.false_cut_cells_eliminated > 0,
            "expected false cut cell elimination on smooth-blended bracket"
        );
    }

    #[test]
    fn affine_view_wires_into_quad3_and_reduces_visited_boxes() {
        use crate::HexCell;
        use crate::quad3::{QuadratureControl3, QuadratureOptions3, cut_cell_rules3};
        use std::ops::ControlFlow;

        let dom = filleted_bracket_domain();
        let aff = dom.affine_view();
        let opts = QuadratureOptions3 {
            depth: 2,
            max_boxes: 200_000,
            max_points: 500_000,
            root_iterations: 48,
            root_relative_tolerance: 1e-9,
        };
        let mut cb_plain = |_| ControlFlow::Continue(());
        let mut cb_aff = |_| ControlFlow::Continue(());
        let mut ctrl_plain = QuadratureControl3::new(opts, &mut cb_plain).unwrap();
        let mut ctrl_aff = QuadratureControl3::new(opts, &mut cb_aff).unwrap();
        ctrl_plain.set_unresolved_refinement_limit(3).unwrap();
        ctrl_aff.set_unresolved_refinement_limit(3).unwrap();

        let min = [-1.4, -0.8, -0.7];
        let max = [1.4, 0.8, 0.7];
        let dims = [7usize, 4, 4];
        let h = [
            (max[0] - min[0]) / dims[0] as f64,
            (max[1] - min[1]) / dims[1] as f64,
            (max[2] - min[2]) / dims[2] as f64,
        ];
        let mut vol_plain = 0.0;
        let mut vol_aff = 0.0;
        let mut cut_plain = 0usize;
        let mut cut_aff = 0usize;

        for kz in 0..dims[2] {
            let z0 = min[2] + (kz as f64) * h[2];
            for ky in 0..dims[1] {
                let y0 = min[1] + (ky as f64) * h[1];
                for kx in 0..dims[0] {
                    let x0 = min[0] + (kx as f64) * h[0];
                    let cell = HexCell::try_new(
                        [x0, y0, z0],
                        [x0 + h[0], y0 + h[1], z0 + h[2]],
                    )
                    .unwrap();
                    let rp = cut_cell_rules3(&dom, cell, &mut ctrl_plain).unwrap();
                    let ra = cut_cell_rules3(&aff, cell, &mut ctrl_aff).unwrap();
                    vol_plain += rp.volume();
                    vol_aff += ra.volume();
                    cut_plain += rp.cut_boxes();
                    cut_aff += ra.cut_boxes();
                    assert!(
                        ra.volume_bounds().lo() <= rp.volume_bounds().hi() + 1e-12
                            && rp.volume_bounds().lo() <= ra.volume_bounds().hi() + 1e-12,
                        "affine and interval volume enclosures must overlap"
                    );
                }
            }
        }
        eprintln!(
            "QUAD3_AFFINE_WIRING vol_plain={vol_plain:.6} vol_aff={vol_aff:.6} \
             cut_plain={cut_plain} cut_aff={cut_aff} \
             boxes_plain={} boxes_aff={}",
            ctrl_plain.work().boxes,
            ctrl_aff.work().boxes
        );
        assert!(vol_plain > 0.1 && vol_aff > 0.1);
        assert!(
            (vol_plain - vol_aff).abs() < 1e-2 * vol_plain,
            "quad3 volumes diverged: plain={vol_plain} aff={vol_aff}"
        );
        assert!(
            ctrl_aff.work().boxes <= ctrl_plain.work().boxes,
            "affine view must never visit MORE octant boxes than plain interval"
        );
    }
}
