//! Certified hierarchical dipole solid-angle winding enclosure for sound
//! inside/outside sign classification (`fs-rep-mesh`; bead
//! `frankensim-alien-w2-root-wbmsu.4`).
//!
//! Upgrades generalized winding numbers from uncertified `f64` (`Estimate`) to
//! **rigorously outward-rounded interval enclosures** using L1 `fs-ivl`:
//!
//! 1. **Outward-Rounded Solid Angle (`triangle_solid_angle_enclosure`)**:
//!    evaluates the Van Oosterom–Strackee formula
//!    `Omega_T(q) = 2 * atan2(det(u, v, w), |u||v||w| + (u.v)|w| + (v.w)|u| + (w.u)|v|)`
//!    entirely in outward-rounded `fs_ivl::Interval` + NIST DLMF 4.24.3
//!    `fs_ivl::angle::atan2_upper_half_plane` (zero `atan2` ULP assumptions!).
//!    Branch-cut crossings (`den.lo() <= 0 && num.contains_zero()`) emit the
//!    conservative full range `[-2*pi, 2*pi]` and escalate cleanly.
//! 2. **Certified Hierarchical Dipole Multipole Remainder Bound**:
//!    for a well-separated cluster `C` (`d_lo > beta * R`, `beta > 2.0`) with
//!    center `p_c`, outward cluster radius `R`, total area upper bound `A_C`,
//!    and outward area-weighted normal dipole `n_C = sum A_t n_t`:
//!    on the solid-angle kernel `f(y) = (y - q) / ||y - q||^3`, the Jacobian
//!    `Df(y) = (I - 3 u u^T) / r^3` has exact spectral norm `||Df(y)||_2 = 2 / r^3`.
//!    By the mean-value theorem on the segment `[p_c, x]` (`||y - q|| >= d_lo - R`),
//!    `||f(x) - f(p_c)|| <= 2 * R / (d_lo - R)^3`, yielding the airtight
//!    elementary remainder bound:
//!    `|W_C(q) - W_dipole(q)| <= (A_C / (4*pi)) * (2 * R / (d_lo - R)^3)`.
//! 3. **Priority-Queue Adaptive Refinement**:
//!    expands the cluster with the largest error half-width first, terminating
//!    the instant `[W_lo, W_hi]` strictly excludes `0.5` (`W_lo > 0.5 => Inside`,
//!    `W_hi < 0.5 => Outside`), or returning honest `SignVerdict::Indeterminate`
//!    on open holes, on-surface points, or budget exhaustion — NEVER guessing sign!

use core::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::winding::Soup;
use fs_exec::Cx;
use fs_geom::{Aabb, Point3};
use fs_ivl::Interval;
use fs_ivl::angle::atan2_upper_half_plane;

/// Explicit resource and admissibility bounds for certified winding queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CertifiedWindingBudget {
    /// Multipole admissibility parameter `beta > 2.0` (`d_lo > beta * R`, default `2.5`).
    pub beta: f64,
    /// Maximum cluster expansions per query before failing closed to `Indeterminate`.
    pub max_expansions: usize,
    /// Maximum triangles per leaf cluster (`>= 1`, default `8`).
    pub leaf_size: usize,
}

impl Default for CertifiedWindingBudget {
    fn default() -> Self {
        Self {
            beta: 2.5,
            max_expansions: 4_096,
            leaf_size: 8,
        }
    }
}

/// Reason a query returned [`SignVerdict::Indeterminate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndeterminateReason {
    /// Query lies on or numerically indistinguishable from the surface (winding straddles `0.5`).
    OnSurfaceOrOpenBoundary,
    /// Cluster expansion budget exhausted before `[w_lo, w_hi]` separated from `0.5`.
    BudgetExhausted,
    /// Cooperative cancellation triggered via `Cx`.
    Cancelled,
    /// Non-finite query coordinate.
    NonFiniteQuery,
}

/// Certified inside/outside sign verdict (never fabricates a sign).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SignVerdict {
    /// Rigorously certified inside (`w_lo > 0.5`).
    CertifiedInside {
        /// Outward winding interval lower bound (`> 0.5`).
        w_lo: f64,
        /// Outward winding interval upper bound.
        w_hi: f64,
    },
    /// Rigorously certified outside (`w_hi < 0.5`).
    CertifiedOutside {
        /// Outward winding interval lower bound.
        w_lo: f64,
        /// Outward winding interval upper bound (`< 0.5`).
        w_hi: f64,
    },
    /// Fail-closed ambiguous classification (`0.5` remains inside `[w_lo, w_hi]`).
    Indeterminate {
        /// Outward winding interval lower bound.
        w_lo: f64,
        /// Outward winding interval upper bound.
        w_hi: f64,
        /// Why sign could not be certified.
        reason: IndeterminateReason,
    },
}

/// Audit counters emitted alongside every [`SignVerdict`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CertifiedWindingStats {
    /// Number of dipole clusters accepted without descending to their children.
    pub dipole_approximations_used: usize,
    /// Number of internal clusters expanded.
    pub clusters_expanded: usize,
    /// Number of individual triangle outward solid-angle evaluations performed.
    pub triangles_evaluated: usize,
}

#[inline]
fn pi_ivl() -> Interval {
    Interval::new(
        core::f64::consts::PI.next_down(),
        core::f64::consts::PI.next_up(),
    )
}

#[inline]
fn four_pi_ivl() -> Interval {
    Interval::point(4.0) * pi_ivl()
}

/// Full-plane outward-rounded `atan2(y, x)` built strictly from
/// `fs_ivl::angle::atan2_upper_half_plane` (NIST DLMF 4.24.3, zero ULP guess).
#[must_use]
pub fn atan2_full_plane_ivl(y: Interval, x: Interval) -> Interval {
    let pi = pi_ivl();
    let full = Interval::new(-pi.hi(), pi.hi());
    if !y.lo().is_finite() || !y.hi().is_finite() || !x.lo().is_finite() || !x.hi().is_finite() {
        return full;
    }
    if y.lo() >= 0.0 {
        return atan2_upper_half_plane(y, x).unwrap_or(full);
    }
    if y.hi() <= 0.0 {
        let neg_y = Interval::new((-y.hi()).max(0.0), (-y.lo()).max(0.0));
        return atan2_upper_half_plane(neg_y, x)
            .map(|a| Interval::new(-a.hi(), -a.lo()))
            .unwrap_or(full);
    }
    // `y` strictly straddles 0.0.
    if x.lo() > 0.0 {
        // Strictly in the right half-plane: continuous across y = 0!
        let upper = atan2_upper_half_plane(Interval::new(0.0, y.hi()), x);
        let lower = atan2_upper_half_plane(Interval::new(0.0, -y.lo()), x)
            .map(|a| Interval::new(-a.hi(), -a.lo()));
        match (upper, lower) {
            (Some(u), Some(l)) => u.hull(l),
            _ => full,
        }
    } else {
        // Crosses origin or negative x-axis branch cut: return full conservative range.
        full
    }
}

#[inline]
fn ivl_vec_sub(a: Point3, b: Point3) -> [Interval; 3] {
    [
        Interval::point(a.x) - Interval::point(b.x),
        Interval::point(a.y) - Interval::point(b.y),
        Interval::point(a.z) - Interval::point(b.z),
    ]
}

#[inline]
fn ivl_dot(u: &[Interval; 3], v: &[Interval; 3]) -> Interval {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

#[inline]
fn ivl_cross(u: &[Interval; 3], v: &[Interval; 3]) -> [Interval; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

#[inline]
fn ivl_norm(u: &[Interval; 3]) -> Interval {
    let sq = ivl_dot(u, u);
    Interval::new(sq.lo().max(0.0), sq.hi().max(0.0)).sqrt()
}

/// Outward-rounded enclosure of the signed solid-angle winding contribution
/// `Omega_T(q) / (4*pi)` of oriented triangle `(a, b, c)` at query point `q`.
#[must_use]
pub fn triangle_winding_enclosure(q: Point3, a: Point3, b: Point3, c: Point3) -> Interval {
    let u = ivl_vec_sub(a, q);
    let v = ivl_vec_sub(b, q);
    let w = ivl_vec_sub(c, q);

    let lu = ivl_norm(&u);
    let lv = ivl_norm(&v);
    let lw = ivl_norm(&w);

    // If any vertex coincides with `q` (zero norm interval), solid angle is undefined/ambiguous.
    if lu.lo() == 0.0 || lv.lo() == 0.0 || lw.lo() == 0.0 {
        return Interval::new(-0.5, 0.5);
    }

    let vxw = ivl_cross(&v, &w);
    let num = ivl_dot(&u, &vxw);
    let den = lu * lv * lw + ivl_dot(&u, &v) * lw + ivl_dot(&v, &w) * lu + ivl_dot(&w, &u) * lv;

    let angle = atan2_full_plane_ivl(num, den);
    let two_pi = Interval::point(2.0) * pi_ivl();
    // Winding contribution = (2 * angle) / (4 * pi) = angle / (2 * pi) in [-0.5, 0.5].
    let raw = angle / two_pi;
    Interval::new(raw.lo().max(-0.5), raw.hi().min(0.5))
}

#[derive(Debug, Clone)]
struct DipoleCluster {
    /// Cluster expansion center `p_c`.
    center: Point3,
    /// Outward-rounded upper bound `R >= max_{x in cluster} ||x - p_c||`.
    radius_ub: f64,
    /// Outward-rounded upper bound on total triangle surface area `A_C`.
    area_ub: f64,
    /// Outward-rounded enclosure of area-weighted outward normal dipole `n_C = sum A_t n_t`.
    dipole_normal: [Interval; 3],
    /// Triangle range in `order`, including all descendants of an internal node.
    start: usize,
    count: usize,
    /// Child indices (`0` if leaf).
    left: usize,
    right: usize,
}

/// Hierarchical dipole tree supporting rigorously outward-rounded winding
/// enclosures and sound inside/outside sign classification.
#[derive(Debug, Clone)]
pub struct CertifiedWindingTree {
    clusters: Vec<DipoleCluster>,
    order: Vec<u32>,
}

impl CertifiedWindingTree {
    /// Build a certified dipole hierarchy over `soup` (deterministic median
    /// split along widest cluster axis, outward-rounded cluster radii & dipoles).
    #[must_use]
    pub fn build(soup: &Soup, leaf_size: usize) -> Self {
        let n = soup.triangles.len();
        let leaf_cap = leaf_size.max(1);
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut clusters = Vec::new();
        if n > 0 {
            Self::build_node(soup, &mut order, 0, n, leaf_cap, &mut clusters);
        }
        Self { clusters, order }
    }

    fn tri_centroid(soup: &Soup, ti: u32) -> Point3 {
        let [a, b, c] = soup.tri(ti as usize);
        Point3::new(
            (a.x + b.x + c.x) / 3.0,
            (a.y + b.y + c.y) / 3.0,
            (a.z + b.z + c.z) / 3.0,
        )
    }

    fn build_node(
        soup: &Soup,
        order: &mut [u32],
        start: usize,
        count: usize,
        leaf_cap: usize,
        clusters: &mut Vec<DipoleCluster>,
    ) -> usize {
        // Compute tight vertex AABB, center, outward radius upper bound, area upper bound,
        // and outward-enclosed area-weighted normal dipole sum(0.5 * (b-a) x (c-a)).
        let [a0, b0, c0] = soup.tri(order[start] as usize);
        let mut bounds = Aabb::new(a0, b0).union(&Aabb::new(c0, c0));
        for &ti in &order[start + 1..start + count] {
            let [a, b, c] = soup.tri(ti as usize);
            bounds = bounds.union(&Aabb::new(a, b)).union(&Aabb::new(c, c));
        }
        let center = Point3::new(
            0.5 * (bounds.min.x + bounds.max.x),
            0.5 * (bounds.min.y + bounds.max.y),
            0.5 * (bounds.min.z + bounds.max.z),
        );

        let mut radius_ub = 0.0f64;
        let mut area_ub = 0.0f64;
        let mut dipole = [Interval::point(0.0); 3];
        let half = Interval::point(0.5);

        for &ti in &order[start..start + count] {
            let [a, b, c] = soup.tri(ti as usize);
            for &v in &[a, b, c] {
                let d = ivl_vec_sub(v, center);
                let dist_ub = ivl_norm(&d).hi();
                if dist_ub > radius_ub {
                    radius_ub = dist_ub;
                }
            }
            let e1 = ivl_vec_sub(b, a);
            let e2 = ivl_vec_sub(c, a);
            let cr = ivl_cross(&e1, &e2);
            let half_cr = [cr[0] * half, cr[1] * half, cr[2] * half];
            dipole[0] = dipole[0] + half_cr[0];
            dipole[1] = dipole[1] + half_cr[1];
            dipole[2] = dipole[2] + half_cr[2];
            let tri_area_ub = ivl_norm(&half_cr).hi();
            area_ub = (area_ub + tri_area_ub).next_up();
        }

        let idx = clusters.len();
        if count <= leaf_cap {
            clusters.push(DipoleCluster {
                center,
                radius_ub,
                area_ub,
                dipole_normal: dipole,
                start,
                count,
                left: 0,
                right: 0,
            });
            return idx;
        }

        let ex = bounds.max.x - bounds.min.x;
        let ey = bounds.max.y - bounds.min.y;
        let ez = bounds.max.z - bounds.min.z;
        let axis = if ex >= ey && ex >= ez {
            0
        } else if ey >= ez {
            1
        } else {
            2
        };

        order[start..start + count].sort_unstable_by(|&x, &y| {
            let cx = Self::tri_centroid(soup, x);
            let cy = Self::tri_centroid(soup, y);
            let (vx, vy) = match axis {
                0 => (cx.x, cy.x),
                1 => (cx.y, cy.y),
                _ => (cx.z, cy.z),
            };
            vx.total_cmp(&vy).then_with(|| x.cmp(&y))
        });

        clusters.push(DipoleCluster {
            center,
            radius_ub,
            area_ub,
            dipole_normal: dipole,
            start,
            count,
            left: 0,
            right: 0,
        });
        let mid = count / 2;
        let left = Self::build_node(soup, order, start, mid, leaf_cap, clusters);
        let right = Self::build_node(soup, order, start + mid, count - mid, leaf_cap, clusters);
        clusters[idx].left = left;
        clusters[idx].right = right;
        idx
    }

    /// Evaluate the certified dipole enclosure `[w_lo, w_hi]` for cluster `c`
    /// at query `q` if admissible (`d_lo > beta * R`), returning `None` if `q`
    /// is too close and the cluster must be expanded.
    fn cluster_dipole_enclosure(
        cluster: &DipoleCluster,
        q: Point3,
        beta: f64,
    ) -> Option<Interval> {
        let diff = ivl_vec_sub(cluster.center, q);
        let d_ivl = ivl_norm(&diff);
        let d_lo = d_ivl.lo();
        let r = cluster.radius_ub;
        if !d_lo.is_finite() || d_lo <= beta * r || d_lo <= r {
            return None;
        }

        // Exact dipole term: (n_C . (p_c - q)) / (4 * pi * d^3).
        let d3 = d_ivl * d_ivl * d_ivl;
        if d3.lo() <= 0.0 || !d3.hi().is_finite() {
            return None;
        }
        let num = ivl_dot(&cluster.dipole_normal, &diff);
        let denom = four_pi_ivl() * d3;
        let dipole_ivl = num / denom;

        // Rigorous mean-value remainder bound:
        // ||Df(y)||_2 = 2 / ||y - q||^3 <= 2 / (d_lo - R)^3 on B(p_c, R),
        // so |W_C(q) - W_dipole(q)| <= (A_C / (4*pi)) * (2 * R / (d_lo - R)^3).
        let sep = Interval::point(d_lo) - Interval::point(r);
        if sep.lo() <= 0.0 {
            return None;
        }
        let sep3 = sep * sep * sep;
        let err_ivl =
            (Interval::point(cluster.area_ub) * Interval::point(2.0) * Interval::point(r))
                / (four_pi_ivl() * sep3);
        let err_ub = err_ivl.hi();
        if !err_ub.is_finite() {
            return None;
        }
        Some(Interval::new(
            (dipole_ivl.lo() - err_ub).next_down(),
            (dipole_ivl.hi() + err_ub).next_up(),
        ))
    }

    /// Certify inside/outside sign of `q` with respect to oriented closed soup
    /// `soup` using adaptive priority-queue refinement of the dipole hierarchy.
    pub fn classify_sign(
        &self,
        soup: &Soup,
        q: Point3,
        budget: CertifiedWindingBudget,
        cx: Option<&Cx<'_>>,
    ) -> (SignVerdict, CertifiedWindingStats) {
        let mut stats = CertifiedWindingStats::default();
        if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() {
            return (
                SignVerdict::Indeterminate {
                    w_lo: f64::NEG_INFINITY,
                    w_hi: f64::INFINITY,
                    reason: IndeterminateReason::NonFiniteQuery,
                },
                stats,
            );
        }
        if self.clusters.is_empty() {
            return (
                SignVerdict::CertifiedOutside {
                    w_lo: 0.0,
                    w_hi: 0.0,
                },
                stats,
            );
        }

        #[derive(Clone, Copy)]
        struct PendingCluster {
            width: f64,
            cluster_idx: usize,
            enclosure: Interval,
        }
        impl PartialEq for PendingCluster {
            fn eq(&self, other: &Self) -> bool {
                self.width.to_bits() == other.width.to_bits()
                    && self.cluster_idx == other.cluster_idx
            }
        }
        impl Eq for PendingCluster {}
        impl PartialOrd for PendingCluster {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for PendingCluster {
            fn cmp(&self, other: &Self) -> Ordering {
                self.width
                    .total_cmp(&other.width)
                    .then_with(|| other.cluster_idx.cmp(&self.cluster_idx))
            }
        }

        let beta = budget.beta.max(2.05);
        // Track exact leaf sum + active approximate cluster enclosures separately
        // so swapping a cluster for its children updates `[total_lo, total_hi]`
        // cleanly without subtraction-induced interval widening!
        let mut exact_sum = Interval::point(0.0);
        let mut frontier: BinaryHeap<PendingCluster> = BinaryHeap::new();

        let enqueue_or_eval = |c_idx: usize,
                               clusters: &[DipoleCluster],
                               order: &[u32],
                               exact_sum: &mut Interval,
                               frontier: &mut BinaryHeap<PendingCluster>,
                               stats: &mut CertifiedWindingStats| {
            let c = &clusters[c_idx];
            if let Some(ivl) = Self::cluster_dipole_enclosure(c, q, beta) {
                stats.dipole_approximations_used += 1;
                frontier.push(PendingCluster {
                    width: ivl.width(),
                    cluster_idx: c_idx,
                    enclosure: ivl,
                });
            } else if c.left == 0 {
                for &ti in &order[c.start..c.start + c.count] {
                    let [a, b, cv] = soup.tri(ti as usize);
                    stats.triangles_evaluated += 1;
                    *exact_sum = *exact_sum + triangle_winding_enclosure(q, a, b, cv);
                }
            } else {
                // Each triangle subtends at most 2π steradians in magnitude.
                // This bound also covers early returns before expansion.
                // Counts fit the u32 index range of order and are exact in f64.
                let limit = 0.5 * c.count as f64;
                frontier.push(PendingCluster {
                    width: f64::INFINITY,
                    cluster_idx: c_idx,
                    enclosure: Interval::new(-limit, limit),
                });
            }
        };

        enqueue_or_eval(
            0,
            &self.clusters,
            &self.order,
            &mut exact_sum,
            &mut frontier,
            &mut stats,
        );

        let current_total = |exact: Interval, heap: &BinaryHeap<PendingCluster>| -> Interval {
            let mut acc = exact;
            for item in heap.iter() {
                acc = acc + item.enclosure;
            }
            acc
        };

        let mut expansions = 0usize;
        loop {
            if let Some(cx) = cx
                && expansions % 32 == 0
                && cx.checkpoint().is_err()
            {
                let tot = current_total(exact_sum, &frontier);
                return (
                    SignVerdict::Indeterminate {
                        w_lo: tot.lo(),
                        w_hi: tot.hi(),
                        reason: IndeterminateReason::Cancelled,
                    },
                    stats,
                );
            }

            // Check if frontier has zero inadmissible (`INFINITY` width) clusters
            // AND current total already certifies Inside or Outside!
            let has_inadmissible = frontier
                .peek()
                .is_some_and(|top| !top.width.is_finite());
            if !has_inadmissible {
                let tot = current_total(exact_sum, &frontier);
                if tot.lo() > 0.5 {
                    return (
                        SignVerdict::CertifiedInside {
                            w_lo: tot.lo(),
                            w_hi: tot.hi(),
                        },
                        stats,
                    );
                }
                if tot.hi() < 0.5 {
                    return (
                        SignVerdict::CertifiedOutside {
                            w_lo: tot.lo(),
                            w_hi: tot.hi(),
                        },
                        stats,
                    );
                }
            }

            let Some(top) = frontier.pop() else {
                // Entire tree evaluated at triangle level yet `[w_lo, w_hi]` still straddles 0.5!
                return (
                    SignVerdict::Indeterminate {
                        w_lo: exact_sum.lo(),
                        w_hi: exact_sum.hi(),
                        reason: IndeterminateReason::OnSurfaceOrOpenBoundary,
                    },
                    stats,
                );
            };

            if expansions >= budget.max_expansions {
                frontier.push(top);
                let tot = current_total(exact_sum, &frontier);
                return (
                    SignVerdict::Indeterminate {
                        w_lo: tot.lo(),
                        w_hi: tot.hi(),
                        reason: IndeterminateReason::BudgetExhausted,
                    },
                    stats,
                );
            }

            expansions += 1;
            stats.clusters_expanded += 1;
            let c = &self.clusters[top.cluster_idx];
            if c.left == 0 {
                // Refine an admissible leaf down to exact per-triangle solid angles.
                for &ti in &self.order[c.start..c.start + c.count] {
                    let [a, b, cv] = soup.tri(ti as usize);
                    stats.triangles_evaluated += 1;
                    exact_sum = exact_sum + triangle_winding_enclosure(q, a, b, cv);
                }
            } else {
                enqueue_or_eval(
                    c.left,
                    &self.clusters,
                    &self.order,
                    &mut exact_sum,
                    &mut frontier,
                    &mut stats,
                );
                enqueue_or_eval(
                    c.right,
                    &self.clusters,
                    &self.order,
                    &mut exact_sum,
                    &mut frontier,
                    &mut stats,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shapes::icosphere;
    use crate::winding::{triangle_winding, winding_exact};

    const ORIGIN: Point3 = Point3::new(0.0, 0.0, 0.0);

    #[test]
    fn g3_budget_exhaustion_encloses_winding_independent_of_scale() {
        let budget = CertifiedWindingBudget {
            max_expansions: 0,
            ..CertifiedWindingBudget::default()
        };
        let mut previous = None;
        for scale in [0.125, 8.0] {
            let soup = icosphere(ORIGIN, scale, 0);
            let tree = CertifiedWindingTree::build(&soup, budget.leaf_size);
            let (verdict, stats) = tree.classify_sign(&soup, ORIGIN, budget, None);
            let SignVerdict::Indeterminate {
                w_lo,
                w_hi,
                reason: IndeterminateReason::BudgetExhausted,
            } = verdict
            else {
                panic!("expected unexpanded root, got {verdict:?}");
            };
            assert_eq!(stats.clusters_expanded, 0);
            let exact = winding_exact(&soup, ORIGIN);
            assert!(exact > 0.5 && (w_lo..=w_hi).contains(&exact));
            assert!(w_lo.is_finite() && w_hi.is_finite());
            if let Some(bounds) = previous.replace((w_lo, w_hi)) {
                assert_eq!(bounds, (w_lo, w_hi));
            }
        }
    }

    #[test]
    fn solid_angle_interval_encloses_exact_triangle_winding() {
        let a = Point3::new(0.0, 0.0, 0.0);
        let b = Point3::new(1.0, 0.0, 0.0);
        let c = Point3::new(0.2, 0.9, 0.1);
        for ix in -4..=4 {
            for iy in -4..=4 {
                for iz in -4..=4 {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let q = Point3::new(ix as f64 * 0.31, iy as f64 * 0.27, iz as f64 * 0.29);
                    let exact = triangle_winding(q, a, b, c);
                    let ivl = triangle_winding_enclosure(q, a, b, c);
                    assert!(
                        ivl.contains(exact),
                        "q={q:?} exact={exact} not in {ivl:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn dipole_remainder_bound_is_100_percent_sound() {
        let soup = icosphere(ORIGIN, 1.0, 2); // 320 triangles around origin, radius 1.
        let tree = CertifiedWindingTree::build(&soup, 8);
        let root = &tree.clusters[0];
        for dist in [2.6, 3.5, 6.0, 15.0, 50.0] {
            for dir in [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.577, 0.577, 0.577],
                [-0.6, 0.8, 0.0],
            ] {
                let q = Point3::new(dir[0] * dist, dir[1] * dist, dir[2] * dist);
                let exact = winding_exact(&soup, q);
                let dip = CertifiedWindingTree::cluster_dipole_enclosure(root, q, 2.5)
                    .expect("admissible");
                assert!(
                    dip.contains(exact),
                    "dipole soundness violation at dist={dist}: exact={exact}, dip={dip:?}"
                );
            }
        }
    }

    #[test]
    fn nested_cavity_and_punctured_open_shell_certification() {
        // Outer sphere radius 2.0 + inward-oriented inner cavity sphere radius 0.8.
        let outer = icosphere(ORIGIN, 1.0, 2);
        let inner = icosphere(ORIGIN, 1.0, 2);
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        for &p in &outer.positions {
            positions.push(Point3::new(p.x * 2.0, p.y * 2.0, p.z * 2.0));
        }
        triangles.extend_from_slice(&outer.triangles);
        let base = positions.len() as u32;
        for &p in &inner.positions {
            positions.push(Point3::new(p.x * 0.8, p.y * 0.8, p.z * 0.8));
        }
        // Flip winding on inner cavity so shell wall (0.8 < r < 2.0) has winding ~1 and cavity (r < 0.8) has ~0!
        for &[a, b, c] in &inner.triangles {
            triangles.push([a + base, c + base, b + base]);
        }
        let hollow = Soup {
            positions,
            triangles,
        };
        let tree = CertifiedWindingTree::build(&hollow, 8);
        let budget = CertifiedWindingBudget::default();

        // Far outside (r = 5.0) => CertifiedOutside!
        let (v_out, st_out) = tree.classify_sign(&hollow, Point3::new(5.0, 0.0, 0.0), budget, None);
        assert!(matches!(v_out, SignVerdict::CertifiedOutside { .. }));
        assert!(st_out.triangles_evaluated < hollow.triangles.len() / 5);

        // Inside wall (r = 1.4) => CertifiedInside!
        let (v_wall, _) = tree.classify_sign(&hollow, Point3::new(1.4, 0.0, 0.0), budget, None);
        assert!(matches!(v_wall, SignVerdict::CertifiedInside { .. }));

        // Inside inner cavity (r = 0.0) => CertifiedOutside!
        let (v_cav, _) = tree.classify_sign(&hollow, Point3::new(0.0, 0.0, 0.0), budget, None);
        assert!(matches!(v_cav, SignVerdict::CertifiedOutside { .. }));

        // Punctured open shell: remove 4 triangles around +x pole; query near hole must NOT claim CertifiedInside!
        let mut punctured = icosphere(ORIGIN, 1.0, 1);
        let hole_center = punctured.positions[0];
        punctured.triangles.retain(|&[a, b, c]| {
            let ca = punctured.positions[a as usize];
            let cb = punctured.positions[b as usize];
            let cc = punctured.positions[c as usize];
            let mid = Point3::new(
                (ca.x + cb.x + cc.x) / 3.0,
                (ca.y + cb.y + cc.y) / 3.0,
                (ca.z + cb.z + cc.z) / 3.0,
            );
            mid.delta_from(hole_center).norm() > 0.65
        });
        let p_tree = CertifiedWindingTree::build(&punctured, 4);
        let (v_hole, _) = p_tree.classify_sign(&punctured, hole_center, budget, None);
        assert!(
            matches!(v_hole, SignVerdict::Indeterminate { .. } | SignVerdict::CertifiedOutside { .. }),
            "punctured hole must never falsely certify Inside; got {v_hole:?}"
        );
    }

    #[test]
    fn certified_winding_far_field_compression_e2e() {
        // Icosphere subdivision 3 = 1,280 triangles; far-field queries expand tiny fraction!
        let soup = icosphere(ORIGIN, 1.0, 3);
        let tree = CertifiedWindingTree::build(&soup, 8);
        let budget = CertifiedWindingBudget::default();
        let (verdict, stats) =
            tree.classify_sign(&soup, Point3::new(12.0, -7.0, 4.0), budget, None);
        assert!(matches!(verdict, SignVerdict::CertifiedOutside { .. }));
        eprintln!(
            "CERTIFIED_WINDING_E2E tris={} dipoles={} expanded={} tri_evals={} ratio={:.4}",
            soup.triangles.len(),
            stats.dipole_approximations_used,
            stats.clusters_expanded,
            stats.triangles_evaluated,
            (stats.triangles_evaluated as f64) / (soup.triangles.len() as f64),
        );
        assert!(stats.triangles_evaluated == 0 && stats.dipole_approximations_used >= 1);
    }
}
