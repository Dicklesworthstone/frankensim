//! A smallest member width for the single-load level-set optimizer, and a
//! measurement of the narrowest member that does not use it.
//!
//! The width of the material at a boundary point is the diameter of the largest
//! disc that touches the boundary there and stays inside. Its centre lies on the
//! middle line of the member. A member that is too narrow is widened by putting
//! discs of the stated width around the same centres. Of everything else, what
//! lies in some disc of that width stays. No weight has to be chosen, and no
//! member can end up narrower.
//!
//! The bottom, the top and the loaded right edge of the design box bound a
//! member that runs along them. The clamped left edge holds the material, so a
//! strip along it is not a member. A member that ends at an edge is not bounded
//! by it.

use crate::fim::redistance;
use crate::gridsdf::GridSdf;
use crate::optimize::{AREA_SCHEDULE_STEP, OptimizeSettings, material_volume, retain_load_pad};
use fs_cutfem::{EdgeBand, Quadtree};
use std::ops::ControlFlow;

/// Boundary samples per grid cell. A union of discs of radius `r` leaves ripples
/// of `(h / 8)^2 / (2 r)` between them: 0.4 % of a cell at the narrowest width.
const SAMPLES_PER_CELL: f64 = 4.0;

/// Two contacts of a disc lie on opposite sides of a member when they are seen
/// from its centre at more than 120 degrees. At a corner of the outline the angle
/// is 180 degrees less the corner's own, so a corner wider than 60 degrees is a
/// corner and not a narrow member.
const OPPOSITE: f64 = -0.5;

/// Outward normals of the box edges that bound a member.
const BOUNDING_EDGES: [[f64; 2]; 3] = [[0.0, -1.0], [0.0, 1.0], [1.0, 0.0]];

/// Distance of a point of the box from the edge with this outward normal.
fn edge_distance(p: [f64; 2], outward: [f64; 2]) -> f64 {
    let along = p[0] * outward[0] + p[1] * outward[1];
    if outward[0] + outward[1] > 0.0 {
        1.0 - along
    } else {
        -along
    }
}

/// Largest inscribed discs at the boundary samples, by what stopped them.
#[derive(Debug, Clone, Default)]
struct Discs {
    /// Centres of discs of the stated width that touch the boundary.
    wide: Vec<[f64; 2]>,
    /// Discs closed in from both sides before they reach the stated width.
    narrow: Vec<NarrowDisc>,
}

/// The largest disc at one point of a member below the stated width.
#[derive(Debug, Clone, Copy)]
struct NarrowDisc {
    centre: [f64; 2],
    radius: f64,
}

/// Points of the outline inside the box, with unit normals into the material.
fn outline(phi: &GridSdf) -> Vec<([f64; 2], [f64; 2])> {
    let (n, h) = (phi.n(), phi.h());
    let mut samples = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let corner = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]];
            let at = corner.map(|[a, b]| phi.pos(a, b));
            let value = corner.map(|[a, b]| phi.node(a, b));
            let mut crossing = Vec::with_capacity(4);
            for e in 0..4 {
                let (p, q, a, b) = (at[e], at[(e + 1) % 4], value[e], value[(e + 1) % 4]);
                if (a < 0.0) != (b < 0.0) {
                    let t = a / (a - b);
                    crossing.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
                }
            }
            for pair in crossing.chunks_exact(2) {
                let (a, b) = (pair[0], pair[1]);
                let length = (b[0] - a[0]).hypot(b[1] - a[1]);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let parts = (length / h * SAMPLES_PER_CELL).ceil().max(1.0) as u32;
                for k in 0..parts {
                    let t = (f64::from(k) + 0.5) / f64::from(parts);
                    let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                    let g = phi.gradient_at(p);
                    let norm = g[0].hypot(g[1]);
                    if norm > 1e-12 {
                        samples.push((p, [-g[0] / norm, -g[1] / norm]));
                    }
                }
            }
        }
    }
    samples
}

/// Largest inscribed discs of `{phi < 0}`, up to the stated `width`. A sample
/// next to a corner of the outline has a small disc too, but there is no member:
/// it appears in neither list, and [`hold_member_width`] rounds the corner off.
fn inscribed_discs(phi: &GridSdf, width: f64) -> Discs {
    let outline = outline(phi);
    let r = 0.5 * width;
    let mut out = Discs::default();
    for &(p, inward) in &outline {
        // The disc through p with its centre at p + R * inward also passes
        // through q when R = |q - p|^2 / (2 inward . (q - p)).
        let through = |q: &[f64; 2]| {
            let d = [q[0] - p[0], q[1] - p[1]];
            let along = inward[0] * d[0] + inward[1] * d[1];
            if along > 1e-12 {
                (d[0] * d[0] + d[1] * d[1]) / (2.0 * along)
            } else {
                f64::INFINITY
            }
        };
        let free = outline
            .iter()
            .map(|(q, _)| through(q))
            .fold(f64::INFINITY, f64::min);
        // A straight edge at distance d, met at the cosine c, stops the disc
        // when R (1 + c) = d.
        let edge = BOUNDING_EDGES
            .iter()
            .fold(f64::INFINITY, |least, &outward| {
                let cosine = inward[0] * outward[0] + inward[1] * outward[1];
                if cosine > -OPPOSITE {
                    least.min(edge_distance(p, outward) / (1.0 + cosine))
                } else {
                    least
                }
            });
        let radius = free.min(edge);
        if radius >= 0.999 * r {
            out.wide.push([p[0] + r * inward[0], p[1] + r * inward[1]]);
            continue;
        }
        let centre = [p[0] + radius * inward[0], p[1] + radius * inward[1]];
        // Around a small round island every contact is equally near: the one
        // farthest from p says whether the disc is closed in from both sides.
        let opposite = |q: &[f64; 2]| {
            let to = [q[0] - centre[0], q[1] - centre[1]];
            -(to[0] * inward[0] + to[1] * inward[1]) < OPPOSITE * to[0].hypot(to[1])
        };
        if edge <= free
            || outline
                .iter()
                .any(|(q, _)| through(q) <= 1.05 * radius && opposite(q))
        {
            out.narrow.push(NarrowDisc { centre, radius });
        }
    }
    out
}

/// Keep of the material what lies in a disc of diameter `width` inside it, and
/// put a full disc around the centre of every disc in `keep`. Narrow members that
/// are not in `keep` disappear and corners sharper than the disc are rounded off.
fn hold_member_width(phi: &mut GridSdf, found: &Discs, keep: &[NarrowDisc], width: f64) {
    let r = 0.5 * width;
    let n = phi.n();
    let outside = |x: [f64; 2], c: [f64; 2]| (x[0] - c[0]).hypot(x[1] - c[1]) - r;
    for j in 0..=n {
        for i in 0..=n {
            let x = phi.pos(i, j);
            let mut value = phi.node(i, j);
            // Deeper than r the point is itself the centre of a full disc; two
            // cells outside no lattice edge reaches the outline any more.
            if value > -r && value < 2.0 * phi.h() {
                let nearest = found
                    .wide
                    .iter()
                    .map(|&c| outside(x, c))
                    .fold(f64::INFINITY, f64::min);
                value = value.max(nearest.min(1.0));
            }
            for disc in keep {
                // Next to a bounding edge the full disc has to fit into the box.
                let c = [
                    disc.centre[0].min(1.0 - r),
                    disc.centre[1].clamp(r, 1.0 - r),
                ];
                value = value.min(outside(x, c));
            }
            *phi.node_mut(i, j) = value;
        }
    }
}

/// Group discs into members: centres within `reach` of each other belong together.
fn members(discs: &[NarrowDisc], reach: f64) -> Vec<Vec<NarrowDisc>> {
    let mut taken = vec![false; discs.len()];
    let mut out = Vec::new();
    for start in 0..discs.len() {
        if taken[start] {
            continue;
        }
        taken[start] = true;
        let mut open = vec![start];
        let mut member = Vec::new();
        while let Some(k) = open.pop() {
            member.push(discs[k]);
            for (other, seen) in taken.iter_mut().enumerate() {
                let (a, b) = (discs[k].centre, discs[other].centre);
                if !*seen && (a[0] - b[0]).hypot(a[1] - b[1]) <= reach {
                    *seen = true;
                    open.push(other);
                }
            }
        }
        out.push(member);
    }
    out
}

/// Which lattice nodes hold material connected to the clamped left edge.
fn attached(phi: &GridSdf) -> Vec<bool> {
    let stride = phi.n() + 1;
    let solid = |k: usize| phi.nodes()[k] < 0.0;
    let mut reached = vec![false; stride * stride];
    let mut open: Vec<usize> = (0..stride)
        .map(|j| j * stride)
        .filter(|&k| solid(k))
        .collect();
    for &k in &open {
        reached[k] = true;
    }
    while let Some(k) = open.pop() {
        let (i, j) = (k % stride, k / stride);
        let near = [
            (i > 0).then(|| k - 1),
            (i + 1 < stride).then(|| k + 1),
            (j > 0).then(|| k - stride),
            (j + 1 < stride).then(|| k + stride),
        ];
        for next in near.into_iter().flatten() {
            if solid(next) && !reached[next] {
                reached[next] = true;
                open.push(next);
            }
        }
    }
    reached
}

/// Remove material that the clamp does not hold: it carries nothing, and a loose
/// piece leaves the elasticity solve without a unique answer.
fn remove_loose_pieces(phi: &mut GridSdf) {
    let reached = attached(phi);
    for (value, held) in phi.nodes_mut().iter_mut().zip(reached) {
        if *value < 0.0 && !held {
            *value = -*value;
        }
    }
}

/// One optimizer step that holds a smallest member width. The fixed run and the
/// one that can be interrupted and resumed both take it.
pub(crate) struct HeldStep<'a> {
    pub(crate) grid: &'a Quadtree,
    pub(crate) support: EdgeBand,
    pub(crate) settings: OptimizeSettings,
    pub(crate) width: f64,
    /// What the boundary earns with a unit of area.
    pub(crate) multiplier: f64,
}

impl HeldStep<'_> {
    /// `moved` without a member below the width, and its area a scheduled step
    /// from `volume` toward the target. Narrow members are widened. With
    /// `choose`, each is first tried without: the plate is solved both ways at
    /// the same area, narrowest member first, and the member goes when the plate
    /// is stiffer without it. `solve` gives the compliance and area of a shape,
    /// `None` for one it refuses, and stops the step when it breaks.
    pub(crate) fn shape<B>(
        &self,
        moved: &GridSdf,
        volume: f64,
        choose: bool,
        mut solve: impl FnMut(GridSdf) -> ControlFlow<B, Option<(f64, f64)>>,
    ) -> ControlFlow<B, GridSdf> {
        let target = volume
            + (self.settings.volfrac - volume).clamp(-AREA_SCHEDULE_STEP, AREA_SCHEDULE_STEP);
        let found = inscribed_discs(moved, self.width);
        let mut keep = members(&found.narrow, moved.h());
        let mut phi = self.hold(moved, &found, &keep.concat(), target);
        if !choose {
            return ControlFlow::Continue(phi);
        }
        // Material over the target is charged what the boundary earns with it.
        let mut cost = |phi: &GridSdf| {
            ControlFlow::Continue(solve(phi.clone())?.map_or(
                f64::INFINITY,
                |(compliance, volume)| {
                    compliance + 2.0 * self.multiplier * (volume - target).max(0.0)
                },
            ))
        };
        let radius = |member: &[NarrowDisc]| {
            #[allow(clippy::cast_precision_loss)]
            let count = member.len() as f64;
            member.iter().map(|disc| disc.radius).sum::<f64>() / count
        };
        keep.sort_by(|a, b| radius(a).total_cmp(&radius(b)));
        let mut least = cost(&phi)?;
        let mut at = 0;
        while at < keep.len() {
            let member = keep.remove(at);
            let without = self.hold(moved, &found, &keep.concat(), target);
            let spent = cost(&without)?;
            if spent < least {
                (phi, least) = (without, spent);
            } else {
                keep.insert(at, member);
                at += 1;
            }
        }
        ControlFlow::Continue(phi)
    }

    /// `moved` with the discs in `keep` widened to the stated width, all other
    /// material below it gone, and the area as near `target` as that allows.
    fn hold(&self, moved: &GridSdf, found: &Discs, keep: &[NarrowDisc], target: f64) -> GridSdf {
        let (settings, width, h) = (self.settings, self.width, moved.h());
        // A pad shallower than the width would itself be a member below it.
        let finish = |phi: &mut GridSdf| {
            retain_load_pad(phi, self.support, width.max(2.0 * h));
            remove_loose_pieces(phi);
        };
        let mut phi = moved.clone();
        hold_member_width(&mut phi, found, keep, width);
        finish(&mut phi);
        // Less than half the width per round, so no member loses its middle line.
        let reach = 0.45 * width;
        for _ in 0..4 {
            redistance(&mut phi, settings.band_cells);
            let (mut low, mut high) = (-reach, reach);
            let mut held = phi.clone();
            let mut off = f64::INFINITY;
            for k in 0..14 {
                let offset = if k == 0 { 0.0 } else { 0.5 * (low + high) };
                held.clone_from(&phi);
                for v in held.nodes_mut() {
                    *v += offset;
                }
                let found = inscribed_discs(&held, width);
                hold_member_width(&mut held, &found, &found.narrow, width);
                finish(&mut held);
                off = material_volume(self.grid, &held) - target;
                if off.abs() < 1e-3 {
                    break;
                }
                if off > 0.0 {
                    low = offset;
                } else {
                    high = offset;
                }
            }
            phi = held;
            if off.abs() < 1e-3 {
                break;
            }
        }
        phi
    }
}

/// Width of the narrowest member and a boundary point where it is, measured
/// without the discs above. From every crossing of the outline with a lattice
/// `refine` times finer than the grid, a ray goes straight into the material
/// until the level set says it has left it, or until it meets the bottom, the
/// top or the loaded edge. It counts when the side it leaves by lies within 60
/// degrees of head-on, and when the material goes on for a cell towards where
/// the two sides meet: a pointed corner is no member, however narrow its tip.
/// `None` when no ray crosses a member. The step along a ray, a twentieth of a
/// cell, is the resolution of the result.
#[must_use]
pub fn narrowest_member(phi: &GridSdf, refine: usize) -> Option<(f64, [f64; 2])> {
    let n = phi.n() * refine.max(1);
    #[allow(clippy::cast_precision_loss)]
    let h = 1.0 / n as f64;
    let step = 0.05 * phi.h();
    let mut best: Option<(f64, [f64; 2])> = None;
    let mut ray = |p: [f64; 2]| {
        let g = phi.gradient_at(p);
        let norm = g[0].hypot(g[1]);
        // Two outlines less than a cell apart flatten the level set between
        // them; it has no direction across the member there.
        if norm < 0.3 {
            return;
        }
        let dir = [-g[0] / norm, -g[1] / norm];
        let mut length = 0.0;
        let (q, out) = loop {
            length += step;
            let q = [p[0] + length * dir[0], p[1] + length * dir[1]];
            if q[0] < 0.0 {
                return;
            }
            if let Some(outward) = BOUNDING_EDGES.iter().find(|&&e| edge_distance(q, e) < 0.0) {
                break (q, *outward);
            }
            if phi.value_at(q) >= 0.0 {
                let g = phi.gradient_at(q);
                let norm = g[0].hypot(g[1]).max(f64::MIN_POSITIVE);
                break (q, [g[0] / norm, g[1] / norm]);
            }
        };
        if dir[0] * out[0] + dir[1] * out[1] < 0.5 {
            return;
        }
        // The sum of the outward normals of the two sides points to where they
        // meet; it is short where they are nearly parallel.
        let meet = [out[0] - dir[0], out[1] - dir[1]];
        let apart = meet[0].hypot(meet[1]);
        if apart > 0.2 {
            let on = |axis: usize| 0.5 * (p[axis] + q[axis]) + phi.h() * meet[axis] / apart;
            let further = [on(0), on(1)];
            let inside = |v: f64| (0.0..=1.0).contains(&v);
            if !(inside(further[0]) && inside(further[1])) || phi.value_at(further) >= 0.0 {
                return;
            }
        }
        if best.is_none_or(|(w, _)| length < w) {
            best = Some((length, p));
        }
    };
    #[allow(clippy::cast_precision_loss)]
    let at = |i: usize, j: usize| [i as f64 * h, j as f64 * h];
    for j in 0..=n {
        for i in 0..=n {
            for (a, b) in [(1, 0), (0, 1)] {
                if i + a > n || j + b > n {
                    continue;
                }
                let (p, q) = (at(i, j), at(i + a, j + b));
                let (u, v) = (phi.value_at(p), phi.value_at(q));
                if (u < 0.0) != (v < 0.0) {
                    let t = u / (u - v);
                    ray([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
                }
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::CheckpointStage;
    use crate::{Cantilever, HeldWidth, OptimizeCheckpoint, optimize_compliance};

    /// A strip of the given width through the middle of the box.
    fn strip(n: usize, width: f64, degrees: f64) -> GridSdf {
        let (sin, cos) = degrees.to_radians().sin_cos();
        GridSdf::from_fn(n, &move |x: f64, y: f64| {
            ((y - 0.5) * cos - (x - 0.5) * sin).abs() - 0.5 * width
        })
    }

    /// A corner of 20 to 60 degrees comes to a point, where any ray across it is as short as its
    /// step; its width counts from about a cell inside. A neck between two holes is a member.
    #[test]
    fn a_pointed_corner_is_no_member_and_a_neck_is_one() {
        let n = 32;
        for degrees in [20.0_f64, 40.0, 60.0] {
            let (sin, cos) = (0.5 * degrees).to_radians().sin_cos();
            let corner = GridSdf::from_fn(n, &move |x: f64, y: f64| {
                ((y - 0.5).abs() * cos) - (x - 0.2) * sin
            });
            let (width, at) = narrowest_member(&corner, 2).unwrap();
            let a_cell_in = 2.0 * corner.h() * sin / cos;
            assert!(
                width > 0.9 * a_cell_in && width < 3.0 * a_cell_in,
                "{degrees}: {width} at {at:?}"
            );
        }
        for gap in [0.05, 0.075] {
            let neck = GridSdf::from_fn(n, &move |x: f64, y: f64| {
                0.15 - (x - 0.5).hypot((y - 0.5).abs() - 0.15 - 0.5 * gap)
            });
            let (width, at) = narrowest_member(&neck, 2).unwrap();
            assert!(
                (width - gap).abs() < 0.1 * neck.h(),
                "{gap}: {width} at {at:?}"
            );
        }
    }

    #[test]
    fn a_strip_measures_its_own_width_at_every_angle() {
        for degrees in [0.0, 17.0, 45.0, 73.0] {
            for width in [0.06, 0.11, 0.2] {
                let (measured, _) = narrowest_member(&strip(64, width, degrees), 2).unwrap();
                assert!(
                    (measured - width).abs() < 0.1 / 64.0,
                    "{degrees} degrees: {width} measured {measured}"
                );
            }
        }
    }

    #[test]
    fn a_narrow_strip_is_widened_when_kept_and_gone_when_not() {
        for degrees in [0.0, 17.0, 45.0] {
            let phi = strip(64, 0.05, degrees);
            let found = inscribed_discs(&phi, 0.12);
            assert!(!found.narrow.is_empty());
            // Where the strip leaves the box at an angle, the edge stops the disc earlier.
            let inside = |disc: &&NarrowDisc| disc.centre.iter().all(|c| (0.1..0.9).contains(c));
            assert!(
                found
                    .narrow
                    .iter()
                    .filter(inside)
                    .all(|disc| (disc.radius - 0.025).abs() < 1e-3)
            );
            assert_eq!(
                members(&found.narrow, phi.h()).len(),
                1,
                "one strip is one member"
            );

            let mut kept = phi.clone();
            hold_member_width(&mut kept, &found, &found.narrow, 0.12);
            let (measured, _) = narrowest_member(&kept, 2).unwrap();
            assert!(
                (measured - 0.12).abs() < 0.1 / 64.0,
                "{degrees} degrees: {measured}"
            );

            let mut gone = phi;
            hold_member_width(&mut gone, &found, &[], 0.12);
            assert!(gone.nodes().iter().all(|&value| value >= 0.0));
        }
    }

    #[test]
    fn material_wider_than_the_stated_width_stays_as_it_is() {
        let phi = strip(64, 0.2, 17.0);
        let found = inscribed_discs(&phi, 0.12);
        assert!(found.narrow.is_empty());
        let mut held = phi.clone();
        hold_member_width(&mut held, &found, &found.narrow, 0.12);
        // Away from the box edges, where the strip is cut at an angle.
        for j in 0..=64 {
            for i in 16..=48 {
                let (before, after) = (phi.node(i, j), held.node(i, j));
                assert!(
                    (before < 0.0) == (after < 0.0)
                        && (before.abs() > 0.02 || (before - after).abs() < 1e-3)
                );
            }
        }
    }

    #[test]
    fn only_material_the_clamp_does_not_hold_is_removed() {
        let mut phi = GridSdf::from_fn(16, &|x: f64, y: f64| {
            ((y - 0.25).abs() - 0.1).min((x - 0.7).hypot(y - 0.75) - 0.12)
        });
        let beam = phi.value_at([0.9, 0.25]);
        remove_loose_pieces(&mut phi);
        assert!(phi.value_at([0.7, 0.75]) > 0.0);
        assert_eq!(phi.value_at([0.9, 0.25]).to_bits(), beam.to_bits());
    }

    const FIXTURE: Cantilever = Cantilever {
        load: 1.0,
        band: 0.125,
    };

    fn two_holes(level: u32) -> GridSdf {
        GridSdf::from_fn(1 << level, &|x: f64, y: f64| {
            (0.12 - (x - 0.35).hypot(y - 0.5)).max(0.12 - (x - 0.65).hypot(y - 0.5))
        })
    }

    fn bracket_settings(
        level: u32,
        iterations: usize,
        member_width: Option<HeldWidth>,
    ) -> OptimizeSettings {
        OptimizeSettings {
            level,
            iterations,
            volfrac: 0.45,
            nucleation_period: 4,
            hole_radius_cells: 2.0,
            member_width,
            ..OptimizeSettings::default()
        }
    }

    fn bracket(
        level: u32,
        iterations: usize,
        member_width: Option<HeldWidth>,
    ) -> (GridSdf, crate::OptimizeReport) {
        let mut phi = two_holes(level);
        let settings = bracket_settings(level, iterations, member_width);
        let report = optimize_compliance(&mut phi, FIXTURE, settings).unwrap();
        (phi, report)
    }

    /// G5: a run in steps, stopped and restored on the way, is the fixed run bit
    /// for bit, also through the step that chooses which members stay. A stop
    /// between two solves of that choice leaves the run where it was.
    #[test]
    fn a_resumed_run_holds_the_width_as_the_fixed_run_does() {
        let (level, steps) = (4, 16);
        let held = HeldWidth::over_last_quarter(0.1875, steps);
        let (_, free) = bracket(level, steps, None);
        let (phi, fixed) = bracket(level, steps, Some(held));
        assert_eq!(fixed.rows[..held.from_step], free.rows[..held.from_step]);
        assert_ne!(fixed.rows[held.from_step], free.rows[held.from_step]);

        let settings = bracket_settings(level, steps, Some(held));
        let mut run = OptimizeCheckpoint::new(two_holes(level), FIXTURE, settings).unwrap();
        let mut rows = run.advance(held.from_step).unwrap().rows;
        let before = run.geometry().nodes().to_vec();
        let mut solves = 0;
        let stopped = run.advance_one_controlled(usize::MAX, |stage| {
            solves += usize::from(stage == CheckpointStage::CandidateSolve(0));
            if solves == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        assert!(
            matches!(stopped, Ok(ControlFlow::Break(()))),
            "one candidate was solved: this step had no member to choose about"
        );
        assert_eq!(run.geometry().nodes(), before);
        assert_eq!(run.next_iteration(), held.from_step);

        rows.extend(run.advance(2).unwrap().rows);
        let (at, ell) = (run.next_iteration(), run.ell());
        let mut run =
            OptimizeCheckpoint::restore(run.into_geometry(), FIXTURE, settings, at, ell).unwrap();
        rows.extend(run.advance(steps).unwrap().rows);
        assert_eq!(rows, fixed.rows);
        let bits = |phi: &GridSdf| phi.nodes().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(run.geometry()), bits(&phi));
    }

    #[test]
    fn a_bracket_with_a_stated_width_has_no_narrower_member() {
        let (steps, width) = (16, 0.125);
        let held = HeldWidth::over_last_quarter(width, steps);
        assert_eq!(held.from_step, 12);
        let (free, free_report) = bracket(5, steps, None);
        let (phi, report) = bracket(5, steps, Some(held));
        assert_eq!(
            report.rows[..12],
            free_report.rows[..12],
            "the width changed a step before it is held"
        );
        let narrowest = |phi: &GridSdf, refine| narrowest_member(phi, refine).unwrap().0;
        assert!(
            narrowest(&free, 1) < 0.5 * width,
            "the free bracket would pass anyway"
        );
        for refine in [1, 2] {
            let measured = narrowest(&phi, refine);
            assert!(
                measured > width - 0.1 / 32.0,
                "{measured} on the lattice refined {refine} times"
            );
        }
        assert!(
            (report.volume[15] - free_report.volume[15]).abs() < 0.01,
            "the areas differ: {:?}",
            report.volume
        );
        let (with, without) = (report.compliance[15], free_report.compliance[15]);
        assert!(
            with < 1.15 * without,
            "the width costs too much: {without} J became {with} J"
        );
    }

    #[test]
    fn an_unresolved_width_is_refused_and_so_is_one_nobody_would_hold() {
        let settings = |width| OptimizeSettings {
            level: 3,
            iterations: 1,
            member_width: Some(HeldWidth {
                width,
                from_step: 0,
            }),
            ..OptimizeSettings::default()
        };
        for width in [0.0, -1.0, 0.24, 0.51, f64::NAN, f64::INFINITY] {
            let mut phi = strip(8, 0.7, 0.0);
            let before = phi.clone();
            assert!(
                optimize_compliance(&mut phi, FIXTURE, settings(width)).is_err(),
                "{width}"
            );
            assert_eq!(phi.nodes(), before.nodes());
            assert!(
                OptimizeCheckpoint::new(phi, FIXTURE, settings(width)).is_err(),
                "{width}"
            );
        }
        let held = settings(0.25);
        let projection = crate::volume::VolumeProjectionSettings {
            target: held.volfrac,
            tolerance: 1e-4,
            max_shift: 2.0,
            max_evaluations: 64,
        };
        let refused = crate::projected::ProjectedOptimizer::new(
            strip(8, 0.7, 0.0),
            FIXTURE,
            held,
            Vec::new(),
            projection,
            crate::projected::ProjectedSettings::default(),
        )
        .unwrap_err();
        assert!(refused.to_string().contains("member width"), "{refused}");
        let load =
            crate::RobustLoadCase::new(crate::DesignBoxEdge::Right, 0.375, 0.625, [0.0, -1.0], 1.0)
                .unwrap();
        assert!(
            crate::robust_descent::optimize_compliance_multi_load(
                &mut strip(8, 0.7, 0.0),
                &[load],
                settings(0.25),
                crate::RobustAggregate::WeightedSum,
            )
            .is_err()
        );
    }
}
