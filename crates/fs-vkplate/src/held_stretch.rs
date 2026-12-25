//! A sheet held all round in its own plane, stretched where it slopes.
//!
//! A ball on a trampoline, a finger on cling film, hail on a tent roof, a
//! gust in a sail, gas under a burst disc, a stick on a drumhead: a sheet that
//! slopes is longer than its shadow by half the square of the slope. Its rim
//! cannot come in, so the sheet stretches, and it pulls harder where it is
//! stretched more. A blow stretches it under the striker, long before the rest
//! of the sheet has moved.
//!
//! A flat sheet of extensional stiffness `E t` and Poisson's ratio `nu`, with
//! displacement `w` out of its plane and `u` in it, stores (Föppl 1907)
//!
//! ```text
//! e = sym grad u + 1/2 grad w (x) grad w,   N = C : e,   V = 1/2 integral N : e
//! div N = 0 inside,   u = 0 at the rim
//! ```
//!
//! `u` follows `w` at once: a stretch crosses a sheet at the speed of sound in
//! it, some 2 km/s in a plastic film, against 0.1 km/s for its waves.
//!
//! [`Body`]'s mean law puts the average of the half square everywhere instead.
//! Its pull is the same all over the sheet, so a dent much narrower than the
//! sheet hardly stretches it, however deep; and one hump over the whole sheet
//! stores 1.8 times what the balance in the plane leaves (at `nu` = 0.38; both
//! are tests below).
//!
//! `fs_plate::shell::head::nonlinear::MembraneReduction` owns the same energy
//! for a sheet known by a few of its shapes: one static solve for each pair of
//! them, done once. Here the sheet moves on its own grid of thousands of nodes,
//! where no set of shapes is chosen, and the balance is solved at every step.
//!
//! The balance is solved through its dual, a stress function `F` with
//! `N_xx = F_yy`, `N_yy = F_xx`, `N_xy = -F_xy`: one unknown at each node and at
//! a ring of places beyond them. The energy is the largest value over all `F`
//! of the work of its stresses on the half squares less what they store; a
//! rim that is held asks nothing of `F` there. `F` plus a plane has the same
//! stresses, so three of its values are pinned. The strains are taken from the
//! sheet's own links between neighbours, so that an even pull of 1 N/m gives
//! exactly the matrix of its tension, and the force is the exact derivative of
//! the energy.
//!
//! What is left out: the sheet's inertia in its own plane, any loss of the
//! stretching itself, slack (a film cannot push, but the sum with the sheet's
//! entered tension is not watched here), and a rim that gives.

use super::{Band, Body, add};
use std::cmp::Reverse;
use std::collections::BTreeMap;

/// Empty cells beyond the sheet on every side: the ring of the stress function, and one more that its stencils read.
const MARGIN: i64 = 2;

#[derive(Clone)]
pub(crate) struct HeldStretch {
    /// `E t` over a cell's area [N/m^3].
    stiffness: f64,
    /// Cells from one row to the next.
    row: usize,
    /// The cell of each node, and of each unknown of the stress function.
    nodes: Vec<usize>,
    unknowns: Vec<usize>,
    /// How much of the link to the left, right, lower and upper neighbour is a node's own: half of one it shares with
    /// another node, all of one to the rim, none where there is no node.
    share: [Vec<f64>; 4],
    /// 1 where at least one of the four corners up and right of a cell is a node.
    sheared: Vec<f64>,
    solve: Band,
    height: Vec<f64>,
    /// Rise to the next cell along x and y, and its mean over the two sides of a square of four cells.
    rise: [Vec<f64>; 2],
    slope: [Vec<f64>; 2],
    /// Strains times a cell's area on the way to the load, pulls [N/m] on the way back: xx, yy, xy.
    field: [Vec<f64>; 3],
    out: Vec<f64>,
    stress: Vec<f64>,
}

impl HeldStretch {
    /// The sheet's nodes by place in a grid of spacing `h` [m]; `extension` is `E t` [N/m].
    fn new(grid: &BTreeMap<(i64, i64), usize>, h: f64, extension: f64, poisson: f64) -> Result<HeldStretch, String> {
        let reach = |f: fn(&(i64, i64)) -> i64| (grid.keys().map(f).min().unwrap_or(0), grid.keys().map(f).max().unwrap_or(0));
        let ((x0, x1), (y0, y1)) = (reach(|p| p.0), reach(|p| p.1));
        let across = x1 - x0 + 1 + 2 * MARGIN;
        let cells = (across * (y1 - y0 + 1 + 2 * MARGIN)) as usize;
        let row = across as usize;
        let mut nodes = vec![0; grid.len()];
        let mut on = vec![0.0; cells];
        for (&(i, j), &node) in grid {
            let cell = ((j - y0 + MARGIN) * across + i - x0 + MARGIN) as usize;
            *nodes.get_mut(node).ok_or("a node beyond the sheet")? = cell;
            on[cell] = 1.0;
        }
        let zeros = || vec![0.0; cells];
        let (mut share, mut sheared) = ([zeros(), zeros(), zeros(), zeros()], zeros());
        for &c in &nodes {
            for (part, near) in share.iter_mut().zip([c - 1, c + 1, c - row, c + row]) { part[c] = 1.0 - 0.5 * on[near]; }
        }
        // Twice the energy a stress function stores, over `h^2 / E t`, as its stencils squared.
        let mut stencils: Vec<([(usize, f64); 4], [(usize, f64); 4], [f64; 3])> = Vec::new();
        for &c in &nodes {
            let xx = [(c - row, 1.0), (c, -2.0), (c + row, 1.0), (c, 0.0)];
            let yy = [(c - 1, 1.0), (c, -2.0), (c + 1, 1.0), (c, 0.0)];
            stencils.push((xx, yy, [1.0, 1.0, -poisson]));
        }
        for c in row..cells - row - 1 {
            // The part of this square that the sheet covers; its shear is spread over that part.
            let covered = 0.25 * (on[c] + on[c + 1] + on[c + row] + on[c + row + 1]);
            if covered > 0.0 {
                sheared[c] = 1.0;
                let xy = [(c, -1.0), (c + 1, 1.0), (c + row, 1.0), (c + row + 1, -1.0)];
                stencils.push((xy, [(c, 0.0); 4], [2.0 * (1.0 + poisson) / covered, 0.0, 0.0]));
            }
        }
        let mut places: BTreeMap<usize, Option<usize>> = stencils.iter()
            .flat_map(|(a, b, _)| a.iter().chain(b)).filter(|p| p.1 != 0.0).map(|p| (p.0, None)).collect();
        // Three places that no line passes through: the first, the last and the one furthest to the right.
        let pins = [places.keys().next().copied(), places.keys().next_back().copied(), places.keys().copied().min_by_key(|c| Reverse(c % row))];
        let mut unknowns = Vec::new();
        for (&place, slot) in &mut places {
            if !pins.contains(&Some(place)) {
                *slot = Some(unknowns.len());
                unknowns.push(place);
            }
        }
        let mut rows = vec![BTreeMap::new(); unknowns.len()];
        for (a, b, [aa, bb, ab]) in &stencils {
            for (p, q, weight) in [(a, a, *aa), (b, b, *bb), (a, b, *ab), (b, a, *ab)] {
                for &(i, vi) in p {
                    for &(j, vj) in q {
                        let value = weight * vi * vj;
                        if value == 0.0 { continue; }
                        if let (Some(Some(i)), Some(Some(j))) = (places.get(&i), places.get(&j)) { add(&mut rows, *i, *j, value); }
                    }
                }
            }
        }
        let solve = Band::factor(&rows).map_err(|_| "the sheet is not one piece without a hole".to_string())?;
        let stress = vec![0.0; unknowns.len()];
        Ok(HeldStretch {
            stiffness: extension / (h * h), row, nodes, unknowns, share, sheared, solve, height: zeros(), rise: [zeros(), zeros()],
            slope: [zeros(), zeros()], field: [zeros(), zeros(), zeros()], out: zeros(), stress,
        })
    }

    /// The energy [J] that displacement `w` [m] stretches into the sheet; its derivative by each node's displacement [N] is added to `g`.
    pub(crate) fn pull(&mut self, w: &[f64], g: &mut [f64]) -> f64 {
        let row = self.row;
        // Every cell that has neighbours on all sides; a cell of the empty margin adds nothing, also not across a row's end.
        let (o, n) = (row + 1, self.height.len() - 2 * (row + 1));
        for (&cell, w) in self.nodes.iter().zip(w) { self.height[cell] = *w; }
        let [dx, dy] = &mut self.rise;
        {
            let (here, right, up) = (&self.height[o..][..n], &self.height[o + 1..][..n], &self.height[o + row..][..n]);
            let (dx, dy) = (&mut dx[o..][..n], &mut dy[o..][..n]);
            for i in 0..n {
                dx[i] = right[i] - here[i];
                dy[i] = up[i] - here[i];
            }
        }
        let [xx, yy, xy] = &mut self.field;
        {
            let [l, r, b, t] = &self.share;
            let (l, r, b, t) = (&l[o..][..n], &r[o..][..n], &b[o..][..n], &t[o..][..n]);
            let (left, right, above) = (&dx[o - 1..][..n], &dx[o..][..n], &dx[o + row..][..n]);
            let (low, high, beside) = (&dy[o - row..][..n], &dy[o..][..n], &dy[o + 1..][..n]);
            let [mx, my] = &mut self.slope;
            let (mx, my, on) = (&mut mx[o..][..n], &mut my[o..][..n], &self.sheared[o..][..n]);
            let (xx, yy, xy) = (&mut xx[o..][..n], &mut yy[o..][..n], &mut xy[o..][..n]);
            for i in 0..n {
                xx[i] = 0.5 * (l[i] * left[i] * left[i] + r[i] * right[i] * right[i]);
                yy[i] = 0.5 * (b[i] * low[i] * low[i] + t[i] * high[i] * high[i]);
                mx[i] = 0.5 * (right[i] + above[i]);
                my[i] = 0.5 * (high[i] + beside[i]);
                xy[i] = on[i] * mx[i] * my[i];
            }
        }
        {
            let (below, level, above) = (&xx[o - row..][..n], &xx[o..][..n], &xx[o + row..][..n]);
            let (left, here, right) = (&yy[o - 1..][..n], &yy[o..][..n], &yy[o + 1..][..n]);
            let (a, b, c, d) = (&xy[o..][..n], &xy[o - 1..][..n], &xy[o - row..][..n], &xy[o - row - 1..][..n]);
            let out = &mut self.out[o..][..n];
            for i in 0..n {
                out[i] = (below[i] - 2.0 * level[i] + above[i]) + (left[i] - 2.0 * here[i] + right[i]) - (a[i] - b[i] - c[i] + d[i]);
            }
        }
        for (f, &cell) in self.stress.iter_mut().zip(&self.unknowns) { *f = self.stiffness * self.out[cell]; }
        self.solve.solve(&mut self.stress);
        let mut energy = 0.0;
        // The heights were read for the last time above: the stress function takes their place. The pins stay zero.
        for &cell in &self.nodes { self.height[cell] = 0.0; }
        for (f, &cell) in self.stress.iter().zip(&self.unknowns) {
            energy += 0.5 * f * self.out[cell];
            self.height[cell] = *f;
        }
        {
            let f = &self.height;
            let (below, here, above) = (&f[o - row..][..n], &f[o..][..n], &f[o + row..][..n]);
            let (left, right, corner) = (&f[o - 1..][..n], &f[o + 1..][..n], &f[o + row + 1..][..n]);
            let (xx, yy, xy, on) = (&mut xx[o..][..n], &mut yy[o..][..n], &mut xy[o..][..n], &self.sheared[o..][..n]);
            for i in 0..n {
                xx[i] = below[i] - 2.0 * here[i] + above[i];
                yy[i] = left[i] - 2.0 * here[i] + right[i];
                xy[i] = 0.5 * on[i] * (right[i] + above[i] - here[i] - corner[i]);
            }
        }
        for &cell in &self.unknowns { self.height[cell] = 0.0; }
        // The force along each link: the pull at its two ends times its rise, and the shear beside it times the slope across it.
        let [mx, my] = &mut self.slope;
        {
            let (mx, my, xy) = (&mut mx[o..][..n], &mut my[o..][..n], &xy[o..][..n]);
            for i in 0..n { (mx[i], my[i]) = (xy[i] * my[i], xy[i] * mx[i]); }
        }
        {
            let [l, r, b, t] = &self.share;
            let (l, r, b, t) = (&l[o + 1..][..n], &r[o..][..n], &b[o + row..][..n], &t[o..][..n]);
            let (here, right) = (&xx[o..][..n], &xx[o + 1..][..n]);
            let (level, above) = (&yy[o..][..n], &yy[o + row..][..n]);
            let (up, down) = (&mx[o..][..n], &mx[o - row..][..n]);
            let (east, west) = (&my[o..][..n], &my[o - 1..][..n]);
            let (dx, dy) = (&mut dx[o..][..n], &mut dy[o..][..n]);
            for i in 0..n {
                dx[i] = (here[i] * r[i] + right[i] * l[i]) * dx[i] + up[i] + down[i];
                dy[i] = (level[i] * t[i] + above[i] * b[i]) * dy[i] + east[i] + west[i];
            }
        }
        for (g, &c) in g.iter_mut().zip(&self.nodes) { *g += (dx[c - 1] - dx[c]) + (dy[c - row] - dy[c]); }
        energy.max(0.0)
    }
}

impl Body {
    /// Let this flat sheet, held all round, stretch where it slopes, in place of the mean law it may have. `extension_n_per_m` is
    /// `E t`. Returns the receipt line. Refuses a shell, a free edge, a hole, a sheet that has already moved and a second call.
    ///
    /// # Errors
    /// As above.
    pub fn attach_held_stretch(&mut self, extension_n_per_m: f64, poisson: f64) -> Result<Vec<String>, String> {
        let refuse = |why: &str| Err(format!("{}: held stretch: {why}", self.name));
        if self.vk.is_some() || self.n < 2 || self.rest_z.iter().any(|z| *z != 0.0) { return refuse("it needs a flat sheet"); }
        if self.held.is_some() { return refuse("it attaches once"); }
        if self.psi != 0.0 || self.w.iter().chain(&self.wp).any(|w| *w != 0.0) { return refuse("the sheet has already moved"); }
        if !(extension_n_per_m > 0.0 && extension_n_per_m.is_finite() && poisson > -1.0 && poisson < 0.5 + f64::EPSILON) {
            return refuse("it needs a positive stiffness and a Poisson's ratio between -1 and 0.5");
        }
        // Every place beyond the sheet that a node has for a neighbour holds it, or this is a free edge or a hole.
        let beyond: usize = self.grid_index.keys()
            .map(|&(i, j)| [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)].iter().filter(|p| !self.grid_index.contains_key(*p)).count()).sum();
        if (self.lap.val.iter().sum::<f64>() - beyond as f64).abs() > 0.5 { return refuse("it needs a sheet held all round, without a hole"); }
        let held = match HeldStretch::new(&self.grid_index, self.h, extension_n_per_m, poisson) {
            Ok(held) => held,
            Err(why) => return refuse(&why),
        };
        let line = format!(
            "held stretch: E t = {extension_n_per_m:.3e} N/m, {} unknowns of the stress function{}",
            held.unknowns.len(), if self.berger > 0.0 { "; it takes the mean law's place" } else { "" },
        );
        self.berger = 0.0;
        self.held = Some(Box::new(held));
        Ok(vec![line])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Contact, Edge, Instrument, Law, Nonlinear, PlateSpec};
    use std::f64::consts::PI;

    /// The cover film of a round jar, 0.05 mm thick.
    const RADIUS: f64 = 0.05;
    const YOUNG: f64 = 3.0e9;
    const THICK: f64 = 5e-5;
    const POISSON: f64 = 0.38;

    fn cover(cells: usize, tension: f64, edge: Edge, hole: f64) -> Body {
        let spec = PlateSpec {
            radius: RADIUS, hole, grid: RADIUS / cells as f64, edge, thickness: &|_| THICK, rest_height: &|_| 0.0, young: YOUNG, poisson: POISSON, density: 1200.0,
            tension, bending: false, nonlinear: if edge == Edge::Clamped { Nonlinear::Berger } else { Nonlinear::None }, t60: [(0.0, 0.0); 2], support: None, muffle: None,
        };
        Body::plate_impl("cover", &spec, None, false, None, &[]).unwrap()
    }

    fn held(cells: usize, tension: f64) -> Body {
        let mut body = cover(cells, tension, Edge::Clamped, 0.0);
        let line = body.attach_held_stretch(YOUNG * THICK, POISSON).unwrap().remove(0);
        assert!(line.contains("takes the mean law's place"), "{line}");
        body
    }

    fn set(body: &mut Body, w: impl Fn(f64, f64) -> f64) {
        for (w0, p) in body.w.iter_mut().zip(&body.xy) { *w0 = w(p[0], p[1]); }
    }

    #[test]
    fn a_cover_film_blown_into_a_shallow_bowl_stores_what_the_balance_in_its_plane_leaves() {
        // w = w0 (1 - r^2/a^2): the half square of the slope is c r^2, c = 2 w0^2/a^4, and in-plane balance with a rim that is held
        // gives u = A (r^3 - a^2 r), A = -(3 - nu) c/8 (by hand). Neither the energy nor the pull in the middle is an input.
        let (w0, a, nu) = (2e-3, RADIUS, POISSON);
        let c = 2.0 * w0 * w0 / a.powi(4);
        let u3 = -(3.0 - nu) * c / 8.0;
        let stiff = YOUNG * THICK / (1.0 - nu * nu);
        let exact = PI * c * stiff * a.powi(6) * (((3.0 + nu) * u3 + c) / 6.0 - (1.0 + nu) * u3 / 4.0);
        let mut found = Vec::new();
        for cells in [12, 24, 48] {
            let mut body = held(cells, 0.0);
            set(&mut body, |x, y| w0 * (1.0 - (x * x + y * y) / (a * a)));
            let energy = body.nonlinear_gradient();
            found.push((energy / exact - 1.0).abs());
            println!("{cells} cells: {energy:.4e} J against {exact:.4e} J");
        }
        // The rim is a staircase of cells, so the error falls with the first power of their size.
        assert!(found[0] < 0.08 && found[1] < 0.75 * found[0] && found[2] < 0.75 * found[1], "{found:?}");
        // The mean law stores 1.8 times as much in the same bowl.
        let mut mean = cover(48, 0.0, Edge::Clamped, 0.0);
        set(&mut mean, |x, y| w0 * (1.0 - (x * x + y * y) / (a * a)));
        mean.linear_forces();
        let ratio = mean.nonlinear_gradient() / exact;
        assert!((ratio / 1.813 - 1.0).abs() < 0.04, "{ratio}");
    }

    #[test]
    fn the_force_is_the_derivative_of_the_energy() {
        // Any shape: a dent off the middle, a wave, and a jagged part that alternates from node to node.
        let mut body = held(11, 0.0);
        let shape = |x: f64, y: f64| 1e-3 * (-((x - 0.02).powi(2) + (y + 0.01).powi(2)) / 1e-4).exp() + 2e-4 * (90.0 * x).sin() * (70.0 * y).cos();
        set(&mut body, shape);
        for (k, w) in body.w.iter_mut().enumerate() { *w += if k % 2 == 0 { 3e-5 } else { -1e-5 }; }
        let (start, energy) = (body.w.clone(), body.nonlinear_gradient());
        let force = body.g.clone();
        assert!(energy > 0.0);
        for probe in 0..5 {
            let push: Vec<f64> = (0..body.n).map(|k| (((k * 7919 + probe * 104_729) % 1009) as f64 / 504.0 - 1.0) * 1e-8).collect();
            let mut side = |sign: f64| { for ((w, s), p) in body.w.iter_mut().zip(&start).zip(&push) { *w = s + sign * p; } body.nonlinear_gradient() };
            let measured = 0.5 * (side(1.0) - side(-1.0));
            let expected: f64 = force.iter().zip(&push).map(|(g, p)| g * p).sum();
            assert!((measured - expected).abs() < 1e-6 * expected.abs().max(1e-12), "{measured} against {expected}");
        }
    }

    #[test]
    fn a_ridge_along_a_square_roof_and_one_across_it_pull_alike() {
        // A square tent roof raised along x = 0 into a ridge, and the same roof turned by a quarter: the same energy, and forces turned.
        let nodes: BTreeMap<_, _> = (-7..=7).flat_map(|j: i64| (-7..=7).map(move |i: i64| (i, j))).enumerate().map(|(k, p)| (p, k)).collect();
        let mut roof = HeldStretch::new(&nodes, 0.1, 4e5, 0.3).unwrap();
        let mut raise = |turned: bool| {
            let mut w = vec![0.0; nodes.len()];
            for (&(i, j), &k) in &nodes {
                let (x, y) = if turned { (j, i) } else { (i, j) };
                w[k] = 0.02 * (8 - x.abs()) as f64 * (1.0 + 0.05 * y as f64);
            }
            let mut g = vec![0.0; w.len()];
            (roof.pull(&w, &mut g), g)
        };
        let ((a, along), (b, across)) = (raise(false), raise(true));
        assert!((a / b - 1.0).abs() < 1e-9, "{a} against {b}");
        let largest = along.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        for (&(i, j), &k) in &nodes { assert!((along[k] - across[nodes[&(j, i)]]).abs() < 1e-9 * largest); }
    }

    #[test]
    fn a_dent_in_a_sheet_twice_as_wide_stores_little_less_and_not_a_quarter() {
        // The same dent, w0 exp(-r^2/9) in cells, in round sheets of 12 and 24 cells' radius. The balance in the plane of a round sheet held
        // at its rim, integrated by quadrature without any grid of cells (u" + u'/r - u/r^2 = -[(w'^2/2)' + (1 - nu) w'^2/2r]), gives
        // 1.7177e-3 J and 1.5604e-3 J: the wider sheet gives a little more around the dent. The mean law spreads the stretch over four
        // times the area and stores a quarter.
        let exact = [1.7177e-3, 1.5604e-3];
        let stored = |cells: usize, local: bool| {
            let nodes = |body: &mut Body| { set(body, |x, y| { let r2 = (x * x + y * y) / (RADIUS / 48.0).powi(2); 1e-3 * (-r2 / 9.0).exp() }); body.linear_forces(); body.nonlinear_gradient() };
            let spec = PlateSpec {
                radius: RADIUS * cells as f64 / 48.0, hole: 0.0, grid: RADIUS / 48.0, edge: Edge::Clamped, thickness: &|_| THICK, rest_height: &|_| 0.0, young: YOUNG, poisson: POISSON,
                density: 1200.0, tension: 60.0, bending: false, nonlinear: Nonlinear::Berger, t60: [(0.0, 0.0); 2], support: None, muffle: None,
            };
            let mut body = Body::plate_impl("sheet", &spec, None, false, None, &[]).unwrap();
            if local { body.attach_held_stretch(YOUNG * THICK, POISSON).unwrap(); }
            nodes(&mut body)
        };
        let (narrow, wide, mean) = (stored(12, true), stored(24, true), stored(24, false) / stored(12, false));
        println!("{narrow:.4e} and {wide:.4e} J against {:.4e} and {:.4e} J; by the mean law {mean:.3} of the energy", exact[0], exact[1]);
        assert!((wide / narrow / (exact[1] / exact[0]) - 1.0).abs() < 0.02, "{}", wide / narrow);
        // The dent is three cells wide: the slope between two nodes is a little less than the steepest one.
        for (found, exact) in [(narrow, exact[0]), (wide, exact[1])] { assert!((found / exact - 1.0).abs() < 0.15, "{found} against {exact}"); }
        assert!((mean - 0.25).abs() < 0.03, "{mean}");
    }

    /// A pea of 0.2 g thrown at the middle of the film: for how long it touches it [s], and the energy there is after `seconds` against the first.
    fn thrown(speed: f64, rate: f64, seconds: f64) -> (f64, f64) {
        let mut world = Instrument::new(rate);
        let film = world.add(held(16, 60.0));
        let pea = world.add(Body::point("pea", 2e-4));
        let middle = world.bodies[film].footprint(0.0, 0.0, 0.0);
        world.contacts.push(Contact::new(
            middle.iter().map(|&(i, w)| (film, i, w)).collect(), vec![(pea, 0, 1.0)], 0.0, Law::Power { k: 1e6, alpha: 1.5, mu: 0.0 },
        ));
        let dt = world.k();
        world.bodies[pea].w[0] = -speed * dt;
        let start = 0.5 * 2e-4 * speed * speed;
        let mut on = 0;
        for _ in 0..(seconds * rate) as usize {
            world.step(&mut []);
            if world.contacts[0].force > 0.0 { on += 1; }
        }
        let film = &mut world.bodies[film];
        let end = film.discrete_energy(dt) + 0.5 * 2e-4 * ((world.bodies[pea].w[0] - world.bodies[pea].wp[0]) / dt).powi(2);
        (f64::from(on) * dt, end / start)
    }

    #[test]
    fn a_pea_thrown_harder_leaves_the_film_sooner_and_no_energy_is_made() {
        // On a film whose pull never changed the time would be the same at every speed, or longer (the contact is far stiffer than the film).
        let (slow, fast) = (thrown(0.5, 192_000.0, 0.006), thrown(4.0, 192_000.0, 0.006));
        println!("on the film for {:.3} and {:.3} ms; {:.6} and {:.6} of the energy left", 1e3 * slow.0, 1e3 * fast.0, slow.1, fast.1);
        assert!(fast.0 < 0.75 * slow.0, "{} s against {} s", fast.0, slow.0);
        // The pull is that of the shape each step starts from (leapfrog), so the energy is right to the second order of the step: half the step leaves
        // a quarter of the error, and five times the time leaves no more of it.
        let (finer, later) = (thrown(4.0, 384_000.0, 0.006), thrown(4.0, 192_000.0, 0.030));
        println!("with half the step {:.6}, after 30 ms {:.6}", finer.1, later.1);
        assert!((slow.1 - 1.0).abs() < 1e-3 && (fast.1 - 1.0).abs() < 1e-3, "{} {}", slow.1, fast.1);
        assert!((finer.1 - 1.0).abs() < 0.4 * (fast.1 - 1.0).abs().max(1e-5), "{} {}", finer.1, fast.1);
        assert!((later.1 - 1.0).abs() < 1e-3, "{}", later.1);
    }

    #[test]
    fn sheets_that_nothing_holds_all_round_are_refused() {
        let ask = |mut body: Body| body.attach_held_stretch(YOUNG * THICK, POISSON).unwrap_err();
        assert!(ask(cover(12, 0.0, Edge::Free, 0.0)).contains("held all round"));
        assert!(ask(Body::point("pea", 2e-4)).contains("flat sheet"));
        assert!(ask(held(12, 0.0)).contains("attaches once"));
        let mut moved = cover(12, 60.0, Edge::Clamped, 0.0);
        moved.w[3] = 1e-4;
        assert!(ask(moved).contains("already moved"));
        assert!(cover(12, 0.0, Edge::Clamped, 0.0).attach_held_stretch(0.0, POISSON).is_err());
        assert!(cover(12, 0.0, Edge::Clamped, 0.0).attach_held_stretch(1e5, 0.7).is_err());
    }
}
