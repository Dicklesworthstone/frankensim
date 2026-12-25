//! How a bent sheet stretches, and how its stress pulls back, as passes over a grid with an empty margin.
//!
//! A sheet that bends out of its plane by more than its thickness must also stretch: the strain along x is half the
//! square of the slope along x, and so for y and for the shear. For a sheet that is not flat at rest each square
//! becomes `s (s + 2 S)`, `s` the slope of the displacement and `S` that of the rest shape. The incompatible part of
//! that strain loads the sheet's stress function `F`, and the second derivatives of `F`, the stresses, pull on the slopes.
//!
//! `AnnularMembrane` holds the same load as a list of products of two nodes' displacements for every row of the system
//! for `F`, some fifty to a row, and its gradient as the transposed list. Those products are the squares above, multiplied out.
//! Here they stay squares: slopes between neighbours, three strains, one stencil, each a short loop over neighbouring
//! numbers, about a tenth of the arithmetic. The result is the same sum in another order, so its last bits are others.
//!
//! A car's bonnet, a sail, a glacier's surface crust and a gong all stretch this way.

use std::collections::{BTreeMap, BTreeSet};

/// Empty cells beyond the sheet on every side.
const MARGIN: i64 = 2;

/// A node without a neighbour on one side: its slope from the nodes there are.
#[derive(Clone, Debug)]
struct End {
    cell: usize,
    along_y: bool,
    slope: Vec<(usize, f64)>,
    rest: f64,
    now: f64,
    pull: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct StrainGrid {
    /// Cells from one row to the next.
    row: usize,
    /// The cells from the first to the last node of each grid row.
    spans: Vec<(usize, usize)>,
    /// The cell of each node, of each inner unknown of the stress function, and of each cell on the hole's side with
    /// the values there of the hole's three free motions (a rise and two tilts of the stress function).
    nodes: Vec<usize>,
    inner: Vec<usize>,
    hole: Vec<(usize, [f64; 3])>,
    per_h2: f64,
    /// 1/h where a cell and the next one along x (along y) are both nodes.
    joined: [Vec<f64>; 2],
    /// 1/4 where a node has neighbours on both sides along x (along y).
    between: [Vec<f64>; 2],
    /// 1 where four nodes round a cell carry shear.
    sheared: Vec<f64>,
    ends: Vec<End>,
    /// The rest heights that the rest slopes were taken from.
    rest_from: Vec<f64>,
    rest: [Vec<f64>; 2],
    rest_shear: [Vec<f64>; 2],
    height: Vec<f64>,
    slope: [Vec<f64>; 2],
    /// Slopes at the middle of a cell of four nodes, displacement and rest shape together.
    middle: [Vec<f64>; 2],
    /// Three fields of scratch: strains on the way to the load, pulls on the way back.
    field: [Vec<f64>; 3],
    out: Vec<f64>,
}

impl StrainGrid {
    /// The sheet's nodes by place in the grid of spacing `h`, the places of the stress function's inner unknowns in their order,
    /// and what the stress function is, in terms of the hole's three motions, at a place that is no inner unknown.
    ///
    /// # Errors
    /// A place that cannot give a slope, or an inner unknown without its four cells of nodes.
    pub(crate) fn new(nodes: &BTreeMap<(i64, i64), usize>, inner: &[(i64, i64)], h: f64, hole: impl Fn(i64, i64) -> Option<[f64; 3]>) -> Result<StrainGrid, String> {
        let reach = |f: fn(&(i64, i64)) -> i64| (nodes.keys().map(f).min().unwrap_or(0), nodes.keys().map(f).max().unwrap_or(0));
        let ((x0, x1), (y0, y1)) = (reach(|p| p.0), reach(|p| p.1));
        let across = x1 - x0 + 1 + 2 * MARGIN;
        let cell = |i: i64, j: i64| ((j - y0 + MARGIN) * across + i - x0 + MARGIN) as usize;
        let cells = (across * (y1 - y0 + 1 + 2 * MARGIN)) as usize;
        let zeros = || vec![0.0; cells];
        let (mut joined, mut between, mut sheared) = ([zeros(), zeros()], [zeros(), zeros()], zeros());
        let mut ends = Vec::new();
        let mut places = vec![0; nodes.len()];
        let mut spans: BTreeMap<i64, (i64, i64)> = BTreeMap::new();
        for (&(i, j), &node) in nodes {
            *places.get_mut(node).ok_or("a node beyond the sheet")? = cell(i, j);
            let span = spans.entry(j).or_insert((i, i));
            *span = (span.0.min(i), span.1.max(i));
            for (axis, (di, dj)) in [(1, 0), (0, 1)].into_iter().enumerate() {
                let at = |d: i64| nodes.contains_key(&(i + d * di, j + d * dj)).then(|| cell(i + d * di, j + d * dj));
                let here = cell(i, j);
                if at(1).is_some() { joined[axis][here] = 1.0 / h; }
                let slope = match (at(-1), at(1)) {
                    (Some(_), Some(_)) => { between[axis][here] = 0.25; continue; }
                    (None, Some(b)) => match at(2) {
                        Some(c) => vec![(here, -1.5 / h), (b, 2.0 / h), (c, -0.5 / h)],
                        None => vec![(here, -1.0 / h), (b, 1.0 / h)],
                    },
                    (Some(a), None) => match at(-2) {
                        Some(c) => vec![(here, 1.5 / h), (a, -2.0 / h), (c, 0.5 / h)],
                        None => vec![(here, 1.0 / h), (a, -1.0 / h)],
                    },
                    (None, None) => return Err("a node without neighbours has no slope".into()),
                };
                ends.push(End { cell: here, along_y: axis == 1, slope, rest: 0.0, now: 0.0, pull: 0.0 });
            }
        }
        let known: BTreeSet<_> = inner.iter().copied().collect();
        for &(i, j) in inner {
            for (a, b) in [(i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)] {
                if [(0, 0), (1, 0), (0, 1), (1, 1)].iter().any(|&(di, dj)| !nodes.contains_key(&(a + di, b + dj))) {
                    return Err("an inner unknown without four whole cells".into());
                }
                sheared[cell(a, b)] = 1.0;
            }
        }
        // A stencil on a node reads the stress function one place away, so nothing further off acts.
        let mut rim = BTreeMap::new();
        for &(i, j) in nodes.keys() {
            for place in [(i, j), (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)] {
                if let Some(motions) = (!known.contains(&place)).then(|| hole(place.0, place.1)).flatten() { rim.insert(place, motions); }
            }
        }
        for &(i, j) in inner {
            for place in [(i - 1, j - 1), (i + 1, j - 1), (i - 1, j + 1), (i + 1, j + 1)] {
                if let Some(motions) = (!known.contains(&place)).then(|| hole(place.0, place.1)).flatten() { rim.insert(place, motions); }
            }
        }
        // A hole's inside lies between the nodes of its rows, and so within their spans.
        if rim.keys().any(|&(i, j)| spans.get(&j).is_none_or(|&(a, b)| i < a || i > b)) { return Err("the hole reaches the sheet's outline".into()); }
        Ok(StrainGrid {
            row: across as usize,
            spans: spans.iter().map(|(&j, &(a, b))| (cell(a, j), cell(b, j) + 1)).collect(),
            nodes: places, inner: inner.iter().map(|&(i, j)| cell(i, j)).collect(),
            hole: rim.into_iter().map(|((i, j), motions)| (cell(i, j), motions)).collect(),
            per_h2: 1.0 / (h * h), joined, between, sheared, ends, rest_from: vec![f64::NAN; nodes.len()],
            rest: [zeros(), zeros()], rest_shear: [zeros(), zeros()], height: zeros(), slope: [zeros(), zeros()],
            middle: [zeros(), zeros()], field: [zeros(), zeros(), zeros()], out: zeros(),
        })
    }

    /// Slopes along x and y of `heights` at the nodes, into `slope`, and at the middle of the cells, into `middle`.
    fn slopes(&mut self, heights: &[f64]) {
        for (&cell, w) in self.nodes.iter().zip(heights) { self.height[cell] = *w; }
        let [sx, sy] = &mut self.slope;
        for &(from, to) in &self.spans {
            let n = to - from;
            let (here, right, up) = (&self.height[from..][..n], &self.height[from + 1..][..n], &self.height[from + self.row..][..n]);
            let (jx, jy) = (&self.joined[0][from..][..n], &self.joined[1][from..][..n]);
            let (sx, sy) = (&mut sx[from..][..n], &mut sy[from..][..n]);
            for i in 0..n {
                sx[i] = (right[i] - here[i]) * jx[i];
                sy[i] = (up[i] - here[i]) * jy[i];
            }
        }
        for end in &mut self.ends { end.now = end.slope.iter().map(|&(cell, weight)| weight * self.height[cell]).sum(); }
    }

    /// The load on the stress function by displacement `w` of a sheet whose rest heights are `z`: `eh` times the incompatible
    /// strain, one value per inner unknown and then one per motion of the hole.
    pub(crate) fn load(&mut self, w: &[f64], z: &[f64], eh: f64, load: &mut [f64]) {
        assert!(w.len() == self.nodes.len() && z.len() == w.len() && load.len() == self.inner.len() + 3, "a height per node, a load per unknown");
        if self.rest_from != z {
            self.slopes(z);
            self.rest_from.copy_from_slice(z);
            self.rest.clone_from(&self.slope);
            for end in &mut self.ends { end.rest = end.now; }
            for &(from, to) in &self.spans {
                for i in from..to {
                    self.rest_shear[0][i] = 0.5 * (self.rest[0][i] + self.rest[0][i + self.row]);
                    self.rest_shear[1][i] = 0.5 * (self.rest[1][i] + self.rest[1][i + 1]);
                }
            }
        }
        self.slopes(w);
        let row = self.row;
        let [xx, yy, xy] = &mut self.field;
        // Squares first; the strain along y needs the row before.
        for &(from, to) in &self.spans {
            let n = to - from;
            let (sx, sy) = (&self.slope[0][from..][..n], &self.slope[1][from..][..n]);
            let (rx, ry) = (&self.rest[0][from..][..n], &self.rest[1][from..][..n]);
            let (kx, ky) = (&mut self.out[from..][..n], &mut xy[from..][..n]);
            for i in 0..n {
                kx[i] = sx[i] * (sx[i] + 2.0 * rx[i]);
                ky[i] = sy[i] * (sy[i] + 2.0 * ry[i]);
            }
        }
        for &(from, to) in &self.spans {
            let n = to - from;
            let (left, here) = (&self.out[from - 1..][..n], &self.out[from..][..n]);
            let (below, level) = (&xy[from - row..][..n], &xy[from..][..n]);
            let (bx, by) = (&self.between[0][from..][..n], &self.between[1][from..][..n]);
            let (xx, yy) = (&mut xx[from..][..n], &mut yy[from..][..n]);
            for i in 0..n {
                xx[i] = bx[i] * (left[i] + here[i]);
                yy[i] = by[i] * (below[i] + level[i]);
            }
        }
        for end in &self.ends { (if end.along_y { &mut *yy } else { &mut *xx })[end.cell] += 0.5 * end.now * (end.now + 2.0 * end.rest); }
        for &(from, to) in &self.spans {
            let n = to - from;
            let (sx, above) = (&self.slope[0][from..][..n], &self.slope[0][from + row..][..n]);
            let (sy, right) = (&self.slope[1][from..][..n], &self.slope[1][from + 1..][..n]);
            let (rx, ry) = (&self.rest_shear[0][from..][..n], &self.rest_shear[1][from..][..n]);
            let on = &self.sheared[from..][..n];
            let [mx, my] = &mut self.middle;
            let (mx, my, xy) = (&mut mx[from..][..n], &mut my[from..][..n], &mut xy[from..][..n]);
            for i in 0..n {
                let (dx, dy) = (0.5 * (sx[i] + above[i]), 0.5 * (sy[i] + right[i]));
                mx[i] = dx + rx[i];
                my[i] = dy + ry[i];
                xy[i] = on[i] * (dx * my[i] + rx[i] * dy);
            }
        }
        for &(from, to) in &self.spans {
            let n = to - from;
            let (below, level, above) = (&xx[from - row..][..n], &xx[from..][..n], &xx[from + row..][..n]);
            let (left, here, right) = (&yy[from - 1..][..n], &yy[from..][..n], &yy[from + 1..][..n]);
            let (a, b) = (&xy[from..][..n], &xy[from - 1..][..n]);
            let (c, d) = (&xy[from - row..][..n], &xy[from - row - 1..][..n]);
            let out = &mut self.out[from..][..n];
            for i in 0..n {
                out[i] = (below[i] - 2.0 * level[i] + above[i]) + (left[i] - 2.0 * here[i] + right[i]) - (a[i] - b[i] - c[i] + d[i]);
            }
        }
        let scale = eh * self.per_h2;
        let (inner, motions) = load.split_at_mut(self.inner.len());
        for (q, &cell) in inner.iter_mut().zip(&self.inner) { *q = scale * self.out[cell]; }
        motions.fill(0.0);
        for &(cell, weights) in &self.hole { for (q, weight) in motions.iter_mut().zip(weights) { *q += scale * weight * self.out[cell]; } }
    }

    /// Adds to `pull` the derivative by each node's displacement of `h2` times the sum of `stress` times the strain load of
    /// [`Self::load`] (its last call, without `eh`).
    pub(crate) fn add_pull(&mut self, stress: &[f64], h2: f64, pull: &mut [f64]) {
        assert!(stress.len() == self.inner.len() + 3 && pull.len() == self.nodes.len(), "a stress value per unknown, a pull per node");
        let row = self.row;
        // The stress function on the grid: zero beyond the outer rim, a rise and two tilts in the hole.
        let f = &mut self.height;
        f.fill(0.0);
        let (inner, motions) = stress.split_at(self.inner.len());
        for (&cell, value) in self.inner.iter().zip(inner) { f[cell] = *value; }
        for &(cell, weights) in &self.hole { f[cell] = weights.iter().zip(motions).map(|(a, b)| a * b).sum(); }
        let [xx, yy, xy] = &mut self.field;
        for &(from, to) in &self.spans {
            let n = to - from;
            let (below, here, above) = (&f[from - row..][..n], &f[from..][..n], &f[from + row..][..n]);
            let (left, right, corner) = (&f[from - 1..][..n], &f[from + 1..][..n], &f[from + row + 1..][..n]);
            let (xx, yy, xy) = (&mut xx[from..][..n], &mut yy[from..][..n], &mut xy[from..][..n]);
            let on = &self.sheared[from..][..n];
            for i in 0..n {
                xx[i] = below[i] - 2.0 * here[i] + above[i];
                yy[i] = left[i] - 2.0 * here[i] + right[i];
                xy[i] = on[i] * (right[i] + above[i] - here[i] - corner[i]);
            }
        }
        for end in &mut self.ends { end.pull = (if end.along_y { &*yy } else { &*xx })[end.cell] * (end.now + end.rest); }
        // Per slope between two nodes: what the strains on both sides of it pull.
        let [px, py] = &mut self.slope;
        let [mx, my] = &mut self.middle;
        for &(from, to) in &self.spans {
            let n = to - from;
            let (bx, by) = (&self.between[0][from..][..n], &self.between[1][from..][..n]);
            let (rx, ry) = (&self.rest[0][from..][..n], &self.rest[1][from..][..n]);
            let (xx, yy, xy) = (&mut xx[from..][..n], &mut yy[from..][..n], &xy[from..][..n]);
            let (px, py) = (&mut px[from..][..n], &mut py[from..][..n]);
            let (mx, my) = (&mut mx[from..][..n], &mut my[from..][..n]);
            for i in 0..n {
                xx[i] *= bx[i];
                yy[i] *= by[i];
                px[i] = 2.0 * (px[i] + rx[i]);
                py[i] = 2.0 * (py[i] + ry[i]);
                // The shear's pull on the slope along x is its stress times the slope along y, and the other way round.
                (mx[i], my[i]) = (0.5 * xy[i] * my[i], 0.5 * xy[i] * mx[i]);
            }
        }
        for &(from, to) in &self.spans {
            let n = to - from;
            let (here, right) = (&xx[from..][..n], &xx[from + 1..][..n]);
            let (level, above) = (&yy[from..][..n], &yy[from + row..][..n]);
            let (cx, dx) = (&mx[from..][..n], &mx[from - row..][..n]);
            let (cy, dy) = (&my[from..][..n], &my[from - 1..][..n]);
            let (jx, jy) = (&self.joined[0][from..][..n], &self.joined[1][from..][..n]);
            let (px, py) = (&mut px[from..][..n], &mut py[from..][..n]);
            for i in 0..n {
                px[i] = jx[i] * (px[i] * (here[i] + right[i]) + cx[i] + dx[i]);
                py[i] = jy[i] * (py[i] * (level[i] + above[i]) + cy[i] + dy[i]);
            }
        }
        for &(from, to) in &self.spans {
            let n = to - from;
            let (left, here) = (&px[from - 1..][..n], &px[from..][..n]);
            let (below, level) = (&py[from - row..][..n], &py[from..][..n]);
            let out = &mut self.out[from..][..n];
            for i in 0..n { out[i] = (left[i] - here[i]) + (below[i] - level[i]); }
        }
        for end in &self.ends { for &(cell, weight) in &end.slope { self.out[cell] += weight * end.pull; } }
        let scale = h2 * self.per_h2;
        for (g, &cell) in pull.iter_mut().zip(&self.nodes) { *g += scale * self.out[cell]; }
    }
}

#[cfg(test)]
mod tests {
    use super::StrainGrid;
    use std::collections::BTreeMap;

    /// A square roof of 11 by 11 nodes with a skylight of 3 by 3 taken out of its middle.
    fn roof(h: f64) -> (BTreeMap<(i64, i64), usize>, Vec<(i64, i64)>, StrainGrid) {
        let places = (-5..=5).flat_map(|j: i64| (-5..=5).map(move |i: i64| (i, j))).filter(|&(i, j)| i.abs().max(j.abs()) > 1);
        let nodes: BTreeMap<_, _> = places.enumerate().map(|(k, p)| (p, k)).collect();
        let whole = |i: i64, j: i64| (-1..=1).all(|a| (-1..=1).all(|b| nodes.contains_key(&(i + a, j + b))));
        let inner: Vec<_> = nodes.keys().copied().filter(|&(i, j)| whole(i, j)).collect();
        let grid = StrainGrid::new(&nodes, &inner, h, |i, j| (i.abs().max(j.abs()) < 4).then_some([1.0, i as f64 * h, j as f64 * h])).unwrap();
        (nodes, inner, grid)
    }

    #[test]
    fn a_roof_pushed_into_a_saddle_stretches_by_the_square_of_its_twist() {
        // u = a x y over a rest shape b x y: u_xx u_yy - u_xy^2 = -a^2, and with the rest shape the strain load is
        // eh (a^2 + 2 a b), the same at every inner place, with no number entered but the two twists.
        let (h, a, b, eh) = (0.25, 0.03, -0.11, 7.0e6);
        let (nodes, inner, mut grid) = roof(h);
        let saddle = |twist: f64| { let mut v = vec![0.0; nodes.len()]; for (&(i, j), &k) in &nodes { v[k] = twist * (i * j) as f64 * h * h; } v };
        let mut load = vec![0.0; inner.len() + 3];
        for (rest, expected) in [(0.0, a * a), (b, a * a + 2.0 * a * b)] {
            grid.load(&saddle(a), &saddle(rest), eh, &mut load);
            for q in &load[..inner.len()] { assert!((q / (eh * expected) - 1.0).abs() < 1e-9, "{q} against {}", eh * expected); }
        }
        // A roof that only tilts or rises as a whole does not stretch.
        let tilt: Vec<f64> = { let mut v = vec![0.0; nodes.len()]; for (&(i, j), &k) in &nodes { v[k] = 0.4 + 0.02 * i as f64 - 0.05 * j as f64; } v };
        grid.load(&tilt, &vec![0.0; nodes.len()], 1.0, &mut load);
        assert!(load[..inner.len()].iter().all(|q| q.abs() < 1e-12), "{load:?}");
    }

    #[test]
    fn the_pull_is_the_loads_derivative() {
        // The load is quadratic in the displacement, so half the difference of its values at w + v and w - v is its derivative along v.
        let (nodes, inner, mut grid) = roof(0.25);
        let mut seed = 1_u64;
        let mut field = |n: usize| -> Vec<f64> { (0..n).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 40) as f64 / 1e7 - 0.8 }).collect() };
        let (w, v, z, stress) = (field(nodes.len()), field(nodes.len()), field(nodes.len()), field(inner.len() + 3));
        let mut work = |sign: f64| {
            let mut load = vec![0.0; inner.len() + 3];
            grid.load(&w.iter().zip(&v).map(|(w, v)| w + sign * v).collect::<Vec<_>>(), &z, 1.0, &mut load);
            load.iter().zip(&stress).map(|(a, b)| a * b).sum::<f64>()
        };
        let slope = 0.5 * (work(1.0) - work(-1.0));
        let _ = work(0.0);
        let mut pull = vec![0.0; nodes.len()];
        grid.add_pull(&stress, 1.0, &mut pull);
        let along: f64 = pull.iter().zip(&v).map(|(a, b)| a * b).sum();
        assert!((along / slope - 1.0).abs() < 1e-9, "{along} against {slope}");
    }
}
