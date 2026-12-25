//! Products between a field on a grid and shapes that are each even or odd across both of the grid's axes.
//!
//! A grid that is its own mirror image in x and in y splits any field on it into four parts: even in both, odd in
//! x, odd in y, odd in both. A shape of one of these parities meets only its own part, so its product with the field
//! is a sum over the quarter of the grid with x, y >= 0, and so is what it adds to a field: a quarter of the
//! multiplications of a pass over every node. It is the same sum with its additions in another order, so its last
//! bits are others. Whoever needs the bits of the plain pass must not fold.
//!
//! The cos(m t) and sin(m t) shapes of a round duct, plate or membrane have such parities, and so have a
//! rectangular plate's bending shapes, a room's standing waves on a cut through it, and the patterns of a square
//! array of sources. A grid or a shape without them is refused, not approximated.

use crate::ordered_sums::{CrossRows, add_scaled_rows};
use std::collections::BTreeMap;

/// The largest departure from its parity that a shape may have, relative to its largest value: rounding in the
/// evaluation of a Bessel function and an angle, far below any physical asymmetry.
const PARITY_TOLERANCE: f64 = 1e-11;
/// The signs of a shape at (x, y), (-x, y), (x, -y), (-x, -y): even, odd in x, odd in y, odd in both.
const SIGNS: [[f64; 4]; 4] = [[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, 1.0]];

/// The shapes of one parity on the quarter grid.
#[derive(Clone, Debug, Default)]
struct Parity {
    shapes: Vec<usize>,
    /// Their values one shape after another, and crosswise.
    rows: Vec<f64>,
    across: CrossRows,
    /// One number per shape: a product, or a factor.
    values: Vec<f64>,
    /// This parity's part of the field.
    part: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct MirrorFold {
    nodes: usize,
    shapes: usize,
    /// The nodes at (x, y), (-x, y), (x, -y), (-x, -y) for each x, y >= 0. `nodes`, a cell that is always zero,
    /// stands in for one that lies on an axis and is there already.
    orbits: Vec<[u32; 4]>,
    parities: [Parity; 4],
    /// The field with that zero behind it.
    field: Vec<f64>,
}

impl MirrorFold {
    /// The shapes `shape(0..shapes)` on nodes `xy` with spacing `h`. None when the grid is not its own mirror image
    /// about both axes, or a shape is neither even nor odd across one of them.
    pub(crate) fn new<'a>(xy: &[[f64; 2]], h: f64, shapes: usize, shape: impl Fn(usize) -> &'a [f64]) -> Option<MirrorFold> {
        let nodes = xy.len();
        let absent = u32::try_from(nodes).ok()?;
        let key = |x: f64| (x / h * 1024.0).round() as i64;
        let places: BTreeMap<(i64, i64), u32> = xy.iter().zip(0..).map(|(p, i)| ((key(p[0]), key(p[1])), i)).collect();
        let mut orbits = Vec::with_capacity(nodes / 4 + 1);
        let mut covered = 0;
        for (&(x, y), &here) in places.range((0, i64::MIN)..) {
            if y < 0 { continue; }
            let mut orbit = [here, absent, absent, absent];
            if x != 0 { orbit[1] = *places.get(&(-x, y))?; }
            if y != 0 { orbit[2] = *places.get(&(x, -y))?; }
            if x != 0 && y != 0 { orbit[3] = *places.get(&(-x, -y))?; }
            covered += orbit.iter().filter(|&&i| i != absent).count();
            orbits.push(orbit);
        }
        if nodes == 0 || covered != nodes || places.len() != nodes { return None; }
        let mut parities: [Parity; 4] = Default::default();
        for s in 0..shapes {
            let values = shape(s);
            if values.len() != nodes { return None; }
            let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let near = |a: f64, b: f64| (a - b).abs() <= PARITY_TOLERANCE * largest;
            // Every image has the shape's sign there; a node on an axis is its own image across it, where an odd shape vanishes.
            let kept = |signs: &[f64; 4]| orbits.iter().all(|orbit| {
                let own = values[orbit[0] as usize];
                (1..4).all(|m| orbit[m] == absent || near(values[orbit[m] as usize], signs[m] * own))
                    && (1..3).all(|m| orbit[m] != absent || signs[m] > 0.0 || near(own, 0.0))
            });
            let parity = SIGNS.iter().position(kept)?;
            parities[parity].shapes.push(s);
            parities[parity].rows.extend(orbits.iter().map(|orbit| values[orbit[0] as usize]));
        }
        for parity in &mut parities {
            parity.across = CrossRows::new(parity.shapes.len(), orbits.len(), &parity.rows);
            parity.values = vec![0.0; parity.shapes.len()];
            parity.part = vec![0.0; orbits.len()];
        }
        Some(MirrorFold { nodes, shapes, orbits, parities, field: vec![0.0; nodes + 1] })
    }

    /// `out[r] = sum_i shape_r(i) x(i)`.
    pub(crate) fn project(&mut self, x: &[f64], out: &mut [f64]) {
        assert!(x.len() == self.nodes && out.len() == self.shapes, "a value per node and a product per shape");
        self.field[..self.nodes].copy_from_slice(x);
        let [even, odd_x, odd_y, odd_both] = &mut self.parities;
        let parts = even.part.iter_mut().zip(&mut odd_x.part).zip(&mut odd_y.part).zip(&mut odd_both.part);
        for (orbit, (((even, odd_x), odd_y), odd_both)) in self.orbits.iter().zip(parts) {
            let [a, b, c, d] = orbit.map(|i| self.field[i as usize]);
            let (up, up_odd, down, down_odd) = (a + b, a - b, c + d, c - d);
            *even = up + down;
            *odd_x = up_odd + down_odd;
            *odd_y = up - down;
            *odd_both = up_odd - down_odd;
        }
        for parity in &mut self.parities {
            parity.across.products(&parity.part, &mut parity.values);
            for (&s, v) in parity.shapes.iter().zip(&parity.values) { out[s] = *v; }
        }
    }

    /// `out(i) += sum_r x[r] shape_r(i)`.
    pub(crate) fn add(&mut self, x: &[f64], out: &mut [f64]) {
        assert!(x.len() == self.shapes && out.len() == self.nodes, "a factor per shape and a value per node");
        for parity in &mut self.parities {
            for (&s, v) in parity.shapes.iter().zip(&mut parity.values) { *v = x[s]; }
            parity.part.fill(0.0);
            add_scaled_rows(&parity.rows, &parity.values, &mut parity.part);
        }
        let [even, odd_x, odd_y, odd_both] = &self.parities;
        let parts = even.part.iter().zip(&odd_x.part).zip(&odd_y.part).zip(&odd_both.part);
        for (orbit, (((even, odd_x), odd_y), odd_both)) in self.orbits.iter().zip(parts) {
            let (up, up_odd, down, down_odd) = (even + odd_y, odd_x + odd_both, even - odd_y, odd_x - odd_both);
            let [a, b, c, d] = *orbit;
            self.field[a as usize] = up + up_odd;
            self.field[b as usize] = up - up_odd;
            self.field[c as usize] = down + down_odd;
            self.field[d as usize] = down - down_odd;
        }
        for (o, f) in out.iter_mut().zip(&self.field) { *o += f; }
        self.field[self.nodes] = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plate's nodes: `across` by `along`, centred, with a corner region cut away evenly when `round`.
    fn grid(across: usize, along: usize, h: f64, round: bool) -> Vec<[f64; 2]> {
        let at = |i: usize, n: usize| (i as f64 - 0.5 * (n as f64 - 1.0)) * h;
        let rim = at(across - 1, across).max(at(along - 1, along));
        (0..along).flat_map(|j| (0..across).map(move |i| [at(i, across), at(j, along)]))
            .filter(|p| !round || p[0].hypot(p[1]) <= rim * 1.0001).collect()
    }

    /// The shapes cos or sin (p x) times cos or sin (q y): every parity, several of each.
    fn shapes(xy: &[[f64; 2]]) -> Vec<Vec<f64>> {
        (0..24).map(|s| {
            let (p, q) = (0.7 + 0.31 * s as f64, 0.4 + 0.23 * s as f64);
            xy.iter().map(|[x, y]| {
                let x = if s % 2 == 0 { (p * x).cos() } else { (p * x).sin() };
                let y = if s / 2 % 2 == 0 { (q * y).cos() } else { (q * y).sin() };
                x * y
            }).collect()
        }).collect()
    }

    fn noise(n: usize) -> Vec<f64> {
        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        (0..n).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5 }).collect()
    }

    #[test]
    fn folded_products_are_the_plain_ones_on_even_and_odd_and_round_grids() {
        for (across, along, round) in [(8, 6, false), (9, 7, false), (8, 7, false), (1, 5, false), (13, 13, true), (12, 12, true)] {
            let xy = grid(across, along, 0.3, round);
            let all = shapes(&xy);
            let mut fold = MirrorFold::new(&xy, 0.3, all.len(), |s| all[s].as_slice()).expect("the grid and its shapes have parities");
            let (x, factors) = (noise(xy.len()), noise(all.len()));
            let mut products = vec![f64::NAN; all.len()];
            fold.project(&x, &mut products);
            for (s, (product, shape)) in products.iter().zip(&all).enumerate() {
                let plain: f64 = shape.iter().zip(&x).map(|(a, b)| a * b).sum();
                assert!((product - plain).abs() < 1e-13 * xy.len() as f64, "{across} x {along}, shape {s}: {product} against {plain}");
            }
            let mut field = x.clone();
            fold.add(&factors, &mut field);
            for (i, (value, before)) in field.iter().zip(&x).enumerate() {
                let plain: f64 = before + all.iter().zip(&factors).map(|(shape, f)| f * shape[i]).sum::<f64>();
                assert!((value - plain).abs() < 1e-13 * all.len() as f64, "{across} x {along}, node {i}: {value} against {plain}");
            }
            // A second pass starts clean.
            fold.project(&x, &mut products);
            let plain: f64 = all[3].iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!((products[3] - plain).abs() < 1e-13 * xy.len() as f64);
        }
    }

    #[test]
    fn a_grid_or_a_shape_without_the_mirrors_is_refused() {
        let xy = grid(8, 7, 0.3, false);
        let all = shapes(&xy);
        let of = |xy: &[[f64; 2]], all: &[Vec<f64>]| MirrorFold::new(xy, 0.3, all.len(), |s| all[s].as_slice()).is_some();
        assert!(of(&xy, &all));
        let cut = |v: &[f64]| v[1..].to_vec();
        assert!(!of(&xy[1..], &all.iter().map(|v| cut(v)).collect::<Vec<_>>()), "a corner is missing");
        let moved: Vec<_> = xy.iter().map(|p| [p[0] + 0.1, p[1]]).collect();
        assert!(!of(&moved, &all), "the centre lies elsewhere");
        let mut skew = all.clone();
        skew[5].iter_mut().zip(&xy).for_each(|(v, p)| *v += 1e-6 * p[0] * p[0] + 1e-6 * p[0]);
        assert!(!of(&xy, &skew), "one shape is a millionth off its parity");
        // On an axis a shape that is odd across it must vanish: planted there, it is refused.
        let odd = grid(9, 7, 0.3, false);
        let mut all = shapes(&odd);
        let on_axis = odd.iter().position(|p| p[0].abs() < 1e-12 && p[1] > 0.2).unwrap();
        all[1][on_axis] = 0.01;
        all[1][odd.iter().position(|p| p[0].abs() < 1e-12 && (p[1] + odd[on_axis][1]).abs() < 1e-12).unwrap()] = 0.01;
        assert!(!of(&odd, &all));
    }
}
