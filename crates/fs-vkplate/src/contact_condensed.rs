//! Many contacts on bodies whose nodes share a few shapes: a direct Newton step.
//!
//! A body with diagonal mass and damping, plus a few shapes that every node feels at once (an
//! enclosed volume, the shapes that carry fluid with them, a mean stretch), has the inverse
//!
//!     A^-1 = D^-1 - D^-1 V M^-1 V' D^-1,    M = L L'.
//!
//! Contacts that share no node then answer each other only through those shapes:
//!
//!     C = N' A^-1 N = diag(c) - Y Y',    Y = N' D^-1 V L'^-1,
//!
//! with one short row of `Y` per contact. In that basis the shapes' own coupling is the identity, and
//! only the stretch, whose gradient changes from step to step, has to be taken into it anew: the
//! others are kept so, node by node. For contact slopes `p >= 0` and the residual `F` of
//! `d + C phi(d) = d_pred`, the Newton step `(I + C P) s = -F` follows from one small system, on the
//! shapes,
//!
//!     (I - Y' diag(p / (1 + c p)) Y) z = -Y' diag(p / (1 + c p)) F,
//!     s = (Y z - F) / (1 + c p),
//!
//! or, where fewer contacts than shapes have a slope, on those contacts, with `R = diag(sqrt(p))`:
//!
//!     (I + R C R) v = -R F,    s = -F - C R v.
//!
//! `C` is positive semidefinite, so `I - Y' diag(1 / c) Y` is too, and `p / (1 + c p) < 1 / c`
//! leaves the first matrix positive definite for every slope, as the second is by itself.
//!
//! Nothing is dropped either way: this is the same operator the bodies apply, and the callers still
//! audit the accepted forces at the full bodies.

use crate::contact_island::Response;
use crate::radiation::solve_lower;
use crate::{Body, Contact, ContactQueue, dot};

/// Factor the lower triangle of the row-major `a` in place, row by row. False at the first pivot that
/// is not positive and finite. The upper triangle is neither read nor written.
fn factorize(a: &mut [f64], n: usize) -> bool {
    for i in 0..n {
        let (above, below) = a.split_at_mut(i * n);
        let row = &mut below[..=i];
        for j in 0..i {
            let known = &above[j * n..][..=j];
            row[j] = (row[j] - dot(&row[..j], &known[..j])) / known[j];
        }
        let pivot = row[i] - dot(&row[..i], &row[..i]);
        if !(pivot > 0.0 && pivot.is_finite()) {
            return false;
        }
        row[i] = pivot.sqrt();
    }
    true
}

/// Solve `L L' y = b` in place.
fn solve_both(l: &[f64], n: usize, b: &mut [f64]) {
    solve_lower(l, n, b);
    for i in (0..n).rev() {
        let row = &l[i * n..][..=i];
        let (rest, last) = b[..=i].split_at_mut(i);
        last[0] /= row[i];
        for (y, l) in rest.iter_mut().zip(row) {
            *y -= last[0] * l;
        }
    }
}

/// Take `N` contacts' share out of the lower triangle of `small` and out of `y`.
fn take_out<const N: usize>(
    small: &mut [f64],
    y: &mut [f64],
    rows: [&[f64]; N],
    share: [f64; N],
    residual: [f64; N],
) {
    let q = y.len();
    for a in 0..q {
        let t: [f64; N] = std::array::from_fn(|r| share[r] * rows[r][a]);
        y[a] -= (0..N).map(|r| t[r] * residual[r]).sum::<f64>();
        let rows = rows.map(|row| &row[..=a]);
        for (b, s) in small[a * q..][..=a].iter_mut().enumerate() {
            let mut sum = 0.0;
            for r in 0..N {
                sum += t[r] * rows[r][b];
            }
            *s -= sum;
        }
    }
}

/// One body's shapes among the columns of `Y`: those its own coupling is already the identity for,
/// and behind them its frozen stretch gradient, which changes from step to step.
#[derive(Clone, Default)]
struct Block {
    at: usize,
    /// How many shapes stand before the stretch.
    size: usize,
    stretch: bool,
    /// The enclosed volume's shape at every node, where that is the only one before the stretch.
    volume: f64,
    /// The last pivot of `L`: what the stretch has left beyond the shapes before it. Zero refuses.
    pivot: f64,
}

#[derive(Clone, Default)]
pub(crate) struct Condensed {
    width: usize,
    /// `c`: each contact's own response with the shared shapes held.
    diagonal: Vec<f64>,
    /// `Y = B L'^-1`, one row of `width` per contact.
    rows: Vec<f64>,
    /// `c - |Y|^2`, contact by contact: the diagonal of `C`.
    give: Vec<f64>,
    blocks: Vec<Block>,
    /// The last row of each body's `L`, before its pivot, at that body's columns.
    border: Vec<f64>,
    /// The contacts whose force changes with their approach.
    active: Vec<usize>,
    /// The active contacts' rows, each times the root of its slope.
    scaled: Vec<f64>,
    small: Vec<f64>,
    y: Vec<f64>,
    moved: Vec<f64>,
    /// Each body's block; `usize::MAX` for a body without one.
    offset: Vec<usize>,
}

/// How many shapes couple the nodes of `body` at step `k` before its stretch does: the enclosed
/// volume and the shapes that carry fluid. None before a prediction has prepared them.
fn shapes_before_stretch(body: &Body, k: f64) -> Option<usize> {
    if body.kc != k || body.cf.len() != body.n {
        return None;
    }
    match body.head_radiation.as_deref() {
        Some(load) => {
            let ready = load.prepared.as_ref()?;
            (ready.k == k && (!body.sav || ready.sav_schur.is_some()))
                .then(|| usize::from(ready.with_volume) + load.cols.len())
        }
        None => Some(usize::from(body.air_mass > 0.0)),
    }
}

impl Condensed {
    /// Describe `contacts[indices]` on the bodies' own prepared inverse. False, and nothing to be
    /// solved here, when two footprint terms share a node (their direct responses then overlap),
    /// when no body couples its nodes, or when a body is not prepared for this step.
    pub(crate) fn describe(
        &mut self,
        bodies: &[Body],
        contacts: &[Contact],
        indices: &[usize],
        queue: &mut ContactQueue,
        k: f64,
    ) -> bool {
        self.offset.clear();
        self.offset.resize(bodies.len(), usize::MAX);
        self.blocks.clear();
        let width = self.lay_out(bodies, contacts, indices, queue, k);
        let Some(width) = width.filter(|&width| width > 0) else {
            return false;
        };
        self.reset(indices.len(), width);
        for (body, &block) in bodies.iter().zip(&self.offset) {
            if let Some(block) = self.blocks.get_mut(block) {
                let at = block.at;
                border_of(body, block, &mut self.border[at..], k);
            }
        }
        self.rows_of(bodies, contacts, indices, k);
        self.finish()
    }

    /// Give each body that couples its nodes a block of shapes, and count them all.
    fn lay_out(
        &mut self,
        bodies: &[Body],
        contacts: &[Contact],
        indices: &[usize],
        queue: &mut ContactQueue,
        k: f64,
    ) -> Option<usize> {
        queue.new_batch();
        let mut width = 0;
        for &ci in indices {
            for &(b, i, w) in contacts[ci].a.iter().chain(&contacts[ci].b) {
                if w == 0.0 {
                    continue;
                }
                if queue.mark[b][i] == queue.batch {
                    return None;
                }
                queue.mark[b][i] = queue.batch;
                if self.offset[b] == usize::MAX && bodies[b].nonlocal_response() {
                    self.offset[b] = self.blocks.len();
                    let size = shapes_before_stretch(&bodies[b], k)?;
                    let stretch = bodies[b].sav;
                    self.blocks.push(Block {
                        at: width,
                        size,
                        stretch,
                        ..Block::default()
                    });
                    width += size + usize::from(stretch);
                }
            }
        }
        Some(width)
    }

    /// `Y` and `c = diag(N' D^-1 N)`, contact by contact.
    fn rows_of(&mut self, bodies: &[Body], contacts: &[Contact], indices: &[usize], k: f64) {
        for (slot, &ci) in indices.iter().enumerate() {
            let row = &mut self.rows[slot * self.width..][..self.width];
            let own = &mut self.diagonal[slot];
            for (terms, sign) in [(&contacts[ci].a, 1.0), (&contacts[ci].b, -1.0)] {
                for &(b, i, w) in terms {
                    if w == 0.0 {
                        continue;
                    }
                    let body = &bodies[b];
                    let alone = body.compliance(i, k);
                    *own += w * w * alone;
                    let Some(block) = self.blocks.get(self.offset[b]) else {
                        continue;
                    };
                    let pull = sign * w * alone;
                    let (shapes, behind) = row[block.at..].split_at_mut(block.size);
                    let load = body.head_radiation.as_deref();
                    if let Some(ready) = load.and_then(|load| load.prepared.as_ref()) {
                        for (y, shape) in shapes.iter_mut().zip(&ready.white[i * block.size..]) {
                            *y += pull * shape;
                        }
                    } else if let Some(y) = shapes.first_mut() {
                        *y += pull * block.volume;
                    }
                    if block.stretch {
                        behind[0] += pull * body.g[i];
                    }
                }
            }
            for block in self.blocks.iter().filter(|block| block.stretch) {
                let (shapes, behind) = row[block.at..].split_at_mut(block.size);
                if behind[0] == 0.0 && shapes.iter().all(|v| *v == 0.0) {
                    continue; // a body this contact does not touch
                }
                behind[0] =
                    (behind[0] - dot(&self.border[block.at..][..block.size], shapes)) / block.pivot;
            }
        }
    }

    pub(crate) fn reset(&mut self, contacts: usize, width: usize) {
        self.width = width;
        for (v, n) in [
            (&mut self.diagonal, contacts),
            (&mut self.rows, contacts * width),
            (&mut self.give, contacts),
            (&mut self.border, width),
            (&mut self.scaled, contacts * width),
            (&mut self.small, contacts.max(width) * width),
            (&mut self.y, width),
            (&mut self.moved, contacts),
        ] {
            v.clear();
            v.resize(n, 0.0);
        }
    }

    /// A contact's row of `Y`, and its own response `c`.
    #[cfg(test)]
    pub(crate) fn contact_mut(&mut self, contact: usize) -> (&mut [f64], &mut f64) {
        (
            &mut self.rows[contact * self.width..][..self.width],
            &mut self.diagonal[contact],
        )
    }

    /// The diagonal of `C`. False when a pivot is not positive or any entry is not finite.
    pub(crate) fn finish(&mut self) -> bool {
        let q = self.width;
        if !self.blocks.iter().all(|block| block.pivot > 0.0) {
            return false;
        }
        for ((give, own), row) in self
            .give
            .iter_mut()
            .zip(&self.diagonal)
            .zip(self.rows.chunks_exact(q))
        {
            *give = own - dot(row, row);
        }
        // A row with an entry that is not finite leaves none in its difference either.
        self.diagonal.iter().all(|v| *v >= 0.0) && self.give.iter().all(|v| v.is_finite())
    }

    /// One unknown for each contact that has a slope: `(I + R C R) v = -R F`, `s = -F - C R v`.
    fn step_by_contact(&mut self, slope: &[f64], residual: &[f64], step: &mut [f64]) -> bool {
        let (q, m) = (self.width, self.active.len());
        for (a, &i) in self.active.iter().enumerate() {
            let root = slope[i].sqrt();
            let row = &self.rows[i * q..][..q];
            for (s, y) in self.scaled[a * q..][..q].iter_mut().zip(row) {
                *s = root * y;
            }
            self.moved[a] = -root * residual[i];
        }
        for (a, &i) in self.active.iter().enumerate() {
            let own = &self.scaled[a * q..][..q];
            let line = &mut self.small[a * m..][..=a];
            for (s, other) in line.iter_mut().zip(self.scaled.chunks_exact(q)) {
                *s = -dot(own, other);
            }
            line[a] = 1.0 + slope[i] * self.give[i];
        }
        let small = &mut self.small[..m * m];
        if !factorize(small, m) {
            return false;
        }
        solve_both(small, m, &mut self.moved[..m]);
        // The forces the step adds, and what they move.
        self.y.fill(0.0);
        for (i, s) in step.iter_mut().enumerate() {
            *s = -residual[i];
        }
        for (&i, v) in self.active.iter().zip(&self.moved) {
            let change = slope[i].sqrt() * v;
            step[i] -= self.diagonal[i] * change;
            for (y, r) in self.y.iter_mut().zip(&self.rows[i * q..][..q]) {
                *y += change * r;
            }
        }
        for (s, row) in step.iter_mut().zip(self.rows.chunks_exact(q)) {
            *s += dot(row, &self.y);
        }
        step.iter().all(|v| v.is_finite())
    }

    /// One unknown for each shape: `(I - Y' diag(p / (1 + c p)) Y) z = -Y' diag(p / (1 + c p)) F`.
    fn step_by_shape(&mut self, slope: &[f64], residual: &[f64], step: &mut [f64]) -> bool {
        let q = self.width;
        self.y.fill(0.0);
        let small = &mut self.small[..q * q];
        small.fill(0.0);
        small.iter_mut().step_by(q + 1).for_each(|v| *v = 1.0);
        let row = |i: usize| &self.rows[i * q..][..q];
        let share = |i: usize| slope[i] / (1.0 + self.diagonal[i] * slope[i]);
        let (fours, rest) = self.active.as_chunks::<4>();
        for four in fours {
            let (rows, shares) = (four.map(row), four.map(share));
            take_out(small, &mut self.y, rows, shares, four.map(|i| residual[i]));
        }
        for &i in rest {
            take_out(small, &mut self.y, [row(i)], [share(i)], [residual[i]]);
        }
        if !factorize(small, q) {
            return false;
        }
        solve_both(small, q, &mut self.y);
        for (i, row) in self.rows.chunks_exact(q).enumerate() {
            step[i] = (dot(row, &self.y) - residual[i]) / (1.0 + self.diagonal[i] * slope[i]);
        }
        step.iter().all(|v| v.is_finite())
    }
}

/// The last row of one body's `L`, from the factor its prediction already holds. A missing pivot
/// stays zero, which `finish` refuses.
fn border_of(body: &Body, block: &mut Block, border: &mut [f64], k: f64) {
    let border = &mut border[..block.size];
    if let Some(load) = body.head_radiation.as_deref() {
        let Some(ready) = load.prepared.as_ref() else {
            return;
        };
        block.pivot = 1.0;
        if let (true, Some(schur)) = (block.stretch, ready.sav_schur) {
            // The bordering row is L^-1 b, and the prediction's Schur value its squared pivot.
            border.copy_from_slice(&load.b[..block.size]);
            solve_lower(&ready.chol, block.size, border);
            block.pivot = schur.sqrt();
        }
        return;
    }
    let own = |i: usize| body.cf[i][0];
    block.pivot = 1.0;
    if let Some(corner) = border.first_mut() {
        let (h2, mu) = (
            body.h * body.h,
            body.air_mass / (body.area * body.area * k * k),
        );
        let pivot = (1.0 / mu + h2 * h2 * (0..body.n).map(own).sum::<f64>()).sqrt();
        if !(pivot > 0.0) {
            block.pivot = 0.0;
            return;
        }
        block.volume = h2 / pivot;
        if block.stretch {
            *corner = block.volume * (0..body.n).map(|i| body.g[i] * own(i)).sum::<f64>();
        }
    }
    if block.stretch {
        let stretch: f64 = (0..body.n).map(|i| body.g[i] * body.g[i] * own(i)).sum();
        block.pivot = (4.0 + stretch - dot(border, border)).sqrt();
    }
}

impl Response for &mut Condensed {
    fn apply(&mut self, force: &[f64], response: &mut [f64]) {
        let q = self.width;
        self.y.fill(0.0);
        for (row, &f) in self.rows.chunks_exact(q).zip(force) {
            if f != 0.0 {
                for (y, r) in self.y.iter_mut().zip(row) {
                    *y += f * r;
                }
            }
        }
        for (i, row) in self.rows.chunks_exact(q).enumerate() {
            response[i] = self.diagonal[i] * force[i] - dot(row, &self.y);
        }
    }

    fn newton_step(&mut self, slope: &[f64], residual: &[f64], step: &mut [f64]) -> bool {
        self.active.clear();
        self.active
            .extend((0..slope.len()).filter(|&i| slope[i] > 0.0));
        if self.active.len() <= self.width {
            self.step_by_contact(slope, residual, step)
        } else {
            self.step_by_shape(slope, residual, step)
        }
    }

    /// With `Y' f` kept up to date in `y`, one contact's row costs one short product.
    fn begin_turns(&mut self, force: &[f64]) -> bool {
        self.y.fill(0.0);
        for (row, &f) in self.rows.chunks_exact(self.width).zip(force) {
            if f != 0.0 {
                for (y, r) in self.y.iter_mut().zip(row) {
                    *y += f * r;
                }
            }
        }
        true
    }

    fn turn_of(&self, contact: usize, force: &[f64]) -> (f64, f64) {
        let row = &self.rows[contact * self.width..][..self.width];
        let own = self.give[contact];
        let all = self.diagonal[contact] * force[contact] - dot(row, &self.y);
        (own.max(0.0), all - own * force[contact])
    }

    fn end_turn(&mut self, contact: usize, change: f64) {
        let row = &self.rows[contact * self.width..][..self.width];
        for (y, r) in self.y.iter_mut().zip(row) {
            *y += change * r;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Law;
    use crate::contact_island::{Controls, Workspace};
    use crate::contact_island_tests::loaded_body;

    /// A pontoon of separate floats landing on elastic stops: each float has its own mass, and all of
    /// them move the same water, an added mass on their common heave and one on their pitch.
    const STOPS: usize = 7;
    const STEP: f64 = 1e-3;

    const WATER: [f64; 4] = [900.0, 140.0, 31.0, 6.0];
    /// Water motions, and stops under that many of the floats: many on few, and few on many.
    const CASES: [(usize, usize); 4] = [(2, STOPS), (4, STOPS), (4, 3), (4, 1)];

    /// Heave, pitch and two ways of bending.
    fn motions(i: usize) -> [f64; 4] {
        let x = i as f64 - 2.5;
        [1.0, x, x * x - 4.0, x * (x * x - 7.0)]
    }

    /// The inertia over `STEP^2` of a pontoon that moves water in its first `shapes` motions,
    /// inverted by plain elimination.
    fn dense_inverse(shapes: usize) -> Vec<Vec<f64>> {
        let mut a: Vec<Vec<f64>> = (0..STOPS)
            .map(|i| {
                let (vi, own) = (motions(i), 40.0 + 7.0 * i as f64);
                let mut row: Vec<f64> = (0..STOPS)
                    .map(|j| {
                        let vj = motions(j);
                        let shared: f64 = (0..shapes).map(|a| WATER[a] * vi[a] * vj[a]).sum();
                        (shared + if i == j { own } else { 0.0 }) / (STEP * STEP)
                    })
                    .collect();
                row.extend((0..STOPS).map(|j| f64::from(u8::from(i == j))));
                row
            })
            .collect();
        for p in 0..STOPS {
            let pivot = a[p][p];
            a[p].iter_mut().for_each(|v| *v /= pivot);
            let lead = a[p].clone();
            for (r, row) in a.iter_mut().enumerate() {
                let f = row[p];
                if r != p {
                    row.iter_mut().zip(&lead).for_each(|(v, l)| *v -= f * l);
                }
            }
        }
        a.into_iter().map(|row| row[STOPS..].to_vec()).collect()
    }

    /// The same pontoon with stops under its first `stops` floats.
    fn condensed(shapes: usize, stops: usize, coupled: bool) -> Condensed {
        let mut c = Condensed::default();
        c.reset(stops, shapes);
        let mut m = vec![0.0; shapes * shapes];
        for a in 0..shapes {
            m[a * shapes + a] = STEP * STEP / WATER[a];
        }
        for i in 0..STOPS {
            let (v, d) = (motions(i), STEP * STEP / (40.0 + 7.0 * i as f64));
            for a in 0..shapes {
                for b in 0..shapes {
                    m[a * shapes + b] += v[a] * d * v[b];
                }
            }
            if i < stops {
                let (row, own) = c.contact_mut(i);
                *own = d;
                for (entry, shape) in row.iter_mut().zip(v) {
                    *entry = if coupled { d * shape } else { 0.0 };
                }
            }
        }
        assert!(factorize(&mut m, shapes));
        for i in 0..stops {
            solve_lower(&m, shapes, c.contact_mut(i).0);
        }
        assert!(c.finish());
        c
    }

    fn landing(i: usize, d: f64) -> (f64, f64) {
        let k = 2e7 * (1.0 + 0.3 * i as f64);
        if d > 0.0 {
            (k * d.powf(1.5), 1.5 * k * d.sqrt())
        } else {
            (0.0, 0.0)
        }
    }

    #[test]
    fn floats_that_move_the_same_water_answer_like_the_dense_inverse() {
        for (shapes, stops) in CASES {
            let (dense, mut c) = (dense_inverse(shapes), condensed(shapes, stops, true));
            let force: Vec<f64> = (0..stops).map(|i| 300.0 - 90.0 * i as f64).collect();
            let mut got = vec![0.0; stops];
            (&mut c).apply(&force, &mut got);
            for i in 0..stops {
                let want: f64 = (0..stops).map(|j| dense[i][j] * force[j]).sum();
                assert!(
                    (got[i] / want - 1.0).abs() < 1e-10,
                    "{i}: {} against {want}",
                    got[i]
                );
            }
            // Without the water between them the floats would answer otherwise.
            (&mut condensed(shapes, stops, false)).apply(&force, &mut got);
            let want: f64 = (0..stops).map(|j| dense[0][j] * force[j]).sum();
            assert!((got[0] / want - 1.0).abs() > 0.1);
        }
    }

    /// Two bodies pressed together, each with an enclosed volume and four nodes, with and without a
    /// stretch and shapes that carry fluid: `describe` answers as the bodies' own inverses do.
    #[test]
    fn contacts_between_loaded_bodies_answer_as_the_bodies_do() {
        let k = 0.002;
        for (loads, stretch) in [
            ([true, true], true),
            ([true, false], true),
            ([false, true], false),
        ] {
            let mut bodies = loads.map(|load| {
                let mut body = loaded_body(k);
                body.sav = stretch;
                if !load {
                    body.head_radiation = None;
                }
                body
            });
            let touch = |a: Vec<(usize, usize, f64)>, b: Vec<(usize, usize, f64)>| {
                let law = Law::Power {
                    k: 1e8,
                    alpha: 1.5,
                    mu: 0.0,
                };
                Contact::new(a, b, 0.0, law)
            };
            let contacts = [
                touch(vec![(0, 0, 0.7)], vec![(1, 0, 0.4), (1, 2, 0.6)]),
                touch(vec![(0, 1, 0.3), (0, 2, 0.5)], vec![(1, 3, 1.0)]),
                touch(vec![(0, 3, 1.0)], vec![(1, 1, 1.0)]),
            ];
            let mut expected = [[0.0; 3]; 3];
            for (j, source) in contacts.iter().enumerate() {
                for (b, body) in bodies.iter_mut().enumerate() {
                    body.footprint_response(b, &source.a, 1.0, &source.b, -1.0, k);
                }
                let moved = |terms: &[(usize, usize, f64)]| -> f64 {
                    terms.iter().map(|&(b, i, w)| w * bodies[b].tmp[i]).sum()
                };
                for (i, contact) in contacts.iter().enumerate() {
                    expected[i][j] = moved(&contact.a) - moved(&contact.b);
                }
            }
            let mut queue = ContactQueue {
                mark: bodies.iter().map(|body| vec![0; body.n]).collect(),
                ..ContactQueue::default()
            };
            let (mut c, all) = (Condensed::default(), [0, 1, 2]);
            assert!(c.describe(&bodies, &contacts, &all, &mut queue, k));
            for j in 0..3 {
                let (mut force, mut got) = ([0.0; 3], [0.0; 3]);
                force[j] = 1.0;
                (&mut c).apply(&force, &mut got);
                for i in 0..3 {
                    let error = (got[i] - expected[i][j]).abs();
                    assert!(
                        error < 1e-11 * expected[i][i],
                        "{loads:?} {stretch} {i} {j}: {} against {}",
                        got[i],
                        expected[i][j]
                    );
                }
            }
            // The shapes do couple these contacts, and a body asked on another clock has no answer.
            assert!(expected[0][2].abs() > 1e-3 * expected[0][0]);
            assert!(!c.describe(&bodies, &contacts, &all, &mut queue, 2.0 * k));
        }
    }

    #[test]
    fn a_newton_step_solves_its_linear_system_in_either_space() {
        for (shapes, stops) in CASES {
            let (dense, mut c) = (dense_inverse(shapes), condensed(shapes, stops, true));
            let slope: Vec<f64> = (0..stops)
                .map(|i| {
                    if i % 3 == 1 {
                        0.0
                    } else {
                        3e6 * (1 + i) as f64
                    }
                })
                .collect();
            let residual: Vec<f64> = (0..stops).map(|i| 1e-3 * (0.4 - i as f64)).collect();
            let mut step = vec![0.0; stops];
            assert!((&mut c).newton_step(&slope, &residual, &mut step));
            for i in 0..stops {
                let held: f64 = (0..stops).map(|j| dense[i][j] * slope[j] * step[j]).sum();
                let size = step[i].abs() + held.abs() + residual[i].abs();
                assert!((step[i] + held + residual[i]).abs() < 1e-10 * size);
            }
        }
    }

    /// Newton's method doubles its digits with every step, so six in place of ten save one step at most, and none
    /// where the step that reaches six reaches ten as well.
    #[test]
    fn landings_asked_for_six_digits_take_fewer_steps_in_all_and_have_them() {
        let (mut all_ten, mut all_six) = (0, 0);
        for hardness in [1.0, 10.0, 100.0, 1000.0] {
            for (shapes, stops) in CASES {
                let predicted: Vec<f64> = (0..stops).map(|i| 4e-3 - 1.1e-3 * i as f64).collect();
                let bound: Vec<f64> = (0..stops)
                    .map(|i| STEP * STEP / (40.0 + 7.0 * i as f64))
                    .collect();
                let land = |controls: Controls| {
                    let (mut work, mut c) = (Workspace::default(), condensed(shapes, stops, true));
                    let stop = |i: usize, d: f64| {
                        let (force, slope) = landing(i, d);
                        (hardness * force, hardness * slope)
                    };
                    let report = work
                        .solve(
                            &predicted,
                            &vec![0.0; stops],
                            &bound,
                            controls,
                            1.0,
                            &mut c,
                            stop,
                        )
                        .unwrap();
                    (report.newton_iterations, work.forces().to_vec())
                };
                let (ten, exact) = land(Controls::default());
                let (six, near) = land(Controls::default().at_accuracy(1e-6));
                assert!(
                    six <= ten && ten <= six + 1,
                    "{hardness}: {six} steps against {ten}"
                );
                for (a, b) in near.iter().zip(&exact) {
                    assert!((a - b).abs() <= 1e-5 * b.abs().max(1e-3), "{a} against {b}");
                }
                all_ten += ten;
                all_six += six;
            }
        }
        assert!(all_six < all_ten, "{all_six} steps against {all_ten}");
    }

    /// One contact's turn is its row of the dense inverse, before and after another force changed.
    #[test]
    fn a_turn_sees_its_own_give_and_that_of_the_others() {
        for (shapes, stops) in CASES {
            let (dense, mut c) = (dense_inverse(shapes), condensed(shapes, stops, true));
            let mut force: Vec<f64> = (0..stops).map(|i| 300.0 - 40.0 * i as f64).collect();
            let mut turns = &mut c;
            assert!(turns.begin_turns(&force));
            for changed in 0..stops {
                for i in 0..stops {
                    let (own, others) = turns.turn_of(i, &force);
                    let want: f64 = (0..stops)
                        .filter(|&j| j != i)
                        .map(|j| dense[i][j] * force[j])
                        .sum();
                    let size: f64 = (0..stops).map(|j| (dense[i][j] * force[j]).abs()).sum();
                    assert!((own / dense[i][i] - 1.0).abs() < 1e-9);
                    assert!((others - want).abs() < 1e-9 * size, "{others}, {want}");
                }
                turns.end_turn(changed, 170.0);
                force[changed] += 170.0;
            }
        }
    }

    /// A pontoon that comes down on its stops, soft to very hard, from no force at all: seven stops
    /// on one stiff raft share one load, the case in which contacts solved alone all take too much.
    #[test]
    fn stops_that_settle_in_turn_need_fewer_joint_steps_and_end_where_the_iteration_does() {
        let (mut in_turn, mut at_once) = (0, 0);
        for hardness in [1.0, 1e2, 1e3, 1e4, 1e5, 1e7] {
            for (shapes, stops) in CASES {
                let dense = dense_inverse(shapes);
                let predicted: Vec<f64> = (0..stops).map(|i| 4e-3 - 1.1e-3 * i as f64).collect();
                let bound: Vec<f64> = (0..stops)
                    .map(|i| STEP * STEP / (40.0 + 7.0 * i as f64))
                    .collect();
                let rest = vec![0.0; stops];
                let stop = |i: usize, d: f64| {
                    let (force, slope) = landing(i, d);
                    (hardness * force, hardness * slope)
                };
                let (mut settled, mut plain) = (Workspace::default(), Workspace::default());
                let (own, mut c) = (Controls::default(), condensed(shapes, stops, true));
                let turned = settled
                    .solve(&predicted, &rest, &bound, own, 1.0, &mut c, stop)
                    .unwrap();
                let whole = |f: &[f64], r: &mut [f64]| {
                    for i in 0..stops {
                        r[i] = (0..stops).map(|j| dense[i][j] * f[j]).sum();
                    }
                };
                let straight = plain
                    .solve(&predicted, &rest, &bound, own, 1.0, whole, stop)
                    .unwrap();
                assert!(
                    turned.newton_iterations <= straight.newton_iterations,
                    "{hardness}, {shapes} on {stops}: {} steps against {}",
                    turned.newton_iterations,
                    straight.newton_iterations
                );
                let largest = plain.forces().iter().fold(0.0_f64, |m, f| m.max(*f));
                for (a, b) in settled.forces().iter().zip(plain.forces()) {
                    assert!((a - b).abs() <= 1e-8 * largest, "{a} against {b}");
                }
                in_turn += turned.newton_iterations;
                at_once += straight.newton_iterations;
            }
        }
        assert!(4 * in_turn <= 3 * at_once, "{in_turn} against {at_once}");
    }

    #[test]
    fn a_landing_solved_directly_agrees_with_the_iterated_landing() {
        for (shapes, stops) in CASES {
            let dense = dense_inverse(shapes);
            let predicted: Vec<f64> = (0..stops).map(|i| 4e-3 - 1.1e-3 * i as f64).collect();
            let bound: Vec<f64> = (0..stops)
                .map(|i| STEP * STEP / (40.0 + 7.0 * i as f64))
                .collect();
            let (mut direct, mut iterated) = (Workspace::default(), Workspace::default());
            let (mut c, rest) = (condensed(shapes, stops, true), vec![0.0; stops]);
            let short = direct
                .solve(
                    &predicted,
                    &rest,
                    &bound,
                    Controls::default(),
                    1.0,
                    &mut c,
                    landing,
                )
                .unwrap();
            let long = iterated
                .solve(
                    &predicted,
                    &rest,
                    &bound,
                    Controls::default(),
                    1.0,
                    |f: &[f64], r: &mut [f64]| {
                        for i in 0..stops {
                            r[i] = (0..stops).map(|j| dense[i][j] * f[j]).sum();
                        }
                    },
                    landing,
                )
                .unwrap();
            assert_eq!(short.cg_iterations, 0);
            assert!(long.cg_iterations > 0);
            assert!(direct.forces().iter().any(|f| *f > 0.0));
            assert_eq!(direct.forces().contains(&0.0), stops == STOPS);
            for (a, b) in direct.forces().iter().zip(iterated.forces()) {
                assert!((a - b).abs() <= 1e-8 * b.abs().max(1e-3), "{a} against {b}");
            }
        }
    }
}
