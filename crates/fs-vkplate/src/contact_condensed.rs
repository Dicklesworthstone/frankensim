//! Many contacts on bodies whose nodes share a few shapes: a direct Newton step.
//!
//! A body with diagonal mass and damping, plus a few shapes that every node feels at once (an
//! enclosed volume, the shapes that carry fluid with them, a mean stretch), has the inverse
//!
//!     A^-1 = D^-1 - D^-1 V M^-1 V' D^-1,    M = L L'.
//!
//! Contacts that share no node then answer each other only through those shapes:
//!
//!     C = N' A^-1 N = diag(c) - B M^-1 B',    B = N' D^-1 V,
//!
//! with one short row of `B` per contact. For contact slopes `p >= 0` and the residual `F` of
//! `d + C phi(d) = d_pred`, the Newton step `(I + C P) s = -F` follows from one small system,
//!
//!     (M - B' diag(p / (1 + c p)) B) z = -B' diag(p / (1 + c p)) F,
//!     s = (B z - F) / (1 + c p).
//!
//! `C` is positive semidefinite, so `M - B' diag(1 / c) B` is too, and `p / (1 + c p) < 1 / c`
//! leaves the small matrix positive definite for every slope.
//!
//! Fewer contacts than shapes make a smaller system on the contacts themselves. Then `C` is formed
//! once, as `diag(c) - Y Y'` with `Y = B L'^-1`, and with `R = diag(sqrt(p))`
//!
//!     (I + R C R) v = -R F,    s = -F - C R v.
//!
//! Nothing is dropped either way: this is the same operator the bodies apply, and the callers still
//! audit the accepted forces at the full bodies.

use crate::contact_island::Response;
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

/// Solve `L y = b` in place.
fn solve_lower(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let row = &l[i * n..][..=i];
        b[i] = (b[i] - dot(&row[..i], &b[..i])) / row[i];
    }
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

#[derive(Clone, Default)]
pub(crate) struct Condensed {
    width: usize,
    /// `c`: each contact's own response with the shared shapes held.
    diagonal: Vec<f64>,
    /// `B`, one row of `width` per contact.
    rows: Vec<f64>,
    /// `L` and `L L'`, row-major, block diagonal over the bodies.
    factor: Vec<f64>,
    middle: Vec<f64>,
    /// `C`, one row per contact, in place of `L L'` when the contacts are fewer than the shapes.
    answer: Vec<f64>,
    /// The contacts whose force changes with their approach.
    active: Vec<usize>,
    small: Vec<f64>,
    y: Vec<f64>,
    /// Where each body's block of shapes begins; `usize::MAX` for a body without one.
    offset: Vec<usize>,
}

/// How many shapes couple the nodes of `body` at step `k`: the enclosed volume, the shapes that
/// carry fluid, and the frozen stretch gradient. None before a prediction has prepared them.
fn shared_shapes(body: &Body, k: f64) -> Option<usize> {
    if body.kc != k || body.cf.len() != body.n {
        return None;
    }
    let stretch = usize::from(body.sav);
    match body.head_radiation.as_deref() {
        Some(load) => {
            let ready = load.prepared.as_ref()?;
            (ready.k == k && (!body.sav || ready.sav_schur.is_some()))
                .then(|| usize::from(ready.with_volume) + load.cols.len() + stretch)
        }
        None => Some(usize::from(body.air_mass > 0.0) + stretch),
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
        let mut offset = std::mem::take(&mut self.offset);
        offset.clear();
        offset.resize(bodies.len(), usize::MAX);
        let ready = Self::lay_out(&mut offset, bodies, contacts, indices, queue, k)
            .filter(|&width| width > 0)
            .is_some_and(|width| {
                self.reset(indices.len(), width);
                for (body, &at) in bodies.iter().zip(&offset) {
                    if at != usize::MAX {
                        self.factor_of(body, at, k);
                    }
                }
                self.rows_of(&offset, bodies, contacts, indices, k);
                self.finish()
            });
        self.offset = offset;
        ready
    }

    /// Give each body that couples its nodes a block of shapes, and count them all.
    fn lay_out(
        offset: &mut [usize],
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
                if offset[b] == usize::MAX && bodies[b].nonlocal_response() {
                    offset[b] = width;
                    width += shared_shapes(&bodies[b], k)?;
                }
            }
        }
        Some(width)
    }

    /// `B = N' D^-1 V` and `c = diag(N' D^-1 N)`, contact by contact.
    fn rows_of(
        &mut self,
        offset: &[usize],
        bodies: &[Body],
        contacts: &[Contact],
        indices: &[usize],
        k: f64,
    ) {
        for (slot, &ci) in indices.iter().enumerate() {
            let (row, own) = self.contact_mut(slot);
            for (terms, sign) in [(&contacts[ci].a, 1.0), (&contacts[ci].b, -1.0)] {
                for &(b, i, w) in terms {
                    if w == 0.0 {
                        continue;
                    }
                    let body = &bodies[b];
                    let alone = body.compliance(i, k);
                    *own += w * w * alone;
                    if offset[b] == usize::MAX {
                        continue;
                    }
                    let pull = sign * w * alone;
                    let mut entries = row[offset[b]..].iter_mut();
                    let mut push = |shape: f64| {
                        if let Some(entry) = entries.next() {
                            *entry += pull * shape;
                        }
                    };
                    if body.air_mass > 0.0 {
                        push(body.h * body.h);
                    }
                    if let Some(load) = body.head_radiation.as_deref() {
                        load.cols.iter().for_each(|shape| push(shape[i]));
                    }
                    if body.sav {
                        push(body.g[i]);
                    }
                }
            }
        }
    }

    /// The Cholesky factor of one body's `M = C_V^-1 + V' D^-1 V` over `V = [volume, fluid shapes,
    /// stretch]`, from the factor its prediction already holds. A missing pivot stays zero, which
    /// `finish` refuses.
    fn factor_of(&mut self, body: &Body, at: usize, k: f64) {
        let q = self.width;
        let h2 = body.h * body.h;
        if let Some(load) = body.head_radiation.as_deref() {
            let Some(ready) = load.prepared.as_ref() else {
                return;
            };
            let size = usize::from(ready.with_volume) + load.cols.len();
            for i in 0..size {
                self.factor[(at + i) * q + at..][..=i]
                    .copy_from_slice(&ready.chol[i * size..][..=i]);
            }
            if let (true, Some(schur)) = (body.sav, ready.sav_schur) {
                // The bordering row is L^-1 b, and the prediction's Schur value its squared pivot.
                let row = (at + size) * q + at;
                for i in 0..size {
                    let known = dot(&ready.chol[i * size..][..i], &self.factor[row..][..i]);
                    self.factor[row + i] = (load.b[i] - known) / ready.chol[i * size + i];
                }
                self.factor[row + size] = schur.sqrt();
            }
            return;
        }
        let own = |i: usize| body.cf[i][0];
        let (mut next, mut corner) = (at, 0.0);
        if body.air_mass > 0.0 {
            let mu = body.air_mass / (body.area * body.area * k * k);
            let pivot = (1.0 / mu + h2 * h2 * (0..body.n).map(own).sum::<f64>()).sqrt();
            self.factor[at * q + at] = pivot;
            corner = h2 * (0..body.n).map(|i| body.g[i] * own(i)).sum::<f64>() / pivot;
            next += 1;
        }
        if body.sav {
            let stretch: f64 = (0..body.n).map(|i| body.g[i] * body.g[i] * own(i)).sum();
            if next > at {
                self.factor[next * q + at] = corner;
            }
            self.factor[next * q + next] = (4.0 + stretch - corner * corner).sqrt();
        }
    }

    pub(crate) fn reset(&mut self, contacts: usize, width: usize) {
        self.width = width;
        let (middle, answer) = if contacts < width {
            (0, contacts * contacts)
        } else {
            (width * width, 0)
        };
        for (v, n) in [
            (&mut self.diagonal, contacts),
            (&mut self.rows, contacts * width),
            (&mut self.factor, width * width),
            (&mut self.middle, middle),
            (&mut self.answer, answer),
            (&mut self.small, contacts.min(width) * width),
            (&mut self.y, width),
        ] {
            v.clear();
            v.resize(n, 0.0);
        }
    }

    #[cfg(test)]
    pub(crate) fn factor_mut(&mut self) -> &mut [f64] {
        &mut self.factor
    }

    /// A contact's row of `B`, and its own response `c`.
    pub(crate) fn contact_mut(&mut self, contact: usize) -> (&mut [f64], &mut f64) {
        (
            &mut self.rows[contact * self.width..][..self.width],
            &mut self.diagonal[contact],
        )
    }

    /// Form `M`, or `C` when that is smaller. False when any entry is not finite or a pivot is not
    /// positive.
    pub(crate) fn finish(&mut self) -> bool {
        let q = self.width;
        if q == 0 || !(0..q).all(|i| self.factor[i * q + i] > 0.0) {
            return false;
        }
        if self.by_contact() {
            self.form_answer();
        } else {
            for i in 0..q {
                for j in 0..=i {
                    self.middle[i * q + j] =
                        dot(&self.factor[i * q..][..=j], &self.factor[j * q..][..=j]);
                }
            }
        }
        self.middle.iter().all(|v| v.is_finite())
            && self.answer.iter().all(|v| v.is_finite())
            && self.rows.iter().all(|v| v.is_finite())
            && self.diagonal.iter().all(|v| v.is_finite() && *v >= 0.0)
    }

    fn by_contact(&self) -> bool {
        self.diagonal.len() < self.width
    }

    /// `C = diag(c) - Y Y'`, where each row of `Y` solves `L y = b`.
    fn form_answer(&mut self) {
        let (q, n) = (self.width, self.diagonal.len());
        self.small.copy_from_slice(&self.rows);
        for y in self.small.chunks_exact_mut(q) {
            solve_lower(&self.factor, q, y);
        }
        for i in 0..n {
            for j in 0..=i {
                let shared = dot(&self.small[i * q..][..q], &self.small[j * q..][..q]);
                let own = if i == j { self.diagonal[i] } else { 0.0 };
                self.answer[i * n + j] = own - shared;
                self.answer[j * n + i] = own - shared;
            }
        }
    }

    /// The Newton step with one unknown for each contact that has a slope.
    fn step_by_contact(&mut self, slope: &[f64], residual: &[f64], step: &mut [f64]) -> bool {
        let n = self.diagonal.len();
        self.active.clear();
        self.active.extend((0..n).filter(|&i| slope[i] > 0.0));
        let m = self.active.len();
        for (a, &i) in self.active.iter().enumerate() {
            let root = slope[i].sqrt();
            for (b, &j) in self.active[..=a].iter().enumerate() {
                self.small[a * m + b] = root * self.answer[i * n + j] * slope[j].sqrt();
            }
            self.small[a * m + a] += 1.0;
            self.y[a] = -root * residual[i];
        }
        let small = &mut self.small[..m * m];
        if !factorize(small, m) {
            return false;
        }
        solve_both(small, m, &mut self.y[..m]);
        for (v, &i) in self.y.iter_mut().zip(&self.active) {
            *v *= slope[i].sqrt();
        }
        for (i, s) in step.iter_mut().enumerate() {
            let row = &self.answer[i * n..][..n];
            let moved: f64 = self
                .active
                .iter()
                .zip(&self.y)
                .map(|(&j, v)| row[j] * v)
                .sum();
            *s = -residual[i] - moved;
        }
        step.iter().all(|v| v.is_finite())
    }
}

impl Response for &mut Condensed {
    fn apply(&mut self, force: &[f64], response: &mut [f64]) {
        let q = self.width;
        if self.by_contact() {
            let contacts = self.diagonal.len().max(1);
            for (r, row) in response.iter_mut().zip(self.answer.chunks_exact(contacts)) {
                *r = dot(row, force);
            }
            return;
        }
        self.y.fill(0.0);
        for (row, &f) in self.rows.chunks_exact(q).zip(force) {
            if f != 0.0 {
                for (y, b) in self.y.iter_mut().zip(row) {
                    *y += f * b;
                }
            }
        }
        solve_both(&self.factor, q, &mut self.y);
        for (i, row) in self.rows.chunks_exact(q).enumerate() {
            response[i] = self.diagonal[i] * force[i] - dot(row, &self.y);
        }
    }

    fn newton_step(&mut self, slope: &[f64], residual: &[f64], step: &mut [f64]) -> bool {
        if self.by_contact() {
            return self.step_by_contact(slope, residual, step);
        }
        let q = self.width;
        self.y.fill(0.0);
        self.small.copy_from_slice(&self.middle);
        self.active.clear();
        self.active
            .extend((0..slope.len()).filter(|&i| slope[i] > 0.0));
        let row = |i: usize| &self.rows[i * q..][..q];
        let share = |i: usize| slope[i] / (1.0 + self.diagonal[i] * slope[i]);
        let (fours, rest) = self.active.as_chunks::<4>();
        for four in fours {
            let (rows, shares) = (four.map(row), four.map(share));
            take_out(
                &mut self.small,
                &mut self.y,
                rows,
                shares,
                four.map(|i| residual[i]),
            );
        }
        for &i in rest {
            take_out(
                &mut self.small,
                &mut self.y,
                [row(i)],
                [share(i)],
                [residual[i]],
            );
        }
        if !factorize(&mut self.small, q) {
            return false;
        }
        solve_both(&self.small, q, &mut self.y);
        for (i, row) in self.rows.chunks_exact(q).enumerate() {
            step[i] = (dot(row, &self.y) - residual[i]) / (1.0 + self.diagonal[i] * slope[i]);
        }
        step.iter().all(|v| v.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contact_island::{Controls, Workspace};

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
        c.factor_mut().copy_from_slice(&m);
        assert!(c.finish());
        assert_eq!(c.by_contact(), stops < shapes);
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
