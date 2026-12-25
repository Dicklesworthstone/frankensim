//! A flat sheet pulled unevenly round its rim.
//!
//! A foil held by bolts of which one is loose, a tent on guys of unequal
//! pull, a printing screen, a trampoline, a drum's head on its lugs: the pull
//! differs from place to place, and the sheet's own stress spreads the
//! difference inwards. The mean pull sets the pitch. The rest splits what an
//! even sheet has twice: a shape with nodal lines across the middle and the
//! same shape turned round are no longer one frequency, and struck together
//! they beat.
//!
//! The stress is the sheet's plane elastic equilibrium without load on its
//! faces (Michell 1899; Timoshenko and Goodier, Theory of Elasticity, section
//! 43). For a rim pull `N_rr = T cos(k t)` with no drag along the rim it comes
//! from the stress function
//!
//! ```text
//! F = T a^2 / 2 (r^(k+2) / (k+1) - r^k / (k-1)) cos(k t)      k >= 2, r = radius / a
//! F = T a^2 / 2 r^3 cos(t)                                    k = 1
//! ```
//!
//! `k = 1`, one side tighter than the other, balances only with a drag
//! `T sin(t)` along the rim, which the edge's friction holds. Neither the
//! sheet's modulus nor its thickness enters.
//!
//! The sheet's restoring force is then `d_i (N_ij d_j w)`. Its uneven part is
//! one symmetric matrix beside the even one, a network of springs: `N_xx` and
//! `N_yy` along the grid's lines, `N_xy` along its diagonals, one kind
//! stiffening and the other softening.
//!
//! No claim: the ripple of a flexible rim between its bolts (the pull runs
//! through them as the smoothest curve), friction that lets the sheet slip,
//! or a change of the pulls while the sheet moves.

use crate::{Body, Csr, add};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// `turns` periods round the rim, with cosine and sine shares of the mean pull.
#[derive(Clone, Copy, Debug)]
struct Harmonic {
    turns: i32,
    cos: f64,
    sin: f64,
}

/// The smoothest curve through equally spaced pulls, over their mean.
fn harmonics(pulls: &[f64], first_rad: f64) -> Vec<Harmonic> {
    let count = pulls.len();
    let mean = pulls.iter().sum::<f64>() / count as f64;
    (1..=count / 2)
        .map(|turns| {
            // Half a period between neighbours is met at its two extremes alone, so it counts whole.
            let share = if 2 * turns == count { 1.0 } else { 2.0 } / (count as f64 * mean);
            let sum = |part: &dyn Fn(f64) -> f64| {
                share
                    * pulls
                        .iter()
                        .enumerate()
                        .map(|(i, p)| p * part(turns as f64 * (first_rad + 2.0 * PI * i as f64 / count as f64)))
                        .sum::<f64>()
            };
            Harmonic { turns: turns as i32, cos: sum(&f64::cos), sin: sum(&f64::sin) }
        })
        .collect()
}

/// `(N_xx, N_yy, N_xy)` over the mean pull, less the even sheet's `(1, 1, 0)`, at a place in radii.
fn resultants(harmonics: &[Harmonic], x: f64, y: f64) -> [f64; 3] {
    // A cell cut by the rim has its middle just outside: it carries the rim's own stress.
    let (r, angle) = (x.hypot(y).min(1.0), y.atan2(x));
    let (mut radial, mut hoop, mut shear) = (0.0, 0.0, 0.0);
    for h in harmonics {
        let k = f64::from(h.turns);
        let (a, b, c) = if h.turns == 1 {
            (r, 3.0 * r, r)
        } else {
            let (low, high) = (-0.5 / (k - 1.0) * r.powi(h.turns - 2), 0.5 / (k + 1.0) * r.powi(h.turns));
            (
                k * (1.0 - k) * low + (2.0 - k) * (1.0 + k) * high,
                k * (k - 1.0) * low + (k + 2.0) * (k + 1.0) * high,
                k * (k - 1.0) * low + k * (k + 1.0) * high,
            )
        };
        let (sin, cos) = (k * angle).sin_cos();
        radial += a * (h.cos * cos + h.sin * sin);
        hoop += b * (h.cos * cos + h.sin * sin);
        shear += c * (h.cos * sin - h.sin * cos);
    }
    let (s, c) = angle.sin_cos();
    [
        radial * c * c + hoop * s * s - 2.0 * shear * s * c,
        radial * s * s + hoop * c * c + 2.0 * shear * s * c,
        (radial - hoop) * s * c + shear * (c * c - s * s),
    ]
}

impl Body {
    /// Let this clamped, stretched, round sheet of radius `radius` [m] be held by equally spaced
    /// pulls round its rim, the first at `first_rad` from the x axis. Only their ratios count: the
    /// sheet's entered tension stays their mean. Returns the receipt lines. Refuses a shell, a slack
    /// sheet, one with a hole, a second call, fewer than two pulls, and pulls so unequal that the
    /// sheet would go slack somewhere.
    ///
    /// # Errors
    /// As above.
    pub fn attach_uneven_stretch(&mut self, radius: f64, first_rad: f64, pulls: &[f64]) -> Result<Vec<String>, String> {
        let refuse = |why: String| Err(format!("{}: uneven stretch: {why}", self.name));
        if self.vk.is_some() || self.n < 2 || !(self.tension > 0.0) || !self.grid_index.contains_key(&(0, 0)) {
            return refuse("it needs a clamped, stretched sheet without a hole".into());
        }
        if self.uneven_stretch.is_some() {
            return refuse("it attaches once".into());
        }
        if !(radius > 0.0 && radius.is_finite() && first_rad.is_finite())
            || pulls.len() < 2
            || pulls.iter().any(|p| !(*p > 0.0 && p.is_finite()))
        {
            return refuse(format!("two or more positive pulls round a positive radius, not {pulls:?} round {radius} m"));
        }
        let harmonics = harmonics(pulls, first_rad);
        let mut least = f64::INFINITY;
        let rim = (0..720).map(|i| (f64::from(i) * std::f64::consts::PI / 360.0).sin_cos()).map(|(s, c)| [radius * c, radius * s]);
        for p in self.xy.iter().copied().chain(rim) {
            let [xx, yy, xy] = resultants(&harmonics, p[0] / radius, p[1] / radius);
            least = least.min(1.0 + 0.5 * (xx + yy) - (0.5 * (xx - yy)).hypot(xy));
        }
        if !(least > 0.1) {
            return refuse(format!("the pulls {pulls:?} leave {:.0} % of the mean stretch somewhere", 100.0 * least));
        }
        let mut rows = vec![BTreeMap::new(); self.n];
        let node = |i: i64, j: i64| self.grid_index.get(&(i, j)).copied();
        let mut spring = |a: Option<usize>, b: Option<usize>, stiffness: f64| {
            for p in [a, b].into_iter().flatten() {
                add(&mut rows, p, p, stiffness);
            }
            if let (Some(a), Some(b)) = (a, b) {
                add(&mut rows, a, b, -stiffness);
                add(&mut rows, b, a, -stiffness);
            }
        };
        let at = |i: f64, j: f64| resultants(&harmonics, i * self.h / radius, j * self.h / radius);
        // Every line and cell with at least one node inside the rim; beyond it the sheet is held at rest.
        let reach = |pick: usize| {
            let along = self.grid_index.keys().map(|k| if pick == 0 { k.0 } else { k.1 });
            (along.clone().min().unwrap_or(0) - 1, along.max().unwrap_or(0))
        };
        let ((left, right), (low, high)) = (reach(0), reach(1));
        for j in low..=high {
            for i in left..=right {
                let (x, y) = (i as f64, j as f64);
                let corners = [node(i, j), node(i + 1, j), node(i, j + 1), node(i + 1, j + 1)];
                spring(corners[0], corners[1], self.tension * at(x + 0.5, y)[0]);
                spring(corners[0], corners[2], self.tension * at(x, y + 0.5)[1]);
                let shear = 0.5 * self.tension * at(x + 0.5, y + 0.5)[2];
                spring(corners[0], corners[3], shear);
                spring(corners[1], corners[2], -shear);
            }
        }
        let matrix = Csr::from_rows(&rows);
        if matrix.val.iter().any(|v| !v.is_finite()) {
            return refuse("its matrix is not representable".into());
        }
        let mean = pulls.iter().sum::<f64>() / pulls.len() as f64;
        let line = format!(
            "uneven stretch: {} pulls round the rim, the first at {:.0} degrees, {} of their mean; the sheet's least stretch is {:.0} % of the mean {:.0} N/m",
            pulls.len(),
            first_rad.to_degrees(),
            pulls.iter().map(|p| format!("{:.3}", p / mean)).collect::<Vec<_>>().join(", "),
            100.0 * least,
            self.tension,
        );
        self.uneven_stretch = Some(matrix);
        self.kc = 0.0;
        Ok(vec![line])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radiation::{ModeShape, bessel_j};
    use crate::{Edge, Instrument, Nonlinear, PlateSpec};

    /// The 0.1 mm steel foil of a pressure gauge, 60 mm across, held by bolts.
    const RADIUS: f64 = 0.03;
    const TENSION: f64 = 4000.0;

    fn foil() -> Body {
        let (thickness, rest) = (|_: f64| 1e-4, |_: f64| 0.0);
        Body::plate_without_surface_loss(
            "foil",
            &PlateSpec {
                radius: RADIUS,
                hole: 0.0,
                grid: RADIUS / 24.0,
                edge: Edge::Clamped,
                thickness: &thickness,
                rest_height: &rest,
                young: 200e9,
                poisson: 0.3,
                density: 7800.0,
                tension: TENSION,
                bending: false,
                nonlinear: Nonlinear::None,
                t60: [(100.0, 1.0), (1000.0, 1.0)],
                support: None,
                muffle: None,
            },
        )
        .unwrap()
    }

    /// The stress field on its own: it is in equilibrium at every place, and the rim feels the pulls that were
    /// entered and no drag along itself, except the one that one-sided pulls need.
    #[test]
    fn the_stress_is_in_equilibrium_and_meets_the_pulls_at_the_rim() {
        for pulls in [vec![1.1, 0.95, 1.02, 0.93], vec![1.0, 1.0, 1.2, 1.0, 1.0], vec![1.0, 0.9, 1.1, 1.0, 0.95, 1.05]] {
            let h = harmonics(&pulls, 0.4);
            let mean = pulls.iter().sum::<f64>() / pulls.len() as f64;
            let d = 1e-4;
            for (x, y) in [(0.0, 0.0), (0.3, -0.2), (-0.5, 0.6), (0.1, 0.8)] {
                let slope = |part: usize, along_x: bool| {
                    let (u, v) = if along_x { (d, 0.0) } else { (0.0, d) };
                    (resultants(&h, x + u, y + v)[part] - resultants(&h, x - u, y - v)[part]) / (2.0 * d)
                };
                assert!((slope(0, true) + slope(2, false)).abs() < 1e-6, "{pulls:?} at {x}, {y}");
                assert!((slope(2, true) + slope(1, false)).abs() < 1e-6, "{pulls:?} at {x}, {y}");
            }
            for (i, pull) in pulls.iter().enumerate() {
                let angle = 0.4 + 2.0 * PI * i as f64 / pulls.len() as f64;
                let (s, c) = angle.sin_cos();
                let [xx, yy, xy] = resultants(&h, c, s);
                let (normal, along) = (xx * c * c + yy * s * s + 2.0 * xy * s * c, (yy - xx) * s * c + xy * (c * c - s * s));
                assert!((1.0 + normal - pull / mean).abs() < 1e-12, "{pulls:?}: {normal} at pull {i}");
                let one_sided = h[0].cos * s - h[0].sin * c;
                assert!((along - one_sided).abs() < 1e-12, "{pulls:?}: drag {along} at pull {i}");
            }
        }
    }

    /// Oracle: first-order perturbation of the smooth film's paired (1,1) shapes, by polar quadrature of Bessel
    /// functions, without the grid or its springs.
    fn split_of_smooth_pair(h: &[Harmonic]) -> f64 {
        let zero = ModeShape::new(1, 1).zero;
        let (rings, spokes) = (200, 180);
        let (mut norm, mut pair) = (0.0, [0.0; 3]);
        for a in 0..rings {
            for b in 0..spokes {
                let (r, t) = ((a as f64 + 0.5) / rings as f64, 2.0 * PI * (b as f64 + 0.5) / spokes as f64);
                let (s, c) = t.sin_cos();
                let around = bessel_j(1, zero * r) / r;
                let out = zero * bessel_j(0, zero * r) - around;
                // The gradients of J1(z r) cos t and J1(z r) sin t.
                let g = [[out * c * c + around * s * s, (out - around) * s * c], [(out - around) * s * c, out * s * s + around * c * c]];
                let n = resultants(h, r * c, r * s);
                let work = |p: [f64; 2], q: [f64; 2]| n[0] * p[0] * q[0] + n[1] * p[1] * q[1] + n[2] * (p[0] * q[1] + p[1] * q[0]);
                norm += (g[0][0].powi(2) + g[0][1].powi(2)) * r;
                pair[0] += work(g[0], g[0]) * r;
                pair[1] += work(g[1], g[1]) * r;
                pair[2] += work(g[0], g[1]) * r;
            }
        }
        let [xx, yy, xy] = pair.map(|p| p / norm);
        let (middle, apart) = (1.0 + 0.5 * (xx + yy), (0.5 * (xx - yy)).hypot(xy));
        ((middle + apart) / (middle - apart)).sqrt()
    }

    /// The two frequencies of the grid's own (1,1) pair, from its two-by-two problem on the smooth shapes.
    fn split_of_grid_pair(body: &Body) -> f64 {
        let shape = ModeShape::new(1, 1);
        let v: Vec<Vec<f64>> = [false, true]
            .iter()
            .map(|&sine| body.xy.iter().map(|p| shape.value(p[0] / RADIUS, p[1] / RADIUS, sine)).collect())
            .collect();
        let work = |a: usize, b: usize| {
            let mut out = vec![0.0; body.n];
            body.lap.mul_add(&v[b], body.tension, &mut out);
            if let Some(uneven) = &body.uneven_stretch {
                uneven.mul_add(&v[b], 1.0, &mut out);
            }
            crate::dot(&v[a], &out)
        };
        let (middle, apart) = (0.5 * (work(0, 0) + work(1, 1)), (0.5 * (work(0, 0) - work(1, 1))).hypot(work(0, 1)));
        ((middle + apart) / (middle - apart)).sqrt()
    }

    #[test]
    fn unequal_bolts_split_the_paired_shapes_as_perturbation_theory_says() {
        for (first, pulls) in [(0.3, vec![1.04, 0.96, 1.04, 0.96]), (0.0, vec![1.05, 0.97, 1.02, 0.94, 1.02]), (1.1, vec![1.05, 0.96, 1.03, 0.97, 0.95, 1.04])] {
            let mut body = foil();
            assert!((split_of_grid_pair(&body) - 1.0).abs() < 1e-9);
            let line = body.attach_uneven_stretch(RADIUS, first, &pulls).unwrap().remove(0);
            assert!(line.starts_with("uneven stretch:"), "{line}");
            let (grid, smooth) = (split_of_grid_pair(&body) - 1.0, split_of_smooth_pair(&harmonics(&pulls, first)) - 1.0);
            assert!(smooth > 0.015 && (grid / smooth - 1.0).abs() < 0.03, "{pulls:?}: split {grid} on the grid, {smooth} by theory");
        }
        // The wrong case: a pull that alternates between six bolts has no share with two periods, and splits nothing.
        let alternating = harmonics(&[1.05, 0.95, 1.05, 0.95, 1.05, 0.95], 0.0);
        assert!((split_of_smooth_pair(&alternating) - 1.0).abs() < 1e-6);
    }

    /// The stepped foil: its discrete energy stays, and struck off its axes the pair beats at the split the
    /// matrix predicts, which the evenly pulled foil does not do.
    #[test]
    fn a_struck_foil_on_unequal_bolts_beats_and_keeps_its_energy() {
        let shape = ModeShape::new(1, 1);
        for uneven in [true, false] {
            let mut body = foil();
            if uneven {
                body.attach_uneven_stretch(RADIUS, PI / 4.0, &[1.06, 0.94, 1.06, 0.94]).unwrap();
            }
            let split = split_of_grid_pair(&body) - 1.0;
            // Pulls at 45 degrees make the diagonals the pair's own axes: a start along x holds both alike.
            let start: Vec<f64> = body.xy.iter().map(|p| shape.value(p[0] / RADIUS, p[1] / RADIUS, false)).collect();
            let turned: Vec<f64> = body.xy.iter().map(|p| shape.value(p[0] / RADIUS, p[1] / RADIUS, true)).collect();
            body.w = start.iter().map(|s| 1e-7 * s).collect();
            body.wp = body.w.clone();
            body.sync();
            let mut ins = Instrument::new(384_000.0);
            ins.add(body);
            assert!(ins.stability().0 < 1.0);
            let k = ins.k();
            let hz = shape.zero / (2.0 * PI * RADIUS) * (TENSION / 0.78).sqrt();
            ins.step(&mut []);
            let energy = ins.bodies[0].discrete_energy(k);
            let share = |w: &[f64], v: &[f64]| (crate::dot(w, v) / crate::dot(v, v)).abs();
            // Half a beat later the motion has moved from one of the two shapes to the other.
            let steps = if uneven { (0.5 / (split * hz * k)) as usize } else { (15.0 / (hz * k)) as usize };
            let period = (1.0 / (hz * k)) as usize;
            let mut late = (0.0_f64, 0.0_f64);
            for i in 0..steps + period {
                ins.step(&mut []);
                if i >= steps - period {
                    let w = &ins.bodies[0].w;
                    late = (late.0.max(share(w, &start)), late.1.max(share(w, &turned)));
                }
            }
            assert!((ins.bodies[0].discrete_energy(k) / energy - 1.0).abs() < 1e-9);
            if uneven {
                assert!(late.1 > 0.9e-7 && late.0 < 0.25e-7, "half a beat of a {split} split: {late:?}");
            } else {
                assert!(late.0 > 0.95e-7 && late.1 < 1e-12, "an even foil keeps its line: {late:?}");
            }
        }
    }

    #[test]
    fn what_is_not_an_unevenly_held_sheet_is_refused() {
        for (radius, pulls) in [(RADIUS, vec![1.0]), (RADIUS, vec![1.0, -1.0]), (0.0, vec![1.0, 1.0]), (RADIUS, vec![5.0, 0.1, 5.0, 0.1]), (RADIUS, vec![1.337, 0.663])] {
            assert!(foil().attach_uneven_stretch(radius, 0.0, &pulls).is_err(), "{radius} {pulls:?}");
        }
        let mut body = foil();
        body.attach_uneven_stretch(RADIUS, 0.0, &[1.1, 0.9, 1.0]).unwrap();
        assert!(body.attach_uneven_stretch(RADIUS, 0.0, &[1.1, 0.9, 1.0]).unwrap_err().contains("attaches once"));
        assert!(Body::point("weight", 1.0).attach_uneven_stretch(RADIUS, 0.0, &[1.1, 0.9]).is_err());
    }
}
