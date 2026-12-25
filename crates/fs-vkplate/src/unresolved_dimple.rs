//! The dimple a grid cannot hold: a small hard body pressed into a stretched
//! sheet. A finger on a balloon, a pen on a trampoline, hail on a tent roof, a
//! drumstick on a head.
//!
//! Under a load on a patch of radius `a` a sheet of tension `T` sinks as
//! `(F / 2 pi T) ln(1/a)`, without limit as the patch shrinks. A grid of spacing
//! `h` stops at its own cell: a load on one node sinks like that of a disc of
//! radius `0.33 h`. On a grid coarser than the patch the sheet is therefore too
//! stiff under the load, by an amount that does not depend on the sheet's edge
//! or on anything far away. That missing give is static wherever the grid's
//! waves are resolved, so it stands in series with the contact
//! ([`crate::Contact::series_compliance`]) and the rest of the sheet stays on
//! its grid.
//!
//! It is the difference of two integrals over wave numbers, each of the load's
//! spectrum over the sheet's stiffness per area: the real patch on `T k^2 + D k^4`
//! over the whole plane, and the grid's weights on the grid's own symbol over
//! the waves it can hold. Both have the same singularity at `k = 0`, which is
//! taken out of each.
//!
//! What is left out: the inertia of the dimple, which matters only for waves
//! shorter than the grid's; the change of the patch with the load, `ln` of its
//! cube root; an edge nearer than about two cells.

use std::f64::consts::PI;

use crate::Body;

/// Offsets between loaded nodes that the table covers, in cells.
const REACH: usize = 4;

/// The give of a stretched sheet under a hard round patch, less what its grid
/// gives: made once for a body and a patch, asked at every landing.
#[derive(Clone, Debug)]
pub struct UnresolvedDimple {
    h: f64,
    /// The patch on the real sheet [m/N], less the shared singularity.
    patch: f64,
    /// The grid's displacement at an offset of (row, column) cells from a unit load [m/N], likewise.
    grid: [[f64; REACH]; REACH],
}

impl UnresolvedDimple {
    /// For a hard round body whose patch on `sheet` has the radius `patch_m`, with the pressure of a Hertz contact.
    ///
    /// # Errors
    /// Refuses a patch that is not positive and finite, and a sheet without tension: a plate's give under a
    /// point is finite, and its grid holds it.
    pub fn new(sheet: &Body, patch_m: f64) -> Result<UnresolvedDimple, String> {
        let (h, tension) = (sheet.h, sheet.relaxed_tension());
        if !(patch_m.is_finite() && patch_m > 0.0 && tension.is_finite() && tension > 0.0 && h > 0.0) {
            return Err(format!("an unresolved dimple needs a patch radius and a tension, got {patch_m} m and {tension} N/m"));
        }
        // The bending stiffness of the interior stencil: the fourth moment of its row is 24 D h^2.
        let centre = (0..sheet.n)
            .min_by(|&a, &b| sheet.xy[a][0].hypot(sheet.xy[a][1]).total_cmp(&sheet.xy[b][0].hypot(sheet.xy[b][1])))
            .ok_or("an unresolved dimple needs a sheet")?;
        let stiff = &sheet.stiff;
        let moment: f64 = (stiff.ptr[centre]..stiff.ptr[centre + 1])
            .map(|e| stiff.val[e] * (sheet.xy[stiff.col[e]][0] - sheet.xy[centre][0]).powi(4))
            .sum();
        Ok(Self::of(h, tension, (moment / (24.0 * h * h)).max(0.0), patch_m))
    }

    fn of(h: f64, tension: f64, bending: f64, patch_m: f64) -> UnresolvedDimple {
        // Over ln k, with the patch's spectrum 3 (sin x - x cos x) / x^3 and exp(-(k h)^2) / T k^2 taken out.
        let (from, to, steps) = ((1e-4 / h).ln(), (300.0 / patch_m).max(30.0 / h).ln(), 1200);
        let du = (to - from) / f64::from(steps);
        let patch = (0..steps)
            .map(|i| {
                let k = (from + (f64::from(i) + 0.5) * du).exp();
                let x = k * patch_m;
                let spectrum = if x < 1e-2 { 1.0 - x * x / 10.0 } else { 3.0 * (x.sin() - x * x.cos()) / x.powi(3) };
                spectrum * spectrum / (tension + bending * k * k) - (-(k * h).powi(2)).exp() / tension
            })
            .sum::<f64>()
            * du
            / (2.0 * PI);
        // A quarter of the grid's zone, the rest by symmetry.
        let n = 96;
        let angle = |i: usize| PI * (i as f64 + 0.5) / n as f64;
        let mut grid = [[0.0; REACH]; REACH];
        for i in 0..n {
            for j in 0..n {
                let (x, y) = (angle(i), angle(j));
                let symbol = (4.0 - 2.0 * x.cos() - 2.0 * y.cos()) / (h * h);
                let give = 1.0 / (symbol * (tension + bending * symbol));
                let shared = (-(x * x + y * y)).exp() * h * h / (tension * (x * x + y * y));
                for (r, row) in grid.iter_mut().enumerate() {
                    for (c, entry) in row.iter_mut().enumerate() {
                        *entry += (r as f64 * x).cos() * (c as f64 * y).cos() * give - shared;
                    }
                }
            }
        }
        let cell = 1.0 / (n * n) as f64 / (h * h);
        for entry in grid.iter_mut().flatten() {
            *entry *= cell;
        }
        UnresolvedDimple { h, patch, grid }
    }

    /// The give that `landing` lacks [m/N]: nodes of `sheet` with their shares of the load. Zero where the grid
    /// already gives as much as the real patch would.
    #[must_use]
    pub fn missing(&self, sheet: &Body, landing: &[(usize, f64)]) -> f64 {
        let cells = |a: f64, b: f64| ((a - b).abs() / self.h).round() as usize;
        let mut held = 0.0;
        for &(i, wi) in landing {
            for &(j, wj) in landing {
                let (r, c) = (cells(sheet.xy[i][0], sheet.xy[j][0]), cells(sheet.xy[i][1], sheet.xy[j][1]));
                if r >= REACH || c >= REACH {
                    return 0.0;
                }
                held += wi * wj * self.grid[r][c];
            }
        }
        (self.patch - held).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Edge, Nonlinear, PlateSpec};

    const NO_LOSS: [(f64, f64); 2] = [(100.0, 1e12), (1000.0, 1e12)];

    /// A nut that is crushed keeps what it has given; a spring in series has no place in that law, so the pair is refused
    /// and the crushing not quietly dropped.
    #[test]
    fn a_crushing_contact_with_a_spring_in_series_is_refused() {
        for (series, solves) in [(0.0, true), (1e-7, false)] {
            let mut ins = crate::Instrument::new(48_000.0);
            let (nut, anvil) = (ins.add(Body::point("nut", 0.01)), ins.add(Body::point("anvil", 1.0)));
            let crush = crate::Crush::new(0.01, 1e7).unwrap();
            let mut contact = crate::Contact::new(vec![(nut, 0, 1.0)], vec![(anvil, 0, 1.0)], 0.0, crate::Law::Power { k: 1e8, alpha: 1.5, mu: 0.0 }).crushing(crush).unwrap();
            contact.series_compliance = series;
            ins.contacts.push(contact);
            assert_eq!(ins.try_step(&mut []).is_ok(), solves);
        }
    }

    /// A round tent roof: 0.5 m across, stretched with 1200 N/m, too thin to resist bending.
    fn roof(grid: f64) -> Body {
        Body::plate("roof", &PlateSpec {
            radius: 0.25, hole: 0.0, grid, edge: Edge::Clamped, thickness: &|_| 4e-4, rest_height: &|_| 0.0,
            young: 1e6, poisson: 0.3, density: 1200.0, tension: 1200.0, bending: true,
            nonlinear: Nonlinear::None, t60: NO_LOSS, support: None, muffle: None,
        })
        .unwrap()
    }

    /// The static give under a landing [m/N], by conjugate gradients on the body's own operators.
    fn give(b: &Body, landing: &[(usize, f64)]) -> f64 {
        let mut load = vec![0.0; b.n];
        for &(i, w) in landing {
            load[i] += w;
        }
        let dot = |a: &[f64], c: &[f64]| a.iter().zip(c).map(|(x, y)| x * y).sum::<f64>();
        let (mut u, mut r) = (vec![0.0; b.n], load.clone());
        let mut p = r.clone();
        let mut rr = dot(&r, &r);
        for _ in 0..4000 {
            let mut q = vec![0.0; b.n];
            b.lap.mul_add(&p, b.tension, &mut q);
            b.stiff.mul_add(&p, 1.0, &mut q);
            let step = rr / dot(&p, &q);
            for i in 0..b.n {
                u[i] += step * p[i];
                r[i] -= step * q[i];
            }
            let next = dot(&r, &r);
            if next < 1e-26 { break; }
            for i in 0..b.n {
                p[i] = r[i] + next / rr * p[i];
            }
            rr = next;
        }
        dot(&u, &load)
    }

    #[test]
    fn hail_on_a_tent_roof_sinks_as_deep_on_every_grid() {
        // A Hertz patch on a membrane: (1 / 2 pi T) (ln(R / a) + integral of (enclosed load)^2 / x over the patch).
        let (patch, tension, radius) = (2e-3, 1200.0, 0.25_f64);
        let inside: f64 = (0..20000)
            .map(|i| {
                let x = (f64::from(i) + 0.5) / 20000.0;
                (1.0 - (1.0 - x * x).powf(1.5)).powi(2) / x / 20000.0
            })
            .sum();
        let exact = ((radius / patch).ln() + inside) / (2.0 * PI * tension);
        for grid in [0.025, 0.0125, 0.01] {
            let b = roof(grid);
            let dimple = UnresolvedDimple::new(&b, patch).unwrap();
            // on a node, in the middle of a cell, and over five nodes: three stiffnesses on the grid, one roof
            for (landing, name) in [
                (b.footprint(0.0, 0.0, 0.0), "node"),
                (b.footprint(0.5 * b.h, 0.5 * b.h, 0.0), "cell"),
                (b.footprint(0.0, 0.0, 1.1 * b.h), "face"),
            ] {
                let (held, missing) = (give(&b, &landing), dimple.missing(&b, &landing));
                assert!(missing > 0.05 * exact, "{name} at {grid}: the grid alone must be too stiff");
                assert!((held + missing - exact).abs() < 0.015 * exact, "{name} at {grid}: {held:e} + {missing:e} against {exact:e}");
            }
        }
        assert!(UnresolvedDimple::new(&roof(0.025), 0.0).is_err());
    }

    #[test]
    fn a_spring_behind_a_hard_ball_stores_what_the_ball_gives_up() {
        // A bearing ball pressed on a plate that stands on a spring: d = e + C F, energy K e^2.5 / 2.5 + C F^2 / 2.
        let (kk, give, k) = (4.0e8, 2.0e-6, 1.0 / 96000.0);
        let law = |mu: f64| crate::Law::Power { k: kk, alpha: 1.5, mu };
        let state = |e: f64| {
            let force = kk * e.max(0.0).powf(1.5);
            (e + give * force, kk * e.max(0.0).powf(2.5) / 2.5 + 0.5 * give * force * force)
        };
        for (e, e0) in [(3e-5, 1e-5), (1e-5, 3e-5), (2e-5, -4e-5), (-1e-5, 2e-5), (2e-5, 2.0000001e-5)] {
            let ((d, u), (d0, u0)) = (state(e), state(e0));
            let (force, slope) = crate::series_phi(d, d0, law(0.0), None, give, k);
            assert!((force * (d - d0) - (u - u0)).abs() < 1e-9 * (u + u0), "energy between {e} and {e0}");
            let dx = 1e-9;
            let rise = (crate::series_phi(d + dx, d0, law(0.0), None, give, k).0 - crate::series_phi(d - dx, d0, law(0.0), None, give, k).0) / (2.0 * dx);
            assert!((slope - rise).abs() < 1e-3 * rise.abs().max(1.0), "slope {slope} against {rise}");
            // The loss acts against the approach: more force going in, less coming out.
            let lossy = crate::series_phi(d, d0, law(0.5), None, give, k).0;
            assert!((lossy - force) * (d - d0) >= 0.0);
        }
        let (stiff, soft) = (crate::contact_phi(2e-5, 1e-5, kk, 1.5, 0.3, k), crate::series_phi(2e-5, 1e-5, law(0.3), None, 1e-18, k));
        assert!((stiff.0 - soft.0).abs() < 1e-9 * stiff.0 && (stiff.1 - soft.1).abs() < 1e-9 * stiff.1);
    }

    #[test]
    fn a_grid_finer_than_the_patch_lacks_nothing() {
        let b = roof(0.0125);
        let wide = UnresolvedDimple::new(&b, 0.02).unwrap();
        assert_eq!(wide.missing(&b, &b.footprint(0.0, 0.0, 0.0)), 0.0);
    }
}
