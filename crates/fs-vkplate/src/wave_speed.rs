//! Bending waves that run at the sheet's own speed on a coarse square lattice.
//!
//! A bending wave of wavenumber k on a sheet of rigidity D and mass m per area turns at omega = sqrt(D/m) k^2.
//! [`Body::plate`] stands for that sheet by its nodes and by the energy of its second differences. Along an axis a second
//! difference at pitch h sees `s = (4/h^2) sin^2(k h / 2)` where the sheet has `k^2`, so short waves turn too slowly: by 9 %
//! where six nodes share a wavelength, by 23 % where 3.6 do. A finer pitch cures it at a price that grows with the fourth
//! power of the refinement, nodes and steps together.
//!
//! The missing part is known. From `k^2 = s + h^2 s^2 / 12 + O(h^4)` on each axis
//!
//! ```text
//! (kx^2 + ky^2)^2 = (sx + sy)^2 + (h^2 / 6) (sx + sy) (sx^2 + sy^2) + O(h^4)
//! ```
//!
//! and the product on the right is what the squared changes of the curvatures `w_xx` and `w_yy` from each node to its
//! neighbours add up to. So [`Body::match_sheet_wave_speed`] adds the energy
//!
//! ```text
//! D/2 h^2 / 6 * sum over neighbouring nodes a, b of [ (w_xx,a - w_xx,b)^2 + (w_yy,a - w_yy,b)^2 ]
//! ```
//!
//! which is never negative, so the time stepping's energy balance holds as before. The speed's error falls with the fourth
//! power of the pitch instead of the second: 1.5 % at six nodes to a wavelength and 9 % at 3.6. The lattice's fastest motion
//! turns 1.29 times as fast, and the step of an explicit scheme must be that much shorter.
//!
//! Only nodes whose eight neighbours all belong to the sheet take part, so an edge keeps the conditions it had, and rigid
//! motion and uniform bending store what they stored. What is not corrected: the lattice's edge, which stays first-order
//! rough where it cuts across the squares, a membrane's tension, and a curved sheet's in-plane stress.
//!
//! The situation is any thin sheet knocked hard or rubbed: a window pane, a car's door panel, a ship's plating, a saw blade,
//! an ice sheet under a wheel, a cymbal.

use crate::{Body, Csr, add};
use std::collections::BTreeMap;

impl Body {
    /// Let this sheet's short bending waves run at the speed the sheet itself gives them (this file). `rigidity_n_m` is the
    /// bending rigidity `E t^3 / 12 (1 - nu^2)` at a distance from the centre [m], the one the sheet was built with.
    ///
    /// It comes right after the sheet is built: refused for a body that does not bend, a second time, once the body has
    /// stepped or carries a law that was made from its bending matrix, and for a rigidity that is not positive. A sheet
    /// with a viscous law of its own is refused too, because that law's matrix would keep the slower waves. Returns how
    /// many pairs of neighbours it joined.
    pub fn match_sheet_wave_speed(&mut self, rigidity_n_m: impl Fn(f64) -> f64) -> Result<usize, String> {
        let name = &self.name;
        if self.waves_matched {
            return Err(format!("{name}: its waves were matched to the sheet's speed before"));
        }
        if self.stiff.col.is_empty() || self.grid_index.is_empty() {
            return Err(format!("{name}: only a sheet that bends has bending waves to match"));
        }
        if !self.cf.is_empty() || self.film.is_some() || self.shape_damping.is_some() || self.viscosity.is_some() || self.modal.is_some() || self.shapes.is_some() {
            return Err(format!("{name}: its waves are matched to the sheet's speed before it steps and before any law is made from its bending"));
        }
        let at = |i: i64, j: i64| self.grid_index.get(&(i, j)).copied();
        let whole = |i: i64, j: i64| (-1..=1).all(|dj| (-1..=1).all(|di| at(i + di, j + dj).is_some()));
        let rigidity = |i: i64, j: i64| rigidity_n_m(((i * i + j * j) as f64).sqrt() * self.h);
        let mut rows = vec![BTreeMap::new(); self.n];
        for (i, row) in rows.iter_mut().enumerate() {
            for entry in self.stiff.ptr[i]..self.stiff.ptr[i + 1] {
                row.insert(self.stiff.col[entry], self.stiff.val[entry]);
            }
        }
        let mut pairs = 0;
        for &(i, j) in self.grid_index.keys() {
            for (ni, nj) in [(i + 1, j), (i, j + 1)] {
                if !(whole(i, j) && whole(ni, nj)) {
                    continue;
                }
                let d = 0.5 * (rigidity(i, j) + rigidity(ni, nj));
                if !(d > 0.0 && d.is_finite()) {
                    return Err(format!("{name}: a sheet's bending rigidity is positive, not {d} N m"));
                }
                let weight = d / (6.0 * self.h * self.h);
                for (di, dj) in [(1, 0), (0, 1)] {
                    // The second difference along one axis at the neighbour, less the one here.
                    let mut change = BTreeMap::<usize, f64>::new();
                    for (ci, cj, sign) in [(ni, nj, 1.0), (i, j, -1.0)] {
                        for (step, c) in [(-1, 1.0), (0, -2.0), (1, 1.0)] {
                            let node = at(ci + step * di, cj + step * dj).ok_or_else(|| format!("{name}: a node lost its neighbour"))?;
                            *change.entry(node).or_insert(0.0) += sign * c;
                        }
                    }
                    for (&a, va) in &change {
                        for (&b, vb) in &change {
                            add(&mut rows, a, b, weight * va * vb);
                        }
                    }
                }
                pairs += 1;
            }
        }
        if pairs == 0 {
            return Err(format!("{name}: no two neighbouring nodes have all their own neighbours, so the sheet is too coarse to match"));
        }
        self.stiff = Csr::from_rows(&rows);
        self.waves_matched = true;
        Ok(pairs)
    }
}

#[cfg(test)]
mod tests {
    use crate::shell_radiation::CLUSTER_OVERLAP;
    use crate::{Body, Edge, Nonlinear, PlateSpec, standard_gas};
    use std::f64::consts::PI;

    /// A pane of window glass, free at its rim: 6 mm thick, on a coarse lattice.
    const YOUNG: f64 = 7.0e10;
    const POISSON: f64 = 0.22;
    const DENSITY: f64 = 2500.0;
    const THICKNESS: f64 = 6.0e-3;
    const PITCH: f64 = 0.02;

    fn rigidity() -> f64 {
        YOUNG * THICKNESS.powi(3) / (12.0 * (1.0 - POISSON * POISSON))
    }

    fn pane(nodes_across_the_radius: f64) -> Body {
        Body::plate_without_surface_loss("pane", &PlateSpec {
            radius: nodes_across_the_radius * PITCH, hole: 0.0, grid: PITCH, edge: Edge::Free, thickness: &|_| THICKNESS, rest_height: &|_| 0.0,
            young: YOUNG, poisson: POISSON, density: DENSITY, tension: 0.0, bending: true, nonlinear: Nonlinear::None,
            t60: [(100.0, 1.0), (1000.0, 1.0)], support: None, muffle: None,
        }).unwrap()
    }

    /// The frequency at which the middle of `body` is driven back by a plane wave, over the sheet's `sqrt(D/m) k^2`.
    fn speed(body: &mut Body, nodes_per_wave: f64, heading: f64) -> f64 {
        let k = 2.0 * PI / (nodes_per_wave * PITCH);
        let wave: Vec<f64> = body.xy.iter().map(|p| (k * (p[0] * heading.cos() + p[1] * heading.sin())).cos()).collect();
        let middle = body.xy.iter().position(|p| p[0].abs() + p[1].abs() < 1e-9).unwrap();
        let force = body.linear_stiffness_apply(&wave).unwrap()[middle];
        (force / body.mass[middle]).sqrt() / ((rigidity() / (DENSITY * THICKNESS)).sqrt() * k * k)
    }

    /// Kirchhoff's sheet is the oracle: its wave of length L turns at sqrt(D/m) (2 pi / L)^2, whatever the lattice.
    #[test]
    fn short_waves_on_a_pane_of_glass_run_at_the_speed_the_sheet_gives_them() {
        let (mut plain, mut matched) = (pane(10.0), pane(10.0));
        assert!(matched.match_sheet_wave_speed(|_| rigidity()).unwrap() > 300);
        for heading in [0.0, PI / 4.0, 0.3] {
            let error = |body: &mut Body, nodes: f64| 1.0 - speed(body, nodes, heading);
            // Halving the pitch takes the plain lattice's error down four times and the matched one's sixteen times.
            let (coarse, fine) = (error(&mut plain, 6.0), error(&mut plain, 12.0));
            assert!(coarse > 0.04 && (3.5..4.5).contains(&(coarse / fine)), "plain, heading {heading}: {coarse} then {fine}");
            let (coarse, fine) = (error(&mut matched, 6.0), error(&mut matched, 12.0));
            assert!(coarse.abs() < 0.016 && (12.0..17.0).contains(&(coarse / fine)), "matched, heading {heading}: {coarse} then {fine}");
        }
        // At 3.6 nodes to a wavelength the plain lattice is a quarter slow along an axis.
        assert!(speed(&mut plain, 3.6, 0.0) < 0.78);
        assert!(speed(&mut matched, 3.6, 0.0) > 0.90);
    }

    #[test]
    fn rigid_motion_and_uniform_bending_store_what_they_stored() {
        let (mut plain, mut matched) = (pane(8.0), pane(8.0));
        matched.match_sheet_wave_speed(|_| rigidity()).unwrap();
        let forms: [fn(f64, f64) -> f64; 6] = [|_, _| 1.0, |x, _| x, |_, y| y, |x, _| x * x, |x, y| x * y, |x, y| y * y - 0.4 * x * x];
        for (which, form) in forms.iter().enumerate() {
            let shape: Vec<f64> = plain.xy.iter().map(|p| form(p[0], p[1])).collect();
            let (before, after) = (plain.linear_stiffness_apply(&shape).unwrap(), matched.linear_stiffness_apply(&shape).unwrap());
            let size = shape.iter().fold(0.0_f64, |m, w| m.max(w.abs())) * rigidity() / (PITCH * PITCH);
            assert!(before.iter().zip(&after).all(|(a, b)| (a - b).abs() < 1e-11 * size), "form {which}");
        }
        // Any other shape stores more, never less. A node has four neighbours and (a - b)^2 <= 2 a^2 + 2 b^2, so the added
        // energy is at most 8/6 of D/2 h^2 (w_xx^2 + w_yy^2), of which the sheet stores 1 - nu at least.
        let uneven: Vec<f64> = (0..plain.n).map(|i| ((i * 7919) % 101) as f64 / 101.0 - 0.5).collect();
        let stored = |body: &mut Body| body.linear_stiffness_apply(&uneven).unwrap().iter().zip(&uneven).map(|(f, w)| 0.5 * f * w).sum::<f64>();
        let (before, after) = (stored(&mut plain), stored(&mut matched));
        assert!(before > 0.0 && after > 1.1 * before && after < (1.0 + 8.0 / 6.0 / (1.0 - POISSON)) * before, "{before} J, then {after} J");
    }

    /// The sound a wave gives away depends on its length, so the loss reads that length from the lattice's own waves. On the
    /// matched lattice they already turn nearer the frequency of the sheet's waves of the same length.
    #[test]
    fn the_loss_by_radiation_knows_which_lattice_it_reads() {
        let gas = standard_gas();
        let furthest = |matched: bool| {
            let mut body = pane(8.0);
            if matched { body.match_sheet_wave_speed(|_| rigidity()).unwrap(); }
            let waves = body.short_wave_losses(&gas, 8.0 * PITCH, 500.0).unwrap();
            waves.iter().map(|w| w.sheet_omega / w.omega).fold(0.0_f64, f64::max)
        };
        let (plain, matched) = (furthest(false), furthest(true));
        assert!(matched > 1.0 && matched < 0.9 * plain, "the shortest waves turn {plain} times too slowly, matched {matched}");
        let mut body = pane(8.0);
        body.attach_shell_radiation(&gas, 8.0 * PITCH, 500.0, 1000.0, CLUSTER_OVERLAP).unwrap();
        assert!(body.match_sheet_wave_speed(|_| rigidity()).is_err(), "its loss was made from the slower waves");
    }

    #[test]
    fn what_cannot_be_matched_is_refused() {
        let mut body = pane(8.0);
        assert!(body.clone().match_sheet_wave_speed(|_| 0.0).is_err() && body.clone().match_sheet_wave_speed(|_| f64::NAN).is_err());
        let before = body.linear_stiffness_apply(&vec![1.0; body.n]).unwrap();
        assert!(body.match_sheet_wave_speed(|r| if r < 0.05 { rigidity() } else { -1.0 }).is_err());
        assert_eq!(body.linear_stiffness_apply(&vec![1.0; body.n]).unwrap(), before, "a refusal leaves the sheet as it was");
        body.match_sheet_wave_speed(|_| rigidity()).unwrap();
        assert!(body.match_sheet_wave_speed(|_| rigidity()).is_err(), "a second time");
        assert!(Body::string("rope", 12, 1.0, 0.1, 100.0, 1.0, 0.0, 0.0).match_sheet_wave_speed(|_| 1.0).is_err(), "nothing in it bends");
    }
}
