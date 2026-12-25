//! What a stretched film loses at an edge that is not quite rigid: a drum's
//! hoop and bearing edge, the frame of a coated window, the anchor of a
//! resonating micro-membrane, the clamp of a pressure gauge's diaphragm.
//!
//! A vibrating film pulls on every metre of its edge with the force
//! `f = T dw/dn`. An edge that gives way by `(J' - i J'') f` keeps
//! `omega J'' |f|^2 / 2` of it per metre and second. For a round film of
//! radius `a`, clamped and uniformly stretched, every shape of wavenumber `k`
//! satisfies `a oint (dphi/dn)^2 ds = 2 k^2 int phi^2 dA` (Rellich 1940), and
//! its energy is `T k^2 |q|^2 int phi^2 dA / 2`. So the share it loses per
//! radian does not depend on the shape:
//!
//! `2 zeta = 2 J'' T / a`.
//!
//! A uniform loss factor of that size on the film's tension gives exactly
//! this, so the edge is stepped as a generalized-Maxwell law on the tension
//! operator, by the recursion of [`crate::film`] with its closed energy
//! balance. `J''` is taken constant over [`BAND_HZ`]. The edge's elastic
//! yielding `J'` belongs to the tension that is entered: it lowers every
//! frequency by the same share.

use crate::film::{self, FilmField, FilmLaw};
use crate::Body;

/// The band over which the edge's loss compliance is held constant [Hz].
pub const BAND_HZ: (f64, f64) = (20.0, 20_000.0);

/// The entered tension is the real part of the edge-loss law here [Hz].
pub const ANCHOR_HZ: f64 = 200.0;

/// The loss factor `2 zeta` that an edge of loss compliance `compliance`
/// [m of yielding per N/m of edge force] gives every shape of a round film
/// of tension `tension` [N/m] and radius `radius` [m].
#[must_use]
pub fn loss_factor(compliance: f64, tension: f64, radius: f64) -> f64 {
    2.0 * compliance * tension / radius
}

impl FilmField {
    /// `FilmField::advance` for the operator `scale * A`, given `A w` and `A wp`.
    fn advance_scaled(
        &mut self,
        (w, wp): (&[f64], &[f64]),
        f: &mut [f64],
        k: f64,
        scale: f64,
        (now, before): (&[f64], &[f64]),
    ) {
        self.prepare(k);
        for (s, a) in self.sw.iter_mut().zip(now) {
            *s = scale * a;
        }
        self.prime(|prev| {
            for (p, a) in prev.iter_mut().zip(before) {
                *p = scale * a;
            }
        });
        self.step(w, wp, f);
    }
}

impl Body {
    /// Let the edge of this clamped, stretched, round film keep what its loss
    /// compliance `compliance` [m^2/N] takes of the film's pull, on every
    /// shape (this module's law). It adds to whatever else the film loses.
    /// The Berger stretching stays elastic. Returns the receipt lines. A
    /// shell, a slack film, a second edge, and a loss factor outside (0, 0.1),
    /// where the edge would no longer be a small correction to a clamp, refuse.
    pub fn attach_edge_loss(&mut self, radius: f64, compliance: f64) -> Result<Vec<String>, String> {
        if self.vk.is_some() || self.n < 2 || !(self.tension > 0.0) {
            return Err(format!("{}: an edge loss needs a clamped, stretched film", self.name));
        }
        if self.edge.is_some() {
            return Err(format!("{}: an edge loss attaches once", self.name));
        }
        if !(radius > 0.0 && radius.is_finite() && compliance > 0.0 && compliance.is_finite()) {
            return Err(format!(
                "{}: an edge loss needs a positive radius and loss compliance, got {radius} m and {compliance} m^2/N",
                self.name
            ));
        }
        let loss = loss_factor(compliance, self.tension, radius);
        if !(loss < 0.1) {
            return Err(format!(
                "{}: an edge loss factor of {loss} is no small correction to a clamped edge",
                self.name
            ));
        }
        let law: FilmLaw = film::fit(&|_| Ok(Some(loss)), BAND_HZ, ANCHOR_HZ)?;
        let line = format!(
            "edge loss: {compliance:.3e} m^2/N under {:.0} N/m at {radius} m gives every shape {:.3} % of critical damping, on top of its other losses; {} Maxwell branches on the tension, the loss factor flat within {:.2} % from {} to {} Hz, the entered tension met at {} Hz",
            self.tension,
            50.0 * loss,
            law.law.terms.len(),
            100.0 * law.sup_rel_tan_delta_err,
            BAND_HZ.0,
            BAND_HZ.1,
            law.anchor_hz,
        );
        self.edge = Some(Box::new(FilmField::new(law, self.n)));
        Ok(vec![line])
    }

    /// Heat the yielding edge has taken [J]; it closes `discrete_energy`.
    pub fn edge_heat_j(&self) -> f64 {
        self.edge.as_deref().map_or(0.0, |e| e.heat_j)
    }

    /// The edge's share of a step: `f` holds the elastic forces, `lw` and
    /// `lwp` the tension operator's products with `w` and `wp`.
    pub(crate) fn advance_edge(&mut self, k: f64) {
        if let Some(edge) = self.edge.as_deref_mut() {
            edge.advance_scaled((&self.w, &self.wp), &mut self.f, k, self.tension, (&self.lw, &self.lwp));
        }
    }

    /// Bring the elastic forces in `f` to the edge law's instantaneous
    /// tension, for the step's stability bound.
    pub(crate) fn subtract_glassy_edge(&mut self) {
        if let Some(edge) = self.edge.as_deref() {
            let excess = (edge.law.glassy() - 1.0) * self.tension;
            for (f, l) in self.f.iter_mut().zip(&self.lw) {
                *f -= excess * l;
            }
        }
    }

    /// The edge law's part of a displacement's strain energy:
    /// `w' T L w` times the difference of its relaxed tension from the entered one.
    pub(crate) fn relaxed_tension(&self) -> f64 {
        self.edge.as_deref().map_or(self.tension, |e| e.e_inf() * self.tension)
    }

    pub(crate) fn edge_stored_j(&self) -> f64 {
        self.edge.as_deref().map_or(0.0, |e| e.stored_j(&self.w, &self.wp))
    }

    pub(crate) fn edge_elastic_j(&self) -> f64 {
        self.edge.as_deref().map_or(0.0, |e| e.elastic_j())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radiation::ModeShape;
    use crate::{Edge, Instrument, Nonlinear, PlateSpec, dot};

    /// A 50 um polyimide window, 100 mm across, stretched to 500 N/m in a frame.
    const RADIUS: f64 = 0.05;
    const TENSION: f64 = 500.0;

    fn window(nonlinear: Nonlinear) -> Body {
        let (thickness, rest) = (|_: f64| 5e-5, |_: f64| 0.0);
        Body::plate_without_surface_loss(
            "window",
            &PlateSpec {
                radius: RADIUS,
                hole: 0.0,
                grid: RADIUS / 24.0,
                edge: Edge::Clamped,
                thickness: &thickness,
                rest_height: &rest,
                young: 2.5e9,
                poisson: 0.34,
                density: 1420.0,
                tension: TENSION,
                bending: true,
                nonlinear,
                t60: [(100.0, 1.0), (1000.0, 1.0)],
                support: None,
                muffle: None,
            },
        )
        .unwrap()
    }

    /// Oracle, by quadrature and without the module's identity: the work done
    /// on the yielding edge over a radian, against the shape's energy. Shapes
    /// of different nodal lines lose the same share, `loss_factor`.
    #[test]
    fn every_shape_of_a_round_film_loses_the_same_share_at_its_edge() {
        let compliance = 3e-7;
        for (m, n) in [(0, 1), (1, 1), (2, 1), (0, 2), (3, 2), (6, 1)] {
            let shape = ModeShape::new(m, n);
            let (rings, spokes) = (400, 240);
            let turn = 2.0 * std::f64::consts::PI / spokes as f64;
            let (mut area, mut edge) = (0.0, 0.0);
            for s in 0..spokes {
                let (sin, cos) = (turn * s as f64).sin_cos();
                let at = |r: f64| shape.value(r * cos, r * sin, false);
                for i in 0..rings {
                    let r = (i as f64 + 0.5) / rings as f64;
                    area += at(r).powi(2) * r * RADIUS.powi(2) * turn / rings as f64;
                }
                // One-sided slope at the clamp, second order.
                let d = 1e-4;
                let slope = (4.0 * at(1.0 - d) - at(1.0 - 2.0 * d) - 3.0 * at(1.0)) / (-2.0 * d * RADIUS);
                edge += slope.powi(2) * RADIUS * turn;
            }
            let wavenumber = shape.zero / RADIUS;
            // (J'' omega T^2 |q|^2 edge / 2) / omega over (T k^2 |q|^2 area / 2).
            let share = compliance * TENSION * edge / (wavenumber.powi(2) * area);
            let law = loss_factor(compliance, TENSION, RADIUS);
            assert!((share / law - 1.0).abs() < 2e-3, "({m},{n}): {share} against {law}");
        }
    }

    /// The stepped film: each shape, released, falls at the law's rate, and
    /// what it loses is the edge's heat. A film without the edge keeps ringing.
    #[test]
    fn a_released_film_falls_at_the_edges_rate_and_the_heat_closes_its_energy() {
        let compliance = 4e-7;
        let zeta = 0.5 * loss_factor(compliance, TENSION, RADIUS);
        for (m, n) in [(1, 1), (0, 2), (2, 2)] {
            for lossy in [true, false] {
                let mut film = window(Nonlinear::None);
                if lossy {
                    let lines = film.attach_edge_loss(RADIUS, compliance).unwrap();
                    assert!(lines[0].starts_with("edge loss: 4.000e-7 m^2/N under 500 N/m"), "{lines:?}");
                }
                let shape = ModeShape::new(m, n);
                let released: Vec<f64> = film.xy.iter().map(|p| shape.value(p[0] / RADIUS, p[1] / RADIUS, false)).collect();
                for (i, s) in released.iter().enumerate() {
                    film.w[i] = 1e-6 * s;
                    film.wp[i] = film.w[i];
                }
                film.sync();
                let mut ins = Instrument::new(192_000.0);
                ins.add(film);
                assert!(ins.stability().0 < 1.0);
                let k = ins.k();
                let hz = shape.zero / (2.0 * std::f64::consts::PI * RADIUS) * (TENSION / (1420.0 * 5e-5)).sqrt();
                // The branches settle over the first periods.
                let period = (ins.rate / hz) as usize;
                for _ in 0..10 * period {
                    ins.step(&mut []);
                }
                let (start, heat) = (ins.bodies[0].discrete_energy(k), ins.bodies[0].edge_heat_j());
                let steps = 60 * period;
                // The released shape is nearly, not exactly, one shape of the grid: how much of it is in
                // the motion is followed by itself, so that the faster shapes mixed in do not count.
                let mut course = Vec::with_capacity(steps);
                for _ in 0..steps {
                    ins.step(&mut []);
                    let film = &ins.bodies[0];
                    let share = |w: &[f64]| w.iter().zip(&released).map(|(a, b)| a * b).sum::<f64>();
                    let (now, before) = (share(&film.w), share(&film.wp));
                    course.push(((now - before) / k, 0.5 * (now + before)));
                }
                let film = &ins.bodies[0];
                let (end, taken) = (film.discrete_energy(k), film.edge_heat_j() - heat);
                assert!((start - end - taken).abs() < 1e-9 * start, "{start} {end} {taken}");
                if lossy {
                    let squares = |part: &[(f64, f64)]| part.iter().fold((0.0, 0.0), |s, c| (s.0 + c.0 * c.0, s.1 + c.1 * c.1));
                    // The stepped film's own frequency: the grid's round edge puts it a few
                    // per cent from the smooth film's, and the loss follows the motion.
                    let (speed, place) = squares(&course);
                    let omega = (speed / place).sqrt();
                    // Its energy over the first ten periods against that over the last ten, fifty later.
                    let ten = 10 * period;
                    let (first, last) = (squares(&course[..ten]), squares(&course[steps - ten..]));
                    let energy = |s: (f64, f64)| s.0 + omega * omega * s.1;
                    let rate = (energy(first) / energy(last)).ln() / (2.0 * (steps - ten) as f64 * k);
                    assert!((omega / (2.0 * std::f64::consts::PI * hz) - 1.0).abs() < 0.06);
                    let want = zeta * omega;
                    assert!((rate / want - 1.0).abs() < 0.01, "({m},{n}): {rate} against {want} 1/s");
                } else {
                    assert!((end / start - 1.0).abs() < 1e-9 && taken == 0.0);
                }
            }
        }
    }

    /// A hard blow, with the Berger stretching: the balance still closes and
    /// the energy only falls; a clone steps the same bits.
    #[test]
    fn the_balance_holds_under_large_motion_and_a_clone_is_exact() {
        let mut film = window(Nonlinear::Berger);
        film.attach_edge_loss(RADIUS, 1e-6).unwrap();
        for (i, p) in film.xy.clone().iter().enumerate() {
            let r2 = dot(p, p) / RADIUS.powi(2);
            film.w[i] = 5e-4 * (1.0 - r2) * (1.0 + p[0] / RADIUS);
            film.wp[i] = 0.98 * film.w[i];
        }
        film.sync();
        let mut ins = Instrument::new(192_000.0);
        ins.add(film);
        let k = ins.k();
        let first = ins.bodies[0].discrete_energy(k);
        let mut last = first;
        for _ in 0..4000 {
            ins.step(&mut []);
            let now = ins.bodies[0].discrete_energy(k);
            assert!(now <= last + 1e-12 * first);
            assert!((now + ins.bodies[0].edge_heat_j() - first).abs() < 1e-9 * first);
            last = now;
        }
        assert!(ins.bodies[0].edge_heat_j() > 0.1 * first);
        let mut copy = ins.clone();
        for _ in 0..64 {
            ins.step(&mut []);
            copy.step(&mut []);
        }
        assert_eq!(ins.bodies[0].w, copy.bodies[0].w);
    }

    #[test]
    fn what_is_no_yielding_edge_of_a_stretched_film_refuses() {
        let mut film = window(Nonlinear::None);
        for (radius, compliance) in [(0.0, 1e-7), (RADIUS, 0.0), (RADIUS, -1e-7), (RADIUS, f64::NAN), (RADIUS, 1e-4)] {
            assert!(film.attach_edge_loss(radius, compliance).is_err());
        }
        film.attach_edge_loss(RADIUS, 1e-7).unwrap();
        assert!(film.attach_edge_loss(RADIUS, 1e-7).unwrap_err().contains("attaches once"));
        assert!(Body::point("weight", 1.0).attach_edge_loss(RADIUS, 1e-7).is_err());
        let mut ins = Instrument::new(192_000.0);
        ins.add(film);
        assert!(matches!(ins.try_image(), Err(why) if why.contains("yielding edge")), "an exported stepper would ring on without the loss");
    }
}
