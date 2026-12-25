//! Sound from elsewhere passing over a surface and pushing it: a window under
//! an aircraft, a microphone's diaphragm, a loudspeaker cone beside a louder
//! one, a stretched film near anything that is struck.
//!
//! The wave is known at one point, as a pressure over time that was solved or
//! measured there. It travels on as a plane wave, so a node at `x` meets it
//! `(x - x0) . s / c` later, with `s` the direction of travel. The pressure
//! `p` pushes each node inward with `p h^2`, on whichever side the surface
//! faces the gas.
//!
//! One way only: what the surface sends back does not reach the source. No
//! claim for scattering by the surface and what carries it. That is small
//! while the wave is long against them; a rigid wall around the surface would
//! double the pressure, and so would a wave much shorter than the body. The
//! spreading of a near source over the surface is left out too.
//!
//! A plate's short waves kept as modes (`short_waves`) are refused: their body has
//! modes where this law needs places. Below the plate's coincidence frequency they
//! are shorter than the sound, whose pushes on their crests and troughs nearly
//! cancel; above it a real push is left out.

use crate::Instrument;
use crate::suspended::Carry;

/// A plane wave, known by its pressure at one point.
#[derive(Clone, Debug)]
pub struct PlaneWave {
    /// Pressure at `reference` [Pa], one value per `1 / rate`; the samples before and after are silence, into which the
    /// cubic between samples runs out over two more of them.
    pub samples: Vec<f64>,
    /// Samples per second.
    pub rate: f64,
    /// The instrument's time at the first sample [s].
    pub starts: f64,
    /// Where the pressure is known [m].
    pub reference: [f64; 3],
    /// Which way the wave travels, of any length.
    pub travels: [f64; 3],
}

impl PlaneWave {
    /// The pressure `at` samples after the first: cubic between four samples.
    fn pressure(&self, at: f64) -> f64 {
        let whole = at.floor();
        let u = at - whole;
        let value = |offset: f64| {
            let i = whole + offset;
            if i >= 0.0 && i < self.samples.len() as f64 { self.samples[i as usize] } else { 0.0 }
        };
        let (a, b, c, d) = (value(-1.0), value(0.0), value(1.0), value(2.0));
        -a * u * (1.0 - u) * (2.0 - u) / 6.0
            + b * (1.0 + u) * (1.0 - u) * (2.0 - u) / 2.0
            + c * (1.0 + u) * u * (2.0 - u) / 2.0
            - d * (1.0 + u) * u * (1.0 - u) / 6.0
    }
}

/// One wave and the surfaces it passes over.
#[derive(Clone, Debug)]
pub(crate) struct PassingWave {
    wave: PlaneWave,
    /// A surface, and for each node how much later the wave gets there [samples].
    surfaces: Vec<(usize, Vec<f64>)>,
}

impl PassingWave {
    /// Give `push(surface, node, pressure)` for every node at time `t` [s].
    pub(crate) fn act(&self, t: f64, mut push: impl FnMut(usize, usize, f64)) {
        let now = (t - self.wave.starts) * self.wave.rate;
        for (surface, late) in &self.surfaces {
            for (node, late) in late.iter().enumerate() {
                push(*surface, node, self.wave.pressure(now - late));
            }
        }
    }

    /// What a wave gives follows from the time alone, so a suspended solve holds nothing of it. The reader has
    /// attached the same waves again; this tells when it has not.
    pub(crate) fn recognise(&self, c: &mut Carry) -> Result<(), String> {
        let PlaneWave { samples, rate, starts, reference, travels } = &self.wave;
        c.same("samples of a passing wave", samples.len())?;
        for &x in [rate, starts].into_iter().chain(reference).chain(travels) { c.alike("a passing wave", x)?; }
        c.alike("the squares of a passing wave", samples.iter().map(|p| p * p).sum())?;
        c.same("surfaces under a passing wave", self.surfaces.len())?;
        self.surfaces.iter().try_for_each(|(surface, _)| c.same("a surface under a passing wave", *surface))
    }
}

impl Instrument {
    /// Let a plane wave pass over `surfaces` (this module's law). Several
    /// waves add. Returns the receipt lines.
    pub fn attach_passing_wave(&mut self, wave: PlaneWave, surfaces: &[usize]) -> Result<Vec<String>, String> {
        let PlaneWave { samples, rate, starts, reference, travels } = &wave;
        let length = travels.iter().map(|s| s * s).sum::<f64>().sqrt();
        if !(length > 0.0 && length.is_finite() && reference.iter().all(|x| x.is_finite())) {
            return Err(format!("a passing wave needs a point and a direction, got {reference:?} and {travels:?}"));
        }
        if !(*rate > 0.0 && rate.is_finite() && starts.is_finite()) || samples.is_empty() || samples.iter().any(|p| !p.is_finite()) {
            return Err("a passing wave needs finite pressures from a finite time at a positive rate".into());
        }
        if surfaces.is_empty()
            || surfaces.iter().enumerate().any(|(k, &b)| {
                self.bodies.get(b).is_none_or(|body| !body.radiates) || surfaces[..k].contains(&b)
            })
        {
            return Err("a passing wave needs surfaces that meet the gas, each named once".into());
        }
        if let Some(body) = surfaces.iter().map(|&b| &self.bodies[b]).find(|body| body.shapes.is_some()) {
            return Err(format!("{}: a passing wave pushes places, and this body is made of modes", body.name));
        }
        let per_metre = rate / (self.gas().sound_speed * length);
        let met = |b: usize| {
            let body = &self.bodies[b];
            let late = (0..body.n).map(|i| {
                let at = [body.xy[i][0], body.xy[i][1], body.facing * body.rest_z[i]];
                (0..3).map(|a| (body.origin[a] + at[a] - reference[a]) * travels[a]).sum::<f64>() * per_metre
            });
            (b, late.collect::<Vec<f64>>())
        };
        let peak = samples.iter().fold(0.0, |a: f64, p| a.max(p.abs()));
        let line = format!(
            "passing wave: {:.3} s, peak {peak:.3} Pa, over {}; it pushes, and nothing returns to its source",
            samples.len() as f64 / rate,
            surfaces.iter().map(|&b| self.bodies[b].name.as_str()).collect::<Vec<_>>().join(" and "),
        );
        let surfaces = surfaces.iter().map(|&b| met(b)).collect();
        self.passing_waves.push(PassingWave { wave, surfaces });
        Ok(vec![line])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Edge, Nonlinear, PlateSpec};

    /// A 50 um polyimide window, 100 mm across, stretched to 500 N/m in a frame.
    const RADIUS: f64 = 0.05;
    const TENSION: f64 = 500.0;
    const RATE: f64 = 96_000.0;

    fn window(facing: f64) -> Body {
        let (thickness, rest) = (|_: f64| 5e-5, |_: f64| 0.0);
        let mut film = Body::plate(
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
                nonlinear: Nonlinear::None,
                t60: [(100.0, 0.01), (1000.0, 0.01)],
                support: None,
                muffle: None,
            },
        )
        .unwrap();
        film.facing = facing;
        film
    }

    fn wave(samples: Vec<f64>, reference: [f64; 3], travels: [f64; 3]) -> PlaneWave {
        PlaneWave { samples, rate: 48_000.0, starts: 0.0, reference, travels }
    }

    /// Displacement at the node nearest to a point.
    fn at(film: &Body, x: f64) -> f64 {
        let near = |p: &[f64; 2]| (p[0] - x).hypot(p[1]);
        let i = (0..film.n).min_by(|&a, &b| near(&film.xy[a]).total_cmp(&near(&film.xy[b]))).unwrap();
        film.w[i]
    }

    /// Oracle: a slowly rising pressure `b t` bends a stretched round film to
    /// `-b t (a^2 - r^2) / 4T`. Where the wave arrives from the side, a node at
    /// `x` is `x / c` behind, and that tilt alone adds `b x (a^2 - r^2) / 8 T c`.
    /// From straight ahead every node is met at once and the film does not tilt.
    #[test]
    fn a_slow_wave_bends_a_window_by_its_pressure_and_tilts_it_by_its_delay() {
        let (slope, seconds) = (200.0, 0.05);
        let samples: Vec<f64> = (0..2880).map(|i| slope * f64::from(i) / 48_000.0).collect();
        for (travels, facing, tilts) in [([0.0, 0.0, -3.0], 1.0, 0.0), ([2.0, 0.0, 0.0], 1.0, 1.0), ([1.0, 0.0, 0.0], -1.0, 1.0)] {
            let mut ins = Instrument::new(RATE);
            let film = ins.add(window(facing));
            let lines = ins.attach_passing_wave(wave(samples.clone(), [0.0; 3], travels), &[film]).unwrap();
            assert!(lines[0].starts_with("passing wave: 0.060 s, peak 11.99"), "{lines:?}");
            assert!(ins.stability().0 < 1.0);
            for _ in 0..(seconds * RATE) as usize {
                ins.step(&mut []);
            }
            let (film, c, t) = (&ins.bodies[film], ins.gas().sound_speed, ins.time());
            let middle = -slope * t * RADIUS.powi(2) / (4.0 * TENSION);
            assert!((at(film, 0.0) / middle - 1.0).abs() < 0.03, "{} against {middle}", at(film, 0.0));
            let x = 0.5 * RADIUS;
            let odd = 0.5 * (at(film, x) - at(film, -x));
            let whole = slope / c * x * (RADIUS.powi(2) - x * x) / (8.0 * TENSION);
            assert!((odd - tilts * whole).abs() < 0.05 * whole, "travelling along {travels:?}: {odd} against {tilts} of {whole}");
        }
    }

    /// Outside its record the wave is silence, two waves add, and one that
    /// starts later does the same thing later.
    #[test]
    fn waves_add_wait_and_end() {
        let run = |waves: &[f64], starts: f64| {
            let mut ins = Instrument::new(RATE);
            let film = ins.add(window(1.0));
            for &level in waves {
                let samples = (0..96).map(|i| level * (0.13 * f64::from(i)).sin()).collect();
                let from_above = wave(samples, [0.3, 0.0, 0.4], [-0.3, 0.0, -0.4]);
                ins.attach_passing_wave(PlaneWave { starts, ..from_above }, &[film]).unwrap();
            }
            let wait = (starts * RATE) as usize;
            let mut early = 0.0;
            for i in 0..wait + 4000 {
                ins.step(&mut []);
                if i == wait + 400 { early = at(&ins.bodies[film], 0.01); }
            }
            (early, at(&ins.bodies[film], 0.01))
        };
        let ((one, rest), (both, _), (late, _)) = (run(&[5.0], 0.0), run(&[2.0, 3.0], 0.0), run(&[5.0], 0.0625));
        assert!(one != 0.0 && (both / one - 1.0).abs() < 1e-9, "{both} against {one}");
        assert!((late / one - 1.0).abs() < 1e-9, "{late} against {one}");
        assert!(rest.abs() < 1e-6 * one.abs(), "still moving by {rest} after {one}");
    }

    #[test]
    fn a_wave_without_a_point_a_direction_or_a_surface_is_refused() {
        let mut ins = Instrument::new(RATE);
        let film = ins.add(window(1.0));
        let weight = ins.add(Body::point("weight", 0.01));
        let ok = wave(vec![0.0, 1.0], [0.0; 3], [0.0, 0.0, 1.0]);
        for broken in [
            PlaneWave { travels: [0.0; 3], ..ok.clone() },
            PlaneWave { samples: vec![f64::NAN], ..ok.clone() },
            PlaneWave { samples: vec![], ..ok.clone() },
            PlaneWave { rate: 0.0, ..ok.clone() },
            PlaneWave { starts: f64::INFINITY, ..ok.clone() },
        ] {
            assert!(ins.attach_passing_wave(broken, &[film]).is_err());
        }
        for wrong in [vec![], vec![film, film], vec![weight], vec![weight + 1]] {
            assert!(ins.attach_passing_wave(ok.clone(), &wrong).is_err(), "{wrong:?}");
        }
        assert!(ins.attach_passing_wave(ok, &[film]).is_ok());
    }
}
