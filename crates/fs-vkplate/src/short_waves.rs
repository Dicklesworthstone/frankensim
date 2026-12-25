//! The waves a coarse grid cannot carry, kept beside it as the plate's own modes. Hail on a car roof,
//! a spanner dropped on a ship's deck, a stick on a cymbal: the long waves are large enough to stretch
//! the plate and need its nonlinear equations, but a grid fine enough for the short ones as well costs
//! the square of its fineness. The short waves are small, and small waves on a plate are linear: each
//! of its modes is then one oscillator, whatever the grid.
//!
//! A [`Body`] made here has one "node" per mode instead of one per place. Its displacement is the
//! mode's amplitude q, its mass 1 (the shapes phi have phi' M phi = 1, so q is in m kg^1/2), and it
//! takes a force F at a place as phi(place) F. That is a contact's own bookkeeping
//! ([`crate::Contact`]: displacement and force through the same weights), so a contact that touches
//! the grid and this body at once ([`Body::short_waves_at`]) presses on the whole plate, and the work
//! it does on the two is what it loses. The grid's own flat modes above that border would answer the same
//! blow a second time and make the plate too soft under it, so the contact's share on the grid leaves them
//! out ([`Body::long_waves_at`]).
//!
//! - Modes: the fine plate's own ([`crate::shell_radiation::rest_modes`]), from the first one whose
//!   counterpart on the coarse grid, counted from the bottom, has gone flat by more than `FLAT`.
//! - Clock: the stiffness of each oscillator is the one that rings at the mode's frequency in the
//!   stepped equation, so no mode is flat at any clock that can hold it.
//! - Loss: the fine body's own losses on the shape, and the radiation of its two faces.
//! - Microphones: the fine plate's Rayleigh sum over its nodes, with each path's own delay, taken at
//!   the mode's frequency. A mode left to itself is so narrow a band that one delay, one gain on its
//!   acceleration and one on its velocity give the same pressure. While something pushes on it, it moves
//!   at the push's frequencies and not at its own: the acceleration that the push gives it at once is
//!   heard through every node's own delay (`PushTaps`), and only the rest through the one gain.
//!
//! What is left out: stretching neither feeds the short waves nor takes from them, so the slow rise of
//! the upper partials after a hard blow is only as strong as the coarse grid makes it; and forces other
//! than the contacts built this way still reach the coarse grid's own flat modes.

use std::f64::consts::PI;

use crate::shell_radiation::{RayleighGrid, rest_modes};
use crate::{Body, GasState};

/// A coarse grid's mode this much below its counterpart on the fine one no longer stands for it: a semitone.
const FLAT: f64 = 0.944;

/// The shapes behind a body made of modes, on the nodes of the plate they were taken from.
#[derive(Clone)]
pub struct Shapes {
    /// The fine plate: its nodes, spacing and heights place the modes in space.
    plate: Body,
    /// Per mode: its angular frequency [rad/s].
    pub(crate) omega: Vec<f64>,
    /// Per mode: its value at every node of `plate` [kg^-1/2].
    phi: Vec<Vec<f64>>,
    /// The coarse grid's own modes that these stand in for, at its nodes [kg^-1/2], and its nodes' masses [kg].
    flat: Vec<Vec<f64>>,
    mass: Vec<f64>,
}

/// One mode's path to a microphone: whole steps of delay, gain on q'' and gain on q' [Pa per unit].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Heard {
    pub(crate) acceleration: f64,
    pub(crate) velocity: f64,
}

/// What a push on the modes sounds like at one microphone while it lasts, beyond the one gain of
/// [`Shapes::heard`]: a short response per mode, as long as sound takes from the nearest place of the
/// plate to the farthest.
#[derive(Clone)]
pub(crate) struct PushTaps {
    /// The body made of modes, by its number in the instrument.
    pub(crate) body: usize,
    /// The first delay of every response, and the length of each [steps].
    first: usize,
    width: usize,
    /// [mode][delay]: pressure per acceleration that a push alone gives the mode [Pa per m kg^1/2/s^2].
    taps: Vec<f64>,
}

impl PushTaps {
    /// One step past the last delay.
    pub(crate) fn end(&self) -> usize { self.first + self.width }

    /// Adds what the accelerations `pushes`, one per mode, will be heard as to a ring of samples whose present is `now`.
    pub(crate) fn send(&self, pushes: &[f64], ring: &mut [f64], now: usize) {
        let mask = ring.len() - 1;
        for (push, taps) in pushes.iter().zip(self.taps.chunks_exact(self.width)) {
            for (d, tap) in taps.iter().enumerate() { ring[(now + self.first + d) & mask] += tap * push; }
        }
    }
}

/// The first of `fine`'s modes that `coarse` no longer stands for, both ascending.
fn first_missing(coarse: &[f64], fine: &[f64]) -> usize {
    // Counted from the top, so that one mode out of order near the bottom does not end the coarse range.
    let kept = fine.iter().zip(coarse).rposition(|(f, c)| *c >= FLAT * f).map_or(0, |i| i + 1);
    // A pair that agrees by accident above the first long run of flat ones is not a range.
    let flat = (0..kept).find(|&i| (i..(i + 8).min(kept)).all(|j| coarse[j] < FLAT * fine[j]));
    flat.unwrap_or(kept)
}

impl Body {
    /// The modes of `fine` up to `to_hz` that `coarse`, the same plate on a wider grid, cannot carry, as a
    /// body for an instrument stepped `rate` times a second. `dipole_radius` is the microphones' own
    /// (`Mic::unbaffled`). `None` when the coarse grid carries them all.
    ///
    /// # Errors
    /// Refuses a clock that cannot hold `to_hz`, plates at different places, and what `rest_modes` refuses.
    pub fn short_waves(fine: &Body, coarse: &Body, to_hz: f64, rate: f64, gas: &GasState, dipole_radius: f64) -> Result<Option<Body>, String> {
        let name = format!("{}, short waves", fine.name);
        if !(to_hz > 0.0 && rate.is_finite() && to_hz < 0.4 * rate) {
            return Err(format!("{name}: a clock of {rate} Hz cannot hold waves up to {to_hz} Hz"));
        }
        if fine.origin != coarse.origin || fine.facing != coarse.facing {
            return Err(format!("{name}: the two plates must lie at one place"));
        }
        let limit = 2.0 * PI * to_hz;
        let mut plate = fine.clone();
        let modes = rest_modes(&mut plate, limit)?.modes;
        let grid_modes = rest_modes(&mut coarse.clone(), f64::INFINITY)?.modes;
        let held: Vec<f64> = grid_modes.iter().map(|m| m.0).collect();
        let omega: Vec<f64> = modes.iter().map(|m| m.0).collect();
        let first = first_missing(&held, &omega);
        if first >= modes.len() {
            return Ok(None);
        }
        let grid = RayleighGrid::new(&plate.xy, plate.h)?;
        let (tau, h4) = (4.0 * dipole_radius / (3.0 * PI * gas.sound_speed), plate.h.powi(4));
        let (mut loss, mut stiffness) = (Vec::new(), Vec::new());
        let k = 1.0 / rate;
        for (omega, phi, _) in &modes[first..] {
            // One face's resistance, both faces, times the sheet's own cancellation round its edge.
            let resistance = omega * gas.density / (2.0 * PI) * h4 * crate::dot(phi, &grid.convolve(phi, omega / gas.sound_speed));
            let edge = (omega * tau).powi(2) / (1.0 + (omega * tau).powi(2));
            let sigma = plate.loss_on(phi) + edge * resistance.max(0.0);
            // (1 + s k) q+ = (2 - K k^2) q - (1 - s k) q-  rings at cos(omega k) = (2 - K k^2) / (2 sqrt(1 - s^2 k^2)).
            stiffness.push((2.0 - 2.0 * (omega * k).cos() * (1.0 - (sigma * k).powi(2)).max(0.0).sqrt()) / (k * k));
            loss.push(sigma);
        }
        let mut body = Body::oscillators(&name, &stiffness, &loss);
        body.origin = plate.origin;
        body.facing = plate.facing;
        body.radiates = fine.radiates;
        body.shapes = Some(Box::new(Shapes { plate, omega: omega[first..].to_vec(), phi: modes.into_iter().skip(first).map(|m| m.1).collect(),
            flat: grid_modes.into_iter().skip(first).map(|m| m.1).collect(), mass: coarse.mass.clone() }));
        Ok(Some(body))
    }

    /// How a force over a round patch of `radius` at (x, y) falls on this body's modes, for a [`crate::Contact`]:
    /// (mode, weight). Empty for a body that is not made of modes.
    pub fn short_waves_at(&self, x: f64, y: f64, radius: f64) -> Vec<(usize, f64)> {
        let Some(shapes) = self.shapes.as_deref() else { return Vec::new() };
        let patch = shapes.plate.footprint(x, y, radius);
        shapes.phi.iter().map(|phi| patch.iter().map(|&(i, w)| w * phi[i]).sum()).enumerate().collect()
    }

    /// The share of a force over `patch`, nodes of the coarse plate and their weights, that its grid still takes: the
    /// patch without the modes this body stands in for, `w - M sum phi (phi' w)`. The same weights read the
    /// displacement, so what the grid's flat modes do is neither pushed nor felt. `patch` itself for a body
    /// that is not made of modes.
    pub fn long_waves_at(&self, patch: &[(usize, f64)]) -> Vec<(usize, f64)> {
        let Some(shapes) = self.shapes.as_deref() else { return patch.to_vec() };
        let mut share = vec![0.0; shapes.mass.len()];
        for &(i, w) in patch { share[i] += w; }
        for phi in &shapes.flat {
            let part: f64 = patch.iter().map(|&(i, w)| w * phi[i]).sum();
            for ((s, m), p) in share.iter_mut().zip(&shapes.mass).zip(phi) { *s -= m * p * part; }
        }
        share.into_iter().enumerate().collect()
    }

    /// The frequencies of a body made of modes [Hz].
    pub fn short_wave_hz(&self) -> Vec<f64> {
        self.shapes.as_deref().map_or_else(Vec::new, |s| s.omega.iter().map(|o| o / (2.0 * PI)).collect())
    }
}

impl Shapes {
    /// The paths of every mode to a microphone at the end of `paths`: for each node of the plate, the gain
    /// on its acceleration [Pa s^2/m] and its delay [s]. Returns the delay they share, in whole steps of
    /// `k` and no later than the first arrival, and each mode's gains, exact at its frequency in the stepped
    /// equation's own differences (q+ - 2 q + q-) / k^2 and (q+ - q-) / 2k.
    pub(crate) fn heard(&self, paths: &[(usize, f64, f64)], k: f64) -> (usize, Vec<Heard>) {
        let first = paths.iter().map(|p| p.2).fold(f64::INFINITY, f64::min);
        let steps = if first.is_finite() { (first / k).floor() as usize } else { 0 };
        let shared = steps as f64 * k;
        let gains = self.omega.iter().zip(&self.phi).map(|(&omega, phi)| {
            // Pressure over acceleration at this frequency, X + iY = sum g phi exp(-i omega (delay - shared)).
            let (mut x, mut y) = (0.0, 0.0);
            for &(node, gain, delay) in paths {
                let (s, c) = (omega * (delay - shared)).sin_cos();
                x += gain * phi[node] * c;
                y -= gain * phi[node] * s;
            }
            // i a = a' / omega = -omega q': the quadrature part is heard through the velocity.
            let acceleration = x * (omega * k).powi(2) / (4.0 * (0.5 * omega * k).sin().powi(2));
            let velocity = -y * omega * (omega * k) / (omega * k).sin();
            Heard { acceleration, velocity }
        }).collect();
        (steps, gains)
    }

    /// What a push on this body, number `body` of its instrument, adds to what `heard` returned for the same paths:
    /// through each node's own delay what the push gives the mode at once, less what the one gain at the shared
    /// delay makes of it. `None` without a path.
    pub(crate) fn pushed(&self, body: usize, paths: &[(usize, f64, f64)], (steps, gains): (usize, &[Heard]), rate: f64) -> Option<PushTaps> {
        let arrivals: Vec<_> = paths.iter().map(|&(node, gain, delay)| (node, gain, crate::microphone_delay_taps(delay * rate))).collect();
        let first = arrivals.iter().map(|a| a.2.0).min()?.min(steps);
        let width = arrivals.iter().map(|a| a.2.0).max()? + 4 - first;
        let mut taps = vec![0.0; width * self.phi.len()];
        for ((taps, phi), heard) in taps.chunks_exact_mut(width).zip(&self.phi).zip(gains) {
            for &(node, gain, (at, weights)) in &arrivals {
                for (tap, weight) in taps[at - first..].iter_mut().zip(weights) { *tap += gain * phi[node] * weight; }
            }
            taps[steps - first] -= heard.acceleration;
        }
        Some(PushTaps { body, first, width, taps })
    }

    /// The plate the shapes belong to.
    pub(crate) fn plate(&self) -> &Body { &self.plate }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Contact, Edge, Instrument, Law, Mic, Nonlinear, PlateSpec, Strike, standard_gas};

    /// A round steel hatch cover, free at its edge, on a grid of `h`.
    fn cover(h: f64) -> Body {
        Body::plate("cover", &PlateSpec {
            radius: 0.2, hole: 0.0, grid: h, edge: Edge::Free, thickness: &|_| 1.5e-3, rest_height: &|_| 0.0,
            young: 200e9, poisson: 0.3, density: 7800.0, tension: 0.0, bending: true, nonlinear: Nonlinear::VonKarman,
            t60: [(500.0, 1.0), (5000.0, 0.3)], support: None, muffle: None,
        }).unwrap()
    }

    /// A 5 g ball let fall on the cover: its force on the cover and the pressure 1 m above, 40 ms at 96 kHz.
    fn fall(h: f64, waves: Option<f64>) -> (Vec<f64>, Vec<f64>) {
        let (rate, gas) = (96_000.0, standard_gas());
        let mut ins = Instrument::with_gas(rate, gas.clone()).unwrap();
        let mut plate = cover(h);
        let patch = plate.footprint(0.06, 0.03, 0.006);
        let short = waves.map(|fine| Body::short_waves(&cover(fine), &plate, 16_000.0, rate, &gas, 0.2).unwrap().unwrap());
        // The short waves bring the loss of their own sound with them; a grid alone is given it.
        if short.is_none() { plate.attach_shell_radiation(&gas, 0.2, 16_000.0, 16_000.0, f64::INFINITY).unwrap(); }
        else { println!("short waves from {:.0} Hz", short.as_ref().unwrap().short_wave_hz()[0]); }
        ins.add(plate);
        let ball = ins.add(Body::point("ball", 5e-3));
        let share = short.as_ref().map_or_else(|| patch.clone(), |s| s.long_waves_at(&patch));
        let mut touch: Vec<(usize, usize, f64)> = share.into_iter().map(|(i, w)| (0, i, w)).collect();
        if let Some(short) = short {
            let falls = short.short_waves_at(0.06, 0.03, 0.006);
            let at = ins.add(short);
            touch.extend(falls.into_iter().map(|(i, w)| (at, i, w)));
        }
        let mut contact = Contact::new(touch, vec![(ball, 0, 1.0)], 0.0, Law::Power { k: 2e8, alpha: 1.5, mu: 0.0 });
        contact.active = false;
        ins.contacts.push(contact);
        ins.strikes.push(Strike { time: 0.0, striker: ball, contact: 0, speed: 1.0, clear: 1e-6, done: false });
        let mut mic = Mic::new([0.3, 0.1, 1.0]);
        mic.unbaffled = Some(0.2);
        ins.mics.push(mic);
        let (mut force, mut heard) = (Vec::new(), Vec::new());
        for _ in 0..3840 {
            let mut out = [0.0];
            ins.step(&mut out);
            force.push(ins.contacts[0].force);
            heard.push(out[0]);
        }
        (force, heard)
    }

    /// Energy of `y` between two frequencies, by the transform's own bins.
    fn band(y: &[f64], from: f64, to: f64) -> f64 {
        let (n, rate) = (y.len(), 96_000.0);
        let bins = (from / rate * n as f64) as usize..(to / rate * n as f64) as usize;
        bins.map(|b| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, v) in y.iter().enumerate() {
                let (s, c) = (2.0 * PI * (b * i % n) as f64 / n as f64).sin_cos();
                re += v * c;
                im -= v * s;
            }
            re * re + im * im
        }).sum()
    }

    #[test]
    fn a_ball_on_a_steel_cover_sounds_alike_on_a_fine_grid_and_on_a_coarse_one_with_its_short_waves() {
        let ((push, fine), (bare_push, bare), (mended_push, mended)) = (fall(0.012, None), fall(0.028, None), fall(0.028, Some(0.012)));
        // The blow itself: its impulse [N s], its peak [N], and how long it presses in all [ms].
        let blow = |f: &[f64]| (f.iter().sum::<f64>() / 96_000.0, f.iter().fold(0.0_f64, |m, v| m.max(*v)), f.iter().filter(|v| **v > 0.0).count() as f64 / 96.0);
        println!("blow on the fine grid {:?}, on the coarse one {:?}, with its short waves {:?}", blow(&push), blow(&bare_push), blow(&mended_push));
        let db = |a: &[f64], b: &[f64], from, to| 10.0 * (band(a, from, to) / band(b, from, to)).log10();
        for (from, to) in [(200.0, 1000.0), (1000.0, 2000.0), (2000.0, 4000.0), (4000.0, 8000.0), (8000.0, 15000.0)] {
            println!("{from}-{to} Hz: the coarse grid alone {:+.1} dB, with its short waves {:+.1} dB", db(&bare, &fine, from, to), db(&mended, &fine, from, to));
            for part in [0..480, 480..960, 960..1920, 1920..3840] {
                println!("    from {:.0} to {:.0} ms: {:+.1} dB, {:+.1} dB", part.start as f64 / 96.0, part.end as f64 / 96.0, db(&bare[part.clone()], &fine[part.clone()], from, to), db(&mended[part.clone()], &fine[part], from, to));
            }
        }
        // The first 5 ms hold the sound of the blow itself, the rest is ringing.
        for (from, to) in [(200.0, 1000.0), (1000.0, 2000.0), (2000.0, 4000.0), (4000.0, 8000.0), (8000.0, 15000.0)] {
            for part in [0..480, 480..3840] {
                let with = db(&mended[part.clone()], &fine[part.clone()], from, to);
                assert!(with.abs() < 1.5, "{from}-{to} Hz, steps {part:?}: {with:+.1} dB");
            }
        }
        // Flat modes carry as much energy at wrong pitches, so the bands cannot tell the coarse grid alone: how far the
        // two sounds are one over the first 5 ms can.
        let alike = |a: &[f64]| {
            let (a, b) = (&a[..480 + 288], &fine[..480 + 288]);
            crate::dot(a, b) / (crate::dot(a, a) * crate::dot(b, b)).sqrt()
        };
        let (with, without) = (alike(&mended), alike(&bare));
        println!("alike over the first 5 ms: the coarse grid alone {without:.3}, with its short waves {with:.3}");
        assert!(with > without && 1.0 - with < 0.5 * (1.0 - without), "the short waves must bring the sound nearer: {without:.3} to {with:.3}");
    }

    #[test]
    fn each_mode_rings_at_its_frequency_and_falls_at_its_loss() {
        let (stiffness, loss, rate) = (3.0e8_f64, 40.0_f64, 48_000.0_f64);
        let k = 1.0 / rate;
        let omega = stiffness.sqrt();
        let stepped = (2.0 - 2.0 * (omega * k).cos() * (1.0 - (loss * k).powi(2)).sqrt()) / (k * k);
        let mut ins = Instrument::with_gas(rate, standard_gas()).unwrap();
        ins.add(Body::oscillators("one", &[stepped], &[loss]));
        ins.bodies[0].w[0] = 1.0;
        ins.bodies[0].wp[0] = (-loss * -k).exp() * (omega * -k).cos();
        let mut worst = 0.0_f64;
        for i in 1..2400 {
            ins.step(&mut []);
            let t = i as f64 * k;
            worst = worst.max((ins.bodies[0].w[0] - (-loss * t).exp() * (omega * t).cos()).abs());
        }
        assert!(worst < 1e-3, "the oscillator is off by {worst:e}");
    }

    #[test]
    fn a_modes_two_gains_are_the_sum_over_its_paths() {
        let shapes = Shapes { plate: Body::point("p", 1.0), omega: vec![2.0 * PI * 5000.0], phi: vec![vec![0.7, -1.3, 0.4]], flat: vec![], mass: vec![] };
        let paths = [(0, 0.5, 2.91e-3), (1, 0.4, 3.02e-3), (2, 0.45, 3.13e-3)];
        let k = 1.0 / 48_000.0;
        let (steps, gains) = shapes.heard(&paths, k);
        assert_eq!(steps, (2.91e-3_f64 / k).floor() as usize);
        let omega = shapes.omega[0];
        let q = |t: f64| (omega * t + 0.3).cos();
        for i in 0..50 {
            let t = i as f64 * 1.37e-5 + 0.01;
            let direct: f64 = paths.iter().map(|&(n, g, d)| -g * shapes.phi[0][n] * omega * omega * q(t - d)).sum();
            let at = t - steps as f64 * k;
            let two = gains[0].acceleration * (q(at + k) - 2.0 * q(at) + q(at - k)) / (k * k) + gains[0].velocity * (q(at + k) - q(at - k)) / (2.0 * k);
            assert!((direct - two).abs() < 1e-6 * omega * omega, "{direct} against {two}");
        }
    }

    #[test]
    fn a_passing_wave_finds_no_places_to_push() {
        let mut modes = Body::oscillators("modes", &[1e8], &[10.0]);
        modes.radiates = true;
        let mut ins = Instrument::with_gas(48_000.0, standard_gas()).unwrap();
        let wave = crate::passing_wave::PlaneWave { samples: vec![1.0], rate: 48_000.0, starts: 0.0, reference: [0.0; 3], travels: [0.0, 0.0, 1.0] };
        modes.shapes = Some(Box::new(Shapes { plate: Body::point("p", 1.0), omega: vec![1e4], phi: vec![vec![1.0]], flat: vec![], mass: vec![] }));
        let at = ins.add(modes);
        assert!(ins.attach_passing_wave(wave, &[at]).unwrap_err().contains("made of modes"));
    }

    #[test]
    fn the_coarse_range_ends_where_its_modes_stay_flat() {
        let fine: Vec<f64> = (1..60).map(f64::from).collect();
        let mut coarse: Vec<f64> = fine.iter().map(|f| f * (1.0 - (f / 60.0).powi(2) * 0.4)).collect();
        coarse[3] *= 0.9; // one mode out of order
        let first = first_missing(&coarse, &fine);
        assert!(coarse[first] < FLAT * fine[first] && coarse[first - 1] >= FLAT * fine[first - 1], "{first}");
    }
}
