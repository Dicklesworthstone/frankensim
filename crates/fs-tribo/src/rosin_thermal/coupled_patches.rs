//! Direct sliding solve for two patches with unequal self-mobilities,
//! or two such pairs linked by a compliant backing. Examples include
//! a coated tape drive, a twin rail guide and a split friction clutch.
//! The fitted friction curve applies only to the documented resin.
use super::{GRID, Law, Layer, Rosin};
use std::sync::Arc;

/// Independent diffusion history per patch. Clones share the immutable
/// material table and time step, never their temperatures or slip branches.
#[derive(Clone)]
pub struct ResolvedFilm {
    state: Rosin,
    law: Arc<Law>,
    max_rise: f64,
}

impl ResolvedFilm {
    /// Calibrate for a fixed sample rate in Hz and a pair of half spaces.
    #[must_use]
    pub fn prepare(rate: f64, layer: Layer) -> Option<Self> {
        Some(Self {
            state: Rosin::new(),
            law: Arc::new(Law::calibrate(rate, layer, true)?),
            max_rise: layer.equilibrium(5.),
        })
    }

    /// Temperature above ambient (K).
    #[must_use]
    pub fn temperature_rise(&self) -> f64 {
        self.state.rise
    }

    /// True on the sliding branch of the most recent accepted solve.
    #[must_use]
    pub fn is_sliding(&self) -> bool {
        self.state.sliding
    }

    fn strength(&self) -> f64 {
        let x = (self.state.rise * GRID as f64 / self.max_rise).min(GRID as f64);
        self.law.strength_at(x)
    }
}

/// Free relative velocities and reciprocal tangential mobility matrix.
#[derive(Clone, Copy, Debug)]
pub struct PairedMobility {
    /// Relative velocities before friction, m/s.
    pub free: [f64; 2],
    /// Diagonal mobilities in (m/s)/N.
    pub diagonal: [f64; 2],
    /// Mutual mobility in (m/s)/N.
    pub cross: f64,
}

/// Signed traction forces (N) and slips (m/s), ordered by patch.
pub type PairResponse = ([f64; 2], [f64; 2]);

fn contact(delta: f64, load: f64, z: f64, sliding: &mut bool) -> (f64, f64) {
    if load == 0. {
        *sliding = false;
        return (0., delta);
    }
    let slip = Rosin::root(sliding, delta, 0.5 * load / (2. * z), 16, 1e-12, |x| {
        x.powf(-0.4)
    });
    (2. * z * (delta - slip), slip)
}

// Never change a branch or temperature if another patch refused the step.
fn commit<const P: usize>(
    films: [&mut ResolvedFilm; P],
    loads: [f64; P],
    force: [f64; P],
    slip: [f64; P],
    branch: [bool; P],
) -> Result<(), &'static str> {
    let mut pending = [(0., 0.); P];
    for i in 0..P {
        let film = &films[i];
        if film.law.rate != films[0].law.rate {
            return Err("inconsistent contact clocks");
        }
        let power = force[i] * slip[i];
        if !power.is_finite() || power < -1e-13 {
            return Err("sliding contact produced non-passive work");
        }
        let (rise, turnover) = film
            .state
            .thermal_step(&film.law, loads[i], force[i], slip[i], 0.);
        if !rise.is_finite() || rise < 0. || !turnover.is_finite() {
            return Err("sliding contact temperature is unresolved");
        }
        pending[i] = (rise, turnover);
    }
    for (i, film) in films.into_iter().enumerate() {
        film.state.sliding = branch[i];
        film.state.accept(&film.law, loads[i], pending[i]);
    }
    Ok(())
}

impl PairedMobility {
    fn validate(&self, loads: [f64; 2]) -> Result<(), &'static str> {
        if !self.cross.is_finite()
            || self.diagonal.iter().any(|&y| !y.is_finite() || y <= 0.)
            || self.free.iter().any(|v| !v.is_finite())
            || loads.iter().any(|&f| !f.is_finite() || f < 0.)
        {
            return Err("invalid sliding contact inputs");
        }
        Ok(())
    }

    /// Resolve both constraints, then commit heat and slip history. Loads
    /// are compressive forces in N. A lifted patch contributes zero traction
    /// while remaining free to move in response to the other patch.
    ///
    /// # Errors
    /// Refuses invalid data, non-positive mobilities and unbalanced steps.
    pub fn solve(
        self,
        loads: [f64; 2],
        films: &mut [ResolvedFilm; 2],
    ) -> Result<PairResponse, &'static str> {
        self.validate(loads)?;
        let Self {
            free,
            diagonal: mobility,
            cross,
        } = self;
        let ratio = [cross / mobility[1], cross / mobility[0]];
        let effective = [
            mobility[0] - ratio[0] * cross,
            mobility[1] - ratio[1] * cross,
        ];
        if effective.iter().any(|&x| !x.is_normal() || x <= 0.) {
            return Err("non-positive sliding mobility");
        }
        let mut branch = films.each_ref().map(ResolvedFilm::is_sliding);
        let bound = std::array::from_fn::<_, 2, _>(|i| {
            if loads[i] == 0. {
                0.
            } else {
                loads[i] * films[i].strength()
            }
        });
        if bound.iter().any(|x| !x.is_finite()) {
            return Err("non-finite sliding force limit");
        }
        let mut force = [0.; 2];
        let mut slip = [0.; 2];
        let lifted = loads.contains(&0.);
        for _ in 0..if lifted { 1 } else { 2048 } {
            if lifted {
                for i in 0..2 {
                    (force[i], slip[i]) =
                        contact(free[i], bound[i], 0.5 / mobility[i], &mut branch[i]);
                }
                for i in 0..2 {
                    if loads[i] == 0. {
                        slip[i] -= cross * force[1 - i];
                    }
                }
            } else {
                // Eliminate the other force at fixed neighbouring slip. Iterating
                // on the forces can oscillate at the stick/slide turning point.
                for i in 0..2 {
                    (force[i], slip[i]) = contact(
                        free[i] - ratio[i] * (free[1 - i] - slip[1 - i]),
                        bound[i],
                        0.5 / effective[i],
                        &mut branch[i],
                    );
                }
            }
            if (0..2).all(|i| {
                (free[i] - slip[i] - mobility[i] * force[i] - cross * force[1 - i]).abs() < 1e-10
            }) {
                let [a, b] = films;
                commit([a, b], loads, force, slip, branch)?;
                return Ok((force, slip));
            }
        }
        Err("two-patch sliding residual exceeds 1e-10 m/s")
    }
}

// Corresponding patches on the two substrates share a mutual mobility.
// First solve the two parity blocks, then restore any unequal diagonals
// by rank-one updates. A negative update must leave a passive system.
fn inverse_mobility(ports: [PairedMobility; 2], link: f64) -> Option<[[f64; 4]; 4]> {
    let mut inverse = [[0.; 4]; 4];
    for sign in [1., -1.] {
        let [a, b] = ports.map(|p| p.diagonal[0] + sign * p.cross);
        let det = a * b - link * link;
        if !det.is_normal() || a <= 0. || b <= 0. || det <= 0. {
            return None;
        }
        let block = [[b, -link], [-link, a]];
        for (i, row) in inverse.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                let parity = if i % 2 == j % 2 { 1. } else { sign };
                *value += 0.5 * parity * block[i / 2][j / 2] / det;
            }
        }
    }
    for (k, port) in ports.iter().enumerate() {
        let difference = port.diagonal[1] - port.diagonal[0];
        if difference != 0. {
            let row = inverse[2 * k + 1];
            let denominator = 1. + difference * row[2 * k + 1];
            if !denominator.is_normal() || denominator <= 0. {
                return None;
            }
            let gain = difference / denominator;
            for i in 0..4 {
                for j in 0..4 {
                    inverse[i][j] -= gain * row[i] * row[j];
                }
            }
        }
    }
    Some(inverse)
}

/// Two pairs connected across corresponding patches by `link` in (m/s)/N.
/// Each contact receives its own normal load in N and thermal history.
///
/// # Errors
/// Refuses invalid data, indefinite parity blocks, active heat sources
/// and steps with a residual velocity of 1e-10 m/s or greater.
pub fn linked_pairs(
    ports: [PairedMobility; 2],
    loads: [[f64; 2]; 2],
    link: f64,
    films: [&mut [ResolvedFilm; 2]; 2],
) -> Result<[PairResponse; 2], &'static str> {
    for i in 0..2 {
        ports[i].validate(loads[i])?;
    }
    let inverse = inverse_mobility(ports, link).ok_or("unresolved linked sliding mobility")?;
    let mut branch = std::array::from_fn(|i| films[i / 2][i % 2].is_sliding());
    let bound =
        std::array::from_fn::<_, 4, _>(|i| loads[i / 2][i % 2] * films[i / 2][i % 2].strength());
    if bound.iter().any(|x| !x.is_finite()) {
        return Err("non-finite linked sliding force limit");
    }
    let free = std::array::from_fn::<_, 4, _>(|i| ports[i / 2].free[i % 2]);
    let mut slip = [0.; 4];
    let mut f = [0.; 4];
    for _ in 0..2048 {
        // F = inverse * (free - slip). Eliminate the other three
        // forces at fixed neighbouring slip.
        for i in 0..4 {
            let z = inverse[i][i];
            let mut delta = free[i];
            for j in 0..4 {
                if j != i {
                    delta += inverse[i][j] / z * (free[j] - slip[j]);
                }
            }
            (f[i], slip[i]) = contact(delta, bound[i], 0.5 * z, &mut branch[i]);
        }
        if (0..4).all(|i| {
            let p = ports[i / 2];
            (free[i] - slip[i] - p.diagonal[i % 2] * f[i] - p.cross * f[i ^ 1] - link * f[i ^ 2])
                .abs()
                < 1e-10
        }) {
            let [[a, b], [c, d]] = films;
            commit(
                [a, b, c, d],
                [loads[0][0], loads[0][1], loads[1][0], loads[1][1]],
                f,
                slip,
                branch,
            )?;
            return Ok([
                ([f[0], f[1]], [slip[0], slip[1]]),
                ([f[2], f[3]], [slip[2], slip[3]]),
            ]);
        }
    }
    Err("four-patch sliding residual exceeds 1e-10 m/s")
}

#[cfg(test)]
mod tests {
    use super::super::steady;
    use super::*;

    fn heat(patch: &mut ResolvedFilm, load: f64, force: f64, slip: f64) {
        let pending = patch.state.thermal_step(&patch.law, load, force, slip, 0.);
        patch.state.accept(&patch.law, load, pending);
    }

    #[test]
    fn g1_unequal_rail_shoes_resolve_static_reactions_and_lift() {
        // The guide moves at v = Y [0.1, -0.2] N. Both shoes stick,
        // then the first lifts and the second closes on its own.
        let drive = PairedMobility {
            free: [0.01, -0.19],
            diagonal: [0.3, 1.],
            cross: 0.1,
        };
        let patch = ResolvedFilm::prepare(48_000., Layer::reference()).unwrap();
        let mut pair = [patch.clone(), patch];
        let ([f, g], slip) = drive.solve([1.; 2], &mut pair).unwrap();
        assert!((f - 0.1).abs() < 1e-14 && (g + 0.2).abs() < 1e-14);
        assert_eq!(slip, [0.; 2]);
        let ([f, g], [u, v]) = drive.solve([0., 1.], &mut pair).unwrap();
        assert_eq!([f, g, v], [0., -0.19, 0.]);
        assert!((u - 0.029).abs() < 1e-14);
        assert!(pair.iter().all(|film| film.temperature_rise() == 0.));
        pair[1] = ResolvedFilm::prepare(96_000., Layer::reference()).unwrap();
        assert!(drive.solve([1.; 2], &mut pair).is_err());
        assert!(pair.iter().all(|film| film.temperature_rise() == 0.));
    }

    #[test]
    fn g0_failed_link_preserves_all_four_diffusion_histories() {
        let port = PairedMobility {
            free: [1., -1.],
            diagonal: [0.35, 0.4],
            cross: 0.05,
        };
        let patch = ResolvedFilm::prepare(96_000., Layer::reference()).unwrap();
        let mut pair = [patch.clone(), patch];
        let mut other = pair.clone();
        linked_pairs([port; 2], [[0.2; 2]; 2], 0.08, [&mut pair, &mut other]).unwrap();
        let before = [pair.clone(), other.clone()];
        for link in [0.55, f64::NAN] {
            assert!(linked_pairs([port; 2], [[0.; 2]; 2], link, [&mut pair, &mut other]).is_err());
        }
        for (a, b) in pair.iter().chain(&other).zip(before.iter().flatten()) {
            assert!(b.is_sliding() && b.temperature_rise() > 0.);
            assert_eq!(
                a.temperature_rise().to_bits(),
                b.temperature_rise().to_bits()
            );
            assert_eq!(a.is_sliding(), b.is_sliding());
            assert_eq!(a.state.film, b.state.film);
        }
    }

    #[test]
    fn g3_higher_effusivity_cools_both_during_and_after_sliding() {
        for rate in [48_000., 96_000.] {
            let mut layer = Layer::reference();
            let mut a = ResolvedFilm::prepare(rate, layer).unwrap();
            layer.effusivity[0] *= 2.;
            let mut b = ResolvedFilm::prepare(rate, layer).unwrap();
            for n in 0..480 {
                let load = if n < 240 { 1. } else { 0. };
                for film in [&mut a, &mut b] {
                    heat(film, load, 0.2 * load, 0.1);
                }
                assert!(b.temperature_rise() > 0. && b.temperature_rise() < a.temperature_rise());
            }
        }
    }

    #[test]
    fn g1_diffusion_reaches_sliding_equilibrium_then_cools() {
        for rate in [48_000., 96_000.] {
            // The stationary half-space carries no steady flux. Isolate
            // the moving sink first and restore both sinks for cooling.
            let mut layer = Layer::reference();
            layer.effusivity[0] = 0.;
            let mut r = ResolvedFilm::prepare(rate, layer).unwrap();
            let cold = r.strength();
            for _ in 0..2400 {
                heat(&mut r, 1., steady(0.3), 0.3);
            }
            assert!((r.temperature_rise() / layer.equilibrium(0.3) - 1.).abs() < 0.01);
            assert!(r.strength() < cold);
            let mut r = ResolvedFilm::prepare(rate, Layer::reference()).unwrap();
            for _ in 0..500 {
                heat(&mut r, 1., steady(0.3), 0.3);
            }
            let hot = r.temperature_rise();
            for _ in 0..48000 {
                let previous = r.temperature_rise();
                heat(&mut r, 0., 0., 0.);
                assert!(r.temperature_rise() < previous);
            }
            assert!(r.temperature_rise() > 0. && r.temperature_rise() < hot / 10.);
        }
    }

    #[test]
    fn g0_contact_power_balance() {
        let mut sliding = false;
        for i in (-500..500).chain((-500..500).rev()) {
            let (z, normal) = (0.67, 1.4);
            let delta = i as f64 * 0.01;
            let (f, slip) = contact(delta, normal, z, &mut sliding);
            assert!(slip * f >= 0.);
            assert!((f - 2. * z * (delta - slip)).abs() < 1e-10);
            if slip != 0. {
                assert!((f.abs() - normal * 0.5 * (slip.abs() + 0.27).powf(-0.4)).abs() < 1e-8);
            }
        }
    }
}
