//! Did a driven stick-slip contact start cleanly?
//!
//! A dry contact dragged along a taut line (a belt, a cable, a slender shaft)
//! sticks and lets go. Started well, it lets go once in every period of the
//! line. Started with too much or too little load for its acceleration it
//! chatters first. Each clean release sends a step of speed / station along
//! the line, and a firm support then feels its force fall by
//! 2 Z v / station, whatever the load. The history of that one force is
//! enough to count the releases, and to say how much of the start was lost.

/// The line between the contact and the support that feels it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    /// Fundamental frequency, Hz.
    pub hz: f64,
    /// Distance from contact to support, as a share of the length.
    pub station: f64,
    /// Characteristic impedance, kg/s.
    pub impedance: f64,
}

/// Seconds until one release per period holds, and seconds lost to others.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Chatter {
    pub wait: f64,
    pub lost: f64,
}

impl Chatter {
    /// One figure to rank starts by. A late clean start is a smaller fault
    /// than an early one that keeps slipping twice.
    pub fn cost(self) -> f64 {
        self.lost + 0.25 * self.wait
    }
}

/// A fall below this share of the kinematic one is no release.
const FULL: f64 = 0.275;
/// A second fall above this share of the first is a second release.
const SECOND: f64 = 0.45;
/// This many clean periods in a row count as settled.
const RUN: usize = 4;

/// Largest and second-largest sudden fall of the support force in each
/// period, over the fall of one clean release at that speed.
pub fn releases(force: &[f64], speed: &[f64], line: Line, rate: f64) -> Vec<[f64; 2]> {
    let width = ((0.0004 * rate).round() as usize).max(2);
    if force.len() <= width || force.len() != speed.len() {
        return Vec::new();
    }
    let period = rate / line.hz;
    let change: Vec<f64> = force.windows(width + 1).map(|w| w[width] - w[0]).collect();
    // The support may be read with either sign: releases are the sharp side.
    let sign = if change.iter().map(|d| d.powi(3)).sum::<f64>() < 0. {
        -1.
    } else {
        1.
    };
    (0..(change.len() as f64 / period) as usize)
        .map(|k| {
            let span = (k as f64 * period) as usize..((k + 1) as f64 * period) as usize;
            let mean = speed[span.clone()].iter().map(|v| v.abs()).sum::<f64>() / span.len() as f64;
            let whole = 2. * line.impedance * mean.max(0.01) / line.station;
            let part = &change[span];
            let mut at = 0;
            for (i, d) in part.iter().enumerate() {
                if sign * d > sign * part[at] {
                    at = i;
                }
            }
            let n = part.len() as f64;
            let second = part
                .iter()
                .enumerate()
                .filter(|(i, _)| {
                    let away = (*i as f64 - at as f64).abs();
                    away.min(n - away) >= 0.13 * n
                })
                .fold(0_f64, |most, (_, d)| most.max(sign * d));
            [sign * part[at] / whole, second / whole]
        })
        .collect()
}

/// Judge a start from the support force and the speed of the drive.
///
/// A second release is lost by its size. A period without any release is
/// lost whole, also after a good start: a contact that only slides drives
/// nothing. Slower parts of the draw count for less.
pub fn chatter(force: &[f64], speed: &[f64], line: Line, rate: f64) -> Chatter {
    if (force.len() as f64) * line.hz < 6. * rate {
        return Chatter::default();
    }
    let found = releases(force, speed, line, rate);
    let clean: Vec<bool> = found
        .iter()
        .map(|[first, second]| *first > FULL && *second < SECOND * first)
        .collect();
    let settled = clean
        .windows(RUN)
        .position(|w| w.iter().all(|&c| c))
        .unwrap_or(clean.len());
    let most = speed.iter().fold(1e-6_f64, |m, v| m.max(v.abs()));
    let period = rate / line.hz;
    let lost: f64 = found
        .iter()
        .enumerate()
        .map(|(k, [first, second])| {
            let span = (k as f64 * period) as usize..((k + 1) as f64 * period) as usize;
            let pace = speed[span.clone()].iter().sum::<f64>().abs() / span.len() as f64 / most;
            let share = if *first > FULL {
                (2. * second - 0.64 * first.max(0.15)).clamp(0., 1.)
            } else {
                1.
            };
            share * pace
        })
        .sum();
    Chatter {
        wait: settled as f64 / line.hz,
        lost: lost / line.hz,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 48_000.;
    // A brake pad dragged along a taut cable: 12 kg/s, a tenth of the way.
    const CABLE: Line = Line {
        hz: 60.,
        station: 0.1,
        impedance: 12.,
    };
    const SPEED: f64 = 0.2;

    /// Support force that climbs steadily and falls by each share of the
    /// kinematic step at its phase of the period.
    fn saw(falls: &[(f64, f64)]) -> Vec<f64> {
        let whole = 2. * CABLE.impedance * SPEED / CABLE.station;
        (0..24_000)
            .map(|i| {
                let phase = i as f64 / RATE * CABLE.hz;
                falls
                    .iter()
                    .map(|(at, share)| whole * share * (phase - at).rem_euclid(1.))
                    .sum()
            })
            .collect()
    }

    fn judge(force: &[f64]) -> Chatter {
        chatter(force, &vec![SPEED; force.len()], CABLE, RATE)
    }

    #[test]
    fn g0_one_release_per_period_drops_the_kinematic_force() {
        let force = saw(&[(0.3, 1.)]);
        for [first, second] in &releases(&force, &vec![SPEED; force.len()], CABLE, RATE)[2..] {
            assert!((first - 1.).abs() < 0.03 && *second < 0.05);
        }
        assert!(judge(&force).cost() < 0.01);
    }

    #[test]
    fn g3_the_sign_of_the_support_does_not_matter() {
        let force = saw(&[(0.3, 0.7), (0.8, 0.3)]);
        let other: Vec<f64> = force.iter().map(|f| -f).collect();
        assert_eq!(judge(&force), judge(&other));
    }

    #[test]
    fn g0_two_releases_per_period_are_chatter_until_they_stop() {
        let double = saw(&[(0.3, 0.5), (0.8, 0.5)]);
        let single = saw(&[(0.3, 1.)]);
        let never = judge(&double);
        assert!(never.lost > 0.05 && never.wait > 0.4);
        let turn = (9. * RATE / CABLE.hz) as usize;
        let mixed: Vec<f64> = (0..single.len())
            .map(|i| if i < turn { double[i] } else { single[i] })
            .collect();
        assert!((judge(&mixed).wait - 9. / CABLE.hz).abs() <= 1.01 / CABLE.hz);
    }

    #[test]
    fn g0_a_contact_that_only_slides_is_lost() {
        let single = saw(&[(0.3, 1.)]);
        let turn = (9. * RATE / CABLE.hz) as usize;
        let dead: Vec<f64> = (0..single.len()).map(|i| single[i.min(turn)]).collect();
        let found = judge(&dead);
        assert!(found.wait < 0.02 && (found.lost - 0.35).abs() < 2. / CABLE.hz);
        assert!(judge(&vec![0.; single.len()]).lost > 0.45);
    }
}
