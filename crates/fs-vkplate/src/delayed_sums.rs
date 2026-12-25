//! What many small sources send to one place, each after its own time of flight.
//!
//! Every patch of a moving surface, every cell of a slipping fault, every element of a sonar array sends out now what
//! arrives later. The receiver keeps a ring of the sums still to come, and each source adds to a few neighbouring
//! steps of it (a fractional delay is an interpolation between steps).
//!
//! Written source by source, each addition reads and writes the ring at another place and waits for the one before.
//! Sorted by delay, the sources of one delay add up in four running sums that meet the ring once. The result is the
//! same sum in another order, so its last bits are others.

use std::collections::BTreeMap;

/// A source's share of two neighbouring steps: its body, its place there, the steps until the first, and the two weights.
pub(crate) type Path = (usize, usize, usize, f64, f64);

/// Four steps' weights of a source's acceleration, and of its velocity.
type Weights = [[f64; 4]; 2];

#[derive(Clone, Debug, Default)]
pub(crate) struct DelayedSums {
    /// Body, steps until the first of the four, and the end of the entries that belong to both.
    groups: Vec<(usize, usize, usize)>,
    sources: Vec<u32>,
    acceleration: Vec<[f64; 4]>,
    /// Empty when no path carries a velocity.
    velocity: Vec<[f64; 4]>,
}

impl DelayedSums {
    /// The sums that `acceleration` and `velocity` paths make; a path two steps after another of the same source joins it.
    pub(crate) fn new(acceleration: &[Path], velocity: &[Path]) -> DelayedSums {
        let mut sorted: BTreeMap<(usize, usize, usize), Weights> = BTreeMap::new();
        for (kind, paths) in [acceleration, velocity].into_iter().enumerate() {
            let mut last: Option<(usize, usize, usize)> = None;
            for &(body, source, ahead, lo, hi) in paths {
                let joins = last.is_some_and(|l| l == (body, source, ahead.wrapping_sub(2)));
                let first = if joins { ahead - 2 } else { ahead };
                let weights = &mut sorted.entry((body, first, source)).or_default()[kind];
                let at = ahead - first;
                weights[at] += lo;
                weights[at + 1] += hi;
                last = (!joins).then_some((body, source, ahead));
            }
        }
        let mut sums = DelayedSums::default();
        for (&(body, ahead, source), weights) in &sorted {
            if sums.groups.last().is_none_or(|g| (g.0, g.1) != (body, ahead)) { sums.groups.push((body, ahead, 0)); }
            sums.sources.push(u32::try_from(source).expect("a source's place fits 32 bits"));
            sums.acceleration.push(weights[0]);
            if !velocity.is_empty() { sums.velocity.push(weights[1]); }
            if let Some(group) = sums.groups.last_mut() { group.2 = sums.sources.len(); }
        }
        sums
    }

    /// The bodies that send anything, ascending.
    pub(crate) fn bodies(&self) -> impl Iterator<Item = usize> + '_ {
        self.groups.iter().enumerate().filter(|(k, g)| *k == 0 || self.groups[k - 1].0 != g.0).map(|(_, g)| g.0)
    }

    /// Whether velocities are read.
    pub(crate) fn hears_velocity(&self) -> bool { !self.velocity.is_empty() }

    /// Adds what the sources send at step `now` to `ring`, whose length is a power of two and longer than every delay.
    /// `moves(body)` gives that body's accelerations and velocities by place.
    pub(crate) fn send<'a>(&self, moves: impl Fn(usize) -> [&'a [f64]; 2], ring: &mut [f64], now: usize) {
        let mask = ring.len() - 1;
        let mut from = 0;
        for &(body, ahead, end) in &self.groups {
            let [accelerations, velocities] = moves(body);
            let mut sum = [0.0; 4];
            let mut add = |weights: &[[f64; 4]], values: &[f64]| {
                for (&source, weights) in self.sources[from..end].iter().zip(weights) {
                    let value = values[source as usize];
                    for (sum, weight) in sum.iter_mut().zip(weights) { *sum += weight * value; }
                }
            };
            add(&self.acceleration[from..end], accelerations);
            if self.hears_velocity() { add(&self.velocity[from..end], velocities); }
            for (step, sum) in sum.iter().enumerate() { ring[(now + ahead + step) & mask] += sum; }
            from = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DelayedSums, Path};

    /// What `paths` put into a ring one by one.
    fn one_by_one(paths: &[Path], values: &[Vec<f64>], ring: &mut [f64], now: usize) {
        let mask = ring.len() - 1;
        for &(body, source, ahead, lo, hi) in paths {
            ring[(now + ahead) & mask] += lo * values[body][source];
            ring[(now + ahead + 1) & mask] += hi * values[body][source];
        }
    }

    #[test]
    fn a_line_of_buoys_is_heard_at_its_steering_angle_only() {
        // Sixteen hydrophones a half wavelength apart (period 8 steps, so 4 steps of flight along the line) receive a plane
        // wave from the end of the line; delayed back by its own flight each, they add up sixteenfold, and undelayed they cancel.
        let period = 8.0;
        let heard = |steered: bool| {
            let paths: Vec<Path> = (0..16).map(|b| (0, b, if steered { 4 * (15 - b) } else { 0 }, 1.0, 0.0)).collect();
            let sums = DelayedSums::new(&paths, &[]);
            let mut ring = vec![0.0; 128];
            let mut loudest = 0.0_f64;
            for now in 0..400 {
                let level: Vec<f64> = (0..16).map(|b| (std::f64::consts::TAU * (now as f64 - 4.0 * b as f64) / period).cos()).collect();
                sums.send(|_| [&level, &[]], &mut ring, now);
                if now > 100 { loudest = loudest.max(ring[now & 127].abs()); }
                ring[now & 127] = 0.0;
            }
            loudest
        };
        assert!((heard(true) - 16.0).abs() < 1e-9, "{}", heard(true));
        assert!(heard(false) < 1e-9, "{}", heard(false));
    }

    #[test]
    fn sorted_paths_send_what_each_path_sends() {
        let mut seed = 7_u64;
        let mut any = |n: u64| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) % n };
        let mut acceleration = Vec::new();
        let mut velocity = Vec::new();
        for body in [0, 2] {
            for _echo in 0..2 {
                for source in 0..40 {
                    let ahead = any(23) as usize;
                    acceleration.push((body, source, ahead, any(100) as f64, any(90) as f64));
                    if any(4) > 0 { acceleration.push((body, source, ahead + 2, any(80) as f64, any(70) as f64)); }
                    if body == 2 && any(3) > 0 {
                        velocity.push((body, source, ahead, any(60) as f64, any(50) as f64));
                        velocity.push((body, source, ahead + 2, any(40) as f64, any(30) as f64));
                    }
                }
            }
        }
        let mut values = || -> Vec<Vec<f64>> { (0..3).map(|_| (0..40).map(|_| any(1000) as f64 - 500.0).collect()).collect() };
        let (moves, rates) = (values(), values());
        for (velocity, speeds) in [(&velocity[..], &[0, 2][..]), (&[][..], &[0, 2][..])] {
            let sums = DelayedSums::new(&acceleration, velocity);
            assert_eq!(sums.bodies().collect::<Vec<_>>(), speeds);
            assert_eq!(sums.hears_velocity(), !velocity.is_empty());
            let (mut ring, mut plain) = (vec![0.0; 32], vec![0.0; 32]);
            for now in [0, 5, 31, 1000] {
                sums.send(|body| [&moves[body], &rates[body]], &mut ring, now);
                one_by_one(&acceleration, &moves, &mut plain, now);
                one_by_one(velocity, &rates, &mut plain, now);
            }
            // Whole numbers: every order of additions gives the same bits.
            assert_eq!(ring, plain);
        }
    }
}
