//! Streaming reflections for a compact radiator in a rectangular cavity.
//! Direct pressures include propagation to each receiver. The reflected
//! field approximates the outgoing monopole strength by the spatial mean
//! of r p over those receivers. Useful for early echoes of a machine,
//! a wall-mounted alarm or a sonar projector in a calibration tank.
//! The approximation requires similar direct arrival times and weak
//! directivity. There is no feedback into the radiator.

use super::lattice::{cell_hits, coordinate};

/// All positions in metres. Receiver offsets are relative to the source.
/// A source on a face radiates into the interior half-space. Its direct
/// pressures already account for the baffle on that face.
pub struct CompactSource<const N: usize> {
    pub size_m: [f64; 3],
    pub source_m: [f64; 3],
    pub offsets_m: [[f64; 3]; N],
    pub speed_m_s: f64,
}

struct Path {
    channel: usize,
    delay: usize,
    gain: f64,
}

/// Fixed-storage, nearest-sample image paths in deterministic cell order.
pub struct Reflections<const N: usize> {
    direct_m: [f64; N],
    paths: Vec<Path>,
    history: Vec<f64>,
    at: usize,
    max_block: usize,
}

fn distance([x, y, z]: [f64; 3]) -> f64 {
    x.hypot(y).hypot(z)
}

impl<const N: usize> CompactSource<N> {
    /// The reflection law receives the near and far wall hit counts
    /// for x, y and z and returns a signed pressure ratio. The order
    /// and history budget limit work and memory before streaming begins.
    pub fn prepare(
        &self,
        rate_hz: f64,
        order: u8,
        max_block: usize,
        max_delay: usize,
        reflection: impl Fn([[u32; 2]; 3]) -> f64,
    ) -> Option<Reflections<N>> {
        if N == 0
            || order > 16
            || max_block == 0
            || ![rate_hz, self.speed_m_s]
                .iter()
                .all(|x| x.is_finite() && *x > 0.)
        {
            return None;
        }
        let mut bounds = [(-i32::from(order), i32::from(order)); 3];
        for (axis, (lo, hi)) in bounds.iter_mut().enumerate() {
            let (length, source) = (self.size_m[axis], self.source_m[axis]);
            let inside = |x| (0.0..=length).contains(&x);
            if !(length > 0. && length.is_finite() && inside(source))
                || !self.offsets_m.iter().all(|v| inside(source + v[axis]))
            {
                return None;
            }
            // Suppress coincident images of a baffled source exactly once.
            if source == 0. {
                *lo = 0;
            } else if source == length {
                *hi = 0;
            }
        }
        let direct_m = self.offsets_m.map(distance);
        if !direct_m.iter().all(|r| r.is_finite() && *r > 0.) {
            return None;
        }
        let mut paths = Vec::new();
        let mut longest = 0;
        for i in bounds[0].0..=bounds[0].1 {
            for j in bounds[1].0..=bounds[1].1 {
                for k in bounds[2].0..=bounds[2].1 {
                    if !(1..=i32::from(order)).contains(&(i.abs() + j.abs() + k.abs())) {
                        continue;
                    }
                    let cell = [i, j, k];
                    let ratio = reflection(cell.map(cell_hits));
                    if !(-1.0..=1.0).contains(&ratio) {
                        return None;
                    }
                    if ratio == 0. {
                        continue;
                    }
                    for (channel, offset) in self.offsets_m.iter().enumerate() {
                        let r = distance(std::array::from_fn(|axis| {
                            let s = self.source_m[axis];
                            coordinate(cell[axis], self.size_m[axis], s + offset[axis]) - s
                        }));
                        let delay = ((r - direct_m[channel]) * rate_hz / self.speed_m_s).round();
                        let gain = ratio / r;
                        if !(delay >= 0. && delay <= max_delay as f64 && gain.is_finite()) {
                            return None;
                        }
                        let delay = delay as usize;
                        longest = longest.max(delay);
                        paths.push(Path {
                            channel,
                            delay,
                            gain,
                        });
                    }
                }
            }
        }
        let len = longest.checked_add(max_block)?;
        let mut history = Vec::new();
        history.try_reserve_exact(len).ok()?;
        history.resize(len, 0.);
        Some(Reflections {
            direct_m,
            paths,
            history,
            at: 0,
            max_block,
        })
    }
}

impl<const N: usize> Reflections<N> {
    /// Time to flush the last sample, including its arrival frame.
    pub fn tail_frames(&self) -> usize {
        self.history.len() - self.max_block + 1
    }

    /// Start an independent run without carrying reflected pressure over.
    pub fn clear(&mut self) {
        self.history.fill(0.);
        self.at = 0;
    }

    /// Add reflections to a block of direct pressure samples in pascals.
    /// An oversized block is refused before updating pressure or history.
    pub fn receive(&mut self, pressure: &mut [[f64; N]]) -> bool {
        if pressure.len() > self.max_block {
            return false;
        }
        let len = self.history.len();
        let start = self.at;
        for p in pressure.iter() {
            self.history[self.at] = p
                .iter()
                .zip(&self.direct_m)
                .map(|(p, r)| p * r)
                .sum::<f64>()
                / N as f64;
            self.at += 1;
            if self.at == len {
                self.at = 0;
            }
        }
        // History holds the longest flight plus the entire new block.
        // Split each read at most once to keep consecutive samples adjacent.
        for &Path {
            channel,
            delay,
            gain,
        } in &self.paths
        {
            let read = if start >= delay {
                start - delay
            } else {
                start + len - delay
            };
            let (a, b) = pressure.split_at_mut((len - read).min(pressure.len()));
            for (p, &sample) in a.iter_mut().zip(&self.history[read..]) {
                p[channel] += gain * sample;
            }
            for (p, &sample) in b.iter_mut().zip(&self.history) {
                p[channel] += gain * sample;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::CompactSource;

    #[test]
    fn g1_tank_impulse_uses_excess_distance_and_only_one_baffle_image() {
        // Wall-mounted projector at x=1, hydrophone at x=2. Path via
        // x=5 is 7 m, so the echo trails the direct pulse by 6 m / c.
        let tank = CompactSource {
            size_m: [5., 2., 2.],
            source_m: [1., 1., 0.],
            offsets_m: [[1., 0., 0.]],
            speed_m_s: 1500.,
        };
        let walls = |[x, _, z]: [[u32; 2]; 3]| {
            if x[1] == 1 { -0.5 } else { f64::from(z[0]) }
        };
        assert!(tank.prepare(3000., 1, 5, 11, walls).is_none());
        let mut tank = tank.prepare(3000., 1, 5, 12, walls).unwrap();
        assert_eq!(tank.tail_frames(), 13);
        let mut signal = [[0.]; 60];
        signal[0][0] = 1.;
        signal[34][0] = 0.5;
        let mut expected = signal;
        expected[12][0] = -0.5 / 7.;
        expected[46][0] = -0.25 / 7.;
        assert!(!tank.receive(&mut signal));
        for block in signal.chunks_mut(5) {
            assert!(tank.receive(block));
        }
        assert_eq!(signal, expected);
        assert!(tank.receive(&mut [[1.]]));
        tank.clear();
        let mut silent = [[0.]; 15];
        for block in silent.chunks_mut(3) {
            assert!(tank.receive(block));
        }
        assert_eq!(silent, [[0.]; 15]);
    }
}
