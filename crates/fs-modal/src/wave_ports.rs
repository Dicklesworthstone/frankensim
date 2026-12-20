//! Wave ports on a flexible structure. For each mode apply the prewarped
//! bilinear map to s/(s² + c s + ω²). Use the *same signed* shape for force
//! and velocity. With F = Z (u - v), solve (Z⁻¹ + B) F = u - history.
//! Only the small constant inverse is dense. The hot step is O(N² + N modes).
//! Use the exact held-load time owner for externally prescribed force.

fn dot<const N: usize>(a: [f64; N], b: [f64; N]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

struct Mode<const N: usize> {
    shape: [f64; N],
    b: f64,
    a1: f64,
    a2: f64,
    s: f64,
    t: f64,
}

/// Prepared structure connected to N positive characteristic impedances.
pub struct ModalJunction<const N: usize> {
    modes: Vec<bank::Batch<N>>,
    inverse: [[f64; N]; N],
    history: [f64; N],
    mobility: [f64; N],
}

impl<const N: usize> ModalJunction<N> {
    /// Each row is angular frequency (rad/s), viscous rate (1/s), then N
    /// mass-normalized port participations. Pass summed impedances per port
    /// in N s/m and the integration rate in Hz.
    ///
    /// # Errors
    /// Rejects unresolved, unstable, nonfinite or incomplete inputs and
    /// nonrepresentable port pivots before exposing state.
    pub fn new(rows: &[f64], z: [f64; N], rate: f64) -> Result<Self, String> {
        if N == 0
            || rows.is_empty()
            || !rows.len().is_multiple_of(N + 2)
            || !rate.is_finite()
            || rate <= 0.
            || z.iter().any(|&x| !x.is_finite() || x <= 0.)
            || !rows.iter().all(|x| x.is_finite())
        {
            return Err("invalid modal port rows, rate or impedance".into());
        }
        let stride = N + 2;
        let modes: Vec<_> = rows
            .chunks_exact(stride)
            .map(|row| {
                let omega = row[0];
                let loss = row[1];
                let w = omega / rate;
                if w <= 0. || w >= std::f64::consts::PI || loss < 0. {
                    return Err("mode outside the passive resolved band");
                }
                let alpha = w.sin() * loss / (2. * omega);
                let mode = Mode::<N> {
                    shape: std::array::from_fn(|i| row[2 + i]),
                    b: if loss == 0. {
                        w.sin() / (2. * omega)
                    } else {
                        alpha / (loss * (1. + alpha))
                    },
                    a1: 2. * w.cos() / (1. + alpha),
                    a2: (alpha - 1.) / (alpha + 1.),
                    s: 0.,
                    t: 0.,
                };
                if !(mode.b > 0. && mode.b.is_finite() && mode.a2.is_finite()) {
                    return Err("unrepresentable modal admittance");
                }
                Ok(mode)
            })
            .collect::<Result<_, _>>()?;
        let mobility = z.map(f64::recip);
        let mut a = [[0.; N]; N];
        for i in 0..N {
            a[i][i] = mobility[i];
            for (j, value) in a[i].iter_mut().enumerate() {
                for m in &modes {
                    *value += m.b * m.shape[i] * m.shape[j];
                }
            }
        }
        // Eliminate one physical port at a time in declared order. Each
        // reduced system is a Schur complement of positive diagonal plus
        // nonnegative rank-one updates. Preserve both triangles and divide
        // before subtracting. Triangular solves have a different rounding
        // path which changes switching instants at friction contacts.
        let mut inverse = [[0.; N]; N];
        for (i, r) in inverse.iter_mut().enumerate() {
            r[i] = 1.;
        }
        for i in 0..N {
            let pivot = a[i][i];
            if !pivot.is_finite() || pivot <= 0. {
                return Err("unresolved modal port pivot".into());
            }
            for k in 0..N {
                a[i][k] /= pivot;
                inverse[i][k] /= pivot;
            }
            for j in 0..N {
                if j == i {
                    continue;
                }
                let w = a[j][i];
                for k in 0..N {
                    a[j][k] -= w * a[i][k];
                    inverse[j][k] -= w * inverse[i][k];
                }
            }
        }
        if !inverse.as_flattened().iter().all(|v| v.is_finite()) {
            return Err("unrepresentable condensed modal mobility".into());
        }
        Ok(Self {
            modes: bank::pack(modes),
            inverse,
            history: [0.; N],
            mobility,
        })
    }

    /// Supply the unloaded terminal velocities (twice each incident wave
    /// for a single line). Returns conjugate forces in N and velocities in m/s.
    #[inline]
    pub fn step(&mut self, incoming: [f64; N]) -> ([f64; N], [f64; N]) {
        let rhs = std::array::from_fn(|i| incoming[i] - self.history[i]);
        let force = self.inverse.map(|r| dot(r, rhs));
        let history = bank::step(&mut self.modes, force);
        self.history = history;
        let velocity = std::array::from_fn(|i| incoming[i] - self.mobility[i] * force[i]);
        (force, velocity)
    }
    /// Return to the quiescent state without refactorization.
    pub fn clear(&mut self) {
        self.history = [0.; N];
        bank::clear(&mut self.modes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_single_mount_matches_a_flexible_foundation() {
        let omega = 750.;
        let rate = 4000.;
        let z = 150.;
        let mut joint = ModalJunction::new(&[omega, 0., 0.5], [z], rate).unwrap();
        // Mass 4 kg. At the first step the history is zero, so the
        // prewarped free mobility is sin(ω dt)/(2 m ω).
        let y = (omega / rate).sin() / (8. * omega);
        let ([force], [speed]) = joint.step([0.3]);
        assert!((force - 0.3 / (z.recip() + y)).abs() < 1e-12);
        assert!((speed - y * force).abs() < 1e-15);
    }

    #[test]
    fn g3_three_machine_feet_exchange_power_reciprocally() {
        let rows = [314., 4., 1., -0.2, 0.5, 520., 9., 0.6, 0., -0.3];
        let mut a = ModalJunction::new(&rows, [25.; 3], 4000.).unwrap();
        let mut b = ModalJunction::new(&rows, [25.; 3], 4000.).unwrap();
        let mut transfer = 0.;
        for i in 0..1000 {
            let x = f64::from(i == 0);
            let (_, v) = a.step([x, 0., 0.]);
            let (_, w) = b.step([0., x, 0.]);
            assert!((v[1] - w[0]).abs() < 1e-14);
            transfer += v[1].abs();
        }
        assert!(transfer > 0.01);
        a.clear();
        assert_eq!(a.step([0.; 3]), ([0.; 3], [0.; 3]));
        assert!(ModalJunction::new(&rows, [25., 0., 25.], 4000.).is_err());
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod bank {
    use super::{Mode, dot};
    pub(super) type Batch<const N: usize> = Mode<N>;
    pub(super) fn pack<const N: usize>(modes: Vec<Mode<N>>) -> Vec<Batch<N>> {
        modes
    }
    #[inline]
    pub(super) fn step<const N: usize>(modes: &mut [Batch<N>], force: [f64; N]) -> [f64; N] {
        let mut history = [0.; N];
        for m in modes {
            let drive = m.b * dot(force, m.shape);
            let speed = drive + m.s;
            m.s = m.a1 * speed + m.t;
            m.t = m.a2 * speed - drive;
            for (h, c) in history.iter_mut().zip(m.shape) {
                *h += c * m.s;
            }
        }
        history
    }
    pub(super) fn clear<const N: usize>(modes: &mut [Batch<N>]) {
        for m in modes {
            m.s = 0.;
            m.t = 0.;
        }
    }
}

// Each lane carries a neighbouring mode. Keep the eight terms in each
// dot product in order. Transpose pairs of ports before summing history
// so that both ports also see every mode in the original scalar order.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod bank {
    use super::Mode;
    use core::arch::wasm32::{
        f64x2, f64x2_add as add, f64x2_mul as mul, f64x2_splat as splat, f64x2_sub as sub,
        i64x2_shuffle, v128,
    };
    pub(super) struct Batch<const N: usize> {
        shape: [v128; N],
        b: v128,
        a1: v128,
        a2: v128,
        s: v128,
        t: v128,
    }

    pub(super) fn pack<const N: usize>(mut modes: Vec<Mode<N>>) -> Vec<Batch<N>> {
        if modes.len() % 2 != 0 {
            modes.push(Mode {
                shape: [0.; N],
                b: 0.,
                a1: 0.,
                a2: 0.,
                s: 0.,
                t: 0.,
            });
        }
        let (pairs, _) = modes.as_chunks::<2>();
        pairs
            .iter()
            .map(|p| Batch {
                shape: std::array::from_fn(|i| f64x2(p[0].shape[i], p[1].shape[i])),
                b: f64x2(p[0].b, p[1].b),
                a1: f64x2(p[0].a1, p[1].a1),
                a2: f64x2(p[0].a2, p[1].a2),
                t: f64x2(p[0].t, p[1].t),
                s: f64x2(p[0].s, p[1].s),
            })
            .collect()
    }
    #[inline]
    pub(super) fn step<const N: usize>(modes: &mut [Batch<N>], force: [f64; N]) -> [f64; N] {
        let mut sum = [splat(0.); N];
        let mut last = 0.;
        let f = force.map(|x| splat(x));
        for m in modes {
            let mut d = mul(m.shape[0], f[0]);
            for (&shape, &force) in m.shape.iter().zip(&f).skip(1) {
                d = add(d, mul(shape, force));
            }
            let drive = mul(m.b, d);
            let speed = add(drive, m.s);
            m.s = add(mul(m.a1, speed), m.t);
            m.t = sub(mul(m.a2, speed), drive);
            let (pairs, rest) = m.shape.as_chunks::<2>();
            for (h, p) in sum.iter_mut().zip(pairs) {
                let a = mul(p[0], m.s);
                let b = mul(p[1], m.s);
                *h = add(
                    add(*h, i64x2_shuffle::<0, 2>(a, b)),
                    i64x2_shuffle::<1, 3>(a, b),
                );
            }
            if let Some(&p) = rest.first() {
                let v = mul(p, m.s);
                last += core::arch::wasm32::f64x2_extract_lane::<0>(v);
                last += core::arch::wasm32::f64x2_extract_lane::<1>(v);
            }
        }
        std::array::from_fn(|i| {
            if N % 2 != 0 && i == N - 1 {
                last
            } else if i % 2 == 0 {
                core::arch::wasm32::f64x2_extract_lane::<0>(sum[i / 2])
            } else {
                core::arch::wasm32::f64x2_extract_lane::<1>(sum[i / 2])
            }
        })
    }
    pub(super) fn clear<const N: usize>(modes: &mut [Batch<N>]) {
        for m in modes {
            m.s = splat(0.);
            m.t = splat(0.);
        }
    }
}
