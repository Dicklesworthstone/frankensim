//! Tangential and normal bridge ports of the Concert shell. The bridge is solved implicitly
//! with the two spans at each notch. Accumulating only next-step history in the
//! hot loop lets us recover all eight velocities from force balance.
use super::RATE;
pub type Ports = [f64; 8];
type Matrix = [Ports; 8];
fn dot(a: Ports, b: Ports) -> f64 {
    a[0] * b[0]
        + a[1] * b[1]
        + a[2] * b[2]
        + a[3] * b[3]
        + a[4] * b[4]
        + a[5] * b[5]
        + a[6] * b[6]
        + a[7] * b[7]
}

struct Mode {
    shape: Ports,
    b: f64,
    a1: f64,
    a2: f64,
    s: f64,
    t: f64,
}

pub struct Shell {
    modes: Vec<bank::Batch>,
    inverse: Matrix,
    history: Ports,
    mobility: Ports,
}

impl Shell {
    pub fn new(rows: &[f64], z: Ports) -> Self {
        let modes: Vec<_> = rows
            .as_chunks::<10>()
            .0
            .iter()
            .map(|row| {
                let omega = row[0];
                let loss = row[1];
                let w = omega / RATE;
                let alpha = w.sin() * loss / (2. * omega);
                Mode {
                    shape: row[2..].try_into().unwrap(),
                    b: alpha / (loss * (1. + alpha)),
                    a1: 2. * w.cos() / (1. + alpha),
                    a2: (alpha - 1.) / (alpha + 1.),
                    s: 0.,
                    t: 0.,
                }
            })
            .collect();
        // Solve (diag(1/2Z) + sum b p pᵀ) f = incoming - history.
        // Symmetric positive definite, so no row pivot is needed.
        let mobility = z.map(|x| 0.5 / x);
        let mut a = [[0.; 8]; 8];
        let mut inverse = [[0.; 8]; 8];
        for i in 0..8 {
            a[i][i] = mobility[i];
            inverse[i][i] = 1.;
            for (j, value) in a[i].iter_mut().enumerate() {
                for m in &modes {
                    *value += m.b * m.shape[i] * m.shape[j];
                }
            }
        }
        for i in 0..8 {
            let pivot = a[i][i];
            for k in 0..8 {
                a[i][k] /= pivot;
                inverse[i][k] /= pivot;
            }
            for j in 0..8 {
                if j == i {
                    continue;
                }
                let w = a[j][i];
                for k in 0..8 {
                    a[j][k] -= w * a[i][k];
                    inverse[j][k] -= w * inverse[i][k];
                }
            }
        }
        Self {
            modes: bank::pack(modes),
            inverse,
            history: [0.; 8],
            mobility,
        }
    }

    #[inline]
    pub fn step(&mut self, incoming: Ports) -> (Ports, Ports) {
        let rhs = std::array::from_fn(|i| incoming[i] - self.history[i]);
        let force = self.inverse.map(|r| dot(r, rhs));
        let history = bank::step(&mut self.modes, force);
        self.history = history;
        let velocity = std::array::from_fn(|i| incoming[i] - self.mobility[i] * force[i]);
        (force, velocity)
    }
    pub fn clear(&mut self) {
        self.history = [0.; 8];
        bank::clear(&mut self.modes);
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod bank {
    use super::{Mode, Ports, dot};
    pub(super) type Batch = Mode;
    pub(super) fn pack(modes: Vec<Mode>) -> Vec<Batch> {
        modes
    }
    #[inline]
    pub(super) fn step(modes: &mut [Batch], force: Ports) -> Ports {
        let mut history = [0.; 8];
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
    pub(super) fn clear(modes: &mut [Batch]) {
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
    use super::{Mode, Ports};
    use core::arch::wasm32::{
        f64x2, f64x2_add as add, f64x2_mul as mul, f64x2_splat as splat, f64x2_sub as sub,
        i64x2_shuffle, v128,
    };
    pub(super) struct Batch {
        shape: [v128; 8],
        b: v128,
        a1: v128,
        a2: v128,
        s: v128,
        t: v128,
    }

    pub(super) fn pack(modes: Vec<Mode>) -> Vec<Batch> {
        let (pairs, tail) = modes.as_chunks::<2>();
        assert!(tail.is_empty());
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
    pub(super) fn step(modes: &mut [Batch], force: Ports) -> Ports {
        let mut sum = [splat(0.); 4];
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
            for (h, p) in sum.iter_mut().zip(m.shape.as_chunks::<2>().0) {
                let a = mul(p[0], m.s);
                let b = mul(p[1], m.s);
                *h = add(
                    add(*h, i64x2_shuffle::<0, 2>(a, b)),
                    i64x2_shuffle::<1, 3>(a, b),
                );
            }
        }
        std::array::from_fn(|i| {
            if i % 2 == 0 {
                core::arch::wasm32::f64x2_extract_lane::<0>(sum[i / 2])
            } else {
                core::arch::wasm32::f64x2_extract_lane::<1>(sum[i / 2])
            }
        })
    }
    pub(super) fn clear(modes: &mut [Batch]) {
        for m in modes {
            m.s = splat(0.);
            m.t = splat(0.);
        }
    }
}
