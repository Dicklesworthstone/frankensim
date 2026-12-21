//! Independent pairs of transverse modes, with a collocated point force
//! and displacement, one support reaction and two linear observations.
//! Suitable for a flexible shaft, a tension member or a two-axis mount.
//! The caller supplies the modes, clock, drive and contact history.
//! Each call operates on a caller-bounded tile without allocating.

use super::linear_step::EnergyStep;

/// One polarization with its own damped transition and readout.
#[derive(Clone, Copy)]
pub struct Axis {
    /// Angular frequency times mass-normalized displacement [√J].
    pub u: f64,
    /// Mass-normalized velocity [√J].
    pub v: f64,
    pub(super) a: f64,
    pub(super) b: f64,
    pub(super) d: f64,
    l: [f64; 2],
    r: [f64; 2],
}

impl Axis {
    /// Start at rest. Each observation row multiplies [u, v] after a step.
    pub fn projected(step: EnergyStep, [l, r]: [[f64; 2]; 2]) -> Option<Self> {
        let EnergyStep { a, b, d } = step;
        [a, b, d, l[0], l[1], r[0], r[1]]
            .iter()
            .all(|x| x.is_finite())
            .then_some(Self {
                u: 0.,
                v: 0.,
                a,
                b,
                d,
                l,
                r,
            })
    }

    #[cfg(any(test, not(all(target_arch = "wasm32", target_feature = "simd128"))))]
    #[inline(always)]
    pub(super) fn step(&mut self, equilibrium: f64, pad: f64, out: &mut [f64; 2]) {
        let step = EnergyStep {
            a: self.a,
            b: self.b,
            d: self.d,
        };
        [self.u, self.v] = step.advance(self.u, self.v * pad, equilibrium);
        out[0] += self.l[0] * self.u + self.l[1] * self.v;
        out[1] += self.r[0] * self.u + self.r[1] * self.v;
    }
}

/// Two polarizations sharing the unloaded spatial basis. Their support
/// impedances, losses and observation projections can differ.
#[derive(Clone, Copy)]
pub struct TransverseMode {
    reaction: f64,
    shape: f64,
    pad: f64,
    vertical: Axis,
    lateral: Axis,
}

impl TransverseMode {
    /// Supply the point shape divided by angular frequency [m/√J], the
    /// support force per unit u [N/√J] and the fraction of velocity retained
    /// by an additional fully engaged dissipative contact in one step.
    pub fn new(
        shape: f64,
        reaction: f64,
        pad: f64,
        [vertical, lateral]: [Axis; 2],
    ) -> Option<Self> {
        (shape.is_finite() && reaction.is_finite() && (0.0..=1.0).contains(&pad)).then_some(Self {
            reaction,
            shape,
            pad,
            vertical,
            lateral,
        })
    }
}

/// Total modal energy [J].
pub fn energy(modes: &[TransverseMode]) -> f64 {
    let e = |q: Axis| q.u * q.u + q.v * q.v;
    modes
        .iter()
        .map(|m| e(m.vertical) + e(m.lateral))
        .sum::<f64>()
        * 0.5
}

/// Displacement at the force application point [m].
pub fn displacement(modes: &[TransverseMode]) -> [f64; 2] {
    let mut pos = [0.; 2];
    for m in modes {
        pos[0] += m.vertical.u * m.shape;
        pos[1] += m.lateral.u * m.shape;
    }
    pos
}

/// Move a support by `delta` metres in the two axes. Return the modal
/// forces on it (N) at the new position, before the next held step.
///
/// With support lift β and absolute coordinate q, the elastic energy
/// coordinate is ω(q − βh). Its derivative with respect to support
/// position h is minus the supplied reaction coefficient ωβ. A shift
/// of origin leaves the absolute velocities untouched. The caller adds
/// any direct (unresolved) load and the stiffness of the straight chord.
/// This applies equally to a machine mount, a belt and a guy wire.
#[inline]
pub fn rebase(modes: &mut [TransverseMode], delta: [f64; 2]) -> [f64; 2] {
    let mut reaction = [0.; 2];
    for m in modes {
        m.vertical.u -= m.reaction * delta[0];
        m.lateral.u -= m.reaction * delta[1];
        reaction[0] += m.reaction * m.vertical.u;
        reaction[1] += m.reaction * m.lateral.u;
    }
    reaction
}

/// Return to rest without touching coefficients or allocating.
pub fn clear(modes: &mut [TransverseMode]) {
    for m in modes {
        m.vertical.u = 0.;
        m.vertical.v = 0.;
        m.lateral.u = 0.;
        m.lateral.v = 0.;
    }
}

/// Advance one step with a held point load [N]. Engagement in [0, 1]
/// interpolates the contact's velocity decrement. Return the two support
/// reactions [N] and add the two observations to the caller's accumulator.
#[inline]
pub fn advance(
    modes: &mut [TransverseMode],
    force: [f64; 2],
    shut: f64,
    out: &mut [f64; 2],
) -> [f64; 2] {
    debug_assert!((0.0..=1.0).contains(&shut));
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let pull = {
        use core::arch::wasm32::*;
        // The drive and reaction lanes are vertical and lateral.
        // Only the receiver sum uses the two observation lanes.
        let drive = f64x2(force[0], force[1]);
        let mut reaction = f64x2_splat(0.);
        let mut p = f64x2(out[0], out[1]);
        for m in modes {
            let pad = f64x2_splat(1. - shut * (1. - m.pad));
            let x = &mut m.vertical;
            let y = &mut m.lateral;
            let bias = f64x2_mul(f64x2_splat(m.shape), drive);
            let q = f64x2_sub(f64x2(x.u, y.u), bias);
            let v = f64x2_mul(f64x2(x.v, y.v), pad);
            let b = f64x2(x.b, y.b);
            let u = f64x2_add(
                f64x2_add(f64x2_mul(f64x2(x.a, y.a), q), f64x2_mul(b, v)),
                bias,
            );
            let v = f64x2_sub(f64x2_mul(f64x2(x.d, y.d), v), f64x2_mul(b, q));
            x.u = f64x2_extract_lane::<0>(u);
            x.v = f64x2_extract_lane::<0>(v);
            y.u = f64x2_extract_lane::<1>(u);
            y.v = f64x2_extract_lane::<1>(v);
            for axis in [x, y] {
                let displacement = f64x2_mul(f64x2(axis.l[0], axis.r[0]), f64x2_splat(axis.u));
                let velocity = f64x2_mul(f64x2(axis.l[1], axis.r[1]), f64x2_splat(axis.v));
                p = f64x2_add(p, f64x2_add(displacement, velocity));
            }
            reaction = f64x2_add(reaction, f64x2_mul(f64x2_splat(m.reaction), u));
        }
        *out = [f64x2_extract_lane::<0>(p), f64x2_extract_lane::<1>(p)];
        [
            f64x2_extract_lane::<0>(reaction),
            f64x2_extract_lane::<1>(reaction),
        ]
    };
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let pull = {
        let mut pull = [0.; 2];
        for m in modes {
            let pad = 1. - shut * (1. - m.pad);
            m.vertical.step(m.shape * force[0], pad, out);
            m.lateral.step(m.shape * force[1], pad, out);
            pull[0] += m.reaction * m.vertical.u;
            pull[1] += m.reaction * m.lateral.u;
        }
        pull
    };
    pull
}

/// Accumulate an unforced interval with contact either absent or fully
/// engaged throughout. Keep each mode in registers while preserving the
/// same observation and reaction sum order at each sample.
pub fn coast<const DAMPED: bool>(
    modes: &mut [TransverseMode],
    out: &mut [[f64; 2]],
    pull: &mut [[f64; 2]],
) {
    assert_eq!(out.len(), pull.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    for m in modes {
        // Evolve the two polarizations side by side. Project onto sensor
        // lanes before accumulation to retain scalar summation order.
        use core::arch::wasm32::*;
        let x = &mut m.vertical;
        let y = &mut m.lateral;
        let a = f64x2(x.a, y.a);
        let b = f64x2(x.b, y.b);
        let decay = f64x2(x.d, y.d);
        let x0 = f64x2(x.l[0], x.r[0]);
        let x1 = f64x2(x.l[1], x.r[1]);
        let y0 = f64x2(y.l[0], y.r[0]);
        let y1 = f64x2(y.l[1], y.r[1]);
        let r = f64x2_splat(m.reaction);
        let pad = f64x2_splat(1. - (1. - m.pad));
        let mut u = f64x2(x.u, y.u);
        let mut v = f64x2(x.v, y.v);
        let pair = |z| [f64x2_extract_lane::<0>(z), f64x2_extract_lane::<1>(z)];
        for (p, f) in out.iter_mut().zip(pull.iter_mut()) {
            if DAMPED {
                v = f64x2_mul(v, pad);
            }
            let q = f64x2_add(f64x2_mul(a, u), f64x2_mul(b, v));
            v = f64x2_sub(f64x2_mul(decay, v), f64x2_mul(b, u));
            u = q;
            let xout = f64x2_add(
                f64x2_mul(x0, i64x2_shuffle::<0, 0>(u, u)),
                f64x2_mul(x1, i64x2_shuffle::<0, 0>(v, v)),
            );
            let yout = f64x2_add(
                f64x2_mul(y0, i64x2_shuffle::<1, 1>(u, u)),
                f64x2_mul(y1, i64x2_shuffle::<1, 1>(v, v)),
            );
            *p = pair(f64x2_add(f64x2_add(f64x2(p[0], p[1]), xout), yout));
            *f = pair(f64x2_add(f64x2(f[0], f[1]), f64x2_mul(r, u)));
        }
        [x.u, y.u] = pair(u);
        [x.v, y.v] = pair(v);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for m in modes {
        for (p, f) in out.iter_mut().zip(pull.iter_mut()) {
            let pad = if DAMPED { 1. - (1. - m.pad) } else { 1. };
            m.vertical.step(0., pad, p);
            m.lateral.step(0., pad, p);
            f[0] += m.reaction * m.vertical.u;
            f[1] += m.reaction * m.lateral.u;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mount(omega: f64, loss: f64) -> TransverseMode {
        // Unit mass on two orthogonal springs. The sensors measure
        // (x + y) and (vx - vy), independent of the reaction probes.
        let step = EnergyStep::new(omega, loss, 1000.).unwrap();
        let axis = |sign| Axis::projected(step, [[1. / omega, 0.], [0., sign]]).unwrap();
        TransverseMode::new(1. / omega, omega, 0.7, [axis(1.), axis(-1.)]).unwrap()
    }

    #[test]
    fn g1_mount_base_step_preserves_inertial_velocity() {
        let w = 25.;
        let mut modes = [mount(w, 0.)];
        let dy = [0.002, -0.003];
        let before = rebase(&mut modes, dy);
        let after = advance(&mut modes, [0.; 2], 0., &mut [0.; 2]);
        let position = displacement(&modes);
        for j in 0..2 {
            let force = -w * w * dy[j];
            assert!((before[j] - force).abs() < 1e-14);
            assert!((after[j] - force * (w / 1000.).cos()).abs() < 1e-14);
            assert!((position[j] + dy[j] * (w / 1000.).cos()).abs() < 1e-16);
        }
    }

    #[test]
    fn g1_loaded_mount_force_displacement_and_velocity() {
        let w = 25.;
        let mut modes = [mount(w, 0.)];
        for i in 1..=300 {
            let mut out = [0.; 2];
            let reaction = advance(&mut modes, [4., -2.], 0., &mut out);
            let (s, c) = (w * f64::from(i) / 1000.).sin_cos();
            let x = (1. - c) / (w * w);
            let pos = displacement(&modes);
            for (j, f) in [4., -2.].into_iter().enumerate() {
                assert!((pos[j] - f * x).abs() < 1e-14);
                assert!((reaction[j] - f * (1. - c)).abs() < 2e-13);
            }
            assert!((out[0] - 2. * x).abs() < 1e-14);
            assert!((out[1] - 6. * s / w).abs() < 1e-14);
            assert!((energy(&modes) - 20. * x).abs() < 1e-14);
        }
        clear(&mut modes);
        assert_eq!(energy(&modes), 0.);
    }

    #[test]
    fn g5_coasting_matches_repeated_steps() {
        let mut modes = [mount(43., 1.), mount(170., 10.)];
        advance(&mut modes, [4., -7.], 0., &mut [0.; 2]);
        for damped in [false, true] {
            let mut reference = modes;
            let mut out = [[1., -0.4]; 71];
            let mut pull = [[0.; 2]; 71];
            if damped {
                coast::<true>(&mut modes, &mut out, &mut pull);
            } else {
                coast::<false>(&mut modes, &mut out, &mut pull);
            }
            for (reading, reaction) in out.into_iter().zip(pull) {
                let mut sample = [1., -0.4];
                let expected = advance(&mut reference, [0.; 2], f64::from(damped), &mut sample);
                assert_eq!(reaction, expected);
                assert_eq!(reading, sample);
            }
            assert_eq!(energy(&modes), energy(&reference));
        }
    }
}
