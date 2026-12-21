//! Two polarizations of a pinned cable, belt or beam between translating
//! supports. The static extension of the chord and the quadratic modal
//! extension share a single axial force. The supports have independent
//! displacements in both transverse directions.
//!
//! The stored coordinates project the *total* displacement. Subtract the
//! projected affine chord to get the deflection. The unresolved part of
//! the chord contributes to both point motion and the transpose load.
//! Prescribe the support trajectories or use the returned reactions in
//! another mechanical system. No support or actuator dynamics are implied.

use super::ModalAcousticTimeModel;
use super::ports::HeldMap;
use crate::pinned_span::PinnedSpan;

struct Mode {
    map: HeldMap,
    w2: f64,
    beta: f64,
    shape: f64,
    slope2: f64,
}

/// End order is [left, right]. Each end carries two transverse components.
pub type Ends = [[f64; 2]; 2];

/// Finite sine expansion and its conjugate support and point maps.
/// All storage is allocated during preparation. As for the linear step
/// kernel, the caller bounds motion, checks cancellation between tiles
/// and chooses a stable time step for any additional stiffness.
pub struct SupportedSpan {
    modes: Vec<Mode>,
    dt: f64,
    inv_length: f64,
    chord_stiffness: f64,
    lift: [f64; 2],
    q: [Vec<f64>; 2],
    v: [Vec<f64>; 2],
}

impl SupportedSpan {
    /// Start at rest. Use damping and fixed-force transitions from the
    /// supplied time model. Its modes must be the consecutive free poles
    /// of this span, starting at order 1. Observer rows are unused.
    ///
    /// # Errors
    /// Refuses compressive preload, an invalid station or spectrum, or
    /// nonrepresentable support, force or gradient coefficients.
    pub fn prepare(
        span: PinnedSpan,
        station_m: f64,
        model: &ModalAcousticTimeModel,
    ) -> Result<Self, &'static str> {
        let n = model.modes().len();
        let at = station_m / span.length_m;
        let inv_length = 1. / span.length_m;
        let chord_stiffness = span.preload_n / span.length_m;
        if n == 0
            || !(0.0..=span.length_m).contains(&station_m)
            || !inv_length.is_finite()
            || !chord_stiffness.is_finite()
            || chord_stiffness < 0.
        {
            return Err("invalid pinned span or load station");
        }
        let mut modes = Vec::with_capacity(n);
        let mut left = 0.;
        let mut right = at;
        for (i, pole) in model.modes().iter().enumerate() {
            let mode = span.mode(i + 1).ok_or("unstable support mode")?;
            if pole.angular_frequency_rad_s != mode.omega {
                return Err("time model does not match support spectrum");
            }
            let [a, beta] = mode.support_lifts();
            let shape = if station_m == 0. || station_m == span.length_m {
                0.
            } else {
                mode.shape(station_m)
            };
            left += a * shape;
            right -= beta * shape;
            let map = HeldMap::prepare(model, i)?;
            let w2 = mode.omega.powi(2);
            let slope2 = mode.k.powi(2) / span.line_mass_kg_m;
            if ![w2, slope2, beta, shape, left, right]
                .iter()
                .all(|x| x.is_finite())
                || w2 <= 0.
                || slope2 <= 0.
                || beta == 0.
            {
                return Err("unrepresentable pinned basis");
            }
            modes.push(Mode {
                map,
                w2,
                beta,
                shape,
                slope2,
            });
        }
        Ok(Self {
            modes,
            dt: model.sample_period_s(),
            inv_length,
            chord_stiffness,
            lift: [1. - at - left, right],
            q: [vec![0.; n], vec![0.; n]],
            v: [vec![0.; n], vec![0.; n]],
        })
    }

    /// Point participation in mode order [1/sqrt(kg)]. A colocated
    /// actuator and observer use this same vector.
    pub fn shapes(&self) -> impl ExactSizeIterator<Item = f64> + '_ {
        self.modes.iter().map(|m| m.shape)
    }

    /// Total modal coordinates [m sqrt(kg)] by polarization.
    pub fn coordinates(&self) -> [&[f64]; 2] {
        [&self.q[0], &self.q[1]]
    }

    /// Initialize modal positions [m sqrt(kg)] or transfer a state into
    /// the same basis. The caller supplies finite values.
    pub fn coordinates_mut(&mut self) -> [&mut [f64]; 2] {
        let [x, y] = &mut self.q;
        [x, y]
    }

    /// Velocities [m sqrt(kg)/s] for an impulse or a dissipative contact
    /// split at the step boundary. Preserve the prepared mode order.
    pub fn velocities_mut(&mut self) -> [&mut [f64]; 2] {
        let [x, y] = &mut self.v;
        [x, y]
    }

    /// Displacement [m] of the point force port, including support motion.
    #[inline]
    pub fn position(&self, [a, b]: Ends) -> [f64; 2] {
        std::array::from_fn(|axis| {
            self.modes
                .iter()
                .zip(&self.q[axis])
                .map(|(m, q)| m.shape * q)
                .sum::<f64>()
                + self.lift[1] * b[axis]
                + self.lift[0] * a[axis]
        })
    }

    /// Small-slope excess length [m], half the integral of both squared
    /// transverse slopes. The affine part is orthogonal to every mode.
    #[inline]
    pub fn extension(&self, [a, b]: Ends) -> f64 {
        let mut s = self.inv_length * ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2));
        for ((m, &u), &v) in self.modes.iter().zip(&self.q[0]).zip(&self.q[1]) {
            let x = u - m.beta * b[0] - m.beta.abs() * a[0];
            let y = v - m.beta * b[1] - m.beta.abs() * a[1];
            s += m.slope2 * (x * x + y * y);
        }
        s / 2.
    }

    /// Kinetic, preload, bending and optional quasistatic extension
    /// energy [J]. Supply the axial stiffness EA/L [N/m], zero for the
    /// linear system. Excludes any external supports and drive.
    #[inline]
    pub fn energy_j(&self, ends: Ends, axial_n_m: f64) -> f64 {
        let [a, b] = ends;
        let mut e = if axial_n_m == 0. {
            0.
        } else {
            self.extension(ends).powi(2) * axial_n_m
        };
        for axis in 0..2 {
            e += self.chord_stiffness * (b[axis] - a[axis]).powi(2);
            for ((m, &q), &v) in self.modes.iter().zip(&self.q[axis]).zip(&self.v[axis]) {
                e += m.w2 * (q - m.beta * b[axis] - m.beta.abs() * a[axis]).powi(2) + v * v;
            }
        }
        0.5 * e
    }

    /// Advance one sample with support positions [m] and point load [N]
    /// held fixed. Return forces [N] on both supports. For a quasistatic
    /// axial spring, pass EA/L times the pre-step extension as added_n.
    /// Other axial owners may instead supply their own tension increment.
    ///
    /// The nonlinear potential gives a velocity kick, including its
    /// matching force on each support. Linear motion uses the prepared
    /// damped transition. Reactions use the endpoint mean displacement,
    /// an approximation to the continuous impulse over this step.
    #[inline]
    pub fn advance(&mut self, [a, b]: Ends, load: [f64; 2], added_n: f64) -> Ends {
        let line = self.chord_stiffness + added_n * self.inv_length;
        let mut right = std::array::from_fn(|j| self.lift[1] * load[j] - line * (b[j] - a[j]));
        let mut left = std::array::from_fn(|j| self.lift[0] * load[j] + line * (b[j] - a[j]));
        let [qx, qy] = &mut self.q;
        let [vx, vy] = &mut self.v;
        for ((m, (x, y)), (u, v)) in self
            .modes
            .iter()
            .zip(qx.iter_mut().zip(qy))
            .zip(vx.iter_mut().zip(vy))
        {
            let mut step = |axis: usize, q: &mut f64, v: &mut f64| {
                let offset = m.beta * b[axis] + m.beta.abs() * a[axis];
                let stretch = added_n * m.slope2 * (*q - offset);
                *v -= self.dt * stretch;
                let f = m.w2 * offset + m.shape * load[axis];
                let [next, velocity] = m.map.step(*q, *v, f);
                *v = velocity;
                let pull = m.w2 * m.beta * (0.5 * (*q + next) - offset) + stretch * m.beta;
                *q = next;
                right[axis] += pull;
                left[axis] += if m.beta > 0. { pull } else { -pull };
            };
            step(0, x, u);
            step(1, y, v);
        }
        [left, right]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::{ModalAcousticMode, ModalAcousticTimeBudget};

    const CABLE: PinnedSpan = PinnedSpan {
        length_m: 10.,
        line_mass_kg_m: 0.5,
        preload_n: 2000.,
        rigidity_n_m2: 2.,
    };

    fn response() -> ModalAcousticTimeModel {
        let modes = (1..=12)
            .map(|n| ModalAcousticMode {
                angular_frequency_rad_s: CABLE.mode(n).unwrap().omega,
                damping_ratio: 0.002,
                pressure_per_modal_velocity: Default::default(),
            })
            .collect();
        ModalAcousticTimeModel::try_new(2000, modes, ModalAcousticTimeBudget::audible_reference())
            .unwrap()
    }

    #[test]
    fn g1_taut_cable_straight_between_offset_anchors() {
        let mut cable = SupportedSpan::prepare(CABLE, 2.5, &response()).unwrap();
        let ends = [[0.01, -0.02], [0.04, 0.02]];
        // Set the total coordinates to the integral of the straight chord.
        for (axis, q) in cable.coordinates_mut().into_iter().enumerate() {
            for (i, value) in q.iter_mut().enumerate() {
                let n = i + 1;
                let scale = (2. * CABLE.line_mass_kg_m * CABLE.length_m).sqrt()
                    / (std::f64::consts::PI * n as f64);
                *value = scale * (ends[0][axis] - (-1.0_f64).powi(n as i32) * ends[1][axis]);
            }
        }
        let expected = 0.05_f64.powi(2) / (2. * CABLE.length_m);
        let axial = 1.6e5;
        let extra = axial * cable.extension(ends);
        assert!((extra - axial * expected).abs() < 1e-12);
        assert!(
            (cable.energy_j(ends, axial)
                - (CABLE.preload_n * expected + 0.5 * axial * expected * expected))
                .abs()
                < 1e-13
        );
        for _ in 0..100 {
            let [x, y] = cable.position(ends);
            assert!((x - 0.0175).abs() < 1e-14 && (y + 0.01).abs() < 1e-14);
            let [left, right] = cable.advance(ends, [0.; 2], extra);
            for j in 0..2 {
                let pull = (CABLE.preload_n + extra) * (ends[1][j] - ends[0][j]) / CABLE.length_m;
                assert!((left[j] - pull).abs() < 1e-10 && (right[j] + pull).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn g1_equilibrium_of_a_concentrated_conveyor_load() {
        // A statically determinate pair must transmit the entire load
        // and its moment, even with a truncated basis.
        let load = [0.8, -4.];
        for station in [0., 1.25, 4., 7.5, 10.] {
            let mut cable = SupportedSpan::prepare(CABLE, station, &response()).unwrap();
            for (axis, q) in cable.coordinates_mut().into_iter().enumerate() {
                for (i, value) in q.iter_mut().enumerate() {
                    let m = CABLE.mode(i + 1).unwrap();
                    *value = load[axis] * m.shape(station) / m.omega.powi(2);
                }
            }
            let [left, right] = cable.advance([[0.; 2]; 2], load, 0.);
            for axis in 0..2 {
                assert!((left[axis] + right[axis] - load[axis]).abs() < 1e-12);
                assert!((10. * right[axis] - station * load[axis]).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn g3_rotate_supports_and_side_load_together() {
        let mut a = SupportedSpan::prepare(CABLE, 6., &response()).unwrap();
        let mut b = SupportedSpan::prepare(CABLE, 6., &response()).unwrap();
        let rotate = |[x, y]: [f64; 2]| [-y, x];
        for i in 0..128 {
            let ends = [[0., 1e-4], [-1e-5, 0.]];
            let load = if i < 20 { [0.3, 0.5] } else { [0.; 2] };
            let step = |s: &mut SupportedSpan, e, f| {
                let extra = 1e5 * s.extension(e);
                s.advance(e, f, extra)
            };
            let first = step(&mut a, ends, load);
            let second = step(&mut b, ends.map(rotate), rotate(load));
            assert_eq!(first.map(rotate), second);
            assert_eq!(rotate(a.position(ends)), b.position(ends.map(rotate)));
        }
    }

    #[test]
    fn g0_reject_a_mismatched_pencil_or_station() {
        let model = response();
        let different = PinnedSpan {
            preload_n: 3000.,
            ..CABLE
        };
        assert!(SupportedSpan::prepare(different, 1., &model).is_err());
        assert!(SupportedSpan::prepare(CABLE, 11., &model).is_err());
    }
}
