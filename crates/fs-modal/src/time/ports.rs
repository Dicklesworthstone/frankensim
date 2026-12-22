//! Fixed load stations on a reduced structure. Each row maps generalized
//! motion to one scalar displacement, and its transpose applies the physical
//! force. Rows can be signed and need not be distinct or orthogonal.

use super::{ModalAcousticState, ModalAcousticTimeModel};

fn project<T>(row: &[f64], states: &[T], read: impl Fn(&T) -> f64) -> f64 {
    debug_assert_eq!(row.len(), states.len());
    row.iter().zip(states).map(|(s, m)| read(m) * s).sum()
}

fn read_motion<T>(row: &[f64], states: &[T], get: impl Fn(&T) -> f64) -> Result<f64, &'static str> {
    if row.is_empty() || states.len() != row.len() {
        return Err("modal port and state counts disagree");
    }
    let value = project(row, states, get);
    value
        .is_finite()
        .then_some(value)
        .ok_or("nonfinite port motion")
}

/// Displacement [m] at a signed station on an interleaved `[q, p, …]` state.
/// Only positions enter the projection, irrespective of the momentum convention.
///
/// # Errors
/// Refuses empty or incomplete coordinate pairs, wrong counts and nonfinite motion.
pub fn interleaved_displacement(row: &[f64], state: &[f64]) -> Result<f64, &'static str> {
    let (pairs, tail) = state.as_chunks::<2>();
    if !tail.is_empty() {
        return Err("incomplete modal coordinate pair");
    }
    read_motion(row, pairs, |pair| pair[0])
}

/// Instantaneous generalized acceleration [m √kg/s²] at the current state.
/// At a load jump, pass the force [N/√kg] on the desired side of the jump.
/// The previous held force gives the endpoint seen by a coupled inertance.
///
/// # Errors
/// Refuses an unknown coordinate or a nonfinite result. Does not advance time.
pub fn coordinate_acceleration(
    model: &ModalAcousticTimeModel,
    index: usize,
    force: f64,
) -> Result<f64, &'static str> {
    let mode = model.modes().get(index).ok_or("unknown modal coordinate")?;
    let state = &model.states()[index];
    let omega = mode.angular_frequency_rad_s;
    let a = force
        - model.damping_rate_per_s(index) * state.velocity_m_sqrt_kg_per_s
        - omega * omega * state.displacement_m_sqrt_kg;
    a.is_finite()
        .then_some(a)
        .ok_or("nonfinite modal acceleration")
}

/// One load station on an existing mass-normalized system. The signed
/// shape [1/sqrt(kg)] can describe a point, a distributed load, or the
/// difference between two locations. The same row senses motion and
/// applies force by virtual work. No copy or independent clock is needed.
#[derive(Clone, Copy, Debug)]
pub struct ModalPort<'a> {
    row: &'a [f64],
    largest: f64,
}

impl<'a> ModalPort<'a> {
    /// # Errors
    /// Refuses empty or nonfinite rows. A fixed support may have a zero row.
    pub fn new(row: &'a [f64]) -> Result<Self, &'static str> {
        if row.is_empty() || row.iter().any(|s| !s.is_finite()) {
            return Err("invalid modal port projection");
        }
        Ok(Self {
            row,
            largest: row.iter().fold(0.0_f64, |a, s| a.max(s.abs())),
        })
    }

    /// Displacement [m] in the direction of positive force.
    ///
    /// # Errors
    /// Refuses incomplete states or nonfinite displacement.
    pub fn displacement(self, states: &[ModalAcousticState]) -> Result<f64, &'static str> {
        read_motion(self.row, states, |m| m.displacement_m_sqrt_kg)
    }

    /// Power-conjugate velocity [m/s].
    ///
    /// # Errors
    /// Refuses incomplete states or nonfinite velocity.
    pub fn velocity(self, states: &[ModalAcousticState]) -> Result<f64, &'static str> {
        read_motion(self.row, states, |m| m.velocity_m_sqrt_kg_per_s)
    }

    /// Write the complete vector of generalized forces [N/sqrt(kg)].
    ///
    /// # Errors
    /// Wrong length, nonfinite force or overflow leave the destination untouched.
    pub fn force_into(self, force_n: f64, out: &mut [f64]) -> Result<(), &'static str> {
        if out.len() != self.row.len() || !(self.largest * force_n).is_finite() {
            return Err("invalid modal port force or destination");
        }
        for (f, s) in out.iter_mut().zip(self.row) {
            *f = s * force_n;
        }
        Ok(())
    }
}

/// Physical force [N] held from one assignment until the next. The caller
/// supplies the accepted mechanical sample number, so retrying a failed step
/// or changing the number of internal solves cannot consume an assignment.
#[derive(Debug, Clone)]
pub struct HeldForce {
    changes: Vec<(u64, f64)>,
}

impl HeldForce {
    /// # Errors
    /// Rejects duplicate or decreasing sample numbers and nonfinite forces.
    /// The owner checks its own horizon and effort limits.
    pub fn new(changes: Vec<(u64, f64)>) -> Result<Self, &'static str> {
        if changes.windows(2).any(|w| w[0].0 >= w[1].0)
            || changes.iter().any(|(_, force)| !force.is_finite())
        {
            return Err("held force requires ordered samples and finite forces");
        }
        Ok(Self { changes })
    }

    /// Original sample numbers and SI values, for budget checks.
    pub fn changes(&self) -> &[(u64, f64)] {
        &self.changes
    }

    /// Force [N] on this sample, initially zero.
    pub fn at(&self, sample: u64) -> f64 {
        let end = self.changes.partition_point(|&(at, _)| at <= sample);
        self.changes[..end].last().map_or(0.0, |&(_, force)| force)
    }

    /// Add one signed shape coefficient [1/√kg] times the force to a
    /// generalized load [N/√kg]. Several drives may act on the same coordinate.
    ///
    /// # Errors
    /// A missing coordinate or nonfinite sum leaves the destination unchanged.
    pub fn add_to(
        &self,
        sample: u64,
        coordinate: usize,
        shape: f64,
        load: &mut [f64],
    ) -> Result<(), &'static str> {
        let entry = load.get_mut(coordinate).ok_or("missing drive coordinate")?;
        let next = *entry + self.at(sample) * shape;
        if !next.is_finite() {
            return Err("nonfinite generalized drive force");
        }
        *entry = next;
        Ok(())
    }
}

struct Coordinate {
    map: HeldMap,
    q: f64,
    v: f64,
}

pub(super) struct HeldMap([f64; 6]);

impl HeldMap {
    pub(super) fn prepare(model: &ModalAcousticTimeModel, i: usize) -> Result<Self, &'static str> {
        let (a, b, c, d, f, g) = model.probe_linear_map(i);
        let map = [a, b, c, d, f, g];
        if !map.iter().all(|x| x.is_finite()) {
            return Err("unrepresentable held-force transition");
        }
        Ok(Self(map))
    }

    #[inline]
    pub(super) fn step(&self, q: f64, v: f64, force: f64) -> [f64; 2] {
        let [a, b, c, d, f, g] = self.0;
        [a * q + b * v + f * force, c * q + d * v + g * force]
    }
}

/// Mechanical projection of a time model on a fixed set of ports.
/// Takes a copy of the current modal state. The originating model and
/// its pressure observers are independent of subsequent motion here.
/// The caller sets physical bounds and checks cancellation between tiles.
pub struct ModalPorts {
    dt: f64,
    shapes: Vec<Vec<f64>>,
    modes: Vec<Coordinate>,
    load: Vec<f64>,
    candidate: Vec<[f64; 2]>,
    acceleration: Vec<f64>,
}

impl ModalPorts {
    /// One mass-normalized row per port, one entry per mode in model order.
    ///
    /// # Errors
    /// Refuses empty, mismatched or nonfinite projections and unrepresentable maps.
    pub fn prepare(
        model: &ModalAcousticTimeModel,
        shapes: Vec<Vec<f64>>,
    ) -> Result<Self, &'static str> {
        let n = model.states().len();
        if n == 0
            || shapes.is_empty()
            || shapes
                .iter()
                .any(|r| r.len() != n || r.iter().any(|a| !a.is_finite()))
        {
            return Err("invalid modal port projection");
        }
        let mut modes = Vec::with_capacity(n);
        for (i, state) in model.states().iter().enumerate() {
            modes.push(Coordinate {
                map: HeldMap::prepare(model, i)?,
                q: state.displacement_m_sqrt_kg,
                v: state.velocity_m_sqrt_kg_per_s,
            });
        }
        Ok(Self {
            dt: model.sample_period_s(),
            acceleration: vec![0.; shapes.len()],
            shapes,
            modes,
            load: vec![0.; n],
            candidate: vec![[0.; 2]; n],
        })
    }

    /// Displacement [m] at the given translational port.
    #[must_use]
    pub fn displacement(&self, port: usize) -> Option<f64> {
        Some(project(self.shapes.get(port)?, &self.modes, |m| m.q))
    }

    /// Velocity [m/s] at the same port as the force input.
    #[must_use]
    pub fn velocity(&self, port: usize) -> Option<f64> {
        Some(project(self.shapes.get(port)?, &self.modes, |m| m.v))
    }

    /// Hold the supplied forces [N] for one model period. Return the mean
    /// acceleration [m/s²] at every port. No allocation during the step.
    ///
    /// # Errors
    /// A bad load or nonfinite update leaves the last accepted motion intact.
    pub fn advance(&mut self, forces: &[f64]) -> Result<&[f64], &'static str> {
        if forces.len() != self.shapes.len() || forces.iter().any(|f| !f.is_finite()) {
            return Err("invalid port forces");
        }
        self.load.fill(0.);
        for (&force, row) in forces.iter().zip(&self.shapes) {
            if force != 0. {
                for (f, s) in self.load.iter_mut().zip(row) {
                    *f += s * force;
                }
            }
        }
        for ((m, f), candidate) in self
            .modes
            .iter()
            .zip(&mut self.load)
            .zip(&mut self.candidate)
        {
            *candidate = m.map.step(m.q, m.v, *f);
            *f = (candidate[1] - m.v) / self.dt;
            if !candidate[0].is_finite() || !f.is_finite() {
                return Err("nonfinite modal motion");
            }
        }
        for (a, row) in self.acceleration.iter_mut().zip(&self.shapes) {
            *a = project(row, &self.load, |a| *a);
            if !a.is_finite() {
                return Err("nonfinite port acceleration");
            }
        }
        for (m, &[q, v]) in self.modes.iter_mut().zip(&self.candidate) {
            m.q = q;
            m.v = v;
        }
        Ok(&self.acceleration)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pinned_span::PinnedSpan;
    use crate::time::{ModalAcousticMode, ModalAcousticTimeBudget};

    const BEAM: PinnedSpan = PinnedSpan {
        length_m: 2.,
        line_mass_kg_m: 1.,
        preload_n: 0.,
        rigidity_n_m2: 16.,
    };

    fn model() -> ModalAcousticTimeModel {
        let modes = (1..=2)
            .map(|n| ModalAcousticMode {
                angular_frequency_rad_s: BEAM.mode(n).unwrap().omega,
                damping_ratio: 0.,
                pressure_per_modal_velocity: Default::default(),
            })
            .collect();
        ModalAcousticTimeModel::try_new(2000, modes, ModalAcousticTimeBudget::audible_reference())
            .unwrap()
    }

    #[test]
    fn g0_two_opposed_drives_obey_the_accepted_clock_and_keep_other_loads() {
        let pull = HeldForce::new(vec![(2, 12.), (6, 0.)]).unwrap();
        let brake = HeldForce::new(vec![(4, 4.)]).unwrap();
        // Two opposed rams on the same 4 kg carriage, plus a steady bias.
        for (sample, expected) in [(1, 1.), (2, 7.), (4, 5.), (4, 5.), (6, -1.), (2, 7.)] {
            let mut load = [3., 1.];
            pull.add_to(sample, 1, 0.5, &mut load).unwrap();
            brake.add_to(sample, 1, -0.5, &mut load).unwrap();
            assert_eq!(load, [3., expected]);
        }
        let mut f = [f64::MAX];
        assert!(pull.add_to(2, 0, f64::MAX, &mut f).is_err());
        assert!(pull.add_to(2, 1, 1., &mut f).is_err());
        assert_eq!(f, [f64::MAX]);
        assert!(HeldForce::new(vec![(2, 0.), (2, 1.)]).is_err());
        assert!(HeldForce::new(vec![(1, f64::NAN)]).is_err());
    }

    #[test]
    fn g1_slider_acceleration_either_side_of_release_includes_drag_without_a_spring() {
        // A 4 kg slider in a viscous guide (8 N s/m), driven by 12 N for
        // 1/8 s. Before release a=(F/m) exp(-bt/m). At release it drops by F/m.
        let mut slider = ModalAcousticTimeModel::try_new_with_damping_rates(
            8,
            vec![ModalAcousticMode {
                angular_frequency_rad_s: 0.,
                damping_ratio: 0.,
                pressure_per_modal_velocity: Default::default(),
            }],
            &[2.],
            ModalAcousticTimeBudget::audible_reference(),
        )
        .unwrap();
        let point = ModalPort::new(&[0.5]).unwrap();
        let mut f = [0.];
        point.force_into(12., &mut f).unwrap();
        slider.step(&f).unwrap();
        let expected = 3. * (-0.25_f64).exp();
        let before = coordinate_acceleration(&slider, 0, f[0]).unwrap() / 2.;
        let after = coordinate_acceleration(&slider, 0, 0.).unwrap() / 2.;
        assert!((before - expected).abs() < 1e-14);
        assert!((after - (expected - 3.)).abs() < 1e-14);
        assert!((after + 2. * point.velocity(slider.states()).unwrap()).abs() < 1e-14);
        assert!(coordinate_acceleration(&slider, 1, 0.).is_err());
        assert!(coordinate_acceleration(&slider, 0, f64::NAN).is_err());
    }

    #[test]
    fn g1_differential_actuator_work_equals_force_times_change_of_gap() {
        // An actuator pushes at one quarter of a pinned beam and pulls
        // at three quarters. The symmetric first bending mode cancels.
        let mut beam = model();
        let left = BEAM.point_row(0.5, 2).unwrap();
        let right = BEAM.point_row(1.5, 2).unwrap();
        let row = [left[0] - right[0], left[1] - right[1]];
        let actuator = ModalPort::new(&row).unwrap();
        let mut f = [0.; 2];
        for load in [3., -1., 0., -2.] {
            let gap = actuator.displacement(beam.states()).unwrap();
            let q = |i: usize| beam.states()[i].displacement_m_sqrt_kg;
            let qp = [q(0), -10., q(1), 70.];
            assert_eq!(interleaved_displacement(&row, &qp).unwrap(), gap);
            actuator.force_into(load, &mut f).unwrap();
            assert!(f[0].abs() < 1e-14 && (f[1] - 2. * load).abs() < 1e-14);
            let frame = beam.step(&f).unwrap();
            let travel = actuator.displacement(beam.states()).unwrap() - gap;
            assert!((frame.input_work_j - load * travel).abs() < 1e-17);
            let speed = actuator.velocity(beam.states()).unwrap();
            assert!((speed - 2. * beam.states()[1].velocity_m_sqrt_kg_per_s).abs() < 1e-15);
        }
    }

    #[test]
    fn g0_mismatched_motion_and_invalid_force_refuse_before_writing() {
        assert!(ModalPort::new(&[]).is_err());
        assert!(ModalPort::new(&[0., f64::NAN]).is_err());
        assert!(interleaved_displacement(&[], &[]).is_err());
        assert!(interleaved_displacement(&[1.], &[1., 2., 3.]).is_err());
        assert!(interleaved_displacement(&[1.], &[1., 2., 3., 4.]).is_err());
        assert!(interleaved_displacement(&[1.], &[f64::NAN, 2.]).is_err());
        let port = ModalPort::new(&[0.5, -2.]).unwrap();
        assert!(port.displacement(&[ModalAcousticState::default()]).is_err());
        let mut f = [7., 8.];
        assert!(port.force_into(1., &mut f[..1]).is_err());
        assert!(port.force_into(f64::MAX, &mut f).is_err());
        assert!(port.force_into(f64::NAN, &mut f).is_err());
        assert_eq!(f, [7., 8.]);
    }

    #[test]
    fn g1_step_load_at_quarter_span_observed_at_three_quarters() {
        let rows = [0.5, 1.5, 2.].map(|x| BEAM.point_row(x, 2).unwrap());
        let mut motion = ModalPorts::prepare(&model(), rows.into()).unwrap();
        // At the other station the two residues times the 2 N input
        // are +1 and -2. A force applied at the pin has no modal work.
        let w = std::f64::consts::PI.powi(2);
        let mut integral = 0.;
        for i in 1..=500 {
            let a = motion.advance(&[2., 0., 100.]).unwrap();
            integral += a[1] / 2000.;
            assert_eq!(a[2], 0.);
            let t = i as f64 / 2000.;
            let q = |f: f64| (1. - (f * t).cos()) / (f * f);
            let v = |f: f64| (f * t).sin() / f;
            assert!((motion.displacement(1).unwrap() - (q(w) - 2. * q(4. * w))).abs() < 1e-14);
            assert!((integral - (v(w) - 2. * v(4. * w))).abs() < 2e-14);
        }
    }

    #[test]
    fn g3_split_load_and_swap_sensor_and_actuator() {
        let rows = vec![vec![1., -0.2], vec![0.5, 0.8], vec![1., -0.2]];
        let mut a = ModalPorts::prepare(&model(), rows.clone()).unwrap();
        let mut b = ModalPorts::prepare(&model(), rows).unwrap();
        for i in 0..100 {
            let f = if i < 9 { 1. } else { 0. };
            a.advance(&[0.25 * f, 0., 0.75 * f]).unwrap();
            b.advance(&[0., f, 0.]).unwrap();
            assert!((a.velocity(1).unwrap() - b.velocity(0).unwrap()).abs() < 1e-15);
        }
    }

    #[test]
    fn g0_bad_projection_or_overflow_cannot_partially_advance() {
        let model = model();
        assert!(BEAM.point_row(2.01, 2).is_none());
        assert!(ModalPorts::prepare(&model, vec![vec![1.]]).is_err());
        let mut x = ModalPorts::prepare(&model, vec![vec![0.25, -2.]]).unwrap();
        x.advance(&[1.]).unwrap();
        let before = (x.displacement(0), x.velocity(0));
        assert!(x.advance(&[]).is_err());
        assert!(x.advance(&[f64::MAX]).is_err());
        assert_eq!(before, (x.displacement(0), x.velocity(0)));
    }
}
