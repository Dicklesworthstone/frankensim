//! Replace a bank of undamped modes by at most one oscillator per independent
//! load direction. For mass-normalized motion `q'' + K q = B f`, the output
//! conjugate to force is `Bᵀ q'`. The same signed projections drive and read
//! each reduced oscillator. In particular the residues are positive semidefinite.

use crate::added_inertia::{LoadedModes, Projection};
use fs_exec::CancelGate;
use fs_la::eigen::householder_eigh;

/// One mass-normalized coordinate of a reduced, lossless load.
#[derive(Clone, Debug, PartialEq)]
pub struct PortMode {
    /// Positive angular frequency in radians per second.
    pub omega_rad_s: f64,
    /// Signed participation at each port, in input order.
    pub coupling: Vec<f64>,
}

fn poll(gate: &CancelGate) -> Result<(), &'static str> {
    if gate.is_requested() {
        Err("modal flexibility reduction cancelled")
    } else {
        Ok(())
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |s, x| s.hypot(*x))
}

/// Form a Rayleigh–Ritz approximation on the static displacements `K⁻¹ B`.
/// Every static solution lies in that space, so projecting both the stiffness
/// and the loads preserves the full port compliance `Bᵀ K⁻¹ B` in exact
/// arithmetic. The reduced frequencies need not be original resonances.
///
/// Supply the diagonal of `K` (squared angular frequencies in s⁻²) and one
/// row of `Bᵀ` per port. Rows may be linearly dependent. An empty band or
/// entirely uncoupled bank returns no modes. No damping or rigid coordinates.
///
/// # Errors
/// Refuses cancellation, dimensions outside 1..=32 ports and 0..=1024 modes,
/// inconsistent or nonfinite inputs, nonpositive stiffness, unrepresentable
/// arithmetic and a static response outside the tolerance below.
pub fn reduce(
    stiffness: &[f64],
    rows: &[Vec<f64>],
    gate: &CancelGate,
) -> Result<Vec<PortMode>, &'static str> {
    poll(gate)?;
    let n = stiffness.len();
    if !(1..=32).contains(&rows.len()) || n > 1024 || rows.iter().any(|row| row.len() != n) {
        return Err("invalid modal flexibility dimensions");
    }
    if stiffness.iter().any(|k| !k.is_finite() || *k <= 0.0) {
        return Err("modal flexibility needs positive finite stiffness");
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    for row in rows {
        poll(gate)?;
        let mut column: Vec<_> = row.iter().zip(stiffness).map(|(b, k)| b / k).collect();
        let size = norm(&column);
        if !size.is_finite() || (size == 0.0 && row.iter().any(|&b| b != 0.0)) {
            return Err("unrepresentable modal static displacement");
        }
        if size == 0.0 {
            continue;
        }
        for value in &mut column {
            *value /= size;
        }
        // Reorthogonalize once in the declared port order. The later work
        // check also covers directions discarded as numerically dependent.
        for _ in 0..2 {
            for prior in &basis {
                let overlap = dot(prior, &column);
                for (value, p) in column.iter_mut().zip(prior) {
                    *value -= overlap * p;
                }
            }
        }
        let size = norm(&column);
        #[allow(clippy::cast_precision_loss)] // n <= 1024
        if size <= 8.0 * f64::EPSILON * n as f64 {
            continue;
        }
        for value in &mut column {
            *value /= size;
        }
        basis.push(column);
    }
    let rank = basis.len();
    if rank == 0 {
        return Ok(Vec::new());
    }
    let mut matrix = vec![0.0; rank * rank];
    for i in 0..rank {
        poll(gate)?;
        for j in 0..=i {
            let value = (0..n)
                .map(|k| basis[i][k] * stiffness[k] * basis[j][k])
                .sum::<f64>();
            if !value.is_finite() {
                return Err("reduced modal stiffness overflow");
            }
            matrix[i * rank + j] = value;
            matrix[j * rank + i] = value;
        }
    }
    let (values, vectors) = householder_eigh(&matrix, rank);
    if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err("reduced modes lost positive stiffness");
    }
    let mut projected = Vec::with_capacity(rows.len());
    for row in rows {
        poll(gate)?;
        projected.push(basis.iter().map(|q| dot(row, q)).collect::<Vec<_>>());
    }
    let modes: Vec<_> = values
        .into_iter()
        .enumerate()
        .map(|(j, value)| PortMode {
            omega_rad_s: value.sqrt(),
            coupling: projected
                .iter()
                .map(|row| (0..rank).map(|i| row[i] * vectors[i * rank + j]).sum())
                .collect(),
        })
        .collect();
    check_compliance(stiffness, rows, &modes, gate)?;
    Ok(modes)
}

// Compare each entry against a scale in its own port units. A large drive
// must not hide the disappearance of a small one, even for mixed units.
fn check_compliance(
    stiffness: &[f64],
    rows: &[Vec<f64>],
    modes: &[PortMode],
    gate: &CancelGate,
) -> Result<(), &'static str> {
    let mut roots = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        poll(gate)?;
        let root: Vec<_> = row
            .iter()
            .zip(stiffness)
            .map(|(b, k)| b / k.sqrt())
            .collect();
        let scale = norm(&root);
        if !scale.is_finite() || (scale == 0.0 && row.iter().any(|&b| b != 0.0)) {
            return Err("unrepresentable modal compliance");
        }
        roots.push((root, scale));
        for (j, (other, other_scale)) in roots.iter().enumerate() {
            let exact = dot(&roots[i].0, other);
            let reduced = modes
                .iter()
                .map(|m| (m.coupling[i] / m.omega_rad_s) * (m.coupling[j] / m.omega_rad_s))
                .sum::<f64>();
            if !exact.is_finite()
                || !reduced.is_finite()
                || (i == j && scale != 0.0 && exact == 0.0)
                || (exact - reduced).abs() > 1e-10 * scale * other_scale
            {
                return Err("reduction lost static port compliance");
            }
        }
    }
    Ok(())
}

/// Resolution limits for a set of reciprocal velocity loads.
/// The two step bounds are strict admission tests, not error estimates.
#[derive(Clone, Copy, Debug)]
pub struct BandResolution {
    /// Mechanical steps per second.
    pub clock_hz: f64,
    /// Largest admitted natural angular frequency times the step [rad].
    pub phase_limit_rad: f64,
    /// Limit on the largest absolute row or column sum times the step.
    pub coupling_limit: f64,
    /// Adjacent frequencies separated by at most this fraction of the
    /// lower one must be resolved or condensed together.
    pub relative_group_gap: f64,
}

/// Mass, modes and transformed ports from one consistent choice of loads.
pub struct ResolvedBand {
    /// Physical modes and transformation including the condensed inertia.
    pub structure: LoadedModes,
    /// Remapped coupling rows for mandatory loads, in input order.
    pub fixed_rows: Vec<Vec<f64>>,
    /// Lossless modes still requiring their own states, in frequency order.
    pub dynamic: Vec<PortMode>,
}

fn remap(poles: &[&PortMode], axes: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, &'static str> {
    let rows: Vec<Vec<_>> = poles
        .iter()
        .map(|p| axes.iter().map(|v| dot(v, &p.coupling)).collect())
        .collect();
    if rows.iter().flatten().any(|x| !x.is_finite()) {
        return Err("modal coupling projection overflow");
    }
    Ok(rows)
}

fn coupling_norm(rows: &[Vec<f64>], n: usize) -> f64 {
    rows.iter()
        .map(|row| row.iter().map(|entry| entry.abs()).sum::<f64>())
        .chain((0..n).map(|j| rows.iter().map(|row| row[j].abs()).sum()))
        .fold(0.0, f64::max)
}

fn orient(
    axes: &mut [Vec<f64>],
    values: &[f64],
    poles: &[&PortMode],
    gate: &CancelGate,
) -> Result<(), &'static str> {
    let n = axes.len();
    let mut rows = remap(poles, axes)?;
    // In a nearly repeated eigenspace, the axes are not fixed by the
    // frequency ordering. Search one quadrant for a smaller maximum
    // absolute row/column sum. A tie keeps the original axes. The final
    // lift rechecks every rotated shape against the physical pencil.
    for _ in 0..4 {
        for j in 0..n {
            for i in 0..j {
                if (values[j] - values[i]).abs() > 1e-8 * values[j].max(values[i]) {
                    continue;
                }
                poll(gate)?;
                let mut other_columns = vec![0.0; n];
                let mut other_rows = Vec::with_capacity(rows.len());
                for row in &rows {
                    let mut sum = 0.0;
                    for (column, value) in row.iter().enumerate() {
                        if column != i && column != j {
                            sum += value.abs();
                            other_columns[column] += value.abs();
                        }
                    }
                    other_rows.push(sum);
                }
                let unchanged = other_columns.into_iter().fold(0.0, f64::max);
                let mut best = (coupling_norm(&rows, n), 0.0, 1.0);
                for angle in 1..64 {
                    if angle % 8 == 0 {
                        poll(gate)?;
                    }
                    let (sin, cos) = (f64::from(angle) * (core::f64::consts::PI / 128.0)).sin_cos();
                    let (mut left, mut right, mut maximum) = (0.0, 0.0, unchanged);
                    for (row, &other) in rows.iter().zip(&other_rows) {
                        let a = (cos * row[i] - sin * row[j]).abs();
                        let b = (sin * row[i] + cos * row[j]).abs();
                        left += a;
                        right += b;
                        maximum = maximum.max(other + a + b);
                    }
                    let bound = maximum.max(left).max(right);
                    if bound < best.0 {
                        best = (bound, sin, cos);
                    }
                }
                let (_, sin, cos) = best;
                if sin != 0.0 {
                    for index in 0..n {
                        let (a, b) = (axes[i][index], axes[j][index]);
                        axes[i][index] = cos * a - sin * b;
                        axes[j][index] = sin * a + cos * b;
                    }
                    for row in &mut rows {
                        let (a, b) = (row[i], row[j]);
                        row[i] = cos * a - sin * b;
                        row[j] = sin * a + cos * b;
                    }
                }
            }
        }
    }
    Ok(())
}

struct Trial<'a> {
    axes: Vec<Vec<f64>>,
    roots: Vec<Vec<f64>>,
    active: Vec<&'a PortMode>,
    required_rate: f64,
}

impl BandResolution {
    fn trial<'a>(
        &self,
        space: &Projection<'_>,
        fixed: &'a [PortMode],
        bank: &'a [PortMode],
        keep: &[bool],
        gate: &CancelGate,
    ) -> Result<Trial<'a>, &'static str> {
        let mut roots = Vec::new();
        let mut active: Vec<_> = fixed.iter().collect();
        for (mode, &retained) in bank.iter().zip(keep) {
            if retained {
                active.push(mode);
            } else {
                roots.push(mode.coupling.iter().map(|x| x / mode.omega_rad_s).collect());
            }
        }
        let modes = space.trial(&roots, gate)?;
        let values: Vec<_> = modes.iter().map(|v| v.lambda).collect();
        let mut axes: Vec<_> = modes.into_iter().map(|v| v.phi).collect();
        orient(&mut axes, &values, &active, gate)?;
        // Reproject from the original rows after the rotations.
        let mapped = remap(&active, &axes)?;
        let frequency_floor = active
            .iter()
            .map(|p| p.omega_rad_s / self.phase_limit_rad)
            .fold(0., f64::max);
        let required_rate =
            frequency_floor.max(coupling_norm(&mapped, axes.len()) / self.coupling_limit);
        Ok(Trial {
            axes,
            roots,
            active,
            required_rate,
        })
    }

    /// Select a clock-resolved subset of a finite band of lossless oscillators.
    /// For an oscillator driven by a velocity row b, opposing velocity via
    /// its transpose, the impedance is s bᵀb / (s² + ω²). Condensing it keeps
    /// the inertia bᵀb / ω². Try groups with the largest next coefficient
    /// ∑‖b‖² / ω⁴ first. The search is greedy and has no optimality guarantee.
    ///
    /// Supply coupling rows [1/s] in the original mass-normalized basis.
    /// Fixed loads are mandatory. Only their undamped frequencies and coupling
    /// enter here. The caller retains their loss and all other state data.
    ///
    /// # Errors
    /// Refuses cancellation, invalid limits or rows, over 512 fixed loads,
    /// over 32 band modes, unordered frequencies, failed projection or an
    /// unresolved final load. The caller still owns the complete system's
    /// stability, accuracy, energy and state-count checks.
    pub fn resolve(
        &self,
        space: &Projection<'_>,
        fixed: &[PortMode],
        bank: &[PortMode],
        gate: &CancelGate,
    ) -> Result<ResolvedBand, &'static str> {
        poll(gate)?;
        let n = space.dimension();
        if [self.phase_limit_rad, self.coupling_limit, self.clock_hz]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.)
            || !(0.0..1.0).contains(&self.relative_group_gap)
            || fixed.len() > 512
            || bank.len() > 32
            || bank.windows(2).any(|p| p[0].omega_rad_s > p[1].omega_rad_s)
            || fixed.iter().chain(bank).any(|m| {
                !m.omega_rad_s.is_finite()
                    || m.omega_rad_s <= 0.
                    || m.coupling.len() != n
                    || m.coupling.iter().any(|v| !v.is_finite())
            })
        {
            return Err("invalid load band or clock limits");
        }
        let mut groups: Vec<(f64, core::ops::Range<usize>)> = Vec::new();
        for (i, p) in bank.iter().enumerate() {
            let term = dot(&p.coupling, &p.coupling) / p.omega_rad_s.powi(4);
            if let Some((score, range)) = groups.last_mut()
                && p.omega_rad_s - bank[i - 1].omega_rad_s
                    <= self.relative_group_gap * bank[i - 1].omega_rad_s
            {
                *score += term;
                range.end += 1;
            } else {
                groups.push((term, i..i + 1));
            }
        }
        if groups.iter().any(|(score, _)| !score.is_finite()) {
            return Err("unrepresentable modal load priority");
        }
        groups.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut keep = vec![false; bank.len()];
        for (_, range) in groups {
            poll(gate)?;
            keep[range.clone()].fill(true);
            if self.trial(space, fixed, bank, &keep, gate)?.required_rate >= self.clock_hz {
                keep[range].fill(false);
            }
        }
        let trial = self.trial(space, fixed, bank, &keep, gate)?;
        if trial.required_rate >= self.clock_hz {
            return Err("mandatory loads exceed the mechanical clock");
        }
        let structure = space.lift(&trial.roots, trial.axes, gate)?;
        let mut fixed_rows = remap(&trial.active, &structure.axes)?;
        if coupling_norm(&fixed_rows, n) / self.coupling_limit >= self.clock_hz {
            return Err("normalized loads exceed the mechanical clock");
        }
        let dynamic = fixed_rows
            .split_off(fixed.len())
            .into_iter()
            .zip(&trial.active[fixed.len()..])
            .map(|(coupling, p)| PortMode {
                omega_rad_s: p.omega_rad_s,
                coupling,
            })
            .collect();
        poll(gate)?;
        Ok(ResolvedBand {
            structure,
            fixed_rows,
            dynamic,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(clock_hz: f64) -> BandResolution {
        BandResolution {
            clock_hz,
            phase_limit_rad: 0.9 * core::f64::consts::PI,
            coupling_limit: 0.25,
            relative_group_gap: 0.001,
        }
    }

    #[test]
    fn g1_series_lc_actuator_preserves_its_low_frequency_inertia() {
        // A 4 kg slider, 100 N/m spring and reversible 10 N/A transducer.
        // The series circuit sees e = G v. The reaction impedance is
        // G² s C / (1 + s² LC), giving added inertia G² C at low frequency.
        use fs_sparse::Csr;
        let gate = CancelGate::new_clock_free();
        let m = Csr::from_parts(1, 1, vec![0, 1], vec![0], vec![4.]);
        let k = Csr::from_parts(1, 1, vec![0, 1], vec![0], vec![100.]);
        let dry = crate::eigh_gen_dense(&[100.], &[4.], 1).unwrap();
        let space = Projection::new(&k, &m, &dry, &gate).unwrap();
        let (l, c, g) = (0.025_f64, 0.004_f64, 10.);
        let loop_mode = [PortMode {
            omega_rad_s: 1. / (l * c).sqrt(),
            coupling: vec![g * dry[0].phi[0] / l.sqrt()],
        }];
        let slow = limits(25.).resolve(&space, &[], &loop_mode, &gate).unwrap();
        assert!(slow.dynamic.is_empty());
        let expected = 4. + g * g * c;
        assert!((slow.structure.mass.get(0, 0) - expected).abs() < 1e-13);
        assert!((slow.structure.modes[0].lambda - 100. / expected).abs() < 1e-12);
        let fast = limits(1000.)
            .resolve(&space, &[], &loop_mode, &gate)
            .unwrap();
        assert_eq!(fast.structure.mass, m);
        assert_eq!(fast.dynamic.len(), 1);
        let pole = &fast.dynamic[0];
        let s = 25.;
        let mechanical = 4. * pole.coupling[0].powi(2) * s / (s * s + pole.omega_rad_s.powi(2));
        assert!((mechanical - g * g * s * c / (1. + s * s * l * c)).abs() < 1e-12);
        assert!(limits(25.).resolve(&space, &loop_mode, &[], &gate).is_err());
    }

    #[test]
    fn g3_two_diagonal_actuators_keep_a_repeated_pair_together() {
        // Orthogonal actuator axes over a symmetric two-axis carriage.
        // A 45° basis rotation takes the row/column bound from 2 to √2.
        let gate = CancelGate::new_clock_free();
        let id = fs_sparse::Csr::identity(2);
        let dry = crate::eigh_gen_dense(&id.to_dense(), &id.to_dense(), 2).unwrap();
        let space = Projection::new(&id, &id, &dry, &gate).unwrap();
        let bank = [
            PortMode {
                omega_rad_s: 10.,
                coupling: vec![1., 1.],
            },
            PortMode {
                omega_rad_s: 10.,
                coupling: vec![1., -1.],
            },
        ];
        let fast = limits(6.).resolve(&space, &[], &bank, &gate).unwrap();
        assert_eq!(fast.dynamic.len(), 2);
        for (out, input) in fast.dynamic.iter().zip(&bank) {
            for i in 0..2 {
                let v: f64 = fast
                    .structure
                    .axes
                    .iter()
                    .zip(&out.coupling)
                    .map(|(q, r)| q[i] * r)
                    .sum();
                assert!((v - input.coupling[i]).abs() < 1e-12);
            }
        }
        let slow = limits(5.).resolve(&space, &[], &bank, &gate).unwrap();
        assert!(slow.dynamic.is_empty());
        assert!((slow.structure.mass.get(0, 0) - 1.02).abs() < 1e-12);
        let fixed = limits(6.).resolve(&space, &bank, &[], &gate).unwrap();
        assert_eq!(fixed.fixed_rows[0], fast.dynamic[0].coupling);
        assert!(
            limits(6.)
                .resolve(
                    &space,
                    &[],
                    &[PortMode {
                        omega_rad_s: 10.,
                        coupling: vec![]
                    }],
                    &gate
                )
                .is_err()
        );
    }

    #[test]
    fn g1_machine_mounts_preserve_common_and_differential_work() {
        // Three spring-mounted sliders, masses [1,4,1] kg, stiffnesses
        // [4,9,16] N/m. One actuator pulls all three, the other opposes
        // the outer two. M^(-1/2) scales the central force by 1/2.
        let gate = CancelGate::new_clock_free();
        let k = [4., 9. / 4., 16.];
        let rows = [vec![1., 0.5, 1.], vec![-1., 0., 1.]];
        let modes = reduce(&k, &rows, &gate).unwrap();
        assert_eq!(modes.len(), 2);
        assert_eq!(modes, reduce(&k, &rows, &gate).unwrap());
        for [a, b] in [[1., 0.], [0., 1.], [2., 3.]] {
            let [x, y, z] = [(a - b) / 4., a / 9., (a + b) / 16.];
            let mut motion = [0., 0.];
            let mut mass_norm = 0.;
            for m in &modes {
                let q = (a * m.coupling[0] + b * m.coupling[1]) / m.omega_rad_s.powi(2);
                motion[0] += m.coupling[0] * q;
                motion[1] += m.coupling[1] * q;
                mass_norm += q * q;
            }
            assert!((motion[0] - (x + y + z)).abs() < 1e-14);
            assert!((motion[1] - (z - x)).abs() < 1e-14);
            assert!((mass_norm - (x * x + 4. * y * y + z * z)).abs() < 1e-14);
        }
    }

    #[test]
    fn g3_signed_duplicate_silent_and_weak_ports() {
        let gate = CancelGate::new_clock_free();
        let rows = [vec![1., 0.], vec![-2., 0.], vec![0., 0.], vec![0., 1e-15]];
        let modes = reduce(&[4., 9.], &rows, &gate).unwrap();
        assert_eq!(modes.len(), 2);
        for m in &modes {
            assert_eq!(m.coupling[1], -2. * m.coupling[0]);
            assert_eq!(m.coupling[2], 0.);
        }
        // A global tolerance relative to the strongest actuator misses this.
        assert!(check_compliance(&[4., 9.], &rows, &modes[..1], &gate).is_err());
        assert!(reduce(&[], &[vec![]], &gate).unwrap().is_empty());
        assert!(reduce(&[1.], &[vec![0.]], &gate).unwrap().is_empty());
    }

    #[test]
    fn g0_g4_invalid_banks_and_cancellation() {
        let gate = CancelGate::new_clock_free();
        for k in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(reduce(&[k], &[vec![1.]], &gate).is_err());
        }
        assert!(reduce(&[1.], &[vec![f64::NAN]], &gate).is_err());
        assert!(reduce(&[1.], &[vec![]], &gate).is_err());
        assert!(reduce(&[1.], &vec![vec![1.]; 33], &gate).is_err());
        assert!(reduce(&[1.], &[vec![1e-300]], &gate).is_err());
        gate.request();
        assert!(reduce(&[1.], &[vec![1.]], &gate).is_err());
    }
}
