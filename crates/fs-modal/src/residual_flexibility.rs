//! Replace a bank of undamped modes by at most one oscillator per independent
//! load direction. For mass-normalized motion `q'' + K q = B f`, the output
//! conjugate to force is `Bᵀ q'`. The same signed projections drive and read
//! each reduced oscillator. In particular the residues are positive semidefinite.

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

#[cfg(test)]
mod tests {
    use super::*;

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
