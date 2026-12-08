//! Preserve the positive factor of the physical resistance integral.
//!
//! Expanding W into z^T W z can erase the heat of a tiny vibration about a
//! force-supported equilibrium. We instead retain W = L^T L and evaluate
//! ||L z||^2, using initial loss effort and the actual force imbalance as
//! coordinates. Positive Gauss weights on a norm-bounded short interval and
//! QR doubling preserve this factor without clipping heat or resistance modes.
use super::gramian::{dd_add, dd_div, dd_mul, dd_mul_plain, quick_two_sum, two_prod};
use super::{EXACT_BALANCE_RELATIVE, LinearSplit, checked_eigh, exponential, finite, product, refuse};
use crate::interconnection::accumulation::Sum;
use crate::{PhsError, PortHamiltonian, PreparedStepError};
use fs_la::factor::qr;
use fs_math::{det, eft::two_sum};

pub(super) struct PositiveHeat {
    n: usize,
    m: usize,
    d: usize,
    forward: Vec<f64>,
    resistance_root: Vec<f64>,
    rate: f64,
    root: Vec<f64>,
    /// Doublings of the Gramian chain that integrated the dissipated heat (`scaling_doublings`);
    /// the step's energy-balance gate reads it.
    doublings: u32,
}

impl PositiveHeat {
    /// Same physical generator and energy transform as PreparedQuadraticFlow.
    /// The caller has already admitted the complete state/port capacity.
    pub(super) fn new(
        sys: &PortHamiltonian,
        split: &LinearSplit,
        dt: f64,
        resistance: &[f64],
    ) -> Result<Self, PhsError> {
        if resistance.len() != split.n * split.n || !finite(resistance) {
            return Err(refuse("positive heat requires complete finite resistance"));
        }
        // Passive resistance graphs have an explicit positive decomposition.
        // Their exact effort nullspaces must not depend on a rounded eigenvalue.
        let root = match &sys.resistance_witness {
            Some(witness) if witness.matrix == resistance => witness.root.clone(),
            _ => factor_resistance(resistance, split.n)?,
        };
        Self::from_factor(sys, split, dt, resistance, root)
    }

    // A physical port already supplies its rank-one factor. Keep that factor
    // instead of reconstructing its exact nullspace through eigendecomposition.
    // The same entrywise reconstruction admission still checks the supplied R.
    pub(super) fn from_factor(
        sys: &PortHamiltonian,
        split: &LinearSplit,
        dt: f64,
        resistance: &[f64],
        resistance_root: Vec<f64>,
    ) -> Result<Self, PhsError> {
        let (n, m) = (split.n, split.m);
        let d = 2 * n;
        if resistance.len() != n * n
            || resistance_root.len() != n * n
            || !finite(resistance)
            || !finite(&resistance_root)
            || !dt.is_finite()
            || dt <= 0.0
        {
            return Err(refuse(
                "positive heat requires finite resistance and a positive clock",
            ));
        }
        check_resistance_root(resistance, &resistance_root, n)?;
        let mut forward = vec![0.0; n * n];
        let mut inverse = vec![0.0; n * n];
        for i in 0..n {
            let scale = split.coordinate_scale(i);
            forward[i * n + i] = scale;
            inverse[i * n + i] = 1.0 / scale;
        }
        let scale = resistance.iter().fold(0.0_f64, |s, r| s.max(r.abs()));
        if scale == 0.0 {
            return Ok(Self {
                n,
                m,
                d,
                forward,
                resistance_root: Vec::new(),
                rate: 1.0,
                root: Vec::new(),
                doublings: 0,
            });
        }
        let mut original = vec![0.0; n * n];
        for i in 0..n {
            for k in 0..n {
                for j in 0..n {
                    original[i * n + j] +=
                        (sys.j[i * n + k] - sys.r[i * n + k]) * split.quadratic.matrix[k * n + j];
                }
            }
        }
        let balanced = product(&product(&forward, &original, n), &inverse, n);
        let effort = product(&split.quadratic.matrix, &inverse, n);
        let loss_map = product(&resistance_root, &effort, n);
        let (rate, root, doublings) = source_integral_counted(&balanced, &loss_map, n, dt)?;
        Ok(Self {
            n,
            m,
            d,
            forward,
            resistance_root,
            rate,
            root,
            doublings,
        })
    }

    /// Doublings of the plain f64 chain behind the dissipated heat of one step.
    pub(super) fn doublings(&self) -> u32 {
        self.doublings
    }

    pub(super) fn evaluate(
        &self,
        sys: &PortHamiltonian,
        state: &[f64],
        input: &[f64],
    ) -> Result<f64, PhsError> {
        self.evaluate_into(
            sys,
            state,
            input,
            &mut vec![0.0; self.n],
            &mut vec![0.0; self.n],
            &mut vec![0.0; self.d],
        )
    }

    /// No allocation, exponential, equilibrium solve or expanded heat form.
    pub(super) fn evaluate_into(
        &self,
        sys: &PortHamiltonian,
        state: &[f64],
        input: &[f64],
        effort: &mut [f64],
        derivative: &mut [f64],
        coordinates: &mut [f64],
    ) -> Result<f64, PhsError> {
        self.evaluate_shifted_into(sys, state, input, 0.0, effort, derivative, coordinates)
    }

    // Differentiate the SAME retained positive factor, at fixed initial state.
    // Only the original force-imbalance coordinates depend on the held input:
    // dz/du_p = [0; forward * G[:,p] / rate]. Do not expand L^T L or obtain this
    // derivative from two heats; both erase weak losses near static support.
    // `gradient` is private candidate scratch and may change on refusal.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn input_gradient_into_controlled(
        &self,
        sys: &PortHamiltonian,
        state: &[f64],
        input: &[f64],
        effort: &mut [f64],
        derivative: &mut [f64],
        coordinates: &mut [f64],
        gradient: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<f64, PreparedStepError> {
        let mut poll = || {
            if cancelled() {
                Err(PreparedStepError::Cancelled)
            } else {
                Ok(())
            }
        };
        poll()?;
        if gradient.len() != self.m {
            return Err(refuse("positive heat derivative requires every input column").into());
        }
        let heat = self.evaluate_into(sys, state, input, effort, derivative, coordinates)?;
        poll()?;
        if self.root.is_empty() {
            gradient.fill(0.0);
            return Ok(heat);
        }
        let n = self.n;
        for (port, value) in gradient.iter_mut().enumerate() {
            poll()?;
            for (i, delta) in derivative.iter_mut().enumerate() {
                *delta = (0..n)
                    .map(|j| self.forward[i * n + j] * sys.g[j * self.m + port])
                    .sum::<f64>()
                    / self.rate;
            }
            if !finite(derivative) {
                return Err(refuse("positive heat input direction is unrepresentable").into());
            }
            let mut contraction = Sum::default();
            for row in self.root.chunks_exact(self.d) {
                poll()?;
                let loss = row
                    .iter()
                    .zip(coordinates.iter())
                    .map(|(a, z)| a * z)
                    .sum::<f64>();
                let delta = row[n..]
                    .iter()
                    .zip(derivative.iter())
                    .map(|(a, z)| a * z)
                    .sum::<f64>();
                contraction.product(loss, delta).ok_or_else(|| {
                    refuse("positive heat derivative contraction is unrepresentable")
                })?;
            }
            *value = 2.0
                * contraction
                    .value()
                    .ok_or_else(|| refuse("positive heat input derivative is unrepresentable"))?;
            if !value.is_finite() {
                return Err(refuse("positive heat input derivative is unrepresentable").into());
            }
        }
        poll()?;
        Ok(heat)
    }

    // Integrate the same positive square after subtracting one HELD scalar
    // from its first factor row. Its derivative is unchanged. This preserves
    // nearly matched outgoing wave energy without subtracting large energies.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_shifted_into(
        &self,
        sys: &PortHamiltonian,
        state: &[f64],
        input: &[f64],
        first_shift: f64,
        effort: &mut [f64],
        derivative: &mut [f64],
        coordinates: &mut [f64],
    ) -> Result<f64, PhsError> {
        let n = self.n;
        if state.len() != n
            || input.len() != self.m
            || effort.len() != n
            || derivative.len() != n
            || coordinates.len() != self.d
            || !finite(state)
            || !finite(input)
            || !first_shift.is_finite()
        {
            return Err(refuse(
                "positive heat requires complete finite state/input/scratch",
            ));
        }
        if self.root.is_empty() {
            if first_shift != 0.0 {
                return Err(refuse(
                    "constant shifted loss requires explicit interval power",
                ));
            }
            return Ok(0.0);
        }
        sys.storage.gradient(state, effort);
        self.evaluate_effort_shifted_into(sys, effort, input, first_shift, derivative, coordinates)
    }

    /// Integrate the original positive resistance square for
    /// `x' = (J-R)(Q x + held_effort) + G u`, with Q from preparation.
    /// The caller supplies `Q*x_initial + held_effort`, not grad(H) at the
    /// initial endpoint. For a held discrete gradient of the nonlinear
    /// remainder, the initial derivative still evolves as f'=((J-R)Q)f;
    /// the prepared loss factor and its complete physical nullspace therefore
    /// remain valid. No heat is obtained by subtracting storage or port work.
    ///
    /// This path does not evaluate storage, allocate scratch, or alter any
    /// factor. Inputs and both scratch extents must match the prepared owner.
    pub(super) fn evaluate_with_effort_into(
        &self,
        sys: &PortHamiltonian,
        initial_effort: &[f64],
        input: &[f64],
        derivative: &mut [f64],
        coordinates: &mut [f64],
    ) -> Result<f64, PhsError> {
        self.evaluate_effort_shifted_into(sys, initial_effort, input, 0.0, derivative, coordinates)
    }

    fn evaluate_effort_shifted_into(
        &self,
        sys: &PortHamiltonian,
        effort: &[f64],
        input: &[f64],
        first_shift: f64,
        derivative: &mut [f64],
        coordinates: &mut [f64],
    ) -> Result<f64, PhsError> {
        let n = self.n;
        if sys.n != n
            || sys.m != self.m
            || effort.len() != n
            || input.len() != self.m
            || derivative.len() != n
            || coordinates.len() != self.d
            || !finite(effort)
            || !finite(input)
            || !first_shift.is_finite()
        {
            return Err(refuse(
                "positive heat requires complete finite initial effort/input/scratch",
            ));
        }
        if self.root.is_empty() {
            if first_shift != 0.0 {
                return Err(refuse(
                    "constant shifted loss requires explicit interval power",
                ));
            }
            return Ok(0.0);
        }
        let root_rate = det::sqrt(self.rate);
        sys.vector_field_from_effort_into(effort, input, derivative)?;
        for i in 0..n {
            let loss = (0..n)
                .map(|j| self.resistance_root[i * n + j] * effort[j])
                .sum::<f64>();
            coordinates[i] = (loss - if i == 0 { first_shift } else { 0.0 }) / root_rate;
        }
        for i in 0..n {
            coordinates[n + i] = (0..n)
                .map(|j| self.forward[i * n + j] * derivative[j])
                .sum::<f64>()
                / self.rate;
        }
        if !finite(coordinates) {
            return Err(refuse("positive heat initial effort/rate is nonfinite"));
        }
        let mut value = 0.0;
        for row in self.root.chunks_exact(self.d) {
            let loss: f64 = row.iter().zip(coordinates.iter()).map(|(a, b)| a * b).sum();
            value += loss * loss;
        }
        if !value.is_finite() {
            return Err(refuse("physical resistance heat is unrepresentable"));
        }
        Ok(value)
    }
}

/// Common positive integral for an unchanged linear generator and original
/// squared output. For held input, f=x' obeys f'=A f even when A is singular.
/// With a=S*x/sqrt(rate), b=f/rate, a'=sqrt(rate)*S*b and b'=A*b.
/// The initial source/internal-force cancellation occurs before squaring.
pub(super) fn source_integral(
    flow: &[f64], loss_map: &[f64], n: usize, dt: f64,
) -> Result<(f64, Vec<f64>), PhsError> {
    let (rate, root, _) = source_integral_counted(flow, loss_map, n, dt)?;
    Ok((rate, root))
}

/// `source_integral` with the doublings of its chain, for the step whose energy balance reads them
/// (`PositiveHeat`); the source-loss cache has no balance to gate and keeps the two-value form.
pub(super) fn source_integral_counted(
    flow: &[f64], loss_map: &[f64], n: usize, dt: f64,
) -> Result<(f64, Vec<f64>, u32), PhsError> {
    let d = 2 * n;
    let mut rate = 1.0_f64;
    for i in 0..n {
        rate = rate
            .max((0..n).map(|j| flow[i * n + j].abs()).sum())
            .max((0..n).map(|j| flow[j * n + i].abs()).sum());
    }
    if !rate.is_finite() {
        return Err(refuse("positive heat coordinate rate is nonfinite"));
    }
    let root_rate = det::sqrt(rate);
    let mut generator = vec![0.0; d * d];
    let mut factor = vec![0.0; d * d];
    for i in 0..n {
        factor[i * d + i] = root_rate;
        for j in 0..n {
            generator[i * d + n + j] = root_rate * loss_map[i * n + j];
            generator[(n + i) * d + n + j] = flow[i * n + j];
        }
    }
    let (root, plain_doublings) = integral_root_counted(&generator, &factor, d, dt)?;
    Ok((rate, root, plain_doublings))
}

// Exact zero entries separate independent resistance components. A general
// full-C material block must not force a Foster graph's nullspace through an
// eigensolve, or set the absolute scale of a physically weak thermal block.
pub(crate) fn factor_resistance(resistance: &[f64], n: usize) -> Result<Vec<f64>, PhsError> {
    let mut root = vec![0.0; n * n];
    let mut seen = vec![false; n];
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut indices = vec![start];
        seen[start] = true;
        let mut next = 0;
        while next < indices.len() {
            let i = indices[next];
            next += 1;
            for j in 0..n {
                if !seen[j] && (resistance[i * n + j] != 0.0 || resistance[j * n + i] != 0.0) {
                    indices.push(j);
                    seen[j] = true;
                }
            }
        }
        indices.sort_unstable();
        let count = indices.len();
        let matrix: Vec<_> = indices
            .iter()
            .flat_map(|&i| indices.iter().map(move |&j| resistance[i * n + j]))
            .collect();
        let factor = if let Some(factor) = graph_root(&matrix, count)? {
            factor
        } else {
            fs_la::eigen::admit_jacobi_eigh(count)
                .map_err(|_| refuse("physical resistance factor exceeds Jacobi work capacity"))?;
            let scale = matrix.iter().fold(0.0_f64, |s, r| s.max(r.abs()));
            let normalized: Vec<_> = matrix.iter().map(|r| r / scale).collect();
            let (values, vectors) = checked_eigh(&normalized, count)?;
            if values.iter().any(|&value| value < 0.0) {
                return Err(refuse(
                    "physical heat resistance has an unresolved negative eigenvalue",
                ));
            }
            let mut factor = vec![0.0; count * count];
            for i in 0..count {
                let weight = det::sqrt(values[i]) * det::sqrt(scale);
                for j in 0..count {
                    factor[i * count + j] = weight * vectors[j * count + i];
                }
            }
            factor
        };
        check_resistance_root(&matrix, &factor, count)?;
        for (i, &row) in indices.iter().enumerate() {
            for (j, &column) in indices.iter().enumerate() {
                root[row * n + column] = factor[i * count + j];
            }
        }
    }
    Ok(root)
}

// Exact signed diagonal dominance supplies physical edge/ground squares:
// |R_ij| (e_i + sign(R_ij) e_j)^2 and (R_ii-sum_j |R_ij|) e_i^2.
// Every positive coefficient survives at its own absolute scale. No tolerance
// selects rank, rescues a negative remainder or changes the original R.
fn graph_root(resistance: &[f64], n: usize) -> Result<Option<Vec<f64>>, PhsError> {
    let mut grounds = vec![0.0; n];
    let mut count = 0;
    for i in 0..n {
        for j in 0..n {
            if resistance[i * n + j] != resistance[j * n + i] {
                return Ok(None);
            }
            if i != j {
                if i < j && resistance[i * n + j] != 0.0 {
                    count += 1;
                }
            }
        }
        let Some(ground) = nonnegative_ground(resistance, n, i) else {
            return Ok(None);
        };
        grounds[i] = ground;
        if grounds[i] > 0.0 {
            count += 1;
        }
    }
    // Forests and diagonal damping already fit in n rows. Denser passive
    // graphs use the existing QR owner to retain every edge in n coordinates.
    let mut rows = vec![0.0; count.max(n) * n];
    let mut row = 0;
    for i in 0..n {
        if grounds[i] > 0.0 {
            rows[row * n + i] = det::sqrt(grounds[i]);
            row += 1;
        }
        for j in i + 1..n {
            let value = resistance[i * n + j];
            if value != 0.0 {
                let weight = det::sqrt(value.abs());
                rows[row * n + i] = weight;
                rows[row * n + j] = if value < 0.0 { -weight } else { weight };
                row += 1;
            }
        }
    }
    let root = if count > n {
        compress(&rows, count, n)?
    } else {
        rows
    };
    Ok(Some(root))
}

// Grow an exact floating-point expansion of R_ii-sum_j |R_ij|. A rounded
// off-diagonal sum can otherwise conceal a negative ground below one ulp of
// the diagonal. Nonoverlapping expansion components are ordered by magnitude,
// so the last nonzero component supplies the exact represented residual sign.
fn nonnegative_ground(resistance: &[f64], n: usize, i: usize) -> Option<f64> {
    let mut expansion = vec![resistance[i * n + i]];
    for j in 0..n {
        if i == j || resistance[i * n + j] == 0.0 {
            continue;
        }
        let mut value = -resistance[i * n + j].abs();
        let mut next = Vec::with_capacity(expansion.len() + 1);
        for &part in &expansion {
            let (sum, error) = two_sum(value, part);
            if !sum.is_finite() || !error.is_finite() {
                return None;
            }
            if error != 0.0 {
                next.push(error);
            }
            value = sum;
        }
        if value != 0.0 {
            next.push(value);
        }
        expansion = next;
    }
    if expansion.last().is_some_and(|&value| value < 0.0) {
        return None;
    }
    let ground: f64 = expansion.iter().sum();
    (ground.is_finite() && ground >= 0.0).then_some(ground)
}

/// Constant of the normwise allowance for a factor of a matrix outside passive-graph form, in
/// units of n eps max|R_kl| (see `check_resistance_root`): the measured deviation is 0.017 of it.
const GENERAL_ROOT_BACKWARD_ERROR: f64 = 1.0;

/// Whether `graph_root` would decompose this matrix: symmetric, with every ground nonnegative.
fn passive_graph_form(resistance: &[f64], n: usize) -> bool {
    for i in 0..n {
        for j in 0..n {
            if resistance[i * n + j] != resistance[j * n + i] {
                return false;
            }
        }
        if nonnegative_ground(resistance, n, i).is_none() {
            return false;
        }
    }
    true
}

// Physical source rows already supply a positive factor; they have no
// eigensolver backward error. Hold every represented nonzero entry to its own
// scale even when another block of the matrix is not in passive-graph form.
// Otherwise a strong unrelated source could admit the complete omission of a
// weak resistor, or a different sign of one of its cross-coordinate products.
pub(crate) fn check_source_resistance_root(
    resistance: &[f64], root: &[f64], n: usize,
) -> Result<(), PhsError> {
    check_root_entries(resistance, root, n, 0.0)
}

pub(crate) fn check_resistance_root(resistance: &[f64], root: &[f64], n: usize) -> Result<(), PhsError> {
    // A matrix in passive-graph form (symmetric, every ground R_ii - sum_j |R_ij| nonnegative) has
    // an exact decomposition into edge and ground squares (`graph_root`) and keeps the
    // componentwise bound below. A symmetric matrix with a nonnegative diagonal (necessary for a
    // resistance) that is not in that form is factored by a symmetric eigensolve, which is
    // backward stable in the NORM: the computed eigenpairs are exact for R + E with
    // ||E||_2 <= p(n) u ||R||_2 (Golub and Van Loan, Matrix Computations, 4th ed., sections 8.3 and
    // 8.5 for symmetric QR and Jacobi, as stated to this change: the pages were not read here). A
    // componentwise bound asks of such a factor an entry it cannot give: at a structural zero of
    // the n = 17 laminar resistance (R_11 = 4.5e5) the Gram entry was 2.887e-11 off against an
    // allowance of 7.7e-12. For that class the allowance is raised to
    // GENERAL_ROOT_BACKWARD_ERROR * n * eps * max|R_kl|, 59 times that measured deviation (1.7e-9).
    // It never makes the bound stricter, and an entry the class cannot resolve below that level is
    // no longer certified there (a weak coupling under n eps max|R| in an eigen-factored component).
    // A negative diagonal or an asymmetry stays under the componentwise bound that refuses it.
    let symmetric = (0..n).all(|i| (0..n).all(|j| resistance[i * n + j] == resistance[j * n + i]));
    let general = symmetric
        && (0..n).all(|i| resistance[i * n + i] >= 0.0)
        && !passive_graph_form(resistance, n);
    let largest = resistance.iter().fold(0.0_f64, |s, r| s.max(r.abs()));
    let normwise_allowance = if general {
        GENERAL_ROOT_BACKWARD_ERROR * n as f64 * f64::EPSILON * largest
    } else {
        0.0
    };
    check_root_entries(resistance, root, n, normwise_allowance)
}

// At structural zeros, use the local product sum as the roundoff scale.
// Only factors recovered numerically from a matrix can have a nonzero
// normwise allowance; a source witness must resolve each nonzero entry.
fn check_root_entries(
    resistance: &[f64], root: &[f64], n: usize, normwise_allowance: f64,
) -> Result<(), PhsError> {
    for i in 0..n {
        for j in i..n {
            let mut gram = 0.0;
            let mut products = 0.0;
            for k in 0..n {
                let product = root[k * n + i] * root[k * n + j];
                gram += product;
                products += product.abs();
            }
            let magnitude = if resistance[i * n + j] != 0.0 {
                resistance[i * n + j].abs()
            } else {
                products
            };
            let allowance =
                (128.0 * n as f64 * f64::EPSILON * magnitude).max(normwise_allowance);
            if !gram.is_finite()
                || !magnitude.is_finite()
                || (gram - resistance[i * n + j]).abs() > allowance
            {
                return Err(refuse(
                    "physical resistance factor exceeds componentwise roundoff",
                ));
            }
        }
    }
    Ok(())
}

// QR's factors retain exact zero rows/columns without asking for numerical
// rank. A common scale protects its squared column norms from tiny absolute
// loss magnitudes; it does not discard small directions relative to others.
pub(crate) fn compress(rows: &[f64], height: usize, n: usize) -> Result<Vec<f64>, PhsError> {
    Ok(compress_paired(rows, None, height, n)?.0)
}

// Identical QR rotations may also act on a second observation. Keeping the
// two factors preserves a signed cross integral without expanding products
// that would lose small work under destructive source interference.
fn compress_paired(
    rows: &[f64], paired: Option<&[f64]>, height: usize, n: usize,
) -> Result<(Vec<f64>, Option<Vec<f64>>), PhsError> {
    let scale = rows.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    if !scale.is_finite() || paired.is_some_and(|p| p.len() != height * n || !finite(p)) {
        return Err(refuse("positive heat factor is nonfinite"));
    }
    if scale == 0.0 {
        return Ok((vec![0.0; n * n], paired.map(|_| vec![0.0; n * n])));
    }
    let normalized: Vec<_> = rows.iter().map(|x| x / scale).collect();
    let decomposition = qr(&normalized, height, n);
    let mut root = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            root[i * n + j] = scale * decomposition.r(i, j);
        }
    }
    if !finite(&root) {
        return Err(refuse("positive heat QR factor is nonfinite"));
    }
    let other = if let Some(paired) = paired {
        let mut result = vec![0.0; n * n];
        let mut column = vec![0.0; height];
        for j in 0..n {
            for i in 0..height {
                column[i] = paired[i * n + j];
            }
            decomposition.apply_qt(&mut column);
            for i in 0..n {
                result[i * n + j] = column[i];
            }
        }
        if !finite(&result) {
            return Err(refuse("paired power factor is nonfinite"));
        }
        Some(result)
    } else {
        None
    };
    Ok((root, other))
}

pub(super) fn integral_root_counted(
    generator: &[f64],
    factor: &[f64],
    n: usize,
    dt: f64,
) -> Result<(Vec<f64>, u32), PhsError> {
    let (root, _, plain_doublings) = integral_factors(generator, factor, None, n, dt)?;
    Ok((root, plain_doublings))
}

pub(super) fn integral_cross_root_counted(
    generator: &[f64],
    left: &[f64],
    right: &[f64],
    n: usize,
    dt: f64,
) -> Result<(Vec<f64>, Vec<f64>, u32), PhsError> {
    let (left, right, plain_doublings) = integral_factors(generator, left, Some(right), n, dt)?;
    Ok((
        left,
        right.expect("paired integral retains its second factor"),
        plain_doublings,
    ))
}

/// A priori relative rounding bound of the plain `f64` QR doubling chain on
/// `W = L^T L` (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
/// §§3.1 & 19.3; companion to `gramian::doubling_rounding_bound`, bead `frankensim-hmsd3`).
///
/// Each doubling squares `E <- E E` (`gamma_n`), forms `L E` (`gamma_n`), and
/// Householder-compresses the `2n x n` stack `[L; L E]` (`gamma_{2n}` column backward
/// error). Carrying the prior perturbation through `s` doublings (`scale = 2^-s`) and
/// squaring `||L z||^2` yields `2 (2^s - 1) (gamma_n + gamma_{2n})`.
pub(super) fn qr_doubling_rounding_bound(scale: f64, n: usize) -> f64 {
    let u = 0.5 * f64::EPSILON;
    let nu = n as f64 * u;
    let two_nu = 2.0 * nu;
    if two_nu >= 1.0 {
        return f64::INFINITY;
    }
    let gamma_n = nu / (1.0 - nu);
    let gamma_2n = two_nu / (1.0 - two_nu);
    2.0 * (1.0 / scale - 1.0) * (gamma_n + gamma_2n)
}

/// Doublings of the positive-heat Gramian chain for `generator` over `dt`: the scaling loop of
/// `integral_factors`, kept in one place so that the energy-balance gate reads the count the
/// chain used. The chain is plain f64 and its rounding grows as 2^s eps (see `HEAT_CHAIN_ROUNDING`
/// in linear_exact.rs).
pub(super) fn scaling_doublings(generator: &[f64], n: usize, dt: f64) -> Result<u32, PhsError> {
    let mut norm = 0.0_f64;
    for i in 0..n {
        let row: f64 = (0..n).map(|j| (dt * generator[i * n + j]).abs()).sum();
        let column: f64 = (0..n).map(|j| (dt * generator[j * n + i]).abs()).sum();
        norm = norm.max(row).max(column);
    }
    if !norm.is_finite() {
        return Err(refuse("positive heat operator is nonfinite"));
    }
    let mut scale = 1.0;
    let mut doublings = 0_u32;
    while norm * scale > 0.25 {
        if doublings == 48 {
            return Err(refuse("positive heat scaling exceeds 48 doublings"));
        }
        scale *= 0.5;
        doublings += 1;
    }
    Ok(doublings)
}

fn integral_factors(
    generator: &[f64],
    factor: &[f64],
    paired: Option<&[f64]>,
    n: usize,
    dt: f64,
) -> Result<(Vec<f64>, Option<Vec<f64>>, u32), PhsError> {
    if !finite(factor) || paired.is_some_and(|p| p.len() != n * n || !finite(p)) {
        return Err(refuse("positive heat operator is nonfinite"));
    }
    let doublings = scaling_doublings(generator, n, dt)?;
    let mut scale = 1.0;
    for _ in 0..doublings {
        scale *= 0.5;
    }
    if qr_doubling_rounding_bound(scale, n) > EXACT_BALANCE_RELATIVE {
        let (root, other) =
            compensated_integral_factors(generator, factor, paired, n, dt * scale, doublings)?;
        return Ok((root, other, 0));
    }
    let (root, other) =
        plain_integral_factors(generator, factor, paired, n, dt * scale, doublings)?;
    Ok((root, other, doublings))
}

fn plain_integral_factors(
    generator: &[f64],
    factor: &[f64],
    paired: Option<&[f64]>,
    n: usize,
    h: f64,
    doublings: u32,
) -> Result<(Vec<f64>, Option<Vec<f64>>), PhsError> {
    let a: Vec<_> = generator.iter().map(|x| h * x).collect();
    let mut transition = exponential(&a, n)?;
    // Eight-point Gauss on ||A h|| <= 1/4: the first omitted degree is 16.
    // The exponential product's truncation is below f64 roundoff at this norm;
    // quadrature weights remain positive, unlike an expanded Lyapunov series.
    const NODES: [f64; 8] = [
        -0.9602898564975363,
        -0.7966664774136267,
        -0.525532409916329,
        -0.1834346424956498,
        0.1834346424956498,
        0.525532409916329,
        0.7966664774136267,
        0.9602898564975363,
    ];
    const WEIGHTS: [f64; 8] = [
        0.1012285362903763,
        0.2223810344533745,
        0.3137066458778873,
        0.362683783378362,
        0.362683783378362,
        0.3137066458778873,
        0.2223810344533745,
        0.1012285362903763,
    ];
    let mut samples = vec![0.0; 8 * n * n];
    let mut paired_samples = paired.map(|_| vec![0.0; 8 * n * n]);
    for k in 0..8 {
        let node = 0.5 * (1.0 + NODES[k]);
        let at: Vec<_> = a.iter().map(|x| node * x).collect();
        let map = exponential(&at, n)?;
        let output = product(factor, &map, n);
        let weight = det::sqrt(h) * det::sqrt(0.5 * WEIGHTS[k]);
        for (target, value) in samples[k * n * n..(k + 1) * n * n].iter_mut().zip(output) {
            *target = weight * value;
        }
        if let (Some(factor), Some(samples)) = (paired, paired_samples.as_mut()) {
            let output = product(factor, &map, n);
            for (target, value) in samples[k * n * n..(k + 1) * n * n].iter_mut().zip(output) {
                *target = weight * value;
            }
        }
    }
    let (mut root, mut other) = compress_paired(&samples, paired_samples.as_deref(), 8 * n, n)?;
    for _ in 0..doublings {
        // W(2h)=W(h)+E(h)^T W(h) E(h): QR of [L; L E], never a
        // Gram matrix or exp(-A h). Stiff passive relaxation stays bounded.
        let advanced = product(&root, &transition, n);
        let mut stacked = Vec::with_capacity(2 * n * n);
        stacked.extend_from_slice(&root);
        stacked.extend_from_slice(&advanced);
        let paired_stacked = other.as_ref().map(|other| {
            let advanced = product(other, &transition, n);
            let mut stacked = Vec::with_capacity(2 * n * n);
            stacked.extend_from_slice(other);
            stacked.extend_from_slice(&advanced);
            stacked
        });
        (root, other) = compress_paired(&stacked, paired_stacked.as_deref(), 2 * n, n)?;
        transition = product(&transition, &transition, n);
        if !finite(&transition) {
            return Err(refuse("positive heat transition overflows"));
        }
    }
    Ok((root, other))
}

type Dd = (f64, f64);

const DD_ZERO: Dd = (0.0, 0.0);

/// Positive half of the 10-point Gauss-Legendre rule on `[-1, 1]` in normalized
/// double-double precision (60-digit Newton-Raphson; moment error `<= 1.5e-32`
/// through degree 19; truncation on `||A h|| <= 1/4` is `< 1e-36`).
const GL10_POS_DD: [(Dd, Dd); 5] = [
    (
        (0.148_874_338_981_631_22, -4.821_077_058_513_158_5e-18),
        (0.295_524_224_714_752_87, 1.492_674_862_019_487_3e-19),
    ),
    (
        (0.433_395_394_129_247_2, -2.260_021_469_952_686_7e-17),
        (0.269_266_719_309_996_35, 5.461_783_364_364_092e-18),
    ),
    (
        (0.679_409_568_299_024_4, -2.935_488_995_380_554_4e-17),
        (0.219_086_362_515_982_04, 2.407_787_303_499_463_5e-18),
    ),
    (
        (0.865_063_366_688_984_5, -2.561_358_899_462_181e-17),
        (0.149_451_349_150_580_6, 6.257_139_381_592_662e-18),
    ),
    (
        (0.973_906_528_517_171_7, -2.335_297_173_653_550_8e-17),
        (0.066_671_344_308_688_14, -3.981_897_278_437_097e-19),
    ),
];

#[inline]
fn dd_sub(a: Dd, b: Dd) -> Dd {
    dd_add(a, (-b.0, -b.1))
}

#[inline]
fn dd_div_dd(a: Dd, b: Dd) -> Dd {
    let q1 = a.0 / b.0;
    let r1 = dd_sub(a, dd_mul_plain(b, q1));
    let q2 = r1.0 / b.0;
    let r2 = dd_sub(r1, dd_mul_plain(b, q2));
    let q3 = r2.0 / b.0;
    let s = quick_two_sum(q1, q2);
    dd_add(s, (q3, 0.0))
}

#[inline]
fn dd_finite(v: &[Dd]) -> bool {
    v.iter().all(|x| x.0.is_finite() && x.1.is_finite())
}

/// Reusable double-double scratch for compensated Gauss-Legendre + Householder QR
/// doubling, shared by `positive_heat::compensated_integral_factors` and
/// `scratch::eval_source_loss_into` so warm stiff calls allocate zero heap bytes.
#[derive(Default)]
pub(super) struct CompensatedQrScratch {
    a: Vec<Dd>,
    at: Vec<Dd>,
    transition: Vec<Dd>,
    map: Vec<Dd>,
    out: Vec<Dd>,
    f_dd: Vec<Dd>,
    samples: Vec<Dd>,
    root: Vec<Dd>,
    advanced: Vec<Dd>,
    exp_term: Vec<Dd>,
    exp_tmp: Vec<Dd>,
    v: Vec<Dd>,
    v_bot: Vec<Dd>,
}

#[cfg(test)]
impl CompensatedQrScratch {
    fn capacity_snapshot(&self) -> [usize; 13] {
        [
            self.a.capacity(),
            self.at.capacity(),
            self.transition.capacity(),
            self.map.capacity(),
            self.out.capacity(),
            self.f_dd.capacity(),
            self.samples.capacity(),
            self.root.capacity(),
            self.advanced.capacity(),
            self.exp_term.capacity(),
            self.exp_tmp.capacity(),
            self.v.capacity(),
            self.v_bot.capacity(),
        ]
    }
}

#[inline]
fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((exp + 1023) as u64) << 52)
}

#[inline]
fn pow2_exp_clamped(max_abs: f64) -> i32 {
    let biased = ((max_abs.to_bits() >> 52) & 0x7ff) as i32;
    (biased - 1023).clamp(-900, 900)
}

#[inline]
fn scale_dd(x: Dd, pow2: f64) -> Dd {
    (x.0 * pow2, x.1 * pow2)
}

fn apply_pow2_exp(mut x: Dd, mut exp: i32) -> Dd {
    let up = pow2_f64(900);
    let dn = pow2_f64(-900);
    while exp > 900 {
        x = (x.0 * up, x.1 * up);
        exp -= 900;
    }
    while exp < -900 {
        x = (x.0 * dn, x.1 * dn);
        exp += 900;
    }
    scale_dd(x, pow2_f64(exp))
}

/// Exact `two_prod(h, g)` shielded against Veltkamp split overflow when
/// `|g| > 1e153` and `|h| < 1e-153` with `|h * g| <= 0.25`.
#[inline]
fn two_prod_safe(h: f64, g: f64) -> Dd {
    if h == 0.0 || g == 0.0 {
        return DD_ZERO;
    }
    let e = pow2_exp_clamped(g.abs());
    if e.abs() <= 450 {
        return two_prod(h, g);
    }
    two_prod(h * pow2_f64(e), g * pow2_f64(-e))
}

fn dd_sqrt_unit(a: Dd) -> Dd {
    if a.0 <= 0.0 {
        return DD_ZERO;
    }
    let x = det::sqrt(a.0);
    let rem = dd_sub(a, two_prod(x, x));
    dd_add((x, 0.0), dd_div(rem, 2.0 * x))
}

fn dd_sqrt_scaled(a: Dd) -> Dd {
    if a.0 <= 0.0 {
        return DD_ZERO;
    }
    let even_exp = (pow2_exp_clamped(a.0) & !1).clamp(-900, 900);
    let s = dd_sqrt_unit(scale_dd(a, pow2_f64(-even_exp)));
    scale_dd(s, pow2_f64(even_exp / 2))
}

fn rebalance_dd(mat: &mut [Dd], exp_acc: &mut i32) {
    let max_abs = mat.iter().fold(0.0_f64, |m, x| m.max(x.0.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return;
    }
    let e = pow2_exp_clamped(max_abs);
    if e.abs() >= 120 {
        let inv = pow2_f64(-e);
        for x in mat.iter_mut() {
            *x = scale_dd(*x, inv);
        }
        *exp_acc += e;
    }
}

fn dd_matmul_into(out: &mut Vec<Dd>, a: &[Dd], b: &[Dd], n: usize) {
    out.resize(n * n, DD_ZERO);
    out.fill(DD_ZERO);
    for i in 0..n {
        for k in 0..n {
            let left = a[i * n + k];
            if left.0 == 0.0 && left.1 == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] = dd_add(out[i * n + j], dd_mul(left, b[k * n + j]));
            }
        }
    }
}

fn dd_matmul(a: &[Dd], b: &[Dd], n: usize) -> Vec<Dd> {
    let mut out = Vec::new();
    dd_matmul_into(&mut out, a, b, n);
    out
}

fn dd_upper_matmul_into(out: &mut Vec<Dd>, r: &[Dd], b: &[Dd], n: usize) {
    out.resize(n * n, DD_ZERO);
    out.fill(DD_ZERO);
    for i in 0..n {
        for k in i..n {
            let left = r[i * n + k];
            if left.0 == 0.0 && left.1 == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] = dd_add(out[i * n + j], dd_mul(left, b[k * n + j]));
            }
        }
    }
}

fn dd_exp_small_into(
    out: &mut Vec<Dd>,
    a: &[Dd],
    n: usize,
    term: &mut Vec<Dd>,
    tmp: &mut Vec<Dd>,
) -> Result<(), PhsError> {
    let nn = n * n;
    out.resize(nn, DD_ZERO);
    out.fill(DD_ZERO);
    for i in 0..n {
        out[i * n + i] = (1.0, 0.0);
    }
    term.resize(nn, DD_ZERO);
    term.copy_from_slice(out);
    let tol = 0.25 * f64::EPSILON * f64::EPSILON;
    for order in 1..=32_u32 {
        dd_matmul_into(tmp, term, a, n);
        core::mem::swap(term, tmp);
        let denom = f64::from(order);
        let mut max_term = 0.0_f64;
        let mut max_sum = 0.0_f64;
        for (s, t) in out.iter_mut().zip(term.iter_mut()) {
            *t = dd_div(*t, denom);
            *s = dd_add(*s, *t);
            max_term = max_term.max(t.0.abs());
            max_sum = max_sum.max(s.0.abs());
        }
        if !dd_finite(out) || !dd_finite(term) {
            return Err(refuse("positive heat exponential is nonfinite"));
        }
        if max_term <= tol * max_sum {
            return Ok(());
        }
    }
    Err(refuse(
        "compensated positive heat exponential did not converge in 32 terms",
    ))
}

#[inline]
fn fold_max_finite(acc: f64, x: Dd) -> Option<f64> {
    if !x.0.is_finite() || !x.1.is_finite() {
        return None;
    }
    Some(acc.max(x.0.abs()))
}

fn apply_dense_reflector_dd(
    mat: &mut [Dd],
    height: usize,
    n: usize,
    j: usize,
    col_start: usize,
    v: &[Dd],
    beta: Dd,
) -> Result<(), PhsError> {
    let len = height - j;
    for c in col_start..n {
        let mut c_max = 0.0_f64;
        for r in 0..len {
            let Some(next) = fold_max_finite(c_max, mat[(j + r) * n + c]) else {
                return Err(refuse("positive heat QR factor is nonfinite"));
            };
            c_max = next;
        }
        if c_max == 0.0 {
            continue;
        }
        let ce = pow2_exp_clamped(c_max);
        let cinv = pow2_f64(-ce);
        let cp2 = pow2_f64(ce);
        let mut dot = DD_ZERO;
        for (r, &vr) in v.iter().enumerate() {
            dot = dd_add(dot, dd_mul(vr, scale_dd(mat[(j + r) * n + c], cinv)));
        }
        let s = dd_mul(beta, dot);
        for (r, &vr) in v.iter().enumerate() {
            let cur = scale_dd(mat[(j + r) * n + c], cinv);
            mat[(j + r) * n + c] = scale_dd(dd_sub(cur, dd_mul(s, vr)), cp2);
        }
    }
    Ok(())
}

/// Full double-double Householder QR of a `height x n` stack with per-column
/// exact power-of-2 scaling (preserves decoupled scales across `[1e-300, 1e300]`).
fn compress_dense_paired_dd_into(
    rows: &mut [Dd],
    mut paired: Option<&mut [Dd]>,
    height: usize,
    n: usize,
    v: &mut Vec<Dd>,
    root: &mut Vec<Dd>,
) -> Result<Option<Vec<Dd>>, PhsError> {
    if !dd_finite(rows) || paired.as_deref().is_some_and(|p| !dd_finite(p)) {
        return Err(refuse("positive heat factor is nonfinite"));
    }
    v.resize(height, DD_ZERO);
    for j in 0..n {
        let len = height - j;
        let mut col_max = 0.0_f64;
        for r in 0..len {
            let Some(next) = fold_max_finite(col_max, rows[(j + r) * n + j]) else {
                return Err(refuse("positive heat QR factor is nonfinite"));
            };
            col_max = next;
        }
        if col_max == 0.0 {
            continue;
        }
        let e = pow2_exp_clamped(col_max);
        let inv = pow2_f64(-e);
        let p2 = pow2_f64(e);
        let x0 = scale_dd(rows[j * n + j], inv);
        let mut lower_sq = DD_ZERO;
        for r in 1..len {
            let xr = scale_dd(rows[(j + r) * n + j], inv);
            v[r] = xr;
            lower_sq = dd_add(lower_sq, dd_mul(xr, xr));
        }
        if lower_sq.0 == 0.0 {
            continue;
        }
        let norm = dd_sqrt_unit(dd_add(dd_mul(x0, x0), lower_sq));
        let alpha = if x0.0 >= 0.0 {
            (-norm.0, -norm.1)
        } else {
            norm
        };
        let v0 = dd_sub(x0, alpha);
        v[0] = v0;
        let v_sq = dd_add(dd_mul(v0, v0), lower_sq);
        let beta = dd_div_dd((2.0, 0.0), v_sq);
        rows[j * n + j] = scale_dd(alpha, p2);
        for r in 1..len {
            rows[(j + r) * n + j] = DD_ZERO;
        }
        let vj = &v[..len];
        apply_dense_reflector_dd(rows, height, n, j, j + 1, vj, beta)?;
        if let Some(p) = paired.as_deref_mut() {
            apply_dense_reflector_dd(p, height, n, j, 0, vj, beta)?;
        }
    }
    root.resize(n * n, DD_ZERO);
    root.fill(DD_ZERO);
    for i in 0..n {
        for j in i..n {
            root[i * n + j] = rows[i * n + j];
        }
    }
    if !dd_finite(root) {
        return Err(refuse("positive heat QR factor is nonfinite"));
    }
    let other = if let Some(p) = paired {
        let out = p[..n * n].to_vec();
        if !dd_finite(&out) {
            return Err(refuse("paired power factor is nonfinite"));
        }
        Some(out)
    } else {
        None
    };
    Ok(other)
}

#[allow(clippy::too_many_arguments)]
fn apply_tri_reflector_dd(
    top: &mut [Dd],
    bot: &mut [Dd],
    n: usize,
    j: usize,
    col_start: usize,
    v0: Dd,
    v_bot: &[Dd],
    beta: Dd,
) -> Result<(), PhsError> {
    for c in col_start..n {
        let Some(mut c_max) = fold_max_finite(0.0, top[j * n + c]) else {
            return Err(refuse("positive heat QR factor is nonfinite"));
        };
        for r in 0..n {
            let Some(next) = fold_max_finite(c_max, bot[r * n + c]) else {
                return Err(refuse("positive heat QR factor is nonfinite"));
            };
            c_max = next;
        }
        if c_max == 0.0 {
            continue;
        }
        let ce = pow2_exp_clamped(c_max);
        let cinv = pow2_f64(-ce);
        let cp2 = pow2_f64(ce);
        let t0 = scale_dd(top[j * n + c], cinv);
        let mut dot = dd_mul(v0, t0);
        for (r, &vr) in v_bot.iter().enumerate() {
            dot = dd_add(dot, dd_mul(vr, scale_dd(bot[r * n + c], cinv)));
        }
        let s = dd_mul(beta, dot);
        top[j * n + c] = scale_dd(dd_sub(t0, dd_mul(s, v0)), cp2);
        for (r, &vr) in v_bot.iter().enumerate() {
            let br = scale_dd(bot[r * n + c], cinv);
            bot[r * n + c] = scale_dd(dd_sub(br, dd_mul(s, vr)), cp2);
        }
    }
    Ok(())
}

/// Structured double-double Householder QR of `[R; B]` where `R` (`top`) is
/// `n x n` upper triangular and `B` (`bot`) is `n x n` dense. Reflector `j`
/// acts only on row `j` of `top` and rows `0..n` of `bot`, preserving strict
/// upper triangularity of `top` in half the operations of dense `2n x n` QR.
fn compress_tri_stack_dd(
    top: &mut [Dd],
    bot: &mut [Dd],
    mut paired: Option<(&mut [Dd], &mut [Dd])>,
    n: usize,
    v_bot: &mut [Dd],
) -> Result<(), PhsError> {
    if !dd_finite(top) || !dd_finite(bot) {
        return Err(refuse("positive heat QR factor is nonfinite"));
    }
    if paired
        .as_ref()
        .is_some_and(|(pt, pb)| !dd_finite(pt) || !dd_finite(pb))
    {
        return Err(refuse("paired power factor is nonfinite"));
    }
    for j in 0..n {
        let Some(mut col_max) = fold_max_finite(0.0, top[j * n + j]) else {
            return Err(refuse("positive heat QR factor is nonfinite"));
        };
        for r in 0..n {
            let Some(next) = fold_max_finite(col_max, bot[r * n + j]) else {
                return Err(refuse("positive heat QR factor is nonfinite"));
            };
            col_max = next;
        }
        if col_max == 0.0 {
            continue;
        }
        let e = pow2_exp_clamped(col_max);
        let inv = pow2_f64(-e);
        let p2 = pow2_f64(e);
        let x0 = scale_dd(top[j * n + j], inv);
        let mut lower_sq = DD_ZERO;
        for r in 0..n {
            let xr = scale_dd(bot[r * n + j], inv);
            v_bot[r] = xr;
            lower_sq = dd_add(lower_sq, dd_mul(xr, xr));
        }
        if lower_sq.0 == 0.0 {
            continue;
        }
        let norm = dd_sqrt_unit(dd_add(dd_mul(x0, x0), lower_sq));
        let alpha = if x0.0 >= 0.0 {
            (-norm.0, -norm.1)
        } else {
            norm
        };
        let v0 = dd_sub(x0, alpha);
        let v_sq = dd_add(dd_mul(v0, v0), lower_sq);
        let beta = dd_div_dd((2.0, 0.0), v_sq);
        top[j * n + j] = scale_dd(alpha, p2);
        for r in 0..n {
            bot[r * n + j] = DD_ZERO;
        }
        apply_tri_reflector_dd(top, bot, n, j, j + 1, v0, v_bot, beta)?;
        if let Some((pt, pb)) = paired.as_mut() {
            apply_tri_reflector_dd(pt, pb, n, j, 0, v0, v_bot, beta)?;
        }
    }
    if !dd_finite(top) {
        return Err(refuse("positive heat QR factor is nonfinite"));
    }
    if paired.as_ref().is_some_and(|(pt, _)| !dd_finite(pt)) {
        return Err(refuse("paired power factor is nonfinite"));
    }
    Ok(())
}

/// Core double-double Gauss-Legendre + structured `[R; B]` Householder QR doubling
/// writing the rounded `f64` upper-triangular root into `root_out` with zero heap
/// allocations on warm unpaired calls (`paired.is_none()`).
#[allow(clippy::too_many_arguments)]
fn compensated_integral_factors_into(
    generator: &[f64],
    factor: &[f64],
    paired: Option<&[f64]>,
    n: usize,
    h: f64,
    doublings: u32,
    sc: &mut CompensatedQrScratch,
    root_out: &mut Vec<f64>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Option<Vec<f64>>, PreparedStepError> {
    if cancelled() {
        return Err(PreparedStepError::Cancelled);
    }
    let nn = n * n;
    sc.a.resize(nn, DD_ZERO);
    for (dst, &g) in sc.a.iter_mut().zip(generator) {
        *dst = two_prod_safe(h, g);
    }
    if !dd_finite(&sc.a) {
        return Err(refuse("positive heat operator is nonfinite").into());
    }
    dd_exp_small_into(&mut sc.transition, &sc.a, n, &mut sc.exp_term, &mut sc.exp_tmp)?;

    let mut root_exp = 0_i32;
    sc.f_dd.resize(nn, DD_ZERO);
    for (dst, &x) in sc.f_dd.iter_mut().zip(factor) {
        *dst = (x, 0.0);
    }
    rebalance_dd(&mut sc.f_dd, &mut root_exp);

    let mut paired_exp = 0_i32;
    let mut p_dd: Option<Vec<Dd>> = paired.map(|p| {
        let mut v: Vec<Dd> = p.iter().map(|&x| (x, 0.0)).collect();
        rebalance_dd(&mut v, &mut paired_exp);
        v
    });

    // Pull out even power-of-2 scale of `h` so quadrature weights stay O(1).
    let h_even = if h > 0.0 {
        (pow2_exp_clamped(h) & !1).clamp(-900, 900)
    } else {
        0
    };
    let h_scaled = h * pow2_f64(-h_even);
    root_exp += h_even / 2;
    if p_dd.is_some() {
        paired_exp += h_even / 2;
    }

    sc.samples.resize(10 * nn, DD_ZERO);
    let mut paired_samples = p_dd.as_ref().map(|_| vec![DD_ZERO; 10 * nn]);
    sc.at.resize(nn, DD_ZERO);
    for (pair_idx, &(xk, wk)) in GL10_POS_DD.iter().enumerate() {
        if cancelled() {
            return Err(PreparedStepError::Cancelled);
        }
        let half_w = (0.5 * wk.0, 0.5 * wk.1);
        let weight = dd_sqrt_scaled(dd_mul_plain(half_w, h_scaled));
        let nodes = [
            scale_dd(dd_sub((1.0, 0.0), xk), 0.5),
            scale_dd(dd_add((1.0, 0.0), xk), 0.5),
        ];
        for (side, node) in nodes.into_iter().enumerate() {
            let slot = 2 * pair_idx + side;
            for (dst, &ai) in sc.at.iter_mut().zip(&sc.a) {
                *dst = dd_mul(node, ai);
            }
            dd_exp_small_into(&mut sc.map, &sc.at, n, &mut sc.exp_term, &mut sc.exp_tmp)?;
            dd_matmul_into(&mut sc.out, &sc.f_dd, &sc.map, n);
            for (dst, &val) in sc.samples[slot * nn..(slot + 1) * nn]
                .iter_mut()
                .zip(&sc.out)
            {
                *dst = dd_mul(weight, val);
            }
            if let (Some(pf), Some(ps)) = (p_dd.as_deref(), paired_samples.as_deref_mut()) {
                dd_matmul_into(&mut sc.out, pf, &sc.map, n);
                for (dst, &val) in ps[slot * nn..(slot + 1) * nn].iter_mut().zip(&sc.out) {
                    *dst = dd_mul(weight, val);
                }
            }
        }
    }
    let _ = p_dd.take();

    let mut other = compress_dense_paired_dd_into(
        &mut sc.samples,
        paired_samples.as_deref_mut(),
        10 * n,
        n,
        &mut sc.v,
        &mut sc.root,
    )?;
    sc.v_bot.resize(n, DD_ZERO);
    for step in 0..doublings {
        if cancelled() {
            return Err(PreparedStepError::Cancelled);
        }
        rebalance_dd(&mut sc.root, &mut root_exp);
        dd_upper_matmul_into(&mut sc.advanced, &sc.root, &sc.transition, n);
        if !dd_finite(&sc.advanced) {
            return Err(refuse("positive heat QR factor is nonfinite").into());
        }
        let mut other_adv = other.as_deref_mut().map(|o| {
            rebalance_dd(o, &mut paired_exp);
            dd_matmul(o, &sc.transition, n)
        });
        if other_adv.as_deref().is_some_and(|b| !dd_finite(b)) {
            return Err(refuse("paired power factor is nonfinite").into());
        }
        let paired_refs = other.as_deref_mut().zip(other_adv.as_deref_mut());
        compress_tri_stack_dd(&mut sc.root, &mut sc.advanced, paired_refs, n, &mut sc.v_bot)?;
        if step + 1 < doublings {
            dd_matmul_into(&mut sc.out, &sc.transition, &sc.transition, n);
            core::mem::swap(&mut sc.transition, &mut sc.out);
            if !dd_finite(&sc.transition) {
                return Err(refuse("positive heat transition overflows").into());
            }
        }
    }

    root_out.resize(nn, 0.0);
    for (dst, &x) in root_out.iter_mut().zip(&sc.root) {
        *dst = apply_pow2_exp(x, root_exp).0;
    }
    if !finite(root_out) {
        return Err(refuse("positive heat QR factor is nonfinite").into());
    }
    let other_f64 = if let Some(o) = other {
        let out: Vec<f64> = o
            .into_iter()
            .map(|x| apply_pow2_exp(x, paired_exp).0)
            .collect();
        if !finite(&out) {
            return Err(refuse("paired power factor is nonfinite").into());
        }
        Some(out)
    } else {
        None
    };
    Ok(other_f64)
}

/// Zero-allocation warm entry point used by `scratch::eval_source_loss_into`
/// when `qr_doubling_rounding_bound(scale, n) > EXACT_BALANCE_RELATIVE`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compensated_integral_root_into(
    generator: &[f64],
    factor: &[f64],
    n: usize,
    h: f64,
    doublings: u32,
    sc: &mut CompensatedQrScratch,
    root_out: &mut Vec<f64>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(), PreparedStepError> {
    let _ = compensated_integral_factors_into(
        generator, factor, None, n, h, doublings, sc, root_out, cancelled,
    )?;
    Ok(())
}

/// Double-double companion to `plain_integral_factors` (bead `frankensim-hmsd3`):
/// 10-point Gauss-Legendre in 106-bit arithmetic on `||A h|| <= 1/4`, followed
/// by structured double-double Householder QR doubling and a single round to `f64`.
fn compensated_integral_factors(
    generator: &[f64],
    factor: &[f64],
    paired: Option<&[f64]>,
    n: usize,
    h: f64,
    doublings: u32,
) -> Result<(Vec<f64>, Option<Vec<f64>>), PhsError> {
    let mut sc = CompensatedQrScratch::default();
    let mut root_out = Vec::new();
    match compensated_integral_factors_into(
        generator,
        factor,
        paired,
        n,
        h,
        doublings,
        &mut sc,
        &mut root_out,
        &mut || false,
    ) {
        Ok(other) => Ok((root_out, other)),
        Err(PreparedStepError::Solver(err)) => Err(err),
        Err(PreparedStepError::Cancelled) => unreachable!("infallible cancellation predicate"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{QuadraticStorage, linear_exact::{LinearSplitBudget, split_quadratic}};

    #[test]
    fn a_matrix_outside_graph_form_is_held_to_the_normwise_bound_of_its_eigen_factor() {
        // Ground 1 - 2 < 0: not a passive graph, so the factor comes from the eigensolve.
        let (r, n) = (vec![1.0, 2.0, 2.0, 5.0], 2);
        assert!(!passive_graph_form(&r, n));
        let root = factor_resistance(&r, n).unwrap();
        check_resistance_root(&r, &root, n).unwrap();
        // One factor entry moved by 1e-6 relative is still refused.
        for k in 0..n * n {
            if root[k].abs() > 1e-3 {
                let mut bent = root.clone();
                bent[k] *= 1.0 + 1e-6;
                assert!(check_resistance_root(&r, &bent, n).is_err(), "entry {k}");
            }
        }
    }

    #[test]
    fn a_negative_diagonal_stays_under_the_componentwise_bound() {
        // A large unrelated entry cannot conceal unsupported negative tiny heat: 1e-200 is far below
        // n eps max|R|, so the normwise allowance must not reach this matrix.
        let (r, n) = (vec![1.0, 0.0, 0.0, -1e-200], 2);
        assert!(check_resistance_root(&r, &[1.0, 0.0, 0.0, 0.0], n).is_err());
    }

    #[test]
    fn a_passive_graph_keeps_the_componentwise_bound() {
        let (r, n) = (vec![3.0, -1.0, -1.0, 3.0], 2);
        assert!(passive_graph_form(&r, n));
        let root = factor_resistance(&r, n).unwrap();
        check_resistance_root(&r, &root, n).unwrap();
        let mut bent = root.clone();
        bent[0] *= 1.0 + 1e-6;
        assert!(check_resistance_root(&r, &bent, n).is_err());
    }

    #[test]
    fn held_effort_offset_integrates_the_original_resistance_square() {
        // x'=-r*(q*x+fbar)+u, e=q*x+fbar. The physical effort follows
        // e(t)=u/r+(e0-u/r)*exp(-r*q*t), regardless of the storage gradient
        // at x0. Integrate this analytical square, not an energy remainder.
        let (q, r, dt, input, effort0) = (2.0_f64, 0.3_f64, 0.7_f64, 0.5_f64, -2.0_f64);
        let sys = PortHamiltonian::new(1, 1, vec![0.0], vec![r], vec![1.0],
            Box::new(QuadraticStorage::new(vec![q], 1).unwrap())).unwrap();
        let split = split_quadratic(&sys, LinearSplitBudget {
            max_modes: 1, max_omega_dt: core::f64::consts::PI,
        }).unwrap();
        let heat = PositiveHeat::new(&sys, &split, dt, &[r]).unwrap();
        let (mut derivative, mut coordinates) = ([0.0], [0.0; 2]);
        let actual = heat.evaluate_with_effort_into(&sys, &[effort0], &[input],
            &mut derivative, &mut coordinates).unwrap();
        let equilibrium = input/r;
        let deviation = effort0-equilibrium;
        let rate = r*q;
        let first = -(-rate*dt).exp_m1()/rate;
        let second = -(-2.0*rate*dt).exp_m1()/(2.0*rate);
        let expected = r*(equilibrium*equilibrium*dt
            + 2.0*equilibrium*deviation*first + deviation*deviation*second);
        assert!(actual >= 0.0);
        assert!((actual-expected).abs() < 2e-12*expected);
        assert_eq!(actual.to_bits(), heat.evaluate(&sys, &[effort0/q], &[input]).unwrap().to_bits());
        assert!((actual-heat.evaluate(&sys, &[1.0], &[input]).unwrap()).abs() > 0.1*actual,
            "endpoint storage gradient must not replace the held nonlinear effort");
        assert_eq!(heat.evaluate_with_effort_into(&sys, &[0.0], &[0.0],
            &mut derivative, &mut coordinates).unwrap(), 0.0);
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(heat.evaluate_with_effort_into(&sys, &[bad], &[input],
                &mut derivative, &mut coordinates).is_err());
        }
        assert!(heat.evaluate_with_effort_into(&sys, &[], &[input],
            &mut derivative, &mut coordinates).is_err());
    }

    #[test]
    fn gl10_dd_reproduces_even_polynomial_moments_to_double_double_precision() {
        for m in 0..10_u32 {
            let mut sum = DD_ZERO;
            for &(xk, wk) in &GL10_POS_DD {
                let mut xp = (1.0, 0.0);
                for _ in 0..(2 * m) {
                    xp = dd_mul(xp, xk);
                }
                sum = dd_add(sum, dd_mul(wk, xp));
            }
            // Symmetric positive half doubles to integrate over [-1, 1].
            sum = scale_dd(sum, 2.0);
            let exact = dd_div((2.0, 0.0), f64::from(2 * m + 1));
            let err = dd_sub(sum, exact).0.abs() / exact.0;
            assert!(err < 1.0e-31, "GL10 moment 2*{m} rel err {err:.3e}");
        }
    }

    #[test]
    fn compensated_qr_doubling_eliminates_stiff_f64_drift_and_keeps_small_s_bitwise() {
        // Small doubling count stays strictly on plain f64 (bit-for-bit identical).
        let gen_small = [-1.0, 0.0, 0.0, -2.0];
        let fac_small = [1.0, 0.0, 0.0, 1.0];
        let s_small = scaling_doublings(&gen_small, 2, 1.0).unwrap();
        let scale_small = 0.5_f64.powi(s_small as i32);
        assert!(qr_doubling_rounding_bound(scale_small, 2) <= EXACT_BALANCE_RELATIVE);
        let (auto_small, count_small) = integral_root_counted(&gen_small, &fac_small, 2, 1.0).unwrap();
        let (plain_small, _) =
            plain_integral_factors(&gen_small, &fac_small, None, 2, scale_small, s_small).unwrap();
        assert_eq!(count_small, s_small);
        for (a, b) in auto_small.iter().zip(&plain_small) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Nearly lossless stiff oscillator (`lambda = -alpha +/- i * omega`) at s = 18 and s = 22
        // doublings: plain f64 QR doubling amplifies O(u) rounding by 2^s; compensated double-double
        // stays within ~1e-14 of the exact closed-form integral and reports 0 plain doublings.
        let alpha = 1.0e-5_f64;
        let omega = 1.0_f64;
        let gen_osc = [-alpha, omega, -omega, -alpha];
        // S = I => ||exp(A t) z||^2 = exp(-2 alpha t) ||z||^2, exact integral = (1 - e^{-2 alpha T})/(2 alpha).
        let fac = [1.0, 0.0, 0.0, 1.0];
        let z = [1.0_f64, -0.5_f64];
        let z2 = z[0] * z[0] + z[1] * z[1];
        for &target_s in &[18_u32, 22_u32] {
            let dt = 0.2_f64 * 2.0_f64.powi(target_s as i32);
            let s = scaling_doublings(&gen_osc, 2, dt).unwrap();
            assert_eq!(s, target_s);
            let h = dt * 0.5_f64.powi(s as i32);
            let exact = z2 * (-(-2.0 * alpha * dt).exp_m1() / (2.0 * alpha));

            let (plain_r, _) = plain_integral_factors(&gen_osc, &fac, None, 2, h, s).unwrap();
            let eval_sq = |r: &[f64]| -> f64 {
                (0..2)
                    .map(|i| {
                        let v = r[i * 2] * z[0] + r[i * 2 + 1] * z[1];
                        v * v
                    })
                    .sum()
            };
            let plain_err = (eval_sq(&plain_r) - exact).abs() / exact;

            let (comp_r, plain_doublings) = integral_root_counted(&gen_osc, &fac, 2, dt).unwrap();
            assert_eq!(plain_doublings, 0, "stiff s={s} must take compensated branch");
            let comp_err = (eval_sq(&comp_r) - exact).abs() / exact;
            assert!(
                plain_err > 1.0e-12 && comp_err < 1.0e-14,
                "s={s}: expected plain_err > 1e-12 and comp_err < 1e-14, got plain={plain_err:.3e}, comp={comp_err:.3e}"
            );
        }

        // Paired cross integral at s = 20: left = I, right = diag(2, -3) => z^T L^T R z = (2 z0^2 - 3 z1^2) * I_0.
        // Using diagonal generator so right commutes cleanly with exp(A t).
        let gen_d = [-1.0_f64, 0.0, 0.0, -1.0e-6];
        let left_d = [1.0, 0.0, 0.0, 1.0];
        let right_d = [2.0, 0.0, 0.0, -3.0];
        let dt_d = 0.2_f64 * 2.0_f64.powi(20);
        let (l_r, r_r, p_cnt) =
            integral_cross_root_counted(&gen_d, &left_d, &right_d, 2, dt_d).unwrap();
        assert_eq!(p_cnt, 0);
        let mut cross = 0.0_f64;
        for i in 0..2 {
            let lv = l_r[i * 2] * z[0] + l_r[i * 2 + 1] * z[1];
            let rv = r_r[i * 2] * z[0] + r_r[i * 2 + 1] * z[1];
            cross += lv * rv;
        }
        let exact_c = 2.0 * z[0] * z[0] * (-(-2.0 * dt_d).exp_m1() / 2.0)
            - 3.0 * z[1] * z[1] * (-(-2.0e-6 * dt_d).exp_m1() / 2.0e-6);
        let cross_err = (cross - exact_c).abs() / exact_c.abs();
        assert!(cross_err < 1.0e-14, "paired cross integral rel err {cross_err:.3e}");

        // Extreme decoupled column scales (1.0 alongside 1e-120) must survive without underflow.
        let fac_scale = [1.0, 0.0, 0.0, 1.0e-120];
        let (rs, cnt_s) = integral_root_counted(&gen_d, &fac_scale, 2, dt_d).unwrap();
        assert_eq!(cnt_s, 0);
        let col1_sq = rs[1] * rs[1] + rs[3] * rs[3];
        let expected_col1 = 1.0e-240 * (-(-2.0e-6 * dt_d).exp_m1() / 2.0e-6);
        assert!(
            (col1_sq - expected_col1).abs() < 1.0e-13 * expected_col1,
            "tiny decoupled scale lost: {col1_sq:.3e} vs {expected_col1:.3e}"
        );
    }

    #[test]
    fn compress_tri_stack_dd_refuses_nan_in_bottom_block() {
        // Previously `0.0_f64.max(f64::NAN)` evaluated to `0.0`, skipping the column and
        // returning `Ok(())` because only `top` was checked for finiteness.
        let mut top = vec![(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)];
        let mut bot = vec![(f64::NAN, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        let mut v_bot = vec![DD_ZERO; 2];
        assert!(compress_tri_stack_dd(&mut top, &mut bot, None, 2, &mut v_bot).is_err());

        // Non-finite `lo` limb must also refuse.
        let mut top2 = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)];
        let mut bot2 = vec![(0.0, f64::NAN), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        assert!(compress_tri_stack_dd(&mut top2, &mut bot2, None, 2, &mut v_bot).is_err());

        // Non-finite paired bottom block must also refuse.
        let mut top3 = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)];
        let mut bot3 = vec![(0.0, 0.0); 4];
        let mut pt = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)];
        let mut pb = vec![(f64::NAN, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        assert!(
            compress_tri_stack_dd(&mut top3, &mut bot3, Some((&mut pt, &mut pb)), 2, &mut v_bot)
                .is_err()
        );
    }

    #[test]
    fn eval_source_loss_into_matches_prepared_source_loss_at_stiff_doublings_and_reuses_scratch() {
        use crate::linear_exact::{
            DenseExponentialBudget, SourceLossEvalScratch, eval_source_loss_into,
            source_loss::PreparedSourceLoss,
        };
        let alpha = 1.0e-5_f64;
        let omega = 1.0_f64;
        let flow = [-alpha, omega, -omega, -alpha];
        let input = [0.0, 0.0];
        let source_rows = [1.0, 0.0, 0.0, 1.0];
        let feedthrough = [0.0, 0.0];
        let initial = [1.0_f64, -0.5_f64];
        let held = [0.0_f64];
        let dt = 0.2_f64 * 2.0_f64.powi(18);
        let budget = DenseExponentialBudget {
            max_dimension: 16,
            max_dense_bytes: 1 << 20,
            max_multiply_terms: 1 << 20,
        };

        let prepared = PreparedSourceLoss::new_with_feedthrough_controlled(
            2,
            1,
            &flow,
            &input,
            &source_rows,
            &feedthrough,
            dt,
            budget,
            || false,
        )
        .unwrap();
        let mut coords = vec![0.0; 4];
        let ref_loss = prepared
            .evaluate_into_controlled(&initial, &held, &mut coords, || false)
            .unwrap();

        let mut scratch = SourceLossEvalScratch::default();
        let fast_a = eval_source_loss_into(
            2,
            1,
            &flow,
            &input,
            &source_rows,
            dt,
            budget,
            &initial,
            &held,
            &mut scratch,
            &mut || false,
        )
        .unwrap();
        let exact = (initial[0] * initial[0] + initial[1] * initial[1])
            * (-(-2.0 * alpha * dt).exp_m1() / (2.0 * alpha));
        assert_eq!(
            fast_a.to_bits(),
            ref_loss.to_bits(),
            "eval_source_loss_into diverged from PreparedSourceLoss at stiff s=18"
        );
        let rel_err = (fast_a - exact).abs() / exact;
        assert!(rel_err < 1.0e-14, "stiff eval_source_loss_into rel err {rel_err:.3e}");

        // Direct scratch reuse check: second call at same dimension grows zero dd buffers.
        let mut qr_sc = CompensatedQrScratch::default();
        let mut root_out = Vec::new();
        let s = scaling_doublings(&flow, 2, dt).unwrap();
        let h = dt * 0.5_f64.powi(s as i32);
        compensated_integral_root_into(
            &flow,
            &source_rows,
            2,
            h,
            s,
            &mut qr_sc,
            &mut root_out,
            &mut || false,
        )
        .unwrap();
        let cap_before = qr_sc.capacity_snapshot();
        let root_cap_before = root_out.capacity();
        let first_bits: Vec<u64> = root_out.iter().map(|v| v.to_bits()).collect();
        compensated_integral_root_into(
            &flow,
            &source_rows,
            2,
            h,
            s,
            &mut qr_sc,
            &mut root_out,
            &mut || false,
        )
        .unwrap();
        assert_eq!(qr_sc.capacity_snapshot(), cap_before);
        assert_eq!(root_out.capacity(), root_cap_before);
        assert_eq!(
            root_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            first_bits
        );

        // Cancellation inside the doubling loop stops cleanly with Cancelled.
        let mut ticks = 0_usize;
        let err = compensated_integral_root_into(
            &flow,
            &source_rows,
            2,
            h,
            s,
            &mut qr_sc,
            &mut root_out,
            &mut || {
                ticks += 1;
                ticks >= 4
            },
        )
        .unwrap_err();
        assert!(matches!(err, PreparedStepError::Cancelled));
    }
}
