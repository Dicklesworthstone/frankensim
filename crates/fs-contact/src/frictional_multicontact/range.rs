//! A sufficient velocity-determinacy condition for redundant Coulomb contacts.
//!
//! For two law-satisfying impulses, normal complementarity gives
//! `delta p_n dot delta v_n <= 0`. Monotonicity of the Euclidean norm's
//! subgradient gives, contact by contact,
//! `delta p_t dot delta v_t <= mu * |delta p_n| * |delta v_t|`.
//! Consequently E = delta p^T W delta p satisfies
//! `E <= |D N delta p| * |T W delta p|`, where D = diag(mu), and N/T select
//! normal/tangential rows. If D N annihilates ker(W), the two norms are bounded
//! by `sqrt(||D N W^+ N^T D||) * sqrt(E)` and
//! `sqrt(||T W T^T||) * sqrt(E)`. A product below one implies E = 0, hence
//! unique W*p, but does NOT imply unique p. Symmetric absolute row sums bound
//! the two spectral norms. This is sufficient, not an existence classifier.
//!
//! Generic eigendecomposition remains in fs-la. Its range is used only for
//! this numerical witness: Newton, contact, and energy checks always use the
//! supplied original W. No eigenvalue shift, compliance, or truncated matrix
//! enters the physical solve. The small matrix cap bounds each unpolled call.

use super::{
    FrictionalContactConfig, FrictionalContactError, PsdImpulseWorkWitness, PsdVelocityCriterion,
    PsdVelocityWitness, locked_tangents, poll,
};
use fs_solver::orthant::active_set::SpdOrthantConfig;

/// Numerical PSD admission is separate from Coulomb determinacy. A separated
/// mobility range alone says nothing about whether its law determines motion.
pub(crate) struct RangeAdmission {
    pub dimension: usize,
    pub matrix_scale: f64,
    pub normalized: Vec<f64>,
    pub eigenvalues: Vec<f64>,
    pub vectors: Vec<f64>,
    pub retained: Vec<usize>,
    pub null: Vec<usize>,
    pub zero_band: f64,
    pub(crate) spectral_residual: f64,
    pub(crate) orthogonality_residual: f64,
}

pub(crate) fn admit(
    original: &[f64],
    d: usize,
    config: SpdOrthantConfig,
    max_range_variables: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Option<RangeAdmission>, FrictionalContactError> {
    Ok(admit_spectrum(original, d, config, max_range_variables, cancelled)?
        .filter(|admission| !admission.null.is_empty()))
}

/// The same checked spectrum on a full-rank mobility. This is requested only
/// when the cheaper block-contraction witness could not establish uniqueness.
/// A numerically discarded direction cannot earn an impulse-uniqueness claim.
pub(super) fn admit_positive_definite(
    original: &[f64],
    d: usize,
    config: SpdOrthantConfig,
    max_range_variables: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Option<RangeAdmission>, FrictionalContactError> {
    Ok(admit_spectrum(original, d, config, max_range_variables, cancelled)?
        .filter(|admission| admission.null.is_empty()))
}

/// Work differences between two roots are v_before dot delta_p. First reuse
/// the already checked full mobility range. Exact locked-slip identities can
/// reduce that work covector without changing W. If necessary, omit only tangent
/// coordinates that the EXACT zero-friction law fixes to zero. For their
/// complementary index set S, positive semidefiniteness gives
/// ker(W_SS) = {z_S : W * embed_S(z_S) = 0}. Thus v_S in range(W_SS)
/// suffices even when unrelated frictionless slip is not in range(W).
pub(super) fn impulse_work_witness(
    range: &RangeAdmission,
    original: &[f64],
    velocity: &[f64],
    mu: &[f64],
    point: &[f64],
    config: FrictionalContactConfig,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<PsdImpulseWorkWitness, FrictionalContactError> {
    let d = range.dimension;
    // A small raw slip is not a small work ambiguity when the pressure gauge
    // can be large. Exact locked-slip identities and their work-specific bound
    // must precede ANY acceptance by the original velocity tolerance.
    if let Some(witness) =
        locked_tangents::work_witness(range, original, velocity, mu, point, config, cancelled)?
    {
        return Ok(witness);
    }
    let mut witness = range.work_projection(
        velocity,
        (0..d).collect(),
        config.velocity_tolerance,
        cancelled,
    )?;
    if witness.range_velocity_residual <= witness.allowed_range_velocity_residual {
        return Ok(witness);
    }
    let coordinates: Vec<_> = (0..d).filter(|&i| i % 3 == 0 || mu[i / 3] > 0.0).collect();
    if coordinates.len() < d {
        let m = coordinates.len();
        let mut principal = Vec::with_capacity(m * m);
        let mut restricted_velocity = Vec::with_capacity(m);
        for &i in &coordinates {
            poll(cancelled)?;
            restricted_velocity.push(velocity[i]);
            for &j in &coordinates {
                principal.push(original[i * d + j]);
            }
        }
        if let Some(restricted) = admit_spectrum(
            &principal,
            m,
            config.matrix,
            config.maximum_range_variables,
            cancelled,
        )? {
            witness = restricted.work_projection(
                &restricted_velocity,
                coordinates,
                config.velocity_tolerance,
                cancelled,
            )?;
            if witness.range_velocity_residual <= witness.allowed_range_velocity_residual {
                return Ok(witness);
            }
        }
    }
    Err(FrictionalContactError::UnresolvedWork {
        range_velocity_residual: witness.range_velocity_residual,
        allowed: witness.allowed_range_velocity_residual,
    })
}

fn admit_spectrum(
    original: &[f64],
    d: usize,
    config: SpdOrthantConfig,
    max_range_variables: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Option<RangeAdmission>, FrictionalContactError> {
    poll(cancelled)?;
    if d == 0
        || d > config.max_variables
        || d > max_range_variables
        || d > super::MAX_RANGE_VARIABLES
    {
        return Ok(None);
    }
    // These checks are repeated because a failed Cholesky can precede the
    // original owner's full symmetry validation (e.g. a nonpositive diagonal).
    let scale = original
        .chunks_exact(d)
        .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    if !scale.is_finite() || scale <= 0.0 {
        return Ok(None);
    }
    let mut w = vec![0.0; d * d];
    for i in 0..d {
        poll(cancelled)?;
        if original[i * d + i] < 0.0 {
            return Ok(None);
        }
        if original[i * d + i] == 0.0 {
            // A PSD matrix has an exactly zero row and column at an exactly
            // zero diagonal. Admit constrained coordinates without assigning
            // them compliance or tolerating even a small nonzero coupling.
            if (0..d).any(|j| original[i * d + j] != 0.0 || original[j * d + i] != 0.0) {
                return Ok(None);
            }
            continue;
        }
        for j in 0..=i {
            if original[j * d + j] == 0.0 {
                // This earlier coordinate's entire row/column was checked.
                // Avoid normalizing its exact zeros by a zero diagonal.
                continue;
            }
            let a = original[i * d + j];
            let b = original[j * d + i];
            let symmetry = (a / original[i * d + i].sqrt() / original[j * d + j].sqrt()
                - b / original[i * d + i].sqrt() / original[j * d + j].sqrt())
            .abs();
            if !symmetry.is_finite() || symmetry > config.symmetry_tolerance {
                return Ok(None);
            }
            let value = 0.5 * (a / scale) + 0.5 * (b / scale);
            w[i * d + j] = value;
            w[j * d + i] = value;
        }
    }
    poll(cancelled)?;
    // Keep exact cyclic Jacobi on small systems for bit stability; switch to
    // deterministic Householder tridiagonalization + implicit QL on larger islands
    // so O(d^3) admission stays fast up to MAX_RANGE_VARIABLES.
    let (eigenvalues, q) = if d <= 64 {
        fs_la::eigen::jacobi_eigh(&w, d)
    } else {
        fs_la::eigen::householder_eigh(&w, d)
    };
    poll(cancelled)?;
    if eigenvalues.iter().chain(&q).any(|v| !v.is_finite()) {
        return Ok(None);
    }
    let zero_band = 64.0 * f64::EPSILON * d as f64;
    // An eigenvalue between numerical zero and a separated positive range is
    // rank-ambiguous. Refuse it rather than erasing a weak physical direction.
    let positive_band = (64.0 * zero_band).max(config.relative_pivot_tolerance);
    // Transpose eigenvector columns into contiguous rows for cache-friendly inner
    // loops while keeping the exact `k = 0..d` summation order.
    let mut qt = vec![0.0; d * d];
    for row in 0..d {
        poll(cancelled)?;
        let src = &q[row * d..(row + 1) * d];
        for col in 0..d {
            qt[col * d + row] = src[col];
        }
    }
    let mut spectral_residual = 0.0_f64;
    let mut orthogonality_residual = 0.0_f64;
    for i in 0..d {
        poll(cancelled)?;
        let orig_row = &original[i * d..(i + 1) * d];
        let qi = &qt[i * d..(i + 1) * d];
        for j in 0..d {
            let qj = &qt[j * d..(j + 1) * d];
            let mut image = 0.0;
            let mut gram = 0.0;
            for k in 0..d {
                // Check the original, unaveraged matrix, too. This does not
                // accept a spectral witness for a different physical matrix.
                image += (orig_row[k] / scale) * qj[k];
                gram += qi[k] * qj[k];
            }
            spectral_residual =
                spectral_residual.max((image - qj[i] * eigenvalues[j]).abs());
            orthogonality_residual =
                orthogonality_residual.max((gram - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    if spectral_residual > zero_band || orthogonality_residual > zero_band {
        return Ok(None);
    }
    let mut retained = Vec::new();
    let mut null = Vec::new();
    for (i, &value) in eigenvalues.iter().enumerate() {
        if value.abs() <= zero_band {
            null.push(i);
        } else if value >= positive_band {
            retained.push(i);
        } else {
            // Includes a negative eigenvalue outside the roundoff band.
            return Ok(None);
        }
    }
    if retained.is_empty() {
        return Ok(None);
    }
    Ok(Some(RangeAdmission {
        dimension: d,
        matrix_scale: scale,
        normalized: w,
        eigenvalues,
        vectors: q,
        retained,
        null,
        zero_band,
        spectral_residual,
        orthogonality_residual,
    }))
}

impl RangeAdmission {
    fn work_projection(
        &self,
        velocity: &[f64],
        impulse_coordinates: Vec<usize>,
        tolerance: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<PsdImpulseWorkWitness, FrictionalContactError> {
        let d = self.dimension;
        let scale = velocity.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let mut normalized_residual = 0.0_f64;
        if scale > 0.0 {
            for &k in &self.null {
                poll(cancelled)?;
                let projection: f64 = (0..d)
                    .map(|i| self.vectors[i * d + k] * (velocity[i] / scale))
                    .sum();
                // This norm is independent of the arbitrary basis chosen for
                // a repeated null eigenvalue, unlike a largest-coordinate test.
                normalized_residual = normalized_residual.hypot(projection);
            }
        }
        let residual = normalized_residual * scale;
        let allowed = tolerance + self.zero_band * (d as f64).sqrt() * scale;
        if !residual.is_finite() || !allowed.is_finite() {
            return Err(FrictionalContactError::NonFinite);
        }
        Ok(PsdImpulseWorkWitness {
            impulse_coordinates,
            rank: self.retained.len(),
            locked_tangent_substitutions: Vec::new(),
            locked_tangent_work_admission: None,
            range_velocity_residual: residual,
            allowed_range_velocity_residual: allowed,
            spectral_residual: self.spectral_residual,
            orthogonality_residual: self.orthogonality_residual,
        })
    }

    pub fn normal_nullspace_residual(&self, mu: &[f64]) -> f64 {
        mu.iter()
            .enumerate()
            .map(|(i, &coefficient)| {
                coefficient
                    * self
                        .null
                        .iter()
                        .map(|&k| self.vectors[3 * i * self.dimension + k].abs())
                        .sum::<f64>()
            })
            .fold(0.0, f64::max)
    }

    pub fn witness(
        &self,
        mu: &[f64],
        bound: f64,
        criterion: PsdVelocityCriterion,
    ) -> PsdVelocityWitness {
        PsdVelocityWitness {
            dimension: self.dimension,
            rank: self.retained.len(),
            criterion,
            friction_feedback_bound: bound,
            weighted_normal_nullspace_residual: self.normal_nullspace_residual(mu),
            spectral_residual: self.spectral_residual,
            orthogonality_residual: self.orthogonality_residual,
            minimum_retained_eigenvalue: self.eigenvalues[self.retained[0]],
            maximum_null_eigenvalue_magnitude: self
                .null
                .iter()
                .map(|&k| self.eigenvalues[k].abs())
                .fold(0.0, f64::max),
        }
    }

    pub fn normal_observable_witness(
        &self,
        mu: &[f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<PsdVelocityWitness>, FrictionalContactError> {
        let n = mu.len();
        let d = self.dimension;
        let q = &self.vectors;
        let w = &self.normalized;
        let eigenvalues = &self.eigenvalues;
        let retained = &self.retained;
        let null = &self.null;
        let mut null_residual = 0.0_f64;
        for i in 0..n {
            poll(cancelled)?;
            if mu[i] == 0.0 {
                continue;
            }
            let row_sum = null.iter().map(|&k| q[3 * i * d + k].abs()).sum::<f64>();
            // Any nonzero friction coefficient requires the corresponding normal
            // impulse to be range-observable. A tiny mu is not permission to treat
            // an unbounded normal null direction as a finite perturbation.
            if row_sum > self.zero_band {
                return Ok(None);
            }
            null_residual = null_residual.max(mu[i] * row_sum);
        }
        let mut normal_inverse_bound = 0.0_f64;
        for i in 0..n {
            poll(cancelled)?;
            let mut row_sum = 0.0;
            for j in 0..n {
                let mut value = 0.0;
                for &k in retained {
                    value += q[3 * i * d + k] * q[3 * j * d + k] / eigenvalues[k];
                }
                row_sum += (mu[i] * value * mu[j]).abs();
            }
            normal_inverse_bound = normal_inverse_bound.max(row_sum);
        }
        let mut tangent_bound = 0.0_f64;
        for i in (0..d).filter(|i| i % 3 != 0) {
            poll(cancelled)?;
            let row_sum = (0..d)
                .filter(|j| j % 3 != 0)
                .map(|j| w[i * d + j].abs())
                .sum::<f64>();
            tangent_bound = tangent_bound.max(row_sum);
        }
        // The common normalization of W cancels between the inverse and mobility.
        let bound =
            (normal_inverse_bound * tangent_bound).sqrt() * (1.0 + 512.0 * f64::EPSILON * d as f64);
        if !bound.is_finite() || bound >= 1.0 - 1e-8 || !null_residual.is_finite() {
            return Ok(None);
        }
        poll(cancelled)?;
        Ok(Some(self.witness(
            mu,
            bound,
            PsdVelocityCriterion::NormalRangeObservable,
        )))
    }
}
