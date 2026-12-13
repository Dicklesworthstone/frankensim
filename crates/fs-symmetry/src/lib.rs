//! fs-symmetry — symmetry harvesting (plan addendum, Proposal 13). Layer: L1.
//!
//! Declared (or detected) symmetry is harvested as BOTH correctness AND speed:
//! a `k`-fold cyclic symmetry BLOCK-DIAGONALIZES a solve by irreducible
//! representation, turning one `n×n` solve into `n` independent scalar solves —
//! the win condition "`k`-fold symmetry ≈ `k`× speedup". Concretely, a
//! circulant operator (the algebraic signature of cyclic symmetry) is
//! diagonalized by the DISCRETE FOURIER TRANSFORM (the isotypic projection for
//! the cyclic group), so [`solve_circulant`] costs `O(n²)` (naive DFT) instead
//! of `O(n³)`.
//!
//! Symmetry is rarely exact, so this is not binary. [`cyclic_residual`]
//! measures how far a field is from `k`-fold symmetric and CERTIFIES the
//! asymmetry residual; [`symmetrize`] splits a field into its symmetric part
//! and an asymmetric remainder; and [`symmetrized_solve`] solves the symmetric
//! part cheaply while returning a CERTIFIED PERTURBATION BOUND that provably
//! contains the correction due to the asymmetry (the remainder enters as a
//! right-hand-side perturbation with an interval bound).
//!
//! v1 covers the CYCLIC group `Cₙ` (turbomachinery, fasteners, most
//! architectural regularity); dihedral + geometric-hashing detection are noted
//! as follow-ons. Everything is deterministic; no dependencies.

use std::f64::consts::TAU;

/// A minimal complex number (no external complex crate needed).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cx {
    re: f64,
    im: f64,
}

impl Cx {
    const ZERO: Cx = Cx { re: 0.0, im: 0.0 };
    fn new(re: f64, im: f64) -> Cx {
        Cx { re, im }
    }
    fn from_angle(theta: f64) -> Cx {
        Cx {
            re: theta.cos(),
            im: theta.sin(),
        }
    }
    fn add(self, o: Cx) -> Cx {
        Cx::new(self.re + o.re, self.im + o.im)
    }
    fn mul(self, o: Cx) -> Cx {
        Cx::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn div(self, o: Cx) -> Cx {
        let d = o.re * o.re + o.im * o.im;
        Cx::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
    fn modulus(self) -> f64 {
        self.re.hypot(self.im)
    }
}

/// A structured symmetry failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymmetryError {
    /// An input vector is empty.
    EmptyInput,
    /// Two vectors have mismatched lengths.
    LengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        found: usize,
    },
    /// The fold count is zero.
    ZeroFold,
    /// The vector length is not divisible by the fold count (no clean sectors).
    NotDivisible {
        /// The vector length.
        len: usize,
        /// The requested fold.
        k_fold: usize,
    },
    /// The circulant operator is singular (a zero eigenvalue).
    Singular,
    /// A symmetry phase, harmonic list, or tolerance parameter was invalid or non-finite.
    InvalidParameter(&'static str),
}

/// The cyclic group `Cₙ`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CyclicGroup {
    /// The order.
    pub n: usize,
}

impl CyclicGroup {
    /// `Cₙ`.
    #[must_use]
    pub fn new(n: usize) -> CyclicGroup {
        CyclicGroup { n }
    }

    /// The character of irreducible representation `irrep` evaluated at group
    /// element `element`: `e^{2πi · irrep · element / n}` as `(re, im)`. The
    /// `Cₙ` character table is exactly the roots of unity.
    #[must_use]
    pub fn character(&self, irrep: usize, element: usize) -> (f64, f64) {
        if self.n == 0 {
            return (1.0, 0.0);
        }
        let theta = TAU * ((irrep * element) % self.n) as f64 / self.n as f64;
        (theta.cos(), theta.sin())
    }
}

/// Naive DFT (`O(n²)`); `sign = -1.0` forward, `+1.0` inverse (unnormalized).
fn dft(x: &[Cx], sign: f64) -> Vec<Cx> {
    let n = x.len();
    let n_u128 = n as u128;
    (0..n)
        .map(|k| {
            let mut acc = Cx::ZERO;
            for (j, &xj) in x.iter().enumerate() {
                let idx = (((k as u128) * (j as u128)) % n_u128) as f64;
                let theta = sign * TAU * idx / (n as f64);
                acc = acc.add(xj.mul(Cx::from_angle(theta)));
            }
            acc
        })
        .collect()
}

/// The eigenvalues of the circulant `C[i][j] = first_row[(j-i) mod n]`. Its
/// eigenvector `(v_k)_j = e^{2πi jk/n}` has eigenvalue `Σ_m c_m e^{2πi mk/n}`,
/// i.e. the inverse-sign DFT of the first row.
fn circulant_eigenvalues(first_row: &[f64]) -> Vec<Cx> {
    let c: Vec<Cx> = first_row.iter().map(|&v| Cx::new(v, 0.0)).collect();
    dft(&c, 1.0)
}

/// Multiply the circulant matrix defined by `first_row` (row 0; row `i` is
/// `first_row` rotated right by `i`) by `x`.
///
/// # Errors
/// [`SymmetryError`] on empty or length-mismatched input.
pub fn circulant_matvec(first_row: &[f64], x: &[f64]) -> Result<Vec<f64>, SymmetryError> {
    let n = first_row.len();
    if n == 0 {
        return Err(SymmetryError::EmptyInput);
    }
    if x.len() != n {
        return Err(SymmetryError::LengthMismatch {
            expected: n,
            found: x.len(),
        });
    }
    // C[i][j] = first_row[(j - i) mod n].
    let y = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| first_row[(j + n - i % n) % n] * x[j])
                .sum::<f64>()
        })
        .collect();
    Ok(y)
}

/// Solve `C x = rhs` for the circulant `C` (given by `first_row`) by isotypic
/// (DFT) block-diagonalization: `x = IDFT(DFT(rhs) / eigenvalues)`. This is the
/// `O(n²)` symmetry-adapted solve; the result solves the full system.
///
/// # Errors
/// [`SymmetryError`] on empty / mismatched input or a singular operator.
pub fn solve_circulant(first_row: &[f64], rhs: &[f64]) -> Result<Vec<f64>, SymmetryError> {
    let n = first_row.len();
    if n == 0 {
        return Err(SymmetryError::EmptyInput);
    }
    if rhs.len() != n {
        return Err(SymmetryError::LengthMismatch {
            expected: n,
            found: rhs.len(),
        });
    }
    let lambda = circulant_eigenvalues(first_row);
    if lambda.iter().any(|l| l.modulus() <= 1e-12) {
        return Err(SymmetryError::Singular);
    }
    let b: Vec<Cx> = rhs.iter().map(|&v| Cx::new(v, 0.0)).collect();
    let bhat = dft(&b, -1.0);
    let xhat: Vec<Cx> = bhat
        .iter()
        .zip(&lambda)
        .map(|(bk, lk)| bk.div(*lk))
        .collect();
    let x = dft(&xhat, 1.0);
    // inverse DFT normalization + take the real part.
    Ok(x.iter().map(|c| c.re / n as f64).collect())
}

/// The certified asymmetry residual of a field under `k`-fold cyclic symmetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymmetryResidual {
    /// `||v - rotate(v, len/k)||₂` — the un-normalized residual.
    pub residual: f64,
    /// The residual relative to `||v||₂` (0 if `v` is zero).
    pub relative: f64,
    /// Is the field exactly `k`-fold symmetric (within tolerance)?
    pub is_exact: bool,
}

fn norm(v: &[f64]) -> f64 {
    let scale = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let inv = 1.0 / scale;
    scale * v.iter().map(|x| (x * inv) * (x * inv)).sum::<f64>().sqrt()
}

/// Certify how far `v` is from `k`-fold cyclic symmetry (invariance under a
/// rotation by `len / k_fold` samples).
///
/// # Errors
/// [`SymmetryError`] on empty input, zero fold, or a length not divisible by
/// `k_fold`.
pub fn cyclic_residual(v: &[f64], k_fold: usize) -> Result<SymmetryResidual, SymmetryError> {
    let n = v.len();
    if n == 0 {
        return Err(SymmetryError::EmptyInput);
    }
    if k_fold == 0 {
        return Err(SymmetryError::ZeroFold);
    }
    if !n.is_multiple_of(k_fold) {
        return Err(SymmetryError::NotDivisible { len: n, k_fold });
    }
    let shift = n / k_fold;
    let diff: Vec<f64> = (0..n).map(|i| v[i] - v[(i + shift) % n]).collect();
    let residual = norm(&diff);
    let base = norm(v);
    let relative = if base == 0.0 {
        0.0
    } else {
        residual / base
    };
    Ok(SymmetryResidual {
        residual,
        relative,
        // Gate the "exactly k-fold symmetric" verdict on the RELATIVE asymmetry,
        // not the raw residual: `residual = ‖v − rot(v)‖` scales with the field
        // magnitude, so an absolute `residual <= 1e-12` would certify a tiny but
        // wildly-asymmetric field (e.g. magnitude 1e-13, relative ≈ 1.4) as
        // exactly symmetric, and reject a large field symmetric to full double
        // precision. `relative` is 0 for the zero field (trivially symmetric).
        is_exact: relative <= 1e-12,
    })
}

/// Split `v` into its `k`-fold-symmetric part (the average over the `k`
/// rotations — the projection onto the trivial isotypic component) and the
/// asymmetric remainder (`v - symmetric`).
///
/// # Errors
/// [`SymmetryError`] on empty input, zero fold, or an indivisible length.
pub fn symmetrize(v: &[f64], k_fold: usize) -> Result<(Vec<f64>, Vec<f64>), SymmetryError> {
    let n = v.len();
    if n == 0 {
        return Err(SymmetryError::EmptyInput);
    }
    if k_fold == 0 {
        return Err(SymmetryError::ZeroFold);
    }
    if !n.is_multiple_of(k_fold) {
        return Err(SymmetryError::NotDivisible { len: n, k_fold });
    }
    let shift = n / k_fold;
    let sym: Vec<f64> = (0..n)
        .map(|i| {
            let s: f64 = (0..k_fold).map(|j| v[(i + j * shift) % n]).sum();
            s / k_fold as f64
        })
        .collect();
    let asym: Vec<f64> = (0..n).map(|i| v[i] - sym[i]).collect();
    Ok((sym, asym))
}

/// A symmetrized solve with a certified perturbation bound.
#[derive(Debug, Clone, PartialEq)]
pub struct PerturbationBound {
    /// The solution of the symmetric part of the right-hand side.
    pub symmetric_solution: Vec<f64>,
    /// `||asymmetric remainder||₂` — the certified asymmetry residual.
    pub asymmetry_residual: f64,
    /// A certified bound on `||x_full - symmetric_solution||₂`, namely
    /// `asymmetry_residual / λ_min` (`λ_min` = smallest `|eigenvalue|`).
    pub correction_bound: f64,
}

/// Solve the `k`-fold-symmetric part of `rhs` against the circulant `first_row`
/// and certify a bound on the correction the asymmetric remainder would add.
/// The bound provably CONTAINS `||x_full − symmetric_solution||`.
///
/// # Errors
/// [`SymmetryError`] on bad input or a singular operator.
pub fn symmetrized_solve(
    first_row: &[f64],
    rhs: &[f64],
    k_fold: usize,
) -> Result<PerturbationBound, SymmetryError> {
    if rhs.len() != first_row.len() {
        return Err(SymmetryError::LengthMismatch {
            expected: first_row.len(),
            found: rhs.len(),
        });
    }
    let (b_sym, b_asym) = symmetrize(rhs, k_fold)?;
    let symmetric_solution = solve_circulant(first_row, &b_sym)?;
    let lambda_min = circulant_eigenvalues(first_row)
        .iter()
        .map(|l| l.modulus())
        .fold(f64::INFINITY, f64::min);
    let asymmetry_residual = norm(&b_asym);
    Ok(PerturbationBound {
        symmetric_solution,
        asymmetry_residual,
        correction_bound: asymmetry_residual / lambda_min,
    })
}

/// Unit-modulus complex inter-sector Bloch phase factor `e^{i phi}` governing
/// sector-to-sector equivariance `f(theta + 2*pi/k) = phase * f(theta)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexSectorPhase {
    /// Real part `cos(phi)`.
    pub re: f64,
    /// Imaginary part `sin(phi)`.
    pub im: f64,
}

impl ComplexSectorPhase {
    /// Periodic sector phase `+1` (`phi = 0`).
    #[must_use]
    pub const fn periodic() -> Self {
        Self { re: 1.0, im: 0.0 }
    }

    /// Anti-periodic sector phase `-1` (`phi = pi`, e.g. alternating N-S magnetic pole sectors).
    #[must_use]
    pub const fn antiperiodic() -> Self {
        Self { re: -1.0, im: 0.0 }
    }

    /// Complex sector phase `e^{i * 2*pi * harmonic_m / k_fold}` for cyclic irrep `harmonic_m`.
    ///
    /// # Errors
    /// [`SymmetryError::ZeroFold`] when `k_fold == 0`.
    pub fn from_sector_harmonic(k_fold: usize, harmonic_m: usize) -> Result<Self, SymmetryError> {
        if k_fold == 0 {
            return Err(SymmetryError::ZeroFold);
        }
        let angle = TAU * ((harmonic_m % k_fold) as f64) / (k_fold as f64);
        Ok(Self {
            re: angle.cos(),
            im: angle.sin(),
        })
    }

    /// Construct a unit-modulus phase from an explicit angle in radians.
    ///
    /// # Errors
    /// [`SymmetryError::InvalidParameter`] if `angle_rad` is not finite.
    pub fn from_angle_rad(angle_rad: f64) -> Result<Self, SymmetryError> {
        if !angle_rad.is_finite() {
            return Err(SymmetryError::InvalidParameter(
                "Bloch phase angle must be finite",
            ));
        }
        Ok(Self {
            re: angle_rad.cos(),
            im: angle_rad.sin(),
        })
    }

    fn validate(self) -> Result<(), SymmetryError> {
        let m = self.re.hypot(self.im);
        if !m.is_finite() || (m - 1.0).abs() > 1.0e-9 {
            return Err(SymmetryError::InvalidParameter(
                "ComplexSectorPhase must have unit modulus",
            ));
        }
        Ok(())
    }
}

/// Certify how far a real circumferential field `v` is from `k_fold` Bloch sector symmetry
/// `v[(i + n/k) mod n] == phase * v[i]` (real-valued phases `+1` periodic or `-1` anti-periodic;
/// non-real phases are compared in `C^n` with `Im(v) = 0`).
///
/// # Errors
/// [`SymmetryError`] on empty input, zero fold, indivisible length, or non-unit phase.
pub fn bloch_cyclic_residual(
    v: &[f64],
    k_fold: usize,
    phase: ComplexSectorPhase,
) -> Result<SymmetryResidual, SymmetryError> {
    let complex: Vec<(f64, f64)> = v.iter().map(|&x| (x, 0.0)).collect();
    bloch_cyclic_residual_complex(&complex, k_fold, phase)
}

/// Certify how far a complex circumferential field `v` (`(re, im)` pairs) is from
/// `k_fold` Bloch sector equivariance `v[(i + n/k) mod n] == phase * v[i]`.
///
/// # Errors
/// [`SymmetryError`] on empty input, zero fold, indivisible length, non-finite values, or non-unit phase.
pub fn bloch_cyclic_residual_complex(
    v: &[(f64, f64)],
    k_fold: usize,
    phase: ComplexSectorPhase,
) -> Result<SymmetryResidual, SymmetryError> {
    let n = v.len();
    if n == 0 {
        return Err(SymmetryError::EmptyInput);
    }
    if k_fold == 0 {
        return Err(SymmetryError::ZeroFold);
    }
    if !n.is_multiple_of(k_fold) {
        return Err(SymmetryError::NotDivisible { len: n, k_fold });
    }
    phase.validate()?;
    if v.iter().any(|(r, i)| !r.is_finite() || !i.is_finite()) {
        return Err(SymmetryError::InvalidParameter(
            "complex field entries must be finite",
        ));
    }
    let shift = n / k_fold;
    let scale = v
        .iter()
        .map(|(r, i)| r.abs().max(i.abs()))
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(SymmetryResidual {
            residual: 0.0,
            relative: 0.0,
            is_exact: true,
        });
    }
    let inv_scale = 1.0 / scale;
    let mut diff_sq = 0.0_f64;
    let mut base_sq = 0.0_f64;
    for i in 0..n {
        let (vr, vi) = (v[i].0 * inv_scale, v[i].1 * inv_scale);
        let (sr, si) = (
            v[(i + shift) % n].0 * inv_scale,
            v[(i + shift) % n].1 * inv_scale,
        );
        // phase * v[i]
        let pr = phase.re * vr - phase.im * vi;
        let pi = phase.re * vi + phase.im * vr;
        let dr = sr - pr;
        let di = si - pi;
        diff_sq += dr * dr + di * di;
        base_sq += vr * vr + vi * vi;
    }
    let scaled_res = diff_sq.sqrt();
    let scaled_base = base_sq.sqrt();
    let residual = scale * scaled_res;
    let relative = if scaled_base == 0.0 {
        0.0
    } else {
        scaled_res / scaled_base
    };
    Ok(SymmetryResidual {
        residual,
        relative,
        is_exact: relative <= 1.0e-12,
    })
}

/// The dihedral symmetry group `D_n` (generated by `n`-fold rotation and reflection, order `2n`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DihedralGroup {
    /// Cyclic rotation order `n`.
    pub n: usize,
}

impl DihedralGroup {
    /// Construct `D_n`.
    #[must_use]
    pub const fn new(n: usize) -> Self {
        Self { n }
    }

    /// Group order `|D_n| = 2 * n`.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.n.saturating_mul(2)
    }

    /// Trace (character) of the 2-D rotation irrep `irrep` at rotation step `r` (`2 cos(2 pi irrep r / n)`)
    /// and at any reflection (`0.0`).
    #[must_use]
    pub fn rotation_character(&self, irrep: usize, step: usize) -> f64 {
        if self.n == 0 {
            return 2.0;
        }
        let idx = (((irrep as u128) * (step as u128)) % (self.n as u128)) as f64;
        let theta = TAU * idx / (self.n as f64);
        2.0 * theta.cos()
    }
}

/// Certified dihedral `D_k` symmetry residual decomposing cyclic rotation and best mirror reflection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DihedralResidual {
    /// `k`-fold cyclic rotation residual.
    pub cyclic: SymmetryResidual,
    /// Best reflection residual across all mirror axes of the discretized ring.
    pub reflection: SymmetryResidual,
    /// Discrete mirror-axis index `a in 0..n` achieving minimum reflection residual
    /// (`v[i] == v[(a - i) mod n]`).
    pub best_reflection_offset: usize,
    /// True iff both cyclic and reflection residuals are exact (`<= 1e-12`).
    pub is_exact: bool,
}

/// Certify how far `v` is from dihedral `D_{k_fold}` symmetry (both `k_fold`-fold rotation
/// and mirror reflection about some discrete axis `a in 0..n`).
///
/// # Errors
/// [`SymmetryError`] on empty input, zero fold, indivisible length, or non-finite entries.
pub fn dihedral_residual(v: &[f64], k_fold: usize) -> Result<DihedralResidual, SymmetryError> {
    if v.iter().any(|x| !x.is_finite()) {
        return Err(SymmetryError::InvalidParameter(
            "field entries must be finite",
        ));
    }
    let cyclic = cyclic_residual(v, k_fold)?;
    let n = v.len();
    let scale = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let (best_res, best_offset, refl_rel) = if scale == 0.0 {
        (0.0, 0usize, 0.0)
    } else {
        let inv_scale = 1.0 / scale;
        let scaled_base = v
            .iter()
            .map(|x| (x * inv_scale) * (x * inv_scale))
            .sum::<f64>()
            .sqrt();
        let mut best_scaled_res = f64::INFINITY;
        let mut best_offset = 0usize;
        for offset in 0..n {
            let mut sq = 0.0_f64;
            for i in 0..n {
                let j = (offset + n - i) % n;
                let d = (v[i] - v[j]) * inv_scale;
                sq += d * d;
            }
            let r = sq.sqrt();
            if r < best_scaled_res {
                best_scaled_res = r;
                best_offset = offset;
            }
        }
        let rel = if scaled_base == 0.0 {
            0.0
        } else {
            best_scaled_res / scaled_base
        };
        (scale * best_scaled_res, best_offset, rel)
    };
    let reflection = SymmetryResidual {
        residual: best_res,
        relative: refl_rel,
        is_exact: refl_rel <= 1.0e-12,
    };
    Ok(DihedralResidual {
        cyclic,
        reflection,
        best_reflection_offset: best_offset,
        is_exact: cyclic.is_exact && reflection.is_exact,
    })
}

/// Spectral representation-residual audit proving whether a full-circumference field or
/// source distribution legally belongs to a declared `k_fold` sector harmonic subspace.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectorRepresentationReport {
    /// Total Parseval spectral energy `sum_m |X[m]|^2`.
    pub total_energy: f64,
    /// Spectral energy contained inside the declared legal sector harmonics `m % k_fold`.
    pub admitted_energy: f64,
    /// Spectral energy leaked into symmetry-breaking forbidden harmonics.
    pub forbidden_energy: f64,
    /// Relative representation residual `sqrt(forbidden_energy / total_energy)` (`0.0` on zero field).
    pub relative_residual: f64,
    /// Spatial harmonic index `m in 0..n` carrying the largest forbidden symmetry-breaking energy.
    pub dominant_forbidden_harmonic: Option<usize>,
    /// True iff `relative_residual <= rel_tolerance` (sector reduction is legally admitted).
    pub is_legal: bool,
}

/// Audit representation legality of a full-circumference field `v` under a declared `k_fold`
/// cyclic/Bloch sector reduction admitting only DFT harmonics whose residue `m % k_fold` lies
/// in `allowed_harmonics_mod_k` (e.g., `&[0]` for periodic sectors, `&[k/2]` for anti-periodic
/// pole sectors, or `&[p % k, (k - p % k) % k]` for real cosine/sine `p`-pole-pair waves).
///
/// # Errors
/// [`SymmetryError`] on invalid shape, empty harmonic set, non-finite inputs, or negative tolerance.
pub fn representation_residual_check(
    v: &[f64],
    k_fold: usize,
    allowed_harmonics_mod_k: &[usize],
    rel_tolerance: f64,
) -> Result<SectorRepresentationReport, SymmetryError> {
    let n = v.len();
    if n == 0 {
        return Err(SymmetryError::EmptyInput);
    }
    if k_fold == 0 {
        return Err(SymmetryError::ZeroFold);
    }
    if !n.is_multiple_of(k_fold) {
        return Err(SymmetryError::NotDivisible { len: n, k_fold });
    }
    if allowed_harmonics_mod_k.is_empty() {
        return Err(SymmetryError::InvalidParameter(
            "allowed_harmonics_mod_k must be non-empty",
        ));
    }
    if !rel_tolerance.is_finite() || rel_tolerance < 0.0 {
        return Err(SymmetryError::InvalidParameter(
            "rel_tolerance must be finite and non-negative",
        ));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(SymmetryError::InvalidParameter(
            "field entries must be finite",
        ));
    }
    let scale = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(SectorRepresentationReport {
            total_energy: 0.0,
            admitted_energy: 0.0,
            forbidden_energy: 0.0,
            relative_residual: 0.0,
            dominant_forbidden_harmonic: None,
            is_legal: true,
        });
    }
    let inv_scale = 1.0 / scale;
    let c: Vec<Cx> = v.iter().map(|&x| Cx::new(x * inv_scale, 0.0)).collect();
    let spec = dft(&c, -1.0);
    let mut scaled_total = 0.0_f64;
    let mut scaled_admitted = 0.0_f64;
    let mut scaled_forbidden = 0.0_f64;
    let mut dom_harm = None;
    let mut dom_e = 0.0_f64;
    for (m, x_m) in spec.iter().enumerate() {
        let e = x_m.re * x_m.re + x_m.im * x_m.im;
        scaled_total += e;
        let residue = m % k_fold;
        let allowed = allowed_harmonics_mod_k
            .iter()
            .any(|&a| a % k_fold == residue);
        if allowed {
            scaled_admitted += e;
        } else {
            scaled_forbidden += e;
            if e > dom_e {
                dom_e = e;
                dom_harm = Some(m);
            }
        }
    }
    let relative_residual = if scaled_total == 0.0 {
        0.0
    } else {
        (scaled_forbidden / scaled_total).sqrt()
    };
    let is_legal = relative_residual <= rel_tolerance;
    let scale_sq = scale * scale;
    Ok(SectorRepresentationReport {
        total_energy: scaled_total * scale_sq,
        admitted_energy: scaled_admitted * scale_sq,
        forbidden_energy: scaled_forbidden * scale_sq,
        relative_residual,
        dominant_forbidden_harmonic: if scaled_forbidden > 0.0 && !is_legal {
            dom_harm
        } else {
            None
        },
        is_legal,
    })
}
