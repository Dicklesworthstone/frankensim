//! 3×3 polar rotation extraction onto `SO(3)` ([`mat2_rot`]) and right-handed
//! symmetric 3×3 eigendecomposition ([`symmetric_eigen3_so3`]).
//!
//! Implements the Müller et al. (2016) rotation extraction algorithm extended with
//! exact 3×3 Riemannian Newton steps on `SO(3)` and automatic 180°-saddle escape
//! (MuJoCo 4.1.1 `mju_mat2Rot` & `mju_eig3Tol`), keeping all intermediate arithmetic
//! in `f64` with deterministic `fs_math::det` elementary functions.
//!
//! # Guarantees
//! - `#![forbid(unsafe_code)]`, zero heap allocations, zero `.mul_add` / FMA.
//! - Output rotation `R` always lies in `SO(3)` (`Rᵀ R = I`, `det(R) = +1`) and
//!   maximizes `tr(Rᵀ M)` (equivalently minimizes `‖R − M‖_F` over proper rotations).
//! - Deterministic cross-ISA output via `fs_math::det::{sqrt, sin_cos}`.

#![forbid(unsafe_code)]

use core::f64::consts::FRAC_1_SQRT_2;
use core::fmt;
use fs_math::det;

const MIN_VAL: f64 = 1.0e-15;
const EIG_TOL: f64 = 16.0 * f64::EPSILON;
const EIG_SORT_EPS: f64 = 1.0e-12;
const SYMMETRY_REL_TOL: f64 = 64.0 * f64::EPSILON;
const ROT_EPS: f64 = 1.0e-12;
const EIG_SADDLE_EPS: f64 = 1.0e-9;
const MAX_NEWTON_ANGLE: f64 = 1.5;
const TAYLOR_ANGLE: f64 = 0.2;
const MAX_ITERS: usize = 500;

/// Refusal errors for [`mat2_rot`] and [`symmetric_eigen3_so3`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Polar3Error {
    /// An input matrix or warm-start quaternion contained NaN or infinity.
    NonFinite,
    /// Input matrix to [`symmetric_eigen3_so3`] exceeded the symmetry tolerance.
    NotSymmetric {
        /// Maximum absolute off-diagonal asymmetry `|M[i][j] - M[j][i]|`.
        defect: f64,
    },
    /// Supplied relative tolerance was negative or non-finite.
    InvalidTolerance {
        /// Rejected tolerance value.
        reltol: f64,
    },
}

impl fmt::Display for Polar3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NonFinite => write!(f, "non-finite entry in 3x3 polar/eigen input"),
            Self::NotSymmetric { defect } => {
                write!(f, "3x3 matrix is not symmetric (max defect {defect:.3e})")
            }
            Self::InvalidTolerance { reltol } => {
                write!(f, "relative tolerance must be finite and >= 0, got {reltol}")
            }
        }
    }
}

impl std::error::Error for Polar3Error {}

/// Right-handed `SO(3)` eigendecomposition of a symmetric 3×3 matrix `A = R diag(λ) Rᵀ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymmetricEigen3So3 {
    /// Eigenvalues sorted in non-increasing order (`λ₀ >= λ₁ >= λ₂`).
    pub eigenvalues: [f64; 3],
    /// Proper orthogonal eigenvector matrix `R ∈ SO(3)` (`det(R) = +1`), whose
    /// columns `k = 0, 1, 2` are unit eigenvectors corresponding to `eigenvalues[k]`.
    pub eigenvectors: [[f64; 3]; 3],
    /// Unit quaternion `[w, x, y, z]` representing `eigenvectors`.
    pub quaternion: [f64; 4],
    /// Number of Jacobi sweeps executed.
    pub iterations: usize,
}

/// Nearest proper 3D rotation `R ∈ SO(3)` to an arbitrary 3×3 matrix `M`,
/// maximizing `tr(Rᵀ M)` (equivalently minimizing `‖R − M‖_F`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarRotation3 {
    /// Unit quaternion `[w, x, y, z]` representing the extracted rotation.
    pub quaternion: [f64; 4],
    /// Proper orthogonal rotation matrix `R ∈ SO(3)` (`det(R) = +1`).
    pub rotation: [[f64; 3]; 3],
    /// Number of Riemannian Newton / Müller iterations executed.
    pub iterations: usize,
}

/// Right-handed symmetric 3×3 eigendecomposition `A = R diag(λ) Rᵀ` with `R ∈ SO(3)`
/// and eigenvalues sorted descending (`λ₀ >= λ₁ >= λ₂`), using default roundoff tolerance.
///
/// # Errors
/// Refuses non-finite or non-symmetric matrices.
pub fn symmetric_eigen3_so3(
    matrix: &[[f64; 3]; 3],
) -> Result<SymmetricEigen3So3, Polar3Error> {
    symmetric_eigen3_so3_with_tol(matrix, EIG_TOL)
}

/// Right-handed symmetric 3×3 eigendecomposition with caller-specified relative
/// off-diagonal stopping tolerance (clamped below at `16 * f64::EPSILON`).
///
/// # Errors
/// Refuses non-finite entries, non-symmetric matrices, or invalid `reltol`.
pub fn symmetric_eigen3_so3_with_tol(
    matrix: &[[f64; 3]; 3],
    reltol: f64,
) -> Result<SymmetricEigen3So3, Polar3Error> {
    if !reltol.is_finite() || reltol < 0.0 {
        return Err(Polar3Error::InvalidTolerance { reltol });
    }
    let mut scale = 0.0_f64;
    for row in matrix {
        for &v in row {
            if !v.is_finite() {
                return Err(Polar3Error::NonFinite);
            }
            scale = scale.max(v.abs());
        }
    }
    let d01 = (matrix[0][1] - matrix[1][0]).abs();
    let d02 = (matrix[0][2] - matrix[2][0]).abs();
    let d12 = (matrix[1][2] - matrix[2][1]).abs();
    let defect = d01.max(d02).max(d12);
    if defect > SYMMETRY_REL_TOL * scale.max(1.0) {
        return Err(Polar3Error::NotSymmetric { defect });
    }

    // Symmetrize within tolerance so off-diagonal rounding noise is exact.
    let s01 = 0.5 * (matrix[0][1] + matrix[1][0]);
    let s02 = 0.5 * (matrix[0][2] + matrix[2][0]);
    let s12 = 0.5 * (matrix[1][2] + matrix[2][1]);
    let mat = [
        [matrix[0][0], s01, s02],
        [s01, matrix[1][1], s12],
        [s02, s12, matrix[2][2]],
    ];

    let eff_reltol = reltol.max(EIG_TOL);
    let tol = scale * eff_reltol;

    let mut quat = [1.0_f64, 0.0, 0.0, 0.0];
    let mut eigval = [0.0_f64; 3];
    let mut iter = 0usize;

    while iter < MAX_ITERS {
        let eigvec = quat_to_mat3(quat);
        let d = mul_mat_t_mat3(&eigvec, &mul_mat_mat3(&mat, &eigvec));
        eigval = [d[0][0], d[1][1], d[2][2]];

        let a01 = d[0][1].abs();
        let a02 = d[0][2].abs();
        let a12 = d[1][2].abs();
        let (rk, ck, rotk) = if a01 > a02 && a01 > a12 {
            (0usize, 1usize, 2usize)
        } else if a02 > a12 {
            (0usize, 2usize, 1usize)
        } else {
            (1usize, 2usize, 0usize)
        };

        let off = d[rk][ck];
        if off.abs() <= tol {
            break;
        }

        let tau = (d[ck][ck] - d[rk][rk]) / (2.0 * off);
        let t = if tau >= 0.0 {
            1.0 / (tau + det::sqrt(1.0 + tau * tau))
        } else {
            -1.0 / (-tau + det::sqrt(1.0 + tau * tau))
        };

        // Express Jacobi plane rotation as a unit quaternion via h = tan(angle / 2).
        let h = t / (1.0 + det::sqrt(1.0 + t * t));
        let w = 1.0 / det::sqrt(1.0 + h * h);
        let mut dq = [w, 0.0, 0.0, 0.0];
        dq[rotk + 1] = if rotk == 1 { h * w } else { -h * w };

        quat = mul_quat_norm(quat, dq);
        iter += 1;
    }

    // Sort eigenvalues descending via 3-step SO(3) bubble sort (j1 = 0, 1, 0),
    // rotating the eigenvector frame by +90° around the complementary axis so
    // det(R) = +1 is preserved identically.
    let sort_eps = scale * EIG_SORT_EPS;
    for j in 0..3 {
        let j1 = j % 2;
        if eigval[j1] + sort_eps < eigval[j1 + 1] {
            eigval.swap(j1, j1 + 1);
            let mut q_swap = [FRAC_1_SQRT_2, 0.0, 0.0, 0.0];
            q_swap[((j1 + 2) % 3) + 1] = FRAC_1_SQRT_2;
            quat = mul_quat_norm(quat, q_swap);
        }
    }

    // Recompute exact orthogonal matrix from the canonical unit quaternion.
    if quat[0] < 0.0 {
        quat = [-quat[0], -quat[1], -quat[2], -quat[3]];
    }
    let eigenvectors = quat_to_mat3(quat);
    Ok(SymmetricEigen3So3 {
        eigenvalues: eigval,
        eigenvectors,
        quaternion: quat,
        iterations: iter,
    })
}

/// Extract the nearest proper 3D rotation `R ∈ SO(3)` from an arbitrary 3×3 matrix `mat`
/// (maximizing `tr(Rᵀ mat)` = minimizing `‖R − mat‖_F` over `SO(3)`).
///
/// Accepts an optional warm-start unit quaternion `initial_quat = [w, x, y, z]`
/// (for frame-to-frame warm-starting in corotated FEM or robotics kinematics); if
/// `None` or near-zero norm, starts from the identity quaternion `[1, 0, 0, 0]`.
///
/// Uses exact 3×3 Riemannian Newton steps on `SO(3)` when `tr(S) I - S ≻ 0`, falls
/// back to Müller's gradient step when non-SPD or large-angle, and escapes 180°
/// reflection/saddle stationary points via [`symmetric_eigen3_so3`].
///
/// # Errors
/// Refuses non-finite entries in `mat` or `initial_quat`.
pub fn mat2_rot(
    mat: &[[f64; 3]; 3],
    initial_quat: Option<[f64; 4]>,
) -> Result<PolarRotation3, Polar3Error> {
    for row in mat {
        for &v in row {
            if !v.is_finite() {
                return Err(Polar3Error::NonFinite);
            }
        }
    }
    let mut q = match initial_quat {
        Some(iq) => {
            for &v in &iq {
                if !v.is_finite() {
                    return Err(Polar3Error::NonFinite);
                }
            }
            let qn = det::sqrt(iq[0] * iq[0] + iq[1] * iq[1] + iq[2] * iq[2] + iq[3] * iq[3]);
            if qn < MIN_VAL {
                [1.0, 0.0, 0.0, 0.0]
            } else {
                let inv = 1.0 / qn;
                [iq[0] * inv, iq[1] * inv, iq[2] * inv, iq[3] * inv]
            }
        }
        None => [1.0, 0.0, 0.0, 0.0],
    };

    let mut iter = 0usize;
    while iter < MAX_ITERS {
        let r = quat_to_mat3(q);
        let a = mul_mat_t_mat3(&r, mat);

        // Body-frame Riemannian gradient g = skew(A) and symmetric part S = 0.5 * (A + A^T).
        let g = [
            a[2][1] - a[1][2],
            a[0][2] - a[2][0],
            a[1][0] - a[0][1],
        ];
        let s = [
            a[0][0],
            a[1][1],
            a[2][2],
            0.5 * (a[0][1] + a[1][0]),
            0.5 * (a[0][2] + a[2][0]),
            0.5 * (a[1][2] + a[2][1]),
        ];
        let trace = s[0] + s[1] + s[2];
        let inv_tr = 1.0 / (trace.abs() + MIN_VAL);

        let (w, w2) = if let Some(w_newton) = solve_riemannian_hessian_spd3(s, g, ROT_EPS) {
            let nw2 = w_newton[0] * w_newton[0]
                + w_newton[1] * w_newton[1]
                + w_newton[2] * w_newton[2];
            if nw2 < ROT_EPS * ROT_EPS {
                break;
            }
            if nw2 > MAX_NEWTON_ANGLE * MAX_NEWTON_ANGLE {
                let wm = [g[0] * inv_tr, g[1] * inv_tr, g[2] * inv_tr];
                let wm2 = wm[0] * wm[0] + wm[1] * wm[1] + wm[2] * wm[2];
                (wm, wm2)
            } else {
                (w_newton, nw2)
            }
        } else {
            let wm = [g[0] * inv_tr, g[1] * inv_tr, g[2] * inv_tr];
            let wm2 = wm[0] * wm[0] + wm[1] * wm[1] + wm[2] * wm[2];
            if det::sqrt(wm2) < ROT_EPS {
                let sym = [
                    [s[0], s[3], s[4]],
                    [s[3], s[1], s[5]],
                    [s[4], s[5], s[2]],
                ];
                let eig = symmetric_eigen3_so3(&sym)?;
                let e0 = eig.eigenvalues[0];
                if e0 <= trace + EIG_SADDLE_EPS * (e0.abs() + trace.abs() + MIN_VAL) {
                    break;
                }
                // Stationary saddle or minimum: flip 180° around top eigenvector of S.
                let v0 = [
                    eig.eigenvectors[0][0],
                    eig.eigenvectors[1][0],
                    eig.eigenvectors[2][0],
                ];
                q = mul_quat_norm(q, [0.0, v0[0], v0[1], v0[2]]);
                iter += 1;
                continue;
            }
            (wm, wm2)
        };

        // Body-frame quaternion exponential: degree-6 Taylor avoids trig for |w| < 0.2 rad.
        let (cw, sw) = if w2 < TAYLOR_ANGLE * TAYLOR_ANGLE {
            let cw = 1.0 - w2 * (0.125 - w2 * ((1.0 / 384.0) - w2 * (1.0 / 46_080.0)));
            let sw = 0.5 - w2 * ((1.0 / 48.0) - w2 * ((1.0 / 3_840.0) - w2 * (1.0 / 645_120.0)));
            (cw, sw)
        } else {
            let wn = det::sqrt(w2);
            let (s_half, c_half) = det::sin_cos(0.5 * wn);
            (c_half, s_half / wn)
        };

        q = mul_quat_norm(q, [cw, w[0] * sw, w[1] * sw, w[2] * sw]);
        iter += 1;
    }

    if q[0] < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }
    let rotation = quat_to_mat3(q);
    Ok(PolarRotation3 {
        quaternion: q,
        rotation,
        iterations: iter,
    })
}

/// Convert unit quaternion `[w, x, y, z]` into a 3×3 row-major rotation matrix.
#[inline]
#[must_use]
pub fn quat_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let q00 = q[0] * q[0];
    let q01 = q[0] * q[1];
    let q02 = q[0] * q[2];
    let q03 = q[0] * q[3];
    let q11 = q[1] * q[1];
    let q12 = q[1] * q[2];
    let q13 = q[1] * q[3];
    let q22 = q[2] * q[2];
    let q23 = q[2] * q[3];
    let q33 = q[3] * q[3];
    [
        [q00 + q11 - q22 - q33, 2.0 * (q12 - q03), 2.0 * (q13 + q02)],
        [2.0 * (q12 + q03), q00 - q11 + q22 - q33, 2.0 * (q23 - q01)],
        [2.0 * (q13 - q02), 2.0 * (q23 + q01), q00 - q11 - q22 + q33],
    ]
}

#[inline]
fn mul_mat_mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
fn mul_mat_t_mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[0][i] * b[0][j] + a[1][i] * b[1][j] + a[2][i] * b[2][j];
        }
    }
    out
}

#[inline]
fn mul_quat_norm(q: [f64; 4], r: [f64; 4]) -> [f64; 4] {
    let n0 = q[0] * r[0] - q[1] * r[1] - q[2] * r[2] - q[3] * r[3];
    let n1 = q[0] * r[1] + q[1] * r[0] + q[2] * r[3] - q[3] * r[2];
    let n2 = q[0] * r[2] - q[1] * r[3] + q[2] * r[0] + q[3] * r[1];
    let n3 = q[0] * r[3] + q[1] * r[2] - q[2] * r[1] + q[3] * r[0];
    let norm = det::sqrt(n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3);
    if norm < MIN_VAL {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        let inv = 1.0 / norm;
        [n0 * inv, n1 * inv, n2 * inv, n3 * inv]
    }
}

/// Solve the 3×3 Riemannian Hessian system `(tr(S) I - S) w = g` via closed-form
/// symmetric adjugate if and only if `H = tr(S) I - S` is strictly SPD (Sylvester's
/// criterion on leading principal minors).
#[inline]
fn solve_riemannian_hessian_spd3(s: [f64; 6], g: [f64; 3], eps: f64) -> Option<[f64; 3]> {
    let h00 = s[1] + s[2];
    let h11 = s[0] + s[2];
    let h22 = s[0] + s[1];
    let h01 = -s[3];
    let h02 = -s[4];
    let h12 = -s[5];

    let c00 = h11 * h22 - h12 * h12;
    let c01 = h02 * h12 - h01 * h22;
    let c02 = h01 * h12 - h02 * h11;
    let det_h = h00 * c00 + h01 * c01 + h02 * c02;

    let scale = s[0].abs() + s[1].abs() + s[2].abs() + MIN_VAL;
    let tol = eps * scale;
    let tol2 = tol * scale;
    let tol3 = tol2 * scale;
    let minor2 = h00 * h11 - h01 * h01;
    if !(h00 > tol && minor2 > tol2 && det_h > tol3) {
        return None;
    }

    let c11 = h00 * h22 - h02 * h02;
    let c12 = h01 * h02 - h00 * h12;
    let c22 = minor2;
    let inv_det = 1.0 / det_h;
    Some([
        (c00 * g[0] + c01 * g[1] + c02 * g[2]) * inv_det,
        (c01 * g[0] + c11 * g[1] + c12 * g[2]) * inv_det,
        (c02 * g[0] + c12 * g[1] + c22 * g[2]) * inv_det,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det3(m: &[[f64; 3]; 3]) -> f64 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    fn max_abs_diff(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
        let mut m = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                m = m.max((a[i][j] - b[i][j]).abs());
            }
        }
        m
    }

    fn trace3(m: &[[f64; 3]; 3]) -> f64 {
        m[0][0] + m[1][1] + m[2][2]
    }

    fn axis_angle_quat(axis: [f64; 3], angle: f64) -> [f64; 4] {
        let n = det::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
        let (s, c) = det::sin_cos(0.5 * angle);
        [c, s * axis[0] / n, s * axis[1] / n, s * axis[2] / n]
    }

    #[test]
    fn symmetric_eigen3_so3_reconstructs_and_preserves_right_handed_so3() {
        let q_true = axis_angle_quat([1.0, -2.0, 0.7], 1.23);
        let r_true = quat_to_mat3(q_true);
        let diag_true = [5.5_f64, 1.2, -3.4];
        let mut d_mat = [[0.0; 3]; 3];
        for i in 0..3 {
            d_mat[i][i] = diag_true[i];
        }
        // A = R_true * diag(λ) * R_true^T.
        let r_t = [
            [r_true[0][0], r_true[1][0], r_true[2][0]],
            [r_true[0][1], r_true[1][1], r_true[2][1]],
            [r_true[0][2], r_true[1][2], r_true[2][2]],
        ];
        let a = mul_mat_mat3(&mul_mat_mat3(&r_true, &d_mat), &r_t);

        let eig = symmetric_eigen3_so3(&a).expect("eig3");
        // Eigenvalues strictly descending.
        for k in 0..3 {
            assert!(
                (eig.eigenvalues[k] - diag_true[k]).abs() < 1.0e-13,
                "eig[{k}]={} vs {}",
                eig.eigenvalues[k],
                diag_true[k]
            );
        }
        // R in SO(3): R^T R = I and det(R) = +1.
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let rtr = mul_mat_t_mat3(&eig.eigenvectors, &eig.eigenvectors);
        assert!(max_abs_diff(&rtr, &eye) < 1.0e-14);
        assert!((det3(&eig.eigenvectors) - 1.0).abs() < 1.0e-14);

        // Exact spectral reconstruction A = R diag(λ) R^T.
        let mut d_rec = [[0.0; 3]; 3];
        for i in 0..3 {
            d_rec[i][i] = eig.eigenvalues[i];
        }
        let rt_rec = [
            [eig.eigenvectors[0][0], eig.eigenvectors[1][0], eig.eigenvectors[2][0]],
            [eig.eigenvectors[0][1], eig.eigenvectors[1][1], eig.eigenvectors[2][1]],
            [eig.eigenvectors[0][2], eig.eigenvectors[1][2], eig.eigenvectors[2][2]],
        ];
        let a_rec = mul_mat_mat3(&mul_mat_mat3(&eig.eigenvectors, &d_rec), &rt_rec);
        assert!(max_abs_diff(&a, &a_rec) < 1.0e-13);

        // Refusals: asymmetric and NaN.
        assert!(matches!(
            symmetric_eigen3_so3(&[[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            Err(Polar3Error::NotSymmetric { .. })
        ));
        assert_eq!(
            symmetric_eigen3_so3(&[[f64::NAN; 3]; 3]),
            Err(Polar3Error::NonFinite)
        );
    }

    #[test]
    fn mat2_rot_converges_fast_on_anisotropic_stretch_and_escapes_180_degree_saddles() {
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        // 1. Strongly anisotropic stretch M = R_true * S (cond(S) = 1000):
        //    Riemannian Newton achieves quadratic convergence in a handful of iterations!
        let q_true = axis_angle_quat([0.3, -0.8, 0.5], 2.15);
        let r_true = quat_to_mat3(q_true);
        let s_aniso = [
            [1000.0, 12.0, -5.0],
            [12.0, 25.0, 3.0],
            [-5.0, 3.0, 1.0],
        ];
        let m_aniso = mul_mat_mat3(&r_true, &s_aniso);
        let res = mat2_rot(&m_aniso, None).expect("anisotropic polar");
        assert!(
            res.iterations <= 15,
            "Riemannian Newton should converge rapidly on anisotropic M, took {} iters",
            res.iterations
        );
        assert!(
            max_abs_diff(&res.rotation, &r_true) < 1.0e-11,
            "diff = {}",
            max_abs_diff(&res.rotation, &r_true)
        );
        assert!((det3(&res.rotation) - 1.0).abs() < 1.0e-14);

        // 2. Exact 180° rotation stationary saddle starting from identity:
        //    R_180 = diag(-1, -1, 1) has g(I) = 0; saddle flip MUST escape and recover R_180!
        let r_180 = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
        let res_180 = mat2_rot(&r_180, Some([1.0, 0.0, 0.0, 0.0])).expect("180 saddle");
        assert!(max_abs_diff(&res_180.rotation, &r_180) < 1.0e-12);
        assert!((det3(&res_180.rotation) - 1.0).abs() < 1.0e-14);

        // 3. Inverted reflection M = -I (det = -1): optimal proper rotation maximizes tr(R^T(-I)) = +1
        //    (whereas starting point R = I has tr = -3, the global minimum!).
        let neg_eye = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let res_ref = mat2_rot(&neg_eye, None).expect("reflection");
        assert!((det3(&res_ref.rotation) - 1.0).abs() < 1.0e-14);
        assert!(max_abs_diff(&mul_mat_t_mat3(&res_ref.rotation, &res_ref.rotation), &eye) < 1.0e-14);
        let tr_opt = trace3(&mul_mat_t_mat3(&res_ref.rotation, &neg_eye));
        assert!((tr_opt - 1.0).abs() < 1.0e-12, "tr = {tr_opt}");

        // 4. Zero matrix returns a clean valid proper rotation without NaN.
        let res_zero = mat2_rot(&[[0.0; 3]; 3], None).expect("zero");
        assert!((det3(&res_zero.rotation) - 1.0).abs() < 1.0e-14);
        assert!(max_abs_diff(&res_zero.rotation, &eye) < 1.0e-14);
    }
}
