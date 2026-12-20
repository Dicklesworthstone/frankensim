//! Voigt/tensor helpers: invariants, deviators, rotations. Convention:
//! `[xx, yy, zz, xy, yz, zx]` with TENSOR shear components (σ_xy stored
//! once, no engineering factor-2 — the factor lives in the contraction
//! helpers where it belongs).

use crate::{Tangent6, Voigt};

/// Tensor-shear Voigt components to the orthonormal Mandel representation.
/// Applies to either symmetric strain or symmetric stress, in xy/yz/zx order.
#[must_use]
pub fn to_mandel(value: &Voigt) -> Voigt {
    std::array::from_fn(|i| {
        if i < 3 {
            value[i]
        } else {
            core::f64::consts::SQRT_2 * value[i]
        }
    })
}

/// Orthonormal Mandel components to tensor-shear Voigt components.
#[must_use]
pub fn from_mandel(value: &Voigt) -> Voigt {
    std::array::from_fn(|i| {
        if i < 3 {
            value[i]
        } else {
            core::f64::consts::FRAC_1_SQRT_2 * value[i]
        }
    })
}

/// Work-conjugate stiffness conversion `D^-1 C_M D`, where
/// `D=diag(1,1,1,sqrt(2),sqrt(2),sqrt(2))`. A symmetric Mandel tensor becomes
/// symmetric under tensor double-contraction weights, not necessarily under
/// ordinary matrix transpose when normal/shear coupling is present.
#[must_use]
pub fn mandel_stiffness_to_voigt(stiffness: &Tangent6) -> Tangent6 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let scale = match (i < 3, j < 3) {
                (true, false) => core::f64::consts::SQRT_2,
                (false, true) => core::f64::consts::FRAC_1_SQRT_2,
                _ => 1.0,
            };
            stiffness[i][j] * scale
        })
    })
}

pub use fs_matdb::{
    StrainTensorBasis, StrainTensorNotation, StressTensorBasis, StressTensorNotation,
};

/// Trace of a Voigt tensor.
#[must_use]
pub fn trace(v: &Voigt) -> f64 {
    v[0] + v[1] + v[2]
}

/// Deviatoric part.
#[must_use]
pub fn deviator(v: &Voigt) -> Voigt {
    let m = trace(v) / 3.0;
    [v[0] - m, v[1] - m, v[2] - m, v[3], v[4], v[5]]
}

/// Double contraction `a : b` (tensor components ⇒ shear terms twice).
#[must_use]
pub fn contract(a: &Voigt, b: &Voigt) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + 2.0 * (a[3] * b[3] + a[4] * b[4] + a[5] * b[5])
}

/// Rotation-invariant Frobenius norm `sqrt(value:value)` of a symmetric tensor.
///
/// Tensor shear contributes twice. This is also the Euclidean norm of the
/// corresponding Mandel vector, not the maximum component or the J2 equivalent
/// strain. Scale before squaring so finite large/small strains or stresses do
/// not overflow/underflow before their norm does. A NaN component remains NaN.
#[must_use]
pub fn frobenius_norm(value: &Voigt) -> f64 {
    if value.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let scale = value
        .iter()
        .fold(0.0_f64, |largest, x| largest.max(x.abs()));
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let unit = value.map(|x| x / scale);
    scale * fs_math::det::sqrt(contract(&unit, &unit))
}

/// Von Mises equivalent stress `√(3/2 s:s)` of the deviator.
#[must_use]
pub fn von_mises(v: &Voigt) -> f64 {
    let s = deviator(v);
    fs_math::det::sqrt(1.5 * contract(&s, &s))
}

/// Rotate a Voigt tensor by a 3×3 rotation matrix: `Q ε Qᵀ`.
#[must_use]
pub fn rotate(v: &Voigt, q: &[[f64; 3]; 3]) -> Voigt {
    // Expand to full tensor, rotate, re-pack.
    let t = [[v[0], v[3], v[5]], [v[3], v[1], v[4]], [v[5], v[4], v[2]]];
    let mut qt = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                for l in 0..3 {
                    s += q[i][k] * t[k][l] * q[j][l];
                }
            }
            qt[i][j] = s;
        }
    }
    [qt[0][0], qt[1][1], qt[2][2], qt[0][1], qt[1][2], qt[0][2]]
}

/// Rotation matrix about a unit axis by an angle (Rodrigues; the
/// objectivity-test helper).
#[must_use]
pub fn rotation(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let (s, c) = (fs_math::det::sin(angle), fs_math::det::cos(angle));
    let [x, y, z] = axis;
    let one_c = 1.0 - c;
    [
        [
            c + x * x * one_c,
            x * y * one_c - z * s,
            x * z * one_c + y * s,
        ],
        [
            y * x * one_c + z * s,
            c + y * y * one_c,
            y * z * one_c - x * s,
        ],
        [
            z * x * one_c - y * s,
            z * y * one_c + x * s,
            c + z * z * one_c,
        ],
    ]
}

/// 3×3 matrix product (deformation-gradient helpers).
#[must_use]
pub fn matmul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for (k, bk) in b.iter().enumerate() {
                s += a[i][k] * bk[j];
            }
            out[i][j] = s;
        }
    }
    out
}

/// Rotate a 6×6 stiffness/modulus tensor in Mandel coordinates
/// `[xx, yy, zz, √2 xy, √2 yz, √2 zx]` by a 3×3 rotation matrix `q`:
/// `C_world = Q_6 C_principal Q_6ᵀ`.
#[must_use]
pub fn rotate_mandel(principal: [[f64; 6]; 6], rotation: [[f64; 3]; 3]) -> [[f64; 6]; 6] {
    let transform = mandel_rotation(rotation);
    let mut world = [[0.0; 6]; 6];
    for a in 0..6 {
        for b in 0..6 {
            for p in 0..6 {
                for q in 0..6 {
                    world[a][b] =
                        transform[a][p].mul_add(principal[p][q] * transform[b][q], world[a][b]);
                }
            }
        }
    }
    // Rotation is mathematically symmetric; retain the original orthotropic
    // operation tree and its deterministic triangle convention. Input symmetry
    // is checked before this step; this is not a projection of noisy source data.
    for row in 0..6 {
        for column in 0..row {
            world[row][column] = world[column][row];
        }
    }
    world
}

/// 6×6 orthogonal Bond rotation matrix in Mandel coordinates
/// `[xx, yy, zz, √2 xy, √2 yz, √2 zx]` induced by a 3×3 rotation `rotation`.
#[must_use]
pub fn mandel_rotation(rotation: [[f64; 3]; 3]) -> [[f64; 6]; 6] {
    if rotation == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        let mut identity = [[0.0; 6]; 6];
        for i in 0..6 {
            identity[i][i] = 1.0;
        }
        return identity;
    }
    let basis = mandel_basis();
    let mut transform = [[0.0; 6]; 6];
    for principal in 0..6 {
        let mut rotated = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for p in 0..3 {
                    for q in 0..3 {
                        rotated[i][j] = rotation[i][p]
                            .mul_add(basis[principal][p][q] * rotation[j][q], rotated[i][j]);
                    }
                }
            }
        }
        for world in 0..6 {
            for i in 0..3 {
                for j in 0..3 {
                    transform[world][principal] =
                        basis[world][i][j].mul_add(rotated[i][j], transform[world][principal]);
                }
            }
        }
    }
    transform
}

/// Orthonormal 3×3 symmetric tensor basis corresponding to Mandel coordinates
/// `[xx, yy, zz, √2 xy, √2 yz, √2 zx]`.
#[must_use]
pub fn mandel_basis() -> [[[f64; 3]; 3]; 6] {
    let mut basis = [[[0.0; 3]; 3]; 6];
    basis[0][0][0] = 1.0;
    basis[1][1][1] = 1.0;
    basis[2][2][2] = 1.0;
    let shear = core::f64::consts::FRAC_1_SQRT_2;
    basis[3][0][1] = shear;
    basis[3][1][0] = shear;
    basis[4][1][2] = shear;
    basis[4][2][1] = shear;
    basis[5][2][0] = shear;
    basis[5][0][2] = shear;
    basis
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g0_tensor_norm_uses_physical_shear_and_preserves_numeric_scale() {
        let value = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0];
        let expected = 168.0_f64.sqrt();
        for scale in [1e-300, 1.0, 1e300] {
            let actual = frobenius_norm(&value.map(|v| scale * v));
            assert!((actual / scale / expected - 1.0).abs() < 3e-15);
        }
        assert_eq!(frobenius_norm(&[0.0; 6]), 0.0);
        assert_eq!(
            frobenius_norm(&[f64::from_bits(1), 0.0, 0.0, 0.0, 0.0, 0.0]),
            f64::from_bits(1)
        );
        assert_eq!(
            frobenius_norm(&[f64::MAX, 0.0, 0.0, 0.0, 0.0, 0.0]),
            f64::MAX
        );
        assert!(frobenius_norm(&[f64::MAX; 6]).is_infinite());
        for component in 0..6 {
            let mut invalid = [0.0; 6];
            invalid[component] = f64::NAN;
            assert!(frobenius_norm(&invalid).is_nan());
            invalid[component] = f64::INFINITY;
            assert_eq!(frobenius_norm(&invalid), f64::INFINITY);
        }
    }

    #[test]
    fn g3_tensor_norm_is_unchanged_by_rotation() {
        for value in [
            [0.06, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.01, -0.02, 0.03, 0.04, -0.05, 0.06],
            [0.02, 0.02, 0.02, 0.0, 0.0, 0.0],
        ] {
            for angle in [0.0, 0.3, core::f64::consts::FRAC_PI_4, 2.1] {
                let rotated = rotate(&value, &rotation([0.0, 0.0, 1.0], angle));
                assert!((frobenius_norm(&rotated) / frobenius_norm(&value) - 1.0).abs() < 3e-15);
            }
        }
    }
}
