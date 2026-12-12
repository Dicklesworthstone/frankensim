//! Deterministic row-vector 4×4 affine/SE(3) & quaternion algebra matching OpenUSD
//! `GfMatrix4d` / `GfQuatd` conventions (row-vector multiplication `p' = p * M`,
//! translation in row 3 `[m[3][0], m[3][1], m[3][2]]`), zero `unsafe`, zero `.mul_add`.

#![forbid(unsafe_code)]

use fs_math::det;

/// 4×4 double-precision matrix in OpenUSD row-vector convention (`p' = p * M`).
///
/// Translation resides in `m[3][0..3]` and the linear 3×3 block is `m[0..3][0..3]`
/// (row `i` is the image of basis vector `e_i`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub rows: [[f64; 4]; 4],
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        rows: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    #[must_use]
    pub const fn from_rows(rows: [[f64; 4]; 4]) -> Self {
        Self { rows }
    }

    #[must_use]
    pub const fn from_translation(t: [f64; 3]) -> Self {
        Self {
            rows: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [t[0], t[1], t[2], 1.0],
            ],
        }
    }

    #[must_use]
    pub const fn from_scale(s: [f64; 3]) -> Self {
        Self {
            rows: [
                [s[0], 0.0, 0.0, 0.0],
                [0.0, s[1], 0.0, 0.0],
                [0.0, 0.0, s[2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Build row-vector rigid transform from unit quaternion `[w, x, y, z]` and translation `t`.
    ///
    /// For any row vector `p`, `(p * M).xyz = R(q) * p + t`, where `R(q)` is the standard
    /// column-vector rotation matrix, so row `i` of `M` is column `i` of `R(q)` (`R^T`).
    #[must_use]
    pub fn from_quat_translation(q_raw: [f64; 4], t: [f64; 3]) -> Self {
        let q = quat_normalize(q_raw);
        let r = quat_to_rot_col(q);
        // Row i of row-vector transform is column i of column-vector rotation R.
        Self {
            rows: [
                [r[0][0], r[1][0], r[2][0], 0.0],
                [r[0][1], r[1][1], r[2][1], 0.0],
                [r[0][2], r[1][2], r[2][2], 0.0],
                [t[0], t[1], t[2], 1.0],
            ],
        }
    }

    /// Matrix product `self * rhs` (applies `self` first, then `rhs`, in OpenUSD row-vector convention).
    #[must_use]
    pub fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                out[i][j] = self.rows[i][0] * rhs.rows[0][j]
                    + self.rows[i][1] * rhs.rows[1][j]
                    + self.rows[i][2] * rhs.rows[2][j]
                    + self.rows[i][3] * rhs.rows[3][j];
            }
        }
        Self { rows: out }
    }

    #[must_use]
    pub fn transform_point(self, p: [f64; 3]) -> [f64; 3] {
        [
            p[0] * self.rows[0][0] + p[1] * self.rows[1][0] + p[2] * self.rows[2][0] + self.rows[3][0],
            p[0] * self.rows[0][1] + p[1] * self.rows[1][1] + p[2] * self.rows[2][1] + self.rows[3][1],
            p[0] * self.rows[0][2] + p[1] * self.rows[1][2] + p[2] * self.rows[2][2] + self.rows[3][2],
        ]
    }

    #[must_use]
    pub const fn translation(self) -> [f64; 3] {
        [self.rows[3][0], self.rows[3][1], self.rows[3][2]]
    }

    /// Determinant of the upper-left 3×3 linear block.
    #[must_use]
    pub fn det3(self) -> f64 {
        let a = self.rows;
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    }

    /// Exact affine inverse (assuming bottom-right column `[0, 0, 0, 1]^T`), returning `(inv, det3)`.
    #[must_use]
    pub fn inverse_affine(self) -> Option<(Self, f64)> {
        let a = self.rows;
        let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
        let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
        let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
        let d = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
        if !d.is_finite() || d.abs() <= 1.0e-18 {
            return None;
        }
        let inv_d = 1.0 / d;
        let c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]);
        let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
        let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
        let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
        let c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]);
        let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        let l_inv = [
            [c00 * inv_d, c10 * inv_d, c20 * inv_d],
            [c01 * inv_d, c11 * inv_d, c21 * inv_d],
            [c02 * inv_d, c12 * inv_d, c22 * inv_d],
        ];
        let t = self.translation();
        let t_inv = [
            -(t[0] * l_inv[0][0] + t[1] * l_inv[1][0] + t[2] * l_inv[2][0]),
            -(t[0] * l_inv[0][1] + t[1] * l_inv[1][1] + t[2] * l_inv[2][1]),
            -(t[0] * l_inv[0][2] + t[1] * l_inv[1][2] + t[2] * l_inv[2][2]),
        ];
        Some((
            Self {
                rows: [
                    [l_inv[0][0], l_inv[0][1], l_inv[0][2], 0.0],
                    [l_inv[1][0], l_inv[1][1], l_inv[1][2], 0.0],
                    [l_inv[2][0], l_inv[2][1], l_inv[2][2], 0.0],
                    [t_inv[0], t_inv[1], t_inv[2], 1.0],
                ],
            },
            d,
        ))
    }

    /// Factor `M_3x3` (row-vector linear block) into `(scale, unit_quat_wxyz, has_shear)`
    /// via Gram-Schmidt row orthonormalization (matching `GfMatrix4d::Factor` for TRS/SRT).
    #[must_use]
    pub fn factor_scale_and_quat(self) -> ([f64; 3], [f64; 4], bool) {
        let mut r0 = [self.rows[0][0], self.rows[0][1], self.rows[0][2]];
        let mut r1 = [self.rows[1][0], self.rows[1][1], self.rows[1][2]];
        let mut r2 = [self.rows[2][0], self.rows[2][1], self.rows[2][2]];

        let mut sx = vec3_norm(r0);
        if sx > 1.0e-15 {
            r0 = vec3_scale(r0, 1.0 / sx);
        } else {
            r0 = [1.0, 0.0, 0.0];
        }

        let sh_xy = vec3_dot(r0, r1);
        r1 = vec3_sub(r1, vec3_scale(r0, sh_xy));
        let mut sy = vec3_norm(r1);
        if sy > 1.0e-15 {
            r1 = vec3_scale(r1, 1.0 / sy);
        } else {
            r1 = [0.0, 1.0, 0.0];
        }

        let sh_xz = vec3_dot(r0, r2);
        let sh_yz = vec3_dot(r1, r2);
        r2 = vec3_sub(vec3_sub(r2, vec3_scale(r0, sh_xz)), vec3_scale(r1, sh_yz));
        let mut sz = vec3_norm(r2);
        if sz > 1.0e-15 {
            r2 = vec3_scale(r2, 1.0 / sz);
        } else {
            r2 = [0.0, 0.0, 1.0];
        }

        // Preserve handedness: if det(R) < 0, negate scale and rows.
        let det_r = vec3_dot(r0, vec3_cross(r1, r2));
        if det_r < 0.0 {
            sx = -sx;
            sy = -sy;
            sz = -sz;
            r0 = vec3_scale(r0, -1.0);
            r1 = vec3_scale(r1, -1.0);
            r2 = vec3_scale(r2, -1.0);
        }

        // Convert row-vector basis rows (r0, r1, r2) to column-vector rotation matrix R = [r0; r1; r2]^T.
        let rot_col = [
            [r0[0], r1[0], r2[0]],
            [r0[1], r1[1], r2[1]],
            [r0[2], r1[2], r2[2]],
        ];
        let q = rot_col_to_quat(rot_col);
        let shear_mag = sh_xy.abs().max(sh_xz.abs()).max(sh_yz.abs());
        let scale_ref = sx.abs().max(sy.abs()).max(sz.abs()).max(1.0);
        let has_shear = shear_mag > 1.0e-6 * scale_ref;
        ([sx, sy, sz], q, has_shear)
    }

    /// Maximum off-diagonal / unit-length deviation `||L^T L - diag(s^2)||_inf` measuring
    /// linear shear (0 for any orthogonal rotation + uniform/non-uniform pre-scale, >0 for shear).
    #[must_use]
    pub fn orthogonality_error_after_removing_row_norms(self) -> f64 {
        let mut rows = [
            [self.rows[0][0], self.rows[0][1], self.rows[0][2]],
            [self.rows[1][0], self.rows[1][1], self.rows[1][2]],
            [self.rows[2][0], self.rows[2][1], self.rows[2][2]],
        ];
        for r in &mut rows {
            let n = vec3_norm(*r);
            if n > 1.0e-15 {
                *r = vec3_scale(*r, 1.0 / n);
            }
        }
        let d01 = vec3_dot(rows[0], rows[1]).abs();
        let d02 = vec3_dot(rows[0], rows[2]).abs();
        let d12 = vec3_dot(rows[1], rows[2]).abs();
        d01.max(d02).max(d12)
    }
}

#[inline]
#[must_use]
pub fn vec3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
#[must_use]
pub fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
#[must_use]
pub fn vec3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
#[must_use]
pub fn vec3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
#[must_use]
pub fn vec3_norm(a: [f64; 3]) -> f64 {
    det::sqrt(vec3_dot(a, a))
}

#[must_use]
pub fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !n2.is_finite() || n2 <= 1.0e-24 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = 1.0 / det::sqrt(n2);
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[must_use]
pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Shortest-arc spherical linear interpolation (`SLERP`) between unit quaternions `q0` and `q1`.
#[must_use]
pub fn quat_slerp(q0_raw: [f64; 4], q1_raw: [f64; 4], t: f64) -> [f64; 4] {
    let q0 = quat_normalize(q0_raw);
    let mut q1 = quat_normalize(q1_raw);
    let mut dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
    if dot < 0.0 {
        dot = -dot;
        q1 = [-q1[0], -q1[1], -q1[2], -q1[3]];
    }
    let dot = dot.clamp(-1.0, 1.0);
    if dot > 0.999_999_95 {
        return quat_normalize([
            q0[0] + t * (q1[0] - q0[0]),
            q0[1] + t * (q1[1] - q0[1]),
            q0[2] + t * (q1[2] - q0[2]),
            q0[3] + t * (q1[3] - q0[3]),
        ]);
    }
    let theta = det::acos(dot);
    let sin_theta = det::sin(theta);
    let w0 = det::sin((1.0 - t) * theta) / sin_theta;
    let w1 = det::sin(t * theta) / sin_theta;
    quat_normalize([
        w0 * q0[0] + w1 * q1[0],
        w0 * q0[1] + w1 * q1[1],
        w0 * q0[2] + w1 * q1[2],
        w0 * q0[3] + w1 * q1[3],
    ])
}

#[must_use]
pub fn quat_from_axis_angle(axis: [f64; 3], angle_rad: f64) -> [f64; 4] {
    let n = vec3_norm(axis);
    if n <= 1.0e-15 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let (s, c) = det::sin_cos(0.5 * angle_rad);
    let inv = s / n;
    [c, axis[0] * inv, axis[1] * inv, axis[2] * inv]
}

#[must_use]
pub fn quat_to_rot_col(q_raw: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = quat_normalize(q_raw);
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

#[must_use]
pub fn rot_col_to_quat(r: [[f64; 3]; 3]) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q = if tr > 0.0 {
        let s = det::sqrt(tr + 1.0) * 2.0;
        [
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = det::sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0;
        [
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = det::sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0;
        [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ]
    } else {
        let s = det::sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0;
        [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ]
    };
    let q = quat_normalize(q);
    if q[0] < 0.0 {
        [-q[0], -q[1], -q[2], -q[3]]
    } else {
        q
    }
}
