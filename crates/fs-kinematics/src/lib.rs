//! `fs-kinematics` — nonlinear configuration graphs, 11-joint catalog,
//! non-commutative `SE(3)`/`SE(2)` holonomy, finite-branch continuation &
//! monodromy, and Pfaffian nonholonomic distributions with Frobenius refusal
//! (`frankensim-ext-kinematics-config-graph-krc5`, `e1.configuration_graph`).
//!
//! **Strict L3 separation:** this crate owns purely kinematic geometry and
//! velocity-level Pfaffian distributions. It contains **NO elasticity** and
//! **NO dynamics**, keeping the workspace crate graph acyclic (`fs-mbd` depends
//! on `fs-kinematics`, never the reverse).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod geneva;
pub mod graph;
pub mod joints;
pub mod nonholonomic;
pub mod rigidity;
pub mod synthesis;
pub mod trochoid;

use core::fmt;
use fs_ga::GaError;

/// Internal IEEE-754 elementary math and outward-rounding helpers (avoiding
/// undeclared dependency edges outside `proposed-manifest-fixture.json`).
pub(crate) mod det {
    #[inline]
    pub(crate) fn sin(x: f64) -> f64 {
        x.sin()
    }
    #[inline]
    pub(crate) fn cos(x: f64) -> f64 {
        x.cos()
    }
    #[inline]
    pub(crate) fn sqrt(x: f64) -> f64 {
        x.sqrt()
    }
    #[inline]
    pub(crate) fn atan2(y: f64, x: f64) -> f64 {
        y.atan2(x)
    }
    #[inline]
    pub(crate) fn acos(x: f64) -> f64 {
        x.acos()
    }
    #[inline]
    pub(crate) fn next_down(x: f64) -> f64 {
        x.next_down()
    }
    #[inline]
    pub(crate) fn next_up(x: f64) -> f64 {
        x.next_up()
    }
}

/// Pure-Rust FIPS 180-4 / RFC 6234 SHA-256 digest for deterministic canonical
/// configuration identities (zero undeclared dependencies).
pub(crate) fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Maximum bodies admitted in one [`graph::ConfigurationConstraintGraph`].
pub const MAX_BODIES: usize = 128;
/// Maximum joints admitted in one [`graph::ConfigurationConstraintGraph`].
pub const MAX_JOINTS: usize = 256;
/// Maximum fundamental kinematic loops extracted in one holonomy report.
pub const MAX_LOOPS: usize = 64;
/// Maximum continuation steps admitted in one branch trace.
pub const MAX_CONTINUATION_STEPS: usize = 4_096;
/// Maximum configuration dimension for dense Pfaffian nonholonomic distributions.
pub const MAX_PFAFFIAN_DIM: usize = 12;

/// Explicit coordinate/unit declaration carried by kinematic graphs and joints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KinematicsFrameSpec {
    /// Declared reference frame identifier (e.g. `"world_si"`).
    pub frame_id: String,
    /// Declared length unit label (`"m"` or `"mm"`).
    pub length_unit: LengthUnit,
    /// Declared angle unit label (always `"rad"` internally).
    pub angle_unit: &'static str,
}

/// Supported explicit length units for unit-rescaling equivariance and mismatch refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LengthUnit {
    /// SI meters [m].
    Meters,
    /// Millimeters [mm] (`1e-3 m`).
    Millimeters,
}

impl LengthUnit {
    /// Scale factor converting this unit to SI meters.
    #[must_use]
    pub const fn to_meters_scale(self) -> f64 {
        match self {
            Self::Meters => 1.0,
            Self::Millimeters => 1.0e-3,
        }
    }

    /// Canonical unit label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Meters => "m",
            Self::Millimeters => "mm",
        }
    }
}

impl Default for KinematicsFrameSpec {
    fn default() -> Self {
        Self {
            frame_id: "world_si".to_string(),
            length_unit: LengthUnit::Meters,
            angle_unit: "rad",
        }
    }
}

/// Typed refusal surface for `fs-kinematics`.
#[derive(Debug, Clone, PartialEq)]
pub enum KinematicsError {
    /// Invalid, empty, NaN/Inf, or out-of-range parameter.
    InvalidInput(&'static str),
    /// Declared hard capacity or work budget exceeded.
    BoundExceeded {
        /// Bounded resource name.
        what: &'static str,
        /// Caller-supplied count.
        offered: usize,
        /// Hard upper bound.
        limit: usize,
    },
    /// Duplicate body or joint identifier.
    DuplicateId(String),
    /// Joint references an undeclared body identifier.
    UnknownBody(String),
    /// Frame or unit convention mismatch between coupled kinematic records.
    FrameOrUnitMismatch {
        /// Expected frame/unit description.
        expected: String,
        /// Observed frame/unit description.
        found: String,
    },
    /// Underlying `fs-ga` geometric-algebra or Lie-group error.
    Ga(GaError),
    /// Assembly or continuation solver encountered a rank-deficient / singular Jacobian
    /// or failed to converge within its iteration budget.
    SingularOrUnconverged {
        /// Diagnostic reason code.
        reason: &'static str,
        /// Final residual Euclidean norm.
        residual_norm: f64,
        /// Minimum singular/pivot ratio observed.
        min_pivot: f64,
    },
    /// Target mechanism configuration is geometrically unreachable (e.g. triangle inequality breach).
    InfeasibleAssembly(&'static str),
    /// Requested `motor_log` lies outside the principal chart reach (`|theta| >= pi - margin`).
    OutsideLogChartReach {
        /// Rotation angle magnitude [rad].
        angle_rad: f64,
        /// Admitted maximum principal chart angle [rad].
        max_reach_rad: f64,
    },
    /// Frobenius refusal: a non-involutive Pfaffian velocity constraint `A(q) qdot = 0`
    /// CANNOT be rewritten as a positional holonomic constraint!
    NonholonomicFrobeniusRefusal {
        /// Maximum Lie-bracket curvature residual `||A(q) [g_i, g_j](q)||`.
        bracket_curvature: f64,
        /// Bracket-growth flag `(dim D_0, dim D_1, dim D_2)`.
        growth_vector: [usize; 3],
    },
    /// Declared local observation spaces do not satisfy sheaf locality/gluing axioms.
    SheafAxiomViolated(&'static str),
    /// Analytic, dual-number AD, and finite-difference Jacobians disagreed beyond tolerance.
    JacobianVerificationFailed {
        /// Max absolute deviation between analytic and AD.
        analytic_vs_ad: f64,
        /// Max absolute deviation between analytic and central FD.
        analytic_vs_fd: f64,
        /// Admitted tolerance.
        tolerance: f64,
    },
    /// Cooperative cancellation observed before publication.
    Cancelled,
}

impl fmt::Display for KinematicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fs-kinematics refusal: {self:?}")
    }
}

impl std::error::Error for KinematicsError {}

impl From<GaError> for KinematicsError {
    fn from(err: GaError) -> Self {
        Self::Ga(err)
    }
}

/// Forward-mode dual number `(val, dot)` for exact machine-precision AD Jacobian cross-checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual {
    /// Primal value.
    pub v: f64,
    /// Directional derivative.
    pub d: f64,
}

impl Dual {
    /// Constant dual number with zero derivative.
    #[must_use]
    pub const fn constant(v: f64) -> Self {
        Self { v, d: 0.0 }
    }

    /// Seeded variable dual number `(v, 1.0)`.
    #[must_use]
    pub const fn var(v: f64) -> Self {
        Self { v, d: 1.0 }
    }

    /// Add two dual numbers.
    #[must_use]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: self.d + rhs.d,
        }
    }

    /// Subtract two dual numbers.
    #[must_use]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d: self.d - rhs.d,
        }
    }

    /// Negate a dual number.
    #[must_use]
    pub fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: -self.d,
        }
    }

    /// Multiply two dual numbers.
    #[must_use]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d: self.d * rhs.v + self.v * rhs.d,
        }
    }

    /// Scale by scalar constant.
    #[must_use]
    pub fn scale(self, s: f64) -> Self {
        Self {
            v: self.v * s,
            d: self.d * s,
        }
    }

    /// Divide two dual numbers.
    #[must_use]
    pub fn div(self, rhs: Self) -> Self {
        Self {
            v: self.v / rhs.v,
            d: (self.d * rhs.v - self.v * rhs.d) / (rhs.v * rhs.v),
        }
    }

    /// Deterministic sine on dual numbers.
    #[must_use]
    pub fn sin(self) -> Self {
        Self {
            v: det::sin(self.v),
            d: det::cos(self.v) * self.d,
        }
    }

    /// Deterministic cosine on dual numbers.
    #[must_use]
    pub fn cos(self) -> Self {
        Self {
            v: det::cos(self.v),
            d: -det::sin(self.v) * self.d,
        }
    }

    /// Deterministic square root on positive dual numbers.
    #[must_use]
    pub fn sqrt(self) -> Self {
        let s = det::sqrt(self.v);
        Self {
            v: s,
            d: if s > 0.0 { 0.5 * self.d / s } else { 0.0 },
        }
    }

    /// Deterministic two-argument arctangent `atan2(y, x)` on dual numbers.
    #[must_use]
    pub fn atan2(y: Self, x: Self) -> Self {
        let r2 = x.v * x.v + y.v * y.v;
        Self {
            v: det::atan2(y.v, x.v),
            d: if r2 > 0.0 {
                (x.v * y.d - y.v * x.d) / r2
            } else {
                0.0
            },
        }
    }
}

/// Planar rigid pose in `SE(2)` `(x, y, theta)` with exact embedding into `SE(3)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Se2Pose {
    /// X translation [length unit].
    pub x: f64,
    /// Y translation [length unit].
    pub y: f64,
    /// Counterclockwise planar rotation angle [rad].
    pub theta: f64,
}

impl Se2Pose {
    /// Identity planar pose `(0, 0, 0)`.
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        theta: 0.0,
    };

    /// Construct a validated finite `SE(2)` pose.
    pub fn new(x: f64, y: f64, theta: f64) -> Result<Self, KinematicsError> {
        if !x.is_finite() || !y.is_finite() || !theta.is_finite() {
            return Err(KinematicsError::InvalidInput("Se2Pose must be finite"));
        }
        Ok(Self { x, y, theta })
    }

    /// Compose `self * rhs` in `SE(2)`.
    #[must_use]
    pub fn compose(self, rhs: Self) -> Self {
        let c = det::cos(self.theta);
        let s = det::sin(self.theta);
        Self {
            x: self.x + c * rhs.x - s * rhs.y,
            y: self.y + s * rhs.x + c * rhs.y,
            theta: self.theta + rhs.theta,
        }
    }

    /// Exact inverse pose in `SE(2)`.
    #[must_use]
    pub fn inverse(self) -> Self {
        let c = det::cos(self.theta);
        let s = det::sin(self.theta);
        Self {
            x: -(c * self.x + s * self.y),
            y: s * self.x - c * self.y,
            theta: -self.theta,
        }
    }

    /// Transform a 2-D body-local point into world coordinates.
    #[must_use]
    pub fn transform_point(self, p: [f64; 2]) -> [f64; 2] {
        let c = det::cos(self.theta);
        let s = det::sin(self.theta);
        [
            self.x + c * p[0] - s * p[1],
            self.y + s * p[0] + c * p[1],
        ]
    }

    /// Embed into 3-D `fs_ga::Se3` (rotation about `+Z`, translation `(x, y, 0)`).
    pub fn to_se3(self) -> Result<fs_ga::Se3, KinematicsError> {
        let rot = fs_ga::So3::exp(fs_ga::So3Tangent::new(fs_ga::Vec3::new(
            0.0, 0.0, self.theta,
        )))?;
        Ok(fs_ga::Se3::from_parts(
            rot,
            fs_ga::Vec3::new(self.x, self.y, 0.0),
        )?)
    }

    /// Apply a body-frame planar twist perturbation `xi = [vx, vy, wz]` via exact `SE(2)` exponential.
    #[must_use]
    pub fn body_plus(self, xi: [f64; 3]) -> Self {
        let [vx, vy, wz] = xi;
        let (dx, dy) = if wz.abs() < 1.0e-8 {
            // 4-term Taylor series for left Jacobian V(wz) * [vx, vy]:
            let w2 = wz * wz;
            let a = 1.0 - w2 / 6.0 + w2 * w2 / 120.0;
            let b = 0.5 * wz - wz * w2 / 24.0;
            (a * vx - b * vy, b * vx + a * vy)
        } else {
            let s = det::sin(wz) / wz;
            let c = (1.0 - det::cos(wz)) / wz;
            (s * vx - c * vy, c * vx + s * vy)
        };
        self.compose(Self {
            x: dx,
            y: dy,
            theta: wz,
        })
    }
}

/// Deterministic column-pivoted modified Gram-Schmidt rank and pivot spectrum of an `m x n`
/// row-major matrix, returning `(rank, max_pivot, min_nonzero_pivot)`.
pub(crate) fn matrix_rank_and_pivots(
    a_row_major: &[f64],
    m: usize,
    n: usize,
    rel_tol: f64,
) -> (usize, f64, f64) {
    if m == 0 || n == 0 {
        return (0, 0.0, 0.0);
    }
    let mut cols: Vec<Vec<f64>> = (0..n)
        .map(|c| (0..m).map(|r| a_row_major[r * n + c]).collect())
        .collect();
    let mut used = vec![false; n];
    let mut max_piv = 0.0_f64;
    let mut min_piv = f64::INFINITY;
    let mut rank = 0usize;

    let safe_norm = |v: &[f64]| -> f64 {
        let s = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        if s == 0.0 || !s.is_finite() {
            return s;
        }
        let inv = 1.0 / s;
        s * det::sqrt(v.iter().map(|x| (x * inv) * (x * inv)).sum::<f64>())
    };

    for _ in 0..m.min(n) {
        let mut best_c = None;
        let mut best_n = 0.0_f64;
        for (c, col) in cols.iter().enumerate() {
            if used[c] {
                continue;
            }
            let cn = safe_norm(col);
            if cn > best_n {
                best_n = cn;
                best_c = Some(c);
            }
        }
        let Some(piv) = best_c else { break };
        if rank == 0 {
            max_piv = best_n;
        }
        if max_piv == 0.0 || best_n <= rel_tol * max_piv {
            break;
        }
        used[piv] = true;
        rank += 1;
        min_piv = min_piv.min(best_n);
        let q: Vec<f64> = cols[piv].iter().map(|x| x / best_n).collect();
        // Twice-orthogonalized MGS against remaining columns for numerical precision:
        for (c, col) in cols.iter_mut().enumerate() {
            if used[c] {
                continue;
            }
            for _ in 0..2 {
                let dot: f64 = col.iter().zip(&q).map(|(x, y)| x * y).sum();
                for (x, y) in col.iter_mut().zip(&q) {
                    *x -= dot * *y;
                }
            }
        }
    }
    if rank == 0 {
        min_piv = 0.0;
    }
    (rank, max_piv, min_piv)
}

/// Small dense Gaussian elimination with partial pivoting (`n x n` row-major).
pub(crate) fn solve_dense_linear(
    mut a: Vec<f64>,
    mut b: Vec<f64>,
    n: usize,
) -> Result<Vec<f64>, KinematicsError> {
    if n == 0 || a.len() != n * n || b.len() != n {
        return Err(KinematicsError::InvalidInput("dense linear system size mismatch"));
    }
    let scale = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale == 0.0 {
        return Err(KinematicsError::SingularOrUnconverged {
            reason: "zero_or_nonfinite_jacobian",
            residual_norm: f64::INFINITY,
            min_pivot: 0.0,
        });
    }
    let piv_tol = 1.0e-13 * scale;
    let mut min_piv = f64::INFINITY;
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if !best.is_finite() || best <= piv_tol {
            return Err(KinematicsError::SingularOrUnconverged {
                reason: "rank_deficient_jacobian",
                residual_norm: f64::INFINITY,
                min_pivot: best,
            });
        }
        min_piv = min_piv.min(best);
        if piv != col {
            for k in col..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            if factor != 0.0 {
                for k in (col + 1)..n {
                    a[row * n + k] -= factor * a[col * n + k];
                }
                b[row] -= factor * b[col];
            }
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        let xi = sum / a[i * n + i];
        if !xi.is_finite() {
            return Err(KinematicsError::SingularOrUnconverged {
                reason: "nonfinite_linear_solve",
                residual_norm: f64::INFINITY,
                min_pivot: min_piv,
            });
        }
        x[i] = xi;
    }
    Ok(x)
}

/// Wrap an angle into `(-pi, pi]`.
#[must_use]
pub fn wrap_angle_pi(angle: f64) -> f64 {
    det::atan2(det::sin(angle), det::cos(angle))
}
