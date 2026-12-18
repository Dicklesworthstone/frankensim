//! Floating rigid-body multi-span termination junction (`frankensim-wcoys`).
//!
//! Couples `N >= 1` tensioned waveguide spans (cables, belt spans, suspended
//! platform tendons, or instrument afterlengths) through a single suspended
//! 6-DOF rigid body whose physical inertia is validated and owned by
//! [`fs_mbd::articulated::SpatialInertia`] and whose traveling-wave terminals
//! follow [`fs_vfit::waveguide::network::WaveguideNetwork`].
//!
//! # Coordinate & Power Conventions
//!
//! Following `fs_mbd::articulated::SpatialInertia::matrix()`, spatial 6-vectors
//! use `[angular, linear]` ordering about the body reference origin `O`:
//!
//! - Incremental displacement `q = [theta_x, theta_y, theta_z, u_x, u_y, u_z]`
//!   (`[rad, m]`).
//! - Spatial velocity `v = [omega_x, omega_y, omega_z, v_Ox, v_Oy, v_Oz]`
//!   (`[rad/s, m/s]`).
//! - Dual spatial wrench `w = [tau_Ox, tau_Oy, tau_Oz, F_Ox, F_Oy, F_Oz]`
//!   (`[N*m, N]`).
//!
//! Attachment `k` at body-frame offset `r_k` with unit polarization direction
//! `e_k` has kinematic Jacobian row
//! `g_k = [r_k x e_k, e_k]`, so its simultaneous scalar velocity is
//! `v_k = g_k . v` and the dual force pullback is `w_spans = sum_k f_k g_k`.
//! This Dirac interconnection preserves instantaneous power identically:
//! `w_spans . v == sum_k f_k v_k`.
//!
//! # Waveguide Terminal Algebra & Exact Midpoint Passivity
//!
//! Each span `k` carries positive mechanical wave impedance `Z_k = sqrt(T_k * mu_k)`
//! (mapped onto `WaveguideNetwork`'s effort/flow variables: effort = force [N],
//! flow = velocity [m/s]). Using `fs-vfit`'s scattering sign convention where
//! `a_k` is the arriving force wave and `b_k` is the departing force wave:
//!
//! - `f_k = a_k + b_k = 2 a_k - Z_k v_k`,
//! - `v_k = (a_k - b_k) / Z_k`,
//! - `b_k = a_k - Z_k v_k`.
//!
//! Discretizing the rigid body over positive step `dt` by the implicit midpoint
//! rule with `v_mid = (v^n + v^{n+1}) / 2` and `q_mid = q^n + (dt / 2) v_mid`
//! yields the constant, unconditionally symmetric positive definite `6 x 6`
//! linear system
//!
//! ```text
//! (2/dt * M + C + (dt/2) * K + G^T Z G) v_mid
//!     = (2/dt) M v^n - K q^n + 2 G^T a + w_ext
//! ```
//!
//! where `M > 0`, `C >= 0`, `K >= 0`, and `G^T Z G >= 0`. Its Cholesky factor
//! (with symmetric diagonal equilibration for conditioning across rigid-support
//! stiffness sweeps) is precomputed once at construction; warm stepping performs
//! zero heap allocations when using caller-owned scratch or fixed buffers.
//!
//! On every accepted step, the discrete First-Law energy balance
//!
//! ```text
//! dT_body + dV_body + D_body - W_spans_into_body - W_ext == 0
//! ```
//!
//! holds to floating-point roundoff, guaranteeing unconditional discrete
//! passivity for every `dt > 0`, `M > 0`, `C >= 0`, `K >= 0`, and `Z_k > 0`.
//!
//! # Scope Limits (No-Claims)
//!
//! Small-displacement linearized kinematics about the declared reference pose;
//! large finite rotations (nonlinear `SE(3)` geometric stiffness and gyroscopic
//! `omega x (I omega)` torque), unilateral slack/lift-off, and acoustic
//! radiation receivers are outside this module's claim.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;
use core::mem::size_of;
use fs_ga::Mat6;
use fs_mbd::articulated::SpatialInertia;
use fs_vfit::waveguide::WaveguideError;
use fs_vfit::waveguide::network::{DrivenWave, NetworkFrame, NetworkNode, WaveguideNetwork};

/// Symmetry tolerance relative to matrix infinity-scale for user-supplied `K`/`C`.
const SYMMETRY_REL_TOL: f64 = 1.0e-12;
/// Positive-semidefinite eigenvalue floor relative to matrix scale.
const PSD_REL_TOL: f64 = 1.0e-12;
/// Minimum acceptable Cholesky pivot on the diagonally equilibrated SPD matrix.
const CHOLESKY_PIVOT_MIN: f64 = 1.0e-15;
/// Relative tolerance when matching a waveguide network's port impedance.
const IMPEDANCE_MATCH_REL_TOL: f64 = 1.0e-12;
/// Relative tolerance when matching a waveguide network's clock step.
const CLOCK_MATCH_REL_TOL: f64 = 1.0e-12;

/// Typed refusal for invalid configuration, mismatch, or numerical failure.
#[derive(Clone, Debug, PartialEq)]
pub enum FloatingTerminationFailure {
    /// A numeric parameter was NaN or infinite.
    NonFinite {
        /// Offending field or quantity name.
        what: &'static str,
    },
    /// Time step must be strictly positive and finite.
    InvalidTimeStep,
    /// At least one tensioned span attachment is required.
    EmptyAttachments,
    /// An attachment polarization vector had zero or subnormal norm.
    ZeroDirection {
        /// Zero-based attachment or mount index.
        index: usize,
    },
    /// Span wave impedance must be strictly positive and finite.
    NonPositiveImpedance {
        /// Zero-based attachment index.
        index: usize,
    },
    /// Support mount stiffness or damping was negative.
    NegativeSupportParameter {
        /// Zero-based mount index.
        index: usize,
        /// Parameter name.
        what: &'static str,
    },
    /// Supplied `6 x 6` stiffness or damping matrix failed symmetry check.
    AsymmetricMatrix {
        /// Matrix name (`stiffness` or `damping`).
        what: &'static str,
        /// Maximum absolute asymmetry `|A_ij - A_ji|`.
        defect: f64,
    },
    /// Supplied `6 x 6` stiffness or damping matrix was not positive semidefinite.
    IndefiniteMatrix {
        /// Matrix name (`stiffness` or `damping`).
        what: &'static str,
        /// Minimum eigenvalue found during spectral check.
        min_eigenvalue: f64,
    },
    /// Spatial inertia could not produce a finite `6 x 6` matrix.
    InvalidInertia {
        /// Diagnostic message from `fs-mbd`.
        detail: &'static str,
    },
    /// Effective `6 x 6` midpoint operator failed SPD Cholesky factorization.
    SingularEffectiveOperator,
    /// Required heap payload exceeded caller `max_memory_bytes`.
    MemoryBudgetExceeded {
        /// Required payload in bytes.
        required_bytes: usize,
        /// Caller budget in bytes.
        budget_bytes: usize,
    },
    /// Input slice length did not match declared attachment count.
    PortCountMismatch {
        /// Expected number of attachments.
        expected: usize,
        /// Provided slice length.
        actual: usize,
    },
    /// Coupled waveguide network clock did not match the termination clock.
    ClockMismatch {
        /// Attachment index.
        index: usize,
        /// Termination timestep `[s]`.
        expected_s: f64,
        /// Network timestep `[s]`.
        actual_s: f64,
    },
    /// Coupled waveguide network node impedance did not match attachment `Z_k`.
    ImpedanceMismatch {
        /// Attachment index.
        index: usize,
        /// Declared attachment impedance `[N*s/m]`.
        expected: f64,
        /// Network port impedance.
        actual: f64,
    },
    /// Duplicate or unsorted `Driven` node list in single-network coupling.
    InvalidDrivenNodeList {
        /// Diagnostic description.
        detail: &'static str,
    },
    /// Underlying `fs-vfit` waveguide network refused a boundary query or step.
    WaveguideRefused {
        /// Attachment index (or `0` for single-network calls).
        index: usize,
        /// Exact `WaveguideError` message from `fs-vfit`.
        detail: &'static str,
    },
    /// Step counter saturated `u64::MAX`.
    StepCounterExhausted,
    /// Solved state, force, or energy left the finite set.
    NonFiniteState {
        /// Offending quantity name.
        what: &'static str,
    },
}

impl fmt::Display for FloatingTerminationFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { what } => write!(f, "non-finite value in {what}"),
            Self::InvalidTimeStep => write!(f, "time step must be strictly positive and finite"),
            Self::EmptyAttachments => write!(f, "floating termination requires at least one span"),
            Self::ZeroDirection { index } => {
                write!(f, "attachment or mount {index} has zero direction vector")
            }
            Self::NonPositiveImpedance { index } => {
                write!(f, "span {index} impedance must be strictly positive and finite")
            }
            Self::NegativeSupportParameter { index, what } => {
                write!(f, "support mount {index} has negative {what}")
            }
            Self::AsymmetricMatrix { what, defect } => {
                write!(f, "{what} matrix is asymmetric (max defect {defect:.3e})")
            }
            Self::IndefiniteMatrix {
                what,
                min_eigenvalue,
            } => write!(
                f,
                "{what} matrix is not positive semidefinite (min eigenvalue {min_eigenvalue:.3e})"
            ),
            Self::InvalidInertia { detail } => write!(f, "spatial inertia refused: {detail}"),
            Self::SingularEffectiveOperator => {
                write!(f, "effective 6x6 midpoint operator is not positive definite")
            }
            Self::MemoryBudgetExceeded {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "floating termination requires {required_bytes} bytes, exceeding budget {budget_bytes}"
            ),
            Self::PortCountMismatch { expected, actual } => {
                write!(f, "expected {expected} span ports, received {actual}")
            }
            Self::ClockMismatch {
                index,
                expected_s,
                actual_s,
            } => write!(
                f,
                "span {index} network clock {actual_s} s does not match termination {expected_s} s"
            ),
            Self::ImpedanceMismatch {
                index,
                expected,
                actual,
            } => write!(
                f,
                "span {index} network impedance {actual} does not match attachment {expected}"
            ),
            Self::InvalidDrivenNodeList { detail } => {
                write!(f, "invalid driven node list: {detail}")
            }
            Self::WaveguideRefused { index, detail } => {
                write!(f, "waveguide span {index} refused: {detail}")
            }
            Self::StepCounterExhausted => write!(f, "step counter reached u64::MAX"),
            Self::NonFiniteState { what } => write!(f, "solved {what} left the finite set"),
        }
    }
}

impl std::error::Error for FloatingTerminationFailure {}

/// Physical attachment of one tensioned span on the floating rigid body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpanAttachment {
    /// Body-frame vector from reference origin `O` to the attachment point `[m]`.
    pub offset_m: [f64; 3],
    /// Polarization direction along which span wave force and velocity act.
    /// Normalized to unit length upon admission.
    pub direction: [f64; 3],
    /// Positive mechanical characteristic impedance `Z_k = sqrt(T_k * mu_k)` `[N*s/m]`.
    pub impedance_n_s_m: f64,
}

impl SpanAttachment {
    /// Convenience constructor for a span attachment.
    #[must_use]
    pub const fn new(offset_m: [f64; 3], direction: [f64; 3], impedance_n_s_m: f64) -> Self {
        Self {
            offset_m,
            direction,
            impedance_n_s_m,
        }
    }
}

/// Physical translational and/or torsional elastic-viscous support mount
/// connecting a point on the floating rigid body to ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportMount {
    /// Body-frame offset from reference origin `O` to the support point `[m]`.
    pub offset_m: [f64; 3],
    /// Unit axis of translational spring/damper action (or torsional axis if
    /// `is_rotational` is true). Normalized upon admission.
    pub axis: [f64; 3],
    /// Elastic stiffness: `[N/m]` if translational, `[N*m/rad]` if rotational.
    pub stiffness: f64,
    /// Viscous damping: `[N*s/m]` if translational, `[N*m*s/rad]` if rotational.
    pub damping: f64,
    /// When `false`, acts linearly along `axis` at `offset_m` (`g = [r x u, u]`).
    /// When `true`, acts as a pure torsional spring/damper about `axis` (`g = [u, 0]`).
    pub is_rotational: bool,
}

impl SupportMount {
    /// Translational spring-damper mount at `offset_m` along `axis`.
    #[must_use]
    pub const fn translational(
        offset_m: [f64; 3],
        axis: [f64; 3],
        stiffness_n_m: f64,
        damping_n_s_m: f64,
    ) -> Self {
        Self {
            offset_m,
            axis,
            stiffness: stiffness_n_m,
            damping: damping_n_s_m,
            is_rotational: false,
        }
    }

    /// Pure rotational torsional spring-damper about `axis`.
    #[must_use]
    pub const fn rotational(
        axis: [f64; 3],
        stiffness_n_m_rad: f64,
        damping_n_m_s_rad: f64,
    ) -> Self {
        Self {
            offset_m: [0.0; 3],
            axis,
            stiffness: stiffness_n_m_rad,
            damping: damping_n_m_s_rad,
            is_rotational: true,
        }
    }
}

/// Symmetric positive-semidefinite 6-DOF suspension `(K, C)` in `[angular, linear]`
/// ordering about the body reference origin `O`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportSuspension {
    /// Symmetric PSD `6 x 6` stiffness matrix (row-major).
    stiffness: [f64; 36],
    /// Symmetric PSD `6 x 6` viscous damping matrix (row-major).
    damping: [f64; 36],
}

impl SupportSuspension {
    /// Zero stiffness and zero damping (unrestrained free-floating body).
    #[must_use]
    pub const fn free() -> Self {
        Self {
            stiffness: [0.0; 36],
            damping: [0.0; 36],
        }
    }

    /// Diagonal 6-DOF suspension in `[rx, ry, rz, tx, ty, tz]` ordering.
    ///
    /// # Errors
    /// Refuses non-finite or negative entries.
    pub fn diagonal(
        stiffness_diag: [f64; 6],
        damping_diag: [f64; 6],
    ) -> Result<Self, FloatingTerminationFailure> {
        let mut stiffness = [0.0; 36];
        let mut damping = [0.0; 36];
        for i in 0..6 {
            if !stiffness_diag[i].is_finite() {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "stiffness_diag",
                });
            }
            if !damping_diag[i].is_finite() {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "damping_diag",
                });
            }
            if stiffness_diag[i] < 0.0 {
                return Err(FloatingTerminationFailure::IndefiniteMatrix {
                    what: "stiffness",
                    min_eigenvalue: stiffness_diag[i],
                });
            }
            if damping_diag[i] < 0.0 {
                return Err(FloatingTerminationFailure::IndefiniteMatrix {
                    what: "damping",
                    min_eigenvalue: damping_diag[i],
                });
            }
            stiffness[i * 6 + i] = stiffness_diag[i];
            damping[i * 6 + i] = damping_diag[i];
        }
        Ok(Self { stiffness, damping })
    }

    /// Assemble exact symmetric PSD `K` and `C` by summing rank-1 outer products
    /// `k_s g_s g_s^T` and `c_s g_s g_s^T` over physical support mounts.
    ///
    /// # Errors
    /// Refuses non-finite entries, zero axes, or negative stiffness/damping.
    pub fn from_mounts(mounts: &[SupportMount]) -> Result<Self, FloatingTerminationFailure> {
        let mut stiffness = [0.0; 36];
        let mut damping = [0.0; 36];
        for (index, mount) in mounts.iter().enumerate() {
            if !mount.offset_m.iter().all(|v| v.is_finite()) {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "support_mount.offset_m",
                });
            }
            if !mount.axis.iter().all(|v| v.is_finite()) {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "support_mount.axis",
                });
            }
            if !mount.stiffness.is_finite() {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "support_mount.stiffness",
                });
            }
            if !mount.damping.is_finite() {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "support_mount.damping",
                });
            }
            if mount.stiffness < 0.0 {
                return Err(FloatingTerminationFailure::NegativeSupportParameter {
                    index,
                    what: "stiffness",
                });
            }
            if mount.damping < 0.0 {
                return Err(FloatingTerminationFailure::NegativeSupportParameter {
                    index,
                    what: "damping",
                });
            }
            let axis = normalize3(mount.axis)
                .ok_or(FloatingTerminationFailure::ZeroDirection { index })?;
            let g = if mount.is_rotational {
                [axis[0], axis[1], axis[2], 0.0, 0.0, 0.0]
            } else {
                let r_cross_u = cross3(mount.offset_m, axis);
                [
                    r_cross_u[0],
                    r_cross_u[1],
                    r_cross_u[2],
                    axis[0],
                    axis[1],
                    axis[2],
                ]
            };
            for r in 0..6 {
                for c in 0..6 {
                    let prod = g[r] * g[c];
                    stiffness[r * 6 + c] += mount.stiffness * prod;
                    damping[r * 6 + c] += mount.damping * prod;
                }
            }
        }
        if !stiffness.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "assembled stiffness",
            });
        }
        if !damping.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "assembled damping",
            });
        }
        Ok(Self { stiffness, damping })
    }

    /// Admit arbitrary symmetric positive-semidefinite `6 x 6` matrices in
    /// `[angular, linear]` ordering.
    ///
    /// # Errors
    /// Refuses non-finite, asymmetric, or indefinite matrices.
    pub fn from_matrices(
        stiffness: [f64; 36],
        damping: [f64; 36],
    ) -> Result<Self, FloatingTerminationFailure> {
        let stiffness = validate_sym_psd(stiffness, "stiffness")?;
        let damping = validate_sym_psd(damping, "damping")?;
        Ok(Self { stiffness, damping })
    }

    /// Scale stiffness and damping by nonnegative factors (useful for rigid-support
    /// limit sweeps).
    ///
    /// # Errors
    /// Refuses negative or non-finite scale factors or overflow.
    pub fn scaled(
        self,
        stiffness_scale: f64,
        damping_scale: f64,
    ) -> Result<Self, FloatingTerminationFailure> {
        if !stiffness_scale.is_finite() || stiffness_scale < 0.0 {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "stiffness_scale",
            });
        }
        if !damping_scale.is_finite() || damping_scale < 0.0 {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "damping_scale",
            });
        }
        let mut stiffness = [0.0; 36];
        let mut damping = [0.0; 36];
        for i in 0..36 {
            stiffness[i] = self.stiffness[i] * stiffness_scale;
            damping[i] = self.damping[i] * damping_scale;
            if !stiffness[i].is_finite() || !damping[i].is_finite() {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "scaled suspension",
                });
            }
        }
        Ok(Self { stiffness, damping })
    }

    /// Stiffness matrix `K` in row-major `[angular, linear]` ordering.
    #[must_use]
    pub const fn stiffness_matrix(&self) -> &[f64; 36] {
        &self.stiffness
    }

    /// Viscous damping matrix `C` in row-major `[angular, linear]` ordering.
    #[must_use]
    pub const fn damping_matrix(&self) -> &[f64; 36] {
        &self.damping
    }
}

/// Complete specification for a floating multi-span termination.
#[derive(Clone, Debug)]
pub struct FloatingTerminationSpec {
    /// Physical rigid-body inertia validated and owned by `fs-mbd`.
    pub inertia: SpatialInertia,
    /// Passive 6-DOF elastic/viscous suspension about the reference origin.
    pub suspension: SupportSuspension,
    /// Ordered list of tensioned span attachments on this rigid body.
    pub attachments: Vec<SpanAttachment>,
    /// Shared fixed physical time step `[s]`.
    pub time_step_s: f64,
    /// Heap payload memory budget `[bytes]`.
    pub max_memory_bytes: usize,
}

/// Accepted 6-DOF kinematic state of the floating rigid body.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FloatingBodyState {
    /// Small displacement `[theta_x, theta_y, theta_z, u_x, u_y, u_z]` (`[rad, m]`).
    pub displacement: [f64; 6],
    /// Spatial velocity `[omega_x, omega_y, omega_z, v_Ox, v_Oy, v_Oz]` (`[rad/s, m/s]`).
    pub velocity: [f64; 6],
}

/// Per-span solved observation on one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpanPortFrame {
    /// Incoming force wave arriving from the span `[N]`.
    pub incoming_wave_n: f64,
    /// Departing force wave reflected/transmitted back into the span `[N]`.
    pub outgoing_wave_n: f64,
    /// Midpoint scalar attachment velocity along `+direction` `[m/s]`.
    pub velocity_m_s: f64,
    /// Midpoint force exerted BY the span ON the rigid body along `+direction` `[N]`.
    pub force_on_body_n: f64,
    /// Signed work delivered BY the span INTO the floating body during `dt` `[J]`.
    pub work_into_body_j: f64,
}

/// Exact affine 6-DOF load line of the floating termination for a given vector
/// of incoming span waves (enabling simultaneous coupling to an external
/// receiver or modal structure without a one-step delay).
///
/// The coupled midpoint velocity satisfies:
/// `v_mid = free_velocity + mobility_6x6 * w_ext`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerminationLoadLine {
    /// Midpoint velocity `[rad/s, m/s]` when `w_ext == 0`.
    pub free_velocity: [f64; 6],
    /// Symmetric positive-definite inverse operator `A^{-1}` (`6 x 6`, row-major),
    /// mapping an applied external spatial wrench `[tau, F]` to incremental
    /// midpoint velocity `[omega, v_O]`.
    pub mobility_6x6: [f64; 36],
    /// Pulled-back blocked span wrench `2 G^T a` `[N*m, N]` before body motion.
    pub blocked_span_wrench: [f64; 6],
}

impl TerminationLoadLine {
    /// Evaluate `v_mid = free_velocity + mobility_6x6 * external_wrench`.
    #[must_use]
    pub fn velocity_for_wrench(&self, external_wrench: [f64; 6]) -> [f64; 6] {
        let delta = mat6_vec6(&self.mobility_6x6, external_wrench);
        add6(self.free_velocity, delta)
    }
}

/// Complete step observation (returned by both read-only preview and accepted step).
#[derive(Clone, Debug, PartialEq)]
pub struct FloatingTerminationFrame {
    /// End-of-step body state `(q^{n+1}, v^{n+1})`.
    pub next_state: FloatingBodyState,
    /// Midpoint spatial velocity `(v^n + v^{n+1}) / 2` (`[rad/s, m/s]`).
    pub midpoint_velocity: [f64; 6],
    /// Net spatial wrench exerted BY all spans ON the rigid body `[tau_O, F_O]`.
    pub span_wrench: [f64; 6],
    /// External applied spatial wrench `[tau_ext, F_ext]`.
    pub external_wrench: [f64; 6],
    /// Per-span solved wave, velocity, force, and work quantities.
    pub ports: Vec<SpanPortFrame>,
    /// End-of-step rigid-body kinetic energy `0.5 * v^T M v` `[J]`.
    pub kinetic_energy_j: f64,
    /// End-of-step suspension potential energy `0.5 * q^T K q` `[J]`.
    pub potential_energy_j: f64,
    /// Change in body stored energy `(T^{n+1} + V^{n+1}) - (T^n + V^n)` `[J]`.
    pub body_storage_change_j: f64,
    /// Nonnegative irreversible viscous dissipation `dt * v_mid^T C v_mid` `[J]`.
    pub body_dissipation_j: f64,
    /// Total signed work delivered BY all spans INTO the body `[J]`.
    pub spans_work_into_body_j: f64,
    /// Signed work delivered BY `external_wrench` INTO the body `[J]`.
    pub external_work_j: f64,
    /// Direct Dirac power-preservation check `span_wrench . v_mid - sum_k f_k v_k` `[W]`.
    pub dirac_power_defect_w: f64,
}

impl FloatingTerminationFrame {
    /// Net torque exerted by all spans about body origin `O` `[N*m]`.
    #[must_use]
    pub const fn net_span_torque_n_m(&self) -> [f64; 3] {
        [
            self.span_wrench[0],
            self.span_wrench[1],
            self.span_wrench[2],
        ]
    }

    /// Net centre force exerted by all spans on the rigid body `[N]`.
    #[must_use]
    pub const fn net_span_force_n(&self) -> [f64; 3] {
        [
            self.span_wrench[3],
            self.span_wrench[4],
            self.span_wrench[5],
        ]
    }

    /// End-of-step total rigid-body mechanical energy `T + V` `[J]`.
    #[must_use]
    pub fn body_stored_energy_j(&self) -> f64 {
        self.kinetic_energy_j + self.potential_energy_j
    }

    /// Local First-Law energy residual of the floating rigid body `[J]`.
    #[must_use]
    pub fn body_balance_residual_j(&self) -> f64 {
        self.body_storage_change_j + self.body_dissipation_j
            - self.spans_work_into_body_j
            - self.external_work_j
    }
}

/// Observation for a measured/prescribed-velocity check (kinematics & pullback
/// verification independent of rigid-body inertia).
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredVelocityFrame {
    /// Prescribed body spatial velocity `[omega, v_O]` (`[rad/s, m/s]`).
    pub body_velocity: [f64; 6],
    /// Pulled-back spatial wrench `[tau_O, F_O]` exerted by all spans on the body.
    pub span_wrench: [f64; 6],
    /// Per-span solved wave, velocity, force, and work quantities.
    pub ports: Vec<SpanPortFrame>,
    /// Total signed work delivered by spans during `dt` `[J]`.
    pub spans_work_into_body_j: f64,
    /// Exact power-preservation residual `span_wrench . body_velocity - sum_k f_k v_k` `[W]`.
    pub dirac_power_defect_w: f64,
}

/// Combined observation when stepping the floating termination simultaneously
/// with one or more [`WaveguideNetwork`] instances.
#[derive(Clone, Debug, PartialEq)]
pub struct CoupledSpansFrame {
    /// Accepted rigid-body and span-port step frame.
    pub termination: FloatingTerminationFrame,
    /// Accepted `WaveguideNetwork` frames (one per coupled network).
    pub networks: Vec<NetworkFrame>,
}

impl CoupledSpansFrame {
    /// Total stored energy across all coupled waveguide networks and the
    /// floating rigid body `[J]`.
    #[must_use]
    pub fn total_stored_energy_j(&self) -> f64 {
        let wave_energy: f64 = self.networks.iter().map(|n| n.stored_energy_j).sum();
        wave_energy + self.termination.body_stored_energy_j()
    }

    /// Combined First-Law energy balance residual `[J]` across all coupled
    /// waveguide networks and the floating rigid body.
    ///
    /// Note that `spans_work_into_body_j` and `network.driven_work_j` are
    /// equal and opposite internal exchanges, so they cancel cleanly in the
    /// closed system balance.
    #[must_use]
    pub fn combined_balance_residual_j(&self) -> f64 {
        let mut net_storage_change = 0.0;
        let mut net_losses = 0.0;
        let mut net_coupled_work = 0.0;
        let mut net_inlet_work = 0.0;
        for net in &self.networks {
            net_storage_change += net.storage_change_j;
            net_losses += net.terminal_loss_j + net.interior_loss_j;
            net_coupled_work += net.coupled_terminal_work_j;
            net_inlet_work += net.inlet_work_j;
        }
        net_storage_change
            + self.termination.body_storage_change_j
            + net_losses
            + self.termination.body_dissipation_j
            + net_coupled_work
            - net_inlet_work
            - self.termination.external_work_j
    }
}

/// Internal validated representation of one span attachment.
#[derive(Clone, Copy, Debug)]
struct AdmittedSpan {
    /// Normalized polarization unit vector.
    direction: [f64; 3],
    /// Kinematic row `g_k = [r_k x e_k, e_k]`.
    jacobian_row: [f64; 6],
    /// Positive mechanical wave impedance `[N*s/m]`.
    impedance_n_s_m: f64,
}

/// Precomputed diagonally equilibrated `6 x 6` Cholesky factor of the symmetric
/// positive definite midpoint matrix `A = (2/dt) M + C + (dt/2) K + G^T Z G`.
#[derive(Clone, Copy, Debug)]
struct EquilibratedCholesky6 {
    /// Diagonal scaling `d_i = 1 / sqrt(A_ii) > 0`.
    inv_sqrt_diag: [f64; 6],
    /// Lower-triangular Cholesky factor `L` of `D A D` (row-major).
    lower: [f64; 36],
}

impl EquilibratedCholesky6 {
    fn factor(matrix: [f64; 36]) -> Result<Self, FloatingTerminationFailure> {
        let mut inv_sqrt_diag = [0.0; 6];
        for i in 0..6 {
            let diag = matrix[i * 6 + i];
            if !diag.is_finite() || diag <= 0.0 {
                return Err(FloatingTerminationFailure::SingularEffectiveOperator);
            }
            inv_sqrt_diag[i] = 1.0 / diag.sqrt();
            if !inv_sqrt_diag[i].is_finite() {
                return Err(FloatingTerminationFailure::SingularEffectiveOperator);
            }
        }
        let mut scaled = [0.0; 36];
        for r in 0..6 {
            for c in 0..6 {
                let sym = 0.5 * (matrix[r * 6 + c] + matrix[c * 6 + r]);
                scaled[r * 6 + c] = inv_sqrt_diag[r] * sym * inv_sqrt_diag[c];
            }
        }
        let mut lower = [0.0; 36];
        for i in 0..6 {
            for j in 0..=i {
                let mut sum = scaled[i * 6 + j];
                for k in 0..j {
                    sum -= lower[i * 6 + k] * lower[j * 6 + k];
                }
                if i == j {
                    if !sum.is_finite() || sum <= CHOLESKY_PIVOT_MIN {
                        return Err(FloatingTerminationFailure::SingularEffectiveOperator);
                    }
                    lower[i * 6 + j] = sum.sqrt();
                } else {
                    lower[i * 6 + j] = sum / lower[j * 6 + j];
                }
            }
        }
        Ok(Self {
            inv_sqrt_diag,
            lower,
        })
    }

    fn solve(&self, rhs: [f64; 6]) -> [f64; 6] {
        // Solve A x = rhs via (D A D) y = D rhs, x = D y.
        let mut b = [0.0; 6];
        for i in 0..6 {
            b[i] = self.inv_sqrt_diag[i] * rhs[i];
        }
        // Forward substitution: L z = b
        let mut z = [0.0; 6];
        for i in 0..6 {
            let mut sum = b[i];
            for k in 0..i {
                sum -= self.lower[i * 6 + k] * z[k];
            }
            z[i] = sum / self.lower[i * 6 + i];
        }
        // Backward substitution: L^T y = z
        let mut y = [0.0; 6];
        for i in (0..6).rev() {
            let mut sum = z[i];
            for k in (i + 1)..6 {
                sum -= self.lower[k * 6 + i] * y[k];
            }
            y[i] = sum / self.lower[i * 6 + i];
        }
        let mut x = [0.0; 6];
        for i in 0..6 {
            x[i] = self.inv_sqrt_diag[i] * y[i];
        }
        x
    }

    fn inverse_matrix(&self) -> [f64; 36] {
        let mut inv = [0.0; 36];
        for col in 0..6 {
            let mut e = [0.0; 6];
            e[col] = 1.0;
            let x = self.solve(e);
            for row in 0..6 {
                inv[row * 6 + col] = x[row];
            }
        }
        // Symmetrize roundoff so mobility matrix is strictly symmetric.
        for r in 0..6 {
            for c in (r + 1)..6 {
                let avg = 0.5 * (inv[r * 6 + c] + inv[c * 6 + r]);
                inv[r * 6 + c] = avg;
                inv[c * 6 + r] = avg;
            }
        }
        inv
    }
}

/// Reusable 6-DOF floating rigid-body junction coupling `N >= 1` tensioned
/// waveguide spans with exact power preservation and discrete passivity.
#[derive(Clone, Debug)]
pub struct FloatingTermination {
    inertia: SpatialInertia,
    mass_matrix: [f64; 36],
    suspension: SupportSuspension,
    spans: Vec<AdmittedSpan>,
    time_step_s: f64,
    operator_factor: EquilibratedCholesky6,
    mobility_6x6: [f64; 36],
    state: FloatingBodyState,
    accepted_steps: u64,
}

impl FloatingTermination {
    /// Required heap-payload admission in bytes for `attachment_count` spans.
    #[must_use]
    pub const fn required_memory_bytes(attachment_count: usize) -> usize {
        attachment_count.saturating_mul(size_of::<AdmittedSpan>())
    }

    /// Validate inertia, suspension, attachments, clock, and memory budget,
    /// then pre-factor the constant `6 x 6` SPD midpoint operator.
    ///
    /// # Errors
    /// Returns a typed [`FloatingTerminationFailure`] without partial state.
    pub fn new(spec: FloatingTerminationSpec) -> Result<Self, FloatingTerminationFailure> {
        if !spec.time_step_s.is_finite() || spec.time_step_s <= 0.0 {
            return Err(FloatingTerminationFailure::InvalidTimeStep);
        }
        if spec.attachments.is_empty() {
            return Err(FloatingTerminationFailure::EmptyAttachments);
        }
        let required_bytes = Self::required_memory_bytes(spec.attachments.len());
        if required_bytes > spec.max_memory_bytes {
            return Err(FloatingTerminationFailure::MemoryBudgetExceeded {
                required_bytes,
                budget_bytes: spec.max_memory_bytes,
            });
        }

        let mass_mat6: Mat6 =
            spec.inertia
                .matrix()
                .map_err(|_| FloatingTerminationFailure::InvalidInertia {
                    detail: "SpatialInertia::matrix failed",
                })?;
        let mass_matrix = mass_mat6.m;
        if !mass_matrix.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "spatial inertia matrix",
            });
        }

        let mut spans = Vec::new();
        spans
            .try_reserve_exact(spec.attachments.len())
            .map_err(|_| FloatingTerminationFailure::MemoryBudgetExceeded {
                required_bytes,
                budget_bytes: spec.max_memory_bytes,
            })?;

        let mut radiation_damping = [0.0; 36];
        for (index, att) in spec.attachments.iter().enumerate() {
            if !att.offset_m.iter().all(|v| v.is_finite()) {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "attachment.offset_m",
                });
            }
            if !att.direction.iter().all(|v| v.is_finite()) {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "attachment.direction",
                });
            }
            if !att.impedance_n_s_m.is_finite() || att.impedance_n_s_m <= 0.0 {
                return Err(FloatingTerminationFailure::NonPositiveImpedance { index });
            }
            let direction = normalize3(att.direction)
                .ok_or(FloatingTerminationFailure::ZeroDirection { index })?;
            let r_cross_e = cross3(att.offset_m, direction);
            let jacobian_row = [
                r_cross_e[0],
                r_cross_e[1],
                r_cross_e[2],
                direction[0],
                direction[1],
                direction[2],
            ];
            if !jacobian_row.iter().all(|v| v.is_finite()) {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "attachment jacobian row",
                });
            }
            for r in 0..6 {
                for c in 0..6 {
                    radiation_damping[r * 6 + c] +=
                        att.impedance_n_s_m * jacobian_row[r] * jacobian_row[c];
                }
            }
            spans.push(AdmittedSpan {
                direction,
                jacobian_row,
                impedance_n_s_m: att.impedance_n_s_m,
            });
        }

        let two_over_dt = 2.0 / spec.time_step_s;
        let half_dt = 0.5 * spec.time_step_s;
        let k_mat = spec.suspension.stiffness_matrix();
        let c_mat = spec.suspension.damping_matrix();
        let mut effective_operator = [0.0; 36];
        for i in 0..36 {
            effective_operator[i] =
                two_over_dt * mass_matrix[i] + c_mat[i] + half_dt * k_mat[i] + radiation_damping[i];
            if !effective_operator[i].is_finite() {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "effective 6x6 operator",
                });
            }
        }
        let operator_factor = EquilibratedCholesky6::factor(effective_operator)?;
        let mobility_6x6 = operator_factor.inverse_matrix();
        if !mobility_6x6.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "effective mobility matrix",
            });
        }

        Ok(Self {
            inertia: spec.inertia,
            mass_matrix,
            suspension: spec.suspension,
            spans,
            time_step_s: spec.time_step_s,
            operator_factor,
            mobility_6x6,
            state: FloatingBodyState::default(),
            accepted_steps: 0,
        })
    }

    /// Number of coupled tensioned span ports.
    #[must_use]
    pub fn port_count(&self) -> usize {
        self.spans.len()
    }

    /// Shared physical time step `[s]`.
    #[must_use]
    pub const fn time_step_s(&self) -> f64 {
        self.time_step_s
    }

    /// Number of accepted steps.
    #[must_use]
    pub const fn accepted_steps(&self) -> u64 {
        self.accepted_steps
    }

    /// Validated `fs-mbd` spatial inertia owned by this body.
    #[must_use]
    pub const fn inertia(&self) -> SpatialInertia {
        self.inertia
    }

    /// Validated 6-DOF passive suspension `(K, C)`.
    #[must_use]
    pub const fn suspension(&self) -> &SupportSuspension {
        &self.suspension
    }

    /// Current accepted rigid-body state `(q, v)`.
    #[must_use]
    pub const fn state(&self) -> FloatingBodyState {
        self.state
    }

    /// Set the initial cold body state before any accepted step.
    ///
    /// # Errors
    /// Refuses non-finite entries or calls after steps have been accepted.
    pub fn set_initial_state(
        &mut self,
        state: FloatingBodyState,
    ) -> Result<(), FloatingTerminationFailure> {
        if self.accepted_steps != 0 {
            return Err(FloatingTerminationFailure::InvalidDrivenNodeList {
                detail: "initial state can only be set before any accepted step",
            });
        }
        if !state.displacement.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "initial displacement",
            });
        }
        if !state.velocity.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "initial velocity",
            });
        }
        self.state = state;
        Ok(())
    }

    /// Current body kinetic energy `0.5 * v^T M v` `[J]`.
    #[must_use]
    pub fn kinetic_energy_j(&self) -> f64 {
        0.5 * quad_form6(&self.mass_matrix, self.state.velocity)
    }

    /// Current suspension potential energy `0.5 * q^T K q` `[J]`.
    #[must_use]
    pub fn potential_energy_j(&self) -> f64 {
        0.5 * quad_form6(self.suspension.stiffness_matrix(), self.state.displacement)
    }

    /// Current total mechanical energy stored in the floating rigid body `[J]`.
    #[must_use]
    pub fn stored_energy_j(&self) -> f64 {
        self.kinetic_energy_j() + self.potential_energy_j()
    }

    /// Normalized polarization unit vector of attachment `index`.
    #[must_use]
    pub fn attachment_direction(&self, index: usize) -> Option<[f64; 3]> {
        self.spans.get(index).map(|s| s.direction)
    }

    /// Kinematic Jacobian row `g_k = [r_k x e_k, e_k]` of attachment `index`.
    #[must_use]
    pub fn jacobian_row(&self, index: usize) -> Option<[f64; 6]> {
        self.spans.get(index).map(|s| s.jacobian_row)
    }

    /// Map a 6-DOF rigid-body velocity `[omega, v_O]` into simultaneous scalar
    /// attachment velocities `v_k = g_k . v_body` `[m/s]`.
    #[must_use]
    pub fn map_body_velocity(&self, body_velocity: [f64; 6]) -> Vec<f64> {
        self.spans
            .iter()
            .map(|s| dot6(s.jacobian_row, body_velocity))
            .collect()
    }

    /// Allocation-free variant of [`Self::map_body_velocity`].
    ///
    /// # Errors
    /// Refuses mismatched output length or non-finite inputs.
    pub fn map_body_velocity_into(
        &self,
        body_velocity: [f64; 6],
        out: &mut [f64],
    ) -> Result<(), FloatingTerminationFailure> {
        if out.len() != self.spans.len() {
            return Err(FloatingTerminationFailure::PortCountMismatch {
                expected: self.spans.len(),
                actual: out.len(),
            });
        }
        if !body_velocity.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "body_velocity",
            });
        }
        for (dst, span) in out.iter_mut().zip(&self.spans) {
            *dst = dot6(span.jacobian_row, body_velocity);
        }
        Ok(())
    }

    /// Pull back scalar span forces acting ON the body along `+direction` into
    /// the equivalent spatial wrench `w_spans = G^T f = [tau_O, F_O]`.
    ///
    /// Preserves power identically: `w_spans . v == sum_k f_k (g_k . v)`.
    ///
    /// # Errors
    /// Refuses mismatched slice length or non-finite forces.
    pub fn pullback_span_forces(
        &self,
        span_forces_n: &[f64],
    ) -> Result<[f64; 6], FloatingTerminationFailure> {
        if span_forces_n.len() != self.spans.len() {
            return Err(FloatingTerminationFailure::PortCountMismatch {
                expected: self.spans.len(),
                actual: span_forces_n.len(),
            });
        }
        let mut wrench = [0.0; 6];
        for (&force, span) in span_forces_n.iter().zip(&self.spans) {
            if !force.is_finite() {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "span_forces_n",
                });
            }
            for i in 0..6 {
                wrench[i] += span.jacobian_row[i] * force;
            }
        }
        if !wrench.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "pulled-back span wrench",
            });
        }
        Ok(wrench)
    }

    /// Compute the exact simultaneous affine load line `(v_free, A^{-1})`
    /// at the current accepted state for a given vector of incoming span waves.
    ///
    /// An external receiver (e.g., structural body or modal network) with
    /// incremental impedance `Z_ext` can solve `(I + A^{-1} Z_ext) v_mid = v_free`
    /// simultaneously, obtain `w_ext = -Z_ext v_mid`, and commit the coupled
    /// step via [`Self::step_waves`] or [`Self::step_waveguide_networks`] with
    /// zero artificial one-step delay.
    ///
    /// # Errors
    /// Refuses mismatched wave count or non-finite incoming waves.
    pub fn external_load_line(
        &self,
        incoming_waves_n: &[f64],
    ) -> Result<TerminationLoadLine, FloatingTerminationFailure> {
        let blocked_span_wrench = self.blocked_wrench_from_waves(incoming_waves_n)?;
        let base_rhs = self.base_rhs(blocked_span_wrench, [0.0; 6])?;
        let free_velocity = self.operator_factor.solve(base_rhs);
        if !free_velocity.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFiniteState {
                what: "load_line.free_velocity",
            });
        }
        Ok(TerminationLoadLine {
            free_velocity,
            mobility_6x6: self.mobility_6x6,
            blocked_span_wrench,
        })
    }

    /// Evaluate returning waves, span forces, pulled-back wrench, and exact
    /// power balance for a measured or prescribed rigid-body velocity without
    /// advancing or consulting rigid-body inertia.
    ///
    /// # Errors
    /// Refuses mismatched wave count or non-finite inputs.
    pub fn evaluate_measured_velocity(
        &self,
        incoming_waves_n: &[f64],
        body_velocity: [f64; 6],
    ) -> Result<MeasuredVelocityFrame, FloatingTerminationFailure> {
        if incoming_waves_n.len() != self.spans.len() {
            return Err(FloatingTerminationFailure::PortCountMismatch {
                expected: self.spans.len(),
                actual: incoming_waves_n.len(),
            });
        }
        if !body_velocity.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "body_velocity",
            });
        }
        let mut ports = Vec::with_capacity(self.spans.len());
        let mut span_wrench = [0.0; 6];
        let mut spans_power_w = 0.0;
        let mut spans_work_into_body_j = 0.0;
        for (&a_k, span) in incoming_waves_n.iter().zip(&self.spans) {
            if !a_k.is_finite() {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "incoming_waves_n",
                });
            }
            let v_k = dot6(span.jacobian_row, body_velocity);
            let b_k = a_k - span.impedance_n_s_m * v_k;
            let f_k = a_k + b_k;
            let power_k = f_k * v_k;
            let work_k = power_k * self.time_step_s;
            if ![v_k, b_k, f_k, power_k, work_k]
                .iter()
                .all(|v| v.is_finite())
            {
                return Err(FloatingTerminationFailure::NonFiniteState {
                    what: "measured velocity port frame",
                });
            }
            for i in 0..6 {
                span_wrench[i] += span.jacobian_row[i] * f_k;
            }
            spans_power_w += power_k;
            spans_work_into_body_j += work_k;
            ports.push(SpanPortFrame {
                incoming_wave_n: a_k,
                outgoing_wave_n: b_k,
                velocity_m_s: v_k,
                force_on_body_n: f_k,
                work_into_body_j: work_k,
            });
        }
        let body_power_w = dot6(span_wrench, body_velocity);
        let dirac_power_defect_w = body_power_w - spans_power_w;
        if ![body_power_w, spans_work_into_body_j, dirac_power_defect_w]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(FloatingTerminationFailure::NonFiniteState {
                what: "measured velocity power balance",
            });
        }
        Ok(MeasuredVelocityFrame {
            body_velocity,
            span_wrench,
            ports,
            spans_work_into_body_j,
            dirac_power_defect_w,
        })
    }

    /// Read-only simultaneous preview of one implicit midpoint step against
    /// incoming span waves and an optional external wrench `[tau_ext, F_ext]`.
    ///
    /// Mutates nothing; safe to call repeatedly before committing.
    ///
    /// # Errors
    /// Refuses mismatched lengths, non-finite inputs, or counter saturation.
    pub fn preview_waves(
        &self,
        incoming_waves_n: &[f64],
        external_wrench: [f64; 6],
    ) -> Result<FloatingTerminationFrame, FloatingTerminationFailure> {
        if self.accepted_steps == u64::MAX {
            return Err(FloatingTerminationFailure::StepCounterExhausted);
        }
        let blocked_span_wrench = self.blocked_wrench_from_waves(incoming_waves_n)?;
        let rhs = self.base_rhs(blocked_span_wrench, external_wrench)?;
        let midpoint_velocity = self.operator_factor.solve(rhs);
        if !midpoint_velocity.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFiniteState {
                what: "midpoint_velocity",
            });
        }

        let mut next_displacement = [0.0; 6];
        let mut next_velocity = [0.0; 6];
        for i in 0..6 {
            next_displacement[i] =
                self.state.displacement[i] + self.time_step_s * midpoint_velocity[i];
            next_velocity[i] = 2.0 * midpoint_velocity[i] - self.state.velocity[i];
            if !next_displacement[i].is_finite() || !next_velocity[i].is_finite() {
                return Err(FloatingTerminationFailure::NonFiniteState {
                    what: "next body state",
                });
            }
        }
        let next_state = FloatingBodyState {
            displacement: next_displacement,
            velocity: next_velocity,
        };

        let mut ports = Vec::with_capacity(self.spans.len());
        let mut span_wrench = [0.0; 6];
        let mut spans_power_w = 0.0;
        let mut spans_work_into_body_j = 0.0;
        for (&a_k, span) in incoming_waves_n.iter().zip(&self.spans) {
            let v_k = dot6(span.jacobian_row, midpoint_velocity);
            let b_k = a_k - span.impedance_n_s_m * v_k;
            let f_k = a_k + b_k;
            let power_k = f_k * v_k;
            let work_k = power_k * self.time_step_s;
            if ![v_k, b_k, f_k, power_k, work_k]
                .iter()
                .all(|v| v.is_finite())
            {
                return Err(FloatingTerminationFailure::NonFiniteState {
                    what: "span port frame",
                });
            }
            for i in 0..6 {
                span_wrench[i] += span.jacobian_row[i] * f_k;
            }
            spans_power_w += power_k;
            spans_work_into_body_j += work_k;
            ports.push(SpanPortFrame {
                incoming_wave_n: a_k,
                outgoing_wave_n: b_k,
                velocity_m_s: v_k,
                force_on_body_n: f_k,
                work_into_body_j: work_k,
            });
        }

        let old_energy = self.stored_energy_j();
        let kinetic_energy_j = 0.5 * quad_form6(&self.mass_matrix, next_state.velocity);
        let potential_energy_j =
            0.5 * quad_form6(self.suspension.stiffness_matrix(), next_state.displacement);
        let body_storage_change_j = (kinetic_energy_j + potential_energy_j) - old_energy;
        let body_dissipation_j = self.time_step_s
            * quad_form6(self.suspension.damping_matrix(), midpoint_velocity).max(0.0);
        let external_work_j = self.time_step_s * dot6(external_wrench, midpoint_velocity);
        let dirac_power_defect_w = dot6(span_wrench, midpoint_velocity) - spans_power_w;

        if ![
            kinetic_energy_j,
            potential_energy_j,
            body_storage_change_j,
            body_dissipation_j,
            spans_work_into_body_j,
            external_work_j,
            dirac_power_defect_w,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(FloatingTerminationFailure::NonFiniteState {
                what: "body energy accounting",
            });
        }

        Ok(FloatingTerminationFrame {
            next_state,
            midpoint_velocity,
            span_wrench,
            external_wrench,
            ports,
            kinetic_energy_j,
            potential_energy_j,
            body_storage_change_j,
            body_dissipation_j,
            spans_work_into_body_j,
            external_work_j,
            dirac_power_defect_w,
        })
    }

    /// Advance the floating body by one atomic step against incoming span waves
    /// and an optional external wrench. Refusal leaves all state unchanged.
    ///
    /// # Errors
    /// Same validation and finiteness checks as [`Self::preview_waves`].
    pub fn step_waves(
        &mut self,
        incoming_waves_n: &[f64],
        external_wrench: [f64; 6],
    ) -> Result<FloatingTerminationFrame, FloatingTerminationFailure> {
        let frame = self.preview_waves(incoming_waves_n, external_wrench)?;
        self.commit_frame(&frame);
        Ok(frame)
    }

    /// Atomically step two separate `fs-vfit` [`WaveguideNetwork`] spans coupled
    /// to a 2-port floating termination via [`WaveguideNetwork::step_pair_with_driven`].
    ///
    /// Both waveguide networks and the floating rigid body advance together only
    /// if every boundary check and both network previews succeed; refusal leaves
    /// all three owners bit-for-bit untouched.
    ///
    /// # Errors
    /// Port count mismatch (requires 2 ports), clock/impedance mismatch, or any
    /// waveguide or termination refusal.
    pub fn step_waveguide_pair(
        &mut self,
        net_a: &mut WaveguideNetwork,
        net_b: &mut WaveguideNetwork,
        driven_nodes: [usize; 2],
        inlet_outgoing: [f64; 2],
        external_wrench: [f64; 6],
    ) -> Result<CoupledSpansFrame, FloatingTerminationFailure> {
        if self.spans.len() != 2 {
            return Err(FloatingTerminationFailure::PortCountMismatch {
                expected: self.spans.len(),
                actual: 2,
            });
        }
        let a0 = self.validate_network_port(0, net_a, driven_nodes[0])?;
        let a1 = self.validate_network_port(1, net_b, driven_nodes[1])?;
        let termination = self.preview_waves(&[a0, a1], external_wrench)?;
        let w0 = [DrivenWave {
            node: driven_nodes[0],
            outgoing_pressure_pa: termination.ports[0].outgoing_wave_n,
        }];
        let w1 = [DrivenWave {
            node: driven_nodes[1],
            outgoing_pressure_pa: termination.ports[1].outgoing_wave_n,
        }];
        let frames = net_a
            .step_pair_with_driven(net_b, inlet_outgoing, [&w0, &w1])
            .map_err(|e| FloatingTerminationFailure::WaveguideRefused {
                index: 0,
                detail: e.0,
            })?;
        self.commit_frame(&termination);
        Ok(CoupledSpansFrame {
            termination,
            networks: vec![frames[0], frames[1]],
        })
    }

    /// Atomically step `N` separate `fs-vfit` [`WaveguideNetwork`] spans coupled
    /// through this `N`-port floating termination.
    ///
    /// All `N` networks and the floating body are previewed before any accepted
    /// wave buffer, reactive load, or rigid-body state advances.
    ///
    /// # Errors
    /// Port count mismatch, clock/impedance mismatch, or any waveguide or
    /// termination refusal (atomic: no partial commits).
    pub fn step_waveguide_networks(
        &mut self,
        networks: &mut [WaveguideNetwork],
        driven_nodes: &[usize],
        inlet_outgoing: &[f64],
        external_wrench: [f64; 6],
    ) -> Result<CoupledSpansFrame, FloatingTerminationFailure> {
        let n = self.spans.len();
        if networks.len() != n {
            return Err(FloatingTerminationFailure::PortCountMismatch {
                expected: n,
                actual: networks.len(),
            });
        }
        if driven_nodes.len() != n {
            return Err(FloatingTerminationFailure::PortCountMismatch {
                expected: n,
                actual: driven_nodes.len(),
            });
        }
        if inlet_outgoing.len() != n {
            return Err(FloatingTerminationFailure::PortCountMismatch {
                expected: n,
                actual: inlet_outgoing.len(),
            });
        }

        let mut incoming = Vec::with_capacity(n);
        for i in 0..n {
            incoming.push(self.validate_network_port(i, &networks[i], driven_nodes[i])?);
        }
        let termination = self.preview_waves(&incoming, external_wrench)?;

        // Phase 1: preview every waveguide network before committing any state.
        for i in 0..n {
            let wave = [DrivenWave {
                node: driven_nodes[i],
                outgoing_pressure_pa: termination.ports[i].outgoing_wave_n,
            }];
            networks[i]
                .preview_step_with_driven(inlet_outgoing[i], &wave)
                .map_err(|e| FloatingTerminationFailure::WaveguideRefused {
                    index: i,
                    detail: e.0,
                })?;
        }

        // Phase 2: all deterministic previews succeeded; commit every network and body.
        let mut net_frames = Vec::with_capacity(n);
        for i in 0..n {
            let wave = [DrivenWave {
                node: driven_nodes[i],
                outgoing_pressure_pa: termination.ports[i].outgoing_wave_n,
            }];
            let frame = networks[i]
                .step_with_driven(inlet_outgoing[i], &wave)
                .map_err(|e| FloatingTerminationFailure::WaveguideRefused {
                    index: i,
                    detail: e.0,
                })?;
            net_frames.push(frame);
        }
        self.commit_frame(&termination);
        Ok(CoupledSpansFrame {
            termination,
            networks: net_frames,
        })
    }

    /// Atomically step a single branched `fs-vfit` [`WaveguideNetwork`] whose
    /// `N` `Driven` endpoints all terminate on this floating rigid body.
    ///
    /// `driven_nodes` maps attachment index `k` to its `NetworkNode::Driven`
    /// node ID in `network`; the outgoing [`DrivenWave`] slice is automatically
    /// sorted in ascending node order as required by `WaveguideNetwork`.
    ///
    /// # Errors
    /// Port count mismatch, duplicate/invalid driven nodes, clock/impedance
    /// mismatch, or waveguide/termination refusal (atomic).
    pub fn step_single_network(
        &mut self,
        network: &mut WaveguideNetwork,
        driven_nodes: &[usize],
        inlet_outgoing: f64,
        external_wrench: [f64; 6],
    ) -> Result<CoupledSpansFrame, FloatingTerminationFailure> {
        let n = self.spans.len();
        if driven_nodes.len() != n {
            return Err(FloatingTerminationFailure::PortCountMismatch {
                expected: n,
                actual: driven_nodes.len(),
            });
        }
        // Check distinctness and verify all network Driven nodes are covered.
        let mut incoming = Vec::with_capacity(n);
        for (i, &node) in driven_nodes.iter().enumerate() {
            if driven_nodes[..i].contains(&node) {
                return Err(FloatingTerminationFailure::InvalidDrivenNodeList {
                    detail: "duplicate driven node in single-network coupling",
                });
            }
            incoming.push(self.validate_network_port(i, network, node)?);
        }
        let termination = self.preview_waves(&incoming, external_wrench)?;

        let mut waves: Vec<DrivenWave> = driven_nodes
            .iter()
            .enumerate()
            .map(|(i, &node)| DrivenWave {
                node,
                outgoing_pressure_pa: termination.ports[i].outgoing_wave_n,
            })
            .collect();
        waves.sort_by_key(|w| w.node);

        let net_frame = network
            .step_with_driven_checked(inlet_outgoing, &waves, |_| Ok::<(), WaveguideError>(()))
            .map_err(|e| FloatingTerminationFailure::WaveguideRefused {
                index: 0,
                detail: e.0,
            })?;
        self.commit_frame(&termination);
        Ok(CoupledSpansFrame {
            termination,
            networks: vec![net_frame],
        })
    }

    fn commit_frame(&mut self, frame: &FloatingTerminationFrame) {
        self.state = frame.next_state;
        self.accepted_steps += 1;
    }

    fn validate_network_port(
        &self,
        index: usize,
        network: &WaveguideNetwork,
        node: usize,
    ) -> Result<f64, FloatingTerminationFailure> {
        let net_dt = network.time_step_s();
        if (net_dt - self.time_step_s).abs() > CLOCK_MATCH_REL_TOL * self.time_step_s.max(net_dt) {
            return Err(FloatingTerminationFailure::ClockMismatch {
                index,
                expected_s: self.time_step_s,
                actual_s: net_dt,
            });
        }
        if network.node(node) != Some(NetworkNode::Driven) {
            return Err(FloatingTerminationFailure::WaveguideRefused {
                index,
                detail: "floating termination requires a NetworkNode::Driven endpoint",
            });
        }
        let boundary = network.driven_boundary(node).map_err(|e| {
            FloatingTerminationFailure::WaveguideRefused {
                index,
                detail: e.0,
            }
        })?;
        let expected_z = self.spans[index].impedance_n_s_m;
        if (boundary.impedance_pa_s_m3 - expected_z).abs()
            > IMPEDANCE_MATCH_REL_TOL * expected_z.max(boundary.impedance_pa_s_m3)
        {
            return Err(FloatingTerminationFailure::ImpedanceMismatch {
                index,
                expected: expected_z,
                actual: boundary.impedance_pa_s_m3,
            });
        }
        Ok(boundary.incoming_pressure_pa)
    }

    fn blocked_wrench_from_waves(
        &self,
        incoming_waves_n: &[f64],
    ) -> Result<[f64; 6], FloatingTerminationFailure> {
        if incoming_waves_n.len() != self.spans.len() {
            return Err(FloatingTerminationFailure::PortCountMismatch {
                expected: self.spans.len(),
                actual: incoming_waves_n.len(),
            });
        }
        let mut blocked = [0.0; 6];
        for (&a_k, span) in incoming_waves_n.iter().zip(&self.spans) {
            if !a_k.is_finite() {
                return Err(FloatingTerminationFailure::NonFinite {
                    what: "incoming_waves_n",
                });
            }
            let two_a = 2.0 * a_k;
            for i in 0..6 {
                blocked[i] += span.jacobian_row[i] * two_a;
            }
        }
        if !blocked.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFiniteState {
                what: "blocked span wrench",
            });
        }
        Ok(blocked)
    }

    fn base_rhs(
        &self,
        blocked_span_wrench: [f64; 6],
        external_wrench: [f64; 6],
    ) -> Result<[f64; 6], FloatingTerminationFailure> {
        if !external_wrench.iter().all(|v| v.is_finite()) {
            return Err(FloatingTerminationFailure::NonFinite {
                what: "external_wrench",
            });
        }
        let two_over_dt = 2.0 / self.time_step_s;
        let mv = mat6_vec6(&self.mass_matrix, self.state.velocity);
        let kq = mat6_vec6(self.suspension.stiffness_matrix(), self.state.displacement);
        let mut rhs = [0.0; 6];
        for i in 0..6 {
            rhs[i] = two_over_dt * mv[i] - kq[i] + blocked_span_wrench[i] + external_wrench[i];
            if !rhs[i].is_finite() {
                return Err(FloatingTerminationFailure::NonFiniteState {
                    what: "midpoint rhs",
                });
            }
        }
        Ok(rhs)
    }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !n2.is_finite() || n2 <= f64::MIN_POSITIVE {
        return None;
    }
    let inv = 1.0 / n2.sqrt();
    let u = [v[0] * inv, v[1] * inv, v[2] * inv];
    u.iter().all(|x| x.is_finite()).then_some(u)
}

fn dot6(a: [f64; 6], b: [f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

fn add6(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
    ]
}

fn mat6_vec6(m: &[f64; 36], v: [f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for r in 0..6 {
        let base = r * 6;
        out[r] = m[base] * v[0]
            + m[base + 1] * v[1]
            + m[base + 2] * v[2]
            + m[base + 3] * v[3]
            + m[base + 4] * v[4]
            + m[base + 5] * v[5];
    }
    out
}

fn quad_form6(m: &[f64; 36], v: [f64; 6]) -> f64 {
    dot6(v, mat6_vec6(m, v))
}

fn validate_sym_psd(
    matrix: [f64; 36],
    what: &'static str,
) -> Result<[f64; 36], FloatingTerminationFailure> {
    if !matrix.iter().all(|v| v.is_finite()) {
        return Err(FloatingTerminationFailure::NonFinite { what });
    }
    let mut scale = 0.0_f64;
    for &v in &matrix {
        scale = scale.max(v.abs());
    }
    if scale == 0.0 {
        return Ok([0.0; 36]);
    }
    let mut defect = 0.0_f64;
    let mut sym = [0.0; 36];
    for r in 0..6 {
        sym[r * 6 + r] = matrix[r * 6 + r];
        for c in (r + 1)..6 {
            let d = (matrix[r * 6 + c] - matrix[c * 6 + r]).abs();
            defect = defect.max(d);
            let avg = 0.5 * (matrix[r * 6 + c] + matrix[c * 6 + r]);
            sym[r * 6 + c] = avg;
            sym[c * 6 + r] = avg;
        }
    }
    if defect > SYMMETRY_REL_TOL * scale {
        return Err(FloatingTerminationFailure::AsymmetricMatrix { what, defect });
    }
    let mut normalized = [0.0; 36];
    for i in 0..36 {
        normalized[i] = sym[i] / scale;
    }
    let min_eig_unit = min_eigenvalue_sym6(normalized);
    let min_eig = min_eig_unit * scale;
    if !min_eig.is_finite() || min_eig_unit < -PSD_REL_TOL {
        return Err(FloatingTerminationFailure::IndefiniteMatrix {
            what,
            min_eigenvalue: min_eig,
        });
    }
    Ok(sym)
}

/// Deterministic cyclic Jacobi eigenvalue solver for a symmetric `6 x 6` matrix,
/// returning the algebraically smallest eigenvalue.
fn min_eigenvalue_sym6(mut a: [f64; 36]) -> f64 {
    for _sweep in 0..48 {
        let mut max_off = 0.0_f64;
        for p in 0..6 {
            for q in (p + 1)..6 {
                max_off = max_off.max(a[p * 6 + q].abs());
            }
        }
        if max_off <= 1.0e-15 {
            break;
        }
        for p in 0..6 {
            for q in (p + 1)..6 {
                let apq = a[p * 6 + q];
                if apq.abs() <= 1.0e-30 {
                    continue;
                }
                let app = a[p * 6 + p];
                let aqq = a[q * 6 + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * 6 + p] = app - t * apq;
                a[q * 6 + q] = aqq + t * apq;
                a[p * 6 + q] = 0.0;
                a[q * 6 + p] = 0.0;
                for r in 0..6 {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * 6 + p];
                    let arq = a[r * 6 + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * 6 + p] = nrp;
                    a[p * 6 + r] = nrp;
                    a[r * 6 + q] = nrq;
                    a[q * 6 + r] = nrq;
                }
            }
        }
    }
    let mut min_val = a[0];
    for i in 1..6 {
        min_val = min_val.min(a[i * 6 + i]);
    }
    min_val
}
