//! 11-joint kinematic catalog on `SE(3)` (and planar `SE(2)`), with exact
//! finite constraints `C_e(M_i, M_j, p_e)`, analytic Lie-algebra Jacobians,
//! forward-mode dual-number AD Jacobians, central finite-difference verification,
//! dual reaction wrench maps, catalog nullities, and sheaf-restriction legality checks.

use fs_ga::{Se3, So3, So3Tangent, Twist, Vec3, Wrench};
use crate::det;

use crate::{Dual, KinematicsError, Se2Pose, matrix_rank_and_pivots};

/// Smooth analytical cam lift law `L(theta)` supplying exact `L, L', L'', L'''`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CamProfileLaw {
    /// Simple harmonic rise `L(theta) = h/2 * (1 - cos(pi * u))` over `[0, rise_angle_rad]`.
    Harmonic {
        /// Total follower lift [m] (`> 0`).
        lift_m: f64,
        /// Cam rotation angle for full rise [rad] (`> 0`, `<= 2*pi`).
        rise_angle_rad: f64,
    },
    /// Cycloidal rise `L(theta) = h * (u - sin(2*pi*u) / (2*pi))` (zero acceleration at endpoints).
    Cycloidal {
        /// Total follower lift [m] (`> 0`).
        lift_m: f64,
        /// Cam rotation angle for full rise [rad] (`> 0`, `<= 2*pi`).
        rise_angle_rad: f64,
    },
    /// 3-4-5 polynomial rise `L(theta) = h * (10 u^3 - 15 u^4 + 6 u^5)` (C^2 smooth).
    Polynomial345 {
        /// Total follower lift [m] (`> 0`).
        lift_m: f64,
        /// Cam rotation angle for full rise [rad] (`> 0`, `<= 2*pi`).
        rise_angle_rad: f64,
    },
}

/// Kinematic derivatives exported by [`CamProfileLaw::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CamKinematicsExport {
    /// Follower lift `L(theta)` [m].
    pub lift_m: f64,
    /// Geometric velocity `dL / dtheta` [m/rad].
    pub velocity_m_per_rad: f64,
    /// Geometric acceleration `d^2 L / dtheta^2` [m/rad^2].
    pub acceleration_m_per_rad2: f64,
    /// Geometric jerk `d^3 L / dtheta^3` [m/rad^3].
    pub jerk_m_per_rad3: f64,
}

impl CamProfileLaw {
    /// Validate cam profile parameters.
    pub fn validate(&self) -> Result<(), KinematicsError> {
        let (h, beta) = match *self {
            Self::Harmonic {
                lift_m,
                rise_angle_rad,
            }
            | Self::Cycloidal {
                lift_m,
                rise_angle_rad,
            }
            | Self::Polynomial345 {
                lift_m,
                rise_angle_rad,
            } => (lift_m, rise_angle_rad),
        };
        if !h.is_finite()
            || h <= 0.0
            || !beta.is_finite()
            || beta <= 0.0
            || beta > core::f64::consts::TAU
        {
            return Err(KinematicsError::InvalidInput("invalid CamProfileLaw parameters"));
        }
        Ok(())
    }

    /// Evaluate exact smooth lift, velocity, acceleration, and jerk at cam angle `theta_rad`.
    pub fn evaluate(&self, theta_rad: f64) -> Result<CamKinematicsExport, KinematicsError> {
        self.validate()?;
        if !theta_rad.is_finite() {
            return Err(KinematicsError::InvalidInput("cam angle must be finite"));
        }
        let pi = core::f64::consts::PI;
        let tau = core::f64::consts::TAU;
        match *self {
            Self::Harmonic {
                lift_m: h,
                rise_angle_rad: b,
            } => {
                let u = theta_rad / b;
                let a = pi * u;
                let k = pi / b;
                let k2 = k * k;
                let lift = 0.5 * h * (1.0 - det::cos(a));
                let vel = 0.5 * h * k * det::sin(a);
                let acc = 0.5 * h * k2 * det::cos(a);
                let jerk = -0.5 * h * (k2 * k) * det::sin(a);
                Ok(CamKinematicsExport {
                    lift_m: lift,
                    velocity_m_per_rad: vel,
                    acceleration_m_per_rad2: acc,
                    jerk_m_per_rad3: jerk,
                })
            }
            Self::Cycloidal {
                lift_m: h,
                rise_angle_rad: b,
            } => {
                let u = theta_rad / b;
                let a = tau * u;
                let lift = h * (u - det::sin(a) / tau);
                let vel = (h / b) * (1.0 - det::cos(a));
                let acc = (h * tau / (b * b)) * det::sin(a);
                let jerk = (h * tau * tau / (b * b * b)) * det::cos(a);
                Ok(CamKinematicsExport {
                    lift_m: lift,
                    velocity_m_per_rad: vel,
                    acceleration_m_per_rad2: acc,
                    jerk_m_per_rad3: jerk,
                })
            }
            Self::Polynomial345 {
                lift_m: h,
                rise_angle_rad: b,
            } => {
                let u = theta_rad / b;
                let u2 = u * u;
                let u3 = u2 * u;
                let u4 = u2 * u2;
                let u5 = u4 * u;
                let lift = h * (10.0 * u3 - 15.0 * u4 + 6.0 * u5);
                let vel = (h / b) * (30.0 * u2 - 60.0 * u3 + 30.0 * u4);
                let acc = (h / (b * b)) * (60.0 * u - 180.0 * u2 + 120.0 * u3);
                let jerk = (h / (b * b * b)) * (60.0 - 360.0 * u + 360.0 * u2);
                Ok(CamKinematicsExport {
                    lift_m: lift,
                    velocity_m_per_rad: vel,
                    acceleration_m_per_rad2: acc,
                    jerk_m_per_rad3: jerk,
                })
            }
        }
    }

    fn eval_dual(&self, theta: Dual) -> Dual {
        let pi = core::f64::consts::PI;
        let tau = core::f64::consts::TAU;
        match *self {
            Self::Harmonic {
                lift_m: h,
                rise_angle_rad: b,
            } => {
                let a = theta.scale(pi / b);
                Dual::constant(1.0).sub(a.cos()).scale(0.5 * h)
            }
            Self::Cycloidal {
                lift_m: h,
                rise_angle_rad: b,
            } => {
                let u = theta.scale(1.0 / b);
                let a = u.scale(tau);
                u.sub(a.sin().scale(1.0 / tau)).scale(h)
            }
            Self::Polynomial345 {
                lift_m: h,
                rise_angle_rad: b,
            } => {
                let u = theta.scale(1.0 / b);
                let u2 = u.mul(u);
                let u3 = u2.mul(u);
                let u4 = u2.mul(u2);
                let u5 = u4.mul(u);
                u3.scale(10.0).sub(u4.scale(15.0)).add(u5.scale(6.0)).scale(h)
            }
        }
    }
}

/// Complete 11-joint kinematic catalog required by `frankensim-ext-kinematics-config-graph-krc5`.
///
/// Every joint operates in the joint attachment frames `A = M_i * frame_i`, `B = M_j * frame_j`
/// with relative pose `G = A^{-1} B = (R, t)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JointKind {
    /// Revolute (hinge) about local `+Z`: 5 constraints (`t_x, t_y, t_z, R_02, R_12`), 1 DOF.
    Revolute,
    /// Prismatic (slider) along local `+Z`: 5 constraints (`t_x, t_y, R_02, R_12, R_10`), 1 DOF.
    Prismatic,
    /// Cylindrical along/about local `+Z`: 4 constraints (`t_x, t_y, R_02, R_12`), 2 DOF.
    Cylindrical,
    /// Universal (Hooke/Cardan): coincident origins + perpendicular axes `e_x^A · e_y^B = 0` (`t_x, t_y, t_z, R_01`), 4 constraints, 2 DOF.
    Universal,
    /// Spherical (ball-and-socket): coincident origins (`t_x, t_y, t_z`), 3 constraints, 3 DOF.
    Spherical,
    /// Planar (slide in `XY`, rotate about `Z`): 3 constraints (`t_z, R_02, R_12`), 3 DOF.
    Planar,
    /// Screw (helical pitch-coupled along/about `+Z`): 5 constraints (`t_x, t_y, R_02, R_12, t_z - pitch * theta_z`), 1 DOF.
    Screw {
        /// Helical pitch `dz / dtheta` [m/rad] (`!= 0`).
        pitch_m_per_rad: f64,
    },
    /// Rack-and-pinion (`body_i` = rack translating along `+X`, `body_j` = pinion rotating about `+Z`):
    /// coaxial translation coupled to rotation (`t_x - pitch_radius * theta_z, t_y, t_z, R_02, R_12`), 5 constraints, 1 DOF.
    RackAndPinion {
        /// Pinion pitch radius `r_p > 0` [m].
        pitch_radius_m: f64,
    },
    /// External spur gear pair between two parallel shafts (`+Z` axes) at fixed center distance
    /// `center_distance_m`:
    /// 5 bilateral constraints: fixed center distance `0.5*(t_x^2 + t_y^2 - d^2) = 0`, coplanar
    /// `t_z = 0`, parallel axes `R_02 = 0, R_12 = 0`, and exact rigid-body-invariant rolling-mesh
    /// phase relation `(1 + gear_ratio) * atan2(-t_y, t_x) + gear_ratio * theta_z = 0`
    /// (`phi_1 + gear_ratio * phi_2 = 0`, giving `omega_2 = -omega_1 / gear_ratio`, 1 DOF),
    /// plus unilateral backlash band `[-backlash_rad/2, +backlash_rad/2]` and passive mesh-stiffness hook
    /// (no elasticity solved here!).
    GearPair {
        /// Gear ratio `N_2 / N_1 > 0` (magnitude).
        gear_ratio: f64,
        /// Center distance between shafts along `+X` [m] (`> 0`).
        center_distance_m: f64,
        /// Total angular backlash deadband [rad] (`>= 0`).
        backlash_rad: f64,
        /// Optional passive mesh-stiffness metadata forwarded to `fs-mbd`/`fs-machine` [N/m].
        mesh_stiffness_hook_n_per_m: Option<f64>,
    },
    /// Cam-follower: follower translation along `+Z` driven by cam angle `theta_z` through [`CamProfileLaw`]
    /// (`t_x, t_y, R_02, R_12, t_z - L(theta_z)`), 5 constraints, 1 DOF.
    CamFollower {
        /// Analytical cam lift/velocity/acceleration/jerk law.
        profile: CamProfileLaw,
    },
    /// Pin-in-slot (Geneva-class): pin origin constrained to lie on slot centerline `t_y = 0, t_z = 0`,
    /// planar orientation `R_02 = 0, R_12 = 0`, with unilateral radial engagement bounds `t_x in [slot_min_m, slot_max_m]`.
    PinInSlot {
        /// Inner radial slot stop [m].
        slot_min_m: f64,
        /// Outer radial slot stop [m] (`> slot_min_m`).
        slot_max_m: f64,
    },
}

impl JointKind {
    /// Validate joint parameters.
    pub fn validate(&self) -> Result<(), KinematicsError> {
        match *self {
            Self::Revolute
            | Self::Prismatic
            | Self::Cylindrical
            | Self::Universal
            | Self::Spherical
            | Self::Planar => Ok(()),
            Self::Screw { pitch_m_per_rad } => {
                if !pitch_m_per_rad.is_finite() || pitch_m_per_rad == 0.0 {
                    return Err(KinematicsError::InvalidInput(
                        "Screw joint requires finite nonzero pitch_m_per_rad",
                    ));
                }
                Ok(())
            }
            Self::RackAndPinion { pitch_radius_m } => {
                if !pitch_radius_m.is_finite() || pitch_radius_m <= 0.0 {
                    return Err(KinematicsError::InvalidInput(
                        "RackAndPinion requires finite positive pitch_radius_m",
                    ));
                }
                Ok(())
            }
            Self::GearPair {
                gear_ratio,
                center_distance_m,
                backlash_rad,
                mesh_stiffness_hook_n_per_m,
            } => {
                if !gear_ratio.is_finite()
                    || gear_ratio <= 0.0
                    || !center_distance_m.is_finite()
                    || center_distance_m <= 0.0
                    || !backlash_rad.is_finite()
                    || backlash_rad < 0.0
                {
                    return Err(KinematicsError::InvalidInput("invalid GearPair parameters"));
                }
                if let Some(k) = mesh_stiffness_hook_n_per_m
                    && (!k.is_finite() || k <= 0.0)
                {
                    return Err(KinematicsError::InvalidInput(
                        "GearPair mesh_stiffness_hook_n_per_m must be finite positive",
                    ));
                }
                Ok(())
            }
            Self::CamFollower { profile } => profile.validate(),
            Self::PinInSlot {
                slot_min_m,
                slot_max_m,
            } => {
                if !slot_min_m.is_finite() || !slot_max_m.is_finite() || slot_min_m >= slot_max_m {
                    return Err(KinematicsError::InvalidInput(
                        "PinInSlot requires finite slot_min_m < slot_max_m",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Number of scalar bilateral constraint equations `m_e` in `SE(3)`.
    #[must_use]
    pub const fn constraint_dim_se3(&self) -> usize {
        match self {
            Self::Revolute
            | Self::Prismatic
            | Self::Screw { .. }
            | Self::RackAndPinion { .. }
            | Self::GearPair { .. }
            | Self::CamFollower { .. } => 5,
            Self::Cylindrical | Self::Universal | Self::PinInSlot { .. } => 4,
            Self::Spherical | Self::Planar => 3,
        }
    }

    /// Exact relative local mobility / Jacobian nullity `d_e = 6 - m_e` of a single joint in `SE(3)`.
    #[must_use]
    pub const fn catalog_nullity_se3(&self) -> usize {
        6 - self.constraint_dim_se3()
    }

    /// Whether the joint also carries a unilateral admissible relation (backlash band or slot stops).
    #[must_use]
    pub const fn has_unilateral_relation(&self) -> bool {
        matches!(self, Self::GearPair { .. } | Self::PinInSlot { .. })
    }

    /// Physical length-unit scaling exponent `p in {0, 1, 2}` for each bilateral constraint row
    /// (0 = dimensionless angle/orientation, 1 = length `[L]`, 2 = squared length `[L^2]`).
    #[must_use]
    pub const fn row_length_exponents(&self) -> &'static [u8] {
        match self {
            Self::Revolute => &[1, 1, 1, 0, 0],
            Self::Prismatic => &[1, 1, 0, 0, 0],
            Self::Cylindrical => &[1, 1, 0, 0],
            Self::Universal => &[1, 1, 1, 0],
            Self::Spherical => &[1, 1, 1],
            Self::Planar => &[1, 0, 0],
            Self::Screw { .. } => &[1, 1, 0, 0, 1],
            Self::RackAndPinion { .. } => &[1, 1, 1, 0, 0],
            Self::GearPair { .. } => &[2, 1, 0, 0, 0],
            Self::CamFollower { .. } => &[1, 1, 0, 0, 1],
            Self::PinInSlot { .. } => &[1, 1, 0, 0],
        }
    }
}

/// Complete kinematic joint specification connecting body `i` and body `j` through
/// rigid local attachment frames `frame_i` and `frame_j`.
#[derive(Debug, Clone, PartialEq)]
pub struct JointSpec {
    /// Stable joint identifier.
    pub id: String,
    /// First body identifier (`"ground"` or mobile body).
    pub body_i: String,
    /// Second body identifier.
    pub body_j: String,
    /// Local joint frame on body `i`.
    pub frame_i: Se3,
    /// Local joint frame on body `j`.
    pub frame_j: Se3,
    /// Joint type and geometric parameters.
    pub kind: JointKind,
}

/// Unilateral admissibility status for joints carrying backlash or finite slot travel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnilateralAdmissibility {
    /// Measured coordinate value (slot radial distance [m] or gear backlash residual [rad]).
    pub coordinate: f64,
    /// Lower admissible bound.
    pub lower_bound: f64,
    /// Upper admissible bound.
    pub upper_bound: f64,
    /// True iff `lower_bound <= coordinate <= upper_bound`.
    pub admissible: bool,
}

/// Evaluation of one joint at `(pose_i, pose_j)`: residual `C_e`, exact analytic Jacobian
/// `[J_i, J_j]` (`m x 6` each, in body-twist coordinates `[wx, wy, wz, vx, vy, vz]`),
/// and optional unilateral admissibility receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct JointEvaluation {
    /// Constraint residual vector `C_e(M_i, M_j, p_e)` of length `m_e`.
    pub residual: Vec<f64>,
    /// Analytic Jacobian with respect to body `i` body twist `xi_i` (`m_e x 6`, row-major).
    pub jacobian_i: Vec<f64>,
    /// Analytic Jacobian with respect to body `j` body twist `xi_j` (`m_e x 6`, row-major).
    pub jacobian_j: Vec<f64>,
    /// Optional unilateral admissibility indicator (for `GearPair` backlash and `PinInSlot` travel).
    pub unilateral: Option<UnilateralAdmissibility>,
    /// Optional cam derivative export (for `CamFollower`).
    pub cam_export: Option<CamKinematicsExport>,
}

impl JointEvaluation {
    /// Map constraint Lagrange multipliers `lambda` (length `m_e`) to dual body reaction
    /// wrenches `(W_i, W_j)` via `W_i = -J_i^T lambda`, `W_j = -J_j^T lambda`.
    pub fn dual_reaction_wrenches(&self, lambda: &[f64]) -> Result<(Wrench, Wrench), KinematicsError> {
        let m = self.residual.len();
        if lambda.len() != m || lambda.iter().any(|v| !v.is_finite()) {
            return Err(KinematicsError::InvalidInput(
                "Lagrange multiplier vector length mismatch or non-finite entry",
            ));
        }
        let mut wi = [0.0_f64; 6];
        let mut wj = [0.0_f64; 6];
        for r in 0..m {
            let lr = lambda[r];
            for c in 0..6 {
                wi[c] -= self.jacobian_i[r * 6 + c] * lr;
                wj[c] -= self.jacobian_j[r * 6 + c] * lr;
            }
        }
        Ok((
            Wrench::new(Vec3::new(wi[0], wi[1], wi[2]), Vec3::new(wi[3], wi[4], wi[5])),
            Wrench::new(Vec3::new(wj[0], wj[1], wj[2]), Vec3::new(wj[3], wj[4], wj[5])),
        ))
    }

    /// Compute the exact relative Jacobian rank and nullity (`6 - rank(J_j)`) at this configuration.
    #[must_use]
    pub fn relative_rank_and_nullity(&self) -> (usize, usize) {
        let m = self.residual.len();
        let (rank, _, _) = matrix_rank_and_pivots(&self.jacobian_j, m, 6, 1.0e-10);
        (rank, 6usize.saturating_sub(rank))
    }
}

/// Receipt proving analytic, forward-mode dual AD, and central FD Jacobian triple agreement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacobianVerificationReceipt {
    /// Constraint dimension `m_e`.
    pub constraint_dim: usize,
    /// Relative catalog nullity `6 - m_e`.
    pub expected_nullity: usize,
    /// Observed relative Jacobian nullity at the test pose.
    pub observed_nullity: usize,
    /// Maximum absolute entrywise discrepancy `||J_analytic - J_ad||_inf`.
    pub max_analytic_vs_ad: f64,
    /// Maximum absolute entrywise discrepancy `||J_analytic - J_fd||_inf`.
    pub max_analytic_vs_fd: f64,
    /// Maximum virtual-work residual `|W_i · xi_i + W_j · xi_j|` on admissible tangent twists.
    pub virtual_work_powerlessness_residual: f64,
}

fn basis_e(axis: usize) -> Vec3 {
    match axis {
        0 => Vec3::new(1.0, 0.0, 0.0),
        1 => Vec3::new(0.0, 1.0, 0.0),
        _ => Vec3::new(0.0, 0.0, 1.0),
    }
}

/// Pull a covector `(g_A, g_B)` from joint attachment frames `(A, B)` back to body frames `(M_i, M_j)`.
fn pull_row_to_bodies(
    g_a: Wrench,
    g_b: Wrench,
    frame_i: &Se3,
    frame_j: &Se3,
) -> ([f64; 6], [f64; 6]) {
    let row_i = g_a.transform_by(frame_i).to_array();
    let row_j = g_b.transform_by(frame_j).to_array();
    (row_i, row_j)
}

/// Analytic gradient in `(eta_A, eta_B)` for `t_a = e_a^T t` where `G = A^{-1} B = (R, t)`.
fn grad_t_component(r_mat: &fs_ga::Mat3, t_vec: Vec3, a: usize) -> (Wrench, Wrench) {
    let ea = basis_e(a);
    let g_a = Wrench::new(t_vec.cross(ea).scale(-1.0), ea.scale(-1.0));
    let g_b = Wrench::new(Vec3::new(0.0, 0.0, 0.0), r_mat.transpose().apply(ea));
    (g_a, g_b)
}

/// Analytic gradient in `(eta_A, eta_B)` for `R_{ab} = e_a^T R e_b`.
fn grad_r_entry(r_mat: &fs_ga::Mat3, a: usize, b: usize) -> (Wrench, Wrench) {
    let ea = basis_e(a);
    let eb = basis_e(b);
    let r_eb = r_mat.apply(eb);
    let rt_ea = r_mat.transpose().apply(ea);
    let g_a = Wrench::new(r_eb.cross(ea).scale(-1.0), Vec3::new(0.0, 0.0, 0.0));
    let g_b = Wrench::new(eb.cross(rt_ea), Vec3::new(0.0, 0.0, 0.0));
    (g_a, g_b)
}

fn add_wrench(a: Wrench, b: Wrench) -> Wrench {
    Wrench::new(a.torque + b.torque, a.force + b.force)
}

fn scale_wrench(w: Wrench, s: f64) -> Wrench {
    Wrench::new(w.torque.scale(s), w.force.scale(s))
}

/// Smooth planar Z-angle `theta_z = atan2(R_10 - R_01, R_00 + R_11)` and exact gradient.
fn relative_theta_z_and_grad(
    r_mat: &fs_ga::Mat3,
) -> Result<(f64, Wrench, Wrench), KinematicsError> {
    let y = r_mat.m[3] - r_mat.m[1]; // R_10 - R_01
    let x = r_mat.m[0] + r_mat.m[4]; // R_00 + R_11
    let r2 = x * x + y * y;
    if r2 < 1.0e-14 {
        return Err(KinematicsError::OutsideLogChartReach {
            angle_rad: core::f64::consts::PI,
            max_reach_rad: core::f64::consts::PI - 1.0e-4,
        });
    }
    let theta = det::atan2(y, x);
    let (ga_10, gb_10) = grad_r_entry(r_mat, 1, 0);
    let (ga_01, gb_01) = grad_r_entry(r_mat, 0, 1);
    let (ga_00, gb_00) = grad_r_entry(r_mat, 0, 0);
    let (ga_11, gb_11) = grad_r_entry(r_mat, 1, 1);
    let dy_a = add_wrench(ga_10, scale_wrench(ga_01, -1.0));
    let dy_b = add_wrench(gb_10, scale_wrench(gb_01, -1.0));
    let dx_a = add_wrench(ga_00, ga_11);
    let dx_b = add_wrench(gb_00, gb_11);
    let g_a = scale_wrench(add_wrench(scale_wrench(dy_a, x), scale_wrench(dx_a, -y)), 1.0 / r2);
    let g_b = scale_wrench(add_wrench(scale_wrench(dy_b, x), scale_wrench(dx_b, -y)), 1.0 / r2);
    Ok((theta, g_a, g_b))
}

/// Evaluate finite constraint residual `C_e` and exact analytic body-twist Jacobians `[J_i, J_j]`.
pub fn evaluate_joint(
    joint: &JointSpec,
    pose_i: &Se3,
    pose_j: &Se3,
) -> Result<JointEvaluation, KinematicsError> {
    joint.kind.validate()?;
    let frame_a = pose_i.compose(joint.frame_i)?;
    let frame_b = pose_j.compose(joint.frame_j)?;
    let rel = frame_a.inverse()?.compose(frame_b)?;
    let r_mat = rel.rotation().matrix();
    let t_vec = rel.translation();

    let m = joint.kind.constraint_dim_se3();
    let mut residual = Vec::with_capacity(m);
    let mut jac_i = Vec::with_capacity(m * 6);
    let mut jac_j = Vec::with_capacity(m * 6);
    let mut unilateral = None;
    let mut cam_export = None;

    let mut push_row = |val: f64, g_a: Wrench, g_b: Wrench| {
        residual.push(val);
        let (ri, rj) = pull_row_to_bodies(g_a, g_b, &joint.frame_i, &joint.frame_j);
        jac_i.extend_from_slice(&ri);
        jac_j.extend_from_slice(&rj);
    };

    match joint.kind {
        JointKind::Revolute => {
            for a in 0..3 {
                let (ga, gb) = grad_t_component(&r_mat, t_vec, a);
                push_row([t_vec.x, t_vec.y, t_vec.z][a], ga, gb);
            }
            for a in 0..2 {
                let (ga, gb) = grad_r_entry(&r_mat, a, 2);
                push_row(r_mat.m[a * 3 + 2], ga, gb);
            }
        }
        JointKind::Prismatic => {
            for a in 0..2 {
                let (ga, gb) = grad_t_component(&r_mat, t_vec, a);
                push_row([t_vec.x, t_vec.y][a], ga, gb);
            }
            for (a, b) in [(0, 2), (1, 2), (1, 0)] {
                let (ga, gb) = grad_r_entry(&r_mat, a, b);
                push_row(r_mat.m[a * 3 + b], ga, gb);
            }
        }
        JointKind::Cylindrical => {
            for a in 0..2 {
                let (ga, gb) = grad_t_component(&r_mat, t_vec, a);
                push_row([t_vec.x, t_vec.y][a], ga, gb);
            }
            for a in 0..2 {
                let (ga, gb) = grad_r_entry(&r_mat, a, 2);
                push_row(r_mat.m[a * 3 + 2], ga, gb);
            }
        }
        JointKind::Universal => {
            for a in 0..3 {
                let (ga, gb) = grad_t_component(&r_mat, t_vec, a);
                push_row([t_vec.x, t_vec.y, t_vec.z][a], ga, gb);
            }
            // Cross-pin perpendicularity: e_x^A · e_y^B = R_{01} = 0
            let (ga, gb) = grad_r_entry(&r_mat, 0, 1);
            push_row(r_mat.m[1], ga, gb);
        }
        JointKind::Spherical => {
            for a in 0..3 {
                let (ga, gb) = grad_t_component(&r_mat, t_vec, a);
                push_row([t_vec.x, t_vec.y, t_vec.z][a], ga, gb);
            }
        }
        JointKind::Planar => {
            let (ga, gb) = grad_t_component(&r_mat, t_vec, 2);
            push_row(t_vec.z, ga, gb);
            for a in 0..2 {
                let (ga, gb) = grad_r_entry(&r_mat, a, 2);
                push_row(r_mat.m[a * 3 + 2], ga, gb);
            }
        }
        JointKind::Screw { pitch_m_per_rad } => {
            for a in 0..2 {
                let (ga, gb) = grad_t_component(&r_mat, t_vec, a);
                push_row([t_vec.x, t_vec.y][a], ga, gb);
            }
            for a in 0..2 {
                let (ga, gb) = grad_r_entry(&r_mat, a, 2);
                push_row(r_mat.m[a * 3 + 2], ga, gb);
            }
            let (theta, gta, gtb) = relative_theta_z_and_grad(&r_mat)?;
            let (gza, gzb) = grad_t_component(&r_mat, t_vec, 2);
            push_row(
                t_vec.z - pitch_m_per_rad * theta,
                add_wrench(gza, scale_wrench(gta, -pitch_m_per_rad)),
                add_wrench(gzb, scale_wrench(gtb, -pitch_m_per_rad)),
            );
        }
        JointKind::RackAndPinion { pitch_radius_m } => {
            let (theta, gta, gtb) = relative_theta_z_and_grad(&r_mat)?;
            let (gxa, gxb) = grad_t_component(&r_mat, t_vec, 0);
            push_row(
                t_vec.x - pitch_radius_m * theta,
                add_wrench(gxa, scale_wrench(gta, -pitch_radius_m)),
                add_wrench(gxb, scale_wrench(gtb, -pitch_radius_m)),
            );
            for a in 1..3 {
                let (ga, gb) = grad_t_component(&r_mat, t_vec, a);
                push_row([t_vec.x, t_vec.y, t_vec.z][a], ga, gb);
            }
            for a in 0..2 {
                let (ga, gb) = grad_r_entry(&r_mat, a, 2);
                push_row(r_mat.m[a * 3 + 2], ga, gb);
            }
        }
        JointKind::GearPair {
            gear_ratio,
            center_distance_m,
            backlash_rad,
            mesh_stiffness_hook_n_per_m: _,
        } => {
            // Parallel shafts at fixed center distance `d` (`0.5*(t_x^2 + t_y^2 - d^2) = 0`),
            // coplanar (`t_z = 0`), aligned Z axes (`R_02 = R_12 = 0`), and exact rigid-body-invariant
            // external spur gear rolling phase:
            //   phi_1 = atan2(-t_y, t_x),  phi_2 = phi_1 + theta_z,
            //   mesh_phase = phi_1 + gear_ratio * phi_2 = (1 + gear_ratio) * phi_1 + gear_ratio * theta_z.
            let r2_xy = t_vec.x * t_vec.x + t_vec.y * t_vec.y;
            if r2_xy < 1.0e-14 {
                return Err(KinematicsError::InvalidInput(
                    "GearPair shaft centers are coincident (t_x^2 + t_y^2 ~ 0)",
                ));
            }
            let (gxa, gxb) = grad_t_component(&r_mat, t_vec, 0);
            let (gya, gyb) = grad_t_component(&r_mat, t_vec, 1);
            push_row(
                0.5 * (r2_xy - center_distance_m * center_distance_m),
                add_wrench(scale_wrench(gxa, t_vec.x), scale_wrench(gya, t_vec.y)),
                add_wrench(scale_wrench(gxb, t_vec.x), scale_wrench(gyb, t_vec.y)),
            );
            let (gza, gzb) = grad_t_component(&r_mat, t_vec, 2);
            push_row(t_vec.z, gza, gzb);
            for a in 0..2 {
                let (ga, gb) = grad_r_entry(&r_mat, a, 2);
                push_row(r_mat.m[a * 3 + 2], ga, gb);
            }
            let phi1 = det::atan2(-t_vec.y, t_vec.x);
            // d(atan2(-t_y, t_x)) = (t_y dt_x - t_x dt_y) / (t_x^2 + t_y^2)
            let inv_r2 = 1.0 / r2_xy;
            let gphi_a = scale_wrench(
                add_wrench(scale_wrench(gxa, t_vec.y), scale_wrench(gya, -t_vec.x)),
                inv_r2,
            );
            let gphi_b = scale_wrench(
                add_wrench(scale_wrench(gxb, t_vec.y), scale_wrench(gyb, -t_vec.x)),
                inv_r2,
            );
            let (theta, gta, gtb) = relative_theta_z_and_grad(&r_mat)?;
            let c1 = 1.0 + gear_ratio;
            let mesh_phase = c1 * phi1 + gear_ratio * theta;
            push_row(
                mesh_phase,
                add_wrench(scale_wrench(gphi_a, c1), scale_wrench(gta, gear_ratio)),
                add_wrench(scale_wrench(gphi_b, c1), scale_wrench(gtb, gear_ratio)),
            );
            let half_b = 0.5 * backlash_rad;
            unilateral = Some(UnilateralAdmissibility {
                coordinate: mesh_phase,
                lower_bound: -half_b,
                upper_bound: half_b,
                admissible: mesh_phase >= -half_b && mesh_phase <= half_b,
            });
        }
        JointKind::CamFollower { profile } => {
            for a in 0..2 {
                let (ga, gb) = grad_t_component(&r_mat, t_vec, a);
                push_row([t_vec.x, t_vec.y][a], ga, gb);
            }
            for a in 0..2 {
                let (ga, gb) = grad_r_entry(&r_mat, a, 2);
                push_row(r_mat.m[a * 3 + 2], ga, gb);
            }
            let (theta, gta, gtb) = relative_theta_z_and_grad(&r_mat)?;
            let exp = profile.evaluate(theta)?;
            let (gza, gzb) = grad_t_component(&r_mat, t_vec, 2);
            push_row(
                t_vec.z - exp.lift_m,
                add_wrench(gza, scale_wrench(gta, -exp.velocity_m_per_rad)),
                add_wrench(gzb, scale_wrench(gtb, -exp.velocity_m_per_rad)),
            );
            cam_export = Some(exp);
        }
        JointKind::PinInSlot {
            slot_min_m,
            slot_max_m,
        } => {
            for a in 1..3 {
                let (ga, gb) = grad_t_component(&r_mat, t_vec, a);
                push_row([t_vec.x, t_vec.y, t_vec.z][a], ga, gb);
            }
            for a in 0..2 {
                let (ga, gb) = grad_r_entry(&r_mat, a, 2);
                push_row(r_mat.m[a * 3 + 2], ga, gb);
            }
            unilateral = Some(UnilateralAdmissibility {
                coordinate: t_vec.x,
                lower_bound: slot_min_m,
                upper_bound: slot_max_m,
                admissible: t_vec.x >= slot_min_m && t_vec.x <= slot_max_m,
            });
        }
    }

    Ok(JointEvaluation {
        residual,
        jacobian_i: jac_i,
        jacobian_j: jac_j,
        unilateral,
        cam_export,
    })
}

/// Evaluate exact forward-mode dual-number AD directional derivative of `C_e` along body twists
/// `(xi_i, xi_j)` using first-order dual `SE(3)` tangent propagation `R(eps) = R(I + eps[w]_x)`,
/// `p(eps) = p + eps R v` (exact at `eps = 0` for `exp(eps xi)`).
fn dual_joint_directional_derivative(
    joint: &JointSpec,
    pose_i: &Se3,
    pose_j: &Se3,
    xi_i: Twist,
    xi_j: Twist,
) -> Result<Vec<f64>, KinematicsError> {
    let frame_a = pose_i.compose(joint.frame_i)?;
    let frame_b = pose_j.compose(joint.frame_j)?;
    let rel = frame_a.inverse()?.compose(frame_b)?;
    let r0 = rel.rotation().matrix().m;
    let t0 = rel.translation();

    let eta_a = xi_i.transform_by(&joint.frame_i.inverse()?);
    let eta_b = xi_j.transform_by(&joint.frame_j.inverse()?);

    // Dual relative rotation R(eps) = R0 + eps * (R0 [w_B]_x - [w_A]_x R0):
    let wa = eta_a.angular;
    let ua = eta_a.linear;
    let wb = eta_b.angular;
    let ub = eta_b.linear;
    let skew = |w: Vec3| [0.0, -w.z, w.y, w.z, 0.0, -w.x, -w.y, w.x, 0.0];
    let swa = skew(wa);
    let swb = skew(wb);
    let mut rd = [Dual::constant(0.0); 9];
    for row in 0..3 {
        for col in 0..3 {
            let mut dr = 0.0;
            for k in 0..3 {
                dr += r0[row * 3 + k] * swb[k * 3 + col] - swa[row * 3 + k] * r0[k * 3 + col];
            }
            rd[row * 3 + col] = Dual {
                v: r0[row * 3 + col],
                d: dr,
            };
        }
    }
    // Dual relative translation t(eps) = t0 + eps * (R0 u_B - u_A - w_A x t0):
    let r0_ub = rel.rotation().matrix().apply(ub);
    let wa_x_t = wa.cross(t0);
    let dt_vec = r0_ub - ua - wa_x_t;
    let td = [
        Dual {
            v: t0.x,
            d: dt_vec.x,
        },
        Dual {
            v: t0.y,
            d: dt_vec.y,
        },
        Dual {
            v: t0.z,
            d: dt_vec.z,
        },
    ];

    let theta_d = || {
        let y = rd[3].sub(rd[1]);
        let x = rd[0].add(rd[4]);
        Dual::atan2(y, x)
    };

    let c_dual: Vec<Dual> = match joint.kind {
        JointKind::Revolute => vec![td[0], td[1], td[2], rd[2], rd[5]],
        JointKind::Prismatic => vec![td[0], td[1], rd[2], rd[5], rd[3]],
        JointKind::Cylindrical => vec![td[0], td[1], rd[2], rd[5]],
        JointKind::Universal => vec![td[0], td[1], td[2], rd[1]],
        JointKind::Spherical => vec![td[0], td[1], td[2]],
        JointKind::Planar => vec![td[2], rd[2], rd[5]],
        JointKind::Screw { pitch_m_per_rad } => {
            vec![
                td[0],
                td[1],
                rd[2],
                rd[5],
                td[2].sub(theta_d().scale(pitch_m_per_rad)),
            ]
        }
        JointKind::RackAndPinion { pitch_radius_m } => {
            vec![
                td[0].sub(theta_d().scale(pitch_radius_m)),
                td[1],
                td[2],
                rd[2],
                rd[5],
            ]
        }
        JointKind::GearPair {
            gear_ratio,
            center_distance_m,
            ..
        } => {
            let r2 = td[0].mul(td[0]).add(td[1].mul(td[1]));
            let dist_res = r2.sub(Dual::constant(center_distance_m * center_distance_m)).scale(0.5);
            let phi1 = Dual::atan2(td[1].neg(), td[0]);
            let mesh = phi1
                .scale(1.0 + gear_ratio)
                .add(theta_d().scale(gear_ratio));
            vec![dist_res, td[2], rd[2], rd[5], mesh]
        }
        JointKind::CamFollower { profile } => {
            let th = theta_d();
            let lift = profile.eval_dual(th);
            vec![td[0], td[1], rd[2], rd[5], td[2].sub(lift)]
        }
        JointKind::PinInSlot { .. } => vec![td[1], td[2], rd[2], rd[5]],
    };
    Ok(c_dual.into_iter().map(|c| c.d).collect())
}

fn twist_basis(idx: usize, step: f64) -> Twist {
    let mut a = [0.0_f64; 6];
    a[idx] = step;
    Twist::new(Vec3::new(a[0], a[1], a[2]), Vec3::new(a[3], a[4], a[5]))
}

/// Independently verify analytic vs forward-mode dual AD vs central finite-difference
/// Jacobians for any joint in the 11-joint catalog, plus catalog nullity and dual
/// reaction virtual-work powerlessness!
pub fn verify_joint_jacobian_triple(
    joint: &JointSpec,
    pose_i: &Se3,
    pose_j: &Se3,
    fd_eps: f64,
    tol_ad: f64,
    tol_fd: f64,
) -> Result<JacobianVerificationReceipt, KinematicsError> {
    if !fd_eps.is_finite()
        || fd_eps <= 0.0
        || !tol_ad.is_finite()
        || tol_ad <= 0.0
        || !tol_fd.is_finite()
        || tol_fd <= 0.0
    {
        return Err(KinematicsError::InvalidInput(
            "invalid verify_joint_jacobian_triple tolerances",
        ));
    }
    let eval = evaluate_joint(joint, pose_i, pose_j)?;
    let m = eval.residual.len();
    let mut max_ad = 0.0_f64;
    let mut max_fd = 0.0_f64;

    for col in 0..6 {
        // Body i perturbations:
        let ad_i = dual_joint_directional_derivative(
            joint,
            pose_i,
            pose_j,
            twist_basis(col, 1.0),
            Twist::zero(),
        )?;
        let pi_plus = pose_i.body_plus(twist_basis(col, fd_eps))?;
        let pi_minus = pose_i.body_plus(twist_basis(col, -fd_eps))?;
        let c_p = evaluate_joint(joint, &pi_plus, pose_j)?.residual;
        let c_m = evaluate_joint(joint, &pi_minus, pose_j)?.residual;
        for row in 0..m {
            let ana = eval.jacobian_i[row * 6 + col];
            let fd = (c_p[row] - c_m[row]) / (2.0 * fd_eps);
            max_ad = max_ad.max((ana - ad_i[row]).abs());
            max_fd = max_fd.max((ana - fd).abs());
        }

        // Body j perturbations:
        let ad_j = dual_joint_directional_derivative(
            joint,
            pose_i,
            pose_j,
            Twist::zero(),
            twist_basis(col, 1.0),
        )?;
        let pj_plus = pose_j.body_plus(twist_basis(col, fd_eps))?;
        let pj_minus = pose_j.body_plus(twist_basis(col, -fd_eps))?;
        let c_p = evaluate_joint(joint, pose_i, &pj_plus)?.residual;
        let c_m = evaluate_joint(joint, pose_i, &pj_minus)?.residual;
        for row in 0..m {
            let ana = eval.jacobian_j[row * 6 + col];
            let fd = (c_p[row] - c_m[row]) / (2.0 * fd_eps);
            max_ad = max_ad.max((ana - ad_j[row]).abs());
            max_fd = max_fd.max((ana - fd).abs());
        }
    }

    if max_ad > tol_ad || max_fd > tol_fd {
        return Err(KinematicsError::JacobianVerificationFailed {
            analytic_vs_ad: max_ad,
            analytic_vs_fd: max_fd,
            tolerance: tol_ad.max(tol_fd),
        });
    }

    // Dual reaction virtual-work powerlessness check:
    // Any rigid body-pair motion carrying identical spatial twist (xi_j = Ad_{rel^{-1}} xi_i)
    // leaves `rel = A^{-1} B` invariant -> `J_i xi_i + J_j xi_j == 0` -> `W_i · xi_i + W_j · xi_j == 0`!
    let lambda: Vec<f64> = (0..m).map(|r| 1.0 + 0.37 * (r as f64)).collect();
    let (w_i, w_j) = eval.dual_reaction_wrenches(&lambda)?;
    let rigid_xi_i = Twist::new(Vec3::new(0.3, -0.5, 0.7), Vec3::new(-0.2, 0.4, 0.1));
    let rel_body = pose_i.inverse()?.compose(*pose_j)?;
    let rigid_xi_j = rigid_xi_i.transform_by(&rel_body.inverse()?) ;
    let vw = (w_i.pairing(rigid_xi_i) + w_j.pairing(rigid_xi_j)).abs();

    let (_, obs_nullity) = eval.relative_rank_and_nullity();
    Ok(JacobianVerificationReceipt {
        constraint_dim: m,
        expected_nullity: joint.kind.catalog_nullity_se3(),
        observed_nullity: obs_nullity,
        max_analytic_vs_ad: max_ad,
        max_analytic_vs_fd: max_fd,
        virtual_work_powerlessness_residual: vw,
    })
}

/// Optional sheaf-restriction map attached to a joint ONLY when declared local observation
/// spaces satisfy locality (identical restrictions imply identical section) and gluing
/// (compatible local observations agree on overlap)!
#[derive(Debug, Clone, PartialEq)]
pub struct CertifiedSheafRestriction {
    /// Restriction matrix `R_i` (`k_overlap x dim_i`, row-major) from body `i` observation space.
    pub restrict_i: Vec<f64>,
    /// Restriction matrix `R_j` (`k_overlap x dim_j`, row-major) from body `j` observation space.
    pub restrict_j: Vec<f64>,
    /// Dimension of overlap observation space.
    pub overlap_dim: usize,
    /// Dimension of body `i` observation space.
    pub dim_i: usize,
    /// Dimension of body `j` observation space.
    pub dim_j: usize,
    /// Verified overlap agreement defect `||R_i s_i - R_j s_j||_2`.
    pub gluing_defect: f64,
}

impl CertifiedSheafRestriction {
    /// Validate sheaf axioms (non-empty overlap, full overlap observability / locality, and
    /// gluing compatibility `||R_i s_i - R_j s_j||_2 <= tol`), refusing false sheaf attachments!
    #[allow(clippy::too_many_arguments)]
    pub fn try_certify(
        restrict_i: Vec<f64>,
        restrict_j: Vec<f64>,
        overlap_dim: usize,
        dim_i: usize,
        dim_j: usize,
        sample_section_i: &[f64],
        sample_section_j: &[f64],
        gluing_tol: f64,
    ) -> Result<Self, KinematicsError> {
        if overlap_dim == 0
            || dim_i == 0
            || dim_j == 0
            || restrict_i.len() != overlap_dim * dim_i
            || restrict_j.len() != overlap_dim * dim_j
            || sample_section_i.len() != dim_i
            || sample_section_j.len() != dim_j
            || !gluing_tol.is_finite()
            || gluing_tol < 0.0
            || restrict_i.iter().any(|v| !v.is_finite())
            || restrict_j.iter().any(|v| !v.is_finite())
            || sample_section_i.iter().any(|v| !v.is_finite())
            || sample_section_j.iter().any(|v| !v.is_finite())
        {
            return Err(KinematicsError::SheafAxiomViolated(
                "invalid sheaf restriction dimensions or non-finite entries",
            ));
        }
        // Locality check: restriction maps must have nonzero rank (trivial zero maps cannot separate sections).
        let (rank_i, _, _) = matrix_rank_and_pivots(&restrict_i, overlap_dim, dim_i, 1.0e-10);
        let (rank_j, _, _) = matrix_rank_and_pivots(&restrict_j, overlap_dim, dim_j, 1.0e-10);
        if rank_i < overlap_dim || rank_j < overlap_dim {
            return Err(KinematicsError::SheafAxiomViolated(
                "restriction maps fail overlap surjectivity / locality axiom",
            ));
        }
        // Gluing check: R_i s_i == R_j s_j within gluing_tol.
        let mut sq_err = 0.0_f64;
        for r in 0..overlap_dim {
            let mut vi = 0.0;
            for c in 0..dim_i {
                vi += restrict_i[r * dim_i + c] * sample_section_i[c];
            }
            let mut vj = 0.0;
            for c in 0..dim_j {
                vj += restrict_j[r * dim_j + c] * sample_section_j[c];
            }
            sq_err += (vi - vj) * (vi - vj);
        }
        let gluing_defect = det::sqrt(sq_err);
        if gluing_defect > gluing_tol {
            return Err(KinematicsError::SheafAxiomViolated(
                "local observation sections fail overlap gluing axiom",
            ));
        }
        Ok(Self {
            restrict_i,
            restrict_j,
            overlap_dim,
            dim_i,
            dim_j,
            gluing_defect,
        })
    }
}

/// Build an `SE(3)` pose from a planar `SE(2)` pose cleanly.
pub fn se3_from_planar(pose: Se2Pose) -> Result<Se3, KinematicsError> {
    pose.to_se3()
}

/// Build an `SE(3)` pose from axis-angle rotation and translation.
pub fn se3_from_axis_angle(
    axis: [f64; 3],
    angle_rad: f64,
    translation: [f64; 3],
) -> Result<Se3, KinematicsError> {
    if !angle_rad.is_finite()
        || axis.iter().any(|v| !v.is_finite())
        || translation.iter().any(|v| !v.is_finite())
    {
        return Err(KinematicsError::InvalidInput("se3_from_axis_angle inputs must be finite"));
    }
    let norm = det::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    if norm <= 1.0e-15 {
        return Err(KinematicsError::InvalidInput("rotation axis must be nonzero"));
    }
    let rot = So3::exp(So3Tangent::new(Vec3::new(
        axis[0] * angle_rad / norm,
        axis[1] * angle_rad / norm,
        axis[2] * angle_rad / norm,
    )))?;
    Ok(Se3::from_parts(
        rot,
        Vec3::new(translation[0], translation[1], translation[2]),
    )?)
}
