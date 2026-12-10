//! Inertia-normalized 3D interactive spring-damper drag perturbation
//! (MuJoCo `mjv_initPerturb` / `mjv_movePerturb` / `mjv_applyPerturbPose` /
//! `mjv_applyPerturbForce`).
//!
//! Scales translational spring-damper forces by the local effective mass at the
//! picked contact point
//!
//! ```text
//! m_local = 3 / trace(J_pos * M^{-1} * J_pos^T)
//! ```
//!
//! and rotational spring-damper torques by the body rotational inertia, so
//! interactive manipulation has identical natural frequency and damping ratio
//! on both 20 g tableware and 80 kg humanoids.
//!
//! Key guarantees:
//! - `#![forbid(unsafe_code)]`, `wasm32`-clean, zero heap allocations, zero
//!   `.mul_add` (cross-ISA deterministic `f64`), zero `HashMap`.
//! - Shortest-arc `SO(3)` geodesic clamping (`±max_rotation_rad`, default `±90°`)
//!   avoiding quaternion double-cover sign jumps.
//! - Exact `SE(3)` paused-simulation ancestor free-root drag (`root' = ref * inv(child) * root`).

#![forbid(unsafe_code)]

use core::f64::consts::{FRAC_PI_2, PI};
use fs_math::det;

const MIN_VAL: f64 = 1.0e-15;

/// Active interactive perturbation channels (bitmask).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PerturbMode(u8);

impl PerturbMode {
    /// No active perturbation.
    pub const NONE: Self = Self(0);
    /// Interactive translational spring-damper drag at `local_pos`.
    pub const TRANSLATE: Self = Self(1);
    /// Interactive rotational spring-damper drag about body CoM.
    pub const ROTATE: Self = Self(2);
    /// Simultaneous translational and rotational perturbation.
    pub const BOTH: Self = Self(3);

    /// Whether translational perturbation is active.
    #[inline]
    #[must_use]
    pub const fn has_translate(self) -> bool {
        (self.0 & 1) != 0
    }

    /// Whether rotational perturbation is active.
    #[inline]
    #[must_use]
    pub const fn has_rotate(self) -> bool {
        (self.0 & 2) != 0
    }

    /// Whether any perturbation channel is active.
    #[inline]
    #[must_use]
    pub const fn is_active(self) -> bool {
        self.0 != 0
    }

    /// Combine two mode bitmasks.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Rigid `SE(3)` pose (`position_world` + unit quaternion `[w, x, y, z]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidPose {
    /// World-frame origin position `[m]`.
    pub pos: [f64; 3],
    /// Unit quaternion `[w, x, y, z]` mapping local vectors to world vectors.
    pub quat: [f64; 4],
}

impl RigidPose {
    /// Identity rigid pose.
    pub const IDENTITY: Self = Self {
        pos: [0.0; 3],
        quat: [1.0, 0.0, 0.0, 0.0],
    };

    /// Transform a local-frame point into world coordinates.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, local: [f64; 3]) -> [f64; 3] {
        add3(self.pos, quat_rotate_vec(self.quat, local))
    }

    /// Exact inverse rigid pose `T^{-1}`.
    #[inline]
    #[must_use]
    pub fn inverse(&self) -> Self {
        let q_inv = quat_conj(quat_normalize(self.quat));
        let neg_p = [-self.pos[0], -self.pos[1], -self.pos[2]];
        Self {
            pos: quat_rotate_vec(q_inv, neg_p),
            quat: q_inv,
        }
    }

    /// Rigid pose composition `self ∘ rhs`.
    #[inline]
    #[must_use]
    pub fn compose(&self, rhs: &Self) -> Self {
        Self {
            pos: add3(self.pos, quat_rotate_vec(self.quat, rhs.pos)),
            quat: quat_normalize(quat_mul(self.quat, rhs.quat)),
        }
    }
}

/// Spring-damper parameters for inertia-normalized 3D perturbation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerturbConfig {
    /// Translational spring stiffness divided by mass (`omega_lin^2`) `[1/s^2]`.
    /// Default `100.0` (`omega = 10 rad/s`, matching MuJoCo `vis.map.stiffness`).
    pub stiffness_linear_s2: f64,
    /// Rotational spring stiffness divided by inertia (`omega_rot^2`) `[1/s^2]`.
    /// Default `500.0` (matching MuJoCo `vis.map.stiffnessrot`).
    pub stiffness_rot_s2: f64,
    /// Multiplier on `sqrt(stiffness) * inertia` damping term (`1.0` matches
    /// MuJoCo's `-sqrt(k)*m`; `2.0` gives exact textbook critical damping `zeta = 1`).
    pub damping_scale: f64,
    /// Maximum allowed angular deviation of `ref_quat` from the body's current
    /// inertial frame `[rad]` (default `pi / 2 = 90°`, clamped to `(0, pi]`).
    pub max_rotation_rad: f64,
}

impl Default for PerturbConfig {
    fn default() -> Self {
        Self {
            stiffness_linear_s2: 100.0,
            stiffness_rot_s2: 500.0,
            damping_scale: 1.0,
            max_rotation_rad: FRAC_PI_2,
        }
    }
}

/// Instantaneous world-frame kinematics of the selected body needed to evaluate
/// the perturbation wrench.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectedBodyKinematics {
    /// Body frame origin in world coordinates (`xpos`) `[m]`.
    pub xpos: [f64; 3],
    /// Body frame orientation quaternion `[w, x, y, z]` (`xquat`).
    pub xquat: [f64; 4],
    /// Body CoM / inertial-frame origin in world coordinates (`xipos`) `[m]`.
    pub xipos: [f64; 3],
    /// Constant inertial-frame orientation relative to body frame (`body_iquat`).
    pub body_iquat: [f64; 4],
    /// World-frame linear velocity of the body CoM `[m/s]`.
    pub linvel_world: [f64; 3],
    /// World-frame angular velocity of the body `[rad/s]`.
    pub rotvel_world: [f64; 3],
}

impl SelectedBodyKinematics {
    /// Current inertial-frame world orientation `xiquat = xquat * body_iquat`.
    #[inline]
    #[must_use]
    pub fn inertial_quat_world(&self) -> [f64; 4] {
        quat_normalize(quat_mul(self.xquat, self.body_iquat))
    }
}

/// Computed external world-frame wrench applied at the body's CoM (`xfrc_applied`).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct PerturbWrench {
    /// World-frame force `[N]`.
    pub force_world_n: [f64; 3],
    /// World-frame torque about the body's CoM (`xipos`) `[N*m]`.
    pub torque_com_world_nm: [f64; 3],
    /// Current world-frame position of the grabbed selection point `[m]`.
    pub selection_pos_world: [f64; 3],
}

/// Interactive 3D body perturbation state (MuJoCo `mjvPerturb`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerturbState {
    /// Active perturbation channels.
    pub mode: PerturbMode,
    /// Grabbed point expressed in the selected body's X-frame `[m]`.
    pub local_pos: [f64; 3],
    /// Target inertial-frame world position `[m]`.
    pub ref_pos: [f64; 3],
    /// Target inertial-frame world orientation quaternion `[w, x, y, z]`.
    pub ref_quat: [f64; 4],
    /// Target grabbed point in world coordinates `[m]`.
    pub ref_sel_pos: [f64; 3],
    /// Inertia-normalized effective translational mass at `local_pos` `[kg]`.
    pub local_mass_kg: f64,
    /// Effective rotational inertia of the selected body `[kg*m^2]`.
    pub rotational_inertia_kg_m2: f64,
}

impl PerturbState {
    /// Initialize a perturbation drag anchor from the selected body's current
    /// kinematics, local pick point, effective translational mass, and
    /// effective rotational inertia.
    #[must_use]
    pub fn init(
        mode: PerturbMode,
        body: &SelectedBodyKinematics,
        local_pos: [f64; 3],
        local_mass_kg: f64,
        rotational_inertia_kg_m2: f64,
    ) -> Self {
        let sel_pos = add3(body.xpos, quat_rotate_vec(body.xquat, local_pos));
        let ref_quat = body.inertial_quat_world();
        Self {
            mode,
            local_pos,
            ref_pos: body.xipos,
            ref_quat,
            ref_sel_pos: sel_pos,
            local_mass_kg: if local_mass_kg.is_finite() && local_mass_kg > 0.0 {
                local_mass_kg
            } else {
                1.0
            },
            rotational_inertia_kg_m2: if rotational_inertia_kg_m2.is_finite()
                && rotational_inertia_kg_m2 > 0.0
            {
                rotational_inertia_kg_m2
            } else {
                1.0
            },
        }
    }

    /// Translate the drag target in world coordinates (updates both `ref_pos` and
    /// `ref_sel_pos`).
    #[inline]
    pub fn move_translation(&mut self, delta_world_m: [f64; 3]) {
        self.ref_pos = add3(self.ref_pos, delta_world_m);
        self.ref_sel_pos = add3(self.ref_sel_pos, delta_world_m);
    }

    /// Apply an incremental world-frame rotation about `axis_world` by `angle_rad`
    /// and clamp `ref_quat` to stay within `±max_rotation_rad` (default `±90°`)
    /// of `current_xiquat` along the shortest `SO(3)` geodesic.
    pub fn move_rotation_clamped(
        &mut self,
        axis_world: [f64; 3],
        angle_rad: f64,
        current_xiquat: [f64; 4],
        max_rotation_rad: f64,
    ) {
        if !(angle_rad.is_finite() && max_rotation_rad.is_finite()) {
            return;
        }
        let max_ang = max_rotation_rad.clamp(0.0, PI);
        let q_inc = axis_angle_to_quat(axis_world, angle_rad);
        self.ref_quat = quat_normalize(quat_mul(q_inc, self.ref_quat));

        // Relative rotation q_rel = conj(xiquat) * ref_quat, canonicalized to w >= 0
        // so the geodesic angle lies in [0, pi].
        let xi_unit = quat_normalize(current_xiquat);
        let q_rel = quat_canonical(quat_mul(quat_conj(xi_unit), self.ref_quat));
        let rotvec = quat_to_rotvec(q_rel);
        let ang = norm3(rotvec);
        if ang > max_ang && ang > MIN_VAL {
            let inv = 1.0 / ang;
            let axis = [rotvec[0] * inv, rotvec[1] * inv, rotvec[2] * inv];
            let q_clamped = axis_angle_to_quat(axis, max_ang);
            self.ref_quat = quat_normalize(quat_mul(xi_unit, q_clamped));
        }
    }

    /// Compute the inertia-normalized spring-damper force and CoM torque in
    /// world coordinates (MuJoCo `mjv_applyPerturbForce`).
    #[must_use]
    pub fn compute_wrench(
        &self,
        body: &SelectedBodyKinematics,
        cfg: &PerturbConfig,
    ) -> PerturbWrench {
        let sel_pos = add3(body.xpos, quat_rotate_vec(body.xquat, self.local_pos));
        if !self.mode.is_active() {
            return PerturbWrench {
                force_world_n: [0.0; 3],
                torque_com_world_nm: [0.0; 3],
                selection_pos_world: sel_pos,
            };
        }

        let k_lin = cfg.stiffness_linear_s2.max(0.0);
        let k_rot = cfg.stiffness_rot_s2.max(0.0);
        let damp = cfg.damping_scale.max(0.0);

        let mut force = [0.0; 3];
        let mut torque = [0.0; 3];

        if self.mode.has_translate() {
            let diff = sub3(sel_pos, self.ref_sel_pos);
            let moment_arm = sub3(sel_pos, body.xipos);
            let svel = add3(body.linvel_world, cross3(body.rotvel_world, moment_arm));

            let k_m = k_lin * self.local_mass_kg;
            let c_m = damp * k_lin.sqrt() * self.local_mass_kg;
            for i in 0..3 {
                force[i] = -k_m * diff[i] - c_m * svel[i];
            }

            // Moment arm torque r x F about CoM.
            torque = cross3(moment_arm, force);

            // Torsional damping along the pull displacement axis to suppress free spin.
            let diff_norm = norm3(diff);
            if diff_norm > MIN_VAL {
                let inv = 1.0 / diff_norm;
                let dir = [diff[0] * inv, diff[1] * inv, diff[2] * inv];
                let spin_along = dot3(dir, body.rotvel_world);
                let c_rot = damp * k_rot.sqrt() * self.rotational_inertia_kg_m2;
                for i in 0..3 {
                    torque[i] -= c_rot * spin_along * dir[i];
                }
            }
        }

        if self.mode.has_rotate() {
            let xiquat = body.inertial_quat_world();
            let dif_quat = quat_canonical(quat_mul(self.ref_quat, quat_conj(xiquat)));
            let rot_err = quat_to_rotvec(dif_quat);
            let k_i = k_rot * self.rotational_inertia_kg_m2;
            let c_i = damp * k_rot.sqrt() * self.rotational_inertia_kg_m2;
            for i in 0..3 {
                torque[i] += k_i * rot_err[i] - c_i * body.rotvel_world[i];
            }
        }

        PerturbWrench {
            force_world_n: force,
            torque_com_world_nm: torque,
            selection_pos_world: sel_pos,
        }
    }

    /// Target body X-frame world pose corresponding to `(ref_pos, ref_quat)`,
    /// reversing the body's constant inertial frame offset `(body_ipos, body_iquat)`.
    #[must_use]
    pub fn target_body_xpose(&self, body_ipos: [f64; 3], body_iquat: [f64; 4]) -> RigidPose {
        let i_in_x = RigidPose {
            pos: body_ipos,
            quat: quat_normalize(body_iquat),
        };
        let target_i = RigidPose {
            pos: self.ref_pos,
            quat: quat_normalize(self.ref_quat),
        };
        target_i.compose(&i_in_x.inverse())
    }
}

/// Compute local effective translational mass `m_local = 3 / trace(J M^{-1} J^T)`
/// from the trace of the 3×3 translational inverse inertia matrix at the pick point
/// (MuJoCo `mjv_initPerturb`).
///
/// Returns `1.0` when `trace <= 0` (e.g. a locked or kinematic body).
#[inline]
#[must_use]
pub fn effective_mass_from_inv_trace(trace_j_minv_jt: f64) -> f64 {
    if !(trace_j_minv_jt.is_finite() && trace_j_minv_jt > 0.0) {
        1.0
    } else {
        3.0 / trace_j_minv_jt.max(MIN_VAL)
    }
}

/// Compute local effective translational mass directly from the three rows of
/// `Y = J_pos * M^{-1/2}` (e.g. from `SimpleAwareLdltFactor::solve_half_into`),
/// where `trace(J M^{-1} J^T) = ||Y_0||^2 + ||Y_1||^2 + ||Y_2||^2`.
#[must_use]
pub fn effective_mass_from_half_jacobian(y_rows: [&[f64]; 3]) -> f64 {
    let mut trace = 0.0;
    for row in y_rows {
        for &v in row {
            trace += v * v;
        }
    }
    effective_mass_from_inv_trace(trace)
}

/// Compute the updated world pose of a floating ancestor root body when dragging
/// a descendant body while paused (MuJoCo `mjv_applyPerturbPose`:
/// `root_new = ref * inv(child) * root_current`).
///
/// Guarantees that transforming `child` rigidly with `root_new * inv(root_current)`
/// places `child` exactly at `child_target_xpose`.
#[must_use]
pub fn paused_free_root_pose_for_child_drag(
    child_target_xpose: RigidPose,
    child_current_xpose: RigidPose,
    root_current_xpose: RigidPose,
) -> RigidPose {
    let rel_root_in_child = child_current_xpose.inverse().compose(&root_current_xpose);
    child_target_xpose.compose(&rel_root_in_child)
}

// ---------------------------------------------------------------------------
// Pure IEEE-754 vector & quaternion helpers (zero FMA, zero unsafe)
// ---------------------------------------------------------------------------

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !(n2.is_finite() && n2 > MIN_VAL * MIN_VAL) {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = 1.0 / n2.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
fn quat_canonical(q: [f64; 4]) -> [f64; 4] {
    let q = quat_normalize(q);
    if q[0] < 0.0 {
        [-q[0], -q[1], -q[2], -q[3]]
    } else {
        q
    }
}

#[inline]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
fn quat_rotate_vec(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let q = quat_normalize(q);
    let qv = [q[1], q[2], q[3]];
    let t = cross3(qv, v);
    let t2 = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
    let qt = cross3(qv, t2);
    [
        v[0] + q[0] * t2[0] + qt[0],
        v[1] + q[0] * t2[1] + qt[1],
        v[2] + q[0] * t2[2] + qt[2],
    ]
}

fn axis_angle_to_quat(axis: [f64; 3], angle_rad: f64) -> [f64; 4] {
    let len = norm3(axis);
    if !(len > MIN_VAL && angle_rad.is_finite()) {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let half = 0.5 * angle_rad;
    let s = det::sin(half) / len;
    let c = det::cos(half);
    quat_normalize([c, axis[0] * s, axis[1] * s, axis[2] * s])
}

/// Shortest-arc rotation vector `axis * theta` (`theta in [0, pi]`) for a
/// canonical (`w >= 0`) unit quaternion.
fn quat_to_rotvec(q: [f64; 4]) -> [f64; 3] {
    let q = quat_canonical(q);
    let v = [q[1], q[2], q[3]];
    let sin_half = norm3(v);
    if sin_half <= MIN_VAL {
        return [2.0 * v[0], 2.0 * v[1], 2.0 * v[2]];
    }
    let theta = 2.0 * det::atan2(sin_half, q[0]);
    let s = theta / sin_half;
    [v[0] * s, v[1] * s, v[2] * s]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inertia_normalized_spring_damper_gives_mass_invariant_acceleration_and_clamps_rotation() {
        // Test mass invariance across 4 orders of magnitude: 20 g mug vs 80 kg humanoid!
        let cfg = PerturbConfig::default();
        let masses = [0.02_f64, 80.0_f64];
        let mut accels = [0.0_f64; 2];

        for (idx, &m) in masses.iter().enumerate() {
            // Free body with mass m -> J M^{-1} J^T = (1/m) I_3 -> trace = 3/m -> local_mass = m!
            let y_diag = (1.0 / m).sqrt();
            let r0 = [y_diag, 0.0, 0.0];
            let r1 = [0.0, y_diag, 0.0];
            let r2 = [0.0, 0.0, y_diag];
            let m_eff = effective_mass_from_half_jacobian([&r0, &r1, &r2]);
            assert!((m_eff - m).abs() < 1e-12 * m);

            let body = SelectedBodyKinematics {
                xpos: [0.0, 0.0, 1.0],
                xquat: [1.0, 0.0, 0.0, 0.0],
                xipos: [0.0, 0.0, 1.0],
                body_iquat: [1.0, 0.0, 0.0, 0.0],
                linvel_world: [0.1, 0.0, 0.0],
                rotvel_world: [0.0, 0.0, 0.0],
            };
            let mut pert = PerturbState::init(
                PerturbMode::TRANSLATE,
                &body,
                [0.0, 0.0, 0.0],
                m_eff,
                0.2 * m_eff,
            );
            pert.move_translation([0.25, 0.0, 0.0]);
            let w = pert.compute_wrench(&body, &cfg);
            // a = F / m = +k * 0.25 - sqrt(k) * 0.1 = 25.0 - 1.0 = 24.0 m/s^2 for BOTH masses!
            accels[idx] = w.force_world_n[0] / m;
        }
        assert!((accels[0] - 24.0).abs() < 1e-12);
        assert!((accels[1] - 24.0).abs() < 1e-12);

        // Verify +-90° quaternion drag clamp.
        let body = SelectedBodyKinematics {
            xpos: [0.0; 3],
            xquat: [1.0, 0.0, 0.0, 0.0],
            xipos: [0.0; 3],
            body_iquat: [1.0, 0.0, 0.0, 0.0],
            linvel_world: [0.0; 3],
            rotvel_world: [0.0; 3],
        };
        let mut pert = PerturbState::init(PerturbMode::ROTATE, &body, [0.0; 3], 1.0, 2.0);
        // Attempt to rotate by 150° about +z -> MUST clamp to exactly 90°!
        pert.move_rotation_clamped(
            [0.0, 0.0, 1.0],
            150.0_f64.to_radians(),
            body.inertial_quat_world(),
            cfg.max_rotation_rad,
        );
        let rv = quat_to_rotvec(pert.ref_quat);
        assert!((rv[2] - FRAC_PI_2).abs() < 1e-12);
        assert!(rv[0].abs() < 1e-12 && rv[1].abs() < 1e-12);

        // Torque matches k_rot * I * (pi/2) about +z.
        let w = pert.compute_wrench(&body, &cfg);
        let expected_tau_z = cfg.stiffness_rot_s2 * 2.0 * FRAC_PI_2;
        assert!((w.torque_com_world_nm[2] - expected_tau_z).abs() < 1e-10);
    }

    #[test]
    fn paused_free_root_drag_places_child_at_exact_target_pose() {
        let root_cur = RigidPose {
            pos: [1.0, -0.5, 0.8],
            quat: axis_angle_to_quat([0.0, 0.0, 1.0], 0.4),
        };
        let child_in_root = RigidPose {
            pos: [0.3, 0.2, -0.1],
            quat: axis_angle_to_quat([1.0, 0.0, 0.0], 0.7),
        };
        let child_cur = root_cur.compose(&child_in_root);
        let child_target = RigidPose {
            pos: [1.8, 0.4, 1.2],
            quat: axis_angle_to_quat([0.0, 1.0, 0.0], -0.5),
        };

        let root_new = paused_free_root_pose_for_child_drag(child_target, child_cur, root_cur);
        // Rigidly transforming the child by the updated root must hit child_target exactly!
        let child_after = root_new.compose(&child_in_root);
        for k in 0..3 {
            assert!((child_after.pos[k] - child_target.pos[k]).abs() < 1e-13);
        }
        let q_err = quat_to_rotvec(quat_mul(child_target.quat, quat_conj(child_after.quat)));
        assert!(norm3(q_err) < 1e-13);
    }
}
