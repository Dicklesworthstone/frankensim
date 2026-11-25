//! Convergence-architecture 6-DOF table/obstacle/object contact system on `fs_system::System`
//! (Bead `frankensim-rc-1109-root-3gc12.13.3`, Do Item 2 & Arm Emergence Test).
//!
//! Composes three independently conformant `fs_ports::component::Component` owners
//! through energy-conserving common-flow junctions and audited thermal sinks:
//!
//! 0. `object_body` — [`fs_mbd::component::RigidBody`] (reused verbatim from `fs-mbd`:
//!    full 6-DOF energy-momentum midpoint rigid body under world `+Z` up gravity).
//! 1. `table_obstacle_contact` — [`TableObstacleContactComponent`]: exact geometric
//!    variational 6-DOF unilateral contact for the 8 box corners against the horizontal
//!    table plane (`z = table_height_m`) and any declared keep-out obstacle boxes
//!    (unilateral normal spring + non-adhesive compaction damping + regularized isotropic
//!    Coulomb dry friction using the declared friction card, routing friction and impact
//!    dissipation into `table_ambient`). **Zero velocity clamping (`0.82`/`0.72`), zero
//!    position projection, zero step-halving backtrack, zero terminate-on-contact.**
//! 2. `signal_pusher` — [`SignalPusherComponent`]: signal-port-only manipulator actuator
//!    exerting compliant fingertip pushing/grasping force against the object through an
//!    explicit mechanical power port (controller lives strictly on `SignalIn`).

use std::cell::RefCell;
use std::fmt;
use std::num::NonZeroUsize;
use std::rc::Rc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det;
use fs_mbd::component::RigidBody;
use fs_mbd::{
    Gravity, MassProperties, Pose, RigidBodyIntegrator, RigidBodyState, UnitQuaternion, Vec3,
};
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
use fs_ports::{PortKind, StableId};
use fs_system::{
    Ledger, NodeId, RouteTemperature, SolveConfig, StepReport, System, SystemBuilder, SystemError,
    heat_sink,
};

const GRAVITY_Z_MPS2: f64 = -9.806_65;
const DAMP_SMOOTH_M: f64 = 2.0e-5;

fn sid(name: &str) -> StableId {
    StableId::new(name).expect("static table_contact id")
}

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("nonzero width")
}

#[inline]
fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

#[inline]
fn to_vec3(a: [f64; 3]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

#[inline]
fn from_vec3(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

#[inline]
fn exp_midpoint_rot_scale(theta: f64) -> f64 {
    if theta > 1.0e-6 {
        let half = 0.5 * theta;
        2.0 * (det::sin(half) / det::cos(half)) / theta
    } else {
        let t2 = theta * theta;
        1.0 + t2 / 12.0 + t2 * t2 / 120.0
    }
}

#[inline]
fn unilateral_quadratic_secant(k: f64, p0: f64, p1: f64) -> f64 {
    if k <= 0.0 || (p0 <= 0.0 && p1 <= 0.0) {
        return 0.0;
    }
    if p0 > 0.0 && p1 > 0.0 {
        return 0.5 * k * (p0 + p1);
    }
    let dp = p1 - p0;
    if dp.abs() <= 1.0e-15 {
        let pm = 0.5 * (p0 + p1);
        return if pm > 0.0 { k * pm } else { 0.0 };
    }
    let u0 = if p0 > 0.0 { 0.5 * k * p0 * p0 } else { 0.0 };
    let u1 = if p1 > 0.0 { 0.5 * k * p1 * p1 } else { 0.0 };
    (u1 - u0) / dp
}

#[inline]
fn tanh_over_x(x: f64) -> f64 {
    if x.abs() < 1.0e-5 {
        let x2 = x * x;
        1.0 - x2 / 3.0 + (2.0 / 15.0) * x2 * x2
    } else {
        det::tanh(x) / x
    }
}

/// Error returned by the table/obstacle manipulation convergence system.
#[derive(Debug, Clone, PartialEq)]
pub enum TableContactError {
    /// Invalid physical card parameter.
    InvalidCard(String),
    /// Non-positive or non-finite timestep.
    InvalidDt(f64),
    /// Non-finite port input.
    NonFiniteInput,
    /// Non-positive ambient temperature.
    InvalidTemperature(f64),
    /// Cancellation requested through `fs_exec::Cx`.
    Cancelled,
    /// Error from `fs-mbd` rigid-body layer.
    RigidBody(String),
    /// Unphysical negative dissipation violating Second Law.
    SecondLawViolation {
        /// Negative dissipation rate [W].
        power_w: f64,
    },
    /// Sealed `fs_system::System` step failure.
    SystemStep(String),
}

impl fmt::Display for TableContactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCard(m) => write!(f, "invalid table contact card: {m}"),
            Self::InvalidDt(dt) => write!(f, "invalid dt_s={dt}"),
            Self::NonFiniteInput => write!(f, "non-finite input on table contact port"),
            Self::InvalidTemperature(t) => write!(f, "invalid ambient temperature {t} K"),
            Self::Cancelled => write!(f, "table contact step cancelled"),
            Self::RigidBody(m) => write!(f, "fs-mbd error: {m}"),
            Self::SecondLawViolation { power_w } => {
                write!(f, "table contact Second-Law violation: {power_w} W")
            }
            Self::SystemStep(m) => write!(f, "fs-system step error: {m}"),
        }
    }
}

impl std::error::Error for TableContactError {}

fn check_step_and_inputs(dt_s: f64, inputs: &[f64], cx: &Cx<'_>) -> Result<(), TableContactError> {
    cx.checkpoint().map_err(|_| TableContactError::Cancelled)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(TableContactError::InvalidDt(dt_s));
    }
    if !inputs.iter().all(|v| v.is_finite()) {
        return Err(TableContactError::NonFiniteInput);
    }
    Ok(())
}

/// Axis-aligned keep-out obstacle box in world coordinates (`+Z` up).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TableObstacleWall {
    /// Center of the obstacle box in world coordinates [m].
    pub center_m: [f64; 3],
    /// Half-extents along `(x, y, z)` [m].
    pub half_extents_m: [f64; 3],
}

/// Declared physical parameter card for the 6-DOF table-object manipulation assembly.
#[derive(Debug, Clone, PartialEq)]
pub struct TableObjectCard {
    /// Object mass [kg] (default kitchen mug: 0.42 kg).
    pub mass_kg: f64,
    /// Full object box dimensions `(dx, dy, dz)` [m].
    pub dimensions_m: [f64; 3],
    /// Horizontal table surface height `z_table` [m].
    pub table_height_m: f64,
    /// Per-corner unilateral table normal stiffness [N/m].
    pub table_stiffness_n_per_m: f64,
    /// Per-corner table normal damping [N*s/m].
    pub table_damping_n_s_per_m: f64,
    /// Coulomb dry friction coefficient between object and table surface.
    pub table_mu: f64,
    /// Regularized Coulomb slip velocity scale [m/s].
    pub friction_v_reg_mps: f64,
    /// Ambient room temperature [K] for entropy accounting.
    pub ambient_temp_k: f64,
    /// Initial world object center position [m].
    pub initial_pos_m: [f64; 3],
    /// Initial world object velocity [m/s].
    pub initial_vel_mps: [f64; 3],
    /// Initial body angular velocity [rad/s].
    pub initial_omega_body_rad_s: [f64; 3],
    /// Declared solid keep-out obstacle walls exerting unilateral contact force.
    pub obstacles: Vec<TableObstacleWall>,
}

impl TableObjectCard {
    /// Household stoneware mug resting statically on the kitchen counter with optional
    /// initial horizontal slide velocity `initial_vx_mps`.
    #[must_use]
    pub fn kitchen_mug_on_counter(initial_vx_mps: f64, table_mu: f64) -> Self {
        let mass_kg = 0.42;
        let dims = [0.085, 0.085, 0.105];
        let table_height_m = 0.0;
        let k_corner = 4_000.0;
        let static_sag = (mass_kg * (-GRAVITY_Z_MPS2)) / (4.0 * k_corner);
        Self {
            mass_kg,
            dimensions_m: dims,
            table_height_m,
            table_stiffness_n_per_m: k_corner,
            table_damping_n_s_per_m: 180.0,
            table_mu,
            friction_v_reg_mps: 0.004,
            ambient_temp_k: 295.0,
            initial_pos_m: [0.0, 0.0, table_height_m + 0.5 * dims[2] - static_sag],
            initial_vel_mps: [initial_vx_mps, 0.0, 0.0],
            initial_omega_body_rad_s: [0.0, 0.0, 0.0],
            obstacles: Vec::new(),
        }
    }

    /// Validate all physical parameters and construct the solid-box `MassProperties`.
    ///
    /// # Errors
    /// Returns [`TableContactError::InvalidCard`] on invalid mass, dimensions, or friction.
    pub fn validate(&self) -> Result<(), TableContactError> {
        let pos = [
            ("mass_kg", self.mass_kg),
            ("dim_x", self.dimensions_m[0]),
            ("dim_y", self.dimensions_m[1]),
            ("dim_z", self.dimensions_m[2]),
            ("table_stiffness_n_per_m", self.table_stiffness_n_per_m),
            ("friction_v_reg_mps", self.friction_v_reg_mps),
            ("ambient_temp_k", self.ambient_temp_k),
        ];
        for (name, val) in pos {
            if !val.is_finite() || val <= 0.0 {
                return Err(TableContactError::InvalidCard(format!(
                    "{name} must be finite and > 0, got {val}"
                )));
            }
        }
        if !self.table_height_m.is_finite()
            || !self.table_damping_n_s_per_m.is_finite()
            || self.table_damping_n_s_per_m < 0.0
            || !self.table_mu.is_finite()
            || self.table_mu < 0.0
            || !self.initial_pos_m.iter().all(|v| v.is_finite())
            || !self.initial_vel_mps.iter().all(|v| v.is_finite())
            || !self.initial_omega_body_rad_s.iter().all(|v| v.is_finite())
        {
            return Err(TableContactError::InvalidCard(
                "non-finite or negative parameter".into(),
            ));
        }
        self.mass_properties()?;
        Ok(())
    }

    /// Solid-box principal inertia tensor `I = m/12 * (dy^2+dz^2, dx^2+dz^2, dx^2+dy^2)`.
    ///
    /// # Errors
    /// Returns [`TableContactError::InvalidCard`] if `fs-mbd` rejects the inertia.
    pub fn mass_properties(&self) -> Result<MassProperties, TableContactError> {
        let [dx, dy, dz] = self.dimensions_m;
        let f = self.mass_kg / 12.0;
        let inertia = Vec3::new(
            f * (dy * dy + dz * dz),
            f * (dx * dx + dz * dz),
            f * (dx * dx + dy * dy),
        );
        MassProperties::new(self.mass_kg, Vec3::ZERO, inertia)
            .map_err(|e| TableContactError::InvalidCard(e.to_string()))
    }

    /// Initial [`RigidBodyState`] for `fs_mbd::component::RigidBody`.
    ///
    /// # Errors
    /// Returns [`TableContactError::RigidBody`] if pose construction fails.
    pub fn initial_body_state(&self) -> Result<RigidBodyState, TableContactError> {
        let props = self.mass_properties()?;
        let pose = Pose::new(to_vec3(self.initial_pos_m), UnitQuaternion::IDENTITY)
            .map_err(|e| TableContactError::RigidBody(e.to_string()))?;
        let p_world = to_vec3(v3_scale(self.initial_vel_mps, self.mass_kg));
        let l_body = props
            .angular_momentum_body_checked(to_vec3(self.initial_omega_body_rad_s))
            .map_err(|e| TableContactError::RigidBody(e.to_string()))?;
        RigidBodyState::new(pose, p_world, l_body)
            .map_err(|e| TableContactError::RigidBody(e.to_string()))
    }
}

fn box_corners(card: &TableObjectCard) -> [[f64; 3]; 8] {
    let hx = 0.5 * card.dimensions_m[0];
    let hy = 0.5 * card.dimensions_m[1];
    let hz = 0.5 * card.dimensions_m[2];
    [
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [-hx, hy, -hz],
        [hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [-hx, hy, hz],
        [hx, hy, hz],
    ]
}

// ============================================================================
// Component 1: TableObstacleContactComponent (exact 6-DOF variational contact)
// ============================================================================

/// State owned by [`TableObstacleContactComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct TableContactState {
    /// Shadow world object center position [m].
    pub pos_world_m: [f64; 3],
    /// Shadow object orientation.
    pub orientation: UnitQuaternion,
    /// Diagnostic: total upward table normal reaction [N].
    pub table_normal_n: f64,
    /// Diagnostic: total horizontal table friction magnitude [N].
    pub table_friction_n: f64,
    /// Diagnostic: peak obstacle contact force magnitude [N].
    pub peak_obstacle_force_n: f64,
    /// Diagnostic: true if any obstacle box was contacted on the last step.
    pub obstacle_in_contact: bool,
}

impl TableContactState {
    /// Construct initial table contact state aligned with `card`.
    #[must_use]
    pub fn initial(card: &TableObjectCard) -> Self {
        Self {
            pos_world_m: card.initial_pos_m,
            orientation: UnitQuaternion::IDENTITY,
            table_normal_n: 0.0,
            table_friction_n: 0.0,
            peak_obstacle_force_n: 0.0,
            obstacle_in_contact: false,
        }
    }

    /// Stored elastic contact potential across table plane and keep-out obstacle walls [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &TableObjectCard) -> f64 {
        let mut u = 0.0;
        let k = card.table_stiffness_n_per_m;
        for r_body in box_corners(card) {
            let rw = from_vec3(self.orientation.rotate_body_to_world(to_vec3(r_body)));
            let p_w = v3_add(self.pos_world_m, rw);
            let pen_table = card.table_height_m - p_w[2];
            if pen_table > 0.0 {
                u += 0.5 * k * pen_table * pen_table;
            }
        }
        // Keep-out obstacle 3-D AABB contact (horizontal radius r_obj, vertical clearance 0.5*dim[2])
        let r_obj = 0.5 * card.dimensions_m[0].max(card.dimensions_m[1]);
        let extra_z = (0.5 * card.dimensions_m[2] - r_obj).max(0.0);
        for obs in &card.obstacles {
            let min_x = obs.center_m[0] - obs.half_extents_m[0];
            let max_x = obs.center_m[0] + obs.half_extents_m[0];
            let min_y = obs.center_m[1] - obs.half_extents_m[1];
            let max_y = obs.center_m[1] + obs.half_extents_m[1];
            let min_z = obs.center_m[2] - obs.half_extents_m[2] - extra_z;
            let max_z = obs.center_m[2] + obs.half_extents_m[2] + extra_z;
            let sx = self.pos_world_m[0] - self.pos_world_m[0].clamp(min_x, max_x);
            let sy = self.pos_world_m[1] - self.pos_world_m[1].clamp(min_y, max_y);
            let sz = self.pos_world_m[2] - self.pos_world_m[2].clamp(min_z, max_z);
            let d = (sx * sx + sy * sy + sz * sz).sqrt();
            let pen = (r_obj - d).max(0.0);
            if pen > 0.0 {
                u += 0.5 * k * pen * pen;
            }
        }
        u
    }
}

/// Exact geometric variational 6-DOF unilateral table & obstacle contact with Coulomb friction.
#[derive(Debug, Clone)]
pub struct TableObstacleContactComponent {
    card: TableObjectCard,
    ports: [PortSpec; 3],
}

impl TableObstacleContactComponent {
    /// Construct the table & obstacle contact component from `card`.
    #[must_use]
    pub fn new(card: TableObjectCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("object_force"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("table.object_force"),
            PortSpec::power(
                sid("object_torque"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("table.object_torque"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("table.heat"),
        ];
        Self { card, ports }
    }
}

impl Component for TableObstacleContactComponent {
    type State = TableContactState;
    type Error = TableContactError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(state.stored_energy_j(&self.card))
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let v_mid = [-inputs[0], -inputs[1], -inputs[2]];
        let omega_mid = [-inputs[3], -inputs[4], -inputs[5]];
        let t_amb_k = inputs[6];
        if !(t_amb_k > 0.0) {
            return Err(TableContactError::InvalidTemperature(t_amb_k));
        }

        let x0 = old.pos_world_m;
        let x1 = v3_add(x0, v3_scale(v_mid, dt_s));
        let q0 = old.orientation;
        let dtheta = v3_scale(omega_mid, dt_s);
        let q1 = q0
            .right_exp(to_vec3(dtheta))
            .map_err(|e| TableContactError::RigidBody(e.to_string()))?;
        let scale_rot = exp_midpoint_rot_scale(v3_norm(dtheta));

        let r_bar_mul = |u: [f64; 3]| -> [f64; 3] {
            let a = from_vec3(q0.rotate_body_to_world(to_vec3(u)));
            let b = from_vec3(q1.rotate_body_to_world(to_vec3(u)));
            v3_scale(v3_add(a, b), 0.5)
        };
        let r_bar_t_mul = |w: [f64; 3]| -> [f64; 3] {
            let a = from_vec3(q0.rotate_world_to_body(to_vec3(w)));
            let b = from_vec3(q1.rotate_world_to_body(to_vec3(w)));
            v3_scale(v3_add(a, b), 0.5)
        };

        let mut f_el = [0.0_f64; 3];
        let mut tau_el = [0.0_f64; 3];
        let mut f_diss = [0.0_f64; 3];
        let mut tau_diss = [0.0_f64; 3];
        let mut u0 = 0.0_f64;
        let mut u1 = 0.0_f64;
        let mut table_normal_total = 0.0_f64;
        let mut table_fric_total = 0.0_f64;
        let mut obs_force_mag = 0.0_f64;
        let mut obs_contact = false;

        let k = self.card.table_stiffness_n_per_m;
        let c = self.card.table_damping_n_s_per_m;
        let mu = self.card.table_mu;
        let v_reg = self.card.friction_v_reg_mps;

        // 1. 8 object box corners against horizontal table plane z = table_height_m (+Z up)
        for r_body in box_corners(&self.card) {
            let rw0 = from_vec3(q0.rotate_body_to_world(to_vec3(r_body)));
            let rw1 = from_vec3(q1.rotate_body_to_world(to_vec3(r_body)));
            let p0 = self.card.table_height_m - (x0[2] + rw0[2]);
            let p1 = self.card.table_height_m - (x1[2] + rw1[2]);
            if p0 > 0.0 {
                u0 += 0.5 * k * p0 * p0;
            }
            if p1 > 0.0 {
                u1 += 0.5 * k * p1 * p1;
            }
            if p0 <= 0.0 && p1 <= 0.0 {
                continue;
            }
            let f_el_n = unilateral_quadratic_secant(k, p0, p1);
            let f_n_w = [0.0, 0.0, f_el_n];
            let tau_n_b = v3_scale(v3_cross(r_body, r_bar_t_mul(f_n_w)), scale_rot);
            f_el = v3_add(f_el, f_n_w);
            tau_el = v3_add(tau_el, tau_n_b);

            let pen_pos = 0.5 * (p0.max(0.0) + p1.max(0.0));
            if pen_pos > 0.0 {
                let s_ramp = pen_pos / (pen_pos + DAMP_SMOOTH_M);
                let v_pt = v3_add(
                    v_mid,
                    r_bar_mul(v3_scale(v3_cross(omega_mid, r_body), scale_rot)),
                );
                // Non-adhesive normal damping (opposes v_pt[2], never pulls down below 0 total normal)
                let f_z_damp_raw = -c * s_ramp * v_pt[2];
                let f_z_damp = f_z_damp_raw.max(-f_el_n);
                let n_comp = (f_el_n + f_z_damp).max(0.0);
                table_normal_total += n_comp;

                let vt = (v_pt[0] * v_pt[0] + v_pt[1] * v_pt[1]).sqrt();
                let coeff = mu * n_comp * tanh_over_x(vt / v_reg) / v_reg;
                let fx_f = -coeff * v_pt[0];
                let fy_f = -coeff * v_pt[1];
                table_fric_total += (fx_f * fx_f + fy_f * fy_f).sqrt();

                let f_d_w = [fx_f, fy_f, f_z_damp];
                let tau_d_b = v3_scale(v3_cross(r_body, r_bar_t_mul(f_d_w)), scale_rot);
                f_diss = v3_add(f_diss, f_d_w);
                tau_diss = v3_add(tau_diss, tau_d_b);
            }
        }

        // 2. Keep-out obstacle boxes (exact 3-D cancellation-free chain-rule discrete gradient)
        let r_obj = 0.5 * self.card.dimensions_m[0].max(self.card.dimensions_m[1]);
        let extra_z = (0.5 * self.card.dimensions_m[2] - r_obj).max(0.0);
        for obs in &self.card.obstacles {
            let min_x = obs.center_m[0] - obs.half_extents_m[0];
            let max_x = obs.center_m[0] + obs.half_extents_m[0];
            let min_y = obs.center_m[1] - obs.half_extents_m[1];
            let max_y = obs.center_m[1] + obs.half_extents_m[1];
            let min_z = obs.center_m[2] - obs.half_extents_m[2] - extra_z;
            let max_z = obs.center_m[2] + obs.half_extents_m[2] + extra_z;
            let sx0 = x0[0] - x0[0].clamp(min_x, max_x);
            let sy0 = x0[1] - x0[1].clamp(min_y, max_y);
            let sz0 = x0[2] - x0[2].clamp(min_z, max_z);
            let d0 = (sx0 * sx0 + sy0 * sy0 + sz0 * sz0).sqrt();
            let sx1 = x1[0] - x1[0].clamp(min_x, max_x);
            let sy1 = x1[1] - x1[1].clamp(min_y, max_y);
            let sz1 = x1[2] - x1[2].clamp(min_z, max_z);
            let d1 = (sx1 * sx1 + sy1 * sy1 + sz1 * sz1).sqrt();
            let p0 = r_obj - d0;
            let p1 = r_obj - d1;
            if p0 > 0.0 {
                u0 += 0.5 * k * p0 * p0;
            }
            if p1 > 0.0 {
                u1 += 0.5 * k * p1 * p1;
            }
            if p0 <= 0.0 && p1 <= 0.0 {
                continue;
            }
            obs_contact = true;
            if !(d0 > 1.0e-12 && d1 > 1.0e-12) {
                return Err(TableContactError::RigidBody(
                    "object center penetrated inside keep-out obstacle interior".to_string(),
                ));
            }
            let f_el_1d = unilateral_quadratic_secant(k, p0, p1);
            let sec_r = unilateral_quadratic_secant(1.0, x0[0] - max_x, x1[0] - max_x);
            let sec_l = unilateral_quadratic_secant(1.0, min_x - x0[0], min_x - x1[0]);
            let g_x = 2.0 * (sec_r - sec_l);
            let sec_t = unilateral_quadratic_secant(1.0, x0[1] - max_y, x1[1] - max_y);
            let sec_b = unilateral_quadratic_secant(1.0, min_y - x0[1], min_y - x1[1]);
            let g_y = 2.0 * (sec_t - sec_b);
            let sec_hi = unilateral_quadratic_secant(1.0, x0[2] - max_z, x1[2] - max_z);
            let sec_lo = unilateral_quadratic_secant(1.0, min_z - x0[2], min_z - x1[2]);
            let g_z = 2.0 * (sec_hi - sec_lo);
            let inv_d = 1.0 / (d0 + d1);
            let fx_o = f_el_1d * g_x * inv_d;
            let fy_o = f_el_1d * g_y * inv_d;
            let fz_o = f_el_1d * g_z * inv_d;
            f_el[0] += fx_o;
            f_el[1] += fy_o;
            f_el[2] += fz_o;

            let xm = 0.5 * (x0[0] + x1[0]);
            let ym = 0.5 * (x0[1] + x1[1]);
            let zm = 0.5 * (x0[2] + x1[2]);
            let sxm = xm - xm.clamp(min_x, max_x);
            let sym = ym - ym.clamp(min_y, max_y);
            let szm = zm - zm.clamp(min_z, max_z);
            let dm = (sxm * sxm + sym * sym + szm * szm).sqrt();
            let pen_pos = 0.5 * (p0.max(0.0) + p1.max(0.0));
            if pen_pos > 0.0 && dm > 1.0e-12 {
                let nx = sxm / dm;
                let ny = sym / dm;
                let nz_c = szm / dm;
                let s_ramp = pen_pos / (pen_pos + DAMP_SMOOTH_M);
                let vn = v_mid[0] * nx + v_mid[1] * ny + v_mid[2] * nz_c;
                let f_el_n = fx_o * nx + fy_o * ny + fz_o * nz_c;
                let f_dn = if vn < 0.0 {
                    -c * s_ramp * vn
                } else {
                    (-c * s_ramp * vn).max(-f_el_n.max(0.0))
                };
                let n_comp_o = (f_el_n + f_dn).max(0.0);
                // Strictly passive regularized tangential Coulomb friction along obstacle wall
                let vt_x = v_mid[0] - vn * nx;
                let vt_y = v_mid[1] - vn * ny;
                let vt_z = v_mid[2] - vn * nz_c;
                let vt_o = (vt_x * vt_x + vt_y * vt_y + vt_z * vt_z).sqrt();
                let coeff_o = mu * n_comp_o * tanh_over_x(vt_o / v_reg) / v_reg;
                let fdx = f_dn * nx - coeff_o * vt_x;
                let fdy = f_dn * ny - coeff_o * vt_y;
                let fdz = f_dn * nz_c - coeff_o * vt_z;
                f_diss[0] += fdx;
                f_diss[1] += fdy;
                f_diss[2] += fdz;
                let f_tot_o = v3_norm([fx_o + fdx, fy_o + fdy, fz_o + fdz]);
                obs_force_mag = obs_force_mag.max(f_tot_o);
            }
        }

        let f_tot = v3_add(f_el, f_diss);
        let tau_tot = v3_add(tau_el, tau_diss);
        let p_diss_raw = -(v3_dot(f_diss, v_mid) + v3_dot(tau_diss, omega_mid));
        let diss_scale = v3_norm(f_diss) * v3_norm(v_mid) + v3_norm(tau_diss) * v3_norm(omega_mid) + 1.0;
        if p_diss_raw < -1.0e-9 * diss_scale {
            return Err(TableContactError::SecondLawViolation { power_w: p_diss_raw });
        }
        let p_diss = p_diss_raw.max(0.0);
        let dissipated_j = p_diss * dt_s;

        outputs[0..3].copy_from_slice(&f_tot);
        outputs[3..6].copy_from_slice(&tau_tot);
        outputs[6] = -p_diss;

        *new = TableContactState {
            pos_world_m: x1,
            orientation: q1,
            table_normal_n: table_normal_total,
            table_friction_n: table_fric_total,
            peak_obstacle_force_n: old.peak_obstacle_force_n.max(obs_force_mag),
            obstacle_in_contact: obs_contact,
        };

        let stored_change_j = u1 - u0;
        let scale_j = u0
            + u1
            + dissipated_j
            + (v3_norm(f_tot) * v3_norm(v_mid) * dt_s)
            + (v3_norm(tau_tot) * v3_norm(omega_mid) * dt_s)
            + 1.0;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / t_amb_k,
            energy_tolerance_j: 512.0 * f64::EPSILON * scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

// ============================================================================
// Component 2: SignalPusherComponent (controller on SignalIn only)
// ============================================================================

/// Stateless external pusher actuator receiving force commands strictly on `SignalIn`
/// and billing mechanical push power explicitly across an actuator power boundary.
#[derive(Debug, Clone)]
pub struct SignalPusherComponent {
    ports: [PortSpec; 3],
}

impl Default for SignalPusherComponent {
    fn default() -> Self {
        Self::new()
    }
}

impl SignalPusherComponent {
    /// Construct the signal-controlled external force actuator component.
    #[must_use]
    pub fn new() -> Self {
        let ports = [
            PortSpec::power(
                sid("object_force"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("pusher.object_force"),
            PortSpec::power(
                sid("actuator_supply"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("pusher.actuator_supply"),
            PortSpec::signal_in(sid("command_force_n"), nz(3)),
        ];
        Self { ports }
    }
}

impl Component for SignalPusherComponent {
    type State = ();
    type Error = TableContactError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn propose(
        &self,
        _old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        // Inputs: [0..3] -v_mid_world, [3] actuator_supply flow (1.0), [4..7] command_force_n
        let v_mid = [-inputs[0], -inputs[1], -inputs[2]];
        let supply_flow = inputs[3];
        let f_cmd = [inputs[4], inputs[5], inputs[6]];
        // Scale applied force by supply_flow so port power closes identically for ANY probe input:
        //   P_object  = (supply_flow * f_cmd) · (-v_mid)
        //   P_supply  = (f_cmd · v_mid) * supply_flow
        //   P_object + P_supply == 0 identically!
        let f_applied = v3_scale(f_cmd, supply_flow);
        let p_unit = v3_dot(f_cmd, v_mid);

        outputs[0..3].copy_from_slice(&f_applied);
        outputs[3] = p_unit;
        *new = ();

        let scale_j = (v3_norm(f_applied) * v3_norm(v_mid) * dt_s) + 1.0;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 256.0 * f64::EPSILON * scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

// ============================================================================
// Sealed TableManipulationSystem wrapper
// ============================================================================

/// Live physical snapshot of the 6-DOF table-object manipulation system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TableObjectSnapshot {
    /// Simulation time [s].
    pub time_s: f64,
    /// Accepted `fs_system::System` steps.
    pub steps: u64,
    /// World object center position [m].
    pub pos_world_m: [f64; 3],
    /// World object center velocity [m/s].
    pub vel_world_mps: [f64; 3],
    /// Body angular velocity [rad/s].
    pub omega_body_rad_s: [f64; 3],
    /// Upward table normal force [N].
    pub table_normal_n: f64,
    /// Horizontal table Coulomb friction magnitude [N].
    pub table_friction_n: f64,
    /// Peak obstacle box contact force recorded [N].
    pub peak_obstacle_force_n: f64,
    /// Object mechanical energy `KE + PE` [J].
    pub object_energy_j: f64,
    /// Cumulative heat dissipated by table Coulomb friction & impact damping [J].
    pub table_friction_heat_j: f64,
    /// First-Law cumulative energy residual from `fs_system::Ledger` [J].
    pub ledger_energy_residual_j: f64,
    /// Second-Law cumulative entropy generated [J/K].
    pub ledger_entropy_generated_j_per_k: f64,
}

/// Sealed 6-DOF table-object manipulation system on `fs_system::System`.
pub struct TableManipulationSystem {
    mass_props: MassProperties,
    system: System,
    push_cmd_n: Rc<RefCell<[f64; 3]>>,
    n_body: NodeId,
    n_contact: NodeId,
    pool: ArenaPool,
    gate: CancelGate,
    step_seq: u64,
}

impl TableManipulationSystem {
    /// Construct and seal a 6-DOF table-object manipulation system on `fs_system::System`.
    ///
    /// # Errors
    /// Returns [`TableContactError`] if `card` fails validation.
    pub fn new(card: TableObjectCard) -> Result<Self, TableContactError> {
        card.validate()?;
        let mass_props = card.mass_properties()?;
        let gravity = Gravity::new(Vec3::new(0.0, 0.0, GRAVITY_Z_MPS2))
            .map_err(|e| TableContactError::RigidBody(e.to_string()))?;
        let rigid_body = RigidBody::new(RigidBodyIntegrator::new(gravity), mass_props)
            .map_err(|e| TableContactError::RigidBody(e.to_string()))?;
        let init_body = card.initial_body_state()?;
        let init_contact = TableContactState::initial(&card);
        let push_cmd_n = Rc::new(RefCell::new([0.0_f64; 3]));

        let mut b = SystemBuilder::new();
        let n_body = b
            .add("object_body", rigid_body, init_body)
            .expect("add object_body");
        let n_contact = b
            .add(
                "table_obstacle_contact",
                TableObstacleContactComponent::new(card.clone()),
                init_contact,
            )
            .expect("add table_obstacle_contact");
        let n_pusher = b
            .add("signal_pusher", SignalPusherComponent::new(), ())
            .expect("add signal_pusher");

        let p_body_f = b.port(n_body, "force").expect("body.force");
        let p_body_t = b.port(n_body, "torque").expect("body.torque");
        let p_cnt_f = b.port(n_contact, "object_force").expect("cnt.force");
        let p_cnt_t = b.port(n_contact, "object_torque").expect("cnt.torque");
        let p_cnt_h = b.port(n_contact, "heat").expect("cnt.heat");
        let p_push_f = b.port(n_pusher, "object_force").expect("push.force");
        let p_push_sup = b.port(n_pusher, "actuator_supply").expect("push.supply");
        let p_push_cmd = b.port(n_pusher, "command_force_n").expect("push.cmd");

        b.common_flow(p_body_f, &[p_cnt_f, p_push_f])
            .expect("common_flow object.force");
        b.common_flow(p_body_t, &[p_cnt_t])
            .expect("common_flow object.torque");

        let t_amb = card.ambient_temp_k;
        b.heat_route(
            p_cnt_h,
            &[],
            Some(heat_sink("table_ambient", t_amb).expect("table_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route table_ambient");

        b.boundary(p_push_sup, Box::new(|_t0, _dt, out| out[0] = 1.0))
            .expect("boundary pusher.supply");
        {
            let cmd = Rc::clone(&push_cmd_n);
            b.boundary(
                p_push_cmd,
                Box::new(move |_t0, _dt, out| {
                    let f = *cmd.borrow();
                    out[0] = f[0];
                    out[1] = f[1];
                    out[2] = f[2];
                }),
            )
            .expect("boundary pusher.command_force_n");
        }

        let mut system = b.seal().expect("seal TableManipulationSystem");
        let mut cfg = SolveConfig::default();
        cfg.max_iterations = 32;
        cfg.relative_tolerance = 1.0e-10;
        cfg.absolute_tolerance = 1.0e-11;
        system.set_config(cfg);

        Ok(Self {
            mass_props,
            system,
            push_cmd_n,
            n_body,
            n_contact,
            pool: ArenaPool::new(ArenaConfig::default()),
            gate: CancelGate::new_clock_free(),
            step_seq: 0,
        })
    }

    /// Set the signal-port push force command [N] for subsequent steps.
    pub fn set_push_force_n(&mut self, force_world_n: [f64; 3]) {
        *self.push_cmd_n.borrow_mut() = force_world_n;
    }

    /// Cumulative `fs_system::Ledger`.
    #[must_use]
    pub fn ledger(&self) -> &Ledger {
        self.system.ledger()
    }

    /// Advance the coupled 6-DOF table-object system by one step `dt_s`.
    ///
    /// # Errors
    /// Returns [`TableContactError`] on invalid `dt_s` or solver failure.
    pub fn step(&mut self, dt_s: f64) -> Result<StepReport, TableContactError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(TableContactError::InvalidDt(dt_s));
        }
        self.step_seq += 1;
        let seq = self.step_seq;
        let gate = &self.gate;
        let system = &mut self.system;
        let res = self.pool.scope(|arena| {
            let key = StreamKey {
                seed: 2026_11_24,
                kernel_id: 0x5442_4C45, // "TBLE"
                tile: 0,
                iteration: seq,
            };
            let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            system.step(dt_s, &cx)
        });
        res.map_err(|e: SystemError| TableContactError::SystemStep(format!("{e:?}")))
    }

    /// Capture live telemetry snapshot from the accepted `fs_system::System` state & `Ledger`.
    #[must_use]
    pub fn snapshot(&self) -> TableObjectSnapshot {
        let body = self
            .system
            .state::<RigidBodyState>(self.n_body)
            .expect("object_body state");
        let cnt = self
            .system
            .state::<TableContactState>(self.n_contact)
            .expect("table_obstacle_contact state");
        let pos = from_vec3(body.pose().position_world());
        let vel = from_vec3(
            body.center_of_mass_velocity_world(self.mass_props)
                .unwrap_or(Vec3::ZERO),
        );
        let omega = from_vec3(
            self.mass_props
                .angular_velocity_body(body.angular_momentum_body()),
        );
        let gravity = Gravity::new(Vec3::new(0.0, 0.0, GRAVITY_Z_MPS2)).expect("gravity");
        let object_energy_j = RigidBodyIntegrator::new(gravity)
            .diagnostics(*body, self.mass_props)
            .map_or(0.0, |d| d.mechanical_energy);
        let ledger = self.system.ledger();
        let table_friction_heat_j = ledger
            .sinks
            .iter()
            .find(|s| s.name == "table_ambient")
            .map_or(0.0, |s| s.heat_j.value());

        TableObjectSnapshot {
            time_s: self.system.time_s(),
            steps: ledger.steps,
            pos_world_m: pos,
            vel_world_mps: vel,
            omega_body_rad_s: omega,
            table_normal_n: cnt.table_normal_n,
            table_friction_n: cnt.table_friction_n,
            peak_obstacle_force_n: cnt.peak_obstacle_force_n,
            object_energy_j,
            table_friction_heat_j,
            ledger_energy_residual_j: ledger.energy_residual_j(),
            ledger_entropy_generated_j_per_k: ledger.entropy_generated_j_per_k(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ports::component::conformance::{Case, Observed, check_component};

    fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let key = StreamKey {
                seed: 42,
                kernel_id: 9,
                tile: 0,
                iteration: 1,
            };
            let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx)
        })
    }

    #[test]
    fn table_contact_and_signal_pusher_pass_fs_ports_conformance() {
        let gate = CancelGate::new_clock_free();
        let card = TableObjectCard::kitchen_mug_on_counter(0.8, 0.35);
        let dt = 1.0 / 240.0;

        let cnt_comp = TableObstacleContactComponent::new(card.clone());
        let cnt_state = TableContactState::initial(&card);
        let mut cnt_stale = cnt_state.clone();
        cnt_stale.pos_world_m[0] = 0.5;
        let cnt_inputs = [-0.8, 0.2, 0.01, -0.3, 0.1, -0.2, card.ambient_temp_k];
        let obs = with_cx(&gate, |cx| {
            check_component(
                &cnt_comp,
                &Case {
                    state: &cnt_state,
                    stale: &cnt_stale,
                    dt_s: dt,
                    inputs: &cnt_inputs,
                },
                cx,
            )
        })
        .expect("TableObstacleContactComponent must conform");
        assert!(matches!(obs, Observed::Stepped { .. }));

        let push_comp = SignalPusherComponent::new();
        let push_inputs = [-0.6, 0.1, 0.0, 1.0, 2.5, -0.5, 0.0];
        let push_obs = with_cx(&gate, |cx| {
            check_component(
                &push_comp,
                &Case {
                    state: &(),
                    stale: &(),
                    dt_s: dt,
                    inputs: &push_inputs,
                },
                cx,
            )
        })
        .expect("SignalPusherComponent must conform");
        assert!(matches!(push_obs, Observed::Stepped { .. }));
    }

    #[test]
    fn object_pushed_across_table_stops_by_friction_work_equal_to_kinetic_energy() {
        // Bead frankensim-rc-1109-root-3gc12.13.3 Emergence Test:
        // "Arm: an object pushed across the table stops by friction work equal to its kinetic energy."
        let mu = 0.35;
        let card = TableObjectCard::kitchen_mug_on_counter(0.0, mu);
        let mut sim = TableManipulationSystem::new(card.clone()).expect("build table system");
        let dt = 1.0 / 240.0;

        // Phase 1 (0.15 s): Signal-port arm push accelerates the mug across the kitchen counter
        sim.set_push_force_n([4.5, 0.0, 0.0]);
        for _ in 0..36 {
            sim.step(dt).expect("push step");
        }
        let s_release = sim.snapshot();
        let v_release = s_release.vel_world_mps[0];
        assert!(
            v_release > 0.6,
            "signal push must accelerate mug across table, got v={v_release:.3} m/s"
        );
        let ke_release = 0.5 * card.mass_kg * v_release * v_release;
        let heat_at_release = s_release.table_friction_heat_j;
        let x_release = s_release.pos_world_m[0];

        // Phase 2 (0.85 s): Arm releases (0 N command); mug coasts to rest strictly under Coulomb table friction
        sim.set_push_force_n([0.0, 0.0, 0.0]);
        for _ in 0..204 {
            sim.step(dt).expect("coast step");
        }
        let s_stop = sim.snapshot();
        assert!(
            s_stop.vel_world_mps[0].abs() < 0.005,
            "mug must stop completely under table Coulomb friction, got v={:.5} m/s",
            s_stop.vel_world_mps[0]
        );

        // Analytic Coulomb stopping distance from release: d_stop = v_release^2 / (2 * mu * g)
        let d_measured = s_stop.pos_world_m[0] - x_release;
        let d_analytic = (v_release * v_release) / (2.0 * mu * (-GRAVITY_Z_MPS2));
        let rel_dist_err = (d_measured - d_analytic).abs() / d_analytic;
        assert!(
            rel_dist_err < 0.03,
            "stopping distance {d_measured:.4} m must match analytic v^2/(2*mu*g)={d_analytic:.4} m (err={:.2}%)",
            100.0 * rel_dist_err
        );

        // Friction work dissipated after release must equal kinetic energy at release!
        let friction_heat_after_release = s_stop.table_friction_heat_j - heat_at_release;
        let rel_energy_err = (friction_heat_after_release - ke_release).abs() / ke_release;
        assert!(
            rel_energy_err < 0.02,
            "table friction heat {friction_heat_after_release:.5} J must equal release KE {ke_release:.5} J (err={:.2}%)",
            100.0 * rel_energy_err
        );
        assert!(
            s_stop.ledger_energy_residual_j.abs() < 1.0e-8,
            "First-Law Ledger residual must be < 1e-8 J, got {:.3e} J",
            s_stop.ledger_energy_residual_j
        );
        assert!(
            s_stop.ledger_entropy_generated_j_per_k > 0.0,
            "Second-Law entropy generation must be positive"
        );
    }

    #[test]
    fn object_sliding_into_keepout_obstacle_exerts_force_rebounds_and_closes_ledger() {
        // Proves obstacle contact exerts physical normal force without backtrack or termination.
        let mut card = TableObjectCard::kitchen_mug_on_counter(1.0, 0.15);
        card.obstacles.push(TableObstacleWall {
            center_m: [0.30, 0.0, 0.10],
            half_extents_m: [0.05, 0.25, 0.10],
        });
        let mut sim = TableManipulationSystem::new(card).expect("build obstacle system");
        let dt = 1.0 / 240.0;
        let mut max_x = 0.0_f64;
        for _ in 0..160 {
            sim.step(dt).expect("obstacle impact step must converge");
            max_x = max_x.max(sim.snapshot().pos_world_m[0]);
        }
        let s_end = sim.snapshot();
        assert!(
            s_end.peak_obstacle_force_n > 20.0,
            "keep-out obstacle must exert real contact force, got {:.2} N",
            s_end.peak_obstacle_force_n
        );
        assert!(
            max_x < 0.22,
            "object must not penetrate past obstacle face x=0.25-0.0425=0.2075 m, got max_x={max_x:.4} m"
        );
        assert!(
            s_end.ledger_energy_residual_j.abs() < 1.0e-8,
            "obstacle impact must close First-Law Ledger: {:.3e} J",
            s_end.ledger_energy_residual_j
        );
    }
}
