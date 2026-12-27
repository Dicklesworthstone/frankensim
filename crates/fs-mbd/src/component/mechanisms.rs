//! Rotational mechanism elements behind the frozen `fs-ports::Component` v1
//! contract (bead `frankensim-rc-1109-root-3gc12.10.3`).
//!
//! Moves gear-mesh compliance, finite-gap backlash, and finite-capacity dry
//! shaft clutch physics out of `fs-time`'s rotor-bank integrators
//! (`lie::gyrostat::rotors::{geared, backlash, clutch}`) into Layer `L3`
//! `fs-mbd` as zero-allocation, composable multi-domain Components:
//!
//! - [`CompliantGearMesh`]: reciprocal signed-ratio rotational gear pair with
//!   elastic mesh stiffness and viscous mesh damping (`Class::ExactLinear`).
//! - [`BacklashMesh`]: reciprocal finite-gap tooth compliance with asymmetric
//!   positive/negative flank stiffness and compression-only flank dashpots
//!   (elastic unloading with zero tooth attraction, exact discrete-gradient
//!   energy closure even across deadband-to-flank impact crossings).
//! - [`DryClutch`]: stateless finite-capacity dry shaft friction clutch with
//!   externally modulated clamping torque (`SignalIn`) and smooth `det::tanh`
//!   Coulomb slip law routing exact slip dissipation to a thermal port.
//!
//! Every Component here implements `Component`, exact analytical `PortTangent`
//! (`jvp` + `vjp`), `StateIdentityCharterV2` snapshot serialization, zero warm
//! heap allocations, and `fs_math::det` transcendentals.

use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};

use super::PortBuildError;

const GEAR_MESH_TAG: u64 = 0x4653_4D42_4447_4541; // "FSMBDGEA"
const BACKLASH_MESH_TAG: u64 = 0x4653_4D42_4442_4B4C; // "FSMBDBKL"
const DRY_CLUTCH_TAG: u64 = 0x4653_4D42_4443_4C54; // "FSMBDCLT"
const TOOTH_GEAR_MESH_TAG: u64 = 0x4653_4D42_4454_474D; // "FSMBDTGM"
const SMALL_DX_RAD: f64 = 1.0e-14;
const SMALL_DTHETA_RAD: f64 = 1.0e-9;

/// Number of gear-mesh frequency harmonics represented in [`ToothGearMesh`].
pub const TOOTH_MESH_HARMONICS: usize = 6;

/// Typed refusal from rotational mechanism Component construction or stepping.
#[derive(Debug, Clone, PartialEq)]
pub enum MechanismError {
    /// Invalid geometry, ratio, stiffness, damping, gap, or step dimension.
    Invalid(&'static str),
    /// Non-finite state or port value.
    NonFinite,
    /// Heat-port temperature must be strictly positive and finite [K].
    TemperatureOutOfDomain(f64),
    /// Cancellation requested through `Cx`.
    Cancelled,
    /// Fixed port declaration refused by `fs-ports`.
    Port(PortBuildError),
}

impl core::fmt::Display for MechanismError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "invalid mechanism parameter or input: {msg}"),
            Self::NonFinite => f.write_str("non-finite mechanism state or port value"),
            Self::TemperatureOutOfDomain(t) => {
                write!(f, "mechanism heat-port temperature out of domain: {t} K")
            }
            Self::Cancelled => f.write_str("mechanism component cancelled"),
            Self::Port(err) => write!(f, "mechanism port build error: {err}"),
        }
    }
}

impl std::error::Error for MechanismError {}

impl From<PortBuildError> for MechanismError {
    fn from(value: PortBuildError) -> Self {
        Self::Port(value)
    }
}

fn shaft_port(name: &str) -> Result<PortSpec, MechanismError> {
    let id = StableId::new(name).map_err(PortBuildError::Identifier)?;
    PortSpec::power(
        id,
        PortKind::RotationalTorqueAngularVelocity,
        PortRole::FlowIn,
        NonZeroUsize::MIN,
    )
    .map_err(|e| MechanismError::Port(PortBuildError::Port(e)))
}

fn heat_port(name: &str) -> Result<PortSpec, MechanismError> {
    let id = StableId::new(name).map_err(PortBuildError::Identifier)?;
    PortSpec::heat(id, PortRole::EffortIn)
        .map_err(|e| MechanismError::Port(PortBuildError::Port(e)))
}

fn signal_in_port(name: &str) -> Result<PortSpec, MechanismError> {
    let id = StableId::new(name).map_err(PortBuildError::Identifier)?;
    Ok(PortSpec::signal_in(id, NonZeroUsize::MIN))
}

fn check_heat_temp(t_k: f64) -> Result<f64, MechanismError> {
    if t_k.is_finite() && t_k > 0.0 {
        Ok(t_k)
    } else {
        Err(MechanismError::TemperatureOutOfDomain(t_k))
    }
}

// ============================================================================
// 1. CompliantGearMesh
// ============================================================================

/// Accepted relative-twist state of [`CompliantGearMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GearMeshState {
    /// Relative mesh twist `theta_a - ratio * theta_b` [rad].
    pub twist_rad: f64,
}

/// Reciprocal signed-ratio elastic/damped rotational gear mesh (`Component` v1).
///
/// Ports (all scalar, width 1):
/// - `shaft_a`: `RotationalTorqueAngularVelocity`, `FlowIn` (input `omega_a`
///   [rad/s], output `tau_a` [N m] applied to component by shaft A).
/// - `shaft_b`: `RotationalTorqueAngularVelocity`, `FlowIn` (input `omega_b`
///   [rad/s], output `tau_b = -ratio * tau_a` [N m] applied by shaft B).
/// - `heat`: thermal `EffortIn` (input sink temperature `T` [K], output
///   `-dissipated / dt` [W]).
///
/// Conservation identity:
/// `tau_a * omega_a + tau_b * omega_b = tau_mesh * (omega_a - ratio * omega_b)`
/// closes stored elastic strain energy `0.5 * k * twist^2` plus non-negative
/// viscous mesh dissipation to machine precision (`numerical_loss_j = 0.0`).
#[derive(Debug, Clone)]
pub struct CompliantGearMesh {
    ratio: f64,
    stiffness_nm_per_rad: f64,
    damping_nms_per_rad: f64,
    ports: [PortSpec; 3],
}

impl CompliantGearMesh {
    /// Construct a validated reciprocal compliant gear mesh.
    ///
    /// # Errors
    /// Refuses non-finite or zero `ratio`, non-positive `stiffness_nm_per_rad`,
    /// or negative/non-finite `damping_nms_per_rad`.
    pub fn new(
        ratio: f64,
        stiffness_nm_per_rad: f64,
        damping_nms_per_rad: f64,
    ) -> Result<Self, MechanismError> {
        if !(ratio.is_finite() && ratio != 0.0) {
            return Err(MechanismError::Invalid("gear ratio must be finite and nonzero"));
        }
        if !(stiffness_nm_per_rad.is_finite() && stiffness_nm_per_rad > 0.0) {
            return Err(MechanismError::Invalid("gear mesh stiffness must be positive and finite"));
        }
        if !(damping_nms_per_rad.is_finite() && damping_nms_per_rad >= 0.0) {
            return Err(MechanismError::Invalid(
                "gear mesh damping must be non-negative and finite",
            ));
        }
        Ok(Self {
            ratio,
            stiffness_nm_per_rad,
            damping_nms_per_rad,
            ports: [shaft_port("shaft_a")?, shaft_port("shaft_b")?, heat_port("heat")?],
        })
    }

    /// Signed gear ratio (`omega_a - ratio * omega_b` is the mesh slip rate).
    #[must_use]
    pub const fn ratio(&self) -> f64 {
        self.ratio
    }

    /// Torsional mesh stiffness [N m / rad].
    #[must_use]
    pub const fn stiffness_nm_per_rad(&self) -> f64 {
        self.stiffness_nm_per_rad
    }

    /// Viscous mesh damping [N m s / rad].
    #[must_use]
    pub const fn damping_nms_per_rad(&self) -> f64 {
        self.damping_nms_per_rad
    }
}

impl Component for CompliantGearMesh {
    type State = GearMeshState;
    type Error = MechanismError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-mbd::component::mechanisms::CompliantGearMesh",
        state_family: "compliant-gear-mesh-v1",
        schema_grammar: "one finite f64 relative twist angle [rad]",
        codec_grammar: "2 u64 words: codec tag + twist_rad bits",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        if self.damping_nms_per_rad == 0.0 {
            Class::ExactLinear
        } else {
            Class::Smooth
        }
    }

    fn output_input_mask(&self, output_port: usize) -> u64 {
        match output_port {
            0 | 1 => 0b011,
            2 if self.damping_nms_per_rad > 0.0 => 0b011,
            _ => 0,
        }
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        match output_port {
            2 if self.damping_nms_per_rad > 0.0 => 0b011,
            _ => 0,
        }
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if !state.twist_rad.is_finite() {
            return Err(MechanismError::NonFinite);
        }
        let u = 0.5 * self.stiffness_nm_per_rad * state.twist_rad * state.twist_rad;
        if !u.is_finite() {
            return Err(MechanismError::NonFinite);
        }
        Ok(u)
    }

    fn propose(
        &self,
        state: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        candidate: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0) || inputs.len() != 3 || outputs.len() != 3 {
            return Err(MechanismError::Invalid("invalid CompliantGearMesh step shape or dt_s"));
        }
        if !state.twist_rad.is_finite() || !inputs.iter().all(|v| v.is_finite()) {
            return Err(MechanismError::NonFinite);
        }
        let omega_a = inputs[0];
        let omega_b = inputs[1];
        let t_heat = check_heat_temp(inputs[2])?;

        let v_rel = omega_a - self.ratio * omega_b;
        let dx = dt_s * v_rel;
        let x0 = state.twist_rad;
        let x1 = x0 + dx;
        let x_mid = x0 + 0.5 * dx;
        if !x1.is_finite() {
            return Err(MechanismError::NonFinite);
        }

        let tau_el = self.stiffness_nm_per_rad * x_mid;
        let tau_visc = self.damping_nms_per_rad * v_rel;
        let tau_mesh = tau_el + tau_visc;
        let p_diss = tau_visc * v_rel;

        candidate.twist_rad = x1;
        outputs[0] = tau_mesh;
        outputs[1] = -self.ratio * tau_mesh;
        outputs[2] = -p_diss;

        let u0 = 0.5 * self.stiffness_nm_per_rad * x0 * x0;
        let u1 = 0.5 * self.stiffness_nm_per_rad * x1 * x1;
        let stored_change_j = u1 - u0;
        let dissipated_j = (p_diss * dt_s).max(0.0);
        let entropy_generated_j_per_k = if dissipated_j > 0.0 {
            dissipated_j / t_heat
        } else {
            0.0
        };
        let scale_j = u0.abs()
            + u1.abs()
            + dissipated_j
            + (dt_s * tau_mesh.abs() * (omega_a.abs() + self.ratio.abs() * omega_b.abs()));
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 64.0 * f64::EPSILON * scale_j.max(1.0) + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if !state.twist_rad.is_finite() {
            return false;
        }
        words.push(GEAR_MESH_TAG);
        words.push(state.twist_rad.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 2 || words[0] != GEAR_MESH_TAG {
            return None;
        }
        let twist_rad = f64::from_bits(words[1]);
        twist_rad.is_finite().then_some(GearMeshState { twist_rad })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(GEAR_MESH_TAG);
        words.push(self.ratio.to_bits());
        words.push(self.stiffness_nm_per_rad.to_bits());
        words.push(self.damping_nms_per_rad.to_bits());
    }
}

impl PortTangent for CompliantGearMesh {
    fn jvp(
        &self,
        state: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 3
            || d_inputs.len() != 3
            || d_outputs.len() != 3
        {
            return Err(MechanismError::Invalid("invalid CompliantGearMesh jvp shape"));
        }
        if !state.twist_rad.is_finite()
            || !inputs.iter().all(|v| v.is_finite())
            || !d_inputs.iter().all(|v| v.is_finite())
        {
            return Err(MechanismError::NonFinite);
        }
        let _ = check_heat_temp(inputs[2])?;
        let v_rel = inputs[0] - self.ratio * inputs[1];
        let dv_rel = d_inputs[0] - self.ratio * d_inputs[1];
        let dtau_dv = 0.5 * dt_s * self.stiffness_nm_per_rad + self.damping_nms_per_rad;
        let dtau = dtau_dv * dv_rel;
        d_outputs[0] = dtau;
        d_outputs[1] = -self.ratio * dtau;
        d_outputs[2] = -2.0 * self.damping_nms_per_rad * v_rel * dv_rel;
        Ok(())
    }

    fn vjp(
        &self,
        state: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        adj_outputs: &[f64],
        adj_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 3
            || adj_outputs.len() != 3
            || adj_inputs.len() != 3
        {
            return Err(MechanismError::Invalid("invalid CompliantGearMesh vjp shape"));
        }
        if !state.twist_rad.is_finite()
            || !inputs.iter().all(|v| v.is_finite())
            || !adj_outputs.iter().all(|v| v.is_finite())
        {
            return Err(MechanismError::NonFinite);
        }
        let _ = check_heat_temp(inputs[2])?;
        let v_rel = inputs[0] - self.ratio * inputs[1];
        let dtau_dv = 0.5 * dt_s * self.stiffness_nm_per_rad + self.damping_nms_per_rad;
        let dq_dv = -2.0 * self.damping_nms_per_rad * v_rel;
        let adj_v = (adj_outputs[0] - self.ratio * adj_outputs[1]) * dtau_dv + adj_outputs[2] * dq_dv;
        adj_inputs[0] = adj_v;
        adj_inputs[1] = -self.ratio * adj_v;
        adj_inputs[2] = 0.0;
        Ok(())
    }
}

// ============================================================================
// 2. BacklashMesh
// ============================================================================

/// One tooth flank law for [`BacklashMesh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BacklashFlankSpec {
    /// Elastic flank stiffness [N m / rad], strictly positive.
    pub stiffness_nm_per_rad: f64,
    /// Compression-only viscous damping [N m s / rad], non-negative.
    /// Opposes further penetration while unloading elastically with zero
    /// attraction.
    pub compression_damping_nms_per_rad: f64,
}

/// Accepted relative-angle state of [`BacklashMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BacklashMeshState {
    /// Relative shaft angle `theta_a - ratio * theta_b` [rad].
    pub twist_rad: f64,
}

/// Reciprocal finite-gap backlash gear mesh (`Component` v1).
///
/// Mirrors the flank potential and compression-only damping of
/// `fs_time::lie::gyrostat::rotors::backlash` behind the frozen `Component`
/// contract:
/// - Deadband interval `[center - half_gap, center + half_gap]` exerts zero
///   elastic or viscous torque.
/// - Positive penetration `z_+ = max(x - (center + half_gap), 0)` and negative
///   penetration `z_- = max((center - half_gap) - x, 0)` store elastic energy
///   `U(x) = 0.5 * k_+ * z_+^2 + 0.5 * k_- * z_-^2`.
/// - Exact discrete-gradient elastic torque `(U(x1) - U(x0)) / (x1 - x0)`
///   equals the implicit-midpoint force inside either flank (`O(dt^2)`) while
///   preserving exact first-law closure (`numerical_loss_j = 0.0`) across
///   gap-to-flank impact crossings.
/// - Compression-only flank dashpots dissipate strictly positive energy only
///   while penetration deepens, routing `-dissipated / dt` to the `heat` port
///   and keeping unloading 100% elastic.
#[derive(Debug, Clone)]
pub struct BacklashMesh {
    ratio: f64,
    center_angle_rad: f64,
    half_gap_rad: f64,
    positive_flank: BacklashFlankSpec,
    negative_flank: BacklashFlankSpec,
    ports: [PortSpec; 3],
}

impl BacklashMesh {
    /// Construct a validated finite-gap backlash mesh.
    ///
    /// # Errors
    /// Refuses non-finite or zero `ratio`, non-finite `center_angle_rad`,
    /// negative/non-finite `half_gap_rad`, non-positive flank stiffness, or
    /// negative flank damping.
    pub fn new(
        ratio: f64,
        center_angle_rad: f64,
        half_gap_rad: f64,
        positive_flank: BacklashFlankSpec,
        negative_flank: BacklashFlankSpec,
    ) -> Result<Self, MechanismError> {
        if !(ratio.is_finite() && ratio != 0.0) {
            return Err(MechanismError::Invalid("backlash ratio must be finite and nonzero"));
        }
        if !center_angle_rad.is_finite() {
            return Err(MechanismError::Invalid("backlash center angle must be finite"));
        }
        if !(half_gap_rad.is_finite() && half_gap_rad >= 0.0) {
            return Err(MechanismError::Invalid(
                "backlash half-gap must be non-negative and finite",
            ));
        }
        for flank in [positive_flank, negative_flank] {
            if !(flank.stiffness_nm_per_rad.is_finite() && flank.stiffness_nm_per_rad > 0.0) {
                return Err(MechanismError::Invalid(
                    "backlash flank stiffness must be positive and finite",
                ));
            }
            if !(flank.compression_damping_nms_per_rad.is_finite()
                && flank.compression_damping_nms_per_rad >= 0.0)
            {
                return Err(MechanismError::Invalid(
                    "backlash flank compression damping must be non-negative and finite",
                ));
            }
        }
        Ok(Self {
            ratio,
            center_angle_rad,
            half_gap_rad,
            positive_flank,
            negative_flank,
            ports: [shaft_port("shaft_a")?, shaft_port("shaft_b")?, heat_port("heat")?],
        })
    }

    #[inline]
    fn g_pos(&self) -> f64 {
        self.center_angle_rad + self.half_gap_rad
    }

    #[inline]
    fn g_neg(&self) -> f64 {
        self.center_angle_rad - self.half_gap_rad
    }

    #[inline]
    fn potential_j(&self, x: f64) -> f64 {
        let zp = (x - self.g_pos()).max(0.0);
        let zn = (self.g_neg() - x).max(0.0);
        0.5 * self.positive_flank.stiffness_nm_per_rad * zp * zp
            + 0.5 * self.negative_flank.stiffness_nm_per_rad * zn * zn
    }

    #[inline]
    fn potential_deriv_nm(&self, x: f64) -> f64 {
        let zp = (x - self.g_pos()).max(0.0);
        let zn = (self.g_neg() - x).max(0.0);
        self.positive_flank.stiffness_nm_per_rad * zp
            - self.negative_flank.stiffness_nm_per_rad * zn
    }

    #[inline]
    fn potential_second_deriv(&self, x: f64) -> f64 {
        if x > self.g_pos() {
            self.positive_flank.stiffness_nm_per_rad
        } else if x < self.g_neg() {
            self.negative_flank.stiffness_nm_per_rad
        } else {
            0.0
        }
    }

    /// Evaluate `(tau_el, tau_visc, d_tau_el_dv, d_tau_visc_dv)` for `x0 -> x1`.
    fn eval_step(&self, x0: f64, dt_s: f64, v_rel: f64) -> (f64, f64, f64, f64) {
        let dx = dt_s * v_rel;
        let x1 = x0 + dx;
        let x_mid = x0 + 0.5 * dx;

        let (tau_el, d_tau_el_dv) = if dx.abs() > SMALL_DX_RAD {
            let du = self.potential_j(x1) - self.potential_j(x0);
            let tel = du / dx;
            let dtel = (self.potential_deriv_nm(x1) - tel) / v_rel;
            (tel, dtel)
        } else {
            (
                self.potential_deriv_nm(x_mid),
                0.5 * dt_s * self.potential_second_deriv(x_mid),
            )
        };

        let gp = self.g_pos();
        let gn = self.g_neg();
        let (tau_visc, d_tau_visc_dv) = if v_rel > 0.0 && x1 > gp {
            let c = self.positive_flank.compression_damping_nms_per_rad;
            let active_dx = x1 - x0.max(gp);
            (c * active_dx / dt_s, c)
        } else if v_rel < 0.0 && x1 < gn {
            let c = self.negative_flank.compression_damping_nms_per_rad;
            let active_dx = x1 - x0.min(gn); // negative
            (c * active_dx / dt_s, c)
        } else {
            (0.0, 0.0)
        };

        (tau_el, tau_visc, d_tau_el_dv, d_tau_visc_dv)
    }
}

impl Component for BacklashMesh {
    type State = BacklashMeshState;
    type Error = MechanismError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-mbd::component::mechanisms::BacklashMesh",
        state_family: "backlash-mesh-v1",
        schema_grammar: "one finite f64 relative shaft angle [rad]",
        codec_grammar: "2 u64 words: codec tag + twist_rad bits",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, output_port: usize) -> u64 {
        match output_port {
            0..=2 => 0b011,
            _ => 0,
        }
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if !state.twist_rad.is_finite() {
            return Err(MechanismError::NonFinite);
        }
        let u = self.potential_j(state.twist_rad);
        if !u.is_finite() {
            return Err(MechanismError::NonFinite);
        }
        Ok(u)
    }

    fn propose(
        &self,
        state: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        candidate: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0) || inputs.len() != 3 || outputs.len() != 3 {
            return Err(MechanismError::Invalid("invalid BacklashMesh step shape or dt_s"));
        }
        if !state.twist_rad.is_finite() || !inputs.iter().all(|v| v.is_finite()) {
            return Err(MechanismError::NonFinite);
        }
        let omega_a = inputs[0];
        let omega_b = inputs[1];
        let t_heat = check_heat_temp(inputs[2])?;

        let v_rel = omega_a - self.ratio * omega_b;
        let x0 = state.twist_rad;
        let x1 = x0 + dt_s * v_rel;
        if !x1.is_finite() {
            return Err(MechanismError::NonFinite);
        }

        let (tau_el, tau_visc, _, _) = self.eval_step(x0, dt_s, v_rel);
        let tau_mesh = tau_el + tau_visc;
        let p_diss = tau_visc * v_rel;

        candidate.twist_rad = x1;
        outputs[0] = tau_mesh;
        outputs[1] = -self.ratio * tau_mesh;
        outputs[2] = -p_diss;

        let u0 = self.potential_j(x0);
        let u1 = self.potential_j(x1);
        let stored_change_j = u1 - u0;
        let dissipated_j = (p_diss * dt_s).max(0.0);
        let entropy_generated_j_per_k = if dissipated_j > 0.0 {
            dissipated_j / t_heat
        } else {
            0.0
        };
        let scale_j = u0.abs()
            + u1.abs()
            + dissipated_j
            + (dt_s * tau_mesh.abs() * (omega_a.abs() + self.ratio.abs() * omega_b.abs()));
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 64.0 * f64::EPSILON * scale_j.max(1.0) + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if !state.twist_rad.is_finite() {
            return false;
        }
        words.push(BACKLASH_MESH_TAG);
        words.push(state.twist_rad.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 2 || words[0] != BACKLASH_MESH_TAG {
            return None;
        }
        let twist_rad = f64::from_bits(words[1]);
        twist_rad
            .is_finite()
            .then_some(BacklashMeshState { twist_rad })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(BACKLASH_MESH_TAG);
        words.push(self.ratio.to_bits());
        words.push(self.center_angle_rad.to_bits());
        words.push(self.half_gap_rad.to_bits());
        words.push(self.positive_flank.stiffness_nm_per_rad.to_bits());
        words.push(self.positive_flank.compression_damping_nms_per_rad.to_bits());
        words.push(self.negative_flank.stiffness_nm_per_rad.to_bits());
        words.push(self.negative_flank.compression_damping_nms_per_rad.to_bits());
    }
}

impl PortTangent for BacklashMesh {
    fn jvp(
        &self,
        state: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 3
            || d_inputs.len() != 3
            || d_outputs.len() != 3
        {
            return Err(MechanismError::Invalid("invalid BacklashMesh jvp shape"));
        }
        if !state.twist_rad.is_finite()
            || !inputs.iter().all(|v| v.is_finite())
            || !d_inputs.iter().all(|v| v.is_finite())
        {
            return Err(MechanismError::NonFinite);
        }
        let _ = check_heat_temp(inputs[2])?;
        let v_rel = inputs[0] - self.ratio * inputs[1];
        let dv_rel = d_inputs[0] - self.ratio * d_inputs[1];
        let (_, tau_visc, d_tau_el, d_tau_visc) = self.eval_step(state.twist_rad, dt_s, v_rel);
        let dtau = (d_tau_el + d_tau_visc) * dv_rel;
        let dq = -(d_tau_visc * v_rel + tau_visc) * dv_rel;
        d_outputs[0] = dtau;
        d_outputs[1] = -self.ratio * dtau;
        d_outputs[2] = dq;
        Ok(())
    }

    fn vjp(
        &self,
        state: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        adj_outputs: &[f64],
        adj_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 3
            || adj_outputs.len() != 3
            || adj_inputs.len() != 3
        {
            return Err(MechanismError::Invalid("invalid BacklashMesh vjp shape"));
        }
        if !state.twist_rad.is_finite()
            || !inputs.iter().all(|v| v.is_finite())
            || !adj_outputs.iter().all(|v| v.is_finite())
        {
            return Err(MechanismError::NonFinite);
        }
        let _ = check_heat_temp(inputs[2])?;
        let v_rel = inputs[0] - self.ratio * inputs[1];
        let (_, tau_visc, d_tau_el, d_tau_visc) = self.eval_step(state.twist_rad, dt_s, v_rel);
        let dtau_dv = d_tau_el + d_tau_visc;
        let dq_dv = -(d_tau_visc * v_rel + tau_visc);
        let adj_v =
            (adj_outputs[0] - self.ratio * adj_outputs[1]) * dtau_dv + adj_outputs[2] * dq_dv;
        adj_inputs[0] = adj_v;
        adj_inputs[1] = -self.ratio * adj_v;
        adj_inputs[2] = 0.0;
        Ok(())
    }
}

// ============================================================================
// 3. DryClutch
// ============================================================================

/// Finite-capacity reciprocal dry shaft friction clutch (`Component` v1).
///
/// Ports:
/// - `shaft_a`: `RotationalTorqueAngularVelocity`, `FlowIn` (input `omega_a`
///   [rad/s], output `tau_a = tau_slip` [N m]).
/// - `shaft_b`: `RotationalTorqueAngularVelocity`, `FlowIn` (input `omega_b`
///   [rad/s], output `tau_b = -ratio * tau_slip` [N m]).
/// - `clamp_torque`: `SignalIn`, width 1 (non-negative torque capacity
///   `tau_cap >= 0` [N m]).
/// - `heat`: thermal `EffortIn` (input sink temperature `T` [K], output
///   `-tau_slip * slip` [W]).
///
/// Transmitted torque uses the smooth odd Coulomb law
/// `tau_slip = clamp_torque * det::tanh(slip / slip_scale_rad_s)` with
/// `slip = omega_a - ratio * omega_b`. Angular momentum is conserved identically
/// (`tau_a * ratio + tau_b == 0`, so `J_a * omega_a + ratio * J_b * omega_b` is
/// invariant for free shafts) and all slip work is routed exactly to `heat`
/// (`dissipated_j >= 0`, `entropy_generated_j_per_k = dissipated_j / T >= 0`,
/// `numerical_loss_j = 0.0`).
#[derive(Debug, Clone)]
pub struct DryClutch {
    ratio: f64,
    slip_scale_rad_s: f64,
    ports: [PortSpec; 4],
}

impl DryClutch {
    /// Construct a validated finite-capacity dry shaft friction clutch.
    ///
    /// # Errors
    /// Refuses non-finite or zero `ratio` or non-positive/non-finite
    /// `slip_scale_rad_s`.
    pub fn new(ratio: f64, slip_scale_rad_s: f64) -> Result<Self, MechanismError> {
        if !(ratio.is_finite() && ratio != 0.0) {
            return Err(MechanismError::Invalid("clutch ratio must be finite and nonzero"));
        }
        if !(slip_scale_rad_s.is_finite() && slip_scale_rad_s > 0.0) {
            return Err(MechanismError::Invalid(
                "clutch regularization slip scale must be positive and finite",
            ));
        }
        Ok(Self {
            ratio,
            slip_scale_rad_s,
            ports: [
                shaft_port("shaft_a")?,
                shaft_port("shaft_b")?,
                signal_in_port("clamp_torque")?,
                heat_port("heat")?,
            ],
        })
    }

    /// Signed shaft ratio (`slip = omega_a - ratio * omega_b`).
    #[must_use]
    pub const fn ratio(&self) -> f64 {
        self.ratio
    }

    /// Smooth Coulomb transition slip speed [rad/s].
    #[must_use]
    pub const fn slip_scale_rad_s(&self) -> f64 {
        self.slip_scale_rad_s
    }
}

impl Component for DryClutch {
    type State = ();
    type Error = MechanismError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-mbd::component::mechanisms::DryClutch",
        state_family: "dry-clutch-stateless-v1",
        schema_grammar: "stateless unit ()",
        codec_grammar: "1 u64 codec tag word",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, output_port: usize) -> u64 {
        match output_port {
            0 | 1 | 3 => 0b0111,
            _ => 0,
        }
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0) || inputs.len() != 4 || outputs.len() != 3 {
            return Err(MechanismError::Invalid("invalid DryClutch step shape or dt_s"));
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(MechanismError::NonFinite);
        }
        let omega_a = inputs[0];
        let omega_b = inputs[1];
        let clamp_torque = inputs[2];
        if clamp_torque < 0.0 {
            return Err(MechanismError::Invalid(
                "DryClutch clamp_torque capacity must be non-negative",
            ));
        }
        let t_heat = check_heat_temp(inputs[3])?;

        let slip = omega_a - self.ratio * omega_b;
        let th = det::tanh(slip / self.slip_scale_rad_s);
        let tau = clamp_torque * th;
        let p_diss = (tau * slip).max(0.0);

        outputs[0] = tau;
        outputs[1] = -self.ratio * tau;
        outputs[2] = -p_diss;

        let dissipated_j = p_diss * dt_s;
        let entropy_generated_j_per_k = if dissipated_j > 0.0 {
            dissipated_j / t_heat
        } else {
            0.0
        };
        let scale_j = dissipated_j
            + (dt_s * tau.abs() * (omega_a.abs() + self.ratio.abs() * omega_b.abs()));
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 64.0 * f64::EPSILON * scale_j.max(1.0) + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, (): &(), words: &mut Vec<u64>) -> bool {
        words.push(DRY_CLUTCH_TAG);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        (words == [DRY_CLUTCH_TAG]).then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(DRY_CLUTCH_TAG);
        words.push(self.ratio.to_bits());
        words.push(self.slip_scale_rad_s.to_bits());
    }
}

impl PortTangent for DryClutch {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 4
            || d_inputs.len() != 4
            || d_outputs.len() != 3
        {
            return Err(MechanismError::Invalid("invalid DryClutch jvp shape"));
        }
        if !inputs.iter().all(|v| v.is_finite()) || !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(MechanismError::NonFinite);
        }
        let clamp_torque = inputs[2];
        if clamp_torque < 0.0 {
            return Err(MechanismError::Invalid(
                "DryClutch clamp_torque capacity must be non-negative",
            ));
        }
        let _ = check_heat_temp(inputs[3])?;

        let slip = inputs[0] - self.ratio * inputs[1];
        let d_slip = d_inputs[0] - self.ratio * d_inputs[1];
        let d_cap = d_inputs[2];

        let th = det::tanh(slip / self.slip_scale_rad_s);
        let sech2 = 1.0 - th * th;
        let tau = clamp_torque * th;
        let dtau_dslip = clamp_torque * sech2 / self.slip_scale_rad_s;
        let dtau = dtau_dslip * d_slip + th * d_cap;
        let dq = -((dtau_dslip * slip + tau) * d_slip + (th * slip) * d_cap);

        d_outputs[0] = dtau;
        d_outputs[1] = -self.ratio * dtau;
        d_outputs[2] = dq;
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        adj_outputs: &[f64],
        adj_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 4
            || adj_outputs.len() != 3
            || adj_inputs.len() != 4
        {
            return Err(MechanismError::Invalid("invalid DryClutch vjp shape"));
        }
        if !inputs.iter().all(|v| v.is_finite()) || !adj_outputs.iter().all(|v| v.is_finite()) {
            return Err(MechanismError::NonFinite);
        }
        let clamp_torque = inputs[2];
        if clamp_torque < 0.0 {
            return Err(MechanismError::Invalid(
                "DryClutch clamp_torque capacity must be non-negative",
            ));
        }
        let _ = check_heat_temp(inputs[3])?;

        let slip = inputs[0] - self.ratio * inputs[1];
        let th = det::tanh(slip / self.slip_scale_rad_s);
        let sech2 = 1.0 - th * th;
        let tau = clamp_torque * th;
        let dtau_dslip = clamp_torque * sech2 / self.slip_scale_rad_s;
        let dq_dslip = -(dtau_dslip * slip + tau);
        let dq_dcap = -(th * slip);

        let adj_tau = adj_outputs[0] - self.ratio * adj_outputs[1];
        let adj_q = adj_outputs[2];
        let adj_slip = adj_tau * dtau_dslip + adj_q * dq_dslip;
        adj_inputs[0] = adj_slip;
        adj_inputs[1] = -self.ratio * adj_slip;
        adj_inputs[2] = adj_tau * th + adj_q * dq_dcap;
        adj_inputs[3] = 0.0;
        Ok(())
    }
}

// ============================================================================
// 4. ToothGearMesh — Phase-Varying Tooth-Derived Stiffness & Flank Relief
// ============================================================================

/// Accepted driver-angle and relative-twist state of [`ToothGearMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ToothGearMeshState {
    /// Driver shaft rotation angle `theta_a` [rad] (sets tooth mesh phase `z_1 * theta_a`).
    pub driver_angle_rad: f64,
    /// Relative mesh twist `theta_a - ratio * theta_b` [rad].
    pub twist_rad: f64,
}

/// Tooth-derived phase-varying rotational gear mesh (`Component` v1) carrying a
/// smooth `TOOTH_MESH_HARMONICS`-harmonic Fourier series of the periodic tooth
/// stiffness `K(theta_a)` [N*m/rad] and effective flank profile offset (tip
/// relief / crowning) `E(theta_a)` [rad].
///
/// Uses the exact symmetric discrete gradient of `U(theta_a, x) = 0.5 * K(theta_a) * (x + E(theta_a))^2`,
/// closing mechanical energy conservation to machine precision (`numerical_loss_j = 0.0`)
/// with zero heap allocations per step and exact analytical `PortTangent` (`jvp`/`vjp`).
#[derive(Debug, Clone)]
pub struct ToothGearMesh {
    ratio: f64,
    teeth_driver: f64,
    mean_stiffness_nm_per_rad: f64,
    stiffness_cos_nm_per_rad: [f64; TOOTH_MESH_HARMONICS],
    stiffness_sin_nm_per_rad: [f64; TOOTH_MESH_HARMONICS],
    mean_flank_offset_rad: f64,
    flank_cos_rad: [f64; TOOTH_MESH_HARMONICS],
    flank_sin_rad: [f64; TOOTH_MESH_HARMONICS],
    damping_nms_per_rad: f64,
    ports: [PortSpec; 3],
}

impl ToothGearMesh {
    /// Build a [`ToothGearMesh`] from sampled one-pitch-cycle periodic stiffness
    /// [N*m/rad] and composite flank profile offset [rad] arrays (projected with
    /// Lanczos sigma smoothing onto `TOOTH_MESH_HARMONICS` harmonics so `K(theta) > 0`
    /// without Gibbs ringing).
    pub fn from_cycle_samples(
        ratio: f64,
        teeth_driver: f64,
        damping_nms_per_rad: f64,
        stiffness_cycle_nm_per_rad: &[f64],
        flank_offset_cycle_rad: &[f64],
    ) -> Result<Self, MechanismError> {
        if !(ratio.is_finite() && ratio != 0.0) {
            return Err(MechanismError::Invalid("tooth gear ratio must be finite and nonzero"));
        }
        if !(teeth_driver.is_finite() && teeth_driver >= 5.0) {
            return Err(MechanismError::Invalid("tooth gear teeth_driver must be finite >= 5"));
        }
        if !(damping_nms_per_rad.is_finite() && damping_nms_per_rad >= 0.0) {
            return Err(MechanismError::Invalid("tooth gear damping must be finite >= 0"));
        }
        let n = stiffness_cycle_nm_per_rad.len();
        if n < 16 || flank_offset_cycle_rad.len() != n {
            return Err(MechanismError::Invalid(
                "tooth gear stiffness and flank cycles must have matching length >= 16",
            ));
        }
        if stiffness_cycle_nm_per_rad.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || flank_offset_cycle_rad.iter().any(|&v| !v.is_finite())
        {
            return Err(MechanismError::Invalid(
                "tooth gear cycle values must be finite with positive stiffness",
            ));
        }

        let nf = n as f64;
        let mean_k = stiffness_cycle_nm_per_rad.iter().sum::<f64>() / nf;
        let mean_e = flank_offset_cycle_rad.iter().sum::<f64>() / nf;
        let mut k_cos = [0.0_f64; TOOTH_MESH_HARMONICS];
        let mut k_sin = [0.0_f64; TOOTH_MESH_HARMONICS];
        let mut e_cos = [0.0_f64; TOOTH_MESH_HARMONICS];
        let mut e_sin = [0.0_f64; TOOTH_MESH_HARMONICS];

        for h in 1..=TOOTH_MESH_HARMONICS {
            let hf = h as f64;
            // Lanczos sigma factor sin(pi*h/(H+1)) / (pi*h/(H+1)) suppresses Gibbs overshoot:
            let sig_arg = core::f64::consts::PI * hf / ((TOOTH_MESH_HARMONICS + 1) as f64);
            let sigma = det::sin(sig_arg) / sig_arg;
            let (mut kc, mut ks, mut ec, mut es) = (0.0, 0.0, 0.0, 0.0);
            for j in 0..n {
                let ang = core::f64::consts::TAU * hf * ((j as f64) + 0.5) / nf;
                let c = det::cos(ang);
                let s = det::sin(ang);
                kc += stiffness_cycle_nm_per_rad[j] * c;
                ks += stiffness_cycle_nm_per_rad[j] * s;
                ec += flank_offset_cycle_rad[j] * c;
                es += flank_offset_cycle_rad[j] * s;
            }
            let scale = (2.0 / nf) * sigma;
            k_cos[h - 1] = kc * scale;
            k_sin[h - 1] = ks * scale;
            e_cos[h - 1] = ec * scale;
            e_sin[h - 1] = es * scale;
        }

        let mesh = Self {
            ratio,
            teeth_driver,
            mean_stiffness_nm_per_rad: mean_k,
            stiffness_cos_nm_per_rad: k_cos,
            stiffness_sin_nm_per_rad: k_sin,
            mean_flank_offset_rad: mean_e,
            flank_cos_rad: e_cos,
            flank_sin_rad: e_sin,
            damping_nms_per_rad,
            ports: [shaft_port("shaft_a")?, shaft_port("shaft_b")?, heat_port("heat")?],
        };
        // Verify positive stiffness everywhere across one full tooth pitch:
        for i in 0..128 {
            let th = ((i as f64) / 128.0) * core::f64::consts::TAU / teeth_driver;
            let (k, _, _, _, _, _) = mesh.eval_k_e_derivs(th);
            if !k.is_finite() || k <= 0.05 * mean_k {
                return Err(MechanismError::Invalid(
                    "reconstructed tooth mesh stiffness is not strictly positive across cycle",
                ));
            }
        }
        Ok(mesh)
    }

    /// Mean driver-referred torsional stiffness [N*m/rad].
    #[must_use]
    pub const fn mean_stiffness_nm_per_rad(&self) -> f64 {
        self.mean_stiffness_nm_per_rad
    }

    /// Evaluate `(K, dK/dtheta, d2K/dtheta2, E, dE/dtheta, d2E/dtheta2)` at driver angle `theta`.
    fn eval_k_e_derivs(&self, theta: f64) -> (f64, f64, f64, f64, f64, f64) {
        let z = self.teeth_driver;
        let phi = z * theta;
        let mut k = self.mean_stiffness_nm_per_rad;
        let mut dk = 0.0_f64;
        let mut d2k = 0.0_f64;
        let mut e = self.mean_flank_offset_rad;
        let mut de = 0.0_f64;
        let mut d2e = 0.0_f64;
        for h in 0..TOOTH_MESH_HARMONICS {
            let w = ((h + 1) as f64) * z;
            let ang = ((h + 1) as f64) * phi;
            let c = det::cos(ang);
            let s = det::sin(ang);
            let kc = self.stiffness_cos_nm_per_rad[h];
            let ks = self.stiffness_sin_nm_per_rad[h];
            let ec = self.flank_cos_rad[h];
            let es = self.flank_sin_rad[h];
            k += kc * c + ks * s;
            dk += w * (-kc * s + ks * c);
            d2k += -(w * w) * (kc * c + ks * s);
            e += ec * c + es * s;
            de += w * (-ec * s + es * c);
            d2e += -(w * w) * (ec * c + es * s);
        }
        (k, dk, d2k, e, de, d2e)
    }

    /// Potential energy `U(theta, x) = 0.5 * K(theta) * (x + E(theta))^2` and partial derivatives.
    fn eval_u_and_partials(&self, theta: f64, x: f64) -> (f64, f64, f64, f64, f64) {
        let (k, dk, d2k, e, de, d2e) = self.eval_k_e_derivs(theta);
        let q = x + e;
        let u = 0.5 * k * q * q;
        let ux = k * q;
        let ut = 0.5 * dk * q * q + k * q * de;
        let uxt = dk * q + k * de;
        let utt = 0.5 * d2k * q * q + 2.0 * dk * q * de + k * (de * de + q * d2e);
        (u, ux, ut, uxt, utt)
    }

    /// Compute `(tau_a, tau_b, q_heat)` and exact derivatives w.r.t. `(omega_a, omega_b)`.
    fn eval_step_with_jacobian(
        &self,
        state: &ToothGearMeshState,
        dt_s: f64,
        omega_a: f64,
        omega_b: f64,
    ) -> ([f64; 3], [[f64; 2]; 3], f64, f64) {
        let th0 = state.driver_angle_rad;
        let x0 = state.twist_rad;
        let v_rel = omega_a - self.ratio * omega_b;
        let dth = dt_s * omega_a;
        let dx = dt_s * v_rel;
        let th1 = th0 + dth;
        let x1 = x0 + dx;
        let x_mid = x0 + 0.5 * dx;

        let (k0, _, _, e0, _, _) = self.eval_k_e_derivs(th0);
        let (k1, dk1, _, e1, de1, _) = self.eval_k_e_derivs(th1);
        let tau_x = 0.5 * (k0 * (x_mid + e0) + k1 * (x_mid + e1));
        let dtau_x_dwa = 0.5 * ((k0 + k1) * 0.5 * dt_s + dt_s * (dk1 * (x_mid + e1) + k1 * de1));
        let dtau_x_dwb = 0.5 * (k0 + k1) * (-0.5 * self.ratio * dt_s);

        let (u00, _, _, _, _) = self.eval_u_and_partials(th0, x0);
        let (u10, _, ut10, _, _) = self.eval_u_and_partials(th1, x0);
        let (u01, ux01, _, _, _) = self.eval_u_and_partials(th0, x1);
        let (u11, ux11, ut11, _, _) = self.eval_u_and_partials(th1, x1);

        let (tau_th, dtau_th_dwa, dtau_th_dwb) = if dth.abs() > SMALL_DTHETA_RAD {
            let num = (u10 - u00) + (u11 - u01);
            let den = 2.0 * dth;
            let tt = num / den;
            let dnum_dwa = dt_s * (ut10 + ut11 + (ux11 - ux01));
            let dnum_dwb = -self.ratio * dt_s * (ux11 - ux01);
            let dtt_dwa = (dnum_dwa - 2.0 * dt_s * tt) / den;
            let dtt_dwb = dnum_dwb / den;
            (tt, dtt_dwa, dtt_dwb)
        } else {
            let th_mid = th0 + 0.5 * dth;
            let (_, _, ut_m0, _, utt_m0) = self.eval_u_and_partials(th_mid, x0);
            let (_, _, ut_m1, uxt_m1, utt_m1) = self.eval_u_and_partials(th_mid, x1);
            let tt = 0.5 * (ut_m0 + ut_m1);
            let dtt_dwa = 0.25 * dt_s * (utt_m0 + utt_m1) + 0.5 * dt_s * uxt_m1;
            let dtt_dwb = -0.5 * self.ratio * dt_s * uxt_m1;
            (tt, dtt_dwa, dtt_dwb)
        };

        let tau_visc = self.damping_nms_per_rad * v_rel;
        let tau_mesh = tau_x + tau_visc;
        let tau_a = tau_mesh + tau_th;
        let tau_b = -self.ratio * tau_mesh;
        let p_diss = tau_visc * v_rel;
        let q_heat = if p_diss == 0.0 { 0.0 } else { -p_diss };

        let dtau_mesh_dwa = dtau_x_dwa + self.damping_nms_per_rad;
        let dtau_mesh_dwb = dtau_x_dwb - self.ratio * self.damping_nms_per_rad;
        let dq_dwa = -2.0 * self.damping_nms_per_rad * v_rel;
        let dq_dwb = 2.0 * self.ratio * self.damping_nms_per_rad * v_rel;

        let jac = [
            [dtau_mesh_dwa + dtau_th_dwa, dtau_mesh_dwb + dtau_th_dwb],
            [-self.ratio * dtau_mesh_dwa, -self.ratio * dtau_mesh_dwb],
            [dq_dwa, dq_dwb],
        ];
        ([tau_a, tau_b, q_heat], jac, u00, u11)
    }
}

impl Component for ToothGearMesh {
    type State = ToothGearMeshState;
    type Error = MechanismError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-mbd::component::mechanisms::ToothGearMesh",
        state_family: "tooth-gear-mesh-v1",
        schema_grammar: "two finite f64s: driver_angle_rad [rad], twist_rad [rad]",
        codec_grammar: "3 u64 words: codec tag + driver_angle_rad bits + twist_rad bits",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, output_port: usize) -> u64 {
        match output_port {
            0 | 1 => 0b011,
            2 if self.damping_nms_per_rad > 0.0 => 0b011,
            _ => 0,
        }
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        match output_port {
            0 | 1 => 0b011,
            2 if self.damping_nms_per_rad > 0.0 => 0b011,
            _ => 0,
        }
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if !(state.driver_angle_rad.is_finite() && state.twist_rad.is_finite()) {
            return Err(MechanismError::NonFinite);
        }
        let (u, _, _, _, _) = self.eval_u_and_partials(state.driver_angle_rad, state.twist_rad);
        if !u.is_finite() {
            return Err(MechanismError::NonFinite);
        }
        Ok(u)
    }

    fn propose(
        &self,
        state: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        candidate: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0) || inputs.len() != 3 || outputs.len() != 3 {
            return Err(MechanismError::Invalid("invalid ToothGearMesh step shape or dt_s"));
        }
        if !(state.driver_angle_rad.is_finite() && state.twist_rad.is_finite())
            || !inputs.iter().all(|v| v.is_finite())
        {
            return Err(MechanismError::NonFinite);
        }
        let omega_a = inputs[0];
        let omega_b = inputs[1];
        let t_heat = check_heat_temp(inputs[2])?;

        let th1 = state.driver_angle_rad + dt_s * omega_a;
        let x1 = state.twist_rad + dt_s * (omega_a - self.ratio * omega_b);
        if !(th1.is_finite() && x1.is_finite()) {
            return Err(MechanismError::NonFinite);
        }

        let (out, _, u0, u1) = self.eval_step_with_jacobian(state, dt_s, omega_a, omega_b);
        candidate.driver_angle_rad = th1;
        candidate.twist_rad = x1;
        outputs[0] = out[0];
        outputs[1] = out[1];
        outputs[2] = out[2];

        let stored_change_j = u1 - u0;
        let dissipated_j = (-out[2] * dt_s).max(0.0);
        let entropy_generated_j_per_k = if dissipated_j > 0.0 {
            dissipated_j / t_heat
        } else {
            0.0
        };
        let scale_j = u0.abs()
            + u1.abs()
            + dissipated_j
            + dt_s * (out[0].abs() * omega_a.abs() + out[1].abs() * omega_b.abs());
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 256.0 * f64::EPSILON * scale_j.max(1.0) + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if !(state.driver_angle_rad.is_finite() && state.twist_rad.is_finite()) {
            return false;
        }
        words.push(TOOTH_GEAR_MESH_TAG);
        words.push(state.driver_angle_rad.to_bits());
        words.push(state.twist_rad.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 3 || words[0] != TOOTH_GEAR_MESH_TAG {
            return None;
        }
        let driver_angle_rad = f64::from_bits(words[1]);
        let twist_rad = f64::from_bits(words[2]);
        (driver_angle_rad.is_finite() && twist_rad.is_finite()).then_some(ToothGearMeshState {
            driver_angle_rad,
            twist_rad,
        })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(TOOTH_GEAR_MESH_TAG);
        words.push(self.ratio.to_bits());
        words.push(self.teeth_driver.to_bits());
        words.push(self.mean_stiffness_nm_per_rad.to_bits());
        for i in 0..TOOTH_MESH_HARMONICS {
            words.push(self.stiffness_cos_nm_per_rad[i].to_bits());
            words.push(self.stiffness_sin_nm_per_rad[i].to_bits());
            words.push(self.flank_cos_rad[i].to_bits());
            words.push(self.flank_sin_rad[i].to_bits());
        }
        words.push(self.mean_flank_offset_rad.to_bits());
        words.push(self.damping_nms_per_rad.to_bits());
    }
}

impl PortTangent for ToothGearMesh {
    fn jvp(
        &self,
        state: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 3
            || d_inputs.len() != 3
            || d_outputs.len() != 3
        {
            return Err(MechanismError::Invalid("invalid ToothGearMesh jvp shape"));
        }
        if !(state.driver_angle_rad.is_finite() && state.twist_rad.is_finite())
            || !inputs.iter().all(|v| v.is_finite())
            || !d_inputs.iter().all(|v| v.is_finite())
        {
            return Err(MechanismError::NonFinite);
        }
        let _ = check_heat_temp(inputs[2])?;
        let (_, jac, _, _) = self.eval_step_with_jacobian(state, dt_s, inputs[0], inputs[1]);
        for o in 0..3 {
            d_outputs[o] = jac[o][0] * d_inputs[0] + jac[o][1] * d_inputs[1];
        }
        Ok(())
    }

    fn vjp(
        &self,
        state: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        adj_outputs: &[f64],
        adj_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if cx.checkpoint().is_err() {
            return Err(MechanismError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 3
            || adj_outputs.len() != 3
            || adj_inputs.len() != 3
        {
            return Err(MechanismError::Invalid("invalid ToothGearMesh vjp shape"));
        }
        if !(state.driver_angle_rad.is_finite() && state.twist_rad.is_finite())
            || !inputs.iter().all(|v| v.is_finite())
            || !adj_outputs.iter().all(|v| v.is_finite())
        {
            return Err(MechanismError::NonFinite);
        }
        let _ = check_heat_temp(inputs[2])?;
        let (_, jac, _, _) = self.eval_step_with_jacobian(state, dt_s, inputs[0], inputs[1]);
        adj_inputs[0] =
            adj_outputs[0] * jac[0][0] + adj_outputs[1] * jac[1][0] + adj_outputs[2] * jac[2][0];
        adj_inputs[1] =
            adj_outputs[0] * jac[0][1] + adj_outputs[1] * jac[1][1] + adj_outputs[2] * jac[2][1];
        adj_inputs[2] = 0.0;
        Ok(())
    }
}
