//! Power-preserving kinematic transmission Components backed directly by
//! [`fs_kinematics::graph::PlanarFourBar`] and [`fs_kinematics::joints::CamProfileLaw`].
//!
//! Both components are **exact lossless modulated transformers** on
//! [`crate::System`]: instantaneous port power sums to zero to IEEE-754
//! rounding precision (`tau_in * omega_in + effort_out * flow_out == 0`),
//! with exact analytical [`PortTangent`] Jacobians (`jvp` and `vjp`) and zero
//! heap allocations inside [`Component::propose`].

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;
use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_kinematics::KinematicsError;
use fs_kinematics::graph::{BranchSign, FourBarAssembly, PlanarFourBar};
use fs_kinematics::joints::{CamKinematicsExport, CamProfileLaw};
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};

/// Default minimum allowed `|sin(theta3 - theta4)|` transmission sine before
/// refusing a four-bar configuration as toggle-singular.
pub const DEFAULT_MIN_TRANSMISSION_SIN: f64 = 1.0e-3;

/// Typed refusal surface for [`fs_kinematics`] system Components.
#[derive(Debug, Clone, PartialEq)]
pub enum KinematicsComponentError {
    /// Cooperative cancellation observed through `Cx`.
    Cancelled,
    /// Invalid or non-positive step size [s].
    InvalidStep(f64),
    /// Non-finite wire input or state coordinate.
    NonFinite(&'static str),
    /// Underlying [`fs_kinematics`] refusal (infeasible geometry, singularity, invalid profile).
    Kinematics(KinematicsError),
    /// Four-bar transmission angle approached a toggle / dead-center singularity.
    ToggleSingularity {
        /// Observed `|sin(theta3 - theta4)|`.
        transmission_sin: f64,
        /// Configured minimum floor.
        floor: f64,
    },
    /// Invalid configuration parameter on construction.
    InvalidParameter(&'static str),
}

impl fmt::Display for KinematicsComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "kinematics component step cancelled"),
            Self::InvalidStep(dt) => write!(f, "invalid step duration {dt} s"),
            Self::NonFinite(field) => write!(f, "non-finite kinematics value `{field}`"),
            Self::Kinematics(err) => write!(f, "fs-kinematics error: {err:?}"),
            Self::ToggleSingularity {
                transmission_sin,
                floor,
            } => write!(
                f,
                "four-bar toggle singularity: |sin(theta3-theta4)|={transmission_sin:.3e} < floor={floor:.3e}"
            ),
            Self::InvalidParameter(msg) => write!(f, "invalid kinematics component parameter: {msg}"),
        }
    }
}

impl std::error::Error for KinematicsComponentError {}

impl From<KinematicsError> for KinematicsComponentError {
    fn from(value: KinematicsError) -> Self {
        Self::Kinematics(value)
    }
}

fn sid(name: &str) -> StableId {
    StableId::new(name).expect("valid static StableId")
}

fn check_step_inputs(
    dt_s: f64,
    inputs: &[f64],
    cx: &Cx<'_>,
) -> Result<(), KinematicsComponentError> {
    cx.checkpoint()
        .map_err(|_| KinematicsComponentError::Cancelled)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(KinematicsComponentError::InvalidStep(dt_s));
    }
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err(KinematicsComponentError::NonFinite("inputs"));
    }
    Ok(())
}

#[inline]
fn canon_bits(v: f64) -> u64 {
    if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() }
}

/// Kinematic state of a [`PlanarFourBarTransmission`] Component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FourBarLinkageState {
    /// Input crank angle `theta2` [rad].
    pub theta2_rad: f64,
    /// Coupler angle `theta3` [rad].
    pub theta3_rad: f64,
    /// Output rocker angle `theta4` [rad].
    pub theta4_rad: f64,
}

/// Exact lossless kinematic transmission Component wrapping
/// [`fs_kinematics::graph::PlanarFourBar`].
///
/// Ports:
/// - `crank` (`RotationalTorqueAngularVelocity`, `FlowIn`): receives crank
///   angular velocity `omega2` [rad/s] and returns reflected reaction torque
///   `tau2 = -r(theta2_mid) * tau4` [N·m].
/// - `rocker` (`RotationalTorqueAngularVelocity`, `EffortIn`): receives
///   external rocker torque `tau4` [N·m] and returns rocker angular velocity
///   `omega4 = r(theta2_mid) * omega2` [rad/s].
///
/// Because `tau2 * omega2 + tau4 * omega4 == 0` identically, the transmission
/// injects zero spurious energy into [`crate::System::ledger`] while enforcing
/// closed-form loop closure at every step and refusing toggle singularities
/// fail-closed.
#[derive(Debug, Clone)]
pub struct PlanarFourBarTransmission {
    linkage: PlanarFourBar,
    branch: BranchSign,
    min_transmission_sin: f64,
    ports: [PortSpec; 2],
}

impl PlanarFourBarTransmission {
    /// Construct a validated four-bar kinematic transmission Component.
    ///
    /// # Errors
    /// Returns [`KinematicsComponentError`] if link lengths or transmission
    /// floor are invalid.
    pub fn new(
        linkage: PlanarFourBar,
        branch: BranchSign,
        min_transmission_sin: f64,
    ) -> Result<Self, KinematicsComponentError> {
        linkage.validate()?;
        if !min_transmission_sin.is_finite()
            || min_transmission_sin <= 0.0
            || min_transmission_sin >= 1.0
        {
            return Err(KinematicsComponentError::InvalidParameter(
                "min_transmission_sin must lie in (0, 1)",
            ));
        }
        let ports = [
            PortSpec::power(
                sid("crank"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .expect("valid crank power port"),
            PortSpec::power(
                sid("rocker"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .expect("valid rocker power port"),
        ];
        Ok(Self {
            linkage,
            branch,
            min_transmission_sin,
            ports,
        })
    }

    /// Underlying [`PlanarFourBar`] link specification.
    #[must_use]
    pub const fn linkage(&self) -> &PlanarFourBar {
        &self.linkage
    }

    /// Configured assembly branch.
    #[must_use]
    pub const fn branch(&self) -> BranchSign {
        self.branch
    }

    /// Assemble a consistent initial [`FourBarLinkageState`] at `theta2_rad`,
    /// refusing infeasible or toggle-singular poses fail-closed.
    ///
    /// # Errors
    /// Returns [`KinematicsComponentError`] if loop closure fails or the
    /// transmission sine falls below `min_transmission_sin`.
    pub fn initial_state(&self, theta2_rad: f64) -> Result<FourBarLinkageState, KinematicsComponentError> {
        let asm = self.assemble_checked(theta2_rad)?;
        Ok(FourBarLinkageState {
            theta2_rad: asm.theta2_rad,
            theta3_rad: asm.theta3_rad,
            theta4_rad: asm.theta4_rad,
        })
    }

    /// Assemble and verify non-singularity at `theta2_rad`.
    pub fn assemble_checked(&self, theta2_rad: f64) -> Result<FourBarAssembly, KinematicsComponentError> {
        let asm = self.linkage.assemble_analytic(theta2_rad, self.branch)?;
        if !asm.transmission_sin.is_finite() || asm.transmission_sin < self.min_transmission_sin {
            return Err(KinematicsComponentError::ToggleSingularity {
                transmission_sin: asm.transmission_sin,
                floor: self.min_transmission_sin,
            });
        }
        Ok(asm)
    }

    /// Exact instantaneous velocity ratio `r = d(theta4)/d(theta2)` and its
    /// exact analytical derivative `dr/d(theta2)` from differentiating the
    /// vector loop closure equation `l2 e^{i th2} + l3 e^{i th3} = l1 + l4 e^{i th4}`.
    #[must_use]
    pub fn velocity_ratio_and_deriv(&self, asm: &FourBarAssembly) -> (f64, f64) {
        let a = asm.theta2_rad - asm.theta3_rad;
        let b = asm.theta4_rad - asm.theta3_rad;
        let sin_b = b.sin();
        let cos_b = b.cos();
        let u4 = (self.linkage.l2_crank * a.sin()) / (self.linkage.l4_rocker * sin_b);
        let u3 = (self.linkage.l2_crank * (asm.theta2_rad - asm.theta4_rad).sin())
            / (self.linkage.l3_coupler * sin_b);
        let du4_dth2 = (self.linkage.l2_crank * a.cos() * (1.0 - u3))
            / (self.linkage.l4_rocker * sin_b)
            - u4 * (cos_b / sin_b) * (u4 - u3);
        (u4, du4_dth2)
    }
}

impl Component for PlanarFourBarTransmission {
    type State = FourBarLinkageState;
    type Error = KinematicsComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::machine_slices::PlanarFourBarTransmission",
        state_family: "planar_four_bar_angles",
        schema_grammar: "{theta2_rad: f64, theta3_rad: f64, theta4_rad: f64}",
        codec_grammar: "3 canonical IEEE-754 u64 words [theta2, theta3, theta4]",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        words.push(canon_bits(state.theta2_rad));
        words.push(canon_bits(state.theta3_rad));
        words.push(canon_bits(state.theta4_rad));
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 3 {
            return None;
        }
        let s = FourBarLinkageState {
            theta2_rad: f64::from_bits(words[0]),
            theta3_rad: f64::from_bits(words[1]),
            theta4_rad: f64::from_bits(words[2]),
        };
        if s.theta2_rad.is_finite() && s.theta3_rad.is_finite() && s.theta4_rad.is_finite() {
            Some(s)
        } else {
            None
        }
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(canon_bits(self.linkage.l1_ground));
        words.push(canon_bits(self.linkage.l2_crank));
        words.push(canon_bits(self.linkage.l3_coupler));
        words.push(canon_bits(self.linkage.l4_rocker));
        words.push(match self.branch {
            BranchSign::Plus => 1,
            BranchSign::Minus => 2,
        });
        words.push(canon_bits(self.min_transmission_sin));
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if !(state.theta2_rad.is_finite()
            && state.theta3_rad.is_finite()
            && state.theta4_rad.is_finite())
        {
            return Err(KinematicsComponentError::NonFinite("state"));
        }
        Ok(0.0)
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
        check_step_inputs(dt_s, inputs, cx)?;
        if !old.theta2_rad.is_finite() {
            return Err(KinematicsComponentError::NonFinite("old.theta2_rad"));
        }
        let omega2 = inputs[0];
        let tau4 = inputs[1];
        let theta2_mid = old.theta2_rad + 0.5 * dt_s * omega2;
        let theta2_end = old.theta2_rad + dt_s * omega2;

        let asm_mid = self.assemble_checked(theta2_mid)?;
        let asm_end = self.assemble_checked(theta2_end)?;
        let (ratio, _) = self.velocity_ratio_and_deriv(&asm_mid);

        new.theta2_rad = theta2_end;
        new.theta3_rad = asm_end.theta3_rad;
        new.theta4_rad = asm_end.theta4_rad;

        outputs[0] = -ratio * tau4;
        outputs[1] = ratio * omega2;

        let power_scale = (ratio * omega2 * tau4).abs();
        let tol = 16.0 * f64::EPSILON * (1.0 + dt_s * power_scale);
        Ok(Proposal::Step(Receipt::lossless(0.0, tol)))
    }
}

impl PortTangent for PlanarFourBarTransmission {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_inputs(dt_s, inputs, cx)?;
        let omega2 = inputs[0];
        let tau4 = inputs[1];
        let theta2_mid = old.theta2_rad + 0.5 * dt_s * omega2;
        let asm_mid = self.assemble_checked(theta2_mid)?;
        let (r, dr_dth2) = self.velocity_ratio_and_deriv(&asm_mid);
        let dr_domega2 = dr_dth2 * 0.5 * dt_s;

        d_outputs[0] = -(dr_domega2 * tau4) * d_inputs[0] - r * d_inputs[1];
        d_outputs[1] = (r + dr_domega2 * omega2) * d_inputs[0];
        Ok(())
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_inputs(dt_s, inputs, cx)?;
        let omega2 = inputs[0];
        let tau4 = inputs[1];
        let theta2_mid = old.theta2_rad + 0.5 * dt_s * omega2;
        let asm_mid = self.assemble_checked(theta2_mid)?;
        let (r, dr_dth2) = self.velocity_ratio_and_deriv(&asm_mid);
        let dr_domega2 = dr_dth2 * 0.5 * dt_s;

        bar_inputs[0] = -(dr_domega2 * tau4) * bar_outputs[0]
            + (r + dr_domega2 * omega2) * bar_outputs[1];
        bar_inputs[1] = -r * bar_outputs[0];
        Ok(())
    }
}

/// Kinematic state of a [`CamFollowerTransmission`] Component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CamFollowerState {
    /// Cam shaft angle [rad].
    pub theta_rad: f64,
    /// Follower lift `L(theta)` [m].
    pub lift_m: f64,
}

/// Exact lossless rotary-to-translational modulated transformer wrapping
/// [`fs_kinematics::joints::CamProfileLaw`].
///
/// Ports:
/// - `cam` (`RotationalTorqueAngularVelocity`, `FlowIn`): receives cam angular
///   velocity `omega` [rad/s] and returns reflected cam torque `tau = -L'(theta_mid) * F` [N·m].
/// - `follower` (`TranslationalForceVelocity`, `EffortIn`): receives follower
///   force `F` [N] and returns follower velocity `v = L'(theta_mid) * omega` [m/s].
#[derive(Debug, Clone)]
pub struct CamFollowerTransmission {
    profile: CamProfileLaw,
    ports: [PortSpec; 2],
}

impl CamFollowerTransmission {
    /// Construct a validated cam-follower kinematic transmission Component.
    ///
    /// # Errors
    /// Returns [`KinematicsComponentError`] if `profile.validate()` fails.
    pub fn new(profile: CamProfileLaw) -> Result<Self, KinematicsComponentError> {
        profile.validate()?;
        let ports = [
            PortSpec::power(
                sid("cam"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .expect("valid cam power port"),
            PortSpec::power(
                sid("follower"),
                PortKind::MechanicalForceVelocity,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .expect("valid follower power port"),
        ];
        Ok(Self { profile, ports })
    }

    /// Evaluate the underlying [`CamProfileLaw`] at `theta_rad`.
    ///
    /// # Errors
    /// Returns [`KinematicsComponentError`] if evaluation fails.
    pub fn evaluate_profile(
        &self,
        theta_rad: f64,
    ) -> Result<CamKinematicsExport, KinematicsComponentError> {
        Ok(self.profile.evaluate(theta_rad)?)
    }

    /// Construct a consistent initial [`CamFollowerState`] at `theta_rad`.
    ///
    /// # Errors
    /// Returns [`KinematicsComponentError`] if `theta_rad` is invalid.
    pub fn initial_state(&self, theta_rad: f64) -> Result<CamFollowerState, KinematicsComponentError> {
        let eval = self.profile.evaluate(theta_rad)?;
        Ok(CamFollowerState {
            theta_rad,
            lift_m: eval.lift_m,
        })
    }
}

impl Component for CamFollowerTransmission {
    type State = CamFollowerState;
    type Error = KinematicsComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::machine_slices::CamFollowerTransmission",
        state_family: "cam_follower_pose",
        schema_grammar: "{theta_rad: f64, lift_m: f64}",
        codec_grammar: "2 canonical IEEE-754 u64 words [theta_rad, lift_m]",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        words.push(canon_bits(state.theta_rad));
        words.push(canon_bits(state.lift_m));
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 2 {
            return None;
        }
        let s = CamFollowerState {
            theta_rad: f64::from_bits(words[0]),
            lift_m: f64::from_bits(words[1]),
        };
        if s.theta_rad.is_finite() && s.lift_m.is_finite() {
            Some(s)
        } else {
            None
        }
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        match self.profile {
            CamProfileLaw::Harmonic {
                lift_m,
                rise_angle_rad,
            } => {
                words.push(1);
                words.push(canon_bits(lift_m));
                words.push(canon_bits(rise_angle_rad));
            }
            CamProfileLaw::Cycloidal {
                lift_m,
                rise_angle_rad,
            } => {
                words.push(2);
                words.push(canon_bits(lift_m));
                words.push(canon_bits(rise_angle_rad));
            }
            CamProfileLaw::Polynomial345 {
                lift_m,
                rise_angle_rad,
            } => {
                words.push(3);
                words.push(canon_bits(lift_m));
                words.push(canon_bits(rise_angle_rad));
            }
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if !(state.theta_rad.is_finite() && state.lift_m.is_finite()) {
            return Err(KinematicsComponentError::NonFinite("state"));
        }
        Ok(0.0)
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
        check_step_inputs(dt_s, inputs, cx)?;
        if !old.theta_rad.is_finite() {
            return Err(KinematicsComponentError::NonFinite("old.theta_rad"));
        }
        let omega = inputs[0];
        let force_n = inputs[1];
        let theta_mid = old.theta_rad + 0.5 * dt_s * omega;
        let theta_end = old.theta_rad + dt_s * omega;

        let eval_mid = self.profile.evaluate(theta_mid)?;
        let eval_end = self.profile.evaluate(theta_end)?;
        let vel_ratio = eval_mid.velocity_m_per_rad;

        new.theta_rad = theta_end;
        new.lift_m = eval_end.lift_m;

        outputs[0] = -vel_ratio * force_n;
        outputs[1] = vel_ratio * omega;

        let power_scale = (vel_ratio * omega * force_n).abs();
        let tol = 16.0 * f64::EPSILON * (1.0 + dt_s * power_scale);
        Ok(Proposal::Step(Receipt::lossless(0.0, tol)))
    }
}

impl PortTangent for CamFollowerTransmission {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_inputs(dt_s, inputs, cx)?;
        let omega = inputs[0];
        let force_n = inputs[1];
        let theta_mid = old.theta_rad + 0.5 * dt_s * omega;
        let eval_mid = self.profile.evaluate(theta_mid)?;
        let v = eval_mid.velocity_m_per_rad;
        let dv_domega = eval_mid.acceleration_m_per_rad2 * 0.5 * dt_s;

        d_outputs[0] = -(dv_domega * force_n) * d_inputs[0] - v * d_inputs[1];
        d_outputs[1] = (v + dv_domega * omega) * d_inputs[0];
        Ok(())
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_inputs(dt_s, inputs, cx)?;
        let omega = inputs[0];
        let force_n = inputs[1];
        let theta_mid = old.theta_rad + 0.5 * dt_s * omega;
        let eval_mid = self.profile.evaluate(theta_mid)?;
        let v = eval_mid.velocity_m_per_rad;
        let dv_domega = eval_mid.acceleration_m_per_rad2 * 0.5 * dt_s;

        bar_inputs[0] = -(dv_domega * force_n) * bar_outputs[0]
            + (v + dv_domega * omega) * bar_outputs[1];
        bar_inputs[1] = -v * bar_outputs[0];
        Ok(())
    }
}
