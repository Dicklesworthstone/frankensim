//! Frozen `fs-ports::Component` v1 wrapper for BEMT and Carpenter–Fridovich dynamic inflow.
//!
//! Bead `frankensim-rc-1109-root-3gc12.11.20.4`.
//!
//! # Port contract
//!
//! | Index | Id | Carrier / role | Width | Receives | Returns |
//! | --- | --- | --- | --- | --- | --- |
//! | 0 | `shaft` | Rotational, `FlowIn` | 1 | `-Omega` [rad/s] | `-Q` (opposing aero torque) [N·m] |
//! | 1 | `mount` | Mechanical, `FlowIn` | 1 | `-v_axial` [m/s] | `+T` (forward thrust) [N] |
//! | 2 | `wind` | Mechanical, `FlowIn` | 1 | `+v_wind` (headwind) [m/s] | `-T` (reaction on air) [N] |
//! | 3 | `heat` | Heat, `EffortIn` | 1 | `T_amb` [K] | `-P_diss` (loss heat out) [W] |
//! | 4 | `loads` | `SignalOut` | 3 | — | `[T, Q, v_i]` |
//! | 5 (opt-in) | `wake` | Mechanical, `EffortIn` | 1 | external wake force [N] | midpoint `v_i` [m/s] |
//!
//! Power entering the rotor across the three mechanical ports is:
//! `(-Q)*(-Omega) + (+T)*(-v_axial) + (-T)*(+v_wind) = Q*Omega - T*(v_axial + v_wind)`.
//!
//! [`RotorComponent::dynamic_inflow_with_wake`] additionally exposes the uniform
//! wake coordinate as a power port. Its input adds to blade thrust in the wake
//! momentum equation, while its output is the same midpoint induction used by
//! the blade/wake solve. The extra entering power is `F_wake * v_i_mid`; `loads[2]`
//! continues to report the accepted endpoint induction. A receiver can therefore
//! return its reaction load through an ordinary power map without changing the
//! blade thrust or shaft torque into a combined blade-plus-receiver load.
//!
//! Blade/hub rotational inertia is **not** owned here — attach a kernel rotational
//! inertia (`fs_system::elements::Mass::in_domain(RotationalTorqueAngularVelocity, I)`)
//! to `shaft`.
//!
//! # Energy and Second-Law closure
//!
//! In [`RotorInflowMode::DynamicInflow`], the state is the uniform Carpenter–Fridovich
//! induced axial velocity `v_i` with apparent-air-mass kinetic energy
//! `E(v_i) = 0.5 * m_a * v_i^2`, `m_a = (8/3) * rho * R^3`. Stepping by implicit midpoint
//! reuses [`UniformAxialInflow::step_rotor_with_load_checkpointed`] and gives the mechanical-to-wake-to-heat balance:
//!
//! `Q*Omega - T*V_rel + F_wake*v_i_mid - dE/dt
//!  = P_profile + 2*rho*A*v_i_mid^2*(V_rel + v_i_mid) >= 0`.
//!
//! `F_wake = 0` when the optional wake port is absent. With [`RotorComponent::finite_blades`] the right side also has
//! `sum dT (w - v_i_mid) >= 0`, the energy of the tip vortices, with `w` the induced velocity a section meets.
//!
//! In [`RotorInflowMode::QuasiSteady`], no wake energy is stored (`E = 0`) and each radial
//! station reuses `StationProblem::solve` (scalar Picard-plus-secant) without heap
//! allocation, so `P_diss = Q*Omega - T*V_rel >= 0`.
//!
//! Both modes admit a stationary shaft (`Omega = 0`) in normal axial flow. The
//! same section law supplies blade drag and windmilling torque at `phi = pi/2`;
//! the selected section must admit that incidence and local Reynolds number.
//! Exact local rest gives zero loads without querying an undefined incidence.
//! Stored wake continues to load stationary blades even in still ambient air.
//!
//! # `PortTangent` omission
//!
//! `PortTangent` is intentionally omitted on this first v1 binding because arbitrary
//! [`RotorInput`] closures (including residual tables and stalled local brackets) do not
//! expose section partial derivatives `(∂cl/∂α, ∂cd/∂α, ∂cl/∂Re, ∂cd/∂Re)`. Callers using
//! `fs-system` `InterfaceNewton` obtain tangents through the kernel's smooth port probe.

#![deny(unsafe_code)]

use core::fmt;
use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{
    Class, Component, ContractViolation, PortRole, PortSpec, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};

use crate::dynamic_inflow::{AxialFlow, UniformAxialInflow};
use crate::{Refusal, Rotor, RotorInput, StationProblem};

const ROTOR_STATE_TAG: u64 = 0x4653_4153_5254_5231; // "FSASRTR1"

/// Wake integration mode for [`RotorComponent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotorInflowMode {
    /// Carpenter–Fridovich uniform axial dynamic inflow with implicit midpoint (order 2).
    DynamicInflow,
    /// Stateless annular BEMT equilibrium via `StationProblem::solve` (zero wake storage).
    QuasiSteady,
}

/// Persistent wake state of [`RotorComponent`].
///
/// In [`RotorInflowMode::QuasiSteady`], `induced_mps` stays `0.0` and contributes zero
/// stored energy.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RotorInflowState {
    /// Uniform disk-induced axial velocity `v_i` [m/s].
    pub induced_mps: f64,
}

impl RotorInflowState {
    /// Create a dynamic-inflow state at the given uniform induced axial velocity [m/s].
    #[must_use]
    pub const fn new(induced_mps: f64) -> Self {
        Self { induced_mps }
    }
}

/// Typed refusal from constructing or stepping [`RotorComponent`].
#[derive(Clone, Debug, PartialEq)]
pub enum RotorComponentError {
    /// Invalid input dimension, timestep, reversed blade spin, or invalid state.
    Invalid(&'static str),
    /// Non-finite state or port value.
    NonFinite,
    /// Heat-port ambient temperature must be strictly positive and finite [K].
    TemperatureOutOfDomain(f64),
    /// Coupled implicit-midpoint wake balance did not converge or failed Second Law.
    MidpointDidNotConverge(&'static str),
    /// Cancellation requested through `Cx`.
    Cancelled,
    /// Native `fs-airscrew` geometry, section, or wake-domain refusal.
    Refused(Refusal),
    /// Fixed port declaration refused by `fs-ports`.
    Port(ContractViolation),
}

impl fmt::Display for RotorComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "invalid rotor component input or state: {msg}"),
            Self::NonFinite => f.write_str("non-finite rotor component state or port value"),
            Self::TemperatureOutOfDomain(t) => {
                write!(
                    f,
                    "rotor heat-port ambient temperature out of domain: {t} K"
                )
            }
            Self::MidpointDidNotConverge(msg) => {
                write!(f, "rotor dynamic-inflow midpoint solve failed: {msg}")
            }
            Self::Cancelled => f.write_str("rotor component step cancelled"),
            Self::Refused(err) => write!(f, "fs-airscrew refusal [{}]: {}", err.code, err.message),
            Self::Port(err) => write!(f, "rotor port build error: {err}"),
        }
    }
}

impl std::error::Error for RotorComponentError {}

impl From<Refusal> for RotorComponentError {
    fn from(value: Refusal) -> Self {
        Self::Refused(value)
    }
}

impl From<ContractViolation> for RotorComponentError {
    fn from(value: ContractViolation) -> Self {
        Self::Port(value)
    }
}

fn stable_id(name: &'static str) -> Result<StableId, RotorComponentError> {
    StableId::new(name).map_err(|_| RotorComponentError::Invalid("invalid static port identifier"))
}

fn build_ports() -> Result<[PortSpec; 6], RotorComponentError> {
    let one = NonZeroUsize::new(1).expect("1 > 0");
    let three = NonZeroUsize::new(3).expect("3 > 0");
    Ok([
        PortSpec::power(
            stable_id("shaft")?,
            PortKind::RotationalTorqueAngularVelocity,
            PortRole::FlowIn,
            one,
        )?,
        PortSpec::power(
            stable_id("mount")?,
            PortKind::MechanicalForceVelocity,
            PortRole::FlowIn,
            one,
        )?,
        PortSpec::power(
            stable_id("wind")?,
            PortKind::MechanicalForceVelocity,
            PortRole::FlowIn,
            one,
        )?,
        PortSpec::heat(stable_id("heat")?, PortRole::EffortIn)?,
        PortSpec::signal_out(stable_id("loads")?, three),
        PortSpec::power(
            stable_id("wake")?,
            PortKind::MechanicalForceVelocity,
            PortRole::EffortIn,
            one,
        )?,
    ])
}

/// Composable `fs-ports::Component` v1 rotor owner over any [`RotorInput`].
///
/// Supports both transient uniform dynamic inflow ([`RotorComponent::dynamic_inflow`])
/// and stateless annular BEMT ([`RotorComponent::quasi_steady`]). Warm steps perform
/// zero heap allocations on the success path.
#[derive(Clone, Debug)]
pub struct RotorComponent<R: RotorInput = Rotor> {
    input: R,
    inflow: UniformAxialInflow,
    mode: RotorInflowMode,
    ports: [PortSpec; 6],
    enable_wake_port: bool,
}

impl<R: RotorInput> RotorComponent<R> {
    /// Construct a rotor component with the selected wake mode at fixed air density [kg/m³].
    ///
    /// # Errors
    /// Refuses invalid rotor geometry or non-positive/non-finite air density.
    pub fn new(
        input: R,
        density_kg_m3: f64,
        mode: RotorInflowMode,
    ) -> Result<Self, RotorComponentError> {
        let geom = input.geometry();
        geom.admit()?;
        if let Some(r_hub) = input.hub_radius_ratio()
            && !(r_hub.is_finite() && r_hub >= 0.0 && r_hub < geom.stations[0].r_over_r)
        {
            return Err(RotorComponentError::Invalid(
                "hub_radius_ratio must be finite, nonnegative, and strictly below first station r/R",
            ));
        }
        let inflow = UniformAxialInflow::new(geom.radius_m, density_kg_m3)?;
        let ports = build_ports()?;
        Ok(Self {
            input,
            inflow,
            mode,
            ports,
            enable_wake_port: false,
        })
    }

    /// Construct a transient Carpenter–Fridovich dynamic-inflow rotor component.
    ///
    /// # Errors
    /// Same as [`Self::new`].
    pub fn dynamic_inflow(input: R, density_kg_m3: f64) -> Result<Self, RotorComponentError> {
        Self::new(input, density_kg_m3, RotorInflowMode::DynamicInflow)
    }

    /// Construct a dynamic-inflow rotor with a power-conjugate wake port.
    ///
    /// The additional `wake` port receives a finite signed generalized force [N],
    /// positive into the uniform induced-velocity coordinate, and returns the
    /// implicit-midpoint induced speed [m/s]. Blade thrust and torque remain
    /// separately reported on the existing ports. The five default ports retain
    /// their order; the additional input and output are appended.
    ///
    /// For a strip velocity map `incident = A * v_i_mid`, connect this port to a
    /// receiver's `FlowIn` incident port with the kernel power-map coefficient
    /// `-A`. A receiver returning `-F_strip` then loads the wake with `A^T F_strip`.
    /// This exchanges work at the same midpoint used by the wake integrator.
    ///
    /// # Errors
    /// Same as [`Self::new`].
    pub fn dynamic_inflow_with_wake(
        input: R,
        density_kg_m3: f64,
    ) -> Result<Self, RotorComponentError> {
        let mut component = Self::dynamic_inflow(input, density_kg_m3)?;
        component.enable_wake_port = true;
        Ok(component)
    }

    /// Construct a stateless quasi-steady annular BEMT rotor component.
    ///
    /// # Errors
    /// Same as [`Self::new`].
    pub fn quasi_steady(input: R, density_kg_m3: f64) -> Result<Self, RotorComponentError> {
        Self::new(input, density_kg_m3, RotorInflowMode::QuasiSteady)
    }

    /// The same rotor with its uniform wake's momentum law stated over `flow`. The quasi-steady mode
    /// solves each annulus on its own and keeps the normal slipstream.
    #[must_use]
    pub fn over(mut self, flow: AxialFlow) -> Self {
        self.inflow = self.inflow.over(flow);
        self
    }

    /// The same rotor with the tip and root loss of finitely many blades in its dynamic inflow
    /// ([`UniformAxialInflow::finite_blades`]). The quasi-steady mode always has it.
    #[must_use]
    pub fn finite_blades(mut self) -> Self {
        self.inflow = self.inflow.finite_blades();
        self
    }

    /// Fixed underlying geometry and section law.
    #[must_use]
    pub const fn input(&self) -> &R {
        &self.input
    }

    /// Underlying constant-density uniform disk geometry and apparent air mass.
    #[must_use]
    pub const fn inflow(&self) -> UniformAxialInflow {
        self.inflow
    }

    /// Active wake integration mode.
    #[must_use]
    pub const fn mode(&self) -> RotorInflowMode {
        self.mode
    }

    #[inline]
    fn root_radius_ratio(&self) -> f64 {
        self.input
            .hub_radius_ratio()
            .unwrap_or_else(|| self.input.geometry().stations[0].r_over_r * 0.8)
    }

    #[inline]
    fn station_width_m(&self, index: usize) -> f64 {
        let rotor = self.input.geometry();
        if index == 0 {
            let low = self.root_radius_ratio();
            let high = if rotor.stations.len() == 1 {
                1.0
            } else {
                (rotor.stations[0].r_over_r + rotor.stations[1].r_over_r) / 2.0
            };
            (high - low) * rotor.radius_m
        } else {
            rotor.station_width_m(index)
        }
    }

    /// Solve stateless annular BEMT across all stations using `StationProblem::solve`
    /// directly without heap allocation.
    fn solve_quasi_steady(
        &self,
        v_rel: f64,
        omega: f64,
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, f64), RotorComponentError> {
        if omega == 0.0 && v_rel == 0.0 {
            return Ok((0.0, 0.0, 0.0));
        }
        let rotor = self.input.geometry();
        let rho = self.inflow.density_kg_m3();
        let root_radius = self.root_radius_ratio() * rotor.radius_m;
        // For a stopped rotor in forward axial flow, thrust is purely braking drag (T <= 0),
        // so every admitted station root satisfies w <= 0; start on the braking side at 0.0
        // (while keeping 0.1 * max(v_rel, 1.0) for omega > 0 for 0-ULP parity with bemt_solve).
        let mut warm = if omega == 0.0 {
            0.0
        } else {
            0.1 * v_rel.max(1.0)
        };
        let mut thrust_n = 0.0_f64;
        let mut torque_nm = 0.0_f64;
        let mut w_weighted = 0.0_f64;
        let mut span_sum = 0.0_f64;
        for (index, station) in rotor.stations.iter().enumerate() {
            cx.checkpoint()
                .map_err(|_| RotorComponentError::Cancelled)?;
            let radius = station.r_over_r * rotor.radius_m;
            let problem = StationProblem {
                rotor: &self.input,
                station,
                index,
                rho,
                axial: v_rel,
                tangential: omega * radius,
                radius,
                root_radius,
            };
            let (sample, _) = problem.solve(warm)?;
            warm = sample.w;
            let width = self.station_width_m(index);
            thrust_n += sample.thrust * width;
            torque_nm += sample.torque * width;
            w_weighted += sample.w * width;
            span_sum += width;
        }
        let w_mean = if span_sum > 0.0 {
            w_weighted / span_sum
        } else {
            0.0
        };
        if !thrust_n.is_finite() || !torque_nm.is_finite() || !w_mean.is_finite() {
            return Err(RotorComponentError::NonFinite);
        }
        Ok((thrust_n, torque_nm, w_mean))
    }
}

impl<R: RotorInput> Component for RotorComponent<R> {
    type State = RotorInflowState;
    type Error = RotorComponentError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs_airscrew::component::RotorComponent",
        state_family: "carpenter-fridovich-uniform-inflow-v1",
        schema_grammar: "induced_mps: f64 uniform axial disk inflow [m/s] (0.0 in quasi-steady mode)",
        codec_grammar: "2 u64 words: [tag, induced_mps.to_bits()]",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports[..if self.enable_wake_port { 6 } else { 5 }]
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, output_port: usize) -> u64 {
        if output_port < self.ports().len() {
            // The optional wake force is port5 (input scalar4). Ambient heat
            // temperature affects entropy only, not any port output.
            0b0111 | if self.enable_wake_port { 1 << 5 } else { 0 }
        } else {
            0
        }
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if !state.induced_mps.is_finite() {
            return Err(RotorComponentError::NonFinite);
        }
        match self.mode {
            RotorInflowMode::DynamicInflow => {
                let e =
                    0.5 * self.inflow.apparent_mass_kg() * state.induced_mps * state.induced_mps;
                if !e.is_finite() {
                    return Err(RotorComponentError::NonFinite);
                }
                Ok(e)
            }
            RotorInflowMode::QuasiSteady => Ok(0.0),
        }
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
        if cx.checkpoint().is_err() {
            return Err(RotorComponentError::Cancelled);
        }
        let extra = usize::from(self.enable_wake_port);
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != 4 + extra
            || outputs.len() != 7 + extra
        {
            return Err(RotorComponentError::Invalid(
                "invalid RotorComponent step duration or port slice length",
            ));
        }
        if !old.induced_mps.is_finite() || !inputs.iter().all(|v| v.is_finite()) {
            return Err(RotorComponentError::NonFinite);
        }

        // Port signs (power entering component = effort * flow):
        //   shaft: receives -Omega, returns -Q  => power in = +Q * Omega
        //   mount: receives -v_axial, returns +T => power in = -T * v_axial
        //   wind:  receives +v_wind, returns -T  => power in = -T * v_wind
        let omega = if inputs[0] == 0.0 { 0.0 } else { -inputs[0] };
        let v_axial = if inputs[1] == 0.0 { 0.0 } else { -inputs[1] };
        let v_wind = inputs[2];
        let v_rel = v_axial + v_wind;
        let t_amb = inputs[3];
        let wake_load_n = if self.enable_wake_port {
            inputs[4]
        } else {
            0.0
        };

        let any_flow =
            self.mode == RotorInflowMode::DynamicInflow && self.inflow.flow() == AxialFlow::Any;
        if omega < 0.0 && !any_flow {
            return Err(RotorComponentError::Invalid(
                "reversed blade angular velocity (Omega < 0) is outside normal rotor domain",
            ));
        }
        if !v_rel.is_finite() || (v_rel < 0.0 && !any_flow) {
            return Err(RotorComponentError::Invalid(
                "reversed incident relative axial velocity (v_axial + v_wind < 0) refused",
            ));
        }
        if !(t_amb.is_finite() && t_amb > 0.0) {
            return Err(RotorComponentError::TemperatureOutOfDomain(t_amb));
        }

        let (v_new, v_report, v_mid, thrust_n, torque_nm, stored_change_j) = match self.mode {
            RotorInflowMode::DynamicInflow => {
                self.inflow.admit(v_rel, old.induced_mps)?;
                let step = self
                    .inflow
                    .step_rotor_with_load_checkpointed::<RotorComponentError>(
                        &self.input,
                        old.induced_mps,
                        v_rel,
                        omega,
                        wake_load_n,
                        dt_s,
                        || cx.checkpoint().map_err(|_| RotorComponentError::Cancelled),
                    )?;
                let v_new = step.inflow.induced_mps;
                let t_n = step.thrust_n;
                let q_nm = step.torque_nm;
                let m_a = self.inflow.apparent_mass_kg();
                let de = 0.5 * m_a * (v_new - old.induced_mps) * (v_new + old.induced_mps);
                (
                    v_new,
                    v_new,
                    step.inflow.midpoint_induced_mps,
                    t_n,
                    q_nm,
                    de,
                )
            }
            RotorInflowMode::QuasiSteady => {
                let (t_n, q_nm, w_mean) = self.solve_quasi_steady(v_rel, omega, cx)?;
                (0.0, w_mean, 0.0, t_n, q_nm, 0.0)
            }
        };

        let p_shaft = torque_nm * omega;
        let p_prop = thrust_n * v_rel;
        let p_wake = wake_load_n * v_mid;
        let p_mech_in = if wake_load_n == 0.0 {
            p_shaft - p_prop
        } else {
            p_shaft - p_prop + p_wake
        };
        let p_scale =
            (p_shaft.abs() + p_prop.abs() + (stored_change_j / dt_s).abs() + p_wake.abs()).max(1.0);
        let p_diss_raw = p_mech_in - stored_change_j / dt_s;
        let round_tol_w = 256.0 * f64::EPSILON * p_scale + 1.0e-12 * p_scale;
        if !p_diss_raw.is_finite() || p_diss_raw < -round_tol_w {
            return Err(RotorComponentError::MidpointDidNotConverge(
                "computed rotor dissipation is negative beyond roundoff tolerance",
            ));
        }
        let p_diss = p_diss_raw.max(0.0);
        let dissipated_j = p_diss * dt_s;
        let entropy_generated_j_per_k = if dissipated_j > 0.0 {
            dissipated_j / t_amb
        } else {
            0.0
        };
        let candidate = RotorInflowState {
            induced_mps: v_new,
        };
        let e_old = self.stored_energy_j(old)?.abs();
        let e_new = self.stored_energy_j(&candidate)?.abs();
        let e_scale = (dt_s * p_scale + e_old + e_new).max(1.0);
        let energy_tolerance_j = 1.0e-11 * e_scale + f64::MIN_POSITIVE;
        if !dissipated_j.is_finite()
            || !entropy_generated_j_per_k.is_finite()
            || !energy_tolerance_j.is_finite()
        {
            return Err(RotorComponentError::NonFinite);
        }

        *new = candidate;
        outputs[0] = -torque_nm;
        outputs[1] = thrust_n;
        outputs[2] = -thrust_n;
        outputs[3] = -p_diss;
        outputs[4] = thrust_n;
        outputs[5] = torque_nm;
        outputs[6] = v_report;
        if self.enable_wake_port {
            outputs[7] = v_mid;
        }

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if !state.induced_mps.is_finite() {
            return false;
        }
        words.push(ROTOR_STATE_TAG);
        words.push(state.induced_mps.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 2 || words[0] != ROTOR_STATE_TAG {
            return None;
        }
        let v = f64::from_bits(words[1]);
        v.is_finite().then_some(RotorInflowState { induced_mps: v })
    }
}
