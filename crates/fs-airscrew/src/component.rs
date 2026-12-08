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
//!
//! Power entering the rotor across the three mechanical ports is:
//! `(-Q)*(-Omega) + (+T)*(-v_axial) + (-T)*(+v_wind) = Q*Omega - T*(v_axial + v_wind)`.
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
//! gives exact mechanical-to-wake-to-heat balance:
//!
//! `Q*Omega - T*V_rel - dE/dt = P_profile + 2*rho*A*v_i_mid^2*(V_rel + v_i_mid) >= 0`.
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

use crate::dynamic_inflow::UniformAxialInflow;
use crate::{MAX_BRAKING_INDUCTION, Refusal, Rotor, RotorInput, StationProblem};

const ROTOR_STATE_TAG: u64 = 0x4653_4153_5254_5231; // "FSASRTR1"
const MAX_MIDPOINT_ITERS: usize = 80;
const MIDPOINT_REL_TOL: f64 = 1.0e-13;
const MAX_BRACKET_EXPANSIONS: usize = 24;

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
                write!(f, "rotor heat-port ambient temperature out of domain: {t} K")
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

fn build_ports() -> Result<[PortSpec; 5], RotorComponentError> {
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
    ports: [PortSpec; 5],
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
        })
    }

    /// Construct a transient Carpenter–Fridovich dynamic-inflow rotor component.
    ///
    /// # Errors
    /// Same as [`Self::new`].
    pub fn dynamic_inflow(input: R, density_kg_m3: f64) -> Result<Self, RotorComponentError> {
        Self::new(input, density_kg_m3, RotorInflowMode::DynamicInflow)
    }

    /// Construct a stateless quasi-steady annular BEMT rotor component.
    ///
    /// # Errors
    /// Same as [`Self::new`].
    pub fn quasi_steady(input: R, density_kg_m3: f64) -> Result<Self, RotorComponentError> {
        Self::new(input, density_kg_m3, RotorInflowMode::QuasiSteady)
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

    /// Integrate blade-element `(thrust_n, torque_nm)` at a uniform induced velocity without
    /// heap allocation, calling `StationProblem::blade_loads` directly.
    fn eval_uniform_loads(
        &self,
        v_rel: f64,
        v_induced: f64,
        omega: f64,
    ) -> Result<(f64, f64), RotorComponentError> {
        let rotor = self.input.geometry();
        let rho = self.inflow.density_kg_m3();
        let root_radius = self.root_radius_ratio() * rotor.radius_m;
        let mut thrust_n = 0.0_f64;
        let mut torque_nm = 0.0_f64;
        for (index, station) in rotor.stations.iter().enumerate() {
            let radius = station.r_over_r * rotor.radius_m;
            let loads = StationProblem {
                rotor: &self.input,
                station,
                index,
                rho,
                axial: v_rel,
                tangential: omega * radius,
                radius,
                root_radius,
            }
            .blade_loads(v_induced)?;
            let width = self.station_width_m(index);
            thrust_n += loads.thrust * width;
            torque_nm += loads.torque * width;
        }
        if !thrust_n.is_finite() || !torque_nm.is_finite() {
            return Err(RotorComponentError::NonFinite);
        }
        Ok((thrust_n, torque_nm))
    }

    /// Implicit-midpoint scalar residual for `v_mid = 0.5 * (v_old + v_new)`:
    /// `g(v_mid) = (2 * m_a / dt) * (v_mid - v_old) + 2 * rho * A * v_mid * (v_rel + v_mid) - T(v_mid)`.
    fn midpoint_residual(
        &self,
        v_old: f64,
        v_rel: f64,
        omega: f64,
        dt_s: f64,
        v_mid: f64,
    ) -> Result<(f64, f64, f64), RotorComponentError> {
        self.inflow.admit_flow(v_rel, v_mid)?;
        let (thrust_n, torque_nm) = self.eval_uniform_loads(v_rel, v_mid, omega)?;
        let m_a = self.inflow.apparent_mass_kg();
        let k_mom = 2.0 * self.inflow.density_kg_m3() * self.inflow.area_m2();
        let inertia_term = (2.0 * m_a / dt_s) * (v_mid - v_old);
        let flux_term = k_mom * v_mid * (v_rel + v_mid);
        let g = inertia_term + flux_term - thrust_n;
        if !g.is_finite() {
            return Err(RotorComponentError::NonFinite);
        }
        Ok((g, thrust_n, torque_nm))
    }

    /// Solve `g(v_mid) = 0` with zero heap allocations via bracketed Illinois regula falsi.
    fn solve_dynamic_midpoint(
        &self,
        v_old: f64,
        v_rel: f64,
        omega: f64,
        dt_s: f64,
        cx: &Cx<'_>,
    ) -> Result<(f64, f64, f64, f64), RotorComponentError> {
        let (g_old, t_old, q_old) = self.midpoint_residual(v_old, v_rel, omega, dt_s, v_old)?;
        let m_a = self.inflow.apparent_mass_kg();
        let scale0 = (t_old.abs() + (2.0 * m_a / dt_s) * (v_old.abs() + 1.0)).max(1.0);
        let tol = MIDPOINT_REL_TOL * scale0;
        if g_old.abs() <= tol {
            return Ok((v_old, v_old, t_old, q_old));
        }

        // Exact held-thrust midpoint root is an O(dt^2)-accurate seed (and exact in 1 eval
        // whenever thrust is independent of v_i, such as the hover tanh step). If held-thrust
        // `step_held` refuses (e.g. negative windmilling `t_old` crossing the braking limit if
        // held constant), fall directly into monotonic bracket expansion from `(v_old, g_old)`
        // rather than failing before searching `[v_min, v_old]`.
        let v_min = -MAX_BRAKING_INDUCTION * v_rel;
        let v_seed = self
            .inflow
            .step_held(v_old, v_rel, t_old, dt_s)
            .map_or(v_old, |s| s.midpoint_induced_mps)
            .max(v_min);

        let mut prev_v = v_old;
        let mut prev_g = g_old;
        let mut bracket = None;
        if (v_seed - v_old).abs() > 0.0 {
            let (g_seed, t_seed, q_seed) =
                self.midpoint_residual(v_old, v_rel, omega, dt_s, v_seed)?;
            if g_seed.abs() <= tol {
                let v_new = v_seed + (v_seed - v_old);
                self.inflow.admit_flow(v_rel, v_new)?;
                return Ok((v_new, v_seed, t_seed, q_seed));
            }
            if (g_old > 0.0) != (g_seed > 0.0) {
                bracket = Some(if v_old < v_seed {
                    (v_old, g_old, v_seed, g_seed)
                } else {
                    (v_seed, g_seed, v_old, g_old)
                });
            } else {
                prev_v = v_seed;
                prev_g = g_seed;
            }
        }
        let (mut lo, mut f_lo, mut hi, mut f_hi) = if let Some(b) = bracket {
            b
        } else {
            // Expand monotonically along the sign-descent direction until bracketed.
            let dir = if prev_g < 0.0 { 1.0 } else { -1.0 };
            let mut step_len = (prev_v - v_old).abs().max(0.05 * (v_old.abs() + v_rel + 1.0));
            let mut found = None;
            for _ in 0..MAX_BRACKET_EXPANSIONS {
                cx.checkpoint().map_err(|_| RotorComponentError::Cancelled)?;
                let cand = (prev_v + dir * step_len).max(v_min);
                if cand == prev_v {
                    break;
                }
                let (gc, tc, qc) = self.midpoint_residual(v_old, v_rel, omega, dt_s, cand)?;
                if gc.abs() <= tol {
                    let v_new = cand + (cand - v_old);
                    self.inflow.admit_flow(v_rel, v_new)?;
                    return Ok((v_new, cand, tc, qc));
                }
                if (prev_g > 0.0) != (gc > 0.0) {
                    found = Some(if prev_v < cand {
                        (prev_v, prev_g, cand, gc)
                    } else {
                        (cand, gc, prev_v, prev_g)
                    });
                    break;
                }
                prev_v = cand;
                prev_g = gc;
                step_len *= 2.0;
            }
            let Some(found_bracket) = found else {
                return Err(RotorComponentError::MidpointDidNotConverge(
                    "could not bracket normal-flow implicit-midpoint induction root",
                ));
            };
            found_bracket
        };

        // Illinois-modified regula falsi with bisection safeguard on bracket [lo, hi].
        let mut last_side = 0_i8;
        let mut best_v = 0.5 * (lo + hi);
        let mut best_g = f64::INFINITY;
        let mut best_t = t_old;
        let mut best_q = q_old;
        for _ in 0..MAX_MIDPOINT_ITERS {
            cx.checkpoint().map_err(|_| RotorComponentError::Cancelled)?;
            let span = hi - lo;
            if span <= 8.0 * f64::EPSILON * (lo.abs().max(hi.abs()).max(1.0)) {
                let mid = 0.5 * (lo + hi);
                let (gm, tm, qm) = self.midpoint_residual(v_old, v_rel, omega, dt_s, mid)?;
                if gm.abs() < best_g {
                    best_v = mid;
                    best_t = tm;
                    best_q = qm;
                }
                let v_new = best_v + (best_v - v_old);
                self.inflow.admit_flow(v_rel, v_new)?;
                return Ok((v_new, best_v, best_t, best_q));
            }
            let denom = f_hi - f_lo;
            let cand = if denom.is_finite() && denom.abs() > 0.0 {
                lo - (f_lo / denom) * span
            } else {
                0.5 * (lo + hi)
            };
            let v_try = if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
            let (gv, tv, qv) = self.midpoint_residual(v_old, v_rel, omega, dt_s, v_try)?;
            if gv.abs() < best_g {
                best_g = gv.abs();
                best_v = v_try;
                best_t = tv;
                best_q = qv;
            }
            if gv.abs() <= tol {
                let v_new = v_try + (v_try - v_old);
                self.inflow.admit_flow(v_rel, v_new)?;
                return Ok((v_new, v_try, tv, qv));
            }
            if (f_lo > 0.0) != (gv > 0.0) {
                hi = v_try;
                f_hi = gv;
                if last_side == -1 {
                    f_lo *= 0.5;
                }
                last_side = -1;
            } else {
                lo = v_try;
                f_lo = gv;
                if last_side == 1 {
                    f_hi *= 0.5;
                }
                last_side = 1;
            }
        }
        Err(RotorComponentError::MidpointDidNotConverge(
            "implicit-midpoint induction root exceeded 80 bracketed iterations",
        ))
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
            cx.checkpoint().map_err(|_| RotorComponentError::Cancelled)?;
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
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, output_port: usize) -> u64 {
        match output_port {
            // shaft (0), mount (1), wind (2), heat (3), loads (4) depend only on
            // mechanical flow inputs (shaft=0, mount=1, wind=2); ambient heat temperature (3)
            // enters entropy production only.
            0..=4 => 0b0111,
            _ => 0,
        }
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if !state.induced_mps.is_finite() {
            return Err(RotorComponentError::NonFinite);
        }
        match self.mode {
            RotorInflowMode::DynamicInflow => {
                let e = 0.5 * self.inflow.apparent_mass_kg() * state.induced_mps * state.induced_mps;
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
        if !(dt_s.is_finite() && dt_s > 0.0) || inputs.len() != 4 || outputs.len() != 7 {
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

        if omega < 0.0 {
            return Err(RotorComponentError::Invalid(
                "reversed blade angular velocity (Omega < 0) is outside normal rotor domain",
            ));
        }
        if !v_rel.is_finite() || v_rel < 0.0 {
            return Err(RotorComponentError::Invalid(
                "reversed incident relative axial velocity (v_axial + v_wind < 0) refused",
            ));
        }
        if !(t_amb.is_finite() && t_amb > 0.0) {
            return Err(RotorComponentError::TemperatureOutOfDomain(t_amb));
        }

        let (v_new, v_report, thrust_n, torque_nm, stored_change_j) = match self.mode {
            RotorInflowMode::DynamicInflow => {
                self.inflow.admit_flow(v_rel, old.induced_mps)?;
                let (v_new, _v_mid, t_n, q_nm) =
                    self.solve_dynamic_midpoint(old.induced_mps, v_rel, omega, dt_s, cx)?;
                let m_a = self.inflow.apparent_mass_kg();
                let de = 0.5 * m_a * (v_new - old.induced_mps) * (v_new + old.induced_mps);
                (v_new, v_new, t_n, q_nm, de)
            }
            RotorInflowMode::QuasiSteady => {
                let (t_n, q_nm, w_mean) = self.solve_quasi_steady(v_rel, omega, cx)?;
                (0.0, w_mean, t_n, q_nm, 0.0)
            }
        };

        let p_shaft = torque_nm * omega;
        let p_prop = thrust_n * v_rel;
        let p_mech_in = p_shaft - p_prop;
        let p_scale = (p_shaft.abs() + p_prop.abs() + (stored_change_j / dt_s).abs()).max(1.0);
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

        new.induced_mps = v_new;
        outputs[0] = -torque_nm;
        outputs[1] = thrust_n;
        outputs[2] = -thrust_n;
        outputs[3] = -p_diss;
        outputs[4] = thrust_n;
        outputs[5] = torque_nm;
        outputs[6] = v_report;

        let e_scale = (dt_s * p_scale
            + self.stored_energy_j(old)?.abs()
            + self.stored_energy_j(new)?.abs())
        .max(1.0);
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 1.0e-11 * e_scale + f64::MIN_POSITIVE,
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
