//! Card-backed anchor / Swiss-lever escapement [`Component`].
//!
//! An [`Escapement`] joins an escape-wheel drive shaft (`escape`, rotational
//! `EffortIn`) to an oscillating balance wheel (`balance`, rotational `FlowIn`)
//! and a thermal port (`heat`, `EffortIn`) through the three horological
//! phases of each half-swing:
//!
//! 1. **Free arc** (`u < unlock_start` or `u >= impulse_end`): the escape
//!    wheel is locked (`omega_e = 0`), no torque acts on the balance, and zero
//!    heat is generated.
//! 2. **Unlocking** (`u in [unlock_start, unlock_end]`): the impulse pin moves
//!    the pallet stone out of lock against draw angle `delta` and Coulomb
//!    friction `mu` (sourced from an interface card during lowering). Draw
//!    causes reversible escape-wheel recoil `omega_e = -G * tan(delta) * |v|`
//!    returning work to the drive port, while Coulomb sliding loss
//!    `mu * G * tau_e * |v|` is routed to `heat`.
//! 3. **Impulse** (`u in [impulse_start, impulse_end]`): the escape tooth slides
//!    across the inclined pallet impulse plane (lift angle `alpha`, Coulomb
//!    friction `mu`), advancing the escape wheel by `omega_e = G * |v|` and
//!    delivering mechanical power `eta(alpha, mu) * tau_e * omega_e` to the
//!    balance with exact inclined-plane efficiency
//!    `eta(alpha, mu) = (1 - mu * tan(alpha)) / (1 + mu / tan(alpha))`, while
//!    routing `(1 - eta) * tau_e * omega_e` to `heat`.
//!
//! Each step integrates the exact angular overlap of `[max(u_0, progress), u_1]`
//! with the unlocking and impulse intervals, keeping the work per beat exact
//! independent of `dt` and preventing any tooth from delivering impulse twice
//! on a partial swing or stall. Once `u_1 >= impulse_end`, the tooth drops onto
//! the opposite pallet (`armed_dir` flips sign, `progress` resets to
//! `unlock_start`, and `beat_count` increments).
//!
//! No rate, amplitude, or isochronism constant appears in this element: steady
//! balance amplitude emerges from impulse-minus-unlocking work balancing pivot
//! damping, and escapement isochronism error emerges from the asymmetric
//! angular placement of unlocking and impulse around dead center (Airy 1826).

use core::f64::consts::FRAC_PI_2;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::PortKind;
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt, StageResidual,
};
use fs_qty::Dims;

use super::{
    ElementError, finite, heat, inputs_finite, nonnegative, port, positive, roundoff, temperature,
};

/// Geometric and tribological parameters of an [`Escapement`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EscapementParams {
    /// Directional balance angle [rad] where unlocking begins.
    pub unlock_start_rad: f64,
    /// Directional balance angle [rad] where unlocking ends (`>= unlock_start_rad`).
    pub unlock_end_rad: f64,
    /// Directional balance angle [rad] where impulse lift begins (`>= unlock_end_rad`).
    pub impulse_start_rad: f64,
    /// Directional balance angle [rad] where impulse lift ends and drop occurs
    /// (`> impulse_start_rad`).
    pub impulse_end_rad: f64,
    /// Pallet impulse-plane inclination angle `alpha` [rad] in `(0, pi/2)`.
    pub pallet_lift_angle_rad: f64,
    /// Pallet locking-face draw angle `delta` [rad] in `[0, pi/2)`. Zero is dead-beat.
    pub draw_angle_rad: f64,
    /// Kinematic angular ratio `G = d(theta_e) / d(theta_b) > 0` during impulse.
    pub gear_ratio: f64,
    /// Card-backed Coulomb friction coefficient `mu >= 0` on the pallet stone.
    /// Must satisfy `mu * tan(pallet_lift_angle_rad) < 1` (non-self-locking).
    pub friction_coeff: f64,
}

impl EscapementParams {
    /// Validate geometry and non-self-locking tribology, returning the exact
    /// inclined-plane impulse efficiency `eta in (0, 1]`.
    pub fn validate(&self) -> Result<f64, ElementError> {
        let u0 = finite("unlock_start_rad", self.unlock_start_rad)?;
        let u1 = finite("unlock_end_rad", self.unlock_end_rad)?;
        let i0 = finite("impulse_start_rad", self.impulse_start_rad)?;
        let i1 = finite("impulse_end_rad", self.impulse_end_rad)?;
        if u1 < u0 {
            return Err(ElementError::Parameter {
                name: "unlock_end_rad",
                value: u1,
            });
        }
        if i0 < u1 {
            return Err(ElementError::Parameter {
                name: "impulse_start_rad",
                value: i0,
            });
        }
        if i1 <= i0 {
            return Err(ElementError::Parameter {
                name: "impulse_end_rad",
                value: i1,
            });
        }
        let alpha = positive("pallet_lift_angle_rad", self.pallet_lift_angle_rad)?;
        if alpha >= FRAC_PI_2 {
            return Err(ElementError::Parameter {
                name: "pallet_lift_angle_rad",
                value: alpha,
            });
        }
        let delta = nonnegative("draw_angle_rad", self.draw_angle_rad)?;
        if delta >= FRAC_PI_2 {
            return Err(ElementError::Parameter {
                name: "draw_angle_rad",
                value: delta,
            });
        }
        let _ = positive("gear_ratio", self.gear_ratio)?;
        let mu = nonnegative("friction_coeff", self.friction_coeff)?;
        let tan_a = alpha.tan();
        if !tan_a.is_finite() || tan_a <= 0.0 || !delta.tan().is_finite() {
            return Err(ElementError::Parameter {
                name: "pallet_lift_angle_rad",
                value: alpha,
            });
        }
        let num = 1.0 - mu * tan_a;
        let den = 1.0 + mu / tan_a;
        if !(num > 0.0 && den.is_finite() && den > 0.0) {
            return Err(ElementError::Parameter {
                name: "friction_coeff",
                value: mu,
            });
        }
        Ok(num / den)
    }

    /// Inclined-plane impulse mechanical efficiency `eta(alpha, mu)`.
    #[must_use]
    pub fn impulse_efficiency(&self) -> f64 {
        let tan_a = self.pallet_lift_angle_rad.tan();
        (1.0 - self.friction_coeff * tan_a) / (1.0 + self.friction_coeff / tan_a)
    }

    /// Net mechanical work [J] delivered to the balance per completed beat at
    /// steady positive drive torque `drive_torque_n_m`.
    #[must_use]
    pub fn net_work_per_beat_j(&self, drive_torque_n_m: f64) -> f64 {
        let eta = self.impulse_efficiency();
        let l_imp = self.impulse_end_rad - self.impulse_start_rad;
        let l_unlock = self.unlock_end_rad - self.unlock_start_rad;
        let tan_d = self.draw_angle_rad.tan();
        self.gear_ratio
            * drive_torque_n_m
            * (eta * l_imp - (self.friction_coeff + tan_d) * l_unlock)
    }
}

/// Accepted kinematic and drop state of an [`Escapement`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EscapementState {
    balance_angle_rad: f64,
    escape_angle_rad: f64,
    progress_rad: f64,
    armed_dir: i8,
    beat_count: u64,
}

impl EscapementState {
    /// Construct an initial escapement state from the port-1 balance angle
    /// (`-theta_balance` on a `+1` common-flow hub) and the initial port-1 flow
    /// (`-omega_balance` on a `+1` common-flow hub).
    ///
    /// When the balance starts outside the impulse window, the pallet facing
    /// the return swing is armed with fresh progress (`unlock_start_rad`). When
    /// it starts inside the window with non-zero velocity, the pallet facing
    /// the first full return swing is armed so the very first full beat sweeps
    /// the entire unlocking and impulse arc cleanly; when released from rest
    /// inside the window, progress is clamped to the current angle so already
    /// passed arc cannot double-impulse.
    #[must_use]
    pub fn for_initial_motion(
        balance_angle_rad: f64,
        initial_port_flow_rad_s: f64,
        params: &EscapementParams,
    ) -> Self {
        let window = params
            .unlock_start_rad
            .abs()
            .max(params.impulse_end_rad.abs());
        let armed_dir: i8 = if balance_angle_rad > window {
            -1
        } else if balance_angle_rad < -window || initial_port_flow_rad_s < 0.0 {
            1
        } else if initial_port_flow_rad_s > 0.0 || balance_angle_rad > 0.0 {
            -1
        } else {
            1
        };
        let u0 = f64::from(armed_dir) * balance_angle_rad;
        let progress_rad = if initial_port_flow_rad_s == 0.0 {
            u0.clamp(params.unlock_start_rad, params.impulse_end_rad)
        } else {
            params.unlock_start_rad
        };
        Self {
            balance_angle_rad,
            escape_angle_rad: 0.0,
            progress_rad,
            armed_dir,
            beat_count: 0,
        }
    }

    /// Explicit state constructor for conformance tests and replay fixtures.
    ///
    /// # Errors
    /// Refuses non-finite angles, `armed_dir` outside `{-1, 1}`, or `progress_rad`
    /// outside `[params.unlock_start_rad, params.impulse_end_rad]`.
    pub fn new(
        balance_angle_rad: f64,
        escape_angle_rad: f64,
        progress_rad: f64,
        armed_dir: i8,
        beat_count: u64,
        params: &EscapementParams,
    ) -> Result<Self, ElementError> {
        let _ = finite("balance_angle_rad", balance_angle_rad)?;
        let _ = finite("escape_angle_rad", escape_angle_rad)?;
        let _ = finite("progress_rad", progress_rad)?;
        if armed_dir != 1 && armed_dir != -1 {
            return Err(ElementError::Parameter {
                name: "armed_dir",
                value: f64::from(armed_dir),
            });
        }
        if !(params.unlock_start_rad..=params.impulse_end_rad).contains(&progress_rad) {
            return Err(ElementError::Parameter {
                name: "progress_rad",
                value: progress_rad,
            });
        }
        Ok(Self {
            balance_angle_rad,
            escape_angle_rad,
            progress_rad,
            armed_dir,
            beat_count,
        })
    }

    /// Integrated port-1 balance angle [rad].
    #[must_use]
    pub const fn balance_angle_rad(&self) -> f64 {
        self.balance_angle_rad
    }

    /// Cumulative escape-wheel advance angle [rad].
    #[must_use]
    pub const fn escape_angle_rad(&self) -> f64 {
        self.escape_angle_rad
    }

    /// Monotonic high-water progress along the currently armed pallet [rad].
    #[must_use]
    pub const fn progress_rad(&self) -> f64 {
        self.progress_rad
    }

    /// Currently armed swing direction (`+1` or `-1`).
    #[must_use]
    pub const fn armed_dir(&self) -> i8 {
        self.armed_dir
    }

    /// Completed escape-tooth drops (ticks and tocks).
    #[must_use]
    pub const fn beat_count(&self) -> u64 {
        self.beat_count
    }
}

/// Three-port anchor / Swiss-lever escapement [`Component`].
#[derive(Debug, Clone)]
pub struct Escapement {
    params: EscapementParams,
    eta: f64,
    tan_delta: f64,
    card_hash: Option<[u8; 32]>,
    ports: [PortSpec; 3],
}

impl Escapement {
    /// Construct an escapement from validated physical parameters.
    ///
    /// # Errors
    /// Refuses non-finite angles, misordered intervals, non-positive lift span
    /// or gear ratio, negative friction, or self-locking pallet geometry
    /// (`mu * tan(pallet_lift_angle_rad) >= 1`).
    pub fn new(params: EscapementParams) -> Result<Self, ElementError> {
        let eta = params.validate()?;
        let tan_delta = params.draw_angle_rad.tan();
        Ok(Self {
            params,
            eta,
            tan_delta,
            card_hash: None,
            ports: [
                port(
                    "escape",
                    Some(PortKind::RotationalTorqueAngularVelocity),
                    PortRole::EffortIn,
                ),
                port(
                    "balance",
                    Some(PortKind::RotationalTorqueAngularVelocity),
                    PortRole::FlowIn,
                ),
                heat("heat", PortRole::EffortIn),
            ],
        })
    }

    /// Bind the content hash of the interface friction card that supplied
    /// `params.friction_coeff` into snapshot identity.
    #[must_use]
    pub const fn with_card_hash(mut self, hash: [u8; 32]) -> Self {
        self.card_hash = Some(hash);
        self
    }

    /// Physical parameters of this escapement.
    #[must_use]
    pub const fn params(&self) -> &EscapementParams {
        &self.params
    }

    /// Inclined-plane impulse efficiency `eta in (0, 1]`.
    #[must_use]
    pub const fn impulse_efficiency(&self) -> f64 {
        self.eta
    }

    fn validate_state(&self, old: &EscapementState) -> Result<(), ElementError> {
        let _ = finite("balance_angle_rad", old.balance_angle_rad)?;
        let _ = finite("escape_angle_rad", old.escape_angle_rad)?;
        let _ = finite("progress_rad", old.progress_rad)?;
        if old.armed_dir != 1 && old.armed_dir != -1 {
            return Err(ElementError::Parameter {
                name: "armed_dir",
                value: f64::from(old.armed_dir),
            });
        }
        if !(self.params.unlock_start_rad..=self.params.impulse_end_rad).contains(&old.progress_rad)
        {
            return Err(ElementError::Parameter {
                name: "progress_rad",
                value: old.progress_rad,
            });
        }
        Ok(())
    }

    /// Compute step kinematics, outputs, and exact partial derivatives.
    fn eval(&self, old: &EscapementState, dt_s: f64, inputs: &[f64]) -> Eval {
        let tau_e = inputs[0];
        let v = inputs[1];
        let s = f64::from(old.armed_dir);
        let du = s * dt_s * v;
        let u0 = s * old.balance_angle_rad;
        let u1 = u0 + du;
        let u_lo = u0.max(old.progress_rad);
        let p = &self.params;

        if !(tau_e > 0.0 && du > 0.0 && u1 > u_lo) {
            return Eval {
                omega_e: 0.0,
                tau_b_out: 0.0,
                loss_w: 0.0,
                work_scale_j: 0.0,
                d_omega_e_d_v: 0.0,
                d_tau_b_d_tau: 0.0,
                d_tau_b_d_v: 0.0,
                d_q_d_tau: 0.0,
                d_q_d_v: 0.0,
                u1,
                advanced: false,
            };
        }

        let l_unlock = overlap(u_lo, u1, p.unlock_start_rad, p.unlock_end_rad);
        let l_imp = overlap(u_lo, u1, p.impulse_start_rad, p.impulse_end_rad);

        let mu = p.friction_coeff;
        let g = p.gear_ratio;
        let eta = self.eta;
        let tan_d = self.tan_delta;
        let unlock_factor = mu + tan_d;

        let omega_e = g * (l_imp - tan_d * l_unlock) / dt_s;
        let n_work = unlock_factor * l_unlock - eta * l_imp;
        let tau_b_out = s * g * tau_e * (n_work / du);
        let loss_w = ((1.0 - eta) * l_imp + mu * l_unlock) * g * tau_e / dt_s;

        let work_scale_j = g * tau_e * (l_imp + unlock_factor * l_unlock);

        let d_l_unlock = if u1 > u_lo.max(p.unlock_start_rad) && u1 < p.unlock_end_rad {
            1.0
        } else {
            0.0
        };
        let d_l_imp = if u1 > u_lo.max(p.impulse_start_rad) && u1 < p.impulse_end_rad {
            1.0
        } else {
            0.0
        };
        let n_prime = unlock_factor * d_l_unlock - eta * d_l_imp;

        let d_omega_e_d_v = g * s * (d_l_imp - tan_d * d_l_unlock);
        let d_tau_b_d_tau = s * g * (n_work / du);
        let d_tau_b_d_v = g * tau_e * dt_s * (n_prime * du - n_work) / (du * du);
        let d_q_d_tau = -((1.0 - eta) * l_imp + mu * l_unlock) * g / dt_s;
        let d_q_d_v = -((1.0 - eta) * d_l_imp + mu * d_l_unlock) * g * tau_e * s;

        Eval {
            omega_e,
            tau_b_out,
            loss_w,
            work_scale_j,
            d_omega_e_d_v,
            d_tau_b_d_tau,
            d_tau_b_d_v,
            d_q_d_tau,
            d_q_d_v,
            u1,
            advanced: true,
        }
    }
}

struct Eval {
    omega_e: f64,
    tau_b_out: f64,
    loss_w: f64,
    work_scale_j: f64,
    d_omega_e_d_v: f64,
    d_tau_b_d_tau: f64,
    d_tau_b_d_v: f64,
    d_q_d_tau: f64,
    d_q_d_v: f64,
    u1: f64,
    advanced: bool,
}

#[inline]
fn overlap(lo: f64, hi: f64, a: f64, b: f64) -> f64 {
    (hi.min(b) - lo.max(a)).max(0.0)
}

impl Component for Escapement {
    type State = EscapementState;
    type Error = ElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::Escapement",
        state_family: "escapement-state",
        schema_grammar: "balance_angle_rad, escape_angle_rad, progress_rad finite f64; \
            progress_rad in [unlock_start_rad, impulse_end_rad]; armed_dir in {-1, +1}; \
            beat_count u64",
        codec_grammar: "five u64 words: balance_angle_rad bits, escape_angle_rad bits, \
            progress_rad bits, armed_dir tag (1 for +1, 0 for -1), beat_count",
        codec_version: 1,
    });

    fn encode_state(&self, state: &EscapementState, words: &mut Vec<u64>) -> bool {
        words.push(state.balance_angle_rad.to_bits());
        words.push(state.escape_angle_rad.to_bits());
        words.push(state.progress_rad.to_bits());
        words.push(u64::from(state.armed_dir == 1));
        words.push(state.beat_count);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<EscapementState> {
        let &[b, e, pr, dir, beats] = words else {
            return None;
        };
        let armed_dir = match dir {
            0 => -1_i8,
            1 => 1_i8,
            _ => return None,
        };
        EscapementState::new(
            f64::from_bits(b),
            f64::from_bits(e),
            f64::from_bits(pr),
            armed_dir,
            beats,
            &self.params,
        )
        .ok()
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let p = &self.params;
        words.push(p.unlock_start_rad.to_bits());
        words.push(p.unlock_end_rad.to_bits());
        words.push(p.impulse_start_rad.to_bits());
        words.push(p.impulse_end_rad.to_bits());
        words.push(p.pallet_lift_angle_rad.to_bits());
        words.push(p.draw_angle_rad.to_bits());
        words.push(p.gear_ratio.to_bits());
        words.push(p.friction_coeff.to_bits());
        match self.card_hash {
            Some(hash) => {
                words.push(1);
                for chunk in hash.as_chunks::<8>().0 {
                    words.push(u64::from_le_bytes(*chunk));
                }
            }
            None => words.push(0),
        }
    }

    fn state_dimensions(&self) -> Option<Dims> {
        Some(Dims::NONE)
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &EscapementState) -> Result<f64, ElementError> {
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &EscapementState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut EscapementState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ElementError> {
        cx.checkpoint()?;
        let _ = positive("dt_s", dt_s)?;
        inputs_finite(inputs)?;
        let kelvin = temperature(inputs[2])?;
        self.validate_state(old)?;
        let ev = self.eval(old, dt_s, inputs);
        let balance_angle_rad = old.balance_angle_rad + dt_s * inputs[1];
        let escape_angle_rad = old.escape_angle_rad + dt_s * ev.omega_e;
        let (armed_dir, progress_rad, beat_count) = if ev.advanced && ev.u1 > old.progress_rad {
            if ev.u1 >= self.params.impulse_end_rad {
                (
                    -old.armed_dir,
                    self.params.unlock_start_rad,
                    old.beat_count.saturating_add(1),
                )
            } else {
                (
                    old.armed_dir,
                    ev.u1
                        .clamp(self.params.unlock_start_rad, self.params.impulse_end_rad),
                    old.beat_count,
                )
            }
        } else {
            (old.armed_dir, old.progress_rad, old.beat_count)
        };
        *new = EscapementState {
            balance_angle_rad,
            escape_angle_rad,
            progress_rad,
            armed_dir,
            beat_count,
        };
        outputs[0] = ev.omega_e;
        outputs[1] = ev.tau_b_out;
        outputs[2] = -ev.loss_w;

        let dissipated_j = dt_s * ev.loss_w;
        let scale = (dt_s * inputs[0] * ev.omega_e).abs()
            + (dt_s * ev.tau_b_out * inputs[1]).abs()
            + dissipated_j
            + ev.work_scale_j;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / kelvin,
            energy_tolerance_j: roundoff(scale),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for Escapement {
    fn jvp(
        &self,
        old: &EscapementState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        let _ = positive("dt_s", dt_s)?;
        inputs_finite(inputs)?;
        inputs_finite(d_inputs)?;
        let _ = temperature(inputs[2])?;
        self.validate_state(old)?;
        let ev = self.eval(old, dt_s, inputs);
        d_outputs[0] = ev.d_omega_e_d_v * d_inputs[1];
        d_outputs[1] = ev.d_tau_b_d_tau * d_inputs[0] + ev.d_tau_b_d_v * d_inputs[1];
        d_outputs[2] = ev.d_q_d_tau * d_inputs[0] + ev.d_q_d_v * d_inputs[1];
        Ok(())
    }

    fn vjp(
        &self,
        old: &EscapementState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        let _ = positive("dt_s", dt_s)?;
        inputs_finite(inputs)?;
        inputs_finite(bar_outputs)?;
        let _ = temperature(inputs[2])?;
        self.validate_state(old)?;
        let ev = self.eval(old, dt_s, inputs);
        bar_inputs[0] = ev.d_tau_b_d_tau * bar_outputs[1] + ev.d_q_d_tau * bar_outputs[2];
        bar_inputs[1] = ev.d_omega_e_d_v * bar_outputs[0]
            + ev.d_tau_b_d_v * bar_outputs[1]
            + ev.d_q_d_v * bar_outputs[2];
        bar_inputs[2] = 0.0;
        Ok(())
    }
}

impl StageResidual for Escapement {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        _old: &EscapementState,
        _dt_s: f64,
        inputs: &[f64],
        _z: &mut [f64],
    ) -> Result<(), ElementError> {
        inputs_finite(inputs)?;
        let _ = temperature(inputs[2])?;
        Ok(())
    }

    fn residual(
        &self,
        old: &EscapementState,
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        _r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        let mut scratch = *old;
        self.propose(old, dt_s, inputs, &mut scratch, outputs, cx)?;
        Ok(())
    }

    fn jvp_z(
        &self,
        _old: &EscapementState,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp_z(
        &self,
        _old: &EscapementState,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _bar_r: &[f64],
        _bar_outputs: &[f64],
        _bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ElementError> {
        cx.checkpoint()?;
        Ok(())
    }

    fn accept(
        &self,
        old: &EscapementState,
        dt_s: f64,
        inputs: &[f64],
        _z: &[f64],
        new: &mut EscapementState,
        cx: &Cx<'_>,
    ) -> Result<Receipt, ElementError> {
        let mut outputs = [0.0; 3];
        match self.propose(old, dt_s, inputs, new, &mut outputs, cx)? {
            Proposal::Step(receipt) => Ok(receipt),
            Proposal::Shorten { .. } => unreachable!("Escapement never requests shortening"),
        }
    }
}
