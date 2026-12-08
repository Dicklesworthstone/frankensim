//! Johnson--Kendall--Roberts adhesive normal contact behind the frozen
//! `fs-ports::Component` v1 contract (`JkrAdhesion`, bead
//! `frankensim-rc-1109-root-3gc12.9.3`).
//!
//! Wraps the source-bound [`SourceJkrSphereContact`] leaf owner (`fs-contact`)
//! with two mechanical ends (`a`, `b`), a thermal port (`heat`) receiving
//! contact temperature and exporting snap-in / snap-out jump dissipation, and
//! two signal outputs (`reaction_n` for signed normal force, `repulsive_n` for
//! the positive Hertz repulsive component that feeds `Slider::loaded_by_signal`
//! under adhesive friction).
//!
//! # Exact work & snap-heat accounting
//!
//! Approach (indentation) evolves as `delta_new = delta_old + dt_s * (flow_a - flow_b)`.
//! [`SourceJkrSphereContact::advance_monotone`] resolves branch transitions
//! (`Detached -> Attached` snap-in at `delta = 0`, releasing `-U_attached(0)`;
//! `Attached -> Detached` snap-out at `delta_s = -3 a_s^2 / R`, releasing
//! `2.4 * energy_scale_j`), exact smooth work `W = integral F d(delta)`, and
//! exact reversible energy `U` (including surface energy).
//!
//! The mechanical effort is the work-conjugate path mean `F_mean = W / d_delta`
//! (or `F(delta)` when `d_delta == 0`), so `F_mean * d_delta - E_snap == U_new - U_old`
//! to floating-point precision on smooth segments, snap-in, and snap-out alike.
//! Warm accepted steps allocate zero heap bytes.

#![deny(unsafe_code)]

use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{Class, Component, LoadLine, PortRole, PortSpec, Proposal, Receipt};
use fs_ports::{PortKind, StableId};

use super::{JkrBranch, JkrError, JkrState, SourceJkrSphereContact};

/// Codec magic/version tag for [`JkrAdhesionState`].
const STATE_CODEC_TAG: u64 = 0x4653_4A4B_5241_0001;

/// Accepted Markov state of a [`JkrAdhesion`] contact (`Copy`, zero-alloc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JkrAdhesionState {
    /// Immutable branch and indentation token owned by [`SourceJkrSphereContact`].
    pub contact: JkrState,
    /// Signed normal reaction [N] at the accepted endpoint (positive compression,
    /// negative adhesive tension).
    pub reaction_n: f64,
}

/// Source-bound JKR adhesive sphere/half-space contact [`Component`] v1.
#[derive(Debug, Clone)]
pub struct JkrAdhesion {
    contact: SourceJkrSphereContact,
    ports: [PortSpec; 5],
}

impl JkrAdhesion {
    /// Put an admitted [`SourceJkrSphereContact`] behind the frozen `Component`
    /// v1 contract.
    ///
    /// Ports in order:
    /// 0. `a` (`MechanicalForceVelocity`, `FlowIn`, width 1)
    /// 1. `b` (`MechanicalForceVelocity`, `FlowIn`, width 1)
    /// 2. `heat` (`Heat`, `EffortIn`, width 1): exports `-E_snap / dt_s` [W]
    /// 3. `reaction_n` (`SignalOut`, width 1, N): signed normal force `F`
    /// 4. `repulsive_n` (`SignalOut`, width 1, N): positive Hertz repulsive force
    #[must_use]
    pub fn new(contact: SourceJkrSphereContact) -> Self {
        let port_a = PortSpec::power(
            StableId::new("a").expect("valid port id a"),
            PortKind::MechanicalForceVelocity,
            PortRole::FlowIn,
            NonZeroUsize::MIN,
        )
        .expect("valid mechanical port a");
        let port_b = PortSpec::power(
            StableId::new("b").expect("valid port id b"),
            PortKind::MechanicalForceVelocity,
            PortRole::FlowIn,
            NonZeroUsize::MIN,
        )
        .expect("valid mechanical port b");
        let port_heat = PortSpec::heat(
            StableId::new("heat").expect("valid port id heat"),
            PortRole::EffortIn,
        )
        .expect("valid heat port");
        let port_reaction = PortSpec::signal_out(
            StableId::new("reaction_n").expect("valid port id reaction_n"),
            NonZeroUsize::MIN,
        );
        let port_repulsive = PortSpec::signal_out(
            StableId::new("repulsive_n").expect("valid port id repulsive_n"),
            NonZeroUsize::MIN,
        );
        Self {
            contact,
            ports: [port_a, port_b, port_heat, port_reaction, port_repulsive],
        }
    }

    /// Underlying source-bound JKR contact owner.
    #[must_use]
    pub const fn contact(&self) -> &SourceJkrSphereContact {
        &self.contact
    }

    /// Construct an initially detached state at nonpositive approach `indentation_m <= 0`.
    pub fn detached_state(&self, indentation_m: f64) -> Result<JkrAdhesionState, JkrError> {
        let contact = self.contact.detached_state(indentation_m)?;
        Ok(JkrAdhesionState {
            contact,
            reaction_n: 0.0,
        })
    }

    /// Construct an initially attached state at `indentation_m >= minimum_attached_indentation_m()`.
    pub fn attached_state(&self, indentation_m: f64) -> Result<JkrAdhesionState, JkrError> {
        let resp = self.contact.evaluate_attached(indentation_m)?;
        Ok(JkrAdhesionState {
            contact: resp.state(),
            reaction_n: resp.normal_force_n,
        })
    }

    fn reversible_energy(&self, state: &JkrAdhesionState) -> Result<f64, JkrError> {
        if state.contact.model_identity != self.contact.identity() {
            return Err(JkrError::StateMismatch);
        }
        if !state.reaction_n.is_finite() {
            return Err(JkrError::InvalidInput {
                field: "JKR reaction_n",
            });
        }
        match state.contact.branch() {
            JkrBranch::Detached => {
                self.contact.validate_indentation(state.contact.indentation_m())?;
                if state.contact.indentation_m() > 0.0 {
                    return Err(JkrError::InvalidInput {
                        field: "positive detached indentation",
                    });
                }
                Ok(0.0)
            }
            JkrBranch::Attached => Ok(self
                .contact
                .evaluate_attached(state.contact.indentation_m())?
                .reversible_energy_j),
        }
    }
}

impl Component for JkrAdhesion {
    type State = JkrAdhesionState;
    type Error = JkrError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-contact::normal_patch::adhesive::component::JkrAdhesion",
        state_family: "jkr-sphere-adhesion-v1",
        schema_grammar: "branch u64 (0=detached, 1=attached); indentation_m f64 [m]; reaction_n f64 [N]",
        codec_grammar: "four u64 words: codec tag, branch tag, indentation_m bits, reaction_n bits",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &JkrAdhesionState) -> Result<f64, JkrError> {
        self.reversible_energy(state)
    }

    fn propose(
        &self,
        old: &JkrAdhesionState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut JkrAdhesionState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, JkrError> {
        cx.checkpoint().map_err(|_| JkrError::InvalidInput {
            field: "JKR step cancelled",
        })?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(JkrError::InvalidInput { field: "dt_s" });
        }
        let &[flow_a, flow_b, temperature_k] = inputs else {
            return Err(JkrError::InvalidInput {
                field: "JKR port inputs",
            });
        };
        if outputs.len() != 5 {
            return Err(JkrError::InvalidInput {
                field: "JKR port outputs",
            });
        }
        if !flow_a.is_finite() || !flow_b.is_finite() {
            return Err(JkrError::InvalidInput {
                field: "JKR mechanical flows",
            });
        }
        if !temperature_k.is_finite() || temperature_k <= 0.0 {
            return Err(JkrError::InvalidInput {
                field: "JKR heat-port temperature_k",
            });
        }

        let u_old = self.reversible_energy(old)?;
        let d_delta = dt_s * (flow_a - flow_b);
        let delta_new = old.contact.indentation_m() + d_delta;
        if !d_delta.is_finite() || !delta_new.is_finite() {
            return Err(JkrError::Unrepresentable {
                field: "JKR indentation increment",
            });
        }

        let tr = self.contact.advance_monotone(old.contact, delta_new)?;
        let u_new = tr.response.reversible_energy_j;
        let stored_change_j = u_new - u_old;
        let work_j = tr.prescribed_work_j;
        let snap_heat_j = tr.irreversible_work_j;

        let f_mean = if d_delta != 0.0 {
            work_j / d_delta
        } else {
            tr.response.normal_force_n
        };
        let heat_power_w = snap_heat_j / dt_s;
        let entropy_generated_j_per_k = snap_heat_j / temperature_k;
        if ![f_mean, heat_power_w, stored_change_j, entropy_generated_j_per_k]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(JkrError::Unrepresentable {
                field: "JKR mean force or snap heat power",
            });
        }

        let port_work_j = f_mean * d_delta;
        let port_energy_in_j = port_work_j - snap_heat_j;
        let numerical_loss_j = port_energy_in_j - stored_change_j;
        if !numerical_loss_j.is_finite() {
            return Err(JkrError::Unrepresentable {
                field: "JKR energy balance",
            });
        }

        let end_power_scale = dt_s * f_mean.abs() * (flow_a.abs() + flow_b.abs());
        let scale = u_old.abs()
            + u_new.abs()
            + work_j.abs()
            + snap_heat_j.abs()
            + end_power_scale
            + self.contact.energy_scale_j().abs()
            + 1.0e-30;
        let energy_tolerance_j = 128.0 * f64::EPSILON * scale + f64::MIN_POSITIVE;

        *new = JkrAdhesionState {
            contact: tr.response.state(),
            reaction_n: tr.response.normal_force_n,
        };
        outputs[0] = f_mean;
        outputs[1] = -f_mean;
        outputs[2] = -heat_power_w;
        outputs[3] = tr.response.normal_force_n;
        outputs[4] = tr.response.repulsive_normal_force_n;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: snap_heat_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &JkrAdhesionState, words: &mut Vec<u64>) -> bool {
        if self.reversible_energy(state).is_err() {
            return false;
        }
        let branch_word = match state.contact.branch() {
            JkrBranch::Detached => 0_u64,
            JkrBranch::Attached => 1_u64,
        };
        words.extend([
            STATE_CODEC_TAG,
            branch_word,
            state.contact.indentation_m().to_bits(),
            state.reaction_n.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<JkrAdhesionState> {
        let &[tag, branch_word, indent_bits, reaction_bits] = words else {
            return None;
        };
        if tag != STATE_CODEC_TAG {
            return None;
        }
        let indentation_m = f64::from_bits(indent_bits);
        let reaction_n = f64::from_bits(reaction_bits);
        if !reaction_n.is_finite() {
            return None;
        }
        let contact = match branch_word {
            0 => self.contact.detached_state(indentation_m).ok()?,
            1 => self.contact.attached_state(indentation_m).ok()?,
            _ => return None,
        };
        Some(JkrAdhesionState {
            contact,
            reaction_n,
        })
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(STATE_CODEC_TAG);
        let identity = self.contact.identity();
        for chunk in identity.as_bytes().chunks_exact(8) {
            words.push(u64::from_le_bytes(chunk.try_into().expect("8-byte chunk")));
        }
    }
}

impl LoadLine for JkrAdhesion {
    fn line_ports(&self) -> &[usize] {
        &[0, 1]
    }

    fn reads_mean_flows_only(&self) -> bool {
        true
    }

    fn propose_on_line(
        &self,
        old: &JkrAdhesionState,
        dt_s: f64,
        inputs: &[f64],
        compliance: &[f64],
        new: &mut JkrAdhesionState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, JkrError> {
        cx.checkpoint().map_err(|_| JkrError::InvalidInput {
            field: "JKR step cancelled",
        })?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(JkrError::InvalidInput { field: "dt_s" });
        }
        let (&[flow_a, flow_b, temperature_k], &[c_aa, c_ab, c_ba, c_bb]) = (inputs, compliance)
        else {
            return Err(JkrError::InvalidInput {
                field: "JKR load-line inputs or compliance shape",
            });
        };
        if outputs.len() != 5 {
            return Err(JkrError::InvalidInput {
                field: "JKR port outputs",
            });
        }
        if ![flow_a, flow_b, temperature_k, c_aa, c_ab, c_ba, c_bb]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(JkrError::InvalidInput {
                field: "JKR load-line finite inputs",
            });
        }
        if temperature_k <= 0.0 {
            return Err(JkrError::InvalidInput {
                field: "JKR heat-port temperature_k",
            });
        }
        let s_rel = (c_aa - c_ab) - (c_ba - c_bb);
        if !s_rel.is_finite() || s_rel < 0.0 {
            return Err(JkrError::InvalidInput {
                field: "JKR relative compliance must be nonnegative",
            });
        }
        let slope = dt_s * s_rel;
        if !slope.is_finite() {
            return Err(JkrError::Unrepresentable {
                field: "JKR load-line slope",
            });
        }
        if slope == 0.0 {
            return self.propose(old, dt_s, inputs, new, outputs, cx);
        }

        let _ = self.reversible_energy(old)?;
        let x0 = old.contact.indentation_m();
        let free = x0 + dt_s * (flow_a - flow_b);
        if !free.is_finite() {
            return Err(JkrError::Unrepresentable {
                field: "JKR free indentation",
            });
        }
        let max_indent = self.contact.envelope().maximum_indentation_m;
        let pull_off_abs = self.contact.force_controlled_pull_off_n().abs();

        let eval_f = |x: f64| -> Result<f64, JkrError> {
            let tr = self.contact.advance_monotone(old.contact, x)?;
            let d = x - x0;
            let f_mean = if d != 0.0 {
                tr.prescribed_work_j / d
            } else {
                tr.response.normal_force_n
            };
            if !f_mean.is_finite() {
                return Err(JkrError::Unrepresentable {
                    field: "JKR load-line mean force",
                });
            }
            Ok(f_mean)
        };
        let eval_g = |x: f64| -> Result<(f64, f64), JkrError> {
            let f = eval_f(x)?;
            let g = (x - free) + slope * f;
            if !g.is_finite() {
                return Err(JkrError::Unrepresentable {
                    field: "JKR load-line residual",
                });
            }
            Ok((g, f))
        };

        // Detached remaining detached with zero force: exact root at `free`.
        if old.contact.branch() == JkrBranch::Detached && free < 0.0 {
            return self.propose(old, dt_s, inputs, new, outputs, cx);
        }

        let f_tol = 1.0e-13 * (slope * pull_off_abs).max(max_indent).max(1.0e-15);
        // Upper bound: since F_mean >= -pull_off_abs, any root satisfies x <= free + slope * pull_off_abs.
        let mut hi = (free + slope * pull_off_abs).min(max_indent);
        let mut lo = free.min(hi).min(self.contact.minimum_attached_indentation_m());
        let (mut g_hi, mut f_hi) = eval_g(hi)?;
        if g_hi < 0.0 && hi < max_indent {
            hi = max_indent;
            let (gh, fh) = eval_g(hi)?;
            g_hi = gh;
            f_hi = fh;
        }
        let (mut g_lo, mut f_lo) = eval_g(lo)?;
        let mut step_back = (slope * pull_off_abs).max(max_indent).max(1.0e-9);
        for _ in 0..32 {
            if g_lo <= 0.0 {
                break;
            }
            lo -= step_back;
            step_back *= 2.0;
            let (gl, fl) = eval_g(lo)?;
            g_lo = gl;
            f_lo = fl;
        }

        let f_star = if g_lo.abs() <= f_tol {
            f_lo
        } else if g_hi.abs() <= f_tol {
            f_hi
        } else if g_lo <= 0.0 && g_hi >= 0.0 {
            let mut a = lo;
            let mut b = hi;
            let mut best_f = 0.0;
            for _ in 0..96 {
                cx.checkpoint().map_err(|_| JkrError::InvalidInput {
                    field: "JKR step cancelled",
                })?;
                let mid = 0.5 * (a + b);
                let (gm, fm) = eval_g(mid)?;
                best_f = fm;
                if gm.abs() <= f_tol
                    || (b - a) <= 4.0 * f64::EPSILON * a.abs().max(b.abs()).max(1.0e-18)
                {
                    break;
                }
                if gm <= 0.0 {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            best_f
        } else {
            return Err(JkrError::OutsideApplicability {
                ratio: "load-line indentation",
                value: free,
                limit: max_indent,
            });
        };

        let flow_a_s = flow_a - (c_aa - c_ab) * f_star;
        let flow_b_s = flow_b - (c_ba - c_bb) * f_star;
        let settled = [flow_a_s, flow_b_s, temperature_k];
        let Proposal::Step(mut receipt) = self.propose(old, dt_s, &settled, new, outputs, cx)?
        else {
            return Err(JkrError::Unrepresentable {
                field: "JKR load-line propose did not step",
            });
        };

        let f_out = outputs[0];
        let flow_a_k = flow_a - (c_aa - c_ab) * f_out;
        let flow_b_k = flow_b - (c_ba - c_bb) * f_out;
        let work_k = dt_s * (f_out * flow_a_k - f_out * flow_b_k);
        receipt.numerical_loss_j = (work_k - receipt.dissipated_j) - receipt.stored_change_j;
        let line_scale = dt_s
            * f_out.abs()
            * (flow_a.abs()
                + flow_b.abs()
                + f_out.abs() * (c_aa.abs() + c_ab.abs() + c_ba.abs() + c_bb.abs()));
        receipt.energy_tolerance_j += 128.0 * f64::EPSILON * line_scale;
        Ok(Proposal::Step(receipt))
    }
}
