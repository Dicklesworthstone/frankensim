//! Standalone semiconductor switch (`MosfetSwitch`) behind the frozen
//! `fs-ports::Component` v1 contract with `PortTangent` (bead
//! `frankensim-rc-1109-root-3gc12.9.2`).
//!
//! Wraps the source-owned channel-conductance table [`GateConductanceCurve`],
//! unilateral [`BodyDiode`], and [`DeviceOperatingBounds`] from `fs-phs` as a
//! modular 4-port `Component` (`drain`, `source`, `heat`, `vgs`) so switching
//! converters, half-bridges, and PWM motor drives compose freely with arbitrary
//! inductors, capacitors, batteries, resistors, and thermal networks on
//! [`crate::System`] without monolithic per-topology converter wrappers.
//!
//! # Physics & thermodynamics
//!
//! Given drain/source voltages `V_d`, `V_s` [V], gate-source voltage `V_gs` [V],
//! and die temperature `T` [K]:
//!
//! - `V_ds = V_d - V_s`, `V_sd = -V_ds`
//! - Channel conductance `G(V_gs) > 0` from [`GateConductanceCurve::evaluate`]
//!   (explicit physical OFF leakage; never clips or extrapolates outside support).
//! - Channel current `I_ch = G(V_gs) * V_ds` (positive drain -> source).
//! - Body diode current `I_d = max(0, (V_sd - V_f) / R_d)` (positive source -> drain).
//! - Net terminal current entering `drain`: `I = I_ch - I_d` (leaving `source`: `-I`).
//! - Total instantaneous conduction/switching-overlap dissipation:
//!   `P_diss = V_ds * I_ch + V_sd * I_d = V_ds * I >= 0` [W], exported through
//!   `heat` (`-P_diss`) with entropy generation `dt * P_diss / T >= 0`.
//!
//! Operating limits (`maximum_reverse_voltage_v`, `maximum_channel_current_a`,
//! `maximum_diode_current_a`) refuse violations explicitly rather than clipping.
//! Warm `propose` and `jvp` allocate zero heap bytes.

use core::fmt;
use core::num::NonZeroUsize;

use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_exec::{Cancelled, Cx};
use fs_phs::circuit::converter::commutation::gate::GateConductanceCurve;
use fs_phs::circuit::converter::commutation::{BodyDiode, DeviceOperatingBounds};
use fs_phs::PhsError;
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};

/// Codec/identity magic tag for [`MosfetSwitch`].
const MOSFET_IDENTITY_TAG: u64 = 0x4653_4D4F_5346_0001;

/// Refusal from constructing or stepping a [`MosfetSwitch`].
#[derive(Debug, Clone, PartialEq)]
pub enum SemiconductorError {
    /// Invalid device parameter or operating bound.
    Parameter {
        /// Parameter or input name.
        what: &'static str,
    },
    /// Underlying `fs-phs` gate-conductance law refused the operating point.
    GateLaw(PhsError),
    /// Operating envelope exceeded (never silently clipped).
    OperatingLimit {
        /// Exceeded limit name.
        limit: &'static str,
        /// Observed value.
        value: f64,
        /// Admitted ceiling.
        maximum: f64,
    },
    /// Step cancelled via `Cx`.
    Cancelled,
}

impl fmt::Display for SemiconductorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parameter { what } => write!(f, "semiconductor switch invalid parameter: {what}"),
            Self::GateLaw(err) => write!(f, "semiconductor gate-conductance law refused: {err}"),
            Self::OperatingLimit {
                limit,
                value,
                maximum,
            } => write!(
                f,
                "semiconductor operating limit {limit} exceeded: {value} > {maximum}"
            ),
            Self::Cancelled => write!(f, "semiconductor step cancelled"),
        }
    }
}

impl std::error::Error for SemiconductorError {}

impl From<Cancelled> for SemiconductorError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<PhsError> for SemiconductorError {
    fn from(err: PhsError) -> Self {
        Self::GateLaw(err)
    }
}

/// Evaluated operating point of a [`MosfetSwitch`].
#[derive(Debug, Clone, Copy, PartialEq)]
struct EvalPoint {
    v_ds: f64,
    g_s: f64,
    dg_dvgs: f64,
    diode_conducting: bool,
    i_terminal: f64,
    p_diss_w: f64,
}

/// Dissipative MOSFET / semiconductor switch [`Component`] v1 with `G(V_gs)`
/// channel conductance curve, unilateral [`BodyDiode`], [`DeviceOperatingBounds`],
/// and thermal heat export port.
///
/// Ports in order:
/// 0. `drain` (`ElectricalVoltageCurrent`, `EffortIn`, width 1): receives `V_d`, returns `+I`
/// 1. `source` (`ElectricalVoltageCurrent`, `EffortIn`, width 1): receives `V_s`, returns `-I`
/// 2. `heat` (`Heat`, `EffortIn`, width 1): receives `T [K]`, returns `-P_diss [W]`
/// 3. `vgs` (`SignalIn`, width 1): receives gate-source voltage `V_gs [V]`
#[derive(Debug, Clone)]
pub struct MosfetSwitch {
    gate_curve: GateConductanceCurve,
    body_diode: BodyDiode,
    bounds: DeviceOperatingBounds,
    ports: [PortSpec; 4],
}

impl MosfetSwitch {
    /// Construct a validated semiconductor switch from an admitted
    /// [`GateConductanceCurve`], unilateral [`BodyDiode`], and
    /// [`DeviceOperatingBounds`].
    ///
    /// # Errors
    /// Refuses nonfinite/negative diode forward voltage, nonpositive diode
    /// differential resistance, or nonpositive operating limits.
    pub fn new(
        gate_curve: GateConductanceCurve,
        body_diode: BodyDiode,
        bounds: DeviceOperatingBounds,
    ) -> Result<Self, SemiconductorError> {
        if !body_diode.forward_voltage_v.is_finite()
            || body_diode.forward_voltage_v < 0.0
            || !body_diode.differential_resistance_ohm.is_finite()
            || body_diode.differential_resistance_ohm <= 0.0
            || !(1.0 / body_diode.differential_resistance_ohm).is_finite()
        {
            return Err(SemiconductorError::Parameter {
                what: "body_diode requires nonnegative finite forward_voltage_v and positive finite differential_resistance_ohm",
            });
        }
        for (what, val) in [
            ("maximum_reverse_voltage_v", bounds.maximum_reverse_voltage_v),
            ("maximum_channel_current_a", bounds.maximum_channel_current_a),
            ("maximum_diode_current_a", bounds.maximum_diode_current_a),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(SemiconductorError::Parameter { what });
            }
        }
        let drain = PortSpec::power(
            StableId::new("drain").expect("valid port id drain"),
            PortKind::ElectricalVoltageCurrent,
            PortRole::EffortIn,
            NonZeroUsize::MIN,
        )
        .expect("valid electrical port drain");
        let source = PortSpec::power(
            StableId::new("source").expect("valid port id source"),
            PortKind::ElectricalVoltageCurrent,
            PortRole::EffortIn,
            NonZeroUsize::MIN,
        )
        .expect("valid electrical port source");
        let heat = PortSpec::heat(
            StableId::new("heat").expect("valid port id heat"),
            PortRole::EffortIn,
        )
        .expect("valid heat port");
        let vgs = PortSpec::signal_in(
            StableId::new("vgs").expect("valid port id vgs"),
            NonZeroUsize::MIN,
        );
        Ok(Self {
            gate_curve,
            body_diode,
            bounds,
            ports: [drain, source, heat, vgs],
        })
    }

    /// Underlying gate-voltage channel conductance curve `G(V_gs)` [S].
    #[must_use]
    pub const fn gate_curve(&self) -> &GateConductanceCurve {
        &self.gate_curve
    }

    /// Unilateral body-diode parameters.
    #[must_use]
    pub const fn body_diode(&self) -> BodyDiode {
        self.body_diode
    }

    /// Enforced operating envelope.
    #[must_use]
    pub const fn bounds(&self) -> DeviceOperatingBounds {
        self.bounds
    }

    fn evaluate(&self, inputs: &[f64]) -> Result<(EvalPoint, f64), SemiconductorError> {
        let &[v_d, v_s, temperature_k, v_gs] = inputs else {
            return Err(SemiconductorError::Parameter {
                what: "expected 4 inputs [v_drain, v_source, temperature_k, v_gs]",
            });
        };
        if ![v_d, v_s, temperature_k, v_gs].iter().all(|v| v.is_finite()) {
            return Err(SemiconductorError::Parameter {
                what: "nonfinite port input",
            });
        }
        if temperature_k <= 0.0 {
            return Err(SemiconductorError::Parameter {
                what: "heat-port temperature_k must be positive",
            });
        }
        let g_pt = self.gate_curve.evaluate(v_gs)?;
        let v_ds = v_d - v_s;
        if !v_ds.is_finite() {
            return Err(SemiconductorError::Parameter {
                what: "drain-source voltage overflowed",
            });
        }
        if v_ds > self.bounds.maximum_reverse_voltage_v {
            return Err(SemiconductorError::OperatingLimit {
                limit: "maximum_reverse_voltage_v",
                value: v_ds,
                maximum: self.bounds.maximum_reverse_voltage_v,
            });
        }
        let i_channel = g_pt.conductance_s * v_ds;
        if !i_channel.is_finite() {
            return Err(SemiconductorError::Parameter {
                what: "channel current overflowed",
            });
        }
        if i_channel.abs() > self.bounds.maximum_channel_current_a {
            return Err(SemiconductorError::OperatingLimit {
                limit: "maximum_channel_current_a",
                value: i_channel.abs(),
                maximum: self.bounds.maximum_channel_current_a,
            });
        }
        let v_sd = -v_ds;
        let diode_conducting = v_sd > self.body_diode.forward_voltage_v;
        let i_diode = if diode_conducting {
            (v_sd - self.body_diode.forward_voltage_v) / self.body_diode.differential_resistance_ohm
        } else {
            0.0
        };
        if !i_diode.is_finite() {
            return Err(SemiconductorError::Parameter {
                what: "body-diode current overflowed",
            });
        }
        if i_diode > self.bounds.maximum_diode_current_a {
            return Err(SemiconductorError::OperatingLimit {
                limit: "maximum_diode_current_a",
                value: i_diode,
                maximum: self.bounds.maximum_diode_current_a,
            });
        }
        let i_terminal = i_channel - i_diode;
        let p_diss_w = v_ds * i_channel + v_sd * i_diode;
        if !i_terminal.is_finite() || !p_diss_w.is_finite() || p_diss_w < 0.0 {
            return Err(SemiconductorError::Parameter {
                what: "terminal current or dissipation overflowed",
            });
        }
        Ok((
            EvalPoint {
                v_ds,
                g_s: g_pt.conductance_s,
                dg_dvgs: g_pt.slope_s_per_v,
                diode_conducting,
                i_terminal,
                p_diss_w,
            },
            temperature_k,
        ))
    }
}

impl Component for MosfetSwitch {
    type State = ();
    type Error = SemiconductorError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::semiconductor::MosfetSwitch",
        state_family: "stateless",
        schema_grammar: "()",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, SemiconductorError> {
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
    ) -> Result<Proposal, SemiconductorError> {
        cx.checkpoint()?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(SemiconductorError::Parameter {
                what: "dt_s must be positive finite",
            });
        }
        if outputs.len() != 3 {
            return Err(SemiconductorError::Parameter {
                what: "expected 3 outputs [i_drain, i_source, q_heat]",
            });
        }
        let (pt, temperature_k) = self.evaluate(inputs)?;
        let dissipated_j = dt_s * pt.p_diss_w;
        let entropy_generated_j_per_k = dissipated_j / temperature_k;
        if !dissipated_j.is_finite() || !entropy_generated_j_per_k.is_finite() {
            return Err(SemiconductorError::Parameter {
                what: "dissipated energy or entropy overflowed",
            });
        }
        outputs[0] = pt.i_terminal;
        outputs[1] = -pt.i_terminal;
        outputs[2] = -pt.p_diss_w;
        let scale = dt_s * (inputs[0].abs() + inputs[1].abs()) * pt.i_terminal.abs()
            + dissipated_j
            + 1.0e-30;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 128.0 * f64::EPSILON * scale + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(MOSFET_IDENTITY_TAG);
        let knots = self.gate_curve.knots();
        words.push(knots.len() as u64);
        for &(v, g) in knots {
            words.push(v.to_bits());
            words.push(g.to_bits());
        }
        words.extend(
            [
                self.body_diode.forward_voltage_v,
                self.body_diode.differential_resistance_ohm,
                self.bounds.maximum_reverse_voltage_v,
                self.bounds.maximum_channel_current_a,
                self.bounds.maximum_diode_current_a,
            ]
            .map(f64::to_bits),
        );
    }
}

impl PortTangent for MosfetSwitch {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SemiconductorError> {
        cx.checkpoint()?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(SemiconductorError::Parameter {
                what: "dt_s must be positive finite",
            });
        }
        let &[dv_d, dv_s, _dt_k, dv_gs] = d_inputs else {
            return Err(SemiconductorError::Parameter {
                what: "expected 4 tangent inputs",
            });
        };
        if d_outputs.len() != 3 || !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(SemiconductorError::Parameter {
                what: "invalid tangent slice",
            });
        }
        let (pt, _) = self.evaluate(inputs)?;
        let dv_ds = dv_d - dv_s;
        let di_channel = pt.g_s * dv_ds + pt.dg_dvgs * pt.v_ds * dv_gs;
        let di_diode = if pt.diode_conducting {
            -dv_ds / self.body_diode.differential_resistance_ohm
        } else {
            0.0
        };
        let di_term = di_channel - di_diode;
        let dp_diss = dv_ds * pt.i_terminal + pt.v_ds * di_term;
        if !di_term.is_finite() || !dp_diss.is_finite() {
            return Err(SemiconductorError::Parameter {
                what: "semiconductor tangent overflowed",
            });
        }
        d_outputs[0] = di_term;
        d_outputs[1] = -di_term;
        d_outputs[2] = -dp_diss;
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SemiconductorError> {
        cx.checkpoint()?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(SemiconductorError::Parameter {
                what: "dt_s must be positive finite",
            });
        }
        let &[b0, b1, b2] = bar_outputs else {
            return Err(SemiconductorError::Parameter {
                what: "expected 3 adjoint outputs",
            });
        };
        if bar_inputs.len() != 4 || !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(SemiconductorError::Parameter {
                what: "invalid adjoint slice",
            });
        }
        let (pt, _) = self.evaluate(inputs)?;
        let g_total = pt.g_s
            + if pt.diode_conducting {
                1.0 / self.body_diode.differential_resistance_ohm
            } else {
                0.0
            };
        let bi = b0 - b1;
        let bp = -b2;
        let bar_vds = bi * g_total + bp * (pt.i_terminal + pt.v_ds * g_total);
        let bar_vgs = (bi + bp * pt.v_ds) * pt.dg_dvgs * pt.v_ds;
        if !bar_vds.is_finite() || !bar_vgs.is_finite() {
            return Err(SemiconductorError::Parameter {
                what: "semiconductor adjoint overflowed",
            });
        }
        bar_inputs[0] = bar_vds;
        bar_inputs[1] = -bar_vds;
        bar_inputs[2] = 0.0;
        bar_inputs[3] = bar_vgs;
        Ok(())
    }
}
