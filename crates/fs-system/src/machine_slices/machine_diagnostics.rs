//! Rotating-machinery envelope monitor and order-excitation diagnostics
//! Component backed directly by [`fs_machine`].
//!
//! [`RotatingMachineMonitor`] attaches as a zero-power, zero-heat-leak observer
//! Component on [`crate::System`] ports (`shaft` rotational speed and `housing`
//! temperature), enforcing [`fs_machine::FailureModeCard`] validity envelopes
//! **fail-closed** on every step with zero heap allocations inside
//! [`Component::propose`] and emitting deterministic SHA-256 content-addressed
//! [`fs_machine::OrderExcitationSpectrum`] and [`fs_machine::MachineReceipt`]
//! bundles directly from live system states.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::TAU;
use core::fmt;
use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_machine::elements::{
    RollingBearingEvaluation, RollingBearingSpec, evaluate_rolling_bearing,
};
use fs_machine::gears::{InvoluteMeshGeometry, InvolutePairSpec, analyze_involute_pair};
use fs_machine::{
    FailureModeCard, FidelityRung, MachineError, MachineReceipt, OrderExcitationComponent,
    OrderExcitationSpectrum, OrderPhaseConvention, lint_failure_mode_card,
};
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};

/// Typed refusal surface for [`RotatingMachineMonitor`].
#[derive(Debug, Clone, PartialEq)]
pub enum MachineMonitorError {
    /// Cooperative cancellation observed through `Cx`.
    Cancelled,
    /// Invalid or non-positive step duration [s].
    InvalidStep(f64),
    /// Non-finite wire input or state coordinate.
    NonFinite(&'static str),
    /// Underlying [`fs_machine`] validation, undercut, or card refusal.
    Machine(MachineError),
    /// Operating point left the declared [`FailureModeCard`] validity envelope.
    EnvelopeViolation {
        /// Which envelope axis was breached (`"speed_rpm"`, `"temp_k"`, `"load_n"`).
        axis: &'static str,
        /// Observed live operating value.
        observed: f64,
        /// Admissible minimum.
        min: f64,
        /// Admissible maximum.
        max: f64,
    },
}

impl fmt::Display for MachineMonitorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "machine monitor step cancelled"),
            Self::InvalidStep(dt) => write!(f, "invalid step duration {dt} s"),
            Self::NonFinite(field) => write!(f, "non-finite machine monitor value `{field}`"),
            Self::Machine(err) => write!(f, "fs-machine error: {err}"),
            Self::EnvelopeViolation {
                axis,
                observed,
                min,
                max,
            } => write!(
                f,
                "failure-mode validity envelope breached on `{axis}`: observed={observed:.4} outside [{min:.4}, {max:.4}]"
            ),
        }
    }
}

impl std::error::Error for MachineMonitorError {}

impl From<MachineError> for MachineMonitorError {
    fn from(value: MachineError) -> Self {
        Self::Machine(value)
    }
}

fn sid(name: &str) -> StableId {
    StableId::new(name).expect("valid static StableId")
}

#[inline]
fn canon_bits(v: f64) -> u64 {
    if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() }
}

/// Persistent operating-envelope state recorded by [`RotatingMachineMonitor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MachineMonitorState {
    /// Integrated shaft angle [rad].
    pub shaft_angle_rad: f64,
    /// Last observed shaft speed [rpm].
    pub last_speed_rpm: f64,
    /// Peak observed shaft speed [rpm].
    pub peak_speed_rpm: f64,
    /// Last observed housing temperature [K].
    pub last_temp_k: f64,
    /// Peak observed housing temperature [K].
    pub peak_temp_k: f64,
}

impl MachineMonitorState {
    /// Initial monitor state at ambient temperature `ambient_temp_k` [K].
    #[must_use]
    pub const fn new(ambient_temp_k: f64) -> Self {
        Self {
            shaft_angle_rad: 0.0,
            last_speed_rpm: 0.0,
            peak_speed_rpm: 0.0,
            last_temp_k: ambient_temp_k,
            peak_temp_k: ambient_temp_k,
        }
    }
}

/// Complete post-step or post-run diagnostics emitted from [`RotatingMachineMonitor`].
#[derive(Debug, Clone, PartialEq)]
pub struct MachineDiagnosticsBundle {
    /// Deterministic SHA-256 content-addressed card provenance digest from [`lint_failure_mode_card`].
    pub card_provenance_hex: String,
    /// Verified involute mesh geometry (when a gear pair is configured).
    pub gear_geometry: Option<InvoluteMeshGeometry>,
    /// Verified rolling-bearing evaluation including Hertzian stiffness & ISO 281 `L10` (when configured).
    pub bearing_evaluation: Option<RollingBearingEvaluation>,
    /// Combined order-domain excitation spectrum (`shaft_1X`, `GMF_1X`/`GMF_2X`, `FTF`/`BPFO`/`BPFI`/`BSF`).
    pub combined_spectrum: OrderExcitationSpectrum,
    /// Deterministic content-addressed [`MachineReceipt`] binding operating state to card provenance.
    pub receipt: MachineReceipt,
}

/// Fail-closed rotating-machinery diagnostics and validity-envelope Component
/// wrapping [`fs_machine`].
///
/// Ports (both pure lossless observers contributing zero power/heat):
/// - `shaft` (`RotationalTorqueAngularVelocity`, `FlowIn`): reads `omega` [rad/s], returns `0.0` N·m.
/// - `housing` (`ThermalTemperatureHeatFlow`, `EffortIn`): reads `T` [K], returns `0.0` W.
#[derive(Debug, Clone)]
pub struct RotatingMachineMonitor {
    entity_id: String,
    failure_card: FailureModeCard,
    nominal_radial_load_n: f64,
    nominal_axial_load_n: f64,
    gear_pair: Option<InvolutePairSpec>,
    gear_geometry: Option<InvoluteMeshGeometry>,
    bearing: Option<RollingBearingSpec>,
    ports: [PortSpec; 2],
}

impl RotatingMachineMonitor {
    /// Construct a validated rotating-machinery monitor Component.
    ///
    /// Validates the [`FailureModeCard`] structure, nominal loads, optional
    /// [`InvolutePairSpec`] (checking Law-of-Gearing base pitch, contact ratio,
    /// and undercut via [`analyze_involute_pair`]), and optional
    /// [`RollingBearingSpec`] fail-closed before admitting the Component.
    ///
    /// # Errors
    /// Returns [`MachineMonitorError`] if any card, load, gear pair, or bearing
    /// fails validation or violates its declared envelope.
    pub fn new(
        entity_id: impl Into<String>,
        failure_card: FailureModeCard,
        nominal_radial_load_n: f64,
        nominal_axial_load_n: f64,
        gear_pair: Option<InvolutePairSpec>,
        bearing: Option<RollingBearingSpec>,
    ) -> Result<Self, MachineMonitorError> {
        let entity_id = entity_id.into();
        if entity_id.trim().is_empty() {
            return Err(MachineMonitorError::Machine(MachineError::InvalidInput(
                "entity_id must be non-empty",
            )));
        }
        if !nominal_radial_load_n.is_finite()
            || nominal_radial_load_n < 0.0
            || !nominal_axial_load_n.is_finite()
            || nominal_axial_load_n < 0.0
        {
            return Err(MachineMonitorError::NonFinite("nominal_load_n"));
        }
        let load_mag = (nominal_radial_load_n * nominal_radial_load_n
            + nominal_axial_load_n * nominal_axial_load_n)
            .sqrt();
        // Validate card structure and nominal load against the declared midpoint
        // of the temperature and speed envelopes.
        let mid_temp = 0.5 * (failure_card.validity.temp_k_range.0 + failure_card.validity.temp_k_range.1);
        let mid_rpm = 0.5 * (failure_card.validity.speed_rpm_range.0 + failure_card.validity.speed_rpm_range.1);
        let _ = lint_failure_mode_card(&failure_card, mid_temp, mid_rpm, load_mag)?;

        let gear_geometry = match &gear_pair {
            Some(pair) => Some(analyze_involute_pair(pair)?),
            None => None,
        };
        if let Some(b) = &bearing {
            b.validate()?;
        }

        let ports = [
            PortSpec::power(
                sid("shaft"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .expect("valid shaft observer port"),
            PortSpec::heat(sid("housing"), PortRole::EffortIn).expect("valid housing heat port"),
        ];

        Ok(Self {
            entity_id,
            failure_card,
            nominal_radial_load_n,
            nominal_axial_load_n,
            gear_pair,
            gear_geometry,
            bearing,
            ports,
        })
    }

    /// Cached verified [`InvoluteMeshGeometry`] when a gear pair is attached.
    #[must_use]
    pub const fn gear_geometry(&self) -> Option<&InvoluteMeshGeometry> {
        self.gear_geometry.as_ref()
    }

    /// Declared [`FailureModeCard`] governing this monitor.
    #[must_use]
    pub const fn failure_card(&self) -> &FailureModeCard {
        &self.failure_card
    }

    /// Emit deterministic SHA-256 content-addressed [`OrderExcitationSpectrum`]
    /// and [`MachineReceipt`] diagnostics from a converged [`MachineMonitorState`].
    ///
    /// # Errors
    /// Returns [`MachineMonitorError`] if the observed state violates the
    /// [`FailureModeCard`] validity envelope or bearing evaluation fails.
    pub fn emit_diagnostics(
        &self,
        state: &MachineMonitorState,
        cx: &Cx<'_>,
    ) -> Result<MachineDiagnosticsBundle, MachineMonitorError> {
        let load_mag = (self.nominal_radial_load_n * self.nominal_radial_load_n
            + self.nominal_axial_load_n * self.nominal_axial_load_n)
            .sqrt();
        let card_provenance_hex = lint_failure_mode_card(
            &self.failure_card,
            state.last_temp_k,
            state.last_speed_rpm,
            load_mag,
        )?;

        let phase_conv = OrderPhaseConvention::standard_ccw("input_shaft");
        let mut components = vec![OrderExcitationComponent {
            label: "shaft_1X".to_owned(),
            shaft_order: 1.0,
            amplitude: load_mag.max(1.0e-6),
            phase_rad: 0.0,
        }];

        if let (Some(pair), Some(geom)) = (&self.gear_pair, &self.gear_geometry) {
            let z1 = pair.pinion.teeth as f64;
            let pitch_r = pair.pinion.pitch_radius_m();
            let mesh_amp = (load_mag * pitch_r).max(1.0e-6);
            components.push(OrderExcitationComponent {
                label: "GMF_1X".to_owned(),
                shaft_order: z1,
                amplitude: mesh_amp,
                phase_rad: geom.working_pressure_angle_rad,
            });
            components.push(OrderExcitationComponent {
                label: "GMF_2X".to_owned(),
                shaft_order: 2.0 * z1,
                amplitude: 0.25 * mesh_amp,
                phase_rad: 2.0 * geom.working_pressure_angle_rad,
            });
        }

        let bearing_evaluation = match &self.bearing {
            Some(spec) => {
                let mut cancelled = || cx.checkpoint().is_err();
                let eval = evaluate_rolling_bearing(
                    spec,
                    self.nominal_radial_load_n,
                    self.nominal_axial_load_n,
                    state.last_speed_rpm,
                    state.last_temp_k,
                    phase_conv.clone(),
                    &mut cancelled,
                )?;
                components.extend(eval.defect_excitation.components.iter().cloned());
                Some(eval)
            }
            None => None,
        };

        let combined_spectrum = OrderExcitationSpectrum::build(
            &self.entity_id,
            "N_or_Nm",
            phase_conv,
            components,
        )?;

        let receipt = MachineReceipt {
            entity_id: self.entity_id.clone(),
            rung: if self.bearing.is_some() {
                FidelityRung::ReducedCompliant
            } else {
                FidelityRung::RigidKinematic
            },
            frame_tag: "machine_world:m".to_owned(),
            card_provenance_hex: Some(card_provenance_hex.clone()),
            output_digest_hex: combined_spectrum.content_hash_hex.clone(),
        };

        Ok(MachineDiagnosticsBundle {
            card_provenance_hex,
            gear_geometry: self.gear_geometry.clone(),
            bearing_evaluation,
            combined_spectrum,
            receipt,
        })
    }

    #[inline]
    fn check_envelope_zero_alloc(
        &self,
        speed_rpm: f64,
        temp_k: f64,
    ) -> Result<(), MachineMonitorError> {
        let v = &self.failure_card.validity;
        if temp_k < v.temp_k_range.0 || temp_k > v.temp_k_range.1 {
            return Err(MachineMonitorError::EnvelopeViolation {
                axis: "temp_k",
                observed: temp_k,
                min: v.temp_k_range.0,
                max: v.temp_k_range.1,
            });
        }
        if speed_rpm < v.speed_rpm_range.0 || speed_rpm > v.speed_rpm_range.1 {
            return Err(MachineMonitorError::EnvelopeViolation {
                axis: "speed_rpm",
                observed: speed_rpm,
                min: v.speed_rpm_range.0,
                max: v.speed_rpm_range.1,
            });
        }
        Ok(())
    }
}

impl Component for RotatingMachineMonitor {
    type State = MachineMonitorState;
    type Error = MachineMonitorError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::machine_slices::RotatingMachineMonitor",
        state_family: "rotating_machine_monitor",
        schema_grammar: "{shaft_angle_rad, last_speed_rpm, peak_speed_rpm, last_temp_k, peak_temp_k}",
        codec_grammar: "5 canonical IEEE-754 u64 words",
        codec_version: 1,
    });

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        words.push(canon_bits(state.shaft_angle_rad));
        words.push(canon_bits(state.last_speed_rpm));
        words.push(canon_bits(state.peak_speed_rpm));
        words.push(canon_bits(state.last_temp_k));
        words.push(canon_bits(state.peak_temp_k));
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() != 5 {
            return None;
        }
        let s = MachineMonitorState {
            shaft_angle_rad: f64::from_bits(words[0]),
            last_speed_rpm: f64::from_bits(words[1]),
            peak_speed_rpm: f64::from_bits(words[2]),
            last_temp_k: f64::from_bits(words[3]),
            peak_temp_k: f64::from_bits(words[4]),
        };
        if s.shaft_angle_rad.is_finite()
            && s.last_speed_rpm.is_finite()
            && s.peak_speed_rpm.is_finite()
            && s.last_temp_k.is_finite()
            && s.peak_temp_k.is_finite()
        {
            Some(s)
        } else {
            None
        }
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(canon_bits(self.nominal_radial_load_n));
        words.push(canon_bits(self.nominal_axial_load_n));
        words.push(canon_bits(self.failure_card.primary_limit));
        words.push(canon_bits(self.failure_card.validity.temp_k_range.0));
        words.push(canon_bits(self.failure_card.validity.temp_k_range.1));
        words.push(canon_bits(self.failure_card.validity.speed_rpm_range.0));
        words.push(canon_bits(self.failure_card.validity.speed_rpm_range.1));
        words.push(u64::from(self.gear_pair.is_some()));
        words.push(u64::from(self.bearing.is_some()));
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        if !(state.shaft_angle_rad.is_finite()
            && state.last_speed_rpm.is_finite()
            && state.peak_speed_rpm.is_finite()
            && state.last_temp_k.is_finite()
            && state.peak_temp_k.is_finite())
        {
            return Err(MachineMonitorError::NonFinite("state"));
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
        cx.checkpoint().map_err(|_| MachineMonitorError::Cancelled)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(MachineMonitorError::InvalidStep(dt_s));
        }
        if inputs.iter().any(|v| !v.is_finite()) {
            return Err(MachineMonitorError::NonFinite("inputs"));
        }
        let omega_rad_s = inputs[0];
        let temp_k = inputs[1];
        if temp_k <= 0.0 {
            return Err(MachineMonitorError::EnvelopeViolation {
                axis: "temp_k",
                observed: temp_k,
                min: self.failure_card.validity.temp_k_range.0,
                max: self.failure_card.validity.temp_k_range.1,
            });
        }
        let speed_rpm = omega_rad_s.abs() * 60.0 / TAU;
        self.check_envelope_zero_alloc(speed_rpm, temp_k)?;

        new.shaft_angle_rad = old.shaft_angle_rad + omega_rad_s * dt_s;
        new.last_speed_rpm = speed_rpm;
        new.peak_speed_rpm = old.peak_speed_rpm.max(speed_rpm);
        new.last_temp_k = temp_k;
        new.peak_temp_k = old.peak_temp_k.max(temp_k);

        // Lossless diagnostic observer: zero torque and zero heat extracted.
        outputs[0] = 0.0;
        outputs[1] = 0.0;
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

impl PortTangent for RotatingMachineMonitor {
    fn jvp(
        &self,
        _old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        _d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        cx.checkpoint().map_err(|_| MachineMonitorError::Cancelled)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(MachineMonitorError::InvalidStep(dt_s));
        }
        if inputs.iter().any(|v| !v.is_finite()) {
            return Err(MachineMonitorError::NonFinite("inputs"));
        }
        d_outputs[0] = 0.0;
        d_outputs[1] = 0.0;
        Ok(())
    }

    fn vjp(
        &self,
        _old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        _bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        cx.checkpoint().map_err(|_| MachineMonitorError::Cancelled)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(MachineMonitorError::InvalidStep(dt_s));
        }
        if inputs.iter().any(|v| !v.is_finite()) {
            return Err(MachineMonitorError::NonFinite("inputs"));
        }
        bar_inputs[0] = 0.0;
        bar_inputs[1] = 0.0;
        Ok(())
    }
}
