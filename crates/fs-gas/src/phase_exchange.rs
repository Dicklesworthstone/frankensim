//! Liquid-gas phase-change composition (`LiquidPool` and `StefanPhaseTransfer`)
//! behind the frozen `fs-ports::Component` v1 contract (bead
//! `frankensim-rc-1109-root-3gc12.9.4`).
//!
//! Replaces the 24 `advance_liquid_*_with_*` entry points of legacy
//! `fs-couple/src/legacy/liquid_gas` with two orthogonal, zero-alloc L3
//! Components that compose directly with [`crate::component::GasCavity`],
//! `fs_system::elements::GasVolume`, `Restriction`, pistons (`Mass`/`Spring`),
//! wall `Conductance`, and `HeatCapacity` on one declarative `fs-system` graph:
//!
//! - [`LiquidPool`]: well-mixed pure-liquid control volume (`stream`, `heat`,
//!   `surface` ports) holding `(mass_kg, enthalpy_j)` in the same energy and
//!   species datum as the adjacent gas stream, with independent mass and
//!   carried-species audit hooks (`stored_mass_kg`, `stored_carried_quantity`)
//!   and automatic step shortening before dry-out.
//! - [`StefanPhaseTransfer`]: stateless 4-port interface (`liquid`, `gas`,
//!   `liquid_heat`, `gas_heat`) delegating finite-rate evaporation/condensation
//!   flux to [`fs_thermal::evaporation::EvaporationLaw`] (ASHRAE Stefan-film
//!   logarithmic binary diffusion + optional Hertz--Knudsen/Schrage kinetics),
//!   routing vapor enthalpy `h_l(T_s) + h_fg(T_s)` across the stream datum (so
//!   evaporative cooling and condensation warming emerge automatically from
//!   first-law conservation) and optional film sensible heat `h_c A (T_s - T_g)`
//!   with exact positive entropy generation `dt q (1/T_g - 1/T_s) >= 0`.

use core::fmt;
use core::num::NonZeroUsize;
use std::sync::Arc;

use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_exec::Cx;
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, Proposal, Receipt, STREAM_CARRIED, STREAM_ENTHALPY_RATE,
    STREAM_MASS_RATE, STREAM_PRESSURE, STREAM_SPECIFIC_ENTHALPY, StreamBasis,
};
use fs_ports::StableId;
use fs_thermal::evaporation::{EvaporationError, EvaporationLaw, GasFilm};

/// Codec/identity magic tag for [`LiquidPool`].
const LIQUID_POOL_TAG: u64 = 0x4653_4C49_5150_0001;

/// Codec/identity magic tag for [`StefanPhaseTransfer`].
const STEFAN_TRANSFER_TAG: u64 = 0x4653_5354_4546_0001;

/// Refusal from constructing or stepping [`LiquidPool`] or [`StefanPhaseTransfer`].
#[derive(Debug, Clone, PartialEq)]
pub enum PhaseExchangeError {
    /// Invalid parameter, port shape, or out-of-range temperature/mass.
    Invalid(&'static str),
    /// Underlying `fs-thermal` evaporation law refused (e.g., boiling, temperature range).
    Evaporation(EvaporationError),
    /// Step cancelled via `Cx`.
    Cancelled,
}

impl fmt::Display for PhaseExchangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "phase exchange invalid: {msg}"),
            Self::Evaporation(err) => write!(f, "phase exchange evaporation error: {err}"),
            Self::Cancelled => write!(f, "phase exchange cancelled"),
        }
    }
}

impl std::error::Error for PhaseExchangeError {}

impl From<EvaporationError> for PhaseExchangeError {
    fn from(err: EvaporationError) -> Self {
        Self::Evaporation(err)
    }
}

fn check_finite(val: f64, msg: &'static str) -> Result<f64, PhaseExchangeError> {
    if val.is_finite() {
        Ok(val)
    } else {
        Err(PhaseExchangeError::Invalid(msg))
    }
}

fn check_positive(val: f64, msg: &'static str) -> Result<f64, PhaseExchangeError> {
    if val.is_finite() && val > 0.0 {
        Ok(val)
    } else {
        Err(PhaseExchangeError::Invalid(msg))
    }
}

/// Accepted Markov state of a [`LiquidPool`] (`Copy`, zero-alloc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiquidPoolState {
    /// Total pure-liquid mass [kg].
    pub mass_kg: f64,
    /// Total liquid enthalpy `m * (h_ref + c_l * (T - T_ref))` [J] in the
    /// declared stream energy datum.
    pub enthalpy_j: f64,
}

/// Well-mixed pure-liquid storage [`Component`] v1 with identified stream port,
/// heat port, and diagnostic surface observation signal.
///
/// Ports in order:
/// 0. `stream` (`Carrier::Stream`, `PortRole::FlowIn`): receives
///    `[mdot_in, hdot_in, mdot_carried_0..]` and returns `[p_ref, h_l(T_mean), y_0..]`
///    with `y[volatile_index] = 1.0` and `0.0` elsewhere.
/// 1. `heat` (`Carrier::Heat`, `PortRole::FlowIn`): receives external heat rate
///    `Q_in [W]` and returns thermodynamic mean temperature `T_mean [K]`.
/// 2. `surface` (`Carrier::Signal`, `PortRole::SignalOut`, width 3): publishes
///    accepted `[T_surface_k, mass_kg, h_liquid_j_kg]`.
#[derive(Debug, Clone)]
pub struct LiquidPool {
    specific_heat_j_kg_k: f64,
    reference_temperature_k: f64,
    reference_enthalpy_j_kg: f64,
    reference_pressure_pa: f64,
    temperature_range_k: [f64; 2],
    minimum_mass_kg: f64,
    carried_count: usize,
    volatile_index: usize,
    ports: [PortSpec; 3],
}

impl LiquidPool {
    /// Construct a well-mixed liquid control volume sharing `basis` (or
    /// unidentified `carried_count` species when `basis` is `None`) with the
    /// pure volatile species at `volatile_index`.
    ///
    /// # Errors
    /// Refuses nonpositive heat capacity, reference pressure, minimum mass,
    /// inverted temperature bounds, or `volatile_index >= carried_count`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        basis: Option<StreamBasis>,
        carried_count: usize,
        volatile_index: usize,
        specific_heat_j_kg_k: f64,
        reference_temperature_k: f64,
        reference_enthalpy_j_kg: f64,
        reference_pressure_pa: f64,
        temperature_range_k: [f64; 2],
        minimum_mass_kg: f64,
    ) -> Result<Self, PhaseExchangeError> {
        let carried = basis.as_ref().map_or(carried_count, |b| b.quantities().len());
        if carried == 0 || volatile_index >= carried {
            return Err(PhaseExchangeError::Invalid(
                "liquid pool requires volatile_index < carried species count",
            ));
        }
        check_positive(specific_heat_j_kg_k, "specific_heat_j_kg_k")?;
        check_positive(reference_temperature_k, "reference_temperature_k")?;
        check_finite(reference_enthalpy_j_kg, "reference_enthalpy_j_kg")?;
        check_positive(reference_pressure_pa, "reference_pressure_pa")?;
        check_positive(minimum_mass_kg, "minimum_mass_kg")?;
        let [t_min, t_max] = temperature_range_k;
        if !t_min.is_finite() || !t_max.is_finite() || t_min <= 0.0 || t_min >= t_max {
            return Err(PhaseExchangeError::Invalid("invalid liquid temperature range"));
        }
        if !(t_min..=t_max).contains(&reference_temperature_k) {
            return Err(PhaseExchangeError::Invalid(
                "reference_temperature_k must lie inside temperature_range_k",
            ));
        }
        let stream_id = StableId::new("stream").expect("static port id stream");
        let stream_port = match basis {
            Some(b) => PortSpec::identified_stream(stream_id, PortRole::FlowIn, b),
            None => PortSpec::stream(stream_id, PortRole::FlowIn, carried),
        }
        .map_err(|_| PhaseExchangeError::Invalid("invalid liquid stream port"))?;
        let heat_port = PortSpec::heat(
            StableId::new("heat").expect("static port id heat"),
            PortRole::FlowIn,
        )
        .map_err(|_| PhaseExchangeError::Invalid("invalid liquid heat port"))?;
        let surface_port = PortSpec::signal_out(
            StableId::new("surface").expect("static port id surface"),
            NonZeroUsize::new(3).expect("width 3"),
        );
        Ok(Self {
            specific_heat_j_kg_k,
            reference_temperature_k,
            reference_enthalpy_j_kg,
            reference_pressure_pa,
            temperature_range_k,
            minimum_mass_kg,
            carried_count: carried,
            volatile_index,
            ports: [stream_port, heat_port, surface_port],
        })
    }

    /// Specific enthalpy `h_l(T) = h_ref + c_l * (T - T_ref)` [J/kg].
    #[must_use]
    pub fn specific_enthalpy_j_kg(&self, temperature_k: f64) -> f64 {
        self.reference_enthalpy_j_kg
            + self.specific_heat_j_kg_k * (temperature_k - self.reference_temperature_k)
    }

    /// Construct a validated initial [`LiquidPoolState`] at `(mass_kg, temperature_k)`.
    ///
    /// # Errors
    /// Refuses mass at or below `minimum_mass_kg` or temperature outside `temperature_range_k`.
    pub fn state_at(
        &self,
        mass_kg: f64,
        temperature_k: f64,
    ) -> Result<LiquidPoolState, PhaseExchangeError> {
        if !mass_kg.is_finite() || mass_kg <= self.minimum_mass_kg {
            return Err(PhaseExchangeError::Invalid(
                "liquid mass_kg must exceed minimum_mass_kg",
            ));
        }
        if !temperature_k.is_finite()
            || temperature_k < self.temperature_range_k[0]
            || temperature_k > self.temperature_range_k[1]
        {
            return Err(PhaseExchangeError::Invalid(
                "liquid temperature_k outside admitted range",
            ));
        }
        let enthalpy_j = mass_kg * self.specific_enthalpy_j_kg(temperature_k);
        check_finite(enthalpy_j, "liquid enthalpy overflowed")?;
        Ok(LiquidPoolState {
            mass_kg,
            enthalpy_j,
        })
    }

    /// Temperature [K] recovered from `state`.
    ///
    /// # Errors
    /// Refuses nonfinite or out-of-range state.
    pub fn temperature_k(&self, state: &LiquidPoolState) -> Result<f64, PhaseExchangeError> {
        if !state.mass_kg.is_finite()
            || state.mass_kg <= self.minimum_mass_kg
            || !state.enthalpy_j.is_finite()
        {
            return Err(PhaseExchangeError::Invalid("invalid liquid pool state"));
        }
        let h = state.enthalpy_j / state.mass_kg;
        let t = self.reference_temperature_k
            + (h - self.reference_enthalpy_j_kg) / self.specific_heat_j_kg_k;
        if !t.is_finite() || t < self.temperature_range_k[0] || t > self.temperature_range_k[1] {
            return Err(PhaseExchangeError::Invalid(
                "liquid state temperature outside admitted range",
            ));
        }
        Ok(t)
    }

    /// Volatile species index in the stream's carried coordinates.
    #[must_use]
    pub const fn volatile_index(&self) -> usize {
        self.volatile_index
    }
}

impl Component for LiquidPool {
    type State = LiquidPoolState;
    type Error = PhaseExchangeError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-gas::phase_exchange::LiquidPool",
        state_family: "liquid-pool-enthalpy-v1",
        schema_grammar: "mass_kg f64 [kg]; enthalpy_j f64 [J]",
        codec_grammar: "three u64 words: codec tag, mass_kg bits, enthalpy_j bits",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &LiquidPoolState) -> Result<f64, PhaseExchangeError> {
        let _ = self.temperature_k(state)?;
        Ok(state.enthalpy_j)
    }

    fn stored_mass_kg(&self, state: &LiquidPoolState) -> Result<Option<f64>, PhaseExchangeError> {
        let _ = self.temperature_k(state)?;
        Ok(Some(state.mass_kg))
    }

    fn stored_carried_quantity(
        &self,
        state: &LiquidPoolState,
        carried: usize,
    ) -> Result<Option<f64>, PhaseExchangeError> {
        if carried >= self.carried_count {
            return Ok(None);
        }
        let _ = self.temperature_k(state)?;
        Ok(Some(if carried == self.volatile_index {
            state.mass_kg
        } else {
            0.0
        }))
    }

    fn propose(
        &self,
        old: &LiquidPoolState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut LiquidPoolState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, PhaseExchangeError> {
        cx.checkpoint().map_err(|_| PhaseExchangeError::Cancelled)?;
        check_positive(dt_s, "dt_s")?;
        let sw = STREAM_CARRIED + self.carried_count;
        if inputs.len() != sw + 1 || outputs.len() != sw + 1 + 3 {
            return Err(PhaseExchangeError::Invalid("liquid pool port slice mismatch"));
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(PhaseExchangeError::Invalid("liquid pool inputs must be finite"));
        }

        let t_old = self.temperature_k(old)?;
        let mdot = inputs[STREAM_MASS_RATE];
        let hdot = inputs[STREAM_ENTHALPY_RATE];
        let q_in = inputs[sw];

        let dm = dt_s * mdot;
        let m_new = old.mass_kg + dm;
        if !dm.is_finite() || !m_new.is_finite() {
            return Err(PhaseExchangeError::Invalid("liquid mass update overflowed"));
        }
        if m_new <= self.minimum_mass_kg {
            // Request a shorter step before dry-out.
            let margin = 0.5 * (old.mass_kg - self.minimum_mass_kg);
            let max_dt_s = if mdot < 0.0 && margin > 0.0 {
                (margin / (-mdot)).min(0.5 * dt_s)
            } else {
                0.5 * dt_s
            };
            return Ok(Proposal::Shorten { dt_s: max_dt_s });
        }

        let d_h = dt_s * (hdot + q_in);
        let h_new = old.enthalpy_j + d_h;
        if !d_h.is_finite() || !h_new.is_finite() {
            return Err(PhaseExchangeError::Invalid("liquid enthalpy update overflowed"));
        }
        let candidate = LiquidPoolState {
            mass_kg: m_new,
            enthalpy_j: h_new,
        };
        let t_new = match self.temperature_k(&candidate) {
            Ok(t) => t,
            Err(_) => return Ok(Proposal::Shorten { dt_s: 0.5 * dt_s }),
        };

        let t_mean = 0.5 * (t_old + t_new);
        let h_mean = self.specific_enthalpy_j_kg(t_mean);
        let h_old_spec = old.enthalpy_j / old.mass_kg;

        outputs[STREAM_PRESSURE] = self.reference_pressure_pa;
        outputs[STREAM_SPECIFIC_ENTHALPY] = h_mean;
        for k in 0..self.carried_count {
            outputs[STREAM_CARRIED + k] = if k == self.volatile_index { 1.0 } else { 0.0 };
        }
        outputs[sw] = t_mean;
        outputs[sw + 1] = t_old;
        outputs[sw + 2] = old.mass_kg;
        outputs[sw + 3] = h_old_spec;

        let scale = old.enthalpy_j.abs()
            + h_new.abs()
            + dt_s * (hdot.abs() + q_in.abs())
            + 1.0e-30;
        *new = candidate;
        Ok(Proposal::Step(Receipt {
            stored_change_j: d_h,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 128.0 * f64::EPSILON * scale + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &LiquidPoolState, words: &mut Vec<u64>) -> bool {
        if self.temperature_k(state).is_err() {
            return false;
        }
        words.extend([
            LIQUID_POOL_TAG,
            state.mass_kg.to_bits(),
            state.enthalpy_j.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<LiquidPoolState> {
        let &[tag, m_bits, h_bits] = words else {
            return None;
        };
        if tag != LIQUID_POOL_TAG {
            return None;
        }
        let state = LiquidPoolState {
            mass_kg: f64::from_bits(m_bits),
            enthalpy_j: f64::from_bits(h_bits),
        };
        self.temperature_k(&state).ok()?;
        Some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(LIQUID_POOL_TAG);
        words.push(self.carried_count as u64);
        words.push(self.volatile_index as u64);
        words.extend(
            [
                self.specific_heat_j_kg_k,
                self.reference_temperature_k,
                self.reference_enthalpy_j_kg,
                self.reference_pressure_pa,
                self.temperature_range_k[0],
                self.temperature_range_k[1],
                self.minimum_mass_kg,
            ]
            .map(f64::to_bits),
        );
    }
}

/// Finite-rate Stefan-film evaporation/condensation and film sensible-heat
/// interface [`Component`] v1 wrapping any [`EvaporationLaw`].
///
/// Ports in order:
/// 0. `liquid` (`Carrier::Stream`, `PortRole::EffortIn`): connects to [`LiquidPool`].
/// 1. `gas` (`Carrier::Stream`, `PortRole::EffortIn`): connects to [`crate::component::GasCavity`]
///    or `fs_system::elements::GasVolume`.
/// 2. `liquid_heat` (`Carrier::Heat`, `PortRole::EffortIn`): receives `T_s [K]`,
///    returns `+Q_sensible [W]` leaving liquid into the film.
/// 3. `gas_heat` (`Carrier::Heat`, `PortRole::EffortIn`): receives `T_g [K]`,
///    returns `-Q_sensible [W]` leaving the film into gas.
pub struct StefanPhaseTransfer {
    law: Arc<dyn EvaporationLaw + Send + Sync>,
    law_identity_tag: u64,
    area_m2: f64,
    mass_transfer_coefficient_m_s: f64,
    sensible_heat_transfer_w_m2_k: f64,
    molar_masses_kg_mol: Vec<f64>,
    volatile_index: usize,
    ports: [PortSpec; 4],
}

impl fmt::Debug for StefanPhaseTransfer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StefanPhaseTransfer")
            .field("law_identity_tag", &self.law_identity_tag)
            .field("area_m2", &self.area_m2)
            .field(
                "mass_transfer_coefficient_m_s",
                &self.mass_transfer_coefficient_m_s,
            )
            .field(
                "sensible_heat_transfer_w_m2_k",
                &self.sensible_heat_transfer_w_m2_k,
            )
            .field("volatile_index", &self.volatile_index)
            .finish()
    }
}

impl StefanPhaseTransfer {
    /// Construct a Stefan-film phase-exchange interface over `law` for a
    /// gas mixture whose species molar masses are `molar_masses_kg_mol` with
    /// the evaporating species at `volatile_index`.
    ///
    /// Pass `basis = Some(stream_basis)` matching `LiquidPool` and `GasCavity`
    /// (or `None` for unidentified streams). Setting `sensible_heat_transfer_w_m2_k = 0.0`
    /// isolates pure latent phase transfer without film sensible conduction.
    ///
    /// # Errors
    /// Refuses invalid dimensions, nonpositive area/molar masses, negative
    /// transfer coefficients, or `volatile_index >= molar_masses_kg_mol.len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        law: Arc<dyn EvaporationLaw + Send + Sync>,
        law_identity_tag: u64,
        basis: Option<StreamBasis>,
        molar_masses_kg_mol: Vec<f64>,
        volatile_index: usize,
        area_m2: f64,
        mass_transfer_coefficient_m_s: f64,
        sensible_heat_transfer_w_m2_k: f64,
    ) -> Result<Self, PhaseExchangeError> {
        let carried = molar_masses_kg_mol.len();
        if carried < 2 || volatile_index >= carried {
            return Err(PhaseExchangeError::Invalid(
                "Stefan phase transfer requires >= 2 species (volatile + stagnant carrier) and valid volatile_index",
            ));
        }
        if let Some(ref b) = basis
            && b.quantities().len() != carried
        {
            return Err(PhaseExchangeError::Invalid(
                "molar_masses_kg_mol length must match StreamBasis carried quantities",
            ));
        }
        for &mm in &molar_masses_kg_mol {
            check_positive(mm, "molar_masses_kg_mol")?;
        }
        check_positive(area_m2, "area_m2")?;
        if !mass_transfer_coefficient_m_s.is_finite() || mass_transfer_coefficient_m_s < 0.0 {
            return Err(PhaseExchangeError::Invalid(
                "mass_transfer_coefficient_m_s must be nonnegative finite",
            ));
        }
        if !sensible_heat_transfer_w_m2_k.is_finite() || sensible_heat_transfer_w_m2_k < 0.0 {
            return Err(PhaseExchangeError::Invalid(
                "sensible_heat_transfer_w_m2_k must be nonnegative finite",
            ));
        }
        let mk_stream = |name: &'static str| -> Result<PortSpec, PhaseExchangeError> {
            let id = StableId::new(name).expect("static stream port id");
            match basis.clone() {
                Some(b) => PortSpec::identified_stream(id, PortRole::EffortIn, b),
                None => PortSpec::stream(id, PortRole::EffortIn, carried),
            }
            .map_err(|_| PhaseExchangeError::Invalid("invalid phase-transfer stream port"))
        };
        let liquid = mk_stream("liquid")?;
        let gas = mk_stream("gas")?;
        let liquid_heat = PortSpec::heat(
            StableId::new("liquid_heat").expect("static port id liquid_heat"),
            PortRole::EffortIn,
        )
        .map_err(|_| PhaseExchangeError::Invalid("invalid liquid_heat port"))?;
        let gas_heat = PortSpec::heat(
            StableId::new("gas_heat").expect("static port id gas_heat"),
            PortRole::EffortIn,
        )
        .map_err(|_| PhaseExchangeError::Invalid("invalid gas_heat port"))?;
        Ok(Self {
            law,
            law_identity_tag,
            area_m2,
            mass_transfer_coefficient_m_s,
            sensible_heat_transfer_w_m2_k,
            molar_masses_kg_mol,
            volatile_index,
            ports: [liquid, gas, liquid_heat, gas_heat],
        })
    }
}

impl Component for StefanPhaseTransfer {
    type State = ();
    type Error = PhaseExchangeError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-gas::phase_exchange::StefanPhaseTransfer",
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

    fn stored_energy_j(&self, (): &()) -> Result<f64, PhaseExchangeError> {
        Ok(0.0)
    }

    fn stored_entropy_j_per_k(&self, (): &()) -> Result<Option<f64>, PhaseExchangeError> {
        Ok(Some(0.0))
    }

    fn stored_mass_kg(&self, (): &()) -> Result<Option<f64>, PhaseExchangeError> {
        Ok(Some(0.0))
    }

    fn stored_carried_quantity(
        &self,
        (): &(),
        carried: usize,
    ) -> Result<Option<f64>, PhaseExchangeError> {
        Ok((carried < self.molar_masses_kg_mol.len()).then_some(0.0))
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, PhaseExchangeError> {
        cx.checkpoint().map_err(|_| PhaseExchangeError::Cancelled)?;
        check_positive(dt_s, "dt_s")?;
        let carried = self.molar_masses_kg_mol.len();
        let sw = STREAM_CARRIED + carried;
        let expected_len = 2 * sw + 2;
        if inputs.len() != expected_len || outputs.len() != expected_len {
            return Err(PhaseExchangeError::Invalid(
                "StefanPhaseTransfer port slice length mismatch",
            ));
        }
        if !inputs.iter().all(|v| v.is_finite()) {
            return Err(PhaseExchangeError::Invalid(
                "StefanPhaseTransfer inputs must be finite",
            ));
        }

        let liq_in = &inputs[..sw];
        let gas_in = &inputs[sw..2 * sw];
        let t_s = check_positive(inputs[2 * sw], "liquid surface temperature_k")?;
        let t_g = check_positive(inputs[2 * sw + 1], "gas temperature_k")?;

        let p_g = check_positive(gas_in[STREAM_PRESSURE], "gas pressure_pa")?;
        let h_l = check_finite(liq_in[STREAM_SPECIFIC_ENTHALPY], "liquid specific enthalpy")?;

        // Convert gas species mass fractions to volatile mole fraction x_v (zero allocations).
        let mut total_moles_per_kg = 0.0_f64;
        let mut volatile_moles_per_kg = 0.0_f64;
        for (k, &mm) in self.molar_masses_kg_mol.iter().enumerate() {
            let y_k = gas_in[STREAM_CARRIED + k];
            if y_k < -1.0e-12 {
                return Err(PhaseExchangeError::Invalid(
                    "negative gas species mass fraction",
                ));
            }
            let y_clamped = y_k.max(0.0);
            let moles = y_clamped / mm;
            total_moles_per_kg += moles;
            if k == self.volatile_index {
                volatile_moles_per_kg = moles;
            }
        }
        if !(total_moles_per_kg.is_finite() && total_moles_per_kg > 0.0) {
            return Err(PhaseExchangeError::Invalid(
                "gas species mass fractions sum to zero",
            ));
        }
        let x_v = (volatile_moles_per_kg / total_moles_per_kg).clamp(0.0, 1.0);
        let p_v = x_v * p_g;

        let props = fs_thermal::evaporation::properties(self.law.as_ref(), t_s)?;
        let t_film = 0.5 * (t_s + t_g);
        let film = GasFilm {
            total_pressure_pa: p_g,
            vapor_partial_pressure_pa: p_v,
            temperature_k: t_film,
            mass_transfer_coefficient_m_s: self.mass_transfer_coefficient_m_s,
        };
        let flux = self
            .law
            .evaluate_film(props, t_s, film, self.law.interface_kinetics())?;

        let mdot = check_finite(self.area_m2 * flux.mass_flux_kg_m2_s, "evaporation mass rate")?;
        // Vapor stream enthalpy in the shared datum: h_v(T_s) = h_l(T_s) + h_fg(T_s).
        // When mdot > 0 (evaporation), liquid loses mdot * (h_l + h_fg) and cools by
        // mdot * h_fg; when mdot < 0 (condensation), gas deposits |mdot| * (h_l + h_fg)
        // into liquid, warming it by |mdot| * h_fg.
        let h_vapor = check_finite(h_l + props.latent_heat_j_kg, "vapor stream enthalpy")?;
        let hdot = check_finite(mdot * h_vapor, "evaporation enthalpy rate")?;

        let q_sensible = check_finite(
            self.sensible_heat_transfer_w_m2_k * self.area_m2 * (t_s - t_g),
            "film sensible heat rate",
        )?;
        let entropy_generated_j_per_k = check_finite(
            dt_s * q_sensible * (1.0 / t_g - 1.0 / t_s),
            "film sensible entropy",
        )?;
        if entropy_generated_j_per_k < -1.0e-18 {
            return Err(PhaseExchangeError::Invalid("negative sensible entropy"));
        }
        let entropy_generated_j_per_k = entropy_generated_j_per_k.max(0.0);

        outputs.fill(0.0);
        // Port 0 (`liquid`): positive into interface = leaving liquid.
        outputs[STREAM_MASS_RATE] = mdot;
        outputs[STREAM_ENTHALPY_RATE] = hdot;
        outputs[STREAM_CARRIED + self.volatile_index] = mdot;
        // Port 1 (`gas`): negative into interface = entering gas.
        outputs[sw + STREAM_MASS_RATE] = -mdot;
        outputs[sw + STREAM_ENTHALPY_RATE] = -hdot;
        outputs[sw + STREAM_CARRIED + self.volatile_index] = -mdot;
        // Heat ports: +q leaves liquid into interface, -q leaves interface into gas.
        outputs[2 * sw] = q_sensible;
        outputs[2 * sw + 1] = -q_sensible;

        let scale = dt_s * (hdot.abs() + q_sensible.abs()) + 1.0e-30;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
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
        words.push(STEFAN_TRANSFER_TAG);
        words.push(self.law_identity_tag);
        words.push(self.volatile_index as u64);
        words.push(self.molar_masses_kg_mol.len() as u64);
        for &mm in &self.molar_masses_kg_mol {
            words.push(mm.to_bits());
        }
        words.extend(
            [
                self.area_m2,
                self.mass_transfer_coefficient_m_s,
                self.sensible_heat_transfer_w_m2_k,
            ]
            .map(f64::to_bits),
        );
    }
}
