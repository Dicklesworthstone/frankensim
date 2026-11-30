//! Hysteretic commercial kitchen safety interlocks: [`HighLimitThermostat`]
//! (UL 197 fryer 450 F latching or deadband cutout) and [`DryBoilCutoff`].

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{Class, Component, EndOfStep, PortSpec, PortTangent, Proposal, Receipt};

use super::{
    KitchenElementError, check_len, finite, inputs_finite, non_negative, positive, signal_in_port,
    signal_out_port, temperature,
};

/// UL 197 commercial deep-fat fryer maximum high-limit safety trip temperature:
/// `450 F = (450 - 32) * 5/9 + 273.15 = 505.372222... K`.
pub const UL197_FRYER_HIGH_LIMIT_K: f64 = (450.0 - 32.0) * (5.0 / 9.0) + 273.15;

/// Small derivative floor [unit/s] below which linear crossing extrapolation is
/// suppressed in `next_event_s` to prevent overflow or spurious huge steps.
const RATE_EPS: f64 = 1.0e-12;

// ===========================================================================
// 5. HighLimitThermostat
// ===========================================================================

/// Accepted state of [`HighLimitThermostat`].
#[derive(Debug, Clone, PartialEq)]
pub struct HighLimitState {
    /// Whether the safety cutoff is currently tripped (`true` = power cut).
    pub tripped: bool,
    /// Last accepted sensed temperature [K].
    pub last_temp_k: f64,
    /// Last accepted temperature slope `dT/dt` [K/s] for `next_event_s` projection.
    pub temp_rate_k_s: f64,
    /// Cumulative number of healthy -> tripped transitions.
    pub trip_count: u64,
}

impl HighLimitState {
    /// Initial healthy state at `initial_temp_k` [K] (`> 0`).
    pub fn healthy(initial_temp_k: f64) -> Result<Self, KitchenElementError> {
        Ok(Self {
            tripped: false,
            last_temp_k: temperature("initial_temp_k [K]", initial_temp_k)?,
            temp_rate_k_s: 0.0,
            trip_count: 0,
        })
    }

    fn is_valid(&self) -> bool {
        self.last_temp_k.is_finite() && self.last_temp_k > 0.0 && self.temp_rate_k_s.is_finite()
    }
}

/// Latching or deadband-hysteretic thermal high-limit cutoff (for example UL 197
/// commercial fryer 450 F / `505.37 K` manual-reset safety thermostat).
///
/// Ports:
/// - `sense`: `SignalIn` width 1 (sensed temperature [K])
/// - `enable`: `SignalOut` width 1 (`1.0` healthy, `0.0` tripped)
/// - `tripped`: `SignalOut` width 1 (`0.0` healthy, `1.0` tripped)
#[derive(Debug, Clone)]
pub struct HighLimitThermostat {
    trip_temp_k: f64,
    reset_temp_k: f64,
    latching: bool,
    ports: [PortSpec; 3],
}

impl HighLimitThermostat {
    /// Create a latching (manual-reset) high-limit thermostat tripping at
    /// `trip_temp_k` [K].
    pub fn latching(trip_temp_k: f64) -> Result<Self, KitchenElementError> {
        let trip = temperature("trip_temp_k [K]", trip_temp_k)?;
        Ok(Self {
            trip_temp_k: trip,
            reset_temp_k: trip,
            latching: true,
            ports: [
                signal_in_port("sense", 1)?,
                signal_out_port("enable", 1)?,
                signal_out_port("tripped", 1)?,
            ],
        })
    }

    /// Create a canonical UL 197 fryer latching high-limit cutoff (`450 F`).
    pub fn ul197_fryer_latching() -> Result<Self, KitchenElementError> {
        Self::latching(UL197_FRYER_HIGH_LIMIT_K)
    }

    /// Create an auto-resetting hysteretic high-limit thermostat that trips at
    /// `trip_temp_k` [K] and resets once temperature drops to `<= reset_temp_k`
    /// (`0 < reset_temp_k < trip_temp_k`).
    pub fn deadband(trip_temp_k: f64, reset_temp_k: f64) -> Result<Self, KitchenElementError> {
        let trip = temperature("trip_temp_k [K]", trip_temp_k)?;
        let reset = temperature("reset_temp_k [K]", reset_temp_k)?;
        if reset >= trip {
            return Err(KitchenElementError::Parameter {
                name: "reset_temp_k must be strictly below trip_temp_k",
                value: reset,
            });
        }
        Ok(Self {
            trip_temp_k: trip,
            reset_temp_k: reset,
            latching: false,
            ports: [
                signal_in_port("sense", 1)?,
                signal_out_port("enable", 1)?,
                signal_out_port("tripped", 1)?,
            ],
        })
    }

    /// Trip threshold [K].
    #[must_use]
    pub fn trip_temp_k(&self) -> f64 {
        self.trip_temp_k
    }

    /// Reset threshold [K] (only active when `!is_latching()`).
    #[must_use]
    pub fn reset_temp_k(&self) -> f64 {
        self.reset_temp_k
    }

    /// Whether the thermostat stays tripped until manual reset.
    #[must_use]
    pub fn is_latching(&self) -> bool {
        self.latching
    }
}

impl Component for HighLimitThermostat {
    type State = HighLimitState;
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::kitchen::HighLimitThermostat",
        state_family: "high-limit-thermostat",
        schema_grammar: "tripped u64 (0|1); last_temp_k f64; temp_rate_k_s f64; trip_count u64",
        codec_grammar: "four u64 words: tripped flag, last_temp_k bits, temp_rate_k_s bits, trip_count",
        codec_version: 1,
    });

    fn encode_state(&self, state: &HighLimitState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.extend([
            u64::from(state.tripped),
            state.last_temp_k.to_bits(),
            state.temp_rate_k_s.to_bits(),
            state.trip_count,
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<HighLimitState> {
        let &[tripped_word, temp_bits, rate_bits, trip_count] = words else {
            return None;
        };
        let tripped = match tripped_word {
            0 => false,
            1 => true,
            _ => return None,
        };
        let state = HighLimitState {
            tripped,
            last_temp_k: f64::from_bits(temp_bits),
            temp_rate_k_s: f64::from_bits(rate_bits),
            trip_count,
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.trip_temp_k.to_bits(),
            self.reset_temp_k.to_bits(),
            u64::from(self.latching),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, _state: &HighLimitState) -> Result<f64, KitchenElementError> {
        Ok(0.0)
    }

    fn next_event_s(&self, state: &HighLimitState) -> Option<f64> {
        if !state.is_valid() {
            return None;
        }
        if !state.tripped && state.last_temp_k < self.trip_temp_k && state.temp_rate_k_s > RATE_EPS
        {
            let dt = (self.trip_temp_k - state.last_temp_k) / state.temp_rate_k_s;
            return (dt.is_finite() && dt > 0.0).then_some(dt);
        }
        if state.tripped
            && !self.latching
            && state.last_temp_k > self.reset_temp_k
            && state.temp_rate_k_s < -RATE_EPS
        {
            let dt = (state.last_temp_k - self.reset_temp_k) / (-state.temp_rate_k_s);
            return (dt.is_finite() && dt > 0.0).then_some(dt);
        }
        None
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &HighLimitState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut HighLimitState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 1)?;
        check_len("outputs", outputs.len(), 2)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old.last_temp_k [K]",
                value: old.last_temp_k,
            });
        }
        let temp_k = temperature("sensed_temp_k [K]", inputs[0])?;
        let rate_k_s = finite("temp_rate_k_s [K/s]", (temp_k - old.last_temp_k) / dt_s)?;
        let (tripped, trip_count) = if !old.tripped && temp_k >= self.trip_temp_k {
            (true, old.trip_count.saturating_add(1))
        } else if old.tripped && !self.latching && temp_k <= self.reset_temp_k {
            (false, old.trip_count)
        } else {
            (old.tripped, old.trip_count)
        };
        *new = HighLimitState {
            tripped,
            last_temp_k: temp_k,
            temp_rate_k_s: rate_k_s,
            trip_count,
        };
        outputs[0] = if tripped { 0.0 } else { 1.0 };
        outputs[1] = if tripped { 1.0 } else { 0.0 };
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

impl PortTangent for HighLimitThermostat {
    fn jvp(
        &self,
        old: &HighLimitState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 1)?;
        check_len("d_inputs", d_inputs.len(), 1)?;
        check_len("d_outputs", d_outputs.len(), 2)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old.last_temp_k [K]",
                value: old.last_temp_k,
            });
        }
        temperature("sensed_temp_k [K]", inputs[0])?;
        inputs_finite(d_inputs)?;
        // Piecewise-constant switching output has zero interior sensitivity.
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp(
        &self,
        old: &HighLimitState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 1)?;
        check_len("bar_outputs", bar_outputs.len(), 2)?;
        check_len("bar_inputs", bar_inputs.len(), 1)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old.last_temp_k [K]",
                value: old.last_temp_k,
            });
        }
        temperature("sensed_temp_k [K]", inputs[0])?;
        inputs_finite(bar_outputs)?;
        bar_inputs.fill(0.0);
        Ok(())
    }
}

// ===========================================================================
// 6. DryBoilCutoff
// ===========================================================================

/// Accepted state of [`DryBoilCutoff`].
#[derive(Debug, Clone, PartialEq)]
pub struct DryBoilState {
    /// Whether the dry-boil safety cutoff is tripped (`true` = power cut).
    pub tripped: bool,
    /// Diagnostic bitmask: `0 = healthy`, `1 = low_mass`, `2 = over_temp`,
    /// `3 = both_low_mass_and_over_temp`.
    pub diagnostic_code: u64,
    /// Last accepted sensed liquid mass [kg].
    pub last_mass_kg: f64,
    /// Last accepted mass rate `dm/dt` [kg/s].
    pub mass_rate_kg_s: f64,
    /// Last accepted vessel temperature [K].
    pub last_temp_k: f64,
    /// Last accepted temperature slope `dT/dt` [K/s].
    pub temp_rate_k_s: f64,
}

impl DryBoilState {
    /// Initial healthy state for a vessel holding `initial_mass_kg` at
    /// `initial_temp_k` [K].
    pub fn healthy(initial_mass_kg: f64, initial_temp_k: f64) -> Result<Self, KitchenElementError> {
        Ok(Self {
            tripped: false,
            diagnostic_code: 0,
            last_mass_kg: non_negative("initial_mass_kg [kg]", initial_mass_kg)?,
            mass_rate_kg_s: 0.0,
            last_temp_k: temperature("initial_temp_k [K]", initial_temp_k)?,
            temp_rate_k_s: 0.0,
        })
    }

    fn is_valid(&self) -> bool {
        self.diagnostic_code <= 3
            && self.last_mass_kg.is_finite()
            && self.last_mass_kg >= 0.0
            && self.mass_rate_kg_s.is_finite()
            && self.last_temp_k.is_finite()
            && self.last_temp_k > 0.0
            && self.temp_rate_k_s.is_finite()
    }
}

/// Mass + vessel-temperature boil-dry safety cutoff for steam kettles, braising
/// pans, sous-vide circulators, and combi boilers.
///
/// Ports:
/// - `sense`: `SignalIn` width 2 (`[liquid_mass_kg, vessel_temp_k]`)
/// - `cutoff`: `SignalOut` width 2 (`[enable (1.0 healthy / 0.0 tripped), diagnostic_code (0..3)]`)
#[derive(Debug, Clone)]
pub struct DryBoilCutoff {
    min_mass_kg: f64,
    reset_mass_kg: f64,
    max_vessel_temp_k: f64,
    reset_vessel_temp_k: f64,
    latching: bool,
    ports: [PortSpec; 2],
}

impl DryBoilCutoff {
    /// Construct a dry-boil safety interlock.
    ///
    /// When `latching == false`, requires `reset_mass_kg > min_mass_kg` and
    /// `reset_vessel_temp_k < max_vessel_temp_k` for hysteresis.
    pub fn new(
        min_mass_kg: f64,
        reset_mass_kg: f64,
        max_vessel_temp_k: f64,
        reset_vessel_temp_k: f64,
        latching: bool,
    ) -> Result<Self, KitchenElementError> {
        let min_m = non_negative("min_mass_kg [kg]", min_mass_kg)?;
        let res_m = non_negative("reset_mass_kg [kg]", reset_mass_kg)?;
        let max_t = temperature("max_vessel_temp_k [K]", max_vessel_temp_k)?;
        let res_t = temperature("reset_vessel_temp_k [K]", reset_vessel_temp_k)?;
        if !latching && res_m <= min_m {
            return Err(KitchenElementError::Parameter {
                name: "reset_mass_kg must exceed min_mass_kg when non-latching",
                value: res_m,
            });
        }
        if !latching && res_t >= max_t {
            return Err(KitchenElementError::Parameter {
                name: "reset_vessel_temp_k must be below max_vessel_temp_k when non-latching",
                value: res_t,
            });
        }
        Ok(Self {
            min_mass_kg: min_m,
            reset_mass_kg: res_m,
            max_vessel_temp_k: max_t,
            reset_vessel_temp_k: res_t,
            latching,
            ports: [signal_in_port("sense", 2)?, signal_out_port("cutoff", 2)?],
        })
    }

    /// Low-mass trip threshold [kg].
    #[must_use]
    pub fn min_mass_kg(&self) -> f64 {
        self.min_mass_kg
    }

    /// High-temperature trip threshold [K].
    #[must_use]
    pub fn max_vessel_temp_k(&self) -> f64 {
        self.max_vessel_temp_k
    }
}

impl Component for DryBoilCutoff {
    type State = DryBoilState;
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-system::elements::kitchen::DryBoilCutoff",
        state_family: "dry-boil-cutoff",
        schema_grammar: "tripped u64; diagnostic_code u64; last_mass_kg f64; mass_rate_kg_s f64; last_temp_k f64; temp_rate_k_s f64",
        codec_grammar: "six u64 words: tripped, diagnostic_code, and four IEEE-754 f64 bit patterns",
        codec_version: 1,
    });

    fn encode_state(&self, state: &DryBoilState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.extend([
            u64::from(state.tripped),
            state.diagnostic_code,
            state.last_mass_kg.to_bits(),
            state.mass_rate_kg_s.to_bits(),
            state.last_temp_k.to_bits(),
            state.temp_rate_k_s.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<DryBoilState> {
        let &[t_w, diag, m_b, mr_b, temp_b, tr_b] = words else {
            return None;
        };
        let tripped = match t_w {
            0 => false,
            1 => true,
            _ => return None,
        };
        let state = DryBoilState {
            tripped,
            diagnostic_code: diag,
            last_mass_kg: f64::from_bits(m_b),
            mass_rate_kg_s: f64::from_bits(mr_b),
            last_temp_k: f64::from_bits(temp_b),
            temp_rate_k_s: f64::from_bits(tr_b),
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.min_mass_kg.to_bits(),
            self.reset_mass_kg.to_bits(),
            self.max_vessel_temp_k.to_bits(),
            self.reset_vessel_temp_k.to_bits(),
            u64::from(self.latching),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, _state: &DryBoilState) -> Result<f64, KitchenElementError> {
        Ok(0.0)
    }

    fn next_event_s(&self, state: &DryBoilState) -> Option<f64> {
        if !state.is_valid() {
            return None;
        }
        let mut earliest: Option<f64> = None;
        let mut consider = |dt: f64| {
            if dt.is_finite() && dt > 0.0 {
                earliest = Some(match earliest {
                    Some(prev) => prev.min(dt),
                    None => dt,
                });
            }
        };
        if !state.tripped {
            if state.last_mass_kg > self.min_mass_kg && state.mass_rate_kg_s < -RATE_EPS {
                consider((state.last_mass_kg - self.min_mass_kg) / (-state.mass_rate_kg_s));
            }
            if state.last_temp_k < self.max_vessel_temp_k && state.temp_rate_k_s > RATE_EPS {
                consider((self.max_vessel_temp_k - state.last_temp_k) / state.temp_rate_k_s);
            }
        } else if !self.latching {
            if state.last_mass_kg < self.reset_mass_kg && state.mass_rate_kg_s > RATE_EPS {
                consider((self.reset_mass_kg - state.last_mass_kg) / state.mass_rate_kg_s);
            }
            if state.last_temp_k > self.reset_vessel_temp_k && state.temp_rate_k_s < -RATE_EPS {
                consider((state.last_temp_k - self.reset_vessel_temp_k) / (-state.temp_rate_k_s));
            }
        }
        earliest
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &DryBoilState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut DryBoilState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 2)?;
        check_len("outputs", outputs.len(), 2)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old DryBoilState",
                value: old.last_mass_kg,
            });
        }
        let mass_kg = non_negative("liquid_mass_kg [kg]", inputs[0])?;
        let temp_k = temperature("vessel_temp_k [K]", inputs[1])?;
        let mass_rate = finite("mass_rate_kg_s [kg/s]", (mass_kg - old.last_mass_kg) / dt_s)?;
        let temp_rate = finite("temp_rate_k_s [K/s]", (temp_k - old.last_temp_k) / dt_s)?;

        let low_mass = mass_kg <= self.min_mass_kg;
        let over_temp = temp_k >= self.max_vessel_temp_k;
        let live_diag = u64::from(low_mass) + 2 * u64::from(over_temp);

        let (tripped, diagnostic_code) = if !old.tripped {
            if live_diag > 0 {
                (true, live_diag)
            } else {
                (false, 0)
            }
        } else if !self.latching
            && mass_kg >= self.reset_mass_kg
            && temp_k <= self.reset_vessel_temp_k
        {
            (false, 0)
        } else {
            (
                true,
                if live_diag > 0 {
                    live_diag
                } else {
                    old.diagnostic_code.max(1)
                },
            )
        };

        *new = DryBoilState {
            tripped,
            diagnostic_code,
            last_mass_kg: mass_kg,
            mass_rate_kg_s: mass_rate,
            last_temp_k: temp_k,
            temp_rate_k_s: temp_rate,
        };
        outputs[0] = if tripped { 0.0 } else { 1.0 };
        outputs[1] = diagnostic_code as f64;
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

impl PortTangent for DryBoilCutoff {
    fn jvp(
        &self,
        old: &DryBoilState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 2)?;
        check_len("d_inputs", d_inputs.len(), 2)?;
        check_len("d_outputs", d_outputs.len(), 2)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old DryBoilState",
                value: old.last_mass_kg,
            });
        }
        non_negative("liquid_mass_kg [kg]", inputs[0])?;
        temperature("vessel_temp_k [K]", inputs[1])?;
        inputs_finite(d_inputs)?;
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp(
        &self,
        old: &DryBoilState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 2)?;
        check_len("bar_outputs", bar_outputs.len(), 2)?;
        check_len("bar_inputs", bar_inputs.len(), 2)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old DryBoilState",
                value: old.last_mass_kg,
            });
        }
        non_negative("liquid_mass_kg [kg]", inputs[0])?;
        temperature("vessel_temp_k [K]", inputs[1])?;
        inputs_finite(bar_outputs)?;
        bar_inputs.fill(0.0);
        Ok(())
    }
}
