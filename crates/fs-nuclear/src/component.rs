//! Frozen `fs-ports::Component` v1 point-reactor owner (`3gc12.11.21.3`).
//!
//! Composes [`crate::kinetics::PointKineticsState`] (backed by `fs_la::decay::reaction`
//! via [`PointKineticsWorkspace`]), [`crate::kinetics::TemperatureFeedback`], and
//! [`crate::FissionState`] behind `fs_ports::component::Component` with zero warm
//! heap allocations in `propose`.
//!
//! # Ports
//!
//! | Index | Id | Carrier / role | Width | Receives | Returns |
//! | --- | --- | --- | --- | --- | --- |
//! | 0 | `heat` | `Heat`, `EffortIn` | 1 | fuel temperature `T` [K] | `-P_th` (delivered heat out) [W] |
//! | 1 | `reactivity` | `SignalIn` | 1 | external reactivity `rho_ext` [1] | — |
//! | 2 | `power` | `SignalOut` | 4 | — | `[fission_power_w, decay_power_w, n, escaped_power_w]` |
//!
//! # Thermodynamic receipt (zero-datum `Heater`-style nuclear source account)
//!
//! Only the **deposited** thermal channel enters the energy ledger; outward
//! transportable radiation must be zero (routed by a separate radiation owner),
//! and escaped (neutrino) energy never enters the ledger (it is reported on
//! `power[POWER_ESCAPED_W]`).
//!
//! Stored energy is `delayed_deposited_j + source_energy_j`, where
//! `source_energy_j` starts at `0.0` and is debited once per accepted fission
//! by `fissions * deposited_energy_per_fission_j`. Thus:
//! - During fission, nuclear energy moves from the source account into prompt
//!   heat (`-P_th * dt`) and into the delayed-energy reservoirs (`dE_delayed`).
//! - After scram (`fissions == 0`), the source account stays constant while the
//!   delayed reservoirs discharge into `heat`.
//! - In every step, `delta(delayed_deposited_j + source_energy_j) == -Q_dep == port_energy_in_j`,
//!   `dissipated_j == Q_dep >= 0`, and `entropy_generated_j_per_k == Q_dep / T >= 0`.
//!
//! # `PortTangent` omission
//!
//! `PortTangent` is deliberately omitted on this first v1 binding because
//! `fs_la::decay::reaction` does not yet expose an allocation-free analytical
//! Fréchet derivative `d(exp(A(rho)*dt))/drho`. `PointReactor` declares
//! `Class::Smooth`, so `fs-system` interface solvers obtain tangents via their
//! smooth port-difference probe without any hidden allocation or `RefCell`.

#![deny(unsafe_code)]

use core::fmt;
use core::num::NonZeroUsize;
use std::sync::Arc;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::StableId;
use fs_ports::component::{
    Class, Component, ContractViolation, PortRole, PortSpec, Proposal, Receipt,
};

use crate::kinetics::{
    KineticsBudget, KineticsError, PointKineticsModel, PointKineticsState, PointKineticsWorkspace,
    TemperatureFeedback,
};
use crate::{FissionBudget, FissionError, FissionModel, FissionState};

const POINT_REACTOR_STATE_TAG: u64 = 0x4653_4E55_4350_5231; // "FSNUCPR1"

/// Signal output lane on port `power`: step-mean recoverable fission power [W].
pub const POWER_FISSION_W: usize = 0;
/// Signal output lane on port `power`: endpoint delayed-heat decay power [W].
pub const POWER_DECAY_W: usize = 1;
/// Signal output lane on port `power`: endpoint neutron population amplitude `n`.
pub const POWER_NEUTRON_POP: usize = 2;
/// Signal output lane on port `power`: step-mean escaped (neutrino) power [W] (excluded from ledger).
pub const POWER_ESCAPED_W: usize = 3;

/// Typed refusal from constructing or stepping [`PointReactor`].
#[derive(Clone, Debug, PartialEq)]
pub enum PointReactorError {
    /// Invalid configuration, normalization, port length, or state mismatch.
    Invalid(&'static str),
    /// Non-finite state or port value.
    NonFinite,
    /// Fuel temperature on port `heat` must be finite and strictly positive [K].
    TemperatureOutOfDomain(f64),
    /// Point-kinetics or temperature-feedback refusal.
    Kinetics(KineticsError),
    /// Fission inventory / decay-heat accounting refusal.
    Fission(FissionError),
    /// Cooperative cancellation requested via `Cx`.
    Cancelled,
    /// Fixed port declaration refused by `fs-ports`.
    Port(ContractViolation),
}

impl fmt::Display for PointReactorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "invalid point-reactor input or state: {msg}"),
            Self::NonFinite => f.write_str("non-finite point-reactor state or port value"),
            Self::TemperatureOutOfDomain(t) => {
                write!(f, "point-reactor fuel temperature out of domain: {t} K")
            }
            Self::Kinetics(err) => write!(f, "point-reactor kinetics error: {err}"),
            Self::Fission(err) => write!(f, "point-reactor fission error: {err}"),
            Self::Cancelled => f.write_str("point-reactor step cancelled"),
            Self::Port(err) => write!(f, "point-reactor port error: {err}"),
        }
    }
}

impl std::error::Error for PointReactorError {}

impl From<KineticsError> for PointReactorError {
    fn from(value: KineticsError) -> Self {
        match value {
            KineticsError::Cancelled => Self::Cancelled,
            other => Self::Kinetics(other),
        }
    }
}

impl From<FissionError> for PointReactorError {
    fn from(value: FissionError) -> Self {
        match value {
            FissionError::Cancelled => Self::Cancelled,
            other => Self::Fission(other),
        }
    }
}

impl From<ContractViolation> for PointReactorError {
    fn from(value: ContractViolation) -> Self {
        Self::Port(value)
    }
}

/// Complete accepted state of [`PointReactor`], plus a transient reusable
/// [`PointKineticsWorkspace`] for allocation-free warm `propose` calls.
///
/// `PartialEq` and `encode_state` cover only the physical state (`kinetics`,
/// `fission`, compensated zero-datum `source_energy_j`, `clock_s`), ignoring
/// scratch capacity/contents inside `workspace`.
#[derive(Clone, Debug)]
pub struct PointReactorState {
    /// Neutron population amplitude and delayed-neutron precursor coordinates.
    pub kinetics: PointKineticsState,
    /// Finite fuel inventory, delayed-energy reservoirs, and cumulative releases.
    pub fission: FissionState,
    /// Compensated zero-datum nuclear source account, high word [J] (`<= 0`).
    pub source_energy_hi_j: f64,
    /// Compensated zero-datum nuclear source account, low word [J].
    pub source_energy_lo_j: f64,
    /// Monotonic accepted reactor clock [s].
    pub clock_s: f64,
    workspace: PointKineticsWorkspace,
}

impl PartialEq for PointReactorState {
    fn eq(&self, other: &Self) -> bool {
        self.kinetics == other.kinetics
            && self.fission == other.fission
            && self.source_energy_hi_j == other.source_energy_hi_j
            && self.source_energy_lo_j == other.source_energy_lo_j
            && self.clock_s == other.clock_s
    }
}

impl PointReactorState {
    /// Total zero-datum nuclear source account [J] (`<= 0`).
    #[must_use]
    pub fn source_energy_j(&self) -> f64 {
        self.source_energy_hi_j + self.source_energy_lo_j
    }

    /// Construct a fresh state with pre-allocated kinetics workspace.
    ///
    /// # Errors
    /// Refuses non-finite source/clock values.
    pub fn new(
        kinetics: PointKineticsState,
        fission: FissionState,
        source_energy_j: f64,
        clock_s: f64,
    ) -> Result<Self, PointReactorError> {
        if !source_energy_j.is_finite() || !clock_s.is_finite() || clock_s < 0.0 {
            return Err(PointReactorError::Invalid(
                "source energy must be finite and clock must be finite and nonnegative",
            ));
        }
        let groups = kinetics.model().groups().len();
        Ok(Self {
            kinetics,
            fission,
            source_energy_hi_j: source_energy_j,
            source_energy_lo_j: 0.0,
            clock_s,
            workspace: PointKineticsWorkspace::with_delayed_groups(groups),
        })
    }
}

/// Composable `fs-ports::Component` v1 point-reactor owner.
#[derive(Clone, Debug)]
pub struct PointReactor {
    kinetics_model: Arc<PointKineticsModel>,
    fission_model: Arc<FissionModel>,
    feedback: Option<TemperatureFeedback>,
    fissions_per_s_per_unit_n: f64,
    external_source_per_s: f64,
    kinetics_budget: KineticsBudget,
    kinetics_relative_tolerance: f64,
    fission_budget: FissionBudget,
    deposited_per_fission_j: f64,
    group_deposited_fraction: Vec<f64>,
    ports: [PortSpec; 3],
}

fn stable_id(name: &'static str) -> Result<StableId, PointReactorError> {
    StableId::new(name).map_err(|_| PointReactorError::Invalid("invalid static port identifier"))
}

fn build_ports() -> Result<[PortSpec; 3], PointReactorError> {
    let one = NonZeroUsize::new(1).expect("1 > 0");
    let four = NonZeroUsize::new(4).expect("4 > 0");
    Ok([
        PortSpec::heat(stable_id("heat")?, PortRole::EffortIn)?,
        PortSpec::signal_in(stable_id("reactivity")?, one),
        PortSpec::signal_out(stable_id("power")?, four),
    ])
}

fn two_sum_add(hi: f64, lo: f64, value: f64) -> Result<(f64, f64), PointReactorError> {
    let s = hi + value;
    if !s.is_finite() {
        return Err(PointReactorError::NonFinite);
    }
    let b = s - hi;
    let e = (hi - (s - b)) + (value - b);
    let corr = lo + e;
    let new_hi = s + corr;
    let new_lo = corr - (new_hi - s);
    if !new_hi.is_finite() || !new_lo.is_finite() {
        return Err(PointReactorError::NonFinite);
    }
    Ok((new_hi, new_lo))
}

fn hash_str_words(s: &str, words: &mut Vec<u64>) {
    words.push(s.len() as u64);
    for chunk in s.as_bytes().chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        words.push(u64::from_le_bytes(buf));
    }
}

impl PointReactor {
    /// Construct a point-reactor component from explicit immutable models,
    /// optional temperature feedback, flux-to-fission normalization
    /// (`fissions_per_s = n * fissions_per_s_per_unit_n`), and budgets.
    ///
    /// Outward `radiation_j` channels must be zero because `PointReactor`
    /// exposes a single thermal `heat` port; escaped (neutrino) energy is
    /// permitted, reported on `power[POWER_ESCAPED_W]`, and excluded from the
    /// thermal energy ledger.
    ///
    /// # Errors
    /// Refuses non-positive normalization, nonzero `radiation_j`, zero deposited
    /// energy per fission, invalid external source, or invalid budgets.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kinetics_model: Arc<PointKineticsModel>,
        fission_model: Arc<FissionModel>,
        feedback: Option<TemperatureFeedback>,
        fissions_per_s_per_unit_n: f64,
        external_source_per_s: f64,
        kinetics_budget: KineticsBudget,
        kinetics_relative_tolerance: f64,
        fission_budget: FissionBudget,
    ) -> Result<Self, PointReactorError> {
        if !(fissions_per_s_per_unit_n.is_finite() && fissions_per_s_per_unit_n > 0.0) {
            return Err(PointReactorError::Invalid(
                "fissions_per_s_per_unit_n must be finite and positive",
            ));
        }
        if !(external_source_per_s.is_finite() && external_source_per_s >= 0.0) {
            return Err(PointReactorError::Invalid(
                "external_source_per_s must be finite and nonnegative",
            ));
        }
        if !(kinetics_relative_tolerance.is_finite()
            && kinetics_relative_tolerance >= 0.0
            && kinetics_relative_tolerance < 1.0)
        {
            return Err(PointReactorError::Invalid(
                "kinetics_relative_tolerance must be finite in [0, 1)",
            ));
        }
        if fission_model.prompt_energy_per_fission().radiation_j != 0.0
            || fission_model
                .decay_groups()
                .iter()
                .any(|g| g.energy_per_fission.radiation_j != 0.0)
        {
            return Err(PointReactorError::Invalid(
                "PointReactor requires zero outward radiation_j (route radiation separately)",
            ));
        }
        let mut deposited_per_fission_j = fission_model.prompt_energy_per_fission().deposited_j;
        let mut group_deposited_fraction = Vec::with_capacity(fission_model.decay_groups().len());
        for group in fission_model.decay_groups() {
            let total = group.energy_per_fission.total_j();
            let dep = group.energy_per_fission.deposited_j;
            deposited_per_fission_j += dep;
            group_deposited_fraction.push(if total > 0.0 { dep / total } else { 0.0 });
        }
        if !(deposited_per_fission_j.is_finite() && deposited_per_fission_j > 0.0) {
            return Err(PointReactorError::Invalid(
                "total deposited energy per fission must be finite and positive",
            ));
        }
        if !(kinetics_budget.population_tolerance.is_finite()
            && kinetics_budget.population_tolerance >= 0.0
            && kinetics_budget.integral_tolerance_population_s.is_finite()
            && kinetics_budget.integral_tolerance_population_s >= 0.0
            && fission_budget.energy_tolerance_j.is_finite()
            && fission_budget.energy_tolerance_j >= 0.0
            && fission_budget.fuel_tolerance_nuclei.is_finite()
            && fission_budget.fuel_tolerance_nuclei >= 0.0)
        {
            return Err(PointReactorError::Invalid(
                "kinetics and fission tolerances must be finite and nonnegative",
            ));
        }
        let ports = build_ports()?;
        Ok(Self {
            kinetics_model,
            fission_model,
            feedback,
            fissions_per_s_per_unit_n,
            external_source_per_s,
            kinetics_budget,
            kinetics_relative_tolerance,
            fission_budget,
            deposited_per_fission_j,
            group_deposited_fraction,
            ports,
        })
    }

    /// Convenience constructor normalizing `n = 1.0` to `reference_power_w` [W]
    /// of recoverable deposited fission energy (`fissions/s = P_ref / Q_dep`).
    ///
    /// # Errors
    /// Same as [`Self::new`], plus non-positive/non-finite `reference_power_w`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_reference_power_w(
        kinetics_model: Arc<PointKineticsModel>,
        fission_model: Arc<FissionModel>,
        feedback: Option<TemperatureFeedback>,
        reference_power_w: f64,
        external_source_per_s: f64,
        kinetics_budget: KineticsBudget,
        kinetics_relative_tolerance: f64,
        fission_budget: FissionBudget,
    ) -> Result<Self, PointReactorError> {
        if !(reference_power_w.is_finite() && reference_power_w > 0.0) {
            return Err(PointReactorError::Invalid(
                "reference_power_w must be finite and positive",
            ));
        }
        let dep_per_fission: f64 = fission_model.prompt_energy_per_fission().deposited_j
            + fission_model
                .decay_groups()
                .iter()
                .map(|g| g.energy_per_fission.deposited_j)
                .sum::<f64>();
        if !(dep_per_fission.is_finite() && dep_per_fission > 0.0) {
            return Err(PointReactorError::Invalid(
                "total deposited energy per fission must be finite and positive",
            ));
        }
        Self::new(
            kinetics_model,
            fission_model,
            feedback,
            reference_power_w / dep_per_fission,
            external_source_per_s,
            kinetics_budget,
            kinetics_relative_tolerance,
            fission_budget,
        )
    }

    /// Immutable point-kinetics model.
    #[must_use]
    pub fn kinetics_model(&self) -> &Arc<PointKineticsModel> {
        &self.kinetics_model
    }

    /// Immutable fission/decay-heat model.
    #[must_use]
    pub fn fission_model(&self) -> &Arc<FissionModel> {
        &self.fission_model
    }

    /// Optional fuel-temperature reactivity feedback law.
    #[must_use]
    pub fn feedback(&self) -> Option<&TemperatureFeedback> {
        self.feedback.as_ref()
    }

    /// Normalization factor converting unit neutron amplitude `n` to fissions/s.
    #[must_use]
    pub const fn fissions_per_s_per_unit_n(&self) -> f64 {
        self.fissions_per_s_per_unit_n
    }

    /// Total deposited (thermal) energy per fission [J/fission].
    #[must_use]
    pub const fn deposited_per_fission_j(&self) -> f64 {
        self.deposited_per_fission_j
    }

    /// Construct a validated initial state bound to this component's exact models,
    /// with a zero-datum nuclear source account and pre-allocated kinetics workspace.
    ///
    /// # Errors
    /// Propagates invalid neutron/precursor/fuel/delayed-energy inputs.
    pub fn initial_state(
        &self,
        neutron_population: f64,
        precursor_populations: Vec<f64>,
        remaining_fuel_nuclei: f64,
        delayed_energy_j: Vec<f64>,
    ) -> Result<PointReactorState, PointReactorError> {
        let kinetics = PointKineticsState::new(
            Arc::clone(&self.kinetics_model),
            neutron_population,
            precursor_populations,
        )?;
        let fission = FissionState::new(
            Arc::clone(&self.fission_model),
            remaining_fuel_nuclei,
            delayed_energy_j,
        )?;
        PointReactorState::new(kinetics, fission, 0.0, 0.0)
    }

    /// Construct an equilibrium-precursor initial state at `neutron_population`
    /// with optional equilibrium delayed-energy reservoirs (if `equilibrium_decay_heat`
    /// is `true`, sets `E_k(0) = q_k * F_0 / lambda_k`; otherwise fresh `0.0`).
    ///
    /// Both equilibrium choices are explicit authored assumptions.
    ///
    /// # Errors
    /// Propagates invalid inputs or non-representable equilibrium values.
    pub fn equilibrium_state(
        &self,
        neutron_population: f64,
        remaining_fuel_nuclei: f64,
        equilibrium_decay_heat: bool,
    ) -> Result<PointReactorState, PointReactorError> {
        let precursors = self
            .kinetics_model
            .equilibrium_precursors(neutron_population)?;
        let f0 = neutron_population * self.fissions_per_s_per_unit_n;
        if !f0.is_finite() {
            return Err(PointReactorError::NonFinite);
        }
        let mut delayed_energy_j = Vec::with_capacity(self.fission_model.decay_groups().len());
        for group in self.fission_model.decay_groups() {
            let e0 = if equilibrium_decay_heat {
                let val = group.energy_per_fission.total_j() * f0 / group.decay_constant_s_inv;
                if !val.is_finite() {
                    return Err(PointReactorError::NonFinite);
                }
                val
            } else {
                0.0
            };
            delayed_energy_j.push(e0);
        }
        self.initial_state(
            neutron_population,
            precursors,
            remaining_fuel_nuclei,
            delayed_energy_j,
        )
    }

    fn verify_state_binding(&self, state: &PointReactorState) -> Result<(), PointReactorError> {
        if state.kinetics.model() != self.kinetics_model.as_ref()
            || state.fission.model() != self.fission_model.as_ref()
        {
            return Err(PointReactorError::Invalid(
                "PointReactorState models do not match this PointReactor component",
            ));
        }
        if !state.source_energy_hi_j.is_finite()
            || !state.source_energy_lo_j.is_finite()
            || !state.clock_s.is_finite()
            || state.clock_s < 0.0
        {
            return Err(PointReactorError::NonFinite);
        }
        Ok(())
    }

    fn delayed_deposited_j(&self, fission: &FissionState) -> Result<f64, PointReactorError> {
        let (mut total, mut corr) = (0.0_f64, 0.0_f64);
        for (&stored, &frac) in fission
            .delayed_energy_j()
            .iter()
            .zip(&self.group_deposited_fraction)
        {
            let term = stored * frac;
            let next = total + term;
            if !next.is_finite() {
                return Err(PointReactorError::NonFinite);
            }
            corr += if total.abs() >= term.abs() {
                (total - next) + term
            } else {
                (term - next) + total
            };
            total = next;
        }
        let ans = total + corr;
        if ans.is_finite() {
            Ok(ans)
        } else {
            Err(PointReactorError::NonFinite)
        }
    }

    fn delayed_deposited_change_j(
        &self,
        old: &FissionState,
        new: &FissionState,
    ) -> Result<f64, PointReactorError> {
        let (mut total, mut corr) = (0.0_f64, 0.0_f64);
        for ((&e_new, &e_old), &frac) in new
            .delayed_energy_j()
            .iter()
            .zip(old.delayed_energy_j())
            .zip(&self.group_deposited_fraction)
        {
            let term = (e_new - e_old) * frac;
            let next = total + term;
            if !next.is_finite() {
                return Err(PointReactorError::NonFinite);
            }
            corr += if total.abs() >= term.abs() {
                (total - next) + term
            } else {
                (term - next) + total
            };
            total = next;
        }
        let ans = total + corr;
        if ans.is_finite() {
            Ok(ans)
        } else {
            Err(PointReactorError::NonFinite)
        }
    }
}

impl Component for PointReactor {
    type State = PointReactorState;
    type Error = PointReactorError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-nuclear::component::PointReactor",
        state_family: "point-reactor-kinetics-fission",
        schema_grammar: "neutron_population, precursor_populations[g], \
            remaining_fuel(hi,lo), cumulative_fissions(hi,lo), delayed_energy_j[d], \
            released[3](hi,lo), source_energy_j(hi,lo), clock_s",
        codec_grammar: "u64 words: [tag, g, d, n, C_0..C_{g-1}, fuel_hi, fuel_lo, \
            fiss_hi, fiss_lo, E_0..E_{d-1}, rel_dep_hi, rel_dep_lo, rel_rad_hi, rel_rad_lo, \
            rel_esc_hi, rel_esc_lo, src_hi, src_lo, clock_s]",
        codec_version: 1,
    });

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(POINT_REACTOR_STATE_TAG);
        hash_str_words(self.kinetics_model.data_id(), words);
        words.push(self.kinetics_model.generation_time_s().to_bits());
        words.push(self.kinetics_model.groups().len() as u64);
        for g in self.kinetics_model.groups() {
            words.push(g.delayed_fraction.to_bits());
            words.push(g.decay_constant_s_inv.to_bits());
        }
        hash_str_words(self.fission_model.data_id(), words);
        let p = self.fission_model.prompt_energy_per_fission();
        words.push(p.deposited_j.to_bits());
        words.push(p.radiation_j.to_bits());
        words.push(p.escaped_j.to_bits());
        words.push(self.fission_model.decay_groups().len() as u64);
        for dg in self.fission_model.decay_groups() {
            words.push(dg.decay_constant_s_inv.to_bits());
            words.push(dg.energy_per_fission.deposited_j.to_bits());
            words.push(dg.energy_per_fission.radiation_j.to_bits());
            words.push(dg.energy_per_fission.escaped_j.to_bits());
        }
        match &self.feedback {
            None => words.push(0),
            Some(fb) => {
                words.push(1);
                hash_str_words(fb.data_id(), words);
                fb.append_identity_words(words);
            }
        }
        words.push(self.fissions_per_s_per_unit_n.to_bits());
        words.push(self.external_source_per_s.to_bits());
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if self.verify_state_binding(state).is_err() {
            return false;
        }
        let precursors = state.kinetics.precursor_populations();
        let delayed = state.fission.delayed_energy_j();
        words.push(POINT_REACTOR_STATE_TAG);
        words.push(precursors.len() as u64);
        words.push(delayed.len() as u64);
        words.push(state.kinetics.neutron_population().to_bits());
        for &c in precursors {
            words.push(c.to_bits());
        }
        let (fuel_hi, fuel_lo, fiss_hi, fiss_lo, rel) = state.fission.raw_accumulators();
        words.push(fuel_hi.to_bits());
        words.push(fuel_lo.to_bits());
        words.push(fiss_hi.to_bits());
        words.push(fiss_lo.to_bits());
        for &e in delayed {
            words.push(e.to_bits());
        }
        for (r_hi, r_lo) in rel {
            words.push(r_hi.to_bits());
            words.push(r_lo.to_bits());
        }
        words.push(state.source_energy_hi_j.to_bits());
        words.push(state.source_energy_lo_j.to_bits());
        words.push(state.clock_s.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() < 3 || words[0] != POINT_REACTOR_STATE_TAG {
            return None;
        }
        let g = usize::try_from(words[1]).ok()?;
        let d = usize::try_from(words[2]).ok()?;
        if g != self.kinetics_model.groups().len() || d != self.fission_model.decay_groups().len() {
            return None;
        }
        let expected_len = 3 + 1 + g + 4 + d + 6 + 3;
        if words.len() != expected_len {
            return None;
        }
        let mut cursor = 3;
        let mut next_f64 = || {
            let v = f64::from_bits(words[cursor]);
            cursor += 1;
            v
        };
        let n = next_f64();
        let mut precursors = Vec::with_capacity(g);
        for _ in 0..g {
            precursors.push(next_f64());
        }
        let fuel_hi = next_f64();
        let fuel_lo = next_f64();
        let fiss_hi = next_f64();
        let fiss_lo = next_f64();
        let mut delayed = Vec::with_capacity(d);
        for _ in 0..d {
            delayed.push(next_f64());
        }
        let rel = [
            (next_f64(), next_f64()),
            (next_f64(), next_f64()),
            (next_f64(), next_f64()),
        ];
        let src_hi = next_f64();
        let src_lo = next_f64();
        let clock_s = next_f64();
        if !src_hi.is_finite() || !src_lo.is_finite() || !clock_s.is_finite() || clock_s < 0.0 {
            return None;
        }
        let kinetics =
            PointKineticsState::new(Arc::clone(&self.kinetics_model), n, precursors).ok()?;
        let fission = FissionState::from_raw_accumulators(
            Arc::clone(&self.fission_model),
            fuel_hi,
            fuel_lo,
            fiss_hi,
            fiss_lo,
            delayed,
            rel,
        )
        .ok()?;
        Some(PointReactorState {
            kinetics,
            fission,
            source_energy_hi_j: src_hi,
            source_energy_lo_j: src_lo,
            clock_s,
            workspace: PointKineticsWorkspace::with_delayed_groups(g),
        })
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, output_port: usize) -> u64 {
        let mask = if self.feedback.is_some() { 0b11 } else { 0b10 };
        match output_port {
            0 | 2 => mask,
            _ => 0,
        }
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        self.output_input_mask(output_port)
    }

    fn admit(
        &self,
        old: &Self::State,
        new: &Self::State,
        _receipt: &Receipt,
    ) -> Result<(), Self::Error> {
        self.verify_state_binding(old)?;
        self.verify_state_binding(new)?;
        let _ = self.stored_energy_j(new)?;
        Ok(())
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        self.verify_state_binding(state)?;
        let delayed_dep = self.delayed_deposited_j(&state.fission)?;
        let (hi, lo) = two_sum_add(
            state.source_energy_hi_j,
            state.source_energy_lo_j,
            delayed_dep,
        )?;
        let total = hi + lo;
        if total.is_finite() {
            Ok(total)
        } else {
            Err(PointReactorError::NonFinite)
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
            return Err(PointReactorError::Cancelled);
        }
        if !(dt_s.is_finite() && dt_s > 0.0) || inputs.len() != 2 || outputs.len() != 5 {
            return Err(PointReactorError::Invalid(
                "invalid PointReactor step duration or port slice length",
            ));
        }
        self.verify_state_binding(old)?;
        let fuel_temp_k = inputs[0];
        let rho_ext = inputs[1];
        if !fuel_temp_k.is_finite() || !rho_ext.is_finite() {
            return Err(PointReactorError::NonFinite);
        }
        if fuel_temp_k <= 0.0 {
            return Err(PointReactorError::TemperatureOutOfDomain(fuel_temp_k));
        }

        // 1. Implicit reactivity at the heat-port fuel temperature T.
        let rho_shift = match &self.feedback {
            Some(fb) => fb.reactivity_shift(fuel_temp_k)?,
            None => 0.0,
        };
        let rho = rho_ext + rho_shift;
        if !rho.is_finite() {
            return Err(PointReactorError::NonFinite);
        }

        // 2. Scale kinetics absolute tolerances when relative tolerance is configured
        //    so multi-decade transients (e.g. prompt-supercritical bursts) do not hit
        //    stale fixed absolute bounds while still enforcing tight relative precision.
        let mut k_budget = self.kinetics_budget;
        if self.kinetics_relative_tolerance > 0.0 {
            let pop_scale = old.kinetics.neutron_population()
                + old.kinetics.precursor_populations().iter().sum::<f64>()
                + self.external_source_per_s * dt_s;
            let rel_pop = pop_scale * self.kinetics_relative_tolerance;
            let rel_int = rel_pop * dt_s;
            if rel_pop.is_finite() && rel_pop > k_budget.population_tolerance {
                k_budget.population_tolerance = rel_pop;
            }
            if rel_int.is_finite() && rel_int > k_budget.integral_tolerance_population_s {
                k_budget.integral_tolerance_population_s = rel_int;
            }
        }

        // 3. Zero-allocation point-kinetics advance into `new.kinetics` via `new.workspace`.
        let k_step = old.kinetics.trial_into(
            dt_s,
            rho,
            self.external_source_per_s,
            k_budget,
            &mut new.workspace,
            &mut new.kinetics,
            || cx.checkpoint().map_err(|_| KineticsError::Cancelled),
        )?;

        // 4. Convert integrated neutron amplitude into mean fission rate and step FissionState in place.
        let fissions_target = k_step.integrated_population_s * self.fissions_per_s_per_unit_n;
        let fissions_per_s = fissions_target / dt_s;
        if !fissions_target.is_finite() || !fissions_per_s.is_finite() || fissions_per_s < 0.0 {
            return Err(PointReactorError::NonFinite);
        }
        let mut f_budget = self.fission_budget;
        let est_gen_j = fissions_target * self.fission_model.total_energy_per_fission_j;
        let energy_scale = est_gen_j + old.fission.stored_delayed_energy_j();
        let min_round_j = 1.0e-11 * energy_scale;
        if min_round_j.is_finite() && min_round_j > f_budget.energy_tolerance_j {
            f_budget.energy_tolerance_j = min_round_j;
        }
        let f_step =
            old.fission
                .trial_into(dt_s, fissions_per_s, f_budget, &mut new.fission, || {
                    cx.checkpoint().map_err(|_| FissionError::Cancelled)
                })?;

        // 5. Debit zero-datum nuclear source account once for deposited-channel generation.
        let gen_dep_j = f_step.fissions * self.deposited_per_fission_j;
        let q_dep_j = f_step.released.deposited_j;
        let q_esc_j = f_step.released.escaped_j;
        if !gen_dep_j.is_finite() || !q_dep_j.is_finite() || !q_esc_j.is_finite() {
            return Err(PointReactorError::NonFinite);
        }
        let (src_hi, src_lo) =
            two_sum_add(old.source_energy_hi_j, old.source_energy_lo_j, -gen_dep_j)?;
        let next_clock = old.clock_s + dt_s;
        if !next_clock.is_finite() {
            return Err(PointReactorError::NonFinite);
        }
        new.source_energy_hi_j = src_hi;
        new.source_energy_lo_j = src_lo;
        new.clock_s = next_clock;

        let p_th_w = q_dep_j / dt_s;
        let p_fission_w = gen_dep_j / dt_s;
        let p_decay_w = new.fission.decay_power_w()?.deposited_j;
        let p_escaped_w = q_esc_j / dt_s;
        if !p_th_w.is_finite()
            || !p_fission_w.is_finite()
            || !p_decay_w.is_finite()
            || !p_escaped_w.is_finite()
        {
            return Err(PointReactorError::NonFinite);
        }

        // Exact deposited-channel stored energy change (matches -q_dep_j to roundoff).
        let delta_delayed_dep_j = self.delayed_deposited_change_j(&old.fission, &new.fission)?;
        let stored_change_j = delta_delayed_dep_j - gen_dep_j;
        let stored_old_j = self.stored_energy_j(old)?;
        let stored_new_j = self.stored_energy_j(new)?;
        let e_scale = stored_old_j.abs()
            + stored_new_j.abs()
            + gen_dep_j.abs()
            + q_dep_j.abs()
            + delta_delayed_dep_j.abs();
        let energy_tolerance_j =
            f_step.energy_roundoff_j + 64.0 * f64::EPSILON * e_scale + f64::MIN_POSITIVE;
        if !stored_change_j.is_finite() || !energy_tolerance_j.is_finite() {
            return Err(PointReactorError::NonFinite);
        }
        let entropy_generated_j_per_k = if q_dep_j > 0.0 {
            let s = q_dep_j / fuel_temp_k;
            if !s.is_finite() {
                return Err(PointReactorError::NonFinite);
            }
            s
        } else {
            0.0
        };

        outputs[0] = -p_th_w;
        outputs[1 + POWER_FISSION_W] = p_fission_w;
        outputs[1 + POWER_DECAY_W] = p_decay_w;
        outputs[1 + POWER_NEUTRON_POP] = new.kinetics.neutron_population();
        outputs[1 + POWER_ESCAPED_W] = p_escaped_w;

        if cx.checkpoint().is_err() {
            return Err(PointReactorError::Cancelled);
        }
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: q_dep_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}
