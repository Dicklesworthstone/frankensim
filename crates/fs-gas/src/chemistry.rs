//! Adaptive finite-rate chemistry in a sealed ideal-gas parcel.
//!
//! The immutable L1 mechanism owns reaction laws and thermodynamics. This L3
//! owner advances reaction extents with damped backward Euler or the optional
//! two-stage, second-order L-stable SDIRK method, both with step doubling.
//! An explicitly selected constant-first-order lane uses the shared positive
//! matrix exponential and independently integrated reaction events instead.
//! The adiabatic entry points fix U,V; `isobaric` fixes H,p using the same
//! integrator and actual variable volume. A declared `HeatBath` exchanges heat
//! simultaneously with reaction evolution. Each trial includes formation energy
//! exactly once. Analytic constrained Jacobians handle stiffness; no explicit
//! positivity clipping, trace seeding or equilibrium projection is used.
//!
//! Step error is an estimated local error, not a global error certificate.
//! Accepted endpoints are nonnegative, conserve the original element and charge
//! inventories and the chosen energy balance within declared tolerances, and
//! pass the parcel-plus-reservoir entropy check. No ignition, flame, transport or empirical mechanism claim is
//! implied by a successful zero-dimensional homogeneous reactor integration.

use fs_qty::{Amount, Energy, Mass, Pressure, Temperature, Time, Volume};
use fs_thermochem::equilibrium::composition::{
    FrozenIonizedGasStateErrorV1, FrozenIonizedGasStateV1,
};
use fs_thermochem::kinetics::{IdealGasKineticsV1, KineticWorkspaceV1, KineticsErrorV1};
use fs_thermochem::{Nasa9EvaluationReceiptV1, SpeciesId};

/// Source-bound frozen-population electron/heavy energy evolution.
pub mod energy;
/// Explicit thermal reservoir and conductance for reacting parcels.
pub mod heat;
/// Source-bound two-temperature atomic ionization and three-body recombination.
pub mod ionization;
/// Coupled atomic charge-state ladders sharing one evolving electron pool.
pub mod ionization_network;

/// Coupled electron-impact, photoionization and escaping radiative recombination.
pub mod collisional_radiative;
/// Combustion chemistry fidelity ladder: pinned provenance, CalibrationSplit, Livengood-Wu knock, work-precision.
pub mod combustion_ladder;
/// Original Milne spectra with isotropic self-absorption and nonlocal slab transfer.
pub mod diffuse_recombination;
/// Constant-pressure evolution through the shared extent integrator.
pub mod isobaric;
/// Exponential evolution of admitted constant first-order chemical mechanisms.
pub mod linear;
/// Photon-conserving ionization of a rigid uniformly mixed column.
pub mod photoionization;
mod prepared;
/// Photon-conserving spatial transport with competing local ionization and capture.
pub mod radiation_transport;
/// Reciprocal atomic capture with escaping photon and electron-energy accounting.
pub mod radiative_recombination;
mod solve;

pub use heat::{HeatBath, ThermalConductance};
pub use prepared::{IsochoricKineticsView, IsochoricReactor};

/// Time method for the homogeneous constrained reactor, not its outer coupling.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum IsochoricKineticsMethod {
    /// First-order backward Euler; retained as the default.
    #[default]
    BackwardEuler,
    /// Alexander's two-stage, second-order L-stable SDIRK method, with
    /// gamma = 1 - 1/sqrt(2). Both stages use the original physical constraint,
    /// including the declared thermal exchange when present.
    ///
    /// Reference: R. Alexander, SIAM J. Numer. Anal. 14(6), 1006–1021 (1977),
    /// <https://doi.org/10.1137/0714068>. The order is for the smooth reactor
    /// ODE; it does not establish global order for split transport or fire
    /// coupling. Positivity and entropy remain actual trial acceptance gates,
    /// not unconditional properties of this Runge–Kutta formula.
    Sdirk2,
    /// Constant first-order species evolution through the shared positive
    /// reaction exponential. Every channel must be irreversible, have one
    /// order-one reactant, and have an Arrhenius coefficient independent of
    /// temperature and pressure. Ineligible mechanisms refuse at construction.
    ///
    /// Adiabatic fixed-volume and fixed-pressure calls retain their original
    /// caloric, conservation and entropy gates. Heat exchange is not admitted.
    /// Steps use `maximum_step_s` and `maximum_steps`; initial/minimum step and
    /// local error controls belong to the iterative methods. There is no time
    /// discretization of the constant species generator, but its floating-point
    /// maps retain explicit numerical limits and are not exact arithmetic.
    ExactFirstOrder { limits: linear::FirstOrderLimits },
}

impl IsochoricKineticsMethod {
    fn error_divisor(self) -> f64 {
        match self {
            Self::BackwardEuler | Self::ExactFirstOrder { .. } => 1.0,
            Self::Sdirk2 => 3.0,
        }
    }

    fn error_root(self, error: f64) -> f64 {
        match self {
            Self::BackwardEuler | Self::ExactFirstOrder { .. } => fs_math::det::sqrt(error),
            Self::Sdirk2 => fs_math::det::pow(error, 1.0 / 3.0),
        }
    }
}

/// Explicit physical tolerances and bounded adaptive integration work.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsochoricKineticsSolve {
    /// Reactor integration method; backward Euler unless explicitly selected.
    pub method: IsochoricKineticsMethod,
    /// Common lower source-supported temperature, K.
    pub minimum_temperature_k: f64,
    /// Common upper source-supported temperature, K.
    pub maximum_temperature_k: f64,
    /// Absolute tolerance on the complete conserved parcel energy, J.
    /// This is U for the original owner and H for the isobaric adapter.
    pub energy_tolerance_j: f64,
    /// Estimated local relative species and temperature tolerance.
    pub relative_tolerance: f64,
    /// Estimated local absolute amount tolerance per species, mol.
    pub absolute_amount_tolerance_mol: f64,
    /// Maximum numerical entropy decrease across any accepted step and the
    /// complete integration, J/K. This is not source-data uncertainty.
    pub entropy_tolerance_j_k: f64,
    /// Maximum relative element, charge-carrier and molecular-mass discrepancy.
    pub relative_conservation_tolerance: f64,
    /// Initial proposed step, s; the adaptive controller may reduce it.
    pub initial_step_s: f64,
    /// Maximum accepted step, s.
    pub maximum_step_s: f64,
    /// Minimum proposed step after a rejection, s.
    pub minimum_step_s: f64,
    /// Maximum total step attempts, including rejections; at most100000.
    pub maximum_steps: usize,
    /// Maximum Newton iterations for each implicit stage; at most64.
    pub maximum_newton_iterations: usize,
    /// Maximum positivity/residual line-search trials; at most64.
    pub maximum_backtracks: usize,
    /// Maximum temperature iterations per constrained trial; at most256.
    pub maximum_temperature_iterations: usize,
}
impl Default for IsochoricKineticsSolve {
    fn default() -> Self {
        Self {
            method: IsochoricKineticsMethod::BackwardEuler,
            minimum_temperature_k: 200.0,
            maximum_temperature_k: 6000.0,
            energy_tolerance_j: 1e-7,
            relative_tolerance: 1e-6,
            absolute_amount_tolerance_mol: 1e-12,
            entropy_tolerance_j_k: 1e-9,
            relative_conservation_tolerance: 1e-10,
            initial_step_s: 1e-6,
            maximum_step_s: 1.0,
            minimum_step_s: 1e-16,
            maximum_steps: 10000,
            maximum_newton_iterations: 24,
            maximum_backtracks: 24,
            maximum_temperature_iterations: 64,
        }
    }
}
impl IsochoricKineticsSolve {
    fn validate(self) -> Result<(), IsochoricKineticsError> {
        if !positive(self.minimum_temperature_k)
            || !positive(self.maximum_temperature_k)
            || self.maximum_temperature_k <= self.minimum_temperature_k
            || !positive(self.energy_tolerance_j)
            || !positive(self.relative_tolerance)
            || self.relative_tolerance > 0.1
            || !positive(self.absolute_amount_tolerance_mol)
            || !self.entropy_tolerance_j_k.is_finite()
            || self.entropy_tolerance_j_k < 0.0
            || !positive(self.relative_conservation_tolerance)
            || self.relative_conservation_tolerance > 1e-6
            || !positive(self.initial_step_s)
            || !positive(self.maximum_step_s)
            || !positive(self.minimum_step_s)
            || self.minimum_step_s > self.initial_step_s
            || self.initial_step_s > self.maximum_step_s
            || !(1..=100000).contains(&self.maximum_steps)
            || !(1..=64).contains(&self.maximum_newton_iterations)
            || !(1..=64).contains(&self.maximum_backtracks)
            || !(1..=256).contains(&self.maximum_temperature_iterations)
        {
            return Err(IsochoricKineticsError::Invalid(
                "invalid kinetic integration controls",
            ));
        }
        Ok(())
    }
}

/// Actual final balances and bounded work, not uncertainty or global error bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IsochoricKineticsBalance {
    /// Final-minus-initial original source molecular mass, kg.
    pub mass_residual_kg: f64,
    /// Maximum relative residual of an original elemental inventory row.
    pub maximum_relative_element_residual: f64,
    /// Largest charge-inventory drift across accepted steps and publication,
    /// divided by the larger initial/current sum of absolute charged amounts.
    /// Neutral species never dilute this residual. The original net charge is
    /// preserved, including a nonzero authored feed; no electrostatic field or
    /// physical admissibility of a net-charged homogeneous parcel is inferred.
    pub maximum_relative_charge_residual: f64,
    /// Source-integrated sensible plus reaction energy minus the original
    /// target and accepted external heat, J.
    /// Conserved formation references cancel before this physical balance.
    pub energy_residual_j: f64,
    /// Independent subtraction of endpoint absolute energy, original target
    /// and accepted heat [J]. Resolution may be worse than the physical tolerance.
    pub absolute_energy_residual_j: f64,
    /// Original-reference energy equivalent of represented species-update
    /// roundoff [J]. This is not a physical heat input or a reaction source.
    pub composition_reference_roundoff_j: f64,
    /// Accumulated reaction-counter quantization energy allowance for
    /// `ExactFirstOrder`, using original reference reaction energies. Charged
    /// alongside the caloric residual to `energy_tolerance_j`; zero for the
    /// iterative methods. This excludes propagator and source-data errors.
    pub first_order_counter_roundoff_j: f64,
    /// Actual final-minus-initial ideal-mixture entropy, J/K.
    pub entropy_change_j_k: f64,
    /// Smallest accepted step entropy increment, J/K; zero for zero duration.
    pub minimum_step_entropy_change_j_k: f64,
    /// Signed accepted reservoir heat into the parcel [J]; zero if adiabatic.
    /// This excludes reaction heat, already contained in the source energies.
    pub heat_input_j: f64,
    /// Counterpart entropy delivered to the parcel [J/K]: Q/Tb for a held
    /// bath, or minus the actual finite body's source-integrated entropy change.
    pub entropy_transfer_j_k: f64,
    /// Parcel entropy change minus entropy transfer [J/K], including chemistry and thermal
    /// exchange. This is a discrete balance, not a pure dissipation integral.
    pub entropy_production_j_k: f64,
    /// Smallest accepted parcel-plus-reservoir entropy increment [J/K].
    pub minimum_step_entropy_production_j_k: f64,
    /// Maximum admitted dimensionless local species/temperature error estimate.
    /// Zero for `ExactFirstOrder`, which uses the propagator's numerical limits
    /// and does not estimate a species time-discretization error.
    pub maximum_estimated_local_error: f64,
    /// Accepted complete steps; iterative methods retain the two-half result.
    pub accepted_steps: usize,
    /// Rejected proposed steps.
    pub rejected_steps: usize,
    /// Actual nonlinear iterations across all accepted and rejected stages.
    pub nonlinear_iterations: usize,
    /// Actual caloric trial evaluations across all stages.
    pub temperature_evaluations: usize,
    /// Newton corrections recovered by the prepared full reaction solve after
    /// the reduced solve missed the unchanged linear residual tolerance.
    /// Includes corrections in stages that are subsequently rejected.
    pub direct_fallbacks: usize,
}

/// Fully accepted finite-duration endpoint retaining the exact mechanism.
#[derive(Clone, Debug, PartialEq)]
pub struct IsochoricKineticsResult {
    mechanism: IdealGasKineticsV1,
    amounts: Vec<Amount>,
    temperature: Temperature,
    pressure: Pressure,
    internal_energy: Energy,
    target_energy: Energy,
    constrained_energy: Energy,
    mass: Mass,
    volume: Volume,
    initial_volume: Volume,
    elapsed_time: Time,
    balance: IsochoricKineticsBalance,
    sources: Vec<Nasa9EvaluationReceiptV1>,
}
impl IsochoricKineticsResult {
    /// Original immutable mechanism, kinetic laws and source bank.
    pub const fn mechanism(&self) -> &IdealGasKineticsV1 {
        &self.mechanism
    }
    /// Final nonnegative amounts in the mechanism's canonical species order.
    pub fn amounts(&self) -> &[Amount] {
        &self.amounts
    }
    /// Accepted final source temperature.
    pub const fn temperature(&self) -> Temperature {
        self.temperature
    }
    /// Final pressure from the actual molecular count and temperature.
    pub const fn pressure(&self) -> Pressure {
        self.pressure
    }
    /// Actual final total internal energy, J.
    pub const fn internal_energy(&self) -> Energy {
        self.internal_energy
    }
    /// Original initial energy target, J. A thermal-bath run satisfies
    /// Ufinal - target - balance().heat_input_j = 0 within tolerance.
    pub const fn target_internal_energy(&self) -> Energy {
        self.target_energy
    }
    /// Final source molecular mass, kg.
    pub const fn mass(&self) -> Mass {
        self.mass
    }
    /// Fixed original volume, m3.
    pub const fn volume(&self) -> Volume {
        self.volume
    }
    /// Complete requested duration; partial integrations never publish a result.
    pub const fn elapsed_time(&self) -> Time {
        self.elapsed_time
    }
    /// Actual balances and solver work.
    pub const fn balance(&self) -> IsochoricKineticsBalance {
        self.balance
    }
    /// Accepted original NASA-9 evaluation receipts, including possible products.
    pub fn sources(&self) -> &[Nasa9EvaluationReceiptV1] {
        &self.sources
    }
    /// Freeze the actual accepted populations for charged transport. This does
    /// not project a finite-rate endpoint to LTE or manufacture electron seeds.
    /// A net-charged reactor endpoint refuses this quasineutral material lane.
    pub fn frozen_state(
        &self,
        relative_charge_tolerance: f64,
        cancelled: impl FnMut() -> bool,
    ) -> Result<FrozenIonizedGasStateV1, FrozenIonizedGasStateErrorV1> {
        FrozenIonizedGasStateV1::new(
            self.mechanism.thermodynamics(),
            &self.amounts,
            self.volume,
            self.temperature,
            self.temperature,
            relative_charge_tolerance,
            cancelled,
        )
    }
}

/// Refusal without mutating caller state or publishing a partial integration.
#[derive(Clone, Debug, PartialEq)]
pub enum IsochoricKineticsError {
    /// Invalid input identity, extensive state or numerical controls.
    Invalid(&'static str),
    /// Original source or constitutive kinetics refusal.
    Chemistry(KineticsErrorV1),
    /// Original frozen-mixture source refused a finite gas thermal partner.
    FiniteGas(fs_thermochem::mixture::FrozenIdealGasMixtureErrorV1),
    /// The shared first-order propagator refused its resources or arithmetic.
    FirstOrder(fs_la::decay::DecayError),
    /// Original finite-body caloric source or pressure-work refusal.
    #[cfg(feature = "material")]
    FiniteBody(fs_material::phase::PhaseStateError),
    /// The declared source bracket cannot represent the prescribed total U.
    EnergyNotBracketed {
        lower_energy_j: f64,
        upper_energy_j: f64,
    },
    /// Temperature root did not close actual energy within its work budget.
    TemperatureNoConvergence { iterations: usize, residual_j: f64 },
    /// No admitted Newton step or adaptive step remains.
    StepFailure {
        elapsed_time_s: f64,
        step_s: f64,
        reason: &'static str,
    },
    /// Requested duration was not completed within the explicit attempt budget.
    WorkLimit {
        elapsed_time_s: f64,
        accepted_steps: usize,
        rejected_steps: usize,
    },
    /// Actual conservation or entropy balances exceeded the declared tolerances.
    Balance(IsochoricKineticsBalance),
    /// Bounded workspace/result reservation failed.
    AllocationRefused,
    /// Cancellation before final publication.
    Cancelled,
}
impl core::fmt::Display for IsochoricKineticsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "isochoric kinetic reactor: {self:?}")
    }
}
impl std::error::Error for IsochoricKineticsError {}
impl From<KineticsErrorV1> for IsochoricKineticsError {
    fn from(error: KineticsErrorV1) -> Self {
        match error {
            KineticsErrorV1::Cancelled => Self::Cancelled,
            other => Self::Chemistry(other),
        }
    }
}
impl From<fs_thermochem::mixture::FrozenIdealGasMixtureErrorV1> for IsochoricKineticsError {
    fn from(error: fs_thermochem::mixture::FrozenIdealGasMixtureErrorV1) -> Self {
        Self::FiniteGas(error)
    }
}
impl From<fs_la::decay::DecayError> for IsochoricKineticsError {
    fn from(error: fs_la::decay::DecayError) -> Self {
        match error {
            fs_la::decay::DecayError::Cancelled => Self::Cancelled,
            other => Self::FirstOrder(other),
        }
    }
}
#[cfg(feature = "material")]
impl From<fs_material::phase::PhaseStateError> for IsochoricKineticsError {
    fn from(error: fs_material::phase::PhaseStateError) -> Self {
        Self::FiniteBody(error)
    }
}

/// Advance a caller-authored mechanism for an actual duration at fixed U,V.
/// The initial source temperature supplies the original total internal energy.
#[allow(clippy::too_many_arguments)]
pub fn advance_adiabatic(
    mechanism: &IdealGasKineticsV1,
    feed: &[(SpeciesId, Amount)],
    volume: Volume,
    initial_temperature: Temperature,
    duration: Time,
    controls: IsochoricKineticsSolve,
    cancelled: impl FnMut() -> bool,
) -> Result<IsochoricKineticsResult, IsochoricKineticsError> {
    advance(
        mechanism,
        feed,
        None,
        volume,
        initial_temperature,
        duration,
        controls,
        cancelled,
    )
}

/// Same fixed-volume evolution from one explicit original-source energy target.
/// The supplied temperature is a bounded root hint; initial composition is
/// retained and resolved to the target before kinetic time begins.
#[allow(clippy::too_many_arguments)]
pub fn advance_adiabatic_energy(
    mechanism: &IdealGasKineticsV1,
    feed: &[(SpeciesId, Amount)],
    target: Energy,
    volume: Volume,
    initial_temperature: Temperature,
    duration: Time,
    controls: IsochoricKineticsSolve,
    cancelled: impl FnMut() -> bool,
) -> Result<IsochoricKineticsResult, IsochoricKineticsError> {
    advance(
        mechanism,
        feed,
        Some(target),
        volume,
        initial_temperature,
        duration,
        controls,
        cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
fn advance(
    mechanism: &IdealGasKineticsV1,
    feed: &[(SpeciesId, Amount)],
    target: Option<Energy>,
    volume: Volume,
    initial_temperature: Temperature,
    duration: Time,
    controls: IsochoricKineticsSolve,
    mut cancelled: impl FnMut() -> bool,
) -> Result<IsochoricKineticsResult, IsochoricKineticsError> {
    poll(&mut cancelled)?;
    let amounts = feed_amounts(mechanism, feed)?;
    let mut prepared = IsochoricReactor::new(mechanism.clone(), controls, &mut cancelled)?;
    advance_prepared(
        &mut prepared,
        &amounts,
        target,
        volume,
        initial_temperature,
        duration,
        &mut cancelled,
    )?
    .to_owned(cancelled)
}

#[allow(clippy::too_many_arguments)]
fn advance_prepared<'a>(
    prepared: &'a mut IsochoricReactor,
    feed: &[Amount],
    target: Option<Energy>,
    volume: Volume,
    initial_temperature: Temperature,
    duration: Time,
    cancelled: impl FnMut() -> bool,
) -> Result<IsochoricKineticsView<'a>, IsochoricKineticsError> {
    advance_prepared_constraint(
        prepared,
        feed,
        target,
        volume,
        None,
        initial_temperature,
        duration,
        None,
        cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
fn advance_prepared_constraint<'a>(
    prepared: &'a mut IsochoricReactor,
    feed: &[Amount],
    target: Option<Energy>,
    volume: Volume,
    pressure: Option<Pressure>,
    initial_temperature: Temperature,
    duration: Time,
    heat_exchange: Option<heat::HeatExchange<'_>>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<IsochoricKineticsView<'a>, IsochoricKineticsError> {
    poll(&mut cancelled)?;
    let controls = prepared.controls();
    if prepared.first_order.is_some() && heat_exchange.is_some() {
        return Err(IsochoricKineticsError::Invalid(
            "exact first-order chemistry requires an adiabatic parcel",
        ));
    }
    if !positive(volume.value())
        || pressure.is_some_and(|pressure| !positive(pressure.value()))
        || !duration.value().is_finite()
        || duration.value() < 0.0
        || !initial_temperature.value().is_finite()
        || !(controls.minimum_temperature_k..=controls.maximum_temperature_k)
            .contains(&initial_temperature.value())
        || target.is_some_and(|u| !u.value().is_finite())
    {
        return Err(IsochoricKineticsError::Invalid(
            "invalid reactor volume, energy, temperature or duration",
        ));
    }
    let IsochoricReactor {
        reactor,
        current,
        full,
        half,
        fine,
        stage_forcing,
        current_concentrations,
        full_concentrations,
        amounts,
        first_order,
    } = prepared;
    let explicit_target = target.is_some();
    let target = reactor.initialize(
        feed,
        volume,
        pressure,
        initial_temperature,
        target,
        &mut cancelled,
    )?;
    current.fill(0.0);
    full.fill(0.0);
    half.fill(0.0);
    fine.fill(0.0);
    current_concentrations.copy_from_slice(&reactor.initial);
    let initial = reactor.resolve(
        current,
        initial_temperature.value(),
        Sum::default(),
        &mut cancelled,
    )?;
    let initial_volume = initial.volume_ratio * volume.value();
    if !positive(initial_volume) {
        return Err(IsochoricKineticsError::Invalid(
            "unrepresentable initial reactor volume",
        ));
    }
    // Resolve source support first so an out-of-domain target retains its
    // physical EnergyNotBracketed refusal before the precision admission.
    let target_magnitude = target.value().abs();
    if explicit_target
        && target_magnitude.next_up() - target_magnitude > controls.energy_tolerance_j
    {
        return Err(IsochoricKineticsError::Invalid(
            "absolute energy target cannot resolve tolerance; initialize from source temperature",
        ));
    }
    let mut accepted = initial;
    let mut elapsed = 0.0;
    let mut step = if first_order.is_some() {
        controls.maximum_step_s.min(duration.value())
    } else {
        controls.initial_step_s.min(duration.value())
    };
    let mut balance = IsochoricKineticsBalance::default();
    let mut counter_roundoff = Sum::default();
    while elapsed < duration.value() {
        poll(&mut cancelled)?;
        if balance.accepted_steps + balance.rejected_steps >= controls.maximum_steps {
            return Err(IsochoricKineticsError::WorkLimit {
                elapsed_time_s: elapsed,
                accepted_steps: balance.accepted_steps,
                rejected_steps: balance.rejected_steps,
            });
        }
        let remaining = duration.value() - elapsed;
        step = step.min(remaining).min(controls.maximum_step_s);
        if !positive(step) || elapsed + step == elapsed {
            return Err(IsochoricKineticsError::StepFailure {
                elapsed_time_s: elapsed,
                step_s: step,
                reason: "time increment is not representable",
            });
        }
        if let Some(linear) = first_order {
            let endpoint = linear.advance(
                &reactor.mechanism,
                current_concentrations,
                step,
                fine,
                &mut cancelled,
            )?;
            let mut candidate_roundoff = counter_roundoff;
            candidate_roundoff.add(reactor.reaction_counter_roundoff_j(fine)?);
            let accumulated_roundoff = candidate_roundoff.value();
            if !accumulated_roundoff.is_finite() || accumulated_roundoff < 0.0 {
                return Err(IsochoricKineticsError::Invalid(
                    "unrepresentable accumulated first-order counter energy allowance",
                ));
            }
            let energy_roundoff = if accumulated_roundoff > 0.0 {
                accumulated_roundoff.next_up()
            } else {
                0.0
            };
            let energy_allowance = controls.energy_tolerance_j - energy_roundoff;
            if !positive(energy_allowance) {
                return Err(IsochoricKineticsError::StepFailure {
                    elapsed_time_s: elapsed,
                    step_s: step,
                    reason: "first-order counter energy precision exhausts the energy allowance",
                });
            }
            audit_charge(
                &reactor.mechanism,
                |i| reactor.initial[i],
                |i| endpoint[i],
                controls.relative_conservation_tolerance,
                &mut balance,
            )?;
            // The exponential supplies populations and independent channel
            // events. Reuse the original caloric rebase so trace survivors are
            // never reconstructed as the difference of macroscopic extents.
            reactor.rebase(&endpoint, fine)?;
            let state = reactor.resolve_with_energy_allowance(
                current,
                accepted.temperature.value(),
                Sum::default(),
                energy_allowance,
                &mut cancelled,
            )?;
            let entropy_change = state
                .entropy_increment_density_j_m3_k
                .difference(accepted.entropy_increment_density_j_m3_k)
                * volume.value();
            if !entropy_change.is_finite() || entropy_change < -controls.entropy_tolerance_j_k {
                return Err(IsochoricKineticsError::StepFailure {
                    elapsed_time_s: elapsed,
                    step_s: step,
                    reason: "exact first-order trial decreases entropy",
                });
            }
            current_concentrations.copy_from_slice(reactor.concentrations());
            counter_roundoff = candidate_roundoff;
            balance.first_order_counter_roundoff_j = energy_roundoff;
            accepted = state;
            elapsed = if step == remaining {
                duration.value()
            } else {
                elapsed + step
            };
            if balance.accepted_steps == 0 {
                balance.minimum_step_entropy_change_j_k = entropy_change;
                balance.minimum_step_entropy_production_j_k = entropy_change;
            } else {
                balance.minimum_step_entropy_change_j_k =
                    balance.minimum_step_entropy_change_j_k.min(entropy_change);
                balance.minimum_step_entropy_production_j_k = balance
                    .minimum_step_entropy_production_j_k
                    .min(entropy_change);
            }
            balance.accepted_steps += 1;
            continue;
        }
        let attempt = (|| {
            let full_state = reactor.implicit_step(
                current,
                step,
                full,
                stage_forcing,
                accepted,
                heat_exchange,
                &mut cancelled,
            )?;
            full_concentrations.copy_from_slice(reactor.concentrations());
            let half_state = reactor.implicit_step(
                current,
                step * 0.5,
                half,
                stage_forcing,
                accepted,
                heat_exchange,
                &mut cancelled,
            )?;
            let fine_state = reactor.implicit_step(
                half,
                step * 0.5,
                fine,
                stage_forcing,
                half_state,
                heat_exchange,
                &mut cancelled,
            )?;
            let mut error = ((fine_state.temperature.value() - full_state.temperature.value())
                / (controls.relative_tolerance
                    * fine_state
                        .temperature
                        .value()
                        .max(accepted.temperature.value())))
            .abs();
            for (i, &c) in reactor.concentrations().iter().enumerate() {
                let scale = controls.absolute_amount_tolerance_mol / volume.value()
                    + controls.relative_tolerance * c.abs().max(current_concentrations[i]);
                error = error.max((c - full_concentrations[i]).abs() / scale);
            }
            if let Some(exchange) = heat_exchange {
                // Use a datum-independent sensible-energy scale; a large
                // arbitrary formation origin must not loosen heat accuracy.
                let scale = controls.energy_tolerance_j / volume.value()
                    + controls.relative_tolerance
                        * (accepted.heat_capacity_density_j_m3_k * accepted.temperature.value())
                            .max(
                                fine_state.heat_capacity_density_j_m3_k
                                    * fine_state.temperature.value(),
                            );
                let heat_error = fine_state
                    .heat_density_j_m3
                    .difference(full_state.heat_density_j_m3);
                error = error.max(heat_error.abs() / scale);
                error = error.max(exchange.additional_error(
                    accepted.heat_density_j_m3,
                    full_state.heat_density_j_m3,
                    fine_state.heat_density_j_m3,
                    volume.value(),
                    controls,
                    &mut cancelled,
                )?);
                exchange.admit_heat(
                    fine_state.heat_density_j_m3,
                    volume.value(),
                    controls,
                    &mut cancelled,
                )?;
            }
            // The two-half-step endpoint has estimated local error
            // (fine - full)/(2^p - 1); no Richardson extrapolation is applied
            // to the conserved state or its nonnegative species inventories.
            error /= controls.method.error_divisor();
            let entropy_change = fine_state
                .entropy_increment_density_j_m3_k
                .difference(accepted.entropy_increment_density_j_m3_k)
                * volume.value();
            let entropy_production = entropy_change
                - heat_exchange.map_or(Ok(0.0), |exchange| {
                    exchange.entropy_transfer(
                        accepted.heat_density_j_m3,
                        fine_state.heat_density_j_m3,
                        volume.value(),
                        controls,
                        &mut cancelled,
                    )
                })?;
            if !error.is_finite()
                || !entropy_change.is_finite()
                || !entropy_production.is_finite()
                || entropy_production < -controls.entropy_tolerance_j_k
            {
                return Err(IsochoricKineticsError::StepFailure {
                    elapsed_time_s: elapsed,
                    step_s: step,
                    reason: "trial total entropy decreases or error estimate is unrepresentable",
                });
            }
            Ok((fine_state, error, entropy_change, entropy_production))
        })();
        match attempt {
            Err(IsochoricKineticsError::Cancelled) => {
                return Err(IsochoricKineticsError::Cancelled);
            }
            Ok((state, error, entropy_change, entropy_production)) if error <= 1.0 => {
                audit_charge(
                    &reactor.mechanism,
                    |i| reactor.initial[i],
                    |i| reactor.concentrations()[i],
                    controls.relative_conservation_tolerance,
                    &mut balance,
                )?;
                current_concentrations.copy_from_slice(reactor.concentrations());
                reactor.rebase(current_concentrations, fine)?;
                current.fill(0.0);
                accepted = state;
                elapsed = if step == remaining {
                    duration.value()
                } else {
                    elapsed + step
                };
                if balance.accepted_steps == 0 {
                    balance.minimum_step_entropy_change_j_k = entropy_change;
                    balance.minimum_step_entropy_production_j_k = entropy_production;
                } else {
                    balance.minimum_step_entropy_change_j_k =
                        balance.minimum_step_entropy_change_j_k.min(entropy_change);
                    balance.minimum_step_entropy_production_j_k = balance
                        .minimum_step_entropy_production_j_k
                        .min(entropy_production);
                }
                balance.accepted_steps += 1;
                balance.maximum_estimated_local_error =
                    balance.maximum_estimated_local_error.max(error);
                let factor = if error == 0.0 {
                    2.0
                } else {
                    (0.85 / controls.method.error_root(error)).clamp(0.5, 2.0)
                };
                step = (step * factor).min(controls.maximum_step_s);
            }
            other => {
                balance.rejected_steps += 1;
                let factor = match other {
                    Ok((_, error, _, _)) => {
                        (0.8 / controls.method.error_root(error)).clamp(0.1, 0.5)
                    }
                    _ => 0.5,
                };
                step *= factor;
                if step < controls.minimum_step_s || elapsed + step == elapsed {
                    return Err(IsochoricKineticsError::StepFailure {
                        elapsed_time_s: elapsed,
                        step_s: step,
                        reason: "no admissible step above the declared minimum",
                    });
                }
            }
        }
    }
    // Resolve the exact accepted composition after the last coordinate rebase.
    // Each local update used stoichiometric extents without clipping; the final
    // mass/element/charge audit compares against the untouched original feed.
    accepted = reactor.resolve(
        current,
        accepted.temperature.value(),
        accepted.heat_density_j_m3,
        &mut cancelled,
    )?;
    for (amount, concentration) in amounts.iter_mut().zip(reactor.concentrations()) {
        *amount = Amount::new(*concentration * volume.value());
    }
    balance.mass_residual_kg =
        (accepted.mass_density_kg_m3 - initial.mass_density_kg_m3) * volume.value();
    balance.energy_residual_j = reactor.energy_residual_j();
    balance.heat_input_j = accepted.heat_density_j_m3.value() * volume.value();
    balance.absolute_energy_residual_j = (accepted.constraint_energy_density_j_m3 * volume.value()
        - target.value())
        - balance.heat_input_j;
    balance.composition_reference_roundoff_j = reactor.composition_reference_roundoff_j();
    balance.entropy_change_j_k = accepted
        .entropy_increment_density_j_m3_k
        .difference(initial.entropy_increment_density_j_m3_k)
        * volume.value();
    balance.entropy_transfer_j_k = heat_exchange.map_or(Ok(0.0), |exchange| {
        exchange.entropy_transfer(
            Sum::default(),
            accepted.heat_density_j_m3,
            volume.value(),
            controls,
            &mut cancelled,
        )
    })?;
    balance.entropy_production_j_k = balance.entropy_change_j_k - balance.entropy_transfer_j_k;
    balance.nonlinear_iterations = reactor.stats.nonlinear_iterations;
    balance.temperature_evaluations = reactor.stats.temperature_evaluations;
    balance.direct_fallbacks = reactor.stats.direct_fallbacks;
    balance.maximum_relative_element_residual = element_residual(
        &reactor.mechanism,
        &reactor.initial,
        reactor.concentrations(),
    );
    audit_charge(
        &reactor.mechanism,
        |i| feed[i].value(),
        |i| amounts[i].value(),
        controls.relative_conservation_tolerance,
        &mut balance,
    )?;
    let final_mass = accepted.mass_density_kg_m3 * volume.value();
    let final_energy = accepted.internal_energy_density_j_m3 * volume.value();
    let constrained_energy = accepted.constraint_energy_density_j_m3 * volume.value();
    let final_volume = accepted.volume_ratio * volume.value();
    let absolute_roundoff = reactor.absolute_energy_roundoff_allowance_j();
    let unexplained_absolute_residual = balance.absolute_energy_residual_j
        - balance.energy_residual_j
        - balance.composition_reference_roundoff_j;
    if !positive(final_mass)
        || !final_energy.is_finite()
        || !constrained_energy.is_finite()
        || !positive(final_volume)
        || !balance.mass_residual_kg.is_finite()
        || !balance.maximum_relative_element_residual.is_finite()
        || !balance.energy_residual_j.is_finite()
        || !balance.absolute_energy_residual_j.is_finite()
        || !balance.composition_reference_roundoff_j.is_finite()
        || !balance.first_order_counter_roundoff_j.is_finite()
        || !absolute_roundoff.is_finite()
        || !unexplained_absolute_residual.is_finite()
        || !balance.entropy_change_j_k.is_finite()
        || !balance.minimum_step_entropy_change_j_k.is_finite()
        || !balance.heat_input_j.is_finite()
        || !balance.entropy_transfer_j_k.is_finite()
        || !balance.entropy_production_j_k.is_finite()
        || !balance.minimum_step_entropy_production_j_k.is_finite()
        || !balance.maximum_estimated_local_error.is_finite()
        || balance.maximum_relative_element_residual > controls.relative_conservation_tolerance
        || balance.mass_residual_kg.abs()
            > controls.relative_conservation_tolerance * initial.mass_density_kg_m3 * volume.value()
        || balance.energy_residual_j.abs() + balance.first_order_counter_roundoff_j
            > controls.energy_tolerance_j
        || unexplained_absolute_residual.abs() > controls.energy_tolerance_j + absolute_roundoff
        || balance.entropy_production_j_k < -controls.entropy_tolerance_j_k
        || amounts
            .iter()
            .any(|n| !n.value().is_finite() || n.value() < 0.0)
    {
        return Err(IsochoricKineticsError::Balance(balance));
    }
    let result = IsochoricKineticsView {
        mechanism: &reactor.mechanism,
        amounts,
        temperature: accepted.temperature,
        pressure: accepted.pressure,
        internal_energy: Energy::new(final_energy),
        target_energy: target,
        constrained_energy: Energy::new(constrained_energy),
        mass: Mass::new(final_mass),
        volume: Volume::new(final_volume),
        initial_volume: Volume::new(initial_volume),
        elapsed_time: duration,
        balance,
    };
    poll(&mut cancelled)?;
    Ok(result)
}

fn feed_amounts(
    mechanism: &IdealGasKineticsV1,
    feed: &[(SpeciesId, Amount)],
) -> Result<Vec<Amount>, IsochoricKineticsError> {
    let species = mechanism.stoichiometry().species();
    if feed.is_empty() || feed.len() > species.len() {
        return Err(IsochoricKineticsError::Invalid("invalid kinetic feed size"));
    }
    let mut amounts = Vec::new();
    amounts
        .try_reserve_exact(species.len())
        .map_err(|_| IsochoricKineticsError::AllocationRefused)?;
    amounts.resize(species.len(), Amount::new(0.0));
    let mut present = vec![false; species.len()];
    for (id, amount) in feed {
        let i = species
            .binary_search(id)
            .map_err(|_| IsochoricKineticsError::Invalid("unknown kinetic feed species"))?;
        if present[i] || !amount.value().is_finite() || amount.value() < 0.0 {
            return Err(IsochoricKineticsError::Invalid(
                "duplicate species or invalid feed amount",
            ));
        }
        present[i] = true;
        amounts[i] = *amount;
    }
    Ok(amounts)
}
// Fixed-volume concentrations and amounts have the same relative charge
// residual. Scale both charges and charged concentrations before multiplying:
// no large neutral inventory, overflowing product, or underflowed absolute
// carrier total can erase a physically relevant charge discrepancy.
fn audit_charge(
    mechanism: &IdealGasKineticsV1,
    before: impl Fn(usize) -> f64,
    after: impl Fn(usize) -> f64,
    tolerance: f64,
    balance: &mut IsochoricKineticsBalance,
) -> Result<(), IsochoricKineticsError> {
    let charges = mechanism.thermodynamics().charge_vector();
    let mut concentration_scale = 0.0_f64;
    let mut charge_scale = 0.0_f64;
    for i in 0..charges.species().len() {
        let z = charges.get(i).expect("admitted charge shape") as f64;
        if z == 0.0 {
            continue;
        }
        let (initial, current) = (before(i), after(i));
        if !initial.is_finite() || initial < 0.0 || !current.is_finite() || current < 0.0 {
            balance.maximum_relative_charge_residual = f64::INFINITY;
            return Err(IsochoricKineticsError::Balance(*balance));
        }
        if initial > 0.0 || current > 0.0 {
            concentration_scale = concentration_scale.max(initial).max(current);
            charge_scale = charge_scale.max(z.abs());
        }
    }
    if concentration_scale == 0.0 {
        return Ok(());
    }
    let mut initial_carriers = Sum::default();
    let mut final_carriers = Sum::default();
    let mut change = Sum::default();
    for i in 0..charges.species().len() {
        let z = charges.get(i).expect("admitted charge shape") as f64 / charge_scale;
        if z == 0.0 {
            continue;
        }
        let (initial, current) = (before(i), after(i));
        initial_carriers.add(z.abs() * (initial / concentration_scale));
        final_carriers.add(z.abs() * (current / concentration_scale));
        change.add(z * ((current - initial) / concentration_scale));
    }
    let carrier_sum = initial_carriers.value().max(final_carriers.value());
    let residual = change.value().abs() / carrier_sum;
    if !residual.is_finite() || residual > tolerance {
        balance.maximum_relative_charge_residual = if residual.is_finite() {
            balance.maximum_relative_charge_residual.max(residual)
        } else {
            f64::INFINITY
        };
        return Err(IsochoricKineticsError::Balance(*balance));
    }
    balance.maximum_relative_charge_residual =
        balance.maximum_relative_charge_residual.max(residual);
    Ok(())
}

fn element_residual(mechanism: &IdealGasKineticsV1, before: &[f64], after: &[f64]) -> f64 {
    let matrix = mechanism.thermodynamics().elemental_matrix();
    let mut largest = 0.0_f64;
    for row in 0..matrix.row_count() {
        let mut initial = Sum::default();
        let mut change = Sum::default();
        for i in 0..before.len() {
            let a = matrix.get(row, i).expect("admitted element shape") as f64;
            initial.add(a * before[i]);
            change.add(a * (after[i] - before[i]));
        }
        if !initial.value().is_finite() || !change.value().is_finite() {
            return f64::INFINITY;
        }
        let residual = if initial.value() == 0.0 {
            if change.value() == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            change.value().abs() / initial.value()
        };
        if !residual.is_finite() {
            return f64::INFINITY;
        }
        largest = largest.max(residual);
    }
    largest
}
fn zeros(n: usize) -> Result<Vec<f64>, IsochoricKineticsError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| IsochoricKineticsError::AllocationRefused)?;
    v.resize(n, 0.0);
    Ok(v)
}
fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}
fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), IsochoricKineticsError> {
    if cancelled() {
        Err(IsochoricKineticsError::Cancelled)
    } else {
        Ok(())
    }
}
#[derive(Clone, Copy, Default)]
struct Sum {
    sum: f64,
    correction: f64,
}
impl Sum {
    fn add(&mut self, x: f64) {
        let n = self.sum + x;
        self.correction += if self.sum.abs() >= x.abs() {
            (self.sum - n) + x
        } else {
            (x - n) + self.sum
        };
        self.sum = n;
    }
    fn value(&self) -> f64 {
        self.sum + self.correction
    }
    fn difference(self, other: Self) -> f64 {
        let mut difference = self;
        difference.add(-other.sum);
        difference.add(-other.correction);
        difference.value()
    }
}

#[cfg(test)]
mod tests;
