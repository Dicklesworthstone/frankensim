//! Frozen ideal-gas heat/work steps with a discrete Gibbs identity.
//!
//! Write d = integral(Cv/T dT), e = integral(Cv dT), l = ln(V1/V0).
//! The original caloric source owns both integrals. Set theta=e/d (theta=T0
//! at equal temperatures) and p_bar=m R theta l/(V1-V0). Then
//! Delta U = theta Delta S - p_bar Delta V, with Delta S=m(d+R l).
//! Solving Delta U+p_bar Delta V=Q therefore gives Delta S=Q/theta:
//! adiabatic motion has no algorithmic entropy drift beyond the solve budget.
//!
//! This symmetric discrete-gradient law supplies a pressure conjugate to the
//! ACTUAL volume change and a temperature conjugate to entropy transfer. It is
//! not the midpoint pressure, a heat-transfer law, or a claim of physical
//! reversibility for arbitrary supplied heat. A thermal consumer must use
//! theta in its exchange law and include the other body's entropy. Mechanics
//! must use p_bar in both impulse and boundary work.
//!
//! Only the pressure sensitivities use quadrature: near equal temperatures,
//! four-point Gaussian integration of the original Cv/T moment avoids a
//! subtractive zero-over-zero derivative. Source-region seams are split. The
//! energy/entropy residuals always use the original integrated source laws.
//!
//! Derivation: MIT 16.050, notes 1.B.3--1.B.4 (Gibbs equation and ideal-gas
//! entropy); discrete-gradient framework: Anahory Simoes, Martin de Diego and
//! Maschke, https://arxiv.org/abs/2303.08034. This is the explicit frozen,
//! uniform ideal-gas specialization above, not that paper's general theorem.

use std::sync::Arc;

use super::ClosedGasParcel;
use super::super::{
    GasEnergyError, GasEnergySolve, IsochoricGasParcel, ResolvedThermochemicalGasState,
    ThermochemicalGasModel, map_root, poll, positive, root, updated_point,
};
use crate::state_point::{
    MaterialPropertySelection, THERMAL_CONDUCTIVITY_DIMS, THERMAL_CONDUCTIVITY_PROPERTY,
};
use crate::thermochemical_gas::{GasTransportFields, coordinates, failure};
use fs_matdb::{InterpolationPolicy, PropertyValue, QueryPoint};
use fs_qty::{DynViscosity, Pressure, QuantitySpec, Temperature};

/// Actual source-law balances and discrete pressure sensitivities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasDiscreteGradientStep {
    pub initial_volume_m3: f64,
    pub final_volume_m3: f64,
    /// Whole-step heat into the gas [J].
    pub supplied_heat_j: f64,
    /// Discrete pressure effort paired with the ACTUAL volume change [Pa].
    /// Use this for work and momentum. For a nonideal gas it can differ from
    /// the EOS pressure of the source-bearing sampling state.
    pub work_pressure_pa: f64,
    /// Work out of the gas, work_pressure_pa*(V1-V0) [J].
    pub work_by_gas_j: f64,
    /// Original-law m Delta u, independent of formation references [J].
    pub stored_energy_change_j: f64,
    /// Delta U + work - supplied heat [J].
    pub energy_residual_j: f64,
    /// Original-law entropy change at the two conserved states [J/K].
    pub entropy_change_j_k: f64,
    /// Supplied heat divided by the returned thermodynamic mean temperature.
    /// This is the gas-side entropy transfer, not the external bath's entropy.
    pub entropy_transfer_j_k: f64,
    /// Actual gas entropy change minus gas-side entropy transfer [J/K].
    pub entropy_residual_j_k: f64,
    /// Delta U + work - theta Delta S [J].
    pub gibbs_residual_j: f64,
    /// d(p_bar)/d(V1), holding the old state and supplied heat fixed [Pa/m3].
    /// Near-coincident source moments use the implementing owner's bounded quadrature.
    pub pressure_final_volume_derivative_pa_m3: f64,
    /// d(p_bar)/d(Q), holding both volumes and the old state fixed [Pa/J].
    pub pressure_heat_derivative_pa_j: f64,
    /// Interior iterations in the single bounded temperature inversion.
    pub iterations: usize,
}

/// An immutable trial; publish only after the complete coupled step accepts.
#[derive(Clone, Debug, PartialEq)]
pub struct GasDiscreteGradientCandidate<P = ClosedGasParcel, S = ResolvedThermochemicalGasState> {
    pub(crate) endpoint: P,
    pub(crate) thermodynamic_mean: S,
    pub(crate) step: GasDiscreteGradientStep,
}
impl<P, S> GasDiscreteGradientCandidate<P, S> {
    #[must_use]
    pub const fn endpoint(&self) -> &P { &self.endpoint }
    /// Original material resolved at the entropy-conjugate temperature.
    /// Ideal gas uses logarithmic-mean volume; the PR implementation uses
    /// arithmetic mean specific volume. The latter state's EOS pressure need
    /// not be the discrete work effort: always use step().work_pressure_pa.
    #[must_use]
    pub const fn thermodynamic_mean(&self) -> &S {
        &self.thermodynamic_mean
    }
    #[must_use]
    pub const fn step(&self) -> &GasDiscreteGradientStep { &self.step }
    #[must_use]
    pub fn into_parts(self) -> (P, GasDiscreteGradientStep) {
        (self.endpoint, self.step)
    }
}

fn invalid(message: &'static str) -> GasEnergyError { GasEnergyError::Invalid(message) }

// The same ordered log1p correction as the original entropy source. Positive
// inputs avoid ratio overflow; reversal is exactly antisymmetric.
fn log_ratio(a: f64, b: f64) -> f64 {
    if a == b { return 0.0; }
    let (lo, hi, sign) = if a > b { (b, a, 1.0) } else { (a, b, -1.0) };
    let delta = (hi - lo) / lo;
    let rounded = 1.0 + delta;
    let value = if rounded == 1.0 { delta }
        else if rounded.is_finite() {
            fs_math::det::ln(rounded) * (delta / (rounded - 1.0))
        } else { fs_math::det::ln(hi) - fs_math::det::ln(lo) };
    sign * value
}

// a=ln(V1/V0)/(V1-V0), and its derivative at fixed V0. The local
// series removes cancellation in d/V1-ln(V1/V0); remainder is O(x^10).
fn inverse_volume_mean(v0: f64, v1: f64, logarithm: f64) -> (f64, f64) {
    let delta = v1 - v0;
    if delta == 0.0 { return (1.0 / v0, (-0.5 / v0) / v0); }
    let x = delta / v0;
    let derivative = if x.abs() < 0.01 {
        let coefficients = [-0.5, 2.0/3.0, -3.0/4.0, 4.0/5.0, -5.0/6.0,
            6.0/7.0, -7.0/8.0, 8.0/9.0, -9.0/10.0, 10.0/11.0];
        let value = coefficients.into_iter().rev().fold(0.0, |sum, c| sum * x + c);
        (value / v0) / v0
    } else { ((delta / v1 - logarithm) / delta) / delta };
    (logarithm / delta, derivative)
}

struct CaloricMean {
    energy: f64,
    entropy: f64,
    temperature: f64,
    derivative: f64,
    cv: f64,
}

fn cv_at(model: &ThermochemicalGasModel, t: f64) -> Result<f64, GasEnergyError> {
    let properties = model.thermodynamics().evaluate_heat_capacities(Temperature::new(t))
        .map_err(|error| failure("discrete Gibbs capacity", error))?;
    let cv = properties.mass_specific_cv().value();
    if !positive(cv) { return Err(invalid("positive original gas Cv required")); }
    Ok(cv)
}

// Integral_0^1 Cv(T0+z*dT)*(1-z)/(T0+z*dT) dz. Evaluating this positive
// moment, rather than T1*Delta s_cv-Delta u, retains tiny-step sensitivities.
// Four-point Gauss is exact for the polynomial part of NASA-9 here; its
// rational terms are smooth on the relative temperature span <=1e-3.
// Split every original source seam, with a hard bound on local work.
fn close_temperature_moment(
    model: &ThermochemicalGasModel, t0: f64, t1: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<f64, GasEnergyError> {
    let delta = t1 - t0;
    let nodes = [0.06943184420297371, 0.33000947820757187,
        0.6699905217924281, 0.9305681557970262];
    let weights = [0.17392742256872692, 0.32607257743127305,
        0.32607257743127305, 0.17392742256872692];
    let mut left = 0.0_f64;
    let mut moment = 0.0;
    for _ in 0..128 {
        poll(cancelled)?;
        let mut right = 1.0_f64;
        for species in model.thermodynamics().components() {
            for region in species.regions() {
                let z = (region.temperature_min().value() - t0) / delta;
                if z > left && z < right { right = z; }
            }
        }
        let a = t0 + left * delta;
        let b = t0 + right * delta;
        let lo = a.min(b);
        let hi = a.max(b);
        for (node, weight) in nodes.into_iter().zip(weights) {
            poll(cancelled)?;
            let z = left + (right - left) * node;
            let t = t0 + delta * z;
            // A one-ulp segment has no interior temperature. The inclusive
            // lower endpoint selects that segment's original source region.
            let sample = if lo.next_up() >= hi { lo }
                else { t.max(lo.next_up()).min(hi.next_down()) };
            moment += (right - left) * weight * (cv_at(model, sample)? / t) * (1.0 - z);
        }
        if right == 1.0 { return Ok(moment); }
        left = right;
    }
    Err(invalid("too many source seams in discrete Gibbs tangent; narrow temperature bracket"))
}

fn caloric_mean(
    model: &ThermochemicalGasModel, initial: f64, temperature: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<CaloricMean, GasEnergyError> {
    poll(cancelled)?;
    let cv = cv_at(model, temperature)?;
    if initial == temperature {
        return Ok(CaloricMean { energy: 0.0, entropy: 0.0,
            temperature, derivative: 0.5, cv });
    }
    let source = model.thermodynamics();
    let start = Temperature::new(initial);
    let end = Temperature::new(temperature);
    let energy = source.specific_internal_energy_change(start, end)
        .map_err(|error| failure("discrete Gibbs energy increment", error))?.value();
    poll(cancelled)?;
    let entropy = source.specific_isochoric_entropy_change(start, end)
        .map_err(|error| failure("discrete Gibbs entropy increment", error))?.value();
    let mean = energy / entropy;
    let delta = temperature - initial;
    let derivative = if delta.abs() <= 1e-3 * initial.min(temperature) {
        let divided_entropy = entropy / delta;
        (cv / temperature) * (close_temperature_moment(model, initial, temperature, cancelled)?
            / divided_entropy) / divided_entropy
    } else { (cv / entropy) * ((temperature - mean) / temperature) };
    if !energy.is_finite() || !entropy.is_finite() || energy == 0.0 || entropy == 0.0
        || !positive(mean) || !positive(derivative)
        || mean < initial.min(temperature) * (1.0 - 32.0 * f64::EPSILON)
        || mean > initial.max(temperature) * (1.0 + 32.0 * f64::EPSILON)
    {
        return Err(invalid("unrepresentable original-law thermodynamic mean"));
    }
    Ok(CaloricMean { energy, entropy, temperature: mean, derivative, cv })
}

/// Numeric result of one discrete-gradient heat/volume step after full
/// source-domain admission of both the endpoint and thermodynamic mean.
///
/// Carries no transport receipts; call [`PreparedGasDiscreteGradient::build_endpoint`]
/// (or [`ClosedGasParcel::discrete_gradient_heat_volume`]) when committing an
/// accepted receipt-bearing [`ClosedGasParcel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasDiscreteGradientTrial {
    /// Accepted endpoint temperature [K].
    pub endpoint_temperature_k: f64,
    /// Accepted endpoint pressure [Pa].
    pub endpoint_pressure_pa: f64,
    /// Entropy-conjugate thermodynamic mean temperature [K].
    pub mean_temperature_k: f64,
    /// Complete discrete-gradient balances and sensitivities.
    pub step: GasDiscreteGradientStep,
    /// Verified endpoint transport/thermodynamic fields when admitted by
    /// `FastTransportGate`; enables zero-allocation accepted parcel construction
    /// with lazy full receipt materialization on demand.
    pub(in crate::thermochemical_gas) endpoint_fields: Option<GasTransportFields>,
}

const MAX_FAST_SPECIES: usize = 8;

#[derive(Clone, Debug)]
enum FastPropertyEvaluator {
    Constant(f64),
    LinearCurve {
        on_temperature: bool,
        knots: Vec<(f64, f64)>,
    },
}

#[derive(Clone, Debug)]
struct FastPropertyLaw {
    t_bounds: Option<(f64, f64)>,
    p_bounds: Option<(f64, f64)>,
    evaluator: FastPropertyEvaluator,
}

impl FastPropertyLaw {
    fn try_prepare(
        material: &fs_matdb::MaterialCard,
        selection: &MaterialPropertySelection,
        reference_point: &QueryPoint,
        property_name: &str,
        dims: fs_qty::Dims,
    ) -> Option<Self> {
        let claims_set = material.claims();
        if claims_set.registered_quantity(property_name) != Some(QuantitySpec::dimensional(dims)) {
            return None;
        }
        let claims = claims_set.claims_for(property_name);
        let [(claim_id, claim)] = claims.as_slice() else {
            return None;
        };
        match selection {
            MaterialPropertySelection::SingleClaimOnly
            | MaterialPropertySelection::PreferObservationBacked => {}
            MaterialPropertySelection::PinnedByProperty(pins) => {
                if pins.len() != 2
                    || !pins
                        .iter()
                        .any(|(name, id)| name == property_name && id == claim_id)
                {
                    return None;
                }
            }
        }
        if claim.key.hardness_test().is_some()
            || claim.key.elastic_component().is_some()
            || claim.key.strain_component().is_some()
            || claim.key.stress_component().is_some()
        {
            return None;
        }
        if !claim
            .validity
            .contains_typed(reference_point.axes(), reference_point.axis_quantities())
        {
            return None;
        }
        if claim
            .validity
            .axis_quantity_mismatch(reference_point.axis_quantities())
            .is_some()
        {
            return None;
        }
        if !claim.value.axes().all(|(axis, _)| {
            claim.validity.axis_quantities().get(axis)
                == reference_point.axis_quantities().get(axis)
        }) {
            return None;
        }
        let t_bounds = claim.validity.bound("temperature");
        if let Some((lo, hi)) = t_bounds
            && !(lo.is_finite() && hi.is_finite() && lo <= hi)
        {
            return None;
        }
        let p_bounds = claim.validity.bound("pressure");
        if let Some((lo, hi)) = p_bounds
            && !(lo.is_finite() && hi.is_finite() && lo <= hi)
        {
            return None;
        }
        let evaluator = match (&claim.value, claim.interpolation) {
            (
                PropertyValue::Scalar { value, .. },
                InterpolationPolicy::ConstantWithinValidity,
            ) if positive(*value) => FastPropertyEvaluator::Constant(*value),
            (
                PropertyValue::Curve {
                    abscissa, knots, ..
                },
                InterpolationPolicy::LinearInside,
            ) if knots.len() >= 2
                && (abscissa == "temperature" || abscissa == "pressure")
                && knots
                    .windows(2)
                    .all(|w| w[0].0.is_finite() && w[1].0.is_finite() && w[0].0 < w[1].0) =>
            {
                FastPropertyEvaluator::LinearCurve {
                    on_temperature: abscissa == "temperature",
                    knots: knots.clone(),
                }
            }
            _ => return None,
        };
        Some(Self {
            t_bounds,
            p_bounds,
            evaluator,
        })
    }

    fn eval(&self, temperature_k: f64, pressure_pa: f64) -> Option<f64> {
        if !positive(temperature_k) || !positive(pressure_pa) {
            return None;
        }
        if let Some((lo, hi)) = self.t_bounds
            && !(temperature_k >= lo && temperature_k <= hi)
        {
            return None;
        }
        if let Some((lo, hi)) = self.p_bounds
            && !(pressure_pa >= lo && pressure_pa <= hi)
        {
            return None;
        }
        let value = match &self.evaluator {
            FastPropertyEvaluator::Constant(v) => *v,
            FastPropertyEvaluator::LinearCurve {
                on_temperature,
                knots,
            } => {
                let x = if *on_temperature {
                    temperature_k
                } else {
                    pressure_pa
                };
                let first = knots[0].0;
                let last = knots[knots.len() - 1].0;
                if x < first || x > last {
                    return None;
                }
                let idx = knots.partition_point(|&(kx, _)| kx < x);
                if idx < knots.len() && knots[idx].0.to_bits() == x.to_bits() {
                    knots[idx].1
                } else if idx == 0 || idx >= knots.len() {
                    return None;
                } else {
                    let (x0, y0) = knots[idx - 1];
                    let (x1, y1) = knots[idx];
                    let t = (x - x0) / (x1 - x0);
                    y0 + t * (y1 - y0)
                }
            }
        };
        positive(value).then_some(value)
    }
}

#[derive(Clone, Debug)]
struct FastSpeciesTransport {
    viscosity: FastPropertyLaw,
    conductivity: FastPropertyLaw,
}

#[derive(Clone, Debug)]
struct FastTransportGate {
    species: Vec<FastSpeciesTransport>,
}

fn wilke_interaction_factor(mu_i: f64, mass_i: f64, mu_j: f64, mass_j: f64) -> Option<f64> {
    let viscosity_ratio = mu_i / mu_j;
    let reverse_mass_ratio = mass_j / mass_i;
    if !positive(viscosity_ratio) || !positive(reverse_mass_ratio) {
        return None;
    }
    let mass_quarter_root = fs_math::det::sqrt(fs_math::det::sqrt(reverse_mass_ratio));
    if !positive(mass_quarter_root) {
        return None;
    }
    let root_product = fs_math::det::sqrt(viscosity_ratio) * mass_quarter_root;
    if !positive(root_product) {
        return None;
    }
    let numerator_base = 1.0 + root_product;
    let numerator = numerator_base * numerator_base;
    let forward_mass_ratio = mass_i / mass_j;
    if !positive(numerator_base) || !positive(numerator) || !positive(forward_mass_ratio) {
        return None;
    }
    let denominator_radicand = 8.0 * (1.0 + forward_mass_ratio);
    if !positive(denominator_radicand) {
        return None;
    }
    let denominator = fs_math::det::sqrt(denominator_radicand);
    if !positive(denominator) {
        return None;
    }
    let factor = numerator / denominator;
    positive(factor).then_some(factor)
}

impl FastTransportGate {
    fn try_prepare(model: &ThermochemicalGasModel, reference_point: &QueryPoint) -> Option<Self> {
        let materials = model.transport_materials();
        if materials.is_empty() || materials.len() > MAX_FAST_SPECIES {
            return None;
        }
        coordinates(reference_point).ok()?;
        let mut species = Vec::with_capacity(materials.len());
        for data in materials {
            let viscosity = FastPropertyLaw::try_prepare(
                &data.material,
                &data.selection,
                reference_point,
                "dynamic_viscosity",
                DynViscosity::DIMS,
            )?;
            let conductivity = FastPropertyLaw::try_prepare(
                &data.material,
                &data.selection,
                reference_point,
                THERMAL_CONDUCTIVITY_PROPERTY,
                THERMAL_CONDUCTIVITY_DIMS,
            )?;
            species.push(FastSpeciesTransport {
                viscosity,
                conductivity,
            });
        }
        Some(Self { species })
    }

    /// Zero-allocation exact verification of every thermodynamic, EOS,
    /// transport-domain, Wilke, WMS, fluid-transport, and conserved-density
    /// invariant checked by `ThermochemicalGasModel::evaluate`. Returns
    /// `None` on ANY refusal or ambiguity so the caller falls back to full
    /// `model.evaluate(&point)` for the verbatim owner error.
    fn admit_state(
        &self,
        model: &ThermochemicalGasModel,
        temperature_k: f64,
        pressure_pa: f64,
        expected_density: f64,
    ) -> Option<GasTransportFields> {
        if !positive(temperature_k) || !positive(pressure_pa) {
            return None;
        }
        let n = self.species.len();
        let mut mu = [0.0_f64; MAX_FAST_SPECIES];
        let mut k = [0.0_f64; MAX_FAST_SPECIES];
        for i in 0..n {
            mu[i] = self.species[i].viscosity.eval(temperature_k, pressure_pa)?;
            k[i] = self.species[i]
                .conductivity
                .eval(temperature_k, pressure_pa)?;
        }
        let temperature = Temperature::new(temperature_k);
        let pressure = Pressure::new(pressure_pa);
        let properties = model
            .thermodynamics()
            .evaluate_properties(temperature, pressure)
            .ok()?;
        let gas = ThermochemicalGasModel::gas_thermodynamics(temperature, pressure, properties)
            .ok()?;
        if !((gas.eos.mass_density().value() / expected_density - 1.0).abs()
            <= 64.0 * f64::EPSILON)
        {
            return None;
        }
        let components = model.thermodynamics().components();
        let fractions = model.thermodynamics().mole_composition().fractions();
        if components.len() != n || fractions.len() != n {
            return None;
        }
        let mut denom = [0.0_f64; MAX_FAST_SPECIES];
        let mut mu_mix = 0.0_f64;
        for i in 0..n {
            let mut d = 0.0_f64;
            let m_i = components[i].molar_mass().value();
            for j in 0..n {
                let m_j = components[j].molar_mass().value();
                let phi = wilke_interaction_factor(mu[i], m_i, mu[j], m_j)?;
                let weighted = fractions[j] * phi;
                if !positive(weighted) {
                    return None;
                }
                d += weighted;
                if !positive(d) {
                    return None;
                }
            }
            denom[i] = d;
            let scaled = mu[i] / d;
            if !positive(scaled) {
                return None;
            }
            let contribution = fractions[i] * scaled;
            if !positive(contribution) {
                return None;
            }
            mu_mix += contribution;
            if !positive(mu_mix) {
                return None;
            }
        }
        let mut k_mix = 0.0_f64;
        for i in 0..n {
            let contribution = fractions[i] * (k[i] / denom[i]);
            if !positive(contribution) {
                return None;
            }
            k_mix += contribution;
        }
        if !positive(k_mix) {
            return None;
        }
        let fields = model.gas_transport_fields(&gas, mu_mix, k_mix).ok()?;
        Some(fields)
    }
}

fn auxiliary_axes_eq(a: &QueryPoint, b: &QueryPoint) -> bool {
    fn aux(point: &QueryPoint) -> impl Iterator<Item = (&str, u64)> {
        point
            .axes()
            .iter()
            .filter(|(axis, _)| axis.as_str() != "temperature" && axis.as_str() != "pressure")
            .map(|(axis, value)| (axis.as_str(), value.to_bits()))
    }
    aux(a).eq(aux(b))
}

/// Prepared caloric-branch and transport-domain context for repeated
/// discrete-gradient heat/volume evaluations on one immutable closed gas model.
///
/// Amortizes continuous-source `Cv_min` admission and pure-species transport
/// domain extraction across coupled Newton/Krylov trials. Accepted endpoints
/// still construct full receipt-bearing [`ResolvedThermochemicalGasState`]s via
/// [`Self::build_endpoint`]; out-of-domain, ambiguous, or multi-claim states
/// fall back verbatim to [`ThermochemicalGasModel::evaluate`].
#[derive(Clone, Debug)]
pub struct PreparedGasDiscreteGradient {
    model: ThermochemicalGasModel,
    reference_base_point: Arc<QueryPoint>,
    controls: GasEnergySolve,
    minimum_cv: Option<f64>,
    transport_gate: Option<FastTransportGate>,
}

impl PreparedGasDiscreteGradient {
    /// Prepare reusable caloric and transport-domain guards for `reference`
    /// under `controls`.
    ///
    /// A multi-region NASA-9 bracket whose `prepare_caloric_branch` would
    /// refuse only on nonzero steps is still accepted here (leaving
    /// `minimum_cv = None` so unchanged steps match `GasCavity::new` and
    /// nonzero steps invoke the original `prepare_caloric_branch` refusal).
    ///
    /// # Errors
    /// Propagates control validation refusals.
    pub fn new(
        reference: &ClosedGasParcel,
        controls: GasEnergySolve,
    ) -> Result<Self, GasEnergyError> {
        controls.validate()?;
        let minimum_cv = reference
            .model()
            .prepare_caloric_branch(controls, || false)
            .ok()
            .map(|branch| branch.minimum_cv_j_kg_k());
        let transport_gate = FastTransportGate::try_prepare(reference.model(), reference.point());
        Ok(Self {
            model: reference.model().clone(),
            reference_base_point: Arc::clone(&reference.parcel.base_point),
            controls,
            minimum_cv,
            transport_gate,
        })
    }

    /// True when `parcel` shares this prepared context's immutable source model
    /// and fixed auxiliary material coordinates.
    #[must_use]
    pub fn matches_reference_context(&self, parcel: &ClosedGasParcel) -> bool {
        if parcel.model() != &self.model {
            return false;
        }
        if Arc::ptr_eq(&parcel.parcel.base_point, &self.reference_base_point) {
            return true;
        }
        parcel.parcel.base_point.axis_quantities() == self.reference_base_point.axis_quantities()
            && auxiliary_axes_eq(&parcel.parcel.base_point, &self.reference_base_point)
    }

    /// Evaluate the exact same discrete-gradient trial as
    /// [`ClosedGasParcel::discrete_gradient_heat_volume`] without allocating
    /// transport receipts during coupled Newton/Krylov probes.
    ///
    /// Every thermodynamic, EOS, transport-domain, Wilke/WMS, density, energy,
    /// Gibbs, entropy, and sensitivity check remains active; any refusal falls
    /// back verbatim to the full model evaluator.
    pub fn evaluate_trial(
        &self,
        parcel: &ClosedGasParcel,
        volume_m3: f64,
        heat_j: f64,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<GasDiscreteGradientTrial, GasEnergyError> {
        if !self.matches_reference_context(parcel) {
            let candidate =
                parcel.discrete_gradient_heat_volume(volume_m3, heat_j, self.controls, cancelled)?;
            return Ok(GasDiscreteGradientTrial {
                endpoint_temperature_k: candidate.endpoint().gas_state().temperature,
                endpoint_pressure_pa: candidate.endpoint().gas_state().pressure,
                mean_temperature_k: candidate.thermodynamic_mean().state().temperature,
                step: *candidate.step(),
                endpoint_fields: None,
            });
        }
        let controls = self.controls;
        controls.validate()?;
        poll(&mut cancelled)?;
        let old = &parcel.parcel;
        let t0 = old.numeric.state.temperature;
        if !positive(volume_m3)
            || !heat_j.is_finite()
            || t0 < controls.minimum_temperature_k
            || t0 > controls.maximum_temperature_k
        {
            return Err(invalid(
                "positive volume, finite heat and bracket containing old temperature required",
            ));
        }
        let mass = old.mass_kg;
        let r = old.numeric.state.specific_gas_constant;
        let dv = volume_m3 - old.volume_m3;
        let logarithm = log_ratio(volume_m3, old.volume_m3);
        let (a, da) = inverse_volume_mean(old.volume_m3, volume_m3, logarithm);
        let density = mass / volume_m3;
        let q = heat_j / mass;
        let tolerance = mass * controls.energy_tolerance_j_kg;
        if !positive(a)
            || !da.is_finite()
            || da >= 0.0
            || !positive(density)
            || !q.is_finite()
            || !positive(tolerance)
            || (heat_j != 0.0 && q == 0.0)
        {
            return Err(invalid(
                "discrete gas geometry, heat or tolerance is unrepresentable",
            ));
        }
        let k = r * logarithm;
        let unchanged = dv == 0.0 && heat_j == 0.0;
        let (t1, iterations) = solve_discrete_gradient_temperature(
            old,
            t0,
            density,
            r,
            q,
            k,
            unchanged,
            controls,
            self.minimum_cv,
            &mut cancelled,
        )?;
        poll(&mut cancelled)?;
        let c = caloric_mean(&old.model, t0, t1, &mut cancelled)?;
        let mean_density = mass * a;
        if !positive(mean_density) {
            return Err(invalid("thermodynamic mean density is unrepresentable"));
        }
        let (
            endpoint_temperature_k,
            endpoint_pressure_pa,
            mean_temperature_k,
            work_pressure_pa,
            endpoint_fields,
        ) = if unchanged {
            (
                t0,
                old.numeric.state.pressure,
                old.numeric.state.temperature,
                old.numeric.state.pressure,
                Some(old.numeric),
            )
        } else {
            let p1 = density * r * t1;
            let p_mean = mean_density * r * c.temperature;
            let endpoint_ok = self
                .transport_gate
                .as_ref()
                .and_then(|gate| gate.admit_state(&old.model, t1, p1, density));
            let (ep_p, ep_fields) = match endpoint_ok {
                Some(fields) => (fields.state.pressure, Some(fields)),
                None => {
                    let point = updated_point(&old.base_point, t1, p1)?;
                    let state = old.model.evaluate(&point)?;
                    if !((state.state().density / density - 1.0).abs()
                        <= 64.0 * f64::EPSILON)
                    {
                        return Err(invalid(
                            "discrete gas material states did not retain their conserved density",
                        ));
                    }
                    (state.state().pressure, None)
                }
            };
            poll(&mut cancelled)?;
            let mean_ok = self.transport_gate.as_ref().and_then(|gate| {
                gate.admit_state(&old.model, c.temperature, p_mean, mean_density)
            });
            let (mean_t, mean_p) = match mean_ok {
                Some(fields) => (c.temperature, fields.state.pressure),
                None => {
                    let mean_point = updated_point(&old.base_point, c.temperature, p_mean)?;
                    let mean = old.model.evaluate(&mean_point)?;
                    if !((mean.state().density / mean_density - 1.0).abs()
                        <= 64.0 * f64::EPSILON)
                    {
                        return Err(invalid(
                            "discrete gas material states did not retain their conserved density",
                        ));
                    }
                    (mean.state().temperature, mean.state().pressure)
                }
            };
            (t1, ep_p, mean_t, mean_p, ep_fields)
        };
        let step = assemble_discrete_gradient_step(
            old,
            volume_m3,
            heat_j,
            dv,
            a,
            da,
            k,
            tolerance,
            &c,
            work_pressure_pa,
            iterations,
        )?;
        poll(&mut cancelled)?;
        Ok(GasDiscreteGradientTrial {
            endpoint_temperature_k,
            endpoint_pressure_pa,
            mean_temperature_k,
            step,
            endpoint_fields,
        })
    }

    /// Construct the accepted [`ClosedGasParcel`] for a verified
    /// [`GasDiscreteGradientTrial`], preserving bit-identity on unchanged steps.
    ///
    /// When the trial was admitted by the exact zero-allocation transport gate,
    /// constructs the parcel with zero heap allocations and materializes full
    /// transport receipts lazily if [`ClosedGasParcel::state`] or
    /// [`ClosedGasParcel::point`] is requested. Otherwise invokes
    /// [`ThermochemicalGasModel::evaluate`] eagerly at the accepted endpoint.
    pub fn build_endpoint(
        &self,
        parcel: &ClosedGasParcel,
        volume_m3: f64,
        heat_j: f64,
        trial: &GasDiscreteGradientTrial,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<ClosedGasParcel, GasEnergyError> {
        poll(&mut cancelled)?;
        let old = &parcel.parcel;
        if volume_m3 == old.volume_m3 && heat_j == 0.0 {
            return Ok(parcel.clone());
        }
        let density = old.mass_kg / volume_m3;
        if let Some(fields) = trial.endpoint_fields
            && self.matches_reference_context(parcel)
            && fields.state.temperature.to_bits() == trial.endpoint_temperature_k.to_bits()
            && fields.state.pressure.to_bits() == trial.endpoint_pressure_pa.to_bits()
            && (fields.state.density / density - 1.0).abs() <= 64.0 * f64::EPSILON
        {
            return Ok(ClosedGasParcel::from_isochoric(
                IsochoricGasParcel::from_verified_fast(
                    old.model.clone(),
                    Arc::clone(&old.base_point),
                    fields,
                    old.mass_kg,
                    volume_m3,
                ),
            ));
        }
        let point = updated_point(
            &old.base_point,
            trial.endpoint_temperature_k,
            trial.endpoint_pressure_pa,
        )?;
        let state = old.model.evaluate(&point)?;
        if !((state.state().density / density - 1.0).abs() <= 64.0 * f64::EPSILON) {
            return Err(invalid(
                "discrete gas material states did not retain their conserved density",
            ));
        }
        poll(&mut cancelled)?;
        Ok(ClosedGasParcel::from_isochoric(
            IsochoricGasParcel::from_resolved(
                old.model.clone(),
                point,
                state,
                old.mass_kg,
                volume_m3,
            ),
        ))
    }

    /// Zero-allocation exact counterpart of [`ClosedGasParcel::stored_energy_change_to`]
    /// from `reference` to a trial endpoint temperature on the same model and mass.
    pub fn stored_energy_change_to_temperature(
        &self,
        reference: &ClosedGasParcel,
        after_temperature_k: f64,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<f64, GasEnergyError> {
        poll(&mut cancelled)?;
        let before_t = reference.gas_state().temperature;
        let change = reference.mass_kg()
            * reference
                .model()
                .thermodynamics()
                .specific_internal_energy_change(
                    Temperature::new(before_t),
                    Temperature::new(after_temperature_k),
                )
                .map_err(|error| failure("closed gas endpoint energy increment", error))?
                .value();
        if !change.is_finite() || (before_t != after_temperature_k && change == 0.0) {
            return Err(invalid("stored gas energy increment is unrepresentable"));
        }
        poll(&mut cancelled)?;
        Ok(change)
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_discrete_gradient_temperature(
    old: &IsochoricGasParcel,
    t0: f64,
    density: f64,
    r: f64,
    q: f64,
    k: f64,
    unchanged: bool,
    controls: GasEnergySolve,
    prepared_minimum_cv: Option<f64>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(f64, usize), GasEnergyError> {
    if unchanged {
        return Ok((t0, 0));
    }
    let minimum_cv = match prepared_minimum_cv {
        Some(cv) => {
            poll(cancelled)?;
            cv
        }
        None => old
            .model
            .prepare_caloric_branch(controls, &mut *cancelled)?
            .minimum_cv_j_kg_k(),
    };
    let compression_limit = (minimum_cv * (controls.minimum_temperature_k / t0)).next_down();
    if k < 0.0 && -k >= compression_limit {
        return Err(invalid(
            "discrete gas compression exceeds positive-tangent branch; refine volume step",
        ));
    }
    let minimum_tangent = if k < 0.0 {
        minimum_cv + k * (t0 / controls.minimum_temperature_k)
    } else {
        minimum_cv
    };
    let initial_residual = k * t0 - q;
    if !positive(minimum_tangent) || !initial_residual.is_finite() {
        return Err(invalid(
            "discrete gas thermal residual or tangent bound is unrepresentable",
        ));
    }
    // Heat and boundary work may cancel to operation roundoff even
    // when their separately rounded per-mass values differ. This
    // allowance cannot swallow pure heating: with k=0 it is <|q|.
    let isothermal_tolerance = (8.0 * f64::EPSILON * q.abs().max((k * t0).abs()))
        .min(0.25 * controls.energy_tolerance_j_kg);
    if initial_residual.abs() <= isothermal_tolerance {
        return Ok((t0, 0));
    }
    let span = (initial_residual.abs() / minimum_tangent).next_up();
    let (lo, hi) = if initial_residual < 0.0 {
        (t0, controls.maximum_temperature_k.min((t0 + span).next_up()))
    } else {
        (controls.minimum_temperature_k.max((t0 - span).next_down()), t0)
    };
    let solve_tolerance =
        (0.25 * controls.energy_tolerance_j_kg).min(0.5 * initial_residual.abs());
    if !positive(solve_tolerance) {
        return Err(invalid(
            "nonzero discrete gas increment is below represented solve resolution",
        ));
    }
    let evaluate = |t| -> Result<root::Sample, GasEnergyError> {
        let c = caloric_mean(&old.model, t0, t, cancelled)?;
        Ok(root::Sample {
            residual: c.energy + k * c.temperature - q,
            tangent: c.cv + k * c.derivative,
            pressure_pa: density * r * t,
        })
    };
    // The evaluator polls the real callback inside its bounded
    // source/seam work. Do not alias that same mutable callback
    // through the root driver's separate between-sample poll.
    let solved = root::solve(
        lo,
        hi,
        solve_tolerance,
        controls.maximum_iterations,
        evaluate,
        &mut || false,
    )
    .map_err(map_root)?;
    Ok((solved.temperature_k, solved.iterations))
}

#[allow(clippy::too_many_arguments)]
fn assemble_discrete_gradient_step(
    old: &IsochoricGasParcel,
    volume_m3: f64,
    heat_j: f64,
    dv: f64,
    a: f64,
    da: f64,
    k: f64,
    tolerance: f64,
    c: &CaloricMean,
    work_pressure_pa: f64,
    iterations: usize,
) -> Result<GasDiscreteGradientStep, GasEnergyError> {
    let mass = old.mass_kg;
    let r = old.numeric.state.specific_gas_constant;
    let work = work_pressure_pa * dv;
    let stored = mass * c.energy;
    let entropy = mass * (c.entropy + k);
    let transferred = heat_j / c.temperature;
    let energy_residual = (stored + work) - heat_j;
    let entropy_residual = entropy - transferred;
    let gibbs_residual = (stored + work) - c.temperature * entropy;
    let tangent = c.cv + k * c.derivative;
    let dpdv = (mass * r * c.temperature)
        * (da - a * c.derivative * r / (volume_m3 * tangent));
    let dpdq = r * a * c.derivative / tangent;
    if !work.is_finite()
        || (dv != 0.0 && work == 0.0)
        || !energy_residual.is_finite()
        || energy_residual.abs() > tolerance
        || !gibbs_residual.is_finite()
        || gibbs_residual.abs() > tolerance
        || !entropy_residual.is_finite()
        || entropy_residual.abs() > tolerance / c.temperature
        || !positive(tangent)
        || !dpdv.is_finite()
        || dpdv >= 0.0
        || !positive(dpdq)
    {
        return Err(invalid(
            "discrete gas Gibbs, energy, entropy or sensitivity budget refused",
        ));
    }
    Ok(GasDiscreteGradientStep {
        initial_volume_m3: old.volume_m3,
        final_volume_m3: volume_m3,
        supplied_heat_j: heat_j,
        work_pressure_pa,
        work_by_gas_j: work,
        stored_energy_change_j: stored,
        energy_residual_j: energy_residual,
        entropy_change_j_k: entropy,
        entropy_transfer_j_k: transferred,
        entropy_residual_j_k: entropy_residual,
        gibbs_residual_j: gibbs_residual,
        pressure_final_volume_derivative_pa_m3: dpdv,
        pressure_heat_derivative_pa_j: dpdq,
        iterations,
    })
}

impl ClosedGasParcel {
    /// Tentatively advance simultaneous heat and volume work using original
    /// internal-energy and entropy increments. Mass, composition and auxiliary
    /// query axes are unchanged; endpoint and mean transport are fully resolved.
    ///
    /// The caloric branch is prepared once. Its positive-Cv bound also admits
    /// an increasing discrete residual: compression requires
    /// -R*ln(V1/V0) < Cv_min*Tmin/T0. Refine excessive contraction steps rather
    /// than silently accepting a nonmonotone root. Expansion has no such limit.
    /// The source-temperature bracket still bounds every actual endpoint.
    /// Indeed theta'/Cv(T) <= T0/(Cv_min*Tmin), so the compression residual
    /// derivative is at least Cv_min + R*ln(V1/V0)*T0/Tmin > 0.
    ///
    /// The returned mean pressure MUST drive coupled work. Absolute energy,
    /// Gibbs and entropy-transfer residuals all pass the energy budget before
    /// return. No mutation occurs on source refusal, cancellation or budget
    /// exhaustion. At zero heat and zero motion the endpoint is bit-preserved.
    pub fn discrete_gradient_heat_volume(
        &self, volume_m3: f64, heat_j: f64, controls: GasEnergySolve,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<GasDiscreteGradientCandidate, GasEnergyError> {
        controls.validate()?;
        poll(&mut cancelled)?;
        let old = &self.parcel;
        let t0 = old.numeric.state.temperature;
        if !positive(volume_m3) || !heat_j.is_finite()
            || t0 < controls.minimum_temperature_k || t0 > controls.maximum_temperature_k
        {
            return Err(invalid("positive volume, finite heat and bracket containing old temperature required"));
        }
        let mass = old.mass_kg;
        let r = old.numeric.state.specific_gas_constant;
        let dv = volume_m3 - old.volume_m3;
        let logarithm = log_ratio(volume_m3, old.volume_m3);
        let (a, da) = inverse_volume_mean(old.volume_m3, volume_m3, logarithm);
        let density = mass / volume_m3;
        let q = heat_j / mass;
        let tolerance = mass * controls.energy_tolerance_j_kg;
        if !positive(a) || !da.is_finite() || da >= 0.0 || !positive(density)
            || !q.is_finite() || !positive(tolerance) || (heat_j != 0.0 && q == 0.0)
        {
            return Err(invalid("discrete gas geometry, heat or tolerance is unrepresentable"));
        }
        let k = r * logarithm;
        let unchanged = dv == 0.0 && heat_j == 0.0;
        let (t1, iterations) = solve_discrete_gradient_temperature(
            old,
            t0,
            density,
            r,
            q,
            k,
            unchanged,
            controls,
            None,
            &mut cancelled,
        )?;
        poll(&mut cancelled)?;
        let c = caloric_mean(&old.model, t0, t1, &mut cancelled)?;
        let mean_density = mass * a;
        if !positive(mean_density) {
            return Err(invalid("thermodynamic mean density is unrepresentable"));
        }
        let (endpoint, mean) = if unchanged { (self.clone(), old.state().clone()) } else {
            let point = updated_point(&old.base_point, t1, density * r * t1)?;
            let state = old.model.evaluate(&point)?;
            poll(&mut cancelled)?;
            let mean_point = updated_point(&old.base_point, c.temperature, mean_density * r * c.temperature)?;
            let mean = old.model.evaluate(&mean_point)?;
            if (state.state().density / density - 1.0).abs() > 64.0 * f64::EPSILON
                || (mean.state().density / mean_density - 1.0).abs() > 64.0 * f64::EPSILON
            {
                return Err(invalid("discrete gas material states did not retain their conserved density"));
            }
            let parcel = IsochoricGasParcel::from_resolved(
                old.model.clone(),
                point,
                state,
                old.mass_kg,
                volume_m3,
            );
            (Self::from_isochoric(parcel), mean)
        };
        let work_pressure_pa = mean.state().pressure;
        let step = assemble_discrete_gradient_step(
            old,
            volume_m3,
            heat_j,
            dv,
            a,
            da,
            k,
            tolerance,
            &c,
            work_pressure_pa,
            iterations,
        )?;
        poll(&mut cancelled)?;
        Ok(GasDiscreteGradientCandidate { endpoint, thermodynamic_mean: mean, step })
    }
}

#[cfg(test)]
mod tests;
