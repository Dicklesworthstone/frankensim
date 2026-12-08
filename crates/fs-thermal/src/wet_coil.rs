//! Steady counterflow heat and mass transfer with a resolved wet surface.
//!
//! This is a distributed unity-Lewis enthalpy-potential model: locally
//! d(h_air)/dx = -UA_air/(m_da Cp_air) (h_air - h_sat(T_surface)),
//! and d(W)/dx has the same transfer factor. Cp_air is evaluated at the local
//! humidity ratio, rather than frozen at inlet. The surface balance subtracts
//! the enthalpy carried away by liquid condensate before transferring heat
//! to the coolant. Dry sections use sensible heat transfer.
//!
//! This is the differential counterpart of the wet epsilon-NTU construction
//! described by Braun (1988) and the LBL Buildings WetCoilWetRegime model.
//! It does not reproduce their lumped saturation-slope approximation.
//! A bracketed surface solve and counterflow boundary solve resolve partially
//! wet coils without blending dry and wet answers. The entirely dry branch
//! uses the analytic counterflow epsilon-NTU relation.
//!
//! Conductances and fin efficiency are caller-declared, not inferred OEM
//! ratings. Constant liquid heat capacity, no axial conduction, unity Lewis
//! number, immediate condensate drainage, and no frost or bulk fog are the
//! supported model. Thermodynamic properties belong to the caller's existing
//! property model, not to this numerical owner.
//!
//! Primary implementation reference:
//! <https://github.com/lbl-srg/modelica-buildings/blob/master/Buildings/Fluid/HeatExchangers/BaseClasses/WetCoilWetRegime.mo>
//! (Inspected source blob: ddf0f0394638f66d19db368ebd7141a97dd52828.)

use core::fmt;
use fs_math::det;

/// Dry-air flow, deliberately distinct from total moist-air mass flow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DryAirMassFlow(f64);

/// A dry-air flow must be finite and nonnegative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidDryAirMassFlow;
impl fmt::Display for InvalidDryAirMassFlow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("dry-air mass flow must be finite and nonnegative")
    }
}
impl std::error::Error for InvalidDryAirMassFlow {}

impl DryAirMassFlow {
    pub fn new(kg_per_s: f64) -> Result<Self, InvalidDryAirMassFlow> {
        if kg_per_s.is_finite() && kg_per_s >= 0.0 {
            Ok(Self(kg_per_s))
        } else {
            Err(InvalidDryAirMassFlow)
        }
    }
    #[must_use]
    pub fn kg_per_s(self) -> f64 {
        self.0
    }
}

/// Caloric properties on one consistent kilogram-of-dry-air reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasCaloric {
    pub enthalpy_j_per_kg_dry_air: f64,
    pub heat_capacity_j_per_kg_dry_air_k: f64,
}

/// Saturated gas on the same reference as [GasCaloric].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaturatedGas {
    pub humidity_ratio: f64,
    pub enthalpy_j_per_kg_dry_air: f64,
}

/// Property ownership for the numerical law.
///
/// The gas caloric relation must be affine in temperature at fixed W, with
/// positive Cp. Caloric queries deliberately allow trial supersaturated
/// compositions; phase admission is performed separately against saturation.
/// This continuation is needed for bracketed boundary solves and never
/// authorizes a supersaturated final gas state. Pressure and formulation are
/// held fixed by the implementation. Condensate and gas enthalpy MUST share
/// a datum. A saturation query returns None when saturation vapor pressure
/// reaches/exceeds total pressure.
pub trait MoistAirProperties {
    type Error;
    fn gas_caloric(
        &self,
        temperature_k: f64,
        humidity_ratio: f64,
    ) -> Result<GasCaloric, Self::Error>;
    fn gas_temperature(
        &self,
        enthalpy_j_per_kg_dry_air: f64,
        humidity_ratio: f64,
    ) -> Result<f64, Self::Error>;
    fn saturated_gas(&self, temperature_k: f64) -> Result<Option<SaturatedGas>, Self::Error>;
    fn condensate_enthalpy(&self, temperature_k: f64) -> Result<f64, Self::Error>;
    fn minimum_liquid_temperature_k(&self) -> f64;
}

/// Declared conductances, already evaluated at the actual operating flows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoilParameters {
    /// Bare air-side conductance; multiplied by fin_efficiency exactly once.
    pub air_side_ua_w_per_k: f64,
    /// Tube wall and liquid film in series. +infinity prescribes the surface
    /// at the local liquid temperature; zero disables transfer.
    pub liquid_side_ua_w_per_k: f64,
    /// Caller-declared total air-side surface efficiency, in (0,1].
    pub fin_efficiency: f64,
}

/// Constant-Cp coolant boundary. Positive infinity is an isothermal reservoir.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidBoundary {
    pub inlet_temperature_k: f64,
    /// m_liquid * Cp_liquid [W/K]; zero is the no-liquid-flow limit.
    pub heat_capacity_rate_w_per_k: f64,
}

/// Numerical controls, independent of physical parameter declarations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoilSolverOptions {
    pub relative_tolerance: f64,
    pub absolute_enthalpy_tolerance_j_per_kg_da: f64,
    pub absolute_humidity_ratio_tolerance: f64,
    pub wet_fraction_tolerance: f64,
    pub boundary_temperature_tolerance_k: f64,
    pub max_steps_per_trial: usize,
    pub max_boundary_iterations: usize,
}
impl Default for CoilSolverOptions {
    fn default() -> Self {
        Self {
            relative_tolerance: 1e-9,
            absolute_enthalpy_tolerance_j_per_kg_da: 1e-6,
            absolute_humidity_ratio_tolerance: 1e-12,
            wet_fraction_tolerance: 1e-7,
            boundary_temperature_tolerance_k: 1e-10,
            max_steps_per_trial: 4096,
            max_boundary_iterations: 64,
        }
    }
}

/// Computed regime, with no fitted sensible-heat-ratio parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoilRegime {
    Dry,
    PartiallyWet,
    FullyWet,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoilResult {
    pub outlet_temperature_k: f64,
    pub outlet_humidity_ratio: f64,
    pub outlet_enthalpy_j_per_kg_dry_air: f64,
    pub liquid_outlet_temperature_k: f64,
    /// m_da (h_in - h_out), before removing the condensate energy.
    pub air_enthalpy_removed_w: f64,
    pub liquid_heat_gain_w: f64,
    pub condensate_kg_per_s: f64,
    /// Integral of h_liquid(T_surface) dm_condensate.
    pub condensate_enthalpy_flow_w: f64,
    /// m_da Cp(W_in) (T_in - T_out): first cool at inlet W, then
    /// remove water at outlet temperature. This fixes the sensible/latent
    /// decomposition and hence the SHR convention.
    pub sensible_cooling_w: f64,
    /// liquid_heat_gain_w - sensible_cooling_w, so these loads sum to
    /// the heat delivered to the coolant. Condensate energy is separate.
    pub latent_cooling_w: f64,
    /// None at zero cooling duty.
    pub sensible_heat_ratio: Option<f64>,
    pub surface_temperature_at_air_inlet_k: f64,
    pub surface_temperature_at_air_outlet_k: f64,
    pub wet_area_fraction: f64,
    pub regime: CoilRegime,
    /// Air enthalpy removed - liquid heat gain - condensate energy.
    pub energy_residual_w: f64,
    pub integration_steps: usize,
    pub boundary_iterations: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CoilError<E> {
    InvalidInput(&'static str),
    Properties(E),
    HeatingUnsupported,
    FreezingUnsupported,
    BulkFogUnsupported,
    SurfaceDidNotConverge,
    IntegrationDidNotConverge,
    BoundaryDidNotConverge,
    Cancelled,
}
impl<E: fmt::Debug> fmt::Display for CoilError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "wet-coil evaluation failed: {self:?}")
    }
}
impl<E: fmt::Debug> std::error::Error for CoilError<E> {}

#[derive(Clone, Copy)]
struct Film {
    heat_from_air: f64,
    condensate: f64,
    condensate_h: f64,
    surface: f64,
    wet: bool,
}
struct Trace {
    y: [f64; 4],
    steps: usize,
    end_surface: f64,
    start_surface: f64,
}
enum TrialError<E> {
    Cold,
    Hot,
    Fog,
    Failed(CoilError<E>),
}
type TrialResult<T, E> = Result<T, TrialError<E>>;

struct Problem<'a, P> {
    props: &'a P,
    ua: f64,
    uw: f64,
    overall_ua: f64,
    m: f64,
    tin: f64,
    win: f64,
    hin: f64,
    cpin: f64,
    liquid: LiquidBoundary,
    options: CoilSolverOptions,
}
fn harmonic(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if b.is_infinite() {
        a
    } else if a <= b {
        a / (1.0 + a / b)
    } else {
        b / (1.0 + b / a)
    }
}
fn surface_temperature(air: f64, water: f64, ua: f64, uw: f64) -> f64 {
    if uw.is_infinite() {
        return water;
    }
    let weight = if ua <= uw {
        let r = ua / uw;
        r / (1.0 + r)
    } else {
        1.0 / (1.0 + uw / ua)
    };
    water + (air - water) * weight
}
fn counterflow_effectiveness(ntu: f64, ratio: f64) -> f64 {
    if ntu.is_infinite() {
        return 1.0;
    }
    if ratio == 1.0 {
        return ntu / (1.0 + ntu);
    }
    let loss = -det::expm1(-ntu * (1.0 - ratio));
    loss / ((1.0 - ratio) + ratio * loss)
}
fn phase_admitted<P: MoistAirProperties>(
    props: &P,
    t: f64,
    w: f64,
) -> Result<bool, CoilError<P::Error>> {
    match props.saturated_gas(t).map_err(CoilError::Properties)? {
        Some(s) => {
            if !s.humidity_ratio.is_finite() || s.humidity_ratio < 0.0 {
                return Err(CoilError::InvalidInput("saturated humidity ratio"));
            }
            Ok(w <= s.humidity_ratio + 64.0 * f64::EPSILON * w.max(s.humidity_ratio))
        }
        None => Ok(true),
    }
}
impl<P: MoistAirProperties> Problem<'_, P> {
    fn film(&self, h: f64, w: f64, water: f64) -> TrialResult<Film, P::Error> {
        let fail = |e| TrialError::Failed(CoilError::Properties(e));
        let guard = 32.0 * f64::EPSILON * self.tin.abs().max(1.0);
        if water < self.liquid.inlet_temperature_k - guard {
            return Err(TrialError::Cold);
        }
        if water > self.tin + guard {
            return Err(TrialError::Hot);
        }
        let t = self.props.gas_temperature(h, w).map_err(fail)?;
        if !t.is_finite() {
            return Err(TrialError::Failed(CoilError::InvalidInput(
                "gas temperature",
            )));
        }
        if water > t + guard {
            return Err(TrialError::Hot);
        }
        if !phase_admitted(self.props, t, w).map_err(TrialError::Failed)? {
            return Err(TrialError::Fog);
        }
        let cp = self
            .props
            .gas_caloric(t, w)
            .map_err(fail)?
            .heat_capacity_j_per_kg_dry_air_k;
        if !cp.is_finite() || cp <= 0.0 {
            return Err(TrialError::Failed(CoilError::InvalidInput("gas Cp")));
        }
        let dry_surface = surface_temperature(t, water, self.ua, self.uw);
        let saturation = self.props.saturated_gas(dry_surface).map_err(fail)?;
        if saturation.is_none_or(|s| w <= s.humidity_ratio) {
            return Ok(Film {
                heat_from_air: self.overall_ua * (t - water),
                condensate: 0.0,
                condensate_h: 0.0,
                surface: dry_surface,
                wet: false,
            });
        }
        let coefficient = self.ua / cp;
        let evaluate = |surface: f64| -> TrialResult<(Film, f64), P::Error> {
            let saturated = self.props.saturated_gas(surface).map_err(fail)?;
            let (heat, mass) = if let Some(s) = saturated.filter(|s| w > s.humidity_ratio) {
                (
                    coefficient * (h - s.enthalpy_j_per_kg_dry_air),
                    coefficient * (w - s.humidity_ratio),
                )
            } else {
                (self.ua * (t - surface), 0.0)
            };
            let hc = self.props.condensate_enthalpy(surface).map_err(fail)?;
            let film = Film {
                heat_from_air: heat,
                condensate: mass,
                condensate_h: hc,
                surface,
                wet: mass > 0.0,
            };
            let residual = heat - mass * hc - self.uw * (surface - water);
            Ok((film, residual))
        };
        // A prescribed surface needs no wall balance, and retains the same
        // film law as the finite-conductance limit.
        if self.uw.is_infinite() {
            let s = saturation.expect("wet branch has finite saturation");
            let heat = coefficient * (h - s.enthalpy_j_per_kg_dry_air);
            let mass = coefficient * (w - s.humidity_ratio);
            let hc = self.props.condensate_enthalpy(water).map_err(fail)?;
            if !heat.is_finite() || !mass.is_finite() || !hc.is_finite() {
                return Err(TrialError::Failed(CoilError::SurfaceDidNotConverge));
            }
            return Ok(Film {
                heat_from_air: heat,
                condensate: mass,
                condensate_h: hc,
                surface: water,
                wet: true,
            });
        }
        if dry_surface > t {
            let (film, residual) = evaluate(dry_surface)?;
            let scale = film.heat_from_air.abs() + (self.uw * (dry_surface - water)).abs() + 1.0;
            if residual.is_finite() && residual.abs() <= 2e-12 * scale {
                return Ok(film);
            }
            return Err(TrialError::Hot);
        }
        let (mut lo, mut hi) = (dry_surface, t);
        let (mut film_lo, mut flo) = evaluate(lo)?;
        let (mut film_hi, mut fhi) = evaluate(hi)?;
        if !flo.is_finite() || !fhi.is_finite() {
            return Err(TrialError::Failed(CoilError::SurfaceDidNotConverge));
        }
        let scale_lo = film_lo.heat_from_air.abs() + (self.uw * (lo - water)).abs() + 1.0;
        if flo.abs() <= 2e-12 * scale_lo {
            return Ok(film_lo);
        }
        let pinch_roundoff =
            256.0 * f64::EPSILON * coefficient * (h.abs() + (w * film_hi.condensate_h).abs());
        let scale_hi = film_hi.heat_from_air.abs() + (self.uw * (hi - water)).abs() + 1.0;
        if fhi.abs() <= (2e-12 * scale_hi).max(pinch_roundoff) {
            return Ok(film_hi);
        }
        if flo < 0.0 || fhi > 0.0 {
            return Err(TrialError::Failed(CoilError::SurfaceDidNotConverge));
        }
        let mut bisect_next = false;
        for _ in 0..112 {
            let span = hi - lo;
            let secant = lo + span * (flo / (flo - fhi));
            let mid = if !bisect_next && secant > lo + 0.05 * span && secant < hi - 0.05 * span {
                secant
            } else {
                lo.midpoint(hi)
            };
            if mid == lo || mid == hi {
                return Ok(if flo <= -fhi { film_lo } else { film_hi });
            }
            let (film, residual) = evaluate(mid)?;
            if !residual.is_finite() {
                return Err(TrialError::Failed(CoilError::SurfaceDidNotConverge));
            }
            let scale = film.heat_from_air.abs() + (self.uw * (mid - water)).abs() + 1.0;
            if residual.abs() <= 2e-12 * scale {
                return Ok(film);
            }
            if residual > 0.0 {
                lo = mid;
                flo = residual;
                film_lo = film;
            } else {
                hi = mid;
                fhi = residual;
                film_hi = film;
            }
            bisect_next = (hi - lo) > 0.5 * span;
        }
        Err(TrialError::Failed(CoilError::SurfaceDidNotConverge))
    }

    fn derivative(
        &self,
        y: [f64; 4],
        water_out: f64,
        cancel: &mut impl FnMut() -> bool,
    ) -> TrialResult<[f64; 4], P::Error> {
        if cancel() {
            return Err(TrialError::Failed(CoilError::Cancelled));
        }
        if !y.into_iter().all(f64::is_finite) || y[1] < 0.0 {
            return Err(TrialError::Failed(CoilError::IntegrationDidNotConverge));
        }
        let water = water_out
            - (self.m * (self.hin - y[0]) - y[2]) / self.liquid.heat_capacity_rate_w_per_k;
        let f = self.film(y[0], y[1], water)?;
        Ok([
            -f.heat_from_air / self.m,
            -f.condensate / self.m,
            f.condensate * f.condensate_h,
            if f.wet { 1.0 } else { 0.0 },
        ])
    }

    fn rk4(
        &self,
        y: [f64; 4],
        step: f64,
        water_out: f64,
        cancel: &mut impl FnMut() -> bool,
    ) -> TrialResult<[f64; 4], P::Error> {
        let a = self.derivative(y, water_out, cancel)?;
        let b = self.derivative(
            core::array::from_fn(|i| y[i] + 0.5 * step * a[i]),
            water_out,
            cancel,
        )?;
        let c = self.derivative(
            core::array::from_fn(|i| y[i] + 0.5 * step * b[i]),
            water_out,
            cancel,
        )?;
        let d = self.derivative(
            core::array::from_fn(|i| y[i] + step * c[i]),
            water_out,
            cancel,
        )?;
        Ok(core::array::from_fn(|i| {
            y[i] + step / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i])
        }))
    }

    fn integrate(
        &self,
        water_out: f64,
        cancel: &mut impl FnMut() -> bool,
    ) -> TrialResult<Trace, P::Error> {
        let mut y = [self.hin, self.win, 0.0, 0.0];
        let mut x = 0.0;
        // Start below a local air-side transfer time, including high-NTU coils.
        let mut step: f64 = (1.0_f64 / 16.0).min(0.25 * self.m * self.cpin / self.ua);
        let mut steps = 0;
        let start_surface = self.film(self.hin, self.win, water_out)?.surface;
        while x < 1.0 {
            steps += 1;
            if steps > self.options.max_steps_per_trial {
                return Err(TrialError::Failed(CoilError::IntegrationDidNotConverge));
            }
            let advance = (|| {
                let coarse = self.rk4(y, step, water_out, cancel)?;
                let half = self.rk4(y, step * 0.5, water_out, cancel)?;
                let fine = self.rk4(half, step * 0.5, water_out, cancel)?;
                Ok::<_, TrialError<P::Error>>((coarse, fine))
            })();
            let (coarse, fine) = match advance {
                Ok(pair) => pair,
                Err(error @ (TrialError::Cold | TrialError::Hot | TrialError::Fog)) => {
                    if step > 1e-7 {
                        step *= 0.5;
                        continue;
                    }
                    return Err(error);
                }
                Err(
                    error @ TrialError::Failed(
                        CoilError::IntegrationDidNotConverge | CoilError::Properties(_),
                    ),
                ) => {
                    // Intermediate explicit stages may leave the constitutive
                    // domain even when the solution stays inside it. Retry the
                    // numerical step; retain the real error if it cannot shrink.
                    if step > 1e-12 {
                        step *= 0.5;
                        continue;
                    }
                    return Err(error);
                }
                Err(error) => return Err(error),
            };
            let o = self.options;
            let tolerances = [
                o.absolute_enthalpy_tolerance_j_per_kg_da
                    + o.relative_tolerance * self.hin.abs().max(fine[0].abs()),
                o.absolute_humidity_ratio_tolerance + o.relative_tolerance * self.win.max(fine[1]),
                self.m * o.absolute_enthalpy_tolerance_j_per_kg_da
                    + o.relative_tolerance
                        * (self.m * (self.hin - fine[0])).abs().max(fine[2].abs()),
                o.wet_fraction_tolerance,
            ];
            let error =
                if fine.into_iter().all(f64::is_finite) && coarse.into_iter().all(f64::is_finite) {
                    let mut max_err = 0.0_f64;
                    for i in 0..4 {
                        let ratio = (fine[i] - coarse[i]).abs() / (15.0 * tolerances[i]);
                        if !ratio.is_finite() {
                            max_err = f64::INFINITY;
                            break;
                        }
                        if ratio > max_err {
                            max_err = ratio;
                        }
                    }
                    max_err
                } else {
                    f64::INFINITY
                };
            if error <= 1.0 {
                let reached_end = step >= 1.0 - x;
                y = fine;
                x = if reached_end { 1.0 } else { x + step };
                let factor = if error < 1.0 / 32.0 {
                    2.0
                } else {
                    (0.9 * det::exp(-0.2 * det::ln(error))).clamp(0.2, 2.0)
                };
                let next_step = step * factor;
                if x < 1.0 && (!next_step.is_finite() || next_step < 1e-12) {
                    return Err(TrialError::Failed(CoilError::IntegrationDidNotConverge));
                }
                step = next_step.min(1.0 - x);
            } else {
                let factor = if error.is_finite() {
                    (0.8 * det::exp(-0.2 * det::ln(error))).clamp(0.1, 0.8)
                } else {
                    0.5
                };
                step *= factor;
                if !step.is_finite() || step < 1e-12 {
                    return Err(TrialError::Failed(CoilError::IntegrationDidNotConverge));
                }
            }
        }
        let water_end = water_out
            - (self.m * (self.hin - y[0]) - y[2]) / self.liquid.heat_capacity_rate_w_per_k;
        let end_surface = self.film(y[0], y[1], water_end)?.surface;
        Ok(Trace {
            y,
            steps,
            start_surface,
            end_surface,
        })
    }
}

/// Evaluate one steady operating point. Use [evaluate_cancellable] when the
/// enclosing solve has a cancellation checkpoint.
pub fn evaluate<P: MoistAirProperties>(
    properties: &P,
    inlet_temperature_k: f64,
    inlet_humidity_ratio: f64,
    dry_air_flow: DryAirMassFlow,
    liquid: LiquidBoundary,
    parameters: CoilParameters,
    options: CoilSolverOptions,
) -> Result<CoilResult, CoilError<P::Error>> {
    evaluate_cancellable(
        properties,
        inlet_temperature_k,
        inlet_humidity_ratio,
        dry_air_flow,
        liquid,
        parameters,
        options,
        &mut || false,
    )
}

pub fn evaluate_cancellable<P: MoistAirProperties>(
    properties: &P,
    inlet_temperature_k: f64,
    inlet_humidity_ratio: f64,
    dry_air_flow: DryAirMassFlow,
    liquid: LiquidBoundary,
    parameters: CoilParameters,
    options: CoilSolverOptions,
    cancel: &mut impl FnMut() -> bool,
) -> Result<CoilResult, CoilError<P::Error>> {
    if cancel() {
        return Err(CoilError::Cancelled);
    }
    let p = parameters;
    let minimum_liquid_temperature = properties.minimum_liquid_temperature_k();
    if !minimum_liquid_temperature.is_finite() || minimum_liquid_temperature <= 0.0 {
        return Err(CoilError::InvalidInput("liquid phase temperature bound"));
    }
    if !inlet_temperature_k.is_finite()
        || inlet_temperature_k <= 0.0
        || !inlet_humidity_ratio.is_finite()
        || inlet_humidity_ratio < 0.0
        || !liquid.inlet_temperature_k.is_finite()
        || liquid.inlet_temperature_k <= 0.0
        || !p.air_side_ua_w_per_k.is_finite()
        || p.air_side_ua_w_per_k < 0.0
        || p.liquid_side_ua_w_per_k.is_nan()
        || p.liquid_side_ua_w_per_k < 0.0
        || !p.fin_efficiency.is_finite()
        || p.fin_efficiency <= 0.0
        || p.fin_efficiency > 1.0
        || liquid.heat_capacity_rate_w_per_k.is_nan()
        || liquid.heat_capacity_rate_w_per_k < 0.0
    {
        return Err(CoilError::InvalidInput(
            "state, conductance, flow capacity or fin efficiency",
        ));
    }
    if ![
        options.relative_tolerance,
        options.absolute_enthalpy_tolerance_j_per_kg_da,
        options.absolute_humidity_ratio_tolerance,
        options.wet_fraction_tolerance,
        options.boundary_temperature_tolerance_k,
    ]
    .into_iter()
    .all(|v| v.is_finite() && v > 0.0)
        || options.max_steps_per_trial == 0
        || options.max_steps_per_trial > 1_000_000
        || options.max_boundary_iterations == 0
        || options.max_boundary_iterations > 128
    {
        return Err(CoilError::InvalidInput("solver controls"));
    }
    if liquid.inlet_temperature_k < minimum_liquid_temperature {
        return Err(CoilError::FreezingUnsupported);
    }
    if inlet_temperature_k < liquid.inlet_temperature_k {
        return Err(CoilError::HeatingUnsupported);
    }
    let gas = properties
        .gas_caloric(inlet_temperature_k, inlet_humidity_ratio)
        .map_err(CoilError::Properties)?;
    if !gas.enthalpy_j_per_kg_dry_air.is_finite()
        || !gas.heat_capacity_j_per_kg_dry_air_k.is_finite()
        || gas.heat_capacity_j_per_kg_dry_air_k <= 0.0
    {
        return Err(CoilError::InvalidInput("gas caloric properties"));
    }
    if !phase_admitted(properties, inlet_temperature_k, inlet_humidity_ratio)? {
        return Err(CoilError::BulkFogUnsupported);
    }
    let ua = p.air_side_ua_w_per_k * p.fin_efficiency;
    let uw = p.liquid_side_ua_w_per_k;
    let m = dry_air_flow.kg_per_s();
    let problem = Problem {
        props: properties,
        ua,
        uw,
        overall_ua: harmonic(ua, uw),
        m,
        tin: inlet_temperature_k,
        win: inlet_humidity_ratio,
        hin: gas.enthalpy_j_per_kg_dry_air,
        cpin: gas.heat_capacity_j_per_kg_dry_air_k,
        liquid,
        options,
    };
    let mut result = CoilResult {
        outlet_temperature_k: inlet_temperature_k,
        outlet_humidity_ratio: inlet_humidity_ratio,
        outlet_enthalpy_j_per_kg_dry_air: gas.enthalpy_j_per_kg_dry_air,
        liquid_outlet_temperature_k: liquid.inlet_temperature_k,
        air_enthalpy_removed_w: 0.0,
        liquid_heat_gain_w: 0.0,
        condensate_kg_per_s: 0.0,
        condensate_enthalpy_flow_w: 0.0,
        sensible_cooling_w: 0.0,
        latent_cooling_w: 0.0,
        sensible_heat_ratio: None,
        surface_temperature_at_air_inlet_k: liquid.inlet_temperature_k,
        surface_temperature_at_air_outlet_k: liquid.inlet_temperature_k,
        wet_area_fraction: 0.0,
        regime: CoilRegime::Dry,
        energy_residual_w: 0.0,
        integration_steps: 0,
        boundary_iterations: 0,
    };
    if m == 0.0
        || ua == 0.0
        || uw == 0.0
        || liquid.heat_capacity_rate_w_per_k == 0.0
        || inlet_temperature_k == liquid.inlet_temperature_k
    {
        return Ok(result);
    }
    let ca = m * problem.cpin;
    if !ca.is_finite() || ca <= 0.0 || !ua.is_finite() {
        return Err(CoilError::InvalidInput(
            "overflowing/underflowing air capacity",
        ));
    }
    let cw = liquid.heat_capacity_rate_w_per_k;
    let cmin = ca.min(cw);
    let cmax = ca.max(cw);
    let q_dry = counterflow_effectiveness(problem.overall_ua / cmin, cmin / cmax)
        * cmin
        * (inlet_temperature_k - liquid.inlet_temperature_k);
    if !q_dry.is_finite() {
        return Err(CoilError::InvalidInput("overflowing cooling duty"));
    }
    let t_dry = inlet_temperature_k - q_dry / ca;
    let water_out_dry = liquid.inlet_temperature_k + q_dry / cw;
    let cold_surface = surface_temperature(t_dry, liquid.inlet_temperature_k, ua, uw);
    let dry = properties
        .saturated_gas(cold_surface)
        .map_err(CoilError::Properties)?
        .is_none_or(|s| inlet_humidity_ratio <= s.humidity_ratio);
    if dry {
        let hout = properties
            .gas_caloric(t_dry, inlet_humidity_ratio)
            .map_err(CoilError::Properties)?
            .enthalpy_j_per_kg_dry_air;
        result.outlet_temperature_k = t_dry;
        result.outlet_enthalpy_j_per_kg_dry_air = hout;
        result.liquid_outlet_temperature_k = water_out_dry;
        result.air_enthalpy_removed_w = m * (problem.hin - hout);
        result.liquid_heat_gain_w = q_dry;
        result.sensible_cooling_w = q_dry;
        result.sensible_heat_ratio = Some(1.0);
        result.surface_temperature_at_air_inlet_k =
            surface_temperature(inlet_temperature_k, water_out_dry, ua, uw);
        result.surface_temperature_at_air_outlet_k = cold_surface;
        result.energy_residual_w = result.air_enthalpy_removed_w - q_dry;
        if !hout.is_finite()
            || !result.air_enthalpy_removed_w.is_finite()
            || !result.energy_residual_w.is_finite()
        {
            return Err(CoilError::InvalidInput("gas caloric properties"));
        }
        return Ok(result);
    }
    let (water_out, trace, iterations) = if cw.is_infinite() {
        let trace = problem
            .integrate(liquid.inlet_temperature_k, cancel)
            .map_err(|error| match error {
                TrialError::Failed(e) => e,
                TrialError::Fog => CoilError::BulkFogUnsupported,
                _ => CoilError::BoundaryDidNotConverge,
            })?;
        (liquid.inlet_temperature_k, trace, 0)
    } else {
        let (mut lo, mut hi) = (liquid.inlet_temperature_k, inlet_temperature_k);
        let mut solved = None;
        let mut lo_is_fog = false;
        for iteration in 1..=options.max_boundary_iterations {
            if cancel() {
                return Err(CoilError::Cancelled);
            }
            let mid = lo.midpoint(hi);
            if mid == lo || mid == hi {
                break;
            }
            match problem.integrate(mid, cancel) {
                Ok(trace) => {
                    let residual = mid
                        - (m * (problem.hin - trace.y[0]) - trace.y[2]) / cw
                        - liquid.inlet_temperature_k;
                    if !residual.is_finite() {
                        return Err(CoilError::IntegrationDidNotConverge);
                    }
                    if residual.abs() <= options.boundary_temperature_tolerance_k {
                        solved = Some((mid, trace, iteration));
                        break;
                    }
                    if residual > 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                        lo_is_fog = false;
                    }
                }
                Err(TrialError::Cold) => {
                    lo = mid;
                    lo_is_fog = false;
                }
                Err(TrialError::Hot) => hi = mid,
                Err(TrialError::Fog) => {
                    lo = mid;
                    lo_is_fog = true;
                }
                Err(TrialError::Failed(e)) => return Err(e),
            }
        }
        solved.ok_or(if lo_is_fog {
            CoilError::BulkFogUnsupported
        } else {
            CoilError::BoundaryDidNotConverge
        })?
    };
    let [hout, wout, condensate_energy, wet_fraction] = trace.y;
    let tout = properties
        .gas_temperature(hout, wout)
        .map_err(CoilError::Properties)?;
    if !phase_admitted(properties, tout, wout)? {
        return Err(CoilError::BulkFogUnsupported);
    }
    let air_removed = m * (problem.hin - hout);
    let liquid_gain = if cw.is_infinite() {
        air_removed - condensate_energy
    } else {
        cw * (water_out - liquid.inlet_temperature_k)
    };
    let sensible = ca * (inlet_temperature_k - tout);
    let fraction = wet_fraction.clamp(0.0, 1.0);
    result.outlet_temperature_k = tout;
    result.outlet_humidity_ratio = wout;
    result.outlet_enthalpy_j_per_kg_dry_air = hout;
    result.liquid_outlet_temperature_k = water_out;
    result.air_enthalpy_removed_w = air_removed;
    result.liquid_heat_gain_w = liquid_gain;
    result.condensate_kg_per_s = m * (inlet_humidity_ratio - wout);
    result.condensate_enthalpy_flow_w = condensate_energy;
    result.sensible_cooling_w = sensible;
    result.latent_cooling_w = liquid_gain - sensible;
    result.sensible_heat_ratio = if liquid_gain > 0.0 {
        Some(sensible / liquid_gain)
    } else {
        None
    };
    result.surface_temperature_at_air_inlet_k = trace.start_surface;
    result.surface_temperature_at_air_outlet_k = trace.end_surface;
    result.wet_area_fraction = fraction;
    result.regime = if fraction <= options.wet_fraction_tolerance {
        CoilRegime::Dry
    } else if fraction >= 1.0 - options.wet_fraction_tolerance {
        CoilRegime::FullyWet
    } else {
        CoilRegime::PartiallyWet
    };
    result.energy_residual_w = air_removed - liquid_gain - condensate_energy;
    result.integration_steps = trace.steps;
    result.boundary_iterations = iterations;
    if ![
        tout,
        wout,
        hout,
        liquid_gain,
        sensible,
        condensate_energy,
        result.energy_residual_w,
    ]
    .into_iter()
    .all(f64::is_finite)
        || wout < 0.0
        || wout > inlet_humidity_ratio
    {
        return Err(CoilError::IntegrationDidNotConverge);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Manufactured affine saturation curve and constant gas Cp. This is an
    // analytic kernel oracle, deliberately not an alternative air model.
    // h_sat(T) has slope 2250 J/(kg_da K); zero condensate enthalpy lets the
    // transformed counterflow epsilon-NTU solution be written exactly.
    struct LinearProperties;
    impl MoistAirProperties for LinearProperties {
        type Error = core::convert::Infallible;
        fn gas_caloric(&self, t: f64, w: f64) -> Result<GasCaloric, Self::Error> {
            Ok(GasCaloric {
                enthalpy_j_per_kg_dry_air: 1000.0 * (t - 273.15) + 2_500_000.0 * w,
                heat_capacity_j_per_kg_dry_air_k: 1000.0,
            })
        }
        fn gas_temperature(&self, h: f64, w: f64) -> Result<f64, Self::Error> {
            Ok(273.15 + (h - 2_500_000.0 * w) / 1000.0)
        }
        fn saturated_gas(&self, t: f64) -> Result<Option<SaturatedGas>, Self::Error> {
            let w = 0.001 + 0.0005 * (t - 273.15);
            Ok(Some(SaturatedGas {
                humidity_ratio: w,
                enthalpy_j_per_kg_dry_air: 1000.0 * (t - 273.15) + 2_500_000.0 * w,
            }))
        }
        fn condensate_enthalpy(&self, _t: f64) -> Result<f64, Self::Error> {
            Ok(0.0)
        }
        fn minimum_liquid_temperature_k(&self) -> f64 {
            273.15
        }
    }
    fn parameters() -> CoilParameters {
        CoilParameters {
            air_side_ua_w_per_k: 2000.0,
            liquid_side_ua_w_per_k: 5000.0,
            fin_efficiency: 1.0,
        }
    }
    fn boundary() -> LiquidBoundary {
        LiquidBoundary {
            inlet_temperature_k: 280.15,
            heat_capacity_rate_w_per_k: 4000.0,
        }
    }
    fn close(a: f64, b: f64, tolerance: f64) {
        assert!(
            (a - b).abs() <= tolerance,
            "actual={a:.15e}, expected={b:.15e}, tolerance={tolerance:.3e}"
        );
    }

    #[test]
    fn fully_wet_affine_saturation_matches_transformed_counterflow_closed_form() {
        let result = evaluate(
            &LinearProperties,
            303.15,
            0.014,
            DryAirMassFlow::new(1.0).unwrap(),
            boundary(),
            parameters(),
            CoilSolverOptions::default(),
        )
        .unwrap();
        // Independent epsilon-NTU algebra in the enthalpy coordinate.
        let transformed_ua = 1.0 / (1000.0 / 2000.0 + 2250.0 / 5000.0);
        let cmin = 1.0;
        let cmax = 4000.0 / 2250.0;
        let cr = cmin / cmax;
        let decay = det::exp(-transformed_ua / cmin * (1.0 - cr));
        let effectiveness = (1.0 - decay) / (1.0 - cr * decay);
        let expected_heat = effectiveness * cmin * (65_000.0 - 18_250.0);
        assert_eq!(result.regime, CoilRegime::FullyWet);
        assert!(result.condensate_kg_per_s > 0.0);
        close(result.liquid_heat_gain_w, expected_heat, 2e-4);
        close(result.energy_residual_w, 0.0, 1e-6);
        close(
            result.liquid_outlet_temperature_k,
            280.15 + expected_heat / 4000.0,
            1e-7,
        );
    }

    #[test]
    fn exact_dry_equal_capacity_and_isothermal_limits() {
        let ua = 1.0 / (1.0 / 2000.0 + 1.0 / 5000.0);
        for capacity in [1000.0, f64::INFINITY] {
            let mut liquid = boundary();
            liquid.heat_capacity_rate_w_per_k = capacity;
            let result = evaluate(
                &LinearProperties,
                303.15,
                0.001,
                DryAirMassFlow::new(1.0).unwrap(),
                liquid,
                parameters(),
                CoilSolverOptions::default(),
            )
            .unwrap();
            let expected = if capacity.is_infinite() {
                (1.0 - det::exp(-ua / 1000.0)) * 1000.0 * 23.0
            } else {
                (ua / 1000.0) / (1.0 + ua / 1000.0) * 1000.0 * 23.0
            };
            assert_eq!(result.regime, CoilRegime::Dry);
            close(result.liquid_heat_gain_w, expected, 1e-9);
            close(result.outlet_humidity_ratio, 0.001, 0.0);
        }
    }

    #[test]
    fn bounded_controls_and_early_cancellation_refuse_unfinished_solutions() {
        let flow = DryAirMassFlow::new(1.0).unwrap();
        assert!(matches!(
            evaluate_cancellable(
                &LinearProperties,
                303.15,
                0.014,
                flow,
                boundary(),
                parameters(),
                CoilSolverOptions::default(),
                &mut || true
            ),
            Err(CoilError::Cancelled)
        ));
        let mut options = CoilSolverOptions::default();
        options.max_boundary_iterations = 1;
        assert!(matches!(
            evaluate(
                &LinearProperties,
                303.15,
                0.014,
                flow,
                boundary(),
                parameters(),
                options
            ),
            Err(CoilError::BoundaryDidNotConverge)
        ));
        let mut options = CoilSolverOptions::default();
        options.max_steps_per_trial = 1;
        assert!(matches!(
            evaluate(
                &LinearProperties,
                303.15,
                0.014,
                flow,
                boundary(),
                parameters(),
                options
            ),
            Err(CoilError::IntegrationDidNotConverge)
        ));
        let mut liquid = boundary();
        liquid.inlet_temperature_k = -1.0;
        assert!(matches!(
            evaluate(
                &LinearProperties,
                303.15,
                0.001,
                flow,
                liquid,
                parameters(),
                CoilSolverOptions::default()
            ),
            Err(CoilError::InvalidInput(_))
        ));
        assert!(DryAirMassFlow::new(f64::INFINITY).is_err());
        assert!(DryAirMassFlow::new(-1.0).is_err());
    }

    #[test]
    fn surface_solver_rejects_nonfinite_and_unbracketed_properties_without_accepting_nan() {
        struct BadCondensate(f64);
        impl MoistAirProperties for BadCondensate {
            type Error = core::convert::Infallible;
            fn gas_caloric(&self, t: f64, w: f64) -> Result<GasCaloric, Self::Error> {
                LinearProperties.gas_caloric(t, w)
            }
            fn gas_temperature(&self, h: f64, w: f64) -> Result<f64, Self::Error> {
                LinearProperties.gas_temperature(h, w)
            }
            fn saturated_gas(&self, t: f64) -> Result<Option<SaturatedGas>, Self::Error> {
                LinearProperties.saturated_gas(t)
            }
            fn condensate_enthalpy(&self, _t: f64) -> Result<f64, Self::Error> {
                Ok(self.0)
            }
            fn minimum_liquid_temperature_k(&self) -> f64 {
                273.15
            }
        }
        let flow = DryAirMassFlow::new(1.0).unwrap();
        // NaN condensate enthalpy must refuse with SurfaceDidNotConverge in both finite and infinite uw.
        assert!(matches!(
            evaluate(
                &BadCondensate(f64::NAN),
                303.15,
                0.014,
                flow,
                boundary(),
                parameters(),
                CoilSolverOptions::default(),
            ),
            Err(CoilError::SurfaceDidNotConverge)
        ));
        let mut fixed_surface = parameters();
        fixed_surface.liquid_side_ua_w_per_k = f64::INFINITY;
        assert!(matches!(
            evaluate(
                &BadCondensate(f64::NAN),
                303.15,
                0.014,
                flow,
                boundary(),
                fixed_surface,
                CoilSolverOptions::default(),
            ),
            Err(CoilError::SurfaceDidNotConverge)
        ));
        // Inverted condensate enthalpy (hc > h_vapor -> flo < 0) cannot bracket a surface root.
        assert!(matches!(
            evaluate(
                &BadCondensate(1.0e9),
                303.15,
                0.014,
                flow,
                boundary(),
                parameters(),
                CoilSolverOptions::default(),
            ),
            Err(CoilError::SurfaceDidNotConverge)
        ));
        // Non-finite gas_temperature inside trial evaluation must report InvalidInput, not BulkFogUnsupported.
        struct NanTemp;
        impl MoistAirProperties for NanTemp {
            type Error = core::convert::Infallible;
            fn gas_caloric(&self, t: f64, w: f64) -> Result<GasCaloric, Self::Error> {
                LinearProperties.gas_caloric(t, w)
            }
            fn gas_temperature(&self, _h: f64, _w: f64) -> Result<f64, Self::Error> {
                Ok(f64::NAN)
            }
            fn saturated_gas(&self, t: f64) -> Result<Option<SaturatedGas>, Self::Error> {
                LinearProperties.saturated_gas(t)
            }
            fn condensate_enthalpy(&self, t: f64) -> Result<f64, Self::Error> {
                LinearProperties.condensate_enthalpy(t)
            }
            fn minimum_liquid_temperature_k(&self) -> f64 {
                273.15
            }
        }
        assert!(matches!(
            evaluate(
                &NanTemp,
                303.15,
                0.014,
                flow,
                boundary(),
                parameters(),
                CoilSolverOptions::default(),
            ),
            Err(CoilError::InvalidInput("gas temperature"))
        ));
    }

    #[test]
    fn finite_coolant_convex_saturation_fog_reports_bulk_fog_unsupported() {
        struct ExpSat;
        impl MoistAirProperties for ExpSat {
            type Error = core::convert::Infallible;
            fn gas_caloric(&self, t: f64, w: f64) -> Result<GasCaloric, Self::Error> {
                LinearProperties.gas_caloric(t, w)
            }
            fn gas_temperature(&self, h: f64, w: f64) -> Result<f64, Self::Error> {
                LinearProperties.gas_temperature(h, w)
            }
            fn saturated_gas(&self, t: f64) -> Result<Option<SaturatedGas>, Self::Error> {
                let dt = t - 273.15;
                let w = 0.004 * det::exp(0.07 * dt);
                Ok(Some(SaturatedGas {
                    humidity_ratio: w,
                    enthalpy_j_per_kg_dry_air: 1000.0 * dt + 2_500_000.0 * w,
                }))
            }
            fn condensate_enthalpy(&self, _t: f64) -> Result<f64, Self::Error> {
                Ok(0.0)
            }
            fn minimum_liquid_temperature_k(&self) -> f64 {
                273.15
            }
        }
        let w_sat_35 = 0.004 * det::exp(0.07 * 35.0);
        let liquid = LiquidBoundary {
            inlet_temperature_k: 280.15,
            heat_capacity_rate_w_per_k: 3500.0,
        };
        let params = CoilParameters {
            air_side_ua_w_per_k: 1500.0,
            liquid_side_ua_w_per_k: f64::INFINITY,
            fin_efficiency: 1.0,
        };
        assert!(matches!(
            evaluate(
                &ExpSat,
                308.15,
                0.90 * w_sat_35,
                DryAirMassFlow::new(1.0).unwrap(),
                liquid,
                params,
                CoilSolverOptions::default(),
            ),
            Err(CoilError::BulkFogUnsupported)
        ));
    }

    #[test]
    fn high_ntu_finite_liquid_ua_and_tiny_final_remainder_converge() {
        let mut params = parameters();
        params.air_side_ua_w_per_k = 50_000.0;
        params.liquid_side_ua_w_per_k = 100_000.0;
        let isothermal = LiquidBoundary {
            inlet_temperature_k: 280.15,
            heat_capacity_rate_w_per_k: f64::INFINITY,
        };
        let result = evaluate(
            &LinearProperties,
            303.15,
            0.014,
            DryAirMassFlow::new(1.0).unwrap(),
            isothermal,
            params,
            CoilSolverOptions::default(),
        )
        .unwrap();
        assert_eq!(result.regime, CoilRegime::FullyWet);
        close(result.outlet_temperature_k, 280.15, 1e-6);
        close(result.energy_residual_w, 0.0, 1e-7);
    }
}
