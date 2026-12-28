//! Harmonic current injection, tier H0 (FS-K8a; FE B-W1-HARM-01).
//!
//! A nonlinear load draws its harmonic currents from the network whatever the
//! network does: at each order it is a prescribed current source between its
//! own two terminals, and the network is linear. [`inject_harmonics`] solves
//! that network at every stated order and returns the harmonic current of
//! every element, triplen currents on a shared neutral among them.
//!
//! # Angles
//! A spectrum's angle is measured in its own order's time base, from the
//! fundamental of the voltage across the load's own terminals or from the
//! load's own fundamental current ([`AngleReference`]). With `theta` the
//! computed angle of that reference, the load draws `I_h exp(j (h theta +
//! theta_h))`. For a current reference this is the conversion
//! `theta_h,V = theta_h,I - h phi_1` with `phi_1 = theta_V1 - theta_I1`.
//!
//! An angle without a reference, a missing angle, and any angle of an order
//! that is not a whole number are unknown. With `H_j` the network's transfer
//! gain from source `j` to a current, the largest that current can be over all
//! unknown angles is `|sum_known H_j I_j| + sum_unknown |H_j| |I_j|`, and that
//! is what is reported, as a [`HarmonicQuantity::Bound`]. The plain sum of the
//! injected magnitudes is not a bound (a gain can exceed one) and is never
//! reported.
//!
//! # The network at an order
//! [`element_at_order`] holds every resistance at its stated value and scales
//! reactances: `X h`, or `X / h` for a capacitive one. The caller may supply an
//! element's own value at the frequency instead (a line with its skin effect),
//! and the loss of a branch's conductors where their currents heat each other
//! (a line with the proximity effect, [`inject_harmonics_with_losses`]).
//! Source EMFs are zero there unless a [`BackgroundVoltage`] states them. An
//! induction motor of slip `s` turns at `1 - s` of the fundamental's speed, so
//! its slip against a field of order `h` is `1 - (1 - s) / h`, and
//! `1 + (1 - s) / h` against one turning the other way: the element's own law
//! at that slip.
//!
//! # Domain
//! A prescribed current is a model of a load only while the harmonic voltages
//! stay small and no resonance near an injected order decides the answer.
//! Both are checked on the solved network ([`HarmonicDomain`]), and outside
//! them nothing is reported ([`AcNetError::HarmonicInjectionDomain`]).

use std::collections::{BTreeMap, BTreeSet};

use fs_exec::Cx;
use fs_math::c64::C64;
use fs_math::det;

use crate::solve::{FactoredNetwork, ModelLabels, PREDICATES, factor};
use crate::{
    AcNetError, CoupledUnit, Element, ElementCurrents, ElementKind, IndeterminateReason,
    InductionMotor, NetworkReport, NetworkSpec, StepRegulator,
};

/// The most orders one study may solve.
pub const MAX_HARMONIC_ORDERS: usize = 64;
/// The largest order a spectrum may state.
pub const MAX_HARMONIC_ORDER: f64 = 100.0;
/// The most frequencies [`HarmonicDomain::band_samples`] may ask for.
pub const MAX_BAND_SAMPLES: usize = 65;
/// The harmonic tier of every result here (FE plan §6.10).
pub const HARMONIC_TIER: &str = "H0";
/// What [`inject_harmonics`] does not claim.
pub const HARMONIC_NO_CLAIM: &str = "prescribed harmonic currents on a linear network: the loads do not respond to the harmonic voltages, resistances the caller did not supply at the harmonic frequency are held at their stated values, and a resonance narrower than the spacing of the band samples can be missed";

/// How far a sampled impedance must stand above the lowest one on each side
/// of it to count as a peak; rounding on a flat curve stays far below it.
const PEAK_PROMINENCE: f64 = 1e-6;

const LABELS: ModelLabels = ModelLabels {
    model: "fs-acnet/harmonic-current-injection-h0-v1",
    estimator: "fs-acnet/unit-injection-superposition-v1",
    predicates: &PREDICATES,
};

/// What a spectrum's angles are measured from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AngleReference {
    /// The fundamental of the voltage across the load's own terminals: `V_AB`
    /// for a load between two lines.
    FundamentalVoltage,
    /// The load's own fundamental current.
    FundamentalCurrent,
}

impl AngleReference {
    /// The one spelling requests and reports use.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FundamentalVoltage => "fundamental_voltage",
            Self::FundamentalCurrent => "fundamental_current",
        }
    }
}

/// What a spectrum's magnitudes are stated against.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MagnitudeNormalization {
    /// `I_h / I_1`, with the load's solved fundamental current.
    PerFundamental,
    /// `I_h / I_rms`, with the RMS of the fundamental and every stated order.
    PerTotalRms,
    /// `I_h / I_rated`.
    PerRated {
        /// The rated current, in amperes; finite and positive.
        rated_a: f64,
    },
    /// Amperes RMS.
    AbsoluteAmperes,
}

/// One order of a spectrum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectrumLine {
    /// The order, above 1. One that is not a whole number is an
    /// interharmonic, whose angle is never known.
    pub order: f64,
    /// Its magnitude under the spectrum's normalization.
    pub magnitude: f64,
    /// Its angle, in radians, if stated.
    pub angle_rad: Option<f64>,
}

/// The harmonic currents one load draws.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicSpectrum {
    /// A ZIP load, an impedance or a current source. At every order it is
    /// this spectrum and nothing else.
    pub element: String,
    /// What the angles are measured from; without it they are unknown.
    pub reference: Option<AngleReference>,
    /// What the magnitudes are stated against.
    pub normalization: MagnitudeNormalization,
    /// The orders; none states that the load draws no harmonic current.
    pub lines: Vec<SpectrumLine>,
}

/// A linear load's impedance at harmonic frequencies, from the current it
/// draws at the fundamental.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassiveModel {
    /// `R + j X` in series.
    Series,
    /// `R` and `X` in parallel.
    Parallel,
}

impl PassiveModel {
    /// The model's stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Series => "series",
            Self::Parallel => "parallel",
        }
    }
}

/// A ZIP load that draws no harmonic current of its own.
#[derive(Debug, Clone, PartialEq)]
pub struct PassiveLoad {
    /// The ZIP load.
    pub element: String,
    /// How its fundamental operating point scales with frequency.
    pub model: PassiveModel,
}

/// A harmonic voltage of a source.
#[derive(Debug, Clone, PartialEq)]
pub struct BackgroundVoltage {
    /// The Thevenin or ideal source it is in series with.
    pub element: String,
    /// The order, above 1.
    pub order: f64,
    /// Volts RMS.
    pub volts: f64,
    /// Its angle from the source's fundamental EMF, in radians in its own
    /// order's time base, if known.
    pub angle_rad: Option<f64>,
}

/// Where a prescribed current is accepted as a model of a load.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarmonicDomain {
    /// The largest total harmonic distortion of the voltage across an
    /// injecting load, relative to its fundamental.
    pub thd_v_max: f64,
    /// The largest single harmonic voltage there, relative to the fundamental.
    pub individual_v_max: f64,
    /// Half the width, in orders, of the band around each injected order in
    /// which the impedance the load sees must have no peak.
    pub band_orders: f64,
    /// Frequencies sampled across that band: odd, from 5 to
    /// [`MAX_BAND_SAMPLES`].
    pub band_samples: usize,
    /// The share of nonlinear load above which the report is flagged.
    pub nonlinear_share_screen: Option<f64>,
}

/// What [`inject_harmonics`] is asked for. Every ZIP load and every current
/// source of the network is named in `spectra` or `passive`.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicStudy {
    /// The loads that draw harmonic currents.
    pub spectra: Vec<HarmonicSpectrum>,
    /// The loads that do not.
    pub passive: Vec<PassiveLoad>,
    /// The sources' own harmonic voltages.
    pub background: Vec<BackgroundVoltage>,
    /// The domain check.
    pub domain: HarmonicDomain,
}

/// A harmonic voltage or current, RMS.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HarmonicQuantity {
    /// Every contribution's angle is known.
    Phasor(C64),
    /// The largest magnitude over all unknown angles, taken as independent.
    Bound(f64),
}

impl HarmonicQuantity {
    /// The magnitude, or its bound.
    #[must_use]
    pub fn magnitude(self) -> f64 {
        match self {
            Self::Phasor(z) => z.abs(),
            Self::Bound(m) => m,
        }
    }

    /// Whether this is a bound.
    #[must_use]
    pub const fn is_bound(self) -> bool {
        matches!(self, Self::Bound(_))
    }
}

/// One load's current at one order, from its first terminal to its second.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicInjection {
    /// The load.
    pub element: String,
    /// The current; a bound is its stated magnitude at an unknown angle.
    pub current: HarmonicQuantity,
}

/// One element's currents at one order.
#[derive(Debug, Clone, PartialEq)]
pub enum OrderCurrents {
    /// Into the element at each terminal, in terminal order.
    Computed(Vec<HarmonicQuantity>),
    /// Not determined by the solve, as in [`ElementCurrents`].
    Indeterminate(IndeterminateReason),
}

/// The network at one order.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderReport {
    /// The order.
    pub order: f64,
    /// Its frequency, in hertz.
    pub frequency_hz: f64,
    /// The loads that inject at it, by element id.
    pub injections: Vec<HarmonicInjection>,
    /// Every element's currents, by element id.
    pub elements: Vec<(String, OrderCurrents)>,
    /// The largest KCL mismatch of any unit solve times its source, summed
    /// over the sources, in amperes.
    pub kcl_max_abs: f64,
}

/// One terminal's current over the fundamental and every order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerminalRms {
    /// The fundamental, in amperes.
    pub fundamental_a: f64,
    /// `sqrt(sum_h |I_h|^2)`, in amperes.
    pub rms_a: f64,
    /// Whether some order's term is a bound, which makes this one too.
    pub bound: bool,
}

/// One element over the fundamental and every order.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementRms {
    /// The element.
    pub id: String,
    /// Its terminals, in terminal order; `None` where a current is not
    /// determined.
    pub terminals: Option<Vec<TerminalRms>>,
    /// `sum_h |I_h|^2 R(h)` of each conductor of a series branch, in watts,
    /// or the sum over the orders of the loss that [`LossAt`] gives it. An
    /// upper bound where the currents are bounds.
    /// `None` for any other element, and for a branch with shunt admittance,
    /// or with resistive coupling and no stated losses, where the sum is not
    /// the conductor's loss.
    pub heating_w: Option<Vec<f64>>,
}

/// The voltage across one injecting load.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadVoltage {
    /// The load.
    pub element: String,
    /// Its fundamental voltage, in volts.
    pub fundamental_v: f64,
    /// Each order's voltage.
    pub orders: Vec<(f64, HarmonicQuantity)>,
    /// The total harmonic distortion, relative to the fundamental.
    pub thd_v: f64,
    /// The size of the impedance it sees at each order it injects, in ohms.
    pub driving_point_ohm: Vec<(f64, f64)>,
}

/// What [`inject_harmonics`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicReport {
    /// The network at each order, by order.
    pub orders: Vec<OrderReport>,
    /// Every element's totals, by element id.
    pub totals: Vec<ElementRms>,
    /// The voltage across every injecting load, by element id.
    pub loads: Vec<LoadVoltage>,
    /// `|S|` at the fundamental of the loads that inject over that of every
    /// load the study names; `None` when those draw nothing.
    pub nonlinear_share: Option<f64>,
    /// Whether that share exceeds the study's screen, if it states one.
    pub above_screen: Option<bool>,
    /// [`HARMONIC_NO_CLAIM`].
    pub no_claim: &'static str,
}

/// Why a prescribed current is not accepted as the load's model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HarmonicDomainCause {
    /// The impedance the load sees has a peak within the band.
    DrivingPointPeak {
        /// The injected order.
        order: f64,
        /// The sampled order of the peak.
        peak_order: f64,
        /// The impedance there, in ohms.
        z_ohm: f64,
    },
    /// One harmonic voltage is too large.
    IndividualVoltage {
        /// Its order.
        order: f64,
        /// Relative to the fundamental.
        ratio: f64,
        /// The study's limit.
        limit: f64,
    },
    /// The total harmonic distortion is too large.
    TotalDistortion {
        /// Relative to the fundamental.
        ratio: f64,
        /// The study's limit.
        limit: f64,
    },
}

fn bad(element: Option<&str>, reason: &'static str) -> AcNetError {
    AcNetError::BadHarmonicStudy {
        element: element.map(str::to_string),
        reason,
    }
}

fn polar(magnitude: f64, angle_rad: f64) -> C64 {
    let (sin, cos) = det::sin_cos(angle_rad);
    C64::new(magnitude * cos, magnitude * sin)
}

fn angle(z: C64) -> f64 {
    det::atan2(z.im, z.re)
}

fn whole(order: f64) -> bool {
    order.fract() == 0.0
}

/// Orders name themselves: two are one order only when they are the same number.
fn same(p: f64, q: f64) -> bool {
    p.total_cmp(&q).is_eq()
}

/// A reactance at `order` times its frequency: inductive if positive,
/// capacitive if negative.
fn at_order(z: C64, order: f64) -> C64 {
    let x = if z.im < 0.0 {
        z.im / order
    } else {
        z.im * order
    };
    C64::new(z.re, x)
}

/// `kind` at `order` times its frequency, with no source of its own (module
/// docs).
///
/// # Errors
/// [`AcNetError::Unsupported`] for a series branch with a capacitive
/// conductor or an inductive shunt (its matrix has no one law of frequency),
/// for a ZIP load, whose harmonic model the caller states, and for a
/// current-limited source; [`AcNetError::BadHarmonicStudy`] for an order that
/// is not above 1.
pub fn element_at_order(element: &Element, order: f64) -> Result<ElementKind, AcNetError> {
    let unsupported = |what| {
        Err(AcNetError::Unsupported {
            element: Some(element.id.clone()),
            what,
        })
    };
    if !(order.is_finite() && order > 1.0) {
        return Err(bad(
            Some(&element.id),
            "an order must be finite and above 1",
        ));
    }
    Ok(match &element.kind {
        ElementKind::Impedance { a, b, z } => ElementKind::Impedance {
            a: a.clone(),
            b: b.clone(),
            z: at_order(*z, order),
        },
        ElementKind::Series {
            from,
            to,
            z,
            shunt_half,
        } => {
            // The diagonal decides what the matrix is; a coupling term of
            // either sign scales with it.
            let k = from.len();
            let capacitive =
                |m: &[C64]| (0..k).any(|i| m.get(i * k + i).is_some_and(|z| z.im < 0.0));
            if capacitive(z) || shunt_half.as_deref().is_some_and(capacitive) {
                return unsupported(
                    "a series branch with a capacitive conductor or an inductive shunt at a harmonic",
                );
            }
            let scale = |m: &[C64]| m.iter().map(|z| C64::new(z.re, z.im * order)).collect();
            ElementKind::Series {
                from: from.clone(),
                to: to.clone(),
                z: scale(z),
                shunt_half: shunt_half.as_deref().map(scale),
            }
        }
        ElementKind::TheveninSource { pos, neg, z, .. } => ElementKind::TheveninSource {
            pos: pos.clone(),
            neg: neg.clone(),
            emf: C64::ZERO,
            z: at_order(*z, order),
        },
        ElementKind::IdealSource { pos, neg, .. } => ElementKind::IdealSource {
            pos: pos.clone(),
            neg: neg.clone(),
            emf: C64::ZERO,
        },
        ElementKind::CurrentSource { from, to, .. } => ElementKind::CurrentSource {
            from: from.clone(),
            to: to.clone(),
            current: C64::ZERO,
        },
        ElementKind::IdealConnection { .. } | ElementKind::Switch { .. } => element.kind.clone(),
        ElementKind::CoupledUnit(unit) => ElementKind::CoupledUnit(unit_at(unit, order)),
        ElementKind::InductionMotor(motor) => ElementKind::InductionMotor(InductionMotor {
            lines: motor.lines.clone(),
            stator_ohm: at_order(motor.stator_ohm, order),
            magnetizing_ohm: at_order(motor.magnetizing_ohm, order),
            rotor_ohm: at_order(motor.rotor_ohm, order),
            slip: 1.0 - (1.0 - motor.slip) / order,
        }),
        ElementKind::StepRegulator(regulator) => ElementKind::StepRegulator(StepRegulator {
            z_ohm: at_order(regulator.z_ohm, order),
            ..regulator.clone()
        }),
        ElementKind::ZipLoad { .. } => {
            return unsupported("a ZIP load with no stated harmonic model");
        }
        ElementKind::CurrentLimitedSource { .. } => {
            return unsupported("a current-limited source in a harmonic study");
        }
    })
}

/// Leakage reactance rises with frequency and magnetizing susceptance falls;
/// winding resistance and core-loss conductance are held.
fn unit_at(unit: &CoupledUnit, order: f64) -> CoupledUnit {
    let mut unit = unit.clone();
    for pair in &mut unit.leakage {
        pair.x_pct *= order;
    }
    if let Some(magnetizing) = &mut unit.magnetizing {
        magnetizing.b_pct /= order;
    }
    unit
}

/// A two-terminal load at the fundamental.
struct Site {
    ends: [String; 2],
    voltage: C64,
    current: C64,
}

impl Site {
    fn of(element: &Element, fundamental: &NetworkReport) -> Result<Self, AcNetError> {
        let ends = match &element.kind {
            ElementKind::ZipLoad { a, b, .. } | ElementKind::Impedance { a, b, .. } => [a, b],
            ElementKind::CurrentSource { from, to, .. } => [from, to],
            _ => {
                return Err(bad(
                    Some(&element.id),
                    "is not a zip load, an impedance or a current source",
                ));
            }
        };
        let missing = || bad(Some(&element.id), "is not in the fundamental solution");
        let voltage = |node: &String| {
            let at = fundamental
                .node_voltages
                .binary_search_by(|v| v.node.cmp(node));
            at.map(|i| fundamental.node_voltages[i].voltage)
                .map_err(|_| missing())
        };
        let current = fundamental
            .elements
            .binary_search_by(|e| e.id.cmp(&element.id))
            .ok()
            .and_then(|i| match &fundamental.elements[i].currents {
                ElementCurrents::Computed(c) => c.first().copied(),
                ElementCurrents::Indeterminate(_) => None,
            })
            .ok_or_else(missing)?;
        Ok(Self {
            voltage: voltage(ends[0])? - voltage(ends[1])?,
            current,
            ends: ends.map(String::clone),
        })
    }

    /// The load as an impedance at `order`; a load that draws nothing is an
    /// open switch.
    fn passive(&self, model: PassiveModel, order: f64) -> ElementKind {
        let [a, b] = self.ends.clone();
        if self.current.abs() == 0.0 || self.voltage.abs() == 0.0 {
            return ElementKind::Switch {
                a,
                b,
                closed: false,
            };
        }
        let z = match model {
            PassiveModel::Series => at_order(self.voltage / self.current, order),
            PassiveModel::Parallel => {
                // A negative susceptance is inductive and falls with frequency.
                let y = self.current / self.voltage;
                let b = if y.im < 0.0 {
                    y.im / order
                } else {
                    y.im * order
                };
                C64::new(y.re, b).recip()
            }
        };
        ElementKind::Impedance { a, b, z }
    }
}

/// The current one spectrum line draws, in amperes, and its angle on the
/// network's reference when it is known.
#[derive(Clone, Copy)]
struct Source {
    amplitude: f64,
    angle: Option<f64>,
}

impl Source {
    fn quantity(self) -> HarmonicQuantity {
        match self.angle {
            Some(a) => HarmonicQuantity::Phasor(polar(self.amplitude, a)),
            None => HarmonicQuantity::Bound(self.amplitude),
        }
    }
}

struct Injector {
    element: String,
    site: Site,
    /// By order, ascending.
    lines: Vec<(f64, Source)>,
}

impl Injector {
    fn new(spectrum: &HarmonicSpectrum, site: Site) -> Result<Self, AcNetError> {
        let id = Some(spectrum.element.as_str());
        let mut lines = spectrum.lines.clone();
        lines.sort_by(|p, q| p.order.total_cmp(&q.order));
        for line in &lines {
            check_order(id, line.order)?;
            if !(line.magnitude.is_finite() && line.magnitude >= 0.0) {
                return Err(bad(id, "a magnitude must be finite and not negative"));
            }
            check_angle(id, line.angle_rad)?;
        }
        if lines.windows(2).any(|w| same(w[0].order, w[1].order)) {
            return Err(bad(id, "an order is stated twice"));
        }
        let fundamental = site.current.abs();
        let base = match spectrum.normalization {
            MagnitudeNormalization::AbsoluteAmperes => 1.0,
            MagnitudeNormalization::PerRated { rated_a } => {
                if !(rated_a.is_finite() && rated_a > 0.0) {
                    return Err(bad(id, "the rated current must be finite and positive"));
                }
                rated_a
            }
            MagnitudeNormalization::PerFundamental => fundamental,
            MagnitudeNormalization::PerTotalRms => {
                let share: f64 = lines.iter().map(|l| l.magnitude * l.magnitude).sum();
                if share >= 1.0 {
                    return Err(bad(
                        id,
                        "harmonics per total RMS leave no fundamental: their squares sum to 1 or more",
                    ));
                }
                fundamental / det::sqrt(1.0 - share)
            }
        };
        if !lines.is_empty() {
            let of_current = matches!(
                spectrum.normalization,
                MagnitudeNormalization::PerFundamental | MagnitudeNormalization::PerTotalRms
            ) || spectrum.reference == Some(AngleReference::FundamentalCurrent);
            if of_current && fundamental == 0.0 {
                return Err(bad(
                    id,
                    "draws no fundamental current, which its spectrum is stated against",
                ));
            }
            if site.voltage.abs() == 0.0 {
                return Err(bad(id, "has no fundamental voltage"));
            }
        }
        let reference = spectrum.reference.map(|r| match r {
            AngleReference::FundamentalVoltage => angle(site.voltage),
            AngleReference::FundamentalCurrent => angle(site.current),
        });
        let lines = lines
            .iter()
            .map(|l| {
                let known = reference.filter(|_| whole(l.order)).zip(l.angle_rad);
                let source = Source {
                    amplitude: l.magnitude * base,
                    angle: known.map(|(theta, stated)| l.order * theta + stated),
                };
                (l.order, source)
            })
            .collect();
        Ok(Self {
            element: spectrum.element.clone(),
            site,
            lines,
        })
    }

    fn at(&self, order: f64) -> Option<Source> {
        let line = self.lines.iter().find(|(o, _)| same(*o, order))?;
        Some(line.1)
    }
}

fn check_order(id: Option<&str>, order: f64) -> Result<(), AcNetError> {
    if order == 0.0 {
        return Err(bad(id, "a direct current (order 0) is not tier H0"));
    }
    if !(order > 1.0 && order <= MAX_HARMONIC_ORDER) {
        return Err(bad(id, "an order must be above 1 and at most 100"));
    }
    Ok(())
}

fn check_angle(id: Option<&str>, angle_rad: Option<f64>) -> Result<(), AcNetError> {
    match angle_rad {
        Some(a) if !a.is_finite() => Err(bad(id, "an angle must be finite")),
        _ => Ok(()),
    }
}

fn check_domain(domain: &HarmonicDomain, orders: &[f64]) -> Result<(), AcNetError> {
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if !(positive(domain.thd_v_max) && positive(domain.individual_v_max)) {
        return Err(bad(None, "the voltage limits must be finite and positive"));
    }
    if !(positive(domain.band_orders) && orders.iter().all(|o| o - domain.band_orders > 1.0)) {
        return Err(bad(
            None,
            "band_orders must be positive and leave every band above order 1",
        ));
    }
    if !((5..=MAX_BAND_SAMPLES).contains(&domain.band_samples) && domain.band_samples % 2 == 1) {
        return Err(bad(None, "band_samples must be odd, from 5 to 65"));
    }
    match domain.nonlinear_share_screen {
        Some(s) if !(positive(s) && s <= 1.0) => Err(bad(
            None,
            "nonlinear_share_screen must be above 0 and at most 1",
        )),
        _ => Ok(()),
    }
}

/// An element's value at a frequency in hertz, when the caller has a better
/// one than [`element_at_order`]'s.
pub type ElementAt<'a> = dyn Fn(&Element, f64) -> Result<Option<ElementKind>, AcNetError> + 'a;

/// What the conductors of a series branch lose at a frequency in hertz, when
/// they heat in each other's current: for `k` conductors `k` Hermitian
/// `k x k` forms [ohm] in the branch's RMS currents, row-major, one after
/// the other. `None` leaves a conductor's loss to its own resistance.
pub type LossAt<'a> = dyn Fn(&Element, f64) -> Result<Option<Vec<C64>>, AcNetError> + 'a;

/// A study with its loads and sources resolved against the fundamental.
struct Prepared<'a> {
    spec: &'a NetworkSpec,
    injectors: Vec<Injector>,
    passive: BTreeMap<&'a str, (Site, PassiveModel)>,
    /// `(element, order, source)`, by order.
    background: Vec<(&'a str, f64, Source)>,
    orders: Vec<f64>,
    element_at: &'a ElementAt<'a>,
}

impl<'a> Prepared<'a> {
    fn new(
        spec: &'a NetworkSpec,
        fundamental: &NetworkReport,
        study: &'a HarmonicStudy,
        element_at: &'a ElementAt<'a>,
    ) -> Result<Self, AcNetError> {
        let by_id: BTreeMap<&str, &Element> =
            spec.elements.iter().map(|e| (e.id.as_str(), e)).collect();
        let find = |id: &str| {
            by_id
                .get(id)
                .copied()
                .ok_or_else(|| bad(Some(id), "is not an element of the network"))
        };
        let mut named = BTreeSet::new();
        let mut once = |id: &'a str| {
            if named.insert(id) {
                Ok(())
            } else {
                Err(bad(Some(id), "is named twice"))
            }
        };
        let mut injectors = Vec::with_capacity(study.spectra.len());
        for spectrum in &study.spectra {
            once(&spectrum.element)?;
            let site = Site::of(find(&spectrum.element)?, fundamental)?;
            injectors.push(Injector::new(spectrum, site)?);
        }
        injectors.sort_by(|p, q| p.element.cmp(&q.element));
        let mut passive = BTreeMap::new();
        for load in &study.passive {
            once(&load.element)?;
            let element = find(&load.element)?;
            if !matches!(element.kind, ElementKind::ZipLoad { .. }) {
                return Err(bad(
                    Some(&load.element),
                    "a passive load must be a zip load",
                ));
            }
            let site = Site::of(element, fundamental)?;
            passive.insert(load.element.as_str(), (site, load.model));
        }
        for element in &spec.elements {
            let needs = matches!(
                element.kind,
                ElementKind::ZipLoad { .. } | ElementKind::CurrentSource { .. }
            );
            if needs && !named.contains(element.id.as_str()) {
                return Err(AcNetError::MissingInput {
                    element: element.id.clone(),
                    input: "harmonic_model",
                });
            }
        }
        let background = background(study, &find)?;
        let mut orders: Vec<f64> = injectors
            .iter()
            .flat_map(|i| i.lines.iter().map(|(order, _)| *order))
            .chain(background.iter().map(|(_, order, _)| *order))
            .collect();
        orders.sort_by(f64::total_cmp);
        orders.dedup_by(|p, q| same(*p, *q));
        if orders.is_empty() {
            return Err(bad(None, "states no harmonic order"));
        }
        if orders.len() > MAX_HARMONIC_ORDERS {
            return Err(AcNetError::TooLarge {
                what: "harmonic orders",
                count: orders.len(),
                limit: MAX_HARMONIC_ORDERS,
            });
        }
        check_domain(&study.domain, &orders)?;
        Ok(Self {
            spec,
            injectors,
            passive,
            background,
            orders,
            element_at,
        })
    }

    /// The network at `order`, with every injecting load an idle current
    /// source and every EMF zero.
    fn network(&self, order: f64) -> Result<NetworkSpec, AcNetError> {
        let frequency_hz = self.spec.frequency_hz * order;
        let elements = self
            .spec
            .elements
            .iter()
            .map(|e| {
                let injector = self
                    .injectors
                    .binary_search_by(|i| i.element.as_str().cmp(&e.id));
                let kind = if let Ok(i) = injector {
                    let [from, to] = self.injectors[i].site.ends.clone();
                    ElementKind::CurrentSource {
                        from,
                        to,
                        current: C64::ZERO,
                    }
                } else if let Some((site, model)) = self.passive.get(e.id.as_str()) {
                    site.passive(*model, order)
                } else if let Some(kind) = (self.element_at)(e, frequency_hz)? {
                    kind
                } else {
                    element_at_order(e, order)?
                };
                Ok(Element {
                    id: e.id.clone(),
                    kind,
                })
            })
            .collect::<Result<Vec<_>, AcNetError>>()?;
        Ok(NetworkSpec {
            frequency_hz,
            elements,
            ..self.spec.clone()
        })
    }
}

fn background<'a>(
    study: &'a HarmonicStudy,
    find: &dyn Fn(&str) -> Result<&'a Element, AcNetError>,
) -> Result<Vec<(&'a str, f64, Source)>, AcNetError> {
    let mut out: Vec<(&str, f64, Source)> = Vec::with_capacity(study.background.len());
    for b in &study.background {
        let id = Some(b.element.as_str());
        let emf = match &find(&b.element)?.kind {
            ElementKind::TheveninSource { emf, .. } | ElementKind::IdealSource { emf, .. } => *emf,
            _ => return Err(bad(id, "a background voltage needs a voltage source")),
        };
        check_order(id, b.order)?;
        check_angle(id, b.angle_rad)?;
        if !(b.volts.is_finite() && b.volts >= 0.0) {
            return Err(bad(
                id,
                "a background voltage must be finite and not negative",
            ));
        }
        if out
            .iter()
            .any(|(e, o, _)| *e == b.element && same(*o, b.order))
        {
            return Err(bad(id, "an order is stated twice"));
        }
        let known = b.angle_rad.filter(|_| whole(b.order));
        let angle = known.map(|stated| b.order * angle(emf) + stated);
        let source = Source {
            amplitude: b.volts,
            angle,
        };
        out.push((&b.element, b.order, source));
    }
    out.sort_by(|p, q| p.1.total_cmp(&q.1).then(p.0.cmp(q.0)));
    Ok(out)
}

/// The network's answer to one source of unit size.
struct Response {
    source: Source,
    report: NetworkReport,
}

/// The voltages at the unknown groups when `load` draws 1 A.
fn unit_draw(
    net: &FactoredNetwork,
    load: &Injector,
    cx: &Cx<'_>,
) -> Result<(usize, Vec<C64>), AcNetError> {
    let asm = net.assembled();
    let [a, b] = &load.site.ends;
    // Across an island's boundary nothing would return the current.
    asm.common_mode_refusal(&[a, b])?;
    let site = asm
        .zip_site(&load.element)
        .ok_or_else(|| bad(Some(&load.element), "has no place in the assembled network"))?;
    let mut x = vec![C64::ZERO; asm.unknowns()];
    for (group, amperes) in site.groups.into_iter().zip([-1.0, 1.0]) {
        if let Some(u) = asm.unknown_of(group) {
            x[u] = x[u] + C64::from_re(amperes);
        }
    }
    net.solve_in_place(&mut x, cx)?;
    Ok((site.element, x))
}

/// The voltage across `load` in the solution `x`.
fn across(net: &FactoredNetwork, load: &Injector, x: &[C64]) -> C64 {
    let groups = net.group_voltages(x);
    let at = |node: &str| {
        let group = net.assembled().group_of(node);
        group.map_or(C64::ZERO, |g| groups[g])
    };
    at(&load.site.ends[0]) - at(&load.site.ends[1])
}

/// `|sum_known| + sum_unknown |.|`, or the phasor when nothing is unknown.
fn combine(terms: impl Iterator<Item = (C64, Source)>) -> HarmonicQuantity {
    let (mut known, mut unknown, mut bound) = (C64::ZERO, 0.0, false);
    for (gain, source) in terms {
        match source.angle {
            Some(a) => known = known + gain * polar(source.amplitude, a),
            None if source.amplitude > 0.0 => {
                unknown += gain.abs() * source.amplitude;
                bound = true;
            }
            None => {}
        }
    }
    if bound {
        HarmonicQuantity::Bound(known.abs() + unknown)
    } else {
        HarmonicQuantity::Phasor(known)
    }
}

/// The first peak of a sampled curve: a sample above the lowest one on each
/// side of it by more than [`PEAK_PROMINENCE`].
fn peak(z: &[f64]) -> Option<usize> {
    let lowest = |part: &[f64]| part.iter().copied().fold(f64::INFINITY, f64::min);
    (1..z.len().saturating_sub(1)).find(|&i| {
        let floor = lowest(&z[..i]).max(lowest(&z[i + 1..]));
        z[i] >= z[i - 1] && z[i] >= z[i + 1] && z[i] > floor * (1.0 + PEAK_PROMINENCE)
    })
}

/// The size of the impedance each load that injects at `order` sees there.
/// Refused when it has a peak within the band.
fn driving_points(
    study: &Prepared<'_>,
    domain: &HarmonicDomain,
    order: f64,
    cx: &Cx<'_>,
) -> Result<Vec<(usize, f64)>, AcNetError> {
    let loads: Vec<usize> = (0..study.injectors.len())
        .filter(|&i| study.injectors[i].at(order).is_some())
        .collect();
    if loads.is_empty() {
        return Ok(Vec::new());
    }
    let half = domain.band_samples / 2;
    let sampled: Vec<f64> = (0..domain.band_samples)
        .map(|i| order + domain.band_orders * ((i as f64 - half as f64) / half as f64))
        .collect();
    let mut seen = vec![Vec::with_capacity(sampled.len()); loads.len()];
    for &at in &sampled {
        let net = factor(&study.network(at)?, cx)?;
        for (slot, &i) in seen.iter_mut().zip(&loads) {
            let load = &study.injectors[i];
            let (_, x) = unit_draw(&net, load, cx)?;
            slot.push(across(&net, load, &x).abs());
        }
    }
    let mut out = Vec::with_capacity(loads.len());
    for (z, i) in seen.iter().zip(loads) {
        if let Some(k) = peak(z) {
            return Err(AcNetError::HarmonicInjectionDomain {
                element: study.injectors[i].element.clone(),
                cause: HarmonicDomainCause::DrivingPointPeak {
                    order,
                    peak_order: sampled[k],
                    z_ohm: z[k],
                },
            });
        }
        out.push((i, z[half]));
    }
    Ok(out)
}

/// One solved order.
struct Order {
    report: OrderReport,
    /// Across each injector, in injector order.
    voltages: Vec<HarmonicQuantity>,
    /// What the conductors of each series branch lose.
    losses: BTreeMap<String, Loss>,
}

fn solve_order(
    study: &Prepared<'_>,
    order: f64,
    loss_at: &LossAt<'_>,
    cx: &Cx<'_>,
) -> Result<Order, AcNetError> {
    let network = study.network(order)?;
    let net = factor(&network, cx)?;
    let mut responses = Vec::new();
    let mut injections = Vec::new();
    for load in &study.injectors {
        let Some(source) = load.at(order) else {
            continue;
        };
        let (element, x) = unit_draw(&net, load, cx)?;
        responses.push(Response {
            source,
            report: net.report_at(&x, &[(element, C64::ONE)], &LABELS, cx)?,
        });
        injections.push(HarmonicInjection {
            element: load.element.clone(),
            current: source.quantity(),
        });
    }
    for (id, _, source) in study.background.iter().filter(|(_, o, _)| same(*o, order)) {
        let mut driven = network.clone();
        for e in driven.elements.iter_mut().filter(|e| e.id == *id) {
            if let ElementKind::TheveninSource { emf, .. } | ElementKind::IdealSource { emf, .. } =
                &mut e.kind
            {
                *emf = C64::ONE;
            }
        }
        responses.push(Response {
            source: *source,
            report: crate::solve(&driven, cx)?,
        });
    }
    let voltages = study
        .injectors
        .iter()
        .map(|load| {
            combine(responses.iter().map(|r| {
                let [a, b] = load.site.ends.each_ref().map(|n| voltage(&r.report, n));
                (a - b, r.source)
            }))
        })
        .collect();
    let elements = (0..network.elements.len())
        .map(|i| element_currents(&responses, i))
        .collect();
    Ok(Order {
        report: OrderReport {
            order,
            frequency_hz: network.frequency_hz,
            injections,
            elements,
            kcl_max_abs: responses
                .iter()
                .map(|r| r.report.residuals.kcl_max_abs * r.source.amplitude)
                .sum(),
        },
        voltages,
        losses: losses(&network, loss_at)?,
    })
}

fn voltage(report: &NetworkReport, node: &str) -> C64 {
    let at = report
        .node_voltages
        .binary_search_by(|v| v.node.as_str().cmp(node));
    at.map_or(C64::ZERO, |i| report.node_voltages[i].voltage)
}

/// The `i`-th element by id: every response reports the same elements in the
/// same order.
fn element_currents(responses: &[Response], i: usize) -> (String, OrderCurrents) {
    let id = responses[0].report.elements[i].id.clone();
    let mut gains = Vec::with_capacity(responses.len());
    for r in responses {
        match &r.report.elements[i].currents {
            ElementCurrents::Computed(c) => gains.push((c, r.source)),
            ElementCurrents::Indeterminate(reason) => {
                return (id, OrderCurrents::Indeterminate(*reason));
            }
        }
    }
    let terminals = gains.iter().map(|(c, _)| c.len()).min().unwrap_or(0);
    let currents = (0..terminals)
        .map(|t| combine(gains.iter().map(|(c, source)| (c[t], *source))))
        .collect();
    (id, OrderCurrents::Computed(currents))
}

/// The loss of a series branch's conductors.
enum Loss {
    /// `|I_i|^2 R_i`: each conductor's resistance.
    Own(Vec<f64>),
    /// The forms of [`LossAt`] of so many conductors.
    Coupled(usize, Vec<C64>),
}

/// The watts of each of `k` conductors by [`LossAt`]'s `forms`; the most they
/// can be where an angle is unknown.
fn coupled_loss(k: usize, forms: &[C64], currents: &[HarmonicQuantity]) -> Vec<f64> {
    let known: Option<Vec<C64>> = currents
        .iter()
        .take(k)
        .map(|c| match c {
            HarmonicQuantity::Phasor(z) => Some(*z),
            HarmonicQuantity::Bound(_) => None,
        })
        .collect();
    forms
        .chunks(k * k)
        .map(|form| {
            let term = |(e, z): (usize, &C64)| match &known {
                Some(i) => (i[e / k].conj() * *z * i[e % k]).re,
                None => z.abs() * currents[e / k].magnitude() * currents[e % k].magnitude(),
            };
            form.iter().enumerate().map(term).sum()
        })
        .collect()
}

/// What the conductors of each series branch lose, where its resistances
/// alone or `loss_at` say it.
fn losses(spec: &NetworkSpec, loss_at: &LossAt<'_>) -> Result<BTreeMap<String, Loss>, AcNetError> {
    let mut out = BTreeMap::new();
    for e in &spec.elements {
        if let ElementKind::Series {
            from,
            z,
            shunt_half: None,
            ..
        } = &e.kind
        {
            let k = from.len();
            if let Some(forms) = loss_at(e, spec.frequency_hz)? {
                if forms.len() != k * k * k {
                    return Err(bad(
                        Some(&e.id),
                        "the stated losses are not one form for each conductor",
                    ));
                }
                out.insert(e.id.clone(), Loss::Coupled(k, forms));
                continue;
            }
            let uncoupled = z
                .iter()
                .enumerate()
                .all(|(i, z)| i / k == i % k || z.re == 0.0);
            if uncoupled {
                let diagonal = (0..k).map(|i| z[i * k + i].re).collect();
                out.insert(e.id.clone(), Loss::Own(diagonal));
            }
        }
    }
    Ok(out)
}

fn totals(
    at_fundamental: &BTreeMap<String, Loss>,
    fundamental: &NetworkReport,
    orders: &[Order],
) -> Vec<ElementRms> {
    let total = |i: usize, id: &String| {
        let ElementCurrents::Computed(first) = &fundamental.elements[i].currents else {
            return None;
        };
        let mut terminals: Vec<(f64, f64, bool)> = first
            .iter()
            .map(|c| (c.abs(), c.norm_sq(), false))
            .collect();
        let mut heating = at_fundamental.get(id).map(|loss| match loss {
            Loss::Own(r) => {
                let losses = r.iter().zip(first).map(|(r, c)| r * c.norm_sq());
                losses.collect::<Vec<f64>>()
            }
            Loss::Coupled(k, forms) => {
                let phasors: Vec<_> = first.iter().map(|c| HarmonicQuantity::Phasor(*c)).collect();
                coupled_loss(*k, forms, &phasors)
            }
        });
        for order in orders {
            let OrderCurrents::Computed(currents) = &order.report.elements[i].1 else {
                return None;
            };
            for (t, c) in terminals.iter_mut().zip(currents) {
                let m = c.magnitude();
                t.1 += m * m;
                t.2 |= c.is_bound();
            }
            heating = heating.zip(order.losses.get(id)).map(|(mut w, loss)| {
                match loss {
                    Loss::Own(r) => {
                        for ((w, r), c) in w.iter_mut().zip(r).zip(currents) {
                            let m = c.magnitude();
                            *w += r * m * m;
                        }
                    }
                    Loss::Coupled(k, forms) => {
                        for (w, more) in w.iter_mut().zip(coupled_loss(*k, forms, currents)) {
                            *w += more;
                        }
                    }
                }
                w
            });
        }
        let terminals = terminals
            .into_iter()
            .map(|(fundamental_a, square, bound)| TerminalRms {
                fundamental_a,
                rms_a: det::sqrt(square),
                bound,
            })
            .collect();
        Some((terminals, heating))
    };
    fundamental
        .elements
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let (terminals, heating_w) = total(i, &e.id).unzip();
            ElementRms {
                id: e.id.clone(),
                terminals,
                heating_w: heating_w.flatten(),
            }
        })
        .collect()
}

/// Solve the harmonic currents of `study` on `spec`, whose fundamental steady
/// state is `fundamental` (module docs). `element_at` may give an element's
/// value at a frequency.
///
/// # Errors
/// - [`AcNetError::BadHarmonicStudy`] for a study that cannot be applied as
///   declared;
/// - [`AcNetError::MissingInput`] (`harmonic_model`) for a ZIP load or current
///   source the study does not name;
/// - [`AcNetError::HarmonicInjectionDomain`] when the solved network is outside
///   the study's domain;
/// - [`AcNetError::Unsupported`] for an element with no harmonic model
///   ([`element_at_order`]);
/// - any error of [`factor`] or [`crate::solve`] at an order or a band sample,
///   and any of `element_at`;
/// - [`AcNetError::Cancelled`], polled in every solve.
pub fn inject_harmonics(
    spec: &NetworkSpec,
    fundamental: &NetworkReport,
    study: &HarmonicStudy,
    element_at: &ElementAt<'_>,
    cx: &Cx<'_>,
) -> Result<HarmonicReport, AcNetError> {
    inject_harmonics_with_losses(spec, fundamental, study, element_at, &|_, _| Ok(None), cx)
}

/// [`inject_harmonics`] with the losses of branches whose conductors heat in
/// each other's current, at the fundamental and at every order.
///
/// # Errors
/// Those of [`inject_harmonics`], any of `loss_at`, and
/// [`AcNetError::BadHarmonicStudy`] for losses that are not one form for each
/// conductor.
pub fn inject_harmonics_with_losses(
    spec: &NetworkSpec,
    fundamental: &NetworkReport,
    study: &HarmonicStudy,
    element_at: &ElementAt<'_>,
    loss_at: &LossAt<'_>,
    cx: &Cx<'_>,
) -> Result<HarmonicReport, AcNetError> {
    if fundamental.elements.len() != spec.elements.len() {
        return Err(bad(None, "the fundamental solution is of another network"));
    }
    let prepared = Prepared::new(spec, fundamental, study, element_at)?;
    let mut seen = vec![Vec::new(); prepared.injectors.len()];
    for &order in &prepared.orders {
        for (i, z) in driving_points(&prepared, &study.domain, order, cx)? {
            seen[i].push((order, z));
        }
    }
    let orders = prepared
        .orders
        .iter()
        .map(|&order| solve_order(&prepared, order, loss_at, cx))
        .collect::<Result<Vec<_>, _>>()?;
    let mut loads = Vec::new();
    for (i, driving_point_ohm) in seen.into_iter().enumerate() {
        let load = &prepared.injectors[i];
        if !load.lines.is_empty() {
            loads.push(load_voltage(
                load,
                driving_point_ohm,
                orders.iter().map(|o| (o.report.order, o.voltages[i])),
                &study.domain,
            )?);
        }
    }
    let apparent = |site: &Site| (site.voltage * site.current.conj()).abs();
    let injecting = |i: &&Injector| !i.lines.is_empty();
    let nonlinear: f64 = prepared
        .injectors
        .iter()
        .filter(injecting)
        .map(|i| apparent(&i.site))
        .sum();
    let all: f64 = prepared
        .injectors
        .iter()
        .map(|i| apparent(&i.site))
        .chain(prepared.passive.values().map(|(site, _)| apparent(site)))
        .sum();
    let nonlinear_share = (all > 0.0).then(|| nonlinear / all);
    Ok(HarmonicReport {
        totals: totals(&losses(spec, loss_at)?, fundamental, &orders),
        orders: orders.into_iter().map(|o| o.report).collect(),
        loads,
        nonlinear_share,
        above_screen: nonlinear_share
            .zip(study.domain.nonlinear_share_screen)
            .map(|(share, screen)| share > screen),
        no_claim: HARMONIC_NO_CLAIM,
    })
}

/// The voltage across `load`, or the refusal of the first limit it passes.
fn load_voltage(
    load: &Injector,
    driving_point_ohm: Vec<(f64, f64)>,
    orders: impl Iterator<Item = (f64, HarmonicQuantity)>,
    domain: &HarmonicDomain,
) -> Result<LoadVoltage, AcNetError> {
    let outside = |cause| AcNetError::HarmonicInjectionDomain {
        element: load.element.clone(),
        cause,
    };
    let fundamental_v = load.site.voltage.abs();
    let orders: Vec<(f64, HarmonicQuantity)> = orders.collect();
    let mut square = 0.0;
    for &(order, v) in &orders {
        let ratio = v.magnitude() / fundamental_v;
        if ratio > domain.individual_v_max {
            return Err(outside(HarmonicDomainCause::IndividualVoltage {
                order,
                ratio,
                limit: domain.individual_v_max,
            }));
        }
        square += ratio * ratio;
    }
    let thd_v = det::sqrt(square);
    if thd_v > domain.thd_v_max {
        return Err(outside(HarmonicDomainCause::TotalDistortion {
            ratio: thd_v,
            limit: domain.thd_v_max,
        }));
    }
    Ok(LoadVoltage {
        element: load.element.clone(),
        fundamental_v,
        orders,
        thd_v,
        driving_point_ohm,
    })
}
