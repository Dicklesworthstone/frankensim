//! Stable pressure/volume-flow composition, exp(-i omega t). Incoming/outgoing
//! waves use the SAME positive real reference impedance at connected ports.
//! Exact local wave bases contain only exp(i k L), never exp(-i k L).
//! Reflection recursion and Redheffer composition are separate cross-checks.
//! Condition estimates describe feedback cancellation, not global ABCD growth:
//! a perfectly matched arbitrarily attenuating line must remain admissible.
//!
//! Compact side holes retain the declared independent-opening approximation:
//! each physical chimney has its own self-radiation load. Existing compact
//! bore-junction length corrections do not supply an exterior radiation matrix.
//! For interacting exterior openings, expose their actual mouth planes as
//! network ports and use `network::CoupledTermination` from a shared physical
//! radiation owner. Neither an assumed bell termination nor clipped scalar
//! changes to individual chimneys can replace that coupled boundary problem.
use crate::{
    Duct, DuctError, DuctResponse, LoadSpec, LossModel, OpenHoleFlow, Segment,
    SegmentWave, Termination,
};
use fs_la::eigen_complex::{lu_complex, solve_tridiagonal_complex};
use fs_material::gas::GasState;
use fs_math::{c64::C64, det};
use fs_phs::WallPin;
use crate::WallModel;
use crate::hole_lengths::HoleLengths;

mod excitation;
pub use excitation::TwoPortPower;

pub const MAX_COMPOSITION_BLOCKS: usize = 131_072;
pub const MAX_COMPOSITION_MODES: usize = 32;
pub const DEFAULT_MAX_CONDITION: f64 = 1e12;
/// Explicit legacy numerical envelope, independent of the physical pole guard.
pub const LEGACY_MAX_TRANSFER_CONDITION: f64 = 1e8;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Composition {
    ImpedanceRecursion,
    Scattering,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositionMode {
    LegacyAbcd,
    ImpedanceRecursion,
    Scattering,
    /// The coupled scattering solve with the mutual radiation impedance switched off at THIS frequency: the TMMI-coupled passive solve
    /// returned a negative input resistance there and the independent holes were solved instead (bead frankensim-1xe5t).
    ScatteringIndependentHoles,
}
#[derive(Debug, Clone, Copy)]
pub struct ComposeOptions {
    pub rule: Composition,
    pub maximum_condition: f64,
    pub maximum_blocks: usize,
    /// Preserve the old operation graph only inside its declared envelope.
    pub preserve_well_conditioned_bits: bool,
}
impl Default for ComposeOptions {
    fn default() -> Self {
        Self {
            rule: Composition::ImpedanceRecursion,
            maximum_condition: DEFAULT_MAX_CONDITION,
            maximum_blocks: MAX_COMPOSITION_BLOCKS,
            preserve_well_conditioned_bits: true,
        }
    }
}
fn bad(what: &'static str) -> DuctError {
    DuctError::BadParameter { what }
}
fn finite(z: C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
fn bound(value: f64, limit: f64) -> Result<(), DuctError> {
    if !limit.is_finite() || limit < 1.0 {
        return Err(bad("composition condition bound must be finite and >=1"));
    }
    if !value.is_finite() || value > limit {
        Err(DuctError::Singular)
    } else {
        Ok(())
    }
}
pub(crate) fn feedback(a: C64, b: C64) -> (C64, f64) {
    let product = a * b;
    let d = C64::ONE - product;
    (d, (1.0 + product.abs()) / d.abs())
}
fn poll(cancelled: &mut impl FnMut() -> bool, step: usize) -> Result<(), DuctError> {
    if cancelled() {
        Err(DuctError::Cancelled {
            completed_steps: step,
        })
    } else {
        Ok(())
    }
}
impl ComposeOptions {
    pub(crate) fn validate(self) -> Result<(), DuctError> {
        if !self.maximum_condition.is_finite()
            || self.maximum_condition < 1.0
            || self.maximum_blocks == 0
            || self.maximum_blocks > MAX_COMPOSITION_BLOCKS
        {
            return Err(bad(
                "composition needs finite condition >=1 and declared block cap",
            ));
        }
        Ok(())
    }
}

/// Power-wave scattering, row-major [S11,S12,S21,S22]. Physical p=sqrt(R)(a+b)
/// and inward U=(a-b)/sqrt(R); rightward flow has opposite sign at port 2.
/// A supplied feature owns its passivity/evanescent projection qualification.
#[derive(Debug, Clone, Copy)]
pub struct TwoPort {
    pub scattering: [C64; 4],
    pub reference_impedance: f64,
}
impl TwoPort {
    pub fn new(scattering: [C64; 4], reference_impedance: f64) -> Result<Self, DuctError> {
        if scattering.iter().any(|&v| !finite(v))
            || !reference_impedance.is_finite()
            || reference_impedance <= 0.0
        {
            return Err(bad(
                "finite scattering block and positive real reference impedance required",
            ));
        }
        Ok(Self {
            scattering,
            reference_impedance,
        })
    }
    pub fn through(reference_impedance: f64) -> Result<Self, DuctError> {
        Self::new(
            [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO],
            reference_impedance,
        )
    }
    /// Convert an individually resolved finite local ABCD block. Long wave
    /// spans must use from_wave: no conversion can recover an overflowed ABCD.
    pub fn from_abcd(m: [C64; 4], reference: f64) -> Result<Self, DuctError> {
        Self::through(reference)?;
        if m.iter().any(|&v| !finite(v)) {
            return Err(DuctError::Singular);
        }
        let [a, b, c, d] = [
            m[0],
            m[1].scale(1.0 / reference),
            m[2].scale(reference),
            m[3],
        ];
        let denom = a + b + c + d;
        if !finite(denom) || denom.abs() == 0.0 {
            return Err(DuctError::Singular);
        }
        let det = a * d - b * c;
        Self::new(
            [
                (a + b - c - d) / denom,
                det.scale(2.0) / denom,
                C64::from_re(2.0) / denom,
                (-a + b - c + d) / denom,
            ],
            reference,
        )
    }
    /// Derive S from endpoint analytic wave bases. Backward waves are
    /// referenced at the RIGHT endpoint; no growing exponential is evaluated.
    pub fn from_wave(
        segment: &Segment,
        wave: &SegmentWave,
        reference: f64,
    ) -> Result<Self, DuctError> {
        Self::through(reference)?;
        let (rin, rout, length) = match *segment {
            Segment::Cylinder { radius, length } => (radius, radius, length),
            Segment::Cone {
                inlet_radius,
                outlet_radius,
                length,
            } => (inlet_radius, outlet_radius, length),
            _ => return Err(bad("wave block needs cylinder or spherical cone")),
        };
        segment.validate()?;
        if !finite(wave.wavenumber)
            || wave.wavenumber.im < 0.0
            || !finite(wave.specific_impedance)
            || wave.specific_impedance.abs() == 0.0
            || wave.wavenumber.abs() == 0.0
        {
            return Err(bad(
                "wave block requires finite forward-decaying k and impedance",
            ));
        }
        if (rout - rin).abs() < 1e-12 * rin {
            return Self::uniform_wave(
                wave, core::f64::consts::PI * rin * rin, length, reference,
            );
        }
        let e = crate::exp_i(wave.wavenumber.scale(length));
        let slope = (rout - rin) / length;
        let xl = rin / slope;
        let xr = xl + length;
        let ik = C64::new(0.0, 1.0) * wave.wavenumber;
        let series = (ik * wave.specific_impedance).recip();
        let area_l = core::f64::consts::PI * rin * rin;
        let area_r = core::f64::consts::PI * rout * rout;
        let (ratio, ylp, ylm, yrp, yrm) = (
            xl / xr,
            (ik - C64::from_re(1.0 / xl)).scale(area_l) * series,
            (-ik - C64::from_re(1.0 / xl)).scale(area_l) * series,
            (ik - C64::from_re(1.0 / xr)).scale(area_r) * series,
            (-ik - C64::from_re(1.0 / xr)).scale(area_r) * series,
        );
        let yl = [ylp.scale(reference), ylm.scale(reference)];
        let yr = [yrp.scale(reference), yrm.scale(reference)];
        // Incoming/outgoing power waves from local forward-left/backward-right
        // pressure amplitudes. The common 1/(2 sqrt(R)) cancels in H G^-1.
        let el = e.scale(1.0 / ratio);
        let er = e.scale(ratio);
        let g = [
            C64::ONE + yl[0],
            el * (C64::ONE + yl[1]),
            er * (C64::ONE - yr[0]),
            C64::ONE - yr[1],
        ];
        let h = [
            C64::ONE - yl[0],
            el * (C64::ONE - yl[1]),
            er * (C64::ONE + yr[0]),
            C64::ONE + yr[1],
        ];
        let scale = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !scale.is_finite() || scale == 0.0 {
            return Err(DuctError::Singular);
        }
        let gs = g.map(|v| v.scale(1.0 / scale));
        let hs = h.map(|v| v.scale(1.0 / scale));
        let lu = lu_complex(&gs, 2).map_err(|_| DuctError::Singular)?;
        let mut s = [C64::ZERO; 4];
        for col in 0..2 {
            let mut x = [C64::ZERO; 2];
            x[col] = C64::ONE;
            lu.solve(&mut x);
            for row in 0..2 {
                s[row * 2 + col] = hs[row * 2] * x[0] + hs[row * 2 + 1] * x[1];
            }
        }
        Self::new(s, reference)
    }
    /// Uniform plane-pressure propagation over an actual cross-sectional area.
    /// The wave owner supplies its complete pressure/mean-velocity impedance;
    /// no circular radius, transverse loss law or entrance correction is inferred.
    /// The original bounded cylinder algebra also applies to rectangular and
    /// equivalent-fluid sections, including opaque and short high-impedance lines.
    pub fn from_uniform_wave(
        wave: &SegmentWave,
        area: f64,
        length: f64,
        reference: f64,
    ) -> Result<Self, DuctError> {
        Self::through(reference)?;
        if !area.is_finite() || area <= 0.0 || !length.is_finite() || length <= 0.0
            || !finite(wave.wavenumber) || wave.wavenumber.im < 0.0
            || wave.wavenumber.abs() == 0.0 || !finite(wave.specific_impedance)
            || wave.specific_impedance.abs() == 0.0
        {
            return Err(bad("uniform wave requires positive area/length and finite decaying wave"));
        }
        Self::uniform_wave(wave, area, length, reference)
    }
    /// Exact homogeneous response without a nearly singular wave
    /// basis or heap allocation. With e=exp(i k L), the common denominator is
    /// 4 Z R + (Z-R)^2 (1-e^2). Keeping both terms separately retains finite
    /// series loading when kL and R/Z tend to zero together (the Poiseuille
    /// limit, or a short high-impedance neck). No growing exponential occurs.
    fn uniform_wave(
        wave: &SegmentWave,
        area: f64,
        length: f64,
        reference: f64,
    ) -> Result<Self, DuctError> {
        // Preserve the supplied constitutive pressure/velocity relation and
        // the actual geometry, as the endpoint wave bases do.
        let impedance = wave.specific_impedance / C64::from_re(area);
        let scale = impedance.re.abs().max(impedance.im.abs()).max(reference);
        if !finite(impedance) || !scale.is_finite() || !area.is_finite() || area <= 0.0 {
            return Err(DuctError::Singular);
        }
        let z = C64::new(impedance.re / scale, impedance.im / scale);
        let r = reference / scale;
        let phase = wave.wavenumber.scale(length);
        if !finite(phase) {
            return Err(DuctError::Singular);
        }
        let sin_phase = det::sin(phase.re);
        let cos_phase = det::cos(phase.re);
        let decay = det::exp(-phase.im);
        let e = C64::new(cos_phase, sin_phase).scale(decay);
        let decay_squared = decay * decay;
        // 1-exp(2 i kL): expm1 retains weak attenuation and the half-angle
        // identity retains the real phase term when cos(2 Re kL) rounds to 1.
        let difference = C64::new(
            -det::expm1(-2.0 * phase.im) + 2.0 * decay_squared * sin_phase * sin_phase,
            -2.0 * decay_squared * sin_phase * cos_phase,
        );
        let mismatch = z - C64::from_re(r);
        let transmission_numerator = z.scale(4.0 * r);
        let denominator = transmission_numerator + mismatch * mismatch * difference;
        if denominator == C64::ZERO || !finite(denominator) {
            return Err(DuctError::Singular);
        }
        let reflected = mismatch * (z + C64::from_re(r)) * difference / denominator;
        let transmitted = transmission_numerator * e / denominator;
        Self::new([reflected, transmitted, transmitted, reflected], reference)
    }
    /// Connect self's right port to right's left port. Solving their two
    /// internal wave equations gives denominator 1-self.S22*right.S11.
    pub fn star(self, right: Self, maximum_condition: f64) -> Result<(Self, f64), DuctError> {
        if self.reference_impedance != right.reference_impedance {
            return Err(bad("connected scattering references differ"));
        }
        let a = self.scattering;
        let b = right.scattering;
        let (d, condition) = feedback(a[3], b[0]);
        bound(condition, maximum_condition)?;
        let s = [
            a[0] + a[1] * b[0] * (a[2] / d),
            a[1] * (b[1] / d),
            b[2] * (a[2] / d),
            b[3] + b[2] * a[3] * (b[1] / d),
        ];
        Ok((Self::new(s, self.reference_impedance)?, condition))
    }
    /// ABCD export only where representable. Network assembly should use
    /// admittance(), which remains finite for an opaque/strongly damped line.
    pub fn abcd(self) -> Result<[C64; 4], DuctError> {
        let [a, b, c, d] = self.scattering;
        let denom = c.scale(2.0);
        let one = C64::ONE;
        let m = [
            ((one + a) * (one - d) + b * c) / denom,
            (((one + a) * (one + d) - b * c) / denom).scale(self.reference_impedance),
            (((one - a) * (one - d) - b * c) / denom).scale(1.0 / self.reference_impedance),
            ((one - a) * (one + d) + b * c) / denom,
        ];
        if m.iter().any(|&v| !finite(v)) {
            Err(DuctError::Singular)
        } else {
            Ok(m)
        }
    }
    pub fn admittance(self, maximum_condition: f64) -> Result<([C64; 4], f64), DuctError> {
        let s = self.scattering;
        let plus = [C64::ONE + s[0], s[1], s[2], C64::ONE + s[3]];
        let (inv, condition) = inverse(&plus, 2, maximum_condition, &mut || false)?;
        let minus = [C64::ONE - s[0], -s[1], -s[2], C64::ONE - s[3]];
        let y = crate::mul2(minus, [inv[0], inv[1], inv[2], inv[3]])
            .map(|v| v.scale(1.0 / self.reference_impedance));
        Ok((y, condition))
    }
}

#[derive(Debug, Clone)]
pub struct ChainResult {
    pub z_in: C64,
    pub u_out_over_u_in: C64,
    pub p_out_over_u_in: C64,
    pub condition_estimate: f64,
    pub scattering: TwoPort,
    /// None when the ABCD-growth indicator cannot be represented. The
    /// terminated physical problem may still be perfectly well-conditioned.
    pub transfer_condition_estimate: Option<f64>,
}
// Log magnitude avoids underflow followed by a later resonant gain. Phases
// are fixed-order products of unit complex numbers; only final output rounds
// to zero below the representable range. No exponential of +alpha*L occurs.
#[derive(Clone, Copy)]
struct Product {
    log_abs: f64,
    phase: C64,
    zero: bool,
}
impl Product {
    fn new() -> Self {
        Self {
            log_abs: 0.0,
            phase: C64::ONE,
            zero: false,
        }
    }
    fn multiply(&mut self, value: C64) -> Result<(), DuctError> {
        let magnitude = value.abs();
        if !magnitude.is_finite() {
            return Err(DuctError::Singular);
        }
        if magnitude == 0.0 {
            self.zero = true;
            return Ok(());
        }
        self.log_abs += det::ln(magnitude);
        self.phase = self.phase * value.scale(1.0 / magnitude);
        self.phase = self.phase.scale(1.0 / self.phase.abs());
        Ok(())
    }
    fn value(self) -> Result<C64, DuctError> {
        let value = if self.zero {
            C64::ZERO
        } else {
            self.phase.scale(det::exp(self.log_abs))
        };
        if finite(value) {
            Ok(value)
        } else {
            Err(DuctError::Singular)
        }
    }
}
/// Load is p/U in Pa*s/m^3; None is a rigid cap. Returning the pressure ratio
/// of a rigid cap is physically meaningful here (the legacy DuctResponse uses
/// zero as its historical closed-mouth radiation sentinel).
pub fn compose_chain(
    blocks: &[TwoPort],
    load: Option<C64>,
    options: ComposeOptions,
) -> Result<ChainResult, DuctError> {
    compose_chain_controlled(blocks, load, options, &mut || false)
}
pub fn compose_chain_controlled(
    blocks: &[TwoPort],
    load: Option<C64>,
    options: ComposeOptions,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ChainResult, DuctError> {
    let (total, condition) = compose_scattering(blocks, options, &mut *cancelled)?;
    let reference = total.reference_impedance;
    let r_load = match load_reflection(load, reference)? {
        LoadReflection::Finite(r) => r,
        LoadReflection::Pole {
            numerator,
            denominator,
        } => return finish_projective(total, condition, numerator, denominator, options),
    };
    finish_chain(
        blocks, options, cancelled, total, condition, r_load, reference,
    )
}

enum LoadReflection {
    Finite(C64),
    Pole { numerator: C64, denominator: C64 },
}
fn load_reflection(load: Option<C64>, reference: f64) -> Result<LoadReflection, DuctError> {
    let r_load = match load {
        None => C64::ONE,
        Some(z) if finite(z) => {
            let scale = z.re.abs().max(z.im.abs()).max(reference);
            let z = z.scale(1.0 / scale);
            let r = C64::from_re(reference / scale);
            let numerator = z - r;
            let denominator = z + r;
            if denominator == C64::ZERO {
                return Ok(LoadReflection::Pole {
                    numerator,
                    denominator,
                });
            }
            numerator / denominator
        }
        _ => return Err(bad("nonfinite composition load")),
    };
    if !finite(r_load) {
        return Err(DuctError::Singular);
    }
    Ok(LoadReflection::Finite(r_load))
}

/// Terminated input reflection of a chain, referenced to the chain's positive
/// real reference impedance. A lossless resonance drives `|1-r|` to zero, so
/// `Z = R(1+r)/(1-r)` is unrepresentable there while `r` stays finite and
/// exact (DEF-01). This result never forms Z; its feedback refusals are those
/// of [`compose_chain`], without the input-impedance conversion bound.
#[derive(Debug, Clone, Copy)]
pub struct InputReflection {
    pub reflection: C64,
    pub reference_impedance: f64,
    pub condition_estimate: f64,
}
impl InputReflection {
    /// The same inlet wave referenced to another positive real impedance,
    /// through homogeneous `[R(1+r), Zc(1-r)]` coordinates: Z is never formed.
    /// Refuses where that ratio cancels (an active `Z = -Zc`).
    pub fn referenced_to(&self, impedance: f64) -> Result<C64, DuctError> {
        if !impedance.is_finite() || impedance <= 0.0 {
            return Err(bad("reflection reference must be finite and positive"));
        }
        let a = (C64::ONE + self.reflection).scale(self.reference_impedance);
        let b = (C64::ONE - self.reflection).scale(impedance);
        let denominator = a + b;
        bound(
            (a.abs() + b.abs()) / denominator.abs(),
            DEFAULT_MAX_CONDITION,
        )?;
        let r = (a - b) / denominator;
        if finite(r) {
            Ok(r)
        } else {
            Err(DuctError::Singular)
        }
    }
}
/// [`compose_chain`]'s input reflection without the impedance conversion.
/// An active load at the reflection-coordinate pole `Z_L = -R` refuses.
pub fn compose_chain_reflection(
    blocks: &[TwoPort],
    load: Option<C64>,
    options: ComposeOptions,
) -> Result<InputReflection, DuctError> {
    compose_chain_reflection_controlled(blocks, load, options, || false)
}

/// Cancellable direct reflection, using the same terminated scattering
/// recursion and admission as [`compose_chain_reflection`]. Cancellation is
/// observed during both forward composition and the load-to-input sweep.
/// No impedance or imposed-input-flow normalization is formed: an input
/// pressure antinode remains a finite reflected wave.
pub fn compose_chain_reflection_controlled(
    blocks: &[TwoPort],
    load: Option<C64>,
    options: ComposeOptions,
    mut cancelled: impl FnMut() -> bool,
) -> Result<InputReflection, DuctError> {
    let (total, condition) = compose_scattering(blocks, options, &mut cancelled)?;
    let reference = total.reference_impedance;
    let LoadReflection::Finite(r_load) = load_reflection(load, reference)? else {
        return Err(DuctError::Singular);
    };
    let (reflection, _, condition) =
        terminated_reflection(blocks, options, &mut cancelled, total, condition, r_load)?;
    if !finite(reflection) {
        return Err(DuctError::Singular);
    }
    Ok(InputReflection {
        reflection,
        reference_impedance: reference,
        condition_estimate: condition,
    })
}
/// The chain and analytic load of [`crate::input_impedance_wall`], returning
/// the input reflection instead of Z. Use it where Z itself refuses at a
/// lossless pole; elsewhere both describe the same wave.
pub fn input_reflection_wall(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    termination: Termination,
    wall: Option<&WallPin>,
) -> Result<InputReflection, DuctError> {
    input_reflection_with_wall(duct, state, omega, loss, termination, WallModel::from_pin(wall))
}

/// Direct stable reflection with the complete local material-wall response.
pub fn input_reflection_with_wall(
    duct: &Duct, state: &GasState, omega: f64, loss: LossModel,
    termination: Termination, wall: WallModel<'_>,
) -> Result<InputReflection, DuctError> {
    let options = ComposeOptions::default();
    let chain = duct_chain_with_wall(duct, state, omega, loss, wall, options, true, || false)?;
    let radius = duct
        .segments
        .last()
        .ok_or(DuctError::EmptyDuct)?
        .outlet_radius();
    let (z_load, _) = crate::termination_impedance(termination, state, radius, omega)?;
    compose_chain_reflection(&chain.blocks, z_load, options)
}

/// Stable reflection for an explicitly supplied finite mouth impedance.
/// Uses the same local propagation and conditioning as the analytic-load path;
/// a pressure/flow impedance pole need not become a reflection-coordinate pole.
pub fn input_reflection_load_with_wall(
    duct: &Duct, state: &GasState, omega: f64, loss: LossModel,
    load: C64, wall: WallModel<'_>,
) -> Result<InputReflection, DuctError> {
    if !finite(load) { return Err(bad("finite mouth impedance required")); }
    let options = ComposeOptions::default();
    let chain = duct_chain_with_wall(duct, state, omega, loss, wall, options, true, || false)?;
    compose_chain_reflection(&chain.blocks, Some(load), options)
}

// A finite load Z=-R is a reflection-coordinate pole, not necessarily a
// physical pole. Contract its homogeneous [Z-R,Z+R] data directly instead of
// manufacturing an infinity or refusing a valid active algebraic probe.
fn finish_projective(
    total: TwoPort,
    prior: f64,
    n: C64,
    d: C64,
    options: ComposeOptions,
) -> Result<ChainResult, DuctError> {
    let [a, b, c, f] = total.scattering;
    let one = C64::ONE;
    let terms = [(one - a) * d, -(one - a) * f * n, -b * c * n];
    let denominator = terms[0] + terms[1] + terms[2];
    let condition = prior.max(terms.iter().map(|v| v.abs()).sum::<f64>() / denominator.abs());
    bound(condition, options.maximum_condition)?;
    let z = (((one + a) * d + (b * c - (one + a) * f) * n) / denominator)
        .scale(total.reference_impedance);
    let u = c * ((d - n) / denominator);
    let p = (c * ((d + n) / denominator)).scale(total.reference_impedance);
    if [z, u, p].iter().any(|&v| !finite(v)) {
        return Err(DuctError::Singular);
    }
    let indicator = 4.0 / c.norm_sq();
    Ok(ChainResult {
        z_in: z,
        u_out_over_u_in: u,
        p_out_over_u_in: p,
        condition_estimate: condition,
        scattering: total,
        transfer_condition_estimate: indicator.is_finite().then_some(indicator),
    })
}

/// Unloaded two-port composition, suitable for graph/feature stamping without
/// reconstructing ABCD from opposite signed impedance probes.
pub fn compose_scattering(
    blocks: &[TwoPort],
    options: ComposeOptions,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(TwoPort, f64), DuctError> {
    options.validate()?;
    if blocks.is_empty() {
        return Err(DuctError::EmptyDuct);
    }
    if blocks.len() > options.maximum_blocks {
        return Err(bad("composition block work cap exceeded"));
    }
    let reference = blocks[0].reference_impedance;
    let mut total = TwoPort::through(reference)?;
    let mut condition = 1.0_f64;
    for (i, &b) in blocks.iter().enumerate() {
        poll(cancelled, i)?;
        TwoPort::new(b.scattering, b.reference_impedance)?;
        let (s, c) = total.star(b, options.maximum_condition)?;
        total = s;
        condition = condition.max(c);
    }
    Ok((total, condition))
}
fn finish_chain(
    blocks: &[TwoPort],
    options: ComposeOptions,
    cancelled: &mut impl FnMut() -> bool,
    total: TwoPort,
    condition: f64,
    r_load: C64,
    reference: f64,
) -> Result<ChainResult, DuctError> {
    let (r_in, transfer, mut condition) =
        terminated_reflection(blocks, options, cancelled, total, condition, r_load)?;
    let denom = C64::ONE - r_in;
    condition = condition.max((1.0 + r_in.abs()) / denom.abs());
    bound(condition, options.maximum_condition)?;
    let z_in = ((C64::ONE + r_in) / denom).scale(reference);
    let u_out_over_u_in = transfer * ((C64::ONE - r_load) / denom);
    let p_out_over_u_in = (transfer * ((C64::ONE + r_load) / denom)).scale(reference);
    if [z_in, u_out_over_u_in, p_out_over_u_in]
        .iter()
        .any(|&v| !finite(v))
    {
        return Err(DuctError::Singular);
    }
    let transmission = total.scattering[2].abs();
    let indicator = 4.0 / (transmission * transmission);
    let transfer_condition_estimate = indicator.is_finite().then_some(indicator);
    Ok(ChainResult {
        z_in,
        u_out_over_u_in,
        p_out_over_u_in,
        condition_estimate: condition,
        scattering: total,
        transfer_condition_estimate,
    })
}
/// Inlet reflection and load-to-inlet wave transfer with every feedback
/// condition bounded; no impedance has been formed yet.
fn terminated_reflection(
    blocks: &[TwoPort],
    options: ComposeOptions,
    cancelled: &mut impl FnMut() -> bool,
    total: TwoPort,
    mut condition: f64,
    r_load: C64,
) -> Result<(C64, C64, f64), DuctError> {
    let (r_in, transfer) = match options.rule {
        Composition::Scattering => {
            let s = total.scattering;
            let (d, c) = feedback(s[3], r_load);
            condition = condition.max(c);
            bound(condition, options.maximum_condition)?;
            (s[0] + s[1] * r_load * (s[2] / d), s[2] / d)
        }
        Composition::ImpedanceRecursion => {
            let mut r = r_load;
            let mut product = Product::new();
            for (i, block) in blocks.iter().enumerate().rev() {
                poll(cancelled, i)?;
                let s = block.scattering;
                let (d, c) = feedback(s[3], r);
                condition = condition.max(c);
                bound(condition, options.maximum_condition)?;
                let t = s[2] / d;
                product.multiply(t)?;
                r = s[0] + s[1] * r * t;
            }
            (r, product.value()?)
        }
    };
    Ok((r_in, transfer, condition))
}

/// Shared modal propagation: the existing exact multiplication order is kept.
pub fn propagate_reflection(r: &mut [C64], propagators: &[C64]) -> Result<(), DuctError> {
    let n = propagators.len();
    if n == 0
        || n > MAX_COMPOSITION_MODES
        || r.len() != n * n
        || propagators
            .iter()
            .any(|&v| !finite(v) || v.abs() > 1.0 + 8.0 * f64::EPSILON)
        || r.iter().any(|&v| !finite(v))
    {
        return Err(bad("bounded modal propagation shape/decay admission"));
    }
    for i in 0..n {
        for j in 0..n {
            r[i * n + j] = propagators[i] * r[i * n + j] * propagators[j];
        }
    }
    Ok(())
}

fn mul(a: &[C64], b: &[C64], n: usize) -> Vec<C64> {
    let mut out = vec![C64::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                out[i * n + j] = out[i * n + j] + a[i * n + k] * b[k * n + j];
            }
        }
    }
    out
}
fn inverse(
    a: &[C64],
    n: usize,
    limit: f64,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Vec<C64>, f64), DuctError> {
    let norm = |m: &[C64]| {
        m.chunks_exact(n)
            .map(|r| r.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max)
    };
    let lu =
        fs_la::eigen_complex::lu_complex_with_cancel(a, n, &mut *cancelled).map_err(
            |e| match e {
                fs_la::eigen_complex::LuComplexError::Cancelled => {
                    DuctError::Cancelled { completed_steps: 0 }
                }
                _ => DuctError::Singular,
            },
        )?;
    let mut out = vec![C64::ZERO; n * n];
    for col in 0..n {
        poll(cancelled, col)?;
        let mut b = vec![C64::ZERO; n];
        b[col] = C64::ONE;
        lu.solve_with_cancel(&mut b, &mut *cancelled)
            .map_err(|e| match e {
                fs_la::eigen_complex::LuComplexError::Cancelled => DuctError::Cancelled {
                    completed_steps: col,
                },
                _ => DuctError::Singular,
            })?;
        for row in 0..n {
            out[row * n + col] = b[row];
        }
    }
    let c = norm(a) * norm(&out);
    bound(c, limit)?;
    Ok((out, c))
}
/// Generic equal-mode Redheffer product for feature/multimodal owners. Each
/// input is row-major 2n x 2n, all connected power-wave references must match.
/// No passivity or modal-truncation certificate is inferred from supplied S.
pub fn redheffer_star(
    left: &[C64],
    right: &[C64],
    n: usize,
    maximum_condition: f64,
    mut cancelled: impl FnMut() -> bool,
) -> Result<(Vec<C64>, f64), DuctError> {
    if n == 0
        || n > MAX_COMPOSITION_MODES
        || left.len() != 4 * n * n
        || right.len() != 4 * n * n
        || left.iter().chain(right).any(|&v| !finite(v))
        || !maximum_condition.is_finite()
        || maximum_condition < 1.0
    {
        return Err(bad("Redheffer product shape/mode/condition cap"));
    }
    let block = |m: &[C64], row: usize, col: usize| -> Vec<C64> {
        (0..n)
            .flat_map(|i| (0..n).map(move |j| m[(row * n + i) * 2 * n + col * n + j]))
            .collect()
    };
    let a = core::array::from_fn::<_, 4, _>(|i| block(left, i / 2, i % 2));
    let b = core::array::from_fn::<_, 4, _>(|i| block(right, i / 2, i % 2));
    let mut feedback = mul(&b[0], &a[3], n);
    let cancellation_scale = 1.0
        + feedback
            .chunks_exact(n)
            .map(|row| row.iter().map(|z| z.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);
    for v in &mut feedback {
        *v = -*v;
    }
    for i in 0..n {
        feedback[i * n + i] = feedback[i * n + i] + C64::ONE;
    }
    let (inv, matrix_condition) = inverse(&feedback, n, maximum_condition, &mut cancelled)?;
    let condition = matrix_condition.max(
        cancellation_scale
            * inv
                .chunks_exact(n)
                .map(|row| row.iter().map(|z| z.abs()).sum::<f64>())
                .fold(0.0_f64, f64::max),
    );
    bound(condition, maximum_condition)?;
    let x = mul(&inv, &mul(&b[0], &a[2], n), n);
    let y = mul(&inv, &b[1], n);
    let mut s11 = mul(&a[1], &x, n);
    for i in 0..n * n {
        s11[i] = s11[i] + a[0][i];
    }
    let s12 = mul(&a[1], &y, n);
    let mut mid = mul(&a[3], &x, n);
    for i in 0..n * n {
        mid[i] = mid[i] + a[2][i];
    }
    let s21 = mul(&b[2], &mid, n);
    let mut s22 = mul(&b[2], &mul(&a[3], &y, n), n);
    for i in 0..n * n {
        s22[i] = s22[i] + b[3][i];
    }
    let blocks = [s11, s12, s21, s22];
    let mut out = vec![C64::ZERO; 4 * n * n];
    for i in 0..2 * n {
        poll(&mut cancelled, i)?;
        for j in 0..2 * n {
            out[i * 2 * n + j] = blocks[(i / n) * 2 + j / n][(i % n) * n + j % n];
        }
    }
    if out.iter().any(|&v| !finite(v)) {
        return Err(DuctError::Singular);
    }
    Ok((out, condition))
}

/// Exact owner-derived blocks, retaining the supplied cone/profile resolution.
pub struct PreparedChain {
    pub blocks: Vec<TwoPort>,
    pub reference_impedance: f64,
    pub min_shear_number: f64,
}

/// Incident pressure waves at each block's left/right port, divided by
/// `reference_impedance * U_in`. Local side branches can recover their work
/// and mouth flow without dividing by a pressure node or a branch impedance.
/// The original feedback bounds and logarithmic transmission product apply.
pub(crate) fn incident_waves_controlled(
    chain: &PreparedChain,
    load: Option<C64>,
    options: ComposeOptions,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<[C64; 2]>, DuctError> {
    options.validate()?;
    let n = chain.blocks.len();
    if n == 0 || n > options.maximum_blocks {
        return Err(bad("incident-wave reconstruction needs an admitted nonempty chain"));
    }
    let reference = chain.reference_impedance;
    let LoadReflection::Finite(mut reflection) = load_reflection(load, reference)? else {
        return Err(DuctError::Singular);
    };
    let mut after = vec![C64::ZERO; n];
    let mut transmission = vec![C64::ZERO; n];
    let mut condition = 1.0_f64;
    for (i, block) in chain.blocks.iter().enumerate().rev() {
        poll(cancelled, n - i - 1)?;
        if block.reference_impedance != reference {
            return Err(bad("incident-wave ports must share the chain reference"));
        }
        after[i] = reflection;
        let s = block.scattering;
        let (d, c) = feedback(s[3], reflection);
        condition = condition.max(c);
        bound(condition, options.maximum_condition)?;
        transmission[i] = s[2] / d;
        reflection = s[0] + s[1] * reflection * transmission[i];
    }
    let inlet = C64::ONE - reflection;
    bound((1.0 + reflection.abs()) / inlet.abs(), options.maximum_condition)?;
    let mut prefix = Product::new();
    let mut result = Vec::with_capacity(n);
    for i in 0..n {
        poll(cancelled, i)?;
        let left = prefix.value()? / inlet;
        prefix.multiply(transmission[i])?;
        let right = prefix.value()? * after[i] / inlet;
        if !finite(left) || !finite(right) {
            return Err(DuctError::Singular);
        }
        result.push([left, right]);
    }
    Ok(result)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PreparedOpenHole {
    pub block_index: usize,
    pub axial_position_m: f64,
    pub effective_radius_m: f64,
    pub chimney_length_m: f64,
    pub sigma: f64,
    pub half_series_impedance: C64,
    pub open_chimney_impedance: C64,
    // [p, Z0_port U] for the sealed fraction at the bore junction.
    pub closed_return_coordinates: [C64; 2],
    pub chimney_u_mouth_over_u_in: C64,
    pub shunt_port_reference_pa_s_m3: f64,
    pub orifice_quadratic_coeff_pa_s2_m6: f64,
}

/// Homogeneous sealed-chimney pressure and reference-scaled volume flow.
/// Only the forward-decaying wave is needed; expm1 and sin/cos retain both
/// the low-frequency compliance and the exact pressure/flow-node limits.
#[allow(clippy::too_many_arguments)]
fn closed_chimney_coordinates(
    state: &GasState,
    radius: f64,
    length: f64,
    omega: f64,
    loss: LossModel,
    wall: WallModel<'_>,
    reference: f64,
) -> Result<[C64; 2], DuctError> {
    let chimney_loss = if loss == LossModel::WideTube { LossModel::Bessel } else { loss };
    let wave = wall.apply(
        crate::segment_wave(state, radius, omega, chimney_loss)?,
        radius, omega, 1.0,
    )?;
    let phase = wave.wavenumber.scale(length);
    if !finite(phase) || phase.im < 0.0 {
        return Err(bad("chimney phase must be finite and forward-decaying"));
    }
    let decay = det::exp(-2.0 * phase.im);
    let lost = -det::expm1(-2.0 * phase.im);
    let (s, c) = det::sin_cos(phase.re);
    let plus = C64::new(lost + 2.0 * decay * c * c, 2.0 * decay * s * c);
    let minus = C64::new(lost + 2.0 * decay * s * s, -2.0 * decay * s * c);
    Ok([plus, (C64::from_re(reference) / wave.characteristic_impedance) * minus])
}

/// Embed a finite chimney through homogeneous pressure/flow coordinates.
/// A sealed branch's impedance pole is zero shunt flow, and its pressure
/// node is a perfectly reflecting shunt. Neither requires finite Z or Y.
/// The open part of a vent retains the original independently radiating
/// chimney, with its admittance weighted exactly once.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tone_hole_scattering(
    geometry: &Segment,
    state: &GasState,
    exterior: &GasState,
    omega: f64,
    loss: LossModel,
    wall: WallModel<'_>,
    reference: f64,
    extra_series_m: f64,
    lengths: HoleLengths,
    maximum_condition: f64,
) -> Result<TwoPort, DuctError> {
    let Segment::ToneHole {
        hole_radius, chimney_height, bore_radius, state: hs,
    } = *geometry else {
        return Err(bad("chimney scattering requires a tone-hole segment"));
    };
    geometry.validate()?;
    let sigma = crate::hole_sigma(hs);
    // p = n X, reference * U = d X; each vent fraction weights flow once.
    let (n, mut d) = if sigma < 1.0 {
        let sealed = chimney_height + lengths.sealed_extra_m(hole_radius, bore_radius);
        let [p, u] = closed_chimney_coordinates(
            state, hole_radius, sealed, omega, loss, wall, reference,
        )?;
        (p, u.scale(1.0 - sigma))
    } else {
        (C64::ONE, C64::ZERO)
    };
    if sigma > 0.0 {
        let inner = lengths.open_extra_m(
            hole_radius, chimney_height, bore_radius, omega / state.sound_speed);
        let open = crate::chimney_line_impedance_with_wall(
            state, exterior, hole_radius, chimney_height + inner, omega,
            loss, Termination::FlangedOpen, wall,
        )?;
        d = d + n * (C64::from_re(reference * sigma) / open);
    }
    let denominator = n.scale(2.0) + d;
    bound(
        (2.0 * n.abs() + d.abs()) / denominator.abs(),
        maximum_condition,
    )?;
    let reflection = -d / denominator;
    let transmission = n.scale(2.0) / denominator;
    let shunt = TwoPort::new(
        [reflection, transmission, transmission, reflection],
        reference,
    )?;
    let series_length = lengths.series_m(
        hole_radius, chimney_height, bore_radius, sigma, extra_series_m);
    if series_length == 0.0 {
        return Ok(shunt);
    }
    let area = core::f64::consts::PI * bore_radius * bore_radius;
    let half = C64::new(0.0, -omega * state.density * series_length / area).scale(0.5);
    let series = TwoPort::from_abcd([C64::ONE, half, C64::ZERO, C64::ONE], reference)?;
    let (left, _) = series.star(shunt, maximum_condition)?;
    left.star(series, maximum_condition).map(|(block, _)| block)
}

/// The same physical chimney/series branch for uniform and continuous-gas
/// chains. The caller supplies the compact bore-junction length correction;
/// each mouth retains its independent self-radiation load. The observer uses
/// the identical branch as the acoustic feedback. Exterior cross-loading
/// belongs to an explicit full network termination, not this local two-port.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_open_hole(
    state: &GasState,
    exterior: &GasState,
    omega: f64,
    loss: LossModel,
    wall: WallModel<'_>,
    geometry: &Segment,
    site: crate::OpenHoleSite,
    block_index: usize,
    extra_series_m: f64,
    lengths: HoleLengths,
) -> Result<PreparedOpenHole, DuctError> {
    let Segment::ToneHole { hole_radius, chimney_height, bore_radius, state: hs } = *geometry else {
        return Err(bad("open-hole observation requires a tone-hole segment"));
    };
    let sigma = crate::hole_sigma(hs);
    if sigma <= 0.0 {
        return Err(bad("open-hole observation requires a positive opening"));
    }
    let (open, chimney_length_m) = crate::chimney_open_response_with_wall(
        state, exterior, hole_radius, chimney_height, bore_radius, omega, loss,
        lengths, wall,
    )?;
    let series_length = lengths.series_m(
        hole_radius, chimney_height, bore_radius, sigma, extra_series_m);
    let half = if series_length == 0.0 {
        C64::ZERO
    } else {
        let area = core::f64::consts::PI * bore_radius * bore_radius;
        C64::new(0.0, -omega * state.density * series_length / area).scale(0.5)
    };
    let area_h = core::f64::consts::PI * site.effective_radius_m * site.effective_radius_m;
    let area_b = core::f64::consts::PI * bore_radius * bore_radius;
    let z0_port = state.density * state.sound_speed * (1.0 / area_h + 0.5 * sigma / area_b);
    let closed_return_coordinates = if sigma < 1.0 {
        let [p, u] = closed_chimney_coordinates(
            state, hole_radius, chimney_height + lengths.sealed_extra_m(hole_radius, bore_radius),
            omega, loss, wall, z0_port,
        )?;
        [p, u.scale(1.0 - sigma)]
    } else {
        [C64::ONE, C64::ZERO]
    };
    let k_quad = crate::open_hole_orifice_quadratic_coeff(state, loss, site.effective_radius_m);
    Ok(PreparedOpenHole {
        block_index,
        axial_position_m: site.axial_position_m,
        effective_radius_m: site.effective_radius_m,
        chimney_length_m,
        sigma,
        half_series_impedance: half,
        open_chimney_impedance: open.impedance,
        closed_return_coordinates,
        chimney_u_mouth_over_u_in: open.u_mouth_over_u_in,
        shunt_port_reference_pa_s_m3: z0_port,
        orifice_quadratic_coeff_pa_s2_m6: k_quad,
    })
}
fn push_block(blocks: &mut Vec<TwoPort>, limit: usize, block: TwoPort) -> Result<(), DuctError> {
    if blocks.len() >= limit {
        return Err(bad("composition block work cap exceeded"));
    }
    blocks.push(block);
    Ok(())
}
pub fn duct_chain(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    wall: Option<&WallPin>,
    options: ComposeOptions,
    compact_corrections: bool,
    cancelled: impl FnMut() -> bool,
) -> Result<PreparedChain, DuctError> {
    duct_chain_with_wall(duct, state, omega, loss, WallModel::from_pin(wall),
        options, compact_corrections, cancelled)
}

/// The same stable cascade, evaluating a local wall law at every gas/geometry sample.
#[allow(clippy::too_many_arguments)]
pub fn duct_chain_with_wall(
    duct: &Duct, state: &GasState, omega: f64, loss: LossModel,
    wall: WallModel<'_>, options: ComposeOptions, compact_corrections: bool,
    cancelled: impl FnMut() -> bool,
) -> Result<PreparedChain, DuctError> {
    duct_chain_with_wall_and_holes(
        duct,
        state,
        omega,
        loss,
        wall,
        options,
        compact_corrections,
        cancelled,
    )
    .map(|(chain, _)| chain)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn duct_chain_with_wall_and_holes(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    wall: WallModel<'_>,
    options: ComposeOptions,
    compact_corrections: bool,
    cancelled: impl FnMut() -> bool,
) -> Result<(PreparedChain, Vec<PreparedOpenHole>), DuctError> {
    duct_chain_in_exterior(duct, state, state, omega, loss, wall, options,
        compact_corrections, cancelled)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn duct_chain_in_exterior(
    duct: &Duct,
    state: &GasState,
    exterior: &GasState,
    omega: f64,
    loss: LossModel,
    wall: WallModel<'_>,
    options: ComposeOptions,
    compact_corrections: bool,
    cancelled: impl FnMut() -> bool,
) -> Result<(PreparedChain, Vec<PreparedOpenHole>), DuctError> {
    duct_chain_in_exterior_lengths(
        duct, state, exterior, omega, loss, wall, options,
        HoleLengths::from_compact(compact_corrections), cancelled,
    )
}

/// [`duct_chain_in_exterior`] with an explicit set of hole lengths.
#[allow(clippy::too_many_arguments)]
pub(crate) fn duct_chain_in_exterior_lengths(
    duct: &Duct,
    state: &GasState,
    exterior: &GasState,
    omega: f64,
    loss: LossModel,
    wall: WallModel<'_>,
    options: ComposeOptions,
    lengths: HoleLengths,
    cancelled: impl FnMut() -> bool,
) -> Result<(PreparedChain, Vec<PreparedOpenHole>), DuctError> {
    duct_chain_with_segment_boundaries(
        duct, state, exterior, omega, loss, wall, options, lengths, None, cancelled,
    )
}

/// The original chain plus block indices at every authored segment boundary.
/// Zero-length compact holes retain separate inlet and outlet boundaries.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn duct_chain_with_segment_boundaries(
    duct: &Duct,
    state: &GasState,
    exterior: &GasState,
    omega: f64,
    loss: LossModel,
    wall: WallModel<'_>,
    options: ComposeOptions,
    lengths: HoleLengths,
    mut boundary_indices: Option<&mut Vec<usize>>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<(PreparedChain, Vec<PreparedOpenHole>), DuctError> {
    options.validate()?;
    poll(&mut cancelled, 0)?;
    let first = duct.segments.first().ok_or(DuctError::EmptyDuct)?;
    crate::validate_gas(state)?;
    crate::exterior::admit(state, exterior)?;
    if !omega.is_finite() || omega <= 0.0 {
        return Err(bad(
            "composition requires positive finite gas and angular frequency",
        ));
    }
    for s in &duct.segments {
        s.validate()?;
    }
    let inlet = first.inlet_radius();
    let reference = state.density * state.sound_speed / (core::f64::consts::PI * inlet * inlet);
    let mut blocks = Vec::new();
    let mut open_holes = Vec::new();
    let mut min_shear = f64::INFINITY;
    let sites = crate::collect_open_hole_sites(duct);
    let mut hole_index = 0;
    for (index, s) in duct.segments.iter().enumerate() {
        if let Some(boundaries) = boundary_indices.as_deref_mut() {
            boundaries.push(blocks.len());
        }
        poll(&mut cancelled, index)?;
        match *s {
            Segment::Profile { ref profile, steps } => {
                if steps.0 > options.maximum_blocks - blocks.len() {
                    return Err(bad("composition block work cap exceeded"));
                }
                let (local, rv) = crate::profile::profile_blocks_controlled(
                    profile,
                    state,
                    omega,
                    loss,
                    steps,
                    wall,
                    &mut cancelled,
                )?;
                min_shear = min_shear.min(rv);
                for m in local {
                    push_block(
                        &mut blocks,
                        options.maximum_blocks,
                        TwoPort::from_abcd(m, reference)?,
                    )?;
                }
            }
            Segment::ToneHole {
                hole_radius,
                state: hs,
                ..
            } => {
                if matches!(loss, LossModel::WideTube | LossModel::Bessel) {
                    min_shear = min_shear.min(
                        hole_radius * (state.density * omega / state.dynamic_viscosity).sqrt(),
                    );
                }
                let sigma = crate::hole_sigma(hs);
                let block_index = blocks.len();
                let mut extra = 0.0;
                if sigma > 0.0 {
                    let site = sites[hole_index];
                    if lengths != HoleLengths::Uncorrected {
                        for site_j in &sites {
                            extra += fs_phs::side_hole_mutual_length(
                                site.effective_radius_m,
                                site_j.effective_radius_m,
                                site.bore_radius_m,
                                (site_j.axial_position_m - site.axial_position_m).abs(),
                            );
                        }
                    }
                    open_holes.push(prepare_open_hole(
                        state, exterior, omega, loss, wall, s, site, block_index,
                        extra, lengths,
                    )?);
                    hole_index += 1;
                }
                push_block(
                    &mut blocks,
                    options.maximum_blocks,
                    tone_hole_scattering(
                        s, state, exterior, omega, loss, wall, reference, extra,
                        lengths, options.maximum_condition,
                    )?,
                )?;
            }
            Segment::Cone {
                inlet_radius,
                outlet_radius,
                length,
            } if !wall.is_rigid() || loss != LossModel::Lossless => {
                let count = crate::cone_loss_slices(inlet_radius, outlet_radius)?;
                if count > options.maximum_blocks - blocks.len() {
                    return Err(bad("composition block work cap exceeded"));
                }
                let dx = length / count as f64;
                for i in 0..count {
                    poll(&mut cancelled, i)?;
                    let t0 = i as f64 / count as f64;
                    let t1 = (i + 1) as f64 / count as f64;
                    let ra = inlet_radius + (outlet_radius - inlet_radius) * t0;
                    let rb = inlet_radius + (outlet_radius - inlet_radius) * t1;
                    let mut wave = crate::cone_midpoint_wave(state, ra, rb, omega, loss)?;
                    if !wall.is_rigid() {
                        let slope = (rb - ra) / dx;
                        wave = wall.apply(wave, f64::midpoint(ra, rb), omega,
                            (1.0 + slope * slope).sqrt())?;
                    }
                    min_shear = min_shear.min(wave.shear_number);
                    push_block(
                        &mut blocks,
                        options.maximum_blocks,
                        TwoPort::from_wave(
                            &Segment::Cone {
                                inlet_radius: ra,
                                outlet_radius: rb,
                                length: dx,
                            },
                            &wave,
                            reference,
                        )?,
                    )?;
                }
            }
            _ => {
                let mut wave = crate::segment_wave(state, s.mean_radius(), omega, loss)?;
                wave = wall.apply(wave, s.mean_radius(), omega, 1.0)?;
                min_shear = min_shear.min(wave.shear_number);
                push_block(
                    &mut blocks,
                    options.maximum_blocks,
                    TwoPort::from_wave(s, &wave, reference)?,
                )?;
            }
        }
    }
    let chain = PreparedChain {
        blocks,
        reference_impedance: reference,
        min_shear_number: min_shear,
    };
    if let Some(boundaries) = boundary_indices {
        boundaries.push(chain.blocks.len());
    }
    Ok((chain, open_holes))
}

/// Parallel impedances in [p, reference * U] coordinates. A pressure node
/// is an exact short even if more than one branch has zero pressure; a flow
/// node remains an open circuit. Neither requires dividing by p or U.
fn parallel_impedance_coordinates(a: [C64; 2], b: [C64; 2]) -> Result<[C64; 2], DuctError> {
    let normalize = |[p, u]: [C64; 2]| {
        let scale = p.abs().max(u.abs());
        if !finite(p) || !finite(u) || !scale.is_finite() || scale == 0.0 {
            return Err(DuctError::Singular);
        }
        Ok([C64::new(p.re / scale, p.im / scale), C64::new(u.re / scale, u.im / scale)])
    };
    let [p, u] = normalize(a)?;
    let [q, v] = normalize(b)?;
    if p == C64::ZERO || q == C64::ZERO {
        return Ok([C64::ZERO, C64::ONE]);
    }
    normalize([p * q, u * q + p * v])
}

/// Physical pressure drop / open volume flow at the nonlinear orifice:
/// Z_net = Z_open / sigma + 1 / (Y_left + Y_right + (1-sigma) Y_closed).
/// The sealed fraction returns flow through the same junction as the bore.
fn open_hole_port_reflection(
    hole: &PreparedOpenHole,
    reference: f64,
    r_left: C64,
    r_right: C64,
    maximum_condition: f64,
) -> Result<C64, DuctError> {
    let half = hole.half_series_impedance.scale(1.0 / reference);
    let bore = |r| [
        C64::ONE + r + half * (C64::ONE - r),
        C64::ONE - r,
    ];
    let [closed_p, closed_u] = hole.closed_return_coordinates;
    let [p, u] = parallel_impedance_coordinates(
        parallel_impedance_coordinates(bore(r_left), bore(r_right))?,
        [closed_p, closed_u.scale(reference / hole.shunt_port_reference_pa_s_m3)],
    )?;
    // Multiply through by sigma and the homogeneous denominator before
    // forming the reflection. The reference is a wave normalization, while
    // the actual chimney impedance must be divided by its open fraction.
    let sigma_reference = hole.sigma * reference;
    let sigma_port = hole.sigma * hole.shunt_port_reference_pa_s_m3;
    let scale = hole.open_chimney_impedance.abs().max(sigma_reference).max(sigma_port);
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(DuctError::Singular);
    }
    let chimney = hole.open_chimney_impedance.scale(1.0 / scale) * u;
    let returned = p.scale(sigma_reference / scale);
    let port = u.scale(sigma_port / scale);
    let denominator = chimney + returned + port;
    bound((chimney.abs() + returned.abs() + port.abs()) / denominator.abs(), maximum_condition)?;
    let reflection = (chimney + returned - port) / denominator;
    if !finite(reflection) {
        return Err(DuctError::Singular);
    }
    Ok(reflection)
}

pub(crate) fn open_hole_flows(
    chain: &PreparedChain,
    open_holes: &[PreparedOpenHole],
    z_load: Option<C64>,
    options: ComposeOptions,
) -> Result<Vec<OpenHoleFlow>, DuctError> {
    if open_holes.is_empty() {
        return Ok(Vec::new());
    }
    let reference = chain.reference_impedance;
    let LoadReflection::Finite(r_load) = load_reflection(z_load, reference)? else {
        return Err(DuctError::Singular);
    };
    let n = chain.blocks.len();
    let mut r_after = vec![C64::ZERO; n];
    let mut t_step = vec![C64::ZERO; n];
    let mut r = r_load;
    let mut condition = 1.0_f64;
    for (i, block) in chain.blocks.iter().enumerate().rev() {
        r_after[i] = r;
        let s = block.scattering;
        let (d, c) = feedback(s[3], r);
        condition = condition.max(c);
        bound(condition, options.maximum_condition)?;
        let t = s[2] / d;
        t_step[i] = t;
        r = s[0] + s[1] * r * t;
    }
    let denom = C64::ONE - r;
    condition = condition.max((1.0 + r.abs()) / denom.abs());
    bound(condition, options.maximum_condition)?;
    let mut prefix = Product::new();
    let mut next_block = 0usize;
    let mut left_block = 0usize;
    let mut r_left = C64::ZERO;
    let mut flows = Vec::with_capacity(open_holes.len());
    for hole in open_holes {
        while left_block < hole.block_index {
            let s = chain.blocks[left_block].scattering;
            let (d, c) = feedback(s[0], r_left);
            condition = condition.max(c);
            bound(condition, options.maximum_condition)?;
            r_left = s[3] + s[1] * r_left * (s[2] / d);
            left_block += 1;
        }
        while next_block <= hole.block_index {
            prefix.multiply(t_step[next_block])?;
            next_block += 1;
        }
        let a_right_over_a_in = prefix.value()?;
        let r_right = r_after[hole.block_index];
        let p_mid_over_r0_u_in = a_right_over_a_in
            * ((C64::ONE + r_right)
                + hole
                    .half_series_impedance
                    .scale(1.0 / reference)
                    * (C64::ONE - r_right))
            / denom;
        let u_chimney_in_over_u_in = p_mid_over_r0_u_in
            .scale(hole.sigma * reference)
            / hole.open_chimney_impedance;
        let u_hole_over_u_in = u_chimney_in_over_u_in * hole.chimney_u_mouth_over_u_in;
        if !finite(u_hole_over_u_in) || !finite(u_chimney_in_over_u_in) {
            return Err(DuctError::Singular);
        }
        let shunt_port_reflection = open_hole_port_reflection(
            hole, reference, r_left, r_right, options.maximum_condition,
        )?;
        flows.push(OpenHoleFlow {
            axial_position_m: hole.axial_position_m,
            effective_radius_m: hole.effective_radius_m,
            chimney_length_m: hole.chimney_length_m,
            u_hole_over_u_in,
            u_chimney_in_over_u_in,
            shunt_port_reference_pa_s_m3: hole.shunt_port_reference_pa_s_m3,
            orifice_quadratic_coeff_pa_s2_m6: hole.orifice_quadratic_coeff_pa_s2_m6,
            shunt_port_reflection,
        });
    }
    Ok(flows)
}

/// Most open holes whose orifices can be coupled as ports of one network. The solver and the passivity
/// bisection are general in the port count; the cap bounds the fixed solver arrays and the cost, which grows
/// as `N^2 + 2N` realized kernels (15 at three ports, 143 at eleven, 288 at sixteen). The cap is a budget,
/// not a validity limit: the clarinet's G4 fingering has 14 open holes and Gb4 13. The texts that say `1..=16` in
/// `fs-couple` are tied to this value by compile-time asserts.
pub const MAX_ORIFICE_PORTS: usize = 16;
const _: () = assert!(MAX_ORIFICE_PORTS == 16, "the refusal text below says sixteen: update it with the cap");

/// One block of the nodal ladder behind [`open_hole_port_admittance`].
enum LadderBlock {
    /// A coupled port's T-junction (index into the port list).
    Port(usize),
    /// A block with no series part: a pure shunt admittance on the node it touches.
    Shunt(C64),
    /// A block with a series part: its 2 x 2 admittance between two nodes.
    Series([C64; 4]),
}

/// The shunt admittance of a block that is a pure shunt (`I + S` singular: pressure is continuous across it),
/// such as a sealed tone hole without series length; `None` for every block that has an admittance matrix.
fn pure_shunt_admittance(block: &TwoPort) -> Option<C64> {
    let s = block.scattering;
    let plus = [C64::ONE + s[0], s[1], s[2], C64::ONE + s[3]];
    let det = plus[0] * plus[3] - plus[1] * plus[2];
    let scale = (plus[0] * plus[3]).abs() + (plus[1] * plus[2]).abs();
    if !(scale > 0.0) || det.abs() > 1.0e-9 * scale {
        return None;
    }
    // Reflection of a lone shunt y' = Y Z0 on matched lines: S11 = -y' / (2 + y').
    let mean = (s[0] + s[3]).scale(0.5);
    let denominator = C64::ONE + mean;
    if denominator.abs() < 1.0e-12 {
        return None;
    }
    let y_norm = (mean.scale(-2.0)) / denominator;
    Some(y_norm.scale(1.0 / block.reference_impedance))
}

/// Admittance of the LINEAR network seen at the orifice terminals of the first `ports` open holes
/// (row-major, `m * m` with `m = ports.min(open_holes.len())`): `U_i = - sum_j Y_ij dp_j`, `U_i` the
/// volume flow leaving the bore through hole `i`'s open chimney fraction and `dp_j` the pressure drop
/// across hole `j`'s orifice, which sits in series with that chimney fraction. Every other hole stays
/// linear, the inlet is the chain's matched reference and the load is `z_load`, exactly as in
/// [`open_hole_port_reflection`]. For one port `1 / Y_11 = Z_net` of that function. Reciprocal and passive.
///
/// The chain is a ladder of the blocks' own admittances (`TwoPort::admittance`, finite for an opaque line);
/// a port hole's T-junction is split into its two series halves, a node and the hole branch, so no
/// block is inverted and no ABCD product is formed.
///
/// The nodal matrix of that ladder is tridiagonal (every stamp couples a node to the next, everything else sits
/// on the diagonal), so it is factored by `fs_la::eigen_complex::solve_tridiagonal_complex`: the dense owner's
/// operation graph without its structural zeros, bit-identical to a dense `lu_complex` factorization of the same
/// matrix, in O(size) instead of O(size^3) per frequency.
pub(crate) fn open_hole_port_admittance(
    chain: &PreparedChain,
    open_holes: &[PreparedOpenHole],
    ports: usize,
    z_load: Option<C64>,
    options: ComposeOptions,
) -> Result<Vec<C64>, DuctError> {
    let Some(ladder) = port_ladder(chain, open_holes, ports, z_load, options)? else {
        return Ok(Vec::new());
    };
    let size = ladder.diag.len();
    let m = ladder.c_hat.len();
    let mut solutions = vec![C64::ZERO; size * m];
    for j in 0..m {
        let node = ladder.internal[j];
        if ladder.fixed_pressure_node != Some(node) {
            let at = j * size + node;
            solutions[at] = solutions[at] + ladder.c_hat[j];
        }
    }
    solve_tridiagonal_complex(&ladder.lower, &ladder.diag, &ladder.upper, &mut solutions, m)
        .map_err(|_| DuctError::Singular)?;
    port_matrix(&ladder, &solutions)
}

/// The nodal matrix behind [`open_hole_port_admittance`], as its three diagonals (`lower[i] = Y[i + 1][i]`,
/// `upper[i] = Y[i][i + 1]`), the node of each port's orifice terminal, and each port's open-chimney admittance.
struct PortLadder {
    lower: Vec<C64>,
    diag: Vec<C64>,
    upper: Vec<C64>,
    internal: Vec<usize>,
    c_hat: Vec<C64>,
    fixed_pressure_node: Option<usize>,
}

/// Add a block's 2 x 2 admittance between node `a` and node `a + 1`.
fn stamp_pair(ladder: &mut PortLadder, a: usize, m2: [C64; 4]) {
    ladder.diag[a] = ladder.diag[a] + m2[0];
    ladder.upper[a] = ladder.upper[a] + m2[1];
    ladder.lower[a] = ladder.lower[a] + m2[2];
    ladder.diag[a + 1] = ladder.diag[a + 1] + m2[3];
}

/// `Y` seen at the orifice terminals from the solutions of `Y v_j = c_hat_j e_internal(j)`, one per port, stored
/// one after the other.
fn port_matrix(ladder: &PortLadder, solutions: &[C64]) -> Result<Vec<C64>, DuctError> {
    let size = ladder.diag.len();
    let m = ladder.c_hat.len();
    let mut port = vec![C64::ZERO; m * m];
    for j in 0..m {
        let v = &solutions[j * size..(j + 1) * size];
        for i in 0..m {
            let delta = if i == j { C64::ONE } else { C64::ZERO };
            let entry = -(ladder.c_hat[i] * (v[ladder.internal[i]] - delta));
            if !finite(entry) {
                return Err(DuctError::Singular);
            }
            port[i * m + j] = entry;
        }
    }
    Ok(port)
}

/// Stamp the nodal ladder of the first `ports` open holes; `None` when there is no port.
fn port_ladder(
    chain: &PreparedChain,
    open_holes: &[PreparedOpenHole],
    ports: usize,
    z_load: Option<C64>,
    options: ComposeOptions,
) -> Result<Option<PortLadder>, DuctError> {
    if ports > MAX_ORIFICE_PORTS {
        return Err(bad("at most sixteen open holes can carry a coupled orifice"));
    }
    let m = ports.min(open_holes.len());
    if m == 0 {
        return Ok(None);
    }
    let holes = &open_holes[..m];
    let reference = chain.reference_impedance;
    let n = chain.blocks.len();
    let mut port_of = vec![None; n];
    for (j, hole) in holes.iter().enumerate() {
        if hole.block_index >= n || port_of[hole.block_index].is_some() {
            return Err(bad("coupled open holes need distinct blocks inside the chain"));
        }
        port_of[hole.block_index] = Some(j);
    }
    // One node after every block that has a series part, two more nodes for a port junction whose series
    // halves do not vanish, none for a pure shunt (a sealed hole without series length) or a port whose
    // series halves vanish: those sit on the node they touch.
    let mut ladder: Vec<LadderBlock> = Vec::with_capacity(n);
    let mut size = 1usize;
    for (i, block) in chain.blocks.iter().enumerate() {
        match port_of[i] {
            Some(j) => {
                if holes[j].half_series_impedance != C64::ZERO {
                    size += 2;
                }
                ladder.push(LadderBlock::Port(j));
            }
            None => match pure_shunt_admittance(block) {
                Some(g) => ladder.push(LadderBlock::Shunt(g)),
                None => {
                    let (ym, condition) = block.admittance(options.maximum_condition)?;
                    bound(condition, options.maximum_condition)?;
                    size += 1;
                    ladder.push(LadderBlock::Series(ym));
                }
            },
        }
    }
    // Every stamp joins node `left` to node `left + 1` (`next == left + 1` after every block), so the matrix
    // is tridiagonal: the three diagonals are all there is.
    let mut y = PortLadder {
        lower: vec![C64::ZERO; size - 1],
        diag: vec![C64::ZERO; size],
        upper: vec![C64::ZERO; size - 1],
        internal: vec![0usize; m],
        c_hat: Vec::with_capacity(m),
        fixed_pressure_node: None,
    };
    let (mut left, mut next) = (0usize, 1usize);
    for item in &ladder {
        match item {
            LadderBlock::Series(ym) => {
                debug_assert_eq!(next, left + 1);
                stamp_pair(&mut y, left, *ym);
                left = next;
                next += 1;
            }
            LadderBlock::Shunt(g) => {
                y.diag[left] = y.diag[left] + *g;
            }
            LadderBlock::Port(j) => {
                let z = holes[*j].half_series_impedance;
                if z == C64::ZERO {
                    y.internal[*j] = left;
                } else {
                    debug_assert_eq!(next, left + 1);
                    let g = z.recip();
                    let series = [g, -g, -g, g];
                    stamp_pair(&mut y, left, series);
                    stamp_pair(&mut y, next, series);
                    y.internal[*j] = next;
                    left = next + 1;
                    next += 2;
                }
            }
        }
    }
    debug_assert_eq!(next, size);
    y.diag[0] = y.diag[0] + C64::from_re(1.0 / reference);
    match z_load {
        None => {}
        Some(z) if z == C64::ZERO => y.fixed_pressure_node = Some(left),
        Some(z) if finite(z) => y.diag[left] = y.diag[left] + z.recip(),
        _ => return Err(DuctError::Singular),
    }
    for (j, hole) in holes.iter().enumerate() {
        let open = C64::from_re(hole.sigma) / hole.open_chimney_impedance;
        let [closed_p, closed_u] = hole.closed_return_coordinates;
        if closed_p == C64::ZERO && closed_u != C64::ZERO {
            return Err(DuctError::Singular);
        }
        let closed = if closed_u == C64::ZERO {
            C64::ZERO
        } else {
            closed_u / closed_p.scale(hole.shunt_port_reference_pa_s_m3)
        };
        if !finite(open) || !finite(closed) {
            return Err(DuctError::Singular);
        }
        let node = y.internal[j];
        y.diag[node] = y.diag[node] + open + closed;
        y.c_hat.push(open);
    }
    if let Some(node) = y.fixed_pressure_node {
        // Ideal pressure release prescribes zero terminal pressure. Remove its
        // couplings and give it a unit row. Neighboring series diagonals still
        // include their original connection to this zero-pressure node.
        y.diag[node] = C64::ONE;
        if node > 0 {
            y.lower[node - 1] = C64::ZERO;
            y.upper[node - 1] = C64::ZERO;
        }
    }
    Ok(Some(y))
}

/// [`evaluate_in_exterior_and_holes`] plus the orifice-terminal admittance of the first `ports` open holes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_in_exterior_holes_and_ports(
    duct: &Duct, state: &GasState, exterior: &GasState, omega: f64, loss: LossModel,
    load: LoadSpec, wall: WallModel<'_>, ports: usize,
) -> Result<(DuctResponse, Vec<OpenHoleFlow>, Vec<C64>), DuctError> {
    let options = exterior_options(duct, state, exterior);
    let (chain, open_holes) =
        duct_chain_in_exterior(duct, state, exterior, omega, loss, wall, options, true, || false)?;
    let radius = duct
        .segments
        .last()
        .ok_or(DuctError::EmptyDuct)?
        .outlet_radius();
    let (z_load, _) = match load {
        LoadSpec::Analytic(t) => crate::termination_impedance(t, state, radius, omega)?,
        LoadSpec::Fixed(z) => (Some(z), omega * radius / state.sound_speed),
    };
    let response = evaluate_prepared_chain(duct, state, omega, loss, load, wall, options, &chain)?;
    let flows = open_hole_flows(&chain, &open_holes, z_load, options)?;
    let admittance = open_hole_port_admittance(&chain, &open_holes, ports, z_load, options)?;
    Ok((response, flows, admittance))
}

pub(crate) fn evaluate(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    load: LoadSpec,
    wall: Option<&WallPin>,
) -> Result<DuctResponse, DuctError> {
    evaluate_with_wall(duct, state, omega, loss, load, WallModel::from_pin(wall))
}

pub(crate) fn evaluate_with_wall(
    duct: &Duct, state: &GasState, omega: f64, loss: LossModel,
    load: LoadSpec, wall: WallModel<'_>,
) -> Result<DuctResponse, DuctError> {
    evaluate_in_exterior(duct, state, state, omega, loss, load, wall)
}

// The legacy ABCD path has no separate radiation gas. Reusing it after the
// new chain was built would silently discard every changed side-hole load.
fn exterior_options(duct: &Duct, state: &GasState, exterior: &GasState) -> ComposeOptions {
    let mut options = ComposeOptions::default();
    options.preserve_well_conditioned_bits = state == exterior
        || !duct.segments.iter().any(|segment| {
            matches!(
                segment,
                Segment::ToneHole { state, .. } if crate::hole_sigma(*state) > 0.0
            )
        });
    options
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_in_exterior(
    duct: &Duct, state: &GasState, exterior: &GasState, omega: f64, loss: LossModel,
    load: LoadSpec, wall: WallModel<'_>,
) -> Result<DuctResponse, DuctError> {
    let options = exterior_options(duct, state, exterior);
    let (chain, _) = duct_chain_in_exterior(
        duct,
        state,
        exterior,
        omega,
        loss,
        wall,
        options,
        true,
        || false,
    )?;
    evaluate_prepared_chain(duct, state, omega, loss, load, wall, options, &chain)
}

pub(crate) fn evaluate_with_wall_and_holes(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    load: LoadSpec,
    wall: WallModel<'_>,
) -> Result<(DuctResponse, Vec<OpenHoleFlow>), DuctError> {
    evaluate_in_exterior_and_holes(duct, state, state, omega, loss, load, wall)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_in_exterior_and_holes(
    duct: &Duct, state: &GasState, exterior: &GasState, omega: f64, loss: LossModel,
    load: LoadSpec, wall: WallModel<'_>,
) -> Result<(DuctResponse, Vec<OpenHoleFlow>), DuctError> {
    let options = exterior_options(duct, state, exterior);
    let (chain, open_holes) =
        duct_chain_in_exterior(duct, state, exterior, omega, loss, wall, options, true, || false)?;
    let radius = duct
        .segments
        .last()
        .ok_or(DuctError::EmptyDuct)?
        .outlet_radius();
    let (z_load, _) = match load {
        LoadSpec::Analytic(t) => crate::termination_impedance(t, state, radius, omega)?,
        LoadSpec::Fixed(z) => (Some(z), omega * radius / state.sound_speed),
    };
    let response = evaluate_prepared_chain(duct, state, omega, loss, load, wall, options, &chain)?;
    let flows = open_hole_flows(&chain, &open_holes, z_load, options)?;
    Ok((response, flows))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_prepared_chain(
    duct: &Duct,
    state: &GasState,
    omega: f64,
    loss: LossModel,
    load: LoadSpec,
    wall: WallModel<'_>,
    options: ComposeOptions,
    chain: &PreparedChain,
) -> Result<DuctResponse, DuctError> {
    let radius = duct
        .segments
        .last()
        .ok_or(DuctError::EmptyDuct)?
        .outlet_radius();
    let (z_load, mouth_ka) = match load {
        LoadSpec::Analytic(t) => crate::termination_impedance(t, state, radius, omega)?,
        LoadSpec::Fixed(z) => (Some(z), omega * radius / state.sound_speed),
    };
    let solved = compose_chain(&chain.blocks, z_load, options)?;
    if let Some(pin) = wall.legacy_pin()
        && options.preserve_well_conditioned_bits
        && solved.condition_estimate <= LEGACY_MAX_TRANSFER_CONDITION
        && solved
            .transfer_condition_estimate
            .is_some_and(|v| v <= LEGACY_MAX_TRANSFER_CONDITION)
    {
        if let Ok(mut old) = crate::input_impedance_legacy(duct, state, omega, loss, load, pin) {
            if [old.impedance, old.u_mouth_over_u_in, old.p_mouth_over_u_in]
                .iter()
                .all(|&v| finite(v))
            {
                old.condition_estimate = solved.condition_estimate;
                old.composition = CompositionMode::LegacyAbcd;
                return Ok(old);
            }
        }
    }
    Ok(DuctResponse {
        omega,
        impedance: solved.z_in,
        min_shear_number: chain.min_shear_number,
        mouth_ka,
        u_mouth_over_u_in: solved.u_out_over_u_in,
        p_mouth_over_u_in: if z_load.is_none() {
            C64::ZERO
        } else {
            solved.p_out_over_u_in
        },
        condition_estimate: solved.condition_estimate,
        composition: CompositionMode::ImpedanceRecursion,
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod port_tests;

// For forward amplitude F at the cell's left and backward B at its right,
// integral |p|² = (G+H)/2 |F+B|² + (G-H)/2 |F-B|², where
// G=(1-exp(-2 alpha d))/(2 alpha), H=exp(-alpha d) d sinc(Re(k)d).
// The velocity integral swaps the two nonnegative weights and divides by |Z|².
pub(crate) fn pressure_wave_integral_weights(k: C64, length: f64) -> Result<(f64, f64), DuctError> {
    let a = k.im * length;
    let b = k.re * length;
    let decay = det::exp(-a);
    let g = if a == 0.0 {
        length
    } else if a < 0.5 {
        length * (-det::expm1(-2.0 * a) / (2.0 * a))
    } else {
        (-0.5 * det::expm1(-2.0 * a)) / k.im
    };
    let minus = if a <= 0.125 && b <= 0.125 {
        // exp(-a) [sinh(a)/a - sin(b)/b], without subtracting two
        // nearly equal units. Terms through x^10 suffice in this small domain.
        let aa = a * a;
        let bb = b * b;
        let hyperbolic = aa
            * (1.0 / 6.0
                + aa * (1.0 / 120.0
                    + aa * (1.0 / 5040.0 + aa * (1.0 / 362880.0 + aa / 39916800.0))));
        let circular = bb
            * (1.0 / 6.0
                - bb * (1.0 / 120.0
                    - bb * (1.0 / 5040.0 - bb * (1.0 / 362880.0 - bb / 39916800.0))));
        length * (0.5 * decay * (hyperbolic + circular))
    } else {
        let h = if decay == 0.0 {
            0.0
        } else if b == 0.0 {
            length * decay
        } else if !b.is_finite() {
            return Err(bad("cell interference phase is unrepresentable"));
        } else {
            (length * (det::sin(b) / b)) * decay
        };
        0.5 * g - 0.5 * h
    };
    let plus = g - minus;
    if [plus, minus].into_iter().any(|v| !v.is_finite() || v < 0.0) {
        return Err(bad("cell loss integral is unrepresentable"));
    }
    Ok((plus, minus))
}

