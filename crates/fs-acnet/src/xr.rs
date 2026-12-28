//! X/R at a driving point, two ways (FE §6.3.1; B-W1-ACNET-06 slice 2).
//!
//! The driving point is one node against the reference, or the pair of
//! nodes between which a fault would connect ([`DrivingPoint`]). Its
//! impedance comes from the Thevenin columns of a factored network
//! ([`crate::FactoredNetwork::thevenin`]): `Z_pp` against the reference,
//! `(Z_pp + Z_qq) - (Z_pq + Z_qp)` between `p` and `q`.
//!
//! - **Complex Thevenin X/R**: `X_th / R_th` of the declared network's
//!   complex driving-point impedance, line shunt admittance included
//!   ([`COMPLEX_THEVENIN_DOMAIN`]).
//! - **Separate-R/separate-X reduction**: `R_sep` is the driving-point
//!   resistance of the network with every element's reactance set to zero,
//!   `X_sep` the driving-point reactance with every element's resistance
//!   set to zero, and the result `X_sep / R_sep` ([`SEPARATE_RX_DOMAIN`]).
//!   Each reduced network is built from the declared one, element by
//!   element:
//!   - an impedance keeps `Re z` (or `j Im z`); a series branch keeps its
//!     matrix's real (or imaginary) parts entrywise and drops its shunt
//!     admittance; a Thevenin source keeps its EMF and the part of its
//!     impedance;
//!   - a part that is exactly zero becomes an ideal connection (a short),
//!     and a multi-conductor series branch whose part is entirely zero, or
//!     whose part matrix is singular, is not separable;
//!   - ideal sources (shorts here), current sources (open here), ideal
//!     connections and switches are kept as declared.
//!
//!   Each reduced network is factored and reduced by the same Thevenin
//!   code. Where the result does not exist the output is
//!   [`SeparateRxUndefined`], never a fallback value: a reduced network
//!   that is refused, or that is shorted at the driving point (`R_sep` or
//!   `X_sep` exactly 0). The refusal names the first element, in sorted
//!   id order, whose zeroed part causes it, and otherwise the driving
//!   point.
//!
//! A ZIP load or a current-limited source makes the declared network
//! nonlinear, and the call is refused ([`AcNetError::NonlinearElement`])
//! before either ratio: its Thevenin network needs fault-model preparation
//! (B-W1-ACNET-13).

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::solve::{AssembledNetwork, FactoredNetwork};
use crate::{AcNetError, ElementKind, NetworkSpec, assemble, factor};

/// The domain of the complex Thevenin X/R.
pub const COMPLEX_THEVENIN_DOMAIN: &str = "complex_thevenin: X_th / R_th of the declared linear network's driving-point impedance at its one frequency, shunt admittance (line shunt_half, coupled-unit magnetizing) included";

/// The domain of the separate-R/separate-X X/R.
pub const SEPARATE_RX_DOMAIN: &str = "separate_rx: R_sep with every element's reactance set to zero, X_sep with every element's resistance set to zero, an exactly zero part an ideal connection; shunt admittance (line shunt_half, coupled-unit magnetizing) excluded; a coupled unit keeps its ideal coupling and the kept part of each pair's leakage";

/// Where the X/R is taken.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrivingPoint {
    /// A node against the network's reference.
    ToReference(String),
    /// Between two nodes.
    Between(String, String),
}

impl DrivingPoint {
    /// Its one or two nodes.
    pub(crate) fn terminals(&self) -> Vec<String> {
        match self {
            Self::ToReference(p) => vec![p.clone()],
            Self::Between(p, q) => vec![p.clone(), q.clone()],
        }
    }
}

/// Which reduced network of the separate-R/X reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitPart {
    /// Every element's reactance set to zero (`R_sep`).
    Resistance,
    /// Every element's resistance set to zero (`X_sep`).
    Reactance,
}

/// Why a reduced network gives no ratio.
#[derive(Debug, Clone, PartialEq)]
pub enum SplitCause {
    /// Its driving-point part is exactly zero.
    ShortedAtDrivingPoint,
    /// A multi-conductor series branch whose part is entirely zero, or
    /// whose part matrix is singular.
    NotSeparable,
    /// The reduced network was refused, with this error.
    Refused(AcNetError),
    /// `X_sep / R_sep` overflowed.
    RatioOverflow,
}

/// What a separate-R/X refusal names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SplitCulprit {
    /// The first element, in sorted id order, responsible.
    Element(String),
    /// No single element: the driving point itself.
    DrivingPoint,
}

/// `separate_rx_undefined{element}`: the separate-R/X ratio does not
/// exist.
#[derive(Debug, Clone, PartialEq)]
pub struct SeparateRxUndefined {
    /// The reduced network that gives no ratio.
    pub part: SplitPart,
    /// Why.
    pub cause: SplitCause,
    /// What it names.
    pub culprit: SplitCulprit,
}

/// The separate-R/separate-X reduction's values.
#[derive(Debug, Clone, PartialEq)]
pub struct SeparateRx {
    /// `R_sep`, in ohms.
    pub r_sep_ohm: f64,
    /// `X_sep`, in ohms.
    pub x_sep_ohm: f64,
    /// `X_sep / R_sep`.
    pub x_over_r: f64,
    /// The elements whose reactance-free part was exactly zero, so that
    /// they became shorts in the resistance network, in sorted id order.
    /// The definition shorts them wherever they are; a caller who wants an
    /// element out of the reduction refuses on finding it here.
    pub shorted_in_r_network: Vec<String>,
    /// The elements whose resistance-free part was exactly zero, so that
    /// they became shorts in the reactance network, in sorted id order.
    pub shorted_in_x_network: Vec<String>,
}

/// Why the complex Thevenin X/R does not exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplexXrUndefined {
    /// `R_th` is zero, or so small that `X_th / R_th` overflows.
    ZeroResistance,
}

/// X/R at a driving point, both ways.
#[derive(Debug, Clone, PartialEq)]
pub struct DrivingPointXr {
    /// Where it was taken.
    pub driving_point: DrivingPoint,
    /// The declared network's driving-point impedance, in ohms.
    pub z_ohm: C64,
    /// `X_th / R_th` ([`COMPLEX_THEVENIN_DOMAIN`]).
    pub complex_thevenin: Result<f64, ComplexXrUndefined>,
    /// `X_sep / R_sep` ([`SEPARATE_RX_DOMAIN`]).
    pub separate_rx: Result<SeparateRx, SeparateRxUndefined>,
}

/// X/R of `spec` at `at`, both ways (module docs).
///
/// # Errors
/// Any error of [`factor`] or [`FactoredNetwork::thevenin`] on the declared
/// network ([`AcNetError::NonlinearElement`] for a ZIP load or a
/// current-limited source,
/// [`AcNetError::UnknownTerminal`] for an undeclared driving-point node),
/// and [`AcNetError::Cancelled`], polled in every factorization and solve
/// and before each element the refusal search restores.
pub fn x_over_r(
    spec: &NetworkSpec,
    at: &DrivingPoint,
    cx: &Cx<'_>,
) -> Result<DrivingPointXr, AcNetError> {
    let terminals = at.terminals();
    let (_, z_ohm) = driving_point(&factor(spec, cx)?, &terminals, cx)?;
    xr_at(spec, at, z_ohm, cx)
}

/// Both ratios at `at`, given the declared network's driving-point
/// impedance there.
pub(crate) fn xr_at(
    spec: &NetworkSpec,
    at: &DrivingPoint,
    z_ohm: C64,
    cx: &Cx<'_>,
) -> Result<DrivingPointXr, AcNetError> {
    crate::motor::refuse_in_fault(spec)?;
    let terminals = at.terminals();
    // R_th = 0 gives an infinite or NaN ratio.
    let ratio = z_ohm.im / z_ohm.re;
    let complex_thevenin = if ratio.is_finite() {
        Ok(ratio)
    } else {
        Err(ComplexXrUndefined::ZeroResistance)
    };
    let separate_rx = match reduced(spec, &terminals, SplitPart::Resistance, cx)? {
        Err(undefined) => Err(undefined),
        Ok((r_sep_ohm, shorted_in_r_network)) => {
            match reduced(spec, &terminals, SplitPart::Reactance, cx)? {
                Err(undefined) => Err(undefined),
                Ok((x_sep_ohm, shorted_in_x_network)) => {
                    let x_over_r = x_sep_ohm / r_sep_ohm;
                    if x_over_r.is_finite() {
                        Ok(SeparateRx {
                            r_sep_ohm,
                            x_sep_ohm,
                            x_over_r,
                            shorted_in_r_network,
                            shorted_in_x_network,
                        })
                    } else {
                        Err(SeparateRxUndefined {
                            part: SplitPart::Resistance,
                            cause: SplitCause::RatioOverflow,
                            culprit: SplitCulprit::DrivingPoint,
                        })
                    }
                }
            }
        }
    };
    Ok(DrivingPointXr {
        driving_point: at.clone(),
        z_ohm,
        complex_thevenin,
        separate_rx,
    })
}

/// The open-circuit voltage and the driving-point impedance of a factored
/// network at `terminals` (one node, or two). Two nodes of one gauge island
/// are admitted: their difference leaves no net current in the island, so
/// it does not depend on the island's gauge.
///
/// # Errors
/// [`AcNetError::IslandCommonMode`] for one node in a gauge island, or two
/// nodes not both in one island or both outside every island; any error of
/// [`FactoredNetwork::thevenin`].
pub(crate) fn driving_point(
    network: &FactoredNetwork,
    terminals: &[String],
    cx: &Cx<'_>,
) -> Result<(C64, C64), AcNetError> {
    let names: Vec<&str> = terminals.iter().map(String::as_str).collect();
    network.assembled().common_mode_refusal(&names)?;
    let th = network.thevenin_in_gauge(terminals, cx)?;
    let (v, z) = (th.v_open, th.z_ohm);
    Ok(if terminals.len() == 1 {
        (v[0], z[0])
    } else {
        (v[0] - v[1], (z[0] + z[3]) - (z[1] + z[2]))
    })
}

/// The part of `z` a reduced network keeps.
fn part_of(z: C64, part: SplitPart) -> C64 {
    match part {
        SplitPart::Resistance => C64::new(z.re, 0.0),
        SplitPart::Reactance => C64::new(0.0, z.im),
    }
}

fn is_zero(z: C64) -> bool {
    z.re == 0.0 && z.im == 0.0
}

/// The reduced network of `part`, element for element in the declared
/// order, with the indices of the elements whose part became a short; or
/// the id of a series branch that is not separable.
fn split_network(spec: &NetworkSpec, part: SplitPart) -> Result<(NetworkSpec, Vec<usize>), String> {
    let mut zeroed = Vec::new();
    let mut elements = Vec::with_capacity(spec.elements.len());
    for (i, e) in spec.elements.iter().enumerate() {
        let short = |a: &str, b: &str| ElementKind::IdealConnection {
            a: a.to_string(),
            b: b.to_string(),
        };
        let kind = match &e.kind {
            ElementKind::Impedance { a, b, z } => {
                let p = part_of(*z, part);
                if is_zero(p) {
                    zeroed.push(i);
                    short(a, b)
                } else {
                    ElementKind::Impedance {
                        a: a.clone(),
                        b: b.clone(),
                        z: p,
                    }
                }
            }
            ElementKind::Series { from, to, z, .. } => {
                let p: Vec<C64> = z.iter().map(|&v| part_of(v, part)).collect();
                if !p.iter().all(|&v| is_zero(v)) {
                    ElementKind::Series {
                        from: from.clone(),
                        to: to.clone(),
                        z: p,
                        shunt_half: None,
                    }
                } else if from.len() == 1 {
                    zeroed.push(i);
                    short(&from[0], &to[0])
                } else {
                    return Err(e.id.clone());
                }
            }
            ElementKind::TheveninSource { pos, neg, emf, z } => {
                let p = part_of(*z, part);
                if is_zero(p) {
                    zeroed.push(i);
                    short(pos, neg)
                } else {
                    ElementKind::TheveninSource {
                        pos: pos.clone(),
                        neg: neg.clone(),
                        emf: *emf,
                        z: p,
                    }
                }
            }
            ElementKind::CoupledUnit(unit) => {
                // The ideal coupling stays; each pair keeps one part and the
                // magnetizing branch (a shunt) is excluded. A kept part that
                // leaves the leakage singular refuses at assembly
                // (SingularLeakage), which is not_separable.
                let mut kept = unit.clone();
                kept.magnetizing = None;
                for p in &mut kept.leakage {
                    match part {
                        SplitPart::Resistance => p.x_pct = 0.0,
                        SplitPart::Reactance => p.r_pct = 0.0,
                    }
                }
                ElementKind::CoupledUnit(kept)
            }
            ElementKind::StepRegulator(regulator) => {
                let p = part_of(regulator.z_ohm, part);
                if is_zero(p) {
                    // A ratio with no impedance is not an element.
                    return Err(e.id.clone());
                }
                ElementKind::StepRegulator(crate::StepRegulator {
                    z_ohm: p,
                    ..regulator.clone()
                })
            }
            other => other.clone(),
        };
        elements.push(crate::Element {
            id: e.id.clone(),
            kind,
        });
    }
    Ok((
        NetworkSpec {
            elements,
            ..spec.clone()
        },
        zeroed,
    ))
}

/// `R_sep` or `X_sep` with the ids of the elements that became shorts, in
/// sorted order; or why it does not exist.
fn reduced(
    spec: &NetworkSpec,
    terminals: &[String],
    part: SplitPart,
    cx: &Cx<'_>,
) -> Result<Result<(f64, Vec<String>), SeparateRxUndefined>, AcNetError> {
    let undefined = |cause, culprit| {
        Ok(Err(SeparateRxUndefined {
            part,
            cause,
            culprit,
        }))
    };
    let (network, zeroed) = match split_network(spec, part) {
        Ok(split) => split,
        Err(element) => return undefined(SplitCause::NotSeparable, SplitCulprit::Element(element)),
    };
    let solved = factor(&network, cx).and_then(|f| driving_point(&f, terminals, cx));
    let z = match solved {
        Ok((_, z)) => z,
        Err(AcNetError::Cancelled) => return Err(AcNetError::Cancelled),
        Err(
            AcNetError::SingularSeriesImpedance { element }
            | AcNetError::SingularLeakage { element },
        ) => {
            return undefined(SplitCause::NotSeparable, SplitCulprit::Element(element));
        }
        Err(e) => {
            let culprit = culprit(spec, &network, &zeroed, terminals, cx)?;
            return undefined(SplitCause::Refused(e), culprit);
        }
    };
    let value = match part {
        SplitPart::Resistance => z.re,
        SplitPart::Reactance => z.im,
    };
    if value == 0.0 {
        let culprit = culprit(spec, &network, &zeroed, terminals, cx)?;
        undefined(SplitCause::ShortedAtDrivingPoint, culprit)
    } else {
        let mut shorted: Vec<String> = zeroed
            .iter()
            .map(|&i| spec.elements[i].id.clone())
            .collect();
        shorted.sort();
        Ok(Ok((value, shorted)))
    }
}

/// Whether `asm` holds the driving point shorted: one node in a held group
/// (the reference's or an ideal source's), or two nodes in one group or
/// both held.
fn shorted(asm: &AssembledNetwork, terminals: &[String]) -> bool {
    let held: Vec<(Option<usize>, bool)> = terminals
        .iter()
        .map(|t| {
            let group = asm.group_of(t);
            (group, group.is_none_or(|g| asm.held(g)))
        })
        .collect();
    match held.as_slice() {
        [(_, h)] => *h,
        [(gp, hp), (gq, hq)] => gp == gq || (*hp && *hq),
        _ => false,
    }
}

/// Whether a network fails structurally at the driving point: refused by
/// assembly, or shorted there.
fn fails(network: &NetworkSpec, terminals: &[String]) -> bool {
    assemble(network).map_or(true, |asm| shorted(&asm, terminals))
}

/// The first zeroed element, in sorted id order, whose declared form
/// restored in the reduced network ends a structural failure there; the
/// driving point when the failure is not structural, or no single element
/// ends it.
fn culprit(
    spec: &NetworkSpec,
    network: &NetworkSpec,
    zeroed: &[usize],
    terminals: &[String],
    cx: &Cx<'_>,
) -> Result<SplitCulprit, AcNetError> {
    if !fails(network, terminals) {
        return Ok(SplitCulprit::DrivingPoint);
    }
    let mut order = zeroed.to_vec();
    order.sort_by(|&a, &b| spec.elements[a].id.cmp(&spec.elements[b].id));
    for i in order {
        cx.checkpoint().map_err(|_| AcNetError::Cancelled)?;
        let mut restored = network.clone();
        restored.elements[i] = spec.elements[i].clone();
        if !fails(&restored, terminals) {
            return Ok(SplitCulprit::Element(spec.elements[i].id.clone()));
        }
    }
    Ok(SplitCulprit::DrivingPoint)
}
