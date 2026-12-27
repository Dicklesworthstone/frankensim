//! Outward-evaluated equilibrated flux majorants on a conforming tetrahedral domain.
//!
//! The admitted PDE is -div(K grad u)=f, with element-constant scalar k>0
//! or symmetric positive-definite tensor K, and element-constant f, P1
//! Dirichlet data, constant outward Neumann flux, and constant positive Robin
//! h with P1 reference data. Coordinates and coefficients are interpreted as
//! exact real values of their binary64 encodings.
//!
//! A graph solve only proposes face fluxes. A rooted forest then defines an
//! EXACT conservative flux by real-arithmetic elimination, enclosed by `Iv`:
//! every cell's outgoing flux sums to f*volume and shared faces use one flux
//! with opposite signs. No small floating-point residual is called equilibrium.
//! For q in H(div), div q=f and q.n=g_N, integration by parts gives
//!   ||u-v||_a <= (||q+K grad v||^2_(K^-1)
//!                  + ||q.n-h(v-u_ref)||^2_(1/h,Robin))^(1/2).
//! Constant-source integrands are quadratic polynomials and simplex moments are evaluated
//! outward, including geometry. The affine-source API adds an exact zero-normal
//! polynomial lifting and degree-four moments; constant-source APIs retain RT0.
//! This includes algebraic error in ANY admitted
//! P1 candidate, not just a converged Galerkin solution.
//!
//! Domain-conditional: the caller must supply a conforming, non-overlapping
//! tetrahedralization of its declared polyhedral domain. Local incidence,
//! face orientation and nondegeneracy are checked; global intersection freedom
//! and agreement with an original CAD surface are NOT certified here. No
//! nonlinear, nonmatching-contact, uncertain-coefficient, or point-maximum bound
//! is claimed. Explicit matching finite-resistance contacts retain independent
//! temperature traces; their jump-energy defect is added once per paired face.
//! The construction does not claim local efficiency or contrast robustness.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::interval::Iv;

mod audit;
mod contact;
mod geometry;
mod goal;
mod peak;
mod source;
use source::Source;
mod tensor;
pub use audit::{
    ConsumerAuditError, EnergyAuditReport, ErrorTermStatus, PresentedRegionMeanCertificate,
    REGION_MEAN_CERTIFICATE_SCHEMA, RegionMeanAuditReport, RequirementVerdict, aggregate_verdicts,
    evaluate_upper_bound_requirement, seal_region_mean_certificate,
    verify_energy_bound_independently, verify_region_mean_certificate,
};
pub use goal::{GoalBound, MeanBound, goal_bound, mean_bound};
pub use peak::{PeakBlocker, PeakBudget, PeakCertificate, PeakError, PeakHub, PeakLimit};
pub use tensor::{ConductivityTensor, TensorTetProblem, tensor_energy_bound, tensor_goal_bound, tensor_mean_bound};
pub use tensor::{AffineSourceTetProblem, affine_source_energy_bound, affine_source_goal_bound, affine_source_mean_bound};
pub use tensor::{RegionMeanBound, RegionMeanSelection};
use tensor::Conductivity;
use geometry::{Cell, Face, build, dot, integral_square, scale, sub};

/// Data on one exterior face, ordered as `BoundaryFace::vertices`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryCondition {
    /// Piecewise affine prescribed trace. The candidate must match exactly.
    Dirichlet([f64; 3]),
    /// Constant outward flux: positive means heat leaving the domain.
    Neumann(f64),
    /// q.n = h*(u-reference), with constant h>0 and affine reference.
    Robin { h: f64, reference: [f64; 3] },
    /// Finite contact: outward q.n = (u - u_partner)/resistance. Both
    /// geometrically identical, oppositely oriented exterior faces must name
    /// each other with the SAME positive area-specific resistance. Vertex
    /// identities stay disjoint; their temperatures are never welded together.
    /// Partner order is immaterial: exact coordinates establish correspondence.
    Contact { partner: [usize; 3], resistance: f64 },
}

/// Exactly one declaration is required for every exterior face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundaryFace {
    pub vertices: [usize; 3],
    pub condition: BoundaryCondition,
}

/// Borrowed linear scalar problem. Source and conductivity have one value per tet.
#[derive(Debug, Clone, Copy)]
pub struct TetProblem<'a> {
    pub vertices: &'a [[f64; 3]],
    pub tets: &'a [[usize; 4]],
    pub conductivity: &'a [f64],
    pub source: &'a [f64],
    pub boundary: &'a [BoundaryFace],
}

/// Shared geometry/source/boundary view; the exact conductivity is never replaced.
#[derive(Clone, Copy)]
struct Problem<'a> {
    vertices: &'a [[f64; 3]],
    tets: &'a [[usize; 4]],
    conductivity: Conductivity<'a>,
    source: Source<'a>,
    boundary: &'a [BoundaryFace],
}
impl<'a> From<&TetProblem<'a>> for Problem<'a> {
    fn from(p: &TetProblem<'a>) -> Self {
        Self { vertices: p.vertices, tets: p.tets, conductivity: Conductivity::Scalar(p.conductivity),
            source: Source::Constant(p.source), boundary: p.boundary }
    }
}

/// Admission and work limits. CG is a bounded proposal, not a proof obligation.
#[derive(Debug, Clone, Copy)]
pub struct FluxBudget {
    pub max_cells: usize,
    pub max_iterations: usize,
}

impl Default for FluxBudget {
    fn default() -> Self {
        Self { max_cells: 65_536, max_iterations: 128 }
    }
}

/// No bound is returned on a refusal or cancellation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TetError {
    Invalid(&'static str),
    Unsupported(&'static str),
    Unbounded,
    Budget,
    Cancelled,
}
impl std::fmt::Display for TetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tetrahedral flux bound refused: {self:?}")
    }
}
impl std::error::Error for TetError {}

/// Bound on sqrt(integral grad(u-v).K.grad(u-v) + integral_R h(u-v)^2
/// + integral_contact jump(u-v)^2/resistance).
/// Does not include geometry/model/input uncertainty and is not a maximum bound.
#[derive(Debug, Clone)]
pub struct EnergyBound {
    pub energy_error_upper: f64,
    /// Enclosure of the computable majorant squared, NOT of the true error squared.
    pub majorant_squared: Iv,
    /// Outward upper contributions, including Robin faces and contact defects.
    /// A contact defect is assigned once to its canonical side's owning cell.
    pub cell_majorant_squared_upper: Vec<f64>,
    /// Correlated conservative face-flux enclosures, outward from each cell.
    /// Entry i is opposite the tet's vertex i. Independent choices from these
    /// boxes need not be conservative; the forest construction establishes existence.
    /// For affine sources these are the traces of RT0 plus a zero-normal local
    /// lifting; the full interior flux has divergence equal to the actual P1 source.
    pub outward_flux_integrals: Vec<[Iv; 4]>,
    pub proposal_iterations: usize,
}

fn poll(keep_going: &mut impl FnMut() -> bool) -> Result<(), TetError> {
    if keep_going() { Ok(()) } else { Err(TetError::Cancelled) }
}
fn midpoint(x: Iv) -> Result<f64, TetError> {
    if x.is_unbounded() { return Err(TetError::Unbounded); }
    let m = 0.5 * x.lo + 0.5 * x.hi;
    if m.is_finite() { Ok(m) } else { Err(TetError::Unbounded) }
}
fn signed(x: Iv, sign: f64) -> Iv { x.mul(Iv::point(sign)) }

/// Construct and integrate an equilibrated flux for an arbitrary conforming P1 field.
/// Cancellation is polled during geometry, proposal iterations, elimination and integration.
pub fn energy_bound(
    problem: &TetProblem<'_>,
    candidate: &[f64],
    budget: FluxBudget,
    mut keep_going: impl FnMut() -> bool,
) -> Result<EnergyBound, TetError> {
    energy_bound_impl(&Problem::from(problem), candidate, budget, &mut keep_going)
}

fn energy_bound_impl(
    problem: &Problem<'_>, candidate: &[f64], budget: FluxBudget,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<EnergyBound, TetError> {
    let (cells, faces) = build(problem, candidate, budget, keep_going)?;
    energy_bound_on(problem, candidate, &cells, &faces, budget, keep_going)
}

/// The same bound on geometry the caller has already built for `candidate`.
fn energy_bound_on(
    problem: &Problem<'_>, candidate: &[f64], cells: &[Cell], faces: &[Face], budget: FluxBudget,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<EnergyBound, TetError> {
    let (mut flux, proposal_iterations) = propose(problem, candidate, cells, faces, budget, keep_going)?;
    equilibrate(problem, cells, faces, &mut flux, keep_going)?;
    let mut total = Iv::zero();
    let mut contributions = Vec::with_capacity(cells.len());
    let mut outward = Vec::with_capacity(cells.len());
    for (e, cell) in cells.iter().enumerate() {
        poll(keep_going)?;
        let local = std::array::from_fn(|i| {
            let face = &faces[cell.faces[i]];
            signed(flux[cell.faces[i]], face.sign(e))
        });
        let defect = cell_defect(problem, e, cell, &local);
        let mut eta = problem.source.defect_integral(e, cell, &defect, problem.conductivity)?;
        for (i, &f) in cell.faces.iter().enumerate() {
            if let Some(BoundaryCondition::Robin { h, reference }) = faces[f].condition {
                let residual = robin_defect(&faces[f], h, reference, local[i], candidate);
                eta = eta.add(integral_square(&residual, faces[f].area, 12.0)
                    .div_pos(Iv::point(h)));
            }
            if let Some(BoundaryCondition::Contact { partner, resistance }) = faces[f].condition {
                // One shared flux with opposite outward signs. Count the
                // interface energy only once, not once for each solid.
                if faces[f].sides[0].0 == e {
                    let defect = contact_defect(&faces[f], partner, resistance, local[i], candidate);
                    eta = eta.add(integral_square(&defect, faces[f].area, 12.0)
                        .div_pos(Iv::point(resistance)));
                }
            }
        }
        if eta.is_unbounded() || eta.hi < 0.0 { return Err(TetError::Unbounded); }
        contributions.push(eta.hi);
        total = total.add(eta);
        outward.push(local);
    }
    poll(keep_going)?;
    let root = total.sqrt();
    if root.is_unbounded() { return Err(TetError::Unbounded); }
    Ok(EnergyBound {
        energy_error_upper: root.hi,
        majorant_squared: total,
        cell_majorant_squared_upper: contributions,
        outward_flux_integrals: outward,
        proposal_iterations,
    })
}

/// q+K grad v at the cell's corners, from its outward flux integrals. The part
/// of q that carries a source varying within the cell is not included.
fn cell_defect(problem: &Problem<'_>, e: usize, cell: &Cell, outward: &[Iv; 4]) -> [[Iv; 3]; 4] {
    let mut defect = [[Iv::zero(); 3]; 4];
    for (j, value) in defect.iter_mut().enumerate() {
        *value = problem.conductivity.apply(e, cell.gradient);
        for (i, integral) in outward.iter().enumerate() {
            let basis = scale(sub(cell.points[j], cell.points[i]),
                integral.div_pos(cell.volume.scale_pos(3.0)));
            for d in 0..3 { value[d] = value[d].add(basis[d]); }
        }
    }
    defect
}
/// q.n-h(v-u_ref) at the face's corners.
fn robin_defect(face: &Face, h: f64, reference: [f64; 3], outward: Iv, candidate: &[f64]) -> [Iv; 3] {
    let qn = outward.div_pos(face.area);
    std::array::from_fn(|j| {
        qn.sub(Iv::point(h).mul(Iv::point(candidate[face.vertices[j]]).sub(Iv::point(reference[j]))))
    })
}
/// R q.n-jump(v) at the face's corners.
fn contact_defect(face: &Face, partner: [usize; 3], resistance: f64, outward: Iv, candidate: &[f64]) -> [Iv; 3] {
    let jump = contact::jump(face, partner, candidate);
    let rq = outward.div_pos(face.area).mul(Iv::point(resistance));
    jump.map(|v| rq.sub(v))
}

/// Weighted graph projection improves the proposal. It is intentionally not
/// trusted: early CG termination is safe because exact forest repair follows.
///
/// A cooled or joined face has two proposals: the gradient beside it and its
/// own law, h(v-ref) or jump/R. The majorant charges a face flux f about
/// a(f-f_cells)^2 + b(f-f_law)^2 with a = V/(k A^2) and b = 1/(hA) or R/A, so
/// the start is their weighted mean and a+b is the face's resistance to change.
/// The gradient alone misses a weakly cooled metal part's flux by a large
/// factor, and 1/h then multiplies that error.
fn propose(
    problem: &Problem<'_>, candidate: &[f64], cells: &[Cell], faces: &[Face], budget: FluxBudget,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<(Vec<Iv>, usize), TetError> {
    let n = cells.len();
    let mut flux = Vec::with_capacity(faces.len());
    let mut weights = Vec::with_capacity(faces.len());
    let mut rhs = cells.iter().enumerate()
        .map(|(e, c)| midpoint(c.volume.mul(problem.source.mean(e)))).collect::<Result<Vec<_>, _>>()?;
    let mut diag = vec![0.0; n];
    for face in faces {
        poll(keep_going)?;
        let a = face.sides[0].0;
        let fixed = matches!(face.condition, Some(BoundaryCondition::Neumann(_)));
        let proposed = if let Some(BoundaryCondition::Neumann(q)) = face.condition {
            face.area.mul(Iv::point(q))
        } else {
            let mut q = problem.conductivity.flux_proposal(a, cells[a].gradient, face.normal_area)?;
            if let Some(&(b, _)) = face.sides.get(1) {
                q = 0.5 * q + 0.5 * problem.conductivity.flux_proposal(b, cells[b].gradient, face.normal_area)?;
            }
            Iv::point(q)
        };
        let resistance = face.sides.iter().map(|&(e, _)| {
            let k = problem.conductivity.normal_coefficient(e, face.normal_area, face.area)?;
            midpoint(cells[e].volume).map(|v| v / k)
        }).collect::<Result<Vec<_>, _>>()?.into_iter().sum::<f64>();
        let area = midpoint(face.area)?;
        let law = match face.condition {
            Some(BoundaryCondition::Robin { h, reference }) => Some((1.0 / h,
                (0..3).map(|i| candidate[face.vertices[i]] - reference[i]).sum::<f64>() / 3.0)),
            Some(BoundaryCondition::Contact { partner, resistance }) => Some((resistance,
                (0..3).map(|i| candidate[face.vertices[i]] - candidate[partner[i]]).sum::<f64>() / 3.0)),
            _ => None,
        };
        let (proposed, weight) = match law {
            _ if fixed => (proposed, 0.0),
            None => (proposed, area * area / resistance),
            Some((film, drop)) => {
                // film * area / resistance = b/a, without the squared areas.
                let b = film * area / resistance;
                let f = (midpoint(proposed)? + b * (area * drop / film)) / (1.0 + b);
                (Iv::point(f), area * area / (resistance + film * area))
            }
        };
        let f = midpoint(proposed)?;
        rhs[a] -= f;
        if let Some(&(b, _)) = face.sides.get(1) { rhs[b] += f; }
        if !weight.is_finite() || (!fixed && weight <= 0.0) || !f.is_finite() {
            return Err(TetError::Unbounded);
        }
        diag[a] += weight;
        if let Some(&(b, _)) = face.sides.get(1) { diag[b] += weight; }
        flux.push(proposed);
        weights.push(weight);
    }
    if diag.iter().any(|d| !d.is_finite() || *d <= 0.0) {
        return Err(TetError::Unsupported("each component needs a Dirichlet or positive Robin boundary"));
    }
    let apply = |x: &[f64]| {
        let mut y = vec![0.0; n];
        for (face, &w) in faces.iter().zip(&weights) {
            let a = face.sides[0].0;
            let b = face.sides.get(1).map(|s| s.0);
            let value = w * (x[a] - b.map_or(0.0, |b| x[b]));
            y[a] += value;
            if let Some(b) = b { y[b] -= value; }
        }
        y
    };
    let scalar = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a*b).sum::<f64>();
    let mut x = vec![0.0; n];
    let mut r = rhs;
    let mut p: Vec<_> = r.iter().zip(&diag).map(|(r, d)| r / d).collect();
    let mut rz = scalar(&r, &p);
    let initial = rz;
    let mut iterations = 0;
    for _ in 0..budget.max_iterations {
        poll(keep_going)?;
        if !rz.is_finite() || rz <= 0.0 || rz <= initial * 1e-24 { break; }
        let ap = apply(&p);
        let pap = scalar(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 { break; }
        let alpha = rz / pap;
        if !alpha.is_finite() { break; }
        for i in 0..n { x[i] += alpha*p[i]; r[i] -= alpha*ap[i]; }
        let z: Vec<_> = r.iter().zip(&diag).map(|(r, d)| r/d).collect();
        let next = scalar(&r, &z);
        let beta = next / rz;
        for i in 0..n { p[i] = z[i] + beta*p[i]; }
        rz = next;
        iterations += 1;
    }
    for ((face, &w), value) in faces.iter().zip(&weights).zip(&mut flux) {
        poll(keep_going)?;
        if w == 0.0 { continue; }
        let a = face.sides[0].0;
        let delta = w * (x[a] - face.sides.get(1).map_or(0.0, |s| x[s.0]));
        let proposed = midpoint(*value)? + delta;
        if !proposed.is_finite() { return Err(TetError::Unbounded); }
        *value = Iv::point(proposed);
    }
    Ok((flux, iterations))
}

fn equilibrate(
    problem: &Problem<'_>, cells: &[Cell], faces: &[Face], flux: &mut [Iv],
    keep_going: &mut impl FnMut() -> bool,
) -> Result<(), TetError> {
    let mut parent = vec![None; cells.len()];
    let mut order = Vec::with_capacity(cells.len());
    let mut queue = VecDeque::new();
    // Multi-root forest: each cell adjacent to a free exterior face can drain
    // directly. This shortens correction paths without trusting a PDE solve.
    for (f, face) in faces.iter().enumerate() {
        poll(keep_going)?;
        if face.sides.len() == 1 && !matches!(face.condition, Some(BoundaryCondition::Neumann(_))) {
            let e = face.sides[0].0;
            if parent[e].is_none() { parent[e] = Some(f); queue.push_back(e); }
        }
    }
    while let Some(e) = queue.pop_front() {
        poll(keep_going)?;
        order.push(e);
        for &f in &cells[e].faces {
            for &(other, _) in &faces[f].sides {
                if parent[other].is_none() {
                    parent[other] = Some(f);
                    queue.push_back(other);
                }
            }
        }
    }
    if order.len() != cells.len() {
        return Err(TetError::Unsupported("unanchored pure-Neumann component"));
    }
    for &e in order.iter().rev() {
        poll(keep_going)?;
        let pf = parent[e].ok_or(TetError::Invalid("missing forest parent"))?;
        let mut balance = cells[e].volume.mul(problem.source.mean(e));
        for &f in &cells[e].faces {
            if f != pf { balance = balance.sub(signed(flux[f], faces[f].sign(e))); }
        }
        flux[pf] = signed(balance, faces[pf].sign(e));
        if flux[pf].is_unbounded() { return Err(TetError::Unbounded); }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
