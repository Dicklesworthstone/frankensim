//! Independent consumer-side verification of tetrahedral equilibrated-flux
//! energy majorants, region-mean certificates, canonical BLAKE3 digests, and
//! conservative verdict aggregation.
//!
//! A producer returns `EnergyBound` / `RegionMeanBound` with its reconstructed
//! cellwise outward face fluxes (`outward_flux_integrals`). This module never
//! trusts the producer's majorant numbers, residual corrections, or forest
//! solve: it rebuilds geometry and conductivity tensors from the raw problem,
//! checks every shared interior/contact face for normal-flux continuity, every
//! Neumann face for exact trace agreement, every cell for exact divergence
//! equilibrium, global exterior conservation, recomputes the outward-rounded
//! Prager-Synge + Robin + Contact majorant, and constructs an independent
//! rooted-forest conservative witness to verify existence.

use std::collections::VecDeque;
use std::fmt;

use fs_blake3::{ContentHash, DomainHasher};

use crate::interval::{down, up};

use super::*;

/// Schema tag bound into sealed region-mean certificates.
pub const REGION_MEAN_CERTIFICATE_SCHEMA: &str = "fs-verify.tet.region-mean-certificate.v1";

const PROBLEM_DIGEST_DOMAIN: &str = "fs-verify/tet-affine-problem.v1";
const FUNCTIONAL_DIGEST_DOMAIN: &str = "fs-verify/tet-region-functional.v1";
const CANDIDATE_DIGEST_DOMAIN: &str = "fs-verify/tet-candidates.v1";
const EVIDENCE_DIGEST_DOMAIN: &str = "fs-verify/tet-region-mean-evidence.v1";

/// Fail-closed rejection produced by the independent consumer verifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsumerAuditError {
    /// Underlying geometry, conductivity, boundary, budget, arithmetic, or cancellation error.
    Problem(TetError),
    /// Canonical BLAKE3 identity or evidence digest disagreed with recomputed inputs/fields.
    DigestMismatch(&'static str),
    /// Declared schema, functional label, or selected cell set disagreed with expectations.
    FunctionalMismatch(&'static str),
    /// Presented flux or majorant arrays had invalid lengths or nonfinite/reversed bounds.
    MalformedCertificate(&'static str),
    /// Sum of outward face fluxes on `cell` did not enclose its exact volumetric source load.
    CellEquilibriumViolation {
        /// Zero-based tetrahedron index whose divergence equilibrium failed.
        cell: usize,
    },
    /// Opposite sides of shared interior or matching-contact `face` failed flux continuity.
    FaceFluxContinuityViolation {
        /// Zero-based extracted face index whose opposite normal traces disagreed.
        face: usize,
    },
    /// Exterior Neumann `face` flux did not enclose `q_N * area`.
    NeumannTraceViolation {
        /// Zero-based extracted face index whose Neumann trace disagreed.
        face: usize,
    },
    /// Sum of exterior non-contact fluxes failed to enclose total volumetric source load.
    GlobalConservationViolation,
    /// Claimed local or global energy majorant fell below outward recomputation.
    MajorantUnderstated {
        /// Cell index if a local squared contribution was understated, or `None` for global.
        cell: Option<usize>,
    },
    /// Independent rooted-forest conservative witness did not confirm the claimed bound.
    WitnessExistenceFailed,
    /// Claimed residual correction, remainder, volume, or goal enclosure was invalid/narrowed.
    GoalEnclosureInvalid(&'static str),
}

impl From<TetError> for ConsumerAuditError {
    fn from(error: TetError) -> Self {
        Self::Problem(error)
    }
}

impl fmt::Display for ConsumerAuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "independent tetrahedral flux audit rejected: {self:?}")
    }
}

impl std::error::Error for ConsumerAuditError {}

/// Independent consumer verification summary for one equilibrated energy bound.
#[derive(Debug, Clone)]
pub struct EnergyAuditReport {
    /// Outward-rounded majorant squared recomputed directly from presented face fluxes.
    pub recomputed_majorant_squared: Iv,
    /// Outward-rounded energy-error upper bound recomputed from presented face fluxes.
    pub recomputed_energy_error_upper: f64,
    /// Independent rooted-forest conservative witness energy-error upper bound.
    pub witness_energy_error_upper: f64,
    /// Number of tetrahedra whose local divergence and Prager-Synge terms passed.
    pub checked_cells: usize,
    /// Number of extracted faces (interior, exterior, and contact) checked.
    pub checked_faces: usize,
}

/// Sealed, tamper-evident region-mean certificate bound by canonical BLAKE3 digests.
#[derive(Debug, Clone)]
pub struct PresentedRegionMeanCertificate {
    /// Schema identifier (`REGION_MEAN_CERTIFICATE_SCHEMA`).
    pub schema: String,
    /// Producer crate version (`fs_verify::VERSION`).
    pub producer_version: String,
    /// Explicit functional label (e.g. region mean vs localized regularized peak).
    pub functional_label: String,
    /// Canonical BLAKE3 digest of geometry, conductivity tensors, sources, and BCs.
    pub problem_digest: ContentHash,
    /// Canonical BLAKE3 digest of the declared functional label and selected cells.
    pub functional_digest: ContentHash,
    /// Canonical BLAKE3 digest of the primal and dual candidate nodal fields.
    pub candidate_digest: ContentHash,
    /// Canonical BLAKE3 digest binding all identity digests, bounds, and flux arrays.
    pub evidence_digest: ContentHash,
    /// Claimed region-mean enclosure and underlying primal/dual equilibrated fluxes.
    pub bound: RegionMeanBound,
}

/// Independent consumer verification summary for a sealed region-mean certificate.
#[derive(Debug, Clone)]
pub struct RegionMeanAuditReport {
    /// Independent audit report for the primal equilibrated energy bound.
    pub primal: EnergyAuditReport,
    /// Independent audit report for the region-indicator dual equilibrated energy bound.
    pub dual: EnergyAuditReport,
    /// Recomputed outward continuum enclosure of the selected-region mean.
    pub recomputed_enclosure: Iv,
    /// Recomputed outward goal residual correction `l(z_h) - a(v, z_h)`.
    pub recomputed_residual_correction: Iv,
    /// Recomputed outward remainder upper bound `eta_primal * eta_dual`.
    pub recomputed_remainder_upper: f64,
    /// Verified canonical problem digest.
    pub problem_digest: ContentHash,
    /// Verified canonical functional digest.
    pub functional_digest: ContentHash,
    /// Verified canonical evidence digest.
    pub evidence_digest: ContentHash,
}

/// Conservative requirement verdict; `Indeterminate` never promotes to `Satisfied`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequirementVerdict {
    /// Verified upper bound is at or below the requirement limit with all terms bounded.
    Satisfied,
    /// Verified lower bound strictly exceeds the requirement limit.
    Violated,
    /// Missing (`NoData`), non-Verified (`Estimated`), or straddling bounds prevent closure.
    Indeterminate,
}

/// Status of an additive error or uncertainty term entering a requirement evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ErrorTermStatus {
    /// Rigorous outward interval contribution `[lower, upper]`.
    Verified {
        /// Rigorous lower contribution (may be negative or zero).
        lower: f64,
        /// Rigorous upper contribution (must be `>= lower`).
        upper: f64,
    },
    /// Non-certified estimate; cannot establish a `Verified` `Satisfied` verdict.
    Estimated {
        /// Estimated lower contribution.
        lower: f64,
        /// Estimated upper contribution.
        upper: f64,
    },
    /// Absent uncertainty/regularization/model-form bound; forces `Indeterminate` for `Satisfied`.
    NoData {
        /// Name of the missing error or uncertainty term.
        term: &'static str,
    },
}

/// Evaluate an upper-limit requirement `Q <= limit` conservatively from a Verified lower
/// bound, an optional Verified upper bound (`None` when a point-maximum barrier or
/// regularization gap is `NoData`), and any additional additive error/uncertainty terms.
#[must_use]
pub fn evaluate_upper_bound_requirement(
    enclosure_lower: f64,
    enclosure_upper: Option<f64>,
    extra_terms: &[ErrorTermStatus],
    limit: f64,
) -> RequirementVerdict {
    if !enclosure_lower.is_finite() || !limit.is_finite() {
        return RequirementVerdict::Indeterminate;
    }
    if let Some(upper) = enclosure_upper
        && (!upper.is_finite() || upper < enclosure_lower)
    {
        return RequirementVerdict::Indeterminate;
    }
    let mut all_verified = true;
    let mut extra_sum = Iv::zero();
    for &term in extra_terms {
        match term {
            ErrorTermStatus::Verified { lower, upper } => {
                if !lower.is_finite() || !upper.is_finite() || lower > upper {
                    return RequirementVerdict::Indeterminate;
                }
                extra_sum = extra_sum.add(Iv {
                    lo: lower,
                    hi: upper,
                });
            }
            ErrorTermStatus::Estimated { .. } | ErrorTermStatus::NoData { .. } => {
                all_verified = false;
            }
        }
    }
    if !all_verified || extra_sum.is_unbounded() {
        return RequirementVerdict::Indeterminate;
    }
    let total_lower = Iv::point(enclosure_lower).add(extra_sum);
    if !total_lower.is_unbounded() && total_lower.lo > limit {
        return RequirementVerdict::Violated;
    }
    let Some(upper) = enclosure_upper else {
        return RequirementVerdict::Indeterminate;
    };
    let total_upper = Iv::point(upper).add(extra_sum);
    if !total_upper.is_unbounded() && total_upper.hi <= limit {
        RequirementVerdict::Satisfied
    } else {
        RequirementVerdict::Indeterminate
    }
}

/// Conservatively combine independent requirement verdicts.
///
/// An empty slice is `Indeterminate` (fail-closed). Any `Violated` dominates;
/// any `Indeterminate` prevents `Satisfied`.
#[must_use]
pub fn aggregate_verdicts(verdicts: &[RequirementVerdict]) -> RequirementVerdict {
    if verdicts.is_empty() {
        return RequirementVerdict::Indeterminate;
    }
    let mut saw_indeterminate = false;
    for &verdict in verdicts {
        match verdict {
            RequirementVerdict::Violated => return RequirementVerdict::Violated,
            RequirementVerdict::Indeterminate => saw_indeterminate = true,
            RequirementVerdict::Satisfied => {}
        }
    }
    if saw_indeterminate {
        RequirementVerdict::Indeterminate
    } else {
        RequirementVerdict::Satisfied
    }
}

fn intervals_intersect(a: Iv, b: Iv) -> bool {
    !a.is_unbounded() && !b.is_unbounded() && a.lo <= b.hi && b.lo <= a.hi
}

fn encloses(outer: Iv, inner: Iv) -> bool {
    !outer.is_unbounded() && !inner.is_unbounded() && outer.lo <= inner.lo && outer.hi >= inner.hi
}

fn intersect_intervals(a: Iv, b: Iv) -> Option<Iv> {
    if a.is_unbounded() || b.is_unbounded() {
        return None;
    }
    let lo = a.lo.max(b.lo);
    let hi = a.hi.min(b.hi);
    (lo <= hi).then_some(Iv { lo, hi })
}

fn recover_centered_point(iv: Iv) -> Result<f64, TetError> {
    if iv.is_unbounded() {
        return Err(TetError::Unbounded);
    }
    if iv.lo.to_bits() == iv.hi.to_bits() {
        return Ok(iv.lo);
    }
    let u = up(iv.lo);
    let d = down(iv.hi);
    if u == 0.0 && d == 0.0 {
        return Ok(0.0);
    }
    if u.to_bits() == d.to_bits() {
        return Ok(u);
    }
    midpoint(iv)
}

fn cell_majorant_squared(
    problem: &Problem<'_>,
    candidate: &[f64],
    cell: &Cell,
    faces: &[Face],
    e: usize,
    local: [Iv; 4],
) -> Result<Iv, TetError> {
    let mut defect = [[Iv::zero(); 3]; 4];
    for (j, value) in defect.iter_mut().enumerate() {
        *value = problem.conductivity.apply(e, cell.gradient);
        for (i, integral) in local.iter().enumerate() {
            let basis = scale(
                sub(cell.points[j], cell.points[i]),
                integral.div_pos(cell.volume.scale_pos(3.0)),
            );
            for d in 0..3 {
                value[d] = value[d].add(basis[d]);
            }
        }
    }
    let mut eta = problem
        .source
        .defect_integral(e, cell, &defect, problem.conductivity)?;
    for (i, &f) in cell.faces.iter().enumerate() {
        if let Some(BoundaryCondition::Robin { h, reference }) = faces[f].condition {
            let qn = local[i].div_pos(faces[f].area);
            let residual = std::array::from_fn::<_, 3, _>(|j| {
                qn.sub(
                    Iv::point(h).mul(
                        Iv::point(candidate[faces[f].vertices[j]]).sub(Iv::point(reference[j])),
                    ),
                )
            });
            eta = eta.add(integral_square(&residual, faces[f].area, 12.0).div_pos(Iv::point(h)));
        }
        if let Some(BoundaryCondition::Contact {
            partner,
            resistance,
        }) = faces[f].condition
            && faces[f].sides[0].0 == e
        {
            let jump = contact::jump(&faces[f], partner, candidate);
            let rq = local[i]
                .div_pos(faces[f].area)
                .mul(Iv::point(resistance));
            let diff = jump.map(|v| rq.sub(v));
            eta = eta.add(
                integral_square(&diff, faces[f].area, 12.0).div_pos(Iv::point(resistance)),
            );
        }
    }
    if eta.is_unbounded() || eta.hi < 0.0 {
        return Err(TetError::Unbounded);
    }
    Ok(eta)
}

fn check_face_continuity(
    faces: &[Face],
    claimed: &EnergyBound,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<Vec<Iv>, ConsumerAuditError> {
    let mut common_flux = Vec::with_capacity(faces.len());
    for (f, face) in faces.iter().enumerate() {
        poll(keep_going)?;
        let (a, opp_a) = face.sides[0];
        let flux_a = claimed.outward_flux_integrals[a][opp_a];
        if face.sides.len() == 2 {
            let (b, opp_b) = face.sides[1];
            let flux_b = claimed.outward_flux_integrals[b][opp_b];
            let neg_b = Iv {
                lo: -flux_b.hi,
                hi: -flux_b.lo,
            };
            let shared = intersect_intervals(flux_a, neg_b)
                .ok_or(ConsumerAuditError::FaceFluxContinuityViolation { face: f })?;
            common_flux.push(shared);
        } else if let Some(BoundaryCondition::Neumann(q)) = face.condition {
            let expected = face.area.mul(Iv::point(q));
            if expected.is_unbounded() {
                return Err(TetError::Unbounded.into());
            }
            let matched = intersect_intervals(flux_a, expected)
                .ok_or(ConsumerAuditError::NeumannTraceViolation { face: f })?;
            common_flux.push(matched);
        } else {
            common_flux.push(flux_a);
        }
    }
    Ok(common_flux)
}

fn independent_witness_check(
    problem: &Problem<'_>,
    candidate: &[f64],
    cells: &[Cell],
    faces: &[Face],
    common_flux: &[Iv],
    claimed_upper: f64,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<f64, ConsumerAuditError> {
    let mut parent = vec![None; cells.len()];
    let mut order = Vec::with_capacity(cells.len());
    let mut queue = VecDeque::new();
    for (f, face) in faces.iter().enumerate() {
        poll(keep_going)?;
        if face.sides.len() == 1
            && !matches!(face.condition, Some(BoundaryCondition::Neumann(_)))
        {
            let e = face.sides[0].0;
            if parent[e].is_none() {
                parent[e] = Some(f);
                queue.push_back(e);
            }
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
        return Err(TetError::Unsupported("unanchored pure-Neumann component").into());
    }
    let mut is_tree_face = vec![false; faces.len()];
    for &pf in &parent {
        if let Some(f) = pf {
            is_tree_face[f] = true;
        }
    }
    let mut witness_flux = Vec::with_capacity(faces.len());
    for (f, face) in faces.iter().enumerate() {
        poll(keep_going)?;
        let val = if let Some(BoundaryCondition::Neumann(q)) = face.condition {
            face.area.mul(Iv::point(q))
        } else if is_tree_face[f] {
            Iv::zero()
        } else {
            Iv::point(recover_centered_point(common_flux[f])?)
        };
        if val.is_unbounded() {
            return Err(TetError::Unbounded.into());
        }
        witness_flux.push(val);
    }
    for &e in order.iter().rev() {
        poll(keep_going)?;
        let pf = parent[e].ok_or(TetError::Invalid("missing forest parent"))?;
        let mut balance = cells[e].volume.mul(problem.source.mean(e));
        for &f in &cells[e].faces {
            if f != pf {
                balance = balance.sub(signed(witness_flux[f], faces[f].sign(e)));
            }
        }
        witness_flux[pf] = signed(balance, faces[pf].sign(e));
        if witness_flux[pf].is_unbounded() {
            return Err(TetError::Unbounded.into());
        }
    }
    let all_tree_contained = faces.iter().enumerate().all(|(f, _)| {
        !is_tree_face[f] || encloses(common_flux[f], witness_flux[f])
    });
    let mut witness_total = Iv::zero();
    for (e, cell) in cells.iter().enumerate() {
        poll(keep_going)?;
        let local = std::array::from_fn(|i| {
            let f = cell.faces[i];
            signed(witness_flux[f], faces[f].sign(e))
        });
        let eta = cell_majorant_squared(problem, candidate, cell, faces, e, local)?;
        witness_total = witness_total.add(eta);
    }
    let witness_root = witness_total.sqrt();
    if witness_root.is_unbounded() {
        return Err(TetError::Unbounded.into());
    }
    if !all_tree_contained && witness_root.hi > claimed_upper {
        return Err(ConsumerAuditError::WitnessExistenceFailed);
    }
    Ok(witness_root.hi)
}

pub(super) fn verify_energy_bound_impl(
    problem: &Problem<'_>,
    candidate: &[f64],
    claimed: &EnergyBound,
    budget: FluxBudget,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<EnergyAuditReport, ConsumerAuditError> {
    let (cells, faces) = build(problem, candidate, budget, keep_going)?;
    if claimed.outward_flux_integrals.len() != cells.len()
        || claimed.cell_majorant_squared_upper.len() != cells.len()
    {
        return Err(ConsumerAuditError::MalformedCertificate(
            "claimed flux or majorant vector length disagrees with mesh cell count",
        ));
    }
    if claimed.majorant_squared.is_unbounded()
        || !claimed.energy_error_upper.is_finite()
        || claimed.energy_error_upper < 0.0
    {
        return Err(ConsumerAuditError::MalformedCertificate(
            "claimed global energy bound is nonfinite or negative",
        ));
    }
    for e in 0..cells.len() {
        poll(keep_going)?;
        if !claimed.cell_majorant_squared_upper[e].is_finite()
            || claimed.cell_majorant_squared_upper[e] < 0.0
            || claimed.outward_flux_integrals[e]
                .iter()
                .any(Iv::is_unbounded)
        {
            return Err(ConsumerAuditError::MalformedCertificate(
                "claimed cell flux or majorant entry is unbounded or negative",
            ));
        }
    }

    let common_flux = check_face_continuity(&faces, claimed, keep_going)?;

    let mut total_source = Iv::zero();
    let mut total_exterior_flux = Iv::zero();
    let mut total_majorant = Iv::zero();
    for (e, cell) in cells.iter().enumerate() {
        poll(keep_going)?;
        let local = claimed.outward_flux_integrals[e];
        let div_sum = local[0].add(local[1]).add(local[2]).add(local[3]);
        let cell_load = cell.volume.mul(problem.source.mean(e));
        if div_sum.is_unbounded() || cell_load.is_unbounded() {
            return Err(TetError::Unbounded.into());
        }
        if !intervals_intersect(div_sum, cell_load) {
            return Err(ConsumerAuditError::CellEquilibriumViolation { cell: e });
        }
        total_source = total_source.add(cell_load);
        for (i, &f) in cell.faces.iter().enumerate() {
            if faces[f].sides.len() == 1 {
                total_exterior_flux = total_exterior_flux.add(local[i]);
            }
        }
        let eta = cell_majorant_squared(problem, candidate, cell, &faces, e, local)?;
        if claimed.cell_majorant_squared_upper[e] < eta.hi {
            return Err(ConsumerAuditError::MajorantUnderstated { cell: Some(e) });
        }
        total_majorant = total_majorant.add(eta);
    }
    if !intervals_intersect(total_exterior_flux, total_source) {
        return Err(ConsumerAuditError::GlobalConservationViolation);
    }
    let root = total_majorant.sqrt();
    if root.is_unbounded() {
        return Err(TetError::Unbounded.into());
    }
    if claimed.majorant_squared.hi < total_majorant.hi || claimed.energy_error_upper < root.hi {
        return Err(ConsumerAuditError::MajorantUnderstated { cell: None });
    }
    let witness_energy_error_upper = independent_witness_check(
        problem,
        candidate,
        &cells,
        &faces,
        &common_flux,
        claimed.energy_error_upper,
        keep_going,
    )?;
    Ok(EnergyAuditReport {
        recomputed_majorant_squared: total_majorant,
        recomputed_energy_error_upper: root.hi,
        witness_energy_error_upper,
        checked_cells: cells.len(),
        checked_faces: faces.len(),
    })
}

/// Independently verify a claimed equilibrated-flux `EnergyBound` against the raw
/// `AffineSourceTetProblem` and conforming P1 `candidate`.
///
/// Rejects any single-patch divergence violation, shared interior/contact face
/// discontinuity, Neumann trace mismatch, global conservation imbalance,
/// understated cell/global majorant, or unverified conservative witness.
pub fn verify_energy_bound_independently(
    problem: &AffineSourceTetProblem<'_>,
    candidate: &[f64],
    claimed: &EnergyBound,
    budget: FluxBudget,
    mut keep_going: impl FnMut() -> bool,
) -> Result<EnergyAuditReport, ConsumerAuditError> {
    let tensors = problem.prepare(budget, &mut keep_going)?;
    verify_energy_bound_impl(
        &problem.problem(&tensors),
        candidate,
        claimed,
        budget,
        &mut keep_going,
    )
}

fn hash_usize(h: &mut DomainHasher, v: usize) {
    h.update(&(v as u64).to_le_bytes());
}

fn hash_f64(h: &mut DomainHasher, v: f64) {
    let bits = if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    };
    h.update(&bits.to_le_bytes());
}

fn hash_iv(h: &mut DomainHasher, iv: Iv) {
    hash_f64(h, iv.lo);
    hash_f64(h, iv.hi);
}

fn hash_energy_bound(h: &mut DomainHasher, bound: &EnergyBound) {
    hash_f64(h, bound.energy_error_upper);
    hash_iv(h, bound.majorant_squared);
    hash_usize(h, bound.cell_majorant_squared_upper.len());
    for &c in &bound.cell_majorant_squared_upper {
        hash_f64(h, c);
    }
    hash_usize(h, bound.outward_flux_integrals.len());
    for cell_flux in &bound.outward_flux_integrals {
        for &iv in cell_flux {
            hash_iv(h, iv);
        }
    }
    hash_usize(h, bound.proposal_iterations);
}

fn compute_problem_digest(problem: &AffineSourceTetProblem<'_>) -> ContentHash {
    let mut h = DomainHasher::new(PROBLEM_DIGEST_DOMAIN);
    hash_usize(&mut h, problem.vertices.len());
    for p in problem.vertices {
        for &x in p {
            hash_f64(&mut h, x);
        }
    }
    hash_usize(&mut h, problem.tets.len());
    for tet in problem.tets {
        for &v in tet {
            hash_usize(&mut h, v);
        }
    }
    hash_usize(&mut h, problem.conductivity.len());
    for k in problem.conductivity {
        for row in k {
            for &entry in row {
                hash_f64(&mut h, entry);
            }
        }
    }
    hash_usize(&mut h, problem.source.len());
    for s in problem.source {
        for &val in s {
            hash_f64(&mut h, val);
        }
    }
    let mut canonical_boundary: Vec<([usize; 3], BoundaryCondition)> = problem
        .boundary
        .iter()
        .map(|face| {
            let mut order = [0usize, 1, 2];
            order.sort_by_key(|&i| face.vertices[i]);
            let key = order.map(|i| face.vertices[i]);
            let cond = match face.condition {
                BoundaryCondition::Dirichlet(vals) => {
                    BoundaryCondition::Dirichlet(order.map(|i| vals[i]))
                }
                BoundaryCondition::Neumann(q) => BoundaryCondition::Neumann(q),
                BoundaryCondition::Robin { h: htc, reference } => BoundaryCondition::Robin {
                    h: htc,
                    reference: order.map(|i| reference[i]),
                },
                BoundaryCondition::Contact {
                    mut partner,
                    resistance,
                } => {
                    partner.sort_unstable();
                    BoundaryCondition::Contact {
                        partner,
                        resistance,
                    }
                }
            };
            (key, cond)
        })
        .collect();
    canonical_boundary.sort_by_key(|(key, _)| *key);
    hash_usize(&mut h, canonical_boundary.len());
    for (key, cond) in canonical_boundary {
        for v in key {
            hash_usize(&mut h, v);
        }
        match cond {
            BoundaryCondition::Dirichlet(vals) => {
                h.update(&[0u8]);
                for v in vals {
                    hash_f64(&mut h, v);
                }
            }
            BoundaryCondition::Neumann(q) => {
                h.update(&[1u8]);
                hash_f64(&mut h, q);
            }
            BoundaryCondition::Robin { h: htc, reference } => {
                h.update(&[2u8]);
                hash_f64(&mut h, htc);
                for v in reference {
                    hash_f64(&mut h, v);
                }
            }
            BoundaryCondition::Contact {
                partner,
                resistance,
            } => {
                h.update(&[3u8]);
                for v in partner {
                    hash_usize(&mut h, v);
                }
                hash_f64(&mut h, resistance);
            }
        }
    }
    h.finalize()
}

fn compute_functional_digest(
    functional_label: &str,
    selection: &RegionMeanSelection,
) -> ContentHash {
    let mut h = DomainHasher::new(FUNCTIONAL_DIGEST_DOMAIN);
    hash_usize(&mut h, functional_label.len());
    h.update(functional_label.as_bytes());
    hash_usize(&mut h, selection.domain_cell_count());
    hash_usize(&mut h, selection.cells().len());
    for &cell in selection.cells() {
        hash_usize(&mut h, cell);
    }
    h.finalize()
}

fn compute_candidate_digest(candidate: &[f64], dual_candidate: &[f64]) -> ContentHash {
    let mut h = DomainHasher::new(CANDIDATE_DIGEST_DOMAIN);
    hash_usize(&mut h, candidate.len());
    for &v in candidate {
        hash_f64(&mut h, v);
    }
    hash_usize(&mut h, dual_candidate.len());
    for &v in dual_candidate {
        hash_f64(&mut h, v);
    }
    h.finalize()
}

fn compute_evidence_digest(
    schema: &str,
    producer_version: &str,
    problem_digest: ContentHash,
    functional_digest: ContentHash,
    candidate_digest: ContentHash,
    bound: &RegionMeanBound,
) -> ContentHash {
    let mut h = DomainHasher::new(EVIDENCE_DIGEST_DOMAIN);
    hash_usize(&mut h, schema.len());
    h.update(schema.as_bytes());
    hash_usize(&mut h, producer_version.len());
    h.update(producer_version.as_bytes());
    h.update(problem_digest.as_bytes());
    h.update(functional_digest.as_bytes());
    h.update(candidate_digest.as_bytes());
    hash_iv(&mut h, bound.region_volume);
    hash_iv(&mut h, bound.enclosure);
    hash_iv(&mut h, bound.candidate_mean);
    hash_iv(&mut h, bound.integral.enclosure);
    hash_iv(&mut h, bound.integral.candidate_value);
    hash_iv(&mut h, bound.integral.residual_correction);
    hash_f64(&mut h, bound.integral.remainder_upper);
    hash_iv(&mut h, bound.integral.domain_volume);
    hash_energy_bound(&mut h, &bound.integral.primal);
    hash_energy_bound(&mut h, &bound.integral.dual);
    h.finalize()
}

/// Seal a `RegionMeanBound` into a tamper-evident `PresentedRegionMeanCertificate`
/// bound by canonical BLAKE3 digests over the problem, functional, candidates,
/// and all flux/bound fields.
#[must_use]
pub fn seal_region_mean_certificate(
    problem: &AffineSourceTetProblem<'_>,
    candidate: &[f64],
    dual_candidate: &[f64],
    bound: RegionMeanBound,
    functional_label: impl Into<String>,
) -> PresentedRegionMeanCertificate {
    let schema = REGION_MEAN_CERTIFICATE_SCHEMA.to_string();
    let producer_version = crate::VERSION.to_string();
    let functional_label = functional_label.into();
    let problem_digest = compute_problem_digest(problem);
    let functional_digest = compute_functional_digest(&functional_label, &bound.selection);
    let candidate_digest = compute_candidate_digest(candidate, dual_candidate);
    let evidence_digest = compute_evidence_digest(
        &schema,
        &producer_version,
        problem_digest,
        functional_digest,
        candidate_digest,
        &bound,
    );
    PresentedRegionMeanCertificate {
        schema,
        producer_version,
        functional_label,
        problem_digest,
        functional_digest,
        candidate_digest,
        evidence_digest,
        bound,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn verify_goal_enclosure(
    problem: &AffineSourceTetProblem<'_>,
    primal_problem: &Problem<'_>,
    dual_problem: &Problem<'_>,
    candidate: &[f64],
    dual_candidate: &[f64],
    expected_selection: &RegionMeanSelection,
    selected_mask: &[bool],
    primal: &EnergyAuditReport,
    dual: &EnergyAuditReport,
    presented: &RegionMeanBound,
    budget: FluxBudget,
    keep_going: &mut impl FnMut() -> bool,
) -> Result<(Iv, Iv, f64), ConsumerAuditError> {
    let (cells, faces) = build(primal_problem, candidate, budget, keep_going)?;
    let (dual_cells, _) = build(dual_problem, dual_candidate, budget, keep_going)?;

    let mut region_volume = Iv::zero();
    for &cell in expected_selection.cells() {
        poll(keep_going)?;
        region_volume = region_volume.add(cells[cell].volume);
    }
    let mut domain_volume = Iv::zero();
    let mut candidate_value = Iv::zero();
    let mut residual = Iv::zero();
    for (e, cell) in cells.iter().enumerate() {
        poll(keep_going)?;
        let u = problem.tets[e].map(|i| Iv::point(candidate[i]));
        let z = problem.tets[e].map(|i| Iv::point(dual_candidate[i]));
        domain_volume = domain_volume.add(cell.volume);
        if selected_mask[e] {
            candidate_value = candidate_value.add(goal::linear_integral(&u, cell.volume));
        }
        residual = residual
            .add(primal_problem.source.load(e, &z, cell.volume))
            .sub(primal_problem.conductivity.bilinear_integral(
                e,
                cell.gradient,
                dual_cells[e].gradient,
                cell.volume,
            ));
    }
    for face in &faces {
        poll(keep_going)?;
        let z = face.vertices.map(|i| Iv::point(dual_candidate[i]));
        match face.condition {
            Some(BoundaryCondition::Neumann(q)) => {
                residual = residual.sub(goal::linear_integral(&z, face.area).mul(Iv::point(q)));
            }
            Some(BoundaryCondition::Robin { h, reference }) => {
                let departure = std::array::from_fn::<_, 3, _>(|i| {
                    Iv::point(candidate[face.vertices[i]]).sub(Iv::point(reference[i]))
                });
                residual = residual
                    .sub(goal::product_integral(&departure, &z, face.area).mul(Iv::point(h)));
            }
            Some(BoundaryCondition::Contact {
                partner,
                resistance,
            }) => {
                let primal_jump = contact::jump(face, partner, candidate);
                let dual_jump = contact::jump(face, partner, dual_candidate);
                residual = residual.sub(
                    goal::product_integral(&primal_jump, &dual_jump, face.area)
                        .div_pos(Iv::point(resistance)),
                );
            }
            _ => {}
        }
    }
    let remainder = Iv::point(primal.recomputed_energy_error_upper)
        .mul(Iv::point(dual.recomputed_energy_error_upper));
    let integral_enclosure = candidate_value.add(residual).add(Iv {
        lo: -remainder.hi,
        hi: remainder.hi,
    });
    let recomputed_enclosure = integral_enclosure.div_pos(region_volume);
    let recomputed_candidate_mean = candidate_value.div_pos(region_volume);
    if [
        region_volume,
        domain_volume,
        candidate_value,
        residual,
        remainder,
        integral_enclosure,
        recomputed_enclosure,
        recomputed_candidate_mean,
    ]
    .iter()
    .any(Iv::is_unbounded)
        || region_volume.lo <= 0.0
        || domain_volume.lo <= 0.0
    {
        return Err(TetError::Unbounded.into());
    }
    if !encloses(presented.region_volume, region_volume) {
        return Err(ConsumerAuditError::GoalEnclosureInvalid(
            "claimed region volume fails to enclose recomputed volume",
        ));
    }
    if !encloses(presented.integral.domain_volume, domain_volume) {
        return Err(ConsumerAuditError::GoalEnclosureInvalid(
            "claimed domain volume fails to enclose recomputed volume",
        ));
    }
    if !encloses(presented.integral.candidate_value, candidate_value) {
        return Err(ConsumerAuditError::GoalEnclosureInvalid(
            "claimed candidate integral fails to enclose recomputed integral",
        ));
    }
    if !encloses(presented.candidate_mean, recomputed_candidate_mean) {
        return Err(ConsumerAuditError::GoalEnclosureInvalid(
            "claimed candidate mean fails to enclose recomputed mean",
        ));
    }
    if !encloses(presented.integral.residual_correction, residual) {
        return Err(ConsumerAuditError::GoalEnclosureInvalid(
            "claimed residual correction fails to enclose recomputed residual",
        ));
    }
    if !presented.integral.remainder_upper.is_finite()
        || presented.integral.remainder_upper < remainder.hi
    {
        return Err(ConsumerAuditError::GoalEnclosureInvalid(
            "claimed remainder upper bound is understated",
        ));
    }
    if !encloses(presented.integral.enclosure, integral_enclosure)
        || !encloses(presented.enclosure, recomputed_enclosure)
    {
        return Err(ConsumerAuditError::GoalEnclosureInvalid(
            "claimed region-mean enclosure fails to enclose recomputed interval",
        ));
    }
    Ok((recomputed_enclosure, residual, remainder.hi))
}

/// Independently verify a sealed `PresentedRegionMeanCertificate`.
///
/// Mutating the QoI label/selection, mesh, conductivity, source, boundary/contact
/// conditions, primal or dual candidates, any single-patch flux, cell/global
/// majorants, residual correction, remainder, enclosure, schema, version, or
/// any digest byte causes fail-closed rejection.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn verify_region_mean_certificate(
    problem: &AffineSourceTetProblem<'_>,
    candidate: &[f64],
    dual_candidate: &[f64],
    expected_selection: &RegionMeanSelection,
    expected_functional_label: &str,
    presented: &PresentedRegionMeanCertificate,
    budget: FluxBudget,
    mut keep_going: impl FnMut() -> bool,
) -> Result<RegionMeanAuditReport, ConsumerAuditError> {
    poll(&mut keep_going)?;
    if presented.schema != REGION_MEAN_CERTIFICATE_SCHEMA {
        return Err(ConsumerAuditError::FunctionalMismatch(
            "certificate schema mismatch",
        ));
    }
    if presented.functional_label != expected_functional_label {
        return Err(ConsumerAuditError::FunctionalMismatch(
            "functional label mismatch",
        ));
    }
    if presented.bound.selection != *expected_selection {
        return Err(ConsumerAuditError::FunctionalMismatch(
            "selected region cell set mismatch",
        ));
    }
    let problem_digest = compute_problem_digest(problem);
    if presented.problem_digest != problem_digest {
        return Err(ConsumerAuditError::DigestMismatch(
            "problem digest mismatch",
        ));
    }
    let functional_digest =
        compute_functional_digest(expected_functional_label, expected_selection);
    if presented.functional_digest != functional_digest {
        return Err(ConsumerAuditError::DigestMismatch(
            "functional digest mismatch",
        ));
    }
    let candidate_digest = compute_candidate_digest(candidate, dual_candidate);
    if presented.candidate_digest != candidate_digest {
        return Err(ConsumerAuditError::DigestMismatch(
            "candidate digest mismatch",
        ));
    }
    let evidence_digest = compute_evidence_digest(
        &presented.schema,
        &presented.producer_version,
        problem_digest,
        functional_digest,
        candidate_digest,
        &presented.bound,
    );
    if presented.evidence_digest != evidence_digest {
        return Err(ConsumerAuditError::DigestMismatch(
            "evidence digest mismatch",
        ));
    }

    let tensors = problem.prepare(budget, &mut keep_going)?;
    let primal_problem = problem.problem(&tensors);
    let primal = verify_energy_bound_impl(
        &primal_problem,
        candidate,
        &presented.bound.integral.primal,
        budget,
        &mut keep_going,
    )?;

    let mut weights = vec![0.0; problem.tets.len()];
    let mut selected_mask = vec![false; problem.tets.len()];
    for &cell in expected_selection.cells() {
        poll(&mut keep_going)?;
        if cell >= problem.tets.len() {
            return Err(TetError::Invalid("region cell out of range").into());
        }
        weights[cell] = 1.0;
        selected_mask[cell] = true;
    }
    let mut dual_boundary = Vec::with_capacity(problem.boundary.len());
    for face in problem.boundary {
        poll(&mut keep_going)?;
        dual_boundary.push(BoundaryFace {
            vertices: face.vertices,
            condition: match face.condition {
                BoundaryCondition::Dirichlet(_) => BoundaryCondition::Dirichlet([0.0; 3]),
                BoundaryCondition::Neumann(_) => BoundaryCondition::Neumann(0.0),
                BoundaryCondition::Robin { h, .. } => BoundaryCondition::Robin {
                    h,
                    reference: [0.0; 3],
                },
                BoundaryCondition::Contact {
                    partner,
                    resistance,
                } => BoundaryCondition::Contact {
                    partner,
                    resistance,
                },
            },
        });
    }
    let dual_problem = Problem {
        source: Source::Constant(&weights),
        boundary: &dual_boundary,
        ..primal_problem
    };
    let dual = verify_energy_bound_impl(
        &dual_problem,
        dual_candidate,
        &presented.bound.integral.dual,
        budget,
        &mut keep_going,
    )?;

    let (recomputed_enclosure, recomputed_residual_correction, recomputed_remainder_upper) =
        verify_goal_enclosure(
            problem,
            &primal_problem,
            &dual_problem,
            candidate,
            dual_candidate,
            expected_selection,
            &selected_mask,
            &primal,
            &dual,
            &presented.bound,
            budget,
            &mut keep_going,
        )?;

    Ok(RegionMeanAuditReport {
        primal,
        dual,
        recomputed_enclosure,
        recomputed_residual_correction,
        recomputed_remainder_upper,
        problem_digest,
        functional_digest,
        evidence_digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct UnitCubeFixture {
        vertices: Vec<[f64; 3]>,
        tets: Vec<[usize; 4]>,
        conductivity: Vec<ConductivityTensor>,
        source: Vec<[f64; 4]>,
        boundary: Vec<BoundaryFace>,
        candidate: Vec<f64>,
        dual_candidate: Vec<f64>,
    }

    impl UnitCubeFixture {
        fn new() -> Self {
            let vertices: Vec<[f64; 3]> = (0..8)
                .map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64])
                .collect();
            let mut tets = Vec::new();
            for axes in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let mut tet = [0usize; 4];
                for (i, axis) in axes.into_iter().enumerate() {
                    tet[i + 1] = tet[i] | (1 << axis);
                }
                tets.push(tet);
            }
            let conductivity = vec![[[2.0, 0.25, 0.0], [0.25, 3.0, 0.0], [0.0, 0.0, 4.0]]; tets.len()];
            let source = tets
                .iter()
                .map(|tet| tet.map(|v| 6.0 * vertices[v][0]))
                .collect();
            let mut incidence = BTreeMap::<[usize; 3], usize>::new();
            for tet in &tets {
                for opposite in 0..4 {
                    let mut f = [0usize; 3];
                    let mut slot = 0;
                    for (i, &v) in tet.iter().enumerate() {
                        if i != opposite {
                            f[slot] = v;
                            slot += 1;
                        }
                    }
                    f.sort_unstable();
                    *incidence.entry(f).or_default() += 1;
                }
            }
            let mut boundary = Vec::new();
            for (face, count) in incidence {
                if count != 1 {
                    continue;
                }
                let on_x0 = face.iter().all(|&v| vertices[v][0] == 0.0);
                let on_x1 = face
                    .iter()
                    .all(|&v| vertices[v][0].to_bits() == 1.0_f64.to_bits());
                let condition = if on_x0 {
                    BoundaryCondition::Dirichlet([300.0; 3])
                } else if on_x1 {
                    BoundaryCondition::Robin {
                        h: 5.0,
                        reference: [300.0; 3],
                    }
                } else {
                    BoundaryCondition::Neumann(0.0)
                };
                boundary.push(BoundaryFace {
                    vertices: face,
                    condition,
                });
            }
            let candidate = vertices.iter().map(|p| 300.0 + 1.5 * p[0]).collect();
            let dual_candidate = vertices.iter().map(|p| 0.25 * p[0]).collect();
            Self {
                vertices,
                tets,
                conductivity,
                source,
                boundary,
                candidate,
                dual_candidate,
            }
        }

        fn problem(&self) -> AffineSourceTetProblem<'_> {
            AffineSourceTetProblem {
                vertices: &self.vertices,
                tets: &self.tets,
                conductivity: &self.conductivity,
                source: &self.source,
                boundary: &self.boundary,
            }
        }
    }

    #[test]
    fn independent_energy_audit_passes_clean_and_rejects_corrupt_one_patch() {
        let fx = UnitCubeFixture::new();
        let problem = fx.problem();
        let bound = affine_source_energy_bound(
            &problem,
            &fx.candidate,
            FluxBudget::default(),
            || true,
        )
        .unwrap();
        let report = verify_energy_bound_independently(
            &problem,
            &fx.candidate,
            &bound,
            FluxBudget::default(),
            || true,
        )
        .unwrap();
        assert_eq!(report.checked_cells, fx.tets.len());
        assert!(report.recomputed_energy_error_upper <= bound.energy_error_upper);
        assert!(report.witness_energy_error_upper <= bound.energy_error_upper);

        // Corrupt-one-patch falsifier 1: perturb ONE face flux on ONE cell.
        let mut corrupt_one = bound.clone();
        corrupt_one.outward_flux_integrals[0][0] =
            corrupt_one.outward_flux_integrals[0][0].add(Iv::point(1e-6));
        let err = verify_energy_bound_independently(
            &problem,
            &fx.candidate,
            &corrupt_one,
            FluxBudget::default(),
            || true,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            ConsumerAuditError::FaceFluxContinuityViolation { .. }
                | ConsumerAuditError::CellEquilibriumViolation { .. }
                | ConsumerAuditError::NeumannTraceViolation { .. }
        ));

        // Corrupt-one-patch falsifier 2: shrink claimed global bound by 1e-9.
        let mut understated = bound.clone();
        understated.energy_error_upper = down(bound.energy_error_upper);
        assert!(matches!(
            verify_energy_bound_independently(
                &problem,
                &fx.candidate,
                &understated,
                FluxBudget::default(),
                || true,
            ),
            Err(ConsumerAuditError::MajorantUnderstated { cell: None })
        ));

        // Corrupt-one-patch falsifier 3: shrink one cell majorant contribution.
        let mut cell_under = bound.clone();
        cell_under.cell_majorant_squared_upper[0] *= 0.5;
        assert!(matches!(
            verify_energy_bound_independently(
                &problem,
                &fx.candidate,
                &cell_under,
                FluxBudget::default(),
                || true,
            ),
            Err(ConsumerAuditError::MajorantUnderstated { cell: Some(0) })
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sealed_certificate_rejects_every_input_flux_qoi_and_digest_mutation() {
        let fx = UnitCubeFixture::new();
        let problem = fx.problem();
        let selection = RegionMeanSelection::new(
            fx.tets.len(),
            &[0, 1, 2],
            FluxBudget::default(),
            || true,
        )
        .unwrap();
        let bound = problem
            .region_mean_bound(
                &fx.candidate,
                &fx.dual_candidate,
                &selection,
                FluxBudget::default(),
                || true,
            )
            .unwrap();
        let cert = seal_region_mean_certificate(
            &problem,
            &fx.candidate,
            &fx.dual_candidate,
            bound,
            "region-volume-mean-temperature",
        );
        let audit = verify_region_mean_certificate(
            &problem,
            &fx.candidate,
            &fx.dual_candidate,
            &selection,
            "region-volume-mean-temperature",
            &cert,
            FluxBudget::default(),
            || true,
        )
        .unwrap();
        assert!(encloses(cert.bound.enclosure, audit.recomputed_enclosure));

        // 1. Mutate QoI label.
        assert!(matches!(
            verify_region_mean_certificate(
                &problem,
                &fx.candidate,
                &fx.dual_candidate,
                &selection,
                "temperature-max",
                &cert,
                FluxBudget::default(),
                || true,
            ),
            Err(ConsumerAuditError::FunctionalMismatch(_))
        ));

        // 2. Mutate QoI cell selection.
        let other_selection = RegionMeanSelection::new(
            fx.tets.len(),
            &[0, 1],
            FluxBudget::default(),
            || true,
        )
        .unwrap();
        assert!(matches!(
            verify_region_mean_certificate(
                &problem,
                &fx.candidate,
                &fx.dual_candidate,
                &other_selection,
                "region-volume-mean-temperature",
                &cert,
                FluxBudget::default(),
                || true,
            ),
            Err(ConsumerAuditError::FunctionalMismatch(_))
        ));

        // 3. Mutate conductivity by 1 ULP.
        let mut mut_k = fx.conductivity.clone();
        mut_k[0][0][0] = up(mut_k[0][0][0]);
        let bad_k = AffineSourceTetProblem {
            conductivity: &mut_k,
            ..problem
        };
        assert!(matches!(
            verify_region_mean_certificate(
                &bad_k,
                &fx.candidate,
                &fx.dual_candidate,
                &selection,
                "region-volume-mean-temperature",
                &cert,
                FluxBudget::default(),
                || true,
            ),
            Err(ConsumerAuditError::DigestMismatch("problem digest mismatch"))
        ));

        // 4. Mutate source.
        let mut mut_s = fx.source.clone();
        mut_s[0][0] += 1e-6;
        let bad_s = AffineSourceTetProblem {
            source: &mut_s,
            ..problem
        };
        assert!(matches!(
            verify_region_mean_certificate(
                &bad_s,
                &fx.candidate,
                &fx.dual_candidate,
                &selection,
                "region-volume-mean-temperature",
                &cert,
                FluxBudget::default(),
                || true,
            ),
            Err(ConsumerAuditError::DigestMismatch("problem digest mismatch"))
        ));

        // 5. Mutate candidate field.
        let mut mut_cand = fx.candidate.clone();
        mut_cand[7] += 1e-6;
        assert!(matches!(
            verify_region_mean_certificate(
                &problem,
                &mut_cand,
                &fx.dual_candidate,
                &selection,
                "region-volume-mean-temperature",
                &cert,
                FluxBudget::default(),
                || true,
            ),
            Err(ConsumerAuditError::DigestMismatch("candidate digest mismatch"))
        ));

        // 6. Mutate enclosure AND re-seal: caught by independent mathematical check!
        let mut fake_bound = cert.bound.clone();
        fake_bound.enclosure.hi = fake_bound.enclosure.lo;
        let resealed_narrow = seal_region_mean_certificate(
            &problem,
            &fx.candidate,
            &fx.dual_candidate,
            fake_bound,
            "region-volume-mean-temperature",
        );
        assert!(matches!(
            verify_region_mean_certificate(
                &problem,
                &fx.candidate,
                &fx.dual_candidate,
                &selection,
                "region-volume-mean-temperature",
                &resealed_narrow,
                FluxBudget::default(),
                || true,
            ),
            Err(ConsumerAuditError::GoalEnclosureInvalid(_))
        ));

        // 7. Mutate residual correction AND re-seal: caught!
        let mut fake_res = cert.bound.clone();
        fake_res.integral.residual_correction = Iv::zero();
        let resealed_res = seal_region_mean_certificate(
            &problem,
            &fx.candidate,
            &fx.dual_candidate,
            fake_res,
            "region-volume-mean-temperature",
        );
        assert!(matches!(
            verify_region_mean_certificate(
                &problem,
                &fx.candidate,
                &fx.dual_candidate,
                &selection,
                "region-volume-mean-temperature",
                &resealed_res,
                FluxBudget::default(),
                || true,
            ),
            Err(ConsumerAuditError::GoalEnclosureInvalid(_))
        ));

        // 8. Flip one bit in evidence_digest.
        let mut bad_digest = cert.clone();
        let mut bytes = *bad_digest.evidence_digest.as_bytes();
        bytes[0] ^= 1;
        bad_digest.evidence_digest = ContentHash(bytes);
        assert!(matches!(
            verify_region_mean_certificate(
                &problem,
                &fx.candidate,
                &fx.dual_candidate,
                &selection,
                "region-volume-mean-temperature",
                &bad_digest,
                FluxBudget::default(),
                || true,
            ),
            Err(ConsumerAuditError::DigestMismatch("evidence digest mismatch"))
        ));
    }

    #[test]
    fn conservative_verdict_never_promotes_indeterminate_or_nodata_to_satisfied() {
        assert_eq!(
            evaluate_upper_bound_requirement(305.0, Some(310.0), &[], 320.0),
            RequirementVerdict::Satisfied
        );
        assert_eq!(
            evaluate_upper_bound_requirement(305.0, None, &[], 320.0),
            RequirementVerdict::Indeterminate
        );
        assert_eq!(
            evaluate_upper_bound_requirement(325.0, None, &[], 320.0),
            RequirementVerdict::Violated
        );
        assert_eq!(
            evaluate_upper_bound_requirement(
                305.0,
                Some(310.0),
                &[ErrorTermStatus::NoData {
                    term: "material-conductivity-uncertainty"
                }],
                320.0
            ),
            RequirementVerdict::Indeterminate
        );
        assert_eq!(
            evaluate_upper_bound_requirement(
                305.0,
                Some(310.0),
                &[ErrorTermStatus::Estimated {
                    lower: -0.5,
                    upper: 0.5
                }],
                320.0
            ),
            RequirementVerdict::Indeterminate
        );
        assert_eq!(
            aggregate_verdicts(&[
                RequirementVerdict::Satisfied,
                RequirementVerdict::Indeterminate
            ]),
            RequirementVerdict::Indeterminate
        );
        assert_eq!(
            aggregate_verdicts(&[
                RequirementVerdict::Satisfied,
                RequirementVerdict::Indeterminate,
                RequirementVerdict::Violated
            ]),
            RequirementVerdict::Violated
        );
        assert_eq!(aggregate_verdicts(&[]), RequirementVerdict::Indeterminate);
    }
}
