//! Localized regularized-peak functional with explicit point-maximum gap
//! accounting and independent consumer flux/digest verification.
//!
//! In 3-D, a unit-height smooth bump supported on a ball of radius `eps` has
//! `H^1` energy norm `O(sqrt(eps)) -> 0` while its point maximum stays `1.0`.
//! Energy error alone therefore CANNOT bound `temperature-max`.
//!
//! This module retains the distinction cleanly:
//! 1. Selects an explicit localized cell patch `Omega_rho` (vertex star or ball)
//!    around the hottest vertex inside the declared volume region.
//! 2. Computes a Verified Prager-Synge primal/dual enclosure `[J_rho_lo, J_rho_hi]`
//!    of the localized regularized-peak functional
//!    `J_rho(u) = (1/|Omega_rho|) * integral_{Omega_rho} u dx`.
//! 3. Uses the exact integral mean-value inequality (`ess sup u >= J_rho(u) >= J_rho_lo`)
//!    to emit a rigorous Verified LOWER bound on true continuum `ess sup_{Omega_region} u`.
//! 4. Pairs it with an admitted continuum pointwise comparison barrier (one-sided slab,
//!    two-sided slab, or layered contact slab) when applicable, recording the explicit
//!    outward-rounded `regularization_gap_upper_k >= ess sup u - J_rho_lo`; otherwise
//!    returns `PeakUpperBound::NoData` explicitly so requirement evaluation yields
//!    `Indeterminate` (never fabricating a maximum bound from the `H^1` energy norm).
//! 5. Seals the resulting certificate with canonical BLAKE3 digests and runs the
//!    independent consumer flux/residual/digest verifier before returning.

use fs_verify::interval::Iv;
use fs_verify::tet::{
    ConsumerAuditError, ErrorTermStatus, PresentedRegionMeanCertificate, RegionMeanAuditReport,
    RequirementVerdict, evaluate_upper_bound_requirement, seal_region_mean_certificate,
    verify_region_mean_certificate,
};

use super::*;

/// Explicit functional label stamped onto sealed localized regularized-peak certificates.
/// Distinct from `temperature-max` and from whole-region mean so the QoI is never conflated.
pub const HOTSPOT_REGULARIZED_PEAK_LABEL: &str = "hotspot-regularized-peak-mean-temperature";

/// Explicit functional label for whole-region volume mean certificates.
pub const REGION_VOLUME_MEAN_LABEL: &str = "region-volume-mean-temperature";

/// How to form the localized cell patch `Omega_rho` around the hottest vertex in the region.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HotspotSelectionMode {
    /// Every tetrahedron in the declared region incident to its hottest vertex.
    VertexStar,
    /// Every tetrahedron in the declared region whose four vertices all lie within
    /// Euclidean distance `radius_m` of the hottest vertex.
    Ball {
        /// Positive radius in mesh length units (meters).
        radius_m: f64,
        /// Also include the incident region star of the hottest vertex.
        include_incident_star: bool,
    },
}

/// Continuum pointwise comparison family that established an upper bound on `ess sup u`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComparisonBarrierMethod {
    /// One-ended axis-aligned slab comparison (`slab_temperature_range`).
    OneSidedSlab,
    /// Two-ended cooled axis-aligned slab comparison (`slab_temperature_range_two_sided`).
    TwoSidedSlab,
    /// Multi-layer axis-aligned matching-contact comparison (`layered_slab_temperature_range`).
    LayeredContactSlab,
}

/// Status of the continuum point-maximum upper bound `U_max >= ess sup_{Omega_region} u`.
#[derive(Debug, Clone, PartialEq)]
pub enum PeakUpperBound {
    /// An independent continuum comparison barrier proved `ess sup u <= upper_k`.
    AdmittedBarrier {
        /// Rigorous continuum pointwise upper bound on temperature, K.
        upper_k: f64,
        /// Whole-continuum comparison range `[lower_k, upper_k]`, K.
        continuum_range_k: [f64; 2],
        /// Outward upper bound on `ess sup_{Omega_region} u - point_max_lower_k`, K.
        regularization_gap_upper_k: f64,
        /// Which continuum comparison family produced the sharpest upper bound.
        method: ComparisonBarrierMethod,
        /// Axis (0, 1, or 2) of the admitted comparison barrier.
        axis: usize,
        /// Orientation flag for one-sided and layered barriers.
        reverse: bool,
    },
    /// No admitted continuum pointwise upper barrier applies; upper point-max stays `NoData`.
    NoData {
        /// Explicit reason no continuum pointwise upper bound was established.
        reason: &'static str,
    },
}

/// Localized regularized-peak enclosure paired with explicit point-maximum bounds,
/// tamper-evident certificate, and independent consumer audit report.
#[derive(Debug)]
pub struct HotspotPeakBound {
    /// Selected localized cell indices `Omega_rho` (sorted subset of declared region cells).
    pub hotspot_cells: Vec<usize>,
    /// Hottest vertex index among vertices of the declared region cells (from supplied field).
    pub hottest_vertex: usize,
    /// Observed discrete nodal maximum in the region, K (diagnostic, not a continuum bound).
    pub observed_nodal_max_k: f64,
    /// Verified Prager-Synge enclosure of the localized regularized-peak functional `J_rho(u)`.
    pub hotspot_mean: RegionMeanFieldBound,
    /// Rigorous Verified lower bound on true continuum `ess sup_{Omega_region} u`, K.
    pub point_max_lower_k: f64,
    /// Continuum point-maximum upper bound and regularization gap, or explicit `NoData`.
    pub point_max_upper: PeakUpperBound,
    /// Tamper-evident certificate binding problem, functional, candidates, fluxes, and bounds.
    pub certificate: PresentedRegionMeanCertificate,
    /// Independent consumer verification report checking flux equilibrium, witness existence,
    /// majorants, exact residual correction, and canonical BLAKE3 digests.
    pub consumer_audit: RegionMeanAuditReport,
}

impl HotspotPeakBound {
    /// Conservatively evaluate an upper-temperature requirement `T_max <= limit_k`.
    ///
    /// - Returns `Violated` whenever `point_max_lower_k` (plus Verified `extra_terms`)
    ///   strictly exceeds `limit_k`, even if `point_max_upper` is `NoData`.
    /// - Returns `Satisfied` only when `point_max_upper` is `AdmittedBarrier`, every
    ///   entry in `extra_terms` is `Verified`, and the outward upper sum is `<= limit_k`.
    /// - Returns `Indeterminate` whenever `point_max_upper` is `NoData` (without a
    ///   guaranteed lower-bound violation) or any `extra_terms` entry is `Estimated`/`NoData`.
    #[must_use]
    pub fn evaluate_max_limit(
        &self,
        limit_k: f64,
        extra_terms: &[ErrorTermStatus],
    ) -> RequirementVerdict {
        let upper = match self.point_max_upper {
            PeakUpperBound::AdmittedBarrier { upper_k, .. } => Some(upper_k),
            PeakUpperBound::NoData { .. } => None,
        };
        evaluate_upper_bound_requirement(self.point_max_lower_k, upper, extra_terms, limit_k)
    }
}

/// Unchanged native thermal primal solution paired with its localized regularized-peak bound.
#[derive(Debug)]
pub struct HotspotPeakSolution {
    /// Actual `solve_with_interfaces` primal result, unchanged.
    pub primal: ConductionSolution,
    /// Localized regularized-peak enclosure, point-maximum gap status, and independent audit.
    pub hotspot: HotspotPeakBound,
}

fn dist_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Deterministically identify the hottest vertex inside `region_cells` and form the
/// localized cell patch `Omega_rho` according to `mode`.
pub fn select_hotspot_cells(
    problem: ConductionProblem<'_>,
    region_cells: &[usize],
    temperature: &[f64],
    mode: HotspotSelectionMode,
    flux: FluxBudget,
) -> Result<(usize, f64, RegionMeanSelection)> {
    let region = RegionMeanSelection::new(problem.mesh.element_count(), region_cells, flux, || true)?;
    let n = problem.mesh.vertex_count();
    if temperature.len() != n {
        return Err(TetError::Invalid("candidate temperature length").into());
    }
    let tets = &problem.mesh.complex().tets;
    let mut best: Option<(usize, f64)> = None;
    for &cell in region.cells() {
        for &vertex in &tets[cell] {
            let vi = vertex as usize;
            let value = temperature[vi];
            if !value.is_finite() {
                return Err(TetError::Invalid("finite candidate temperature required").into());
            }
            let replace = match best {
                None => true,
                Some((best_v, best_t)) => {
                    value > best_t || (value.to_bits() == best_t.to_bits() && vi < best_v)
                }
            };
            if replace {
                best = Some((vi, value));
            }
        }
    }
    let (hottest_vertex, observed_nodal_max_k) =
        best.ok_or(TetError::Invalid("empty region cell selection"))?;
    let hottest_u32 = hottest_vertex as u32;
    let positions = problem.mesh.positions();
    let hotspot_cells: Vec<usize> = match mode {
        HotspotSelectionMode::VertexStar => region
            .cells()
            .iter()
            .copied()
            .filter(|&cell| tets[cell].contains(&hottest_u32))
            .collect(),
        HotspotSelectionMode::Ball {
            radius_m,
            include_incident_star,
        } => {
            if !radius_m.is_finite() || radius_m <= 0.0 {
                return Err(TetError::Invalid("hotspot ball radius must be finite and positive").into());
            }
            let r2 = radius_m * radius_m;
            if !r2.is_finite() {
                return Err(TetError::Unbounded.into());
            }
            let center = positions[hottest_vertex];
            region
                .cells()
                .iter()
                .copied()
                .filter(|&cell| {
                    (include_incident_star && tets[cell].contains(&hottest_u32))
                        || tets[cell]
                            .iter()
                            .all(|&v| dist_sq(positions[v as usize], center) <= r2)
                })
                .collect()
        }
    };
    if hotspot_cells.is_empty() {
        return Err(
            TetError::Invalid("hotspot selection contains no complete region tetrahedron").into(),
        );
    }
    let selected =
        RegionMeanSelection::new(problem.mesh.element_count(), &hotspot_cells, flux, || true)?;
    Ok((hottest_vertex, observed_nodal_max_k, selected))
}

fn try_continuum_upper_barrier(
    cx: &Cx<'_>,
    admitted: &Admitted,
    positions: &[[f64; 3]],
    temperature: &[f64],
    has_contacts: bool,
    flux: FluxBudget,
    point_max_lower_k: f64,
) -> Result<PeakUpperBound> {
    let equation = admitted.problem(positions);
    let mut best: Option<(Iv, ComparisonBarrierMethod, usize, bool)> = None;
    if has_contacts {
        for (axis, reverse) in [
            (0, false),
            (0, true),
            (1, false),
            (1, true),
            (2, false),
            (2, true),
        ] {
            poll(cx)?;
            match equation.layered_slab_temperature_range(
                temperature,
                axis,
                reverse,
                flux,
                || cx.checkpoint().is_ok(),
            ) {
                Ok(range) => {
                    if best.is_none_or(|b| range.hi < b.0.hi) {
                        best = Some((
                            range,
                            ComparisonBarrierMethod::LayeredContactSlab,
                            axis,
                            reverse,
                        ));
                    }
                }
                Err(TetError::Unsupported(_)) => {}
                Err(err) => return Err(err.into()),
            }
        }
    } else {
        for axis in 0..3 {
            poll(cx)?;
            match equation.slab_temperature_range_two_sided(
                temperature,
                axis,
                flux,
                || cx.checkpoint().is_ok(),
            ) {
                Ok(range) => {
                    if best.is_none_or(|b| range.hi < b.0.hi) {
                        best = Some((range, ComparisonBarrierMethod::TwoSidedSlab, axis, false));
                    }
                }
                Err(TetError::Unsupported(_)) => {}
                Err(err) => return Err(err.into()),
            }
        }
        for (axis, reverse) in [
            (0, false),
            (0, true),
            (1, false),
            (1, true),
            (2, false),
            (2, true),
        ] {
            poll(cx)?;
            match equation.slab_temperature_range(
                temperature,
                axis,
                reverse,
                flux,
                || cx.checkpoint().is_ok(),
            ) {
                Ok(range) => {
                    if best.is_none_or(|b| range.hi < b.0.hi) {
                        best = Some((range, ComparisonBarrierMethod::OneSidedSlab, axis, reverse));
                    }
                }
                Err(TetError::Unsupported(_)) => {}
                Err(err) => return Err(err.into()),
            }
        }
    }
    let Some((range, method, axis, reverse)) = best else {
        return Ok(PeakUpperBound::NoData {
            reason: "geometry, conductivity or boundary class is outside admitted continuum slab/layered comparison barriers; H1 energy error alone cannot bound 3-D point maximum",
        });
    };
    let gap = Iv::point(range.hi).sub(Iv::point(point_max_lower_k));
    if gap.is_unbounded() || range.hi < point_max_lower_k {
        return Err(TetError::Unbounded.into());
    }
    Ok(PeakUpperBound::AdmittedBarrier {
        upper_k: range.hi,
        continuum_range_k: [range.lo, range.hi],
        regularization_gap_upper_k: gap.hi.max(0.0),
        method,
        axis,
        reverse,
    })
}

#[allow(clippy::too_many_arguments)]
fn bound_hotspot_field(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    admitted: &Admitted,
    interfaces: &ThermalInterfaces,
    has_contacts: bool,
    temperature: &[f64],
    region_cells: &[usize],
    mode: HotspotSelectionMode,
    config: RegionMeanConfig,
) -> Result<HotspotPeakBound> {
    let (hottest_vertex, observed_nodal_max_k, hotspot_selection) =
        select_hotspot_cells(problem, region_cells, temperature, mode, config.flux)?;
    let hotspot_mean = bound_field(
        cx,
        problem,
        admitted,
        interfaces,
        temperature,
        &hotspot_selection,
        config,
    )?;
    let point_max_lower_k = hotspot_mean.bound.enclosure.lo;
    let point_max_upper = try_continuum_upper_barrier(
        cx,
        admitted,
        problem.mesh.positions(),
        temperature,
        has_contacts,
        config.flux,
        point_max_lower_k,
    )?;
    let equation = admitted.problem(problem.mesh.positions());
    let certificate = seal_region_mean_certificate(
        &equation,
        temperature,
        &hotspot_mean.dual_temperature,
        hotspot_mean.bound.clone(),
        HOTSPOT_REGULARIZED_PEAK_LABEL,
    );
    let consumer_audit = verify_region_mean_certificate(
        &equation,
        temperature,
        &hotspot_mean.dual_temperature,
        &hotspot_selection,
        HOTSPOT_REGULARIZED_PEAK_LABEL,
        &certificate,
        config.flux,
        || cx.checkpoint().is_ok(),
    )
    .map_err(|err| match err {
        ConsumerAuditError::Problem(tet) => ConductionBoundError::Verification(tet),
        _ => ConductionBoundError::Verification(TetError::Invalid(
            "independent consumer verification rejected reconstructed hotspot certificate",
        )),
    })?;
    Ok(HotspotPeakBound {
        hotspot_cells: hotspot_selection.cells().to_vec(),
        hottest_vertex,
        observed_nodal_max_k,
        hotspot_mean,
        point_max_lower_k,
        point_max_upper,
        certificate,
        consumer_audit,
    })
}

/// Bound the localized regularized-peak functional around the hottest vertex of `region_cells`
/// for a supplied P1 temperature field, without repeating its primal solve.
///
/// Retains exact nominal linear tensor/source/boundary/matching-contact admission, refuses
/// temperature-dependent `k(T)` (never minting Verified from frozen conductivity), computes
/// a Verified continuum lower bound on `ess sup_{Omega_region} u`, pairs it with an admitted
/// comparison upper barrier or explicit `NoData`, and independently re-verifies the sealed
/// flux certificate before returning.
pub fn bound_hotspot_peak(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    surfaces: &[InterfaceSurface],
    temperature: &[f64],
    region_cells: &[usize],
    mode: HotspotSelectionMode,
    config: RegionMeanConfig,
) -> Result<HotspotPeakBound> {
    let _region_check = selection(cx, problem, region_cells, config)?;
    let (admitted, interfaces) = contact::admit_contacts(cx, problem, surfaces, config.flux)?;
    bound_hotspot_field(
        cx,
        problem,
        &admitted,
        &interfaces,
        !surfaces.is_empty(),
        temperature,
        region_cells,
        mode,
        config,
    )
}

/// Run the unchanged native thermal primal solve once, then bound and independently audit
/// the localized regularized-peak functional around the hottest region vertex.
pub fn solve_with_hotspot_peak_bound(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    surfaces: &[InterfaceSurface],
    region_cells: &[usize],
    mode: HotspotSelectionMode,
    primal_config: SolveConfig,
    config: RegionMeanConfig,
) -> Result<HotspotPeakSolution> {
    let _region_check = selection(cx, problem, region_cells, config)?;
    let (admitted, interfaces) = contact::admit_contacts(cx, problem, surfaces, config.flux)?;
    let primal = crate::solve_with_interfaces(cx, problem, &interfaces, primal_config)?;
    let hotspot = bound_hotspot_field(
        cx,
        problem,
        &admitted,
        &interfaces,
        !surfaces.is_empty(),
        &primal.temperature,
        region_cells,
        mode,
        config,
    )?;
    Ok(HotspotPeakSolution { primal, hotspot })
}

/// Seal any native `RegionMeanFieldBound` into a tamper-evident BLAKE3-bound certificate.
pub fn seal_region_mean_field_bound(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    surfaces: &[InterfaceSurface],
    temperature: &[f64],
    field_bound: &RegionMeanFieldBound,
    functional_label: impl Into<String>,
    flux: FluxBudget,
) -> Result<PresentedRegionMeanCertificate> {
    let (admitted, _interfaces) = contact::admit_contacts(cx, problem, surfaces, flux)?;
    let equation = admitted.problem(problem.mesh.positions());
    Ok(seal_region_mean_certificate(
        &equation,
        temperature,
        &field_bound.dual_temperature,
        field_bound.bound.clone(),
        functional_label,
    ))
}

/// Independently audit a presented region-mean or hotspot certificate against a native
/// `ConductionProblem`, its declared matching contact surfaces, and candidate fields.
#[allow(clippy::too_many_arguments)]
pub fn audit_region_certificate(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    surfaces: &[InterfaceSurface],
    temperature: &[f64],
    dual_temperature: &[f64],
    expected_selection: &RegionMeanSelection,
    expected_functional_label: &str,
    presented: &PresentedRegionMeanCertificate,
    flux: FluxBudget,
) -> std::result::Result<RegionMeanAuditReport, ConsumerAuditError> {
    let (admitted, _interfaces) =
        contact::admit_contacts(cx, problem, surfaces, flux).map_err(|err| match err {
            ConductionBoundError::Verification(tet) => ConsumerAuditError::Problem(tet),
            ConductionBoundError::Conduction(_) => ConsumerAuditError::Problem(
                TetError::Unsupported("native conduction problem admission refused"),
            ),
        })?;
    let equation = admitted.problem(problem.mesh.positions());
    verify_region_mean_certificate(
        &equation,
        temperature,
        dual_temperature,
        expected_selection,
        expected_functional_label,
        presented,
        flux,
        || cx.checkpoint().is_ok(),
    )
}
