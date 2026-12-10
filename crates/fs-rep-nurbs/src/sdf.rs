//! CONVERTER NURBS → SDF (plan §7.3 edge 3, bead wqd.11; [F] — behind
//! the `nurbs-sdf` feature until its Gauntlet tier is green): measured distance
//! estimates to trimmed NURBS shells. Bézier control hulls drive a useful
//! branch-and-bound bracket and damped Gauss–Newton improves an evaluated-point
//! estimate, but Cartesian division, hull inflation, surface evaluation, and
//! distance arithmetic are ordinary f64 operations rather than outward-rounded
//! enclosures. The chart therefore emits `Estimate`, no Lipschitz authority,
//! and an explicitly estimated name. Trim classification can further widen the
//! estimate. A successor interval/Taylor path owns certified distance and sign.

use crate::NurbsError;
use crate::basis::KnotSpanRun;
use crate::closest::{
    CLOSEST_MAX_BASE_WORK_UNITS, CLOSEST_MAX_SPLITS, closest_point_surface_in_region_with_poll,
    norm3, preflight_surface_subdivision_with_poll, surface_base_work_units_with_poll,
    surface_subdivision_work_per_split,
};
use crate::rat::Rat;
use crate::reserve_geometry_bytes;
use crate::surface::{
    AdmittedNurbsSurface, NurbsSurface, SurfaceEvaluationRun, SurfacePartialsRun,
};
use crate::trim::{
    AdmittedTrimmedPatch, Classification, TRIM_CLASSIFY_MAX_WORK_UNITS, TrimClassificationRun,
    TrimmedPatch, TrimmedPatchAdmissionRun,
};
use core::ops::{ControlFlow, Deref};
use fs_alloc::{LeaseCharge, OperationMemoryLease};
use fs_evidence::NumericalCertificate;
use fs_exec::{AdmittedBudget, BudgetRefusal, Cx, TileFailure};
use fs_geom::{Aabb, BettiBounds, Chart, ChartSample, Differentiability, Point3, Vec3};
use fs_math::{next_down, next_up};

/// Sign policy for the generated field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    /// Surface normals (du × dv) point OUTWARD (B-rep topology says so):
    /// the lower-authority distance estimate uses an orientation-based sign.
    Outward,
    /// No orientation claim: the field is UNSIGNED (all non-negative)
    /// and the chart name says so.
    Unknown,
}

/// One measured distance-bracket query answer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfQuery {
    /// Convex-hull lower estimate with heuristic f64 inflation.
    pub lower: f64,
    /// Evaluated-point distance estimate.
    pub upper: f64,
    /// The best parameter found (u, v).
    pub param: [f64; 2],
    /// Which shell surface owned the minimum.
    pub surface: usize,
    /// The closest point fell outside the kept trim region (or in the
    /// boundary band), and the bounded kept-region search established no
    /// usable witness. `upper` is infinite; `param` and `surface` are diagnostic.
    pub trim_downgrade: bool,
    /// Branch-and-bound splits spent (throughput evidence).
    pub splits: u32,
}

/// Work limits for one measured distance query. Splits bound each surface's
/// Bezier frontier; exact trim work is a single allowance shared across the
/// whole shell and every cell/witness classification, never reissued per call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdfDistanceBudget {
    /// Maximum binary Bezier splits on each surface.
    pub max_splits_per_surface: u32,
    /// Maximum exact trim-classification work units over the complete query.
    pub max_trim_work_units: u128,
}

struct SdfDistanceState<'a> {
    query: SdfQuery,
    surface: AdmittedNurbsSurface<'a, f64>,
    remaining_trim_work: u128,
}

/// Transactional result of a cancellation-aware measured distance query.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SdfDistanceRun {
    /// All admitted surfaces completed their bounded searches. A query with
    /// `trim_downgrade` still has no usable kept-surface distance witness.
    Complete {
        /// Measured distance result; it grants no enclosure or sign authority.
        query: SdfQuery,
    },
    /// Cancellation was observed; no partial witness or query is published.
    Cancelled,
}

/// Transactional terminal state of cancellation-aware control-support
/// traversal.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ControlAabbRun {
    /// Every homogeneous control was projected and the finite outward support
    /// box passed its final publication checkpoint.
    Complete {
        /// One-ULP-outward, caller-padded control-net support.
        aabb: Aabb,
    },
    /// Cancellation was observed; no partial support box is exposed.
    Cancelled,
}

/// A NURBS shell presented as a measured distance-field approximation.
#[derive(Debug)]
pub struct ShellSdf {
    surfaces: Vec<NurbsSurface<f64>>,
    trims: Vec<Option<TrimmedPatch>>,
    orientation: Orientation,
    base_work_units: u128,
    trimmed_surface_count: u128,
    split_work_units_per_round: u128,
    polish_work_units: u128,
    sign_work_units: u128,
    control_aabb_work_units: u128,
    // Drop the owned input buffers before their shared lease reservation.
    memory: Option<LeaseCharge>,
}

/// Gauss–Newton polish iterations (evaluated-distance improvement only).
const POLISH_STEPS: usize = 8;

/// Trim-classification grid. The entire closed cell containing the floating
/// parameter is classified; no point sample stands in for the original value.
const TRIM_SCALE: i128 = 1 << 20;
const TRIM_SCALE_F64: f64 = 1_048_576.0;
const MAX_EXACT_GRID_INDEX: f64 = 9_007_199_254_740_991.0;

/// Defensive sample ceiling for one legacy tile allocation.
const SDF_TILE_MAX_SAMPLES: usize = 16_777_216;

/// Defensive worst-case total-work ceiling for one legacy tile request.
const SDF_TILE_MAX_WORST_CASE_WORK: u128 = 1_073_741_824;

/// Defensive bound for one shell query including immutable Bézier seed work,
/// requested splits, polish/sign fallback, and exact trim classification.
const SDF_QUERY_MAX_WORK_UNITS: u128 = 67_108_864;

/// Fixed cap on deterministic regular-witness candidates used when the closest
/// parameter lies on a singular surface chart.
const SIGN_FALLBACK_MAX_CANDIDATES: u128 = 80;

/// Conservative four-lane projection/min/max price for one homogeneous
/// control in control-support traversal.
const SDF_CONTROL_AABB_WORK_PER_CONTROL: u128 = 16;
const SDF_CONTROL_AABB_PHASE_WORK: u128 = 32;
const SDF_CONTROL_AABB_MAX_WORK_UNITS: u128 = 16_777_216;
const SDF_CONTROL_AABB_POLL_STRIDE: usize = 64;

fn checked_work_product(values: &[u128], stage: &str) -> Result<u128, NurbsError> {
    values.iter().try_fold(1u128, |acc, value| {
        acc.checked_mul(*value).ok_or_else(|| NurbsError::Domain {
            what: format!("NURBS shell {stage} work accounting overflows u128"),
        })
    })
}

fn enforce_control_aabb_work(work_units: u128) -> Result<(), NurbsError> {
    if work_units > SDF_CONTROL_AABB_MAX_WORK_UNITS {
        return Err(NurbsError::Domain {
            what: format!(
                "NURBS shell control support requests {work_units} work units above defensive ceiling {SDF_CONTROL_AABB_MAX_WORK_UNITS}"
            ),
        });
    }
    Ok(())
}

fn control_aabb_poll_due(
    controls_since_poll: &mut usize,
    should_cancel: &mut impl FnMut() -> bool,
) -> bool {
    *controls_since_poll += 1;
    if *controls_since_poll < SDF_CONTROL_AABB_POLL_STRIDE {
        return false;
    }
    *controls_since_poll = 0;
    should_cancel()
}

fn validate_distance_request(q: [f64; 3], tol: f64) -> Result<(), NurbsError> {
    if q.iter().any(|coordinate| !coordinate.is_finite()) {
        return Err(NurbsError::Domain {
            what: "NURBS SDF query point must be finite".to_string(),
        });
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(NurbsError::Domain {
            what: "NURBS SDF tolerance must be finite and non-negative".to_string(),
        });
    }
    Ok(())
}

/// Conservative scalar-operation coefficients for one surface after its
/// immutable Bézier-conversion cost. The legacy algorithms operate on whole
/// isocurve nets during partial evaluation, so charging only one unit per
/// split/polish/candidate would leave degree and structure size unbounded.
fn surface_evaluation_work(surface: &NurbsSurface<f64>) -> Result<u128, NurbsError> {
    let nu = surface.cpw.len() as u128;
    let nv = surface.cpw.first().map_or(0, Vec::len) as u128;
    let input_controls = checked_work_product(&[nu, nv], "input-control")?;
    let evaluation_work = input_controls
        .checked_add(surface.knots_u.knots.len() as u128)
        .and_then(|work| work.checked_add(surface.knots_v.knots.len() as u128))
        .and_then(|work| work.checked_mul(16))
        .ok_or_else(|| NurbsError::Domain {
            what: "NURBS shell differential-evaluation work accounting overflows u128".to_string(),
        })?;
    Ok(evaluation_work)
}

impl ShellSdf {
    /// A shell from surfaces + optional trims (parallel arrays).
    ///
    /// # Errors
    /// [`NurbsError::Structure`] on length mismatch or an empty shell.
    pub fn new(
        surfaces: Vec<NurbsSurface<f64>>,
        trims: Vec<Option<TrimmedPatch>>,
        orientation: Orientation,
    ) -> Result<ShellSdf, NurbsError> {
        Self::new_impl(surfaces, trims, orientation, None)?.ok_or_else(|| NurbsError::Structure {
            what: "non-cancelling NURBS shell construction was interrupted".to_string(),
        })
    }

    /// Transfer sealed surfaces and their optional trims into a shell under
    /// an accountant admitted from the caller's ambient context. The same
    /// accountant can fund chart construction and queries. The existing
    /// trim-validation and query ceilings apply.
    ///
    /// The input buffers were allocated by the caller. A context with a
    /// memory lease admits their retained capacities before taking ownership.
    /// This restart-only operation drops unpublished geometry on a stop.
    ///
    /// # Errors
    /// Refuses inconsistent budget contexts, malformed inputs and checked
    /// geometry or static work limits.
    pub fn new_with_cx(
        surfaces: Vec<NurbsSurface<f64>>,
        trims: Vec<Option<TrimmedPatch>>,
        orientation: Orientation,
        budget: &mut AdmittedBudget<'_>,
        cx: &Cx<'_>,
    ) -> Result<ControlFlow<BudgetRefusal, Self>, NurbsError> {
        require_matching_budget(budget, cx)?;
        let shell = Self::new_impl(surfaces, trims, orientation, Some((budget, cx)))?;
        publish_sdf_result(shell, budget)
    }

    fn new_impl(
        surfaces: Vec<NurbsSurface<f64>>,
        trims: Vec<Option<TrimmedPatch>>,
        orientation: Orientation,
        mut budget: SdfBudget<'_, '_, '_>,
    ) -> Result<Option<Self>, NurbsError> {
        if surfaces.is_empty() {
            return Err(NurbsError::Structure {
                what: "a shell needs at least one surface".to_string(),
            });
        }
        if surfaces.len() != trims.len() {
            return Err(NurbsError::Structure {
                what: format!(
                    "{} surfaces but {} trim slots (parallel arrays)",
                    surfaces.len(),
                    trims.len()
                ),
            });
        }
        let mut trim_validation_work_remaining = SDF_QUERY_MAX_WORK_UNITS;
        if (trims.len() as u128) > trim_validation_work_remaining {
            return Err(NurbsError::Domain {
                what: format!(
                    "NURBS shell has {} trim slots above the defensive construction scan ceiling {trim_validation_work_remaining}",
                    trims.len()
                ),
            });
        }
        // The trim-slot, surface, and zero-split plan scans each visit the
        // shell once. Exact loop validation reserves its separate work below.
        let scan_work = sdf_work_units(3 * trims.len() as u128)?;
        if sdf_checkpoint_refused(&mut budget, "nurbs-shell-admission")
            || sdf_charge_refused(&mut budget, "nurbs-shell-scan", scan_work)
        {
            return Ok(None);
        }
        let mut shell = ShellSdf {
            surfaces,
            trims,
            orientation,
            base_work_units: 0,
            trimmed_surface_count: 0,
            split_work_units_per_round: 0,
            polish_work_units: 0,
            sign_work_units: 0,
            control_aabb_work_units: 0,
            memory: None,
        };
        if !shell.admit_owned_memory(&mut budget)? {
            return Ok(None);
        }
        let mut trimmed_surface_count = 0u128;
        for trim in &shell.trims {
            if sdf_checkpoint_refused(&mut budget, "nurbs-shell-trim-slot") {
                return Ok(None);
            }
            let Some(trim) = trim else { continue };
            let mut checkpoint = |work: Option<u64>| {
                sdf_checkpoint_refused(&mut budget, "nurbs-shell-trim-validation")
                    || work.is_some_and(|work| {
                        sdf_charge_refused(&mut budget, "nurbs-shell-trim-work", work)
                    })
            };
            if matches!(
                trim.admit_with_shared_validation_budget(
                    &mut trim_validation_work_remaining,
                    &mut checkpoint,
                )?,
                TrimmedPatchAdmissionRun::Cancelled
            ) {
                return Ok(None);
            }
            trimmed_surface_count += 1;
        }
        let mut base_work_units = 0u128;
        let mut split_work_units_per_round = 0u128;
        let mut polish_work_units = 0u128;
        let mut max_evaluation_work = 0u128;
        let mut control_aabb_work_units = SDF_CONTROL_AABB_PHASE_WORK;
        for surface in &shell.surfaces {
            let Some(work) = surface_base_work_units_with_poll(surface, &mut |work| {
                sdf_checkpoint_refused(&mut budget, "nurbs-shell-surface-plan")
                    || work.is_some_and(|work| {
                        sdf_charge_refused(&mut budget, "nurbs-shell-surface-plan-work", work)
                    })
            })?
            else {
                return Ok(None);
            };
            if work > CLOSEST_MAX_BASE_WORK_UNITS {
                return Err(NurbsError::Domain {
                    what: format!(
                        "NURBS shell surface base work {work} exceeds defensive closest-point ceiling {CLOSEST_MAX_BASE_WORK_UNITS}"
                    ),
                });
            }
            base_work_units =
                base_work_units
                    .checked_add(work)
                    .ok_or_else(|| NurbsError::Domain {
                        what: "NURBS shell base-work accounting overflows u128".to_string(),
                    })?;
            let split_work = surface_subdivision_work_per_split(surface)?;
            let evaluation_work = surface_evaluation_work(surface)?;
            split_work_units_per_round = split_work_units_per_round
                .checked_add(split_work)
                .ok_or_else(|| NurbsError::Domain {
                    what: "NURBS shell split-work coefficient overflows u128".to_string(),
                })?;
            // One partial plus up to four damped candidate evaluations per
            // polishing step, for every surface in the shell.
            polish_work_units = polish_work_units
                .checked_add(checked_work_product(
                    &[evaluation_work, POLISH_STEPS as u128, 5],
                    "Gauss-Newton polish",
                )?)
                .ok_or_else(|| NurbsError::Domain {
                    what: "NURBS shell polish-work accounting overflows u128".to_string(),
                })?;
            max_evaluation_work = max_evaluation_work.max(evaluation_work);
            let surface_controls = checked_work_product(
                &[
                    surface.cpw.len() as u128,
                    surface.cpw.first().map_or(0, Vec::len) as u128,
                ],
                "control-support shape",
            )?;
            control_aabb_work_units = control_aabb_work_units
                .checked_add(checked_work_product(
                    &[surface_controls, SDF_CONTROL_AABB_WORK_PER_CONTROL],
                    "control-support traversal",
                )?)
                .ok_or_else(|| NurbsError::Domain {
                    what: "NURBS shell control-support work accounting overflows u128".to_string(),
                })?;
        }
        // The winning surface incurs one ordinary gradient/sign evaluation and
        // may evaluate every fixed regular-witness candidate twice (position,
        // then partials). Charge the largest surface coefficient.
        let sign_multiplier = match orientation {
            Orientation::Unknown => 1,
            Orientation::Outward => SIGN_FALLBACK_MAX_CANDIDATES
                .checked_mul(2)
                .and_then(|work| work.checked_add(1))
                .ok_or_else(|| NurbsError::Domain {
                    what: "NURBS shell sign-candidate accounting overflows u128".to_string(),
                })?,
        };
        let sign_work_units =
            checked_work_product(&[max_evaluation_work, sign_multiplier], "sign fallback")?;
        shell.base_work_units = base_work_units;
        shell.trimmed_surface_count = trimmed_surface_count;
        shell.split_work_units_per_round = split_work_units_per_round;
        shell.polish_work_units = polish_work_units;
        shell.sign_work_units = sign_work_units;
        shell.control_aabb_work_units = control_aabb_work_units;
        // Do not successfully construct a shell for which even a zero-split
        // query is deterministically inadmissible.
        if shell
            .query_work_units_with_poll(shell.default_distance_budget(0)?, &mut || {
                sdf_checkpoint_refused(&mut budget, "nurbs-shell-distance-plan")
            })?
            .is_none()
            || sdf_checkpoint_refused(&mut budget, "nurbs-shell-publication")
        {
            return Ok(None);
        }
        Ok(Some(shell))
    }

    fn check_memory_capability(
        &self,
        lease: Option<&OperationMemoryLease>,
        stage: &'static str,
    ) -> Result<(), NurbsError> {
        if self
            .memory
            .as_ref()
            .is_some_and(|memory| !lease.is_some_and(|lease| memory.belongs_to(lease)))
        {
            return Err(NurbsError::MemoryCapability { stage });
        }
        Ok(())
    }

    fn admit_owned_memory(
        &mut self,
        budget: &mut SdfBudget<'_, '_, '_>,
    ) -> Result<bool, NurbsError> {
        let lease = sdf_lease(budget);
        self.check_memory_capability(lease, "nurbs-shell-geometry")?;
        if lease.is_none() || self.memory.is_some() {
            return Ok(true);
        }
        let Some(bytes) = self.retained_capacity_bytes(budget)? else {
            return Ok(false);
        };
        self.memory = reserve_geometry_bytes(lease, "nurbs-shell-geometry", bytes)?;
        Ok(true)
    }

    fn retained_capacity_bytes(
        &self,
        budget: &mut SdfBudget<'_, '_, '_>,
    ) -> Result<Option<u128>, NurbsError> {
        // Vec capacities describe real caller allocations. Sum them across
        // both owned arrays, all nested row allocations, and every trim loop.
        let mut bytes =
            payload_capacity_bytes(&self.surfaces) + payload_capacity_bytes(&self.trims);
        let mut entries_since_poll = 0;
        for surface in &self.surfaces {
            if sdf_checkpoint_refused(budget, "nurbs-shell-memory-plan")
                || sdf_charge_refused(
                    budget,
                    "nurbs-shell-memory-plan",
                    sdf_work_units(1 + surface.cpw.len() as u128)?,
                )
            {
                return Ok(None);
            }
            bytes += payload_capacity_bytes(&surface.knots_u.knots);
            bytes += payload_capacity_bytes(&surface.knots_v.knots);
            bytes += payload_capacity_bytes(&surface.cpw);
            for row in &surface.cpw {
                bytes += payload_capacity_bytes(row);
                if control_aabb_poll_due(&mut entries_since_poll, &mut || {
                    sdf_checkpoint_refused(budget, "nurbs-shell-memory-plan")
                }) {
                    return Ok(None);
                }
            }
        }
        for trim in &self.trims {
            let work = 1 + trim.as_ref().map_or(0, |trim| trim.loops.len() as u128);
            if sdf_checkpoint_refused(budget, "nurbs-shell-memory-plan")
                || sdf_charge_refused(budget, "nurbs-shell-memory-plan", sdf_work_units(work)?)
            {
                return Ok(None);
            }
            if let Some(trim) = trim {
                bytes += payload_capacity_bytes(&trim.loops);
                for loop_ in &trim.loops {
                    bytes += payload_capacity_bytes(&loop_.curve.knots.knots);
                    bytes += payload_capacity_bytes(&loop_.curve.cpw);
                    if control_aabb_poll_due(&mut entries_since_poll, &mut || {
                        sdf_checkpoint_refused(budget, "nurbs-shell-memory-plan")
                    }) {
                        return Ok(None);
                    }
                }
            }
        }
        Ok(Some(bytes))
    }

    fn default_distance_budget(&self, max_splits: u32) -> Result<SdfDistanceBudget, NurbsError> {
        let per_shell_trim_work = checked_work_product(
            &[self.trimmed_surface_count, TRIM_CLASSIFY_MAX_WORK_UNITS, 2],
            "shared trim classification",
        )?;
        Ok(SdfDistanceBudget {
            max_splits_per_surface: max_splits,
            max_trim_work_units: if self.trimmed_surface_count == 0 {
                0
            } else {
                per_shell_trim_work.max(8 * TRIM_CLASSIFY_MAX_WORK_UNITS)
            },
        })
    }

    fn query_work_units_with_poll(
        &self,
        budget: SdfDistanceBudget,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<Option<u128>, NurbsError> {
        let max_splits = budget.max_splits_per_surface;
        if max_splits > CLOSEST_MAX_SPLITS {
            return Err(NurbsError::Domain {
                what: "NURBS shell split request exceeds the defensive legacy-path ceiling"
                    .to_string(),
            });
        }
        // Keep shell admission exactly aligned with the delegated closest
        // solver's per-surface split-work and retained-frontier envelope. The
        // surfaces execute sequentially, so each must fit the per-query cap;
        // summing their retained bytes would overstate simultaneous memory.
        for surface in &self.surfaces {
            if preflight_surface_subdivision_with_poll(
                surface.admitted_after_validation(),
                max_splits,
                should_cancel,
            )?
            .is_none()
            {
                return Ok(None);
            }
        }
        let split_work = u128::from(max_splits)
            .checked_mul(self.split_work_units_per_round)
            .ok_or_else(|| NurbsError::Domain {
                what: "NURBS shell split-work accounting overflows u128".to_string(),
            })?;
        // Exact classification spends this allowance cumulatively; even a
        // deeply subdivided hole cannot renew the allowance at each cell.
        let trim_work = budget.max_trim_work_units;
        let requested = self
            .base_work_units
            .checked_add(split_work)
            .and_then(|work| work.checked_add(trim_work))
            .and_then(|work| work.checked_add(self.polish_work_units))
            .and_then(|work| work.checked_add(self.sign_work_units))
            .ok_or_else(|| NurbsError::Domain {
                what: "NURBS shell query-work accounting overflows u128".to_string(),
            })?;
        if requested > SDF_QUERY_MAX_WORK_UNITS {
            return Err(NurbsError::Domain {
                what: format!(
                    "NURBS shell query requests {requested} work units above defensive ceiling {SDF_QUERY_MAX_WORK_UNITS}"
                ),
            });
        }
        Ok(Some(requested))
    }

    /// One-ULP-outward control-net support, padded outward by one further ULP.
    /// For the exact-real interpretation of the stored f64 homogeneous
    /// controls, correctly rounded division plus this expansion contains each
    /// Cartesian control point and hence the rational surface.
    ///
    /// # Errors
    /// Returns [`NurbsError::Domain`] when `pad` is non-finite or negative,
    /// when traversal work exceeds the defensive ceiling, or when outward
    /// support leaves the finite AABB domain.
    pub fn control_aabb(&self, pad: f64) -> Result<Aabb, NurbsError> {
        let mut never_cancel = || false;
        match self.control_aabb_with_poll(pad, &mut never_cancel)? {
            ControlAabbRun::Complete { aabb } => Ok(aabb),
            ControlAabbRun::Cancelled => Err(NurbsError::Domain {
                what: "non-cancelling NURBS control-support traversal observed cancellation"
                    .to_string(),
            }),
        }
    }

    /// Compute outward control-net support with bounded cancellation polling.
    ///
    /// Padding and checked traversal-work refusals retain synchronous
    /// precedence. Cancellation is then observed before the first control,
    /// after at most 64 projected controls, and immediately before publication.
    /// A cancelled traversal exposes no partial box. This primitive does not
    /// consume the `Cx` budget or own request -> drain -> finalize semantics.
    ///
    /// # Errors
    /// Returns the synchronous padding, work, or finite-support refusal when it
    /// wins before an observed cancellation.
    pub fn control_aabb_with_cx(
        &self,
        pad: f64,
        cx: &Cx<'_>,
    ) -> Result<ControlAabbRun, NurbsError> {
        self.check_memory_capability(cx.lease(), "nurbs-shell-support")?;
        let mut should_cancel = || cx.checkpoint().is_err();
        self.control_aabb_with_poll(pad, &mut should_cancel)
    }

    fn control_aabb_with_poll(
        &self,
        pad: f64,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<ControlAabbRun, NurbsError> {
        if !pad.is_finite() || pad < 0.0 {
            return Err(NurbsError::Domain {
                what: "NURBS SDF support padding must be finite and non-negative".to_string(),
            });
        }
        enforce_control_aabb_work(self.control_aabb_work_units)?;
        if should_cancel() {
            return Ok(ControlAabbRun::Cancelled);
        }
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let mut controls_since_poll = 0usize;
        for s in &self.surfaces {
            for row in &s.cpw {
                for h in row {
                    let c = [h[0] / h[3], h[1] / h[3], h[2] / h[3]];
                    for k in 0..3 {
                        min[k] = min[k].min(next_down(c[k]));
                        max[k] = max[k].max(next_up(c[k]));
                    }
                    if control_aabb_poll_due(&mut controls_since_poll, should_cancel) {
                        return Ok(ControlAabbRun::Cancelled);
                    }
                }
            }
        }
        let support = Aabb::new(
            Point3::new(
                next_down(min[0] - pad),
                next_down(min[1] - pad),
                next_down(min[2] - pad),
            ),
            Point3::new(
                next_up(max[0] + pad),
                next_up(max[1] + pad),
                next_up(max[2] + pad),
            ),
        );
        if !support.is_finite() {
            return Err(NurbsError::Domain {
                what: "NURBS SDF support overflowed the finite AABB domain after outward padding"
                    .to_string(),
            });
        }
        if should_cancel() {
            return Ok(ControlAabbRun::Cancelled);
        }
        Ok(ControlAabbRun::Complete { aabb: support })
    }

    /// Measured distance to the kept surface region. Trimmed searches exclude
    /// certified-outside parameter cells and accept only certified-inside
    /// point witnesses. Unresolved boundary cells remain in the frontier.
    ///
    /// # Errors
    /// Returns a domain refusal for malformed query settings or excessive
    /// admitted work, and propagates surface/trim evaluation errors.
    pub fn distance(&self, q: [f64; 3], tol: f64, max_splits: u32) -> Result<SdfQuery, NurbsError> {
        self.distance_with_admission(q, tol, max_splits)
            .map(|result| result.query)
    }

    /// Query a shell under caller-owned split/trim limits and one checkpoint
    /// spanning conversion, cell classification, refinement and polish.
    ///
    /// This restart-only operation retains no resumable frontier. Cancellation
    /// publishes no partial query; a completed search without a kept witness
    /// returns `trim_downgrade` and an infinite upper estimate, never a miss.
    /// An expired or unenforceable ambient deadline requests drain and returns
    /// `Cancelled`. Static memory and work ceilings still apply. The caller
    /// owns scope drain and finalization and supplies the per-query quotas.
    ///
    /// # Errors
    /// Returns request, work/memory, exact trim arithmetic or allocation
    /// refusals. Trim-work exhaustion is a refusal, not a complete estimate.
    pub fn distance_with_budget_and_cx(
        &self,
        q: [f64; 3],
        tol: f64,
        budget: SdfDistanceBudget,
        cx: &Cx<'_>,
    ) -> Result<SdfDistanceRun, NurbsError> {
        self.check_memory_capability(cx.lease(), "nurbs-shell-distance")?;
        validate_distance_request(q, tol)?;
        let Some(mut should_stop) = sdf_deadline_checkpoint(cx, "nurbs-shell-distance") else {
            return Ok(SdfDistanceRun::Cancelled);
        };
        match self.distance_with_poll(q, tol, budget, cx.lease(), &mut should_stop)? {
            Some(result) => Ok(SdfDistanceRun::Complete {
                query: result.query,
            }),
            None => Ok(SdfDistanceRun::Cancelled),
        }
    }

    fn distance_with_admission(
        &self,
        q: [f64; 3],
        tol: f64,
        max_splits: u32,
    ) -> Result<SdfDistanceState<'_>, NurbsError> {
        self.check_memory_capability(None, "nurbs-shell-distance")?;
        validate_distance_request(q, tol)?;
        self.distance_with_poll(
            q,
            tol,
            self.default_distance_budget(max_splits)?,
            None,
            &mut || false,
        )?
        .ok_or_else(|| NurbsError::Domain {
            what: "non-cancelling shell distance observed cancellation".to_string(),
        })
    }

    fn distance_with_poll(
        &self,
        q: [f64; 3],
        tol: f64,
        budget: SdfDistanceBudget,
        lease: Option<&OperationMemoryLease>,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<Option<SdfDistanceState<'_>>, NurbsError> {
        if self
            .query_work_units_with_poll(budget, should_cancel)?
            .is_none()
        {
            return Ok(None);
        }
        self.distance_after_preflight(q, tol, budget, lease, should_cancel)
    }

    fn distance_after_preflight(
        &self,
        q: [f64; 3],
        tol: f64,
        budget: SdfDistanceBudget,
        lease: Option<&OperationMemoryLease>,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<Option<SdfDistanceState<'_>>, NurbsError> {
        let max_splits = budget.max_splits_per_surface;
        let surface_count = u64::try_from(self.surfaces.len()).map_err(|_| NurbsError::Domain {
            what: "NURBS shell surface count cannot be represented as u64".to_string(),
        })?;
        let requested_splits = u64::from(max_splits)
            .checked_mul(surface_count)
            .ok_or_else(|| NurbsError::Domain {
                what: "NURBS shell split accounting overflows u64".to_string(),
            })?;
        if requested_splits > u64::from(u32::MAX) {
            return Err(NurbsError::Domain {
                what: "NURBS shell worst-case split accounting exceeds u32".to_string(),
            });
        }
        let mut best: Option<(SdfQuery, AdmittedNurbsSurface<'_, f64>)> = None;
        let mut global_lower = f64::INFINITY;
        let mut total_splits = 0u32;
        let mut trim_work_remaining = budget.max_trim_work_units;
        for (idx, s) in self.surfaces.iter().enumerate() {
            if should_cancel() {
                return Ok(None);
            }
            // Shell construction validated these immutable private surfaces
            // and trim snapshots. Reuse that admission throughout the query.
            let admitted = s.admitted_after_validation();
            let trim = self.trims[idx]
                .as_ref()
                .map(TrimmedPatch::admitted_after_validation);
            let cd = if let Some(trim) = trim {
                let mut classify = |min, max, gate: &mut dyn FnMut() -> bool| {
                    classify_trim_cell(trim, min, max, &mut trim_work_remaining, lease, &mut || {
                        gate()
                    })
                };
                closest_point_surface_in_region_with_poll(
                    admitted,
                    q,
                    tol,
                    max_splits,
                    Some(&mut classify),
                    lease,
                    should_cancel,
                )?
            } else {
                closest_point_surface_in_region_with_poll(
                    admitted,
                    q,
                    tol,
                    max_splits,
                    None,
                    lease,
                    should_cancel,
                )?
            };
            let Some(cd) = cd else {
                return Ok(None);
            };
            global_lower = global_lower.min(cd.lower);
            total_splits =
                total_splits
                    .checked_add(cd.iterations)
                    .ok_or_else(|| NurbsError::Domain {
                        what: "NURBS shell split accounting exceeds u32".to_string(),
                    })?;
            let polished = if cd.upper.is_finite() {
                let _scratch =
                    reserve_differential_workspace(lease, "nurbs-surface-polish", admitted)?;
                let Some(polished) =
                    polish_upper_with_poll(admitted, q, cd.param, cd.upper, should_cancel)
                else {
                    return Ok(None);
                };
                polished
            } else {
                (cd.upper, cd.param)
            };
            let (upper, param, trim_downgrade) = if let Some(trim) = trim {
                let polished_kept = if polished.0 < cd.upper {
                    match classify_trim_cell(
                        trim,
                        polished.1,
                        polished.1,
                        &mut trim_work_remaining,
                        lease,
                        should_cancel,
                    )? {
                        TrimClassificationRun::Complete { classification } => {
                            classification == Classification::Inside
                        }
                        TrimClassificationRun::Cancelled => return Ok(None),
                    }
                } else {
                    false
                };
                if polished_kept {
                    (polished.0, polished.1, false)
                } else {
                    (cd.upper, cd.param, !cd.upper.is_finite())
                }
            } else {
                (polished.0, polished.1, false)
            };
            let cand = SdfQuery {
                lower: cd.lower.min(upper),
                upper,
                param,
                surface: idx,
                trim_downgrade,
                splits: 0,
            };
            best = Some(match best {
                None => (cand, admitted),
                // A point on a kept surface is a usable upper witness and
                // always outranks a numerically closer point that was trimmed
                // away. Within the same trim class, retain the smaller
                // evaluated distance deterministically.
                Some((b, _)) if b.trim_downgrade && !cand.trim_downgrade => (cand, admitted),
                Some((b, b_surface)) if !b.trim_downgrade && cand.trim_downgrade => (b, b_surface),
                Some((b, _)) if cand.upper < b.upper => (cand, admitted),
                Some(existing) => existing,
            });
        }
        let (mut out, admitted) = best.expect("non-empty shell");
        out.lower = global_lower.min(out.upper);
        out.splits = total_splits;
        if out.trim_downgrade {
            out.upper = f64::INFINITY;
        }
        if should_cancel() {
            return Ok(None);
        }
        Ok(Some(SdfDistanceState {
            query: out,
            surface: admitted,
            remaining_trim_work: trim_work_remaining,
        }))
    }
}

/// Exact rational endpoints of the 2^-20 cell containing a finite f64.
/// Multiplication by this power of two is exact while representable. Values
/// outside the exactly integral f64 grid-index range fail closed so no
/// saturating float-to-integer cast can manufacture trim authority.
fn trim_parameter_cell(value: f64) -> Option<(Rat, Rat)> {
    let scaled = value * TRIM_SCALE_F64;
    if !scaled.is_finite() || scaled.abs() > MAX_EXACT_GRID_INDEX {
        return None;
    }
    let lo_f = scaled.floor();
    let hi_f = scaled.ceil();
    if lo_f.abs() > MAX_EXACT_GRID_INDEX || hi_f.abs() > MAX_EXACT_GRID_INDEX {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    let lo = i128::from(lo_f as i64);
    #[allow(clippy::cast_possible_truncation)]
    let hi = i128::from(hi_f as i64);
    Some((Rat::new(lo, TRIM_SCALE), Rat::new(hi, TRIM_SCALE)))
}

fn classify_trim_cell(
    trim: AdmittedTrimmedPatch<'_>,
    min: [f64; 2],
    max: [f64; 2],
    work_remaining: &mut u128,
    lease: Option<&OperationMemoryLease>,
    should_cancel: &mut impl FnMut() -> bool,
) -> Result<TrimClassificationRun, NurbsError> {
    if should_cancel() {
        return Ok(TrimClassificationRun::Cancelled);
    }
    match (
        trim_parameter_cell(min[0]),
        trim_parameter_cell(min[1]),
        trim_parameter_cell(max[0]),
        trim_parameter_cell(max[1]),
    ) {
        (Some((umin, _)), Some((vmin, _)), Some((_, umax)), Some((_, vmax))) => trim
            .classify_box_with_resources(
                [[umin, vmin], [umax, vmax]],
                // A cell crossing a trim curve cannot become separated by
                // endlessly refining the curve. Retain its Boundary verdict
                // promptly and spend the query's effort splitting the cell.
                if min == max { 4 } else { 2 },
                work_remaining,
                lease,
                min[0] < max[0] && min[1] < max[1],
                should_cancel,
            ),
        // Out-of-range rationalization cannot exclude a cell or authorize a
        // witness. Retain ambiguity instead of saturating a float cast.
        _ => Ok(TrimClassificationRun::Complete {
            classification: Classification::Boundary,
        }),
    }
}

fn reserve_differential_workspace(
    lease: Option<&OperationMemoryLease>,
    site: &'static str,
    surface: AdmittedNurbsSurface<'_, f64>,
) -> Result<Option<LeaseCharge>, NurbsError> {
    if lease.is_none() {
        return Ok(None);
    }
    let (_, value) = surface.evaluation_envelope()?;
    let (_, partials) = surface.partials_envelope()?;
    reserve_geometry_bytes(lease, site, value.max(partials))
}

/// Damped Gauss–Newton on `min ‖S(u,v) − q‖²`: only an ACCEPTED
/// improvement (a strictly smaller evaluated distance inside the domain)
/// updates the answer, so the returned upper estimate comes from a genuinely
/// evaluated surface point (still ordinary, non-directed f64 arithmetic).
fn polish_upper_with_poll(
    s: AdmittedNurbsSurface<'_, f64>,
    q: [f64; 3],
    start: [f64; 2],
    upper0: f64,
    should_cancel: &mut impl FnMut() -> bool,
) -> Option<(f64, [f64; 2])> {
    let (ulo, uhi) = s.knots_u().domain();
    let (vlo, vhi) = s.knots_v().domain();
    let mut best = (upper0, start);
    let mut uv = start;
    for _ in 0..POLISH_STEPS {
        if should_cancel() {
            return None;
        }
        let (pos, du, dv) = match s.partials_with_poll(uv[0], uv[1], should_cancel) {
            Ok(SurfacePartialsRun::Complete { partials }) => partials,
            Ok(SurfacePartialsRun::Cancelled) => return None,
            Err(_) => break,
        };
        let r = [pos[0] - q[0], pos[1] - q[1], pos[2] - q[2]];
        // Normal equations of the 2x3 Jacobian.
        let (a, b, c) = (dot3(du, du), dot3(du, dv), dot3(dv, dv));
        let (g0, g1) = (dot3(du, r), dot3(dv, r));
        let detm = a * c - b * b;
        if detm.abs() < 1e-300 {
            break;
        }
        let step = [-(c * g0 - b * g1) / detm, -(a * g1 - b * g0) / detm];
        let mut damp = 1.0f64;
        let mut improved = false;
        for _ in 0..4 {
            if should_cancel() {
                return None;
            }
            let cand = [
                (uv[0] + damp * step[0]).clamp(ulo, uhi),
                (uv[1] + damp * step[1]).clamp(vlo, vhi),
            ];
            match s.eval_with_poll(cand[0], cand[1], should_cancel) {
                Ok(SurfaceEvaluationRun::Complete { point: p }) => {
                    let d = norm3([p[0] - q[0], p[1] - q[1], p[2] - q[2]]);
                    if d < best.0 {
                        best = (d, cand);
                        uv = cand;
                        improved = true;
                        break;
                    }
                }
                Ok(SurfaceEvaluationRun::Cancelled) => return None,
                Err(_) => {}
            }
            damp *= 0.25;
        }
        if !improved {
            break;
        }
    }
    if should_cancel() { None } else { Some(best) }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The Chart presentation of a [`ShellSdf`] (the router-visible form).
#[derive(Debug)]
pub struct ShellSdfChart {
    shell: ShellSdf,
    tol: f64,
    distance_budget: SdfDistanceBudget,
    distance_work_units: u64,
    support: Aabb,
}

impl ShellSdfChart {
    /// Wrap a shell with query effort settings.
    ///
    /// # Errors
    /// Returns a structured domain error for non-finite/negative settings or a
    /// configured query whose statically bounded work exceeds the legacy-path
    /// ceiling.
    pub fn new(
        shell: ShellSdf,
        tol: f64,
        max_splits: u32,
        support_pad: f64,
    ) -> Result<ShellSdfChart, NurbsError> {
        Self::new_impl(shell, tol, max_splits, support_pad, None)?.ok_or_else(|| {
            NurbsError::Structure {
                what: "non-cancelling NURBS chart construction was interrupted".to_string(),
            }
        })
    }

    /// Prepare the chart and project its control support using the caller's
    /// shared ambient budget. A stop exposes neither the chart nor a partial
    /// support.
    ///
    /// # Errors
    /// Refuses inconsistent contexts, malformed settings and static geometry
    /// or work limits.
    pub fn new_with_cx(
        shell: ShellSdf,
        tol: f64,
        max_splits: u32,
        support_pad: f64,
        budget: &mut AdmittedBudget<'_>,
        cx: &Cx<'_>,
    ) -> Result<ControlFlow<BudgetRefusal, Self>, NurbsError> {
        require_matching_budget(budget, cx)?;
        shell.check_memory_capability(cx.lease(), "nurbs-chart-admission")?;
        let chart = Self::new_impl(shell, tol, max_splits, support_pad, Some((budget, cx)))?;
        publish_sdf_result(chart, budget)
    }

    fn new_impl(
        mut shell: ShellSdf,
        tol: f64,
        max_splits: u32,
        support_pad: f64,
        mut budget: SdfBudget<'_, '_, '_>,
    ) -> Result<Option<Self>, NurbsError> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(NurbsError::Domain {
                what: "NURBS SDF tolerance must be finite and non-negative".to_string(),
            });
        }
        if !support_pad.is_finite() || support_pad < 0.0 {
            return Err(NurbsError::Domain {
                what: "NURBS SDF support padding must be finite and non-negative".to_string(),
            });
        }
        let distance_budget = shell.default_distance_budget(max_splits)?;
        let plan_work = sdf_work_units(shell.surfaces.len() as u128)?;
        if sdf_checkpoint_refused(&mut budget, "nurbs-chart-admission")
            || sdf_charge_refused(&mut budget, "nurbs-chart-plan", plan_work)
        {
            return Ok(None);
        }
        if budget.is_some() && !shell.admit_owned_memory(&mut budget)? {
            return Ok(None);
        }
        let Some(distance_work) = shell.query_work_units_with_poll(distance_budget, &mut || {
            sdf_checkpoint_refused(&mut budget, "nurbs-chart-distance-plan")
        })?
        else {
            return Ok(None);
        };
        enforce_control_aabb_work(shell.control_aabb_work_units)?;
        let support_work = sdf_work_units(shell.control_aabb_work_units)?;
        if sdf_checkpoint_refused(&mut budget, "nurbs-chart-support")
            || sdf_charge_refused(&mut budget, "nurbs-chart-support-work", support_work)
        {
            return Ok(None);
        }
        let ControlAabbRun::Complete { aabb: support } = shell
            .control_aabb_with_poll(support_pad, &mut || {
                sdf_checkpoint_refused(&mut budget, "nurbs-chart-support")
            })?
        else {
            return Ok(None);
        };
        if sdf_checkpoint_refused(&mut budget, "nurbs-chart-publication") {
            return Ok(None);
        }
        Ok(Some(ShellSdfChart {
            shell,
            tol,
            distance_budget,
            distance_work_units: sdf_work_units(distance_work)?,
            support,
        }))
    }

    /// Evaluate one measured point with the same ambient accountant used for
    /// shell, chart, or tile work. Cancellation or exhaustion returns a typed stop.
    ///
    /// # Errors
    /// Refuses inconsistent contexts, non-finite points and nested geometry
    /// errors.
    pub fn eval_with_cx(
        &self,
        x: Point3,
        budget: &mut AdmittedBudget<'_>,
        cx: &Cx<'_>,
    ) -> Result<ControlFlow<BudgetRefusal, ChartSample>, NurbsError> {
        require_matching_budget(budget, cx)?;
        self.shell
            .check_memory_capability(cx.lease(), "nurbs-chart-point")?;
        let q = [x.x, x.y, x.z];
        validate_distance_request(q, self.tol)?;
        let mut context = Some((&mut *budget, cx));
        if sdf_checkpoint_refused(&mut context, "nurbs-chart-point-admission")
            || sdf_charge_refused(
                &mut context,
                "nurbs-chart-point-work",
                self.distance_work_units,
            )
        {
            return publish_sdf_result(None, budget);
        }
        let sample = self.sample_with_poll(q, cx.lease(), &mut || {
            sdf_checkpoint_refused(&mut context, "nurbs-chart-point")
        })?;
        let reached_publication =
            !sdf_checkpoint_refused(&mut context, "nurbs-chart-point-publication");
        publish_sdf_result(reached_publication.then_some(sample), budget)
    }

    fn sample_with_poll(
        &self,
        q: [f64; 3],
        lease: Option<&OperationMemoryLease>,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<ChartSample, NurbsError> {
        let Some(mut result) = self.shell.distance_after_preflight(
            q,
            self.tol,
            self.distance_budget,
            lease,
            should_cancel,
        )?
        else {
            return Ok(unavailable_chart_sample());
        };
        let query = result.query;
        if query.trim_downgrade {
            // The found point is trimmed away, so it is not a witness on the
            // kept surface. Do not retain its finite value as the chart's
            // nominal distance: consumers that forget to inspect `error` must
            // fail closed too.
            return Ok(ChartSample {
                signed_distance: f64::INFINITY,
                gradient: None,
                lipschitz: None,
                error: NumericalCertificate::no_claim(),
            });
        }
        let (mut lo, mut hi) = (query.lower, query.upper);
        let Some((sign, gradient)) =
            self.sign_and_gradient(q, &mut result, lease, should_cancel)?
        else {
            // A declared orientation cannot assign sign through a singular or
            // contradictory local chart. Preserve no nominal finite value that
            // a consumer could misread while ignoring the certificate.
            return Ok(ChartSample {
                signed_distance: f64::INFINITY,
                gradient: None,
                lipschitz: None,
                error: NumericalCertificate::no_claim(),
            });
        };
        let signed = sign * query.upper;
        if sign < 0.0 {
            (lo, hi) = (-hi, -lo);
        }
        if should_cancel() {
            return Ok(unavailable_chart_sample());
        }
        Ok(ChartSample {
            signed_distance: signed,
            gradient,
            lipschitz: None,
            error: NumericalCertificate::estimate(lo, hi),
        })
    }

    /// Sign from declared orientation (unit normal · unit offset); gradient from
    /// the offset direction when it is well-defined. A singular closest
    /// parameter triggers a deterministic nearby regular-witness search. On a
    /// trimmed surface the connecting closed parameter box must be kept.
    fn sign_and_gradient(
        &self,
        q: [f64; 3],
        result: &mut SdfDistanceState<'_>,
        lease: Option<&OperationMemoryLease>,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<Option<(f64, Option<Vec3>)>, NurbsError> {
        if should_cancel() {
            return Ok(None);
        }
        let _scratch = reserve_differential_workspace(lease, "nurbs-surface-sign", result.surface)?;
        match self.shell.orientation {
            Orientation::Unknown => Ok(Some((
                1.0,
                unsigned_gradient(result.surface, q, result.query.param, should_cancel),
            ))),
            Orientation::Outward => {
                if let Some(sign) =
                    oriented_sign_at(result.surface, q, result.query.param, should_cancel)
                {
                    return Ok(Some(sign));
                }
                self.regular_witness_sign(q, result, lease, should_cancel)
            }
        }
    }

    fn regular_witness_sign(
        &self,
        q: [f64; 3],
        result: &mut SdfDistanceState<'_>,
        lease: Option<&OperationMemoryLease>,
        should_cancel: &mut impl FnMut() -> bool,
    ) -> Result<Option<(f64, Option<Vec3>)>, NurbsError> {
        if should_cancel() {
            return Ok(None);
        }
        let surface = result.surface;
        let query = result.query;
        let trim = self.shell.trims[query.surface]
            .as_ref()
            .map(TrimmedPatch::admitted_after_validation);
        let spans_at_witness = if trim.is_some() {
            // An admitted surface may break across a full knot. Keep the
            // substitute on the same owned span on both axes.
            let mut bounds = [(0.0, 0.0, false); 2];
            for (axis, knots) in [surface.knots_u(), surface.knots_v()]
                .into_iter()
                .enumerate()
            {
                let KnotSpanRun::Complete { span } =
                    knots.span_with_poll(query.param[axis], should_cancel)?
                else {
                    return Ok(None);
                };
                let lo = knots.knots()[span];
                let hi = knots.knots()[span + 1];
                bounds[axis] = (lo, hi, hi == knots.domain().1);
            }
            Some(bounds)
        } else {
            None
        };
        let (ulo, uhi) = surface.knots_u().domain();
        let (vlo, vhi) = surface.knots_v().domain();
        let spans = [uhi - ulo, vhi - vlo];
        if spans.iter().any(|span| !span.is_finite() || *span <= 0.0) {
            return Ok(None);
        }
        let slack = self
            .tol
            .max(256.0 * f64::EPSILON * query.upper.abs().max(1.0));
        let admitted_upper = query.upper + slack;
        if !admitted_upper.is_finite() {
            return Ok(None);
        }
        let mut best: Option<(f64, [f64; 2], f64, Option<Vec3>)> = None;
        let mut observed_sign = None;
        for exponent in [8, 12, 16, 20, 24, 28, 32, 36, 40, 44] {
            let scale = fs_math::det::powi(2.0, -exponent);
            let du = spans[0] * scale;
            let dv = spans[1] * scale;
            for candidate in [
                [(query.param[0] + du).min(uhi), query.param[1]],
                [(query.param[0] - du).max(ulo), query.param[1]],
                [query.param[0], (query.param[1] + dv).min(vhi)],
                [query.param[0], (query.param[1] - dv).max(vlo)],
                [
                    (query.param[0] + du).min(uhi),
                    (query.param[1] + dv).min(vhi),
                ],
                [
                    (query.param[0] + du).min(uhi),
                    (query.param[1] - dv).max(vlo),
                ],
                [
                    (query.param[0] - du).max(ulo),
                    (query.param[1] + dv).min(vhi),
                ],
                [
                    (query.param[0] - du).max(ulo),
                    (query.param[1] - dv).max(vlo),
                ],
            ] {
                if should_cancel() {
                    return Ok(None);
                }
                if candidate == query.param
                    || spans_at_witness.is_some_and(|bounds| {
                        candidate
                            .into_iter()
                            .zip(bounds)
                            .any(|(value, (lo, hi, includes_hi))| {
                                value < lo || value > hi || (value == hi && !includes_hi)
                            })
                    })
                {
                    continue;
                }
                let position =
                    match surface.eval_with_poll(candidate[0], candidate[1], should_cancel) {
                        Ok(SurfaceEvaluationRun::Complete { point }) => point,
                        Ok(SurfaceEvaluationRun::Cancelled) => return Ok(None),
                        Err(_) => continue,
                    };
                let distance = norm3([position[0] - q[0], position[1] - q[1], position[2] - q[2]]);
                if !distance.is_finite() || distance > admitted_upper {
                    continue;
                }
                if let Some(trim) = trim {
                    let min = core::array::from_fn(|axis| query.param[axis].min(candidate[axis]));
                    let max = core::array::from_fn(|axis| query.param[axis].max(candidate[axis]));
                    match classify_trim_cell(
                        trim,
                        min,
                        max,
                        &mut result.remaining_trim_work,
                        lease,
                        should_cancel,
                    )? {
                        TrimClassificationRun::Complete {
                            classification: Classification::Inside,
                        } => {}
                        TrimClassificationRun::Complete { .. } => continue,
                        TrimClassificationRun::Cancelled => return Ok(None),
                    }
                }
                let Some((sign, gradient)) = oriented_sign_at(surface, q, candidate, should_cancel)
                else {
                    continue;
                };
                if observed_sign.is_some_and(|seen| seen != sign) {
                    return Ok(None);
                }
                observed_sign = Some(sign);
                let replace = best.as_ref().is_none_or(|current| {
                    distance.total_cmp(&current.0).is_lt()
                        || (distance.to_bits() == current.0.to_bits()
                            && candidate
                                .into_iter()
                                .map(f64::to_bits)
                                .cmp(current.1.into_iter().map(f64::to_bits))
                                .is_lt())
                });
                if replace {
                    best = Some((distance, candidate, sign, gradient));
                }
            }
        }
        Ok(best.map(|(_, _, sign, gradient)| (sign, gradient)))
    }
}

fn unsigned_gradient(
    surface: AdmittedNurbsSurface<'_, f64>,
    q: [f64; 3],
    param: [f64; 2],
    should_cancel: &mut impl FnMut() -> bool,
) -> Option<Vec3> {
    let SurfacePartialsRun::Complete {
        partials: (position, _, _),
    } = surface
        .partials_with_poll(param[0], param[1], should_cancel)
        .ok()?
    else {
        return None;
    };
    let offset = [q[0] - position[0], q[1] - position[1], q[2] - position[2]];
    let norm = norm3(offset);
    if !norm.is_finite() || norm == 0.0 {
        return None;
    }
    Some(Vec3::new(
        offset[0] / norm,
        offset[1] / norm,
        offset[2] / norm,
    ))
}

fn oriented_sign_at(
    surface: AdmittedNurbsSurface<'_, f64>,
    q: [f64; 3],
    param: [f64; 2],
    should_cancel: &mut impl FnMut() -> bool,
) -> Option<(f64, Option<Vec3>)> {
    let SurfacePartialsRun::Complete {
        partials: (position, du, dv),
    } = surface
        .partials_with_poll(param[0], param[1], should_cancel)
        .ok()?
    else {
        return None;
    };
    if position
        .iter()
        .chain(du.iter())
        .chain(dv.iter())
        .any(|value| !value.is_finite())
    {
        return None;
    }
    let du_norm = norm3(du);
    let dv_norm = norm3(dv);
    if !du_norm.is_finite() || !dv_norm.is_finite() || du_norm == 0.0 || dv_norm == 0.0 {
        return None;
    }
    let unit_u = du.map(|value| value / du_norm);
    let unit_v = dv.map(|value| value / dv_norm);
    let normal = [
        unit_u[1] * unit_v[2] - unit_u[2] * unit_v[1],
        unit_u[2] * unit_v[0] - unit_u[0] * unit_v[2],
        unit_u[0] * unit_v[1] - unit_u[1] * unit_v[0],
    ];
    let normal_norm = norm3(normal);
    if !normal_norm.is_finite() || normal_norm <= 256.0 * f64::EPSILON {
        return None;
    }
    let unit_normal = normal.map(|value| value / normal_norm);
    let offset = [q[0] - position[0], q[1] - position[1], q[2] - position[2]];
    let offset_norm = norm3(offset);
    if !offset_norm.is_finite() {
        return None;
    }
    if offset_norm == 0.0 {
        return Some((
            1.0,
            Some(Vec3::new(unit_normal[0], unit_normal[1], unit_normal[2])),
        ));
    }
    let unit_offset = offset.map(|value| value / offset_norm);
    let alignment = dot3(unit_normal, unit_offset);
    if !alignment.is_finite() || alignment.abs() <= 256.0 * f64::EPSILON {
        return None;
    }
    let sign = if alignment < 0.0 { -1.0 } else { 1.0 };
    let gradient = Vec3::new(unit_offset[0], unit_offset[1], unit_offset[2]);
    Some((
        sign,
        Some(if sign < 0.0 {
            gradient.scale(-1.0)
        } else {
            gradient
        }),
    ))
}

impl Chart for ShellSdfChart {
    fn eval(&self, x: Point3, cx: &Cx<'_>) -> ChartSample {
        let q = [x.x, x.y, x.z];
        if self
            .shell
            .check_memory_capability(cx.lease(), "nurbs-chart-point")
            .is_err()
            || validate_distance_request(q, self.tol).is_err()
        {
            return unavailable_chart_sample();
        }
        let Some(mut should_stop) = sdf_deadline_checkpoint(cx, "nurbs-chart-point") else {
            return unavailable_chart_sample();
        };
        match self.sample_with_poll(q, cx.lease(), &mut should_stop) {
            Ok(sample) => sample,
            Err(NurbsError::MemoryLease(refusal)) => {
                let _ = cx.refuse(TileFailure::Allocation(refusal.into()));
                unavailable_chart_sample()
            }
            Err(_) => unavailable_chart_sample(),
        }
    }

    fn support(&self) -> Aabb {
        self.support
    }

    fn topology_hint(&self) -> BettiBounds {
        BettiBounds::unknown()
    }

    fn name(&self) -> &'static str {
        match self.shell.orientation {
            Orientation::Outward => "nurbs-sdf/estimated-signed",
            Orientation::Unknown => "nurbs-sdf/estimated-unsigned",
        }
    }

    fn differentiability(&self) -> Differentiability {
        Differentiability::Unknown
    }
}

fn unavailable_chart_sample() -> ChartSample {
    ChartSample {
        signed_distance: f64::INFINITY,
        gradient: None,
        lipschitz: None,
        error: NumericalCertificate::no_claim(),
    }
}

/// Enforce an absolute deadline for entry points that take no shared quota ledger.
fn sdf_deadline_checkpoint<'a>(
    cx: &'a Cx<'_>,
    phase: &'static str,
) -> Option<impl FnMut() -> bool + 'a> {
    let mut deadline = if cx.budget().deadline.is_some() {
        let Ok(admitted) = AdmittedBudget::admit_ambient(cx, 0) else {
            cx.cancel_gate().request();
            return None;
        };
        Some(admitted)
    } else {
        None
    };
    Some(move || {
        let Some(budget) = &mut deadline else {
            return cx.checkpoint().is_err();
        };
        let stop = budget.observe_deadline(phase, cx).is_err();
        if stop {
            cx.cancel_gate().request();
        }
        stop
    })
}

#[cfg(test)]
mod tests {
    use super::{
        ControlAabbRun, Orientation, SDF_CONTROL_AABB_MAX_WORK_UNITS, SDF_CONTROL_AABB_PHASE_WORK,
        SDF_CONTROL_AABB_WORK_PER_CONTROL, SdfDistanceBudget, ShellSdf, classify_trim_cell,
        enforce_control_aabb_work, store_f32_with_error,
    };
    use crate::NurbsError;
    use crate::basis::KnotVector;
    use crate::curve::NurbsCurve;
    use crate::rat::Rat;
    use crate::surface::NurbsSurface;
    use crate::trim::{Classification, TrimClassificationRun, TrimLoop, TrimmedPatch};

    fn unit_square_trim() -> TrimmedPatch {
        let knots = KnotVector::new(
            vec![
                Rat::int(0),
                Rat::int(0),
                Rat::new(1, 4),
                Rat::new(1, 2),
                Rat::new(3, 4),
                Rat::int(1),
                Rat::int(1),
            ],
            1,
        )
        .expect("square knots");
        let curve = NurbsCurve::new(
            knots,
            &[
                [Rat::int(0), Rat::int(0)],
                [Rat::int(1), Rat::int(0)],
                [Rat::int(1), Rat::int(1)],
                [Rat::int(0), Rat::int(1)],
                [Rat::int(0), Rat::int(0)],
            ],
            &[Rat::int(1); 5],
        )
        .expect("square curve");
        TrimmedPatch::new(vec![TrimLoop::new(curve).expect("closed square")])
    }

    #[allow(clippy::cast_precision_loss)]
    fn long_control_surface() -> NurbsSurface<f64> {
        let u_controls = 65usize;
        let mut u_knots = Vec::with_capacity(u_controls + 2);
        u_knots.extend([0.0, 0.0]);
        for index in 1..u_controls - 1 {
            u_knots.push(index as f64 / (u_controls - 1) as f64);
        }
        u_knots.extend([1.0, 1.0]);
        let knots_u = KnotVector::new(u_knots, 1).expect("long support U knots");
        let knots_v = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("linear support V knots");
        let points: Vec<Vec<[f64; 3]>> = (0..u_controls)
            .map(|u| {
                let x = u as f64 / (u_controls - 1) as f64;
                vec![[x, 0.0, 0.0], [x, 1.0, 0.0]]
            })
            .collect();
        let weights = vec![vec![1.0; 2]; u_controls];
        NurbsSurface::new(knots_u, knots_v, &points, &weights).expect("long support surface")
    }

    fn long_control_shell() -> ShellSdf {
        ShellSdf::new(
            vec![long_control_surface()],
            vec![None],
            Orientation::Unknown,
        )
        .expect("long control shell")
    }

    #[test]
    fn control_aabb_work_gate_is_boundary_exact_and_precedes_cancellation() {
        assert!(enforce_control_aabb_work(SDF_CONTROL_AABB_MAX_WORK_UNITS).is_ok());
        assert!(matches!(
            enforce_control_aabb_work(SDF_CONTROL_AABB_MAX_WORK_UNITS + 1),
            Err(NurbsError::Domain { ref what }) if what.contains("work units")
        ));

        let mut shell = long_control_shell();
        assert_eq!(
            shell.control_aabb_work_units,
            SDF_CONTROL_AABB_PHASE_WORK + 130 * SDF_CONTROL_AABB_WORK_PER_CONTROL
        );
        let two_surface_shell = ShellSdf::new(
            vec![long_control_surface(), long_control_surface()],
            vec![None, None],
            Orientation::Unknown,
        )
        .expect("two-surface support shell");
        assert_eq!(
            two_surface_shell.control_aabb_work_units,
            SDF_CONTROL_AABB_PHASE_WORK + 260 * SDF_CONTROL_AABB_WORK_PER_CONTROL
        );

        shell.control_aabb_work_units = SDF_CONTROL_AABB_MAX_WORK_UNITS + 1;
        let mut polls = 0usize;
        let error = shell
            .control_aabb_with_poll(0.0, &mut || {
                polls += 1;
                true
            })
            .expect_err("work refusal must precede cancellation");
        assert!(error.to_string().contains("work units"));
        assert_eq!(polls, 0);

        let padding_error = shell
            .control_aabb_with_poll(f64::NAN, &mut || {
                polls += 1;
                true
            })
            .expect_err("padding refusal must precede work and cancellation");
        assert!(padding_error.to_string().contains("padding"));
        assert_eq!(polls, 0);
    }

    #[test]
    fn control_aabb_finite_support_refusal_precedes_publication_cancellation() {
        let line = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("extreme support knots");
        let points = vec![vec![[f64::MAX, 0.0, 0.0]; 2]; 2];
        let weights = vec![vec![1.0; 2]; 2];
        let surface = NurbsSurface::new(line.clone(), line, &points, &weights)
            .expect("finite extreme surface");
        let shell = ShellSdf::new(vec![surface], vec![None], Orientation::Unknown)
            .expect("finite extreme shell");
        let mut polls = 0usize;
        let error = shell
            .control_aabb_with_poll(0.0, &mut || {
                polls += 1;
                polls == 2
            })
            .expect_err("finite-support overflow must beat final cancellation");
        assert!(error.to_string().contains("finite AABB"));
        assert_eq!(
            polls, 1,
            "the failing support is never offered for publication"
        );
    }

    #[test]
    fn control_aabb_polling_is_bounded_and_gates_publication() {
        let run = |target: Option<usize>| {
            let shell = long_control_shell();
            let mut polls = 0usize;
            let outcome = shell
                .control_aabb_with_poll(0.0, &mut || {
                    polls += 1;
                    target == Some(polls)
                })
                .expect("valid support traversal");
            (outcome, polls)
        };
        assert_eq!(run(Some(2)), (ControlAabbRun::Cancelled, 2));
        assert_eq!(run(None).1, 4);
        assert_eq!(run(Some(4)), (ControlAabbRun::Cancelled, 4));
    }

    #[test]
    fn trim_search_reuses_one_allowance_and_keeps_crossing_cells_ambiguous() {
        let trim = unit_square_trim();
        let admitted = trim.admit().expect("trim admission");
        let mut remaining = 1_048_576u128;
        for (min, max, expected) in [
            ([0.0, 0.0], [1.0, 1.0], Classification::Boundary),
            ([0.5, 0.5], [0.5, 0.5], Classification::Inside),
            ([2.0, 2.0], [3.0, 3.0], Classification::Outside),
        ] {
            let before = remaining;
            assert_eq!(
                classify_trim_cell(admitted, min, max, &mut remaining, None, &mut || false)
                    .expect("classification"),
                TrimClassificationRun::Complete {
                    classification: expected
                },
            );
            assert!(remaining < before, "each call spends the same allowance");
        }
        assert!(
            classify_trim_cell(admitted, [0.5; 2], [0.5; 2], &mut 0, None, &mut || false).is_err()
        );
    }

    #[test]
    fn distance_cancellation_interrupts_search_and_final_publication() {
        let knots = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("knots");
        let surface = NurbsSurface::new(
            knots.clone(),
            knots,
            &[
                vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                vec![[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
            ],
            &[vec![1.0; 2], vec![1.0; 2]],
        )
        .expect("plane");
        let shell = ShellSdf::new(
            vec![surface],
            vec![Some(unit_square_trim())],
            Orientation::Unknown,
        )
        .expect("trimmed shell");
        let budget = SdfDistanceBudget {
            max_splits_per_surface: 16,
            max_trim_work_units: 1_048_576,
        };
        let mut polls = 0usize;
        let reference = shell
            .distance_with_poll([0.3, 0.4, 0.5], 1e-3, budget, None, &mut || {
                polls += 1;
                false
            })
            .expect("complete reference")
            .expect("not cancelled")
            .query;
        assert!(reference.upper.is_finite());
        assert!(polls > 10);
        for boundary in [1, 2, polls / 4, polls / 2, polls - 1, polls] {
            let mut visited = 0usize;
            let cancelled = shell
                .distance_with_poll([0.3, 0.4, 0.5], 1e-3, budget, None, &mut || {
                    visited += 1;
                    visited == boundary
                })
                .expect("cancelled query is not a numerical refusal");
            assert!(
                cancelled.is_none(),
                "boundary {boundary} must publish no query"
            );
            assert_eq!(
                visited, boundary,
                "no work checkpoint follows observed cancellation"
            );
        }
    }

    #[test]
    fn f32_storage_error_covers_rounding_and_signed_underflow() {
        let ordinary = 1.0 + f64::EPSILON;
        let (stored, error) = store_f32_with_error(ordinary);
        assert_eq!(stored, 1.0);
        assert!(error >= (ordinary - f64::from(stored)).abs());

        let tiny_negative = -f64::from(f32::from_bits(1)) / 4.0;
        let (stored_zero, underflow_error) = store_f32_with_error(tiny_negative);
        assert_eq!(stored_zero.to_bits(), (-0.0f32).to_bits());
        assert!(underflow_error >= tiny_negative.abs());
        assert!(underflow_error.is_finite());
    }
}

/// One generated tile of measured samples on a regular grid.
#[derive(Debug, Clone)]
pub struct SdfTile {
    /// Grid resolution per axis.
    pub n: usize,
    /// Field values (x-fastest), signed per the shell orientation; a
    /// downgraded cell stores positive infinity as an unusable sentinel.
    /// Finite values use ordinary IEEE-754 f64→f32 rounding; a nonzero value
    /// may therefore become a signed zero, with that loss reported separately.
    pub values: Vec<f32>,
    /// Worst pre-storage measured bracket width among near-surface cells.
    pub worst_near_width: f64,
    /// Worst pre-storage width among far cells (cheap bounds are allowed there).
    pub worst_far_width: f64,
    /// Worst outward-expanded absolute f64→f32 storage error among usable
    /// near-surface cells; infinity if any such cell is unusable.
    pub worst_near_storage_error: f64,
    /// Worst outward-expanded absolute f64→f32 storage error among usable far
    /// cells; infinity if any such cell is unusable.
    pub worst_far_storage_error: f64,
    /// Total branch-and-bound splits (the throughput ledger line).
    pub total_splits: u64,
    /// Total unusable cells represented by the positive-infinity sentinel.
    pub downgraded: usize,
    /// Unusable because trim classification could not retain a kept-surface
    /// witness.
    pub trim_downgraded: usize,
    /// Unusable because declared orientation could not establish a consistent
    /// sign at a regular witness.
    pub sign_downgraded: usize,
    /// Unusable because a finite f64 value is outside finite f32 range.
    pub range_downgraded: usize,
}

/// Settings and output limits for one transactional grid conversion.
#[derive(Debug, Clone, Copy)]
pub struct SdfTileRequest {
    /// Samples per axis.
    pub n: usize,
    /// Requested near-surface distance tolerance.
    pub tol_near: f64,
    /// Maximum splits in each fine per-surface search.
    pub max_splits: u32,
    /// Highest admitted grid sample count across all three axes.
    pub max_samples: usize,
    /// Maximum requested value-buffer bytes (four bytes per grid sample).
    pub max_output_bytes: usize,
}

/// Terminal result from sampling a complete tile under a shared budget.
#[must_use]
#[derive(Debug)]
pub enum SdfTileRun {
    /// All samples and storage summaries passed the publication checkpoint.
    Complete {
        /// The finished, measured grid.
        tile: SdfTileOutput,
    },
    /// The caller's budget latched cancellation, deadline, poll, or cost
    /// refusal. The operation publishes no value buffer or partial summary.
    Stopped {
        /// Exact refusal observed by the caller's shared accountant.
        reason: BudgetRefusal,
    },
}

/// A completed SDF tile that keeps any operation-lease reservation alive.
#[derive(Debug)]
pub struct SdfTileOutput {
    tile: SdfTile,
    memory: Option<LeaseCharge>,
}

impl SdfTileOutput {
    /// The quantized payload bytes held against the operation lease.
    #[must_use]
    pub fn leased_bytes(&self) -> u64 {
        self.memory.as_ref().map_or(0, LeaseCharge::bytes)
    }
}

impl Deref for SdfTileOutput {
    type Target = SdfTile;

    fn deref(&self) -> &Self::Target {
        &self.tile
    }
}

fn store_f32_with_error(value: f64) -> (f32, f64) {
    #[allow(clippy::cast_possible_truncation)]
    let stored = value as f32;
    let error = (value - f64::from(stored)).abs();
    let outward_error = if error == 0.0 { 0.0 } else { next_up(error) };
    (stored, outward_error)
}

/// Tiled generation with adaptive effort under defensive static ceilings:
/// a tighter requested tolerance inside the near band (|d| ≤ 2 cell
/// diagonals), and cheaper measured bounds elsewhere.
///
/// # Errors
/// Returns a structured domain/structure error for malformed tile settings,
/// overflow, requests above the defensive static ceilings, allocation refusal,
/// or a structural surface error.
pub fn generate_tile(
    chart: &ShellSdfChart,
    aabb: &Aabb,
    n: usize,
    tol_near: f64,
    max_splits: u32,
) -> Result<SdfTile, NurbsError> {
    chart
        .shell
        .check_memory_capability(None, "nurbs-tile-admission")?;
    let request = SdfTileRequest {
        n,
        tol_near,
        max_splits,
        max_samples: SDF_TILE_MAX_SAMPLES,
        max_output_bytes: SDF_TILE_MAX_SAMPLES * core::mem::size_of::<f32>(),
    };
    generate_tile_impl(chart, aabb, request, None)?
        .map(|output| output.tile)
        .ok_or_else(|| NurbsError::Structure {
            what: "non-cancelling SDF tile generation was interrupted".to_string(),
        })
}

/// Generate a tile using the caller's reusable, admitted budget. The full
/// coarse-plus-fine work envelope is charged before grid allocation and kept
/// charged on interruption. Reuse the accountant across tiles to share poll
/// and work quotas without renewing them. The accountant must be admitted
/// from the invocation's ambient context.
///
/// Bounds on grid output and on each nested search's temporary frontier are
/// checked separately. A supplied operation lease admits the grid before
/// allocation and the output holds that reservation until dropped.
/// Checkpoints span each admitted surface, nested search,
/// quantization, and publication. Cancellation drops private scratch and the
/// partial grid. This synchronous, restart-only function exposes no frontier
/// or checkpoint and the caller owns executor-scope drain and finalization.
///
/// # Errors
/// Returns a structured error for inconsistent contexts, malformed or
/// excessive requests, allocation failure, or nested numerical refusals.
pub fn generate_tile_with_cx(
    chart: &ShellSdfChart,
    aabb: &Aabb,
    request: SdfTileRequest,
    budget: &mut AdmittedBudget<'_>,
    cx: &Cx<'_>,
) -> Result<SdfTileRun, NurbsError> {
    require_matching_budget(budget, cx)?;
    chart
        .shell
        .check_memory_capability(cx.lease(), "nurbs-tile-admission")?;
    let tile = generate_tile_impl(chart, aabb, request, Some((budget, cx)))?;
    Ok(match publish_sdf_result(tile, budget)? {
        ControlFlow::Continue(tile) => SdfTileRun::Complete { tile },
        ControlFlow::Break(reason) => SdfTileRun::Stopped { reason },
    })
}

type SdfBudget<'run, 'clock, 'scope> = Option<(&'run mut AdmittedBudget<'clock>, &'run Cx<'scope>)>;

fn sdf_lease<'scope>(budget: &SdfBudget<'_, '_, 'scope>) -> Option<&'scope OperationMemoryLease> {
    budget.as_ref().and_then(|(_, cx)| cx.lease())
}

fn payload_capacity_bytes<T>(buffer: &Vec<T>) -> u128 {
    buffer.capacity() as u128 * core::mem::size_of::<T>() as u128
}

fn require_matching_budget(budget: &AdmittedBudget<'_>, cx: &Cx<'_>) -> Result<(), NurbsError> {
    if !budget.matches_ambient_context(cx) {
        return Err(NurbsError::Domain {
            what: "NURBS SDF requires a budget admitted from the supplied ambient Cx".to_string(),
        });
    }
    Ok(())
}

fn publish_sdf_result<T>(
    result: Option<T>,
    budget: &AdmittedBudget<'_>,
) -> Result<ControlFlow<BudgetRefusal, T>, NurbsError> {
    if let Some(reason) = budget.consumption().refusal {
        return Ok(ControlFlow::Break(reason));
    }
    result
        .map(ControlFlow::Continue)
        .ok_or_else(|| NurbsError::Structure {
            what: "NURBS SDF stopped without an accountant refusal".to_string(),
        })
}

fn sdf_work_units(work: u128) -> Result<u64, NurbsError> {
    u64::try_from(work).map_err(|_| NurbsError::Domain {
        what: "NURBS SDF work does not fit the caller's u64 accounting".to_string(),
    })
}

fn sdf_checkpoint_refused(budget: &mut SdfBudget<'_, '_, '_>, phase: &'static str) -> bool {
    budget
        .as_mut()
        .is_some_and(|(budget, cx)| budget.checkpoint(phase, cx).is_err())
}

fn sdf_charge_refused(budget: &mut SdfBudget<'_, '_, '_>, phase: &'static str, work: u64) -> bool {
    budget
        .as_mut()
        .is_some_and(|(accountant, _)| accountant.charge_cost(phase, work).is_err())
}

fn generate_tile_impl(
    chart: &ShellSdfChart,
    aabb: &Aabb,
    request: SdfTileRequest,
    mut budget: SdfBudget<'_, '_, '_>,
) -> Result<Option<SdfTileOutput>, NurbsError> {
    let lease = sdf_lease(&budget);
    let SdfTileRequest {
        n,
        tol_near,
        max_splits,
        max_samples,
        max_output_bytes,
    } = request;
    if n < 2 {
        return Err(NurbsError::Domain {
            what: "an SDF tile needs at least 2 samples per axis".to_string(),
        });
    }
    if !aabb.is_finite() {
        return Err(NurbsError::Domain {
            what: "an SDF tile requires a finite well-formed AABB".to_string(),
        });
    }
    if !tol_near.is_finite() || tol_near < 0.0 {
        return Err(NurbsError::Domain {
            what: "SDF tile tolerance must be finite and non-negative".to_string(),
        });
    }
    if max_splits > CLOSEST_MAX_SPLITS {
        return Err(NurbsError::Domain {
            what: "SDF tile split request exceeds the defensive legacy-path ceiling".to_string(),
        });
    }
    let sample_count = n
        .checked_mul(n)
        .and_then(|square| square.checked_mul(n))
        .ok_or_else(|| NurbsError::Domain {
            what: "SDF tile sample count overflows usize".to_string(),
        })?;
    let sample_limit = SDF_TILE_MAX_SAMPLES.min(max_samples);
    if sample_count > sample_limit {
        return Err(NurbsError::Domain {
            what: format!(
                "SDF tile sample count {sample_count} exceeds admitted ceiling {sample_limit}"
            ),
        });
    }
    let output_bytes = sample_count
        .checked_mul(core::mem::size_of::<f32>())
        .ok_or_else(|| NurbsError::Domain {
            what: "SDF tile output byte count overflows usize".to_string(),
        })?;
    if output_bytes > max_output_bytes {
        return Err(NurbsError::Domain {
            what: format!("SDF tile needs {output_bytes} output bytes, limit {max_output_bytes}"),
        });
    }
    let sample_count_u128 = u128::try_from(sample_count).map_err(|_| NurbsError::Domain {
        what: "SDF tile sample count cannot be represented as u128".to_string(),
    })?;
    let surface_count =
        u128::try_from(chart.shell.surfaces.len()).map_err(|_| NurbsError::Domain {
            what: "SDF shell surface count cannot be represented as u128".to_string(),
        })?;
    let splits_per_query = u128::from(max_splits)
        .checked_mul(surface_count)
        .ok_or_else(|| NurbsError::Domain {
            what: "SDF shell per-query split count overflows u128".to_string(),
        })?;
    if splits_per_query > u128::from(u32::MAX) {
        return Err(NurbsError::Domain {
            what: "SDF shell per-query split accounting exceeds u32".to_string(),
        });
    }
    let coarse_budget = chart.shell.default_distance_budget(max_splits / 4)?;
    let fine_budget = chart.shell.default_distance_budget(max_splits)?;
    let mut planning_refused = || sdf_checkpoint_refused(&mut budget, "nurbs-tile-preflight");
    let Some(coarse_work) = chart
        .shell
        .query_work_units_with_poll(coarse_budget, &mut planning_refused)?
    else {
        return Ok(None);
    };
    let Some(fine_work) = chart
        .shell
        .query_work_units_with_poll(fine_budget, &mut planning_refused)?
    else {
        return Ok(None);
    };
    let worst_case_work = sample_count_u128
        .checked_mul(
            coarse_work
                .checked_add(fine_work)
                .ok_or_else(|| NurbsError::Domain {
                    what: "SDF tile per-sample work accounting overflows u128".to_string(),
                })?,
        )
        .ok_or_else(|| NurbsError::Domain {
            what: "SDF tile worst-case work count overflows u128".to_string(),
        })?;
    if worst_case_work > SDF_TILE_MAX_WORST_CASE_WORK {
        return Err(NurbsError::Domain {
            what: format!(
                "SDF tile worst-case work request {worst_case_work} exceeds defensive ceiling {SDF_TILE_MAX_WORST_CASE_WORK}"
            ),
        });
    }
    #[allow(clippy::cast_precision_loss)]
    let step = [
        (aabb.max.x - aabb.min.x) / (n - 1) as f64,
        (aabb.max.y - aabb.min.y) / (n - 1) as f64,
        (aabb.max.z - aabb.min.z) / (n - 1) as f64,
    ];
    let diag = norm3(step);
    if step.iter().any(|value| !value.is_finite()) || !diag.is_finite() {
        return Err(NurbsError::Domain {
            what: "SDF tile step or diagonal is not representable as finite f64".to_string(),
        });
    }
    // Refinement fires within two diagonals of the surface; the tighter
    // measured-effort lane is used only for cells adjacent by this heuristic
    // (medial-axis
    // cells are equidistant from many patches — hull pruning stalls
    // there, and the estimate honestly stays wider).
    let refine_band = 2.0 * diag;
    let near_band = 0.75 * diag;
    let tol_far = (refine_band * 0.5).max(tol_near);
    if !refine_band.is_finite() || !near_band.is_finite() || !tol_far.is_finite() {
        return Err(NurbsError::Domain {
            what: "SDF tile refinement scale is not representable as finite f64".to_string(),
        });
    }
    if sdf_checkpoint_refused(&mut budget, "nurbs-tile-allocation")
        || sdf_charge_refused(
            &mut budget,
            "nurbs-tile-work",
            sdf_work_units(worst_case_work)?,
        )
    {
        return Ok(None);
    }
    let memory = reserve_geometry_bytes(lease, "nurbs-tile-values", output_bytes as u128)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(sample_count)
        .map_err(|_| NurbsError::Structure {
            what: format!("SDF tile allocation refused for {sample_count} samples"),
        })?;
    let mut output = SdfTileOutput {
        tile: SdfTile {
            n,
            values,
            worst_near_width: 0.0,
            worst_far_width: 0.0,
            worst_near_storage_error: 0.0,
            worst_far_storage_error: 0.0,
            total_splits: 0,
            downgraded: 0,
            trim_downgraded: 0,
            sign_downgraded: 0,
            range_downgraded: 0,
        },
        memory,
    };
    let tile = &mut output.tile;
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                if sdf_checkpoint_refused(&mut budget, "nurbs-tile-cell") {
                    return Ok(None);
                }
                #[allow(clippy::cast_precision_loss)]
                let q = [
                    aabb.min.x + i as f64 * step[0],
                    aabb.min.y + j as f64 * step[1],
                    aabb.min.z + k as f64 * step[2],
                ];
                validate_distance_request(q, tol_near)?;
                // Cheap pass first; refine only inside the near band.
                let Some(coarse) = chart.shell.distance_after_preflight(
                    q,
                    tol_far,
                    coarse_budget,
                    lease,
                    &mut || sdf_checkpoint_refused(&mut budget, "nurbs-tile-coarse"),
                )?
                else {
                    return Ok(None);
                };
                let mut result = if coarse.query.lower <= refine_band {
                    let Some(fine) = chart.shell.distance_after_preflight(
                        q,
                        tol_near,
                        fine_budget,
                        lease,
                        &mut || sdf_checkpoint_refused(&mut budget, "nurbs-tile-fine"),
                    )?
                    else {
                        return Ok(None);
                    };
                    tile.total_splits += u64::from(coarse.query.splits);
                    fine
                } else {
                    coarse
                };
                let query = result.query;
                tile.total_splits += u64::from(query.splits);
                let width = query.upper - query.lower;
                let near_cell = query.upper <= near_band;
                if near_cell {
                    tile.worst_near_width = tile.worst_near_width.max(width);
                } else {
                    tile.worst_far_width = tile.worst_far_width.max(width);
                }
                if query.trim_downgrade {
                    if sdf_checkpoint_refused(&mut budget, "nurbs-tile-storage") {
                        return Ok(None);
                    }
                    tile.downgraded += 1;
                    tile.trim_downgraded += 1;
                    if near_cell {
                        tile.worst_near_width = f64::INFINITY;
                        tile.worst_near_storage_error = f64::INFINITY;
                    } else {
                        tile.worst_far_width = f64::INFINITY;
                        tile.worst_far_storage_error = f64::INFINITY;
                    }
                    tile.values.push(f32::INFINITY);
                    continue;
                }
                let sign = chart.sign_and_gradient(q, &mut result, lease, &mut || {
                    sdf_checkpoint_refused(&mut budget, "nurbs-tile-sign")
                })?;
                if sdf_checkpoint_refused(&mut budget, "nurbs-tile-storage") {
                    return Ok(None);
                }
                let Some((sign, _)) = sign else {
                    tile.downgraded += 1;
                    tile.sign_downgraded += 1;
                    if near_cell {
                        tile.worst_near_width = f64::INFINITY;
                        tile.worst_near_storage_error = f64::INFINITY;
                    } else {
                        tile.worst_far_width = f64::INFINITY;
                        tile.worst_far_storage_error = f64::INFINITY;
                    }
                    tile.values.push(f32::INFINITY);
                    continue;
                };
                let value = sign * query.upper;
                if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
                    tile.downgraded += 1;
                    tile.range_downgraded += 1;
                    if near_cell {
                        tile.worst_near_width = f64::INFINITY;
                        tile.worst_near_storage_error = f64::INFINITY;
                    } else {
                        tile.worst_far_width = f64::INFINITY;
                        tile.worst_far_storage_error = f64::INFINITY;
                    }
                    tile.values.push(f32::INFINITY);
                    continue;
                }
                let (stored, storage_error) = store_f32_with_error(value);
                if near_cell {
                    tile.worst_near_storage_error =
                        tile.worst_near_storage_error.max(storage_error);
                } else {
                    tile.worst_far_storage_error = tile.worst_far_storage_error.max(storage_error);
                }
                tile.values.push(stored);
            }
        }
    }
    if sdf_checkpoint_refused(&mut budget, "nurbs-tile-publication") {
        return Ok(None);
    }
    Ok(Some(output))
}
