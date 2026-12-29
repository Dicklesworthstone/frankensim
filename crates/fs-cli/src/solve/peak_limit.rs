//! A guaranteed range for the hottest point of a part heated through its
//! surface.
//!
//! The published field is the best guess; `fs-verify` proves how much hotter or
//! cooler the true hottest point can be, on one solved mesh, with no finer one
//! to compare against. That may be an earlier mesh of a ladder: uniform
//! subdivision keeps the shape, so a range proven on any of them holds for all.
//! The range holds for this run's inputs. What the declared tolerances of those
//! inputs do to the answer is measured by the other terms of the uncertainty
//! budget.

use super::{
    EvidenceWork, LadderDiscretization, RungSolved, SolveRefusal, canonical_f64, conduction_error,
    json_string,
};
use fs_exec::Cx;

pub(super) const SCHEMA: &str = "frankensim.cli.hottest-point-range.v1";
/// Status under which the range fills the budget's discretization term.
pub(super) const STATUS: &str = "guaranteed-range";
#[cfg(feature = "thermal-verification")]
const SCOPE: &str = "Bounds the hottest temperature of the steady conduction problem as posed: the solved polyhedral shape, the conductivities of its material data, imposed heat and film coefficients. The tolerances of those inputs, the shape's distance from the drawing and the film model are not in it.";

/// Work allowed. It depends on nothing but the problem, so a rerun gives the
/// same range.
const MAX_CELLS: usize = 16_384;
/// Memory counted per cell and per vertex. Held at once are the cells and
/// faces of the field and of one dual field, their fluxes and the search
/// grid, about 3 KiB a cell, and one linear system, by the vertex.
const CELL_BYTES: u64 = 8_192;
const VERTEX_BYTES: u64 = 8_192;

/// Whether the range is computed on this mesh, or why not.
pub(super) fn affordable(
    mesh: &fs_conduction::ConductionMesh,
    memory_bytes: u64,
) -> Result<(), String> {
    let (n, ne) = (mesh.vertex_count(), mesh.element_count());
    if ne > MAX_CELLS {
        return Err(format!(
            "a mesh of {ne} cells is larger than the {MAX_CELLS} this range is computed on"
        ));
    }
    let needed = CELL_BYTES * ne as u64 + VERTEX_BYTES * n as u64;
    if needed > memory_bytes / 2 {
        return Err(format!(
            "a mesh of {ne} cells needs {} MiB for it, more than half of the declared memory; \
             :memory-bytes {} would do",
            needed.div_ceil(1 << 20),
            2 * needed
        ));
    }
    Ok(())
}

/// What the range adds to a run.
pub(super) struct Range {
    /// Fragment of the conduction receipt.
    pub(super) receipt: String,
    pub(super) discretization: Option<LadderDiscretization>,
}

fn unavailable(reason: &str) -> Range {
    Range {
        receipt: format!(
            "{{\"schema\":{},\"status\":\"no-data\",\"reason\":{}}}",
            json_string(SCHEMA),
            json_string(reason)
        ),
        discretization: None,
    }
}

/// The mesh error to state: what is proven, unless an estimate is narrower.
pub(super) fn narrower(
    proven: Option<LadderDiscretization>,
    estimated: Option<LadderDiscretization>,
) -> Option<LadderDiscretization> {
    match (proven, estimated) {
        (Some(proven), Some(estimated)) if proven.half_width_k > estimated.half_width_k => {
            Some(estimated)
        }
        (proven, estimated) => proven.or(estimated),
    }
}

/// `None` when no surface carries power: a part without heat through its skin
/// is hottest inside or as hot as its surroundings, which this cannot judge.
/// `coarser` is the finest mesh of the same ladder that is `affordable`, where
/// the published one is not.
pub(super) fn extract(
    cx: &Cx<'_>,
    solved: &RungSolved,
    coarser: Option<&RungSolved>,
    region_vertices_max_k: f64,
    region_count: usize,
    memory_bytes: u64,
    work: EvidenceWork<'_>,
) -> Result<Option<Range>, SolveRefusal> {
    if solved.surface_fragment.is_none() || solved.transient_fragment.is_some() {
        return Ok(None);
    }
    #[cfg(feature = "thermal-verification")]
    let range = enabled::extract(
        cx,
        solved,
        coarser,
        region_vertices_max_k,
        region_count,
        memory_bytes,
        work,
    )?;
    #[cfg(not(feature = "thermal-verification"))]
    let range = {
        let _ = (
            cx,
            coarser,
            region_vertices_max_k,
            region_count,
            memory_bytes,
            work,
        );
        unavailable("this build omits fs-cli's thermal-verification feature")
    };
    Ok(Some(range))
}

#[cfg(feature = "thermal-verification")]
mod enabled {
    use super::*;
    use crate::solve::{RungAdjointData, natural};
    use fs_conduction::verification::region::GoalResidualLimits;
    use fs_conduction::verification::region::peak::{
        PeakBudget, PeakConfig, PeakError, PeakLimit, VaryingConductivity, bound_peak_temperature,
    };
    use fs_conduction::verification::{ConductionBoundError, FluxBudget, TetError};
    use fs_conduction::{ConductionProblem, ScalarField, ThermalBc};

    /// Work allowed, with `MAX_CELLS`.
    const AVERAGING_POINTS: usize = 4;
    const PATCHES: usize = 60;
    /// Outward allowance for the few rounded steps of the air balance, K.
    const AIR_ROUNDING_K: f64 = 1e-9;
    /// Relative difference allowed between two sums over the same area, taken
    /// on two meshes.
    const SAME: f64 = 1e-11;
    /// The upper limit may be this many times as far above the surroundings as
    /// the computed hottest point. What a wrong film or heat does to the
    /// temperature grows with that distance, so it is allowed for up to here.
    const WIDEST: f64 = 5.0;

    /// The conditions under which the solved operator is the whole problem.
    fn covered(solved: &RungSolved, data: &RungAdjointData) -> Result<(), &'static str> {
        if solved.radiation_fragment.is_some()
            || data.radiating_boundary.is_some()
            || data.enclosure.is_some()
            || data.open_enclosure.is_some()
        {
            return Err("radiation changes with the wall temperature");
        }
        if data.temperature_contact.is_some() || data.interfaces.is_some() {
            return Err("joints between parts are not covered yet");
        }
        Ok(())
    }

    /// The film and the air temperature of `region`, if all heat leaves there.
    fn only_outlet(data: &RungAdjointData, region: &str) -> Result<[f64; 2], &'static str> {
        let mut film = None;
        for (name, condition) in data
            .boundary
            .region_names()
            .iter()
            .zip(data.boundary.conditions())
        {
            match condition {
                ThermalBc::Robin {
                    htc: ScalarField::Uniform(h),
                    t_ref: ScalarField::Uniform(t),
                } if name.as_str() == region => film = Some([*h, *t]),
                ThermalBc::Robin { .. } | ThermalBc::Dirichlet { .. } => {
                    return Err("heat can also leave through a surface the air does not cool");
                }
                ThermalBc::Neumann { .. } | ThermalBc::NeumannVector { .. } => {}
            }
        }
        film.ok_or("the air does not name a cooled surface")
    }

    /// How far the air that cools the part may be from the value the solve
    /// stopped at. All heat leaves through one surface, so its heat balance
    /// settles the air whatever the wall field is, and the wall follows a shift
    /// of the reference degree for degree.
    ///
    /// Air of a path has another temperature. Still air has another film:
    /// `h (1 + e) (T - air)` is `h (T - air')` with air' lower by
    /// `e (T - air)`, which is at most `e` times `widest` if the wall is nowhere
    /// further above its air than that.
    fn air_shift(
        solved: &RungSolved,
        data: &RungAdjointData,
        widest: f64,
    ) -> Result<[f64; 2], &'static str> {
        const SEVERAL: &str = "air that warms up along several surfaces is not covered yet";
        let heat = -solved.solution.report.energy.neumann_out_w;
        let (laws, pressure) = &data.still_air;
        let segment = match (laws.as_slice(), data.air_paths.as_slice()) {
            ([], []) => return Ok([0.0; 2]),
            ([], [path]) if path.segments().len() == 1 => &path.segments()[0],
            ([law], []) => {
                let [film, air] = only_outlet(data, &law.target)?;
                let fluxes = &solved.solution.report.robin_fluxes;
                let flux = fluxes.iter().find(|flux| flux.region == law.target);
                let area = flux.map_or(f64::NAN, |flux| flux.area_m2);
                if air != law.ambient_k {
                    return Err("still air of two temperatures");
                }
                let error = natural::balance_error(law, *pressure, film, heat, area)? * widest;
                return Ok([-error, error]);
            }
            ([], _) => return Err(SEVERAL),
            _ => return Err("still air along several surfaces is not covered yet"),
        };
        let path = &data.air_paths[0];
        let [film, used] = only_outlet(data, segment.region())?;
        if film != segment.htc_w_per_m2_k() {
            return Err("the solved film is not the one of the air path");
        }
        let inlet = path.inlet_temperature_k();
        let march = |wall: f64| {
            path.march(&[wall])
                .ok()
                .and_then(|air| air.segments.into_iter().next())
                .ok_or("the air path gives no finite temperature")
        };
        let per_kelvin = march(inlet + 1.0)?.heat_rate_w;
        let shift = march(inlet + heat / per_kelvin)?.reference_temperature_k - used;
        Ok([shift.min(0.0), shift.max(0.0)])
    }

    /// The coldest air or prescribed temperature around the part.
    fn surroundings(data: &RungAdjointData) -> f64 {
        let conditions = data.boundary.conditions().iter();
        conditions.fold(f64::INFINITY, |coldest, condition| match condition {
            ThermalBc::Robin {
                t_ref: ScalarField::Uniform(t),
                ..
            }
            | ThermalBc::Dirichlet {
                temperature: ScalarField::Uniform(t),
            } => coldest.min(*t),
            _ => coldest,
        })
    }

    /// Whether two meshes of one ladder pose the same problem. Only what the
    /// heat balance of the air settles may differ: the temperature of air that
    /// takes up the heat, and the film of still air. `air_shift` finds their
    /// errors on the mesh that proves the range.
    fn same_problem(one: &RungAdjointData, other: &RungAdjointData) -> bool {
        let close = |a: f64, b: f64| (a - b).abs() <= SAME * a.abs().max(b.abs());
        let same = |a: &ScalarField, b: &ScalarField| match (a, b) {
            (ScalarField::Uniform(a), ScalarField::Uniform(b)) => close(*a, *b),
            _ => false,
        };
        let air = !one.air_paths.is_empty() && !other.air_paths.is_empty();
        let still = !one.still_air.0.is_empty() && !other.still_air.0.is_empty();
        let laws = |pair: (&ThermalBc, &ThermalBc)| match pair {
            (ThermalBc::Dirichlet { temperature: a }, ThermalBc::Dirichlet { temperature: b })
            | (ThermalBc::Neumann { outward_flux: a }, ThermalBc::Neumann { outward_flux: b }) => {
                same(a, b)
            }
            (ThermalBc::NeumannVector { flux: a }, ThermalBc::NeumannVector { flux: b }) => {
                a.iter().zip(b).all(|(a, b)| close(*a, *b))
            }
            (ThermalBc::Robin { htc: a, t_ref: s }, ThermalBc::Robin { htc: b, t_ref: t }) => {
                (still || same(a, b)) && (air || same(s, t))
            }
            _ => false,
        };
        let (one, other) = (&one.boundary, &other.boundary);
        one.region_names() == other.region_names()
            && one.conditions().iter().zip(other.conditions()).all(laws)
    }

    /// Why no range was proven, in words.
    fn reason(error: &PeakError<ConductionBoundError>) -> String {
        match error {
            PeakError::Verification(TetError::Unsupported(what)) => (*what).to_string(),
            PeakError::Verification(TetError::Budget) => {
                "the work allowed for it ended before the whole heated surface was covered"
                    .to_string()
            }
            other => other.to_string(),
        }
    }

    fn receipt(
        limit: &PeakLimit,
        cells: usize,
        varying: Option<VaryingConductivity>,
        [lower, upper]: [f64; 2],
        [colder, warmer]: [f64; 2],
        half_width: f64,
    ) -> Option<String> {
        let number = canonical_f64;
        let at = limit.at.map_or(Some("null".to_string()), |p| {
            Some(format!(
                "[{},{},{}]",
                number(p[0])?,
                number(p[1])?,
                number(p[2])?
            ))
        })?;
        // The average and its terms belong to the problem that has this constant
        // conductivity; the shift carries its answer back to the varying one.
        let varying = varying.map_or(Some(String::new()), |v| {
            Some(format!(
                "\"varying_conductivity\":{{\"at_k\":{},\"w_per_m_k\":{},\"shift_k\":[{},{}]}},",
                number(v.anchor)?,
                number(v.conductivity)?,
                number(v.shift[0])?,
                number(v.shift[1])?
            ))
        })?;
        Some(format!(
            "{{\"schema\":{},\"status\":\"bounded\",\"unit\":\"K\",\"lower\":{},\"upper\":{},\
             \"cells\":{cells},\"computed_max\":{},\"half_width\":{},\"at_m\":{at},\"averaging_radius_m\":{},\
             \"average\":{},\"heat_near_the_surface\":{},\"average_error\":{},\"cover\":{},\
             \"air_shift\":{},\"averaging_points\":{},\"patches\":{},\"tolerance_met\":{},\
             {varying}\"scope\":{}}}",
            json_string(SCHEMA),
            number(lower)?,
            number(upper)?,
            number(limit.candidate_max)?,
            number(half_width)?,
            number(limit.radius)?,
            number(limit.average)?,
            number(limit.known)?,
            number(limit.error)?,
            number(limit.loose)?,
            number(if warmer > -colder { warmer } else { colder })?,
            limit.certificate.hubs.len(),
            limit.patches,
            limit.tolerance_met,
            json_string(SCOPE),
        ))
    }

    pub(super) fn extract(
        cx: &Cx<'_>,
        published: &RungSolved,
        coarser: Option<&RungSolved>,
        region_max_k: f64,
        region_count: usize,
        memory_bytes: u64,
        work: EvidenceWork<'_>,
    ) -> Result<Range, SolveRefusal> {
        fn kept(solved: &RungSolved) -> Result<&RungAdjointData, SolveRefusal> {
            solved.adjoint_data.as_ref().ok_or_else(|| {
                conduction_error(
                    "cli-solve-hottest-point-range",
                    "the solved operator was not kept for the hottest-point range",
                    "report the driver defect",
                )
            })
        }
        let (mut solved, mut data) = (published, kept(published)?);
        if let Err(reason) = covered(solved, data) {
            return Ok(unavailable(reason));
        }
        if let Err(reason) = affordable(&published.mesh, memory_bytes) {
            let Some(coarser) = coarser else {
                return Ok(unavailable(&reason));
            };
            solved = coarser;
            data = kept(coarser)?;
            if !same_problem(data, kept(published)?) {
                return Ok(unavailable(
                    "the meshes of this study do not have the same heat and film",
                ));
            }
        }
        let (n, ne) = (solved.mesh.vertex_count(), solved.mesh.element_count());
        let problem = ConductionProblem {
            mesh: &solved.mesh,
            boundary: &data.boundary,
            material: &data.fallback,
            element_materials: Some(&data.materials),
            source: &data.source,
        };
        let temperature = &solved.solution.temperature;
        let (hottest, coldest) = temperature
            .iter()
            .fold((f64::NEG_INFINITY, f64::INFINITY), |(hi, lo), &t| {
                (hi.max(t), lo.min(t))
            });
        let edge = solved.mesh.positions().iter().fold(
            ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            |(lo, hi), p| {
                (
                    std::array::from_fn(|d| lo[d].min(p[d])),
                    std::array::from_fn(|d| hi[d].max(p[d])),
                )
            },
        );
        let longest = (0..3).map(|d| edge.1[d] - edge.0[d]).fold(0.0, f64::max);
        let widest = WIDEST * (hottest - coldest.min(surroundings(data)));
        let shift = match air_shift(solved, data, widest) {
            Ok(shift) => shift,
            Err(reason) => return Ok(unavailable(reason)),
        };
        // Heat and film may differ by `SAME`. The film moves the air by as much
        // of the rise above it, the heat by that much times the ratio of two
        // conductivities of one material.
        let rounding = AIR_ROUNDING_K + 10.0 * SAME * widest;
        let config = PeakConfig {
            dual: data.linear,
            residual_limits: GoalResidualLimits {
                max_rows: n,
                max_nonzeros: usize::try_from(memory_bytes / 64).unwrap_or(usize::MAX),
            },
            peak: PeakBudget {
                flux: FluxBudget {
                    max_cells: ne,
                    max_iterations: 128,
                },
                max_duals: AVERAGING_POINTS,
                max_patches: PATCHES,
                tolerance: (0.01 * (hottest - coldest)).max(1e-6),
                min_radius: 1e-3 * longest,
            },
            surroundings_error: [shift[0] - rounding, shift[1] + rounding],
        };
        let (limit, varying) = match bound_peak_temperature(cx, problem, &[], temperature, config) {
            Ok(peak) => (peak.limit, peak.varying),
            Err(
                PeakError::Verification(TetError::Cancelled)
                | PeakError::Dual(ConductionBoundError::Verification(TetError::Cancelled)),
            ) => return Err(cancelled()),
            Err(error) if work.is_requested() || cx.checkpoint().is_err() => {
                let _ = error;
                return Err(cancelled());
            }
            Err(error) => return Ok(unavailable(&reason(&error))),
        };
        let upper = limit.upper;
        if upper - limit.coldest > widest {
            return Ok(unavailable(
                "the proven range is more than five times as wide as the computed rise",
            ));
        }
        // Another region may hold the point that is known to be hot: then only
        // the coldest surroundings bound this one from below.
        let lower = if region_count == 1 {
            limit.lower
        } else {
            limit.coldest
        };
        let half_width = (upper - region_max_k).max(region_max_k - lower);
        let receipt =
            receipt(&limit, ne, varying, [lower, upper], shift, half_width).ok_or_else(|| {
                conduction_error(
                    "cli-solve-hottest-point-range",
                    "the hottest-point range contains nonfinite arithmetic",
                    "report the driver defect",
                )
            })?;
        Ok(Range {
            receipt,
            discretization: Some(LadderDiscretization {
                half_width_k: half_width,
                status: STATUS,
                order: None,
                rungs: 1,
            }),
        })
    }

    fn cancelled() -> SolveRefusal {
        conduction_error(
            "cli-solve-cancelled",
            "the hottest-point range was cancelled",
            "resume the accepted pipeline prefix; no partial range was published",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three meshes without an order state three times their spread; a box of mine had 20.1 K that way
    /// and 10.4 K proven.
    #[test]
    fn the_proven_error_is_stated_unless_the_estimate_is_narrower() {
        let term = |half_width_k, status| {
            Some(LadderDiscretization {
                half_width_k,
                status,
                order: None,
                rungs: 3,
            })
        };
        let stated = |proven, estimated| narrower(proven, estimated).map(|term| term.status);
        let (wide, narrow) = (term(20.12, "data-range"), term(0.02, "observed-order"));
        let proven = term(10.37, STATUS);
        assert_eq!(stated(proven, wide), Some(STATUS));
        assert_eq!(stated(proven, narrow), Some("observed-order"));
        assert_eq!(stated(proven, None), Some(STATUS));
        assert_eq!(stated(None, wide), Some("data-range"));
        assert_eq!(stated(None, None), None);
    }
}
