//! Declared conductivity tolerances and manufactured-joint bands through the
//! ordinary native thermal solve.
use super::{
    BindingRequirements, BindingTarget, CardPackSet, EvidenceWork, ProjectSpec, PropagatedTerm,
    SolveRefusal, conduction_error, resolve_bindings,
};
use fs_matdb::{ClaimId, ClaimSelection, SelectionPolicy};
use fs_project::InterfaceState;
use fs_project::interface_state::band::{ResistanceBand, resistance_band};
use fs_project::spec::MaterialTolerance;

const MAX_VERTICES: usize = 64;
const MAX_SOURCE_CANDIDATES: usize = 1024;
/// Up to this many conductivity tolerances are solved in every combination.
const MAX_CROSSED: usize = 3;

/// One combination of conductivity errors. `shares` moves each material binding
/// by its own share. Without it the project is solved as declared, at `side`.
struct Corner {
    label: String,
    shares: Option<Vec<Option<f64>>>,
    side: f64,
}

impl Corner {
    fn apply(&self, spec: &ProjectSpec) -> ProjectSpec {
        let mut moved = spec.clone();
        let bindings = moved.materials.iter_mut().flatten();
        for (binding, share) in bindings.zip(self.shares.iter().flatten()) {
            binding.conductivity_tolerance = binding
                .conductivity_tolerance
                .take()
                .zip(*share)
                .map(|(tolerance, rel)| MaterialTolerance { rel, ..tolerance });
        }
        moved
    }
}

/// The solves for the declared conductivity tolerances, in groups. Within a
/// group the largest change counts, and the changes of the groups are added.
///
/// The bodies' errors are independent. Two bodies in series between two fixed
/// temperatures share the drop, so moving both conductivities together changes
/// nothing there. Up to `MAX_CROSSED` tolerances make one group with every
/// combination of their bounds. More of them are moved one at a time, one group
/// each: that covers every combination to first order without letting two errors
/// cancel.
fn conductivity_design(spec: &ProjectSpec) -> Vec<Vec<Corner>> {
    let bindings = spec.materials.as_deref().unwrap_or(&[]);
    let declared: Vec<(usize, f64)> = bindings
        .iter()
        .enumerate()
        .filter_map(|(i, b)| b.conductivity_tolerance.as_ref().map(|t| (i, t.rel)))
        .collect();
    let bound = |side: f64| if side < 0.0 { "lower" } else { "upper" };
    let apart = |moves: &[(usize, f64, f64)]| {
        let mut shares = vec![None; bindings.len()];
        let mut names = Vec::with_capacity(moves.len());
        for &(i, rel, side) in moves {
            shares[i] = Some(side * rel);
            names.push(format!("`{}` {}", bindings[i].region, bound(side)));
        }
        Corner {
            label: format!("declared conductivity bounds: {}", names.join(", ")),
            shares: Some(shares),
            side: 1.0,
        }
    };
    match declared.len() {
        0 => Vec::new(),
        1 => vec![
            [-1.0, 1.0]
                .into_iter()
                .map(|side| Corner {
                    label: format!("declared conductivity at its {} bound", bound(side)),
                    shares: None,
                    side,
                })
                .collect(),
        ],
        n if n <= MAX_CROSSED => vec![
            (0..1_usize << n)
                .map(|mask| {
                    let moves: Vec<_> = declared
                        .iter()
                        .enumerate()
                        .map(|(bit, &(i, rel))| {
                            (i, rel, if mask & (1 << bit) == 0 { -1.0 } else { 1.0 })
                        })
                        .collect();
                    apart(&moves)
                })
                .collect(),
        ],
        _ => declared
            .iter()
            .map(|&(i, rel)| [-1.0, 1.0].map(|side| apart(&[(i, rel, side)])).into())
            .collect(),
    }
}

/// The effect of the declared conductivity tolerances on the decision maximum.
/// Undeclared stays unmeasured: the cards state no conductivity uncertainty.
/// A refused vertex leaves the whole term unmeasured with its reason.
pub(super) fn conductivity(
    base: &ProjectSpec,
    nominal: f64,
    mut evaluate: impl FnMut(
        String,
        &ProjectSpec,
        f64,
    ) -> Result<Result<(String, f64), String>, SolveRefusal>,
) -> Result<PropagatedTerm, SolveRefusal> {
    let design = conductivity_design(base);
    if design.is_empty() {
        return Ok(gap(
            "no material binding declares a conductivity tolerance and the bound cards state none",
        ));
    }
    let declared = base
        .materials
        .iter()
        .flatten()
        .filter_map(|binding| {
            binding.conductivity_tolerance.as_ref().map(|t| {
                format!(
                    "`{}` +/-{} ({}: {})",
                    binding.region, t.rel, t.basis, t.source
                )
            })
        })
        .collect::<Vec<_>>()
        .join("; ");
    let how = match design.as_slice() {
        [one] if one.len() == 2 => {
            "every declared relative conductivity tolerance moved to its bounds together"
        }
        [_] => {
            "each declared relative conductivity tolerance moved to its bounds on its own, in every combination"
        }
        _ => {
            "each declared relative conductivity tolerance moved to its bounds one at a time, and the largest changes added"
        }
    };
    let mut half_width_k = 0.0;
    let mut vertices = Vec::new();
    for group in &design {
        let mut largest = 0.0_f64;
        for corner in group {
            match evaluate(corner.label.clone(), &corner.apply(base), corner.side)? {
                Ok(row) => {
                    largest = largest.max((row.1 - nominal).abs());
                    vertices.push(row);
                }
                Err(reason) => return Ok(gap(reason)),
            }
        }
        half_width_k += largest;
    }
    Ok(PropagatedTerm::Measured {
        half_width_k,
        method: "interval-vertex-resolve",
        detail: format!(
            "{how}: {declared}; an engineering declaration, not a validated statistical interval"
        ),
        vertices,
    })
}

fn width(state: &InterfaceState) -> f64 {
    match state {
        InterfaceState::DryContact {
            pressure_half_width,
            ..
        } => pressure_half_width.value,
        InterfaceState::Tim {
            thickness_half_width,
            ..
        }
        | InterfaceState::Adhesive {
            thickness_half_width,
            ..
        } => thickness_half_width.value,
        InterfaceState::GapWithFluid { gap_half_width, .. } => gap_half_width.value,
        InterfaceState::BoltedWithPattern {
            torque_half_width, ..
        } => torque_half_width.value,
    }
}
fn gap(reason: impl Into<String>) -> PropagatedTerm {
    PropagatedTerm::Unmeasured {
        reason: reason.into(),
    }
}
fn poll(work: EvidenceWork<'_>) -> Result<(), SolveRefusal> {
    if work.is_requested() {
        Err(conduction_error(
            "cli-solve-cancelled",
            "manufactured-joint parameter propagation interrupted",
            "resume the retained pipeline prefix",
        ))
    } else {
        Ok(())
    }
}
fn corner_count(varying: usize, conductivity_corners: usize) -> Option<usize> {
    u32::try_from(varying)
        .ok()
        .and_then(|n| 1usize.checked_shl(n))
        .and_then(|n| n.checked_mul(conductivity_corners))
        .filter(|n| *n <= MAX_VERTICES)
}

/// Extend the legacy conductivity calculation only when a nonzero joint band
/// is explicitly declared. Enumerate ALL combinations of resistance extrema,
/// crossed with every combination of the conductivity bounds. Where the
/// conductivities were moved one at a time, the joints are too: their largest
/// change is added.
/// Admit the complete joint design BEFORE additional physical work; no partial maximum.
/// A card query/physical failure leaves the term unmeasured; cancellation and
/// invocation-work errors propagate through the caller's existing vertex seam.
/// These deterministic corners assume monotone thermal response in resistance,
/// not in manufactured coordinates. They do not bound unprovided card errors,
/// geometry, other inputs or parameter/ambient interactions, or define a PDF.
#[allow(clippy::too_many_arguments)]
pub(super) fn propagate(
    base: &ProjectSpec,
    cards: &CardPackSet,
    nominal: f64,
    conductivity: PropagatedTerm,
    work: EvidenceWork<'_>,
    mut evaluate: impl FnMut(
        String,
        &ProjectSpec,
        f64,
    ) -> Result<Result<(String, f64), String>, SolveRefusal>,
) -> Result<PropagatedTerm, SolveRefusal> {
    let declarations = base.interface_cards.as_deref().unwrap_or(&[]);
    if !declarations.iter().any(|row| width(&row.state) != 0.0) {
        return Ok(conductivity);
    }
    poll(work)?;
    if declarations.len() > MAX_VERTICES {
        return Ok(gap("joint-band declaration allowance exhausted"));
    }
    let design = conductivity_design(base);
    let has_conductivity = !design.is_empty();
    // A failed declared conductivity solve cannot be repaired by reporting only
    // the successful contact subproblem. With no conductivity tolerance, this
    // is explicitly a joint-only sensitivity at the nominal material law.
    if has_conductivity && conductivity.half_width().is_none() {
        return Ok(conductivity);
    }
    let library = cards.library();
    let requirements = BindingRequirements::thermal_steady_v1();
    let resolved = resolve_bindings(base, &library, &requirements);
    poll(work)?;
    if !resolved.admissible() {
        return Ok(gap(
            "joint-band propagation cannot reproduce the nominal material bindings",
        ));
    }
    let mut bands: Vec<(usize, ResistanceBand)> = Vec::new();
    let mut detail = Vec::new();
    for (i, declared) in declarations.iter().enumerate() {
        poll(work)?;
        if width(&declared.state) == 0.0 {
            continue;
        }
        let Some(binding) = resolved.bindings.iter().find(
            |b| matches!(&b.target, BindingTarget::Interface(name) if name == &declared.interface),
        ) else {
            return Ok(gap("joint-band propagation lost its interface binding"));
        };
        let Some(card) = library.interface(&declared.card) else {
            return Ok(gap("joint-band propagation lost its original card"));
        };
        let selection = match declared.claim.as_deref() {
            Some(text) => match fs_blake3::ContentHash::from_hex(text) {
                Some(pin) => ClaimSelection::Pinned(ClaimId(pin)),
                None => return Ok(gap("invalid manufactured-joint claim pin")),
            },
            None => ClaimSelection::Policy(SelectionPolicy::SingleClaimOnly),
        };
        let evaluated = resistance_band(
            card.claims(),
            &declared.state,
            &requirements.temperature_axis,
            binding.range_lo,
            binding.range_hi,
            selection,
            MAX_SOURCE_CANDIDATES,
        );
        poll(work)?;
        let band = match evaluated {
            Ok(band) => band,
            Err(error) => {
                return Ok(gap(format!(
                    "joint `{}` band refused: {}",
                    declared.interface, error.detail
                )));
            }
        };
        let Some(property) = binding
            .properties
            .iter()
            .find(|p| p.property == fs_project::CONTACT_RESISTANCE_PROPERTY)
        else {
            return Ok(gap("missing resolved nominal contact resistance"));
        };
        if band.claim.0.to_hex() != property.selected_claim
            || band.nominal_resistance.to_bits() != property.value_lo.to_bits()
        {
            return Ok(gap(
                "joint band does not reproduce its nominal source and resistance",
            ));
        }
        detail.push(format!(
            "`{}` {} [{}, {}] {} -> R'' [{}, {}] m2 K/W",
            declared.interface,
            band.axis,
            band.coordinate_low,
            band.coordinate_high,
            band.unit,
            band.minimum_resistance,
            band.maximum_resistance
        ));
        if band.minimum_resistance != band.maximum_resistance {
            bands.push((i, band));
        }
    }
    poll(work)?;
    let as_declared = [Corner {
        label: String::new(),
        shares: None,
        side: 0.0,
    }];
    let conductivities = match design.as_slice() {
        [crossed] => crossed.as_slice(),
        _ => &as_declared[..],
    };
    let Some(count) = corner_count(bands.len(), conductivities.len()) else {
        return Ok(gap(
            "joint/conductivity corner design exceeds 64 physical re-solves; no partial parameter bound was produced",
        ));
    };
    let (conductivity_width, mut vertices, conductivity_detail) = match conductivity {
        PropagatedTerm::Measured { half_width_k, detail, vertices, .. } => (half_width_k, vertices, detail),
        PropagatedTerm::Unmeasured { .. } | PropagatedTerm::UnmeasuredWithDetail { .. } => (0.0, Vec::new(),
            "no conductivity tolerance declared: material laws held at their nominal values; unprovided material uncertainty is not bounded".into()),
    };
    if !nominal.is_finite() || !conductivity_width.is_finite() || conductivity_width < 0.0 {
        return Ok(gap(
            "nonfinite nominal value or conductivity width in joint-band propagation",
        ));
    }
    let (added, mut largest, crossing) = match design.len() {
        0 | 1 if conductivities.len() <= 2 => (
            0.0,
            conductivity_width,
            "all independent contact resistance extrema crossed with the existing common conductivity perturbations",
        ),
        1 => (
            0.0,
            conductivity_width,
            "all independent contact resistance extrema crossed with every combination of the conductivity bounds",
        ),
        _ => (
            conductivity_width,
            0.0,
            "all independent contact resistance extrema crossed with each other, and their largest change added to the changes of the conductivities",
        ),
    };
    // Flat selected laws cannot change the contact operator. Preserve legacy
    // conductivity results without spending duplicate physical solves.
    if !bands.is_empty() {
        for mask in 0..count / conductivities.len() {
            poll(work)?;
            let mut vertex = base.clone();
            let mut labels = Vec::new();
            for (bit, (i, band)) in bands.iter().enumerate() {
                let high = mask & (1usize << bit) != 0;
                let row = &mut vertex
                    .interface_cards
                    .as_mut()
                    .expect("declared interfaces")[*i];
                row.state = if high {
                    band.maximum_state.clone()
                } else {
                    band.minimum_state.clone()
                };
                labels.push(format!("{} {}", row.interface, row.state.render()));
            }
            for corner in conductivities {
                poll(work)?;
                let conductivity = if corner.shares.is_some() {
                    corner.label.clone()
                } else {
                    format!("conductivity side {}", corner.side)
                };
                let label = format!("joint corner {mask}: {}; {conductivity}", labels.join("; "));
                match evaluate(label, &corner.apply(&vertex), corner.side)? {
                    Ok(row) if row.1.is_finite() && (row.1 - nominal).is_finite() => {
                        largest = largest.max((row.1 - nominal).abs());
                        vertices.push(row);
                    }
                    Ok(_) => {
                        return Ok(gap(
                            "joint parameter vertex produced nonfinite thermal deviation",
                        ));
                    }
                    Err(reason) => {
                        return Ok(gap(format!(
                            "joint parameter corner refused; incomplete design is not a bound: {reason}"
                        )));
                    }
                }
            }
        }
    }
    poll(work)?;
    Ok(PropagatedTerm::Measured {
        half_width_k: added + largest,
        method: "joint-state-resistance-corner-resolve",
        detail: format!(
            "{}; {conductivity_detail}; {crossing}; source knots included when finding resistance extrema; internal vertices are point states, not bands applied twice; nominal project and cards unchanged; assumes monotone thermal response in each resistance; no probability law, validated interval, missing-source bound or parameter/ambient interaction certificate",
            detail.join("; ")
        ),
        vertices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_corner_design_is_admitted_before_any_subset_can_be_published() {
        assert_eq!(corner_count(0, 1), Some(1));
        assert_eq!(corner_count(5, 2), Some(64));
        assert_eq!(corner_count(6, 1), Some(64));
        assert_eq!(corner_count(6, 2), None);
        assert_eq!(corner_count(3, 8), Some(64));
        assert_eq!(corner_count(4, 8), None);
        assert_eq!(corner_count(usize::MAX, 1), None);
        let mut choices = std::collections::BTreeSet::new();
        for mask in 0..corner_count(3, 1).unwrap() {
            choices.insert(
                (0..3)
                    .map(|bit| mask & (1usize << bit) != 0)
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(choices.len(), 8);
        assert!(
            choices.contains(&vec![false, true, false]),
            "mixed corners must not be omitted"
        );
    }

    /// Slabs with a declared 10 % conductivity tolerance each.
    fn slabs(tolerances: usize) -> ProjectSpec {
        let mut spec = fs_project::parse_sexpr_migrating(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/reference-project/cooling-radiation.fsim"
        )))
        .unwrap()
        .decoded
        .spec;
        let bindings = spec.materials.as_mut().unwrap();
        let first = bindings[0].clone();
        *bindings = (0..tolerances.max(2))
            .map(|i| {
                let mut slab = first.clone();
                slab.region = format!("slab-{i}");
                slab.conductivity_tolerance = (i < tolerances).then(|| MaterialTolerance {
                    rel: 0.1,
                    basis: "test".into(),
                    source: "test".into(),
                });
                slab
            })
            .collect();
        spec
    }

    /// Two equal slabs in series between 300 K and 340 K: the temperature where
    /// they meet, from their two resistances. Further slabs do not matter to it.
    fn meeting_point(spec: &ProjectSpec, side: f64) -> f64 {
        let resistance = |i: usize| {
            let slab = &spec.materials.as_ref().unwrap()[i];
            let share = slab.conductivity_tolerance.as_ref().map_or(0.0, |t| t.rel);
            1.0 / (1.0 + side * share)
        };
        300.0 + 40.0 * resistance(0) / (resistance(0) + resistance(1))
    }

    #[test]
    fn a_second_uncertain_body_cannot_cancel_the_error_of_the_first() {
        let measure = |tolerances: usize| {
            let term = conductivity(&slabs(tolerances), 320.0, |label, spec, side| {
                Ok(Ok((label, meeting_point(spec, side))))
            })
            .unwrap_or_else(|refusal| panic!("{}", refusal.what));
            match term {
                PropagatedTerm::Measured {
                    half_width_k,
                    detail,
                    vertices,
                    ..
                } => (half_width_k, detail, vertices),
                _ => panic!("every slab project here can be solved"),
            }
        };
        // Moved together, two slabs leave the point exactly where it was.
        let two = slabs(2);
        assert!((meeting_point(&two, -1.0) - 320.0).abs() < 1e-12);
        assert!((meeting_point(&two, 1.0) - 320.0).abs() < 1e-12);

        let (one, detail, vertices) = measure(1);
        assert!((one - 20.0 / 19.0).abs() < 1e-12, "{one}");
        assert!(detail.starts_with("every declared relative"), "{detail}");
        assert_eq!(vertices[0].0, "declared conductivity at its lower bound");
        assert_eq!(vertices[1].0, "declared conductivity at its upper bound");

        // One slab 10 % low and the other 10 % high: 40 K times 0.55 or 0.45.
        let (both, detail, vertices) = measure(2);
        assert!((both - 2.0).abs() < 1e-12, "{both}");
        assert!(detail.contains("in every combination"), "{detail}");
        assert_eq!(vertices.len(), 4);
        assert_eq!(measure(3).2.len(), 8);

        // Four are moved one at a time and added, which must still cover both.
        let (four, detail, vertices) = measure(4);
        assert!((four - 40.0 / 19.0).abs() < 1e-12, "{four}");
        assert!(four >= both);
        assert!(detail.contains("one at a time"), "{detail}");
        assert_eq!(vertices.len(), 8);
    }
}
