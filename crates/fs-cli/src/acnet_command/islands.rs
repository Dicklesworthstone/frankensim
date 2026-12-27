//! The `islands` block of `frankensim acnet` (FE bead B-W1-ACNET-05).
//!
//! `islands {before_switching? [{id, closed}]}` adds fs-acnet's
//! `island_report` of the solved network: the node sets no source reaches,
//! and the energized islands with no path to the reference.
//!
//! `before_switching` names each switch whose position was different before,
//! with that position. The verb solves that earlier network the same way
//! (linear, or with the request's `nonlinear` controls), and a de-energized
//! set's stored energy is of its capacitors there. Without it, a set that
//! holds a capacitor reports the energy as `not_computed`, naming
//! `prefault_state`.
//!
//! The receipt's `islands` object is written only when the request has the
//! block, so a request without it keeps its bytes. It is refused beside
//! `continuation` and `fault_preparation`, whose receipts are of several
//! networks, and `before_switching` beside a `subtransient_source`, whose
//! EMF is of the stated network's own no-load state.

use fs_acnet::{
    AcNetError, COUPLING_EXCLUDED, COUPLING_INCLUDED, ElementKind, NetworkReport, NetworkSpec,
    StoredEnergy, island_report,
};

use super::{Failure, bad, field, num, object, quote, refused, solve_failure, string};
use crate::json_read::JsonValue as J;

/// Names a refusal of the earlier network's solve.
const BEFORE: &str = "islands.before_switching";

/// The request's `islands` block.
pub(super) struct Islands {
    before: Option<Vec<(String, bool)>>,
}

/// The block, if the request has it. `beside` names the blocks and kinds of
/// the request it is refused with; the flag says whether each is refused
/// only with `before_switching`.
pub(super) fn parse(root: &J, beside: &[(bool, &str, bool)]) -> Result<Option<Islands>, Failure> {
    let Some(block) = root.get("islands") else {
        return Ok(None);
    };
    object(block, &["before_switching"], "islands")?;
    let before = block
        .get("before_switching")
        .map(|list| {
            let list = list
                .as_array()
                .ok_or_else(|| bad(format!("{BEFORE} must be an array")))?;
            if list.is_empty() {
                return Err(bad(format!(
                    "{BEFORE} names no switch; leave it out when no earlier state is stated"
                )));
            }
            list.iter()
                .enumerate()
                .map(|(i, item)| {
                    let path = format!("{BEFORE}[{i}]");
                    object(item, &["id", "closed"], &path)?;
                    let J::Bool(closed) = field(item, "closed", &path)? else {
                        return Err(bad(format!("{path}.closed must be a boolean")));
                    };
                    Ok((string(item, "id", &path)?, *closed))
                })
                .collect::<Result<Vec<_>, Failure>>()
        })
        .transpose()?;
    for &(present, what, only_before) in beside {
        if present && (before.is_some() || !only_before) {
            let name = if only_before { BEFORE } else { "islands" };
            return Err(refused(
                "acnet.unsupported",
                format!("{name} with {what}: this verb reports the islands of one stated network"),
            ));
        }
    }
    Ok(Some(Islands { before }))
}

impl Islands {
    /// `spec` with its switches in their earlier positions, if the block
    /// states them.
    pub(super) fn earlier(&self, spec: &NetworkSpec) -> Result<Option<NetworkSpec>, Failure> {
        let Some(before) = &self.before else {
            return Ok(None);
        };
        let mut out = spec.clone();
        for (i, (id, was)) in before.iter().enumerate() {
            let switch = out.elements.iter_mut().find(|e| &e.id == id);
            let Some(ElementKind::Switch { closed, .. }) = switch.map(|e| &mut e.kind) else {
                return Err(bad(format!("{BEFORE}[{i}].id {id:?} names no switch")));
            };
            // A switch named twice fails here too: it no longer differs.
            if closed == was {
                return Err(bad(format!(
                    "{BEFORE}[{i}]: switch {id:?} is not in another position in the request"
                )));
            }
            *closed = *was;
        }
        Ok(Some(out))
    }

    /// The receipt's `islands` object, followed by a comma. `solve` is the
    /// request's own solve, for the earlier network.
    pub(super) fn render(
        &self,
        spec: &NetworkSpec,
        solve: impl FnOnce(&NetworkSpec) -> Result<NetworkReport, AcNetError>,
    ) -> Result<String, Failure> {
        let prefault = self
            .earlier(spec)?
            .map(|earlier| solve(&earlier).map_err(|e| solve_failure(&e, Some(BEFORE))))
            .transpose()?;
        let report = island_report(spec, prefault.as_ref())
            .map_err(|e| solve_failure(&e, Some("islands")))?;
        let dead = report
            .de_energized
            .iter()
            .enumerate()
            .map(|(i, d)| {
                Ok(format!(
                    "{{\"nodes\":{},\"gauges\":{},\"open_switches\":{},\"coupling_scope\":{{\"included\":{},\"excluded\":{}}},\"stored_energy\":{}}}",
                    list(&d.nodes),
                    list(&d.gauges),
                    list(&d.open_switches),
                    list(&COUPLING_INCLUDED),
                    list(&COUPLING_EXCLUDED),
                    stored(&d.stored_energy, &format!("islands.de_energized[{i}].stored_energy"))?,
                ))
            })
            .collect::<Result<Vec<_>, Failure>>()?
            .join(",");
        let ungrounded = report
            .ungrounded
            .iter()
            .map(|u| {
                format!(
                    "{{\"gauge\":{},\"nodes\":{},\"likely_cause\":{{\"cause\":{},\"elements\":{}}},\"earth_referenced\":{{\"status\":\"not_computed\",\"missing_input\":\"earth_reference\"}}}}",
                    quote(&u.gauge),
                    list(&u.nodes),
                    quote(u.likely_cause.name()),
                    list(u.likely_cause.elements()),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        Ok(format!(
            "\"islands\":{{\"de_energized\":[{dead}],\"ungrounded_subnetworks\":[{ungrounded}]}},"
        ))
    }
}

fn list<S: AsRef<str>>(items: &[S]) -> String {
    let quoted: Vec<String> = items.iter().map(|s| quote(s.as_ref())).collect();
    format!("[{}]", quoted.join(","))
}

fn stored(energy: &StoredEnergy, path: &str) -> Result<String, Failure> {
    Ok(match energy {
        StoredEnergy::NoCapacitance => "{\"status\":\"no_capacitance\"}".to_string(),
        StoredEnergy::Uncharged { elements } => {
            format!(
                "{{\"status\":\"uncharged\",\"elements\":{}}}",
                list(elements)
            )
        }
        StoredEnergy::Present {
            elements,
            prefault_energy_j,
        } => format!(
            "{{\"status\":\"present\",\"elements\":{},\"prefault_energy_j\":{}}}",
            list(elements),
            num(*prefault_energy_j, &format!("{path}.prefault_energy_j"))?,
        ),
        StoredEnergy::NotComputed {
            missing_input,
            elements,
        } => format!(
            "{{\"status\":\"not_computed\",\"missing_input\":{},\"elements\":{}}}",
            quote(missing_input),
            list(elements),
        ),
    })
}
