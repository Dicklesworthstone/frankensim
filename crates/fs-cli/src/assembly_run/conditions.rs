//! The refusal of the lower stage. When a part's card gives a property only
//! under conditions the file does not state, or not at the stated ones, it
//! names them the way the author writes them, `:query-at (<name> <value> ...)`.

use fs_fsim::AdmittedAssembly;
use fs_matdb::{MatDbError, PropertyClaim};
use fs_qty::{Dims, QtyAny};
use fs_scenario::assembly::ParameterKey;
use fs_scenario::assembly::draft::{DraftPartKind, FidelityRung, PhysicsDomain};
use fs_system::LoweringError;

use crate::solve::SolveRefusal;
use crate::stage_driver::staged_refusal;

const KELVIN: Dims = Dims([0, 0, 0, 1, 0, 0]);
const PASCAL: Dims = Dims([-1, 1, -2, 0, 0, 0]);
/// Sources of one property named in a refusal.
const SOURCES_SHOWN: usize = 3;

/// One condition of a source: its name, its range and the unit it is stated in.
#[derive(Clone, Copy)]
struct Limit<'a> {
    name: &'a str,
    lo: f64,
    hi: f64,
    dims: Option<Dims>,
}

impl Limit<'_> {
    fn allows(&self, q: QtyAny) -> bool {
        (self.lo..=self.hi).contains(&q.value) && self.dims.is_none_or(|dims| dims == q.dims)
    }
}

/// The lumped solid reads density and specific heat at one shared reference
/// point. A dry heat measurement cannot be paired with a wet density.
fn together<'a>(mut density: Vec<Limit<'a>>, heat: &[Limit<'a>]) -> Option<Vec<Limit<'a>>> {
    for h in heat {
        if let Some(d) = density.iter_mut().find(|d| d.name == h.name) {
            if d.dims.is_some() && h.dims.is_some() && d.dims != h.dims {
                return None;
            }
            d.dims = d.dims.or(h.dims);
            d.lo = d.lo.max(h.lo);
            d.hi = d.hi.min(h.hi);
            if d.lo > d.hi {
                return None;
            }
        } else {
            density.push(*h);
        }
    }
    Some(density)
}

/// What the part's file states for a card, and the ambient `T` and `P` that
/// every lookup takes where the file is silent.
struct State<'a> {
    written: &'a [(ParameterKey, QtyAny)],
    ambient: [(&'static str, QtyAny); 2],
}

impl State<'_> {
    fn written(&self, name: &str) -> Option<QtyAny> {
        let mut keys = self.written.iter();
        keys.find(|(key, _)| key.name == name)
            .map(|(_, value)| *value)
    }

    fn of(&self, name: &str) -> Option<QtyAny> {
        let ambient = || self.ambient.iter().find(|(key, _)| *key == name);
        self.written(name)
            .or_else(|| ambient().map(|(_, value)| *value))
    }

    fn meets(&self, limit: &Limit) -> bool {
        self.of(limit.name).is_some_and(|q| limit.allows(q))
    }

    /// Keep applicable declared conditions. Where none were given, show a
    /// finite endpoint as an example, never as a default for the solve.
    fn clause(&self, limits: &[Limit]) -> String {
        let mut words: Vec<String> = Vec::new();
        for limit in limits {
            // `:query-temp` states `T`; most cards call the same thing `temperature`.
            let other = if limit.name == "temperature" {
                "T"
            } else {
                limit.name
            };
            let given = self.of(limit.name).or_else(|| self.of(other));
            let value = match given.filter(|q| limit.allows(*q)) {
                Some(q) => text(q),
                None if limit.lo.is_finite() => number(limit.lo, limit.dims),
                None => number(limit.hi, limit.dims),
            };
            words.push(format!("{} {value}", limit.name));
        }
        let same_temperature = limits.iter().any(|l| l.name == "temperature");
        for (key, value) in self.written {
            let replaced = self.written.len() == 1 && key.name == "T" && same_temperature;
            if !replaced && !limits.iter().any(|l| l.name == key.name) {
                words.push(format!("{} {}", key.name, text(*value)));
            }
        }
        format!(":query-at ({})", words.join(" "))
    }
}

pub(super) fn lower_refusal(admitted: &AdmittedAssembly, error: &LoweringError) -> SolveRefusal {
    let (what, fix) = conditions_of_the_card(admitted, error).unwrap_or_else(|| {
        (
            format!("lowering failed: {error}"),
            "check assembly cards and domains".to_owned(),
        )
    });
    staged_refusal("cli-assembly-lower", "lower", what, fix)
}

/// Keep the original refusal when the failure has another cause or the part
/// has more than one possible source card.
fn conditions_of_the_card(
    admitted: &AdmittedAssembly,
    error: &LoweringError,
) -> Option<(String, String)> {
    let LoweringError::MatDb { item, source } = error else {
        return None;
    };
    let (property, refused) = match source.as_ref() {
        MatDbError::AxisQuantityMismatch { property, axis, .. } => (property, Some(axis)),
        MatDbError::NoClaimInDomain { property, .. } => (property, None),
        _ => return None,
    };
    let name = item.strip_prefix("part:")?;
    let parts = &admitted.draft.input().parts;
    let part = parts.iter().find(|part| part.name == name)?;
    let mut giving = part.materials.iter().filter_map(|material| {
        let card = admitted.card_store.material(&material.card)?;
        let claims = card.claims().claims_for(property);
        (!claims.is_empty()).then_some((material, claims))
    });
    let (material, claims) = giving.next()?;
    if giving.next().is_some() {
        return None;
    }
    let air = &admitted.draft.input().environment.base;
    let state = State {
        written: &material.query_point,
        ambient: [
            ("T", QtyAny::new(air.ambient_temperature.value, KELVIN)),
            ("P", QtyAny::new(air.ambient_pressure.value, PASCAL)),
        ],
    };
    let mut sources: Vec<Vec<Limit<'_>>> = claims.iter().map(|(_, claim)| limits(claim)).collect();
    let mut subject = format!("`{property}`");
    // Only the plain lumped thermal owner is guaranteed to read these two
    // properties together. A separate caloric law can use a different state.
    if part.kind == DraftPartKind::Solid
        && part.physics.len() == 1
        && part.physics.contains(&PhysicsDomain::Thermal)
        && matches!(part.fidelity.rungs.as_slice(), [FidelityRung::Lumped])
        && part.materials.len() == 1
        && matches!(
            property.as_str(),
            "density" | "specific_heat_capacity" | "specific-heat-capacity"
        )
    {
        let card = admitted.card_store.material(&material.card)?;
        let density = card.claims().claims_for("density");
        let heat = card.claims().claims_for("specific_heat_capacity");
        if let [(_, capacity)] = heat.as_slice()
            && !density.is_empty()
            && card.models().is_empty()
        {
            let cp = limits(capacity);
            sources = density
                .iter()
                .filter_map(|(_, rho)| together(limits(rho), &cp))
                .collect();
            if sources.is_empty() {
                let spans: Vec<_> = density
                    .iter()
                    .take(SOURCES_SHOWN)
                    .map(|(_, rho)| range(&limits(rho)))
                    .collect();
                return Some((
                    format!(
                        "part `{name}` needs density and specific heat at the same conditions. This card has no common range"
                    ),
                    format!(
                        "Choose a card with both properties at the same state. Density covers {}. Specific heat covers {}",
                        spans.join(" or "),
                        range(&cp)
                    ),
                ));
            }
            subject = "`density` and `specific_heat_capacity`".to_owned();
        }
    }
    // Prefer a compatible specimen before minimizing how many axes to add.
    let unstated = |limits: &[Limit]| -> Vec<String> {
        let open = |l: &&Limit| {
            state.written(l.name).is_none()
                && (state.of(l.name).is_none() || refused.is_some_and(|axis| axis == l.name))
        };
        limits
            .iter()
            .filter(open)
            .map(|l| format!("`{}`", l.name))
            .collect()
    };
    let (best, _) = sources.iter().enumerate().min_by_key(|(_, limits)| {
        let conflicts = limits
            .iter()
            .filter(|l| state.written(l.name).is_some() && !state.meets(l))
            .count();
        (conflicts, unstated(limits).len())
    })?;
    sources.swap(0, best);
    let nearest = &sources[0];
    let missing = unstated(nearest);
    // Everything is stated and in range: the card means another quantity by a name.
    if missing.is_empty() && nearest.iter().all(|l| state.meets(l)) {
        return None;
    }
    let what = if missing.is_empty() {
        let given: Vec<String> = nearest
            .iter()
            .filter(|l| !state.meets(l))
            .filter_map(|l| Some(format!("{} {}", l.name, text(state.of(l.name)?))))
            .collect();
        format!(
            "part `{name}`: its card gives no `{property}` at {}",
            given.join(", ")
        )
    } else {
        let hint = if missing.iter().any(|m| m == "`temperature`") && state.written("T").is_some() {
            " (`:query-temp` states only a condition named `T`)"
        } else {
            ""
        };
        format!(
            "part `{name}` needs {} for `{property}`{hint}",
            missing.join(", ")
        )
    };
    let more = sources.len().saturating_sub(SOURCES_SHOWN);
    let mut ranges: Vec<String> = sources
        .iter()
        .take(SOURCES_SHOWN)
        .map(|s| range(s))
        .collect();
    if more > 0 {
        ranges.push(format!("{more} more"));
    }
    Some((
        what,
        format!(
            "If these conditions describe your part, use {}. The card gives {subject} for {}",
            state.clause(nearest),
            ranges.join(" or ")
        ),
    ))
}

fn limits(claim: &PropertyClaim) -> Vec<Limit<'_>> {
    let bounds = claim.validity.bounds().iter();
    bounds
        .filter(|(_, (lo, hi))| lo.is_finite() || hi.is_finite())
        .map(|(name, &(lo, hi))| {
            let typed = claim.validity.axis_quantities().get(name);
            let on_curve = || claim.value.axes().find(|(axis, _)| axis == name);
            let dims = typed
                .map(|quantity| quantity.dims())
                .or_else(|| on_curve().map(|(_, dims)| dims))
                .or(match name.as_str() {
                    "T" | "temperature" => Some(KELVIN),
                    "P" | "pressure" => Some(PASCAL),
                    _ => None,
                });
            Limit {
                name: name.as_str(),
                lo,
                hi,
                dims,
            }
        })
        .collect()
}

fn range(limits: &[Limit]) -> String {
    let each = limits.iter().map(|l| format!("{} {}", l.name, between(l)));
    each.collect::<Vec<_>>().join(", ")
}

fn between(limit: &Limit) -> String {
    let (lo, hi) = (number(limit.lo, limit.dims), number(limit.hi, limit.dims));
    if limit.lo.to_bits() == limit.hi.to_bits() {
        lo
    } else if limit.lo.is_infinite() {
        format!("up to {hi}")
    } else if limit.hi.is_infinite() {
        format!("from {lo}")
    } else {
        format!("{lo} to {hi}")
    }
}

fn text(value: QtyAny) -> String {
    number(value.value, Some(value.dims))
}

fn number(value: f64, dims: Option<Dims>) -> String {
    match dims {
        None => value.to_string(),
        Some(dims) if dims.is_none() => value.to_string(),
        Some(PASCAL) => format!("{value}Pa"),
        Some(dims) => format!("{value}{}", dims.unit_string()),
    }
}

#[cfg(test)]
mod tests {
    use fs_exec::CancelGate;
    use fs_fsim::PackCatalog;
    use fs_system::FidelitySelectionPolicy;

    use super::super::lowering_registry_for;
    use super::*;

    const COPPER_ALLOY: &[u8] = include_bytes!(
        "../../../../examples/assemblies/packs/beryllium-copper-c17200-ngk-reference.fsmcdpk"
    );
    const MAGNESIUM: &[u8] =
        include_bytes!("../../../../examples/assemblies/packs/magnesium-az31b-mil-hdbk-5j.fsmcdpk");

    fn block(material: &str, query: &str) -> String {
        format!(
            r#"(assembly "block"
  (version 1) (units "SI") (seed 0x11)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled)
  (environment :ambient-temp 300K :ambient-pressure 101325Pa)
  (time-plan :horizon 1.0s :dt 0.05s :sample-rate 20Hz)
  (part "block" :kind solid :geometry (box 0.01m 0.01m 0.01m)
    :material "{material}" {query}
    :physics (thermal) :fidelity lumped)
  (source "heater" :part "block" :port "thermal" :history (constant 1W))
  (probe "temp" :kind thermocouple :target "block" :sample-rate 20Hz)
)
"#
        )
    }

    fn lower(pack: &[u8], source: &str) -> Result<(), SolveRefusal> {
        let catalog = PackCatalog::from_raw_bytes(&[pack]).expect("the shipped pack reads");
        let admitted = fs_fsim::admit_assembly_source(source.as_bytes(), &catalog)
            .unwrap_or_else(|refusal| panic!("{source}\n{refusal:?}"));
        lowering_registry_for(admitted.precision, FidelitySelectionPolicy::FirstRegistered)
            .lower_scoped(
                &admitted.draft,
                &admitted.card_store,
                &CancelGate::new_clock_free(),
            )
            .map(|_| ())
            .map_err(|error| lower_refusal(&admitted, &error))
    }

    /// The clause a refusal offers.
    fn offered(refusal: &SolveRefusal) -> String {
        let at = refusal.fix.find(":query-at (").expect("a clause");
        let end = refusal.fix[at..].find(')').expect("its end");
        refusal.fix[at..=at + end].to_owned()
    }

    #[test]
    fn a_card_with_conditions_says_which_and_its_clause_is_accepted() {
        let name = "beryllium-copper-c17200-ngk-reference";
        let first = lower(COPPER_ALLOY, &block(name, ":query-temp 293.15K"))
            .expect_err("the file does not say what the card needs");
        assert_eq!(first.code, "cli-assembly-lower");
        for word in [
            "`block`",
            "`density`",
            "`temperature`",
            "`source-pressure-known`",
        ] {
            assert!(first.what.contains(word), "{word}: {}", first.what);
        }
        assert!(!first.what.contains("Dims("), "{}", first.what);
        let query = offered(&first);
        assert!(query.contains("temperature 293.15K"), "{query}");
        assert!(query.contains("source-temper-known 0"));
        lower(COPPER_ALLOY, &block(name, &query)).expect("one complete clause");
    }

    #[test]
    fn a_temperature_outside_the_card_is_answered_with_the_cards_own() {
        let name = "magnesium-az31b-mil-hdbk-5j";
        let refusal = lower(MAGNESIUM, &block(name, ":query-at (temperature 300K)"))
            .expect_err("the card gives its density at 294 K");
        assert!(
            refusal
                .what
                .contains("gives no `density` at temperature 300K"),
            "{}",
            refusal.what
        );
        assert_eq!(offered(&refusal), ":query-at (temperature 294K)");
        lower(MAGNESIUM, &block(name, &offered(&refusal))).expect("the card's own temperature");
    }

    #[test]
    fn a_thermal_block_uses_the_dry_density_that_matches_its_specific_heat() {
        let pack = include_bytes!(
            "../../../../examples/assemblies/packs/concrete-nac-wc045-moreno2019.fsmcdpk"
        );
        let name = "concrete-nac-wc045-moreno2019";
        let first = lower(pack, &block(name, ":query-temp 300K")).unwrap_err();
        let clause = offered(&first);
        assert!(clause.contains("source-moisture-protocol 0"), "{clause}");
        assert!(
            clause.contains("source-derived-heat-capacity 1"),
            "{clause}"
        );
        assert!(
            clause.contains("water-curing-duration 2419200s"),
            "{clause}"
        );
        lower(pack, &block(name, &clause)).expect("dry specimen");
    }

    #[test]
    fn a_card_without_a_common_temperature_does_not_offer_a_failing_clause() {
        let pack =
            include_bytes!("../../../../examples/packs/aluminum-7075-t6-mil-hdbk-5j.fsmcdpk");
        let reason = lower(
            pack,
            &block("Aluminum 7075", ":query-at (temperature 294K)"),
        )
        .unwrap_err();
        assert!(reason.what.contains("no common range"), "{}", reason.what);
        assert!(reason.fix.contains("294K") && reason.fix.contains("296K to 430K"));
        assert!(!reason.fix.contains(":query-at"), "{}", reason.fix);
    }

    #[test]
    fn another_reason_keeps_its_own_words() {
        let name = "magnesium-az31b-mil-hdbk-5j";
        let source = block(name, ":query-at (temperature 294K)")
            .replace(":port \"thermal\"", ":port \"no-such-port\"");
        let refusal = lower(MAGNESIUM, &source).expect_err("the port does not exist");
        assert!(
            refusal.what.starts_with("lowering failed: "),
            "{}",
            refusal.what
        );
        assert_eq!(refusal.fix, "check assembly cards and domains");
    }
}
