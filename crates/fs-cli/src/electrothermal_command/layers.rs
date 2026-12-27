//! One-dimensional layered path under a series conductor. All material
//! evaluations and feedback use the same owners as the bulk PCB solver.

use std::collections::BTreeMap;

use super::{
    J, MAX_MATERIALS, MAX_PACK_BYTES, MAX_SCENE_BYTES, MAX_TOTAL_PACK_BYTES,
    NormalizedMaterialCardPack, Path, QueryPoint, array, budget, fields, pack_bytes, positive,
    quote, read, state_point, string,
};
use fs_matdb::{NormalizedPack, PropertyKey, SelectionPolicy};
use fs_thermal::building_envelope::{
    EnvelopeLayerSpec, LayerHeatCapacitySource, WallFaceBoundary,
    semantic_absolute_temperature_spec, semantic_thermal_conductivity_key,
};
use fs_thermal::pcb_electrothermal::{
    ConductorSegmentSpec, ELECTRICAL_RESISTIVITY_DIMS, ElectrothermalSolveConfig,
    PcbElectrothermalSolution, solve_pcb_electrothermal_assembly,
};

const SELECT: SelectionPolicy = SelectionPolicy::SingleClaimOnly;
const SCOPE: &str = "Steady DC through series conductors at one trace temperature. All Joule heat enters a one-dimensional stack with ideal interfaces. Fixed-state values stay at their stated conditions. No spreading, contact resistance, reflow or current rating.";

// Only selected claims can vouch for a condition. In particular, a pressure
// axis on the copper heat capacity does not qualify its resistivity.
fn check_point(
    pack: &NormalizedPack,
    key: &PropertyKey,
    point: &QueryPoint,
) -> Result<f64, String> {
    let claims = pack.claims();
    let answer = claims
        .query_typed(key, point, SELECT)
        .map_err(|e| format!("{} {}: {e}", pack.pack_id(), key.name()))?;
    let claim = claims
        .claim(answer.receipt.selected)
        .ok_or("missing selected claim")?;
    for axis in point.axes().keys() {
        if !claim.declares_axis(axis) {
            return Err(format!(
                "{} does not state {axis} for {}",
                pack.pack_id(),
                key.name()
            ));
        }
    }
    claims
        .verify_receipt(&answer.receipt)
        .map_err(|e| e.to_string())?;
    Ok(answer.evidence.value.value)
}

struct Source<'a> {
    card_hash: String,
    temperature: &'a str,
    solidus_k: Option<f64>,
}

pub(super) fn solve(path: &Path, json: bool) -> Result<String, String> {
    let bytes = read(path, MAX_SCENE_BYTES)?;
    let scene = J::parse(std::str::from_utf8(&bytes).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    fields(
        &scene,
        &[
            "schema",
            "current_a",
            "footprint_area_m2",
            "sink_temperature_k",
            "parts",
        ],
    )?;
    if string(&scene, "schema")? != "frankensim.electrothermal.layers.v1" {
        return Err("expected frankensim.electrothermal.layers.v1".into());
    }
    let current = super::scalar(&scene, "current_a")?;
    let area = positive(&scene, "footprint_area_m2")?;
    let sink = positive(&scene, "sink_temperature_k")?;
    let mut segments = Vec::new();
    let mut layers = Vec::new();
    let mut cards = BTreeMap::new();
    let temp = semantic_absolute_temperature_spec();
    let mut remaining = MAX_TOTAL_PACK_BYTES;
    for part in array(&scene, "parts", MAX_MATERIALS)? {
        fields(
            part,
            &["name", "pack", "state", "temperature", "conductor", "layer"],
        )?;
        let name = string(part, "name")?;
        if part.get("conductor").is_none() && part.get("layer").is_none() {
            return Err(format!("{name} needs a conductor or layer"));
        }
        let bytes = pack_bytes(
            path,
            string(part, "pack")?,
            fs_matdb_store::PackKind::MaterialCard,
            remaining.min(MAX_PACK_BYTES),
        )?;
        remaining -= bytes.len() as u64;
        let card = NormalizedMaterialCardPack::from_bytes(&bytes).map_err(|e| e.to_string())?;
        let pack = card.claims_pack();
        let base = state_point(part, pack.claims())?;
        let temperature = string(part, "temperature")?;
        let axis = match temperature {
            "local" if !base.axes().contains_key("temperature") => {
                Some(("temperature".to_owned(), Some(temp)))
            }
            "fixed-state" => None,
            _ => {
                return Err(format!(
                    "{name}: choose local without a fixed temperature, or fixed-state"
                ));
            }
        };
        let point = if axis.is_some() {
            base.clone()
                .with_quantity("temperature", temp, sink)
                .map_err(|e| e.to_string())?
        } else {
            base.clone()
        };
        // The card decides whether a melt ceiling applies, including for a
        // solder layer outside the current path.
        let solidus = pack
            .claims()
            .registered_quantity("solidus-temperature")
            .map(|_| PropertyKey::with_quantity("solidus-temperature", temp));
        let source = Source {
            card_hash: card.content_hash().to_hex(),
            temperature,
            solidus_k: solidus
                .as_ref()
                .map(|key| check_point(pack, key, &base))
                .transpose()?,
        };
        if cards.insert(name, source).is_some() {
            return Err(format!("duplicate part {name}"));
        }
        if let Some(c) = part.get("conductor") {
            fields(c, &["length_m", "area_m2"])?;
            let rho = PropertyKey::new("electrical-resistivity", ELECTRICAL_RESISTIVITY_DIMS);
            check_point(pack, &rho, &point)?;
            segments.push(ConductorSegmentSpec {
                name: name.into(),
                length_m: positive(c, "length_m")?,
                cross_section_area_m2: positive(c, "area_m2")?,
                pack: pack.clone(),
                resistivity_key: rho,
                solidus_key: solidus,
                base_query: base.clone(),
                temperature_axis: axis.clone(),
                selection: SELECT,
            });
        }
        if let Some(layer) = part.get("layer") {
            fields(layer, &["thickness_m", "cells"])?;
            let thickness = positive(layer, "thickness_m")?;
            if base
                .axes()
                .get("board-thickness")
                .is_some_and(|v| *v != thickness)
                || base
                    .axes()
                    .get("conductivity-direction")
                    .is_some_and(|v| *v != 1.0)
            {
                return Err(format!(
                    "{name}: use the actual board thickness and through-plane conductivity"
                ));
            }
            let k = semantic_thermal_conductivity_key("thermal-conductivity");
            check_point(pack, &k, &point)?;
            layers.push(EnvelopeLayerSpec {
                name: name.into(),
                thickness_m: thickness,
                cells: budget(layer, "cells", 64)?,
                pack: pack.clone(),
                conductivity_key: k,
                capacity_source: LayerHeatCapacitySource::SteadyOnly,
                base_query: base,
                temperature_axis: axis,
                selection: SELECT,
                contact_resistance_after_m2_k_w: 0.0,
            });
        }
    }
    let result = crate::system_command::with_cx(|cx| {
        solve_pcb_electrothermal_assembly(
            &segments,
            current,
            &layers,
            area,
            WallFaceBoundary::Dirichlet {
                temperature_k: sink,
            },
            sink,
            ElectrothermalSolveConfig::default(),
            cx,
        )
    })
    .map_err(|e| e.to_string())?;
    // Cell centres alone can miss a face outside the source interval.
    for (layer, row) in layers.iter().zip(&result.thermal.layers) {
        if !row.k_effective_w_m_k.is_finite()
            || !row.t_left_interface_k.is_finite()
            || !row.t_right_interface_k.is_finite()
        {
            return Err(format!("{}: nonfinite layer result", layer.name));
        }
        if let Some(limit) = cards[layer.name.as_str()].solidus_k
            && row.t_left_interface_k.max(row.t_right_interface_k) >= limit
        {
            return Err(format!("{} reached its {limit} K solidus", layer.name));
        }
        if layer.temperature_axis.is_some() {
            for t in [row.t_left_interface_k, row.t_right_interface_k] {
                let point = layer
                    .base_query
                    .clone()
                    .with_quantity("temperature", temp, t)
                    .map_err(|e| e.to_string())?;
                check_point(&layer.pack, &layer.conductivity_key, &point)?;
            }
        }
    }
    if !result.total_electrical_resistance_ohm.is_finite()
        || !result.total_voltage_drop_v.is_finite()
        || !result.relative_electrothermal_balance_err.is_finite()
    {
        return Err("nonfinite resistance, voltage or energy balance".into());
    }
    Ok(render(&result, &cards, json))
}

fn render(r: &PcbElectrothermalSolution, cards: &BTreeMap<&str, Source<'_>>, json: bool) -> String {
    if !json {
        return format!(
            "Trace at {:.4} K over a {:.4} K sink, {:.4} A through {:.6} ohm\nJoule heating {:.6} W, sink heat {:.6} W\n{SCOPE}\n",
            r.trace_temperature_k,
            r.cold_surface_temperature_k,
            r.current_a,
            r.total_electrical_resistance_ohm,
            r.total_joule_power_w,
            r.sink_heat_rejection_w
        );
    }
    let provenance = |name: &str, pack_id: &str| {
        let card = &cards[name];
        format!(
            r#""name":{},"pack_id":{},"pack_hash":"{}","temperature":{}"#,
            quote(name),
            quote(pack_id),
            card.card_hash,
            quote(card.temperature),
        )
    };
    let segments = r
        .segments
        .iter()
        .map(|s| {
            let margin = s
                .solidus_margin_k
                .map_or_else(|| "null".into(), |(_, m)| m.to_string());
            format!(
                concat!(
                    r#"{{{},"receipt":"{}","resistivity_ohm_m":{},"resistance_ohm":{},"#,
                    r#""power_w":{},"solidus_margin_k":{}}}"#,
                ),
                provenance(&s.name, &s.pack_id),
                s.resistivity_receipt_hash.to_hex(),
                s.resistivity_ohm_m,
                s.resistance_ohm,
                s.joule_power_w,
                margin,
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let layers = r
        .thermal
        .layers
        .iter()
        .map(|l| {
            format!(
                concat!(
                    r#"{{{},"receipt":"{}","thickness_m":{},"conductivity_w_m_k":{},"#,
                    r#""hot_face_k":{},"cold_face_k":{}}}"#,
                ),
                provenance(&l.name, &l.pack_id),
                l.conductivity_receipt_hash.to_hex(),
                l.thickness_m,
                l.k_effective_w_m_k,
                l.t_left_interface_k,
                l.t_right_interface_k,
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        concat!(
            r#"{{"schema":"frankensim.electrothermal.layers.result.v1","current_a":{},"footprint_area_m2":{},"#,
            r#""trace_temperature_k":{},"sink_temperature_k":{},"resistance_ohm":{},"voltage_v":{},"#,
            r#""joule_power_w":{},"sink_heat_w":{},"relative_balance_error":{},"iterations":{},"#,
            r#""segments":[{}],"layers":[{}],"identity":"{}","limits":{}}}"#,
            "\n"
        ),
        r.current_a,
        r.thermal.area_m2,
        r.trace_temperature_k,
        r.cold_surface_temperature_k,
        r.total_electrical_resistance_ohm,
        r.total_voltage_drop_v,
        r.total_joule_power_w,
        r.sink_heat_rejection_w,
        r.relative_electrothermal_balance_err,
        r.coupled_iterations,
        segments,
        layers,
        r.solution_identity.to_hex(),
        quote(SCOPE)
    )
}
