//! Native-only GRI-Mech 3.0 finite-rate gas burner NOx & CO emissions section
//! for `frankensim kitchen-run` (`frankensim-rc-1109-root-3gc12.29.48`).
//!
//! Kept outside the 14 browser-included `kitchen_*.rs` modules so the WASM
//! bundle stays within its binary size budget and all 15 existing parity
//! fixtures without `operation.burner_emissions` remain byte-identical.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use fs_gas::burner::{
    BURNER_AUTHORITY_TAG, BurnerConfig, BurnerEmissionsFuel, BurnerError, BurnerStyle,
    BurnerThermochemBank, DEFAULT_REFERENCE_O2_DRY_FRACTION, EMISSIONS_NOT_COMPUTED,
    Gri30BurnerEmissionsReport, SEA_LEVEL_PRESSURE_PA, SOOT_NOT_COMPUTED,
    dry_air_mass_fractions, estimate_burner_flame_residence_time_s, evaluate_burner_emissions,
    run_gri30_burner_emissions_audit,
};
use fs_scenario::kitchen::{JsonValue, barometric_pressure_pa, parse_canonical_json};

use crate::kitchen_appliance::{GasHob, HobBurner};

/// Typed refusal returned when `operation.burner_emissions` is invalid or
/// requests finite-rate NOx for a fuel outside GRI-Mech 3.0 coverage.
#[derive(Debug, Clone)]
pub(crate) struct BurnerEmissionsRefusal {
    pub(crate) code: &'static str,
    pub(crate) message: String,
    pub(crate) fix: &'static str,
}

fn j_str(s: &str) -> JsonValue {
    JsonValue::String(s.to_owned())
}

fn j_num(v: f64) -> JsonValue {
    JsonValue::Number(v)
}

fn j_obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(
        pairs
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect(),
    )
}

fn get_obj<'a>(
    v: &'a JsonValue,
    path: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, BurnerEmissionsRefusal> {
    match v {
        JsonValue::Object(m) => Ok(m),
        _ => Err(BurnerEmissionsRefusal {
            code: "kitchen-run-emissions-input",
            message: format!("{path} must be a JSON object"),
            fix: "provide a valid JSON object for operation.burner_emissions",
        }),
    }
}

fn get_f64(
    m: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<Option<f64>, BurnerEmissionsRefusal> {
    match m.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(v)) if v.is_finite() => Ok(Some(*v)),
        _ => Err(BurnerEmissionsRefusal {
            code: "kitchen-run-emissions-input",
            message: format!("{path}.{key} must be a finite number"),
            fix: "pass a finite numeric value",
        }),
    }
}

fn get_str<'a>(
    m: &'a BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<Option<&'a str>, BurnerEmissionsRefusal> {
    match m.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => Ok(Some(s.as_str())),
        _ => Err(BurnerEmissionsRefusal {
            code: "kitchen-run-emissions-input",
            message: format!("{path}.{key} must be a string"),
            fix: "pass a string value",
        }),
    }
}

fn parse_style(name: &str, path: &str) -> Result<BurnerStyle, BurnerEmissionsRefusal> {
    match name {
        "open_top" => Ok(BurnerStyle::OpenTop),
        "sealed" => Ok(BurnerStyle::Sealed),
        "infrared" => Ok(BurnerStyle::Infrared),
        other => Err(BurnerEmissionsRefusal {
            code: "kitchen-run-emissions-input",
            message: format!("{path}.burner `{other}` must be open_top, sealed, or infrared"),
            fix: "choose open_top, sealed, or infrared",
        }),
    }
}

fn parse_emissions_fuel(name: &str) -> BurnerEmissionsFuel {
    match name {
        "methane" | "ch4" => BurnerEmissionsFuel::Methane,
        "natural_gas" => BurnerEmissionsFuel::us_pipeline_natural_gas(),
        other => BurnerEmissionsFuel::Other(other.to_owned()),
    }
}

fn map_burner_error(fixture_id: &str, err: BurnerError) -> BurnerEmissionsRefusal {
    match err {
        BurnerError::UnsupportedEmissionsFuel { fuel, reason } => BurnerEmissionsRefusal {
            code: "kitchen-run-emissions-fuel",
            message: format!("fixture `{fixture_id}` fuel `{fuel}` refused: {reason}"),
            fix: "use methane or natural_gas for GRI-Mech 3.0 finite-rate NOx, or omit this fixture from burner_emissions",
        },
        other => BurnerEmissionsRefusal {
            code: "kitchen-run-emissions-solve",
            message: format!("fixture `{fixture_id}` GRI-Mech 3.0 emissions failed: {other}"),
            fix: "check equivalence_ratio, pressure, inlet_temp_k, and residence_time_s",
        },
    }
}

fn report_to_json(
    fixture_id: &str,
    style_name: &str,
    rated_lhv_w: Option<f64>,
    rep: &Gri30BurnerEmissionsReport,
) -> JsonValue {
    let rs = &rep.rating_sheet;
    j_obj(vec![
        ("fixture_id", j_str(fixture_id)),
        ("burner", j_str(style_name)),
        ("fuel", j_str(&rep.fuel)),
        ("authority", j_str(rep.authority)),
        ("grade", j_str(rep.grade)),
        ("mechanism", j_str(rep.mechanism)),
        ("soot", j_str(rep.soot)),
        ("equivalence_ratio", j_num(rep.equivalence_ratio)),
        ("pressure_pa", j_num(rep.pressure_pa)),
        (
            "sea_level_rating_lhv_w",
            rated_lhv_w.map_or(JsonValue::Null, j_num),
        ),
        ("inlet_temp_k", j_num(rep.inlet_temp_k)),
        ("residence_time_s", j_num(rep.residence_time_s)),
        ("final_temp_k", j_num(rep.final_temp_k)),
        ("equilibrium_temp_k", j_num(rep.equilibrium_temp_k)),
        ("o2_dry_pct", j_num(rs.exhaust_o2_dry_fraction * 100.0)),
        ("o2_wet_pct", j_num(rs.exhaust_o2_wet_fraction * 100.0)),
        ("reference_o2_dry_pct", j_num(rs.reference_o2_dry_fraction * 100.0)),
        ("no_ppm_wet", j_num(rs.no_ppm_wet)),
        ("no2_ppm_wet", j_num(rs.no2_ppm_wet)),
        ("nox_ppm_wet", j_num(rs.nox_ppm_wet)),
        ("co_ppm_wet", j_num(rs.co_ppm_wet)),
        ("equilibrium_no_ppm_wet", j_num(rep.equilibrium_no_ppm_wet)),
        ("no_ppm_dry_at_ref_o2", j_num(rs.no_ppm_dry_at_ref_o2)),
        ("no2_ppm_dry_at_ref_o2", j_num(rs.no2_ppm_dry_at_ref_o2)),
        ("nox_ppm_dry_at_ref_o2", j_num(rs.nox_ppm_dry_at_ref_o2)),
        ("co_ppm_dry_at_ref_o2", j_num(rs.co_ppm_dry_at_ref_o2)),
        ("nox_mg_per_kwh_lhv", j_num(rs.nox_mg_per_kwh_lhv)),
        ("nox_mg_per_kwh_hhv", j_num(rs.nox_mg_per_kwh_hhv)),
        ("nox_ng_per_j_hhv", j_num(rs.nox_ng_per_j_hhv)),
        ("co_mg_per_kwh_lhv", j_num(rs.co_mg_per_kwh_lhv)),
        ("co_mg_per_kwh_hhv", j_num(rs.co_mg_per_kwh_hhv)),
        ("co_ng_per_j_hhv", j_num(rs.co_ng_per_j_hhv)),
        (
            "nitrogen_atom_relative_residual",
            j_num(rep.nitrogen_atom_relative_residual),
        ),
        (
            "max_relative_element_residual",
            j_num(rep.max_relative_element_residual),
        ),
        ("energy_residual_j", j_num(rep.energy_residual_j)),
        ("accepted_steps", j_num(rep.accepted_steps as f64)),
    ])
}

fn style_label(style: BurnerStyle) -> &'static str {
    match style {
        BurnerStyle::OpenTop => "open_top",
        BurnerStyle::Sealed => "sealed",
        BurnerStyle::Infrared => "infrared",
    }
}

/// Inspect a `kitchen-run` request and report whether it contains gas-fired
/// combustion fixtures without a requested `operation.burner_emissions` run.
#[must_use]
pub(crate) fn has_uncomputed_gas_combustion(request_text: &str) -> bool {
    let Ok(JsonValue::Object(top)) = parse_canonical_json(request_text) else {
        return false;
    };
    let requested = top
        .get("operation")
        .and_then(|v| match v {
            JsonValue::Object(m) => m.get("burner_emissions"),
            _ => None,
        })
        .is_some_and(|v| !matches!(v, JsonValue::Null | JsonValue::Bool(false)));
    if requested {
        return false;
    }
    let Some(JsonValue::Object(asm)) = top.get("assembly") else {
        return false;
    };
    let Some(JsonValue::Array(fixtures)) = asm.get("fixtures") else {
        return false;
    };
    fixtures.iter().any(|fx| match fx {
        JsonValue::Object(m) => matches!(
            m.get("heating_source"),
            Some(JsonValue::String(s)) if s == "GasBurner"
        ),
        _ => false,
    })
}

/// If `operation.burner_emissions` is present (either `true` or a configuration
/// object), run finite-rate GRI-Mech 3.0 `NO`/`NO2`/`NOx`/`CO` calculations
/// for each admitted methane/natural-gas burner and attach `report["burner_emissions"]`.
///
/// When `operation.burner_emissions` is absent or `false`/`null`, leaves `report`
/// completely untouched so existing WASM-parity digests remain byte-identical.
#[allow(clippy::too_many_lines)]
pub(crate) fn attach_if_requested(
    request_text: &str,
    report: &mut JsonValue,
) -> Result<bool, BurnerEmissionsRefusal> {
    let root = parse_canonical_json(request_text).map_err(|e| BurnerEmissionsRefusal {
        code: "kitchen-run-emissions-input",
        message: format!("request JSON parse failed: {e}"),
        fix: "provide a valid JSON kitchen-run request",
    })?;
    let JsonValue::Object(top) = &root else {
        return Ok(false);
    };
    let Some(JsonValue::Object(op)) = top.get("operation") else {
        return Ok(false);
    };
    let Some(raw_em) = op.get("burner_emissions") else {
        return Ok(false);
    };
    let em_cfg: Option<&BTreeMap<String, JsonValue>> = match raw_em {
        JsonValue::Null | JsonValue::Bool(false) => return Ok(false),
        JsonValue::Bool(true) => None,
        JsonValue::Object(m) => Some(m),
        _ => {
            return Err(BurnerEmissionsRefusal {
                code: "kitchen-run-emissions-input",
                message: "operation.burner_emissions must be true, false, null, or an object"
                    .to_owned(),
                fix: "pass operation.burner_emissions: true or a configuration object",
            });
        }
    };

    // Ambient pressure & temperature from assembly.ambient (falling back to ISA sea level).
    let (ambient_p_pa, ambient_t_k) = match top.get("assembly") {
        Some(JsonValue::Object(asm)) => match asm.get("ambient") {
            Some(JsonValue::Object(amb)) => {
                let p = match amb.get("barometric_pressure_pa") {
                    Some(JsonValue::Number(v)) if v.is_finite() && *v > 0.0 => *v,
                    _ => SEA_LEVEL_PRESSURE_PA,
                };
                let t = match amb.get("t_amb_k") {
                    Some(JsonValue::Number(v)) if v.is_finite() && *v >= 250.0 => *v,
                    _ => 300.0,
                };
                (p, t)
            }
            _ => (SEA_LEVEL_PRESSURE_PA, 300.0),
        },
        _ => (SEA_LEVEL_PRESSURE_PA, 300.0),
    };

    let ref_o2_dry_fraction = if let Some(cfg) = em_cfg {
        match get_f64(cfg, "reference_o2_dry_pct", "operation.burner_emissions")? {
            Some(pct) => {
                if !(0.0..20.0).contains(&pct) {
                    return Err(BurnerEmissionsRefusal {
                        code: "kitchen-run-emissions-input",
                        message: format!(
                            "operation.burner_emissions.reference_o2_dry_pct={pct} must lie in [0, 20)"
                        ),
                        fix: "set reference_o2_dry_pct to a standard rating-sheet level such as 3.0 or 0.0",
                    });
                }
                pct / 100.0
            }
            None => DEFAULT_REFERENCE_O2_DRY_FRACTION,
        }
    } else {
        DEFAULT_REFERENCE_O2_DRY_FRACTION
    };
    let requested_inlet_k = em_cfg
        .map(|cfg| get_f64(cfg, "inlet_temp_k", "operation.burner_emissions"))
        .transpose()?
        .flatten();

    // Collect all gas-fired fixtures from assembly.fixtures.
    let mut gas_fixtures: Vec<String> = Vec::new();
    if let Some(JsonValue::Object(asm)) = top.get("assembly")
        && let Some(JsonValue::Array(fixtures)) = asm.get("fixtures")
    {
        for fx in fixtures {
            if let JsonValue::Object(m) = fx
                && matches!(m.get("heating_source"), Some(JsonValue::String(s)) if s == "GasBurner")
                && let Some(JsonValue::String(id)) = m.get("fixture_id")
            {
                gas_fixtures.push(id.clone());
            }
        }
    }

    // Use the same burner, fuel and rating as the scheduled appliance. A
    // stand-alone emissions request may still supply the old models map.
    let schedule = match op.get("schedule") {
        Some(JsonValue::Object(schedule)) => Some(schedule),
        _ => None,
    };
    let models_map = match schedule.unwrap_or(op).get("models") {
        Some(JsonValue::Object(m)) => Some(m),
        _ => None,
    };

    // Collect explicit fixture overrides from operation.burner_emissions.fixtures, or default to
    // all scheduled gas_hob entries.
    let mut targets: BTreeMap<String, Option<&BTreeMap<String, JsonValue>>> = BTreeMap::new();
    if let Some(cfg) = em_cfg
        && let Some(fx_val) = cfg.get("fixtures")
        && !matches!(fx_val, JsonValue::Null)
    {
        let fx_map = get_obj(fx_val, "operation.burner_emissions.fixtures")?;
        for (id, entry) in fx_map {
            let entry_map = get_obj(
                entry,
                &format!("operation.burner_emissions.fixtures.{id}"),
            )?;
            targets.insert(id.clone(), Some(entry_map));
        }
    }
    if targets.is_empty()
        && let Some(models) = models_map
    {
        for (id, entry) in models {
            if let JsonValue::Object(m) = entry
                && matches!(m.get("kind"), Some(JsonValue::String(k)) if k == "gas_hob")
            {
                targets.insert(id.clone(), None);
            }
        }
    }

    let mut computed_rows: Vec<JsonValue> = Vec::new();
    let mut computed_ids: BTreeSet<String> = BTreeSet::new();

    for (fixture_id, override_map) in targets {
        if !gas_fixtures.contains(&fixture_id) {
            return Err(BurnerEmissionsRefusal {
                code: "kitchen-run-emissions-fixture",
                message: format!("fixture `{fixture_id}` is not a gas burner in this kitchen"),
                fix: "choose an assembly fixture_id with heating_source GasBurner",
            });
        }
        let model_map = models_map.and_then(|ms| match ms.get(&fixture_id) {
            Some(JsonValue::Object(m)) => Some(m),
            _ => None,
        });
        let path = format!("operation.burner_emissions.fixtures.{fixture_id}");

        // A scheduled hob runs at the schedule's site and room conditions.
        // Standalone fixtures still take the assembly's ambient conditions.
        let (ambient_p_pa, room_k) = match (schedule, model_map) {
            (Some(day), Some(model)) if matches!(model.get("kind"), Some(JsonValue::String(s)) if s == "gas_hob") =>
            {
                let elevation = get_f64(day, "site_elevation_m", "operation.schedule")?;
                let pressure = elevation
                    .map(barometric_pressure_pa)
                    .transpose()
                    .map_err(|e| BurnerEmissionsRefusal {
                        code: "kitchen-run-emissions-input",
                        message: format!("operation.schedule.site_elevation_m: {e}"),
                        fix: "use a valid site elevation for the scheduled gas hob",
                    })?;
                let room = get_f64(day, "room_k", "operation.schedule")?;
                (
                    pressure.unwrap_or(ambient_p_pa),
                    room.unwrap_or(ambient_t_k),
                )
            }
            _ => (ambient_p_pa, ambient_t_k),
        };

        let style_str = match override_map
            .and_then(|o| get_str(o, "burner", &path).transpose())
            .transpose()?
            .or_else(|| {
                model_map.and_then(|m| match m.get("burner") {
                    Some(JsonValue::String(s)) => Some(s.as_str()),
                    _ => None,
                })
            }) {
            Some(s) => s,
            None => "open_top",
        };
        let style = parse_style(style_str, &path)?;

        let fuel_str = match override_map
            .and_then(|o| get_str(o, "fuel", &path).transpose())
            .transpose()?
            .or_else(|| {
                model_map.and_then(|m| match m.get("fuel") {
                    Some(JsonValue::String(s)) => Some(s.as_str()),
                    _ => None,
                })
            }) {
            Some(s) => s,
            None => "natural_gas",
        };
        let emissions_fuel = parse_emissions_fuel(fuel_str);

        let pot_diameter_m = override_map
            .and_then(|o| get_f64(o, "pot_diameter_m", &path).transpose())
            .transpose()?
            .or_else(|| {
                model_map
                    .and_then(|m| match m.get("pot") {
                        Some(JsonValue::Object(p)) => match p.get("diameter_m") {
                            Some(JsonValue::Number(d)) if d.is_finite() && *d >= 0.05 => Some(*d),
                            _ => None,
                        },
                        _ => None,
                    })
            })
            .unwrap_or(0.3302);

        let explicit_tau = override_map
            .and_then(|o| get_f64(o, "residence_time_s", &path).transpose())
            .transpose()?;
        let rating = override_map
            .and_then(|o| get_f64(o, "rated_input_w", &path).transpose())
            .transpose()?;
        // The schedule gives full-fire HHV at the site. Reuse the hob's
        // fuel enthalpies and inverse orifice law for a sea-level LHV rating.
        // A supplied residence time bypasses the firing-rate calculation.
        let mut cfg = if rating.is_none()
            && explicit_tau.is_none()
            && !matches!(emissions_fuel, BurnerEmissionsFuel::Other(_))
            && let Some(JsonValue::Number(w)) = model_map.and_then(|m| m.get("input_hhv_w"))
        {
            GasHob::new(
                HobBurner {
                    style,
                    ..HobBurner::default()
                },
                pot_diameter_m,
                *w,
                room_k,
                ambient_p_pa,
            )
            .map_err(|reason| BurnerEmissionsRefusal {
                code: "kitchen-run-emissions-input",
                message: format!("{path}: {reason}"),
                fix: "check the gas hob rating, pot diameter and site conditions",
            })?
            .cfg
        } else {
            match style {
                BurnerStyle::OpenTop => BurnerConfig::commercial_open_top(pot_diameter_m),
                BurnerStyle::Sealed => BurnerConfig::commercial_sealed(pot_diameter_m),
                BurnerStyle::Infrared => BurnerConfig::commercial_infrared(pot_diameter_m),
            }
        };
        if let Some(rated_w) = rating {
            cfg = cfg.with_rated_input_w(rated_w);
        }
        if let Some(phi) = override_map
            .and_then(|o| get_f64(o, "equivalence_ratio", &path).transpose())
            .transpose()?
        {
            cfg = cfg.with_equivalence_ratio(phi);
        }

        let inlet_t_k = override_map
            .and_then(|o| get_f64(o, "inlet_temp_k", &path).transpose())
            .transpose()?
            .or(requested_inlet_k)
            .unwrap_or(room_k);

        let rep = if let Some(tau_s) = explicit_tau {
            run_gri30_burner_emissions_audit(
                &emissions_fuel,
                cfg.design_equivalence_ratio,
                ambient_p_pa,
                inlet_t_k,
                tau_s,
                ref_o2_dry_fraction,
                || false,
            )
            .map_err(|e| map_burner_error(&fixture_id, e))?
        } else if matches!(emissions_fuel, BurnerEmissionsFuel::NaturalGas { .. }) {
            // Compute emergent residence time & altitude-adjusted phi directly from the burner
            // operating point without running GRI-Mech 3.0 twice, then integrate pipeline
            // natural-gas GRI-Mech 3.0 kinetics once.
            let bank = BurnerThermochemBank::new().map_err(|e| map_burner_error(&fixture_id, e))?;
            let fuel_y = cfg.fuel.mass_fractions();
            let air_y = dry_air_mass_fractions();
            let fuel_h = bank
                .specific_enthalpy_janaf_j_kg(inlet_t_k, &fuel_y)
                .map_err(|e| map_burner_error(&fixture_id, e))?;
            let air_h = bank
                .specific_enthalpy_janaf_j_kg(inlet_t_k, &air_y)
                .map_err(|e| map_burner_error(&fixture_id, e))?;
            let op = bank
                .evaluate_operating_point(
                    &cfg,
                    fuel_h,
                    &fuel_y,
                    air_h,
                    &air_y,
                    373.15,
                    1.0,
                    ambient_p_pa,
                    || false,
                )
                .map_err(|e| map_burner_error(&fixture_id, e))?;
            let tau_s = estimate_burner_flame_residence_time_s(&cfg, &op, ambient_p_pa);
            run_gri30_burner_emissions_audit(
                &emissions_fuel,
                op.equivalence_ratio,
                ambient_p_pa,
                inlet_t_k,
                tau_s,
                ref_o2_dry_fraction,
                || false,
            )
            .map_err(|e| map_burner_error(&fixture_id, e))?
        } else if matches!(emissions_fuel, BurnerEmissionsFuel::Methane) {
            evaluate_burner_emissions(
                &cfg,
                inlet_t_k,
                373.15,
                1.0,
                ambient_p_pa,
                ref_o2_dry_fraction,
                || false,
            )
            .map_err(|e| map_burner_error(&fixture_id, e))?
        } else {
            // Explicit fuel refusal through fs-gas::burner (propane, butane, diesel, etc.).
            run_gri30_burner_emissions_audit(
                &emissions_fuel,
                cfg.design_equivalence_ratio,
                ambient_p_pa,
                inlet_t_k,
                0.015,
                ref_o2_dry_fraction,
                || false,
            )
            .map_err(|e| map_burner_error(&fixture_id, e))?
        };

        computed_ids.insert(fixture_id.clone());
        computed_rows.push(report_to_json(
            &fixture_id,
            style_label(style),
            explicit_tau.is_none().then_some(cfg.rated_input_w),
            &rep,
        ));
    }

    let uncomputed_rows: Vec<JsonValue> = gas_fixtures
        .into_iter()
        .filter(|id| !computed_ids.contains(id))
        .map(|id| {
            j_obj(vec![
                ("fixture_id", j_str(&id)),
                ("emissions", j_str(EMISSIONS_NOT_COMPUTED)),
                ("soot", j_str(SOOT_NOT_COMPUTED)),
                (
                    "reason",
                    j_str("no finite-rate GRI-Mech 3.0 gas_hob burner model requested for this fixture"),
                ),
            ])
        })
        .collect();

    let section = j_obj(vec![
        ("authority", j_str(BURNER_AUTHORITY_TAG)),
        ("grade", j_str("ungraded")),
        ("mechanism", j_str("cantera-v3.2.0-gri30-continuous-300k")),
        ("reference_o2_dry_pct", j_num(ref_o2_dry_fraction * 100.0)),
        ("soot", j_str(SOOT_NOT_COMPUTED)),
        ("burners", JsonValue::Array(computed_rows)),
        (
            "uncomputed_combustion_fixtures",
            JsonValue::Array(uncomputed_rows),
        ),
    ]);

    if let JsonValue::Object(m) = report {
        m.insert("burner_emissions".to_owned(), section);
    }
    Ok(true)
}
