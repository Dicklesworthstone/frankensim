//! Read the authored cooling table of an ASHRAE 205 liquid-cooled chiller.

use crate::cli_output::{
    CommandOutput, Diagnostic, OutputMode, escape_text, exit, push_json_string, refusal,
};
use crate::json_read::JsonValue as Json;
use crate::rs205::{self, numbers};
use fs_matdb::Provenance;
use fs_matdb::performance::chiller::{
    ChillerMap, CompressorControl, CoolingInputs, CoolingOutputs,
};
use std::ffi::OsString;

pub(crate) const USAGE: &str = "frankensim [--json] chiller-map <RS0001.json> --evap-flow-m3-s <m3/s> --evap-leaving-k <K> --cond-flow-m3-s <m3/s> --cond-entering-k <K> --sequence <index> --license <source-license>";

fn load(root: &Json, source: Provenance) -> Result<ChillerMap, String> {
    rs205::check_schema(root, "RS0001")?;
    let control = match root
        .path(&["performance", "compressor_speed_control_type"])
        .and_then(Json::as_str)
    {
        Some("DISCRETE") => CompressorControl::Discrete,
        Some("CONTINUOUS") => CompressorControl::Continuous,
        _ => return Err("expected DISCRETE or CONTINUOUS compressor_speed_control_type".into()),
    };
    let map = root
        .path(&["performance", "performance_map_cooling"])
        .ok_or("missing performance.performance_map_cooling")?;
    let grid = map.get("grid_variables").ok_or("missing grid_variables")?;
    let lookup = map
        .get("lookup_variables")
        .ok_or("missing lookup_variables")?;
    if grid.as_object().map(<[_]>::len) != Some(5) || lookup.as_object().map(<[_]>::len) != Some(6)
    {
        return Err("expected five chiller cooling axes and six lookup columns".into());
    }
    ChillerMap::from_rs0001(
        control,
        CoolingInputs {
            evaporator_flow_m3_s: numbers(grid, "evaporator_liquid_volumetric_flow_rate")?,
            evaporator_leaving_k: numbers(grid, "evaporator_liquid_leaving_temperature")?,
            condenser_flow_m3_s: numbers(grid, "condenser_liquid_volumetric_flow_rate")?,
            condenser_entering_k: numbers(grid, "condenser_liquid_entering_temperature")?,
            sequence: rs205::stages(grid, "compressor_sequence_number")?
                .into_iter()
                .map(f64::from)
                .collect(),
        },
        CoolingOutputs {
            input_power_w: numbers(lookup, "input_power")?,
            evaporator_w: numbers(lookup, "net_evaporator_capacity")?,
            condenser_w: numbers(lookup, "net_condenser_capacity")?,
            oil_cooler_w: numbers(lookup, "oil_cooler_heat")?,
            auxiliary_w: numbers(lookup, "auxiliary_heat")?,
        },
        &rs205::states(lookup)?,
        source,
    )
    .map_err(|e| e.to_string())
}

pub(crate) fn run(args: &[OsString], mode: OutputMode) -> CommandOutput {
    let fail = |code, message: &str| {
        refusal(
            mode,
            code,
            &Diagnostic::new("chiller-map", "cli-chiller-map", message, USAGE),
            None,
        )
    };
    let ok = |stdout| CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    };
    if matches!(args, [s] if s == "-h" || s == "--help") {
        let help = format!(
            "{USAGE}\n\nQuery the unscaled RS0001 v2.0.0 cooling table. Use the evaporator outlet and condenser inlet temperatures. A discrete compressor requires an exact listed stage. Continuous control accepts intermediate sequence numbers. All cells must be NORMAL. Standby, cycling and installed performance are outside this query.\n"
        );
        return ok(match mode {
            OutputMode::Text => help,
            OutputMode::Json => {
                let mut out = String::from(
                    r#"{"schema":"frankensim.chiller-map.v1","command":"chiller-map","status":"ok","help":"#,
                );
                push_json_string(&mut out, &help);
                out.push_str("}\n");
                out
            }
        });
    }
    let [
        file,
        ef,
        e,
        et,
        t,
        cf,
        c,
        ct,
        u,
        seq,
        s,
        license_flag,
        license,
    ] = args
    else {
        return fail(exit::USAGE, USAGE);
    };
    let license = license.to_str().unwrap_or("").trim();
    if ef != "--evap-flow-m3-s"
        || et != "--evap-leaving-k"
        || cf != "--cond-flow-m3-s"
        || ct != "--cond-entering-k"
        || seq != "--sequence"
        || license_flag != "--license"
        || license.is_empty()
    {
        return fail(exit::USAGE, USAGE);
    }
    let [Some(e), Some(t), Some(c), Some(u), Some(s)] =
        [e, t, c, u, s].map(|v| v.to_str()?.parse::<f64>().ok().filter(|x| x.is_finite()))
    else {
        return fail(
            exit::USAGE,
            "expected finite SI inputs and a compressor sequence",
        );
    };
    let point = CoolingInputs {
        evaporator_flow_m3_s: e,
        evaporator_leaving_k: t,
        condenser_flow_m3_s: c,
        condenser_entering_k: u,
        sequence: s,
    };
    let (root, hash) = match rs205::read(file) {
        Ok(v) => v,
        Err(e) => return fail(exit::INPUT, &e),
    };
    let disclaimer = match rs205::disclaimer(&root) {
        Ok(v) => v,
        Err(e) => return fail(exit::REFUSED, &e),
    };
    let source = Provenance {
        source: format!(
            "ASHRAE 205 RS0001 {}#/performance/performance_map_cooling",
            hash.to_hex()
        ),
        license: license.into(),
        artifact: Some(hash),
    };
    let data =
        match load(&root, source).and_then(|map| map.evaluate(point).map_err(|e| e.to_string())) {
            Ok(v) => v,
            Err(e) => return fail(exit::REFUSED, &e),
        };
    let CoolingOutputs {
        input_power_w: power,
        evaporator_w: cold,
        condenser_w: hot,
        oil_cooler_w: oil,
        auxiliary_w: aux,
    } = data;
    let hash = hash.to_hex();
    ok(match mode {
        OutputMode::Text => format!(
            "RS0001 unscaled cooling table estimate\nEvaporator {e} m³/s leaving at {t} K\nCondenser {c} m³/s entering at {u} K\nCompressor sequence {s}\nInput power {power} W\nNet evaporator capacity {cold} W\nNet condenser capacity {hot} W\nOil cooler heat {oil} W\nAuxiliary heat {aux} W\nSource BLAKE3 {hash}\nUser-supplied license {}\n{}\n",
            escape_text(license),
            escape_text(disclaimer)
        ),
        OutputMode::Json => {
            let mut out = format!(
                "{{\"schema\":\"frankensim.chiller-map.v1\",\"command\":\"chiller-map\",\"status\":\"ok\",\"basis\":\"unscaled_cooling_table\",\"source_blake3\":\"{hash}\",\"evaporator_flow_m3_s\":{e},\"evaporator_leaving_k\":{t},\"condenser_flow_m3_s\":{c},\"condenser_entering_k\":{u},\"compressor_sequence_number\":{s},\"input_power_w\":{power},\"net_evaporator_capacity_w\":{cold},\"net_condenser_capacity_w\":{hot},\"oil_cooler_heat_w\":{oil},\"auxiliary_heat_w\":{aux},\"disclaimer\":"
            );
            push_json_string(&mut out, disclaimer);
            out.push_str(",\"user_supplied_license\":");
            push_json_string(&mut out, license);
            out.push_str("}\n");
            out
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g0_schema_order_singletons_and_refused_tables() {
        // Deliberately scramble the object keys. Compressor stage varies fastest.
        let table = r#"{
            "metadata":{"data_model":"ASHRAE_205","schema":"RS0001","schema_version":"2.0.0"},
            "performance":{"compressor_speed_control_type":"DISCRETE","performance_map_cooling":{
                "grid_variables":{
                    "compressor_sequence_number":[1,2],
                    "condenser_liquid_entering_temperature":[290,310],
                    "evaporator_liquid_leaving_temperature":[280],
                    "evaporator_liquid_volumetric_flow_rate":[0.04],
                    "condenser_liquid_volumetric_flow_rate":[0.05]},
                "lookup_variables":{
                    "input_power":[10,20,15,25],"net_evaporator_capacity":[40,80,35,75],
                    "net_condenser_capacity":[50,100,50,100],"oil_cooler_heat":[0,0,0,0],
                    "auxiliary_heat":[0,0,0,0],"operation_state":["NORMAL","NORMAL","NORMAL","NORMAL"]}
            }}
        }"#;
        let read = |text: &str| {
            load(
                &Json::parse(text).unwrap(),
                Provenance {
                    source: "analytic cooling table".into(),
                    license: "MIT".into(),
                    artifact: None,
                },
            )
        };
        let map = read(table).unwrap();
        let point = CoolingInputs {
            evaporator_flow_m3_s: 0.04,
            evaporator_leaving_k: 280.0,
            condenser_flow_m3_s: 0.05,
            condenser_entering_k: 300.0,
            sequence: 2.0,
        };
        let output = map.evaluate(point).unwrap();
        assert_eq!(output.input_power_w, 22.5);
        assert_eq!(output.evaporator_w, 77.5);
        assert!(
            map.evaluate(CoolingInputs {
                evaporator_leaving_k: 280.0_f64.next_up(),
                ..point
            })
            .is_err()
        );
        for (from, to) in [
            ("2.0.0", "2.2.2"),
            ("DISCRETE", "AUTO"),
            ("NORMAL", "STANDBY"),
            ("[1,2]", "[1,1.5]"),
            ("[1,2]", "[1,2.00000000000000001]"),
            ("[290,310]", "[310,290]"),
            ("[10,20,15,25]", "[10,20,15]"),
            ("[40,80,35,75]", "[40,80,35,-1]"),
            ("[0.04]", "[0]"),
        ] {
            assert!(read(&table.replacen(from, to, 1)).is_err(), "{to}");
        }
    }
}
