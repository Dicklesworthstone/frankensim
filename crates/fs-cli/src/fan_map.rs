//! Query an ASHRAE 205 RS0003 JSON performance map, with SI units in both directions.
//! The card owner checks grid shape, ordering and the interpolation domain.

use std::ffi::OsString;

use fs_matdb::Provenance;
use fs_matdb::performance::fan::{FanControl, FanMap, FanSetting};

use crate::cli_output::{
    CommandOutput, Diagnostic, OutputMode, escape_text, exit, push_json_string, refusal,
};
use crate::json_read::JsonValue as Json;
use crate::rs205::{self, numbers};

pub(crate) const USAGE: &str = "frankensim [--json] fan-map <RS0003.json> --pressure-pa <Pa> (--flow-m3-s <standard-m3/s> | --speed-number <integer>) --license <source-license>";

fn load(root: &Json, source: Provenance) -> Result<FanMap, String> {
    rs205::check_schema(root, "RS0003")?;
    let map = root
        .path(&["performance", "performance_map"])
        .ok_or("missing performance.performance_map")?;
    let grid = map.get("grid_variables").ok_or("missing grid_variables")?;
    let lookup = map
        .get("lookup_variables")
        .ok_or("missing lookup_variables")?;
    let flow = "standard_air_volumetric_flow_rate";
    let (control, columns) = match root
        .path(&["performance", "operation_speed_control_type"])
        .and_then(Json::as_str)
    {
        Some("CONTINUOUS") => (
            FanControl::Continuous {
                flow_m3_s: numbers(grid, flow)?,
            },
            3,
        ),
        Some("DISCRETE") => (
            FanControl::Discrete {
                numbers: rs205::stages(grid, "speed_number")?,
                flow_m3_s: numbers(lookup, flow)?,
            },
            4,
        ),
        _ => return Err("expected CONTINUOUS or DISCRETE operation_speed_control_type".into()),
    };
    if grid.as_object().map(<[_]>::len) != Some(2)
        || lookup.as_object().map(<[_]>::len) != Some(columns)
    {
        return Err("fan grid or lookup columns do not match the control type".into());
    }
    FanMap::from_rs0003(
        control,
        numbers(grid, "static_pressure_difference")?,
        numbers(lookup, "shaft_power")?,
        numbers(lookup, "impeller_rotational_speed")?,
        &rs205::states(lookup)?,
        source,
    )
    .map_err(|e| e.to_string())
}

pub(crate) fn run(args: &[OsString], mode: OutputMode) -> CommandOutput {
    let fail = |exit_code, message: &str| {
        refusal(
            mode,
            exit_code,
            &Diagnostic::new("fan-map", "cli-fan-map", message, USAGE),
            None,
        )
    };
    if matches!(args, [help] if help == "--help" || help == "-h") {
        let help = format!(
            "{USAGE}\n\nQuery a NORMAL-operation RS0003 v2.0.0 fan table at a supplied static pressure. Use standard flow for continuous control or an exact speed number for discrete control. The result gives mechanical shaft power and impeller speed. It does not determine stability, installed duty or electrical input.\n"
        );
        let stdout = match mode {
            OutputMode::Text => help,
            OutputMode::Json => {
                let mut out = String::from(
                    r#"{"schema":"frankensim.fan-map.v1","command":"fan-map","status":"ok","help":"#,
                );
                push_json_string(&mut out, &help);
                out.push_str("}\n");
                out
            }
        };
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout,
            stderr: String::new(),
        };
    }
    let [
        file,
        p_flag,
        pressure,
        control,
        value,
        license_flag,
        license,
    ] = args
    else {
        return fail(exit::USAGE, USAGE);
    };
    let number = |s: &OsString| s.to_str()?.parse::<f64>().ok().filter(|v| v.is_finite());
    let (Some(pa), Some(license)) = (number(pressure), license.to_str().map(str::trim)) else {
        return fail(
            exit::USAGE,
            "expected finite static pressure and a UTF-8 license",
        );
    };
    if p_flag != "--pressure-pa" || license_flag != "--license" || license.is_empty() {
        return fail(exit::USAGE, USAGE);
    }
    let setting = match control.to_str() {
        Some("--flow-m3-s") => number(value).map(FanSetting::Flow),
        Some("--speed-number") => value
            .to_str()
            .and_then(|v| v.parse().ok())
            .map(FanSetting::Speed),
        _ => None,
    };
    let Some(setting) = setting else {
        return fail(
            exit::USAGE,
            "expected a finite standard flow or integer speed number",
        );
    };
    let (root, hash) = match rs205::read(file) {
        Ok(v) => v,
        Err(e) => return fail(exit::INPUT, &e),
    };
    let source = Provenance {
        source: format!(
            "ASHRAE 205 RS0003 {}#/performance/performance_map",
            hash.to_hex()
        ),
        license: license.into(),
        artifact: Some(hash),
    };
    let result =
        load(&root, source).and_then(|map| map.evaluate(setting, pa).map_err(|e| e.to_string()));
    let data = match result {
        Ok(data) => data,
        Err(e) => return fail(exit::REFUSED, &e),
    };
    let disclaimer = match rs205::disclaimer(&root) {
        Ok(v) => v,
        Err(e) => return fail(exit::REFUSED, &e),
    };
    let speed = match setting {
        FanSetting::Speed(n) => n.to_string(),
        FanSetting::Flow(_) => "null".into(),
    };
    let (q, w, r, hash) = (
        data.flow_m3_s,
        data.shaft_power_w,
        data.impeller_rev_s,
        hash.to_hex(),
    );
    let stdout = match mode {
        OutputMode::Text => format!(
            "RS0003 normal-operation table estimate\nStatic pressure {pa} Pa\nStandard flow {q} m³/s\nShaft power {w} W\nImpeller speed {r} rev/s\nSource BLAKE3 {hash}\nUser-supplied license {}\n{}\n",
            escape_text(license),
            escape_text(disclaimer)
        ),
        OutputMode::Json => {
            let mut out = format!(
                "{{\"schema\":\"frankensim.fan-map.v1\",\"command\":\"fan-map\",\"status\":\"ok\",\"basis\":\"table_estimate\",\"source_blake3\":\"{hash}\",\"speed_number\":{speed},\"static_pressure_pa\":{pa},\"standard_flow_m3_s\":{q},\"shaft_power_w\":{w},\"impeller_rev_s\":{r},\"disclaimer\":"
            );
            push_json_string(&mut out, disclaimer);
            out.push_str(",\"user_supplied_license\":");
            push_json_string(&mut out, license);
            out.push_str("}\n");
            out
        }
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g0_json_help_is_machine_readable() {
        let output = run(&["--help".into()], OutputMode::Json);
        assert_eq!(output.exit_code, exit::SUCCESS);
        let doc = Json::parse(&output.stdout).unwrap();
        assert!(doc.get("help").unwrap().as_str().unwrap().contains(USAGE));
    }

    #[test]
    fn g0_discrete_map_uses_schema_order_and_operation_control() {
        // Deliberately give pressure first and a different installation control.
        let text = r#"{
            "metadata":{"schema":"RS0003","schema_version":"2.0.0","data_model":"ASHRAE_205"},
            "performance":{"operation_speed_control_type":"DISCRETE",
              "installation_speed_control_type":"FIXED",
              "performance_map":{
                "grid_variables":{"static_pressure_difference":[0,100],"speed_number":[1,3]},
                "lookup_variables":{"shaft_power":[80,130,400,900],
                  "standard_air_volumetric_flow_rate":[1,0.5,4,3],
                  "impeller_rotational_speed":[5,6,15,16],
                  "operation_state":["NORMAL","NORMAL","NORMAL","NORMAL"]}
              }}
        }"#;
        let read = |s: &str| {
            load(
                &Json::parse(s).unwrap(),
                Provenance {
                    source: "synthetic discrete fan".into(),
                    license: "MIT".into(),
                    artifact: None,
                },
            )
        };
        let sample = read(text)
            .unwrap()
            .evaluate(FanSetting::Speed(3), 0.0)
            .unwrap();
        assert_eq!(sample.flow_m3_s, 4.0);
        assert_eq!(sample.shaft_power_w, 400.0);
        assert_eq!(sample.impeller_rev_s, 15.0);
        for (original, invalid) in [
            ("RS0003", "RS0001"),
            ("2.0.0", "3.0.0"),
            ("[1,3]", "[1,1.5]"),
            ("[0,100]", "[-1,100]"),
            ("NORMAL", "STANDBY"),
            ("DISCRETE", "CONTINUOUS"),
            ("shaft_power", "motor_power"),
        ] {
            assert!(
                read(&text.replacen(original, invalid, 1)).is_err(),
                "{invalid}"
            );
        }
    }
}
