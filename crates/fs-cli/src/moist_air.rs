//! Direct SI queries against the same moist-air law used by airflow and wet coils.

use crate::cli_output::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};
use fs_airflow::wet_coil::{CoilParameters, CoilRegime, DryAirMassFlow, LiquidBoundary, WetCoil};
use fs_thermochem::psychrometrics::{
    Mode, Spec, ice_vapor_equilibrium, mix, pressure_at_altitude, state,
};
use std::ffi::OsString;

pub(crate) const USAGE: &str = "frankensim [--json] moist-air --mode <hw|wagner> (--pressure-pa <Pa> | --altitude-m <m>) <pair>\n\
frankensim [--json] moist-air ice --mode iapws95 --temperature-k <173.15..273.16>\n\
frankensim [--json] moist-air mix --mode <hw|wagner> (--pressure-pa <Pa> | --altitude-m <m>) --dry-kg-s <rate> <pair> --dry-kg-s <rate> <pair>\n\
frankensim [--json] moist-air coil --mode <hw|wagner> (--pressure-pa <Pa> | --altitude-m <m>) --dry-kg-s <rate> <pair> --liquid-k <K> --liquid-capacity-w-k <W/K> --air-ua-w-k <W/K> --liquid-ua-w-k <W/K> --fin-efficiency <fraction>\n\
<pair> = --dry-k <K> (--rh <fraction> | --w <kg/kg> | --wet-k <K> | --dew-k <K> | --h-j-kg <J/kg>) | --h-j-kg <J/kg> --w <kg/kg>";

fn pair(first: &str, second: &str) -> Option<Spec> {
    Some(match (first, second) {
        ("--dry-k", "--rh") => Spec::TPhi,
        ("--dry-k", "--w") => Spec::TW,
        ("--dry-k", "--wet-k") => Spec::TTwb,
        ("--dry-k", "--dew-k") => Spec::TTdp,
        ("--dry-k", "--h-j-kg") => Spec::TH,
        ("--h-j-kg", "--w") => Spec::HW,
        ("--w", "--dew-k") => Spec::WTdp,
        ("--h-j-kg", "--wet-k") => Spec::HTwb,
        _ => return None,
    })
}

pub(crate) fn run(args: &[OsString], output: OutputMode) -> CommandOutput {
    let fail = |code, msg: &str| {
        refusal(
            output,
            code,
            &Diagnostic::new("moist-air", "cli-moist-air", msg, USAGE),
            None,
        )
    };
    let ok = |stdout| CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    };
    let mixing = args.first().is_some_and(|a| a == "mix");
    let cooling = args.first().is_some_and(|a| a == "coil");
    let ice = args.first().is_some_and(|a| a == "ice");
    let args = if mixing || cooling || ice {
        &args[1..]
    } else {
        args
    };
    if matches!(args, [help] if help == "--help" || help == "-h") {
        let text = format!(
            "{USAGE}\n\nUse hw for the handbook model or wagner for the doorway convention. Pressure is absolute, altitude uses the standard atmosphere and all mass ratios and specific quantities use dry air as the basis. Use 0.5 for 50% relative humidity. Completely dry air has no dew point.\n\nMix two streams adiabatically at a common pressure. Supply dry-air mass flows in kg/s. The outlet enthalpy covers the gas alone. Liquid and ice leave separately.\n\nFor counterflow cooling, supply the coolant inlet temperature and mass flow times specific heat in W/K. Use operating conductances before fin efficiency. The reported air state is the outlet. Freezing, fog and heating are unsupported.\n\nfrankensim moist-air --mode hw --pressure-pa 101325 --dry-k 298.15 --rh 0.5\nfrankensim moist-air mix --mode hw --altitude-m 0 --dry-kg-s 1 --dry-k 253.15 --rh 1 --dry-kg-s 4 --dry-k 293.15 --rh 1\n"
        );
        return ok(match output {
            OutputMode::Text => text,
            OutputMode::Json => {
                let mut out = String::from(
                    r#"{"schema":"frankensim.moist-air.v1","command":"moist-air","status":"ok","help":"#,
                );
                push_json_string(&mut out, &text);
                out.push_str("}\n");
                out
            }
        });
    }
    let number = |s: &OsString| s.to_str()?.parse::<f64>().ok().filter(|v| v.is_finite());
    if ice {
        let [mode, model, flag, value] = args else {
            return fail(exit::USAGE, "ice needs --mode iapws95 --temperature-k <K>");
        };
        if mode != "--mode" || model != "iapws95" || flag != "--temperature-k" {
            return fail(exit::USAGE, "ice needs --mode iapws95 --temperature-k <K>");
        }
        let Some(t) = number(value) else {
            return fail(exit::USAGE, "expected a finite ice temperature in kelvin");
        };
        let point = match ice_vapor_equilibrium(t) {
            Ok(point) => point,
            Err(e) => return fail(exit::REFUSED, &e.to_string()),
        };
        let p = point.pressure_pa;
        let rho = point.vapor_density_kg_m3;
        let h = point.sublimation_enthalpy_j_kg;
        let slope = point.slope_pa_k;
        let gap = point.gibbs_residual_j_kg;
        return ok(match output {
            OutputMode::Text => format!(
                "Pure ice Ih / vapor equilibrium at {t} K (R10-06, IAPWS-95 dilute vapor extrapolation)\nPressure {p} Pa\nVapor density {rho} kg/m³\nSublimation enthalpy {h} J/kg\nPressure slope {slope} Pa/K\nGibbs residual {gap} J/kg\n"
            ),
            OutputMode::Json => format!(
                "{{\"schema\":\"frankensim.moist-air.ice.v1\",\"command\":\"moist-air\",\"status\":\"ok\",\"mode\":\"iapws95\",\"basis\":\"pure_ice_ih_dilute_vapor_extrapolation\",\"temperature_k\":{t},\"pressure_pa\":{p},\"vapor_density_kg_m3\":{rho},\"sublimation_enthalpy_j_kg\":{h},\"slope_pa_k\":{slope},\"gibbs_residual_j_kg\":{gap}}}\n"
            ),
        });
    }
    let [mode_flag, model, p_flag, pressure, inputs @ ..] = args else {
        return fail(
            exit::USAGE,
            "expected a mode, pressure or altitude and two measurements",
        );
    };
    let (mode, name) = match (mode_flag.to_str(), model.to_str()) {
        (Some("--mode"), Some("hw")) => (Mode::IdealGasHw, "hw"),
        (Some("--mode"), Some("wagner")) => (Mode::IdealGasWagner, "wagner"),
        (Some("--mode"), Some("rp1485")) => (Mode::Rp1485, "rp1485"),
        _ => return fail(exit::USAGE, "expected --mode hw or --mode wagner"),
    };
    let Some(p) = number(pressure) else {
        return fail(exit::USAGE, "expected finite pressure or altitude");
    };
    let p = match p_flag.to_str() {
        Some("--pressure-pa") => p,
        Some("--altitude-m") => {
            let pressure = pressure_at_altitude(p);
            if !pressure.is_finite() {
                return fail(
                    exit::REFUSED,
                    "standard-atmosphere altitude must be in [-5000, 11000] m",
                );
            }
            pressure
        }
        _ => return fail(exit::USAGE, "expected --pressure-pa or --altitude-m"),
    };
    let inlet = |args: &[OsString]| {
        let [first, x, second, y] = args else {
            return Err(fail(exit::USAGE, "expected two measurements per inlet"));
        };
        let (Some(x), Some(y)) = (number(x), number(y)) else {
            return Err(fail(exit::USAGE, "expected finite SI measurements"));
        };
        let (first, second) = (first.to_str().unwrap_or(""), second.to_str().unwrap_or(""));
        let Some((a, b, spec)) = pair(first, second)
            .map(|s| (x, y, s))
            .or_else(|| pair(second, first).map(|s| (y, x, s)))
        else {
            return Err(fail(exit::USAGE, "unsupported measurement pair"));
        };
        state(mode, p, a, b, spec).map_err(|e| fail(exit::REFUSED, &e.to_string()))
    };
    let mut extra = String::new();
    let air = if mixing {
        if inputs.len() != 12 || inputs[0] != "--dry-kg-s" || inputs[6] != "--dry-kg-s" {
            return fail(
                exit::USAGE,
                "expected --dry-kg-s and two measurements for each stream",
            );
        }
        let (Some(ma), Some(mb)) = (number(&inputs[1]), number(&inputs[7])) else {
            return fail(exit::USAGE, "expected finite dry-air mass flows");
        };
        let (a, b) = match (inlet(&inputs[2..6]), inlet(&inputs[8..])) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return e,
        };
        let out = match mix(&a, ma, &b, mb) {
            Ok(v) => v,
            Err(e) => return fail(exit::REFUSED, &e.to_string()),
        };
        let dry = ma + mb;
        let liquid = dry * out.liquid_per_kg_da;
        let ice = dry * out.ice_per_kg_da;
        if !dry.is_finite() || !(liquid + ice).is_finite() {
            return fail(exit::REFUSED, "outlet mass flow exceeds finite range");
        }
        extra = match output {
            OutputMode::Text => {
                format!("Mixed dry air {dry} kg/s\nLiquid drain {liquid} kg/s\nIce {ice} kg/s\n")
            }
            OutputMode::Json => format!(
                ",\"mix\":{{\"dry_air_kg_s\":{dry},\"liquid_kg_s\":{liquid},\"ice_kg_s\":{ice}}}"
            ),
        };
        out.state
    } else if cooling {
        if inputs.len() != 16 || inputs[0] != "--dry-kg-s" {
            return fail(
                exit::USAGE,
                "expected dry-air flow, inlet pair and coil inputs",
            );
        }
        let air = match inlet(&inputs[2..6]) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let read = |i: usize, flag: &str| {
            if inputs[i] == flag {
                number(&inputs[i + 1])
            } else {
                None
            }
        };
        let (Some(dry), Some(t), Some(capacity), Some(ua_air), Some(ua_liquid), Some(fin)) = (
            number(&inputs[1]),
            read(6, "--liquid-k"),
            read(8, "--liquid-capacity-w-k"),
            read(10, "--air-ua-w-k"),
            read(12, "--liquid-ua-w-k"),
            read(14, "--fin-efficiency"),
        ) else {
            return fail(
                exit::USAGE,
                "expected finite coil inputs in the documented order",
            );
        };
        let flow = match DryAirMassFlow::new(dry) {
            Ok(v) => v,
            Err(e) => return fail(exit::REFUSED, &e.to_string()),
        };
        let coil = WetCoil::new(CoilParameters {
            air_side_ua_w_per_k: ua_air,
            liquid_side_ua_w_per_k: ua_liquid,
            fin_efficiency: fin,
        });
        let liquid = LiquidBoundary {
            inlet_temperature_k: t,
            heat_capacity_rate_w_per_k: capacity,
        };
        let out = match coil.evaluate(&air, flow, liquid) {
            Ok(v) => v,
            Err(e) => return fail(exit::REFUSED, &e.to_string()),
        };
        let r = out.transfer;
        let regime = match r.regime {
            CoilRegime::Dry => "dry",
            CoilRegime::PartiallyWet => "partially_wet",
            CoilRegime::FullyWet => "fully_wet",
        };
        let wet = r.wet_area_fraction;
        let drain = r.condensate_kg_per_s;
        let outlet = r.liquid_outlet_temperature_k;
        let gain = r.liquid_heat_gain_w;
        let removed = r.air_enthalpy_removed_w;
        let condensate = r.condensate_enthalpy_flow_w;
        let sensible = r.sensible_cooling_w;
        let latent = r.latent_cooling_w;
        let residual = r.energy_residual_w;
        let steps = r.integration_steps;
        let iterations = r.boundary_iterations;
        extra = match output {
            OutputMode::Text => format!(
                "Counterflow coil ({regime}), wet area fraction {wet}\nDry air {dry} kg/s\nCoolant outlet {outlet} K\nAir enthalpy removed {removed} W\nCoolant gain {gain} W (sensible {sensible} W, latent {latent} W)\nCondensate {drain} kg/s carrying {condensate} W\nEnergy residual {residual} W\n{steps} integration steps, {iterations} boundary iterations\n"
            ),
            OutputMode::Json => format!(
                r#","coil":{{"regime":"{regime}","wet_area_fraction":{wet},"dry_air_kg_s":{dry},"liquid_outlet_k":{outlet},"air_enthalpy_removed_w":{removed},"liquid_heat_gain_w":{gain},"sensible_cooling_w":{sensible},"latent_cooling_w":{latent},"condensate_kg_s":{drain},"condensate_enthalpy_flow_w":{condensate},"energy_residual_w":{residual},"integration_steps":{steps},"boundary_iterations":{iterations}}}"#
            ),
        };
        out.air_outlet
    } else {
        match inlet(inputs) {
            Ok(v) => v,
            Err(e) => return e,
        }
    };
    let wet = match air.wet_bulb() {
        Ok(v) => v,
        Err(e) => return fail(exit::REFUSED, &format!("wet bulb unavailable ({e})")),
    };
    let dew = match air.dew_point() {
        Ok(v) => v,
        Err(e) => {
            return fail(
                exit::REFUSED,
                &format!("dew or frost point unavailable ({e})"),
            );
        }
    };
    let (t, rh, w) = (air.temperature_k, air.relative_humidity, air.humidity_ratio);
    let h = air.enthalpy_j_per_kg_dry_air;
    let v = air.specific_volume_m3_per_kg_dry_air;
    let pv = air.vapor_pressure_pa;
    ok(match output {
        OutputMode::Text => format!(
            "Moist air ({name}) at {p} Pa\nDry bulb {t} K\nWet bulb {wet} K\nDew or frost point {}\nRelative humidity {rh} (fraction)\nVapor pressure {pv} Pa\nHumidity ratio {w} kg/kg dry air\nEnthalpy {h} J/kg dry air\nSpecific volume {v} m³/kg dry air\n{extra}",
            dew.map_or_else(|| "absent (dry air)".into(), |d| format!("{d} K"))
        ),
        OutputMode::Json => format!(
            "{{\"schema\":\"frankensim.moist-air.v1\",\"command\":\"moist-air\",\"status\":\"ok\",\"mode\":\"{name}\",\"pressure_pa\":{p},\"dry_bulb_k\":{t},\"wet_bulb_k\":{wet},\"dew_point_k\":{},\"relative_humidity\":{rh},\"vapor_pressure_pa\":{pv},\"humidity_ratio\":{w},\"enthalpy_j_per_kg_dry_air\":{h},\"specific_volume_m3_per_kg_dry_air\":{v}{extra}}}\n",
            dew.map_or_else(|| "null".into(), |d| d.to_string())
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_read::JsonValue;

    fn query(s: &str) -> CommandOutput {
        run(
            &s.split_whitespace().map(OsString::from).collect::<Vec<_>>(),
            OutputMode::Json,
        )
    }

    #[test]
    fn g1_pure_ice_query_separates_the_pressure_solve_from_air_models() {
        let out = query("ice --mode iapws95 --temperature-k 230");
        assert_eq!(out.exit_code, exit::SUCCESS);
        let doc = JsonValue::parse(&out.stdout).unwrap();
        let p = doc.get("pressure_pa").unwrap().as_f64().unwrap();
        assert!((p - 8.94735).abs() < 0.005);
        assert!(doc.get("humidity_ratio").is_none());
        let hot = query("ice --mode iapws95 --temperature-k 280");
        assert_eq!(hot.exit_code, exit::REFUSED);
        assert!(hot.stdout.is_empty());
        assert_eq!(
            query("ice --mode hw --temperature-k 230").exit_code,
            exit::USAGE
        );
    }

    #[test]
    fn g1_psychrolib_si_state_and_dry_limit() {
        // PsychroLib 2.5.0 SI vector shared with the thermochemistry tests.
        let result = query("--mode hw --altitude-m 0 --rh 0.5 --dry-k 298.15");
        let doc = JsonValue::parse(&result.stdout).unwrap();
        let get = |key| doc.get(key).unwrap().as_f64().unwrap();
        assert_eq!(get("pressure_pa"), 101325.0);
        assert!((get("humidity_ratio") - 0.009881043690749623).abs() < 2e-14);
        assert!((get("enthalpy_j_per_kg_dry_air") - 50321.958802).abs() < 1e-5);
        assert!((get("wet_bulb_k") - 291.039432).abs() < 0.001);
        assert!((get("dew_point_k") - 287.013973).abs() < 1e-5);
        let dry = query("--mode wagner --pressure-pa 90000 --dry-k 300 --w 0");
        assert!(dry.stdout.contains("\"dew_point_k\":null"));
    }

    #[test]
    fn g1_mix_keeps_the_dry_air_basis_and_separates_both_phases() {
        let a = "--dry-kg-s 0.6358061354699409 --dry-k 253.15 --rh 1";
        let b = "--dry-kg-s 0.36419386453005914 --rh 1 --dry-k 293.15";
        let run_mix = |a, b| query(&format!("mix --mode hw --altitude-m 0 {a} {b}"));
        let out = run_mix(a, b);
        assert_eq!(out.exit_code, exit::SUCCESS, "{}", out.stderr);
        assert_eq!(run_mix(b, a).stdout, out.stdout);
        let doc = JsonValue::parse(&out.stdout).unwrap();
        assert_eq!(doc.get("dry_bulb_k").unwrap().as_f64(), Some(273.15));
        let rate = |key| doc.path(&["mix", key]).unwrap().as_f64().unwrap();
        assert_eq!(rate("dry_air_kg_s"), 1.0);
        assert!((rate("liquid_kg_s") - 0.000990575251).abs() < 1e-12);
        assert!((rate("ice_kg_s") - 0.000990575251).abs() < 1e-12);

        let dry = "--dry-kg-s 0 --dry-k 290 --w 0";
        let outlet = run_mix(dry, "--dry-kg-s 2 --w 0 --h-j-kg 10060");
        let doc = JsonValue::parse(&outlet.stdout).unwrap();
        assert_eq!(doc.get("dry_bulb_k").unwrap().as_f64(), Some(283.15));
        assert!(outlet.stdout.contains("\"dew_point_k\":null"));
        assert_eq!(run_mix(dry, dry).exit_code, exit::REFUSED);
        assert_eq!(run_mix(dry, "--dry-kg-s 1").exit_code, exit::USAGE);
        let huge = "--dry-kg-s 1e308 --dry-k 290 --w 0";
        let overflow = run_mix(huge, huge);
        assert_eq!(overflow.exit_code, exit::REFUSED);
        assert!(overflow.stdout.is_empty());
    }

    #[test]
    fn g1_coil_regimes_conserve_water_and_account_for_drain_heat() {
        let args = "coil --mode hw --pressure-pa 101325 --dry-kg-s 1 --dry-k 303.15 --rh 0.5 \
                    --liquid-k 280.15 --liquid-capacity-w-k 4186 --air-ua-w-k 2000 \
                    --liquid-ua-w-k 5000 --fin-efficiency 1";
        for (rh, regime) in [(0.1, "dry"), (0.3, "partially_wet"), (0.5, "fully_wet")] {
            let out = query(&args.replace("0.5", &rh.to_string()));
            assert_eq!(out.exit_code, exit::SUCCESS, "{}", out.stderr);
            let doc = JsonValue::parse(&out.stdout).unwrap();
            let coil = doc.get("coil").unwrap();
            assert_eq!(coil.get("regime").unwrap().as_str(), Some(regime));
            let value = |k| coil.get(k).unwrap().as_f64().unwrap();
            let inlet = state(Mode::IdealGasHw, 101325.0, 303.15, rh, Spec::TPhi).unwrap();
            let w = doc.get("humidity_ratio").unwrap().as_f64().unwrap();
            assert!((inlet.humidity_ratio - w - value("condensate_kg_s")).abs() < 1e-13);
            let removed = value("air_enthalpy_removed_w");
            let gain = 4186.0 * (value("liquid_outlet_k") - 280.15);
            let drain = value("condensate_enthalpy_flow_w");
            assert!((removed - gain - drain).abs() < 1e-5);
            assert!((gain - value("sensible_cooling_w") - value("latent_cooling_w")).abs() < 1e-5);
        }
        let off = query(&args.replace("4186", "0"));
        let doc = JsonValue::parse(&off.stdout).unwrap();
        assert_eq!(doc.get("dry_bulb_k").unwrap().as_f64(), Some(303.15));
        for (bad, code) in [
            (args.replace("280.15", "270"), exit::REFUSED),
            (args.replace("4186", "inf"), exit::USAGE),
            (args.replace("--dry-kg-s 1", "--dry-kg-s -1"), exit::REFUSED),
        ] {
            let out = query(&bad);
            assert_eq!(out.exit_code, code);
            assert!(out.stdout.is_empty());
        }
    }

    #[test]
    fn g0_refuse_singular_pairs_and_unsupported_model_without_a_result() {
        for (args, reason) in [
            (
                "--mode hw --altitude-m 0 --w 0.01 --dew-k 270",
                "both determine",
            ),
            (
                "--mode hw --altitude-m 0 --wet-k 290 --h-j-kg 50000",
                "robustly",
            ),
            ("--mode rp1485 --altitude-m 0 --dry-k 300 --rh 0.5", "UP-30"),
            (
                "--mode hw --altitude-m 12000 --dry-k 300 --rh 0.5",
                "altitude",
            ),
            (
                "--mode hw --pressure-pa 101325 --dry-k 300 --rh 50",
                "saturation",
            ),
        ] {
            let result = query(args);
            assert_eq!(result.exit_code, exit::REFUSED);
            assert!(
                result.stdout.is_empty() && result.stderr.contains(reason),
                "{args}"
            );
        }
    }
}
