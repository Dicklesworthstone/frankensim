//! G1/G3: `engine_cylinder` scenes. A cylinder on a scene's own flywheel does
//! what fs-system's engine does; short and constant-pressure burns give the
//! Otto and diesel efficiencies; the fuel's heat is all accounted for; the
//! speed follows from the load; the second model agrees where the two should;
//! the emission model burns the declared heat and a later spark makes less NO.

use std::f64::consts::{PI, TAU};

use fs_system::mechanisms::four_stroke::{OttoEngineCard, OttoFourStrokeSystem};

use super::{example, run_binary, scene_context, scratch, value};

const EXAMPLE: &str = "engine_one_cylinder.json";
const EMISSIONS: &str = "engine_methane_emissions.json";

fn run(text: &str) -> fs_cli::SystemScene {
    let mut scene = fs_cli::SystemScene::from_text(text, "engine.json").unwrap();
    scene_context(|cx, _| scene.run(cx).unwrap());
    let residual_j = scene.ledger().energy_residual_j();
    assert!(residual_j.abs() < 1e-6, "ledger residual {residual_j} J");
    scene
}

fn probe(scene: &fs_cli::SystemScene, path: &str) -> f64 {
    scene
        .probe(path)
        .unwrap()
        .unwrap_or_else(|| panic!("{path} is null"))
}

/// The heat routes and the fuel of the cylinder `name`.
fn supplies(name: &str) -> String {
    format!(
        r#"{{"prescribe": "{name}.fuel_scale", "value": 1}},
    {{"route": "{name}.combustion_heat", "rest": {{"sink": "fuel-{name}", "temperature_k": 3400}},
      "temperature": {{"fixed_k": 3400}}}},
    {{"route": "{name}.exhaust_heat", "rest": {{"sink": "exhaust-{name}", "temperature_k": 293.15}},
      "temperature": {{"fixed_k": 293.15}}}}"#
    )
}

/// One cylinder of 1 L, 100 mm bore, turned at 100 rad/s for its first cycle.
fn turned(cylinder: &str) -> String {
    format!(
        r#"{{"schema": "frankensim.system.v0", "duration_s": 0.0975, "step_s": 2.5e-5,
  "elements": {{"c": {{"kind": "engine_cylinder", "bore_m": 0.1, "stroke_m": 0.13,
    "connecting_rod_m": 0.24, {cylinder}}}}},
  "connections": [{{"prescribe": "c.crank", "angular_velocity_rad_s": 100}}, {}]}}"#,
        supplies("c")
    )
}

/// One or two cylinders of the 1877 card on a flywheel with a viscous bearing.
fn on_a_flywheel(
    cylinders: &[(&str, &str)],
    damping: f64,
    start_rad_s: f64,
    duration_s: f64,
) -> String {
    let card = r#""kind": "engine_cylinder", "bore_m": 0.1, "stroke_m": 0.13,
    "connecting_rod_m": 0.24, "compression_ratio": 5, "gamma": 1.4,
    "fuel_energy_per_cycle_j": 420, "burn_start_rad": -0.08, "burn_duration_rad": 0.36,
    "wall_conductance_w_k": 2.5, "exhaust_conductance_w_k": 45"#;
    let elements: String = cylinders
        .iter()
        .map(|(name, extra)| format!("\"{name}\": {{{card}{extra}}},\n    "))
        .collect();
    let cranks: String = cylinders
        .iter()
        .map(|(name, _)| format!("\"{name}.crank\", "))
        .collect();
    let connections: String = cylinders
        .iter()
        .map(|(name, _)| format!(",\n    {}", supplies(name)))
        .collect();
    format!(
        r#"{{"schema": "frankensim.system.v0", "duration_s": {duration_s}, "step_s": 5e-4,
  "sample_every_s": 1e-2,
  "elements": {{{elements}"wheel": {{"kind": "inertia", "inertia_kg_m2": 1.8,
      "angular_velocity_rad_s": {start_rad_s}}},
    "bearing": {{"kind": "rotary_damper", "damping_n_m_s_rad": {damping}}}}},
  "connections": [
    {{"join": ["wheel.p", {cranks}"bearing.a"]}},
    {{"prescribe": "bearing.b", "angular_velocity_rad_s": 0}},
    {{"route": "bearing.heat", "rest": {{"sink": "bearing", "temperature_k": 293.15}},
      "temperature": {{"fixed_k": 293.15}}}}{connections}]}}"#
    )
}

#[test]
fn a_cylinder_on_a_scene_flywheel_does_what_the_engine_system_does() {
    let mut card = OttoEngineCard::nominal_1877_four_stroke();
    card.prony_brake_torque_nm = 0.0;
    let mut engine = OttoFourStrokeSystem::new(card).unwrap();
    // From 180 rpm two cycles take about 1.1 s. The end stands in the middle of the third.
    let duration_s = 1.3;
    engine.advance(duration_s, 5.0e-4).unwrap();
    let reference = engine.snapshot();
    let scene = run(&on_a_flywheel(
        &[("c", "")],
        card.bearing_viscous_nm_s_per_rad,
        card.initial_rpm * TAU / 60.0,
        duration_s,
    ));
    assert_eq!(reference.completed_cycles, 2);
    for (path, expected) in [
        ("wheel.angular_velocity_rad_s", reference.omega_rad_s),
        ("c.crank_angle_rad", reference.crank_angle_rad),
        ("c.temperature_k", reference.cylinder_temp_k),
        ("c.pressure_pa", reference.cylinder_pressure_pa),
        ("c.last_cycle_work_j", reference.last_cycle_work_j),
        (
            "c.last_cycle_efficiency",
            reference.emergent_thermal_efficiency,
        ),
    ] {
        let computed = probe(&scene, path);
        assert!(
            (computed - expected).abs() <= 1e-6 * expected.abs(),
            "{path}: {computed}, the engine system has {expected}"
        );
    }
}

#[test]
fn a_short_burn_at_top_dead_centre_gives_the_otto_efficiency() {
    for ratio in [6.0_f64, 10.0] {
        let otto = 1.0 - ratio.powf(-0.4);
        let error = |duration: f64| {
            let scene = run(&turned(&format!(
                r#""compression_ratio": {ratio}, "gamma": 1.4, "fuel_energy_per_cycle_j": 900,
                "burn_start_rad": {}, "burn_duration_rad": {duration}"#,
                -0.5 * duration
            )));
            assert!((probe(&scene, "c.ideal_efficiency") - otto).abs() < 1e-12);
            assert!((probe(&scene, "c.last_cycle_fuel_heat_j") - 900.0).abs() < 1e-9);
            otto - probe(&scene, "c.last_cycle_efficiency")
        };
        let (long, short) = (error(0.6), error(0.05));
        eprintln!("ratio {ratio}: efficiency lost {long} at 0.6 rad, {short} at 0.05 rad");
        assert!(short.abs() < 5e-4 && long > 10.0 * short.abs());
    }
}

#[test]
fn a_constant_pressure_burn_gives_the_diesel_efficiency() {
    // The cutoff ratio c from the heat, c - 1 = Q / (m cp T2), and
    // 1 - r^(1 - k) (c^k - 1) / (k (c - 1)).
    let (ratio, k, fuel_j) = (18.0_f64, 1.4_f64, 1000.0);
    let volume_m3 = 0.25 * PI * 0.1 * 0.1 * 0.13 * ratio / (ratio - 1.0);
    let mass_kg = 101_325.0 * volume_m3 / (287.058 * 293.15);
    let cp = 287.058 * k / (k - 1.0);
    let c = 1.0 + fuel_j / (mass_kg * cp * 293.15 * ratio.powf(k - 1.0));
    let diesel = 1.0 - ratio.powf(1.0 - k) * (c.powf(k) - 1.0) / (k * (c - 1.0));
    let scene = run(&turned(&format!(
        r#""compression_ratio": {ratio}, "gamma": {k}, "fuel_energy_per_cycle_j": {fuel_j},
        "burn": "constant_pressure""#
    )));
    let computed = probe(&scene, "c.last_cycle_efficiency");
    assert!(
        (computed - diesel).abs() < 5e-4,
        "{computed}, formula {diesel}"
    );
    assert!((probe(&scene, "c.ideal_efficiency") - diesel).abs() < 1e-9);
    // No higher than the compression alone reaches.
    let compressed_pa = 101_325.0 * ratio.powf(k);
    let peak_pa = probe(&scene, "c.last_cycle_peak_pressure_pa");
    assert!((peak_pa / compressed_pa - 1.0).abs() < 1e-3, "{peak_pa}");
}

#[test]
fn the_speed_follows_from_the_load_and_the_heat_is_all_accounted_for() {
    // A compression takes more than this wheel holds below about 14 rad/s.
    let settled = |damping: f64| {
        let scene = run(&on_a_flywheel(&[("c", "")], damping, 20.0, 60.0));
        let at = |key: &str| probe(&scene, &format!("c.last_cycle_{key}"));
        let speed = at("speed_rad_s");
        // Every cycle alike: what the fuel gave left as work or as heat, and
        // the bearing took the work.
        let (work_j, fuel_j) = (at("work_j"), at("fuel_heat_j"));
        let kept = fuel_j - work_j - at("wall_heat_j") - at("exhaust_heat_j");
        assert!(kept.abs() < 1e-3 * fuel_j, "{kept} J of {fuel_j} J stayed");
        // The bearing takes the mean square of the speed, which is a little
        // more than the square of its mean.
        let bearing_j = damping * speed * 2.0 * TAU;
        let ratio = work_j / bearing_j;
        assert!((1.0..1.08).contains(&ratio), "{work_j} J, {bearing_j} J");
        speed
    };
    let (light, heavy) = (settled(0.3), settled(0.6));
    eprintln!("settled at {light} and {heavy} rad/s");
    assert!(light > 1.5 * heavy);
}

#[test]
fn cylinders_that_fire_in_turn_drive_a_shaft_more_evenly() {
    let ripple = |second: &str| {
        let scene = on_a_flywheel(&[("a", ""), ("b", second)], 0.6, 45.0, 20.0);
        let path = scratch("two_cylinders.json", &scene);
        let (code, json, stderr) = run_binary(&["--json", "system", path.to_str().unwrap()]);
        assert_eq!(code, 0, "{stderr}");
        // The speeds of the last second of samples.
        let speeds: Vec<f64> = json
            .split("\"wheel.angular_velocity_rad_s\":")
            .skip(1)
            .map(|tail| {
                let end = tail.find([',', '}']).unwrap();
                tail[..end].parse().unwrap()
            })
            .collect();
        assert!(speeds.len() > 1900, "{} samples", speeds.len());
        let last = &speeds[speeds.len() - 100..];
        let most = last.iter().copied().fold(f64::MIN, f64::max);
        most - last.iter().copied().fold(f64::MAX, f64::min)
    };
    let together = ripple("");
    let in_turn = ripple(&format!(", \"start_crank_angle_rad\": {}", 3.0 * PI));
    eprintln!("speed varies by {together} rad/s together, {in_turn} rad/s in turn");
    assert!(in_turn < 0.7 * together);
}

#[test]
fn the_second_model_agrees_without_losses_and_accounts_for_them() {
    let scene = |closed_cycle: &str| {
        run(&turned(&format!(
            r#""compression_ratio": 9, "gamma": 1.35, "fuel_energy_per_cycle_j": 1200,
            "burn_start_rad": -0.25, "burn_duration_rad": 0.8,
            "closed_cycle": {{"wall_temperature_k": 450, {closed_cycle}}}"#
        )))
    };
    let ideal = scene(r#""woschni_scale": 0"#);
    let first = probe(&ideal, "c.last_cycle_efficiency");
    let second = probe(&ideal, "c.closed_cycle.efficiency");
    // fs-gas steps the pressure, fs-system the logarithm of the volume.
    assert!((first - second).abs() < 1e-4, "{first} and {second}");

    let real = scene(r#""leak_area_m2": 5e-7, "crevice_ratio": 0.02, "friction_pressure_pa": 1e5"#);
    let at = |key: &str| probe(&real, &format!("c.closed_cycle.{key}"));
    assert!(at("efficiency") < second - 0.02, "{}", at("efficiency"));
    for key in ["wall_heat_j", "leak_heat_j", "leak_mass_kg"] {
        assert!(at(key) > 0.0, "{key}: {}", at(key));
    }
    let friction_j = 1e5 * 0.25 * PI * 0.1 * 0.1 * 0.13;
    assert!((at("work_j") - at("shaft_work_j") - friction_j).abs() < 1e-9);
    assert!(at("energy_residual_j") < 1e-6 && at("mass_residual_kg") < 1e-12);
}

/// The turned cylinder with a Wiebe burn of 45 degrees from `burn_start_rad`
/// and `emissions` in its closed cycle.
fn burning_methane(burn_start_rad: f64, fuel_j: f64, emissions: &str) -> String {
    turned(&format!(
        r#""start_crank_angle_rad": 0, "compression_ratio": 10, "gamma": 1.3, "fuel_energy_per_cycle_j": {fuel_j},
        "burn_start_rad": {burn_start_rad}, "burn_duration_rad": 0.785,
        "closed_cycle": {{"wall_temperature_k": 450, "emissions": {emissions}}}"#
    )).replace("0.0975", "0.13") // one full cycle from the start of intake at 100 rad/s
}

#[test]
fn the_emission_model_burns_the_declared_heat_and_a_later_spark_makes_less_no() {
    let methane = r#"{"fuel": "methane", "zones": 4}"#;
    let early = run(&burning_methane(-0.35, 2600.0, methane));
    // The second scene gets the same delivered heat via its fuel-scale
    // signal. Inferring from its nameplate 2.5 kJ would give the wrong phi.
    let late = run(&burning_methane(-0.087, 2500.0, methane).replace(
        r#""c.fuel_scale", "value": 1"#,
        r#""c.fuel_scale", "value": 1.04"#,
    ));
    // The lean mixture whose burn releases 2.6 kJ: the 1.1345 L above the
    // piston at the bottom holds p V / (R T) mol at 101 325 Pa and 293.15 K,
    // 96 % of whose methane at 802.3 kJ/mol burns; at phi, one mol of methane
    // comes with 2 (1 + 79/21) / phi mol of air.
    let volume_m3 = 0.25 * PI * 0.1 * 0.1 * 0.13 * 10.0 / 9.0;
    let burnable_j = 101_325.0 * volume_m3 / (8.314_462_618 * 293.15) * 802.3e3 * 0.96;
    let phi = 2.0 * (1.0 + 79.0 / 21.0) / (burnable_j / 2600.0 - 1.0);
    for scene in [&early, &late] {
        let at = |key: &str| probe(scene, &format!("c.emissions.{key}"));
        assert!(
            (at("fuel_heat_j") - 2600.0).abs() < 1e-6,
            "{}",
            at("fuel_heat_j")
        );
        let computed = at("equivalence_ratio");
        assert!(
            (computed / phi - 1.0).abs() < 2e-3,
            "{computed}, by hand {phi}"
        );
        // Frozen where the exhaust opens, hottest in the zone that burnt
        // first, and every nitrogen atom kept.
        assert!(at("no_ppm") > at("equilibrium_no_ppm"), "{}", at("no_ppm"));
        assert!(at("first_zone_peak_temperature_k") > at("last_zone_peak_temperature_k"));
        assert!(
            at("nitrogen_residual") < 1e-12,
            "{}",
            at("nitrogen_residual")
        );
        assert!((at("nox_ppm") - at("no_ppm") - at("no2_ppm")).abs() < 1e-9 * at("nox_ppm"));
        assert_eq!(at("zones"), 4.0);
    }
    let advanced = probe(&early, "c.emissions.no_ppm");
    let retarded = probe(&late, "c.emissions.no_ppm");
    eprintln!("phi {phi}: NO {advanced} ppm with the spark at -20 deg, {retarded} ppm at -5 deg");
    assert!(retarded < 0.8 * advanced, "{retarded} and {advanced} ppm");

    // The example reports it in words, and says what is left out.
    let (code, words, stderr) = run_binary(&["system", &example(EMISSIONS)]);
    assert_eq!(code, 0, "{stderr}");
    let from = words
        .find("Engine cylinder cylinder:")
        .expect("a paragraph");
    eprintln!("{}", &words[from..]);
    for said in [
        "emissions, from a third model",
        "releases the last cycle’s 1000.0 J in this charge",
        "without the closed cycle's leak and crevices",
        "soot: not computed",
        "emissions: NO and NO2 only",
    ] {
        assert!(words[from..].contains(said), "{said}");
    }
    assert!(!words[from..].contains("emissions: not computed"));

    // Refused when the scene is read, with the reason.
    for (fuel_j, emissions, reason) in [
        (2600.0, r#"{"fuel": "propane"}"#, "refused fuel 'propane'"),
        (
            2600.0,
            r#"{"fuel": "methane", "zone": 4}"#,
            "unsupported field \"zone\"",
        ),
        (
            2600.0,
            r#"{"fuel": "methane", "zones": 1}"#,
            "zones is a whole number",
        ),
        (2600.0, r#"{"zones": 4}"#, "fuel is \"methane\""),
        (
            2600.0,
            r#"{"fuel": "natural_gas"}"#,
            "needs its composition",
        ),
        (
            2600.0,
            r#"{"fuel": "methane", "composition": {"methane": 1}}"#,
            "methane is pure",
        ),
        (
            2600.0,
            r#"{"fuel": "natural_gas", "composition": {"methan": 1}}"#,
            "unsupported field \"methan\"",
        ),
        (
            2600.0,
            r#"{"fuel": "natural_gas", "composition": {"methane": 0.5, "ethane": 0.5}}"#,
            "70 mol% CH4",
        ),
        (900.0, r#"{"fuel": "methane"}"#, "leaner than the 0.55"),
        // phi 1.016 by the formula above.
        (3500.0, r#"{"fuel": "methane"}"#, "oxygen can release"),
    ] {
        let text = burning_methane(-0.35, fuel_j, emissions);
        let refused = fs_cli::SystemScene::from_text(&text, "engine.json")
            .err()
            .unwrap_or_else(|| panic!("{emissions} at {fuel_j} J was admitted"));
        assert!(
            refused.message.contains(reason),
            "{emissions} at {fuel_j} J: {}",
            refused.message
        );
    }
}

#[test]
fn a_higher_compression_ratio_makes_the_example_engine_more_efficient() {
    let text = std::fs::read_to_string(example(EXAMPLE)).unwrap();
    let report = |ratio: &str| {
        let edited = text.replace(
            "\"compression_ratio\": 10",
            &format!("\"compression_ratio\": {ratio}"),
        );
        assert_eq!(edited == text, ratio == "10");
        let path = scratch(EXAMPLE, &edited);
        let (code, json, stderr) = run_binary(&["--json", "system", path.to_str().unwrap()]);
        assert_eq!(code, 0, "{stderr}");
        assert!(json.contains("species: not modelled; emissions: not computed"));
        json
    };
    let (ten, six) = (report("10"), report("6"));
    let read = |json: &str, key: &str| value(json, "\"id\":\"cylinder\"", key);
    for (json, ratio) in [(&ten, 10.0_f64), (&six, 6.0)] {
        // gamma 1.3; 86 mm by 86 mm at 100 kPa and 300 K.
        assert!((read(json, "ideal_efficiency") - (1.0 - ratio.powf(-0.3))).abs() < 1e-12);
        let volume_m3 = 0.25 * PI * 0.086_f64.powi(3) * ratio / (ratio - 1.0);
        let mass_kg = 1e5 * volume_m3 / (287.058 * 300.0);
        assert!((read(json, "gas_mass_kg") / mass_kg - 1.0).abs() < 1e-12);
        assert!(read(json, "last_cycle_efficiency") < read(json, "ideal_efficiency"));
    }
    for key in ["last_cycle_efficiency", "closed_cycle.efficiency"] {
        let (high, low) = (read(&ten, key), read(&six, key));
        eprintln!("{key}: {high} at 10:1, {low} at 6:1");
        assert!(high > low + 0.03, "{key}: {high} and {low}");
    }

    let (code, words, stderr) = run_binary(&["system", &example(EXAMPLE)]);
    assert_eq!(code, 0, "{stderr}");
    let from = words
        .find("Engine cylinder cylinder:")
        .expect("a paragraph");
    eprintln!("{}", &words[from..]);
    assert!(words[from..].contains("% became work"));
}

#[test]
fn nox_compares_burned_zones_at_two_spark_timings_without_driving_the_shaft() {
    let text = std::fs::read_to_string(example("engine_methane_nox.json")).unwrap();
    let early = run(&text);
    let late = run(&text.replace("-20 deg", "-5 deg"));
    // These sparks fall on different steps. Compare the actual reported
    // angles from top dead centre onward without interpolating either run.
    let expansion = |scene: &fs_cli::SystemScene| {
        scene
            .render_json()
            .split(r#""angle_deg":"#)
            .skip(1)
            .map(|field| field.split_once(',').unwrap().0.parse::<f64>().unwrap())
            .filter(|angle| *angle >= 0.0)
            .collect::<Vec<_>>()
    };
    let angles = expansion(&early);
    assert_eq!(angles, expansion(&late));
    assert_eq!(angles.first(), Some(&0.0));
    assert_eq!(angles.last(), Some(&140.0));
    assert!(
        angles
            .windows(2)
            .all(|pair| pair[1] > pair[0] && pair[1] - pair[0] <= 6.0 + 1e-12)
    );
    let get = |scene: &fs_cli::SystemScene, field: &str| probe(scene, &format!("cylinder.{field}"));
    for (scene, spark) in [(&early, -20.0), (&late, -5.0)] {
        let at = |field| get(scene, field);
        assert!((at("last_cycle_speed_rad_s") * 60.0 / TAU - 2500.0).abs() < 1e-7);
        assert!((at("emissions.spark_deg") - spark).abs() < 1e-10);
        for prefix in ["", "one_zone_"] {
            let read = |key| get(scene, &format!("emissions.{prefix}{key}"));
            assert_eq!(read("nox_ppm"), read("no_ppm") + read("no2_ppm"));
        }
        assert!(at("emissions.nitrogen_residual") < 1e-12);
        assert_eq!(at("emissions.equivalence_ratio"), 0.68);
        assert_eq!(at("emissions.egr_mass_fraction"), 0.08);
        assert_eq!(
            at("emissions.charge_temperature_k"),
            at("charge_temperature_k")
        );
        let json = scene.render_json();
        assert!(json.contains(r#""grade":"ungraded","soot":"not computed""#));
        assert!(json.contains(r#""trace":[{"angle_deg":"#));
        assert!(!json.contains("emissions: not computed"));
        assert_eq!(
            value(&json, r#""id":"cylinder""#, "emissions.nox_ppm"),
            at("emissions.nox_ppm")
        );
    }
    assert!(
        get(&early, "emissions.first_zone_peak_temperature_k")
            > get(&early, "emissions.last_zone_peak_temperature_k")
    );
    let no = get(&early, "emissions.no_ppm");
    assert!(no > get(&early, "emissions.one_zone_no_ppm"));
    assert!(no > get(&early, "emissions.equilibrium_no_ppm"));
    assert!(no > get(&late, "emissions.no_ppm"));
    // The lean charge leaves little conversion even at 750 K. At the
    // same monolith temperature, a rich charge falls in the reduction window.
    assert!(get(&early, "emissions.nox_conversion") < 1e-8);
    let rich = run(&text.replace("0.68", "1.05"));
    let inlet = get(&rich, "emissions.nox_ppm");
    let outlet = get(&rich, "emissions.outlet_nox_ppm");
    assert!(inlet > 0.0 && outlet > 0.0 && outlet < 0.1 * inlet);
    assert_eq!(
        outlet,
        inlet * (1.0 - get(&rich, "emissions.nox_conversion"))
    );
    assert_eq!(
        get(&early, "last_cycle_work_j"),
        get(&rich, "last_cycle_work_j")
    );
    assert!(rich.render_json().contains("fitted conversion curve"));
    let plain = run(&text.replace(",\n        \"pt_rh_temperature\": \"750 K\",\n        \"emissions\": {\"fuel\": \"methane\", \"equivalence_ratio\": 0.68, \"egr_mass_fraction\": 0.08}", ""));
    assert!(plain.render_json().contains("emissions: not computed"));
    assert_eq!(
        get(&plain, "last_cycle_work_j"),
        get(&early, "last_cycle_work_j")
    );
}

#[test]
fn nox_refuses_unsupported_fuel_and_partial_or_unfuelled_cycles() {
    let text = std::fs::read_to_string(example("engine_methane_nox.json")).unwrap();
    let read = |source: &str| fs_cli::SystemScene::from_text(source, "engine.json");
    assert!(
        read(&text.replace(
            r#""methane""#,
            r#""natural_gas","composition":{"methane":0.93,"ethane":0.07}"#
        ))
        .is_ok()
    );
    assert!(read(&text.replace("0.68", "1.15")).is_ok());
    assert!(read(&text.replace("750 K", "750 kg")).is_err());
    assert!(read(&text.replace("750 K", "0 K")).is_err());
    let mut cancelled = read(&text).unwrap();
    scene_context(|cx, gate| {
        while !cancelled.is_finished() {
            cancelled.advance(1.0, cx).unwrap();
        }
        gate.request();
        let error = cancelled.run(cx).unwrap_err();
        assert_eq!(error.code, "system-engine-nox");
        assert!(!cancelled.render_json().contains(r#""emissions":{"fuel":"#));
    });
    for (from, to, reason) in [
        ("methane", "diesel", "refused fuel"),
        ("0.68", "0.2", "equivalence_ratio"),
        ("0.08", "0.7", "egr_mass_fraction"),
    ] {
        let error = read(&text.replace(from, to))
            .err()
            .expect("invalid NOx input");
        assert!(error.message.contains(reason), "{}", error.message);
    }
    for source in [
        text.replace("90 ms", "40 ms"),
        text.replace("\"value\": 1", "\"value\": 0"),
    ] {
        let mut scene = read(&source).unwrap();
        scene_context(|cx, _| {
            let error = scene.run(cx).unwrap_err();
            assert_eq!(error.code, "system-engine-nox");
            assert!(
                error.message.contains("complete fuelled cycle"),
                "{}",
                error.message
            );
        });
    }
}

#[test]
fn scenes_that_cannot_mean_an_engine_are_refused_with_the_reason() {
    let good = r#""compression_ratio": 10, "gamma": 1.4, "fuel_energy_per_cycle_j": 900,
        "burn_start_rad": -0.2, "burn_duration_rad": 0.7"#;
    assert!(fs_cli::SystemScene::from_text(&turned(good), "engine.json").is_ok());
    for (old, new, reason) in [
        ("900", "9000", "at most"),
        ("900", "-1", "zero or positive"),
        (
            "-0.2",
            "-3.5",
            "between the closing and the opening of the valves",
        ),
        ("\"gamma\"", "\"gama\"", "unsupported field \"gama\""),
        (
            "\"gamma\"",
            "\"residual_fraction\": 0.1, \"exhaust_conductance_w_k\": 9, \"gamma\"",
            "not both",
        ),
        (
            "\"gamma\"",
            "\"residual_fraction\": 0, \"gamma\"",
            "residual fraction",
        ),
        (
            "\"gamma\"",
            "\"burn\": \"constant_pressure\", \"gamma\"",
            "belongs to a wiebe burn",
        ),
        (
            "\"gamma\"",
            "\"burn\": \"knock\", \"gamma\"",
            "burn is \"wiebe\" or",
        ),
        (
            "\"gamma\"",
            "\"start_crank_angle_rad\": 13, \"gamma\"",
            "one cycle",
        ),
        (
            "\"gamma\"",
            "\"closed_cycle\": {\"wall_temperature_k\": 0}, \"gamma\"",
            "wall_temperature_k must be positive",
        ),
    ] {
        assert!(good.contains(old), "{old}");
        let text = turned(&good.replace(old, new));
        let refused = fs_cli::SystemScene::from_text(&text, "engine.json")
            .err()
            .unwrap_or_else(|| panic!("{new} was admitted"));
        assert!(
            refused.message.contains(reason),
            "{new}: {}",
            refused.message
        );
    }
    let adaptive = turned(good).replace(
        "\"elements\"",
        "\"adaptive\": {\"tolerances\": {}}, \"elements\"",
    );
    let refused = fs_cli::SystemScene::from_text(&adaptive, "engine.json")
        .err()
        .expect("adaptive stepping of an engine");
    assert!(
        refused.message.contains("crank angle"),
        "{}",
        refused.message
    );
}
