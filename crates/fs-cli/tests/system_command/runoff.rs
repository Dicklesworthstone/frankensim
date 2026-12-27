//! Rain, a local supply and a drain on an initially dry nine-cell roof.
use super::{checkpoints, element, example, run_binary, scratch, value};

#[test]
fn runoff_replays_the_storm_and_accounts_for_all_water() {
    let scene = example("runoff.json");
    let (code, json, err) = run_binary(&["--json", "system", &scene]);
    assert_eq!(code, 0, "{err}");
    assert!(json.contains("No evaporation"), "{json}");
    let final_value = |key| value(&json, &element("roof"), key);
    let remaining = final_value("volume_m3");
    let trapped = final_value("below_spill_m3");
    let rates: Vec<_> = json
        .match_indices("\"roof.outlet_m3_s\":")
        .map(|(i, _)| value(&json[i..], "", "roof.outlet_m3_s"))
        .collect();
    // Each 1/8 s sample records the drain's mean rate on that interval.
    // The two independent supplies cut out at t = 5 and t = 3 s.
    assert_eq!(rates.len(), 81);
    assert_eq!(rates[0], 0.0, "dry initial state before the first step");
    let drained = rates[1..].iter().sum::<f64>() * 0.125;
    let supplied = (0.45 * 5.0 + 0.5 * 3.0) / 1000.0;
    eprintln!("runoff: {supplied} m³ supplied, {remaining} m³ left, {drained} m³ drained");
    assert!(drained > 0.0 && (remaining + drained - supplied).abs() < 5e-15);
    assert!((trapped - 0.001).abs() < 1e-14);
    assert!(final_value("drain.depth_m") > 0.001);
    assert!(final_value("corner.speed_m_s") > 0.0);
    let text = std::fs::read_to_string(scene).unwrap();
    let path = scratch("roof.json", &text);
    checkpoints::checkpoint_continuation_at(&path, &text, 2.5);
}
