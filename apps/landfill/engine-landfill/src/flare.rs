//! Stack geometry and steady operating point at the commanded temperature.

pub use fs_runtime::landfill::flare::*;

#[test]
fn damper_and_dry_oxygen_match_the_original_browser_flare() {
    let stack = Stack {
        inside_diameter_m: 2.63,
        height_m: 10.33,
        damper_m2: 3.2,
        burners: 10,
        burner_diameter_m: 0.25,
    };
    let flare = Flare::new(stack, 0.5, 0.4).unwrap();
    let gas = flare.hold(0.3, 1144.0).unwrap();
    for (actual, expected) in [
        (gas.kelvin, 1144.0),
        (gas.opening, 0.175_219_73),
        (gas.air_ratio, 2.833_348_97),
        (gas.megawatts, 5.089_696_13),
        (gas.flame_m, 2.451_691_46),
        (gas.speed_m_s, 3.176_127_85),
        (gas.seconds, 3.252_387_97),
        (gas.oxygen, 0.135_869_98),
    ] {
        assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
    }
}
