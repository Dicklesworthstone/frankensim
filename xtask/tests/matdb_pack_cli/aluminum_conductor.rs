//! MP-02 (FE bead B-W0-MP-02): EC-H19 aluminum resistivity, specific heat
//! capacity and density over one span, 0..100 C, driving the `system` verb.
//! The revised NBS Handbook 109 card admits the handbook's stated 0..100 C and
//! reproduces its printed EC-H19 wire resistances there. The composed card
//! carries the same resistivity, the handbook's 20 C density held constant as
//! the handbook holds it, and NASA TP-3287's crystal heat capacity; the wire
//! heater scene of `copper_conductor.rs` runs on it. The building-wire card
//! takes an AA 8176 conductivity from US Re. 28,419 and its temperature
//! coefficient from between the handbook's two EC columns, and runs the same
//! scene. Source transport and consumer wiring only: not a 1350 or AA 8030
//! card, a specification limit, wire, cable, ampacity or short-circuit model.

use super::common_material_acquisition::{close, compile, point};
use super::copper_conductor::{
    AREA_M2, DENSITY, HEAT_CAPACITY, LENGTH_M, RESISTIVITY, STEP_S, T20_K, Table, Wire, check_span,
    compile_card, curve, heat_wire, linear,
};
use super::fixture_dir;
use fs_matdb::SelectionPolicy;

const EC_H19: &str = "aluminum-ec-h19-nbs-hb109";
const COMPOSED: &str = "aluminum-ec-h19-conductor-hb109-tp3287";
const CRYSTAL: &str = "aluminum-solid-nasa-tp3287";

/// NBS Handbook 109 Table 1 p.5, EC-H19: the printed volume resistivities
/// [C, ohm mm2/m]; rho20 and a20 of the handbook's volume-resistivity
/// equation (printed p.2); the density at 20 C. The handbook gives its values
/// over 0 to 100 C (Abstract).
const PRINTED_RHO: [(f64, f64); 5] = [
    (0.0, 0.025_986),
    (15.0, 0.027_695),
    (20.0, 0.028_264),
    (25.0, 0.028_834),
    (30.0, 0.029_403),
];
const RHO_20_OHM_MM2_M: f64 = 0.028_264;
const ALPHA_20_PER_K: f64 = 0.004_03;
const DENSITY_20_KG_M3: f64 = 2703.0;
const SPAN_K: (f64, f64) = (273.15, 373.15);
/// Table 19, EC-H19 solid wire in ohms per kilometer at 0, 20, 25, 50, 75 and
/// 100 C, for the three sizes whose areas are exact in circular mils: 500 and
/// 250 kcmil and 4/0 AWG (211,600 cmil).
const TABLE_19_C: [f64; 6] = [0.0, 20.0, 25.0, 50.0, 75.0, 100.0];
const TABLE_19: [(f64, [f64; 6]); 3] = [
    (500_000.0, [0.1026, 0.1116, 0.1138, 0.1250, 0.1363, 0.1475]),
    (250_000.0, [0.2051, 0.2231, 0.2276, 0.2501, 0.2726, 0.2951]),
    (211_600.0, [0.2424, 0.2636, 0.2689, 0.2955, 0.3220, 0.3486]),
];
/// NASA TP-3287/REV1 Table III.2 crystal rows [K, J/(mol K)] and molar mass.
const TP3287_CP: [(f64, f64); 4] = [
    (200.0, 21.340),
    (298.15, 24.200),
    (300.0, 24.234),
    (400.0, 25.735),
];
const MOLAR_MASS_KG_MOL: f64 = 0.026_981_539;

/// 0.30 V on the composed card: the quadrature of its tables ends at
/// 361.17 K (88.0 C) after 60 s.
pub(super) const ALUMINUM: Wire = Wire {
    material: "aluminum",
    span_k: SPAN_K,
    start_k: T20_K,
    step_s: STEP_S,
    step_slack: 0,
    mass_kg: 5.406e-4,
    volts: 0.30,
    oracle_end_k: 361.166_951_044,
};

/// The building-wire card. US Re. 28,419 gives Examples 9, 10 and 11, one
/// alloy annealed three ways, 61.4, 61.2 and 61.5 percent IACS; the card is
/// Example 9. The original patent prints 16.6 percent for Example 8.
pub(super) const ANNEALED_8176: &str = "aluminum-8176-annealed-conductor-re28419-hb109-tp3287";
pub(super) const STATE_8176: [&str; 4] = [
    "aluminum alloy 8176, electrical conductor",
    "solid",
    "annealed",
    "0",
];
const RE28419_IACS_PERCENT: [f64; 3] = [61.4, 61.2, 61.5];
const RE28419_EXAMPLE_8_MISPRINT: f64 = 16.6;
/// NBS Handbook 109 Table 1 p.5, the EC-0 column at 61.8 percent IACS, as
/// [`PRINTED_RHO`] is the EC-H19 column at 61.0 percent.
const PRINTED_RHO_EC_0: [(f64, f64); 5] = [
    (0.0, 0.025_622),
    (15.0, 0.027_329),
    (20.0, 0.027_898),
    (25.0, 0.028_467),
    (30.0, 0.029_036),
];
const ALPHA_20_EC_0_PER_K: f64 = 0.004_08;

/// 0.30 V on the 8176 card. The end was computed before the run by a
/// closed-form integral in rational arithmetic: 361.511510304 K (88.4 C).
pub(super) const ALUMINUM_8176: Wire = Wire {
    material: "aluminum_8176",
    span_k: SPAN_K,
    start_k: T20_K,
    step_s: STEP_S,
    step_slack: 0,
    mass_kg: 5.406e-4,
    volts: 0.30,
    oracle_end_k: 361.511_510_304,
};

/// The handbook's equation rho20 [1 + a20 (T - 20)] in ohm m.
fn equation(kelvin: f64) -> f64 {
    RHO_20_OHM_MM2_M * (1.0 + ALPHA_20_PER_K * (kelvin - T20_K)) * 1e-6
}

/// The revised EC-H19 card: Table 1's five printed entries and the equation's
/// values at 40..100 C, admitted 0..100 C, reproducing Table 19's printed
/// wire resistances to their four significant figures.
fn check_hb109() -> Table {
    let (pack, _) = compile(EC_H19);
    let rho = curve(pack.claims(), RESISTIVITY);
    assert_eq!(rho.len(), 12);
    for (&(kelvin, value), &(celsius, printed)) in rho.iter().zip(&PRINTED_RHO) {
        close(kelvin, celsius + 273.15);
        close(value, printed * 1e-6);
        // The largest gap is 5.2e-7 ohm mm2/m, at 15 C.
        assert!(
            (value - equation(kelvin)).abs() <= 5.21e-13,
            "printed {value} is {} ohm m from the equation",
            value - equation(kelvin)
        );
    }
    for &(kelvin, value) in &rho[PRINTED_RHO.len()..] {
        close(value, equation(kelvin));
    }
    let claim = pack.claims().claims_for(RESISTIVITY)[0].1;
    assert_eq!(claim.validity.bound("T"), Some(SPAN_K));
    for (kelvin, admitted) in [
        (SPAN_K.0, true),
        (SPAN_K.1, true),
        (SPAN_K.1 + 1.0, false),
        (SPAN_K.0 - 1.0, false),
    ] {
        let answer = pack.claims().query_typed(
            &claim.key,
            &point(claim, &[("T", kelvin)]),
            SelectionPolicy::SingleClaimOnly,
        );
        assert_eq!(answer.is_ok(), admitted, "EC-H19 resistivity at {kelvin} K");
    }
    let mm2_per_cmil = std::f64::consts::FRAC_PI_4 * 0.0254 * 0.0254;
    for (cmil, printed_row) in TABLE_19 {
        let area_m2 = cmil * mm2_per_cmil * 1e-6;
        for (celsius, printed) in TABLE_19_C.into_iter().zip(printed_row) {
            let ohm_per_km = linear(&rho, celsius + 273.15) / area_m2 * 1000.0;
            let half_unit = 0.5 * 10_f64.powf(printed.log10().floor() - 3.0);
            assert!(
                (ohm_per_km - printed).abs() <= half_unit,
                "{cmil} cmil at {celsius} C: {ohm_per_km} ohm/km, Table 19 prints {printed}"
            );
        }
    }
    rho
}

/// A composed card, compiled by the xtask binary as a named material state: its
/// resistivity and heat capacity. The density is HB109's and the heat capacity
/// TP-3287's, and the card answers on the common span.
fn composed_card(
    directory: &std::path::Path,
    wire: &Wire,
    slug: &str,
    state: [&str; 4],
) -> (Table, Table) {
    let card = compile_card(directory, wire, slug, state);
    let claims = card.card().claims();
    let rho = curve(claims, RESISTIVITY);
    assert_eq!(
        curve(claims, DENSITY),
        vec![(SPAN_K.0, DENSITY_20_KG_M3), (SPAN_K.1, DENSITY_20_KG_M3)],
        "the handbook's 20 C density, held over its range"
    );
    let cp = curve(claims, HEAT_CAPACITY);
    let (crystal, _) = compile(CRYSTAL);
    let crystal_cp = curve(crystal.claims(), "specific-heat-capacity");
    assert_eq!(cp.len(), TP3287_CP.len());
    for (&(kelvin, value), &(row_kelvin, molar)) in cp.iter().zip(&TP3287_CP) {
        assert_eq!(kelvin.to_bits(), row_kelvin.to_bits(), "{kelvin} K");
        close(value, molar / MOLAR_MASS_KG_MOL);
        assert!(
            crystal_cp.contains(&(kelvin, value)),
            "{kelvin} K differs from {CRYSTAL}"
        );
    }
    check_span(claims, SPAN_K);
    (rho, cp)
}

#[test]
fn g1_g3_aluminum_card_heats_a_system_wire_to_its_own_quadrature() {
    let directory = fixture_dir();
    let (rho, cp) = composed_card(
        &directory,
        &ALUMINUM,
        COMPOSED,
        ["aluminum, EC-H19 electrical conductor", "solid", "H19", "0"],
    );
    assert_eq!(
        rho,
        check_hb109(),
        "the composed resistivity is the HB109 card's"
    );
    close(DENSITY_20_KG_M3 * LENGTH_M * AREA_M2, ALUMINUM.mass_kg);
    heat_wire(&ALUMINUM, &directory, &rho, &cp);
}

/// Resistivity at 20 C [ohm mm2/m] of a conductivity in percent IACS, whose
/// 100 percent is 1/58 ohm mm2/m.
fn rho_20_of_iacs(percent: f64) -> f64 {
    1.0 / 58.0 / (percent / 100.0)
}

/// Whether a resistivity line lies between Handbook 109's EC-0 and EC-H19
/// columns at each temperature the handbook prints, and at least one printed
/// digit away from both: a column's own line differs from it by the rounding.
fn between_the_handbook_columns(rho_20: f64, alpha_20: f64) -> bool {
    PRINTED_RHO_EC_0
        .iter()
        .zip(&PRINTED_RHO)
        .all(|(&(celsius, low), &(_, high))| {
            let value = rho_20 * (1.0 + alpha_20 * (celsius - 20.0));
            low + 1e-6 < value && value < high - 1e-6
        })
}

/// The 8176 card's resistivity, rebuilt from its two sources.
fn check_8176_rho(rho: &[(f64, f64)]) {
    let rho_20 = (rho_20_of_iacs(RE28419_IACS_PERCENT[0]) * 1e6).round() / 1e6;
    close(rho_20, 0.028_080);
    let alpha_20 = 0.5 * (ALPHA_20_EC_0_PER_K + ALPHA_20_PER_K);
    let celsius = [
        0.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0,
    ];
    assert_eq!(rho.len(), celsius.len());
    for (&(kelvin, value), celsius) in rho.iter().zip(celsius) {
        close(kelvin, celsius + 273.15);
        close(value, rho_20 * (1.0 + alpha_20 * (celsius - 20.0)) * 1e-6);
    }
    assert!(between_the_handbook_columns(rho_20, alpha_20));
    for (percent, alpha) in [
        (RE28419_EXAMPLE_8_MISPRINT, alpha_20),
        (61.0, ALPHA_20_PER_K),
        (61.8, ALPHA_20_EC_0_PER_K),
        (RE28419_IACS_PERCENT[0], 2.0 * alpha_20),
    ] {
        assert!(
            !between_the_handbook_columns(rho_20_of_iacs(percent), alpha),
            "{percent} percent IACS with {alpha} per C passes for the 8176 card"
        );
    }
    for percent in RE28419_IACS_PERCENT {
        let spread = rho_20_of_iacs(percent) / rho_20 - 1.0;
        assert!(
            (-0.001_7..=0.003_4).contains(&spread),
            "{percent} percent IACS is {spread} from the card"
        );
    }
}

#[test]
fn g1_g3_building_wire_card_heats_a_system_wire_to_its_own_quadrature() {
    let directory = fixture_dir();
    let (rho, cp) = composed_card(&directory, &ALUMINUM_8176, ANNEALED_8176, STATE_8176);
    check_8176_rho(&rho);
    close(DENSITY_20_KG_M3 * LENGTH_M * AREA_M2, ALUMINUM_8176.mass_kg);
    heat_wire(&ALUMINUM_8176, &directory, &rho, &cp);
}
