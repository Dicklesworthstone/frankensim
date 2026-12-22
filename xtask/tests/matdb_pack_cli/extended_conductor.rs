//! MPSRC-01 (FE bead B-W1-MPSRC-01): trial copper and aluminum cards from
//! redistributable sources that reach below 10 C and past 250 C. Each card's
//! tables are its sources', are compared with measurements the source did not
//! print, and drive the wire heater scene of `copper_conductor.rs` past
//! 250 C; the copper scene starts at -40 C. NBSIR 84-3007's aluminum equation
//! is rejected here by the report's own ice-point value. Source transport and
//! consumer wiring only: not a conductor grade, cable, ampacity or
//! short-circuit model.

use super::common_material_acquisition::{compile, point};
use super::copper_conductor::{
    AREA_M2, DENSITY, HEAT_CAPACITY, LENGTH_M, RESISTIVITY, T20_K, Table, Wire, compile_card,
    curve, heat_wire, linear,
};
use super::fixture_dir;
use fs_matdb::{ClaimSet, SelectionPolicy};

const COPPER_CARD: &str = "copper-rrr100-conductor-nbsir84-3007";
const ALUMINUM_CARD: &str = "aluminum-kahlbaum-conductor-nbs-c346";
/// -40 C, 250 C and 300 C.
const COLD_K: f64 = 233.15;
const SHORT_CIRCUIT_K: f64 = 523.15;
const COPPER_TOP_K: f64 = 573.15;

/// 0.65 V: the quadrature of the card's tables goes from 233.15 K to
/// 539.99 K (266.8 C) in 60 s.
const COPPER: Wire = Wire {
    material: "copper_rrr100",
    span_k: (COLD_K, COPPER_TOP_K),
    start_k: COLD_K,
    step_s: 0.05,
    step_slack: 1,
    mass_kg: 1.778e-3,
    volts: 0.65,
    oracle_end_k: 539.992_412_492,
};

/// 0.70 V: from 293.15 K to 545.05 K (271.9 C) in 60 s.
const ALUMINUM: Wire = Wire {
    material: "aluminum_kahlbaum",
    span_k: (T20_K, 673.15),
    start_k: T20_K,
    step_s: 0.05,
    step_slack: 1,
    mass_kg: 5.396e-4,
    volts: 0.70,
    oracle_end_k: 545.049_025_477,
};

/// NBSIR 84-3007 eqs. 1.2.3-1.2.6 with a metal's P1..P7 and the sign of P4
/// in the exponent. The residual resistivity `rho0` is in ohm m.
fn hust_lankford(p: [f64; 7], sign: f64, rho0: f64, kelvin: f64) -> f64 {
    let [p1, p2, p3, p4, p5, p6, p7] = p;
    let bend = p1 * p3 * kelvin.powf(sign.mul_add(p4, p2)) * (-(p5 / kelvin).powf(p6)).exp();
    let ideal = p1 * kelvin.powf(p2) / (1.0 + bend);
    rho0 + ideal + p7 * ideal * rho0 / (ideal + rho0)
}

/// Section 2.3 p.22 and section 3.3 p.92.
const COPPER_P: [f64; 7] = [1.171e-17, 4.49, 3.841e10, 1.14, 50.0, 6.428, 0.4531];
const ALUMINUM_P: [f64; 7] = [9.052e-18, 4.551, 5.173e10, 1.26, 40.0, 13.64, 0.7416];
/// 15.53 nohm m / 100 (NIST Monograph 177 p.8-4).
const RHO0_RRR_100: f64 = 1.553e-10;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"xtask/matdb_pack_cli/extended_conductor\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn relative(actual: f64, expected: f64) -> f64 {
    actual / expected - 1.0
}

/// One claim is admitted over exactly `span`, answers at both ends, and
/// refuses 0.5 K outside either.
fn check_support(claims: &ClaimSet, name: &str, span: (f64, f64)) {
    let claim = claims.claims_for(name)[0].1;
    let answers = |kelvin: f64| {
        claims
            .query_typed(
                &claim.key,
                &point(claim, &[("temperature", kelvin)]),
                SelectionPolicy::SingleClaimOnly,
            )
            .is_ok()
    };
    verdict(
        &format!("support/{name}"),
        claim.validity.bound("temperature") == Some(span)
            && answers(span.0)
            && answers(span.1)
            && !answers(span.0 - 0.5)
            && !answers(span.1 + 0.5),
        &format!("{:?} K", claim.validity.bound("temperature")),
    );
}

/// Density at `kelvin` for a mass of `density_20` at 20 C whose length grows
/// as 1 + (a t + b t^2) 1e-6, t in C.
fn expanded(density_20: f64, a: f64, b: f64, kelvin: f64) -> f64 {
    let length = |t: f64| 1.0 + (a * t + b * t * t) * 1e-6;
    density_20 * (length(20.0) / length(kelvin - 273.15)).powi(3)
}

fn check_density(claims: &ClaimSet, density_20: f64, a: f64, b: f64) {
    let worst = curve(claims, DENSITY)
        .iter()
        .map(|&(kelvin, value)| relative(value, expanded(density_20, a, b, kelvin)).abs())
        .fold(0.0, f64::max);
    verdict("density", worst < 1e-9, &format!("worst {worst:e}"));
}

/// Each heat-capacity knot is one of `crystal`'s, for the same element.
fn check_heat_capacity(claims: &ClaimSet, crystal: &str) -> Table {
    let cp = curve(claims, HEAT_CAPACITY);
    let (pack, _) = compile(crystal);
    let source = curve(pack.claims(), "specific-heat-capacity");
    verdict(
        "heat-capacity",
        cp.iter().all(|knot| source.contains(knot)),
        &format!("{} knots of {crystal}", cp.len()),
    );
    cp
}

/// The copper card is the report's equation, which meets measurements the
/// report's fit did not use and the handbook card's line where both answer.
#[test]
fn g1_g3_copper_card_reaches_the_cold_corner_and_past_250_c() {
    let directory = fixture_dir();
    let card = compile_card(
        &directory,
        &COPPER,
        COPPER_CARD,
        ["copper, RRR 100 trial card", "solid", "annealed", "0"],
    );
    let claims = card.card().claims();
    let rho = curve(claims, RESISTIVITY);
    let worst = rho
        .iter()
        .map(|&(kelvin, value)| {
            relative(value, hust_lankford(COPPER_P, -1.0, RHO0_RRR_100, kelvin)).abs()
        })
        .fold(0.0, f64::max);
    verdict("copper/knots", worst < 5e-6, &format!("worst {worst:e}"));

    // Moore, McElroy and Graves (1967), in NBS Technical Note 365 p.39
    // [K, 1e-8 ohm m]; their residual resistivity is 1.72e-11 ohm m.
    let measured = [
        (200.0, 1.047),
        (225.0, 1.219),
        (250.0, 1.389),
        (273.16, 1.546),
    ];
    let gaps = measured.map(|(kelvin, value)| {
        relative(hust_lankford(COPPER_P, -1.0, 1.72e-11, kelvin) * 1e8, value)
    });
    verdict(
        "copper/measured-elsewhere",
        gaps.iter().all(|gap| gap.abs() < 0.007),
        &format!("{gaps:?}"),
    );
    // The exponent as printed on p.8, (P2 + P4), is no metal's resistivity.
    let ice = [-1.0, 1.0].map(|sign| hust_lankford(COPPER_P, sign, 1e-13, 273.15));
    verdict(
        "copper/exponent-sign",
        relative(ice[0], 15.4e-9).abs() < 0.005 && ice[1] < 1e-12,
        &format!("{ice:?} ohm m against the report's 15.4e-9"),
    );
    // Standard annealed copper lies 1.4 to 1.9 percent above, 10..100 C.
    let (iacs, _) = compile("copper-annealed-iacs-nbs-hb100");
    let handbook = curve(iacs.claims(), RESISTIVITY);
    let gaps: Vec<f64> = handbook
        .iter()
        .map(|&(kelvin, value)| relative(value, linear(&rho, kelvin)))
        .collect();
    verdict(
        "copper/against-the-handbook",
        gaps.iter().all(|gap| (0.013..0.020).contains(gap)),
        &format!("{gaps:?}"),
    );

    check_support(claims, RESISTIVITY, COPPER.span_k);
    check_support(claims, DENSITY, COPPER.span_k);
    check_support(claims, HEAT_CAPACITY, (200.0, 600.0));
    check_density(claims, 8890.0, 16.32, 0.00413);
    let cp = check_heat_capacity(claims, "copper-solid-nasa-tp3287");
    assert!((COPPER.mass_kg / (8890.0 * LENGTH_M * AREA_M2) - 1.0).abs() < 1e-12);
    assert!(COPPER.oracle_end_k > SHORT_CIRCUIT_K);
    heat_wire(&COPPER, &directory, &rho, &cp);
}

/// The aluminum card is the circular's printed table.
#[test]
fn g1_g3_aluminum_card_reaches_the_cold_corner_and_past_250_c() {
    /// NBS Circular 346 Table 23 p.72, -50 to +400 C by 25 C.
    const TABLE_23: [f64; 19] = [
        2.067, 2.321, 2.618, 2.925, 3.237, 3.562, 3.858, 4.192, 4.496, 4.827, 5.172, 5.518, 5.850,
        6.204, 6.559, 6.917, 7.274, 7.638, 7.991,
    ];
    let directory = fixture_dir();
    let card = compile_card(
        &directory,
        &ALUMINUM,
        ALUMINUM_CARD,
        ["aluminum, Kahlbaum trial card", "solid", "unstated", "0"],
    );
    let claims = card.card().claims();
    let rho = curve(claims, RESISTIVITY);
    assert_eq!(rho.len(), TABLE_23.len());
    let mut celsius = -50.0;
    for (&(kelvin, value), printed) in rho.iter().zip(TABLE_23) {
        assert!((kelvin - 273.15 - celsius).abs() < 1e-9, "{kelvin} K");
        assert!(relative(value, printed * 1e-8).abs() < 1e-12, "{kelvin} K");
        celsius += 25.0;
    }
    // Broom (1952), in NBS Technical Note 365 p.17: 1.47 between 0 and 100 C.
    let ratio = linear(&rho, 373.15) / linear(&rho, 273.15);
    verdict(
        "aluminum/measured-elsewhere",
        (1.465..1.475).contains(&ratio),
        &format!("{ratio}"),
    );
    // EC-H19 conductor lies below it, by 0.7 percent at 0 C and 3.2 at 100 C.
    let (ec, _) = compile("aluminum-ec-h19-nbs-hb109");
    let handbook = curve(ec.claims(), RESISTIVITY);
    let gaps = [273.15, 373.15].map(|t| relative(linear(&rho, t), linear(&handbook, t)));
    verdict(
        "aluminum/against-the-handbook",
        (0.006..0.009).contains(&gaps[0]) && (0.030..0.034).contains(&gaps[1]),
        &format!("{gaps:?}"),
    );
    // NBSIR 84-3007's own aluminum equation misses the report's own ice-point
    // resistivity, 24.8 nohm m (p.12), by a tenth: no card is built from it.
    let ice = hust_lankford(ALUMINUM_P, -1.0, 1e-13, 273.15);
    verdict(
        "aluminum/equation-rejected",
        relative(ice, 24.8e-9) < -0.08,
        &format!("{ice} ohm m against 24.8e-9"),
    );

    check_support(claims, RESISTIVITY, (223.15, 673.15));
    check_support(claims, DENSITY, ALUMINUM.span_k);
    check_support(claims, HEAT_CAPACITY, (200.0, 700.0));
    check_density(claims, 2698.0, 22.58, 0.00989);
    let cp = check_heat_capacity(claims, "aluminum-solid-nasa-tp3287");
    assert!((ALUMINUM.mass_kg / (2698.0 * LENGTH_M * AREA_M2) - 1.0).abs() < 1e-12);
    assert!(ALUMINUM.oracle_end_k > SHORT_CIRCUIT_K);
    heat_wire(&ALUMINUM, &directory, &rho, &cp);
}
