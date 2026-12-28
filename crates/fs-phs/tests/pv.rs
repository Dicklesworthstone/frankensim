//! The photovoltaic module of `fs_phs::pv` (FE bead B-W2-PV.1).
//!
//! The expected numbers of `VALUES` come from a separate Python program that
//! solves the same published equations its own way (a scan and bisection over
//! the ideality factor in the standard library), not from this crate. The
//! other cases are identities: a circuit chosen here gives a datasheet, and
//! the fit has to return that circuit.

use fs_phs::pv::{
    COEFFICIENT_STEP_K, PvCondition, PvDatasheet, PvError, PvModule, PvPoint, PvValidity,
};

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-phs/pv\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn at(cell_temperature_k: f64, irradiance_w_m2: f64) -> PvCondition {
    PvCondition {
        cell_temperature_k,
        irradiance_w_m2,
    }
}

/// Sixty silicon cells; the numbers are illustrative, not a product's.
fn sheet() -> PvDatasheet {
    PvDatasheet {
        cells_in_series: 60,
        reference: at(298.15, 1000.0),
        isc_a: 9.8,
        voc_v: 40.2,
        imp_a: 9.3,
        vmp_v: 33.4,
        alpha_isc_a_per_k: 0.005,
        beta_voc_v_per_k: -0.1165,
        beta_voc_half_width_v_per_k: Some(0.004),
        band_gap_ev: 1.121,
        band_gap_relative_per_k: -2.677e-4,
        validity: PvValidity {
            cell_temperature_k: [233.15, 358.15],
            irradiance_w_m2: [100.0, 1300.0],
        },
    }
}

fn values(p: &PvPoint) -> [f64; 4] {
    [p.voc_v.value, p.isc_a.value, p.vmp_v.value, p.imp_a.value]
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
}

/// Cell temperature, irradiance, then Voc, Isc, Vmp and Imp.
const VALUES: [([f64; 2], [f64; 4]); 5] = [
    ([298.15, 1000.0], [40.2, 9.8, 33.4, 9.3]),
    (
        [243.15, 200.0],
        [
            44.554_314_505_966_06,
            1.905_622_609_541_565_6,
            39.835_495_662_466_08,
            1.835_652_248_081_821_6,
        ],
    ),
    (
        [243.15, 1000.0],
        [
            46.521_003_351_605_316,
            9.525_108_400_095_712,
            40.134_312_882_766_764,
            9.164_718_216_716_913,
        ],
    ),
    (
        [298.15, 1250.0],
        [
            40.534_339_931_325_89,
            12.248_792_936_915_715,
            33.227_647_881_246_02,
            11.611_849_522_499_06,
        ],
    ),
    (
        [338.15, 800.0],
        [
            35.134_987_384_393_95,
            8.000_567_649_940_69,
            28.585_116_096_409_664,
            7.489_997_607_197_408,
        ],
    ),
];

#[test]
fn the_points_agree_with_a_separate_calculation() {
    let module = PvModule::fit(&sheet()).expect("a physical card");
    let mut worst = 0.0_f64;
    for ([t, s], expected) in VALUES {
        let got = values(&module.point(&at(t, s)).expect("inside the box"));
        for (g, e) in got.iter().zip(expected) {
            worst = worst.max(relative(*g, e));
        }
    }
    // Both sides solve the fit by bisection; the coefficient step divides a
    // rounding error of the voltage by ten kelvin.
    verdict(
        "separate_calculation",
        worst < 1e-9,
        &format!("largest relative difference {worst:e}"),
    );
    let p = module.parameters();
    verdict(
        "parameters",
        relative(p.ideality, 0.972_204_978_341_289_8) < 1e-7
            && relative(p.series_ohm, 0.233_511_512_282_393_1) < 1e-7
            && relative(p.shunt_s, 0.001_688_727_535_924_426_7) < 1e-6,
        &format!("{p:?}"),
    );
}

#[test]
fn the_cold_voltage_is_the_cards_straight_line_at_its_reference_points() {
    let card = sheet();
    let module = PvModule::fit(&card).expect("a physical card");
    let line = |t: f64| card.voc_v + card.beta_voc_v_per_k * (t - 298.15);
    // The two points that define the line in the card's own terms.
    for t in [298.15, 298.15 + COEFFICIENT_STEP_K] {
        let cold = module.cold_voltage(&at(t, 1000.0)).expect("inside");
        verdict(
            "reference_points",
            relative(cold.circuit.value, line(t)) < 1e-10
                && relative(cold.linear_v, line(t)) < 1e-14,
            &format!(
                "{t} K: circuit {} V, line {} V",
                cold.circuit.value,
                line(t)
            ),
        );
    }
    // Far below, the circuit bends under the line, by 0.19 % at 243.15 K.
    let cold = module.cold_voltage(&at(243.15, 1000.0)).expect("inside");
    let under = (cold.linear_v - cold.circuit.value) / cold.linear_v;
    // The step is 55 K but for the rounding of the two temperatures.
    let width = cold.half_width_v.expect("the card states a spread");
    verdict(
        "cold_difference",
        (0.0015..0.0025).contains(&under) && relative(width, 0.004 * 55.0) < 1e-12,
        &format!("{under} under the line, half width {:?}", cold.half_width_v),
    );
    // A card that states no spread gives none.
    let silent = PvModule::fit(&PvDatasheet {
        beta_voc_half_width_v_per_k: None,
        ..card
    })
    .expect("a physical card");
    verdict(
        "unknown_spread",
        silent
            .cold_voltage(&at(243.15, 1000.0))
            .expect("inside")
            .half_width_v
            .is_none(),
        "no number for an unstated spread",
    );
}

#[test]
fn the_responses_have_the_cards_signs_over_its_box() {
    let module = PvModule::fit(&sheet()).expect("a physical card");
    let temperatures = [233.15, 253.15, 273.15, 298.15, 318.15, 338.15, 358.15];
    let irradiances = [100.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1300.0];
    let grid = |t: f64, s: f64| module.point(&at(t, s)).expect("inside the box");
    let mut held = true;
    for s in irradiances {
        for t in temperatures.windows(2) {
            let (cool, warm) = (values(&grid(t[0], s)), values(&grid(t[1], s)));
            held &= warm[0] < cool[0] && warm[1] > cool[1] && warm[2] < cool[2];
        }
    }
    for t in temperatures {
        for s in irradiances.windows(2) {
            let (dim, bright) = (values(&grid(t, s[0])), values(&grid(t, s[1])));
            held &= bright[0] > dim[0] && bright[1] > dim[1] && bright[3] > dim[3];
        }
        for s in irradiances {
            let p = grid(t, s);
            held &= p.voc_v.per_kelvin < 0.0 && p.voc_v.per_w_m2 > 0.0;
            held &= p.isc_a.per_kelvin > 0.0 && p.isc_a.per_w_m2 > 0.0;
            held &= p.vmp_v.per_kelvin < 0.0;
        }
    }
    verdict(
        "monotone",
        held,
        "Voc and Vmp fall and Isc rises with temperature; Voc and Isc rise with irradiance",
    );
}

#[test]
fn the_reported_responses_are_the_derivatives_of_the_reported_values() {
    let module = PvModule::fit(&sheet()).expect("a physical card");
    let mut worst = 0.0_f64;
    for [t, s] in [[298.15, 1000.0], [243.15, 200.0], [340.0, 1200.0]] {
        let p = module.point(&at(t, s)).expect("inside");
        let quantities = [p.voc_v, p.isc_a, p.vmp_v, p.imp_a, p.pmp_w];
        let all = |c: PvCondition| {
            let p = module.point(&c).expect("inside");
            [p.voc_v, p.isc_a, p.vmp_v, p.imp_a, p.pmp_w].map(|q| q.value)
        };
        let (dt, ds) = (1e-2, 1e-4 * s);
        let warm = (all(at(t + dt, s)), all(at(t - dt, s)));
        let bright = (all(at(t, s + ds)), all(at(t, s - ds)));
        for (k, q) in quantities.iter().enumerate() {
            worst = worst
                .max(relative(q.per_kelvin, (warm.0[k] - warm.1[k]) / (2.0 * dt)))
                .max(relative(
                    q.per_w_m2,
                    (bright.0[k] - bright.1[k]) / (2.0 * ds),
                ));
        }
    }
    verdict(
        "derivatives",
        worst < 1e-5,
        &format!("largest relative difference from central differences {worst:e}"),
    );
}

#[test]
fn a_datasheet_read_off_a_known_module_returns_that_module() {
    let first = PvModule::fit(&sheet()).expect("a physical card");
    // The same module measured at another reference condition.
    let there = at(313.15, 800.0);
    let p = first.point(&there).expect("inside");
    let warmer = first
        .point(&at(313.15 + COEFFICIENT_STEP_K, 800.0))
        .expect("inside");
    let gap = 1.0 + sheet().band_gap_relative_per_k * 15.0;
    let second = PvModule::fit(&PvDatasheet {
        reference: there,
        isc_a: p.isc_a.value,
        voc_v: p.voc_v.value,
        imp_a: p.imp_a.value,
        vmp_v: p.vmp_v.value,
        // The photocurrent's own coefficient at this irradiance.
        alpha_isc_a_per_k: 0.8 * 0.005,
        beta_voc_v_per_k: (warmer.voc_v.value - p.voc_v.value) / COEFFICIENT_STEP_K,
        band_gap_ev: sheet().band_gap_ev * gap,
        band_gap_relative_per_k: sheet().band_gap_relative_per_k / gap,
        ..sheet()
    })
    .expect("read off a physical module");
    let mut worst = 0.0_f64;
    for ([t, s], _) in VALUES {
        let (a, b) = (
            values(&first.point(&at(t, s)).expect("inside")),
            values(&second.point(&at(t, s)).expect("inside")),
        );
        for (a, b) in a.iter().zip(b) {
            worst = worst.max(relative(*a, b));
        }
    }
    verdict(
        "round_trip",
        worst < 1e-7,
        &format!("largest relative difference {worst:e}"),
    );
}

#[test]
fn a_string_adds_voltages_and_a_group_adds_currents() {
    let module = PvModule::fit(&sheet()).expect("a physical card");
    let one = module.point(&at(243.15, 200.0)).expect("inside");
    let (string, group) = (one.array(14, 1), one.array(14, 3));
    let same = |a: f64, b: f64| relative(a, b) < 1e-15;
    verdict(
        "composition",
        same(string.voc_v.value, 14.0 * one.voc_v.value)
            && same(string.isc_a.value, one.isc_a.value)
            && same(group.voc_v.value, string.voc_v.value)
            && same(group.isc_a.value, 3.0 * one.isc_a.value)
            && same(group.isc_a.per_w_m2, 3.0 * one.isc_a.per_w_m2)
            && same(group.pmp_w.value, 42.0 * one.pmp_w.value),
        &format!("{string:?} {group:?}"),
    );
    // A 600 V input: thirteen modules stay below it when cold, fourteen do
    // not, though both are below it at the reference condition.
    let cold = |n: u32| one.array(n, 1).voc_v.value;
    let rated = |n: f64| n * sheet().voc_v;
    verdict(
        "cold_above_a_limit",
        rated(14.0) < 600.0 && cold(13) < 600.0 && cold(14) > 600.0,
        &format!("{} V and {} V", cold(13), cold(14)),
    );
}

#[test]
fn the_terminal_curve_passes_through_the_characteristic_points() {
    let module = PvModule::fit(&sheet()).expect("a physical card");
    let here = at(338.15, 800.0);
    let p = module.point(&here).expect("inside");
    let i = |v: f64| module.current_at(&here, v).expect("inside");
    let peak = p.vmp_v.value;
    let power = |v: f64| v * i(v);
    verdict(
        "curve",
        relative(i(0.0), p.isc_a.value) < 1e-12
            && i(p.voc_v.value).abs() < 1e-9
            && relative(i(peak), p.imp_a.value) < 1e-10
            && power(peak) > power(peak - 0.05)
            && power(peak) > power(peak + 0.05)
            && i(p.voc_v.value + 1.0) < 0.0,
        &format!("Isc {} A, Imp {} A", i(0.0), i(peak)),
    );
}

#[test]
fn a_condition_outside_the_box_gives_no_number() {
    let module = PvModule::fit(&sheet()).expect("a physical card");
    let refused = |c: PvCondition, name: &'static str, value: f64, validity: [f64; 2]| {
        let expected = PvError::OutOfValidity {
            property: name,
            value,
            validity,
        };
        module.point(&c) == Err(expected.clone())
            && module.cold_voltage(&c) == Err(expected.clone())
            && module.current_at(&c, 10.0) == Err(expected)
    };
    let (t, s) = ([233.15, 358.15], [100.0, 1300.0]);
    verdict(
        "outside_the_box",
        refused(at(233.0, 1000.0), "cell_temperature_k", 233.0, t)
            && refused(at(358.2, 1000.0), "cell_temperature_k", 358.2, t)
            && refused(at(298.15, 99.0), "irradiance_w_m2", 99.0, s)
            && refused(at(298.15, 1301.0), "irradiance_w_m2", 1301.0, s)
            && module.point(&at(f64::NAN, 1000.0)).is_err()
            && module.point(&at(233.15, 100.0)).is_ok(),
        "each side of each range, and a value that is not a number",
    );
}

#[test]
fn cards_no_module_can_have_are_refused() {
    let invalid = |change: fn(&mut PvDatasheet), name: &str| {
        let mut card = sheet();
        change(&mut card);
        matches!(PvModule::fit(&card), Err(PvError::InvalidCard { property, .. }) if property == name)
    };
    verdict(
        "invalid_cards",
        invalid(|c| c.cells_in_series = 0, "cells_in_series")
            && invalid(|c| c.imp_a = 9.8, "imp_a")
            && invalid(|c| c.vmp_v = 40.2, "vmp_v")
            && invalid(|c| c.voc_v = f64::NAN, "voc_v")
            && invalid(|c| c.beta_voc_v_per_k = 0.1, "beta_voc_v_per_k")
            && invalid(
                |c| c.beta_voc_half_width_v_per_k = Some(-0.1),
                "beta_voc_half_width_v_per_k",
            )
            && invalid(
                |c| c.validity.cell_temperature_k = [300.0, 350.0],
                "validity.cell_temperature_k",
            )
            && invalid(
                |c| c.validity.irradiance_w_m2 = [0.0, 1300.0],
                "validity.irradiance_w_m2",
            ),
        "each named by its field",
    );
    // A straight line between the card's points has no diode in it.
    let straight = PvModule::fit(&PvDatasheet {
        imp_a: 4.9,
        vmp_v: 20.1,
        ..sheet()
    });
    verdict(
        "no_knee",
        matches!(straight, Err(PvError::NotRepresentable { .. })),
        &format!("{straight:?}"),
    );
}

#[test]
fn a_coefficient_the_circuit_misses_is_taken_only_inside_the_cards_band() {
    // Seventy-two cells whose coefficient needs a shunt conductance below
    // zero: the ideal shunt gives the nearest one.
    let card = |half_width: Option<f64>| PvDatasheet {
        cells_in_series: 72,
        isc_a: 10.2,
        voc_v: 49.5,
        imp_a: 9.76,
        vmp_v: 41.0,
        alpha_isc_a_per_k: 0.0051,
        beta_voc_v_per_k: -0.1386,
        beta_voc_half_width_v_per_k: half_width,
        ..sheet()
    };
    let Err(PvError::NotRepresentable {
        nearest_beta_voc_v_per_k: Some(nearest),
        ..
    }) = PvModule::fit(&card(None))
    else {
        panic!("the exact coefficient needs a negative shunt");
    };
    let miss = nearest + 0.1386;
    let inside = PvModule::fit(&card(Some(1.01 * miss)));
    let outside = PvModule::fit(&card(Some(0.99 * miss)));
    let ideal = inside.as_ref().map(PvModule::parameters);
    verdict(
        "ideal_shunt",
        miss > 0.0
            && miss < 0.02
            && outside.is_err()
            && ideal
                .is_ok_and(|p| p.shunt_s < 1e-12 && relative(p.beta_voc_v_per_k, nearest) < 1e-9),
        &format!("the nearest coefficient misses by {miss} V/K"),
    );
}
