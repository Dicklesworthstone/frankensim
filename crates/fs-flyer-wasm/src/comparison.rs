//! The engine that flies on the page beside what others measured: wings and canard in the wind tunnel, propellers on
//! the test stand, the density of the air, the flights of 17 December 1903 and the aircraft's own instability.
//!
//! [`comparisons`] runs the engine and returns one row for each quantity. The page, the command that writes the table
//! and the tests below read the same rows. A row with a limit is held to it by the tests; a row without one is
//! reported as it is, and `remark` says what is known about the difference.

use core::f64::consts::TAU;
use core::fmt::Write as _;

use fs_airscrew::dynamic_inflow::{AxialFlow, UniformAxialInflow};
use fs_airscrew::{BladeStation, Rotor};
use fs_material::gas::GasState;

use crate::system::{
    FLYER_SECTION, FlyerDynamicCard, FlyerFlightSystem, FlyerSystemError, PitchDamper,
    SlipstreamCoupling, design_of,
};
use crate::tunnel::{FULL, STEEL, Sweep, TunnelLoads, at_angle, at_lift, measured, sweep};

/// What the reference number is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reference {
    /// Somebody measured it, and nothing in the engine was set from it.
    Measured,
    /// Somebody measured it, and a number in the engine was set to meet it: agreement here proves little.
    Fitted,
    /// Somebody else calculated it, from their own model.
    Calculated,
}

/// One quantity: what it should be and what the engine makes of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    /// The part of the aircraft or of the flight.
    pub part: &'static str,
    /// The quantity and the conditions it was measured in.
    pub quantity: &'static str,
    /// Its unit, empty for a coefficient.
    pub unit: &'static str,
    /// The published value.
    pub reference: f64,
    /// Where the published value comes from.
    pub kind: Reference,
    /// The publication.
    pub source: &'static str,
    /// The engine's value.
    pub ours: f64,
    /// The greatest difference the tests allow, as a share of the published value.
    pub limit: Option<f64>,
    /// What a reader should know about the row.
    pub remark: &'static str,
}

impl Comparison {
    /// The engine's value less the published one, as a share of the published one.
    #[must_use]
    pub fn difference(&self) -> f64 {
        self.ours / self.reference - 1.0
    }
}

const AMES: &str =
    "Papachristodoulou and Culick, AIAA 2003-0097, Fig. 22 (NASA Ames 40 by 80 ft tunnel, 1999)";
const MODEL: &str = "Culick and Jex 1984, Figs. 12 and 13 (1/8-scale steel model, Northrop tunnel)";
const BLADE_1911: &str =
    "Wang, Ash and Bobbitt, NTRS 20020080869, Tables 3.01 to 3.03 (NASA Langley)";
const STAND_1903: &str = "AIAA 2001-0309 (Langley Full Scale Tunnel, 1903 reproduction, 350.1 rpm)";
const DIARY: &str = "Orville Wright's diary, 17 December 1903, and the brothers' telegram";
const DYNAMICS: &str = "Papachristodoulou and Culick, AIAA 2003-0097, section 4";

/// Run the engine for every row. Takes some seconds in the browser.
///
/// # Errors
/// [`FlyerSystemError`] when the engine refuses one of the states, which none of these should.
pub fn comparisons() -> Result<Vec<Comparison>, FlyerSystemError> {
    let mut rows = Vec::new();
    in_the_tunnel(&mut rows)?;
    on_the_test_stand(&mut rows)?;
    let sea_level = GasState::try_new_moist_air(288.15, 101_325.0, 0.0)
        .map_err(|e| FlyerSystemError::InvalidCard(e.to_string()))?;
    rows.push(Comparison {
        part: "Air",
        quantity: "Density of dry air at 15 °C and 1013.25 hPa",
        unit: "kg/m³",
        reference: 1.225,
        kind: Reference::Calculated,
        source: "U.S. Standard Atmosphere, 1976",
        ours: sea_level.density,
        limit: Some(0.005),
        remark: "",
    });
    in_flight(&mut rows)?;
    Ok(rows)
}

/// The slope of the least-squares line through `(x, y)` points.
fn slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let (mx, my) = points
        .iter()
        .fold((0.0, 0.0), |(a, b), p| (a + p.0 / n, b + p.1 / n));
    let (up, across) = points.iter().fold((0.0, 0.0), |(a, b), p| {
        (a + (p.0 - mx) * (p.1 - my), b + (p.0 - mx).powi(2))
    });
    up / across
}

fn in_the_tunnel(rows: &mut Vec<Comparison>) -> Result<(), FlyerSystemError> {
    let full = sweep(FLYER_SECTION, FULL, 0.0)?;
    let steel = sweep(FLYER_SECTION, STEEL, 0.0)?;
    let cl = |l: &TunnelLoads| l.cl;
    let ours_at = |sweep: &Sweep, points: &[(f64, f64)]| -> Vec<(f64, f64)> {
        points
            .iter()
            .map(|&(deg, _)| (deg, at_angle(sweep, deg, cl)))
            .collect()
    };
    let wing = |quantity, unit, reference, kind, source, ours, limit, remark| Comparison {
        part: "Wings and canard",
        quantity,
        unit,
        reference,
        kind,
        source,
        ours,
        limit,
        remark,
    };
    let lift = measured(FULL, "lift", 0.0);
    rows.push(wing(
        "Lift gained for each degree, full-size aircraft",
        "per degree",
        slope(&lift),
        Reference::Measured,
        AMES,
        slope(&ours_at(&full, &lift)),
        Some(0.08),
        "",
    ));
    for (k, quantity) in [
        (
            1,
            "Lift coefficient, skids 1.5° nose down, full-size aircraft",
        ),
        (
            3,
            "Lift coefficient, skids 2.9° nose up, full-size aircraft",
        ),
        (
            5,
            "Lift coefficient, skids 7.3° nose up, full-size aircraft",
        ),
    ] {
        rows.push(wing(
            quantity,
            "",
            lift[k].1,
            Reference::Fitted,
            AMES,
            at_angle(&full, lift[k].0, cl),
            Some(0.08),
            "The place of the camber's deepest point was set from this lift.",
        ));
    }
    // Lift slope and greatest lift of the model that was measured past the stall.
    let model = measured(STEEL, "lift", 0.0);
    let straight: Vec<_> = model.iter().copied().filter(|p| p.0 <= 6.0).collect();
    rows.push(wing(
        "Lift gained for each degree, steel model",
        "per degree",
        slope(&straight),
        Reference::Measured,
        MODEL,
        slope(&ours_at(&steel, &straight)),
        None,
        "The steel model lifts less than the full-size aircraft; the engine is set to the full-size one.",
    ));
    let most = |points: &[(f64, f64)]| points.iter().map(|p| p.1).fold(f64::MIN, f64::max);
    rows.push(wing(
        "Greatest lift coefficient, steel model",
        "",
        most(&model),
        Reference::Fitted,
        MODEL,
        most(&ours_at(&steel, &model)),
        Some(0.05),
        "How fast the wing stalls was set from this lift.",
    ));
    for (k, quantity) in [
        (
            1,
            "Drag coefficient at a lift coefficient of 0.47, full-size aircraft",
        ),
        (
            3,
            "Drag coefficient at a lift coefficient of 0.77, full-size aircraft",
        ),
        (
            5,
            "Drag coefficient at a lift coefficient of 1.04, full-size aircraft",
        ),
    ] {
        let (drag, at) = measured(FULL, "drag", 0.0)[k];
        rows.push(wing(
            quantity,
            "",
            drag,
            Reference::Fitted,
            AMES,
            at_lift(&full, at, |l| l.cd).unwrap_or(f64::NAN),
            Some(0.10),
            "2.25 m² of drag area that no part of the aircraft accounts for was added to meet the mean of these.",
        ));
    }
    // The moment, as the share of the chord the lift acts ahead of the point it is taken about.
    let turning = |sweep: &Sweep, points: &[(f64, f64)]| {
        let ours: Vec<_> = points
            .iter()
            .filter_map(|&(_, cl)| Some((cl, at_lift(sweep, cl, |l| l.cm_cg)?)))
            .collect();
        (
            slope(&points.iter().map(|p| (p.1, p.0)).collect::<Vec<_>>()),
            slope(&ours),
        )
    };
    for (sweep, model, source, quantity, limit, remark) in [
        (
            &steel,
            STEEL,
            MODEL,
            "Nose-up moment gained with lift (the pitch instability), steel model",
            Some(0.10),
            "",
        ),
        (
            &full,
            FULL,
            AMES,
            "Nose-up moment gained with lift (the pitch instability), full-size aircraft",
            None,
            "The two tunnels differ by a third here; the engine lies by the steel model.",
        ),
    ] {
        let (reference, ours) = turning(sweep, &measured(model, "moment", 0.0));
        rows.push(wing(
            quantity,
            "",
            reference,
            Reference::Measured,
            source,
            ours,
            limit,
            remark,
        ));
    }
    // What the canard does: the change of moment for 10 degrees either way, at the lifts all three curves have.
    for (canard, quantity) in [
        (
            10.0,
            "Moment for each degree of canard, nose up, steel model",
        ),
        (
            -10.0,
            "Moment for each degree of canard, nose down, steel model",
        ),
    ] {
        let turned = sweep(FLYER_SECTION, STEEL, canard)?;
        let (still, moved) = (
            measured(STEEL, "moment", 0.0),
            measured(STEEL, "moment", canard),
        );
        let line = |points: &[(f64, f64)], cl: f64| {
            points
                .windows(2)
                .find(|w| (w[0].1 - cl) * (w[1].1 - cl) <= 0.0)
                .map(|w| w[0].0 + (w[1].0 - w[0].0) * (cl - w[0].1) / (w[1].1 - w[0].1))
        };
        let (mut theirs, mut ours, mut n) = (0.0, 0.0, 0.0);
        for cl in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8] {
            let cm = |l: &TunnelLoads| l.cm_cg;
            if let (Some(a), Some(b), Some(c), Some(d)) = (
                line(&moved, cl),
                line(&still, cl),
                at_lift(&turned, cl, cm),
                at_lift(&steel, cl, cm),
            ) {
                theirs += (a - b) / canard;
                ours += (c - d) / canard;
                n += 1.0;
            }
        }
        rows.push(wing(
            quantity,
            "per degree",
            theirs / n,
            Reference::Measured,
            MODEL,
            ours / n,
            None,
            "The engine has what thin-wing theory gives for two planes of this size. The model's canard did a third less.",
        ));
    }
    Ok(())
}

/// The propeller the brothers used from 1911 on, measured at NASA Langley: r/R, chord [in], angle to the plane of
/// rotation [deg]; the table is in `data/wright-flyer/prop-geometry-v1.json`. Its sections are published as drawings
/// only; 4 % camber is assumed.
fn propeller_1911() -> Rotor {
    Rotor {
        radius_m: 51.0 * 0.0254,
        n_blades: 2,
        camber_ratio: 0.04,
        stations: [
            (0.2, 5.7546, 61.578),
            (0.3, 6.3967, 52.827),
            (0.4, 7.4621, 44.821),
            (0.5, 8.697, 38.567),
            (0.6, 10.0083, 33.92),
            (0.7, 11.2063, 29.64),
            (0.8, 10.967, 26.509),
            (0.9, 10.7179, 23.298),
        ]
        .map(
            |(r_over_r, chord_in, beta_deg): (f64, f64, f64)| BladeStation {
                r_over_r,
                chord_m: chord_in * 0.0254,
                beta_rad: beta_deg.to_radians(),
            },
        )
        .to_vec(),
    }
}

/// Thrust [N] and torque [N m] of a propeller of the flying engine in steady flight along its axis.
fn steady(
    rotor: &Rotor,
    rho_kg_m3: f64,
    rpm: f64,
    axial_mps: f64,
) -> Result<(f64, f64), FlyerSystemError> {
    let refused = |e: fs_airscrew::Refusal| {
        FlyerSystemError::AeroRefusal(format!("{}: {}", e.code, e.message))
    };
    let disk = UniformAxialInflow::new(rotor.radius_m, rho_kg_m3)
        .map_err(refused)?
        .over(AxialFlow::Any)
        .finite_blades();
    let omega = rpm / 60.0 * TAU;
    let (mut low, mut high) = (0.0, 30.0);
    for _ in 0..50 {
        let wash = 0.5 * (low + high);
        if disk
            .evaluate(rotor, axial_mps, wash, omega)
            .map_err(refused)?
            .inflow
            .acceleration_mps2
            > 0.0
        {
            low = wash;
        } else {
            high = wash;
        }
    }
    let there = disk
        .evaluate(rotor, axial_mps, low, omega)
        .map_err(refused)?;
    Ok((there.thrust_n, there.torque_nm))
}

fn on_the_test_stand(rows: &mut Vec<Comparison>) -> Result<(), FlyerSystemError> {
    let blade = propeller_1911();
    let (rho, rpm) = (1.225, 350.0);
    let turns = rpm / 60.0;
    let diameter = 2.0 * blade.radius_m;
    for (j, efficiency, power, for_efficiency, for_power) in [
        (
            0.6,
            0.63,
            0.175,
            "Efficiency of the 1911 propeller at an advance ratio of 0.6",
            "Power coefficient of the 1911 propeller at 0.6",
        ),
        (
            0.8,
            0.752,
            0.163,
            "Efficiency of the 1911 propeller at an advance ratio of 0.8",
            "Power coefficient of the 1911 propeller at 0.8",
        ),
        (
            1.0,
            0.83,
            0.143,
            "Efficiency of the 1911 propeller at an advance ratio of 1.0",
            "Power coefficient of the 1911 propeller at 1.0",
        ),
        (
            1.1,
            0.859,
            0.13,
            "Efficiency of the 1911 propeller at an advance ratio of 1.1",
            "Power coefficient of the 1911 propeller at 1.1",
        ),
    ] {
        let axial = j * turns * diameter;
        let (thrust, torque) = steady(&blade, rho, rpm, axial)?;
        let shaft_w = torque * turns * TAU;
        let row = |quantity, reference, ours, limit, remark| Comparison {
            part: "Propellers",
            quantity,
            unit: "",
            reference,
            kind: Reference::Measured,
            source: BLADE_1911,
            ours,
            limit,
            remark,
        };
        rows.push(row(
            for_efficiency,
            efficiency,
            axial * thrust / shaft_w,
            Some(0.035),
            "",
        ));
        rows.push(row(
            for_power,
            power,
            shaft_w / (rho * turns.powi(3) * diameter.powi(5)),
            None,
            "The blades' published sections are drawings; the engine takes them as 4 % camber.",
        ));
    }
    // 46 F and 29.97 inHg on the day of the test.
    let air = GasState::try_new_moist_air(280.93, 101_490.0, 0.0)
        .map_err(|e| FlyerSystemError::InvalidCard(e.to_string()))?;
    let (thrust, _) = steady(&design_of(&FlyerDynamicCard::kitty_hawk_dec17_1903()).rotor, air.density, 350.1, 0.0)?;
    rows.push(Comparison {
        part: "Propellers",
        quantity: "Pull of one 1903 propeller standing still",
        unit: "N",
        reference: 64.2 * 4.448_222,
        kind: Reference::Measured,
        source: STAND_1903,
        ours: thrust,
        limit: None,
        remark: "The blade is rebuilt from Wilbur's design rule. It pulls too hard standing still, where part of the real blade is stalled.",
    });
    Ok(())
}

fn in_flight(rows: &mut Vec<Comparison>) -> Result<(), FlyerSystemError> {
    let dt_s = 1.0 / 60.0;
    // The launch, in the wind the brothers read at the site, with the pitch damper at the canard after the rail.
    let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
    let rail_m = card.rail_length_m;
    let mut flyer = FlyerFlightSystem::new_with_slipstream_coupling(
        card.clone(),
        SlipstreamCoupling::Reciprocal,
    )?;
    flyer.set_assist(Some(PitchDamper::emergence_test(&card)));
    let start = flyer.snapshot().pos_world_m[0];
    let mut left = flyer.snapshot();
    while !left.rail_released && left.time_s < 30.0 {
        flyer.step(dt_s)?;
        left = flyer.snapshot();
    }
    let launch = |quantity, unit, reference, ours, limit, remark| Comparison {
        part: "Flight",
        quantity,
        unit,
        reference,
        kind: Reference::Measured,
        source: DIARY,
        ours,
        limit,
        remark,
    };
    // A launch that never leaves the rail has no speed at its end.
    let or_none = |value: f64| if left.rail_released { value } else { f64::NAN };
    rows.push(launch(
        "Speed over the ground at the start of the first flight (120 ft in 12 s)",
        "m/s",
        120.0 * 0.3048 / 12.0,
        or_none(left.vel_world_mps[0]),
        Some(0.12),
        "",
    ));
    let level_on = |hp: f64| -> Result<f64, FlyerSystemError> {
        let card = FlyerDynamicCard::airborne_trim_cruise(true);
        let power_w = hp / 12.0 * card.engine_power_w;
        Ok(card.with_engine_power(power_w)?.initial_vel_world_mps[0])
    };
    let telegram_mps = 31.0 * 0.447_04;
    rows.push(launch(
        "Airspeed through the air (31 mph), engine cold and giving 16 hp",
        "m/s",
        telegram_mps,
        level_on(16.0)?,
        Some(0.10),
        "Ours is the speed of level flight on that power. The engine gave it for its first seconds only.",
    ));
    rows.push(launch(
        "Airspeed through the air (31 mph), engine hot and giving 12 hp",
        "m/s",
        telegram_mps,
        level_on(12.0)?,
        None,
        "On 12 hp the simulated aircraft cannot fly as fast as the brothers reckoned they flew.",
    ));
    rows.push(launch(
        "Run along the rail before it lifts off (about 40 ft)",
        "m",
        40.0 * 0.3048,
        or_none((left.pos_world_m[0] - start).min(rail_m)),
        None,
        "In a steady wind the simulated aircraft needs the whole rail; gusts lift it sooner.",
    ));
    rows.push(Comparison {
        part: "Stability",
        quantity: "Time in which a pitch error doubles, hands off",
        unit: "s",
        reference: 0.5,
        kind: Reference::Calculated,
        source: DYNAMICS,
        ours: pitch_doubling_s()?,
        limit: Some(0.15),
        remark: "Published as roughly half a second.",
    });
    rows.push(Comparison {
        part: "Stability",
        quantity: "Time in which a bank doubles, hands off the warp",
        unit: "s",
        reference: 2.0,
        kind: Reference::Calculated,
        source: DYNAMICS,
        ours: bank_doubling_s()?,
        limit: None,
        remark: "",
    });
    Ok(())
}

/// Two level flights that differ by a thousandth of a radian in pitch: how fast they part.
fn pitch_doubling_s() -> Result<f64, FlyerSystemError> {
    let card = FlyerDynamicCard::airborne_trim_cruise(true);
    let mut nudged = card.clone();
    nudged.initial_pitch_rad += 1.0e-3;
    let mut a =
        FlyerFlightSystem::new_with_slipstream_coupling(card, SlipstreamCoupling::Reciprocal)?;
    let mut b =
        FlyerFlightSystem::new_with_slipstream_coupling(nudged, SlipstreamCoupling::Reciprocal)?;
    let mut logs = Vec::new();
    for k in 1..=120 {
        a.step(1.0 / 60.0)?;
        b.step(1.0 / 60.0)?;
        // The quick damped mode has gone after half a second.
        if k >= 30 {
            let apart = (b.snapshot().euler_rad[1] - a.snapshot().euler_rad[1]).abs();
            logs.push((a.snapshot().time_s, apart.log2()));
        }
    }
    Ok(1.0 / slope(&logs))
}

/// A short pull at the warp, then hands off with the pitch held: how fast the bank grows.
fn bank_doubling_s() -> Result<f64, FlyerSystemError> {
    let card = FlyerDynamicCard::airborne_trim_cruise(true);
    let damper = PitchDamper::emergence_test(&card);
    let mut flyer =
        FlyerFlightSystem::new_with_slipstream_coupling(card, SlipstreamCoupling::Reciprocal)?;
    flyer.set_assist(Some(damper));
    let mut logs = Vec::new();
    for k in 0..360 {
        let mut controls = flyer.controls();
        controls.warp_cmd_rad = if k < 12 { 0.01 } else { 0.0 };
        flyer.set_controls(controls);
        flyer.step(1.0 / 60.0)?;
        let s = flyer.snapshot();
        // The side-to-side swing of about a second has gone after three.
        if k >= 180 {
            logs.push((s.time_s, s.euler_rad[0].abs().log2()));
        }
    }
    Ok(1.0 / slope(&logs))
}

/// The rows as a JSON array, numbers in full.
#[must_use]
pub fn to_json(rows: &[Comparison]) -> String {
    let mut json = String::from("[");
    for (k, r) in rows.iter().enumerate() {
        let kind = match r.kind {
            Reference::Measured => "measured",
            Reference::Fitted => "fitted",
            Reference::Calculated => "calculated",
        };
        // Not a number is not JSON either.
        let number = |v: f64| {
            if v.is_finite() {
                format!("{v}")
            } else {
                "null".into()
            }
        };
        let _ = write!(
            json,
            "{}{{\"part\":\"{}\",\"quantity\":\"{}\",\"unit\":\"{}\",\"reference\":{},\"kind\":\"{kind}\",\"source\":\"{}\",\"ours\":{},\"limit\":{},\"remark\":\"{}\"}}",
            if k == 0 { "" } else { "," },
            r.part,
            r.quantity,
            r.unit,
            number(r.reference),
            r.source,
            number(r.ours),
            r.limit.map_or("null".into(), number),
            r.remark
        );
    }
    json.push(']');
    json
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row with a limit keeps it, and would not if the engine's value were a fifth higher or lower.
    #[test]
    fn the_engine_agrees_with_the_measurements_it_is_held_to() {
        let rows = comparisons().unwrap();
        for r in &rows {
            println!(
                "{:<17} {:<76} {:>9.4} {:>9.4} {:+6.1} % {:?} {:?}",
                r.part,
                r.quantity,
                r.reference,
                r.ours,
                100.0 * r.difference(),
                r.limit,
                r.kind
            );
            assert!(
                r.ours.is_finite() && r.reference.is_finite(),
                "{}",
                r.quantity
            );
        }
        for (r, limit) in rows.iter().filter_map(|r| Some((r, r.limit?))) {
            assert!(
                r.difference().abs() < limit,
                "{}: {:+.3}",
                r.quantity,
                r.difference()
            );
            for wrong in [0.8, 1.2] {
                let wrong = Comparison {
                    ours: wrong * r.ours,
                    ..r.clone()
                };
                assert!(
                    wrong.difference().abs() > limit,
                    "{}: the limit lets {} pass",
                    r.quantity,
                    wrong.ours
                );
            }
        }
        let json = to_json(&rows);
        println!("{json}");
        assert_eq!(json.matches("\"part\":").count(), rows.len());
        assert!(!json.contains("NaN") && !json.contains('\\'));
    }
}
