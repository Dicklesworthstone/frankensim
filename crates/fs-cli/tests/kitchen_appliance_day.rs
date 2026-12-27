//! Operating days for the appliance engine (bead `frankensim-hzfis.1.3`).
//!
//! An electric fryer, a gas open-top burner and an induction hob each run through a day: the
//! fryer's thermostat cycles its elements, frozen fries go in and the oil sags and recovers; the
//! gas burner brings a stock pot to the boil and simmers it; the induction hob holds a pot at a
//! setpoint by proportional power. Each test prints one line per case: the case, the kWh and
//! therms, the thermostat cycles, the worst recovery, the conservation residuals and the wall
//! time, so a failure can be read from the log alone.
//!
//! The fryer is the ASTM F1361 reference fryer (`data/kitchens/references/astm-f1361/`): 17 kW at
//! 208 V, a 14 x 18 x 7.5 in vat, the 50 lb `ARCH-FRYER-ELEC-50LB` preset's oil split (18.0 kg
//! over the elements, 4.7 kg below them) and a 350 F setpoint. The thermostat's differential and
//! sensor lag are this test's inputs; the reports do not give them.

use std::path::{Path, PathBuf};
use std::time::Instant;

use fs_cli::kitchen_appliance::{
    BurnerFuel, BurnerStyle, DayAppliance, DayTrace, FRYPOT_SHEET_14GA_M, FoodLoad, FryerSpec,
    HobBurner, INCH_M, LB_KG, OperatingDay, PanBase, PanMaterial, PotSpec, f_to_k, k_to_f, run_day,
    with_cx,
};
use fs_cli::kitchen_food::{ClosureFamily, FoodCard, FoodGeometry, FoodSpec, find_food_card};
use fs_multiphase::OilCardV1;

const HOUR: f64 = 3_600.0;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fryer() -> FryerSpec {
    FryerSpec {
        rated_w: 17_000.0,
        element_rated_v: 208.0,
        supply_v: 208.0,
        active_oil_kg: 18.0,
        coldzone_oil_kg: 4.7,
        vat_width_m: 14.0 * INCH_M,
        vat_depth_m: 18.0 * INCH_M,
        vat_height_m: 7.5 * INCH_M,
        setpoint_k: f_to_k(350.0),
        frypot_sheet_m: FRYPOT_SHEET_14GA_M,
        thermostat_differential_k: 6.0 / 1.8,
        sensor_tau_s: 30.0,
        oil: OilCardV1::canola_refined(),
    }
}

/// Frozen 3/8 in straight-cut fries, one 3 in fry standing for the load.
fn fries() -> FoodSpec {
    let (_, text) = find_food_card(&repo_root(), "potato-russet-fry-cut").expect("fry card");
    FoodSpec {
        card: FoodCard::parse("potato-russet-fry-cut", &text).expect("card"),
        family: ClosureFamily::PlantTissue,
        geometry: FoodGeometry::Slab {
            thickness_m: 0.375 * INCH_M,
            area_m2: 0.375 * INCH_M * 3.0 * INCH_M,
            both_faces: true,
        },
        n_cells: 8,
    }
}

fn frozen_load(at_s: f64, basket: usize, lb: f64) -> FoodLoad {
    FoodLoad {
        at_s,
        duration_s: 180.0,
        basket,
        food: fries(),
        mass_kg: lb * LB_KG,
        t0_k: f_to_k(0.0),
    }
}

fn day(horizon_s: f64, step_s: f64) -> OperatingDay {
    OperatingDay {
        horizon_s,
        step_s,
        room_k: f_to_k(75.0),
        p_pa: 101_325.0,
        on: vec![(0.0, horizon_s)],
        setpoints: Vec::new(),
        settings: Vec::new(),
        loads: Vec::new(),
        door_openings: Vec::new(),
        steam: Vec::new(),
        water: Vec::new(),
    }
}

fn run(case: &str, appliance: &DayAppliance, d: &OperatingDay) -> DayTrace {
    let start = Instant::now();
    let trace = with_cx(1_361, |cx| run_day(appliance, d, cx)).expect(case);
    let worst_recovery = trace
        .recoveries()
        .map(|(_, s, _)| s)
        .fold(0.0_f64, f64::max);
    let t = trace.totals;
    println!(
        "case={case} kwh={:.3} therm={:.4} standby_therm={:.4} idle_kwh={:.3} cooking_kwh={:.3} \
         preheat_kwh={:.3} flue_kwh={:.3} room_kwh={:.3} cycles={} worst_recovery_s={worst_recovery:.0} \
         preheat_s={:?} step_defect={:.2e} day_residual={:.2e} boiled_kg={:.3} food_water_kg={:.4} \
         wall_ms={}",
        t.electric_kwh,
        t.gas_therm,
        t.standby_gas_therm,
        t.idle_kwh,
        t.cooking_kwh,
        t.preheat_kwh,
        t.flue_kwh,
        t.room_heat_kwh,
        t.cycles,
        trace.preheats().collect::<Vec<_>>(),
        t.max_step_defect_rel,
        t.energy_residual_rel,
        t.boiled_off_kg,
        t.food_water_out_kg,
        start.elapsed().as_millis()
    );
    assert!(t.max_step_defect_rel < 1.0e-9, "{case}: step defect");
    assert!(t.energy_residual_rel < 1.0e-9, "{case}: day energy books");
    check_heat_split(case, appliance, &trace);
    trace
}

/// The room heat splits into the plume's sensible heat, radiation and (on a hob) the boil-off's
/// latent heat, step by step, and the vapour series integrates to the water the day released.
fn check_heat_split(case: &str, appliance: &DayAppliance, trace: &DayTrace) {
    let fryer = matches!(appliance, DayAppliance::Fryer(_));
    let n = trace.t_s.len();
    assert!(
        trace.plume_w.len() == n && trace.radiant_w.len() == n && trace.vapour_kg_s.len() == n,
        "{case}: one heat-split entry per step"
    );
    let (mut plume_kwh, mut radiant_kwh, mut vapour_kg) = (0.0, 0.0, 0.0);
    for k in 0..n {
        let dt = trace.t_s[k] - if k == 0 { 0.0 } else { trace.t_s[k - 1] };
        let (room, plume, radiant, vapour) = (
            trace.room_heat_w[k],
            trace.plume_w[k],
            trace.radiant_w[k],
            trace.vapour_kg_s[k],
        );
        let latent = room - plume - radiant;
        let scale = room.abs().max(1.0);
        if fryer || vapour == 0.0 {
            assert!(
                latent.abs() < 1.0e-9 * scale,
                "{case} step {k}: room {room} W != plume {plume} W + radiant {radiant} W"
            );
        } else {
            let h_fg = latent / vapour;
            assert!(
                (2.2e6..2.3e6).contains(&h_fg),
                "{case} step {k}: the boil-off carries {h_fg:.4e} J/kg, not the latent heat"
            );
        }
        if trace.medium_k[k] > 330.0 {
            assert!(
                radiant > 0.0 && plume > 0.0,
                "{case} step {k}: hot surfaces lose both ways"
            );
        }
        plume_kwh += plume * dt / 3.6e6;
        radiant_kwh += radiant * dt / 3.6e6;
        vapour_kg += vapour * dt;
    }
    let released = if fryer {
        trace.totals.food_water_out_kg
    } else {
        trace.totals.boiled_off_kg
    };
    println!(
        "case={case}-heat-split plume_kwh={plume_kwh:.3} radiant_kwh={radiant_kwh:.3} \
         vapour_kg={vapour_kg:.4} released_kg={released:.4}"
    );
    assert!(
        (vapour_kg - released).abs() <= 1.0e-9 * released.max(1.0),
        "{case}: vapour {vapour_kg} kg against {released} kg released"
    );
}

#[test]
fn fryer_idle_draws_its_steady_loss() {
    let d = day(6.0 * HOUR, 2.0);
    let trace = run("fryer-idle-6h", &DayAppliance::Fryer(fryer()), &d);
    // Whole thermostat cycles from the first element burst after 5 h to the last one before
    // 6 h, so the window starts and ends at one point of a cycle and the oil's stored heat
    // cancels. A clock hour can hold one ~0.5 MJ burst more or less than the loss needs,
    // ~130 W over the hour; and two to three hours in, the cold-zone oil below the elements
    // and the frypot steel are still warming (input ran 3 % over the loss there).
    let bursts: Vec<f64> = (1..trace.t_s.len())
        .filter(|&k| trace.electric_w[k] > 1_000.0 && trace.electric_w[k - 1] <= 1_000.0)
        .map(|k| trace.t_s[k - 1])
        .filter(|&t| (5.0 * HOUR..6.0 * HOUR).contains(&t))
        .collect();
    assert!(bursts.len() >= 3, "element bursts after 5 h: {bursts:?}");
    let (a, b) = (bursts[0], bursts[bursts.len() - 1]);
    let input = trace.mean_over(&trace.electric_w, a, b);
    let loss = trace.mean_over(&trace.room_heat_w, a, b);
    println!(
        "case=fryer-idle-balance from_s={a:.0} to_s={b:.0} cycles={} input_w={input:.1} \
         loss_w={loss:.1}",
        bursts.len() - 1
    );
    assert!(
        (input - loss).abs() < 0.03 * loss,
        "idle input {input:.1} W must equal the steady loss {loss:.1} W"
    );
    let preheat = trace
        .preheats()
        .next()
        .expect("the fryer reaches its setpoint");
    assert!(preheat > 120.0 && preheat < 1_800.0, "preheat {preheat} s");
    assert!(trace.totals.cycles > 10, "the thermostat cycles at idle");
}

#[test]
fn fryer_recovers_after_a_frozen_load() {
    let mut d = day(1.0 * HOUR, 2.0);
    d.loads = vec![frozen_load(0.5 * HOUR, 0, 3.0)];
    let spec = fryer();
    let trace = run("fryer-3lb-frozen", &DayAppliance::Fryer(spec.clone()), &d);
    let (load, recovery_s, low_k) = trace.recoveries().next().expect("the oil recovers");
    println!(
        "case=fryer-3lb-recovery load={load} recovery_s={recovery_s:.0} low_f={:.1}",
        k_to_f(low_k)
    );
    assert!(
        recovery_s >= 180.0 && recovery_s < 900.0,
        "recovery {recovery_s} s"
    );
    assert!(
        low_k < spec.setpoint_k - 5.0,
        "3 lb of frozen fries pull the oil down ({:.1} F)",
        k_to_f(low_k)
    );
    let end = *trace.medium_k.last().unwrap();
    assert!(
        (end - spec.setpoint_k).abs() < spec.thermostat_differential_k + 1.0,
        "oil back near the setpoint, {:.1} F",
        k_to_f(end)
    );
    assert!(trace.totals.food_kwh > 0.0 && trace.totals.food_water_out_kg > 0.0);
}

#[test]
fn setback_lowers_idle_energy() {
    let appliance = DayAppliance::Fryer(fryer());
    let held = run("fryer-held-4h", &appliance, &day(4.0 * HOUR, 2.0));
    let mut d = day(4.0 * HOUR, 2.0);
    d.setpoints = vec![(0.0, f_to_k(350.0)), (1.0 * HOUR, f_to_k(250.0))];
    let setback = run("fryer-setback-4h", &appliance, &d);
    assert!(
        setback.totals.electric_kwh < held.totals.electric_kwh - 0.5,
        "setback {:.2} kWh against held {:.2} kWh",
        setback.totals.electric_kwh,
        held.totals.electric_kwh
    );
}

#[test]
fn days_are_deterministic() {
    let mut d = day(0.5 * HOUR, 2.0);
    d.loads = vec![frozen_load(900.0, 1, 1.5)];
    let appliance = DayAppliance::Fryer(fryer());
    let a = run("fryer-determinism-a", &appliance, &d);
    let b = run("fryer-determinism-b", &appliance, &d);
    assert_eq!(a, b, "two runs of one day must be identical");
}

/// The F1521 gas reference pot: 13 x 9 in spun aluminium, 6.4 lb, 20 lb of water.
fn stock_pot() -> PotSpec {
    PotSpec {
        water_kg: 20.0 * LB_KG,
        vessel_kg: 6.4 * LB_KG,
        vessel_cp: 0.22 * 4_186.8,
        diameter_m: 13.0 * INCH_M,
        height_m: 9.0 * INCH_M,
        emissivity: 0.07,
    }
}

#[test]
fn sixteen_hour_days_for_fryer_gas_and_induction() {
    // Fryer: on at 06:00, off at 22:00; lunch and dinner rushes drop 1.5 lb of frozen fries
    // every ten minutes, alternating baskets.
    let mut d = day(16.0 * HOUR, 2.0);
    d.on = vec![(0.5 * HOUR, 16.0 * HOUR)];
    let mut k = 0;
    for (from, to) in [(5.0 * HOUR, 7.0 * HOUR), (11.0 * HOUR, 14.0 * HOUR)] {
        let mut t = from;
        while t < to {
            d.loads.push(frozen_load(t, k % 2, 1.5));
            k += 1;
            t += 600.0;
        }
    }
    let fryer_day = run("fryer-16h", &DayAppliance::Fryer(fryer()), &d);
    assert_eq!(fryer_day.recoveries().count(), d.loads.len());

    // Gas: the burner brings the stock pot to the boil at full input, then simmers it at a
    // tenth of full input for a six-hour stock (uncovered, the 20 lb pot boils dry about ten
    // hours in); the 576 Btu/h pilot of the F1521 reference burns all day.
    let mut g = day(16.0 * HOUR, 10.0);
    g.on = vec![(1.0 * HOUR, 7.0 * HOUR)];
    g.settings = vec![(0.0, 1.0), (1.0 * HOUR + 1_200.0, 0.1)];
    let gas_hob = |burner| DayAppliance::GasHob {
        input_hhv_w: 29_296.0 * 1_055.055_852_62 / 3_600.0,
        pilot_hhv_w: 576.0 * 1_055.055_852_62 / 3_600.0,
        pot: stock_pot(),
        burner,
    };
    let gas_day = run("gas-open-top-16h", &gas_hob(HobBurner::default()), &g);
    assert!(
        gas_day.totals.standby_gas_therm > 0.0,
        "the pilot burns while off"
    );
    assert!(gas_day.totals.flue_kwh > 0.0);

    // The same day on each other burner head and fuel `fs-gas` models (ungraded: no reference
    // measured them). Each fires the same input, so its heat into the pot, how soon the pot
    // boils and what its exhaust carries come from its own flame and heat transfer. Printed, not
    // asserted: these are model outputs with nothing measured to hold them to.
    for (case, style, fuel) in [
        (
            "gas-open-top-propane-16h",
            BurnerStyle::OpenTop,
            BurnerFuel::Propane,
        ),
        ("gas-sealed-16h", BurnerStyle::Sealed, BurnerFuel::Methane),
        (
            "gas-infrared-16h",
            BurnerStyle::Infrared,
            BurnerFuel::Methane,
        ),
        (
            "gas-infrared-propane-16h",
            BurnerStyle::Infrared,
            BurnerFuel::Propane,
        ),
    ] {
        let day = run(case, &gas_hob(HobBurner { style, fuel }), &g);
        let (a, b) = (gas_day.totals, day.totals);
        let (xa, xb) = (
            a.burner_exhaust.expect("an open top's exhaust"),
            b.burner_exhaust.expect("a gas hob's exhaust"),
        );
        println!(
            "case={case}-against-open-top therm={:.4}->{:.4} preheat_kwh={:.3}->{:.3} \
             pot_kwh={:.3}->{:.3} boiled_kg={:.3}->{:.3} co2_kg={:.3}->{:.3} \
             h2o_kg={:.3}->{:.3}",
            a.gas_therm,
            b.gas_therm,
            a.preheat_kwh,
            b.preheat_kwh,
            a.food_kwh,
            b.food_kwh,
            a.boiled_off_kg,
            b.boiled_off_kg,
            xa.co2_kg,
            xb.co2_kg,
            xa.h2o_kg,
            xb.h2o_kg,
        );
        assert!(xb.co2_kg > 0.0 && xb.h2o_kg > 0.0, "{case}: {xb:?}");
        assert!(
            b.food_kwh > 0.0 && b.boiled_off_kg > 0.0,
            "{case}: the pot boiled"
        );
    }

    // Induction: hold a pot of water at 185 F for sauces, 3 K proportional band.
    let mut i = day(16.0 * HOUR, 10.0);
    i.setpoints = vec![(0.0, f_to_k(185.0))];
    let induction_on = |material| DayAppliance::InductionHob {
        input_w: 2_600.0,
        supply_v: 208.0,
        band_k: 3.0,
        pot: PotSpec {
            emissivity: 0.17,
            ..stock_pot()
        },
        pan: PanBase {
            material,
            diameter_m: None,
        },
    };
    let induction_day = run(
        "induction-hold-16h",
        &induction_on(PanMaterial::TriPlyStainless),
        &i,
    );
    let held = induction_day.mean_over(&induction_day.medium_k, 4.0 * HOUR, 16.0 * HOUR);
    assert!(
        (held - f_to_k(185.0)).abs() < 3.0,
        "the hob holds its setpoint, {:.1} F",
        k_to_f(held)
    );

    // The same hold on a cast-iron pan (ungraded: no reference measured it). It holds the same
    // setpoint; the coil's coupling with the pan sets what the hold draws. A pure aluminium pan
    // trips the inverter's cutout, so its day is refused, naming the pan.
    let iron_day = run(
        "induction-hold-cast-iron-16h",
        &induction_on(PanMaterial::CastIron),
        &i,
    );
    let iron_held = iron_day.mean_over(&iron_day.medium_k, 4.0 * HOUR, 16.0 * HOUR);
    println!(
        "case=induction-hold-cast-iron-against-tri-ply kwh={:.3}->{:.3} preheat_kwh={:.3}->{:.3} \
         held_f={:.2}->{:.2}",
        induction_day.totals.electric_kwh,
        iron_day.totals.electric_kwh,
        induction_day.totals.preheat_kwh,
        iron_day.totals.preheat_kwh,
        k_to_f(held),
        k_to_f(iron_held)
    );
    assert!(
        (iron_held - f_to_k(185.0)).abs() < 3.0,
        "the hob holds its setpoint under cast iron, {:.1} F",
        k_to_f(iron_held)
    );
    let err = with_cx(1_361, |cx| {
        run_day(&induction_on(PanMaterial::PureAluminum), &i, cx)
    })
    .expect_err("a pure aluminium pan trips the cutout");
    println!("case=induction-hold-pure-aluminium refused={err}");
    assert!(err.starts_with("pure aluminium pan: "), "{err}");
}
