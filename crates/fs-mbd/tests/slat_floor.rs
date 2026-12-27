//! A walking floor under a load of refuse: what comes out must not have been put in.
//!
//! The drive is the KEITH Workhorse of its operation manual: three cylinders of 102 mm bore and 200 mm stroke, at
//! most 110 L/min and 210 bar, "recommended maximum speed of 2.6 m/min". The 45 mm rod and the 400 kg of slats and
//! cross-drive in a group are measured off a drawing. The friction coefficients are assumed. No test compares a
//! result with either.
use fs_mbd::slat_floor::{
    SlatFloor, SlatFloorCard, SlatFloorError, SlatFloorLoad, SlatFloorReading, SlatPhase,
};

const G: f64 = 9.806_65;
const DT: f64 = 0.002;
const BORE_AREA: f64 = core::f64::consts::PI * 0.102 * 0.102 / 4.0;
const ROD_AREA: f64 = core::f64::consts::PI * 0.045 * 0.045 / 4.0;

fn drive() -> SlatFloorCard {
    SlatFloorCard {
        group_mass_kg: 400.0,
        bearing_friction: [0.15; 3],
        load_friction: 0.4,
        stroke_m: 0.2,
        draw_area_m2: BORE_AREA,
        carry_area_m2: BORE_AREA - ROD_AREA,
        pump_flow_m3_s: 0.110 / 60.0,
        relief_pressure_pa: 21.0e6,
        oil_volume_m3: 0.004,
        oil_bulk_modulus_pa: 1.4e9,
    }
}
/// Twenty-two tonnes of refuse in a 48 ft trailer.
fn refuse() -> SlatFloorLoad {
    SlatFloorLoad {
        density_kg_m3: 260.0,
        length_m: 14.3,
        width_m: 2.47,
        height_m: 2.4,
        lateral_ratio: 0.4,
        wall_friction: 0.3,
    }
}
fn floor(card: SlatFloorCard, load: SlatFloorLoad) -> SlatFloor {
    SlatFloor::new(card, load).unwrap()
}
/// Step until the floor has carried and come round to its first group again, and say how long that took.
fn cycle(floor: &mut SlatFloor, mut each: impl FnMut(SlatFloorReading, SlatFloorReading)) -> f64 {
    let mut time = 0.0;
    let mut before = floor.reading();
    loop {
        let after = floor.step(DT).unwrap();
        each(before, after);
        time += DT;
        if before.phase == SlatPhase::Carry && after.phase == SlatPhase::Draw(0) {
            return time;
        }
        before = after;
        assert!(time < 120.0, "the floor stopped: {after:?}");
    }
}
/// Metres a minute over the third to the fifth cycle.
fn pace(card: SlatFloorCard, load: SlatFloorLoad) -> f64 {
    let mut floor = floor(card, load);
    for _ in 0..2 {
        cycle(&mut floor, |_, _| {});
    }
    let from = floor.reading().carried_m;
    let time: f64 = (0..3).map(|_| cycle(&mut floor, |_, _| {})).sum();
    60.0 * (floor.reading().carried_m - from) / time
}

#[test]
fn the_oil_sets_the_pace_and_the_maker_agrees() {
    let speed = pace(drive(), refuse());
    println!("110 L/min moves the load at {speed:.3} m/min");
    assert!(
        (speed / 2.6 - 1.0).abs() < 0.06,
        "{speed} m/min against 2.6"
    );
    // "For faster (un)loading, the oil flow must be increased; pressure has no influence on (un)loading time."
    let mut half = drive();
    half.pump_flow_m3_s *= 0.5;
    let slow = pace(half, refuse());
    assert!((speed / slow - 2.0).abs() < 0.04, "{speed} and {slow}");
    let mut strong = drive();
    strong.relief_pressure_pa *= 1.5;
    assert!((pace(strong, refuse()) / speed - 1.0).abs() < 1.0e-6);
}

#[test]
fn the_load_waits_for_the_whole_floor() {
    let mut floor = floor(drive(), refuse());
    cycle(&mut floor, |_, _| {});
    let start = floor.reading().carried_m;
    let mut order = Vec::new();
    let mut while_drawing = 0.0_f64;
    cycle(&mut floor, |before, after| {
        if order.last() != Some(&before.phase) {
            order.push(before.phase);
        }
        if let SlatPhase::Draw(k) = before.phase {
            while_drawing += (after.carried_m - before.carried_m).abs();
            for other in (0..3).filter(|other| *other != k) {
                assert_eq!(before.drawn_m[other], after.drawn_m[other]);
            }
        }
    });
    let [first, second, third] = [0, 1, 2].map(SlatPhase::Draw);
    assert_eq!(order, [first, second, third, SlatPhase::Carry]);
    // It coasts a millimetre or so on to the first draw, and then stands.
    assert!(while_drawing < 0.003, "crept {while_drawing} m");
    let moved = floor.reading().carried_m - start;
    assert!(
        (moved - 0.2).abs() < 0.004,
        "a 200 mm stroke moved it {moved} m"
    );
}

#[test]
fn drawing_a_third_back_takes_more_pressure_than_moving_the_load() {
    // "Less pressure is required to move the load than to pull the slats 1/3 at a time under the load."
    let card = drive();
    let mut floor = floor(card, refuse());
    cycle(&mut floor, |_, _| {});
    let mut draw = [0.0; 3];
    let mut carry = 0.0;
    let (mut draw_weight, mut carry_weight) = (0.0, 0.0);
    cycle(&mut floor, |before, after| {
        let mid = |k: usize| (0.09..0.11).contains(&after.drawn_m[k]);
        match before.phase {
            SlatPhase::Draw(k) if mid(k) => {
                draw[k] = after.pressure_pa;
                draw_weight = after.load_kg * G;
            }
            SlatPhase::Carry if mid(0) => {
                carry = after.pressure_pa;
                carry_weight = after.load_kg * G;
            }
            _ => {}
        }
    });
    // Statics by hand. One group drags under a third of the load and over its bearings. All three together push the
    // bearings and the walls, and the load rides free.
    let slats = card.group_mass_kg * G;
    let by_hand = (0.4 * draw_weight / 3.0 + 0.15 * (draw_weight / 3.0 + slats)) / BORE_AREA;
    for p in draw {
        assert!((p / by_hand - 1.0).abs() < 0.01, "{p} against {by_hand} Pa");
    }
    let walls = 0.3 * 0.4 * 2.4 / 2.47;
    let by_hand = (0.15 * (carry_weight + 3.0 * slats) + walls * carry_weight)
        / (3.0 * (BORE_AREA - ROD_AREA));
    assert!(
        (carry / by_hand - 1.0).abs() < 0.01,
        "{carry} against {by_hand} Pa"
    );
    println!(
        "draw {:.1} bar, carry {:.1} bar",
        draw[0] / 1.0e5,
        carry / 1.0e5
    );
    assert!(draw[0] > carry);
}

#[test]
fn the_drag_of_a_load_brings_the_groups_forward_together() {
    // "When empty, some trailers will cycle in sequence forward 1-2-3, then back 3-2-1, (Instead of all slats moving
    // back together) ... When a load is put on a trailer, the drag will cause the floor to sequence properly."
    let mut uneven = drive();
    uneven.bearing_friction = [0.20, 0.15, 0.10];
    let spread = |load: SlatFloorLoad| {
        let mut floor = floor(uneven, load);
        let mut widest = 0.0_f64;
        let mut home = Vec::new();
        cycle(&mut floor, |before, after| {
            if before.phase != SlatPhase::Carry {
                return;
            }
            let [a, b, c] = after.drawn_m;
            widest = widest.max(a.max(b).max(c) - a.min(b).min(c));
            for k in 0..3 {
                if after.drawn_m[k] == 0.0 && !home.contains(&k) {
                    home.push(k);
                }
            }
        });
        (widest, home)
    };
    let (loaded, _) = spread(refuse());
    // They part a few millimetres while the load is still being brought up to speed.
    assert!(loaded < 0.02, "loaded groups drift {loaded} m apart");
    let mut dust = refuse();
    dust.density_kg_m3 = 0.01;
    let (empty, home) = spread(dust);
    assert!(empty > 0.15, "empty groups stay within {empty} m");
    assert_eq!(home, [2, 1, 0]);
}

#[test]
fn too_much_load_opens_the_relief_valve_and_nothing_moves() {
    let mut heavy = refuse();
    heavy.density_kg_m3 *= 6.0;
    let mut floor = floor(drive(), heavy);
    for _ in 0..5_000 {
        floor.step(DT).unwrap();
    }
    let (now, work) = (floor.reading(), floor.work());
    assert_eq!(now.phase, SlatPhase::Draw(0));
    assert_eq!(now.pressure_pa, 21.0e6);
    assert!(
        now.drawn_m[0] < 1.0e-6 && now.carried_m.abs() < 1.0e-6,
        "{now:?}"
    );
    assert!(work.relief_j > 0.99 * work.pump_j, "{work:?}");
}

#[test]
fn a_load_jammed_between_the_walls_stays_and_the_floor_slides_under_it() {
    let mut jammed = refuse();
    jammed.lateral_ratio = 1.0;
    jammed.wall_friction = 0.8;
    assert!(jammed.wall_share() > drive().load_friction);
    let mut floor = floor(drive(), jammed);
    for _ in 0..3 {
        cycle(&mut floor, |_, _| {});
    }
    assert!(floor.reading().carried_m < 1.0e-6, "{:?}", floor.reading());
}

#[test]
fn the_pumps_work_is_all_accounted_for() {
    let mut floor = floor(drive(), refuse());
    for _ in 0..5 {
        cycle(&mut floor, |_, _| {});
    }
    let work = floor.work();
    let heat = work.bearing_j + work.slip_j + work.wall_j + work.relief_j;
    println!("{work:?}");
    assert!(work.bearing_j > 0.0 && work.slip_j > 0.0 && work.wall_j > 0.0);
    // The rest is oil let go under pressure at the switch, and slats and load brought to a stop.
    let rest = (work.pump_j - heat) / work.pump_j;
    assert!(
        (0.0..0.02).contains(&rest),
        "{rest} of the work is unexplained"
    );
}

#[test]
fn the_trailer_empties_and_shorter_steps_agree() {
    let run = |dt: f64| {
        let mut floor = floor(drive(), refuse());
        let mut time = 0.0;
        while floor.reading().load_kg > 0.0 {
            floor.step(dt).unwrap();
            time += dt;
            assert!(time < 1_000.0);
        }
        // It runs on with nothing on it.
        for _ in 0..2_000 {
            floor.step(dt).unwrap();
        }
        assert_eq!(floor.reading().carried_m, 14.3);
        time
    };
    let (long, short) = (run(0.004), run(0.002));
    println!("48 ft empties in {:.1} s and {:.1} s", long, short);
    assert!((long / short - 1.0).abs() < 0.005, "{long} and {short}");
}

#[test]
fn unphysical_floors_loads_and_steps_are_refused() {
    let bad = SlatFloorCard {
        pump_flow_m3_s: 0.0,
        ..drive()
    };
    assert!(matches!(
        SlatFloor::new(bad, refuse()),
        Err(SlatFloorError::InvalidCard(_))
    ));
    let bad = SlatFloorLoad {
        density_kg_m3: f64::NAN,
        ..refuse()
    };
    assert!(matches!(
        SlatFloor::new(drive(), bad),
        Err(SlatFloorError::InvalidLoad(_))
    ));
    let mut floor = floor(drive(), refuse());
    let before = floor.reading();
    for dt in [0.0, -0.001, f64::NAN, 0.1] {
        assert_eq!(floor.step(dt), Err(SlatFloorError::InvalidStep));
    }
    assert_eq!(floor.reading(), before);
}
