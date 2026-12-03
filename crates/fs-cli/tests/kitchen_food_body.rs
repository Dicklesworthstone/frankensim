//! Food bodies through each kind of surroundings (bead `frankensim-hzfis.2`).
//!
//! Each case runs a load of a `data/matdb/kitchen-v1/foods` card through one boundary kind in
//! the `fs-porous` solver and prints one line: core temperature at fixed times, moisture loss,
//! crust depth, condensate, the solver's worst mass and enthalpy defects, the flux-interface
//! residual and the wall time.
//!
//! The two acceptance cases are a frozen 3/8 in fry in 350 F oil and a 2 in deep pan of tomato
//! sauce cooling in a walk-in from 165 F.

use std::path::{Path, PathBuf};
use std::time::Instant;

use fs_cli::kitchen_appliance::{INCH_M, f_to_k, k_to_f, with_cx};
use fs_cli::kitchen_food::{
    Boundary, ClosureFamily, FoodCard, FoodGeometry, FoodSpec, FoodTrace, Surface, find_food_card,
    run_food_body,
};

const P: f64 = 101_325.0;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn spec(id: &str, family: ClosureFamily, geometry: FoodGeometry, n_cells: usize) -> FoodSpec {
    let (_, text) = find_food_card(&repo_root(), id).expect("card on disk");
    FoodSpec {
        card: FoodCard::parse(id, &text).expect("card parses"),
        family,
        geometry,
        n_cells,
    }
}

fn fry() -> FoodSpec {
    spec(
        "potato-russet-fry-cut",
        ClosureFamily::PlantTissue,
        FoodGeometry::Slab {
            thickness_m: 0.375 * INCH_M,
            area_m2: 0.375 * INCH_M * 3.0 * INCH_M,
            both_faces: true,
        },
        10,
    )
}

#[allow(clippy::too_many_arguments)]
fn case(
    name: &str,
    food: &FoodSpec,
    t0_k: f64,
    mass_kg: f64,
    schedule: &[(f64, Boundary)],
    horizon_s: f64,
    dt_s: f64,
    probes_s: &[f64],
) -> FoodTrace {
    let start = Instant::now();
    let trace = with_cx(2, |cx| {
        run_food_body(food, t0_k, mass_kg, schedule, horizon_s, dt_s, cx)
    })
    .expect(name);
    let wall_ms = start.elapsed().as_millis();
    let at = |s: f64| {
        let i = trace
            .t_s
            .iter()
            .position(|&t| t >= s - 1e-9)
            .unwrap_or(trace.t_s.len() - 1);
        format!("{:.0}s:{:.1}F", s, k_to_f(trace.core_k[i]))
    };
    let flux_residual = (trace.enthalpy_change_j - trace.heat_in_j - trace.stream_enthalpy_in_j)
        .abs()
        / trace.heat_in_j.abs().max(1.0);
    println!(
        "case={name} core=[{}] surface_end_f={:.1} water_loss_pct={:.2} crust_mm={:.2} \
         condensate_g={:.2} oil_g={:.2} heat_kj={:.1} browning={:.3} pasteurization_s={:.1} \
         danger_zone_s={:.0} mass_defect={:.1e} enthalpy_defect={:.1e} flux_residual={:.1e} \
         wall_ms={wall_ms}",
        probes_s
            .iter()
            .map(|&s| at(s))
            .collect::<Vec<_>>()
            .join(" "),
        k_to_f(*trace.surface_k.last().unwrap()),
        100.0 * trace.water_loss_fraction.last().unwrap(),
        trace.crust_mm.last().unwrap(),
        trace.condensate_kg * 1e3,
        trace.oil_in_kg * 1e3,
        trace.heat_in_j / 1e3,
        trace.surface_browning,
        trace.pasteurization_s,
        trace.danger_zone_s,
        trace.max_mass_defect,
        trace.max_enthalpy_defect,
        flux_residual,
    );
    assert!(trace.max_mass_defect < 1e-9, "{name}: mass defect");
    assert!(trace.max_enthalpy_defect < 1e-9, "{name}: enthalpy defect");
    assert!(flux_residual < 1e-9, "{name}: flux interface");
    trace
}

#[test]
fn oil_frozen_fry_in_350f_oil() {
    let trace = case(
        "oil-frozen-fry-3/8in",
        &fry(),
        f_to_k(0.0),
        0.68,
        &[(
            0.0,
            Boundary::all(
                Surface::Oil {
                    t_k: f_to_k(350.0),
                    h_w_m2_k: 900.0,
                },
                P,
            ),
        )],
        180.0,
        1.0,
        &[30.0, 60.0, 120.0, 180.0],
    );
    assert!(
        trace.core_k.last().unwrap() > &f_to_k(190.0),
        "a 3 min fry cooks through"
    );
    assert!(
        *trace.water_loss_fraction.last().unwrap() > 0.05,
        "frying drives water out"
    );
    assert!(trace.heat_in_j > 0.0);
}

#[test]
fn air_chicken_breast_roasting() {
    let breast = spec(
        "chicken-breast-skinless",
        ClosureFamily::Muscle,
        FoodGeometry::Slab {
            thickness_m: 0.025,
            area_m2: 0.012,
            both_faces: true,
        },
        12,
    );
    let trace = case(
        "air-chicken-breast-375f",
        &breast,
        f_to_k(38.0),
        1.0,
        &[(
            0.0,
            Boundary::all(
                Surface::Air {
                    t_k: f_to_k(375.0),
                    rh: 0.05,
                    h_w_m2_k: 35.0,
                },
                P,
            ),
        )],
        1_800.0,
        5.0,
        &[300.0, 900.0, 1_800.0],
    );
    assert!(trace.core_k.last().unwrap() > &f_to_k(120.0));
    assert!(*trace.water_loss_fraction.last().unwrap() > 0.0);
}

#[test]
fn steam_potato_in_a_combi() {
    let potato = spec(
        "potato-yukon-gold",
        ClosureFamily::PlantTissue,
        FoodGeometry::Sphere { radius_m: 0.025 },
        10,
    );
    let trace = case(
        "steam-potato-212f",
        &potato,
        f_to_k(50.0),
        2.0,
        &[(
            0.0,
            Boundary::all(
                Surface::Steam {
                    t_k: f_to_k(212.0),
                    h_w_m2_k: 600.0,
                },
                P,
            ),
        )],
        1_200.0,
        2.0,
        &[300.0, 600.0, 1_200.0],
    );
    assert!(
        *trace.water_loss_fraction.last().unwrap() < 0.0,
        "steam condenses onto a cold potato"
    );
}

#[test]
fn contact_patty_on_a_griddle() {
    let patty = spec(
        "beef-ground-80-20-patty",
        ClosureFamily::Muscle,
        FoodGeometry::Slab {
            thickness_m: 0.5 * INCH_M,
            area_m2: 0.0097,
            both_faces: false,
        },
        12,
    );
    case(
        "contact-patty-griddle-375f",
        &patty,
        f_to_k(38.0),
        2.0,
        &[(
            0.0,
            Boundary {
                inner: Surface::Contact {
                    t_k: f_to_k(375.0),
                    h_c_w_m2_k: 400.0,
                },
                outer: Surface::Air {
                    t_k: f_to_k(90.0),
                    rh: 0.3,
                    h_w_m2_k: 12.0,
                },
                p_pa: P,
            },
        )],
        240.0,
        1.0,
        &[60.0, 120.0, 240.0],
    );
}

#[test]
fn contact_two_inch_sauce_cooling_in_a_walk_in() {
    let sauce = spec(
        "sauce-marinara-tomato",
        ClosureFamily::PlantTissue,
        FoodGeometry::Slab {
            thickness_m: 2.0 * INCH_M,
            area_m2: 0.12,
            both_faces: false,
        },
        16,
    );
    let walk_in = f_to_k(36.0);
    let trace = case(
        "contact-sauce-2in-cooling",
        &sauce,
        f_to_k(165.0),
        5.0,
        &[(
            0.0,
            Boundary {
                inner: Surface::Contact {
                    t_k: walk_in,
                    h_c_w_m2_k: 10.0,
                },
                outer: Surface::Air {
                    t_k: walk_in,
                    rh: 0.85,
                    h_w_m2_k: 10.0,
                },
                p_pa: P,
            },
        )],
        6.0 * 3_600.0,
        30.0,
        &[3_600.0, 7_200.0, 21_600.0],
    );
    assert!(trace.warmest_k.last().unwrap() < &f_to_k(165.0));
}

#[test]
fn headspace_fries_in_a_delivery_box() {
    let box_air = Surface::Headspace {
        volume_m3: 1.5e-3,
        t_k: f_to_k(140.0),
        h_w_m2_k: 8.0,
        exchanges_per_h: 2.0,
        outside_t_k: f_to_k(70.0),
        outside_rh: 0.5,
    };
    let trace = case(
        "headspace-fries-box",
        &fry(),
        f_to_k(190.0),
        0.15,
        &[(0.0, Boundary::all(box_air, P))],
        1_200.0,
        2.0,
        &[300.0, 600.0, 1_200.0],
    );
    assert!(
        trace.condensate_kg > 0.0,
        "steam off hot fries fogs a small box"
    );
}
