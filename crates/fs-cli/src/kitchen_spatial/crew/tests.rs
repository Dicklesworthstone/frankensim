//! A kitchen file's crew against the built-in kitchens, and what a layout does to it.

use super::*;
use fs_mbd::kitchen_flow::SpatialSimReport;

fn dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_rush")
}

fn facing_of(rad: f64) -> &'static str {
    [
        ("+x", 0.0),
        ("+y", core::f64::consts::FRAC_PI_2),
        ("-x", core::f64::consts::PI),
        ("-y", -core::f64::consts::FRAC_PI_2),
    ]
    .into_iter()
    .find(|(_, angle)| (angle - rad).abs() < 1e-9)
    .expect("a direction along the walls")
    .0
}

fn mm(m: f64) -> JsonValue {
    num((m * 1e9).round() / 1e6)
}

fn at_mm(p: Vec2) -> JsonValue {
    JsonValue::Array(vec![mm(p.x), mm(p.y)])
}

/// A kitchen file with this floor and this `operation.crew`.
fn file(
    id: &str,
    room: [f64; 3],
    air: [f64; 3],
    stands: &[(&str, &str, Rect, &str)],
    crew: JsonValue,
) -> String {
    let fixtures = stands
        .iter()
        .map(|&(id, archetype, [x0, y0, x1, y1], front)| {
            // The place of a fixture is its front left corner as somebody in front of it sees it.
            let (x, y, width, depth) = match front {
                "+x" => (x1, y0, y1 - y0, x1 - x0),
                "-x" => (x0, y1, y1 - y0, x1 - x0),
                "+y" => (x1, y1, x1 - x0, y1 - y0),
                _ => (x0, y0, x1 - x0, y1 - y0),
            };
            object(vec![
                ("fixture_id", text(id)),
                ("archetype_id", text(archetype)),
                ("heating_source", text("PassiveInsulated")),
                ("rated_power_w", num(0.0)),
                ("x_mm", mm(x)),
                ("y_mm", mm(y)),
                ("width_mm", mm(width)),
                ("depth_mm", mm(depth)),
                ("height_mm", num(900.0)),
                ("front_facing", text(front)),
                ("matdb_card_digests", object(Vec::new())),
                ("si_parameters", object(Vec::new())),
            ])
        });
    let none = || JsonValue::Array(Vec::new());
    let file = object(vec![
        (
            "schema",
            text(crate::kitchen_run::KITCHEN_RUN_REQUEST_SCHEMA),
        ),
        (
            "assembly",
            object(vec![
                ("schema_version", num(1.0)),
                ("assembly_id", text(id)),
                (
                    "shell",
                    object(vec![
                        ("width_mm", mm(room[0])),
                        ("depth_mm", mm(room[1])),
                        ("ceiling_height_mm", mm(room[2])),
                        ("wall_u_value_w_m2_k", num(0.5)),
                        ("slab_temp_k", num(293.15)),
                    ]),
                ),
                (
                    "ambient",
                    object(vec![
                        ("elevation_m", num(0.0)),
                        ("barometric_pressure_pa", num(air[2])),
                        ("barometric_provenance", text("test")),
                        ("t_amb_k", num(air[0])),
                        ("rh_amb", num(air[1])),
                    ]),
                ),
                ("circuits", none()),
                ("gas_headers", none()),
                ("hoods", none()),
                ("walk_ins", none()),
                ("carriers", none()),
                ("fixtures", JsonValue::Array(fixtures.collect())),
                ("vessels", none()),
                ("batches", none()),
                ("gestures", none()),
            ]),
        ),
        ("operation", object(vec![("crew", crew)])),
    ]);
    fs_scenario::kitchen::write_canonical_json(&file).unwrap()
}

/// A built-in kitchen written as a kitchen file.
fn as_file(layout: &KitchenLayout, most_s: f64) -> String {
    let fronts: Vec<Front> = layout
        .fixtures
        .iter()
        .map(|f| {
            Front::of(match facing_of(f.service_facing_rad) {
                "+x" => FixtureFacing::NegX,
                "-x" => FixtureFacing::PosX,
                "+y" => FixtureFacing::NegY,
                _ => FixtureFacing::PosY,
            })
        })
        .collect();
    let rects: Vec<Rect> = layout
        .fixtures
        .iter()
        .map(|f| {
            let (c, l, w) = (
                f.bounds.center,
                f.bounds.half_length_m,
                f.bounds.half_width_m,
            );
            [c.x - l, c.y - w, c.x + l, c.y + w]
        })
        .collect();
    let stands: Vec<(&str, &str, Rect, &str)> = layout
        .fixtures
        .iter()
        .zip(&fronts)
        .zip(&rects)
        .map(|((f, front), &rect)| {
            (
                f.fixture_id.as_str(),
                f.archetype_id.as_str(),
                rect,
                facing_of(angle_of(front.out)),
            )
        })
        .collect();
    let stations = layout
        .fixtures
        .iter()
        .zip(&fronts)
        .zip(&rects)
        .map(|((f, front), &rect)| {
            let mut says = vec![("stand_mm", at_mm(f.service_point))];
            if let Some(door) = layout.doors.iter().find(|d| d.fixture_id == f.fixture_id) {
                let g = &door.geometry;
                let latch = g.tip_at(0.0);
                let (hinge, latch) = (g.hinge.dot(front.along), latch.dot(front.along));
                says.push((
                    "door",
                    object(vec![
                        ("hinge", text(if hinge < latch { "left" } else { "right" })),
                        ("leaf_mm", mm(g.leaf_width_m)),
                        ("opening_height_mm", mm(g.opening_height_m)),
                        (
                            "middle_mm",
                            mm(0.5 * (hinge + latch) - ends(rect, front.along).0),
                        ),
                        ("inside_k", num(door.enclosure_temp_k)),
                        ("inside_rh", num(door.enclosure_rh)),
                        ("curtain_transmission", num(door.curtain_transmission)),
                    ]),
                ));
            }
            (f.fixture_id.as_str(), object(says))
        });
    let people = layout.cooks.iter().map(|c| {
        object(vec![
            ("id", text(&c.cook_id)),
            ("role", text(&c.role)),
            ("at_mm", at_mm(c.start_pos)),
            ("facing", text(facing_of(c.start_theta_rad))),
        ])
    });
    let racks = layout.racks.iter().map(|r| {
        object(vec![
            ("id", text(&r.rack_id)),
            ("at_mm", at_mm(r.start_pos)),
            ("facing", text(facing_of(r.start_theta_rad))),
            ("pans", num(f64::from(r.pan_count))),
        ])
    });
    let work = layout.tasks.iter().map(|t| {
        let mut says = vec![
            ("id", text(&t.task_id)),
            ("dish", text(&t.dish_id)),
            ("who", text(&layout.cooks[t.assigned_cook].cook_id)),
            ("at", text(&t.station_fixture_id)),
            ("takes_s", num(t.process_duration_s)),
            ("from_s", num(t.release_time_s)),
            (
                "after",
                strings(
                    t.predecessors
                        .iter()
                        .map(|&p| layout.tasks[p].task_id.as_str()),
                ),
            ),
            ("carries_kg", num(t.carrying_mass_kg)),
            ("work_height_m", num(t.work_height_m)),
            ("priority", num(f64::from(t.priority))),
            ("leaves", JsonValue::Bool(t.is_dock_out)),
            ("meals", num(f64::from(t.meals_served))),
        ];
        if let Some(rack) = t.rack_id {
            says.push(("rack", text(&layout.racks[rack].rack_id)));
        }
        object(says)
    });
    let crew = object(vec![
        ("people", JsonValue::Array(people.collect())),
        ("walking_m_s", num(layout.cooks[0].max_speed_m_s)),
        ("stations", object(stations.collect())),
        ("racks", JsonValue::Array(racks.collect())),
        ("work", JsonValue::Array(work.collect())),
        ("max_duration_s", num(most_s)),
    ]);
    file(
        &layout.scenario_id,
        [
            layout.room_width_m,
            layout.room_depth_m,
            layout.ceiling_height_m,
        ],
        [
            layout.ambient_temp_k,
            layout.ambient_rh,
            layout.barometric_pressure_pa,
        ],
        &stands,
        crew,
    )
}

/// What the two ways of describing a kitchen have to agree on.
fn numbers(report: &SpatialSimReport) -> [f64; 8] {
    [
        report.completed_tasks as f64,
        report.p50_dock_out_tick as f64,
        report.p95_dock_out_tick as f64,
        report.total_walk_distance_m,
        report.total_aisle_yield_s,
        report.door_conflict_dwell_s,
        report.total_infiltration_btu,
        report.max_penetration_mm,
    ]
}

/// G3: each built-in kitchen, written as a kitchen file, gives the numbers of the built-in one.
#[test]
fn a_built_in_kitchen_written_as_a_file_gives_the_same_numbers() {
    for (preset, aisle_m, most_s) in [
        ("tight_aisle", 0.92, 120.0),
        ("tight_aisle", 1.22, 120.0),
        ("mrkt_1500sqft_3hr", 1.2, 10_800.0),
    ] {
        let built_in = super::super::build_preset_layout(preset, "kitchen", aisle_m, 101_325.0);
        let config = SpatialSimConfig {
            dt_s: 0.25,
            max_duration_s: most_s,
            replay_sample_interval_s: 5.0,
            heatmap_cell_size_m: 0.50,
            nav_grid_cell_m: 0.10,
        };
        let gate = CancelGate::new();
        let direct = simulate_kitchen_spatial(&built_in, config, &gate).unwrap();
        let crew = read(&as_file(&built_in, most_s), &dir()).unwrap();
        let speed = crew.speeds[0];
        let run = crew.run("as planned", speed, None, &gate).unwrap();
        let (a, b) = (numbers(&direct.report), numbers(&run.outcome.report));
        println!("{preset} {aisle_m} m: {a:?} built in, {b:?} from the file");
        for (a, b) in a.into_iter().zip(b) {
            assert!(
                (a - b).abs() <= 1e-6 * a.abs().max(1.0),
                "{preset}: {a} {b}"
            );
        }
        assert_eq!(
            direct.conflict_events.len(),
            run.outcome.conflict_events.len()
        );
    }
}

/// The next of a repeatable row of numbers in `0..below`.
fn next(state: &mut u64, below: u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 33) % below
}

/// Two rows of three stations that face each other across an aisle, three people and thirty jobs that
/// send them from one to another, all drawn from `seed`.
fn two_rows(seed: u64, aisle_m: f64, most_s: f64) -> String {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut stands = Vec::new();
    for (row, front) in ["+y", "-y"].into_iter().enumerate() {
        let mut x = 0.6 + 0.1 * next(&mut state, 6) as f64;
        for _ in 0..3 {
            let width = 0.8 + 0.1 * next(&mut state, 9) as f64;
            let (y0, y1) = if row == 0 {
                (0.0, 0.8)
            } else {
                (0.8 + aisle_m, 1.6 + aisle_m)
            };
            stands.push((
                format!("table-{}", stands.len() + 1),
                [x, y0, x + width, y1],
                front,
            ));
            x += width + 0.1 * next(&mut state, 5) as f64;
        }
    }
    let work = (0..30_u64).map(|job| {
        let station = next(&mut state, stands.len() as u64) as usize;
        object(vec![
            ("who", text(["a", "b", "c"][(job % 3) as usize])),
            ("at", text(&stands[station].0)),
            ("takes_s", num(5.0 + next(&mut state, 20) as f64)),
        ])
    });
    let crew = object(vec![
        (
            "people",
            object(vec![("a", num(1.0)), ("b", num(1.0)), ("c", num(1.0))]),
        ),
        ("walking_m_s", num(1.35)),
        ("work", JsonValue::Array(work.collect())),
        ("max_duration_s", num(most_s)),
    ]);
    let stands: Vec<(&str, &str, Rect, &str)> = stands
        .iter()
        .map(|(id, rect, front)| (id.as_str(), "NSF-WORKTABLE-SS-30X60", *rect, *front))
        .collect();
    file(
        "two_rows",
        [7.0, 1.6 + aisle_m, 3.0],
        [297.15, 0.5, 101_325.0],
        &stands,
        crew,
    )
}

/// Seconds in each other's way in an aisle; waiting for a taken station has nothing to do with it.
fn in_the_aisle(run: &Run) -> f64 {
    run.spots
        .iter()
        .filter(|spot| spot.what == "somebody lets another pass")
        .fold(0.0, |all, spot| all + spot.seconds)
}

/// G3: in twenty random kitchens a wider aisle does not put people in each other's way.
#[test]
fn a_wider_aisle_does_not_put_people_in_each_others_way() {
    let widths = [0.9, 1.2, 1.8];
    let mut all = [0.0; 3];
    for seed in 1..=20 {
        let seconds = widths.map(|aisle_m| {
            let crew = read(&two_rows(seed, aisle_m, 1_800.0), &dir()).unwrap();
            let run = crew
                .run("as planned", 1.35, None, &CancelGate::new())
                .unwrap();
            let report = &run.outcome.report;
            assert_eq!(
                report.completed_tasks,
                30,
                "{seed} {aisle_m}: {}",
                run.line()
            );
            assert!(report.max_penetration_mm < 1e-6, "{seed} {aisle_m}");
            in_the_aisle(&run)
        });
        println!("kitchen {seed}: {seconds:?} s in each other's way at {widths:?} m");
        for (narrow, wide) in [(0, 1), (1, 2)] {
            assert!(
                seconds[wide] <= seconds[narrow],
                "kitchen {seed}: {seconds:?}"
            );
        }
        for (sum, one) in all.iter_mut().zip(seconds) {
            *sum += one;
        }
    }
    println!("all twenty: {all:?} s");
    assert!(all[0] > 2.0 * all[1] && all[1] > 2.0 * all[2], "{all:?}");
}

#[test]
fn an_aisle_too_narrow_for_two_is_named() {
    let crew = read(&two_rows(1, 0.75, 600.0), &dir()).unwrap();
    let run = crew
        .run("as planned", 1.35, None, &CancelGate::new())
        .unwrap();
    assert!(run.outcome.report.completed_tasks < 30);
    let line = run.line();
    assert!(
        line.contains("stuck between table-") && line.contains("750 mm apart"),
        "{line}"
    );
}

/// What reading a crew says when `from` in a good file is `to`.
fn refusal(from: &str, to: &str) -> String {
    let good = two_rows(1, 1.2, 600.0);
    assert!(good.contains(from), "{from}");
    match read(&good.replacen(from, to, 1), &dir()) {
        Ok(_) => panic!("{to} was accepted"),
        Err(why) => why,
    }
}

#[test]
fn a_name_the_kitchen_does_not_have_is_refused_with_the_names_it_has() {
    let why = refusal(r#""at":"table-"#, r#""at":"tabel-"#);
    assert!(
        why.contains("tabel-") && why.contains("table-1, table-2, table-3"),
        "{why}"
    );
    let why = refusal(r#""who":"b""#, r#""who":"cook""#);
    assert!(
        why.contains("\"cook\"") && why.contains("a, a-1, b"),
        "{why}"
    );
    let why = refusal(r#""takes_s""#, r#""take_s""#);
    assert!(why.contains("take_s") && why.contains("takes_s"), "{why}");
    let why = refusal(
        r#""walking_m_s":1.35"#,
        r#""walking_m_s":1.35,"stations":{"oven":{}}"#,
    );
    assert!(why.contains("oven") && why.contains("table-6"), "{why}");
}
