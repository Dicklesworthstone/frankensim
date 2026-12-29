//! Cables buried in insulation: the cross-section against Kennelly's closed
//! form, the drawn areas against the stated dimensions, and what more insulation
//! and more heat may do. Every dimension and conductivity is a stated number of
//! this test, not a property of a product.

use core::f64::consts::{FRAC_PI_2, PI};
use fs_conduction::ConductivityTable;
use fs_convection::cable_section::{
    FlatCable, Section, SectionControls, SectionError, SectionFace, SectionPart, SectionProblem,
    SectionReport, SectionShape,
};
use fs_exec::Cx;

const AIR_K: f64 = 300.0;
const CONTROLS: SectionControls = SectionControls {
    chords: 16,
    refinements: 1,
    max_vertices: 60_000,
};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = fs_exec::CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 7,
                kernel_id: 7,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        ))
    })
}

fn k(value: f64) -> ConductivityTable {
    ConductivityTable::declared(value).expect("a conductivity")
}

fn round(name: &str, centre_m: [f64; 2], diameter_m: f64, conductivity: f64) -> SectionPart {
    SectionPart {
        name: name.to_owned(),
        shape: SectionShape::Round {
            centre_m,
            diameter_m,
        },
        conductivity: k(conductivity),
    }
}

fn face(coefficient_w_m2_k: f64) -> SectionFace {
    SectionFace {
        ambient_k: AIR_K,
        coefficient_w_m2_k,
    }
}

fn layer(depth_m: f64, parts: Vec<SectionPart>) -> SectionProblem {
    SectionProblem {
        depth_m,
        insulation: k(0.04),
        lower: face(8.0),
        upper: face(8.0),
        margin_m: 0.3,
        parts,
    }
}

/// A cable whose parts all have room.
fn cable(id: &str) -> FlatCable {
    FlatCable {
        id: id.to_owned(),
        width_m: 0.0110,
        height_m: 0.0052,
        jacket_m: 0.0008,
        conductor_diameter_m: 0.0020,
        insulation_m: 0.0005,
        bare_diameter_m: 0.0020,
        separator_m: 0.0002,
        clearance_m: 0.000_02,
        conductor: k(400.0),
        insulation: k(0.17),
        separator: k(0.10),
        jacket: k(0.17),
        filler: k(0.03),
    }
}

fn solved(problem: &SectionProblem, heat: &[(&str, f64)], cx: &Cx<'_>) -> SectionReport {
    let section = Section::new(cx, problem, &CONTROLS).expect("the section meshes");
    section.solve(cx, heat).expect("the section solves")
}

fn rise(report: &SectionReport, name: &str) -> f64 {
    report.part(name).expect("a part").mean_k - AIR_K
}

#[test]
fn a_buried_conductor_has_kennellys_resistance() {
    // The same cylinder as fs-conduction's own test: arccosh(d/r) / (2 pi k).
    let exact = 15.094_785_326;
    let mut problem = layer(1.6, vec![round("wire", [0.0, 0.1], 0.009, 400.0)]);
    // An almost isothermal lower face. The other sides are far away and closed.
    problem.lower = face(1_000.0);
    problem.upper = face(0.0);
    problem.margin_m = 1.6;
    with_cx(|cx| {
        let report = solved(&problem, &[("wire", 1.0)], cx);
        let value = rise(&report, "wire");
        let off = value / exact - 1.0;
        println!(
            "{{\"suite\":\"fs-convection/cable_section\",\"case\":\"kennelly\",\
             \"resistance_k_m_per_w\":{value},\"relative_error\":{off},\
             \"mesh_change_k\":{},\"vertices\":{}}}",
            report.parts[0].mesh_change_k, report.meshes[1].vertices
        );
        assert!(off.abs() < 1e-2, "{value} is off by {off}");
        assert!(report.heat_balance_w_per_m.abs() < 1e-7);
        assert!((report.lower_w_per_m - 1.0).abs() < 1e-7);
        assert!(report.upper_w_per_m.abs() < 1e-12);
    });
}

#[test]
fn a_cable_is_drawn_with_its_stated_dimensions() {
    let parts = cable("a").parts([0.0, 0.05], 0.3).expect("the cable");
    let problem = layer(0.1, parts);
    let circle = |d: f64| PI * d * d / 4.0;
    let flat = |w: f64, h: f64| h * (w - h) + circle(h);
    // By hand from the dimensions in `cable`.
    let expected = [
        ("a:jacket", flat(0.0110, 0.0052) - flat(0.0094, 0.0036)),
        (
            "a:filler",
            flat(0.0094, 0.0036) - 2.0 * circle(0.0030) - circle(0.0024),
        ),
        ("a:insulation-1", circle(0.0030) - circle(0.0020)),
        ("a:conductor-1", circle(0.0020)),
        ("a:insulation-2", circle(0.0030) - circle(0.0020)),
        ("a:conductor-2", circle(0.0020)),
        ("a:separator", circle(0.0024) - circle(0.0020)),
        ("a:bare", circle(0.0020)),
    ];
    with_cx(|cx| {
        let once = solved(&problem, &[], cx);
        let controls = SectionControls {
            refinements: 2,
            ..CONTROLS
        };
        let section = Section::new(cx, &problem, &controls).expect("two refinements");
        let twice = section.solve(cx, &[]).expect("no heat");
        assert_eq!(once.parts.len(), expected.len());
        for ((name, area), (one, two)) in expected.iter().zip(once.parts.iter().zip(&twice.parts)) {
            assert_eq!(one.name, *name);
            assert!((one.outline_area_m2 / area - 1.0).abs() < 1e-9, "{name}");
            // A polygon of twice as many sides is four times closer.
            let miss = [one, two].map(|part| (part.area_m2 / area - 1.0).abs());
            println!(
                "{{\"suite\":\"fs-convection/cable_section\",\"case\":\"area\",\
                 \"part\":\"{name}\",\"area_m2\":{area},\"relative_miss\":[{},{}]}}",
                miss[0], miss[1]
            );
            assert!(miss[1] < 6e-3, "{name} misses by {miss:?}");
            assert!(miss[1] < 0.3 * miss[0], "{name}: {miss:?}");
            // Without heat every part takes the air's temperature.
            assert!((one.mean_k - AIR_K).abs() < 1e-7);
        }
    });
}

#[test]
fn deeper_insulation_never_lowers_a_temperature() {
    with_cx(|cx| {
        let mut last = 0.0;
        for depth_m in [0.1, 0.15, 0.25, 0.4] {
            let cable = cable("a");
            let parts = cable.parts([0.0, 0.05], 0.0).expect("the cable");
            let [one, two] = cable.conductors();
            let report = solved(&layer(depth_m, parts), &[(&one, 3.0), (&two, 3.0)], cx);
            let warmest = rise(&report, &one).max(rise(&report, &two));
            println!(
                "{{\"suite\":\"fs-convection/cable_section\",\"case\":\"depth\",\
                 \"depth_m\":{depth_m},\"rise_k\":{warmest},\"mesh_change_k\":{},\
                 \"lower_w_per_m\":{},\"upper_w_per_m\":{}}}",
                report.part(&one).unwrap().mesh_change_k,
                report.lower_w_per_m,
                report.upper_w_per_m
            );
            assert!(
                warmest > last,
                "{depth_m} m of insulation: {warmest} K after {last} K"
            );
            assert!(report.heat_balance_w_per_m.abs() < 1e-6);
            // The two conductors lie alike in a level cable, and the bare one between them is no
            // warmer than they are.
            assert!((rise(&report, &one) / rise(&report, &two) - 1.0).abs() < 2e-3);
            assert!(rise(&report, "a:bare") < warmest);
            last = warmest;
        }
    });
}

#[test]
fn heat_in_more_cables_never_cools_any_of_them() {
    let cables = ["a", "b", "c"].map(cable);
    let parts = cables
        .iter()
        .zip([0.044, 0.050, 0.056])
        .flat_map(|(cable, y)| cable.parts([0.0, y], 0.0).expect("a cable"))
        .collect();
    let problem = layer(0.1, parts);
    with_cx(|cx| {
        // One set of meshes, so only the heat differs. The comparisons hold on
        // any mesh, and the ten solves take a fraction of the time on coarse ones.
        let coarse = SectionControls {
            chords: 8,
            ..CONTROLS
        };
        let section = Section::new(cx, &problem, &coarse).expect("the bundle meshes");
        let names: Vec<_> = cables.iter().flat_map(FlatCable::conductors).collect();
        let loaded = |count: usize| {
            let heat: Vec<_> = names[..2 * count]
                .iter()
                .map(|n| (n.as_str(), 3.0))
                .collect();
            section.solve(cx, &heat).expect("the bundle solves")
        };
        let reports = [1, 2, 3].map(loaded);
        for pair in reports.windows(2) {
            for (fewer, more) in pair[0].parts.iter().zip(&pair[1].parts) {
                assert!(more.mean_k > fewer.mean_k, "{}", more.name);
                assert!(more.hottest_k > fewer.hottest_k, "{}", more.name);
            }
        }
        // The cable in the middle is the warmest of three equal ones.
        let warmest = |id: &str| rise(&reports[2], &format!("{id}:conductor-1"));
        println!(
            "{{\"suite\":\"fs-convection/cable_section\",\"case\":\"bundle\",\
             \"alone_k\":{},\"three_k\":[{},{},{}],\"vertices\":{}}}",
            rise(&reports[0], "a:conductor-1"),
            warmest("a"),
            warmest("b"),
            warmest("c"),
            reports[2].meshes[1].vertices
        );
        assert!(warmest("b") > warmest("a") && warmest("b") > warmest("c"));

        // Heat in one conductor warms another as much as the reverse. On a mesh
        // that holds up to the little heat that enters the elements around the
        // conductor, whose mean leaves them out: 5e-6 here, and less on finer meshes.
        let one = |from: &str, to: &str| {
            let report = section.solve(cx, &[(from, 1.0)]).expect("one conductor");
            rise(&report, to)
        };
        let there = one("a:conductor-1", "c:conductor-2");
        let back = one("c:conductor-2", "a:conductor-1");
        assert!(there > 0.0);
        assert!((there / back - 1.0).abs() < 2e-5, "{there} against {back}");
    });
}

#[test]
fn a_conductivity_that_rises_lies_between_its_ends() {
    let parts = || {
        cable("a")
            .parts([0.0, 0.05], FRAC_PI_2)
            .expect("a cable on edge")
    };
    let heat = [("a:conductor-1", 6.0), ("a:conductor-2", 6.0)];
    with_cx(|cx| {
        let mut problem = layer(0.1, parts());
        let with = |insulation: ConductivityTable, problem: &mut SectionProblem| {
            problem.insulation = insulation;
            rise(&solved(problem, &heat, cx), "a:conductor-1")
        };
        let low = with(k(0.04), &mut problem);
        let high = with(k(0.06), &mut problem);
        let knots = vec![(AIR_K, 0.04), (AIR_K + 200.0, 0.06)];
        let rising = ConductivityTable::declared_curve(knots).expect("a curve");
        let between = with(rising, &mut problem);
        assert!(high < between && between < low, "{high} {between} {low}");

        // A table that ends below the temperatures the solution needs refuses.
        let short = vec![(AIR_K - 10.0, 0.04), (AIR_K + 5.0, 0.041)];
        problem.insulation = ConductivityTable::declared_curve(short).expect("a curve");
        let section = Section::new(cx, &problem, &CONTROLS).expect("the section meshes");
        let refusal = section.solve(cx, &heat).expect_err("outside the table");
        assert!(matches!(refusal, SectionError::Conduction(_)), "{refusal}");
    });
}

#[test]
fn parts_that_touch_are_drawn_apart_or_refused() {
    // The coverings touch the jacket and each other: 5.0 - 2 x 1.0 = 3.0 mm.
    let mut touching = cable("a");
    touching.height_m = 0.0050;
    touching.jacket_m = 0.0010;
    touching.width_m = 0.0084 + 0.0020;
    let parts = touching
        .parts([0.0, 0.05], 0.0)
        .expect("drawn a little smaller");
    let diameter = |name: &str| {
        let part = parts.iter().find(|part| part.name == name).expect("a part");
        let SectionShape::Round { diameter_m, .. } = part.shape else {
            panic!("{name} is round");
        };
        diameter_m
    };
    // 0.04 mm less for the jacket on both sides, which leaves the row enough room.
    assert!((diameter("a:insulation-1") - 0.002_96).abs() < 1e-12);
    assert!((diameter("a:separator") - 0.0024).abs() < 1e-12);
    assert!((diameter("a:conductor-1") - 0.0020).abs() < 1e-15);

    touching.clearance_m = 0.0002;
    let refusal = touching
        .parts([0.0, 0.05], 0.0)
        .expect_err("too much to take away");
    // 0.2 mm of the insulation would go and 0.125 mm may.
    let SectionError::DoesNotFit { cable, short_m } = refusal else {
        panic!("{refusal}");
    };
    assert_eq!(cable, "a");
    assert!(short_m > 0.000_075 - 1e-12, "{short_m}");
}

#[test]
fn sections_that_mean_nothing_are_refused() {
    let wire = |name: &str, y: f64| round(name, [0.0, y], 0.004, 400.0);
    with_cx(|cx| {
        let refusal =
            |problem: &SectionProblem| Section::new(cx, problem, &CONTROLS).expect_err("a refusal");
        // Crossing, touching from outside and touching from inside.
        for (y, gap) in [(0.052, -0.002), (0.054, 0.0)] {
            let problem = layer(0.1, vec![wire("a", 0.05), wire("b", y)]);
            let SectionError::TooClose {
                first,
                second,
                gap_m,
            } = refusal(&problem)
            else {
                panic!("parts {gap} m apart");
            };
            assert_eq!([first, second], ["a", "b"]);
            assert!((gap_m - gap).abs() < 1e-12, "{gap_m}");
        }
        let mut inner = wire("b", 0.051);
        inner.shape = SectionShape::Round {
            centre_m: [0.0, 0.051],
            diameter_m: 0.002,
        };
        let problem = layer(0.1, vec![wire("a", 0.05), inner]);
        assert!(matches!(refusal(&problem), SectionError::TooClose { .. }));

        let outside = refusal(&layer(0.1, vec![wire("a", 0.001)]));
        assert_eq!(
            outside,
            SectionError::OutsideLayer {
                part: "a".to_owned()
            }
        );

        let twins = layer(0.1, vec![wire("a", 0.03), wire("a", 0.06)]);
        let mut closed = layer(0.1, vec![wire("a", 0.05)]);
        closed.lower = face(0.0);
        closed.upper = face(0.0);
        let empty = layer(0.1, Vec::new());
        for problem in [twins, closed, empty] {
            assert!(matches!(refusal(&problem), SectionError::Invalid { .. }));
        }

        let section = Section::new(cx, &layer(0.1, vec![wire("a", 0.05)]), &CONTROLS).unwrap();
        let heat = |heat: &[(&str, f64)]| section.solve(cx, heat).expect_err("a refusal");
        let unknown = SectionError::NoSuchPart {
            name: "b".to_owned(),
        };
        assert_eq!(heat(&[("b", 1.0)]), unknown);
        for wrong in [
            &[("a", -1.0)][..],
            &[("a", 1.0), ("a", 1.0)],
            &[("a", f64::NAN)],
        ] {
            assert!(matches!(heat(wrong), SectionError::Invalid { .. }));
        }
    });
}
