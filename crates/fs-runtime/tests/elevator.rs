//! O3b's catch as a gallery assembly (`examples/assemblies/elevator.fsim`, O4f2 of
//! `frankensim-rc-1109-root-3gc12.13.1`): lowered by the owner registry, the catch fs-system's
//! `pawl_catch` builds by hand (`otis/hand.rs`), on the same plan (`otis/plan.rs`).
//!
//! The receipts are O3b's constants: the cards' masses, inertia, moduli and friction bit for bit,
//! the geometry to roundoff (its decimals were printed from this platform's sines). At `dt` and
//! `dt / 2` one loop (`hand::watch`) steps both systems and checks each step's closures, the fall,
//! the rail's heat and the ledger at the arrest; the lowered run's events and arrest fall in the
//! hand-built run's steps, before the cut nothing moves, and the impact passes `second_order`.
//! The patent's toggles are edits of the file's text. The runs are not equal bit for bit: the
//! lowered contact solves stop at 64 iterations (O3b's at 100) and the rope's at 1e-12 N (O3b's
//! at 1e-9 N, the file's Hertz contacts' `:force-tolerance`), the lowered heat goes to ambient
//! sinks (O3b's to one capacity), a `.fsim` sets no `SolveConfig` (O3b's rope run sets 1e-12),
//! and the file's geometry is decimal.

use std::collections::BTreeMap;

use fs_fsim::{PackCatalog, admit_assembly_source};
use fs_system::elements::{Motion, Pose, PoseGap};
use fs_system::{LoweredSystem, LoweringRegistry, ParameterProvenance};

#[allow(dead_code)]
#[path = "../../fs-system/tests/otis/hand.rs"]
mod hand;
#[allow(dead_code)]
#[path = "../../fs-system/tests/otis/plan.rs"]
mod plan;

use hand::{Catch, Edits, SOLVE, catch, watch};
use plan::{
    ARM_M, DEPTH_M, DT_S, G_M_S2, HEEL_M, INNER_M, LEAF_N_M_RAD, LEVER_M, MASS_KG, MU_K, MU_S,
    NORMAL_N, OUTER_M, PAWL_KG_M2, RETRACT, RETRACTED, ROPE, STOP_LAW, STRUT, TEETH, TOOTH_LAW,
    e_star, hung, plan, release, second_order, top_m,
};

const ELEVATOR: &str = include_str!("../../../examples/assemblies/elevator.fsim");
const PACKS: [&[u8]; 3] = [
    include_bytes!("../../../examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk"),
    include_bytes!(
        "../../../examples/assemblies/packs/wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk"
    ),
    include_bytes!(
        "../../../examples/assemblies/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk"
    ),
];
/// The rope's tie on the pawl, as the file writes it.
const TIE: &str = "(0m 0.004126678074548392m -0.002823212366975177m)";
const ALL: Edits = Edits {
    rope: true,
    leaf: true,
    pawl: true,
};

fn lower(text: &str) -> LoweredSystem {
    let catalog = PackCatalog::from_raw_bytes(&PACKS).unwrap();
    let admitted = admit_assembly_source(text.as_bytes(), &catalog).unwrap();
    let mut registry = LoweringRegistry::with_kernel_defaults();
    fs_system::lowering::owners::register_owner_defaults(&mut registry);
    let lowered = registry.lower(&admitted.draft, &admitted.card_store);
    lowered.unwrap()
}

/// Every receipt value, by item and parameter (`pin.moment_of_inertia`).
fn receipts(lowered: &LoweredSystem) -> BTreeMap<String, f64> {
    let mut all = BTreeMap::new();
    let mut add = |item: &str, sources: &[ParameterProvenance]| {
        for p in sources {
            let name = format!("{item}.{}", p.parameter);
            assert!(all.insert(name.clone(), p.value).is_none(), "{name} twice");
        }
    };
    let r = &lowered.receipt;
    for c in &r.components {
        add(&c.part_name, &c.parameter_sources);
    }
    for j in &r.joints {
        add(&j.joint_name, &j.parameter_sources);
    }
    for i in &r.interfaces {
        add(&i.interface_name, &i.parameter_sources);
    }
    all
}

/// The lowered catch of `text` for `watch`, in `hand::assemble`'s slots, its gaps rebuilt from
/// their receipts (the plates' and stops' faces cut to their boxes).
fn lowered(text: &str, edits: Edits) -> Catch {
    let lowered = lower(text);
    let got = receipts(&lowered);
    let mut items = Vec::new();
    if edits.pawl {
        items.push((2, "strut".to_owned()));
        items.extend((0..TEETH).map(|k| (3 + k, format!("plate{k}"))));
        items.push((RETRACT, "retract".to_owned()));
    }
    items.push((ROPE, "rope".to_owned()));
    let node = |name: &str| lowered.node_map[name];
    let (mut nodes, mut shapes) = (Vec::new(), Vec::new());
    for (slot, name) in items {
        let v = |p: &str| got[&format!("{name}.{p}")];
        let pair = |p: &str| [0, 1].map(|i| v(&format!("{p}[{i}]")));
        let names = [
            "pivot_at_s0",
            "slide_axis",
            "tip_offset",
            "face_point",
            "face_normal",
        ];
        let [p0, u, d, a, n] = names.map(pair);
        let mut gap = PoseGap::new(p0, u, d, a, n).unwrap();
        if slot != ROPE {
            let half = v("face_span") / 2.0;
            gap = gap.bounded([-half, half], v("face_depth")).unwrap();
        }
        shapes.push(gap);
        let face = format!("interface.{name}");
        nodes.push((slot, node(&format!("{face}.pose")), node(&face)));
    }
    let fitting = node("fitting");
    let system = lowered.system;
    let start = *system.state::<Pose>(nodes[0].1).unwrap();
    let lift_m = system.state::<Motion>(fitting).unwrap().position_m;
    Catch {
        bodies: [node("platform"), node("interface.shoes")],
        fitting: Some(fitting),
        system,
        nodes,
        shapes,
        start,
        up: -1.0,
        lift_m,
    }
}

/// The receipts hold O3b's constants: what the cards and boxes give bit for bit, the geometry
/// and the hung start within 8 roundoff units of the size of its terms.
#[test]
fn the_receipts_are_o3b_s_constants() {
    let got = receipts(&lower(ELEVATOR));
    let value = |name: &str| match got.get(name) {
        Some(v) => *v,
        None => panic!("{name}: {:?}", got.keys()),
    };
    let [stiffness, fitting_kg, theta, face_m] = hung(true);
    let exact = [
        ("shaft.mass", MASS_KG),
        ("shaft.weight", MASS_KG * G_M_S2),
        ("lift.mass", fitting_kg),
        ("pawl.moment_of_inertia", PAWL_KG_M2),
        ("pin.stiffness", LEAF_N_M_RAD),
        ("pin.rest", 0.0),
        ("rope.rope_stiffness", stiffness),
        ("shoes.normal_force", NORMAL_N),
        ("shoes.static-friction-coefficient.held", MU_S),
        ("shoes.kinetic-friction-coefficient.held", MU_K),
        ("strut.force_tolerance", SOLVE.force_absolute_tolerance_n),
    ];
    let mut laws = Vec::new();
    for (face, law) in [
        ("strut", STOP_LAW),
        ("retract", STOP_LAW),
        ("plate1", TOOTH_LAW),
    ] {
        let names = ["effective_radius", "restitution", "approach_speed"];
        laws.push((format!("{face}.effective_modulus"), e_star()));
        laws.extend(
            names
                .iter()
                .zip(law)
                .map(|(n, x)| (format!("{face}.{n}"), x)),
        );
    }
    let laws = laws.iter().map(|(n, x)| (n.as_str(), *x));
    for (name, want) in exact.into_iter().chain(laws) {
        assert_eq!(
            value(name).to_bits(),
            want.to_bits(),
            "{name}: {} for {want}",
            value(name)
        );
    }
    let ([s3, c3], [s6, c6]) = (
        [STRUT.sin(), STRUT.cos()],
        [RETRACTED.sin(), RETRACTED.cos()],
    );
    let near = [
        ("plate1.tip_offset[0]", -ARM_M * s3, ARM_M),
        ("plate1.tip_offset[1]", -ARM_M * c3, ARM_M),
        ("plate1.face_point[0]", (INNER_M - OUTER_M) / 2.0, OUTER_M),
        ("plate1.face_point[1]", top_m(1), ARM_M),
        ("plate1.face_span", INNER_M + OUTER_M, OUTER_M),
        ("plate1.face_depth", DEPTH_M, DEPTH_M),
        ("strut.tip_offset[0]", HEEL_M * s3, HEEL_M),
        ("strut.tip_offset[1]", HEEL_M * c3, HEEL_M),
        ("retract.tip_offset[0]", HEEL_M * s6, HEEL_M),
        ("retract.tip_offset[1]", HEEL_M * c6, HEEL_M),
        (
            "retract.declared_closure",
            HEEL_M * (theta - RETRACTED).sin(),
            HEEL_M,
        ),
        ("retract.start_turn", theta, 1.0),
        ("rope.tip_offset[0]", LEVER_M * c6, LEVER_M),
        ("rope.tip_offset[1]", -LEVER_M * s6, LEVER_M),
        ("rope.face_point[1]", face_m, 1.0),
    ];
    for (name, want, size) in near {
        let off = value(name) - want;
        assert!(
            off.abs() <= 8.0 * f64::EPSILON * size,
            "{name}: {} for {want}",
            value(name)
        );
    }
}

/// At `dt` and `dt / 2` the lowered catch's events and arrest are the hand-built catch's.
#[test]
fn the_lowered_catch_is_the_hand_built_one_at_both_steps() {
    let releases = [DT_S, DT_S / 2.0].map(release);
    let plans = releases.each_ref().map(|release| plan(release.end));
    let mut runs = Vec::new();
    for (dt, plan) in [DT_S, DT_S / 2.0].into_iter().zip(&plans) {
        let hand = catch(plan, dt, ALL);
        let run = watch(lowered(ELEVATOR, ALL), plan, dt, ALL);
        assert_eq!(
            (run.events, run.arrest),
            (hand.events, hand.arrest),
            "dt {dt}"
        );
        let moved = run.held[0].max(run.held[1]);
        assert!(
            moved <= 1.0e-12 && run.held[2..] == [0.0; 2],
            "dt {dt}: {:?}",
            run.held
        );
        assert!(
            run.deepest_m <= DEPTH_M / 4.0,
            "dt {dt}: {} m",
            run.deepest_m
        );
        println!(
            "dt {dt:e}: events {:?}, arrest {:?}",
            run.events, run.arrest
        );
        runs.push(run);
    }
    second_order([(&plans[0], &runs[0]), (&plans[1], &runs[1])]);
}

/// Without the leaf, or without the pawl (the rope tied to the platform where its tie starts),
/// no plate closes and the rope goes slack.
#[test]
fn without_the_leaf_or_the_pawl_no_plate_closes() {
    let plan = plan(release(DT_S).end);
    let no_leaf = ELEVATOR.replace(" :stiffness 0.05N*m/rad :rest 0rad", "");
    let cut = |at: &str| ELEVATOR.find(at).unwrap();
    let pawl = cut("  (part \"pawl\"")..cut("  (interface \"rope\"");
    assert_eq!(ELEVATOR.matches(TIE).count(), 1);
    let turn = receipts(&lower(ELEVATOR))["rope.start_turn"];
    let (sin, cos) = turn.sin_cos();
    let [x, y] = [LEVER_M * RETRACTED.cos(), -LEVER_M * RETRACTED.sin()];
    let tie = format!("(0m {:?}m {:?}m)", x * cos - y * sin, x * sin + y * cos);
    let no_pawl = [&ELEVATOR[..pawl.start], &ELEVATOR[pawl.end..]].concat();
    let no_pawl = no_pawl
        .replace(":a \"pawl\"", ":a \"platform\"")
        .replace(TIE, &tie);
    let no_leaf_edits = Edits { leaf: false, ..ALL };
    let no_pawl_edits = Edits {
        pawl: false,
        ..no_leaf_edits
    };
    for (text, edits) in [(no_leaf, no_leaf_edits), (no_pawl, no_pawl_edits)] {
        assert_ne!(text, ELEVATOR);
        let run = watch(lowered(&text, edits), &plan, DT_S, edits);
        let none = run.events[1..RETRACT].iter().all(Option::is_none);
        assert!(none && run.events[ROPE].is_some(), "{:?}", run.events);
    }
}
