//! `examples/assemblies/planar_four_bar_linkage.fsim` through the embeddable runtime
//! (feature `machine-slices`; bead `frankensim-bpt9k`).
//!
//! The file states link lengths, a launch spin, a coupler stiffness and a pivot drag. It states no
//! rocker motion. Everything below is recomputed from the probes and the vector loop
//! `l2 e^{i th2} + l3 e^{i th3} = l1 + l4 e^{i th4}`, solved here by the law of cosines:
//!
//! - G2: the rocker's swing (its spin summed over the run) is the loop's swing for the crank's
//!   turn, to within the twist the launch energy could store in the coupler.
//! - G0: spin energy, coupler twist energy and pivot heat add up to the launch energy at every step.
//! - Control: the other assembly branch of the same links misses both.
//! - G5: two runs give the same bits.
//!
//! The cam-follower shares the owner and its crank wiring. Its cycloidal lift is odd in the cam angle,
//! so a second test checks that a cam turning forward lifts its follower by that law (G2).

#![deny(unsafe_code)]

use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use fs_fsim::{PackCatalog, admit_assembly_source};
use fs_runtime::AssemblyRuntime;
use fs_system::LoweringRegistry;
use fs_system::lowering::owners::register_owner_defaults;

const FSIM: &str = "examples/assemblies/planar_four_bar_linkage.fsim";
const PACKS: [&str; 4] = [
    "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
    "examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk",
    "examples/assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk",
    "examples/assemblies/packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk",
];

// What the file declares.
const GROUND_M: f64 = 0.24;
const CRANK_M: f64 = 0.08;
const COUPLER_M: f64 = 0.20;
const ROCKER_M: f64 = 0.18;
const CRANK_START_RAD: f64 = 0.6;
const LAUNCH_RAD_S: f64 = 12.0;
const COUPLER_NM_PER_RAD: f64 = 2000.0;
const PIVOT_NMS_PER_RAD: f64 = 0.005;
const DT_S: f64 = 0.002;
const STEPS: usize = 100;

fn repo_file(path: &str) -> Vec<u8> {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    fs::read(root.join(path)).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// Coupler and rocker angles that close the loop at crank angle `crank`.
fn close_loop(crank: f64, branch: f64) -> (f64, f64) {
    let (ax, ay) = (CRANK_M * crank.cos(), CRANK_M * crank.sin());
    let (dx, dy) = (GROUND_M - ax, -ay);
    let d = dx.hypot(dy);
    let open =
        ((COUPLER_M * COUPLER_M + d * d - ROCKER_M * ROCKER_M) / (2.0 * COUPLER_M * d)).acos();
    let coupler = dy.atan2(dx) + branch * open;
    let (bx, by) = (
        ax + COUPLER_M * coupler.cos(),
        ay + COUPLER_M * coupler.sin(),
    );
    (coupler, by.atan2(bx - GROUND_M))
}

/// Rocker spin per unit crank spin, from differentiating the loop.
fn ratio(crank: f64, branch: f64) -> f64 {
    let (coupler, rocker) = close_loop(crank, branch);
    CRANK_M * (crank - coupler).sin() / (ROCKER_M * (rocker - coupler).sin())
}

/// `[crank_angle, crank_spin, rocker_spin]` at every sample, and the ledger's dissipated heat.
fn run(fsim: &[u8], packs: &[&[u8]]) -> (Vec<[f64; 3]>, f64, f64) {
    let mut rt = AssemblyRuntime::load(fsim, packs, None).expect("load the four-bar");
    let mut row = [0.0; 3];
    let mut trace = Vec::with_capacity(STEPS + 1);
    assert_eq!(rt.read_probes(&mut row).expect("read t=0"), 3);
    trace.push(row);
    for step in 0..STEPS {
        rt.step(DT_S)
            .unwrap_or_else(|e| panic!("step {step}: {e:?}"));
        assert_eq!(rt.read_probes(&mut row).expect("read"), 3);
        trace.push(row);
    }
    let ledger = rt.ledger();
    (
        trace,
        ledger.total_dissipated_j(),
        ledger.energy_residual_j(),
    )
}

/// Largest energy imbalance over the run as a share of the launch energy, the rocker's swing, the
/// loop's swing for the same crank turn, and the pivot's heat.
fn audit(trace: &[[f64; 3]], inertia: f64, branch: f64) -> (f64, f64, f64, f64) {
    let launch_j = 0.5 * inertia * LAUNCH_RAD_S * LAUNCH_RAD_S;
    let (mut twist, mut swing, mut heat, mut worst) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for pair in trace.windows(2) {
        let ([turn0, crank0, rocker0], [turn1, crank1, rocker1]) = (pair[0], pair[1]);
        let crank_mid = CRANK_START_RAD + 0.5 * (turn0 + turn1);
        let (crank_spin, rocker_spin) = (0.5 * (crank0 + crank1), 0.5 * (rocker0 + rocker1));
        twist += DT_S * (ratio(crank_mid, branch) * crank_spin - rocker_spin);
        swing += DT_S * rocker_spin;
        heat += DT_S * PIVOT_NMS_PER_RAD * rocker_spin * rocker_spin;
        let held = 0.5 * inertia * (crank1 * crank1 + rocker1 * rocker1)
            + 0.5 * COUPLER_NM_PER_RAD * twist * twist
            + heat;
        worst = worst.max((held - launch_j).abs() / launch_j);
    }
    let end = CRANK_START_RAD + trace[trace.len() - 1][0];
    let loop_swing = close_loop(end, branch).1 - close_loop(CRANK_START_RAD, branch).1;
    (worst, swing, loop_swing, heat)
}

#[test]
fn four_bar_rocker_follows_the_loop_and_balances_energy() {
    let fsim = repo_file(FSIM);
    let pack_bytes = PACKS.map(repo_file);
    let packs: Vec<&[u8]> = pack_bytes.iter().map(Vec::as_slice).collect();

    // The crank and rocker are the same steel plate: I = rho V (a^2 + b^2) / 12 about the pivot.
    let catalog = PackCatalog::from_raw_bytes(&packs).expect("pack catalog");
    let admitted = admit_assembly_source(&fsim, &catalog).expect("admit the four-bar");
    let mut registry = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut registry);
    let lowered = registry
        .lower(&admitted.draft, &admitted.card_store)
        .expect("lower the four-bar");
    let density = |part: &str| {
        let component = lowered
            .receipt
            .components
            .iter()
            .find(|c| c.part_name == part)
            .unwrap_or_else(|| panic!("no {part} receipt"));
        component
            .parameter_sources
            .iter()
            .find(|p| p.parameter == "density")
            .unwrap_or_else(|| panic!("no {part} density"))
            .value
    };
    assert_eq!(density("crank").to_bits(), density("rocker").to_bits());
    let inertia = density("crank") * (0.08 * 0.08 * 0.02) * (0.08 * 0.08 + 0.08 * 0.08) / 12.0;

    let (trace, dissipated_j, residual_j) = run(&fsim, &packs);
    let (again, ..) = run(&fsim, &packs);
    let bits = |t: &[[f64; 3]]| t.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&trace), bits(&again), "bitwise replay");
    assert_eq!(
        trace[0],
        [0.0, LAUNCH_RAD_S, 0.0],
        "only the crank is launched"
    );

    let (imbalance, swing, loop_swing, heat) = audit(&trace, inertia, 1.0);
    let twist_limit = LAUNCH_RAD_S * (inertia / COUPLER_NM_PER_RAD).sqrt();
    println!(
        "crank turn {:.6} rad, rocker swing {swing:.6} rad, loop {loop_swing:.6} rad, twist limit {twist_limit:.6} rad, imbalance {imbalance:.3e}, heat {heat:.6e} J, ledger {dissipated_j:.6e} J, residual {residual_j:.3e} J",
        trace[STEPS][0]
    );
    assert!(
        loop_swing.abs() > 0.2,
        "the rocker must really swing: {loop_swing} rad"
    );
    assert!(
        (swing - loop_swing).abs() < twist_limit,
        "swing {swing} against loop {loop_swing}"
    );
    assert!(
        imbalance < 1.0e-11,
        "energy imbalance {imbalance:.3e} of the launch energy"
    );
    assert!(
        (dissipated_j - heat).abs() < 1.0e-11 * heat,
        "ledger {dissipated_j} against pivot {heat}"
    );
    assert!(
        residual_j.abs() < 1.0e-13,
        "First Law residual {residual_j:.3e} J"
    );

    // The mirrored assembly of the same links is a different machine, and must not pass.
    let (bad_imbalance, _, bad_swing, _) = audit(&trace, inertia, -1.0);
    assert!(
        bad_imbalance > 1.0e-2,
        "mirrored branch balances to {bad_imbalance:.3e}"
    );
    assert!(
        (swing - bad_swing).abs() > twist_limit,
        "mirrored branch swings {bad_swing}"
    );
}

/// A plate cam (the four-bar's crank) under a cycloidal rise, pushing the same plate up a slide.
const CAM_FSIM: &str = r#"(assembly "plate_cam_follower"
  (version 1) (units "SI") (seed 0x4c)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)
  (time-plan :horizon 0.1s :dt 0.0005s :sample-rate 2000Hz)
  (part "cam" :kind rigid-body
    :geometry (box 0.08m 0.08m 0.02m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s)
              :angular-velocity (0rad/s 0rad/s 12rad/s)))
  (part "follower" :kind rigid-body
    :geometry (box 0.08m 0.08m 0.02m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
              :linear-velocity (0m/s 0m/s 0m/s)
              :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (joint "cam_pivot" :kind revolute :parent root :child "cam" :axis (0 0 1))
  (joint "slide" :kind prismatic :parent root :child "follower" :axis (0 0 1))
  (interface "cam_lift" :kind mechanical-contact :a "cam" :b "follower"
    :card "steel pinion"
    :accept-substitute "the cam law reads nothing from the card"
    :family "cam-follower"
    :query-at (lift_m 0.01m rise_angle_rad 2.4 initial_cam_angle 0 profile_kind 1
               pushrod_stiffness 2000000N/m))
  (probe "cam_angle" :kind field-quantity :target "cam"
    :quantity "angle" :dims (0 0 0 0 0 0) :sample-rate 2000Hz)
  (probe "cam_spin" :kind field-quantity :target "cam"
    :quantity "angular-velocity" :dims (0 0 -1 0 0 0) :sample-rate 2000Hz)
  (probe "follower_height" :kind field-quantity :target "follower"
    :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 2000Hz)
)"#;

#[test]
fn cam_turning_forward_lifts_the_follower_by_its_profile() {
    let pack_bytes = PACKS.map(repo_file);
    let packs: Vec<&[u8]> = pack_bytes.iter().map(Vec::as_slice).collect();
    let mut rt = AssemblyRuntime::load(CAM_FSIM.as_bytes(), &packs, None).expect("load the cam");
    for step in 0..200 {
        rt.step(0.0005)
            .unwrap_or_else(|e| panic!("step {step}: {e:?}"));
    }
    let mut row = [0.0; 3];
    assert_eq!(rt.read_probes(&mut row).expect("read"), 3);
    let [turn, spin, height] = row;

    let u = turn / 2.4;
    let law = 0.01 * (u - (2.0 * PI * u).sin() / (2.0 * PI));
    println!(
        "cam turn {turn:.6} rad at {spin:.4} rad/s, follower {height:.6e} m, lift law {law:.6e} m"
    );
    assert!(turn > 1.0, "the cam must really turn: {turn} rad");
    assert!(
        spin < LAUNCH_RAD_S,
        "lifting the follower must slow the cam"
    );
    // The slide is vertical, so the cam also pays for the follower's weight. The follower strays from
    // the law only by the pushrod's compression (weight over stiffness is 5 um), held here to 1 %.
    assert!(
        (height - law).abs() < 1.0e-2 * law,
        "follower at {height:.6e} m against lift {law:.6e} m"
    );
}
